#!/usr/bin/env python3
"""Procedural SFX generator for the Japanese one-line voice set.

Phase 0 prototype: shared synthesis core + 07「できた！」(C major ascending glissando).
Everything is deterministic (fixed seeds). Re-run to regenerate.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

SR = 44100
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "sfx"


# ---------------------------------------------------------------- basics
def n_samples(dur):
    return int(round(dur * SR))


def tvec(dur):
    return np.arange(n_samples(dur)) / SR


def midi_hz(m):
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


def db(x):
    return 20 * np.log10(max(x, 1e-12))


def undb(d):
    return 10 ** (d / 20.0)


def place(buf, x, start_s, gain=1.0, pan=0.0):
    """Mix mono/stereo x into stereo buf at start_s. pan: -1 (L) .. +1 (R), equal power."""
    i0 = n_samples(start_s)
    if x.ndim == 1:
        th = (pan + 1) * np.pi / 4
        x = np.stack([x * np.cos(th) * np.sqrt(2), x * np.sin(th) * np.sqrt(2)], axis=1)
    i1 = min(buf.shape[0], i0 + x.shape[0])
    buf[i0:i1] += gain * x[: i1 - i0]
    return buf


# ---------------------------------------------------------------- tones
def key_tone(f, dur, decay=0.9, bright=1.0, attack=0.004, hammer=0.03, rng=None, detune_c=0.0):
    """Celesta / toy-piano like keyboard tone: harmonic partials with stretch,
    per-partial decay (upper partials die first), soft hammer noise, gentle attack."""
    t = tvec(dur)
    rng = rng or np.random.default_rng(0)
    partials = [(1, 1.00), (2, 0.42 * bright), (3, 0.16 * bright), (4, 0.07 * bright), (5, 0.03 * bright)]
    y = np.zeros_like(t)
    fd = f * 2 ** (detune_c / 1200)
    for k, a in partials:
        fk = fd * k * (1 + 0.0004 * k * k)  # slight stiffness stretch
        if fk > 7500:
            continue
        tau = decay / (k ** 0.8)
        ph = rng.uniform(0, 2 * np.pi)
        y += a * np.exp(-t / tau) * np.sin(2 * np.pi * fk * t + ph)
    # a whisper of beating for life (second string slightly detuned, like a toy piano)
    y += 0.12 * np.exp(-t / decay) * np.sin(2 * np.pi * fd * 1.0018 * t)
    # hammer / mallet contact noise
    if hammer > 0:
        nz = rng.standard_normal(len(t))
        b, a_ = signal.butter(2, [1500 / (SR / 2), 4500 / (SR / 2)], btype="band")
        nz = signal.lfilter(b, a_, nz) * np.exp(-t / 0.006)
        y += hammer * nz / (np.max(np.abs(nz)) + 1e-9)
    env = np.minimum(1.0, t / attack)
    y *= env
    return y


# ---------------------------------------------------------------- space
def make_ir(rt60=0.8, dur=None, seed=1, damp_hz=5000, predelay=0.012):
    """Synthetic stereo room impulse response: decorrelated noise, exponential decay,
    high band decays faster (air/wall damping)."""
    dur = dur or rt60 * 1.1
    rng = np.random.default_rng(seed)
    t = tvec(dur)
    ir = np.zeros((len(t) + n_samples(predelay), 2))
    for ch in range(2):
        nz = rng.standard_normal(len(t))
        b, a = signal.butter(2, damp_hz / (SR / 2))
        low = signal.lfilter(b, a, nz)
        high = nz - low
        env_l = np.exp(-6.91 * t / rt60)
        env_h = np.exp(-6.91 * t / (rt60 * 0.45))
        ir[n_samples(predelay):, ch] = low * env_l + 0.5 * high * env_h
    ir /= np.sqrt(np.sum(ir ** 2) / 2)
    return ir


def reverb(x, wet=0.18, rt60=0.8, seed=1, damp_hz=5000):
    """x: stereo (N,2). Returns dry + wet, same length plus tail."""
    ir = make_ir(rt60=rt60, seed=seed, damp_hz=damp_hz)
    n = x.shape[0] + ir.shape[0] - 1
    out = np.zeros((n, 2))
    out[: x.shape[0]] += x
    for ch in range(2):
        out[:, ch] += wet * signal.fftconvolve(x[:, ch], ir[:, ch])
    return out


# ---------------------------------------------------------------- master
def fade(x, fin=0.005, fout=0.04):
    n_in, n_out = n_samples(fin), n_samples(fout)
    g = np.ones(x.shape[0])
    if n_in > 0:
        g[:n_in] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n_in))
    if n_out > 0:
        g[-n_out:] *= 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, n_out))
    return x * g[:, None]


def trim_tail(x, thresh_db=-60.0, keep=0.02):
    """Cut trailing near-silence (keeps a little room)."""
    a = np.max(np.abs(x), axis=1)
    idx = np.where(a > undb(thresh_db) * np.max(a))[0]
    if len(idx) == 0:
        return x
    end = min(x.shape[0], idx[-1] + n_samples(keep))
    return x[:end]


def tone_shape(x, hp=90.0, lp=8000.0):
    """Master EQ: remove rumble, keep >8 kHz quiet for small ears."""
    b, a = signal.butter(2, hp / (SR / 2), btype="high")
    x = signal.lfilter(b, a, x, axis=0)
    sos = signal.butter(4, lp / (SR / 2), btype="low", output="sos")
    x = signal.sosfilt(sos, x, axis=0)
    return x


def gated_rms(x, win=0.05):
    """Loudness-like RMS: 50 ms windows, absolute gate -60 dBFS, relative gate -10 dB (R128 style)."""
    m = np.mean(x ** 2, axis=1) if x.ndim == 2 else x ** 2
    w = n_samples(win)
    hop = w // 2
    p = np.array([np.mean(m[i : i + w]) for i in range(0, max(1, len(m) - w + 1), hop)])
    p = p[p > undb(-60) ** 2]
    if len(p) == 0:
        return 0.0
    rel = np.mean(p) * undb(-10) ** 2
    p = p[p > rel]
    return float(np.sqrt(np.mean(p)))


def limiter(x, ceiling=0.78, release=0.06, look=0.003):
    """Soft look-ahead peak limiter (no hard clipping)."""
    from scipy.ndimage import maximum_filter1d

    a = np.max(np.abs(x), axis=1)
    w = n_samples(look) * 2 + 1
    a = maximum_filter1d(a, size=w)
    need = np.minimum(1.0, ceiling / np.maximum(a, 1e-9))
    g = np.empty_like(need)
    r = np.exp(-1.0 / (release * SR))
    cur = 1.0
    for i in range(len(need)):
        cur = need[i] if need[i] < cur else r * cur + (1 - r) * need[i]
        g[i] = cur
    # smooth attack side too
    b, a2 = signal.butter(1, 400 / (SR / 2))
    g = signal.filtfilt(b, a2, g)
    g = np.minimum(g, need * 1.0 + 0.0)
    return x * g[:, None]


TARGET_GRMS_DB = -18.0  # loudness target (gated RMS, dBFS)
PEAK_CEIL = 0.78


def master(x, fin=0.005, fout=0.05, lp=8000.0, target=TARGET_GRMS_DB):
    x = trim_tail(x)
    x = tone_shape(x, lp=lp)
    x = fade(x, fin, fout)
    x = x * (undb(target) / gated_rms(x))
    if np.max(np.abs(x)) > PEAK_CEIL:
        x = limiter(x, PEAK_CEIL)
        x = fade(x, fin, fout)
    return x


def write_wav(name, x):
    OUT.mkdir(exist_ok=True)
    y = np.clip(x, -1, 1)
    wavfile.write(OUT / name, SR, (y * 32767).astype(np.int16))


# ---------------------------------------------------------------- analysis
def analyze(x):
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x ** 2)))
    g = gated_rms(x)
    mono = x.mean(axis=1)
    spec = np.abs(np.fft.rfft(mono)) ** 2
    fr = np.fft.rfftfreq(len(mono), 1 / SR)
    tot = spec.sum() + 1e-20
    hf8 = spec[fr >= 8000].sum() / tot
    hf4 = spec[fr >= 4000].sum() / tot
    centroid = float((fr * spec).sum() / tot)
    # attack steepness: max rise of 5 ms RMS envelope within 10 ms
    w = n_samples(0.005)
    e = np.sqrt(np.convolve(np.mean(x ** 2, axis=1), np.ones(w) / w, mode="same") + 1e-12)
    ed = 20 * np.log10(e)
    lag = n_samples(0.010)
    rise = float(np.max(ed[lag:] - ed[:-lag])) if len(ed) > lag else 0.0
    # rise is huge from silence; report rise only where ending level is within 20 dB of peak level
    loud = ed[lag:] > (ed.max() - 20)
    rise_loud = float(np.max((ed[lag:] - ed[:-lag])[loud])) if loud.any() else 0.0
    head = float(np.max(np.abs(x[: n_samples(0.002)])))
    tail = float(np.max(np.abs(x[-n_samples(0.002):])))
    return {
        "duration_s": round(x.shape[0] / SR, 3),
        "peak": round(peak, 3),
        "peak_dbfs": round(db(peak), 2),
        "rms_dbfs": round(db(rms), 2),
        "gated_rms_dbfs": round(db(g), 2),
        "crest_db": round(db(peak) - db(g), 2),
        "hf_above_8k_db": round(10 * np.log10(hf8 + 1e-20), 1),
        "hf_above_4k_db": round(10 * np.log10(hf4 + 1e-20), 1),
        "centroid_hz": round(centroid),
        "max_attack_rise_db_10ms": round(rise_loud, 1),
        "head_2ms_peak": round(head, 4),
        "tail_2ms_peak": round(tail, 4),
    }


# ---------------------------------------------------------------- SFX: 07 できた！
C_MAJOR = [0, 2, 4, 5, 7, 9, 11, 12]  # ド レ ミ ファ ソ ラ シ ド


def sfx_dekita(seed=7, base_midi=72, step=0.075, n_notes=8, final_ring=1.2, sparkle=True):
    """07 できた！: exact C-major ascending scale C5..C6 on a celesta-like keyboard,
    notes accelerate slightly into the top Do, top Do is held with a soft major-chord bloom."""
    rng = np.random.default_rng(seed)
    total = step * n_notes + final_ring + 0.3
    buf = np.zeros((n_samples(total), 2))
    t = 0.0
    onsets = []
    for i, deg in enumerate(C_MAJOR[:n_notes]):
        m = base_midi + deg
        last = i == n_notes - 1
        vel = 0.55 + 0.45 * i / (n_notes - 1)  # crescendo
        dur = final_ring + 0.2 if last else 0.55
        y = key_tone(midi_hz(m), dur, decay=0.9 if last else 0.35, rng=rng, bright=1.0)
        pan = -0.25 + 0.5 * i / (n_notes - 1)
        place(buf, y, t, gain=vel, pan=pan)
        onsets.append(round(t, 3))
        t += step
    t_top = onsets[-1]
    if sparkle:
        # soft chord bloom (Do-Mi-So one octave above, quiet) under the final Do
        for k, m in enumerate([base_midi + 12 + 4, base_midi + 12 + 7, base_midi + 24]):
            y = key_tone(midi_hz(m), final_ring, decay=0.6, rng=rng, bright=0.6, hammer=0.01)
            place(buf, y, t_top + 0.03 + 0.025 * k, gain=0.22, pan=(-0.4, 0.4, 0.0)[k])
    buf = reverb(buf, wet=0.22, rt60=0.9, seed=seed)
    meta = {
        "notes_midi": [base_midi + d for d in C_MAJOR[:n_notes]],
        "notes_hz": [round(midi_hz(base_midi + d), 2) for d in C_MAJOR[:n_notes]],
        "onsets_s": onsets,
    }
    return buf, meta


def main(argv):
    x, meta = sfx_dekita()
    y = master(x)
    write_wav("07_dekita_v1.wav", y)
    info = analyze(y)
    print(json.dumps({"file": "07_dekita_v1.wav", **info, **meta}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
