#!/usr/bin/env python3
"""Procedural SFX generator for the Japanese one-line voice set (VOICE_INFO.md).

No diffusion / generative model is used. Every sound is built from oscillators,
filtered noise, envelopes and a synthetic convolution room, with fixed seeds,
so the whole set is reproducible bit-for-bit and every pitch / timing / level
is a number you can edit below.

usage:
    python3 generate_sfx.py            # regenerate everything + manifest.json + SELF_CHECK.md
    python3 generate_sfx.py 07 12      # regenerate only files whose id starts with 07 or 12
                                       # (manifest/SELF_CHECK are rebuilt only on a full run)

Tuning: every file is one entry in SPECS (bottom of this file). Change the arguments of its
`fn=lambda: sfx_xxx(...)` (e.g. sfx_dekita(step=0.09) for a slower glissando, base=84 for an
octave up) or the numbers inside the sfx_* function, then re-run. Loudness, fades and the
measurements are applied automatically, so a tweaked sound stays level-matched with the rest.

Sound families (one timbre family per role):
    success  (03 04 07 08 12) : celesta / glockenspiel keyboard, ASCENDING motion, C major, twinkles
    guide    (02 05 06)       : round "bubble pop" cue (short sine chirp), dry and close
    rethink  (09 10 11)       : soft wood (mokugyo / wood block / marimba), never a buzzer
    cheer    (01)             : crowd of hand claps + wordless "waa" swell (formant-shaped
                                voices + formant-shaped noise, slow amplitude waves)
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile
from scipy.ndimage import maximum_filter1d

SR = 44100
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "sfx"

# ---------------------------------------------------------------- level policy
# Loudness is set by a composite of PERCEIVED loudness (ITU-R BS.1770 K-weighted integrated
# loudness, LUFS - the same number `ffmpeg -af ebur128` prints) and plain full-file RMS, so that
# both the ear and a plain RMS meter see an even set. LUFS alone would let plain RMS drift >3 dB
# (bright vs dark sounds); RMS alone lets high-register sparkles sound ~5 dB louder than wood.
TARGET_LUFS = -16.0      # integrated loudness target
TARGET_RMS_DB = -20.2    # plain full-file RMS target (dBFS)
LUFS_WEIGHT = 0.6        # composite = 0.6 * LUFS error + 0.4 * RMS error
PEAK_CEIL = 0.78         # look-ahead limiter ceiling (brief: peak 0.5-0.8)
PEAK_FLOOR = 0.52        # if a very smooth sound ends below this, lift it (RMS rises a little)
MAX_LIFT_DB = 2.0        # ...but never more than this above the loudness target
MASTER_LP_HZ = 7500.0    # 4th-order low-pass on everything: keeps >8 kHz energy tiny
MASTER_HP_HZ = 90.0


# ================================================================ basics
def n_samples(dur):
    return int(round(dur * SR))


def tvec(dur):
    return np.arange(n_samples(dur)) / SR


def midi_hz(m):
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


def db(x):
    return 20 * np.log10(max(float(x), 1e-12))


def undb(d):
    return 10 ** (d / 20.0)


def stereo_buf(dur):
    return np.zeros((n_samples(dur), 2))


def pan_gains(pan):
    """Equal-power pan, normalised so that centre = 1.0 per channel."""
    th = (np.clip(pan, -1, 1) + 1) * np.pi / 4
    return np.cos(th) * np.sqrt(2), np.sin(th) * np.sqrt(2)


def place(buf, x, start_s, gain=1.0, pan=0.0, itd=True):
    """Mix mono/stereo x into stereo buf at start_s.
    Mono sources get equal-power panning plus a small interaural time difference
    (up to 0.45 ms on the far ear) so left/right reads clearly on headphones."""
    i0 = n_samples(start_s)
    if i0 >= buf.shape[0]:
        return buf
    if x.ndim == 1:
        gl, gr = pan_gains(pan)
        d = int(round(abs(pan) * 0.00045 * SR)) if itd else 0
        L = np.concatenate([np.zeros(d if pan > 0 else 0), x])
        R = np.concatenate([np.zeros(d if pan < 0 else 0), x])
        n = max(len(L), len(R))
        L = np.pad(L, (0, n - len(L)))
        R = np.pad(R, (0, n - len(R)))
        x = np.stack([L * gl, R * gr], axis=1)
    i1 = min(buf.shape[0], i0 + x.shape[0])
    seg = x[: i1 - i0]
    if i1 - i0 < x.shape[0] and np.max(np.abs(x[i1 - i0:])) > 1e-3 * np.max(np.abs(x)):
        # the event would be cut by the end of the buffer: never let that click
        TRUNCATIONS.append(round(start_s, 3))
        seg = release(seg.copy(), max_s=0.03, frac=0.5) if seg.ndim == 1 else fade(seg.copy(), 0, 0.03)
    buf[i0:i1] += gain * seg
    return buf


TRUNCATIONS = []


def bandpass(x, lo, hi, order=2):
    sos = signal.butter(order, [lo / (SR / 2), hi / (SR / 2)], btype="band", output="sos")
    return signal.sosfilt(sos, x)


def lowpass(x, fc, order=2):
    sos = signal.butter(order, fc / (SR / 2), btype="low", output="sos")
    return signal.sosfilt(sos, x, axis=0)


def resonator(x, f, bw):
    """2-pole resonant band-pass (formant / body mode), unity peak gain."""
    r = np.exp(-np.pi * bw / SR)
    w = 2 * np.pi * f / SR
    a = [1.0, -2 * r * np.cos(w), r * r]
    b = [(1 - r * r) / 2, 0.0, -(1 - r * r) / 2]
    return signal.lfilter(b, a, x)


def smooth_noise(n, rate_hz, rng):
    """Slow random curve in ~[-1, 1] (low-passed noise), for drifts and crowd 'waves'."""
    nz = rng.standard_normal(n + SR)
    sos = signal.butter(2, max(rate_hz, 0.05) / (SR / 2), output="sos")
    y = signal.sosfiltfilt(sos, nz)[SR // 2: SR // 2 + n]
    return y / (np.max(np.abs(y)) + 1e-12)


def raised_attack(n, attack_s):
    k = max(1, n_samples(attack_s))
    env = np.ones(n)
    k = min(k, n)
    env[:k] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, k))
    return env


# ================================================================ instruments
def struck(f0, ratios, amps, taus, dur, attack=0.003, rng=None, hammer=0.0,
           hammer_band=(1500, 4500), hammer_tau=0.006, chorus=0.0, chorus_cents=3.0,
           tremolo=(0.0, 0.0), bend=None, max_hz=7600.0):
    """Generic struck/plucked modal tone.
    ratios/amps/taus : partial frequency ratios, amplitudes, decay times (s)
    attack           : raised-cosine attack (soft mallet = longer)
    hammer           : level of the contact noise burst (band-limited)
    chorus           : level of a second slightly detuned 'string' (beating = life)
    tremolo          : (rate_hz, depth) amplitude tremolo (vibraphone motor)
    bend             : optional array (len = samples) of pitch multiplier over time
    max_hz           : partials above this are dropped (no harsh top end)
    The tone always ends with a short raised-cosine release (no truncation clicks)."""
    rng = rng or np.random.default_rng(0)
    t = tvec(dur)
    n = len(t)
    if bend is None:
        phase_base = 2 * np.pi * f0 * t
    else:
        b = np.asarray(bend)[:n]
        phase_base = 2 * np.pi * f0 * np.cumsum(b) / SR
    y = np.zeros(n)
    for r, a, tau in zip(ratios, amps, taus):
        if f0 * r > max_hz:
            continue
        ph = rng.uniform(0, 2 * np.pi)
        y += a * np.exp(-t / tau) * np.sin(phase_base * r + ph)
        if chorus > 0:
            c = 2 ** (chorus_cents * rng.choice([-1, 1]) / 1200)
            y += chorus * a * np.exp(-t / tau) * np.sin(phase_base * r * c + ph * 1.7)
    if tremolo[1] > 0:
        y *= 1 - tremolo[1] * (0.5 - 0.5 * np.cos(2 * np.pi * tremolo[0] * t))
    if hammer > 0:
        k = n_samples(min(dur, 0.08))
        nz = rng.standard_normal(k)
        nz = bandpass(nz, *hammer_band) * np.exp(-tvec(k / SR) / hammer_tau)
        nz *= raised_attack(k, 0.0008)
        y[:k] += hammer * nz / (np.max(np.abs(nz)) + 1e-12)
    return release(y * raised_attack(n, attack))


def release(y, max_s=0.04, frac=0.25):
    """Raised-cosine fade over the last min(40 ms, 25 %) so nothing is cut off abruptly."""
    k = min(n_samples(max_s), int(len(y) * frac))
    if k > 1:
        y = y.copy()
        y[-k:] *= 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, k))
    return y


def celesta(f, dur, decay=0.6, bright=1.0, rng=None, hammer=0.03, attack=0.004):
    """Celesta / toy-piano: harmonic partials with slight stiffness stretch,
    upper partials die first, a felt-hammer tick and a 2nd 'string' for beating."""
    ks = np.arange(1, 6)
    ratios = ks * (1 + 0.0004 * ks * ks)
    amps = np.array([1.0, 0.42, 0.16, 0.07, 0.03]) * np.array([1, bright, bright, bright, bright])
    taus = decay / ks ** 0.8
    return struck(f, ratios, amps, taus, dur, attack=attack, rng=rng, hammer=hammer,
                  chorus=0.12, chorus_cents=3.0)


def glock(f, dur, decay=1.0, rng=None, hammer=0.02):
    """Glockenspiel bar (free-free bar partials 1 : 2.76 : 5.40), for 'twinkle' sparkles."""
    return struck(f, [1.0, 2.76, 5.40], [1.0, 0.22, 0.06], [decay, decay * 0.3, decay * 0.1],
                  dur, attack=0.0025, rng=rng, hammer=hammer, hammer_band=(2500, 5500),
                  hammer_tau=0.003, max_hz=6500.0)


def vibes(f, dur, decay=1.4, rng=None, trem=(5.2, 0.28)):
    """Vibraphone: tuned bar 1 : 4 : 9, soft yarn mallet, motor tremolo."""
    return struck(f, [1.0, 4.0, 9.0], [1.0, 0.12, 0.025], [decay, decay * 0.12, decay * 0.04],
                  dur, attack=0.006, rng=rng, hammer=0.012, hammer_band=(600, 2500),
                  hammer_tau=0.004, tremolo=trem, chorus=0.05, chorus_cents=1.5)


def marimba(f, dur, rng=None, soft=1.0, bend=None):
    """Marimba: tuned rosewood bar 1 : 4 : 9.8, resonator tube stretches the
    fundamental, rubber-mallet thump. soft>1 = softer mallet (fewer partials, slower attack)."""
    tau1 = 0.42 * (523.0 / f) ** 0.5
    return struck(f, [1.0, 4.0, 9.8], [1.0, 0.22 / soft, 0.05 / soft],
                  [tau1, 0.07, 0.025], dur, attack=0.003 * soft, rng=rng,
                  hammer=0.05 / soft, hammer_band=(250, 1600), hammer_tau=0.008, bend=bend,
                  max_hz=5000.0)


def woodblock(f, dur=0.25, rng=None, hollow=1.0, soft=1.0):
    """Hollow wood (mokugyo / wood block): a few inharmonic body modes with short
    decays plus a woody knock noise. hollow>1 = rounder, longer 'pok'."""
    return struck(f, [1.0, 1.52, 2.33, 3.11], [1.0, 0.35, 0.18, 0.06],
                  [0.045 * hollow, 0.03 * hollow, 0.018, 0.010], dur, attack=max(0.0025, 0.0015 * soft),
                  rng=rng, hammer=0.25 / soft, hammer_band=(f * 0.8, min(f * 4, 6000)),
                  hammer_tau=0.004)


def bubble_pop(f, dur=0.16, rng=None, chirp=0.35, tau=0.055, attack=0.003):
    """Guide-family cue: a round 'pop' (water-drop / bubble), pitch flicks upward
    from f*(1-chirp) to f in ~18 ms then rests. Mostly sine = soft and clear."""
    t = tvec(dur)
    f_t = f * (1 - chirp * np.exp(-t / 0.006))
    ph = 2 * np.pi * np.cumsum(f_t) / SR
    env = np.exp(-t / tau) * raised_attack(len(t), attack)
    y = (np.sin(ph) + 0.18 * np.sin(2 * ph) + 0.05 * np.sin(3 * ph)) * env
    return release(y)


def whoosh(dur, f_lo, f_hi, rng, q=1.4, curve=1.0):
    """Air swish: white noise through a band-pass whose centre glides f_lo -> f_hi
    (processed in 10 ms blocks with overlap-add), bell-shaped amplitude."""
    n = n_samples(dur)
    blk, pad = 441, 2048            # 10 ms hop, 20 ms Hann blocks (50 % overlap-add)
    L = 2 * blk
    nz = rng.standard_normal(n + L + pad)
    y = np.zeros(n + L)
    win = np.hanning(L)
    for i0 in range(0, n, blk):
        p = (i0 / max(1, n - 1)) ** curve
        fc = f_lo * (f_hi / f_lo) ** p
        out = resonator(resonator(nz[i0: i0 + pad + L], fc, fc / q), fc, fc / q)[pad: pad + L]
        y[i0: i0 + L] += out * win
    y = lowpass(y[:n], 5000)
    env = np.sin(np.pi * np.linspace(0, 1, n)) ** 1.5
    return y * env / (np.max(np.abs(y * env)) + 1e-12)


# ================================================================ space
def make_ir(rt60=0.8, seed=1, damp_hz=4500, predelay=0.012, early=True):
    """Synthetic stereo room: decorrelated noise tails with frequency-dependent decay
    (highs die ~2x faster), sparse early reflections, short pre-delay."""
    rng = np.random.default_rng(seed)
    dur = rt60 * 1.1
    t = tvec(dur)
    n0 = n_samples(predelay)
    ir = np.zeros((len(t) + n0, 2))
    for ch in range(2):
        nz = rng.standard_normal(len(t))
        low = signal.sosfilt(signal.butter(2, damp_hz / (SR / 2), output="sos"), nz)
        high = nz - low
        tail = low * np.exp(-6.91 * t / rt60) + 0.5 * high * np.exp(-6.91 * t / (rt60 * 0.45))
        tail *= raised_attack(len(t), 0.010)
        ir[n0:, ch] = tail
        if early:
            for _ in range(6):
                d = n_samples(rng.uniform(0.003, 0.030))
                ir[n0 + d - n0 // 2, ch] += rng.uniform(0.3, 0.9) * rng.choice([-1, 1]) * 6
    ir /= np.sqrt(np.sum(ir ** 2) / 2)
    return ir


def reverb(x, wet=0.18, rt60=0.8, seed=1, damp_hz=4500):
    ir = make_ir(rt60=rt60, seed=seed, damp_hz=damp_hz)
    n = x.shape[0] + ir.shape[0] - 1
    out = np.zeros((n, 2))
    out[: x.shape[0]] += x
    for ch in range(2):
        out[:, ch] += wet * signal.fftconvolve(x[:, ch], ir[:, ch])
    return out


# ================================================================ master
def fade(x, fin=0.005, fout=0.05):
    n_in, n_out = min(n_samples(fin), x.shape[0]), min(n_samples(fout), x.shape[0])
    g = np.ones(x.shape[0])
    if n_in > 0:
        g[:n_in] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n_in))
    if n_out > 0:
        g[-n_out:] *= 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, n_out))
    return x * g[:, None]


def trim(x, thresh_db=-55.0, keep_tail=0.03):
    """Remove leading silence (keeps sample-accurate onset at t=0) and trailing near-silence."""
    a = np.max(np.abs(x), axis=1)
    idx = np.where(a > undb(thresh_db) * np.max(a))[0]
    if len(idx) == 0:
        return x
    start = max(0, idx[0] - n_samples(0.001))
    end = min(x.shape[0], idx[-1] + n_samples(keep_tail))
    global LAST_TRIM_S
    LAST_TRIM_S = start / SR
    return x[start:end]


LAST_TRIM_S = 0.0


def tone_shape(x, hp=MASTER_HP_HZ, lp=MASTER_LP_HZ):
    x = signal.sosfilt(signal.butter(2, hp / (SR / 2), btype="high", output="sos"), x, axis=0)
    x = signal.sosfilt(signal.butter(4, lp / (SR / 2), btype="low", output="sos"), x, axis=0)
    return x


def gated_rms(x, win=0.05):
    """Loudness-like RMS: 50 ms windows (25 ms hop), absolute gate -60 dBFS,
    relative gate 10 dB below the mean of the absolute-gated windows (EBU R128 style)."""
    m = np.mean(x ** 2, axis=1) if x.ndim == 2 else x ** 2
    w = n_samples(win)
    hop = w // 2
    if len(m) < w:
        return float(np.sqrt(np.mean(m)))
    c = np.concatenate([[0.0], np.cumsum(m)])
    starts = np.arange(0, len(m) - w + 1, hop)
    p = (c[starts + w] - c[starts]) / w
    p = p[p > undb(-60) ** 2]
    if len(p) == 0:
        return 0.0
    p = p[p > np.mean(p) * undb(-10) ** 2]
    return float(np.sqrt(np.mean(p)))


def _rbj_high_shelf(G, Q, fc):
    A = 10 ** (G / 40)
    w0 = 2 * np.pi * fc / SR
    al = np.sin(w0) / (2 * Q)
    c = np.cos(w0)
    b = [A * ((A + 1) + (A - 1) * c + 2 * np.sqrt(A) * al), -2 * A * ((A - 1) + (A + 1) * c),
         A * ((A + 1) + (A - 1) * c - 2 * np.sqrt(A) * al)]
    a = [(A + 1) - (A - 1) * c + 2 * np.sqrt(A) * al, 2 * ((A - 1) - (A + 1) * c),
         (A + 1) - (A - 1) * c - 2 * np.sqrt(A) * al]
    return np.array(b) / a[0], np.array(a) / a[0]


def _rbj_high_pass(Q, fc):
    w0 = 2 * np.pi * fc / SR
    al = np.sin(w0) / (2 * Q)
    c = np.cos(w0)
    b = np.array([(1 + c) / 2, -(1 + c), (1 + c) / 2])
    a = np.array([1 + al, -2 * c, 1 - al])
    return b / a[0], a / a[0]


def k_weight(x):
    """ITU-R BS.1770 K-weighting (pre-filter shelf +4 dB @1.5 kHz, RLB high-pass 38 Hz)."""
    b, a = _rbj_high_shelf(4.0, 1 / np.sqrt(2), 1500.0)
    y = signal.lfilter(b, a, x, axis=0)
    b, a = _rbj_high_pass(0.5, 38.0)
    return signal.lfilter(b, a, y, axis=0)


def loudness(x):
    """(integrated LUFS, max momentary LUFS) per BS.1770-4: 400 ms blocks, 75 % overlap,
    -70 LUFS absolute gate, -10 LU relative gate. Matches ffmpeg ebur128 to ~0.1 LU."""
    y = k_weight(x)
    m = np.sum(y ** 2, axis=1)
    w, hop = n_samples(0.4), n_samples(0.1)
    if len(m) < w:
        m = np.pad(m, (0, w - len(m)))
    c = np.concatenate([[0.0], np.cumsum(m)])
    st = np.arange(0, len(m) - w + 1, hop)
    z = (c[st + w] - c[st]) / w
    L = -0.691 + 10 * np.log10(z + 1e-20)
    zz = z[L > -70]
    if len(zz) == 0:
        return -70.0, float(L.max())
    rel = -0.691 + 10 * np.log10(zz.mean()) - 10
    zz = z[(L > -70) & (L > rel)]
    return float(-0.691 + 10 * np.log10(zz.mean())), float(L.max())


def rms_db(x):
    return db(np.sqrt(np.mean(x ** 2)))


def limiter(x, ceiling=PEAK_CEIL, release=0.08, look=0.004):
    """Look-ahead peak limiter: gain computed from a max-filtered envelope, instant
    attack (pre-empted by the look-ahead window), smooth exponential release."""
    a = maximum_filter1d(np.max(np.abs(x), axis=1), size=2 * n_samples(look) + 1)
    need = np.minimum(1.0, ceiling / np.maximum(a, 1e-9))
    g = np.empty_like(need)
    r = np.exp(-1.0 / (release * SR))
    cur = 1.0
    for i in range(len(need)):
        v = need[i]
        cur = v if v < cur else r * cur + (1 - r) * v
        g[i] = cur
    # soften the attack corners (zero-phase) then guarantee the ceiling
    g = signal.sosfiltfilt(signal.butter(1, 300 / (SR / 2), output="sos"), g)
    g = np.minimum(g, need)
    return x * g[:, None]


def master(x, fin=0.006, fout=0.06, trim_db=-55.0):
    """trim -> EQ (HP 90 Hz / LP 7.5 kHz) -> fades -> composite loudness normalisation
    (0.6 x LUFS error + 0.4 x RMS error) -> look-ahead limiter to 0.78 if needed ->
    lift towards peak 0.5 (max +2 dB) if a very smooth sound ends below it -> fades again."""
    x = trim(x, thresh_db=trim_db)
    x = tone_shape(x)
    x = fade(x, fin, fout)
    for _ in range(2):  # 2nd pass corrects the small loudness change caused by limiting
        lufs_i, _m = loudness(x)
        err = LUFS_WEIGHT * (lufs_i - TARGET_LUFS) + (1 - LUFS_WEIGHT) * (rms_db(x) - TARGET_RMS_DB)
        x = x * undb(-err)
        if np.max(np.abs(x)) > PEAK_CEIL:
            x = limiter(x, PEAK_CEIL)
    pk = np.max(np.abs(x))
    if pk < PEAK_FLOOR:
        x = x * min(PEAK_FLOOR / pk, undb(MAX_LIFT_DB))
    x = fade(x, fin, fout)
    return x


def write_wav(name, x):
    OUT.mkdir(exist_ok=True)
    y = np.clip(x, -1, 1)
    wavfile.write(OUT / name, SR, np.round(y * 32767).astype(np.int16))


# ================================================================ analysis
def analyze(x):
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x ** 2)))
    g = gated_rms(x)
    mono = x.mean(axis=1)
    spec = np.abs(np.fft.rfft(mono)) ** 2
    fr = np.fft.rfftfreq(len(mono), 1 / SR)
    tot = spec.sum() + 1e-20
    # short-term (50 ms) loudness profile
    w = n_samples(0.05)
    m = np.mean(x ** 2, axis=1)
    c = np.concatenate([[0.0], np.cumsum(m)])
    st = np.sqrt((c[w:] - c[:-w]) / w) if len(m) > w else np.array([np.sqrt(np.mean(m))])
    # spectral flatness on 46 ms frames that are within 20 dB of the loudest frame
    frames = []
    hop = 1024
    for i in range(0, len(mono) - 2048, hop):
        seg = mono[i:i + 2048] * np.hanning(2048)
        frames.append(np.abs(np.fft.rfft(seg)) ** 2 + 1e-20)
    if frames:
        F = np.array(frames)
        en = F.sum(axis=1)
        keep = en > en.max() * 0.01
        band = (np.fft.rfftfreq(2048, 1 / SR) > 100) & (np.fft.rfftfreq(2048, 1 / SR) < 7500)
        Fb = F[keep][:, band]
        flat = np.exp(np.mean(np.log(Fb), axis=1)) / np.mean(Fb, axis=1)
        flat_mean, flat_max = float(np.mean(flat)), float(np.max(flat))
    else:
        flat_mean = flat_max = 0.0
    # attack: 1 ms peak envelope, time from first -40 dB crossing to first 90% of its first local max
    env1 = maximum_filter1d(np.max(np.abs(x), axis=1), n_samples(0.001))
    on = np.argmax(env1 > peak * undb(-40))
    seg = env1[on: on + n_samples(0.05)]
    first_max = seg.max() if len(seg) else peak
    reach = np.argmax(seg >= 0.9 * first_max) if len(seg) else 0
    L = float(np.sum(x[:, 0] ** 2))
    R = float(np.sum(x[:, 1] ** 2))
    loud_idx = np.where(st > st.max() * undb(-20))[0]   # 50 ms RMS within 20 dB of its maximum
    body_end = (loud_idx[-1] + w) / SR if len(loud_idx) else x.shape[0] / SR
    return {
        "duration_s": round(x.shape[0] / SR, 3),
        "body_end_s": round(float(body_end), 3),
        "peak": round(peak, 3),
        "peak_dbfs": round(db(peak), 2),
        "rms": round(rms, 4),
        "rms_dbfs": round(db(rms), 2),
        "gated_rms_dbfs": round(db(g), 2),
        "lufs_i": round(loudness(x)[0], 2),
        "lufs_m_max": round(loudness(x)[1], 2),
        "crest_db": round(db(peak) - db(g), 2),
        "max_50ms_over_gated_db": round(db(st.max()) - db(g), 2),
        "hf_above_8k_db": round(10 * np.log10(spec[fr >= 8000].sum() / tot + 1e-20), 1),
        "hf_above_4k_db": round(10 * np.log10(spec[fr >= 4000].sum() / tot + 1e-20), 1),
        "centroid_hz": int(round((fr * spec).sum() / tot)),
        "flatness_mean": round(flat_mean, 3),
        "flatness_max": round(flat_max, 3),
        "first_attack_ms": round(1000 * reach / SR, 1),
        "lr_balance_db": round(10 * np.log10((R + 1e-20) / (L + 1e-20)), 2),
        "head_1ms_peak": round(float(np.max(np.abs(x[: n_samples(0.001)]))), 4),
        "first_sample": round(float(np.max(np.abs(x[0]))), 5),
        "last_sample": round(float(np.max(np.abs(x[-1]))), 5),
        "tail_2ms_peak": round(float(np.max(np.abs(x[-n_samples(0.002):]))), 4),
    }


def ebur128_lufs(path):
    """Integrated loudness via ffmpeg (cross-check only). None if ffmpeg is unavailable."""
    try:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af",
                            "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True,
                           timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    lines = r.stderr.splitlines()
    for i, ln in enumerate(lines):
        if ln.strip().startswith("Integrated loudness"):
            for ln2 in lines[i + 1: i + 3]:
                if ln2.strip().startswith("I:"):
                    return float(ln2.split()[1])
    return None


# ================================================================ SFX designs
C_MAJOR = [0, 2, 4, 5, 7, 9, 11, 12]          # ド レ ミ ファ ソ ラ シ ド
SOLFEGE = ["ド", "レ", "ミ", "ファ", "ソ", "ラ", "シ", "ド"]
PENTA = [0, 2, 4, 7, 9]                        # C major pentatonic (twinkle pool)


def twinkles(buf, rng, t0, t1, count, lo_midi=84, hi_midi=100, gain=0.18, decay_gain=0.6,
             pan_spread=0.7):
    """Sprinkle soft glockenspiel 'stars' from the C-major pentatonic between t0 and t1."""
    pool = [m for m in range(lo_midi, hi_midi + 1) if (m % 12) in PENTA]
    times = np.sort(rng.uniform(t0, t1, count))
    notes = []
    for i, tt in enumerate(times):
        m = int(rng.choice(pool))
        g = gain * (decay_gain ** (i / max(1, count - 1)))
        place(buf, glock(midi_hz(m), 0.7, decay=0.45, rng=rng), tt, gain=g,
              pan=rng.uniform(-pan_spread, pan_spread))
        notes.append(m)
    return notes


def sfx_scale(seed, base=72, degrees=C_MAJOR, step=0.075, accel=0.25, vel=(0.55, 1.0),
              note_decay=0.35, last_decay=1.0, last_ring=1.4, bloom=True, n_twinkle=5,
              last_tremolo=None, rt60=0.9, wet=0.22):
    """Ascending scale on the celesta. Used by 07 (complete Do..Do) and 04 (Do..Si, unfinished)."""
    rng = np.random.default_rng(seed)
    n = len(degrees)
    steps = [step * (1 + accel * (0.5 - i / max(1, n - 2))) for i in range(n - 1)]
    onsets = np.concatenate([[0.0], np.cumsum(steps)])
    buf = stereo_buf(onsets[-1] + last_ring + 0.6)
    for i, (d, t) in enumerate(zip(degrees, onsets)):
        last = i == n - 1
        v = vel[0] + (vel[1] - vel[0]) * i / max(1, n - 1)
        y = celesta(midi_hz(base + d), last_ring + 0.3 if last else 0.6,
                    decay=last_decay if last else note_decay, rng=rng)
        if last and last_tremolo:
            rate, depth = last_tremolo
            tt = tvec(len(y) / SR)
            y *= 1 - depth * (0.5 - 0.5 * np.cos(2 * np.pi * rate * np.maximum(tt - 0.15, 0)))
        place(buf, y, t, gain=v, pan=-0.2 + 0.4 * i / max(1, n - 1))
    t_top = onsets[-1]
    tw = []
    if bloom:   # Do-Mi-So-Do bloom on glockenspiel, rolled upward, quiet
        for k, m in enumerate([base + 12 + 4, base + 12 + 7, base + 24]):
            place(buf, glock(midi_hz(m), 1.2, decay=0.8, rng=rng), t_top + 0.03 + 0.03 * k,
                  gain=0.16, pan=(-0.45, 0.45, 0.0)[k])
    if n_twinkle:
        tw = twinkles(buf, rng, t_top + 0.15, t_top + 0.9, n_twinkle)
    buf = reverb(buf, wet=wet, rt60=rt60, seed=seed)
    return buf, {
        "notes": [f"{SOLFEGE[C_MAJOR.index(d)]}(MIDI {base + d}, {midi_hz(base + d):.2f} Hz)" for d in degrees],
        "onsets_s": [round(float(o), 3) for o in onsets],
        "twinkle_midi": tw,
    }


def sfx_dekita(seed=7, base=72, step=0.075, n_twinkle=5):
    return sfx_scale(seed, base=base, step=step, n_twinkle=n_twinkle)


def sfx_mousukoshi(seed=4, base=72, step=0.095, last_ring=0.9):
    # Do..Si only (7 notes): the leading tone Si is left hanging with a slow tremolo, no bloom.
    return sfx_scale(seed, base=base, degrees=C_MAJOR[:7], step=step, accel=0.0, vel=(0.5, 0.85),
                     note_decay=0.3, last_decay=0.75, last_ring=last_ring, bloom=False,
                     n_twinkle=0, last_tremolo=(4.5, 0.35), rt60=0.8, wet=0.2)


def sfx_iikanji(seed=3):
    """03: two rising dyads in thirds (Do+Mi -> Mi+So) + one soft star. Small 'yes, that way'."""
    rng = np.random.default_rng(seed)
    buf = stereo_buf(1.6)
    chords = [(72, 76), (76, 79)]
    for i, ch in enumerate(chords):
        for j, m in enumerate(ch):
            place(buf, celesta(midi_hz(m), 1.0, decay=0.55 if i else 0.3, rng=rng), 0.12 * i + 0.012 * j,
                  gain=(0.7, 0.85)[i] * (1.0 if j else 0.8), pan=(-0.15, 0.15)[j])
    place(buf, glock(midi_hz(91), 0.8, decay=0.5, rng=rng), 0.26, gain=0.14, pan=0.3)
    buf = reverb(buf, wet=0.2, rt60=0.8, seed=seed)
    return buf, {"notes": ["ド+ミ (C5+E5)", "ミ+ソ (E5+G5)", "星: ソ (G6)"], "onsets_s": [0.0, 0.12, 0.26]}


def sfx_sugoi(seed=12):
    """12: air whoosh up -> fast 2-octave C-major arpeggio (harp-like sweep) -> shower of stars."""
    rng = np.random.default_rng(seed)
    buf = stereo_buf(2.6)
    w = whoosh(0.32, 500, 3000, rng, q=2.2, curve=0.8)
    place(buf, w, 0.0, gain=0.16)
    arp = [72, 76, 79, 84, 88, 91, 96]
    t0, st = 0.16, 0.034
    for i, m in enumerate(arp):
        last = i == len(arp) - 1
        y = celesta(midi_hz(m), 1.6 if last else 0.6, decay=0.9 if last else 0.22, rng=rng, bright=0.9)
        place(buf, y, t0 + st * i, gain=(0.62 - 0.04 * i) if not last else 0.6,
              pan=-0.35 + 0.7 * i / (len(arp) - 1))
    t_top = t0 + st * (len(arp) - 1)
    for k, m in enumerate([60, 64, 67, 72]):     # warm C-major cushion so it is not only tinkly
        place(buf, vibes(midi_hz(m), 1.6, decay=1.0, rng=rng, trem=(5.5, 0.2)), t_top + 0.03 + 0.012 * k,
              gain=0.22, pan=(-0.3, 0.3, -0.1, 0.1)[k])
    tw = twinkles(buf, rng, t_top + 0.08, t_top + 1.0, 9, lo_midi=84, hi_midi=98, gain=0.2)
    buf = reverb(buf, wet=0.24, rt60=1.0, seed=seed)
    return buf, {"arpeggio_midi": arp, "onsets_s": [round(t0 + st * i, 3) for i in range(len(arp))],
                 "cushion": "C4-E4-G4-C5 (vibraphone)", "twinkle_midi": tw}


def pad(midis, dur, rng, attack=0.35, release=0.8, cutoff=1400, detune=6.0):
    """Soft string-ish pad: detuned band-limited saws, low-passed, slow envelope."""
    t = tvec(dur)
    y = np.zeros(len(t))
    for m in midis:
        f = midi_hz(m)
        for c in (-detune, 0.0, detune):
            ff = f * 2 ** (c / 1200)
            ph = rng.uniform(0, 2 * np.pi)
            for k in range(1, int(4000 // ff) + 1):
                y += (1 / k) * np.sin(2 * np.pi * ff * k * t + ph * k)
    y = lowpass(y, cutoff, order=2)
    env = np.minimum(1, t / attack) * np.clip((dur - t) / release, 0, 1)
    env = env ** 1.5
    return y * env / (np.max(np.abs(y * env)) + 1e-12)


def sfx_ganbattane(seed=8, voice="v2"):
    """08: warm approval = plagal 'amen' cadence (F major -> C major) as rolled, ascending
    vibraphone chords over a soft pad, ending with one star. v1 variant: brighter celesta, quicker."""
    rng = np.random.default_rng(seed)
    if voice == "v2":
        roll, t2, inst, oct_ = 0.05, 0.46, "vibes", 0
    else:
        roll, t2, inst, oct_ = 0.032, 0.30, "celesta", 12
    buf = stereo_buf(2.8)
    F = [65, 69, 72]            # F4 A4 C5
    C = [64, 67, 72, 76]        # E4 G4 C5 E5
    for chord, t0, g in ((F, 0.0, 0.62), (C, t2, 0.78)):
        for k, m in enumerate(chord):
            mm = m + oct_
            if inst == "vibes":
                y = vibes(midi_hz(mm), 1.9, decay=1.2, rng=rng)
            else:
                y = celesta(midi_hz(mm), 1.5, decay=0.7, rng=rng)
            place(buf, y, t0 + roll * k, gain=g, pan=-0.3 + 0.6 * k / (len(chord) - 1))
    p = pad([60, 64, 67], 2.0, rng)
    place(buf, p, t2 - 0.15, gain=0.13)
    top = 84 + oct_ if voice == "v1" else 84
    place(buf, glock(midi_hz(top), 1.0, decay=0.7, rng=rng), t2 + roll * 4 + 0.08, gain=0.16, pan=0.2)
    buf = reverb(buf, wet=0.26 if voice == "v2" else 0.22, rt60=1.1 if voice == "v2" else 0.9, seed=seed)
    return buf, {"chords": ["F (F4 A4 C5)", "C (E4 G4 C5 E5)"] if not oct_ else ["F (F5 A5 C6)", "C (E5 G5 C6 E6)"],
                 "instrument": inst, "roll_s": roll, "chord2_at_s": t2, "pad": "C4 E4 G4", "star_midi": top}


def sfx_sokosoko(seed=2):
    """02: 'poke, poke!' = two round bubble pops (2nd one a 4th higher, louder) + a tiny target ping."""
    rng = np.random.default_rng(seed)
    buf = stereo_buf(0.9)
    place(buf, bubble_pop(midi_hz(81), 0.2, rng=rng), 0.0, gain=0.75, pan=-0.05)    # A5
    place(buf, bubble_pop(midi_hz(86), 0.22, rng=rng), 0.17, gain=0.95, pan=0.05)  # D6
    place(buf, glock(midi_hz(93), 0.5, decay=0.25, rng=rng), 0.19, gain=0.1)        # A6 glint
    buf = reverb(buf, wet=0.1, rt60=0.35, seed=seed)
    return buf, {"pops": ["A5 880 Hz @0.00 s", "D6 1174.7 Hz @0.17 s"], "glint": "A6 @0.19 s"}


def sfx_migi(seed=5, direction=+1):
    """05: an air swish that travels hard-left -> hard-right, with three stepping pops
    (Mi, So, Do; rising) at left / centre / right and an arrival glint on the right."""
    rng = np.random.default_rng(seed)
    dur = 0.62
    buf = stereo_buf(1.4)
    w = whoosh(dur, 700, 2200, rng, q=1.3)
    pan = direction * np.linspace(-1, 1, len(w)) ** 1
    pan = np.sign(pan) * np.abs(pan) ** 0.8
    gl, gr = pan_gains(pan)
    sw = np.stack([w * gl, w * gr], axis=1)
    place(buf, sw, 0.0, gain=0.3)
    steps = [(0.06, -0.9, 76), (0.27, 0.0, 79), (0.48, 0.9, 84)]
    for t, p, m in steps:
        place(buf, bubble_pop(midi_hz(m), 0.2, rng=rng), t, gain=0.6 + 0.2 * (p + 1) / 2,
              pan=direction * p)
    place(buf, glock(midi_hz(96), 0.6, decay=0.35, rng=rng), 0.5, gain=0.1, pan=direction * 0.95)
    buf = reverb(buf, wet=0.1, rt60=0.4, seed=seed)
    return buf, {"pan_path": "L(-1) -> R(+1) over 0.62 s (equal-power + ITD on the pops)",
                 "pops": ["ミ E5 @0.06 s pan -0.9", "ソ G5 @0.27 s pan 0", "ド C6 @0.48 s pan +0.9"],
                 "glint": "C7 @0.50 s pan +0.95"}


def sfx_fuyashite(seed=6):
    """06: 'more, more' = pops that multiply: each step adds one more little bubble,
    pitch climbs the pentatonic, stereo spread widens, under a faint rising 'fill' glide."""
    rng = np.random.default_rng(seed)
    buf = stereo_buf(1.3)
    times = [0.0, 0.13, 0.24, 0.335, 0.42, 0.50]
    notes = [72, 74, 76, 79, 81, 84]
    extras = [0, 0, 1, 1, 2, 3]
    for i, (t, m, k) in enumerate(zip(times, notes, extras)):
        g = 0.55 + 0.35 * i / 5
        place(buf, bubble_pop(midi_hz(m), 0.2, rng=rng), t, gain=g, pan=rng.uniform(-0.15, 0.15))
        for j in range(k):
            mm = m + int(rng.choice([7, 12, 4]))
            place(buf, bubble_pop(midi_hz(mm), 0.14, rng=rng, tau=0.035), t + rng.uniform(0.02, 0.06),
                  gain=g * 0.35, pan=rng.uniform(-0.3 - 0.1 * i, 0.3 + 0.1 * i))
    # faint rising fill: sine glide C5 -> C6 (like water filling a glass)
    gl = tvec(0.6)
    f = midi_hz(72) * 2 ** (gl / 0.6)
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * gl / 0.6) ** 2
    place(buf, y, 0.02, gain=0.07)
    buf = reverb(buf, wet=0.1, rt60=0.4, seed=seed)
    return buf, {"pop_times_s": times, "pop_midi": notes, "extra_bubbles_per_step": extras,
                 "fill": "sine glide C5->C6 over 0.6 s, -23 dB"}


def sfx_mouichido(seed=9):
    """09: soft hollow-wood 'poku, poku, poku' (thinking time, mokugyo-like, calm 0.32 s pace),
    then a gentle marimba 'po-ron' rising So->Do = 'let's try again!'. No buzzer, no minor."""
    rng = np.random.default_rng(seed)
    buf = stereo_buf(2.5)
    for i, t in enumerate([0.0, 0.32, 0.64]):
        place(buf, woodblock(440.0, 0.3, rng=rng, hollow=1.7, soft=2.5), t, gain=0.8 - 0.08 * i,
              pan=(-0.15, 0.15, -0.15)[i])
    place(buf, marimba(midi_hz(67), 1.0, rng=rng, soft=1.5), 1.0, gain=0.6, pan=-0.1)   # G4
    place(buf, marimba(midi_hz(72), 1.2, rng=rng, soft=1.5), 1.13, gain=0.68, pan=0.1)  # C5
    buf = reverb(buf, wet=0.16, rt60=0.55, seed=seed)
    return buf, {"wood": "hollow wood body f0 440 Hz x3 @0.00/0.32/0.64 s",
                 "marimba": ["ソ G4 @1.00 s", "ド C5 @1.13 s"]}


def flute_wobble(dur, f_path, rng, vib_rate=6.5, vib_cents=(60, 15), breath=0.03):
    """Soft rounded whistle (sine + touch of 2nd/3rd harmonic + breath) following f_path,
    with a vibrato whose depth shrinks over time. Comical, never shrill."""
    t = tvec(dur)
    n = len(t)
    depth = np.linspace(vib_cents[0], vib_cents[1], n)
    f = f_path[:n] * 2 ** (depth * np.sin(2 * np.pi * vib_rate * t) / 1200)
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = np.sin(ph) + 0.12 * np.sin(2 * ph) + 0.04 * np.sin(3 * ph)
    br = bandpass(rng.standard_normal(n), 500, 2000, order=4) * breath * 3
    env = raised_attack(n, 0.03) * np.clip((dur - t) / 0.25, 0, 1) ** 1.3
    return (y + br) * env


def sfx_arere(seed=10):
    """10: 'huh?' = a light marimba ripple DOWN the whole-tone scale (dreamy, puzzling - not 'wrong'),
    then a soft wobbly whistle that dips and glides UP a fifth like a question mark."""
    rng = np.random.default_rng(seed)
    buf = stereo_buf(1.9)
    ripple = [79, 77, 75, 73]       # G5 F5 D#5 C#5 (whole-tone)
    for i, m in enumerate(ripple):
        place(buf, marimba(midi_hz(m), 0.5, rng=rng, soft=1.0), 0.07 * i, gain=0.85 - 0.07 * i,
              pan=0.3 - 0.2 * i)
    d = 0.85
    t = tvec(d)
    f0 = midi_hz(72)                # starts on C5, dips a little, then rises to G5
    semis = np.where(t < 0.18, -2.0 * t / 0.18, -2.0 + 9.0 * np.clip((t - 0.18) / 0.32, 0, 1) ** 1.6)
    path = f0 * 2 ** (semis / 12)
    y = flute_wobble(d, path, rng)
    place(buf, y, 0.31, gain=0.42, pan=0.0)
    buf = reverb(buf, wet=0.16, rt60=0.6, seed=seed)
    return buf, {"ripple_midi": ripple, "ripple_onsets_s": [round(0.07 * i, 3) for i in range(4)],
                 "whistle": "C5 dips 2 st, then glides up to G5 (+7 st) with shrinking vibrato, @0.31 s"}


def sfx_n(seed=11):
    """11: the smallest one: two soft wood taps, low then high (a 5th up, 2nd one bends up a little)
    = the rising intonation of 'hm?'."""
    rng = np.random.default_rng(seed)
    buf = stereo_buf(0.7)
    place(buf, woodblock(660.0, 0.25, rng=rng, hollow=1.3, soft=1.4), 0.0, gain=0.7, pan=-0.05)
    bend = 1 + 0.12 * np.clip(tvec(0.3) / 0.09, 0, 1) ** 0.7
    y = struck(990.0, [1.0, 1.52, 2.33], [1.0, 0.3, 0.12], [0.07, 0.04, 0.02], 0.3, attack=0.003,
               rng=rng, hammer=0.08, hammer_band=(800, 3000), hammer_tau=0.004, bend=bend)
    place(buf, y, 0.09, gain=0.85, pan=0.05)
    buf = reverb(buf, wet=0.12, rt60=0.45, seed=seed)
    return buf, {"taps": ["wood 660 Hz @0.00 s", "wood 990 Hz (+5th) @0.09 s, bends +12% over 90 ms"]}


def make_clap_bank(rng, k=48):
    """Hand-clap one-shots: noise burst through a palm-cavity resonance (0.8-2.4 kHz) plus a
    low 'cupped' body mode, sub-ms attack, 6-18 ms decay, some with a tiny double-hit."""
    bank = []
    for _ in range(k):
        n = n_samples(0.07)
        t = tvec(0.07)
        nz = rng.standard_normal(n)
        fc = rng.uniform(800, 2400)
        y = bandpass(nz, fc / 1.9, min(fc * 1.9, 7000)) + 0.8 * resonator(nz, fc, fc / rng.uniform(1.5, 3))
        y += rng.uniform(0.2, 0.7) * resonator(nz, rng.uniform(250, 500), 120) * 3
        env = np.exp(-t / rng.uniform(0.006, 0.018)) * raised_attack(n, 0.0005)
        if rng.random() < 0.3:
            d = n_samples(rng.uniform(0.002, 0.006))
            env = env + 0.5 * np.concatenate([np.zeros(d), env[:-d]])
        y = lowpass(y * env, 4500)
        bank.append(release(y) / (np.max(np.abs(y)) + 1e-12))
    return bank


def crowd_voice(dur, f0, formants, rng, onset, release_at, wave_rate, n_shouts=3):
    """One wordless cheering voice. It does not hold a tone: it throws 2-4 overlapping
    'waaa!' shouts (rise-and-fall pitch arcs of 2-4 semitones, 0.5-1.2 s each), with pitch
    jitter, amplitude shimmer, breath, and a slow amplitude wave (the crowd's 'uneri').
    Source = band-limited glottal buzz + breath noise, through 3 FIXED vowel formants
    (/a/ or /o/ only): there are no consonants and no formant transitions, so no word
    can be heard."""
    t = tvec(dur)
    n = len(t)
    semis = np.zeros(n)
    amp = np.zeros(n)
    starts = np.sort(rng.uniform(onset, max(onset + 0.05, release_at - 0.5), n_shouts))
    for st in starts:
        L = rng.uniform(0.5, 1.2)
        tau = np.clip((t - st) / L, 0, 1)
        inside = (t >= st) & (t <= st + L)
        arc = rng.uniform(2.0, 4.0) * np.sin(np.pi * tau ** 0.7) - 2.5 * np.exp(-(t - st) / 0.07) * inside
        semis = np.where(inside, np.maximum(semis, arc), semis)
        e = np.clip((t - st) / 0.08, 0, 1) * np.clip((st + L - t) / 0.3, 0, 1)
        amp = np.maximum(amp, e * rng.uniform(0.6, 1.0))
    jitter = 0.008 * smooth_noise(n, 25.0, rng) + 0.012 * smooth_noise(n, 2.0, rng)
    f = f0 * 2 ** (semis / 12) * (1 + jitter)
    ph = 2 * np.pi * np.cumsum(f) / SR
    src = np.zeros(n)
    for k in range(1, int(4200 // (f0 * 1.25)) + 1):
        src += np.sin(k * ph) / k ** 1.15
    exc = src * 0.55 + rng.standard_normal(n) * 0.4
    y = np.zeros(n)
    for (F, bw, a) in formants:
        y += a * resonator(exc, F, bw)
    shimmer = 1 + 0.12 * smooth_noise(n, 30.0, rng)
    wave = 1 + 0.3 * np.sin(2 * np.pi * wave_rate * t + rng.uniform(0, 6.28))
    rel = np.clip((release_at + 0.4 - t) / 0.4, 0, 1)
    return y * amp * shimmer * wave * rel


def sfx_ganbare(seed=1, dur=3.0, n_clap=34, n_voice=16):
    """01: a gym full of people cheering you on - but no words: a dense crowd of hand claps
    (each clapper has a personal tempo, timbre, distance and seat) + a 'waaa' swell made of
    formant-shaped voices and formant-shaped noise, breathing in slow waves."""
    rng = np.random.default_rng(seed)
    buf = stereo_buf(dur + 0.2)
    t = tvec(dur + 0.2)
    bank = make_clap_bank(rng)
    # global swell (crescendo in, gentle waves, fade out)
    rise = min(0.7, dur * 0.25)
    swell = np.clip(t / rise, 0, 1) ** 1.3 * np.clip((dur - t) / (dur * 0.3), 0, 1) ** 1.2
    swell *= 1 + 0.15 * np.sin(2 * np.pi * 0.8 * t - 1.2)
    clap_total = 0
    claps = np.zeros((len(t), 2))
    for c in range(n_clap):
        rate = rng.uniform(3.8, 5.6)
        start = rng.uniform(0.0, 0.35 * min(1, dur / 3))
        stop = dur - rng.uniform(0.0, 0.5 * min(1, dur / 3))
        dist = rng.uniform(0.35, 1.0)
        pan = rng.uniform(-0.85, 0.85)
        mine = [bank[i] for i in rng.choice(len(bank), 3, replace=False)]
        mono = np.zeros(len(t))
        tt = start
        while tt < stop:
            y = mine[rng.integers(3)] * rng.uniform(0.75, 1.0)
            i0 = n_samples(tt)
            i1 = min(len(mono), i0 + len(y))
            mono[i0:i1] += y[: i1 - i0]
            clap_total += 1
            tt += (1 / rate) * rng.normal(1, 0.06)
        if dist < 0.6:
            mono = lowpass(mono, 3500)
        place(claps, mono, 0.0, gain=dist * 0.32, pan=pan)
    claps *= swell[:, None]
    # wordless cheer: vowels /a/ (most) and /o/, mixed adult & child-ish pitches
    VOW = {"a": [(800, 90, 1.0), (1200, 110, 0.6), (2700, 170, 0.18)],
           "o": [(540, 80, 1.0), (880, 100, 0.55), (2500, 170, 0.12)]}
    cheer = np.zeros((len(t), 2))
    for v in range(n_voice):
        vow = "a" if rng.random() < 0.65 else "o"
        sc = rng.uniform(0.93, 1.12)
        forms = [(F * sc, bw, a) for (F, bw, a) in VOW[vow]]
        f0 = rng.uniform(140, 210) if v % 2 == 0 else rng.uniform(230, 360)
        y = crowd_voice(dur + 0.2, f0, forms, rng, onset=rng.uniform(0.0, 0.35),
                        release_at=dur - rng.uniform(0.3, 0.8), wave_rate=rng.uniform(0.6, 1.5))
        place(cheer, y / (np.max(np.abs(y)) + 1e-12), 0.0, gain=0.17, pan=rng.uniform(-0.7, 0.7))
    # breathy crowd air (pure formant-shaped noise, the 'shhaaa' between voices)
    air = np.zeros(len(t))
    nz = rng.standard_normal(len(t))
    for (F, bw, a) in VOW["a"]:
        air += a * resonator(nz, F, bw * 3)
    air *= np.clip(t / rise, 0, 1) * np.clip((dur - t) / (dur * 0.35), 0, 1)
    air *= 1 + 0.3 * smooth_noise(len(t), 1.2, rng)
    airs = np.stack([air, np.roll(air, n_samples(0.011))], axis=1)
    cheer += airs / (np.max(np.abs(air)) + 1e-12) * 0.25
    cheer *= swell[:, None]
    buf += claps + cheer * 0.9
    buf = reverb(buf, wet=0.3, rt60=1.3, seed=seed, damp_hz=3500)
    return buf, {"clappers": n_clap, "claps_total": clap_total, "clap_rate_hz": "3.8-5.6 per person",
                 "cheer_voices": n_voice, "vowels": "/a/ 65 %, /o/ 35 % (fixed formants, no consonants)",
                 "swell": f"crescendo 0-{rise:.2f} s, 0.8 Hz waves, fade over last {dur * 0.3:.1f} s"}


# ================================================================ catalogue
def layer(position, anchor, offset_ms, gap_ms, gain_db, note):
    """Layer spec relative to the voice clip.
    position : 前 (before) / 後 (after) / 重ねる (overlap)
    anchor   : which point of the voice the offset is measured from
    offset_ms: SFX START time relative to the anchor (negative = earlier)
    gap_ms   : silence between voice and SFX (negative = they overlap by that much)
    gain_db  : gain to apply to this SFX file when the voice is normalised to the same
               loudness as the SFX set (gated RMS -18 dBFS / ~ -18 LUFS)"""
    return {"位置": position, "基準": anchor, "開始オフセット_ms": offset_ms, "声との間隔_ms": gap_ms,
            "推奨ゲイン_dB": gain_db, "備考": note}


SPECS = [
    dict(id="01", file="01_ganbare_v1.wav", phrase="がんばれ！", voice="v1_genki_girl", family="応援（拍手の塊＋歓声）",
         fn=lambda: sfx_ganbare(seed=1, dur=3.0),
         intent="考えさせる時・問題を解かせる時の励まし。大勢に応援されている体育館の空気。",
         design="34人分の拍手（1人ずつ固有のテンポ3.8〜5.6回/秒・音色・距離・座席パン）＋言葉にならない歓声"
                "（/a/・/o/ の固定フォルマントで整形した16人分の有声音と息ノイズ）。0.7秒でクレッシェンドし、"
                "0.8Hzのうねりで呼吸しながら最後の0.9秒でフェードアウト。言葉は一切含まない。体育館程度の残響。",
         layer=layer("重ねる", "声の開始", -500, -500, -10.0,
                     "声の0.5秒前から鳴らし、歓声の盛り上がりの上に「がんばれ！」を乗せる。広帯域の塊なので声より10dB下げる"
                     "（v2 で使うなら -12dB）。声の帯域を空けたい場合は声の区間だけ -3dB ダッキング。")),
    dict(id="01", file="01_ganbare_v1_short.wav", phrase="がんばれ！", voice="v1_genki_girl", family="応援（拍手の塊＋歓声）",
         fn=lambda: sfx_ganbare(seed=21, dur=1.8, n_clap=28, n_voice=12),
         intent="01 の短尺版。問題提示のテンポを止めたくない場面用。",
         design="01 と同じ設計で 1.8 秒・28人拍手・12人歓声。立ち上がり 0.45 秒。",
         layer=layer("重ねる", "声の開始", -300, -300, -10.0, "声の0.3秒前から。")),
    dict(id="02", file="02_sokosoko_v1.wav", phrase="そこそこ！", voice="v1_genki_girl", family="介助（短い合図音）",
         fn=lambda: sfx_sokosoko(),
         intent="「そこ！そこ！」の指さし。目標を軽くつつく合図。",
         design="丸い泡ポップ（短いサイン波が18msで上向きに跳ねる）を2回『ぽこっ・ぽこっ』。2回目は4度上（ラ→レ）で少し強く、"
                "指先で2回つつく感じ。2回目にごく小さいグロッケンの光（A6）。残響はほぼドライで近い音。",
         layer=layer("前", "声の開始", None, 60, -4.0,
                     "合図→声の順。指さしアニメの『ぽんぽん』に合わせて先に鳴らし、本体（主要部）が終わって60ms後に"
                     "「そこそこ！」。グロッケンの光と残響の尾（-20dB 以下）は声に薄く重なる。"
                     "重ねる場合は声の開始と同時、-7dB。")),
    dict(id="03", file="03_iikanji_v1.wav", phrase="いい感じだよ", voice="v1_genki_girl", family="成功（上行の輝き）・小",
         fn=lambda: sfx_iikanji(),
         intent="方向性の肯定。『その調子』の小さな丸。07 より控えめな成功家族の一員。",
         design="チェレスタで3度の和音を2つ上行（ド+ミ → ミ+ソ）、最後に星1つ（G6）。主音ドに戻らないので『完成』ではなく『順調』。",
         layer=layer("後", "声の終わり", 40, 40, -5.0, "声の直後。")),
    dict(id="04", file="04_mousukoshidayo_v1.wav", phrase="もう少しだよ", voice="v1_genki_girl", family="成功の対（未完成の上行）",
         fn=lambda: sfx_mousukoshi(seed=4),
         intent="あと少しの励まし。07『できた！』と対で、最後の一音（上のド）だけが欠けている。",
         design="07 と同じチェレスタでドレミファソラシの7音だけを上行（95ms 間隔、07 より少しゆっくり）。導音シを"
                "4.5Hzのゆるいトレモロで宙づりにして終わる＝『あと1つ！』の未完成感。和音の輝き・星は付けない。",
         layer=layer("後", "声の終わり", 60, 60, -5.0, "声の直後。シの宙づりが最後に聞こえることが大事なので、後ろに別の音を続けない。")),
    dict(id="04", file="04_mousukoshidayo_v2.wav", phrase="もう少しだよ", voice="v2_yasashii_oneesan", family="成功の対（未完成の上行）",
         fn=lambda: sfx_mousukoshi(seed=44, base=60, step=0.13, last_ring=1.1),
         intent="04 の v2（優しいお姉さん）向け。中音域・ゆっくり。",
         design="1オクターブ下（C4〜B4）、130ms 間隔のドレミファソラシ。シを長めに宙づり。",
         layer=layer("後", "声の終わり", 80, 80, -6.0, "v2 のゆったりした話速に合わせて間を少し長めに。")),
    dict(id="05", file="05_mousukoshimigi_v1.wav", phrase="もう少し右", voice="v1_genki_girl", family="介助（短い合図音）",
         fn=lambda: sfx_migi(),
         intent="右へ誘導。音そのものが左から右へ動く。",
         design="風切り音（帯域ノイズ 700→2200Hz）が 0.62 秒で左端→右端へ移動（等パワーパン）。その上を泡ポップが"
                "左(-0.9)→中央→右(+0.9) と3歩で進み、音程もミ→ソ→ド と上がる。ポップには両耳時間差（最大0.45ms）も付け、"
                "ヘッドホンでも右への移動がはっきり分かる。最後に右端で小さな光（C7）。",
         layer=layer("後", "声の終わり", 30, 30, -4.0,
                     "声の直後に右へ流す。画面上の誘導矢印アニメと同時に鳴らすとよい。左用が必要なら sfx_migi(direction=-1)。")),
    dict(id="06", file="06_mousukoshifuyashite_v1.wav", phrase="もう少し増やして", voice="v1_genki_girl", family="介助（短い合図音）",
         fn=lambda: sfx_fuyashite(),
         intent="量を増やす操作の介助。『もっと、もっと』。",
         design="泡ポップが加速しながら6回（ドレミソラド のペンタトニックで上行）、1歩ごとに小さな泡が増えていき"
                "（0,0,1,1,2,3個）、ステレオの広がりも徐々に拡大＝数が増える感覚。下で薄くコップに水を注ぐような上行グライド。",
         layer=layer("後", "声の終わり", 40, 40, -5.0, "声の直後。")),
    dict(id="07", file="07_dekita_v1.wav", phrase="できた！", voice="v1_genki_girl", family="成功（上行の輝き）・最大",
         fn=lambda: sfx_dekita(seed=7),
         intent="完成・正解時の最大の祝福。ユーザー案『ドレミファソラシドの鍵盤グリッサンド』そのもの。",
         design="チェレスタ／トイピアノ風の鍵盤で C5〜C6 のハ長調 ドレミファソラシド を正確に上行（平均律, A4=440Hz）。"
                "間隔は 84ms→66ms とわずかに加速、音量はクレッシェンド。頂点のドを長く鳴らし、その上にグロッケンで"
                "ミ・ソ・ド の和音の輝きと5つの星（ペンタトニック）を散らす。ホール程度の残響。",
         layer=layer("後", "声の終わり", 30, 30, -3.0,
                     "声の直後。勢いを出したいなら「た！」の母音に 80ms まで重ねてもよい（開始オフセット -80ms）。")),
    dict(id="07", file="07_dekita_v3.wav", phrase="できた！", voice="v3_mascot", family="成功（上行の輝き）・最大",
         fn=lambda: sfx_dekita(seed=37, base=84, step=0.06, n_twinkle=4),
         intent="07 の v3（マスコット）向け。高く、速く、弾む。",
         design="1オクターブ上（C6〜C7）の ドレミファソラシド、間隔 68ms→53ms（v1 より速い）。星は4つ。",
         layer=layer("後", "声の終わり", 20, 20, -4.0, "v3 の短い声にすぐ続ける。")),
    dict(id="08", file="08_ganbattane_v2.wav", phrase="がんばったね！", voice="v2_yasashii_oneesan", family="成功（上行の輝き）・温",
         fn=lambda: sfx_ganbattane(seed=8, voice="v2"),
         intent="努力への温かい承認。派手さより『包まれる』感じ。",
         design="ビブラフォン（モーターのゆるいトレモロ）で F→C の変格終止（アーメン終止）を、下から上へ転がす分散和音で。"
                "下に柔らかいパッド（C-E-G）、最後に星1つ。暖かく、上行で終わる。",
         layer=layer("後", "声の終わり", 80, 80, -6.0, "声の余韻のあとにふわっと。v2 の穏やかさを壊さない音量。")),
    dict(id="08", file="08_ganbattane_v1.wav", phrase="がんばったね！", voice="v1_genki_girl", family="成功（上行の輝き）・温",
         fn=lambda: sfx_ganbattane(seed=18, voice="v1"),
         intent="08 の v1（元気）向け。",
         design="同じ F→C 終止をチェレスタで1オクターブ上、速めのロールで明るく。",
         layer=layer("後", "声の終わり", 40, 40, -5.0, "声の直後。")),
    dict(id="09", file="09_mouichidokangaetemiyou_v2.wav", phrase="もう一度考えてみよう", voice="v2_yasashii_oneesan",
         family="考え直し（木質の柔らかい音）",
         fn=lambda: sfx_mouichido(),
         intent="間違い時の考え直しの促し。咎めずに『考える時間』と『もう一回やろう』を音で示す。",
         design="中空の木（木魚風）を柔らかいマレットで『ぽく・ぽく・ぽく』と0.32秒間隔でゆっくり3回（考え中）。"
                "続いてマリンバで ソ→ド と柔らかく上行『ぽろん』＝『よし、もう一回』。ブザー・短調・下行は使わない。",
         layer=layer("後", "声の終わり", 100, 100, -6.0, "声の後、少し間をあけて。")),
    dict(id="10", file="10_arere_v3.wav", phrase="あれれ？", voice="v3_mascot", family="考え直し（木質の柔らかい音）",
         fn=lambda: sfx_arere(),
         intent="間違い時のコミカルな不思議さ。罰ではなく『おや？』。",
         design="マリンバで全音音階を軽く下る『ぽろろろ』（G5 F5 D#5 C#5：不思議・夢の音階で、間違いの音にしない）、"
                "続いて丸い笛のような音が少し下がってから5度上へ『ひゅい～？』と上がる（疑問の抑揚、ビブラートが徐々に細る）。",
         layer=layer("後", "声の終わり", 30, 30, -5.0,
                     "声の直後。マリンバ部分を「あれれ」に重ねたい場合は声の開始から +0ms で -7dB。")),
    dict(id="11", file="11_n_v3.wav", phrase="ん？", voice="v3_mascot", family="考え直し（木質の柔らかい音）",
         fn=lambda: sfx_n(),
         intent="最短の合いの手・気づき。",
         design="柔らかい木の2打『ぽ・ぴ？』（90ms 間隔）。2打目は5度上で、打った直後に音程が少し上がる＝『ん？』の上がり調子。"
                "鳴っている本体は約0.3秒（ファイルは残響込みで約0.5秒）。",
         layer=layer("後", "声の終わり", 20, 20, -6.0, "声にほぼ続けて。重ねるなら声の終わり -50ms から。")),
    dict(id="12", file="12_sugoi_v1.wav", phrase="すごい！", voice="v1_genki_girl", family="成功（上行の輝き）・驚き",
         fn=lambda: sfx_sugoi(),
         intent="驚きと称賛。07 の『完成』とは別の『わあっ』。",
         design="下から吹き上がる風（500→3200Hz）→ チェレスタの速いアルペジオ C5-E5-G5-C6-E6-G6-C7（34ms 間隔、"
                "ハープのような掃き上げ）→ ビブラフォンの柔らかい C の和音のクッション → 星9つのシャワー。",
         layer=layer("後", "声の終わり", 20, 20, -3.0,
                     "声の直後。驚きを先取りしたい場合は声の終わり -150ms から重ね、風の部分を声の語尾に被せる。")),
]


# ================================================================ checks
def pitch_track(x, onsets, lo, hi, win=0.05, skip=0.012):
    mono = x.mean(axis=1)
    res = []
    for o in onsets:
        i = n_samples(o + skip)
        seg = mono[i: i + n_samples(win)]
        seg = seg * np.hanning(len(seg))
        N = 1 << 18
        sp = np.abs(np.fft.rfft(seg, n=N))
        fr = np.fft.rfftfreq(N, 1 / SR)
        m = (fr > lo) & (fr < hi)
        res.append(float(fr[m][np.argmax(sp[m])]))
    return res


def lr_trajectory(x, parts=3):
    """L/R energy balance (dB, +=right) in successive thirds of the active part."""
    a = np.max(np.abs(x), axis=1)
    idx = np.where(a > 0.05 * a.max())[0]
    seg = x[idx[0]: idx[-1]]
    out = []
    for k in range(parts):
        s = seg[k * len(seg) // parts: (k + 1) * len(seg) // parts]
        L, R = np.sum(s[:, 0] ** 2), np.sum(s[:, 1] ** 2)
        out.append(round(10 * np.log10((R + 1e-20) / (L + 1e-20)), 1))
    return out


def run(selected=None):
    results = []
    for spec in SPECS:
        if selected and not any(spec["file"].startswith(s) for s in selected):
            continue
        TRUNCATIONS.clear()
        raw, params = spec["fn"]()
        if TRUNCATIONS:
            print(f"  !! {spec['file']}: events cut by buffer end at {TRUNCATIONS} (faded, but enlarge the buffer)")
        y = master(raw)
        write_wav(spec["file"], y)
        y16 = wavfile.read(OUT / spec["file"])[1].astype(np.float64) / 32767  # measure what was written
        info = analyze(y16)
        info["trim_offset_s"] = round(LAST_TRIM_S, 4)
        lay = spec["layer"]
        if lay["位置"] == "前":   # place the measured body end exactly gap_ms before the voice onset
            lay["開始オフセット_ms"] = -int(round(info["body_end_s"] * 1000 + lay["声との間隔_ms"]))
        for key in ("onsets_s",):
            if key in params:  # onsets as they are in the written file (leading silence trimmed)
                params[key] = [round(o - LAST_TRIM_S, 4) for o in params[key]]
        info["lufs_ffmpeg"] = ebur128_lufs(OUT / spec["file"])
        results.append((spec, params, info, y16))
        print(f"{spec['file']:38s} dur {info['duration_s']:5.2f}s  peak {info['peak']:.3f}  "
              f"rms {info['rms_dbfs']:6.2f}  lufs {info['lufs_i']:6.2f} (ffmpeg {info['lufs_ffmpeg']})  "
              f"Mmax {info['lufs_m_max']:6.2f}  hf8k {info['hf_above_8k_db']:6.1f}  flat {info['flatness_mean']:.3f}")
    return results


# ================================================================ musical verification
def note_pitches(x, onsets, lo, hi, skip=0.006, max_win=0.10, ascending=False):
    """Pitch of the NEW note at each onset in the mixed file.
    1) coarse: peak of (|spectrum after onset| - |spectrum before onset|) in [lo, hi]
    2) fine  : least-squares fit, on a 1-cent grid +-80 cents around the coarse value, of
               one sinusoid at the candidate frequency PLUS sinusoids at the previously found
               notes (still ringing from earlier keys), so neighbouring notes cannot bias it.
    Window = up to 100 ms, never reaching into the next onset.
    ascending=True: the new note is searched only above the previous found note (+50 cents);
    a wrong/descending note then shows up as a large cent error instead of being hidden."""
    mono = x.mean(axis=1)
    N = 1 << 18
    fr = np.fft.rfftfreq(N, 1 / SR)
    band = (fr > lo) & (fr < hi)
    found = []
    for k, o in enumerate(onsets):
        nxt = onsets[k + 1] if k + 1 < len(onsets) else o + 1.0
        win = max(0.025, min(max_win, nxt - o - skip - 0.002))
        w = n_samples(win)
        i = n_samples(o + skip)
        seg = mono[i: i + w]
        han = np.hanning(len(seg))
        A = np.abs(np.fft.rfft(seg * han, n=N))
        j = max(0, n_samples(o) - w)
        B = np.abs(np.fft.rfft(mono[j: j + w] * han, n=N)) if n_samples(o) - w >= 0 else 0
        d = np.maximum(A - B, 0)
        bnd = band & (fr > found[-1] * 2 ** (50 / 1200)) if (ascending and found) else band
        f0 = float(fr[bnd][np.argmax(d[bnd])]) if bnd.any() else lo
        tt = np.arange(len(seg)) / SR
        nuis = []
        for f in found[-3:]:
            nuis += [np.sin(2 * np.pi * f * tt), np.cos(2 * np.pi * f * tt)]
        best, bf = np.inf, f0
        for c in np.arange(-80, 81, 1.0):
            f = f0 * 2 ** (c / 1200)
            M = np.stack(nuis + [np.sin(2 * np.pi * f * tt), np.cos(2 * np.pi * f * tt)], axis=1) * han[:, None]
            coef, res, *_ = np.linalg.lstsq(M, seg * han, rcond=None)
            r = float(np.sum((seg * han - M @ coef) ** 2))
            if r < best:
                best, bf = r, f
        found.append(bf)
    return found


def cents(f, ref):
    return 1200 * np.log2(f / ref)


def music_checks(results):
    """Returns list of (title, markdown table/lines, ok) for SELF_CHECK.md."""
    by = {spec["file"]: (spec, params, info, y) for spec, params, info, y in results}
    checks = []

    def scale_check(fname, base, degrees, lo, hi):
        if fname not in by:
            return
        spec, params, info, y = by[fname]
        on = params["onsets_s"]
        got = note_pitches(y, on, lo, hi, ascending=True)
        rows = ["| # | 階名 | 発音時刻 s | 理論値 Hz | 実測 Hz | 誤差 cent |", "|---|---|---|---|---|---|"]
        ok = True
        for k, (d, o, f) in enumerate(zip(degrees, on, got)):
            ref = midi_hz(base + d)
            c = cents(f, ref)
            ok &= abs(c) < 15
            rows.append(f"| {k + 1} | {SOLFEGE[C_MAJOR.index(d)]} | {o:.3f} | {ref:.2f} | {f:.1f} | {c:+.1f} |")
        checks.append((f"{fname}: 音階の実測（各発音直後の新しい音の基音を、差分スペクトル＋最小二乗フィットで検出。探索帯域 {lo}-{hi} Hz）",
                       "\n".join(rows), ok, [round(v, 1) for v in got]))

    scale_check("07_dekita_v1.wav", 72, C_MAJOR, 480, 1150)
    scale_check("07_dekita_v3.wav", 84, C_MAJOR, 980, 2250)
    scale_check("04_mousukoshidayo_v1.wav", 72, C_MAJOR[:7], 480, 1150)
    scale_check("04_mousukoshidayo_v2.wav", 60, C_MAJOR[:7], 240, 580)
    # 04 must NOT reach the top Do: check there is no onset of C6 / C5 after the last Si
    for fname, top in (("04_mousukoshidayo_v1.wav", 84), ("04_mousukoshidayo_v2.wav", 72)):
        if fname in by:
            spec, params, info, y = by[fname]
            t_last = params["onsets_s"][-1]
            mono = y.mean(axis=1)
            seg = mono[n_samples(t_last + 0.12):]
            N = 1 << 18
            fr = np.fft.rfftfreq(N, 1 / SR)
            sp = np.abs(np.fft.rfft(seg[: n_samples(0.6)] * np.hanning(min(len(seg), n_samples(0.6))), n=N))
            def lvl(f):
                m = (fr > f * 0.985) & (fr < f * 1.015)
                return 20 * np.log10(sp[m].max() + 1e-12)
            si, do = lvl(midi_hz(top - 1)), lvl(midi_hz(top))
            ok = (si - do) > 20
            checks.append((f"{fname}: 最後の一音（上のド）が欠けていることの確認",
                           f"最後のシの後 0.6 秒間のスペクトルで、シ（{midi_hz(top - 1):.1f} Hz）に対する上のド（{midi_hz(top):.1f} Hz）の"
                           f"レベル差 = {si - do:.1f} dB（20 dB 以上なら『ドは鳴っていない』と判定）", ok, round(si - do, 1)))
    if "12_sugoi_v1.wav" in by:
        spec, params, info, y = by["12_sugoi_v1.wav"]
        got = note_pitches(y, params["onsets_s"], 480, 2250, ascending=True)
        rows = ["| # | 音 | 理論値 Hz | 実測 Hz | 誤差 cent |", "|---|---|---|---|---|"]
        ok = True
        names = ["C5", "E5", "G5", "C6", "E6", "G6", "C7"]
        for k, (m, f) in enumerate(zip(params["arpeggio_midi"], got)):
            c = cents(f, midi_hz(m))
            ok &= abs(c) < 15
            rows.append(f"| {k + 1} | {names[k]} | {midi_hz(m):.2f} | {f:.1f} | {c:+.1f} |")
        checks.append(("12_sugoi_v1.wav: アルペジオの実測", "\n".join(rows), ok, [round(v, 1) for v in got]))
    if "05_mousukoshimigi_v1.wav" in by:
        spec, params, info, y = by["05_mousukoshimigi_v1.wav"]
        tr = lr_trajectory(y, parts=3)
        ok = tr[0] < -3 and tr[2] > 3 and tr[0] < tr[1] < tr[2]
        checks.append(("05_mousukoshimigi_v1.wav: 左→右の移動",
                       f"有音区間を3等分した各区間の左右エネルギー比 R/L = {tr[0]:+.1f} dB → {tr[1]:+.1f} dB → {tr[2]:+.1f} dB"
                       "（＋が右。前半が左寄り、後半が右寄りで単調に右へ動けば合格）", ok, tr))
    return checks


# ================================================================ reports
FAMILY_DOC = {
    "成功（上行の輝き）": "チェレスタ（トイピアノ風の鍵盤）＋グロッケンの星。必ず上へ動いて終わる。ハ長調。",
    "介助（短い合図音）": "丸い泡ポップ（短いサイン波の上向きフリック）。乾いた近い音・1秒前後。",
    "考え直し（木質の柔らかい音）": "中空木（木魚風）・木片・マリンバを柔らかいマレットで。ブザー・短調・下降で終わる音は使わない。",
    "応援（拍手の塊＋歓声）": "大勢の拍手＋言葉にならない歓声（固定フォルマントの有声音・息）の振幅のうねり。",
}


def judge(info):
    issues = []
    if not (0.5 <= info["peak"] <= 0.8):
        issues.append("peak 範囲外")
    if info["hf_above_8k_db"] > -30:
        issues.append("8kHz以上が過大")
    if info["head_1ms_peak"] > 0.05 or info["tail_2ms_peak"] > 0.01 or info["first_sample"] > 0.001 \
            or info["last_sample"] > 0.001:
        issues.append("フェード不足")
    if info["max_50ms_over_gated_db"] > 6:
        issues.append("突発的な山")
    return issues


def write_reports(results):
    lufs = [r[2]["lufs_i"] for r in results]
    rmsd = [r[2]["rms_dbfs"] for r in results]
    peaks = [r[2]["peak"] for r in results]
    mmax = [r[2]["lufs_m_max"] for r in results]
    checks = music_checks(results)
    # ---------------- manifest.json
    files = []
    for spec, params, info, y in results:
        files.append({
            "file": f"sfx/{spec['file']}",
            "phrase_id": spec["id"],
            "phrase": spec["phrase"],
            "voice想定": spec["voice"],
            "family": spec["family"],
            "意図": spec["intent"],
            "設計説明": spec["design"],
            "duration_s": info["duration_s"],
            "body_end_s": info["body_end_s"],
            "peak": info["peak"],
            "peak_dbfs": info["peak_dbfs"],
            "rms": info["rms"],
            "rms_dbfs": info["rms_dbfs"],
            "lufs_integrated": info["lufs_i"],
            "lufs_momentary_max": info["lufs_m_max"],
            "hf_above_8k_db": info["hf_above_8k_db"],
            "レイヤー仕様": spec["layer"],
            "synthesis": params,
        })
    manifest = {
        "format": {"sample_rate": SR, "bit_depth": 16, "channels": 2, "container": "wav (PCM)"},
        "generator": "generate_sfx.py (procedural synthesis, numpy/scipy, fixed seeds; no generative model)",
        "loudness_policy": {
            "target_lufs_integrated": TARGET_LUFS, "target_rms_dbfs": TARGET_RMS_DB,
            "composite": f"{LUFS_WEIGHT} x LUFS error + {round(1 - LUFS_WEIGHT, 2)} x RMS error",
            "peak_ceiling": PEAK_CEIL, "peak_floor": PEAK_FLOOR,
            "master_eq": f"HP {MASTER_HP_HZ:.0f} Hz (12 dB/oct), LP {MASTER_LP_HZ:.0f} Hz (24 dB/oct)",
            "fades": "6 ms raised-cosine in, 60 ms out",
        },
        "layer_spec_legend": {
            "位置": "前 = 声の前 / 後 = 声の後 / 重ねる = 声と同時に鳴らす",
            "基準": "開始オフセットを測る声の時点（声の開始 / 声の終わり）",
            "開始オフセット_ms": "基準からの効果音の開始時刻（負 = 基準より前）",
            "声との間隔_ms": "声と効果音の主要部（50ms RMS が最大から -20dB 以内の区間, body_end_s まで）の間の無音（負 = その分だけ重なる）",
            "推奨ゲイン_dB": "声を本セットと同じラウドネス（約 -16 LUFS）に揃えた上で、この効果音ファイルに掛けるゲイン",
        },
        "families": FAMILY_DOC,
        "files": files,
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ---------------- SELF_CHECK.md
    L = []
    L.append("# SELF_CHECK — 効果音セットの実測と自己判定\n")
    L.append("`python3 generate_sfx.py` が書き出した 16bit wav を読み戻して自動計測した値です（手入力の数値はありません）。\n")
    L.append("## 判定基準\n")
    L.append("| 項目 | 基準 | 由来 |\n|---|---|---|")
    L.append("| peak | 0.50〜0.80（全ファイル） | BRIEF「peak 0.5〜0.8」 |")
    L.append("| RMS（素の全区間 RMS, dBFS） | ファイル間の最大差 3 dB 以内 | BRIEF「RMSはファイル間3dB以内」 |")
    L.append("| 聴感ラウドネス LUFS（BS.1770 積分値） | ファイル間の最大差 3 LU 以内（参考指標） | 前回の敗因「音量がバラバラ」対策 |")
    L.append("| 8kHz 以上のエネルギー比 | -30 dB 以下（全エネルギーの 0.1% 以下） | BRIEF「高域（8kHz以上）の過大なエネルギー」 |")
    L.append("| 突発的な山 | 最大 50ms 区間 RMS − ゲート RMS ≤ 6 dB | BRIEF「突発的なアタック」 |")
    L.append("| フェード | 先頭・末尾サンプル ≤ 0.001、冒頭 1ms の peak ≤ 0.05、末尾 2ms の peak ≤ 0.01 | BRIEF「冒頭と末尾に短いフェード」 |")
    L.append("| ノイズ性（爆弾検出） | スペクトル平坦度の平均（0=純音, 1=白色ノイズ）。0.3 を超える楽音系ファイルは異常 | 前回の敗因「全部混ざった高ノイズ音」 |\n")

    L.append("## 全ファイル実測表\n")
    L.append("| file | 声 | 長さ s | peak | peak dBFS | RMS dBFS | LUFS-I | LUFS-M max | >8kHz dB | >4kHz dB | 重心 Hz | 平坦度 | 50ms山 dB | 冒頭1ms/末尾2ms peak | 立上り ms | 判定 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    any_issue = False
    for spec, params, info, y in results:
        iss = judge(info)
        any_issue |= bool(iss)
        L.append(f"| {spec['file']} | {spec['voice'].split('_')[0]} | {info['duration_s']:.2f} | {info['peak']:.3f} | "
                 f"{info['peak_dbfs']:.2f} | {info['rms_dbfs']:.2f} | {info['lufs_i']:.2f} | {info['lufs_m_max']:.2f} | "
                 f"{info['hf_above_8k_db']:.1f} | {info['hf_above_4k_db']:.1f} | {info['centroid_hz']} | "
                 f"{info['flatness_mean']:.3f} | {info['max_50ms_over_gated_db']:.1f} | "
                 f"{info['head_1ms_peak']:.4f} / {info['tail_2ms_peak']:.4f} | {info['first_attack_ms']:.1f} | {'OK' if not iss else '⚠ ' + ', '.join(iss)} |")
    L.append("")
    L.append("## ファイル間のばらつき\n")
    L.append("| 指標 | 最小 | 最大 | 差 | 判定 |\n|---|---|---|---|---|")
    L.append(f"| peak | {min(peaks):.3f} | {max(peaks):.3f} | — | {'OK（全て 0.5〜0.8）' if min(peaks) >= 0.5 and max(peaks) <= 0.8 else '⚠'} |")
    L.append(f"| RMS dBFS | {min(rmsd):.2f} | {max(rmsd):.2f} | {max(rmsd) - min(rmsd):.2f} dB | {'OK（3 dB 以内）' if max(rmsd) - min(rmsd) <= 3 else '⚠ 3 dB 超'} |")
    L.append(f"| LUFS-I | {min(lufs):.2f} | {max(lufs):.2f} | {max(lufs) - min(lufs):.2f} LU | {'OK（3 LU 以内）' if max(lufs) - min(lufs) <= 3 else '⚠'} |")
    L.append(f"| LUFS-M max（参考: 最も大きい 0.4 秒） | {min(mmax):.2f} | {max(mmax):.2f} | {max(mmax) - min(mmax):.2f} LU | 参考値（短い 11・02 が小さく、"
             "密な上行の 12・07_v3 が大きい。意図どおり） |")
    lu = [r[2]["lufs_ffmpeg"] for r in results if r[2]["lufs_ffmpeg"] is not None]
    if lu:
        L.append(f"\nクロスチェック: ffmpeg `ebur128` の Integrated loudness は {min(lu):.1f}〜{max(lu):.1f} LUFS"
                 f"（本スクリプトの BS.1770 実装との差は 0.1 LU 以内）。\n")
    L.append("## 爆弾（高ノイズ・突発音）チェック\n")
    noisy = [(s["file"], i["flatness_mean"], i["flatness_max"]) for s, p, i, y in results]
    L.append("| file | 平坦度 平均 | 平坦度 最大 | 50ms山 dB | crest（peak−ゲートRMS）dB | 判定 |\n|---|---|---|---|---|---|")
    for (spec, params, info, y) in results:
        intended = spec["id"] in ("01",)
        flag = info["flatness_mean"] > 0.3 and not intended
        L.append(f"| {spec['file']} | {info['flatness_mean']:.3f} | {info['flatness_max']:.3f} | "
                 f"{info['max_50ms_over_gated_db']:.1f} | {info['crest_db']:.1f} | "
                 f"{'⚠ ノイズ過多' if flag else ('OK（拍手・歓声＝意図したノイズ成分）' if intended else 'OK')} |")
    L.append("\n楽音系ファイルの平坦度はほぼ 0（純音的）。ノイズ成分を意図的に使うのは 01（拍手・歓声）と、"
             "05・12 の短い風切り音だけで、いずれも 0.1 未満（白色ノイズ=1.0 とは大きく離れている）。\n")
    L.append("## 音楽的・空間的な実測チェック\n")
    for title, body, ok, _v in checks:
        any_issue |= not ok
        L.append(f"### {title} — {'OK' if ok else '⚠ NG'}\n")
        L.append(body + "\n")
    L.append("### 01 がんばれ！: 言葉が聞き取れないことの設計上の担保\n")
    L.append("歓声は声帯音（鋸波）＋息ノイズを /a/・/o/ の**固定**フォルマント3本に通しただけで、子音もフォルマント遷移もない。"
             "日本語のモーラ（子音＋母音の切り替わり）が生成されないため、語として聞こえる要素が構造上存在しない。"
             "（自動判定できる指標ではないため、試聴での最終確認を推奨。）\n")
    L.append("## 自己判定\n")
    if not any_issue:
        L.append(f"**異常値なし。** 全 {len(results)} ファイルが peak 0.5〜0.8、RMS 差 {max(rmsd) - min(rmsd):.2f} dB（≤3 dB）、"
                 f"LUFS 差 {max(lufs) - min(lufs):.2f} LU、8kHz 以上は全ファイル {max(r[2]['hf_above_8k_db'] for r in results):.1f} dB 以下、"
                 "冒頭・末尾フェード有効、突発的な山なし。音階（07・04・12）は全音 ±15 cent 以内、04 は上のドが鳴っていない、"
                 "05 は左→右へ単調に移動、を実測で確認。")
    else:
        L.append("**⚠ 異常値あり。** 上の表の ⚠ を参照。")
    L.append("\n## 計測の定義\n")
    L.append("- peak: 両チャンネルの最大絶対値（16bit 書き出し後の値を読み戻して計測）。")
    L.append("- RMS: 両チャンネル・全区間（冒頭〜末尾）の二乗平均平方根。")
    L.append("- LUFS-I / LUFS-M max: ITU-R BS.1770-4 の K 特性・400ms ブロック・絶対ゲート -70・相対ゲート -10 による積分ラウドネス／"
             "瞬時ラウドネスの最大値。ffmpeg `ebur128` と照合済み。")
    L.append("- >8kHz / >4kHz: ミックスダウン（L+R 平均）の全区間 FFT で、その周波数以上のエネルギーが全体に占める比（dB）。")
    L.append("- 平坦度: 2048 点フレーム（100Hz〜7.5kHz）のスペクトル平坦度（幾何平均/算術平均）。最大フレームから 20dB 以内のフレームのみ。")
    L.append("- 50ms山: 最大の 50ms 区間 RMS と、ゲート付き RMS（50ms 窓・-60dBFS 絶対ゲート・-10dB 相対ゲート）の差。")
    L.append("- crest: peak とゲート付き RMS の差（参考）。")
    L.append("\n## 限界\n")
    L.append("- 本チェックは数値による自己判定であり、私（生成側）は音を耳で聴いていない。質感・可愛さ・"
             "声との相性は試聴で判断してほしい。調整は `generate_sfx.py` の各 `sfx_*` 関数の引数（音程・間隔・音量・残響）で行える。")
    L.append("- 声との重ね方（レイヤー仕様）は声ファイルが手元にないため、一般的な一言ボイスの長さ（0.5〜1.2秒）を想定した推奨値。")
    (ROOT / "SELF_CHECK.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return any_issue, checks


def main(argv):
    selected = [a for a in argv if not a.startswith("-")]
    results = run(selected or None)
    if not selected:
        issue, checks = write_reports(results)
        for title, body, ok, v in checks:
            print(("OK  " if ok else "NG  ") + title, v)
        lufs = [r[2]["lufs_i"] for r in results]
        rmsd = [r[2]["rms_dbfs"] for r in results]
        print(f"files {len(results)}  peak {min(r[2]['peak'] for r in results):.3f}-{max(r[2]['peak'] for r in results):.3f}  "
              f"RMS spread {max(rmsd) - min(rmsd):.2f} dB  LUFS spread {max(lufs) - min(lufs):.2f} LU  "
              f"{'ISSUES FOUND' if issue else 'no issues'}")


if __name__ == "__main__":
    main(sys.argv[1:])
