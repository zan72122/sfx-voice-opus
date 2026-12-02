# sfx-voice-opus
Daily game by Muse + Opus (auto-deployed)

## 一言ボイス用 効果音セット

VOICE_INFO.md の12フレーズに載せる効果音を、numpy/scipy の手続き的合成で作ったものです（生成AIモデルは不使用）。

| パス | 内容 |
|---|---|
| `sfx/*.wav` | 効果音 16 本（12フレーズ＋声種別の変種）。44.1kHz / 16bit / ステレオ |
| `manifest.json` | 各ファイルのフレーズ・想定声・意図・設計説明・実測値・レイヤー仕様（声の前/後/重ねる・間隔・推奨ゲイン） |
| `generate_sfx.py` | 全ファイルを再生成する決定論的スクリプト（seed 固定） |
| `SELF_CHECK.md` | 全ファイルの peak / RMS / LUFS / 高域エネルギー等の実測表と自己判定 |
| `PROGRESS.md` | 作業経過 |

再生成:

```bash
pip install numpy scipy
python3 generate_sfx.py          # 全ファイル + manifest.json + SELF_CHECK.md
python3 generate_sfx.py 07 12    # 07・12 だけ作り直す
```
