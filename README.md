# energy-twin

A small digital twin of an on-site energy system (cogeneration + battery + demand), built step by step while learning Python, image recognition, reinforcement learning and end-to-end control.

コジェネ・蓄電池・電力需要からなる小さなエネルギーシステムのデジタルツインを、Python・画像認識・強化学習・E2E 制御を学びながら自作していくリポジトリです。

> All data in this repository is synthetic or from public sources. No proprietary data is used.
> このリポジトリのデータはすべてダミーまたは公開情報です。

## Roadmap

| Phase | Period | Goal |
|---|---|---|
| 1 | 2026-12 → 2027-03 | Python basics → image recognition on aerial photos (PyTorch) → minimal battery twin → train an RL agent and compare it with rule-based control |
| 2 | 2027-04 → 2027-05 | Build a virtual device with battery degradation and sensor noise; detect the gap and calibrate the twin to it |
| 3 | 2027-06 → 2027-11 | End-to-end control from sensor values, trained in the twin and tested on the virtual device, with a rule-based safety layer |
| 4 | 2027-12 → | Physics simulators / physical AI |

Details (Japanese): [docs/spec.md](docs/spec.md)

## Layout

```
exercises/   # Phase 1 practice problems (week by week)
src/         # the twin itself (from 2027-02)
tests/       # pytest
docs/        # project spec (Japanese)
log/         # weekly learning log
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
