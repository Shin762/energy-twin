# energy-twin

A small digital twin of a robot that patrols a town while managing its battery, built step by step while learning Python, image recognition, simulation and reinforcement learning. The town map comes from real aerial photos; the "real" robot is a separate simulated one.

電池の残量を管理しながら街を巡回するロボットのデジタルツインを、Python・画像認識・シミュレーション・強化学習を学びながら自作していくリポジトリです。街の地図は航空写真から作ります。「実機」は、ツインとは別に作る仮想のロボットです。

> All data in this repository is synthetic or from public sources. No proprietary data is used.
> このリポジトリのデータはすべてダミーまたは公開情報です。

## Roadmap

| Phase | Period | Goal |
|---|---|---|
| 0 (done) | 2026-12 | Python basics → a trained agent reaches its goal on a grid map made from an aerial photo |
| 1 | 2027-01 | Detect buildings in aerial photos (PyTorch), compared with a brightness rule |
| 1 | 2027-02 → 2027-03 | Turn the detected buildings into a town map and drive a battery-powered robot in it; measure how detection errors change collisions and unreachable goals |
| 2 | 2027-04 → 2027-05 | Calibrate the twin against a virtual "real" robot: estimate wheel slip and the actual battery capacity from noisy driving logs |
| Demo | 2027-06 | Run one trained model in the cloud as a public demo |
| 3 | 2027-06 → 2027-11 | End-to-end driving from sensor values with a safety layer; compare hand-written rules, an agent trained on the uncalibrated twin, and one trained on the calibrated twin |
| Later | TBD | Explore physics simulators and physical AI |

## Layout

```
exercises/   # weekly exercises; tests live next to the code
log/         # weekly learning log
docs/        # design notes and plans
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
