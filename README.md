# space-vlm-lightcurve

**Live demo:** https://playful-toffee-4208d5.netlify.app/

**SpaceVLM** is a Vision-Language Model that ingests NASA TESS / Kepler stellar
light curves and emits natural-language descriptions of what it sees
("Anomaly detected... sharp transit suggesting an exoplanet").

It pairs a 1-D CNN signal encoder with a frozen GPT-2 decoder via a small linear
projection bridge — the same recipe LLaVA-style VLMs use for images, adapted to
1-D time-series.

## Features

- **End-to-end pipeline** — fetches light curves from MAST via `lightkurve`,
  normalizes, chunks, and labels synthetically.
- **Configurable training** — full CLI plus JSON config (`--config`,
  `--epochs`, `--batch-size`, `--lr`, `--max-stars`, ...).
- **Checkpoint + resume** — every epoch is saved to `checkpoints/last.pt`;
  resume with `--resume checkpoints/last.pt`.
- **Standalone inference** — `infer.py` loads a checkpoint and writes a
  prediction grid (`outputs/predictions.png`) with ground-truth vs generated
  captions.
- **Training metrics** — loss curve PNG + JSON history written to `outputs/`.

## Install

```bash
pip install -r requirements.txt
```

A GPU with compute capability ≥ 7.0 (T4 / A100 / 30xx / 40xx) is strongly
recommended. The script falls back to CPU but is slow.

## Train

```bash
# defaults: target="Pi Mensae", radius=15, 10 epochs
python train.py

# custom run
python train.py --target "Pi Mensae" --radius 20 --max-stars 1000 \
                --epochs 20 --batch-size 64 --lr 3e-5

# resume from a crash
python train.py --resume checkpoints/last.pt
```

Artifacts:

| Path | Content |
|---|---|
| `checkpoints/last.pt`, `final.pt` | full state (model + optimizer + history) |
| `outputs/loss_curve.png` | training loss per epoch |
| `outputs/history.json` | raw loss values |
| `outputs/config_used.json` | exact config of the run |

## Infer

```bash
python infer.py --checkpoint checkpoints/final.pt --n-samples 5
```

Writes `outputs/predictions.png` and prints ground-truth vs predicted captions
to stdout.

## Project layout

```
space-vlm-lightcurve/
├── src/space_vlm/
│   ├── __init__.py
│   ├── config.py     # Config dataclass
│   ├── data.py       # fetch_lightcurves + Dataset
│   └── model.py      # SpaceVLM (CNN + projection + GPT-2)
├── train.py
├── infer.py
├── requirements.txt
├── ARCHITECTURE.md
├── LICENSE
└── README.md
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for a deeper dive into the model design.

## License

MIT — see [LICENSE](LICENSE).
