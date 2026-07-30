# PianistTransformer-Micro (6M)

Distilled 6M parameter version of [yhj137/PianistTransformer](https://github.com/yhj137/PianistTransformer).

The main 135M model was pretty slow to render on my GTX 1050 and laptop CPU. This repo shrinks it down to 6M parameters (2 encoder layers, 1 decoder layer) using Knowledge Distillation so it's lighter and faster to run.

## Quick setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to train / distill on Colab

Open `PianistTransformer_Nano_Distillation.ipynb` in Google Colab (T4 GPU), or run locally:

```bash
PYTHONPATH=. python src/train/distill.py --config configs/distill_config.json
```

## Run the GUI

```bash
PYTHONPATH=. python src/gui/ui.py
```

## Credits & License

Base model & original repo by [yhj137/PianistTransformer](https://github.com/yhj137/PianistTransformer). Released under Apache 2.0.
