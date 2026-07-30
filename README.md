# PianistTransformer-Micro (6M)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kyleconciso/PianistTransformer-Micro/blob/main/PianistTransformer_Nano_Distillation.ipynb)

> A lightweight, distilled variant of [Pianist Transformer](https://github.com/yhj137/PianistTransformer) by yhj137 et al.

The main 135M model was pretty slow to render on my GTX 1050 and laptop CPU. This repo shrinks it down to 6M parameters (2 encoder layers, 1 decoder layer) using Knowledge Distillation so it's lighter and faster to run.

## Quick setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to train / distill on Colab

Click the **Open In Colab** badge above, or open `PianistTransformer_Nano_Distillation.ipynb` in Google Colab (T4 GPU).

Or run locally:
```bash
PYTHONPATH=. python src/train/distill.py --config configs/distill_config.json
```

## Run the GUI

```bash
PYTHONPATH=. python src/gui/ui.py
```

## Credits & License

- Based on [yhj137/PianistTransformer](https://github.com/yhj137/PianistTransformer) (*"Pianist Transformer: Towards Expressive Piano Performance Rendering via Scalable Self-Supervised Pre-training"*).
- Released under the **Apache License 2.0**.
