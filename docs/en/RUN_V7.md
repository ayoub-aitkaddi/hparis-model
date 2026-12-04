# v7: running and retraining

## v7: running inference

Prerequisite: install `requirements.txt`. The final model `models/v7_final_s14.joblib` (55 MB, self-contained checkpoint) **is included in this repository**: no download or retraining needed. Other `models/*.joblib` artifacts are not version-controlled.

Live evaluation (first 10,000 rows, about 10 s on CPU, no network):

```bash
python scripts/run_inference.py <fichier.csv> --out submissions/live.csv
```

```bash
# Windows PowerShell: $env:PYTHONPATH="src"
PYTHONPATH=src python -m hparis.live_predict --model models/v7_final_s14.joblib --nrows 10000
```

## Retraining v7

```bash
# 1. Neural teacher trained from scratch (PPMI+SVD embeddings on our speeches + EmoBank heads)
PYTHONPATH=src python -m hparis.emobank_neural train
# 2. Adaptation to political speech (Cochrane 2022, Gennaro & Ash 2022) with punctuation
PYTHONPATH=src python -m hparis.polit_labels --model-path models/emobank_neural_polit_punct.joblib train --punctuation
# 3. v7 mimic: sentence-by-sentence teacher + French bridge v2 (about 25 min)
PYTHONPATH=src python -m hparis.v7_mimic fit --teacher neural --teacher-path models/emobank_neural_polit_punct.joblib --bridge v2 --cache data/processed/bridge2_sample.joblib --out models/v7_mimic_polit_punct.joblib
# 4. Final model: v5 ensemble + mimic, per-language blending rule
PYTHONPATH=src python -m hparis.v7_blend build --preset s14 --v5 models/ensemble_v5_candidate.joblib --mimic models/v7_mimic_polit_punct.joblib --out models/v7_final_s14.joblib
```

See [docs/METHOD_V7.md](docs/METHOD_V7.md) and [docs/LIVE_EVAL.md](docs/LIVE_EVAL.md).

## Live evaluation (Sunday 16:00)

The final model is a single checkpoint, `models/v7_final_s14.joblib` (included in the repository). From the repository root, with `requirements.txt` installed:

```bash
python scripts/run_inference.py train.csv
```

The script reads the first 10,000 rows (`pd.read_csv(path, nrows=10000)`), runs preprocessing and inference inside `model.predict`, and writes `submissions/live.csv`. Measured: about 10 s on CPU, with no network or external resources.
