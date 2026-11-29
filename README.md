# hparis — Hackathon Paris

Predict the **emotional tone** of parliamentary speeches:
`valence_chunks_weighted_mean` and `arousal_chunks_weighted_mean` (multi-output regression).

**Team:** 6 people · **Duration:** 2-day sprint → see [docs/SPRINT_PLAN.md](docs/SPRINT_PLAN.md)

> 📜 **Contest rules:** [docs/Reglement_Hickathon2026.pdf](docs/Reglement_Hickathon2026.pdf). Read the
> [checklist](docs/SPRINT_PLAN.md#contest-rules-checklist) before you code. ❌ No pretrained models,
> ❌ no AutoML, ❌ no paid tools or APIs, ❌ no scraping. **All 4 deliverables are due before Sun 29 Nov 18:00.**

## Quick start

```bash
git clone git@github.com:desire-del/hparis.git && cd hparis
make setup            # venv + dependencies
# put the raw files in data/raw/ (shared drive, NOT in git)
make parquet          # one-off CSV -> parquet conversion (fast loading)
make preprocess       # one-off: adds the columns below -> data/processed/*_prep.parquet
make baseline         # CV + saves models/lgbm.joblib
make submit           # writes submissions/<model>_<timestamp>.csv
make emobank affect   # best label-free candidate so far (CCC V 0.43, A 0.34): docs/AFFECT_TRANSFER.md
```

### v7 : lancer l’inférence

Prérequis : installer `requirements.txt`. Le modèle final `models/v7_final_s14.joblib` (55 Mo, point de contrôle autonome) **est inclus dans ce dépôt** : aucun téléchargement ni réentraînement. Les autres artefacts `models/*.joblib` ne sont pas versionnés.

Évaluation en direct (10 000 premières lignes, environ 10 s sur CPU, sans réseau) :

```bash
python scripts/run_inference.py <fichier.csv> --out submissions/live.csv
```

```bash
# Windows PowerShell : $env:PYTHONPATH="src"
PYTHONPATH=src python -m hparis.live_predict --model models/v7_final_s14.joblib --nrows 10000
```

### Réentraîner la v7

```bash
# 1. Professeur neuronal appris de zéro (plongements PPMI+SVD sur nos discours + têtes EmoBank)
PYTHONPATH=src python -m hparis.emobank_neural train
# 2. Adaptation au discours politique (Cochrane 2022, Gennaro & Ash 2022) avec la ponctuation
PYTHONPATH=src python -m hparis.polit_labels --model-path models/emobank_neural_polit_punct.joblib train --punctuation
# 3. Imitation v7 : professeur phrase par phrase + pont français v2 (environ 25 min)
PYTHONPATH=src python -m hparis.v7_mimic fit --teacher neural --teacher-path models/emobank_neural_polit_punct.joblib --bridge v2 --cache data/processed/bridge2_sample.joblib --out models/v7_mimic_polit_punct.joblib
# 4. Modèle final : ensemble v5 + imitation, règle de mélange par langue
PYTHONPATH=src python -m hparis.v7_blend build --preset s14 --v5 models/ensemble_v5_candidate.joblib --mimic models/v7_mimic_polit_punct.joblib --out models/v7_final_s14.joblib
```

Voir [docs/METHOD_V7.md](docs/METHOD_V7.md) et [docs/LIVE_EVAL.md](docs/LIVE_EVAL.md).

## Data (`data/raw/`, gitignored: ~3.7 GB)

| File | Content |
|---|---|
| `x_train_final.csv` | train set: `id`, `clean_text`, `date`, `source` + ~214 engineered features |
| `x_test_final.csv` | test set (same columns) |
| `y_test_zero.csv` | submission template (`id`, valence, arousal) |
| `x_Italia.csv` | extra Italian corpus (no `id`/`source`) |
| `sample_x_test.*` | 10k-row sample **of train** (not test!) for quick tests |
| `Features_dictionary_EN_FR.xlsx` | feature descriptions |
| `dictionnaire_thematiques_parlement.xlsx` | parliamentary themes dictionary |

> ⚠️ The **train targets** (`y_train`) are **not in the official package** (both archives checked). Ask the
> organisers, then set the path in `src/hparis/config.py`.

📊 **Before modelling, read [docs/PROBLEM.md](docs/PROBLEM.md) (problem statement) and
[docs/DATA_AUDIT.md](docs/DATA_AUDIT.md) (data audit).** Key point: cross-validation must be grouped by
text (`hparis.cv.make_folds`), like the official split.

Feature families: `log_n_*` / punctuation (style), `nrc_V/A/D_*` (emotion lexicon),
`glove_mean_*` (embeddings), `native_*` / `en_*` (rhetoric), `ctx_*` (contextual emotion).

## Preprocessing (`make preprocess`)
Load the result with `load(config.TRAIN_PREP)` (same for `TEST_PREP` and `ITALIA_PREP`). Nothing is removed and
no provided value is changed: the columns below are **added**. Full documentation (in French: why each step, rules,
figures, how to use the flags): [docs/PREPROCESSING.md](docs/PREPROCESSING.md).

| Column(s) | Meaning |
|---|---|
| `year`, `date_parsed`, `date_valid` | year always readable; strict date, `NaT` for the 6 dates with month `00` |
| `lang` | `fr` (Assemblée, Sénat), `en` (Commons, Congress), `it` (Italia, which also gets `source="italia"`) |
| `nrc_n_hits`, `nrc_no_hit` | number of NRC words; 1 when there is none, so all `nrc_*` stats are the **0.5 fallback, not a neutral score** |
| `ctx_no_negative_word`, `ctx_no_positive_word`, `ctx_no_negation_scope`, `ctx_no_exclamation`, `ctx_no_question` | same idea for the `ctx_*` columns that fall back to 0.5 (rules in `hparis.preprocess.DEFAULT_RULES`, checked on every row; for `!` / `?`, the few real values from the English translation are kept unflagged) |
| `text_norm`, `n_copies`, `n_copies_norm`, `is_formula` | lowercased text without punctuation; copies over train + test (exact, normalised); 1 for texts repeated ≥ 100 times |

- `hparis.preprocess.mask_defaults(df)` turns the flagged 0.5 fallbacks into `NaN` (for models that handle missing values).
- `hparis.columns.allowed_numeric_columns(df)` lists the allowed model inputs: no GloVe, no audience reactions, no duplicate column (team decision).

## Layout

```
src/hparis/       config · data · features · models · train · predict · evaluate
notebooks/        01_eda · 02_features · 03_models · 04_nlp   (name files <initials>_<topic>.ipynb)
scripts/          one-off utilities
tests/            smoke tests (run before every PR)
models/ submissions/ data/   (gitignored)
docs/             sprint plan · problem statement · data audit · preprocessing
```

## Git workflow
See [CONTRIBUTING.md](CONTRIBUTING.md). TL;DR: **all changes to `main` go through a Pull Request** — branch `<area>/<topic>`, small PRs, 1 review, `main` always runnable.

## Licence
The present code is developed during a contest called « HI!CKATHON » organized at the request of
HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.

Released under the **GNU LGPL v3 or later** ([COPYING.LESSER](COPYING.LESSER), which extends
[COPYING](COPYING)), as required by Art. 10 of the contest rules. The dataset is **not** covered by this
licence and must never be committed or redistributed.
