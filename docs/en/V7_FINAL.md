# Final v7 models by preset (`hparis.v7_blend`, `--preset s13` / `--preset s14`)

## Principle

The final files are produced **by the model**, in a single command, from
`data/raw/x_test_final.csv`: `V7Blend` loads the three scorers (v5 ensemble, v6 ensemble,
v7 mimic with the "political + punctuation" neural teacher), applies them, and combines them
using constants stored in the saved object.

- **Valence (s13 and s14)**: within each language (English = `uk_commons`, `us_congress`;
  French = `assemblee`, `senat`), z-score of v5 and mimic using that language's moments,
  weighted average (English 1:1; French 2:1, because mimic only reads the text through the
  translation bridge), re-standardization within the language, then a common scale with
  mean 0.50 / standard deviation 0.09, clipped to [0, 1]. Rows from another language (Italy)
  receive the 1:1 blend with global moments.
- **Arousal s13**: average of the global z-scores of v6 and mimic, re-standardized, then
  mean 0.513 / standard deviation 0.067, clipped.
- **Arousal s14**: global z-score of mimic alone, same scale.

The means and standard deviations (sample standard deviation) of each component, as well as
the standard deviation of each weighted sum, were computed **once** on the component
predictions for the 372,812 test speeches (unsupervised statistics, with no targets). They
are constants in the module (`PRESET_STATS`) and in the `joblib` file: a speech's score
therefore does not depend on the other rows predicted alongside it (10,000 live rows,
2,000-row chunks, or the full test set give the same values).

## Commands

```bash
# Build both models (components expected in models/)
PYTHONPATH=src python -m hparis.v7_blend build --preset s13 --out models/v7_final_s13.joblib
PYTHONPATH=src python -m hparis.v7_blend build --preset s14 --out models/v7_final_s14.joblib

# Live evaluation (10,000 rows by default)
PYTHONPATH=src python -m hparis.live_predict --model models/v7_final_s13.joblib --out submissions/live.csv

# Recompute the constants from the full predictions of each component (audit)
PYTHONPATH=src python -m hparis.v7_blend stats --preset s13 \
    --pred v5=V5.csv --pred v6=V6.csv --pred mimic=MIMIC.csv
```

Components: `models/ensemble_v5_candidate.joblib` (v5), `models/ensemble_v6.joblib` (v6,
used by s13 only), `models/v7_mimic_polit_punct.joblib` (mimic). Each `v7_final_*.joblib`
file embeds them: only that file is needed for prediction.

## Verification (29/11)

- `stats` re-run on the full component predictions: constants match `PRESET_STATS` for both
  presets.
- Comparison by `id` against the files assembled offline from the full component predictions
  (Pearson correlation / maximum absolute difference):

| Check | s13 valence | s13 arousal | s14 valence | s14 arousal |
|---|---|---|---|---|
| Stratified panel (first 5,000 rows per parliament, 20,000 rows) | 1.0000000 / 6.6e-08 | 0.9999856 / 1.4e-02 | 1.0000000 / 6.6e-08 | 1.0000000 / 9.5e-08 |
| Default `live_predict` (first 10,000 rows) | 1.0000000 / 2.2e-16 | 1.0000000 / 1.1e-16 | 1.0000000 / 2.2e-16 | 1.0000000 / 0 |

- Runtime and memory of `live_predict` on 10,000 rows (CPU, chunks of 2,000):
  s14 13.6 s (peak 461 MB), s13 27.3 s (peak 637 MB).

### Known limitation: the v6 ensemble depends on the chunk

The blend itself is exact row by row. However, the v6 ensemble (s13 arousal only) computes
two statistics on the chunk it receives: the standard deviations of the teacher / MetaStack
blend (`combine_scores`, `arousal_teacher_mix`) and the short-speech adjustment
(`short_speech`, statistics per length bucket). Its predictions therefore vary slightly
depending on chunk composition (up to about 0.03 on a differently sliced panel). The
reference files were generated in file order in chunks of 2,000 rows, like `live_predict`:
the live command (first 10,000 rows) and a full pass with `--chunksize 2000` reproduce them
exactly, as shown in the second row of the table. Preset s14 does not use v6 and does not
depend on any chunking.

- Synthetic tests (`tests/test_v7_blend.py`): the offline recipe computed on a full dataset
  is reproduced within 1e-12, including when predicting a subset of rows.
