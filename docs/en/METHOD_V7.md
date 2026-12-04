# Method v7: neural teacher trained from scratch, political labels, bridge v2, and per-language blending

Scientific and methodological reference document for the Hi!ckathon 2026 (*AI & Democracy*) jury.  
Pipeline described: `hparis` v7 (`emobank_neural` + `polit_labels` + `emobank --punctuation` + `bridge_v2` + `v7_mimic` + `v7_blend` / `blend_rule`), trained from scratch with no pretrained models or external APIs.

---

## 1. Problem and constraints

### 1.1 Objective, metric, and corpus
Task 1 predicts two continuous affective dimensions in `[0, 1]` for each parliamentary speech:
- **valence** (`valence_chunks_weighted_mean`), from negative to positive;
- **arousal** (`arousal_chunks_weighted_mean`), from calm to activated.

The official evaluation metric is **Lin's concordance correlation coefficient (CCC)**, computed separately for valence and arousal. Unlike a simple rank correlation, CCC jointly penalizes ordering errors, mean bias, and dispersion mismatches.

The main dataset covers four balanced parliaments (25% each) from 1988 to 2026: `assemblee` and `senat` in French, `uk_commons` and `us_congress` in English (`869,896` speeches in train, `372,812` in test). A fifth out-of-submission dataset, `x_Italia.csv` (`438,394` speeches from 2006 to 2022, without `id` or `source`), supports international evaluation (Task 2). Each speech provides raw text in its original language (`clean_text`) and `214` tabular features (style, NRC lexicon, provided mean GloVe embeddings, rhetorical `en_*` markers, and contextual `ctx_*` markers computed on an English translation that is not provided).

### 1.2 Non-negotiable constraints
1. **No training labels**: `y_train` targets are absent from the official package (`y_test_zero.csv` contains only zeros). Direct supervised training on the competition parliamentary corpus is not possible.
2. **No pretrained models or APIs**: no BERT-style encoders, `sentence-transformers`, `word2vec`, `fastText`, or `spaCy` with a pretrained model, no downloaded GloVe vectors, and no external APIs. Only models trained from scratch and public research corpora or lexicons are allowed.
3. **Target-independent scale (Rules Art. 7 bis v)**: the output scale comes only from the inputs or public human data, with no probing or calibration against target moments.
4. **Confidentiality and live evaluation**: no speech excerpts or MP names in deliverables; CPU inference on `10,000` rows on a fresh machine, offline, with no retraining and under `1 to 2 GB` of free RAM.

---

## 2. How v7 works

v7 moves beyond the purely lexical and TF-IDF approach of v6. It builds an **English neural teacher trained from scratch**, adapted to **human-annotated political speech**, sensitive to **punctuation**, transferred to French through a **bridge v2 filtered against language bias**, kept on a **common scale across all parliaments**, and combined in a **final ensemble** (`V7Blend`) with a **per-language blending rule**.

### 2.1 English neural teacher trained from scratch (`hparis.emobank_neural`)
- **PPMI+SVD distributional embeddings** (`WordEmbeddings.fit_ppmi_svd`): because `gensim` is not installed, 300-dimensional word vectors are trained from scratch by factorizing (`scikit-learn` `TruncatedSVD`) a PPMI (*Positive Pointwise Mutual Information*) matrix built from `200,000` English competition speeches (`uk_commons` and `us_congress`, `100,000` per source read in `50,000`-row chunks) plus EmoBank `train` and `dev` (`209,061` documents total). Parameters: max vocabulary of `35,000` words (`min_count=5`), symmetric 5-word window weighted by `1/d`, context smoothing `alpha=0.75` (Levy, Goldberg & Dagan, 2015), `U * sqrt(Sigma)` weighting, and L2 normalization (`9,598,872` nonzero entries, trained in `83.3 s`).
- **SIF sentence encoding** (`SIFVectorizer`): frequency-weighted average `a / (a + p(w))`, removal of the first principal component (PC1) fitted on `train`, then L2 normalization.
- **Supervised heads**: five heads were compared on EmoBank `dev` (Spearman criterion). The selected blend (`e_blend_concat_mlp`) combines `0.85` of a Ridge regression on concatenated TF-IDF (word 1-2 + char 3-5) and weighted SIF vectors with `0.15` of an `MLPRegressor` `(256, 64)` on standardized SIF vectors. The final model (`DualAxisNeuralModel`, saved to `models/emobank_neural.joblib`) is retrained on EmoBank `train + dev` plus SemEval-2018 `V-reg` (valence only, weight `1.0`).
- **Granularity and raw scale** (`RatingScaleTeacher` in `hparis.v7_mimic`): the teacher runs sentence by sentence (`chunk_words=1`), aggregates by word-count weighted mean, and outputs on the raw `(rating - 1) / 4` scale with no clipping or per-language standardization.

### 2.2 Adaptation to political speech (`hparis.polit_labels`)
Because EmoBank consists of general texts (news, fiction, essays), v7 validates and incorporates two human-annotated political corpora:
- **Cochrane et al. (2022)**: `1,020` sentences from Question Period in the Canadian House of Commons (`413` speakers), rated twice by three human coders for sentiment (valence) and activation (arousal) on `[0, 10]`, rescaled to `[1, 5]` using min-max scaling fitted only on training folds.
- **Gennaro & Ash (2022)**: `5,346` pairwise judgments (`1,716` pairs, `3,368` US Congress sentences) contrasting emotional and cognitive speech. A latent per-sentence score (arousal-like) is estimated from scratch with a **Bradley-Terry** model (Hunter, 2004 MM iterations with Bayesian smoothing), then standardized to EmoBank arousal.

Only the `concat TF-IDF + SIF + Ridge` member (weight `0.85`) is refitted with these political labels (`models/emobank_neural_polit.joblib`), while the MLP member (`0.15`) stays unchanged. Domain weights are tuned by 5-fold cross-validation grouped by speaker (`GroupKFold`), subject to EmoBank `test` Pearson correlation dropping by no more than `0.01`: Cochrane V `0.3`, Cochrane A `0.05`, Gennaro-Ash A `2.0`.

### 2.3 Punctuation sensitivity (`hparis.emobank`, `hparis.v7_mimic`)
On short sentences, expressive punctuation and uppercase words directly signal arousal. The `--punctuation` flag adds:
1. `punct_tokenize` tokenization that keeps `!`, `?`, `...`, `!!` and appends the `__ALLCAPS__` token after any all-caps word of at least 2 letters;
2. five explicit standardized features (`PunctuationFeatures`: counts of `!`, `?`, ellipses, share of uppercase words, presence of repeated punctuation `[!?]{2,}`).

### 2.4 French bridge v2 with adversarial validation (`hparis.bridge_v2`)
To score French (and Italian) speeches without running an English model on non-English text, `bridge_v2` learns the raw score of the English teacher on `150,000` English speeches (`75,000` per parliament) from the shared tabular columns only (never the reaction columns).
- **Per-column adversarial validation (`adversarial_auc`)**: on `20,000` English and `20,000` French speeches, we measure the AUC (folded into `[0.5, 1]`) of separating the two languages with a single column. Any `native_*` feature with `AUC > 0.70` is dropped as non-comparable across languages (`6` columns removed out of `179` candidates: `native_nonascii_character_fraction` `0.889`, `native_first_singular_density` `0.751`, `native_address_density` `0.723`, `native_char_punctuation_fraction` `0.718`, `native_sentence_length_skew` `0.706`, `native_long_word_fraction` `0.705`). The `173` retained columns include all features computed on the English translation (`nrc_*`, provided `glove_mean_*`, `en_*`, `ctx_*`) and the comparable `native_*` features.
- **Hybrid regressor**: LightGBM averaged with an early-stopping `MLPRegressor` `(128, 64)` on standardized inputs and target, evaluated by 5-fold `GroupKFold` grouped by sitting (`source|date`).

### 2.5 Common scale, final ensemble (`v7_blend`), and per-language blending (`blend_rule`)
- **Common scale**: `v7_mimic` applies no per-language standardization so that real level differences across parliaments are preserved; the teacher's raw mean is kept and the global standard deviation on `sample_x_test` is matched to EmoBank human ratings.
- **Final ensemble (`hparis.v7_blend`)**: `V7Blend` standardizes each component using fixed reference moments (computed once on unlabeled predictions), combines `v5` and `v7_mimic` with equal weights for valence (`0.5 / 0.5`) and `v6` and `v7_mimic` for arousal (`0.5 / 0.5`), then projects onto the common `[0, 1]` scale (`0.4988 ± 0.0905` for valence, `0.5130 ± 0.0669` for arousal).
- **Per-language blending rule (`hparis.blend_rule`)**: when combining the direct ensemble (`EnsembleScorer`, which reads both languages) with `v7_mimic` (direct in English, indirect via the bridge in French), weights follow reading-path reliability: `1:1` in English, `2:1` in French in favor of the direct ensemble, with level alignment on the common `(0.50, 0.09)` scale.

```mermaid
flowchart LR
    C["Competition EN corpus (200k speeches)"] --> EMB["PPMI+SVD embeddings (300 dim) + SIF"]
    EB["EmoBank + SemEval V-reg"] --> PROF["DualAxisNeuralModel (0.85 Concat+Ridge + 0.15 MLP)"]
    EMB --> PROF
    POL["Cochrane (2022) + Gennaro & Ash (2022)"] --> PROF
    PUNCT["Punctuation + __ALLCAPS__"] --> PROF
    PROF --> EN_T["EN speeches: sentence-by-sentence teacher"]
    EN_T --> BR["Bridge v2 (173 cols, native AUC <= 0.70, LGBM + MLP)"]
    BR --> FR_T["FR / IT speeches: raw-scale prediction"]
    EN_T --> MIMIC["v7_mimic (EmoBank human scale)"]
    FR_T --> MIMIC
    V5["v5 ensemble"] --> BLEND["V7Blend (V: 0.5 v5 + 0.5 mimic / A: 0.5 v6 + 0.5 mimic)"]
    V6["v6 ensemble"] --> BLEND
    MIMIC --> BLEND
    BLEND --> OUT["Final predictions [0, 1]"]
```

---

## 3. Technical choices and experimental justifications

Every change between v6 and v7 was decided using held-out human ratings, grouped cross-validation, and out-of-fold bridge fidelity.

| Selected choice | Rejected alternative | Human or out-of-fold metric that justified it |
|---|---|---|
| **Neural teacher `e_blend_concat_mlp` (`PPMI+SVD` + `TF-IDF` + `MLP`)** | TF-IDF + Ridge alone (`a_tfidf_ridge`) or `MLP` alone (`d_sif_mlp`) | EmoBank `test` V: `0.5917` P / `0.6009` S (vs `0.5569` / `0.5631`); A: `0.3686` P / `0.3185` S (vs `0.3600` / `0.3162`). Out-of-domain ParlaSent EN: **3-level `0.5339` S** (vs `0.4279`), **6-level `0.6170` S** (vs `0.4925`, `+0.1245`). |
| **Political adaptation Cochrane (V `0.3`, A `0.05`) + Gennaro-Ash (A `2.0`)** | General EmoBank teacher alone (`emobank_neural.joblib`) | Domain validation: neural beats TF-IDF (`0.6158` vs `0.5086` Cochrane V; `0.8217` vs `0.7875` GA pair). After adaptation (speaker CV): Cochrane V `0.6209 -> 0.7264` S, Cochrane A `0.2660 -> 0.3822` S, GA pairwise accuracy `0.8124 -> 0.8515` (`BT` `0.5706 -> 0.7149` P), with EmoBank `test` drop capped at `<= 0.0073` P. |
| **Punctuation tokenization and features (`--punctuation`)** | Lowercase TF-IDF without punctuation | EmoBank `test` A: Spearman `0.3162 -> 0.3363` (`+0.0201`), Pearson `0.3600 -> 0.4506` (`+0.0906`); V `0.5631 -> 0.5666`; ParlaSent 3-level `0.4290 -> 0.4333`. |
| **Bridge v2 (`173` cols, `native AUC <= 0.70`, `LGBM + MLP`)** | Bridge v1 with all `native_*` or `LGBM` alone | 5-fold `GroupKFold` fidelity (`150k` EN): `0.916` V / `0.839` A with `LGBM+MLP`, vs `0.909` V / `0.821` A (`LGBM` alone) and `0.909` V / `0.794` A (earlier v7 columns). Dropped 6 biased `native_*` columns (`AUC 0.705` to `0.889`). |
| **SemEval-2018 `V-reg` (weight `1.0`) for valence only** | EmoBank alone or adding `EI-reg` for arousal | EmoBank `test` V: `0.5527 -> 0.5748` S; ParlaSent 6-level `0.4845 -> 0.5124` S. For arousal, `EI-reg` degrades EmoBank `test` (`0.3132 -> 0.2902`) and EN reaction AUC (`0.4517 -> 0.4268`). |
| **Lexical norms `Glasgow` + `NRC-AIL` (`ArousalLexScorer`, v6)** | Surface feature `intensity` | Fixes EN length bias (`A~log_n_words` `0.4254 -> 0.1723 < 0.30`), increases EmoBank pseudo-speech A (`0.4643 -> 0.4725`) and reaction `AUC` (`0.5057 -> 0.5133`). |
| **`short_speech` post-processing (v6)** | No correction or strong shrinkage | EmoBank `1-4` words arousal CCC: `0.641 -> 0.668` (`test`), `0.628 -> 0.640` (OOF), without collapsing global variance. |

---

## 4. Approaches rejected based on measurements

Several approaches were implemented or evaluated and deliberately left out of the default pipeline:
1. **Europarl v7 French text projection (`hparis.europarl`)**: `60,000` aligned `fr-en` pairs scored in English then learned from scratch in French (`TfidfVectorizer` + `Ridge`). Although CV fidelity reaches `0.8500` V / `0.7721` A and inference is fast (`5.1 s / 10k`), the subdued register of the European Parliament hurts validity on national debates (FR reaction `AUC` `0.3957 < 0.5`, length correlation `-0.2247`, `11/12` checks vs `12/12` for the bridge). Kept as an optional module only.
2. **Hansard polarity lexicon (`hparis.hansard_lex`, Rheault et al. 2016)**: gives a small gain on ParlaSent EN (`+0.01`) and stays flat on EmoBank (`-0.004` on `test` sentences), while raising the correlation of French valence with speech length through the bridge (`0.180 -> 0.261`, close to the `0.30` threshold). Disabled by default (`--hansard-lex`).
3. **Audience reaction cues (`REACTION_COLS`)**: applause, laughter, interruptions, and stage directions (`bracketed_stage`, `square_bracket`) are **strictly excluded from the inputs** of all models and the bridge. This avoids circularity with our external validation criterion (reaction AUC) and measures the speaker's speech rather than the chamber's reaction.
4. **Out-of-domain affective corpora (`SemEval-2007`, `GoEmotions`, `Financial PhraseBank`) and `SemEval-2018 EI-reg`**: rejected in favor of continuous valence/arousal or parliamentary corpora (`EmoBank`, `ParlaSent EN`, `Cochrane`, `Gennaro & Ash`), because discrete emotion labels from social media or finance transfer poorly to parliamentary arousal (as measured on `EI-reg`: drop from `0.3132` to `0.2902` on EmoBank `test` A).
5. **Tabular student model (`hparis.student`, `student_fit.py`)**: LightGBM distilled on `150,000` speeches using only the provided numeric columns (without reading text, with `SURFACE_COLS` standardized per language). It does not replace the main ensemble that reads the text directly, but is kept as a **very fast fallback** for live evaluation (`~4 s` for `10,000` rows).

---

## 5. Resource efficiency and CPU deployment

v7 runs entirely on CPU, with no GPU and no network access at inference time:
- **PPMI+SVD embedding training** (`209,061` documents): `83.3 s` on CPU.
- **Neural teacher inference alone (`emobank_neural` / `emobank_neural_polit`)** on `10,000` speeches split into sentences: `17.89 s` to `18.0 s`.
- **Full `V7Blend` inference (`live_predict --nrows 10000`)**: **`25.33 s`** with **`525.8 MB`** peak RAM, chunked reading (`--chunksize 2000`), and selective loading via `usecols` (`model.required_columns()`).
- **Fallback `StudentModel`**: `~4 s` for `10,000` rows on tabular columns only.

---

## 6. Honest limitations

1. **Arousal in transcripts**: as noted by Cochrane et al. (2022), transcribed text captures sentiment (valence) well but captures vocal and prosodic activation (arousal) less reliably. PPMI+SVD embeddings yield a large gain in valence on ParlaSent (`+0.1245` Spearman), but a modest gain on EmoBank arousal (`+0.0086` Pearson).
2. **Size and scope of political labels**: the Canadian Cochrane corpus has `1,020` sentences and the Gennaro & Ash pairs are disjoint (the Bradley-Terry score mainly measures within-pair contrast). In addition, this adaptation specializes the English teacher, with no equivalent political annotations in French.
3. **Bridge v2 validity and English reactions**: on `sample_x_test`, `v7_mimic` with `bridge_v2` passes `11/12` validity checks (ALL, EN, and FR), with the external reaction AUC criterion remaining below `0.5`. By design, the bridge depends on features computed from the provided English translation.
4. **No native ground truth in French or Italian**: evaluation on these languages relies on convergent markers, fidelity to the English teacher, and discriminant checks, not on native human annotations.
5. **Output scale**: the `[0, 1]` mean and spread come from EmoBank human norms and component reference statistics, with no guarantee of matching the hidden test distribution exactly.

---

## 7. Sources, licenses, and references

| Resource / Method | Authors and year | Content / Role in v7 | License |
|---|---|---|---|
| **EmoBank** | Buechel & Hahn (2017, *EACL*) | ~10,062 EN sentences (V/A/D 1-5); training, `[0, 1]` scale, held-out test | CC BY-SA 4.0 |
| **ParlaSent EN** | Mochtak et al. (2024) | 5,200 UK parliamentary sentences (3/6-level); out-of-domain validation | CC BY 4.0 / Research |
| **SemEval-2018 Task 1** | Mohammad et al. (2018) | `V-reg` (2,567 tweets) added to valence; `EI-reg` dropped for arousal | Research/education use |
| **Emotion in Political Speech** | Cochrane, Rheault, Godbout, Whyte, Wong & Borwein (2022, *Political Communication*) | 1,020 House of Commons (Canada) sentences, sentiment & activation | Replication data (research use, not redistributed) |
| **Emotion and Reason in Political Language** | Gennaro & Ash (2022, *The Economic Journal*) | 5,346 pairwise judgments (US Congress), Bradley-Terry latent score | CC BY 4.0 |
| **Glasgow Norms** | Scott et al. (2019, *Behav. Res. Methods*) | 5,553 EN words, arousal (1-9) (`ArousalLexScorer`) | CC BY 4.0 |
| **NRC-AIL v1** | Mohammad (2018, *LREC*) | 9,829 EN entries, intensity across 8 emotions (`ArousalLexScorer`) | Non-commercial use (research/education) |
| **NRC VAD v2.1 & French v1** | Mohammad (2025; 2018 / trans. 2022) | EN and FR V/A/D lexicons (`transfer`, `fr_nrc`) | Research/education use |
| **Warriner et al.** | Warriner, Kuperman & Brysbaert (2013) | 13,915 EN words, V/A/D (1-9) (`warriner`, `lex_peak`) | Academic research |
| **VADER** | Hutto & Gilbert (2014, *ICWSM*) | ~7,500 entries + syntactic rules (`vader`) | MIT License |
| **FAN** | Monnier & Syssau (2014) | 1,031 FR words, V/A (1-9) (FR benchmark) | Academic research |
| **PPMI+SVD / SIF / Bradley-Terry MM** | Levy, Goldberg & Dagan (2015); Arora, Liang & Ma (2017); Hunter (2004) | Algorithms implemented from scratch in `emobank_neural.py` and `polit_labels.py` | Published methods |
| **Europarl v7 & Hansard Lexicon** *(excluded by default)* | Koehn (2005); Rheault et al. (2016) | Optional approaches evaluated and not enabled by default | Academic research |
