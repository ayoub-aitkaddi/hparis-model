# Hi!ckathon Hi!Paris

**Emotion in parliamentary speeches, without labels** · [Live site (PRISM)](https://ayoub-aitkaddi.github.io/hparis-model/)

This model predicts the valence (negative to positive) and arousal (calm to activated) of parliamentary speeches in English and French. It was built for the Hi!ckathon 2026 (HEC Paris, Institut Polytechnique de Paris, Hi! PARIS), whose theme was AI and Democracy. The team finished 14th out of 65 in the final assessment.

The corpus covers four chambers from 1988 to 2026: the French Assemblée nationale and Sénat, the UK House of Commons and the US Congress. That is 869,896 training speeches and 372,812 test speeches, plus 438,394 Italian speeches for an international comparison.

Three constraints made the task unusual:

- **No labels.** The official package has no training targets, so nothing can be fitted on the target directly.
- **No pretrained models or APIs.** No BERT, no downloaded word vectors, no LLM. Everything is trained from scratch, on CPU.
- **Half of the corpus is in French**, and there are no public human ratings of French political sentences.

The approach follows from this: learn emotion where people have rated it (public English datasets), adapt it to political speech, then carry it over to the contest speeches, including the French ones.

## Results

Each step was kept only if it improved a measure held out from training. The table compares successive teacher models on political speech rated by humans:

| Human benchmark | TF-IDF + Ridge | Teacher (PPMI+SVD) | + political labels | + punctuation (final) |
|---|---|---|---|---|
| Canadian Commons, valence (Spearman ρ) | 0.50 | 0.62 | 0.73 | 0.74 |
| Canadian Commons, arousal (Spearman ρ) | 0.17 | 0.26 | 0.36 | 0.38 |
| US Congress, pairwise accuracy | 0.79 | 0.82 | 0.85 | 0.85 |
| ParlaSent (UK), valence (Spearman ρ) | 0.49 | 0.62 | 0.61 | 0.61 |

The first two columns use no political labels. The last two are out-of-fold, with folds grouped by speaker.

Other figures:

- **French bridge.** It reproduces the English teacher from the provided columns with an out-of-fold correlation of 0.92 for valence and 0.90 for arousal (150,000 speeches, 5 folds grouped by session).
- **Leaderboard.** On the official leaderboard, v7 scored a Lin's concordance (CCC) of 0.54 for valence and 0.71 for arousal. The earlier versions scored 0.50 / 0.29 (v5) and 0.48 / 0.54 (v6). CCC was the official metric.
- **Cost.** It predicts 10,000 speeches in 13.6 s on a laptop CPU, with a 461 MB memory peak, from a single model file, without GPU or network.
- **Checks.** 154 tests pass, and `ruff` reports no issues.

## How it works

![How the v7 model works](docs/figures/v7_pipeline.png)

1. **English teacher, trained from scratch.** Word vectors (300 dimensions, 35,000 words) come from an SVD of a PPMI matrix built on 200,000 English contest speeches plus EmoBank sentences. Sentences are encoded with SIF weighting. The head blends a Ridge regression on TF-IDF and SIF vectors (weight 0.85) with a small MLP (0.15). It is trained on EmoBank human ratings and, for valence, SemEval-2018 V-reg.
2. **Adaptation to political speech.** I added two human-rated political datasets: 1,020 sentences from Canadian Question Period (Cochrane et al., 2022), and 5,346 pairwise judgments on 3,368 US Congress sentences (Gennaro and Ash, 2022). The pairs are turned into scores with a Bradley-Terry model written from scratch. The domain weights are chosen by cross-validation grouped by speaker, under the constraint of not losing more than 0.01 on EmoBank.
3. **Punctuation.** The tokenizer keeps `!`, `?`, `...` and all-caps words, and five explicit punctuation features are added. In transcripts, much of the arousal is carried by these marks.
4. **French bridge.** Running an English model on French text would be arbitrary. Instead, a LightGBM + MLP model learns to reproduce the teacher's score on 150,000 English speeches, using only the 173 columns provided by the organizers (lexicon scores, averaged GloVe vectors, rhetorical markers, all computed on an English translation). An adversarial check drops 6 columns that give away the language (AUC above 0.70 for separating English from French).
5. **Common scale and final blend.** The teacher's scale is not standardised per language, so real differences between chambers are kept. The scaling constants are fixed once, so a speech's score does not depend on the other rows in the batch. For valence, the teacher is blended with an earlier lexicon ensemble, 1:1 in English and 2:1 in French, because in French the teacher only reads the text through the bridge.

Details: [docs/en/METHOD_V7.md](docs/en/METHOD_V7.md), and the two-page paper: [paper_v7/article_v7_en.pdf](paper_v7/article_v7_en.pdf) (French version: [paper_v7/article_v7.pdf](paper_v7/article_v7.pdf)), also online at https://ayoub-aitkaddi.github.io/hparis-model/materials/paper_v7_en.pdf.

## Run the model

The final model, `models/v7_final_s14.joblib` (55 MB), is included. No download or retraining is needed.

```bash
git clone https://github.com/ayoub-aitkaddi/hparis-model.git
cd hparis-model
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/run_inference.py speeches.csv --out submissions/predictions.csv
```

The input CSV must have the contest's columns, including `id` and `clean_text`. The script reads the first 10,000 rows and writes one row per speech: `id`, `valence_chunks_weighted_mean`, `arousal_chunks_weighted_mean`. Preprocessing (sentence splitting, lexicon and embedding features, bridge inputs) happens inside `model.predict`.

Tests: `python -m pytest -q`.

## Retrain

Retraining needs the contest data in `data/raw/`, which cannot be redistributed (see Data below). The four steps are listed in [docs/en/RUN_V7.md](docs/en/RUN_V7.md). The longest one, the sentence-level transfer with the French bridge, takes about 25 minutes on CPU.

## Repository layout

```
src/hparis/        the package
  emobank_neural.py   English teacher (PPMI+SVD vectors, SIF, Ridge + MLP)
  polit_labels.py     adaptation to political speech, Bradley-Terry
  bridge_v2.py        French bridge with the adversarial column check
  v7_mimic.py         sentence-level teacher + bridge
  v7_blend.py         final blend and fixed scaling constants
  live_predict.py     inference entry point
scripts/           run_inference.py and one-off utilities
tests/             pytest suite
models/            v7_final_s14.joblib (other artefacts are not versioned)
docs/              notes written during the contest, in French; docs/en/ for the English versions
paper_v7/          two-page method paper (English and French) and its figure
reports/           experiment log and figures
site/              PRISM, the Task 2 web page
```

## PRISM, the Task 2 site

The contest had a second task: use the predictions to say something about democratic debate. PRISM reads the predicted emotion of each speech against its context (topic, institution, period) and separates two effects: a chamber talking about different topics, or a chamber talking about the same topics in a different tone. One result: since 2022, the Assemblée nationale speaks in a more heated tone on the same topics, while the Sénat does not. The analysis was run on the predictions of an earlier team submission (CCC 0.52 / 0.38), frozen before v7 was finished.

Live page: **https://ayoub-aitkaddi.github.io/hparis-model/**

The source is in [site/](site/), and [site/README.md](site/README.md) explains how to serve or republish it. It shows aggregates only. No speech text is published.

## Data

The contest dataset is not included. The rules (art. 7 bis) forbid redistributing it or keeping it after the contest. The public resources used for training and evaluation are EmoBank (Buechel and Hahn, 2017), SemEval-2018 Task 1 V-reg, Cochrane et al. (2022), Gennaro and Ash (2022), ParlaSent (Mochtak et al., 2024), NRC VAD and NRC Affect Intensity (Mohammad, 2018), the Warriner et al. (2013) norms and the VADER lexicon (Hutto and Gilbert, 2014).

## Team

Team hparis, six members. The team repository is [desire-del/hparis](https://github.com/desire-del/hparis).

My part was the v7 model: the neural teacher, the adaptation to political speech, the French bridge v2, the sentence-level transfer, the final blend, the live evaluation script, and the two-page paper. The earlier v5 and v6 ensembles and the PRISM site were team work. Koffi Désiré Soussou started the site.

## Licence

The present code is developed during a contest called « HI!CKATHON » organized at the request of
HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.

Released under the GNU LGPL v3 or later ([COPYING.LESSER](COPYING.LESSER), which extends [COPYING](COPYING)), as required by art. 10 of the contest rules. The dataset is not covered by this licence.
