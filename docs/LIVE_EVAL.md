# Évaluation en direct (dimanche 16h) : guide de déploiement et de vérification

Ce guide décrit la procédure pour exécuter la prédiction sur une **machine fraîche**, **sans réseau** et **sans réentraîner**, sur 10 000 lignes de `data/raw/x_test_final.csv`.

## 1. Inventaire des besoins à l’inférence

### Fichier modèle requis
- **Un seul fichier modèle** est nécessaire à la prédiction : `models/ensemble_v6.joblib`.
- Les autres fichiers `models/*.joblib` (`emobank_tfidf.joblib`, `nrc_shrinkage.joblib`, `transfer.joblib`, `meta_stack.joblib`, `intensity.joblib`) ne servent qu’à l’assemblage (`python -m hparis.ensemble_fit --v6`) et sont déjà embarqués dans `models/ensemble_v6.joblib`.
- **Attention git** : `models/*` (sauf `models/.gitkeep`) et `*.joblib` sont dans `.gitignore`. Il faut donc copier `models/ensemble_v6.joblib` manuellement (clé USB, Drive ou transfert local) dans le dossier `models/` de la machine cible.

### Ressources externes (`data/external`)
- **Aucune** au moment de la prédiction : `models/ensemble_v6.joblib` est auto-porteur.
- Les lexiques et tables de mots (Warriner, FAN, VADER `SentimentIntensityAnalyzer`, NRC français `FrenchNRCScorer`, NRC v2.1 pour `transfer_sent`) sont sérialisés dans `ensemble_v6.joblib`.
- En revanche, le paquet Python `nltk` doit être installé (pour désérialiser `SentimentIntensityAnalyzer` et `FrenchStemmer`), même si `data/external/nltk_data` n’est pas présent.

### Dépendances Python (`requirements.txt`)
- Cœur inférence : `pandas>=2.2`, `numpy>=1.26`, `scikit-learn>=1.5`, `scipy>=1.11`, `joblib>=1.3`, `lightgbm>=4.3`, `nltk>=3.8`.
- Lecture/écriture et outillage : `pyarrow>=16`, `openpyxl>=3.1`, `pytest>=8.0`, `ruff>=0.5`.

### Colonnes lues
- Le module `hparis.live_predict` appelle `model.required_columns()` et ne charge que ces colonnes via `usecols` (base : `id`, `clean_text`, `source` et les 5 colonnes `nrc_*`, plus les colonnes `transfer` et `bridge` si présentes dans le modèle).
- La lecture et la prédiction se font par morceaux (`--chunksize 2000` par défaut) pour rester sous 1 à 2 Go de RAM.

---

## 2. Procédure pas à pas sur machine fraîche

1. **Cloner le dépôt** et se placer à la racine :
   ```bash
   git clone <url-du-depot> hparis
   cd hparis
   ```
2. **Créer l’environnement Python et installer les dépendances** :
   ```bash
   python -m venv .venv
   # Windows PowerShell :
   .venv\Scripts\Activate.ps1
   # Linux / macOS :
   # source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Placer les données et le modèle** :
   - Copier `x_test_final.csv` dans `data/raw/x_test_final.csv`.
   - Copier `ensemble_v6.joblib` dans `models/ensemble_v6.joblib` (modèle par défaut de `live_predict`).
4. **Lancer la commande unique de prédiction (10 000 lignes)** :
   ```bash
   # Windows PowerShell :
   $env:PYTHONPATH="src"
   python -m hparis.live_predict --nrows 10000 --out submissions/live.csv
   ```
   ```bash
   # Linux / macOS :
   PYTHONPATH=src python -m hparis.live_predict --nrows 10000 --out submissions/live.csv
   ```

---

## 3. Durées mesurées (simulation clone frais)

Simulation réalisée dans `%TEMP%\livecheck` (clone local de `gemini/night-live`, uniquement `data/raw` en jonction et `models/ensemble.joblib` copié, **sans `data/external`**) :
- Ancien `models/ensemble.joblib` (2,53 Mo, sans `meta`/`bridge`/`intensity`) :
  - `unsup_predict --method ensemble --nrows 10000` : **2,7 s**.
  - `live_predict --nrows 10000 --chunksize 2000 --out submissions/live.csv` : vérifié sur clone frais juste après commit (voir rapport N3).
- Avec la v6 complète (`emobank_chunk_words=1`, `transfer_sent`, `intensity`, `bridge`, `fr_nrc`), prévoir un temps plus long (quelques dizaines de secondes à ~1-2 min sur 10 000 lignes) tout en restant largement sous la limite de la démo.

---

## 4. Liste de vérification avant 16h

- [ ] `models/ensemble_v6.joblib` présent et non vide (copié depuis la dernière version v6 validée).
- [ ] `data/raw/x_test_final.csv` présent.
- [ ] `PYTHONPATH=src` défini (ou `pip install -e .` exécuté).
- [ ] `python -m hparis.live_predict --nrows 10000 --out submissions/live.csv` s’exécute sans erreur ni accès réseau.
- [ ] Le fichier `submissions/live.csv` contient exactement 10 000 lignes, 3 colonnes (`id`, `valence_chunks_weighted_mean`, `arousal_chunks_weighted_mean`), aucun `NaN`, et toutes les valeurs dans `[0, 1]`.

---

## 5. Dépannage rapide

- **`FileNotFoundError: Model file not found: models/ensemble_v6.joblib`** : `models/` est ignoré par git. Copier `ensemble_v6.joblib` dans `models/`.
- **`ModuleNotFoundError: No module named 'hparis'`** : définir `PYTHONPATH=src` (ou exécuter `pip install -e . --no-deps`).
- **`ModuleNotFoundError: No module named 'nltk'` (ou `scipy`, `lightgbm`, `joblib`)** : réinstaller avec `pip install -r requirements.txt`.
- **Mémoire saturée (RAM < 2 Go)** : réduire la taille des morceaux avec `--chunksize 1000` ou `--chunksize 500`.
- **Vérifier le modèle complet sur tout `x_test_final.csv`** : passer `--nrows 0` (`python -m hparis.live_predict --nrows 0 --out submissions/final.csv`).

---

## 6. Ré-entraîner depuis zéro

Pour reconstruire intégralement `models/ensemble.joblib` et le manifeste `models/MANIFEST.json` en une seule commande (à partir des données brutes `data/raw/x_train_final.csv` et des ressources externes sous `data/external/`) :

```powershell
# Windows PowerShell :
$env:PYTHONPATH="src"
python -m hparis.train_v6
```

```bash
# Linux / macOS :
PYTHONPATH=src python -m hparis.train_v6
```

Cette commande vérifie d’abord la présence de toutes les ressources externes requises (avec indication de la source officielle en cas d’oubli), puis enchaîne en mémoire :
1. `emobank` (TF-IDF + Ridge sur EmoBank)
2. `transfer_fit` (scoreur NRC/CTX + indices EN sur EmoBank + ParlaSent EN)
3. `meta_fit --shrink 0.01` (MetaStack OOF sans fuite)
4. `ensemble_fit --v6` (assemblage final + pont français/italien)

- **Test de fumée rapide (~34 s)** : `python -m hparis.train_v6 --quick --out %TEMP%\v6_quick.joblib`
- **Durée complète estimée** : ~4 à 6 minutes sur la machine du concours.
- **Sorties** : `models/ensemble.joblib` et `models/MANIFEST.json` (date, graine, versions des ressources, fidélité du pont, durées par étape).

### Vérification de reproduction (29/11)

`python -m hparis.train_v6` lancé de zéro dans un worktree séparé : 595 s (emobank 28 s, transfer 72 s, meta 90 s, ensemble 404 s). Comparé au modèle de feat/v6 sur `sample_x_test` : corrélation 0,997 en valence, 1,000 en arousal (écart maximal 0,057). Mêmes contrôles : validité 11/11/12, AUC 0,497, A~longueur 0,033, Italie 8/8. L'écart en valence vient du modèle `transfer`, réentraîné par `train_v6` alors que la chaîne manuelle réutilisait le fichier existant.
