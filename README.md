# Banglish → Bangla Transliterator — char-level Transformer 🔤

![repo health](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/TasnimPuc/banglish-to-bangla-transliterator/main/.github/health/badge.json)

Turns romanized Bangla as people actually type it ("ami valo achi", "kmn acho", "kal office e dekha hobe") into Bangla
script ("আমি ভালো আছি"), with a character-level Transformer encoder-decoder trained from scratch.

- **All the labelled data.**
  - **BanglaTLit:** 42 k social-media sentences with human Bangla, annotated and verified by experts.
  - **Aksharantar:** 1.2 M Bengali word pairs.
  - **Pseudo-sentences:** built from noised Aksharantar words, so the attention learns to align over whole sentences.
- **Banglish-style noise.** Formal romanizations ("bhalobasha") are randomly rewritten the way people type them
  ("valobasa", "kmon"), so the model learns informal spellings.
- **Honest comparison.** On the official BanglaTLit and Aksharantar test sets, the model is compared with Avro
  Phonetic (the rule-based keyboard most people use).
  - The model runs in three settings: greedy, beam search, and word-by-word (no context). The word-by-word run shows
    what sentence context adds.
  - Any training pair that also appears in val / test is removed.
- **Resume anywhere.** Fully deterministic batch plan and dropout stream. The full training state goes to your GCS
  bucket (created on first use) every 500 steps, and a killed session continues from the exact step.

## Run on Kaggle (~2–3 h on one T4, resumable)
1. Import `notebooks/kaggle_run.ipynb`. Set GPU T4 and Internet On.
2. Optional:
   - **Checkpoints:** add the GCS add-on (Cloud Storage) and keep `project_id`.
   - **Shorter sessions:** set `stop_after_steps` to split training over sessions.
   - **Publishing:** add the `HF_TOKEN` secret and set `HF_USER`.
3. Run All. Then download `results_for_github.zip` and unzip it here as `results/`.

## Streamlit demo
```bash
pip install -r requirements.txt
MODEL_ID=HF_USER/banglish-to-bangla-char-transformer streamlit run app/streamlit_app.py     # or MODEL_ID=model
```

## Use in Python
```python
from src.serve import load_bundle, convert
m = load_bundle("model/banglish2bangla_char_transformer.pth")
convert(m, ["ami valo achi", "tumi kobe asbe?"])
```

## Model file
- `banglish2bangla_char_transformer.pth`: weights, source / target character vocabularies, architecture, beam size,
  deployment mode (sentence- or word-level, picked on validation) and test metrics.

## Results
See **[results/REPORT.md](results/REPORT.md)**: CER / WER / exact match on both test sets for Avro and every decoding
mode, error by sentence length, training curves and side-by-side examples.

## Local / CI
```bash
python -m pytest -q             # synthetic data: loading, leakage removal, noise, decoding, exact resume, notebook steps, bundle
python tools/build_notebook.py  # regenerate the Kaggle notebook after editing the code
```
CI: `move_to_.github/workflows/` → move to `.github/workflows/`.

## Data & licences
- **BanglaTLit:** Fahim et al., *BanglaTLit: A Benchmark Dataset for Back-Transliteration of Romanized Bangla*,
  Findings of EMNLP 2024 (HF `aplycaebous/BanglaTLit`, MIT).
- **Aksharantar:** AI4Bharat (HF `ai4bharat/Aksharantar`, `ben.zip`). Licensed CC BY for manually collected data and
  CC0 for mined data.
- **Avro Phonetic:** the `avro.py` package (MIT).

**Limitations**
- Proper nouns, rare words and heavy abbreviations ("tnx", "plz") are the main error sources.
- English words inside Banglish follow the annotators' convention and come out in Bangla script (e.g. "update" →
  "আপডেট").
