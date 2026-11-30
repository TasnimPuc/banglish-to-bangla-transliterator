---
library_name: pytorch
language: [bn]
tags: [transliteration, banglish, romanized-bangla, bengali, seq2seq, transformer, character-level]
datasets: [aplycaebous/BanglaTLit, ai4bharat/Aksharantar]
license: mit
---
# Banglish → Bangla character-level Transformer

Encoder-decoder Transformer over characters that converts romanized Bangla (as typed on social media, e.g.
"ami valo achi", "kmn acho") into Bangla script. Trained on all labelled BanglaTLit sentences and all Aksharantar
Bengali word pairs, plus pseudo-sentences made of noised Aksharantar words.

- `banglish2bangla_char_transformer.pth`: `state_dict`, source / target character lists, architecture,
  max input length, beam size, deployment mode (sentence- or word-level, chosen on validation) and test metrics.
- Load with `src.serve.load_bundle(path)`, then call `src.serve.convert(bundle, ["ami valo achi"])` (GitHub repo).
- Results against the Avro Phonetic rules: see `results/REPORT.md` in the GitHub repo.
- Limits: English words in Banglish text are transliterated as BanglaTLit annotators did (e.g. "update" → "আপডেট").
  Names and rare spellings can be wrong.
- Data licences: BanglaTLit (MIT), Aksharantar (CC BY for manually collected data, CC0 for mined data).
