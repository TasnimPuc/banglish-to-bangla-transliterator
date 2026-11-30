"""Metrics (CER, WER, exact match) and the rule-based Avro Phonetic baseline."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _lev(a, b):
    try:
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.distance(a, b)
    except ImportError:
        prev = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            cur = [i]
            for j, y in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
            prev = cur
        return prev[-1]


def cer(hyp, ref):
    return float(sum(_lev(h, r) for h, r in zip(hyp, ref)) / max(sum(len(r) for r in ref), 1))


def wer(hyp, ref):
    return float(sum(_lev(h.split(), r.split()) for h, r in zip(hyp, ref)) / max(sum(len(r.split()) for r in ref), 1))


def scores(hyp, ref) -> dict:
    return dict(cer=cer(hyp, ref), wer=wer(hyp, ref), exact=float(np.mean([h == r for h, r in zip(hyp, ref)])))


def per_item_cer(hyp, ref):
    return np.array([_lev(h, r) / max(len(r), 1) for h, r in zip(hyp, ref)])


def avro(texts):
    """Avro Phonetic (the keyboard rules most Bangladeshi users type with); NFC-normalised output."""
    import unicodedata

    import avro as _avro
    return [unicodedata.normalize("NFC", _avro.parse(t)) for t in texts]


def by_length(src, hyps: dict, ref) -> pd.DataFrame:
    L = np.array([len(s) for s in src])
    bins = [0, 20, 40, 80, 160, 10_000]
    lab = ["≤20", "21–40", "41–80", "81–160", ">160"]
    b = np.digitize(L, bins[1:-1], right=True)
    rows = []
    for k, h in hyps.items():
        c = per_item_cer(h, ref)
        for i, name in enumerate(lab):
            m = b == i
            if m.any():
                rows.append(dict(system=k, length=name, n=int(m.sum()), cer=float(c[m].mean())))
    return pd.DataFrame(rows)
