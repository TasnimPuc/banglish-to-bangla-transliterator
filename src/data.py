"""Data: BanglaTLit (romanized Bangla sentences -> Bangla, human-annotated) and Aksharantar Bengali (romanized word ->
Bangla word). Found under /kaggle/input or downloaded (Hugging Face, GitHub fallback), normalised, de-duplicated
against the test sets and cached in the bucket."""
from __future__ import annotations

import hashlib
import io
import json
import logging
import random
import re
import unicodedata
import zipfile
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)
BTL_FILES = {"train": "BanglaTLit_train.csv", "val": "BanglaTLiT_val.csv", "test": "BanglaTLiT_test.csv"}
WS = re.compile(r"\s+")


def norm_src(s: str) -> str:
    return WS.sub(" ", unicodedata.normalize("NFC", str(s)).lower()).strip()


def norm_tgt(s: str) -> str:
    return WS.sub(" ", unicodedata.normalize("NFC", str(s))).strip()


def _find(cfg, name) -> Path | None:
    for d in cfg.local_dirs:
        d = Path(d)
        if d.exists():
            for p in d.rglob("*"):
                if p.is_file() and p.name.lower() == name.lower():
                    return p
    return None


def _hf(repo, filename, out):
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo, filename, repo_type="dataset", cache_dir=str(Path(out) / "hf")))


def _btl_file(cfg, split, out) -> Path:
    name = BTL_FILES[split]
    p = _find(cfg, name)
    if p is not None or not cfg.download:
        if p is None:
            raise FileNotFoundError(name)
        return p
    try:
        return _hf(cfg.btl_repo, name, out)
    except Exception as e:                                      # GitHub mirror of the same files
        log.warning("HF download of %s failed (%s); trying GitHub", name, e)
        import requests
        r = requests.get(cfg.btl_github + name, timeout=300)
        r.raise_for_status()
        dst = Path(out) / "raw" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(r.content)
        return dst


def load_btl(cfg, out) -> dict:
    res = {}
    for split in BTL_FILES:
        df = pd.read_csv(_btl_file(cfg, split, out))
        df = df.dropna(subset=["text_transliterated", "text_bengali"])
        res[split] = pd.DataFrame({"src": df["text_transliterated"].map(norm_src), "tgt": df["text_bengali"].map(norm_tgt)})
    return res


def _read_json_any(b: bytes) -> pd.DataFrame:
    t = b.decode("utf-8")
    try:
        return pd.read_json(io.StringIO(t), lines=True)
    except ValueError:
        j = json.loads(t)
        return pd.DataFrame(j if isinstance(j, list) else j.get("data", j))


def load_aks(cfg, out) -> dict:
    p = _find(cfg, "ben.zip")
    if p is None:
        p = _hf(cfg.aks_repo, "ben.zip", out) if cfg.download else None
    if p is None:
        raise FileNotFoundError("ben.zip (Aksharantar)")
    res = {}
    with zipfile.ZipFile(p) as z:
        for n in z.namelist():
            m = re.search(r"_(train|valid|val|test)\.json$", n)
            if not m:
                continue
            df = _read_json_any(z.read(n))
            split = {"valid": "val"}.get(m.group(1), m.group(1))
            res[split] = pd.DataFrame({"src": df["english word"].map(norm_src), "tgt": df["native word"].map(norm_tgt)})
    return res


def build(cfg, out, store=None) -> pd.DataFrame:
    """-> one frame [src, tgt, kind (sent|word), split]."""
    key_src = json.dumps([cfg.use_aksharantar, cfg.max_chars, cfg.btl_repo, cfg.aks_repo, 2])
    fp = hashlib.sha1(key_src.encode()).hexdigest()[:8]
    local = Path(out) / "data" / f"pairs_{fp}.csv.gz"
    if not local.exists() and store is not None and store.get(f"data/{local.name}", local):
        log.info("RESUME: pairs cache from the bucket")
    if local.exists():
        return pd.read_csv(local, keep_default_na=False)
    parts = [d.assign(kind="sent", split=s) for s, d in load_btl(cfg, out).items()]
    if cfg.use_aksharantar:
        parts += [d.assign(kind="word", split=s) for s, d in load_aks(cfg, out).items()]
    df = pd.concat(parts, ignore_index=True)
    df = df[(df.src.str.len() > 0) & (df.tgt.str.len() > 0)]
    held = set(zip(df.loc[df.split != "train", "kind"], df.loc[df.split != "train", "src"]))
    tr = df.split == "train"
    leak = tr & pd.Series(list(zip(df.kind, df.src)), index=df.index).isin(held)
    log.info("removed %d training pairs that also occur in val/test", int(leak.sum()))
    df = df[~leak]
    df = df[~((df.split == "train") & (df.src.str.len() > cfg.max_chars))].drop_duplicates(["kind", "split", "src", "tgt"])
    local.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(local, index=False)
    if store is not None:
        store.put(local, f"data/{local.name}")
    return df.reset_index(drop=True)


def summary(df) -> pd.DataFrame:
    g = df.groupby(["kind", "split"])
    return pd.DataFrame({"pairs": g.size(), "mean_src_chars": g.src.apply(lambda s: s.str.len().mean()).round(1)}).reset_index()


# --- Banglish-style spelling noise for formal romanizations (Aksharantar) ---
_RULES = [("bh", "v"), ("ph", "f"), ("sh", "s"), ("aa", "a"), ("ee", "i"), ("oo", "u"), ("kh", "k"), ("w", "o"),
          ("z", "j"), ("y", "i"), ("o", "u"), ("th", "t"), ("dh", "d"), ("chh", "ch")]
_V = set("aeiou")


def noisy(word: str, rng: random.Random, p: float) -> str:
    if rng.random() >= p or len(word) < 3:
        return word
    w = word
    for a, b in rng.sample(_RULES, k=2):
        if a in w and rng.random() < 0.7:
            w = w.replace(a, b, 1)
    if rng.random() < 0.25 and len(w) > 4:                       # chat-style vowel drop: kemon -> kmon
        idx = [i for i in range(1, len(w) - 1) if w[i] in _V and w[i - 1] not in _V and w[i + 1] not in _V]
        if idx:
            i = rng.choice(idx)
            w = w[:i] + w[i + 1:]
    return w
