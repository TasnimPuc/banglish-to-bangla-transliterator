"""Model bundle (.pth) and inference helpers, shared by the pipeline and the Streamlit app."""
from __future__ import annotations

import torch

from .data import norm_src
from .model import CharTransformer, Vocab, transliterate, word_by_word

ARCH = ("d_model", "heads", "enc_layers", "dec_layers", "ff")


def make_bundle(cfg, model, sv, tv, metrics=None, mode="sentence") -> dict:
    return dict(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}, src_chars=sv.itos, tgt_chars=tv.itos,
                arch={k: getattr(cfg, k) for k in ARCH}, max_chars=cfg.max_chars, beam=cfg.beam, mode=mode, metrics=metrics or {})


def load_bundle(path_or_obj, device="cpu"):
    b = path_or_obj if isinstance(path_or_obj, dict) else torch.load(path_or_obj, map_location="cpu", weights_only=False)
    sv, tv = Vocab([]), Vocab([])
    sv.itos, tv.itos = list(b["src_chars"]), list(b["tgt_chars"])
    sv.stoi, tv.stoi = {c: i for i, c in enumerate(sv.itos)}, {c: i for i, c in enumerate(tv.itos)}
    m = CharTransformer(len(sv), len(tv), dropout=0.0, **b["arch"])
    m.load_state_dict(b["state_dict"])
    return m.to(device).eval(), sv, tv, b


def convert(bundle_tuple, texts, beam=None, device="cpu"):
    """Raw Banglish strings -> Bangla (each line handled separately)."""
    m, sv, tv, b = bundle_tuple
    fn = word_by_word if b.get("mode") == "word" else transliterate
    return fn(m, sv, tv, [norm_src(t) for t in texts], device, b["max_chars"], beam or b["beam"])
