"""Training with length-bucketed token-budget batches, a deterministic batch plan (exact resume from any step),
mixed precision, inverse-sqrt warm-up schedule, periodic validation CER (best weights kept) and bucket checkpoints."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .data import noisy
from .evaluate import cer
from .model import PAD, CharTransformer, Vocab, pad, transliterate

log = logging.getLogger(__name__)


def build_model(cfg, sv, tv):
    return CharTransformer(len(sv), len(tv), cfg.d_model, cfg.heads, cfg.enc_layers, cfg.dec_layers, cfg.ff, cfg.dropout)


def epoch_plan(lengths, cfg, epoch):
    """Deterministic list of index batches for one epoch (sort within shuffled pools, cut by token budget)."""
    rng = np.random.default_rng(cfg.seed + epoch)
    idx = rng.permutation(len(lengths))
    pool = 20_000
    batches = []
    for s in range(0, len(idx), pool):
        p = idx[s:s + pool]
        p = p[np.argsort(lengths[p], kind="stable")]
        cur, mx = [], 0
        for i in p:
            L = lengths[i]
            if cur and max(mx, L) * (len(cur) + 1) > cfg.tokens_per_batch:
                batches.append(cur); cur, mx = [], 0
            cur.append(int(i)); mx = max(mx, L)
        if cur:
            batches.append(cur)
    order = rng.permutation(len(batches))
    return [batches[i] for i in order]


def _save(path, obj):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train(cfg, df: pd.DataFrame, out_dir: Path, store=None, device="cpu"):
    """-> (model with best validation weights, src vocab, tgt vocab, history) or None when paused."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tr = df[df.split == "train"]
    sv, tv = Vocab.build(tr.src), Vocab.build(tr.tgt)
    sent, word = tr[tr.kind == "sent"], tr[tr.kind == "word"]
    src = list(sent.src) * cfg.sent_oversample + list(word.src)
    tgt = list(sent.tgt) * cfg.sent_oversample + list(word.tgt)
    is_word = np.r_[np.zeros(len(sent) * cfg.sent_oversample, bool), np.ones(len(word), bool)]
    if cfg.concat_sents and len(word):
        g, rr = np.random.default_rng(cfg.seed), random.Random(cfg.seed)
        ws, wt = list(word.src), list(word.tgt)
        for _ in range(cfg.concat_sents):
            j = g.integers(0, len(ws), g.integers(2, 9))
            src.append(" ".join(noisy(ws[i], rr, cfg.noise_p) for i in j)); tgt.append(" ".join(wt[i] for i in j))
        is_word = np.r_[is_word, np.zeros(cfg.concat_sents, bool)]
    lengths = np.array([len(s) + len(t) + 2 for s, t in zip(src, tgt)])
    plans = {}

    def plan(ep):
        if ep not in plans:
            plans.clear()
            plans[ep] = epoch_plan(lengths, cfg, ep)
        return plans[ep]

    counts = [len(plan(e)) for e in range(cfg.epochs)]           # batches per epoch differ slightly
    starts = np.r_[0, np.cumsum(counts)]
    per_epoch = float(np.mean(counts))
    total = int(starts[-1])
    va = df[df.split == "val"]
    vs = pd.concat([va[va.kind == k].sample(min(cfg.val_eval_n, (va.kind == k).sum()), random_state=cfg.seed)
                    for k in ("sent", "word") if (va.kind == k).any()])
    torch.manual_seed(cfg.seed)
    model = build_model(cfg, sv, tv).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9, 0.98), eps=1e-9, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / cfg.warmup, math.sqrt(cfg.warmup / (s + 1))))
    cuda = device.type == "cuda" if hasattr(device, "type") else str(device).startswith("cuda")
    scaler = torch.amp.GradScaler(enabled=cuda)
    crit = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=cfg.label_smoothing)
    fp = hashlib.sha1(json.dumps(dict(n=len(src), sv=len(sv), tv=len(tv), d=cfg.d_model, h=cfg.heads, e=cfg.enc_layers,
                                      dl=cfg.dec_layers, ff=cfg.ff, ep=cfg.epochs, tpb=cfg.tokens_per_batch, lr=cfg.lr,
                                      w=cfg.warmup, ns=cfg.noise_p, cs=cfg.concat_sents, s=cfg.seed, os=cfg.sent_oversample),
                                 sort_keys=True).encode()).hexdigest()[:8]
    key = f"ckpt/{cfg.run_name}-{fp}/last.pt"
    local = out_dir / "last.pt"
    st = dict(step=0, best=math.inf, best_step=0, hist=[], best_state=None)
    if not local.exists() and store is not None and store.get(key, local):
        log.info("RESUME: checkpoint downloaded from %s", store.uri(key))
    if local.exists():
        ck = torch.load(local, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        st = ck["state"]
        for h in st["hist"]:
            h["source"] = "checkpoint"
        log.info("resumed at step %d / %d (best val CER %.4f @ %d)", st["step"], total, st["best"], st["best_step"])

    def validate():
        res = {}
        for k in ("sent", "word"):
            v = vs[vs.kind == k]
            if len(v):
                hyp = transliterate(model, sv, tv, list(v.src), device, cfg.max_chars)
                res[k] = cer(hyp, list(v.tgt))
        model.train()
        return res

    def save():
        _save(local, dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                          scaler=scaler.state_dict(), state=st))
        if store is not None:
            store.put(local, key)

    model.train()
    t0, run, nb, here = time.time(), 0.0, 0, 0
    while st["step"] < total:
        ep = int(np.searchsorted(starts, st["step"], side="right") - 1)
        b = plan(ep)[st["step"] - starts[ep]]
        rng = random.Random(cfg.seed * 1_000_003 + st["step"])
        s_ids = [sv.encode(noisy(src[i], rng, cfg.noise_p) if is_word[i] else src[i], eos=True) for i in b]
        t_ids = [tv.encode(tgt[i], bos=True, eos=True) for i in b]
        S, T = pad(s_ids, device), pad(t_ids, device)
        torch.manual_seed(cfg.seed + 7919 * st["step"])                 # dropout stream fixed per step -> exact resume
        with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            logits = model(S, T[:, :-1])
            loss = crit(logits.float().reshape(-1, logits.size(-1)), T[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        st["step"] += 1; here += 1
        run += loss.item(); nb += 1
        last = st["step"] >= total
        pause = bool(cfg.stop_after_steps) and here >= cfg.stop_after_steps and not last
        if st["step"] % cfg.eval_every == 0 or last or pause:
            v = validate()
            score = float(np.mean(list(v.values())))
            if score < st["best"]:
                st.update(best=score, best_step=st["step"],
                          best_state={k: t.detach().cpu().clone() for k, t in model.state_dict().items()})
            st["hist"].append(dict(step=st["step"], epoch=round(st["step"] / per_epoch, 3), train_loss=run / max(nb, 1),
                                   val_cer_sent=v.get("sent"), val_cer_word=v.get("word"), lr=sched.get_last_lr()[0],
                                   sec=round(time.time() - t0, 1), source="this session"))
            log.info("step %d/%d (ep %.2f) loss %.3f | val CER sent %.4f word %.4f", st["step"], total,
                     st["step"] / per_epoch, run / max(nb, 1), v.get("sent", float("nan")), v.get("word", float("nan")))
            run, nb, t0 = 0.0, 0, time.time()
        if st["step"] % cfg.ckpt_every == 0 or last or pause:
            save()
        if pause:
            pd.DataFrame(st["hist"]).to_csv(out_dir / "history.csv", index=False)
            log.info("paused after %d steps this session (%d/%d); run again to continue", here, st["step"], total)
            return None
    pd.DataFrame(st["hist"]).to_csv(out_dir / "history.csv", index=False)
    best = copy.deepcopy(model)
    if st["best_state"] is not None:
        best.load_state_dict(st["best_state"])
    return best.eval(), sv, tv, pd.DataFrame(st["hist"]), st["best_step"], total
