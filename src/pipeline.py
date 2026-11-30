"""BanglaTLit + Aksharantar -> Avro baseline -> char-level Transformer (resumable) -> sentence / word test sets
(greedy, beam, word-by-word) -> error analysis -> .pth + report."""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import data, evaluate, report, serve
from .config import Config
from .model import transliterate, word_by_word
from .train import train

log = logging.getLogger("translit")


def _hf_token(cfg):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(cfg.hf_token_secret)
    except Exception:
        return os.environ.get(cfg.hf_token_secret)


def run(cfg: Config) -> dict:
    t0 = time.time()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    for noisy in ("httpx", "httpcore", "huggingface_hub", "urllib3", "filelock", "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    out = Path(cfg.work_dir)
    for d_ in ("figures", "model", "report", "tables"):
        (out / d_).mkdir(parents=True, exist_ok=True)
    store = None
    if cfg.project_id or cfg.local_store:
        from .store import make_store
        store = make_store(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # %% Data | All labelled BanglaTLit sentences (social-media Banglish → Bangla) and all Aksharantar Bengali word pairs; normalised, de-duplicated against val/test, cached in the bucket.
    # show: data_tab
    # show: df[(df.kind == "sent") & (df.split == "test")].sample(5, random_state=1)
    df = data.build(cfg, out, store)
    data_tab = data.summary(df)
    test = {k: df[(df.split == "test") & (df.kind == k)] for k in ("sent", "word")}
    if cfg.test_max:
        test = {k: v.head(cfg.test_max) for k, v in test.items()}

    # %% Baseline: Avro Phonetic | The rule-based phonetic layout used by most Bangladeshi typists, on both test sets.
    # show: pd.DataFrame(rows)
    hyps = {k: {} for k in test}
    rows = []
    for k, v in test.items():
        if len(v):
            hyps[k]["Avro Phonetic (rules)"] = evaluate.avro(list(v.src))
            rows.append(dict(test=k, system="Avro Phonetic (rules)", **evaluate.scores(hyps[k]["Avro Phonetic (rules)"], list(v.tgt))))

    # %% Train the char-level Transformer (resumable) | Token-budget batches; Banglish-style spelling noise on word inputs; validation CER every few hundred steps (best kept); full state to the bucket.
    # show: hist.tail(10)
    got = train(cfg, df, out / "ckpt", store, device)
    if got is None:
        return {"status": "paused: checkpoint saved to the bucket - Run All again to continue"}
    model, sv, tv, hist, best_step, total = got
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    report.history_plot(hist, out / "figures" / "training.png")

    # %% Test results | Greedy and beam search, sentence level and word-by-word (shows what sentence context adds).
    # show: res
    for k, v in test.items():
        if not len(v):
            continue
        src, ref = list(v.src), list(v.tgt)
        log.info("test %s (%d): greedy", k, len(src))
        hyps[k]["Char-Transformer (greedy)"] = transliterate(model, sv, tv, src, device, cfg.max_chars, 1, progress=True)
        log.info("test %s: beam %d", k, cfg.beam)
        hyps[k][f"Char-Transformer (beam {cfg.beam})"] = transliterate(model, sv, tv, src, device, cfg.max_chars, cfg.beam, progress=True)
        if k == "sent":
            log.info("test %s: word-by-word", k)
            hyps[k]["Char-Transformer (word-by-word)"] = word_by_word(model, sv, tv, src, device, cfg.max_chars, cfg.beam, progress=True)
        for name, h in hyps[k].items():
            if name != "Avro Phonetic (rules)":
                rows.append(dict(test=k, system=name, **evaluate.scores(h, ref)))
    vv = df[(df.split == "val") & (df.kind == "sent")]
    mode = "sentence"
    if len(vv):                                                   # deployment mode chosen on validation, not test
        c_s = evaluate.cer(transliterate(model, sv, tv, list(vv.src), device, cfg.max_chars, cfg.beam), list(vv.tgt))
        c_w = evaluate.cer(word_by_word(model, sv, tv, list(vv.src), device, cfg.max_chars, cfg.beam), list(vv.tgt))
        mode = "sentence" if c_s <= c_w else "word"
        log.info("validation CER: sentence %.4f | word-by-word %.4f -> deploy mode '%s'", c_s, c_w, mode)
    res = pd.DataFrame(rows)
    res["test"] = res["test"].map({"sent": "BanglaTLit (sentences)", "word": "Aksharantar (words)"})
    res.to_csv(out / "tables" / "test_metrics.csv", index=False)

    # %% Error analysis | CER by input length and side-by-side examples from the public test set.
    # show: examples
    st_ = test["sent"]
    bl = evaluate.by_length(list(st_.src), hyps["sent"], list(st_.tgt))
    bl.to_csv(out / "tables" / "cer_by_length.csv", index=False)
    report.length_plot(bl, out / "figures" / "cer_by_length.png")
    best_name = f"Char-Transformer (beam {cfg.beam})"
    ex = st_.assign(avro=hyps["sent"]["Avro Phonetic (rules)"], ours=hyps["sent"][best_name])
    ex = ex[ex.src.str.len().between(15, 90)].sample(min(12, len(ex)), random_state=cfg.seed)
    examples = pd.DataFrame({"Banglish": ex.src, "Avro": ex.avro, "ours": ex.ours, "reference": ex.tgt})

    # %% Export + report | `.pth` (weights + both character vocabularies + architecture), metrics, report; optional Hub upload; copy to the bucket.
    metrics = {f"{r['test']} · {r['system']}": {k: r[k] for k in ("cer", "wer", "exact")} for r in res.to_dict("records")}
    bundle = serve.make_bundle(cfg, model, sv, tv, metrics, mode)
    torch.save(bundle, out / "model" / "banglish2bangla_char_transformer.pth")
    s = dict(params_m=n_params, arch=f"d={cfg.d_model}, {cfg.enc_layers}+{cfg.dec_layers} layers, {cfg.heads} heads",
             best_step=int(best_step), total_steps=int(total), beam=cfg.beam, mode=mode, device=str(device),
             runtime_min=round((time.time() - t0) / 60, 1), results=res.to_dict("records"), config=cfg.to_dict())
    (out / "metrics.json").write_text(json.dumps(s, indent=1, default=float))
    report.build(out, s, data_tab, res, examples)
    import shutil
    for f in ("test_metrics.csv", "cer_by_length.csv"):
        shutil.copy(out / "tables" / f, out / "report" / f)
    tok_hf = _hf_token(cfg)
    if tok_hf and (cfg.hub_model_repo or cfg.hub_space_repo):
        from .hub import push_all
        s["hub"] = push_all(cfg, out, tok_hf)
    if store is not None:
        store.put_dir(out / "report", f"runs/{cfg.run_name}/report")
        store.put(out / "model" / "banglish2bangla_char_transformer.pth", f"runs/{cfg.run_name}/model/banglish2bangla_char_transformer.pth")
    log.info("DONE in %.1f min | %s", s["runtime_min"],
             res[res.system == best_name][["test", "cer", "wer"]].round(4).to_dict("records"))
    return s
