"""Synthetic Banglish data whose Bangla side comes from Avro rules: checks loading of both published layouts,
normalisation + leakage removal, spelling noise, decoding (greedy == beam-1, chunking), exact resume, the notebook
steps end-to-end and the saved bundle."""
import io
import json
import random
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.config import Config

SYL = ["ka", "ki", "ko", "ma", "mi", "mo", "na", "ni", "ra", "ro", "sa", "ta", "ti", "da", "la", "pa", "ba", "ja", "ga"]


def words(n, seed):
    r = random.Random(seed)
    return ["".join(r.choice(SYL) for _ in range(r.randint(1, 3))) for _ in range(n)]


def make_inputs(root, n_sent=600, n_word=3000):
    import avro
    root.mkdir(parents=True, exist_ok=True)
    r = random.Random(0)
    vocab = sorted(set(words(300, 1)))
    for split, n in (("train", n_sent), ("val", 60), ("test", 80)):
        rows = []
        for i in range(n):
            s = " ".join(r.choice(vocab) for _ in range(r.randint(2, 6)))
            rows.append(dict(id=f"{split}{i}", text_transliterated=s.capitalize(), text_bengali=avro.parse(s)))
        if split == "train":                                     # unlabelled rows (BanglaTLit-PT) + a test leak
            rows.append(dict(id="x", text_transliterated="ami", text_bengali=np.nan))
        df = pd.DataFrame(rows)
        if split == "train":
            df.loc[len(df)] = dict(id="leak", text_transliterated="LEAK", text_bengali="লীক")
        if split == "test":
            df.loc[len(df)] = dict(id="leak", text_transliterated="leak", text_bengali="লীক")
        name = {"train": "BanglaTLit_train.csv", "val": "BanglaTLiT_val.csv", "test": "BanglaTLiT_test.csv"}[split]
        df.to_csv(root / name, index=False)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for split, n, sd in (("train", n_word, 2), ("valid", 100, 3), ("test", 120, 4)):
            lines = [json.dumps({"unique_identifier": f"ben{i}", "native word": avro.parse(w), "english word": w,
                                 "source": "x", "score": None}, ensure_ascii=False) for i, w in enumerate(words(n, sd))]
            z.writestr(f"ben/ben_{split}.json", "\n".join(lines))
    (root / "ben.zip").write_bytes(buf.getvalue())


def _cfg(tmp, **kw):
    base = dict(work_dir=str(tmp / "o"), local_dirs=[str(tmp / "in")], download=False, d_model=64, heads=4, enc_layers=2,
                dec_layers=2, ff=128, epochs=6, tokens_per_batch=3000, lr=3e-3, concat_sents=1500, warmup=50, eval_every=40, ckpt_every=20,
                val_eval_n=50, sent_oversample=2, beam=3, local_store=str(tmp / "bucket"))
    base.update(kw)
    return Config(**base)


@pytest.fixture
def data_dir(tmp_path):
    make_inputs(tmp_path / "in")
    return tmp_path


def test_data_loading_and_noise(data_dir):
    from src import data
    df = data.build(_cfg(data_dir), data_dir / "o")
    t = data.summary(df).set_index(["kind", "split"])["pairs"]
    assert t["sent", "train"] == 600 and t["sent", "test"] == 81 and t["word", "val"] > 50
    assert not ((df.split == "train") & (df.src == "leak")).any()          # leaked pair removed (case-insensitive)
    assert df.src.str.match(r"^[a-z ]+$").all() and (df.src.str.lower() == df.src).all()
    r1, r2 = random.Random(5), random.Random(5)
    assert [data.noisy("bhalobasha", r1, 1.0) for _ in range(20)] == [data.noisy("bhalobasha", r2, 1.0) for _ in range(20)]
    assert any(data.noisy("bhalobasha", random.Random(i), 1.0) != "bhalobasha" for i in range(10))


def test_decoding():
    import torch
    from src.model import CharTransformer, Vocab, beam_search, chunks, greedy, pad, transliterate
    assert chunks("a b c", 10) == ["a b c"]
    assert all(len(c) <= 10 for c in chunks("hello world this is long xxxxxxxxxxxxxxx", 10))
    assert " ".join(chunks("aa bb cc dd", 5)) == "aa bb cc dd"
    sv, tv = Vocab(list("abc ")), Vocab(list("অআই "))
    torch.manual_seed(0)
    m = CharTransformer(len(sv), len(tv), 32, 4, 1, 1, 64, 0.0).eval()
    src = pad([sv.encode("abca", eos=True), sv.encode("cb", eos=True)], "cpu")
    assert greedy(m, src, 12)[0][:5] == beam_search(m, src, 12, k=1)[0][:5]
    out = transliterate(m, sv, tv, ["ab " * 40], "cpu", max_chars=20)
    assert len(out) == 1 and isinstance(out[0], str)


def test_kv_cache_matches_full_decoder():
    import torch
    from src.model import BOS, CharTransformer, _Cache, pad
    torch.manual_seed(0)
    m = CharTransformer(40, 50, 64, 4, 2, 3, 128, 0.1).eval()
    src = pad([[5, 6, 7, 8, 9, 2], [10, 11, 2]], "cpu")
    tgt = torch.tensor([[BOS, 12, 13, 14, 15], [BOS, 20, 21, 22, 23]])
    with torch.no_grad():
        full = m(src, tgt)
        c = _Cache(m, *m.encode(src))
        inc = torch.stack([c.step(tgt[:, i]) for i in range(tgt.size(1))], 1)
    assert torch.allclose(full, inc, atol=1e-5)


def test_resume_equals_uninterrupted(data_dir):
    import shutil

    import torch
    from src import data
    from src.store import LocalStore
    from src.train import train
    torch.set_num_threads(1)
    cfg = _cfg(data_dir, epochs=2, eval_every=10, ckpt_every=10)
    df = data.build(cfg, data_dir / "o")
    full = train(cfg, df, data_dir / "a", LocalStore(data_dir / "b1"))
    cfg.stop_after_steps = 12
    st = LocalStore(data_dir / "b2")
    assert train(cfg, df, data_dir / "c", st) is None
    shutil.rmtree(data_dir / "c")                                             # new session: only the bucket survives
    cfg.stop_after_steps = 0
    res = train(cfg, df, data_dir / "c", st)
    assert res[5] == full[5] and (res[3]["source"] == "checkpoint").sum() >= 1
    a, b = full[0].state_dict(), res[0].state_dict()
    assert all(torch.allclose(a[k], b[k], atol=1e-5) for k in a)


def test_notebook_end_to_end_and_bundle(data_dir):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from nbsteps import exec_steps
    pipe = Path(__file__).resolve().parents[1] / "src" / "pipeline.py"
    cfg = _cfg(data_dir, stop_after_steps=30, epochs=20, d_model=96, ff=256, dropout=0.0, label_smoothing=0.0, eval_every=200)
    with pytest.raises(Exception, match="paused"):
        exec_steps(pipe, cfg)
    cfg.stop_after_steps = 0
    s = exec_steps(pipe, cfg)["result"]
    res = pd.DataFrame(s["results"]).set_index(["test", "system"])
    ours = res.loc[("BanglaTLit (sentences)", "Char-Transformer (beam 3)"), "cer"]
    words_cer = res.loc[("Aksharantar (words)", "Char-Transformer (beam 3)"), "cer"]
    assert ours < 0.6 and words_cer < 0.3, (ours, words_cer)                  # learned something on a tiny model
    assert ("BanglaTLit (sentences)", "Char-Transformer (word-by-word)") in res.index
    out = Path(cfg.work_dir)
    for f in ("model/banglish2bangla_char_transformer.pth", "report/REPORT.md", "report/figures/training.png",
              "report/figures/cer_by_length.png"):
        assert (out / f).exists(), f
    from src.serve import convert, load_bundle
    b = load_bundle(str(out / "model" / "banglish2bangla_char_transformer.pth"))
    got = convert(b, ["Kami Tora", "ma " * 200])
    assert len(got) == 2 and all(isinstance(g, str) and g for g in got)
