"""Figures + results/REPORT.md (aggregate results and a few public test examples)."""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def history_plot(h: pd.DataFrame, path):
    if "step" not in h:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    ax[0].plot(h["step"], h["train_loss"], lw=1)
    ax[0].set_title("training loss (label-smoothed CE)", loc="left"); ax[0].set_xlabel("step")
    for c, lab in (("val_cer_sent", "sentences (BanglaTLit val)"), ("val_cer_word", "words (Aksharantar val)")):
        if c in h and h[c].notna().any():
            ax[1].plot(h["step"], h[c], lw=1, marker=".", label=lab)
    ax[1].set_title("validation CER (greedy)", loc="left"); ax[1].set_xlabel("step"); ax[1].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def length_plot(bl: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    order = ["≤20", "21–40", "41–80", "81–160", ">160"]
    for k, g in bl.groupby("system", sort=False):
        g = g.set_index("length").reindex([o for o in order if o in set(g.length)])
        ax.plot(g.index, 100 * g["cer"], marker="o", lw=1.2, label=k)
    ax.set_xlabel("input length (characters)"); ax.set_ylabel("CER, %")
    ax.set_title("BanglaTLit test: error by sentence length", loc="left"); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def _md(df, f=".3f"):
    return df.to_markdown(index=False, floatfmt=f)


def build(out: Path, s: dict, data_tab, res, examples):
    rep = Path(out) / "report"
    (rep / "figures").mkdir(parents=True, exist_ok=True)
    for f in Path(out, "figures").glob("*.png"):
        shutil.copy(f, rep / "figures" / f.name)
    md = f"""# Banglish → Bangla transliterator — results

Character-level Transformer ({s['params_m']:.1f} M parameters, {s['arch']}) trained on every labelled BanglaTLit sentence
and every Aksharantar Bengali word pair. Best checkpoint: step {s['best_step']:,} of {s['total_steps']:,}.
Deployment mode chosen on validation: **{s['mode']}-level** decoding. Device: {s['device']} · runtime {s['runtime_min']} min.

## Data
{_md(data_tab, '.1f')}

## Test results (lower CER / WER is better)
- **BanglaTLit test**: real romanized Bangla from social media, sentence level (the target task).
- **Aksharantar test**: single words in standard romanization.
- *Avro Phonetic* = the rule-based keyboard layout; *word-by-word* = our model on each word separately (no sentence
  context); *beam* = beam search with {s['beam']} beams.

{_md(res)}

![length](figures/cer_by_length.png)
![history](figures/training.png)

## Examples (BanglaTLit test)
{examples.to_markdown(index=False)}

## Notes
- Inputs are lower-cased and Unicode-normalised (NFC). Avro is case-sensitive and gets the lower-cased text, as people
  type Banglish.
- Training pairs that also occur in val / test were removed before training.
"""
    (rep / "REPORT.md").write_text(md, encoding="utf-8")
