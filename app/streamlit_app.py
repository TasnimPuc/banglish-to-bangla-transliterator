"""Streamlit: type Banglish, get Bangla.

    MODEL_ID=your-hf-user/banglish-to-bangla-char-transformer streamlit run app/streamlit_app.py    # or MODEL_ID=model
"""
import os
import sys
from pathlib import Path

for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]):
    sys.path.insert(0, str(p))

import streamlit as st

from src.serve import convert, load_bundle

MODEL_ID = os.environ.get("MODEL_ID", "model")
NAME = "banglish2bangla_char_transformer.pth"
st.set_page_config(page_title="Banglish → বাংলা", page_icon="🔤", layout="centered")


@st.cache_resource
def bundle():
    path = Path(MODEL_ID) / NAME
    if not path.exists():
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(MODEL_ID, NAME)
    return load_bundle(str(path))


st.title("🔤 Banglish → বাংলা")
st.caption("ক্যারেক্টার-লেভেল Transformer · BanglaTLit + Aksharantar ডেটায় ট্রেইন করা। প্রতিটা লাইন আলাদাভাবে রূপান্তর হয়।")
txt = st.text_area("Banglish লিখুন", "ami valo achi, tumi kemon acho?\nkal office e dekha hobe inshallah", height=140)
beam = st.select_slider("beam size (বেশি = একটু ধীর, সাধারণত ভালো)", [1, 2, 4, 8], value=4)
lines = [l for l in txt.splitlines() if l.strip()]
if lines:
    out = convert(bundle(), lines, beam=beam)
    st.markdown("#### বাংলা")
    st.code("\n".join(out), language=None)
    try:
        from src.evaluate import avro
        with st.expander("তুলনা: Avro Phonetic (নিয়মভিত্তিক)"):
            st.code("\n".join(avro([l.lower() for l in lines])), language=None)
    except Exception:
        pass
