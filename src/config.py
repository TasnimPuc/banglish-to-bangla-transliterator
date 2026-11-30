from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Config:
    # --- data (all of it): BanglaTLit sentence pairs (MIT) + Aksharantar Bengali word pairs (CC BY / CC0) ---
    local_dirs: list = field(default_factory=lambda: ["/kaggle/input"])
    download: bool = True
    btl_repo: str = "aplycaebous/BanglaTLit"
    btl_github: str = "https://raw.githubusercontent.com/farhanishmam/BanglaTLit/main/data/"
    aks_repo: str = "ai4bharat/Aksharantar"
    use_aksharantar: bool = True
    max_chars: int = 256                    # longer sentences are dropped from training (kept, chunked, at inference)
    sent_oversample: int = 8                # sentence pairs repeated per epoch (1.2 M words vs 40 k sentences)
    concat_sents: int = 200_000             # extra pseudo-sentences: 2-8 random (noised) Aksharantar words joined,
                                            # teaches the attention to align over sentence length
    noise_p: float = 0.3                    # Banglish-style spelling noise on word inputs (bh->v, ph->f, vowel drops ...)
    seed: int = 42

    # --- char-level Transformer ---
    d_model: int = 384
    heads: int = 6
    enc_layers: int = 4
    dec_layers: int = 4
    ff: int = 1536
    dropout: float = 0.1
    epochs: int = 8
    tokens_per_batch: int = 24_000          # source + target characters per batch (length-bucketed)
    lr: float = 7e-4
    warmup: int = 2000
    label_smoothing: float = 0.1
    eval_every: int = 1000                  # steps between validation CER checks (best checkpoint kept)
    ckpt_every: int = 500                   # steps between bucket checkpoints
    stop_after_steps: int = 0               # >0: pause after this many steps in this session (resume later)
    val_eval_n: int = 1000                  # validation sentences / words used for the periodic check
    beam: int = 4
    test_max: int = 0                       # 0 = full test sets

    # --- outputs ---
    work_dir: str = "/kaggle/working/translit"
    hub_model_repo: str = ""                # e.g. "your-hf-user/banglish-to-bangla-char-transformer" (needs HF_TOKEN)
    hub_space_repo: str = ""                # e.g. "your-hf-user/banglish-to-bangla"                  (Streamlit Space)
    hf_token_secret: str = "HF_TOKEN"

    # --- checkpoints in your GCS bucket -> resume after a crash ---
    project_id: str = ""
    bucket: str = ""
    bucket_location: str = "US"
    gcs_prefix: str = "translit"
    run_name: str = "main"
    local_store: str = ""

    def to_dict(self):
        return asdict(self)
