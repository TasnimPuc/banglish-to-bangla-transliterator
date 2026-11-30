"""Character-level Transformer encoder-decoder (Vaswani et al. 2017) for Banglish -> Bangla, with batched greedy and
beam-search decoding. Inputs longer than the training limit are split at word boundaries and decoded in chunks."""
from __future__ import annotations

import logging
import math
import time
from collections import Counter

import torch
import torch.nn.functional as F
from torch import nn

log = logging.getLogger(__name__)
PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<s>", "</s>", "<unk>"]


class Vocab:
    def __init__(self, chars):
        self.itos = SPECIALS + sorted(set(chars) - set(SPECIALS))
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @classmethod
    def build(cls, texts, min_freq=3):
        c = Counter()
        for t in texts:
            c.update(t)
        return cls([ch for ch, n in c.items() if n >= min_freq])

    def encode(self, s, bos=False, eos=False):
        ids = [self.stoi.get(ch, UNK) for ch in s]
        return ([BOS] if bos else []) + ids + ([EOS] if eos else [])

    def decode(self, ids):
        out = []
        for i in ids:
            if i == EOS:
                break
            if i > UNK:
                out.append(self.itos[i])
        return "".join(out)

    def __len__(self):
        return len(self.itos)


def _sinusoid(n, d):
    pe = torch.zeros(n, d)
    pos = torch.arange(n).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


class CharTransformer(nn.Module):
    def __init__(self, n_src, n_tgt, d_model=384, heads=6, enc_layers=4, dec_layers=4, ff=1536, dropout=0.1, max_len=1024):
        super().__init__()
        self.d = d_model
        self.src_emb, self.tgt_emb = nn.Embedding(n_src, d_model, padding_idx=PAD), nn.Embedding(n_tgt, d_model, padding_idx=PAD)
        self.register_buffer("pe", _sinusoid(max_len, d_model), persistent=False)
        import warnings
        warnings.filterwarnings("ignore", message="enable_nested_tensor")
        self.tf = nn.Transformer(d_model, heads, enc_layers, dec_layers, ff, dropout, batch_first=True, norm_first=True)
        self.out = nn.Linear(d_model, n_tgt)
        self.drop = nn.Dropout(dropout)

    def _emb(self, emb, x):
        return self.drop(emb(x) * math.sqrt(self.d) + self.pe[: x.size(1)])

    def encode(self, src):
        mask = src.eq(PAD)
        return self.tf.encoder(self._emb(self.src_emb, src), src_key_padding_mask=mask), mask

    def decode(self, tgt_in, mem, mem_mask):
        T = tgt_in.size(1)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=tgt_in.device), 1)
        h = self.tf.decoder(self._emb(self.tgt_emb, tgt_in), mem, tgt_mask=causal, tgt_key_padding_mask=tgt_in.eq(PAD),
                            memory_key_padding_mask=mem_mask)
        return self.out(h)

    def forward(self, src, tgt_in):
        mem, mask = self.encode(src)
        return self.decode(tgt_in, mem, mask)


def pad(seqs, device):
    L = max(len(s) for s in seqs)
    t = torch.full((len(seqs), L), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        t[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    return t.to(device)


class _Cache:
    """Incremental decoding state: per decoder layer the self-attention K/V so far and the cross-attention K/V of the
    encoder output (computed once). Each step costs O(t) instead of re-running the decoder over the whole prefix."""

    def __init__(self, model, mem, mem_mask):
        self.m = model
        self.self_kv = [None] * len(model.tf.decoder.layers)
        self.cross = []
        for L in model.tf.decoder.layers:
            a = L.multihead_attn
            d = a.embed_dim
            k = F.linear(mem, a.in_proj_weight[d:2 * d], a.in_proj_bias[d:2 * d])
            v = F.linear(mem, a.in_proj_weight[2 * d:], a.in_proj_bias[2 * d:])
            self.cross.append((self._heads(k, a.num_heads), self._heads(v, a.num_heads)))
        self.mask = ~mem_mask[:, None, None, :]                  # True = attend
        self.t = 0

    @staticmethod
    def _heads(x, h):
        B, T, d = x.shape
        return x.view(B, T, h, d // h).transpose(1, 2)

    def reorder(self, idx):
        self.self_kv = [(k[idx], v[idx]) for k, v in self.self_kv]
        self.cross = [(k[idx], v[idx]) for k, v in self.cross]
        self.mask = self.mask[idx]

    def step(self, tok):
        """tok: (B,) last tokens -> logits (B, V) for the next position."""
        m = self.m
        x = m.tgt_emb(tok[:, None]) * math.sqrt(m.d) + m.pe[self.t: self.t + 1]
        for i, L in enumerate(m.tf.decoder.layers):
            a, d, h = L.self_attn, L.self_attn.embed_dim, L.self_attn.num_heads
            z = L.norm1(x)
            q, k, v = F.linear(z, a.in_proj_weight, a.in_proj_bias).chunk(3, -1)
            q, k, v = self._heads(q, h), self._heads(k, h), self._heads(v, h)
            if self.self_kv[i] is not None:
                k, v = torch.cat([self.self_kv[i][0], k], 2), torch.cat([self.self_kv[i][1], v], 2)
            self.self_kv[i] = (k, v)
            o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(x.shape)
            x = x + a.out_proj(o)
            c = L.multihead_attn
            z = L.norm2(x)
            q = self._heads(F.linear(z, c.in_proj_weight[:d], c.in_proj_bias[:d]), h)
            km, vm = self.cross[i]
            o = F.scaled_dot_product_attention(q, km, vm, attn_mask=self.mask).transpose(1, 2).reshape(x.shape)
            x = x + c.out_proj(o)
            x = x + L.linear2(L.activation(L.linear1(L.norm3(x))))
        if m.tf.decoder.norm is not None:
            x = m.tf.decoder.norm(x)
        self.t += 1
        return m.out(x[:, 0])


@torch.no_grad()
def greedy(model, src, max_len):
    mem, mask = model.encode(src)
    cache = _Cache(model, mem, mask)
    tok = torch.full((src.size(0),), BOS, dtype=torch.long, device=src.device)
    done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
    out = []
    for _ in range(max_len):
        nxt = cache.step(tok).argmax(-1)
        nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
        out.append(nxt)
        done |= nxt.eq(EOS)
        tok = nxt
        if done.all():
            break
    return torch.stack(out, 1).tolist()


@torch.no_grad()
def beam_search(model, src, max_len, k=4, alpha=0.7):
    B, dev = src.size(0), src.device
    mem, mask = model.encode(src)
    cache = _Cache(model, mem.repeat_interleave(k, 0), mask.repeat_interleave(k, 0))
    seqs = torch.full((B * k, 1), BOS, dtype=torch.long, device=dev)
    scores = torch.full((B, k), float("-inf"), device=dev)
    scores[:, 0] = 0
    fin = torch.zeros(B * k, dtype=torch.bool, device=dev)
    lengths = torch.zeros(B * k, device=dev)
    for _ in range(max_len):
        logp = cache.step(seqs[:, -1]).float().log_softmax(-1)
        V = logp.size(-1)
        logp[fin] = float("-inf")
        logp[fin, EOS] = 0.0                                        # finished beams stay as they are
        cand = (scores.view(-1, 1) + logp).view(B, k * V)
        top, idx = cand.topk(k, dim=1)
        src_beam = (torch.arange(B, device=dev)[:, None] * k + idx // V).view(-1)
        tok = (idx % V).view(-1)
        lengths = torch.where(fin[src_beam], lengths[src_beam], lengths[src_beam] + 1)
        fin = fin[src_beam] | tok.eq(EOS)
        seqs = torch.cat([seqs[src_beam], tok[:, None]], 1)
        cache.reorder(src_beam)
        scores = top
        if fin.all():
            break
    norm = scores / lengths.view(B, k).clamp(min=1) ** alpha
    best = norm.argmax(1) + torch.arange(B, device=dev) * k
    return seqs[best, 1:].tolist()


def chunks(text: str, max_chars: int):
    """Split a long input at spaces into pieces of <= max_chars (a single longer word is cut)."""
    if len(text) <= max_chars:
        return [text]
    out, cur = [], ""
    for w in text.split(" "):
        while len(w) > max_chars:
            if cur:
                out.append(cur); cur = ""
            out.append(w[:max_chars]); w = w[max_chars:]
        if cur and len(cur) + 1 + len(w) > max_chars:
            out.append(cur); cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    if cur:
        out.append(cur)
    return out


@torch.no_grad()
def transliterate(model, sv, tv, texts, device, max_chars=256, beam=1, batch=128, progress=False):
    """Romanized texts (already normalised) -> Bangla. Long texts are decoded in word-boundary chunks."""
    model.eval()
    pieces, owner = [], []
    for i, t in enumerate(texts):
        for c in chunks(t, max_chars):
            pieces.append(c); owner.append(i)
    order = sorted(range(len(pieces)), key=lambda j: len(pieces[j]))
    outs = [""] * len(pieces)
    cuda = str(device).startswith("cuda")
    nb, t0 = (len(order) + batch - 1) // batch, time.time()
    for bi, s in enumerate(range(0, len(order), batch)):
        idx = order[s:s + batch]
        src = pad([sv.encode(pieces[j], eos=True) for j in idx], device)
        ml = int(src.size(1) * 1.6) + 10
        with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            dec = greedy(model, src, ml) if beam <= 1 else beam_search(model, src, ml, beam)
        for j, d in zip(idx, dec):
            outs[j] = tv.decode(d)
        if progress and (bi + 1) % max(1, nb // 10) == 0:
            log.info("  decoded %d / %d (%.0f s)", min(s + batch, len(order)), len(order), time.time() - t0)
    res = [[] for _ in texts]
    for o, p in zip(owner, outs):
        res[o].append(p)
    return [" ".join(r) for r in res]


def word_by_word(model, sv, tv, texts, device, max_chars=256, beam=1, progress=False):
    """Each distinct word decoded once, without sentence context."""
    words = sorted({w for t in texts for w in t.split()})
    mp = dict(zip(words, transliterate(model, sv, tv, words, device, max_chars, beam, progress=progress)))
    return [" ".join(mp[w] for w in t.split()) for t in texts]
