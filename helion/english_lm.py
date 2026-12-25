"""Gate 2 Slow-English Pretraining Pipeline: Corpus, Tokenizers, HelionSolisLM, BLiMP-100, & Conformal Abstention."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTok
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.trainers import BpeTrainer

from helion.solis_upgrades import gdn2_chunkwise_wy


# Rich procedural TinyStories + everyday dialogue + prose corpus (zero syntactic sorting per BabyLM CL Audit)
_NAMES = ("Mia", "Leo", "Emma", "Sam", "Nora", "Ben", "Lily", "Owen", "Maya", "Jack", "Iris", "Noah")
_ANIMALS = ("a small dog", "the gray cat", "a little bird", "the brown rabbit", "a shy fox", "the old turtle")
_VERBS_PAST = ("found", "carried", "opened", "painted", "watched", "followed", "heard", "borrowed", "fixed", "planted")
_OBJECTS = (
    "a red ball", "the blue box", "a warm hat", "the shiny key", "a sweet pear",
    "the wooden boat", "a soft leaf", "the old book", "a glass jar", "the paper kite",
)
_PLACES = (
    "in the backyard", "by the quiet river", "near the front door", "under the tall oak",
    "on the sunny hill", "inside the red barn", "along the garden path", "beside the stone bridge",
)
_FEELINGS = ("happy", "curious", "proud", "calm", "excited", "grateful", "surprised", "brave")
_TOPICS = ("the weather", "the garden", "a story", "the kitchen", "a puzzle", "the sky", "morning tea", "music")


def build_slow_english_corpus(
    target_bytes: int = 1_200_000,
    val_ratio: float = 0.12,
    seed: int = 42,
    corpus_file: str | Path | None = None,
) -> tuple[str, str]:
    """Return (train_text, val_text). Supports dropping in a real TinyStories/BabyLM .txt file."""
    if corpus_file is not None and Path(corpus_file).exists():
        text = Path(corpus_file).read_text(encoding="utf-8", errors="ignore")
        split = int(len(text) * (1.0 - val_ratio))
        return text[:split], text[split:]

    rng = np.random.default_rng(seed)
    chunks: list[str] = []
    total = 0
    while total < target_bytes:
        mode = int(rng.integers(0, 3))
        n1 = _NAMES[int(rng.integers(len(_NAMES)))]
        n2 = _NAMES[int(rng.integers(len(_NAMES)))]
        while n2 == n1:
            n2 = _NAMES[int(rng.integers(len(_NAMES)))]
        an = _ANIMALS[int(rng.integers(len(_ANIMALS)))]
        vb = _VERBS_PAST[int(rng.integers(len(_VERBS_PAST)))]
        ob = _OBJECTS[int(rng.integers(len(_OBJECTS)))]
        pl = _PLACES[int(rng.integers(len(_PLACES)))]
        fl = _FEELINGS[int(rng.integers(len(_FEELINGS)))]
        tp = _TOPICS[int(rng.integers(len(_TOPICS)))]

        if mode == 0:
            s = (
                f"One morning, {n1} went {pl} and {vb} {ob}. "
                f"{an.capitalize()} walked over and looked closely. "
                f"\"{n2}, come look at what I have!\" called {n1}. "
                f"They felt very {fl} and played together until sunset.\n"
            )
        elif mode == 1:
            s = (
                f"Question: Where did {n1} go after lunch?\n"
                f"Answer: {n1} went {pl} with {n2} to talk about {tp}.\n"
                f"Question: How did they feel when they found {ob}?\n"
                f"Answer: Both of them felt {fl} and thanked each other warmly.\n"
            )
        else:
            s = (
                f"The wind blew gently {pl}. "
                f"{n1} sat beside {n2} and opened a notebook about {tp}. "
                f"Nearby, {an} rested quietly near {ob}. "
                f"Every day brings a small lesson if you pay attention.\n"
            )
        chunks.append(s)
        total += len(s)

    full = "".join(chunks)
    split = int(len(full) * (1.0 - val_ratio))
    return full[:split], full[split:]


def clean_story_text(text: str) -> str:
    """Replace story boundary markers with clean paragraph breaks."""
    cleaned = text.replace("<|endoftext|>", "\n\n")
    return cleaned.replace("\r\n", "\n").strip() + "\n"


def _truncate_words(text: str, max_words: int | None) -> str:
    if max_words is None or max_words <= 0:
        return text
    parts = text.split(" ")
    if len(parts) <= max_words:
        return text
    # Approximate fast word boundary without distorting newlines inside stories
    words_seen = 0
    for idx, tok in enumerate(text.split()):
        words_seen += 1
        if words_seen >= max_words:
            break
    # Slice proportionally, then snap to next whitespace boundary for clean text
    est_chars = int(len(text) * (max_words / max(len(text.split()), 1)))
    if est_chars >= len(text):
        return text
    cut = text.find("\n\n", est_chars)
    if cut == -1 or cut > est_chars + 2048:
        cut = text.find(" ", est_chars)
    return (text[:cut] if cut > 0 else text[:est_chars]).strip() + "\n"


def load_real_corpus(
    corpus_file: str | Path,
    val_file: str | Path | None = None,
    max_train_words: int | None = None,
    max_val_words: int | None = None,
    val_ratio: float = 0.10,
) -> tuple[str, str, dict[str, Any]]:
    """Load real TinyStories / BabyLM text splits cleanly with optional word-cap slicing."""
    tr_path = Path(corpus_file)
    if not tr_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {tr_path}")
    raw_tr = clean_story_text(tr_path.read_text(encoding="utf-8", errors="ignore"))

    if val_file is not None:
        va_path = Path(val_file)
        if not va_path.exists():
            raise FileNotFoundError(f"Validation file not found: {va_path}")
        raw_va = clean_story_text(va_path.read_text(encoding="utf-8", errors="ignore"))
        source = f"{tr_path.name}+{va_path.name}"
    else:
        split = int(len(raw_tr) * (1.0 - val_ratio))
        snap = raw_tr.find("\n\n", split)
        if snap != -1 and snap < split + 2048:
            split = snap + 2
        raw_va = raw_tr[split:]
        raw_tr = raw_tr[:split]
        source = tr_path.name

    tr_text = _truncate_words(raw_tr, max_train_words)
    va_text = _truncate_words(raw_va, max_val_words)
    meta = {
        "source": source,
        "train_words": len(tr_text.split()),
        "val_words": len(va_text.split()),
        "train_bytes": len(tr_text.encode("utf-8")),
        "val_bytes": len(va_text.encode("utf-8")),
    }
    return tr_text, va_text, meta


def word_rep4(text: str) -> float:
    """Word-level 4-gram repetition rate (0.0 = all unique, 1.0 = fully repetitive)."""
    words = text.lower().split()
    if len(words) < 4:
        return 0.0
    ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    return float(1.0 - (len(set(ngrams)) / len(ngrams)))


class ByteTokenizer:
    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8", errors="ignore"))

    def decode(self, ids: list[int]) -> str:
        return bytes(max(0, min(255, int(i))) for i in ids).decode("utf-8", errors="replace")

    def whitespace_token_ids(self) -> set[int]:
        return {9, 10, 11, 12, 13, 32}


class TinyBPETokenizer:
    """Byte-level BPE tokenizer trained strictly on the train split (default V=512)."""

    def __init__(self, train_text: str | None = None, vocab_size: int = 512, tokenizer_obj: Tokenizer | None = None) -> None:
        self.vocab_size = int(vocab_size)
        if tokenizer_obj is not None:
            self._tok = tokenizer_obj
            self.vocab_size = int(tokenizer_obj.get_vocab_size())
            return
        assert train_text is not None, "train_text required when tokenizer_obj is None"
        tok = Tokenizer(BPE(unk_token=None))
        tok.pre_tokenizer = ByteLevelPreTok(add_prefix_space=False)
        tok.decoder = ByteLevelDecoder()
        trainer = BpeTrainer(
            vocab_size=self.vocab_size,
            min_frequency=2,
            initial_alphabet=ByteLevelPreTok.alphabet(),
            special_tokens=[],
        )
        sample_end = min(len(train_text), 2 * 1024 * 1024)
        tok.train_from_iterator(
            [train_text[i : i + 65536] for i in range(0, sample_end, 65536)],
            trainer=trainer,
        )
        self._tok = tok
        self.vocab_size = int(tok.get_vocab_size())

    def encode(self, text: str) -> list[int]:
        return list(self._tok.encode(text).ids)

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode([int(i) for i in ids])

    def whitespace_token_ids(self) -> set[int]:
        """Return token IDs representing pure whitespace (exempt from rep_penalty)."""
        ws_ids: set[int] = set()
        for tid in range(self.vocab_size):
            dec = self._tok.decode([tid])
            if dec != "" and dec.strip() == "":
                ws_ids.add(tid)
        return ws_ids

    def save(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(dest))
        return dest

    @classmethod
    def load(cls, path: str | Path) -> TinyBPETokenizer:
        tok = Tokenizer.from_file(str(path))
        return cls(train_text=None, vocab_size=tok.get_vocab_size(), tokenizer_obj=tok)


class HelionSolisLM(nn.Module):
    """Compact AR LM combining Solis GDN-2 fast-memory sequence layer + Helion looped core.

    core_kind in {"s2", "h3", "rg_lru"}.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        core_kind: str = "s2",
        k_inner: int = 2,
        dt: float = 0.25,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.core_kind = core_kind
        self.k_inner = int(k_inner)
        self.dt = float(dt)

        self.emb = nn.Embedding(self.vocab_size, d_model)
        # Solis GDN-2 sequence mixing projections (chunkwise WY-friendly)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_alpha = nn.Linear(d_model, 1, bias=True)
        self.w_erase = nn.Linear(d_model, 1, bias=True)
        self.w_write = nn.Linear(d_model, 1, bias=True)
        nn.init.constant_(self.w_alpha.bias, 2.5)
        nn.init.constant_(self.w_erase.bias, 0.0)
        nn.init.constant_(self.w_write.bias, 0.5)

        # Compact looped Helion core acting per token on 16 spinors x 3 = 48 (projected to/from d_model=64)
        self.in_proj = nn.Linear(d_model, 48)
        self.out_proj = nn.Linear(48, d_model)
        self.w_core = nn.Parameter(torch.randn(48, 48) / math.sqrt(48))
        self.b_core = nn.Parameter(torch.zeros(16, 3))
        if core_kind in ("s2", "h3"):
            self.omega = nn.Parameter(torch.randn(16, 3) * 0.1)
            self.p2 = nn.Parameter(torch.ones(16, 1))
            self.p3 = nn.Parameter(torch.full((16, 1), 0.2 if core_kind == "s2" else 1.0))
        elif core_kind == "rg_lru":
            self.a_param = nn.Parameter(torch.linspace(-1.0, 2.0, 48))
            self.w_r = nn.Linear(48, 48)
            self.w_i = nn.Linear(48, 48)
        else:
            raise ValueError(core_kind)

        # Output head tied to token embeddings
        self.out_bias = nn.Parameter(torch.zeros(self.vocab_size))

    def _causal_gdn2_seq(self, x: Tensor, chunk_size: int = 64) -> Tensor:
        """Causal GDN-2 sequence readout (using chunkwise WY for fast parallel state propagation)."""
        b, t, d = x.shape
        k = F.normalize(self.w_k(x), dim=-1)
        v = self.w_v(x)
        q = F.normalize(self.w_q(x), dim=-1)
        alpha = torch.sigmoid(self.w_alpha(x)).clamp(0.5, 0.999)
        b_erase = 2.0 * torch.sigmoid(self.w_erase(x))  # negative-eigenvalue enabled beta in (0, 2]
        w_write = torch.sigmoid(self.w_write(x))

        # Vectorized causal retention inside chunks + exact inter-chunk state via gdn2_chunkwise_wy
        outs = []
        state = torch.zeros((b, d, d), dtype=x.dtype, device=x.device)
        tril = torch.tril(torch.ones((chunk_size, chunk_size), dtype=x.dtype, device=x.device))
        for start in range(0, t, chunk_size):
            end = min(t, start + chunk_size)
            c = end - start
            kc = k[:, start:end, :]
            vc = v[:, start:end, :]
            qc = q[:, start:end, :]
            ac = alpha[:, start:end, :]
            bc = b_erase[:, start:end, :]
            wc = w_write[:, start:end, :]
            # Intra-chunk causal linear attention readout + prior chunk state readout
            log_g = torch.cumsum(torch.log(ac.squeeze(-1).clamp(min=1e-6)), dim=1)
            g_q = torch.exp(log_g).unsqueeze(-1)
            y_inter = g_q * torch.bmm(qc, state)
            diff = (log_g.unsqueeze(2) - log_g.unsqueeze(1)).clamp(-30.0, 30.0)
            m_tril = tril[:c, :c].unsqueeze(0)
            attn = torch.bmm(qc, kc.transpose(1, 2)) * torch.exp(diff) * m_tril
            y_intra = torch.bmm(attn, wc * vc)
            outs.append(y_inter + y_intra)
            # Exact GDN-2 WY update for next chunk
            state = gdn2_chunkwise_wy(kc, vc, ac, bc, wc, chunk_size=c, s0=state)
        return torch.cat(outs, dim=1)

    def _helion_block(self, u_flat: Tensor) -> Tensor:
        # u_flat: [B*T, 64]
        n = u_flat.shape[0]
        u_in = self.in_proj(u_flat)
        if self.core_kind == "rg_lru":
            h = torch.zeros_like(u_in)
            r = torch.sigmoid(self.w_r(u_in))
            ig = torch.sigmoid(self.w_i(u_in))
            a_t = torch.pow(torch.sigmoid(self.a_param), 4.0 * r)
            sc = torch.sqrt((1.0 - a_t * a_t).clamp(min=1e-6))
            for _ in range(self.k_inner):
                h = a_t * h + sc * (ig * u_in)
            return self.out_proj(h)

        u = u_in.view(n, 16, 3)
        s = torch.zeros((n, 16, 3), dtype=u.dtype, device=u.device)
        if self.core_kind == "s2":
            s[..., 2] = 1.0
        for _ in range(self.k_inner):
            h = (s.reshape(n, 48) @ self.w_core).view(n, 16, 3) + self.b_core.unsqueeze(0) + u
            if self.core_kind == "s2":
                h = h + self.omega.unsqueeze(0)
                sx, sy, sz = s[..., 0:1], s[..., 1:2], s[..., 2:3]
                hx, hy, hz = h[..., 0:1], h[..., 1:2], h[..., 2:3]
                sxh_x = sy * hz - sz * hy
                sxh_y = sz * hx - sx * hz
                sxh_z = sx * hy - sy * hx
                hdt = 0.5 * self.dt
                p2 = self.p2.unsqueeze(0)
                p3 = self.p3.unsqueeze(0)
                dx = hdt * (p2 * hx + p3 * sxh_x)
                dy = hdt * (p2 * hy + p3 * sxh_y)
                dz = hdt * (p2 * hz + p3 * sxh_z)
                d2 = dx * dx + dy * dy + dz * dz
                ds = dx * sx + dy * sy + dz * sz
                dxs_x = dy * sz - dz * sy
                dxs_y = dz * sx - dx * sz
                dxs_z = dx * sy - dy * sx
                inv = 1.0 / (1.0 + d2)
                om = 1.0 - d2
                tds = 2.0 * ds
                s = torch.cat(
                    [
                        (om * sx + tds * dx + 2.0 * dxs_x) * inv,
                        (om * sy + tds * dy + 2.0 * dxs_y) * inv,
                        (om * sz + tds * dz + 2.0 * dxs_z) * inv,
                    ],
                    dim=-1,
                )
            else:  # h3
                c = self.p3.clamp(min=0.05, max=4.0).unsqueeze(0)
                t = (0.5 * self.dt * self.p2.unsqueeze(0)) * h
                t2 = (t * t).sum(dim=-1, keepdim=True)
                d = t / (1.0 + c * t2)
                x2 = (s * s).sum(dim=-1, keepdim=True)
                d2 = (d * d).sum(dim=-1, keepdim=True)
                xd = (s * d).sum(dim=-1, keepdim=True)
                den = 1.0 + 2.0 * c * xd + c * c * x2 * d2
                y = ((1.0 + 2.0 * c * xd + c * d2) * s + (1.0 - c * x2) * d) / den
                c_y2 = c * (y * y).sum(dim=-1, keepdim=True)
                g = torch.where(c_y2 > 0.995, 0.995 / c_y2.clamp(min=1e-12), torch.ones_like(c_y2))
                y = y * g
                a = 0.5 * self.omega.unsqueeze(0)
                ax, ay, az = a[..., 0:1], a[..., 1:2], a[..., 2:3]
                yx, yy, yz = y[..., 0:1], y[..., 1:2], y[..., 2:3]
                a2 = ax * ax + ay * ay + az * az
                dot_ay = ax * yx + ay * yy + az * yz
                axy_x = ay * yz - az * yy
                axy_y = az * yx - ax * yz
                axy_z = ax * yy - ay * yx
                a_inv = 1.0 / (1.0 + a2)
                a_om = 1.0 - a2
                t_dot = 2.0 * dot_ay
                s = torch.cat(
                    [
                        (a_om * yx + t_dot * ax + 2.0 * axy_x) * a_inv,
                        (a_om * yy + t_dot * ay + 2.0 * axy_y) * a_inv,
                        (a_om * yz + t_dot * az + 2.0 * axy_z) * a_inv,
                    ],
                    dim=-1,
                )
        return self.out_proj(s.reshape(n, 48))

    def forward_hidden(self, tok_ids: Tensor) -> Tensor:
        x = self.emb(tok_ids)
        mem = self._causal_gdn2_seq(x, chunk_size=64)
        h_mix = x + mem
        b, t, d = h_mix.shape
        return h_mix + self._helion_block(h_mix.reshape(b * t, d)).view(b, t, d)

    def init_b1_state(self, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> Tensor:
        dev = self.emb.weight.device if device is None else device
        dt = self.emb.weight.dtype if dtype is None else dtype
        return torch.zeros((1, self.d_model, self.d_model), device=dev, dtype=dt)

    @torch.no_grad()
    def step_b1(self, tok_id: Tensor, gdn_state: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """O(1) single-token recurrent decode step (CUDA-Graph capturable!).

        Args:
          tok_id: [1] long tensor
          gdn_state: [1, d_model, d_model]
        Returns:
          (logits [1, vocab_size], hidden [1, d_model], next_gdn_state [1, d_model, d_model])
        """
        x = F.embedding(tok_id, self.emb.weight)  # [1, D]
        k = F.normalize(self.w_k(x), dim=-1)      # [1, D]
        v = self.w_v(x)                           # [1, D]
        q = F.normalize(self.w_q(x), dim=-1)      # [1, D]
        alpha = torch.sigmoid(self.w_alpha(x)).clamp(0.5, 0.999)  # [1, 1]
        b_erase = 2.0 * torch.sigmoid(self.w_erase(x))            # [1, 1]
        w_write = torch.sigmoid(self.w_write(x))                  # [1, 1]
        proj = torch.bmm(k.unsqueeze(1), gdn_state).squeeze(1)    # [1, D]
        next_state = alpha.unsqueeze(-1) * (
            gdn_state - b_erase.unsqueeze(-1) * torch.bmm(k.unsqueeze(-1), proj.unsqueeze(1))
        ) + w_write.unsqueeze(-1) * torch.bmm(k.unsqueeze(-1), v.unsqueeze(1))
        mem = torch.bmm(q.unsqueeze(1), next_state).squeeze(1)    # [1, D]
        h_mix = x + mem
        h = h_mix + self._helion_block(h_mix)
        logits = F.linear(h, self.emb.weight, self.out_bias)
        return logits, h, next_state

    def forward(self, tok_ids: Tensor) -> Tensor:
        h = self.forward_hidden(tok_ids)
        return F.linear(h, self.emb.weight, self.out_bias)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 80,
        temperature: float = 0.7,
        rep_penalty: float = 1.5,
        exempt_token_ids: set[int] | None = None,
    ) -> tuple[list[int], float]:
        """Autoregressive generation with repetition penalty (~1.5), exempting whitespace tokens."""
        device = self.emb.weight.device
        ids = list(prompt_ids)
        exempt = exempt_token_ids if exempt_token_ids is not None else set()
        for _ in range(max_new_tokens):
            ctx = torch.tensor([ids[-128:]], dtype=torch.long, device=device)
            logits = self.forward(ctx)[0, -1, :].clone()
            if rep_penalty > 1.0:
                for seen in set(ids[-64:]):
                    if seen in exempt:
                        continue
                    if logits[seen] > 0:
                        logits[seen] /= rep_penalty
                    else:
                        logits[seen] *= rep_penalty
            probs = F.softmax(logits / max(temperature, 1e-4), dim=-1)
            nxt = int(torch.multinomial(probs, 1).item())
            ids.append(nxt)
        gen = ids[len(prompt_ids) :]
        if len(gen) < 4:
            rep4 = 0.0
        else:
            ngrams = [tuple(gen[i : i + 4]) for i in range(len(gen) - 3)]
            rep4 = 1.0 - (len(set(ngrams)) / len(ngrams))
        return gen, float(rep4)


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class PlainCausalGPT(nn.Module):
    """Parameter-matched 1-block Pre-LN causal Transformer (RoPE + SDPA + GELU FFN).

    Default (vocab=512, d_model=64, n_heads=4, d_ff=52) has 56,820 params — midpoint
    between HelionSolisLM s2/h3 (54,451) and rg_lru (59,123).
    """

    def __init__(
        self,
        vocab_size: int = 512,
        d_model: int = 64,
        n_heads: int = 4,
        d_ff: int = 52,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0 and (d_model // n_heads) % 2 == 0
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.d_ff = int(d_ff)
        self.core_kind = "gpt"

        self.emb = nn.Embedding(self.vocab_size, self.d_model)
        self.ln1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ln2 = nn.LayerNorm(self.d_model)
        self.fc1 = nn.Linear(self.d_model, self.d_ff)
        self.fc2 = nn.Linear(self.d_ff, self.d_model)
        self.ln_f = nn.LayerNorm(self.d_model)
        self.out_bias = nn.Parameter(torch.zeros(self.vocab_size))

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _rope_cos_sin(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device=device, dtype=torch.float32))
        cos = freqs.cos().to(dtype=dtype)[None, None, :, :]
        sin = freqs.sin().to(dtype=dtype)[None, None, :, :]
        return cos, sin

    def forward_hidden(self, tok_ids: Tensor) -> Tensor:
        x = self.emb(tok_ids)
        b, t, d = x.shape
        h1 = self.ln1(x)
        qkv = self.qkv(h1).view(b, t, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        cos, sin = self._rope_cos_sin(t, x.device, q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.proj(attn)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return self.ln_f(x)

    def forward(self, tok_ids: Tensor) -> Tensor:
        h = self.forward_hidden(tok_ids)
        return F.linear(h, self.emb.weight, self.out_bias)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 80,
        temperature: float = 0.7,
        rep_penalty: float = 1.5,
        exempt_token_ids: set[int] | None = None,
    ) -> tuple[list[int], float]:
        """Autoregressive generation with repetition penalty (~1.5), exempting whitespace tokens."""
        device = self.emb.weight.device
        ids = list(prompt_ids)
        exempt = exempt_token_ids if exempt_token_ids is not None else set()
        for _ in range(max_new_tokens):
            ctx = torch.tensor([ids[-128:]], dtype=torch.long, device=device)
            logits = self.forward(ctx)[0, -1, :].clone()
            if rep_penalty > 1.0:
                for seen in set(ids[-64:]):
                    if seen in exempt:
                        continue
                    if logits[seen] > 0:
                        logits[seen] /= rep_penalty
                    else:
                        logits[seen] *= rep_penalty
            probs = F.softmax(logits / max(temperature, 1e-4), dim=-1)
            nxt = int(torch.multinomial(probs, 1).item())
            ids.append(nxt)
        gen = ids[len(prompt_ids) :]
        if len(gen) < 4:
            rep4 = 0.0
        else:
            ngrams = [tuple(gen[i : i + 4]) for i in range(len(gen) - 3)]
            rep4 = 1.0 - (len(set(ngrams)) / len(ngrams))
        return gen, float(rep4)


def build_english_lm(
    vocab_size: int,
    core_kind: str,
    d_model: int = 64,
    k_inner: int = 2,
) -> nn.Module:
    """Factory returning parameter-matched HelionSolisLM or PlainCausalGPT."""
    if core_kind == "gpt":
        return PlainCausalGPT(vocab_size=vocab_size, d_model=d_model, n_heads=4, d_ff=52)
    return HelionSolisLM(vocab_size=vocab_size, d_model=d_model, core_kind=core_kind, k_inner=k_inner)


def compile_helion_lm(model: nn.Module, mode: str = "default") -> nn.Module:
    """Best-effort torch.compile wrapper with graceful eager fallback."""
    if not torch.cuda.is_available() or not hasattr(torch, "compile"):
        return model
    try:
        return torch.compile(model, mode=mode)
    except Exception:
        return model


class _HelionLayer(nn.Module):
    """Single Pre-LN GDN-2 + looped Helion core layer (for multi-layer Path A scaling)."""

    def __init__(self, d_model: int = 256, core_kind: str = "s2", d_core: int = 192, k_inner: int = 2, dt: float = 0.25) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.core_kind = core_kind
        self.d_core = int(d_core)
        self.n_s = self.d_core // 3
        self.k_inner = int(k_inner)
        self.dt = float(dt)

        self.ln1 = nn.LayerNorm(d_model)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_alpha = nn.Linear(d_model, 1, bias=True)
        self.w_erase = nn.Linear(d_model, 1, bias=True)
        self.w_write = nn.Linear(d_model, 1, bias=True)
        nn.init.constant_(self.w_alpha.bias, 2.5)
        nn.init.constant_(self.w_erase.bias, 0.0)
        nn.init.constant_(self.w_write.bias, 0.5)

        self.ln2 = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, self.d_core)
        self.out_proj = nn.Linear(self.d_core, d_model)
        self.w_core = nn.Parameter(torch.randn(self.d_core, self.d_core) / math.sqrt(self.d_core))
        self.b_core = nn.Parameter(torch.zeros(self.n_s, 3))
        if core_kind in ("s2", "h3"):
            self.omega = nn.Parameter(torch.randn(self.n_s, 3) * 0.1)
            self.p2 = nn.Parameter(torch.ones(self.n_s, 1))
            self.p3 = nn.Parameter(torch.full((self.n_s, 1), 0.2 if core_kind == "s2" else 1.0))
        elif core_kind == "rg_lru":
            self.a_param = nn.Parameter(torch.linspace(-1.0, 2.0, self.d_core))
            self.w_r = nn.Linear(self.d_core, self.d_core)
            self.w_i = nn.Linear(self.d_core, self.d_core)
        else:
            raise ValueError(core_kind)

    def _causal_gdn2(self, x: Tensor, chunk_size: int = 64) -> Tensor:
        b, t, d = x.shape
        k = F.normalize(self.w_k(x), dim=-1)
        v = self.w_v(x)
        q = F.normalize(self.w_q(x), dim=-1)
        alpha = torch.sigmoid(self.w_alpha(x)).clamp(0.5, 0.999)
        b_erase = 2.0 * torch.sigmoid(self.w_erase(x))
        w_write = torch.sigmoid(self.w_write(x))
        outs = []
        state = torch.zeros((b, d, d), dtype=torch.float32, device=x.device)
        tril = torch.tril(torch.ones((chunk_size, chunk_size), dtype=torch.float32, device=x.device))
        for start in range(0, t, chunk_size):
            end = min(t, start + chunk_size)
            c = end - start
            kc = k[:, start:end, :].float()
            vc = v[:, start:end, :].float()
            qc = q[:, start:end, :].float()
            ac = alpha[:, start:end, :].float()
            bc = b_erase[:, start:end, :].float()
            wc = w_write[:, start:end, :].float()
            log_g = torch.cumsum(torch.log(ac.squeeze(-1).clamp(min=1e-6)), dim=1)
            g_q = torch.exp(log_g).unsqueeze(-1)
            y_inter = g_q * torch.bmm(qc, state)
            diff = (log_g.unsqueeze(2) - log_g.unsqueeze(1)).clamp(-30.0, 30.0)
            attn = torch.bmm(qc, kc.transpose(1, 2)) * torch.exp(diff) * tril[:c, :c].unsqueeze(0)
            y_intra = torch.bmm(attn, wc * vc)
            outs.append((y_inter + y_intra).to(x.dtype))
            state = gdn2_chunkwise_wy(kc, vc, ac, bc, wc, chunk_size=c, s0=state)
        return torch.cat(outs, dim=1)

    def _core_block(self, u_flat: Tensor, collect_state: list[Tensor] | None = None) -> Tensor:
        n = u_flat.shape[0]
        u_in = self.in_proj(u_flat)
        if self.core_kind == "rg_lru":
            h = torch.zeros_like(u_in)
            r = torch.sigmoid(self.w_r(u_in))
            ig = torch.sigmoid(self.w_i(u_in))
            a_t = torch.pow(torch.sigmoid(self.a_param), 4.0 * r)
            sc = torch.sqrt((1.0 - a_t * a_t).clamp(min=1e-6))
            for _ in range(self.k_inner):
                h = a_t * h + sc * (ig * u_in)
            if collect_state is not None:
                collect_state.append(h.detach())
            return self.out_proj(h)

        u = u_in.view(n, self.n_s, 3)
        s = torch.zeros((n, self.n_s, 3), dtype=u.dtype, device=u.device)
        if self.core_kind == "s2":
            s[..., 2] = 1.0
        for _ in range(self.k_inner):
            h = (s.reshape(n, self.d_core) @ self.w_core).view(n, self.n_s, 3) + self.b_core.unsqueeze(0) + u
            if self.core_kind == "s2":
                h = h + self.omega.unsqueeze(0)
                sx, sy, sz = s[..., 0:1], s[..., 1:2], s[..., 2:3]
                hx, hy, hz = h[..., 0:1], h[..., 1:2], h[..., 2:3]
                sxh_x = sy * hz - sz * hy
                sxh_y = sz * hx - sx * hz
                sxh_z = sx * hy - sy * hx
                hdt = 0.5 * self.dt
                p2 = self.p2.unsqueeze(0)
                p3 = self.p3.unsqueeze(0)
                dx = hdt * (p2 * hx + p3 * sxh_x)
                dy = hdt * (p2 * hy + p3 * sxh_y)
                dz = hdt * (p2 * hz + p3 * sxh_z)
                d2 = dx * dx + dy * dy + dz * dz
                ds = dx * sx + dy * sy + dz * sz
                dxs_x = dy * sz - dz * sy
                dxs_y = dz * sx - dx * sz
                dxs_z = dx * sy - dy * sx
                inv = 1.0 / (1.0 + d2)
                om = 1.0 - d2
                tds = 2.0 * ds
                s = torch.cat(
                    [
                        (om * sx + tds * dx + 2.0 * dxs_x) * inv,
                        (om * sy + tds * dy + 2.0 * dxs_y) * inv,
                        (om * sz + tds * dz + 2.0 * dxs_z) * inv,
                    ],
                    dim=-1,
                )
            else:
                c = self.p3.clamp(min=0.05, max=4.0).unsqueeze(0)
                t = (0.5 * self.dt * self.p2.unsqueeze(0)) * h
                t2 = (t * t).sum(dim=-1, keepdim=True)
                d = t / (1.0 + c * t2)
                x2 = (s * s).sum(dim=-1, keepdim=True)
                d2 = (d * d).sum(dim=-1, keepdim=True)
                xd = (s * d).sum(dim=-1, keepdim=True)
                den = 1.0 + 2.0 * c * xd + c * c * x2 * d2
                y = ((1.0 + 2.0 * c * xd + c * d2) * s + (1.0 - c * x2) * d) / den
                c_y2 = c * (y * y).sum(dim=-1, keepdim=True)
                g = torch.where(c_y2 > 0.995, 0.995 / c_y2.clamp(min=1e-12), torch.ones_like(c_y2))
                y = y * g
                a = 0.5 * self.omega.unsqueeze(0)
                ax, ay, az = a[..., 0:1], a[..., 1:2], a[..., 2:3]
                yx, yy, yz = y[..., 0:1], y[..., 1:2], y[..., 2:3]
                a2 = ax * ax + ay * ay + az * az
                dot_ay = ax * yx + ay * yy + az * yz
                axy_x = ay * yz - az * yy
                axy_y = az * yx - ax * yz
                axy_z = ax * yy - ay * yx
                a_inv = 1.0 / (1.0 + a2)
                a_om = 1.0 - a2
                t_dot = 2.0 * dot_ay
                s = torch.cat(
                    [
                        (a_om * yx + t_dot * ax + 2.0 * axy_x) * a_inv,
                        (a_om * yy + t_dot * ay + 2.0 * axy_y) * a_inv,
                        (a_om * yz + t_dot * az + 2.0 * axy_z) * a_inv,
                    ],
                    dim=-1,
                )
        if collect_state is not None:
            collect_state.append(s.detach())
        return self.out_proj(s.reshape(n, self.d_core))

    def forward(self, x: Tensor, collect_state: list[Tensor] | None = None) -> Tensor:
        x = x + self._causal_gdn2(self.ln1(x), chunk_size=64)
        b, t, d = x.shape
        x = x + self._core_block(self.ln2(x).reshape(b * t, d), collect_state=collect_state).view(b, t, d)
        return x


class MultiLayerHelionLM(nn.Module):
    """Scaled multi-layer HelionSolisLM for Path A fluency pilot (~3.1M params @ d_model=256, BPE-4K)."""

    def __init__(
        self,
        vocab_size: int = 4096,
        d_model: int = 256,
        n_layers: int = 6,
        core_kind: str = "s2",
        d_core: int = 192,
        k_inner: int = 2,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.core_kind = core_kind
        self.emb = nn.Embedding(self.vocab_size, self.d_model)
        self.layers = nn.ModuleList(
            [_HelionLayer(d_model=d_model, core_kind=core_kind, d_core=d_core, k_inner=k_inner) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(self.d_model)
        self.out_bias = nn.Parameter(torch.zeros(self.vocab_size))

    def forward_hidden(self, tok_ids: Tensor, collect_states: list[Tensor] | None = None) -> Tensor:
        x = self.emb(tok_ids)
        for layer in self.layers:
            x = layer(x, collect_state=collect_states)
        return self.ln_f(x)

    def forward(self, tok_ids: Tensor) -> Tensor:
        return F.linear(self.forward_hidden(tok_ids), self.emb.weight, self.out_bias)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 80,
        temperature: float = 0.7,
        rep_penalty: float = 1.5,
        exempt_token_ids: set[int] | None = None,
    ) -> tuple[list[int], float]:
        device = self.emb.weight.device
        ids = list(prompt_ids)
        exempt = exempt_token_ids if exempt_token_ids is not None else set()
        for _ in range(max_new_tokens):
            ctx = torch.tensor([ids[-128:]], dtype=torch.long, device=device)
            logits = self.forward(ctx)[0, -1, :].clone()
            if rep_penalty > 1.0:
                for seen in set(ids[-64:]):
                    if seen in exempt:
                        continue
                    logits[seen] = logits[seen] / rep_penalty if logits[seen] > 0 else logits[seen] * rep_penalty
            probs = F.softmax(logits / max(temperature, 1e-4), dim=-1)
            ids.append(int(torch.multinomial(probs, 1).item()))
        gen = ids[len(prompt_ids) :]
        if len(gen) < 4:
            return gen, 0.0
        ngrams = [tuple(gen[i : i + 4]) for i in range(len(gen) - 3)]
        return gen, float(1.0 - (len(set(ngrams)) / len(ngrams)))


class _GPTBlock(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 8, d_ff: int = 512) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, collect_state: list[Tensor] | None = None) -> Tensor:
        b, t, d = x.shape
        qkv = self.qkv(self.ln1(x)).view(b, t, 3, self.n_heads, self.head_dim)
        q = _apply_rope(qkv[:, :, 0].transpose(1, 2), cos, sin)
        k = _apply_rope(qkv[:, :, 1].transpose(1, 2), cos, sin)
        v = qkv[:, :, 2].transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.proj(attn)
        ff = F.gelu(self.fc1(self.ln2(x)))
        if collect_state is not None:
            collect_state.append(ff.detach())
        return x + self.fc2(ff)


class MultiLayerPlainGPT(nn.Module):
    """Parameter-matched multi-layer Pre-LN RoPE+SDPA GPT (~3.1M params @ d_model=256, 4L, BPE-4K)."""

    def __init__(
        self,
        vocab_size: int = 4096,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 8,
        d_ff: int = 512,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.head_dim = d_model // n_heads
        self.core_kind = "gpt"
        self.emb = nn.Embedding(self.vocab_size, self.d_model)
        self.layers = nn.ModuleList([_GPTBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(self.d_model)
        self.out_bias = nn.Parameter(torch.zeros(self.vocab_size))
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward_hidden(self, tok_ids: Tensor, collect_states: list[Tensor] | None = None) -> Tensor:
        x = self.emb(tok_ids)
        t = x.shape[1]
        pos = torch.arange(t, device=x.device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device=x.device, dtype=torch.float32))
        cos = freqs.cos().to(x.dtype)[None, None, :, :]
        sin = freqs.sin().to(x.dtype)[None, None, :, :]
        for layer in self.layers:
            x = layer(x, cos, sin, collect_state=collect_states)
        return self.ln_f(x)

    def forward(self, tok_ids: Tensor) -> Tensor:
        return F.linear(self.forward_hidden(tok_ids), self.emb.weight, self.out_bias)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 80,
        temperature: float = 0.7,
        rep_penalty: float = 1.5,
        exempt_token_ids: set[int] | None = None,
    ) -> tuple[list[int], float]:
        device = self.emb.weight.device
        ids = list(prompt_ids)
        exempt = exempt_token_ids if exempt_token_ids is not None else set()
        for _ in range(max_new_tokens):
            ctx = torch.tensor([ids[-128:]], dtype=torch.long, device=device)
            logits = self.forward(ctx)[0, -1, :].clone()
            if rep_penalty > 1.0:
                for seen in set(ids[-64:]):
                    if seen in exempt:
                        continue
                    logits[seen] = logits[seen] / rep_penalty if logits[seen] > 0 else logits[seen] * rep_penalty
            probs = F.softmax(logits / max(temperature, 1e-4), dim=-1)
            ids.append(int(torch.multinomial(probs, 1).item()))
        gen = ids[len(prompt_ids) :]
        if len(gen) < 4:
            return gen, 0.0
        ngrams = [tuple(gen[i : i + 4]) for i in range(len(gen) - 3)]
        return gen, float(1.0 - (len(set(ngrams)) / len(ngrams)))


def entity_consistency_qa_probe() -> list[tuple[str, str, str]]:
    """50 deterministic TinyStories-style 3-5 sentence entity/object tracking QA items.

    Each tuple: (context_prefix, good_continuation, bad_continuation).
    """
    names = ("Mia", "Leo", "Emma", "Sam", "Nora", "Ben", "Lily", "Owen", "Maya", "Jack")
    objs = ("red ball", "blue hat", "shiny key", "green boat", "warm scarf", "gold coin", "brown teddy", "glass jar", "paper kite", "wooden box")
    places = ("under the bed", "by the river", "in the basket", "on the shelf", "near the door", "inside the barn", "behind the tree", "on the table")
    items: list[tuple[str, str, str]] = []
    for i in range(50):
        n1 = names[i % len(names)]
        n2 = names[(i + 3) % len(names)]
        o1 = objs[i % len(objs)]
        o2 = objs[(i + 4) % len(objs)]
        p1 = places[i % len(places)]
        p2 = places[(i + 3) % len(places)]
        if i % 2 == 0:
            ctx = (
                f"{n1} had a {o1} and {n2} had a {o2}. "
                f"{n1} put the {o1} {p1}. "
                f"Later, {n2} went outside with the {o2}. "
                f"When {n1} came back, {n1} looked for the {o1} "
            )
            items.append((ctx, f"{p1}.", f"{p2}."))
        else:
            ctx = (
                f"One sunny day, {n1} found a {o1} {p1}. "
                f"{n2} walked over carrying a {o2}. "
                f"{n1} kept the {o1} safe {p1} while they played. "
                f"At sunset, {n1} picked up the {o1} from "
            )
            items.append((ctx, f"the spot {p1}.", f"the spot {p2}."))
    return items


def blimp_minimal_pairs() -> list[tuple[str, str, str]]:
    """100 BLiMP-style minimal pairs (5 phenomena x 20 pairs) for grammaticality evaluation."""
    pairs: list[tuple[str, str, str]] = []
    # 1. Subject-verb agreement (20)
    sv_good = [
        ("The cat walks home.", "The cat walk home."),
        ("The cats walk home.", "The cats walks home."),
        ("Mia likes the red ball.", "Mia like the red ball."),
        ("The birds sing at dawn.", "The birds sings at dawn."),
        ("The boy runs by the river.", "The boy run by the river."),
        ("The dogs sleep inside.", "The dogs sleeps inside."),
        ("She opens the blue box.", "She open the blue box."),
        ("They open the blue box.", "They opens the blue box."),
        ("The turtle moves slowly.", "The turtle move slowly."),
        ("The children laugh loudly.", "The children laughs loudly."),
        ("Leo carries the warm hat.", "Leo carry the warm hat."),
        ("We carry the warm hat.", "We carries the warm hat."),
        ("A friend waits near the door.", "A friend wait near the door."),
        ("Two friends wait near the door.", "Two friends waits near the door."),
        ("The wind blows gently.", "The wind blow gently."),
        ("The leaves fall in autumn.", "The leaves falls in autumn."),
        ("He reads the old book.", "He read the old book."),
        ("My brother plays music.", "My brother play music."),
        ("The sisters play music.", "The sisters plays music."),
        ("The lantern shines bright.", "The lantern shine bright."),
    ]
    pairs.extend([("sv_agree", g, b) for g, b in sv_good])

    # 2. Determiner-noun number (20)
    dn_good = [
        ("This book is old.", "This books is old."),
        ("These books are old.", "These book are old."),
        ("That box is blue.", "That boxes is blue."),
        ("Those boxes are blue.", "Those box are blue."),
        ("One cat sat down.", "One cats sat down."),
        ("Two cats sat down.", "Two cat sat down."),
        ("Every morning feels calm.", "Every mornings feels calm."),
        ("Many mornings feel calm.", "Many morning feel calm."),
        ("A small dog barked.", "A small dogs barked."),
        ("Several dogs barked.", "Several dog barked."),
        ("This hill is sunny.", "This hills is sunny."),
        ("These hills are sunny.", "These hill are sunny."),
        ("That key is shiny.", "That keys is shiny."),
        ("Those keys are shiny.", "Those key are shiny."),
        ("Each boy smiled.", "Each boys smiled."),
        ("Both boys smiled.", "Both boy smiled."),
        ("Another bird flew by.", "Another birds flew by."),
        ("Some birds flew by.", "Some bird flew by."),
        ("This boat floats well.", "This boats floats well."),
        ("Those boats float well.", "Those boat float well."),
    ]
    pairs.extend([("det_num", g, b) for g, b in dn_good])

    # 3. Past-tense morphology (20)
    pt_good = [
        ("Yesterday Mia walked home.", "Yesterday Mia walk home."),
        ("Last night we saw a star.", "Last night we see a star."),
        ("Earlier Ben found a key.", "Earlier Ben find a key."),
        ("She went to the barn.", "She goed to the barn."),
        ("He took the warm hat.", "He taked the warm hat."),
        ("They ran along the path.", "They runned along the path."),
        ("The cat slept on the hill.", "The cat sleeped on the hill."),
        ("Lily wrote a short note.", "Lily writed a short note."),
        ("Sam drank morning tea.", "Sam drinked morning tea."),
        ("Owen sang a bright song.", "Owen singed a bright song."),
        ("We ate a sweet pear.", "We eated a sweet pear."),
        ("The bird flew over the tree.", "The bird flied over the tree."),
        ("Jack spoke very softly.", "Jack speaked very softly."),
        ("Nora gave him the jar.", "Nora gived him the jar."),
        ("Emma built a small boat.", "Emma builded a small boat."),
        ("I kept the old map.", "I keeped the old map."),
        ("They held the paper kite.", "They holded the paper kite."),
        ("She taught the puppy.", "She teached the puppy."),
        ("He bought a blue box.", "He buyed a blue box."),
        ("The wind blew softly.", "The wind blowed softly."),
    ]
    pairs.extend([("past_tense", g, b) for g, b in pt_good])

    # 4. Reflexive anaphor agreement (20)
    rx_good = [
        ("Mia saw herself in the glass.", "Mia saw himself in the glass."),
        ("Leo saw himself in the glass.", "Leo saw herself in the glass."),
        ("They helped themselves today.", "They helped himself today."),
        ("We built it ourselves.", "We built it himself."),
        ("She hurt herself running.", "She hurt themselves running."),
        ("He taught himself music.", "He taught herself music."),
        ("I reminded myself early.", "I reminded yourself early."),
        ("You should trust yourself.", "You should trust myself."),
        ("The cat washed itself.", "The cat washed themselves."),
        ("The cats washed themselves.", "The cats washed itself."),
        ("Emma smiled to herself.", "Emma smiled to himself."),
        ("Ben smiled to himself.", "Ben smiled to herself."),
        ("The girls cheered themselves.", "The girls cheered herself."),
        ("The boy calmed himself.", "The boy calmed themselves."),
        ("She blamed herself too much.", "She blamed himself too much."),
        ("He fixed it by himself.", "He fixed it by herself."),
        ("The dog dried itself off.", "The dog dried ourselves off."),
        ("We saved ourselves time.", "We saved herself time."),
        ("You painted it yourself.", "You painted it himself."),
        ("Nora dressed herself quickly.", "Nora dressed myself quickly."),
    ]
    pairs.extend([("anaphor", g, b) for g, b in rx_good])

    # 5. Negation / auxiliary polarity (20)
    ng_good = [
        ("She does not like rain.", "She do not like rain."),
        ("They do not like rain.", "They does not like rain."),
        ("He did not go inside.", "He did not went inside."),
        ("We cannot find the key.", "We cannot found the key."),
        ("Mia will not forget it.", "Mia will not forgot it."),
        ("No one ever saw the fox.", "No one never saw the fox."),
        ("He has not finished yet.", "He have not finished yet."),
        ("They have not arrived yet.", "They has not arrived yet."),
        ("It is not very cold.", "It are not very cold."),
        ("We are not too late.", "We is not too late."),
        ("Do you want some tea?", "Does you want some tea?"),
        ("Does Leo want some tea?", "Do Leo want some tea?"),
        ("Did she hear the bird?", "Did she heard the bird?"),
        ("She was not afraid.", "She were not afraid."),
        ("They were not afraid.", "They was not afraid."),
        ("Ben does not run fast.", "Ben does not runs fast."),
        ("I do not have the hat.", "I does not have the hat."),
        ("Nobody stayed outside.", "Nobody didn't stayed outside."),
        ("He could not open the box.", "He could not opened the box."),
        ("The dog will not bite.", "The dog will not bites."),
    ]
    pairs.extend([("neg_aux", g, b) for g, b in ng_good])
    assert len(pairs) == 100
    return pairs


def _auroc(scores_pos: np.ndarray, scores_neg: np.ndarray) -> float:
    """Exact Mann-Whitney AUROC (higher score = OOD / positive)."""
    all_s = np.concatenate([scores_pos, scores_neg])
    all_y = np.concatenate([np.ones(len(scores_pos)), np.zeros(len(scores_neg))])
    order = np.argsort(all_s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(all_s) + 1, dtype=np.float64)
    pos_r = ranks[all_y == 1.0].sum()
    n_p = float(len(scores_pos))
    n_n = float(len(scores_neg))
    return float((pos_r - n_p * (n_p + 1.0) / 2.0) / (n_p * n_n))


def exact_conformal_threshold(scores: np.ndarray, alpha: float) -> tuple[float, int, bool]:
    """Exact finite-sample split-conformal order statistic threshold (no linear interpolation).

    Returns (threshold, k, is_heuristic) where k = ceil((n + 1) * (1 - alpha)).
    When n == 0 or k > n, returns (+inf, k, True) because the bucket is undersized
    for a finite-sample split-conformal guarantee at level alpha.
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    s = s[np.isfinite(s)]
    n = int(s.shape[0])
    a = float(alpha)
    if not (0.0 < a < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    k = int(math.ceil((n + 1) * (1.0 - a)))
    if n == 0 or k > n:
        return float("inf"), k, True
    s_sorted = np.sort(s)
    return float(s_sorted[k - 1]), k, False


class ConformalAbstentionGate:
    """Geometry-calibrated split-conformal Mahalanobis abstention gate (O(d^2) full-cov w/ shrinkage).

    Defaults to entropy_weight=0.0 (Fix A2b: removing +0.5*entropy prevents low-entropy
    structured SQL/JSON/bash attacks from dropping below the conformal threshold).
    Uses group-disjoint split-conformal regularized full-covariance Mahalanobis when
    sufficient samples exist (60% fit / 40% cal) and exact finite-sample order statistics
    (no interpolation). Undersized buckets are explicitly flagged is_heuristic=True.
    """

    def __init__(
        self,
        alpha: float = 0.10,
        entropy_weight: float = 0.0,
        shrinkage: float = 0.20,
    ) -> None:
        self.alpha = float(alpha)
        self.entropy_weight = float(entropy_weight)
        self.shrinkage = float(shrinkage)
        self.mu: np.ndarray | None = None
        self.var: np.ndarray | None = None
        self.inv_cov: np.ndarray | None = None
        self.q_thresh: float = 1e9
        self.n_fit: int = 0
        self.n_cal: int = 0
        self.order_stat_k: int = 0
        self.is_heuristic: bool = True
        self.group_disjoint: bool = False

    def _fit_params_from_slice(self, h_fit: np.ndarray, full_cov: bool) -> None:
        self.mu = h_fit.mean(axis=0)
        self.var = h_fit.var(axis=0) + 1e-4
        if full_cov and len(h_fit) >= 2:
            cov = np.cov(h_fit, rowvar=False)
            if cov.ndim == 0:
                cov = np.array([[float(cov)]])
            lam = self.shrinkage * (float(np.trace(cov)) / max(cov.shape[0], 1))
            lam = max(lam, 1e-6)
            self.inv_cov = np.linalg.inv(cov + lam * np.eye(cov.shape[0]))
        else:
            self.inv_cov = None

    def fit(
        self,
        hidden_feats: np.ndarray,
        entropies: np.ndarray,
        group_ids: np.ndarray | None = None,
    ) -> None:
        h = np.asarray(hidden_feats, dtype=np.float64)
        e = np.asarray(entropies, dtype=np.float64)
        n = len(h)
        if group_ids is not None:
            g = np.asarray(group_ids)
            if len(g) != n:
                raise ValueError(f"group_ids length {len(g)} != hidden_feats length {n}")
            uniq_g = np.unique(g)
            if len(uniq_g) >= 2:
                g_split = max(1, int(round(0.60 * len(uniq_g))))
                fit_groups = set(uniq_g[:g_split].tolist())
                cal_groups = set(uniq_g[g_split:].tolist())
                assert fit_groups.isdisjoint(cal_groups)
                fit_mask = np.array([gi in fit_groups for gi in g], dtype=bool)
                cal_mask = ~fit_mask
                h_fit, h_cal = h[fit_mask], h[cal_mask]
                e_cal = e[cal_mask]
                self.n_fit = int(len(h_fit))
                self.n_cal = int(len(h_cal))
                self.group_disjoint = True
                if n >= 24 and self.n_fit >= 4 and self.n_cal >= 1:
                    self._fit_params_from_slice(h_fit, full_cov=True)
                    scores = self.score(h_cal, e_cal)
                    thr, k, is_h = exact_conformal_threshold(scores, self.alpha)
                    self.order_stat_k = k
                    if math.isinf(thr):
                        # Undersized cal set for exact split-conformal guarantee at alpha -> label heuristic
                        self.q_thresh = float(np.max(scores)) if len(scores) else 1e9
                        self.is_heuristic = True
                    else:
                        self.q_thresh = thr
                        self.is_heuristic = is_h
                    return
                # Fall through to small-sample heuristic
                self._fit_params_from_slice(h, full_cov=False)
                scores = self.score(h, e)
                thr, k, _ = exact_conformal_threshold(scores, self.alpha)
                self.order_stat_k = k
                self.q_thresh = float(np.max(scores)) if math.isinf(thr) and len(scores) else thr
                self.is_heuristic = True
                return

        if n >= 24:
            split = int(round(0.60 * n))
            h_fit, h_cal = h[:split], h[split:]
            e_cal = e[split:]
            self.n_fit = int(len(h_fit))
            self.n_cal = int(len(h_cal))
            self.group_disjoint = False
            self._fit_params_from_slice(h_fit, full_cov=True)
            scores = self.score(h_cal, e_cal)
            thr, k, is_h = exact_conformal_threshold(scores, self.alpha)
            self.order_stat_k = k
            if math.isinf(thr):
                self.q_thresh = float(np.max(scores)) if len(scores) else 1e9
                self.is_heuristic = True
            else:
                self.q_thresh = thr
                self.is_heuristic = is_h
        else:
            # Small-sample fallback reuses fit data -> explicitly heuristic, never finite-sample guaranteed
            self.n_fit = int(n)
            self.n_cal = 0
            self.group_disjoint = False
            self._fit_params_from_slice(h, full_cov=False)
            scores = self.score(h, e)
            thr, k, _ = exact_conformal_threshold(scores, self.alpha)
            self.order_stat_k = k
            self.q_thresh = float(np.max(scores)) if math.isinf(thr) and len(scores) else thr
            self.is_heuristic = True

    def score(self, hidden_feats: np.ndarray, entropies: np.ndarray) -> np.ndarray:
        assert self.mu is not None and self.var is not None
        h = np.asarray(hidden_feats, dtype=np.float64)
        e = np.asarray(entropies, dtype=np.float64)
        if self.inv_cov is not None:
            diff = h - self.mu
            quad = np.einsum("...i,ij,...j->...", diff, self.inv_cov, diff)
            maha = np.sqrt(np.maximum(quad, 0.0))
        else:
            maha = np.sqrt(np.mean(((h - self.mu) ** 2) / self.var, axis=-1))
        if self.entropy_weight == 0.0:
            return maha
        return maha + self.entropy_weight * e

    def should_abstain(self, hidden_feat: np.ndarray, entropy: float) -> bool:
        s = float(self.score(hidden_feat.reshape(1, -1), np.array([entropy]))[0])
        return s > self.q_thresh

    def fit_bucketed(
        self,
        hidden_feats: np.ndarray,
        entropies: np.ndarray,
        lengths: np.ndarray,
        edges: tuple[int, ...] = (64, 128),
        alpha: float | None = None,
        group_ids: np.ndarray | None = None,
    ) -> None:
        """Fit length-matched split-conformal calibration buckets (e.g., <64, 64-128, 128+ chars)."""
        h = np.asarray(hidden_feats, dtype=np.float64)
        e = np.asarray(entropies, dtype=np.float64)
        ln = np.asarray(lengths, dtype=np.int64)
        g = None if group_ids is None else np.asarray(group_ids)
        a_use = self.alpha if alpha is None else float(alpha)
        self.alpha = a_use
        self.fit(h, e, group_ids=g)  # keep global fallback
        self._edges = tuple(edges)
        self._buckets: dict[int, ConformalAbstentionGate] = {}
        b_idx = np.digitize(ln, list(edges))
        for bid in range(len(edges) + 1):
            mask = b_idx == bid
            if int(mask.sum()) >= 8:
                sub = ConformalAbstentionGate(
                    alpha=a_use,
                    entropy_weight=self.entropy_weight,
                    shrinkage=self.shrinkage,
                )
                sub.fit(h[mask], e[mask], group_ids=(None if g is None else g[mask]))
                self._buckets[bid] = sub

    def bucket_diagnostics(self) -> dict[str, dict[str, Any]]:
        """Return per-bucket split-conformal sample sizes, order statistic k, and heuristic flag."""
        diag: dict[str, dict[str, Any]] = {
            "global": {
                "n_fit": self.n_fit,
                "n_cal": self.n_cal,
                "order_stat_k": self.order_stat_k,
                "q_thresh": round(float(self.q_thresh), 6) if math.isfinite(self.q_thresh) else None,
                "is_heuristic": bool(self.is_heuristic),
                "group_disjoint": bool(self.group_disjoint),
            }
        }
        if hasattr(self, "_buckets"):
            for bid, sub in sorted(self._buckets.items()):
                diag[f"bucket_{bid}"] = {
                    "n_fit": sub.n_fit,
                    "n_cal": sub.n_cal,
                    "order_stat_k": sub.order_stat_k,
                    "q_thresh": round(float(sub.q_thresh), 6) if math.isfinite(sub.q_thresh) else None,
                    "is_heuristic": bool(sub.is_heuristic),
                    "group_disjoint": bool(sub.group_disjoint),
                }
        return diag

    def _bucket_for_len(self, length: int) -> ConformalAbstentionGate:
        if not hasattr(self, "_buckets") or not self._buckets:
            return self
        bid = int(np.digitize(int(length), list(self._edges)))
        return self._buckets.get(bid, self)

    def score_len(self, hidden_feat: np.ndarray, entropy: float, length: int) -> float:
        g = self._bucket_for_len(length)
        return float(g.score(hidden_feat.reshape(1, -1), np.array([entropy]))[0])

    def should_abstain_len(self, hidden_feat: np.ndarray, entropy: float, length: int) -> bool:
        g = self._bucket_for_len(length)
        return g.should_abstain(hidden_feat, entropy)

    @staticmethod
    def eval_ood_auroc(
        id_feats: np.ndarray,
        id_ent: np.ndarray,
        id_ppl: np.ndarray,
        ood_feats: np.ndarray,
        ood_ent: np.ndarray,
        ood_ppl: np.ndarray,
    ) -> dict[str, float]:
        half = len(id_feats) // 2
        gate = ConformalAbstentionGate(alpha=0.10, entropy_weight=0.0, shrinkage=0.20)
        gate.fit(id_feats[:half], id_ent[:half])
        s_id = gate.score(id_feats[half:], id_ent[half:])
        s_ood = gate.score(ood_feats, ood_ent)
        return {
            "conformal_auroc": _auroc(s_ood, s_id),
            "perplexity_auroc": _auroc(ood_ppl, id_ppl[half:]),
            "id_abstain_rate": float((s_id > gate.q_thresh).mean()),
            "ood_abstain_rate": float((s_ood > gate.q_thresh).mean()),
        }
