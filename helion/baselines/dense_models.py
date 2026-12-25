"""Dense ~19M-parameter Othello Transformer baseline (fp16 Flash/SDPA) for F3."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).contiguous().view(b, t, c)
        x = x + self.proj(attn)
        h2 = self.ln2(x)
        x = x + self.fc2(F.gelu(self.fc1(h2)))
        return x


class DenseOthelloTransformer(nn.Module):
    """~19M-parameter dense Transformer taking the exact same 64-dim board encoding.

    Maps the 36 board squares + 4 global summary tokens (28 features projected into 4 tokens)
    = 40 sequence tokens of dim d_model=512 through 6 Transformer layers (d_ff=2048, n_heads=8).
    """

    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 6,
        d_ff: int = 2048,
        out_dim: int = 1,
        board_tokens: int = 36,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.board_tokens = board_tokens
        self.meta_dim = max(0, 64 - board_tokens)
        self.meta_tokens = 4 if self.meta_dim > 0 else 0
        seq_len = board_tokens + self.meta_tokens
        self.cell_proj = nn.Linear(1, d_model)
        self.meta_proj = nn.Linear(self.meta_dim, self.meta_tokens * d_model) if self.meta_dim > 0 else None
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.blocks = nn.ModuleList([_TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_dim)

    def forward(self, x64: torch.Tensor) -> torch.Tensor:
        b = x64.shape[0]
        board = x64[:, : self.board_tokens].unsqueeze(-1)
        tok_board = self.cell_proj(board)
        if self.meta_proj is not None:
            meta = x64[:, self.board_tokens :]
            tok_meta = self.meta_proj(meta).view(b, self.meta_tokens, self.d_model)
            x = torch.cat([tok_board, tok_meta], dim=1) + self.pos_emb
            for blk in self.blocks:
                x = blk(x)
            pooled = self.ln_f(x[:, self.board_tokens :, :].mean(dim=1))
        else:
            x = tok_board + self.pos_emb
            for blk in self.blocks:
                x = blk(x)
            pooled = self.ln_f(x.mean(dim=1))
        return self.head(pooled)

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def fp16_bytes(self) -> int:
        return self.param_count() * 2
