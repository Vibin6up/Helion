"""Exact 32 KiB and 64 KiB SMEM byte layouts for Helion F1 kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

Variant = Literal["s2", "h3", "real", "dyt"]
Tier = Literal["32k", "64k"]


@dataclass(frozen=True)
class TierSpec:
    tier: Tier
    smem_bytes: int
    n_spinors: int
    d_state: int
    d_in: int
    d_out: int
    has_out_bias: bool
    reserved_bytes: int
    off_w_core: int
    off_w_in: int
    off_w_out: int
    off_b_core: int
    off_p1: int
    off_p2: int
    off_p3: int
    off_out_bias: int


def _make_tier_spec(tier: Tier) -> TierSpec:
    if tier == "32k":
        n_s, d_in, d_out, has_bias, reserved = 32, 64, 8, False, 0
        target = 32768
    elif tier == "64k":
        n_s, d_in, d_out, has_bias, reserved = 48, 64, 16, True, 224
        target = 65536
    else:
        raise ValueError(f"Unknown tier: {tier!r}")

    d_state = 3 * n_s
    off = 0
    off_w_core = off
    off += d_state * 3 * n_s * 2
    off_w_in = off
    off += d_in * 3 * n_s * 2
    off_w_out = off
    off += d_out * 3 * n_s * 2
    off_b_core = off
    off += 3 * n_s * 2
    off_p1 = off
    off += 3 * n_s * 2
    off_p2 = off
    off += n_s * 2
    off_p3 = off
    off += n_s * 2
    off_out_bias = off
    if has_bias:
        off += d_out * 2
    off += reserved
    assert off == target, f"Tier {tier} layout mismatch: {off} != {target}"

    return TierSpec(
        tier=tier,
        smem_bytes=target,
        n_spinors=n_s,
        d_state=d_state,
        d_in=d_in,
        d_out=d_out,
        has_out_bias=has_bias,
        reserved_bytes=reserved,
        off_w_core=off_w_core,
        off_w_in=off_w_in,
        off_w_out=off_w_out,
        off_b_core=off_b_core,
        off_p1=off_p1,
        off_p2=off_p2,
        off_p3=off_p3,
        off_out_bias=off_out_bias,
    )


TIER_SPECS: dict[Tier, TierSpec] = {
    "32k": _make_tier_spec("32k"),
    "64k": _make_tier_spec("64k"),
}

MITOTIC_CHANNEL_BYTES = 16384
MITOTIC_FIELD_BYTES = 64 * 3 * 32 * 2   # 12,288 B
MITOTIC_ASSOC_BYTES = 64 * 8 * 2        # 1,024 B
MITOTIC_RESERVED_BYTES = MITOTIC_CHANNEL_BYTES - MITOTIC_FIELD_BYTES - MITOTIC_ASSOC_BYTES  # 3,072 B
assert MITOTIC_RESERVED_BYTES == 3072


def pack_mitotic_channel(
    m_field: torch.Tensor,
    m_assoc: torch.Tensor,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Pack a single 16 KiB Solis AutoMitosis channel into exact uint8[16384] (fp16).

    Layout:
      m_field:  [64, 3, 32] fp16 -> 12,288 B (bytes 0..12287)
      m_assoc:  [64, 8]     fp16 ->  1,024 B (bytes 12288..13311)
      reserved: 3,072 B zero-pad            (bytes 13312..16383)
    """
    assert tuple(m_field.shape) == (64, 3, 32), f"m_field shape {tuple(m_field.shape)}"
    assert tuple(m_assoc.shape) == (64, 8), f"m_assoc shape {tuple(m_assoc.shape)}"
    parts = [
        m_field.detach().to(dtype=torch.float16).contiguous().view(-1),
        m_assoc.detach().to(dtype=torch.float16).contiguous().view(-1),
        torch.zeros(MITOTIC_RESERVED_BYTES // 2, dtype=torch.float16, device=m_field.device),
    ]
    blob = torch.cat(parts, dim=0).view(torch.uint8).contiguous()
    if blob.numel() != MITOTIC_CHANNEL_BYTES:
        raise RuntimeError(f"Mitotic channel size {blob.numel()} != {MITOTIC_CHANNEL_BYTES}")
    if device is not None:
        blob = blob.to(device=device, non_blocking=False)
    return blob


def pack_weights(
    tier: Tier,
    w_core: torch.Tensor,
    w_in: torch.Tensor,
    w_out: torch.Tensor,
    b_core: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    p3: torch.Tensor,
    out_bias: torch.Tensor | None = None,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Pack float tensors into an exact fp16 uint8 blob of size 32,768 or 65,536 bytes.

    Shapes:
      w_core: [D_state, 3, N_s]  (input index j = src * 3 + c_in, output c_out, dst)
      w_in:   [D_in, 3, N_s]
      w_out:  [D_out, 3, N_s]
      b_core: [3, N_s]
      p1:     [3, N_s]           (omega for s2/h3, rms_g for real)
      p2:     [N_s]              (gamma / step_scale / res_scale)
      p3:     [N_s]              (alpha / curv_c / in_scale)
      out_bias: [D_out] (used only in 64k tier; ignored/omitted in 32k)
    """
    spec = TIER_SPECS[tier]
    n_s, d_s, d_in, d_out = spec.n_spinors, spec.d_state, spec.d_in, spec.d_out

    assert tuple(w_core.shape) == (d_s, 3, n_s), f"w_core shape {tuple(w_core.shape)}"
    assert tuple(w_in.shape) == (d_in, 3, n_s), f"w_in shape {tuple(w_in.shape)}"
    assert tuple(w_out.shape) == (d_out, 3, n_s), f"w_out shape {tuple(w_out.shape)}"
    assert tuple(b_core.shape) == (3, n_s), f"b_core shape {tuple(b_core.shape)}"
    assert tuple(p1.shape) == (3, n_s), f"p1 shape {tuple(p1.shape)}"
    assert tuple(p2.shape) == (n_s,), f"p2 shape {tuple(p2.shape)}"
    assert tuple(p3.shape) == (n_s,), f"p3 shape {tuple(p3.shape)}"

    parts: list[torch.Tensor] = [
        w_core.detach().to(dtype=torch.float16).contiguous().view(-1),
        w_in.detach().to(dtype=torch.float16).contiguous().view(-1),
        w_out.detach().to(dtype=torch.float16).contiguous().view(-1),
        b_core.detach().to(dtype=torch.float16).contiguous().view(-1),
        p1.detach().to(dtype=torch.float16).contiguous().view(-1),
        p2.detach().to(dtype=torch.float16).contiguous().view(-1),
        p3.detach().to(dtype=torch.float16).contiguous().view(-1),
    ]
    if spec.has_out_bias:
        if out_bias is None:
            parts.append(torch.zeros(d_out, dtype=torch.float16, device=w_core.device))
        else:
            assert tuple(out_bias.shape) == (d_out,), f"out_bias shape {tuple(out_bias.shape)}"
            parts.append(out_bias.detach().to(dtype=torch.float16).contiguous().view(-1))
    if spec.reserved_bytes > 0:
        parts.append(
            torch.zeros(spec.reserved_bytes // 2, dtype=torch.float16, device=w_core.device)
        )

    packed_fp16 = torch.cat(parts, dim=0)
    packed_u8 = packed_fp16.view(torch.uint8).contiguous()
    if packed_u8.numel() != spec.smem_bytes:
        raise RuntimeError(f"Packed size {packed_u8.numel()} != expected {spec.smem_bytes}")
    if device is not None:
        packed_u8 = packed_u8.to(device=device, non_blocking=False)
    return packed_u8


W8A16_64K_BYTES = 65536
W8A16_64K_N_S = 64
W8A16_64K_D_STATE = 3 * W8A16_64K_N_S  # 192
W8A16_64K_D_IN = 64
W8A16_64K_D_OUT = 16


def _sym_int8_quant(t: torch.Tensor) -> tuple[torch.Tensor, float]:
    tf = t.detach().to(dtype=torch.float32).contiguous()
    max_abs = float(tf.abs().max().item())
    if max_abs == 0.0:
        return torch.zeros_like(tf, dtype=torch.int8), 1.0
    scale = max_abs / 127.0
    q = torch.clamp(torch.round(tf / scale), -127.0, 127.0).to(torch.int8)
    return q, scale


def pack_weights_w8a16_64k(
    w_core: torch.Tensor,
    w_in: torch.Tensor,
    w_out: torch.Tensor,
    b_core: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    p3: torch.Tensor,
    out_bias: torch.Tensor | None = None,
    device: str | torch.device | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Pack N_S=64 (52,224 matrix weight params, 1.62x FP16 64k) into exact 65,536 B W8A16 SMEM blob.

    Layout (all offsets 16-byte aligned):
      w_core   int8  [192, 3, 64] -> 36,864 B (off 0)
      w_in     int8  [64,  3, 64] -> 12,288 B (off 36,864)
      w_out    int8  [16,  3, 64] ->  3,072 B (off 49,152)
      b_core   fp16  [3, 64]      ->    384 B (off 52,224)
      p1       fp16  [3, 64]      ->    384 B (off 52,608)
      p2       fp16  [64]         ->    128 B (off 52,992)
      p3       fp16  [64]         ->    128 B (off 53,120)
      out_bias fp16  [16]         ->     32 B (off 53,248)
      scales   fp32  [4]          ->     16 B (off 53,280): [s_core, s_in, s_out, 0.0]
      pad      uint8 [12,240]     -> 12,240 B (off 53,296)
    """
    n_s, d_s, d_in, d_out = W8A16_64K_N_S, W8A16_64K_D_STATE, W8A16_64K_D_IN, W8A16_64K_D_OUT
    assert tuple(w_core.shape) == (d_s, 3, n_s)
    assert tuple(w_in.shape) == (d_in, 3, n_s)
    assert tuple(w_out.shape) == (d_out, 3, n_s)
    assert tuple(b_core.shape) == (3, n_s)
    assert tuple(p1.shape) == (3, n_s)
    assert tuple(p2.shape) == (n_s,)
    assert tuple(p3.shape) == (n_s,)

    dev = w_core.device
    qc, sc = _sym_int8_quant(w_core)
    qi, si = _sym_int8_quant(w_in)
    qo, so = _sym_int8_quant(w_out)
    ob = torch.zeros(d_out, dtype=torch.float16, device=dev) if out_bias is None else out_bias.detach().to(torch.float16).contiguous()
    scales = torch.tensor([sc, si, so, 0.0], dtype=torch.float32, device=dev)

    chunks = [
        qc.view(torch.uint8).contiguous().view(-1),
        qi.view(torch.uint8).contiguous().view(-1),
        qo.view(torch.uint8).contiguous().view(-1),
        b_core.detach().to(torch.float16).contiguous().view(torch.uint8).view(-1),
        p1.detach().to(torch.float16).contiguous().view(torch.uint8).view(-1),
        p2.detach().to(torch.float16).contiguous().view(torch.uint8).view(-1),
        p3.detach().to(torch.float16).contiguous().view(torch.uint8).view(-1),
        ob.view(torch.uint8).view(-1),
        scales.view(torch.uint8).view(-1),
    ]
    used = sum(int(c.numel()) for c in chunks)
    assert used == 53296, f"W8A16 header mismatch: {used}"
    chunks.append(torch.zeros(W8A16_64K_BYTES - used, dtype=torch.uint8, device=dev))
    blob = torch.cat(chunks, dim=0).contiguous()
    assert blob.numel() == W8A16_64K_BYTES
    if device is not None:
        blob = blob.to(device=device, non_blocking=False)
    return blob, {"s_core": sc, "s_in": si, "s_out": so}
