"""Triton kernels of Chapter 39 (RTX 3090, Triton 3.4, PyTorch 2.8)."""
import math
import torch
import triton
import triton.language as tl


@triton.jit
def attn_forward(Q, K, V, O, L, N, scale, causal: tl.constexpr, D: tl.constexpr,
                 BR: tl.constexpr, BC: tl.constexpr):
    # One program: BR query rows of one head. It streams over all key tiles.
    first = tl.program_id(0) * BR
    base = tl.program_id(1) * N
    row = first + tl.arange(0, BR)
    col = tl.arange(0, D)
    q = tl.load(Q + (base + row[:, None]) * D + col[None, :],
                mask=row[:, None] < N, other=0.0)
    m = tl.full((BR,), -float("inf"), tl.float32)
    l = tl.zeros((BR,), tl.float32)
    acc = tl.zeros((BR, D), tl.float32)
    end = tl.minimum(first + BR, N) if causal else N
    for start in range(0, end, BC):
        key = start + tl.arange(0, BC)
        k = tl.load(K + (base + key[:, None]) * D + col[None, :],
                    mask=key[:, None] < N, other=0.0)
        v = tl.load(V + (base + key[:, None]) * D + col[None, :],
                    mask=key[:, None] < N, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        allowed = key[None, :] < N
        if causal:
            allowed = allowed & (key[None, :] <= row[:, None])
        s = tl.where(allowed, s, -float("inf"))
        m_new = tl.maximum(m, tl.max(s, axis=1))
        # With other masks a row may still be empty here: use 0 as a stand-in.
        safe = tl.where(m_new > -float("inf"), m_new, 0.0)
        p = tl.exp(s - safe[:, None])
        shrink = tl.exp(m - safe)
        l = l * shrink + tl.sum(p, axis=1)
        acc = acc * shrink[:, None] + tl.dot(p.to(v.dtype), v)
        m = m_new
    out = acc / l[:, None]
    tl.store(O + (base + row[:, None]) * D + col[None, :], out.to(O.dtype.element_ty),
             mask=row[:, None] < N)
    tl.store(L + base + row, m + tl.log(l), mask=row < N)


@triton.jit
def attn_backward(Q, K, V, O, L, G, dQ, dK, dV, N, scale, causal: tl.constexpr,
                  D: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    # One program: BC keys of one head. It owns dK and dV of these keys.
    start = tl.program_id(0) * BC
    base = tl.program_id(1) * N
    key = start + tl.arange(0, BC)
    col = tl.arange(0, D)
    k = tl.load(K + (base + key[:, None]) * D + col[None, :],
                mask=key[:, None] < N, other=0.0)
    v = tl.load(V + (base + key[:, None]) * D + col[None, :],
                mask=key[:, None] < N, other=0.0)
    dk = tl.zeros((BC, D), tl.float32)
    dv = tl.zeros((BC, D), tl.float32)
    begin = (start // BR) * BR if causal else 0
    for first in range(begin, N, BR):
        row = first + tl.arange(0, BR)
        at = (base + row[:, None]) * D + col[None, :]
        inside = row[:, None] < N
        q = tl.load(Q + at, mask=inside, other=0.0)
        g = tl.load(G + at, mask=inside, other=0.0)
        o = tl.load(O + at, mask=inside, other=0.0)
        lse = tl.load(L + base + row, mask=row < N, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        allowed = (key[None, :] < N) & inside
        if causal:
            allowed = allowed & (key[None, :] <= row[:, None])
        p = tl.where(allowed, tl.exp(s - lse[:, None]), 0.0)
        half_p = p.to(q.dtype)
        dv += tl.dot(tl.trans(half_p), g)
        mean = tl.sum(g.to(tl.float32) * o.to(tl.float32), axis=1)
        ds = p * (tl.dot(g, tl.trans(v)) - mean[:, None])
        half_ds = ds.to(q.dtype)
        dk += tl.dot(tl.trans(half_ds), q) * scale
        # Many programs add to the same rows of dQ, in an order that nobody fixes.
        tl.atomic_add(dQ + at, tl.dot(half_ds, k) * scale, mask=inside)
    at = (base + key[:, None]) * D + col[None, :]
    tl.store(dK + at, dk, mask=key[:, None] < N)
    tl.store(dV + at, dv, mask=key[:, None] < N)


@triton.jit
def attn_dq_ordered(Q, K, V, O, L, G, dQ, N, scale, causal: tl.constexpr,
                    D: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    # The same dQ, but every row has a single owner that adds in a fixed order.
    first = tl.program_id(0) * BR
    base = tl.program_id(1) * N
    row = first + tl.arange(0, BR)
    col = tl.arange(0, D)
    at = (base + row[:, None]) * D + col[None, :]
    inside = row[:, None] < N
    q = tl.load(Q + at, mask=inside, other=0.0)
    g = tl.load(G + at, mask=inside, other=0.0)
    o = tl.load(O + at, mask=inside, other=0.0)
    lse = tl.load(L + base + row, mask=row < N, other=0.0)
    mean = tl.sum(g.to(tl.float32) * o.to(tl.float32), axis=1)
    dq = tl.zeros((BR, D), tl.float32)
    end = tl.minimum(first + BR, N) if causal else N
    for start in range(0, end, BC):
        key = start + tl.arange(0, BC)
        there = (base + key[:, None]) * D + col[None, :]
        k = tl.load(K + there, mask=key[:, None] < N, other=0.0)
        v = tl.load(V + there, mask=key[:, None] < N, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        allowed = (key[None, :] < N) & inside
        if causal:
            allowed = allowed & (key[None, :] <= row[:, None])
        p = tl.where(allowed, tl.exp(s - lse[:, None]), 0.0)
        ds = p * (tl.dot(g, tl.trans(v)) - mean[:, None])
        dq += tl.dot(ds.to(q.dtype), k)
    tl.store(dQ + at, dq * scale, mask=inside)


@triton.jit
def decode_part(Q, K, V, part, N, PER, scale, D: tl.constexpr, BC: tl.constexpr):
    # One query per head; program (b, h) handles PER keys from b * PER on.
    piece = tl.program_id(0)
    head = tl.program_id(1)
    col = tl.arange(0, D)
    q = tl.load(Q + head * D + col).to(tl.float32) * scale
    m = tl.full((1,), -float("inf"), tl.float32)
    l = tl.zeros((1,), tl.float32)
    acc = tl.zeros((D,), tl.float32)
    end = tl.minimum((piece + 1) * PER, N)
    for start in range(piece * PER, end, BC):
        key = start + tl.arange(0, BC)
        at = (head * N + key[:, None]) * D + col[None, :]
        inside = key < end
        k = tl.load(K + at, mask=inside[:, None], other=0.0).to(tl.float32)
        v = tl.load(V + at, mask=inside[:, None], other=0.0).to(tl.float32)
        s = tl.where(inside, tl.sum(k * q[None, :], axis=1), -float("inf"))
        m_new = tl.maximum(m, tl.max(s, axis=0))
        p = tl.exp(s - m_new)
        shrink = tl.exp(m - m_new)
        l = l * shrink + tl.sum(p, axis=0)
        acc = acc * shrink + tl.sum(p[:, None] * v, axis=0)
        m = m_new
    # The state of this piece: D weighted values, then m, then l.
    out = part + (head * tl.num_programs(0) + piece) * (D + 2)
    tl.store(out + col, acc)
    tl.store(out + D + tl.arange(0, 1), m)
    tl.store(out + D + 1 + tl.arange(0, 1), l)


@triton.jit
def decode_merge(part, O, pieces, D: tl.constexpr, P: tl.constexpr):
    head = tl.program_id(0)
    col = tl.arange(0, D)
    piece = tl.arange(0, P)
    here = part + (head * pieces + piece) * (D + 2)
    m = tl.load(here + D, mask=piece < pieces, other=-float("inf"))
    l = tl.load(here + D + 1, mask=piece < pieces, other=0.0)
    acc = tl.load(here[:, None] + col[None, :], mask=piece[:, None] < pieces, other=0.0)
    w = tl.exp(m - tl.max(m, axis=0))
    out = tl.sum(w[:, None] * acc, axis=0) / tl.sum(w * l, axis=0)
    tl.store(O + head * D + col, out.to(O.dtype.element_ty))


@triton.jit
def matmul_w4(X, W, S, Y, M, KK, NN, four_bit: tl.constexpr, GROUP: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Y = X W^T. W has NN rows of KK weights, in FP16 or as packed 4-bit integers.
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, KK, BK):
        k = k0 + tl.arange(0, BK)
        x = tl.load(X + m[:, None] * KK + k[None, :], mask=m[:, None] < M, other=0.0)
        if four_bit:
            byte = tl.load(W + n[:, None] * (KK // 2) + (k // 2)[None, :],
                           mask=n[:, None] < NN, other=0).to(tl.int32)
            w = ((byte >> ((k % 2) * 4)[None, :]) & 15) - 8
            scale = tl.load(S + n[:, None] * (KK // GROUP) + (k // GROUP)[None, :],
                            mask=n[:, None] < NN, other=0.0)
            w = w.to(tl.float16) * scale
        else:
            w = tl.load(W + n[:, None] * KK + k[None, :], mask=n[:, None] < NN, other=0.0)
        acc += tl.dot(x, tl.trans(w))
    tl.store(Y + m[:, None] * NN + n[None, :], acc.to(tl.float16),
             mask=(m[:, None] < M) & (n[None, :] < NN))


@triton.jit
def matmul_w4_halves(X, W, S, Y, M, KK, NN, BM: tl.constexpr, BN: tl.constexpr):
    # Byte j of a group of 128 weights holds weight j (low) and j + 64 (high).
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    j = tl.arange(0, 64)
    acc = tl.zeros((BM, BN), tl.float32)
    for g in range(0, KK // 128):
        at = X + m[:, None] * KK + g * 128 + j[None, :]
        x_low = tl.load(at, mask=m[:, None] < M, other=0.0)
        x_high = tl.load(at + 64, mask=m[:, None] < M, other=0.0)
        byte = tl.load(W + n[:, None] * (KK // 2) + g * 64 + j[None, :],
                       mask=n[:, None] < NN, other=0).to(tl.int16)
        low = ((byte & 15) - 8).to(tl.float16)
        high = ((byte >> 4) - 8).to(tl.float16)
        part = tl.dot(x_low, tl.trans(low)) + tl.dot(x_high, tl.trans(high))
        # One scale per output and group: apply it before adding to the total.
        scale = tl.load(S + n * (KK // 128) + g, mask=n < NN, other=0.0)
        acc += part * scale[None, :]
    tl.store(Y + m[:, None] * NN + n[None, :], acc.to(tl.float16),
             mask=(m[:, None] < M) & (n[None, :] < NN))


@triton.jit
def fused_epilogue(X, B, R, Y, n, BLOCK: tl.constexpr):
    # y = gelu(x + b) * 0.5 + r, in one pass over the data
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = i < n
    x = tl.load(X + i, mask=inside) + tl.load(B + i, mask=inside)
    t = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    gelu = x / (1 + tl.exp(-2 * t))
    tl.store(Y + i, gelu * 0.5 + tl.load(R + i, mask=inside), mask=inside)


def forward(q, k, v, causal=True, BR=64, BC=64, warps=4):
    H, N, D = q.shape
    o, lse = torch.empty_like(q), torch.empty(H, N, device=q.device)
    attn_forward[(triton.cdiv(N, BR), H)](q, k, v, o, lse, N, 1 / math.sqrt(D),
                                          causal=causal, D=D, BR=BR, BC=BC, num_warps=warps)
    return o, lse


def backward(q, k, v, o, lse, g, causal=True, BR=64, BC=64, ordered=False):
    H, N, D = q.shape
    dq = torch.zeros(H, N, D, device=q.device)
    dk, dv = torch.empty_like(dq), torch.empty_like(dq)
    attn_backward[(triton.cdiv(N, BC), H)](q, k, v, o, lse, g, dq, dk, dv, N,
                                           1 / math.sqrt(D), causal=causal, D=D, BR=BR, BC=BC,
                                           num_stages=1)
    if ordered:
        attn_dq_ordered[(triton.cdiv(N, BR), H)](q, k, v, o, lse, g, dq, N, 1 / math.sqrt(D),
                                                 causal=causal, D=D, BR=BR, BC=BC,
                                           num_stages=1)
    return dq, dk, dv


def decode(q, k, v, pieces, BC=64, warps=4):
    H, N, D = k.shape
    part = torch.empty(H, pieces, D + 2, device=q.device)
    o = torch.empty_like(q)
    per = triton.cdiv(triton.cdiv(N, pieces), BC) * BC
    decode_part[(pieces, H)](q, k, v, part, N, per, 1 / math.sqrt(D), D=D, BC=BC, num_warps=warps)
    decode_merge[(H,)](part, o, pieces, D=D, P=triton.next_power_of_2(max(pieces, 2)))
    return o
