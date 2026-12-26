"""Measurements of Chapter 39. Usage: python measure_ch39.py [part ...]
Parts: check attn tiles decode w4 fuse adam bits. Every time is the median of 15
repetitions on the device clock, with smallest and largest value."""
import json, math, sys
import torch
import torch.nn.functional as F
from kernels39 import *
from kernels39 import fused_epilogue, matmul_w4, matmul_w4_halves

dev = "cuda"
torch.manual_seed(39)


def timed(f, reps=15, inner=1):
    for _ in range(3):
        f()
    times = []
    for _ in range(reps):
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(inner):
            f()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) / inner)
    t = sorted(times)
    return [round(t[len(t) // 2], 4), round(t[0], 4), round(t[-1], 4)]


def show(*x):
    print(json.dumps(x), flush=True)


def plain(q, k, v, causal_mask=None):
    s = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    if causal_mask is not None:
        s = s.masked_fill(causal_mask, -float("inf"))
    return s.softmax(-1) @ v


def tensors(*shape, n=3):
    return [torch.randn(*shape, device=dev, dtype=torch.float16) for _ in range(n)]


def attn():
    from torch.nn.attention import SDPBackend, sdpa_kernel
    for N in (128, 256, 512, 1024, 2048, 4096, 8192):
        q, k, v = tensors(8, N, 64)
        inner = max(1, 4096 // N)
        show("attn", N, "plain", timed(lambda: plain(q, k, v), inner=inner))
        up = torch.ones(N, N, device=dev, dtype=torch.bool).triu(1)
        show("attn", N, "plain causal", timed(lambda: plain(q, k, v, up), inner=inner))
        del up
        for causal in (False, True):
            c = " causal" if causal else ""
            show("attn", N, "triton" + c, timed(lambda: forward(q, k, v, causal), inner=inner))
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                show("attn", N, "library" + c, timed(lambda: F.scaled_dot_product_attention(
                    q[None], k[None], v[None], is_causal=causal), inner=inner))


def tiles():
    for N in (1024, 8192):
        q, k, v = tensors(8, N, 64)
        for BR in (16, 32, 64, 128, 256):
            for BC in (16, 32, 64, 128):
                for warps in (4, 8):
                    try:
                        t = timed(lambda: forward(q, k, v, False, BR, BC, warps), inner=max(1, 4096 // N))
                    except Exception as e:
                        t = str(e)[:90]
                    show("tiles", N, BR, BC, warps, t)


def decoding():
    for H, N in ((8, 32768), (8, 131072), (256, 4096)):
        q = tensors(H, 64, n=1)[0]
        k, v = tensors(H, N, 64, n=2)
        for pieces in (1, 2, 4, 8, 16, 32, 64, 128):
            show("decode", H, N, pieces, timed(lambda: decode(q, k, v, pieces), inner=4))
        show("decode", H, N, "library", timed(lambda: F.scaled_dot_product_attention(
            q[None, :, None], k[None], v[None]), inner=4))


def pack4(w):
    """Symmetric 4-bit weights with one scale per 128 neighbours of a row."""
    n, k = w.shape
    g = w.reshape(n, k // 128, 128)
    s = g.abs().amax(-1, keepdim=True) / 7
    i = (g / s).round().clamp(-7, 7).to(torch.int32) + 8
    i = i.reshape(n, k)
    return (i[:, ::2] | (i[:, 1::2] << 4)).to(torch.uint8), s[..., 0].half(), i - 8


def w4_run(x, w, s, y, four, BM=None, warps=4):
    M, KK, NN = x.shape[0], x.shape[1], y.shape[1]
    BM = BM or (16 if M < 64 else 64)
    matmul_w4[(triton.cdiv(M, BM), triton.cdiv(NN, 64))](
        x, w, s, y, M, KK, NN, four_bit=four, GROUP=128, BM=BM, BN=64, BK=64, num_warps=warps)


def w4_halves(x, w, s, y, warps=4):
    M, KK, NN = x.shape[0], x.shape[1], y.shape[1]
    BM = 16 if M < 64 else 64
    matmul_w4_halves[(triton.cdiv(M, BM), triton.cdiv(NN, 64))](
        x, w, s, y, M, KK, NN, BM=BM, BN=64, num_warps=warps)


def w4():
    NN, KK = 16384, 4096
    w = torch.randn(NN, KK, device=dev) * 0.02
    packed, s, whole = pack4(w)
    back = (whole.reshape(NN, KK // 128, 128) * s[..., None].float()).reshape(NN, KK)
    half = w.half()
    u = (whole + 8).reshape(NN, KK // 128, 2, 64)
    halves = (u[:, :, 0] | (u[:, :, 1] << 4)).to(torch.uint8).reshape(NN, KK // 2)
    del whole, u
    for M in (1, 4, 16, 64, 256, 1024):
        x = tensors(M, KK, n=1)[0]
        y = torch.empty(M, NN, device=dev, dtype=torch.float16)
        w4_run(x, packed, s, y, True)
        want = x.double().cpu() @ back.double().cpu().T
        e4 = ((y.double().cpu() - want).abs().max() / want.abs().max()).item()
        want4 = want
        w4_halves(x, halves, s, y)
        e4h = ((y.double().cpu() - want4).abs().max() / want4.abs().max()).item()
        h = timed(lambda: w4_halves(x, halves, s, y))
        w4_run(x, half, s, y, False)
        want = x.double().cpu() @ half.double().cpu().T
        e16 = ((y.double().cpu() - want).abs().max() / want.abs().max()).item()
        a = timed(lambda: w4_run(x, packed, s, y, True))
        b = timed(lambda: w4_run(x, half, s, y, False))
        c = timed(lambda: x @ half.T)
        show("w4", M, "4 bit", a, "4 bit in halves", h, "fp16", b, "cublas fp16", c, "errors", "%.1e %.1e %.1e" % (e4, e4h, e16))


def fuse():
    def chain(x, b, r):
        return F.gelu(x + b, approximate="tanh") * 0.5 + r
    fast = torch.compile(chain)
    for n in (2 ** 12, 2 ** 16, 2 ** 20, 2 ** 24, 2 ** 26):
        x, b, r = [torch.randn(n, device=dev) for _ in range(3)]
        y = torch.empty_like(x)
        run = lambda: fused_epilogue[(triton.cdiv(n, 1024),)](x, b, r, y, n, BLOCK=1024)
        run()
        want = chain(x.double(), b.double(), r.double())
        e = (y - want).abs().max().item()
        inner = 1 if n > 2 ** 22 else 16
        show("fuse", n, "eager", timed(lambda: chain(x, b, r), inner=inner), "compile",
             timed(lambda: fast(x, b, r), inner=inner), "hand", timed(run, inner=inner), "error", "%.1e" % e)


def adam():
    for count, size in ((1000, 1000), (1000, 100000), (20, 5000000)):
        for kind in ("loop", "foreach", "fused"):
            p = [torch.randn(size, device=dev, requires_grad=True) for _ in range(count)]
            for x in p:
                x.grad = torch.randn_like(x)
            opt = torch.optim.AdamW(p, foreach=kind == "foreach", fused=kind == "fused")
            show("adam", count, size, kind, timed(opt.step))
            del p, opt


def bits():
    q, k, v, g = tensors(8, 2048, 64, n=4)
    o, lse = forward(q, k, v)
    first = backward(q, k, v, o, lse, g)
    same = [0, 0, 0]
    far, order = 0.0, 0
    fixed = backward(q, k, v, o, lse, g, ordered=True)[0]
    for _ in range(100):
        now = backward(q, k, v, o, lse, g)
        for i in range(3):
            same[i] += torch.equal(now[i], first[i])
        far = max(far, ((now[0] - first[0]).norm() / first[0].norm()).item())
        order += torch.equal(backward(q, k, v, o, lse, g, ordered=True)[0], fixed)
    show("bits", "equal dQ dK dV of 100", same, "largest relative difference of dQ", far,
         "ordered dQ equal", order, "ordered against atomic",
         ((fixed - first[0]).norm() / fixed.norm()).item())
    show("bits time", "atomic", timed(lambda: backward(q, k, v, o, lse, g)), "with ordered pass",
         timed(lambda: backward(q, k, v, o, lse, g, ordered=True)), "forward", timed(lambda: forward(q, k, v)))


if __name__ == "__main__":
    show("device", torch.cuda.get_device_name(), torch.__version__, triton.__version__)
    for part in sys.argv[1:] or ["attn", "tiles", "decoding", "w4", "fuse", "adam", "bits"]:
        globals()[part]()
        torch.cuda.empty_cache()
