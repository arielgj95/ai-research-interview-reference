# Long-video understanding with multimodal models: tokens, compression, memory, retrieval and spatial reasoning

Imagine searching an hour of workshop video for the moment a red tool was put away. Most frames are irrelevant. The few useful ones must show which tool was moved, where it ended up, and whether someone took it out again later. A system that compresses the whole recording, a system that retrieves a few clips, and a system that stores a running summary can all answer this question, but each can lose different evidence.

A **visual token** is a vector that represents a patch of an image or a short piece of video. Video quickly creates more of these vectors than a model can afford to process together. We will count the tokens first, then work through ways to select, compress and store the parts a later question may need. The retrieval examples cover MARC and O-MARC for retrieval followed by compression, OmniRetriever for matches across audio, video and text, and MAGIC-Video and Encode-Store-Retrieve for long-running memory. The spatial and temporal examples cover SpatialMem, ST-Think and X-LeBench, with VideoMAP as an example of a hybrid encoder. Dense captioning and editing extend the same ideas to UGC-VideoCaptioner, Memories-S0 and long-form media. Figures attributed to these projects are the authors' reported results.

The design will depend on whether questions arrive live or after recording, how precisely an answer must be located in time, and whether the original recording can be recovered. The worked examples give each of those choices a measurable consequence.

```python
import math
import numpy as np
import torch
import torch.nn.functional as F
torch.set_num_threads(4)
```

## Why long video is hard: the token budget

Consider preprocessing that resizes each frame to 448 by 448 pixels and cuts it into patches 14 pixels on a side. There are $448/14=32$ patches along each axis and $32^2=1{,}024$ positions on the grid. Joining each block of 2 by 2 patches leaves 16 tokens along each axis, or 256 tokens for a frame group. A temporal patch size of two means those 256 tokens describe two consecutive frames. These spatial and temporal steps are based on the Qwen2-VL patch and merger design. [Qwen2-VL, Section 2](https://arxiv.org/abs/2409.12191)

At one sampled frame per second, an hour gives 3,600 frames. Divide by two to get 1,800 groups, then multiply by 256 to get 460,800 visual tokens. The count assumes a complete grid. If one frame is left over, this planner repeats that frame to form a full group. If either spatial dimension fails to align with the patch and merge strides, the caller must explicitly resize, crop or pad before calling the planner. Use the actual number of frames kept by the sampler when it is available. The duration-times-rate estimate in the loop below is for a uniform sample.

During generation, the decoder saves a **key–value cache**, which holds the attention key and value vectors computed for each earlier token. Counting this memory requires the number of key–value heads, even if several query heads share each of those heads. Our illustrative decoder has 28 layers, four key–value heads per layer, 128 numbers per head and two bytes per number. A token needs 14,336 numbers for keys and the same number for values, for $2\cdot28\cdot4\cdot128\cdot2=57{,}344$ bytes. The entire hour needs $460{,}800\cdot57{,}344=26{,}424{,}115{,}200$ bytes, or about 26.4 GB in decimal units. Doubling the sample rate doubles that cache. The encoder, model weights, text tokens and computation still need their own budget.

```python
def video_tokens(frame_count, side=448, patch=14, merge=2, temporal_patch=2):
    if min(frame_count, side, patch, merge, temporal_patch) <= 0:
        raise ValueError("the frame count and strides must be positive")
    spatial_stride = patch * merge
    if side % spatial_stride:
        raise ValueError("resize, crop or pad to match the spatial stride")
    tokens_per_group = (side // spatial_stride) ** 2
    groups = (frame_count + temporal_patch - 1) // temporal_patch
    return groups * tokens_per_group, tokens_per_group

def kv_bytes(tokens, layers=28, kv_heads=4, head_dim=128, bytes_per=2):
    return tokens * 2 * layers * kv_heads * head_dim * bytes_per

assert video_tokens(3600) == (460_800, 256)
assert video_tokens(5) == (768, 256)
assert kv_bytes(768) == 44_040_192
for fps in (0.5, 1, 2):
    n, per_group = video_tokens(int(3600 * fps))
    print("1 h at %.1f fps: %d tokens (%d per frame group), KV cache %.1f GB"
          % (fps, n, per_group, kv_bytes(n) / 1e9))
```

Three consequences shape the field. First, models cannot simply read all of a long video; they sample frames, compress tokens, or retrieve the relevant parts, and each choice can discard the evidence a question needs. Second, the relevant evidence is sparse and its location depends on the question: "what did I put in the drawer on Tuesday?" concerns a few seconds of a week. Third, many questions require relating distant moments (the order of events, how a room changed, what someone said before doing something), which neither independent clip processing nor a short context can answer. The research directions in this chapter are answers to these three problems: compact encoders and token compression for the first, retrieval and memory for the second, and structured memory and reasoning for the third.

### Prefill, decode, and the price of a second question

The memory figure is only one of three costs, and the other two behave differently. Let $P$ be the number of decoder parameters, $n$ the number of tokens in the prompt, $L$ the number of layers, and $h$ query heads of dimension $d_h$. **Prefill**, the forward pass over the prompt, performs one multiply–add per parameter per token in the weight matrices, $2Pn$ floating-point operations (FLOPs), plus attention. Under a causal mask, the products $QK^\top$ and $AV$ each cost about $n^2hd_h/2$ multiply–adds per layer, so attention costs $2Ln^2hd_h$ FLOPs. The ratio of attention to weight FLOPs is therefore

```math
\frac{2Ln^2hd_h}{2Pn}=\frac{Lhd_h}{P}n,
```

which for the 7-billion-parameter configuration above ($L=28$, $hd_h=3{,}584$, $P\approx7.6\times10^9$) equals 1 at $n\approx76{,}000$ tokens, ten minutes of video. Below that length, prefill cost is dominated by the weights and grows linearly; above it, by attention, and grows quadratically. Grouped-query attention reduces the key–value cache (4 key–value heads instead of 28) but not these FLOPs, because every query head still attends over every token. The laboratory evaluates the model: ten minutes cost $1.2\times10^{15}$ FLOPs in the weights and as much again in attention; an hour costs $7.0\times10^{15}$ in the weights and $4.3\times10^{16}$ in attention, 124 seconds of prefill at an assumed sustained 400 TFLOP/s (about 40 percent of the dense BF16 peak of an H100), before the vision encoder has been counted. The encoder is paid once per frame group: a 0.6-billion-parameter vision transformer over 1,024 patches for each of 1,800 two-frame groups adds roughly $2\times0.6\times10^9\times1{,}024\times1{,}800\approx2.2\times10^{15}$ FLOPs.

**Decode**, the generation of each answer token, has the opposite character. Each step multiplies one new token's activations by every weight matrix and attends over the whole cache, so it reads all $2P$ bytes of BF16 weights and all of the sequence's key–value cache while using each two-byte weight for a single multiply–add (two FLOPs). Its arithmetic intensity, about 1 FLOP per byte at batch size 1, is two orders of magnitude below what a modern accelerator can sustain (an H100 delivers about 300 FLOPs per byte of HBM bandwidth), so decode is bound by memory bandwidth $\beta$:

```math
t_\text{token}\ge\frac{2P+M_\text{KV}}{\beta}.
```

For the hour of video, $(15.2+26.4)$ GB at $\beta=3.35$ TB/s gives 12.4 ms per token, most of it spent reading the cache, not the weights. In a batch of $b$ such requests the weights are read once per step but each request's cache is read separately, so the step time is $(2P+bM_\text{KV})/\beta$: the cache, not the model, sets both latency and the batch size a GPU can hold. On an 80 GB device, after the weights, two hour-long videos fit.

Three engineering responses follow from these formulas. **Quantising the cache** shrinks $M_\text{KV}$ and so decode time and memory together: at 8, 4 and 2 bits the hour's cache is 13.2, 6.6 and 3.3 GB and the bound falls to 8.5, 6.5 and 5.5 ms per token. Keys and values must be quantised along different axes. KIVI (Liu et al., ICML 2024) observed that keys have a few *outlier channels* whose magnitudes are consistently large across tokens, while values have no such structure. If keys are grouped per token, each group contains an outlier, whose range sets the step size, and the normal channels collapse onto one or two levels; grouping per channel isolates the outliers in their own groups. Values are combined token by token through the attention weights, so per-token quantisation suits them, and it is also what streaming generation needs, since each new value can be quantised as it arrives; keys are quantised per channel in blocks once a block of tokens has accumulated, with the most recent tokens kept in full precision. The laboratory reproduces the mechanism on synthetic keys with four outlier channels: at 4 bits, per-token key quantisation gives an attention-output error of 0.276 (relative) and moves the attention distribution by a total-variation distance of 0.105, against 0.111 and 0.033 per channel; at 2 bits per-token quantisation destroys the output (error 3.79), while per channel the error is 0.589. The synthetic keys exaggerate the outliers and the laboratory keeps no full-precision window, so it demonstrates the choice of axis, not the absolute quality; KIVI's reported near-lossless 2-bit results are measured on real models.

**Paging the cache** removes fragmentation. A server that reserves contiguous memory for the maximum length of every request wastes the difference between maximum and actual length; with lengths spread between 2,000 and 120,000 tokens, the laboratory wastes 47 percent of the reserved memory, while allocating fixed blocks of 16 tokens on demand, as PagedAttention does (Chapters 39 and 44), wastes 0.011 percent, the partly filled last block of each request.

**Reusing the cache** removes the largest cost of all, re-encoding. A second question about the same video should not repeat 124 seconds of prefill: prefix caching keeps the video's keys and values and appends only the new question. This requires the prompt to place the video before the question; layouts that put the question first, so that the model reads the video "knowing" what to look for, defeat caching, which is a real design trade-off. When the cache does not fit on the GPU it can be moved to host memory or disk and reloaded, as ReKV does for streaming question answering (Di et al., ICLR 2025): copying 26.4 GB over a PCIe 5.0 x16 link, about 64 GB/s in each direction, takes about 0.4 s, two orders of magnitude less than recomputation, and ReKV reloads only the blocks retrieved as relevant to the question.

```python
def serve_costs(n_vis, n_text=200, params=7.6e9, layers=28, heads=28, kv_heads=4, hd=128,
                flops=4e14, hbm=3.35e12, kv_bits=16, w_bytes=2):
    n = n_vis + n_text
    dense = 2 * params * n                               # weight matmuls
    attn = layers * 2 * n * n * heads * hd               # causal QK^T and AV, 2 FLOPs per multiply-add
    kv = n * 2 * layers * kv_heads * hd * kv_bits / 8
    t_prefill = (dense + attn) / flops
    t_token = (params * w_bytes + kv) / hbm               # decode is bandwidth bound at batch 1
    return dense, attn, kv, t_prefill, t_token
for label, n_vis in (("10 min", 76_800), ("1 h", 460_800)):
    d_, a_, kv_, tp, tt = serve_costs(n_vis)
    print("%-6s prefill %.1e (weights) + %.1e (attention) FLOPs = %.0f s; KV %.1f GB; decode %.1f ms/token"
          % (label, d_, a_, tp, kv_ / 1e9, tt * 1e3))
for bits in (16, 8, 4, 2):
    _, _, kv_, _, tt = serve_costs(460_800, kv_bits=bits)
    print("  1 h with %2d-bit KV: %.1f GB, %.1f ms/token" % (bits, kv_ / 1e9, tt * 1e3))
block = 16; rngp = np.random.default_rng(1531)
lens = rngp.integers(2_000, 120_000, 64)
waste_contig = (120_000 - lens).sum() / (120_000 * 64)
waste_paged = ((-lens) % block).sum() / (np.ceil(lens / block) * block).sum()
print("KV memory wasted: contiguous max-length reservation %.2f, paged blocks of 16 %.5f" % (waste_contig, waste_paged))

def quantise(x, bits, axis, group=32):
    # asymmetric min-max quantisation in groups of `group` elements along `axis`
    x = np.moveaxis(x, axis, -1); sh = x.shape
    g = x.reshape(-1, group); lo, hi = g.min(1, keepdims=True), g.max(1, keepdims=True)
    scale = (hi - lo) / (2 ** bits - 1) + 1e-12
    q = np.round((g - lo) / scale) * scale + lo
    return np.moveaxis(q.reshape(sh), -1, axis)
rq = np.random.default_rng(1532)
n_tok, dh = 1024, 128
K = rq.normal(size=(n_tok, dh))
outl = [5, 40, 77, 101]; K[:, outl] = 12 * np.sign(rq.normal(size=4)) + 2 * rq.normal(size=(n_tok, 4))  # consistently large channels
V = rq.normal(size=(n_tok, dh))
Qs = rq.normal(size=(64, dh)) + 0.05 * K.mean(0)
def attn_out(Kx, Vx):
    s = Qs @ Kx.T / math.sqrt(dh); s -= s.max(1, keepdims=True); p = np.exp(s); p /= p.sum(1, keepdims=True)
    return p @ Vx, p
ref, pref = attn_out(K, V)
for bits in (4, 2):
    for kname, kax in (("per-token", 1), ("per-channel", 0)):
        Kq = quantise(K, bits, kax); Vq = quantise(V, bits, 1)
        out, p = attn_out(Kq, Vq)
        err = np.linalg.norm(out - ref) / np.linalg.norm(ref)
        tv = 0.5 * np.abs(p - pref).sum(1).mean()
        print("%d-bit, keys %-11s (values per-token): output rel. error %.3f, attention TV distance %.3f" % (bits, kname, err, tv))
```

## Video representations and encoders

### Tokenising video

Image encoders (vision transformers, Chapter 50) can be applied frame by frame, which preserves image pretraining but ignores motion between frames. Video transformers instead embed **tubelets**, spatiotemporal patches spanning a few frames, so each token summarises local motion, and attend across space and time either jointly (quadratic in the number of tokens) or in factorised form (spatial attention within a frame, then temporal attention across frames at each location). Positional information must encode time as well as image position; multimodal rotary embeddings (M-RoPE, introduced with Qwen2-VL) split the rotary dimensions into temporal, height and width components, and later variants align the temporal component with absolute time so that the model can relate tokens to timestamps rather than frame indices, which matters when frames are sampled at variable rates.

The cost difference between joint and factorised attention follows from counting pairs. With $N_s$ tokens per frame and $T$ frames, joint attention compares every token with every other, $(TN_s)^2$ pairs per layer; factorised attention compares tokens within a frame, $TN_s^2$ pairs, and then the $T$ tokens at each spatial location, $N_sT^2$ pairs, a total of $TN_s(N_s+T)$. The ratio is $TN_s/(N_s+T)$, about 51 for $N_s=256$ and $T=64$. The saving has a price: in one factorised layer, a token at location $x_1$ in frame $t_1$ cannot attend to a token at a different location $x_2$ in frame $t_2$, so a moving object is related to its past position only through two layers, through intermediate tokens. Video language models mostly avoid the question by encoding frames (or two-frame groups) independently and letting the language model's full attention relate them, which moves the quadratic cost into the language model, as computed above.

### Positions in time: multimodal rotary embeddings, derived

Rotary position embedding (RoPE, Chapter 17) rotates the $i$-th pair of query and key coordinates by the angle $m\theta_i$ at position $m$, with $\theta_i=b^{-2i/d}$ for $i=0,\dots,d/2-1$ and base $b$. Writing $R(m)$ for the block-diagonal rotation, the score between a query at $m$ and a key at $n$ is $(R(m)q)^\top R(n)k=q^\top R(n-m)k$, because rotations compose and $R(m)^\top=R(-m)$: the score depends on positions only through their difference. **Multimodal RoPE** (M-RoPE, Qwen2-VL) gives every token a triple of positions $(t,h,w)$ and partitions the $d/2$ frequency slots into three contiguous sections, each rotated by one coordinate. The score then depends on the three differences $(\Delta t,\Delta h,\Delta w)$, so attention can be translation-invariant in time and in the image plane at once. In the released Qwen2-VL and Qwen2.5-VL configurations, with $d=128$, the split is `mrope_section = [16, 24, 24]`: the first 16 slots, which have the highest frequencies, follow time, the next 24 follow height and the last 24 follow width (checked in the Hugging Face `transformers` implementation, which builds the rotary angles by taking slot section $j$ from coordinate $j$).

The index rules are what make the scheme compatible with a text model. A text token at sequence position $m$ receives $t=h=w=m$, so for pure text every section rotates by the same position and M-RoPE reduces exactly to the one-dimensional RoPE the language model was pretrained with. A visual block starting after position $s$ receives $t=s+\tau$, $h=s+i$, $w=s+j$ for temporal index $\tau$ and grid cell $(i,j)$, and the next segment starts at one more than the largest index used so far. The laboratory prints the indices for four text tokens, a video of three frame groups with a 2 by 2 token grid, and two more text tokens: the video occupies indices 4 to 8 rather than 12 consecutive positions, and the trailing text resumes at 9. Because images consume position range only up to the larger of their grid's height and width, a 32 by 32 grid of tokens advances the text position by 32, not by 1,024, which slows the growth of positions and helps long inputs stay within the range seen in training. The laboratory also checks the relative property numerically: shifting all three coordinates of a query and a key by arbitrary offsets leaves their score unchanged to six decimal places.

**Absolute time.** If $\tau$ counts frame groups, its meaning depends on the sampling rate: a model trained at two frames per second and run at half a frame per second sees four times as much elapsed time per temporal step, and its sense of durations, speeds and "how long ago" is wrong. Qwen2.5-VL ties the temporal index to seconds: the implementation sets $\tau_k=\lfloor k\cdot r\cdot s_g\rfloor$ for the $k$-th frame group, where $s_g$ is the number of seconds each group spans and $r$ is a configured number of temporal positions per second (`tokens_per_second = 2` in the released models), so one temporal step always means half a second. The laboratory computes the temporal difference for a two-second gap: by group index it is 1, 2 or 4 steps at 1, 2 or 4 frames per second, with absolute-time indices it is 4 steps at every rate. Absolute indices move the generalisation problem rather than removing it: sparse sampling of a long video produces temporal gaps, and total temporal ranges, larger than those seen in training, a form of the length extrapolation discussed in Chapter 17.

**Textual timestamps** are the alternative: insert the time as text before each frame ("<12.5 seconds>") and let positions advance as for any other tokens. They cost a few tokens per frame, but they make time readable and writable in the same vocabulary as answers, which suits temporal grounding (the model can copy or compute a timestamp), and they are independent of how positions extrapolate. Their weakness is that numbers are tokenised as strings, so comparing or subtracting times is a learned skill. The Qwen3-VL technical report (November 2025) describes moving from time-aligned M-RoPE to textual timestamp alignment together with an *interleaved* M-RoPE; the description here of the report comes from its abstract and secondary summaries, but the published implementation agrees with it: it splits each video into single-frame grids separated by timestamps and assigns the time, height and width coordinates to interleaved frequency slots rather than contiguous blocks.

**Frequency allocation.** Which frequencies follow time matters. With base $b=10^6$ and $d=128$, the contiguous layout gives time the frequencies from 1 down to $10^{-6\cdot30/128}\approx0.039$ radians per step, wavelengths of about 6 to 160 steps. A positional term made only of those frequencies, $s(\Delta)=\frac{1}{16}\sum_i\cos(\theta_i\Delta)$ (the score between identical unit-norm content in that band, as a function of the temporal gap), is periodic in effect: the laboratory finds $s=0.92$ at a gap of 1 and 0.11 at a gap of 10, but a maximum of 0.62 at some gap between 100 and 20,000 steps, so a frame far away can look positionally closer than one 10 steps away. This is **temporal aliasing**, and it makes models vulnerable to periodic distractors. Giving time the lowest 16 frequencies removes it, since $s$ stays above 0.96 out to 20,000 steps, but then time is barely encoded at short range ($s=1.0000$ at a gap of 10), and short-range order must come from content. VideoRoPE (Wei et al., ICML 2025) argues for low-frequency temporal allocation together with a diagonal layout of the spatial indices and adjustable temporal spacing, introduces a needle-in-a-haystack test with periodic distractors (V-NIAH-D), and reports gains over M-RoPE on it and on long-video benchmarks; interleaving the three coordinates across all frequencies, as Qwen3-VL does, is another way of giving each axis both high and low frequencies.

```python
def mrope_ids(segments, tokens_per_second=2.0):
    """segments: ('text', n) or ('video', grid_t, grid_h, grid_w, seconds_per_grid)."""
    ids, start = [], 0
    for seg in segments:
        if seg[0] == 'text':
            p = np.arange(seg[1]) + start; ids.append(np.stack([p, p, p]))
        else:
            _, gt, gh, gw, spg = seg
            t = np.floor(np.arange(gt) * spg * tokens_per_second).astype(int)
            tt, hh, ww = np.meshgrid(t, np.arange(gh), np.arange(gw), indexing='ij')
            ids.append(np.stack([tt.ravel(), hh.ravel(), ww.ravel()]) + start)
        start = ids[-1].max() + 1
    return np.concatenate(ids, 1)
ids = mrope_ids([('text', 4), ('video', 3, 2, 2, 1.0), ('text', 2)])
print("M-RoPE (t,h,w) ids:\n", ids)
theta = 1e6; hd = 128; inv = theta ** (-np.arange(0, hd, 2) / hd)    # 64 frequencies, high to low
sec = [16, 24, 24]
def rope_score(q, k, pq, pk, sections=sec):
    # q,k: (64,2) pairs; pq,pk: (3,) positions; the first 16 frequencies take t, the next 24 h, the last 24 w
    axis = np.repeat([0, 1, 2], sections)
    ang = inv * (pq[axis] - pk[axis])
    c, s = np.cos(ang), np.sin(ang)
    return float(np.sum(q[:, 0] * (c * k[:, 0] - s * k[:, 1]) + q[:, 1] * (s * k[:, 0] + c * k[:, 1])))
rr = np.random.default_rng(1533)
q, k = rr.normal(size=(64, 2)), rr.normal(size=(64, 2))
a = rope_score(q, k, np.array([10, 3, 4]), np.array([2, 1, 1]))
b = rope_score(q, k, np.array([510, 103, 204]), np.array([502, 101, 201]))
print("relative property: score %.6f vs shifted %.6f" % (a, b))
for fps in (1, 2, 4):
    frames_per_group = 2; spg = frames_per_group / fps; groups_2s = int(2 * fps / frames_per_group)
    t_frame = groups_2s                                    # frame-group index difference for a 2 s gap
    t_abs = int(np.floor(groups_2s * spg * 2.0))
    print("fps %d: a 2 s gap is %d temporal steps by group index, %d with absolute-time ids" % (fps, t_frame, t_abs))
def temporal_similarity(freqs, gaps):
    return np.array([np.mean(np.cos(freqs * g)) for g in gaps])
gaps = np.arange(1, 20001)
hi, lo = inv[:16], inv[-16:]
s_hi, s_lo = temporal_similarity(hi, gaps), temporal_similarity(lo, gaps)
print("temporal self-similarity (1 = indistinguishable): high-freq band: gap 1 %.2f, gap 10 %.2f, max over gaps 100-20000 %.2f"
      % (s_hi[0], s_hi[9], s_hi[99:].max()))
print("                                                low-freq band:  gap 10 %.4f, gap 1000 %.3f, gap 20000 %.3f"
      % (s_lo[9], s_lo[999], s_lo[-1]))
```

### Self-supervised video pretraining

Labelled video is scarce, so encoders are pretrained without labels. **Masked video modelling** (VideoMAE; Tong et al., 2022) masks a very high fraction of tubelets (around 90 percent, higher than for images because video is temporally redundant: a masked patch can often be copied from the neighbouring frame) and reconstructs their pixels; the high ratio both forces semantic learning and makes pretraining cheap because the encoder processes only visible tokens. **Joint-embedding predictive** approaches (V-JEPA; Bardes et al., 2024) predict the representations of masked regions rather than their pixels, which avoids spending capacity on unpredictable detail. **Autoregressive** pretraining predicts the next frame's representation or pixels from previous frames, which matches causal use (streaming) and the training objective of the language models the encoder will feed. **Contrastive video–text** pretraining aligns clips with captions or speech transcripts, giving zero-shot retrieval and classification.

**Why the mask's shape matters as much as its ratio.** A reconstruction objective is useful only if it cannot be solved by a shortcut. In video, the shortcut is copying: when a patch is masked but the same location is visible in a nearby frame, the network can predict the masked pixels by copying them, which needs no understanding of the scene. Under *random* masking with ratio $\rho$ over $T'$ temporal slots, a masked location is visible in at least one other slot with probability $1-\rho^{T'-1}$: with $T'=8$ (16 frames in two-frame tubelets) this is 0.87 at $\rho=0.75$, 0.52 at $\rho=0.9$ and still 0.30 at $\rho=0.95$. *Tube* masking, which masks the same spatial locations in every frame (VideoMAE), makes it zero. The laboratory builds a slowly drifting texture, masks 90 percent of patches, and fills each masked patch by copying the same location from the nearest frame where it is visible, falling back to the frame's mean otherwise: the normalised error of this predictor, which uses no knowledge of the scene, is 0.63 under random masking and 1.06 under tube masking, no better than predicting the mean. Under random masking the objective could therefore be largely met by copying; under tube masking the network must infer masked content from spatial context and from what it has learned about scenes. The high ratio also sets the cost: the encoder processes only the visible tenth of the tokens, which cuts its weight FLOPs tenfold and its attention FLOPs a hundredfold.

**Feature prediction.** V-JEPA trains a context encoder $E_\theta$ on the visible tokens and a predictor $P_\phi$ that, given the encoder's output and learnable mask tokens at the masked positions, predicts the features that a *target encoder* $\bar E$ produces for the masked regions when it sees the whole video:

```math
\min_{\theta,\phi}\left\lVert P_\phi\left(E_\theta(x_\text{vis}),m\right)-\mathrm{sg}\left(\bar E(x)\right)_m\right\rVert_1,\qquad \bar E\leftarrow\tau\bar E+(1-\tau)E_\theta,
```

where $\mathrm{sg}$ stops gradients and the target's weights are an exponential moving average of the context encoder's. A constant representation would make the loss zero, so something must prevent this collapse; here it is the asymmetry of the predictor, the stop-gradient and the slowly moving target, the mechanism of BYOL and the JEPA family discussed in Chapter 25, whose theory explains why it works only in simplified settings. Predicting features rather than pixels lets the model ignore unpredictable detail (the exact texture of leaves), which a pixel loss must spend capacity on. V-JEPA 2 (Assran et al., 2025) scaled this to more than a million hours of video and images and post-trained an action-conditioned predictor on under 62 hours of robot video from the DROID dataset, which its authors used for planning by model-predictive control; these figures are the authors' and come from the paper's abstract.

**What each objective learns.** The evidence from the original papers, which compare objectives at matched settings, supports a qualitative summary rather than a ranking. Pixel reconstruction (VideoMAE) learns features that are strong after fine-tuning but weaker when frozen, because the pixel target emphasises low-level detail. Feature prediction (V-JEPA) gives stronger frozen features, particularly on motion-centred tasks such as Something-Something, according to its authors' comparisons. Contrastive video–text training gives zero-shot alignment with language but learns only what captions describe, and captions describe objects far more than motion. Autoregressive prediction matches causal, streaming use. A frozen-evaluation protocol (attentive probe on frozen features) and a fine-tuning protocol often rank objectives differently, so a claim that one objective is better must say which protocol it used.

```python
def smooth_texture(rm, size, passes=6):
    x = rm.normal(size=(size, size))
    for _ in range(passes): x = (x + np.roll(x, 1, 0) + np.roll(x, -1, 0) + np.roll(x, 1, 1) + np.roll(x, -1, 1)) / 5
    return x / x.std()
def masking_lab(ratio=0.9, Tn=8, G=14, trials=40):
    rm = np.random.default_rng(1534); res = {}
    for kind in ("random", "tube"):
        errs = []
        for _ in range(trials):
            base = smooth_texture(rm, G + Tn)
            vid = np.stack([base[t // 4: t // 4 + G, t // 4: t // 4 + G] for t in range(Tn)])  # one-pixel drift per 4 slots
            vid = vid + 0.05 * rm.normal(size=vid.shape)
            if kind == "random": m = rm.random((Tn, G, G)) < ratio
            else: m = np.broadcast_to(rm.random((1, G, G)) < ratio, (Tn, G, G)).copy()
            dist = np.abs(np.arange(Tn)[:, None] - np.arange(Tn)[None])[:, :, None, None] + 99 * m[None]
            u = dist.argmin(1); has = dist.min(1) < 99                         # nearest slot where the location is visible
            copy = np.take_along_axis(vid, u, 0)
            frame_mean = np.array([vid[t][~m[t]].mean() if (~m[t]).any() else 0.0 for t in range(Tn)])
            pred = np.where(has, copy, frame_mean[:, None, None])
            errs.append(((pred - vid)[m] ** 2).mean() / vid[m].var())
        res[kind] = np.mean(errs)
    return res
mres = masking_lab()
print("copy-from-nearest-visible-frame predictor at 90%% masking: normalised MSE random %.2f, tube %.2f"
      % (mres["random"], mres["tube"]))
for rho in (0.75, 0.9, 0.95):
    print("  P(location visible in at least one of 7 other temporal slots) at ratio %.2f: random %.2f, tube 0"
          % (rho, 1 - rho ** 7))
```

### State-space and hybrid encoders

Attention's cost grows quadratically with the number of tokens, which is acute for video. **State-space models** such as Mamba (Gu and Dao, 2023; Chapter 19) mix information along a sequence with a recurrence whose state has fixed size, $h_t=\bar A_th_{t-1}+\bar B_tx_t$, with input-dependent ("selective") parameters, at a cost linear in the sequence length. Because the recurrence is linear in $h$, it can be computed as an associative scan in parallel on accelerators: for a scalar channel, $h_t=\sum_{s\le t}\left(\prod_{r=s+1}^{t}a_r\right)u_s$, which the laboratory verifies against the sequential loop. For one layer of width 1,024 and a state of 16 per channel, the sequence-mixing work of attention exceeds that of the scan by a factor of about $L/4$, so the gap grows from about a thousand at 4,096 tokens to about a quarter of a million at a million tokens (counting multiply–adds of the mixing step only; the linear projections, which both architectures share, are not included).

```python
rng7 = np.random.default_rng(7)
a = rng7.uniform(0.8, 1.0, 1000); u = rng7.normal(size=1000)
h, seq = 0.0, []
for t in range(1000): h = a[t] * h + u[t]; seq.append(h)
logA = np.cumsum(np.log(a))
closed = np.exp(logA) * np.cumsum(u * np.exp(-logA))
assert np.allclose(seq, closed, rtol=1e-6, atol=1e-6)
d_model, d_state = 1024, 16
for L in (4_096, 65_536, 1_048_576):
    attn = 4 * L * L * d_model                   # QK^T and AV multiply-adds, one layer, sequence mixing only
    scan = L * d_model * d_state                 # one state update per token, channel and state element
    print("L=%8d: attention mixing %.1e FLOPs, scan %.1e state updates, ratio %.0f" % (L, attn, scan, attn / scan))
```

The weakness of pure state-space models is that a fixed-size state must compress everything seen so far, which limits precise recall of earlier content (retrieving an exact token from far back, for example), and that images and video have no natural single scan order: a raster scan puts vertically adjacent patches far apart, so video variants scan in several directions. **Hybrid** encoders interleave state-space blocks with occasional attention blocks, keeping most of the linear cost while restoring global recall. VideoMAP (Liu et al., 2025) uses such a hybrid with four Mamba blocks per Transformer block and pretrains it by frame-wise autoregressive prediction; its authors report that, unlike masked pretraining, the masking ratio mattered little and frame-wise autoregressive decoding mattered most, and they use the encoder in a video language model to reduce memory. The broader lesson for interviews is to compare architectures at equal pretraining compute and data, and to report the long-sequence regime where the asymptotic advantage applies, since at short lengths the linear projections dominate and the advantage of linear mixing is small.

## The video language model and where its tokens go

A video language model has an encoder (image or video), a connector that maps visual features into the language model's embedding space (a multilayer perceptron, a resampler with learned queries, or cross-attention; Chapter 158), and a decoder-only language model. Training proceeds in stages: aligning the connector on captioned data with the encoder and language model frozen, instruction tuning on video question answering and dialogue, and increasingly reinforcement learning with verifiable rewards (multiple-choice answers, timestamps, counts). **Omni** models add audio through a speech or audio encoder whose tokens are interleaved with video tokens in time, so that the model can relate what is said to what is seen; aligning the two streams' positions in time is part of the design.

Every component of the token budget is a lever. **Frame sampling**: uniform sampling at a fixed rate is simple and unbiased but misses short events; adaptive sampling uses shot boundaries or motion to sample more where the video changes. **Resolution**: fewer pixels per frame reduces tokens quadratically at the cost of small details (text on screens, small objects). **Spatial pooling** of tokens within each frame, or pooling across time where nothing moves. **Token merging and pruning**, discussed next. **Retrieval**, which shows the model only the parts of the video relevant to the question.

## Choosing frames: relevance, diversity and coverage

Frame selection is a budgeted subset-selection problem: from $T$ candidate frames, choose $k$ to give the model. **Uniform sampling** sees an event of duration $\delta$ in a video of length $T$ with probability $\min(1,k\delta/T)$ (Exercise 153.3), and a question that needs two independent events sees both with probability about $(k\delta/T)^2$, which is tiny at practical budgets. **Query-aware selection** scores each frame by its relevance $r_i$ to the question, typically the cosine similarity between a frame embedding and a text embedding from a contrastive encoder, and keeps the top $k$. Its characteristic failure is redundancy: the frames most similar to the query are usually consecutive frames of the single best-matching moment, so the budget is spent on near-duplicates while a second piece of evidence that matches the query less strongly is never selected.

Three standard objectives trade relevance against redundancy. **Maximal marginal relevance** (Carbonell and Goldstein, 1998) builds the set greedily, adding at each step

```math
i^\ast=\arg\max_{i\notin S}\left[\lambda r_i-(1-\lambda)\max_{j\in S}\mathrm{sim}(i,j)\right],
```

so a frame is penalised by its similarity to the most similar frame already chosen. A **determinantal point process** scores a set by $\det(L_S)$ with kernel $L_{ij}=q_iS_{ij}q_j$, quality $q_i$ and similarity $S_{ij}$; the determinant is the squared volume spanned by the chosen frames' feature vectors scaled by their qualities, so it is large for relevant, mutually dissimilar frames and zero for duplicates, and its maximum is approximated greedily. **Coverage** objectives ask that every relevant frame be well represented by some chosen frame; the facility-location function

```math
f(S)=\sum_{i}w_i\max_{j\in S}\mathrm{sim}(i,j),
```

with relevance weights $w_i$ and non-negative similarities, is monotone and **submodular**: adding a frame to a smaller set increases $f$ at least as much as adding it to a larger one, because the frames it would newly cover are less likely to be covered already. For monotone submodular $f$, the greedy algorithm that adds the frame with the largest marginal gain achieves at least $(1-1/e)\approx0.632$ of the optimum (Nemhauser, Wolsey and Fisher, 1978). The proof is short. Let $S_t$ be the greedy set after $t$ steps and $O$ an optimal set of size $k$. By monotonicity and submodularity, $f(O)\le f(S_t\cup O)\le f(S_t)+\sum_{o\in O}[f(S_t\cup\lbrace o\rbrace)-f(S_t)]\le f(S_t)+k\thinspace g_{t+1}$, where $g_{t+1}$ is the largest marginal gain, which greedy takes. Hence $f(O)-f(S_{t+1})\le(1-1/k)(f(O)-f(S_t))$, and after $k$ steps $f(O)-f(S_k)\le(1-1/k)^kf(O)\le f(O)/e$.

The laboratory tests both the guarantee and the selectors. On 200 small random instances, greedy facility location reaches at worst 0.938 of the exhaustive optimum: the bound is a worst case, and typical instances are far better. It then simulates a 30-minute video with two evidence events, one matching the query strongly and one weakly, and counts how often a selector sees both. With 8 frames, uniform sampling never does, top-$`k`$ relevance does 0.19 of the time, MMR 0.40 and relevance-weighted coverage 0.20; with 32 frames the figures are 0.02, 0.46, 0.87 and 0.84. Diversity is what matters for multi-evidence questions. Relevance-weighted coverage behaves like top-$`k`$ at small budgets because the heavily weighted frames of the strong event dominate its gains, which shows that the weights, not only the objective, determine behaviour.

These selectors inherit the weaknesses of their relevance scores. A contrastive encoder matches a question's nouns, not its logic: "what happened *before* the alarm", "how many times", or "which item was *not* used" are poorly served by similarity to the question text, and need the question to be parsed into a retrieval plan (find the alarm, then take the window before it). Selection should therefore be evaluated on its own, by its recall of annotated evidence intervals at each budget, separately from the answer accuracy of the model that reads the frames.

```python
def selection_lab(budget, trials=300):
    rs = np.random.default_rng(1535); hits = {m: 0 for m in ("uniform", "top-k", "MMR", "coverage")}
    Tn, d = 1800, 32
    for _ in range(trials):
        topics = rs.normal(size=(30, d)); seg = np.repeat(np.arange(30), Tn // 30)
        fr = topics[seg] + 0.7 * rs.normal(size=(Tn, d))
        sA, sB = rs.integers(0, Tn - 10, 2)
        ea, eb = np.arange(sA, sA + 10), np.arange(sB, sB + 10)
        ua, ub = rs.normal(size=d), rs.normal(size=d)
        fr[ea] += 0.9 * ua; fr[eb] += 0.6 * ub                      # event B matches the query less well
        qv = ua + ub + 1.0 * rs.normal(size=d)
        frn = fr / np.linalg.norm(fr, axis=1, keepdims=True); rel = frn @ (qv / np.linalg.norm(qv))
        sel = {"uniform": np.linspace(0, Tn - 1, budget).astype(int), "top-k": np.argsort(-rel)[:budget]}
        cand = np.argsort(-rel)[:300]; maxsim = np.zeros(300); S = []
        for _ in range(budget):                                      # MMR, lambda 0.5
            score = 0.5 * rel[cand] - 0.5 * maxsim; score[S] = -np.inf
            j = int(np.argmax(score)); S.append(j); maxsim = np.maximum(maxsim, frn[cand] @ frn[cand[j]])
        sel["MMR"] = cand[S]
        # coverage: relevance-weighted facility location over the 300 most relevant frames
        w = np.maximum(rel[cand], 0); sim = np.maximum(frn[cand] @ frn[cand].T, 0); cov = np.zeros(len(cand)); S = []
        for _ in range(budget):
            gain = (w[:, None] * np.maximum(sim - cov[:, None], 0)).sum(0); gain[S] = -1
            j = int(np.argmax(gain)); S.append(j); cov = np.maximum(cov, sim[:, j])
        sel["coverage"] = cand[S]
        for mname, s in sel.items(): hits[mname] += np.isin(ea, s).any() and np.isin(eb, s).any()
    return {m: h / trials for m, h in hits.items()}
for budget in (8, 32):
    print("budget %2d, both evidence events seen:" % budget, {k_: round(v, 2) for k_, v in selection_lab(budget).items()})
from itertools import combinations
rg = np.random.default_rng(1536); worst_ratio = 1.0
for _ in range(200):
    simm = np.maximum(rg.normal(size=(12, 5)) @ rg.normal(size=(5, 12)), 0); wv = rg.random(12)
    f = lambda S: (wv * simm[:, list(S)].max(1)).sum() if S else 0.0
    S = []
    for _ in range(4): S.append(max((j for j in range(12) if j not in S), key=lambda j: f(S + [j])))
    opt = max(f(list(c)) for c in combinations(range(12), 4))
    worst_ratio = min(worst_ratio, f(S) / opt)
print("greedy facility location vs exhaustive optimum, 200 instances: worst ratio %.3f (bound 1-1/e = %.3f)" % (worst_ratio, 1 - 1 / math.e))
```

### Practice with an event that lasts less than a sampling interval

A video contains a half-second action that answers the question. A uniform sampler keeps one frame every two seconds. If the start phase of the action is uniform within each sampling interval, the chance that the sample overlaps the action is one fourth. That is an observation probability, before any encoder or answer error. A relevance-based sampler might raise the hit rate for visible actions and still miss an unfamiliar but important action. Label the supporting intervals in an evaluation set, and measure sampler coverage and answering accuracy given coverage. With the same frame and token budget, compare uniform coverage, query-based selection and a mixture of both.

### Check an odd frame count and two pieces of evidence

An archive samples a workshop video at times 0, 2, 4, 6 and 8 seconds. A tool enters a drawer from 2.8 to 3.2 seconds. The drawer closes at 4 seconds, a later shot at 6 seconds repeats the closed drawer, and a different red tool appears at 8 seconds. The question asks what was put in the drawer and whether the drawer then closed. Suppose the evidence annotation requires one direct view of the tool going in and one later view of the drawer. How long is the token sequence, and how should you score the result?

**Worked answer.** Five frames give two full pairs and one pair completed with a copy of the last frame. That is three groups at 256 tokens each, or 768 tokens. The decoder cache for those visual tokens takes $768\cdot57{,}344=44{,}040{,}192$ bytes. The duplicated frame costs capacity and contributes no new evidence. If the deployment drops that frame instead, it uses 512 tokens and loses the chance to see anything appearing only in the last frame.

No uniform sample falls between 2.8 and 3.2 seconds. The later drawer views give one of the two evidence requirements, even if both are retrieved, so the complete-evidence indicator is zero. The late red tool is a distractor. Query-time access to the original recording could request a frame at 3.0 seconds and a later frame at 4 or 6 seconds. Score complete-evidence retrieval before measuring answer accuracy with those clips. If the system still gives the wrong tool when shown the annotated clips, inspect recognition and evidence use. Correct guesses on questions with missing evidence should be reported separately from correct answers supported by the video.

## Compressing visual tokens

### Training-free merging and pruning

**Token merging** (ToMe; Bolya et al., 2023) reduces the number of tokens inside a transformer by repeatedly merging the most similar pairs. Its bipartite soft matching splits tokens into two alternating sets, finds for each token in the first set its most similar token in the second (by cosine similarity of keys), and merges the $r$ most similar pairs by averaging, weighting each token by the number of original tokens it already represents, so that a merged token's "size" is tracked and attention can be corrected by adding $\log(\mathrm{size})$ to its logits ("proportional attention"). The laboratory merges 16 of 64 tokens and checks that the size-weighted sum of token features is preserved exactly, which is the sense in which merging is a lossless operation on the mean but a lossy one on everything else. **Pruning** methods drop tokens judged unimportant, for instance those receiving little attention from the text tokens after a few layers of the language model (FastV; Chen et al., 2024), or redundant across adjacent frames.

```python
def tome_merge(x, size, r):
    a, b = x[0::2], x[1::2]; sa, sb = size[0::2], size[1::2]
    sim = F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T
    best_val, best_idx = sim.max(dim=1)
    order = best_val.argsort(descending=True)
    src, keep = order[:r], order[r:]
    b_new = b * sb[:, None]; sb_new = sb.clone()
    b_new.index_add_(0, best_idx[src], a[src] * sa[src][:, None])
    sb_new.index_add_(0, best_idx[src], sa[src])
    b_new = b_new / sb_new[:, None]
    return torch.cat([a[keep], b_new]), torch.cat([sa[keep], sb_new])
torch.manual_seed(0)
x = torch.randn(64, 32); size = torch.ones(64)
y, s = tome_merge(x, size, r=16)
assert y.shape[0] == 48 and s.sum() == 64
assert torch.allclose((y * s[:, None]).sum(0), x.sum(0), atol=1e-4)   # merging preserves the size-weighted sum
print("ToMe: 64 -> %d tokens, size-weighted sum preserved" % y.shape[0])
```

Training-free methods are attractive because they apply to any pretrained model, but they discard information the model was never trained to do without, and the discarded information is chosen by a heuristic (similarity, attention) that is not the question-answering objective. Small objects, text and brief events are the usual casualties.

### Why pruning by text attention favours the last frames

Pruning by the attention that text tokens pay to visual tokens assumes that attention measures relevance. It also measures position. Write a query and a key as content plus a mean component, $q=c_q+\mu_q$ and $k_n=c_n+\mu_k$; trained models do have non-zero means in queries and keys, which is one source of attention sinks (Chapter 16). With rotary positions the score of a query at position $m$ for a key at $n$ is

```math
q^\top R(n-m)k_n=c_q^\top R(n-m)c_n+c_q^\top R(n-m)\mu_k+\mu_q^\top R(n-m)c_n+\mu_q^\top R(n-m)\mu_k .
```

The first term is the content match. The last term does not depend on content at all: for aligned means it equals $\sum_i\lVert\mu^{(i)}\rVert^2\cos(\theta_i(n-m))$, summed over the rotary planes $i$, which is largest at zero distance and, averaged over the many frequencies, decays with distance (the "long-term decay" noted in the RoFormer paper). Because the question follows the video in the prompt, the visual tokens nearest to it, those of the last frames, receive a systematic bonus, and a pruner that keeps the highest-scoring tokens keeps the end of the video. The laboratory builds this situation with random content, shared mean directions, one evidence token placed in a random frame, and a query that matches it. Keeping the top quarter of tokens by attention retains the evidence token 0.36 of the time overall, better than uniform pooling (0.21) or random selection (0.22), because the content term helps; but it retains it 0.74 of the time when the evidence is in the last eight of 32 frames and only 0.14 when it is in the first eight, while pooling (0.24 and 0.20) and random selection (0.25 and 0.20) are nearly flat. In real models, Zhang et al. (FasterVLM, 2024) reported this "attention shift" towards later visual tokens and proposed scoring tokens by the vision encoder's class-token attention instead, which is computed before any text is seen; Wen et al. (Findings of ACL 2025) found that several attention-based pruning methods underperform random or pooled selection, which keep spatial coverage, and that language guidance helps only when the task is strongly tied to the question text (both from the papers' abstracts and summaries).

Two practical points complete the picture. First, methods that need the attention matrix cannot use fused attention kernels that never materialise it, so they must recompute scores for the query rows they need; a pruning method that reduces FLOPs can therefore increase latency, which is why efficiency claims must be measured in wall-clock time and memory, not in FLOPs or kept-token counts. Second, merging and pruning must decide what **positions** survivors carry. Pruning inside the language model keeps each surviving token's original position, since its rotation was applied when it was cached, so gaps are harmless. Merging before the language model must assign one position to a token that represents several: the size-weighted mean position preserves the centroid (fractional positions are valid, since rotary angles are continuous), while renumbering the survivors contiguously silently tells the model that distant frames are adjacent, which corrupts every judgement of time and order. With absolute-time temporal indices, a token merged across frames should carry the time of the frames it represents.

```python
def pruning_lab(trials=200, keep=0.25):
    ra = np.random.default_rng(1537); dh = 64; nf, per = 32, 16; n = nf * per
    inv_f = 10000.0 ** (-np.arange(0, dh, 2) / dh)
    res = {"attention": np.zeros(nf), "uniform pool": np.zeros(nf), "random": np.zeros(nf)}; count = np.zeros(nf)
    for _ in range(trials):
        mu_k = ra.normal(size=dh) * 1.0; mu_q = mu_k.copy()             # shared mean directions of queries and keys
        content = ra.normal(size=(n, dh)) * 0.5
        ev_frame = ra.integers(0, nf); ev = ev_frame * per + ra.integers(0, per)
        qc = ra.normal(size=dh) * 0.5; content[ev] += 0.6 * qc
        keys = content + mu_k; qv = qc + mu_q
        pos_q = n + 20                                                   # the question follows the video
        def rot(x, p):                                                     # x (m, dh), p (m,)
            xr = x.reshape(len(x), -1, 2); ang = p[:, None] * inv_f; c, s = np.cos(ang), np.sin(ang)
            return np.stack([xr[..., 0] * c - xr[..., 1] * s, xr[..., 0] * s + xr[..., 1] * c], -1).reshape(len(x), -1)
        kr = rot(keys, np.arange(n)); qr = rot(qv[None], np.array([pos_q]))[0]
        sc = kr @ qr / math.sqrt(dh); m = int(keep * n)
        chosen = {"attention": np.argsort(-sc)[:m],
                  "uniform pool": np.arange(0, n, int(1 / keep)),
                  "random": ra.choice(n, m, replace=False)}
        count[ev_frame] += 1
        for name, c in chosen.items(): res[name][ev_frame] += ev in c
    return res, count
res6, cnt6 = pruning_lab()
for name, v in res6.items():
    print("%-12s evidence kept: overall %.2f; when in the first 8 frames %.2f, in the last 8 frames %.2f"
          % (name, v.sum() / cnt6.sum(), v[:8].sum() / cnt6[:8].sum(), v[-8:].sum() / cnt6[-8:].sum()))
```

### Learned compression and compression-aware reinforcement learning

Learned compressors train the model to work from fewer tokens: learned queries that summarise each frame into a handful of tokens (LLaMA-VID represents each frame with a context token and a content token; Li et al., 2024), memory modules that consolidate frames as they stream (MovieChat; Song et al., 2024), or distillation in which a student that sees compressed input is trained to match a teacher that sees everything. MARC (Wu et al., ICLR 2026) combines retrieval and learned compression: a visual memory retriever selects key clips, and the model is trained with a compression-aware variant of GRPO (C-GRPO) in which a teacher with full tokens guides a student with compressed tokens. Its authors report that a 3-billion-parameter model using one frame's worth of tokens (95 percent fewer visual tokens) stays close to the 64-frame baseline on six benchmarks while reducing GPU memory by 72 percent and latency by about 24 percent. O-MARC extends the approach to joint audio and video, with a training-free variant that keeps compact visual memory and audio anchors and allocates the audio token budget according to the visual memory, and a trained variant in which a full-token rollout acts as teacher and a compressed rollout as student; its authors report that the compressed model slightly exceeds full-token inference on their benchmarks with about a third less latency and memory, trained on about 3,000 samples, and they release a user-generated-content benchmark designed so that questions need both audio and visual evidence.

Why reinforcement learning rather than supervised distillation? Supervised distillation matches the teacher's token distribution, which transfers its phrasing as well as its answers; a reinforcement objective rewards the student for reaching correct answers (and possibly for agreeing with the teacher's answer) from compressed input, which lets it learn whatever reasoning works under compression. The questions to ask of any such claim are the ones Chapter 152 raises for reinforcement learning generally: whether the baseline received the same training budget (a full-token model fine-tuned with the same reinforcement data is the fair comparison), whether gains hold on held-out benchmarks, how many seeds and what intervals, and whether latency was measured end to end, including the retriever.

## Streaming video models

An offline model receives the whole video and then the question. A **streaming** model receives frames continuously, at rate $f$, from a camera, a broadcast or a robot, must answer questions at any moment about what it has seen so far, and may be expected to speak unprompted ("tell me when the pasta boils"). Four problems distinguish it from the offline case: memory must stay bounded while the stream does not; positions must stay in the trained range; the model must decide when to respond; and the model must be trained for the regime in which it will run.

### Bounded memory and what any eviction policy must lose

Let the model keep at most $B$ key–value entries per layer while $N\gg B$ tokens have arrived. A policy that stores tokens exactly and does not know future questions can hold at most $B$ of the $N$; for a question about a token chosen uniformly from the past, the probability that it is still stored is at most $B/N$, *whatever* the policy. Policies differ only in which ages and which kinds of tokens they favour. A **sliding window** keeps the most recent $B$ tokens: perfect recall of the recent past, none of anything older. **Reservoir sampling** keeps a uniform random sample: recall of about $B/N$ at every age. **Heavy-hitter** eviction (H2O; Zhang et al., NeurIPS 2023) keeps tokens that have accumulated the most attention from past queries, on the bet that future queries will resemble past ones; it does well when they do and poorly for the question nobody has asked yet. **Consolidation** escapes the exact-storage bound by giving up exactness: older tokens are merged into summary slots (MovieChat consolidates similar adjacent frame tokens; Chapter 158 discusses learned resamplers), so more of the past is represented, each part less precisely. A slot that sums the keys of $g$ tokens can still be found by a query that matches one of them, but the other $g-1$ keys add interference that grows with $g$ relative to the key dimension, the same superposition effect that limits how many features a layer can store (Chapter 160). **Offloading** keeps everything, in host memory or on disk, and retrieves blocks when a question arrives (ReKV), which removes the bound at the cost of transfer and of a retrieval step that can miss.

The laboratory streams 6,000 random keys with a budget of 512 entries and asks, for 400 random past tokens, whether attention with a noisy cue still retrieves the right one. Window and sink-plus-window recall every token younger than 256 and none older; heavy-hitter eviction recalls 0.04 of older tokens and reservoir sampling 0.03, close to the bound of 256 sampled slots for the 5,744 older tokens, 0.045. Consolidation into groups of 8, which uses 974 entries, locates the group containing an old token 0.27 of the time; with groups of 23, which fit the same 512-entry budget, 0.07. Locating a group is not recalling the token: the system must then re-read the raw frames of that group, which is the hierarchical design that memory systems implement explicitly.

**Attention sinks** appear in this list because they are necessary but store nothing. StreamingLLM (Xiao et al., ICLR 2024) found that evicting the first few tokens of a sequence makes perplexity explode even though those tokens carry little information: many heads place surplus attention mass on them, since softmax weights must sum to one (Chapter 16, Q11). Keeping four sink tokens plus a window restores stable generation, but in the laboratory sink-plus-window retrieves exactly what the window does, because the sinks' role is numerical, not informational. StreamingLLM also assigns rotary positions by position *in the cache* rather than in the original stream, so that relative distances stay within the range seen in training however long the stream runs; a streaming video model must do the same, or use positions that saturate, and with time-aligned temporal indices it must decide whether "time" means stream time (unbounded) or time within the window.

**StreamingVLM** (MIT and NVIDIA, 2025; ICLR 2026) is a representative recent recipe. At inference it keeps attention-sink states, a short window of recent vision tokens and a longer window of recent text tokens, so that the running commentary stays coherent while old frames are dropped; for training it fine-tunes Qwen2.5-VL-7B with full attention on short, overlapping chunks, which imitates the attention pattern of inference without training on very long contexts. Its authors report real-time operation at up to 8 frames per second on one H100 and a 66 percent win rate against GPT-4o mini on their own commentary benchmark; these are the authors' numbers.

### Deciding when to respond

A proactive assistant must decide, at every frame, whether to speak. VideoLLM-online (Chen et al., CVPR 2024) trains this decision directly: in its LIVE framework, the model is trained on video streams with frame-aligned narration, and a *streaming EOS* objective teaches it, at each frame, either to stay silent or to begin a response; its authors report more than 10 frames per second for a 7-billion-parameter model on an A100. The decision has a classical structure that clarifies what any such head must trade off. Suppose per-frame evidence $x_t$ has distribution $p_0$ before an event and $p_1$ after it. Page's **CUSUM** statistic accumulates the log-likelihood ratio and resets at zero,

```math
S_t=\max\left(0,S_{t-1}+\log\frac{p_1(x_t)}{p_0(x_t)}\right),
```

and responds when $S_t>h$. Lorden (1971) showed that among procedures whose mean time between false alarms is at least $\gamma$, CUSUM asymptotically minimises the worst-case detection delay, and that the delay grows as $\log\gamma/D(p_1\Vert p_0)$, where $D$ is the Kullback–Leibler divergence: the false-alarm interval grows exponentially in the threshold, the delay only linearly, and the slope is set by how distinguishable one frame of the event is from one frame of normality. The laboratory runs CUSUM on Gaussian evidence with $D=1/8$ per frame: at thresholds 2, 4, 6 and 8 the false alarms per 1,000 quiet frames fall from 13.04 to 1.44, 0.12 and 0.04, while the mean delay rises from 10.3 to 25.6, 39.4 and 55.4 frames, about 7.5 frames per unit of threshold against the asymptotic 8. The lesson for system design is that response latency in a streaming assistant is not only compute: it is a statistical trade-off between speaking too early and speaking too late, a learned response head implicitly chooses a threshold, and evaluation must report both premature responses and delay. OVO-Bench (Niu et al., CVPR 2025) builds this into its protocol, with backward-tracing, real-time perception and forward active-responding tasks over 644 videos.

```python
def streaming_lab(N=6000, B=512, d=64, n_queries=400):
    rs = np.random.default_rng(1538)
    keys = rs.normal(size=(N, d)) / math.sqrt(d)
    sal = rs.random(N) < 0.05; keys[sal] *= 2.0                         # 5% "salient" tokens with larger norm
    past_q = rs.normal(size=(200, d))                                     # queries seen while streaming (for H2O)
    probes = rs.integers(0, N, n_queries); ages = N - probes
    def retrieve_ok(kept, groups=None):
        ok = np.zeros(n_queries, bool)
        for i, p in enumerate(probes):
            qv = keys[p] * math.sqrt(d) + 0.3 * rs.normal(size=d)       # a noisy cue for the stored token
            if groups is None:
                ok[i] = kept[np.argmax(keys[kept] @ qv)] == p if len(kept) else False
            else:
                slot_keys, members = groups
                sk = slot_keys / np.linalg.norm(slot_keys, axis=1, keepdims=True)
                ok[i] = p in members[np.argmax(sk @ qv)]
        return ok
    res = {}
    res["window"] = retrieve_ok(np.arange(N - B, N))
    res["sink+window"] = retrieve_ok(np.r_[np.arange(4), np.arange(N - B + 4, N)])
    acc = np.zeros(N); kept = []
    for t in range(N):                                                     # H2O-style: keep heavy hitters + recent
        kept.append(t)
        if len(kept) > B:
            kk = np.array(kept); old = kk[:-B // 2]
            drop = old[np.argmin(acc[old])]; kept.remove(drop)
        if t % 30 == 0:
            kk = np.array(kept); s = past_q[(t // 30) % 200] @ keys[kk].T; w = np.exp(s - s.max()); acc[kk] += w / w.sum()
    res["heavy-hitter"] = retrieve_ok(np.array(kept))
    res["reservoir"] = retrieve_ok(np.sort(rs.choice(N - B // 2, B // 2, replace=False)).tolist() + list(range(N - B // 2, N)))
    for g in (8, 23):                                                      # consolidation: old tokens summed in groups of g
        n_old = N - B // 2; n_slots = n_old // g
        members = [set(range(i * g, (i + 1) * g)) for i in range(n_slots)] + [{t} for t in range(N - B // 2, N)]
        slot_keys = np.vstack([keys[:n_slots * g].reshape(n_slots, g, d).sum(1), keys[N - B // 2:]])
        res["merge g=%d" % g] = retrieve_ok(None, (slot_keys, members))
    for name, ok in res.items():
        print("%-13s recall: age < %d %.2f | older %.2f" % (name, B // 2, ok[ages < B // 2].mean(), ok[ages >= B].mean()))
    print("  (a merge slot locates a group of g tokens; memory: window %d entries, merge g=8 %d, g=23 %d)"
          % (B, (N - B // 2) // 8 + B // 2, (N - B // 2) // 23 + B // 2))
streaming_lab()

def cusum_lab(trials=400):
    rc = np.random.default_rng(1539); mu0, mu1, sd = 0.0, 0.5, 1.0
    llr = lambda x: (mu1 - mu0) / sd ** 2 * (x - (mu0 + mu1) / 2)
    kl = (mu1 - mu0) ** 2 / (2 * sd ** 2)
    for h in (2.0, 4.0, 6.0, 8.0):
        delays, false = [], 0
        for _ in range(trials):
            t0 = 400; x = np.r_[rc.normal(mu0, sd, t0), rc.normal(mu1, sd, 400)]
            S = 0.0; alarm = None
            for t, xt in enumerate(x):
                S = max(0.0, S + llr(xt))
                if S > h:
                    if t < t0: false += 1; S = 0.0
                    else: alarm = t; break
            delays.append((alarm if alarm is not None else len(x)) - t0)
        print("CUSUM threshold %.0f: false alarms per 1000 quiet frames %.2f, mean delay %.1f frames (h/KL = %.1f)"
              % (h, 1000 * false / (trials * t0), np.mean(delays), h / kl))
cusum_lab()
```

## Long-context training for video

A model can only use long video at inference if it was trained, or can generalise, to long sequences. Three ingredients are involved. **Context extension** of the language model, by rescaling rotary frequencies (position interpolation, NTK-aware scaling, YaRN; Chapter 17) and continued training on long sequences. **Long-context transfer**: LongVA (Zhang et al., 2024) extended a language model's context to 224,000 tokens with text alone, then performed only image-level alignment and instruction tuning, and found that the model processed about 2,000 frames (more than 200,000 visual tokens) in a visual needle-in-a-haystack test; its authors read this as evidence that long-context ability resides mainly in the language model's attention and positions rather than in modality-specific training, a hypothesis consistent with their results but not proved by them. **Long-video supervision**, which is scarce: most long-video instruction data is generated by models, for example by captioning clips densely and asking a language model to write questions over the captions (LLaVA-Video-178K; Zhang et al., 2024). Such data inherits the captioner's errors, and its questions are by construction answerable from the captions, which teaches the model to rely on what captions describe.

Training at these lengths is a memory problem first. One stored activation tensor of a million tokens with hidden size 3,584 in BF16 occupies 7.2 GB; keeping only each layer's input for recomputation (full activation checkpointing) still needs 28 of them, about 200 GB, before attention workspace. The sequence must be split across devices. Chapter 42 derives the two standard schemes. **Ring attention** shards the sequence and passes key–value blocks around a ring of $c$ devices, overlapping communication with the blockwise attention computation; a causal mask makes the work unbalanced unless the sequence is partitioned in a zigzag order. **Ulysses** uses all-to-all exchanges to switch from sequence sharding to head sharding, so each device runs full-length attention on $h/c$ heads; it needs the number of heads to be divisible by $c$, and with grouped-query attention the binding constraint is the number of key–value heads (4 in the configuration above), beyond which key–value heads must be replicated. Practical systems combine them, Ulysses within a node and the ring across nodes. Video adds an imbalance that text does not have: the vision encoder's cost is per frame and its sequence lengths differ from the language model's, so placing the encoder and balancing its work across sequence-parallel ranks is a separate problem (Chapter 158; LongVILA, 2024, describes a multimodal sequence-parallel system designed for it).

## Temporal grounding

**Temporal grounding**, or moment retrieval, asks for the interval $[s,e]$ of a video in which a described event happens ("when does the person pour the milk?"). It is the localisation problem behind evidence citation, highlight extraction and much of episodic memory. Predictions are scored by **temporal intersection over union**,

```math
\mathrm{tIoU}(p,g)=\frac{\max(0,\min(e_p,e_g)-\max(s_p,s_g))}{\max(e_p,e_g)-\min(s_p,s_g)},
```

and benchmarks report recall at rank 1 at thresholds such as 0.5 and 0.7 ("R1@0.5"), mean average precision over thresholds when several moments are allowed, and, for highlight detection, whether the top-scored clip is a highlight (HIT@1).

**Detection-style models** treat moments as objects in one dimension. Moment-DETR (Lei et al., NeurIPS 2021), introduced with the QVHighlights benchmark, encodes clip features and the query with a transformer, decodes a fixed set of learned moment queries into (centre, width) predictions, matches predictions to ground truth by the Hungarian algorithm, and trains matched pairs with an L1 loss on the span plus a generalised IoU loss, together with a foreground classification loss and a saliency loss for highlight scores. The **generalised IoU** subtracts from the IoU the fraction of the smallest enclosing interval not covered by the union, $\mathrm{gIoU}=\mathrm{IoU}-(|C|-|p\cup g|)/|C|$, which keeps a useful gradient when prediction and target do not overlap at all; plain IoU is flat there.

**Language-model grounding** must express time in its output. Options are numbers as text ("from 12.5 to 18.0 seconds"), which requires the model to know the timestamps of its input frames (textual timestamps or time-aligned positions, discussed above); discrete time tokens added to the vocabulary, one per bin of a normalised timeline (as in Vid2Seq); frame indices, which are exact for the frames shown but meaningless without the sampling rate; and a regression head on the hidden states, which escapes tokenisation but departs from pure next-token generation. TimeChat (Ren et al., CVPR 2024) binds timestamps to frame features with a time-aware encoder. The usual failure of text outputs is a plausible but invented time: a model that never saw timestamps for its frames can only guess them from the frame order.

**Reinforcement learning with IoU rewards** has become standard for these models. Time-R1, first posted as TimeZero (2025), trains a video language model with GRPO using a format reward and a tIoU reward, and reports results better than supervised methods with a few thousand training samples (authors' claim). Reward design has a specific pitfall. With a pure tIoU reward, every sample in a group that misses the target interval receives zero, so the group's advantages are all zero and the prompt contributes no gradient; shaped rewards based on gIoU or boundary distance remove this, but they are different objectives from the metric. The laboratory makes this concrete with a small policy that reads per-clip similarity scores and outputs a Gaussian over (centre, width), trained by a group-normalised policy gradient with groups of 8. With a tIoU reward, 42 percent of groups have zero advantage in the first 50 steps at exploration noise 0.4, and 57 percent at noise 0.1; with a gIoU-shaped reward, none do. Shaping helps slightly early on (R1@0.5 of 0.35 against 0.33 at noise 0.4 after 50 steps, 0.35 against 0.30 at noise 0.1), but after 600 steps the tIoU reward is better: 0.71 against 0.65 at noise 0.4 and 0.78 against 0.69 at noise 0.1, while supervised L1 regression on the boundaries reaches 0.68. The shaped reward's optimum is not the metric's, and in this run that cost more than the extra signal gained; this is one seed of a toy problem, so it shows the trade-off, not its size in real models.

**Evaluation pitfalls** are severe in this task. Otani et al. (BMVC 2020) showed that on popular moment-retrieval benchmarks, models that ignore the video, using only the distribution of moment positions and lengths or the query text, achieve competitive scores, because annotated moments cluster at typical positions and durations. The laboratory reproduces the effect: on a test set whose moments start in the first quarter of the video, predicting one constant interval, the average of the training targets of a split with the same bias, achieves R1@0.5 of 0.42 and a mean tIoU of 0.44. Every grounding result should therefore be reported next to a prior-only baseline, and benchmarks with debiased splits or multiple annotators per query (boundaries of events are genuinely ambiguous) are preferable.

```python
def tiou(p, g):
    inter = (np.minimum(p[..., 1], g[..., 1]) - np.maximum(p[..., 0], g[..., 0])).clip(0)
    union = np.maximum(p[..., 1], g[..., 1]) - np.minimum(p[..., 0], g[..., 0])
    return inter / union
def giou_t(p, g):
    inter = (np.minimum(p[..., 1], g[..., 1]) - np.maximum(p[..., 0], g[..., 0])).clip(0)
    uni = (p[..., 1] - p[..., 0]) + (g[..., 1] - g[..., 0]) - inter
    hull = np.maximum(p[..., 1], g[..., 1]) - np.minimum(p[..., 0], g[..., 0])
    return inter / uni - (hull - uni) / hull
def grounding_data(n, rg, Tn=64, d=16, biased=False):
    X, G_ = [], []
    for _ in range(n):
        w = rg.uniform(0.05, 0.3); s = rg.uniform(0, 0.25) if biased else rg.uniform(0, 1 - w)
        f = rg.normal(size=(Tn, d)); qv = rg.normal(size=d); t = (np.arange(Tn) + 0.5) / Tn
        inside = (t >= s) & (t <= s + w); f[inside] += 0.8 * qv
        X.append((f @ qv) / d); G_.append([s, s + w])
    return torch.tensor(np.array(X), dtype=torch.float32), np.array(G_)
def grounding_lab():
    rg = np.random.default_rng(1540); torch.manual_seed(1540)
    Xtr, Gtr = grounding_data(2000, rg); Xte, Gte = grounding_data(500, rg)
    def make():
        torch.manual_seed(1541)
        net = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2))
        with torch.no_grad(): net[2].bias.copy_(torch.tensor([2.0, -2.0]))   # initial guess: a short span near the end
        return net
    def span(o): c = torch.sigmoid(o[:, 0]); w = torch.sigmoid(o[:, 1]); return torch.stack([c - w / 2, c + w / 2], 1)
    def evaluate(net):
        with torch.no_grad(): p = span(net(Xte)).numpy()
        io = tiou(p, Gte); return (io >= 0.5).mean(), io.mean()
    out = {}
    net = make(); opt = torch.optim.Adam(net.parameters(), 3e-3); Gt = torch.tensor(Gtr, dtype=torch.float32)
    for step in range(600):                                                  # supervised: L1 on boundaries
        b = torch.randint(0, 2000, (128,)); loss = (span(net(Xtr[b])) - Gt[b]).abs().sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    out["supervised L1"] = evaluate(net)
    for sd in (0.4, 0.1):
     for rname, rfun in (("GRPO sd %.1f, tIoU" % sd, tiou), ("GRPO sd %.1f, gIoU-shaped" % sd, lambda p, g: 0.5 * (1 + giou_t(p, g)))):
        net = make(); opt = torch.optim.Adam(net.parameters(), 3e-3); Gsz = 8; zero_adv = 0
        for step in range(600):
            b = torch.randint(0, 2000, (64,)); mu = net(Xtr[b])
            eps = torch.randn(64, Gsz, 2) * sd; o = (mu[:, None] + eps).detach()
            p = span(o.reshape(-1, 2)).reshape(64, Gsz, 2).numpy()
            r = rfun(p, Gtr[b.numpy()][:, None])
            adv = (r - r.mean(1, keepdims=True)) / (r.std(1, keepdims=True) + 1e-6)
            if step < 50: zero_adv += (r.std(1) < 1e-9).mean() / 50
            logp = -((o - mu[:, None]) ** 2).sum(-1) / (2 * sd ** 2)
            loss = -(torch.tensor(adv, dtype=torch.float32) * logp).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if step == 49: out[rname + " @50"] = evaluate(net)
        out[rname] = evaluate(net); print("  %s: groups with zero advantage in the first 50 steps %.2f" % (rname, zero_adv))
    for k_, (r5, mi) in out.items(): print("%-26s R@1(IoU>=0.5) %.2f, mean tIoU %.2f" % (k_, r5, mi))
    _, Gb_train = grounding_data(2000, rg, biased=True); _, Gb = grounding_data(500, rg, biased=True)
    prior = Gb_train.mean(0)                                                 # one constant span, from training targets
    print("biased split, prior-only constant span: R@1(0.5) %.2f, mean tIoU %.2f" % ((tiou(prior[None], Gb) >= 0.5).mean(), tiou(prior[None], Gb).mean()))
grounding_lab()
```

### Reinforcement learning for video reasoning

GRPO (Chapter 36) samples a group of $G$ responses $o_1,\dots,o_G$ to each prompt $x$ from the current policy, scores them with a reward $r_i$, and maximises a clipped importance-weighted objective with group-normalised advantages,

```math
J(\theta)=\mathbb{E}\left[\frac{1}{G}\sum_{i=1}^G\frac{1}{|o_i|}\sum_{t}\min\left(\rho_{i,t}A_i,\mathrm{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)A_i\right)\right]-\beta D_\mathrm{KL}(\pi_\theta\Vert\pi_\mathrm{ref}),\qquad A_i=\frac{r_i-\mathrm{mean}(r)}{\mathrm{std}(r)},
```

with $\rho_{i,t}$ the ratio of new to old policy probabilities of token $t$. Chapter 36 derives why the group baseline works and discusses its variants; what is specific to video is the reward.

**Verifiable rewards for video** include exact match for multiple-choice answers, exact or tolerance-based match for counts, tIoU for grounding, a rank correlation such as Kendall's $\tau$ for ordering events, and mean relative accuracy for metric spatial quantities (defined below). Each has a characteristic weakness. Multiple choice rewards guessing: with four options, a model that knows the answer with probability $\kappa$ and otherwise guesses is correct with probability $\kappa+(1-\kappa)/4$, and the share of rewarded answers that were guesses is $(1-\kappa)/4$ divided by that. The laboratory confirms the formula by simulation: the share is 0.50 at $\kappa=0.2$, 0.20 at 0.5 and 0.06 at 0.8, so early in training half of the reinforced answers were lucky, and whatever reasoning produced them is reinforced too. Zero-advantage groups waste compute: if a prompt is answered correctly with probability $p$, all $G$ rewards are equal with probability $p^G+(1-p)^G$, 0.43 at $p=0.1$ or 0.9 with $G=8$, which is why DAPO's dynamic sampling (Chapter 36) filters such prompts and why curriculum by difficulty matters. Rewards that check only the final answer cannot tell whether the video was used: a model can learn to answer from language priors or from a single frame.

**Rewarding the use of time.** Video-R1 (Feng et al., 2025) addresses the last point with T-GRPO: each question is answered by one group with frames in order and one with frames shuffled, and correct ordered responses receive a bonus when the ordered group's accuracy exceeds the shuffled group's, so that the model is rewarded for reasoning that depends on temporal order (the details of the bonus differ between versions of the paper; this description follows its later versions). The same idea gives a diagnostic for any trained model: accuracy with shuffled frames, with a single frame, and with no video at all, reported alongside the main result.

**Fair baselines.** A reinforcement-learning result on video should be compared with supervised fine-tuning on the same data and compute, with the same reinforcement procedure applied to a model that does not see the video (which measures how much of the gain is language prior), and across several seeds with intervals, since RL fine-tuning is noisy. Chapter 152 develops these controls for reinforcement learning generally.

```python
for G_ in (4, 8, 16):
    print("group size %2d: P(all rewards equal, zero advantage) at accuracy 0.1 %.2f, 0.5 %.3f, 0.9 %.2f"
          % (G_, 0.1 ** G_ + 0.9 ** G_, 2 * 0.5 ** G_, 0.9 ** G_ + 0.1 ** G_))
rv = np.random.default_rng(1541)
for know in (0.2, 0.5, 0.8):
    knows = rv.random(100000) < know; correct = knows | (rv.random(100000) < 0.25)
    print("4-option MC, model knows %.0f%%: accuracy %.3f, share of rewarded answers that are guesses %.2f (formula %.2f)"
          % (100 * know, correct.mean(), (correct & ~knows).sum() / correct.sum(), (1 - know) / 4 / (know + (1 - know) / 4)))
```

## Retrieval and memory

### Retrieve, then reason

When the question is known before the video is processed, the cheapest strategy is to retrieve the relevant moments and give only those to the model. The laboratory simulates an hour of video as 40 scenes of 90 seconds, inserts an 8-second event, and asks whether a budget of frames includes at least one frame of it. Uniform sampling sees the event with probability roughly proportional to the budget: 0.05 with 16 frames, 0.13 with 64 and 0.58 with 256. Selecting the frames most similar to a noisy query embedding sees it 0.49, 0.69 and 0.90 of the time. Retrieval wins by a large margin at small budgets, but it fails differently: it misses events the query does not describe well (a question about "what happened before the argument" needs the frames before those that match "argument"), and its errors are invisible to the downstream model, which answers confidently from the wrong frames.

```python
rng = np.random.default_rng(153)
T, d = 3600, 64
topics = rng.normal(size=(40, d)); seg = np.repeat(np.arange(40), 90)       # 40 scenes of 90 s
frames = topics[seg] + 0.8 * rng.normal(size=(T, d))
def recall(budget, trials=200):
    hit_u = hit_q = 0
    for _ in range(trials):
        start = rng.integers(0, T - 8); event = np.arange(start, start + 8)    # an 8-second event
        sig = rng.normal(size=d); frames_e = frames.copy(); frames_e[event] += 0.5 * sig
        query = sig + 1.5 * rng.normal(size=d)
        uniform = np.linspace(0, T - 1, budget).astype(int)
        scores = frames_e @ query / np.linalg.norm(frames_e, axis=1)
        top = np.argsort(-scores)[:budget]
        hit_u += np.isin(event, uniform).any(); hit_q += np.isin(event, top).any()
    return hit_u / trials, hit_q / trials
for budget in (16, 64, 256):
    u, q = recall(budget)
    print("budget %3d frames: event seen by uniform %.2f, by query-aware retrieval %.2f" % (budget, u, q))
```

### Language-encoded memory

When questions arrive after the video has been recorded, as in life-logging, the video must be stored in a form that supports future, unknown questions. **Encode-Store-Retrieve** (Shen, Dudley and Kristensson; first posted 2023) converts egocentric video into text with a vision-language model fine-tuned on egocentric data, chunks the text, stores chunk embeddings in a vector database, and answers questions by retrieving chunks and asking a language model; its authors argue that language is a compact, searchable and privacy-friendlier store than raw video. The design is retrieval-augmented generation (Chapter 34) over machine-written captions, and it inherits two limitations: whatever the captioner did not mention cannot be retrieved, and errors in captions become facts in memory. Hierarchical stores mitigate the first by keeping captions at several granularities (seconds, minutes, hours, days) and references back to the original clips, so that the system can re-examine the video when the text is insufficient.

### Structured graph memory and agentic retrieval

Questions about long periods often require connecting entities and events: "who did I meet most often after the conference?" needs people, places, times and events linked across days. Graph memories store **entities** (people, objects, places), **events** or clips, **captions**, and **relations** (subject–predicate–object triples extracted from captions), with typed edges between them. Retrieval then becomes graph search. **Personalized PageRank** is a standard tool: starting from seed nodes matched to the query (entities named in it, clips similar to it), a random walk that restarts at the seeds with probability $\alpha$ at each step has a stationary distribution

```math
r=\alpha s+(1-\alpha)Pr,\qquad r=\alpha\left(I-(1-\alpha)P\right)^{-1}s,
```

where $P$ is the column-stochastic transition matrix of the graph and $s$ the normalised seed vector. Nodes with high $r$ are close to the seeds through many short paths, which favours multi-hop connections that similarity search misses. HippoRAG (Gutiérrez et al., 2024) used this idea for text retrieval; MAGIC-Video (Li et al., 2026) builds a multimodal memory graph of captions, clips, entities and triples with six edge types, adds narrative chains of topics and events distilled by a language model, and runs an agentic loop that applies cross-modal Personalized PageRank over a time-filtered graph and lets the reasoning model either search again or answer; its authors report gains of several points over prior agentic systems on egocentric life-log benchmarks. The laboratory computes Personalized PageRank by power iteration on a small graph, checks it against the closed-form solve, and shows that little probability reaches a chain of nodes far from the seeds.

```python
def ppr(A, seed, alpha=0.15, iters=200):
    P = A / A.sum(axis=0, keepdims=True)            # column-stochastic transitions
    s = seed / seed.sum(); r = s.copy()
    for _ in range(iters): r = alpha * s + (1 - alpha) * P @ r
    return r
n = 12; A = np.zeros((n, n))
edges = [(0, 4), (1, 4), (2, 5), (3, 5), (4, 6), (5, 6), (6, 7), (8, 9), (9, 10), (10, 11), (7, 8), (0, 1)]
for i, j in edges: A[i, j] = A[j, i] = 1
seed = np.zeros(n); seed[[0, 2]] = 1
r = ppr(A, seed)
P = A / A.sum(axis=0, keepdims=True)
closed = 0.15 * np.linalg.solve(np.eye(n) - 0.85 * P, seed / seed.sum())
assert np.allclose(r, closed) and abs(r.sum() - 1) < 1e-9
print("PPR top nodes", np.argsort(-r)[:5].tolist(), "mass on far chain 8-11: %.3f" % r[8:].sum())
```

**Agentic** video reasoning lets the model control retrieval: it reads a coarse summary, decides what to look at, calls tools (search captions, retrieve clips by time, zoom into a clip at higher frame rate, run a detector or speech recogniser), and stops when it has enough evidence. This is the agent loop of Chapter 151 applied to video, with the same concerns: step budgets, loop detection, and evaluation of both the answer and the evidence used. Its advantages are adaptivity and inspectable evidence; its costs are latency (many sequential model calls) and compounding errors across steps.

### Building and maintaining the memory

**Construction cost** is dominated by captioning, because generation is slow. A captioner that writes 100 tokens for every 10-second clip produces 36,000 tokens per hour of video; at a decode rate of 50 tokens per second for one stream, that is 12 minutes of generation per hour, so a captioning service must batch many clips to keep up, and multi-granularity captions (clip, minute, hour summaries) add a further pass at each level. Embeddings are cheap by comparison, one encoder pass per sampled frame. The cost argues for captioning adaptively, densely where something happens and sparsely in static periods, and for deferring expensive passes until a question needs them.

**Entity linking and coreference across days** decide whether "the man in the blue jacket" on Monday and "Sam" on Thursday are the same node. Systems cluster appearance (face, body), voice and name mentions into identities, usually online, assigning each new observation to the most similar existing identity if its similarity exceeds a threshold and creating a new identity otherwise. The threshold trades two errors that have different consequences: a merge error fuses two people, so memories of one are reported as the other, while a split error fragments one person into several, so questions about them see only part of the evidence. The laboratory simulates 60 people, some of whom look alike, seen 1,500 times over five days with day-specific changes of appearance. At a cosine threshold of 0.5 the system forms 45 identities, with pairwise precision 0.654 (many merges) and recall 0.982; at 0.6, 60 identities with precision 0.914 and recall 0.977; at 0.7, 84 identities with precision 0.999 and recall 0.874; at 0.8, 242 identities with recall 0.303. No threshold is free of error, and since precision falls quickly once look-alikes merge, systems prefer slight over-splitting and repair it with evidence that is not appearance: names spoken in the audio, co-occurrence, place and time, or a user's confirmation. Online clustering is also order-dependent and not transitive (A matches B and B matches C does not make A match C), so periodic re-clustering over the accumulated observations is needed. Identity linking of people other than the wearer must respect consent and the applicable privacy law, which in practice limits it to people who have enrolled.

**Updating and forgetting.** Memory about the world goes stale: the keys were on the counter yesterday and are in the car today. Facts about mutable state (where an object is, who has it) should be stored as time-stamped observations rather than overwritten facts, with queries about current state answered from the most recent observation and with its age reported; contradictory observations are kept and resolved by recency and confidence rather than by whichever is retrieved first. Forgetting is both a cost decision (raw video is expensive to keep; text and embeddings are about 300 times smaller, as the systems section shows) and a privacy obligation: deletion must reach every derived store (captions, embeddings, graph nodes, cached key–value states), which is easy to get wrong when the stores are built by different services.

```python
def linking_lab():
    rl = np.random.default_rng(1542); d = 32; n_people = 60
    look = rl.normal(size=(n_people // 2, d))                                   # pairs of similar-looking people
    ident = np.repeat(look, 2, 0) + 0.7 * rl.normal(size=(n_people, d)); ident /= np.linalg.norm(ident, axis=1, keepdims=True)
    obs, lab = [], []
    for day in range(5):
        shift = 0.5 * rl.normal(size=(n_people, d)) / math.sqrt(d)           # day-specific drift (clothes, light)
        for _ in range(300):
            i = rl.integers(n_people); e = ident[i] + shift[i] + 0.4 * rl.normal(size=d) / math.sqrt(d)
            obs.append(e / np.linalg.norm(e)); lab.append(i)
    obs, lab = np.array(obs), np.array(lab)
    for thr in (0.5, 0.6, 0.7, 0.8):
        cents, counts, assign = [], [], []
        for e in obs:                                                           # online: join best cluster or start one
            if cents:
                C = np.array(cents); s = C @ e / np.linalg.norm(C, axis=1); j = int(np.argmax(s))
                if s[j] > thr: cents[j] = cents[j] + e; counts[j] += 1; assign.append(j); continue
            cents.append(e.copy()); counts.append(1); assign.append(len(cents) - 1)
        a = np.array(assign); same_c = a[:, None] == a[None]; same_p = lab[:, None] == lab[None]
        iu = np.triu_indices(len(a), 1)
        prec = (same_c & same_p)[iu].sum() / same_c[iu].sum(); rec = (same_c & same_p)[iu].sum() / same_p[iu].sum()
        print("threshold %.1f: %3d clusters for %d people, pairwise precision %.3f, recall %.3f" % (thr, len(cents), n_people, prec, rec))
linking_lab()
```

## Any-to-any retrieval across audio, video and text

Retrieval across modalities needs a shared embedding space. Contrastive learning (Chapter 26) aligns two modalities with an InfoNCE loss over paired examples. For three or more modalities, the number of pairs grows, and paired data are uneven: text–video and text–audio pairs are plentiful, video–audio pairs (with meaningful correspondence) less so. ImageBind (Girdhar et al., 2023) showed that aligning several modalities to images alone produces emergent alignment between modalities never paired directly. **Fusion-as-teacher distillation**, the idea of OmniRetriever (Liu et al., 2026), trains a fused embedding of the complete (text, video, audio) tuple and then pulls each single-modality embedding toward a stop-gradient copy of the fused embedding with InfoNCE, so that every modality is aligned to the same, richer target; the authors release it as a low-rank adapter on a 7-billion-parameter audio-visual backbone and report large gains on zero-shot audio–text retrieval, while noting that clips longer than about 16 seconds were not validated.

The laboratory builds a toy version with linear encoders: three noisy views of a shared latent content, a fused teacher (an idealised linear fusion fitted on training clips), and two training regimes. Training only text–video and text–audio contrastive pairs gives a video-to-audio recall at 1 of $0.744$ on held-out clips, through the shared text anchor; distilling every modality to the fused teacher gives $0.798$, at a small cost for text-to-video ($0.790$ against $0.778$). The gain comes from aligning the pair that was never trained directly to a target that pools evidence from all modalities; whether a learned fused encoder is good enough to act as that teacher is the empirical question the real method must answer.

```python
torch.manual_seed(1)
N, D, k = 2000, 48, 16
z = torch.randn(N, k)                                      # shared content of each clip
views = {m: z @ torch.randn(k, D) + 3.0 * torch.randn(N, D) for m in "tva"}
X = torch.cat([views[m] for m in "tva"], 1)
W = torch.linalg.lstsq(X[:1500], z[:1500]).solution       # idealised fused encoder fitted on training clips
fused_teacher = F.normalize(X @ W, dim=-1)
def retrieval_r1(qe, ke):
    sim = F.normalize(qe, dim=-1) @ F.normalize(ke, dim=-1).T
    return (sim.argmax(1) == torch.arange(len(qe))).float().mean().item()
def train(distill, steps=400):
    torch.manual_seed(2)
    enc = {m: torch.nn.Linear(D, k) for m in "tva"}
    opt = torch.optim.Adam([p for e in enc.values() for p in e.parameters()], lr=1e-2)
    for _ in range(steps):
        b = torch.randint(0, 1500, (256,))
        e = {m: F.normalize(enc[m](views[m][b]), dim=-1) for m in "tva"}
        if distill:      # each single-modality embedding is pulled to the frozen fused embedding
            loss = sum(F.cross_entropy(e[m] @ fused_teacher[b].T / 0.07, torch.arange(256)) for m in "tva")
        else:            # pairwise text-video and text-audio contrastive only
            loss = F.cross_entropy(e["t"] @ e["v"].T / 0.07, torch.arange(256)) + \
                   F.cross_entropy(e["t"] @ e["a"].T / 0.07, torch.arange(256))
        opt.zero_grad(); loss.backward(); opt.step()
    test = torch.arange(1500, 2000)
    with torch.no_grad():
        e = {m: enc[m](views[m][test]) for m in "tva"}
    return retrieval_r1(e["v"], e["a"]), retrieval_r1(e["t"], e["v"])
pair_va, pair_tv = train(False); dist_va, dist_tv = train(True)
print("video->audio R@1: pairwise-to-text %.3f, fusion-as-teacher %.3f; text->video %.3f vs %.3f"
      % (pair_va, dist_va, pair_tv, dist_tv))
```

Retrieval is evaluated by recall at $K$ and mean reciprocal rank in each direction (text to video, video to text, audio to video, and so on), with the caveat that many benchmarks contain near-duplicate captions, so a "wrong" retrieval may be a correct one with a different caption; reporting several directions and inspecting failures guards against overinterpreting small differences.

## Audio and video together

Audio enters a video language model through an audio encoder, typically the encoder of a speech recogniser such as Whisper, which turns 30-second windows of 16 kHz audio into log-mel features and then into hidden states at 50 per second, usually pooled to 25 per second before a connector maps them into the language model. An hour of audio is then 90,000 tokens, a fifth of the hour's visual tokens at one frame per second, so audio is not cheap either.

**Alignment in time** is the central design choice. If audio tokens and video tokens are simply concatenated, the model must infer which sounds go with which frames. Qwen2.5-Omni (2025) makes the alignment explicit in two ways, according to its technical report: its time-aligned multimodal RoPE (TMRoPE) gives audio one temporal position per 40 ms and adjusts video temporal positions so that the same position means the same time in both streams, and it interleaves the streams in two-second chunks, each chunk's visual tokens followed by its audio tokens, so that tokens that occurred together are also close in the sequence. Alignment can fail in several ways that matter for evaluation. Recording pipelines introduce **offsets** between audio and video (tens to hundreds of milliseconds are common in consumer devices, and they drift in long recordings); models trained on well-synchronised data then misattribute speech or impacts. Offsets can be estimated from the signals themselves: the onset envelope of the audio and the motion energy of the video both peak at events such as claps, impacts or lip closures, and the lag that maximises their cross-correlation estimates the offset (learned versions, such as SyncNet for speech, correlate learned audio and lip embeddings). The laboratory recovers a 7-frame offset exactly from irregular events, with the runner-up lag at 0.24 of the peak; when the events are periodic, a metronome every 25 frames, the correlation peaks at $-18$, which is $7-25$, with the true lag at 0.84 of the peak. Periodic content makes the offset ambiguous modulo its period, so offset estimation needs irregular events or a prior on the offset's range.

**Speech errors propagate into memory.** When transcripts are stored as text (in a caption or graph memory), recognition errors become facts, and diarisation errors, assigning speech to the wrong speaker, become false attributions ("Sara said X" when someone else did), which are worse than missing information because they are confidently wrong. Storing word-level confidence and speaker-assignment confidence with the text, and preferring the audio over the transcript when the question concerns exact words, limits the damage. **Evaluating audio dependence** needs the same controls as vision: a muted-audio baseline and a blind-video baseline, with questions stratified by whether their annotated evidence is visual, auditory or both. A benchmark whose questions can be answered from the transcript alone measures speech recognition and reading, not audio-visual understanding; this is the motivation for the audio-and-vision-dependent benchmark released with O-MARC described above.

```python
def av_offset(true_lag=7, periodic=False, n=600):
    ro = np.random.default_rng(1543 + periodic)
    ev = np.zeros(n)
    if periodic: ev[::25] = 1.0                                              # a metronome: events every 25 frames
    else: ev[ro.choice(n, 20, replace=False)] = 1.0
    visual = ev + 0.3 * ro.normal(size=n); audio = np.roll(ev, true_lag) + 0.3 * ro.normal(size=n)
    lags = np.arange(-30, 31)
    xc = [np.dot(visual - visual.mean(), np.roll(audio, -L) - audio.mean()) for L in lags]
    order = np.argsort(xc)[::-1]
    return lags[order[0]], lags[order[1]], xc[order[1]] / xc[order[0]]
print("AV offset, irregular events: estimated %d (true 7), runner-up lag %d at %.2f of the peak" % av_offset())
print("AV offset, periodic events:  estimated %d (true 7), runner-up lag %d at %.2f of the peak" % av_offset(periodic=True))
```

## Egocentric video and spatial reasoning

Egocentric (first-person) video from head-worn cameras differs from third-person video: the camera moves with the wearer's head, the wearer is rarely visible, hands and manipulated objects dominate, and the footage is continuous and long. Ego4D (Grauman et al., 2022) provided thousands of hours with benchmarks for episodic memory ("where did I last see my keys?"), hand–object interaction and forecasting; EgoSchema (Mangalam et al., 2023) posed long-form multiple-choice questions over three-minute clips designed so that short clips do not suffice; EgoLife and similar efforts record days of life-logging. **X-LeBench** (Zhou et al., 2025) addresses the scarcity of very long egocentric recordings by simulating life logs from 23 minutes to 16.4 hours: it composes Ego4D clips according to generated daily plans, and its tasks test memory retention and context aggregation, for example ordering shuffled summaries; its authors report that models handled short logs far better than long ones.

**The Ego4D episodic-memory tasks** define the questions an egocentric memory must answer, and their metrics are worth knowing precisely. In **natural language queries** (NLQ), a question such as "where did I put the scissors?" must be answered with the temporal window of the clip that shows the answer; the metric is recall at $k\in\lbrace1,5\rbrace$ at tIoU thresholds 0.3 and 0.5, the fraction of queries for which one of the top $k$ windows overlaps the annotated one by at least the threshold, and the mean of the two R@1 values is the headline number. NLQ windows are short relative to the clips, so random or prior-based predictions score very low, and published R@1 values have remained modest, in the tens of percent. In **visual queries** (VQ2D), the query is an image crop of an object and the answer is the spatio-temporal track of its *last* occurrence, scored by temporal and spatio-temporal average precision at an overlap of 0.25 (written tAP@0.25 and stAP@0.25), with success and search-efficiency measures. In **moment queries** (MQ), every instance of an activity category ("cutting vegetables") must be localised, as in temporal action detection, scored by mean average precision averaged over tIoU thresholds from 0.1 to 0.5 and by recall at a number of predictions equal to the number of instances. Data for NLQ is expensive to annotate; NaQ (Ramakrishnan et al., CVPR 2023) showed that Ego4D's timestamped narrations can be converted into many additional training queries, a pattern of using cheap dense annotations as weak supervision that recurs throughout the field. **EgoSchema**'s construction introduced the notion of a *temporal certificate*, the minimum length of video a human needs to watch to verify an answer, and selected questions whose certificates are long, which is a better measure of "long-video" difficulty than clip duration, since many questions about long videos have certificates of a few seconds.

**Spatial reasoning** asks where things are relative to each other and to the wearer. Language models trained on text and images are weak at metric and viewpoint-dependent spatial questions, and benchmarks such as VSI-Bench (Yang et al., 2025) quantify this on video of indoor scenes. Two ideas help. **Metric memory** reconstructs the scene in three dimensions (from monocular video with structure-from-motion or learned depth and pose; Chapter 51) and stores objects with metric positions anchored to stable structures. SpatialMem (Zheng et al., 2026) stores a tree whose first layer is structural anchors (walls, doors, windows) and whose higher layers are objects and descriptions, answers relation questions (distance, direction, visibility) by computation in an upright coordinate frame, and converts lateral relations to allocentric form where possible. **Frame of reference** must be explicit: "the lamp is left of the sofa" is true from one viewpoint and false from the opposite one, while "above" and the distance between them do not depend on the viewer's heading. The laboratory computes both from the same metric anchors: from the entrance the lamp is to the right of the sofa, from the door facing back it is to the left, and in both cases it is above it and 2.39 metres away.

```python
objs = {"sofa": np.array([2.0, 1.0, 0.4]), "lamp": np.array([2.5, -1.0, 1.6]), "door": np.array([5.0, 0.0, 1.0])}
def relation(a, b, cam_pos, cam_yaw):
    R = np.array([[math.cos(-cam_yaw), -math.sin(-cam_yaw), 0], [math.sin(-cam_yaw), math.cos(-cam_yaw), 0], [0, 0, 1]])
    pa, pb = R @ (objs[a] - cam_pos), R @ (objs[b] - cam_pos)   # camera frame: x forward, y left, z up
    lateral = "left of" if pa[1] > pb[1] else "right of"
    vertical = "above" if pa[2] > pb[2] else "below"
    return lateral, vertical, float(np.linalg.norm(objs[a] - objs[b]))
r1 = relation("lamp", "sofa", np.zeros(3), 0.0)
r2 = relation("lamp", "sofa", np.array([5.0, 0, 0]), math.pi)
assert r1[0] != r2[0] and r1[1] == r2[1] and r1[2] == r2[2]
print("lamp vs sofa from the entrance:", r1[:2], "| from the door, facing back:", r2[:2], "| distance %.2f m" % r1[2])
```

**Representing 3D scenes for a language model.** Four representations are in use, and each decides what the model can compute. *Point-cloud or voxel features* lifted from multi-view images into 3D and pooled into tokens (3D-LLM, Hong et al., NeurIPS 2023; LEO, Huang et al., ICML 2024) give the model metric geometry but require a reconstruction, and a point-cloud encoder trained on far less data than image encoders. *Video tokens with 3D positions* keep the image encoder and add positional information computed from estimated depth and camera pose, so that tokens from different frames that see the same place have nearby positions. *Scene graphs serialised as text* (objects with categories, positions, sizes and relations) are compact and let the model reason symbolically, but they contain only what the detector found. *Tool use* keeps the geometry outside the model: the model asks a 3D memory for distances or directions, as SpatialMem does, and computes nothing metric itself. The trade-off is between learnability (video tokens are what the model was trained on), precision (explicit geometry) and coverage (a graph omits what was not detected).

**How spatial benchmarks are built, and gamed.** VSI-Bench constructs its questions from 3D-annotated indoor reconstructions (ScanNet, ScanNet++, ARKitScenes) with templates for object counts, absolute and relative distances, sizes, room size, relative direction, route planning and order of appearance, so that answers are computed from ground-truth geometry. Numeric answers are scored by **mean relative accuracy**,

```math
\mathrm{MRA}=\frac{1}{10}\sum_{\theta\in\lbrace0.50,0.55,\dots,0.95\rbrace}\mathbf{1}\left[\frac{|\hat y-y|}{y}<1-\theta\right],
```

which credits an answer at more thresholds the closer it is. Templated questions over a limited set of object categories leak answers through priors: a chair is about 0.9 m tall whatever the video shows. The laboratory scores a predictor that ignores the video and answers each object's category mean: its MRA is 0.65, better than a genuine measurement with 40 percent relative noise (0.45), though worse than one with 10 percent noise (0.89). Brown et al. (2025) made this systematic: they fine-tuned a language model on the text-only inputs of a benchmark's test set by cross-validation, used it to give each question a bias score, and removed the most biased questions iteratively. On VSI-Bench this removed 937 questions (30.7 percent) to form VSI-Bench-Debiased, on which a blind model's accuracy was much lower and the gap between vision-enabled and blind models wider (from the paper's abstract and summaries). The general procedure, training the strongest possible blind model on the benchmark itself to measure what it leaks, is the right adversarial test for any templated benchmark.

```python
def mra(pred, gt, thr=np.arange(0.5, 1.0, 0.05)):
    rel = np.abs(pred - gt) / gt
    return np.mean([(rel < 1 - t).mean() for t in thr])
rm_ = np.random.default_rng(1545)
cats = {"chair": 0.9, "table": 1.2, "bed": 2.0, "sofa": 1.9, "lamp": 0.5}
names = rm_.choice(list(cats), 400); true = np.array([cats[c] for c in names]) * rm_.lognormal(0, 0.25, 400)
print("object-size MRA: category-mean prior (no video) %.2f, measurement with 10%% noise %.2f, with 40%% noise %.2f"
      % (mra(np.array([cats[c] for c in names]), true), mra(true * rm_.lognormal(0, 0.1, 400), true), mra(true * rm_.lognormal(0, 0.4, 400), true)))
```

**Spatiotemporal reasoning** combines both: describing a route walked, the direction turned at each landmark, or the actions performed along the way. ST-Think (Wu et al., WACV 2026) built a benchmark of over 5,000 questions on route, direction, landmark and action descriptions from egocentric video, each in forward and reverse versions, and trained a model with supervised chain-of-thought followed by GRPO with "reverse thinking" (reasoning about the route backwards as well as forwards, as people do to check directions); its authors found that existing models are weakest on direction. The reverse version of a question is a useful evaluation device in general: a model that truly represents a route should describe it consistently in both directions, and inconsistency exposes pattern matching.

## Dense captioning and domain systems

**Detailed captioning** of video describes what happens, who speaks, what is said, the music and sound, and on-screen text, with timestamps. User-generated short-form video is a hard case because its meaning often lies in the combination of fast visuals, speech and music; UGC-VideoCaptioner addresses detailed captioning of such content with audio and new benchmarks. Caption quality is hard to measure: n-gram metrics such as CIDEr reward overlap with reference phrasing and penalise correct but differently phrased detail, so evaluations increasingly decompose captions into atomic claims and check each against the video or references (with models as judges validated against humans; Chapter 151), measuring both coverage and hallucination. Captions are also training data for other models (text-to-video generation, retrieval), so their errors propagate.

**Security video** has its own constraints: fixed cameras, long periods with nothing happening, rare events of high importance, many simultaneous streams, strict latency for alerts, and privacy obligations. Systems detect events first (motion, people, vehicles) and apply expensive models only around them, describe events in structured form (who, what, where, when), and support search over history. Memories-S0 describes a 3-billion-parameter model for this domain with synthetic data generation, an efficient architecture, and post-training that uses event-based temporal shuffling with reinforcement learning to improve understanding of event order; such claims should be checked against the operational metrics that matter in the domain, namely recall of rare events at an acceptable false-alarm rate per camera per day.

**Agentic video editing** restructures long videos from natural-language instructions ("cut a three-minute highlight of the keynote focusing on the product announcements"). The system indexes the video (shots, speakers, transcript, scene descriptions, salient moments) into a multi-granularity memory, plans an edit by retrieving candidate segments, orders and trims them to satisfy the instruction and narrative coherence, and renders the result. The prompt-driven editing system of Ding et al. (2025) evaluates such a pipeline on hundreds of long videos with user studies and timestamp accuracy and identifies latency and fine-grained control as open problems. Its evaluation illustrates a general point: for generative tasks with no single correct output, human preference studies and task-specific measurable properties (timestamp accuracy, instruction compliance) are combined.

## Evaluating long-video understanding

Long-video benchmarks include Video-MME (short to hour-long videos with multiple-choice questions), LongVideoBench and MLVU (long videos with referring and reasoning questions), EgoSchema, and the egocentric life-log benchmarks above. Temporal grounding benchmarks (for example QVHighlights for moments described in language) score predicted time intervals by temporal intersection over union. Ordering tasks are scored by rank correlation; for ten items, a random order has Kendall's $\tau$ near 0 with standard deviation about $0.25$, and exact recovery by chance has probability $1/10!\approx2.8\times10^{-7}$, which the laboratory confirms.

```python
def kendall_tau(order):
    n = len(order); c = sum(1 if order[i] < order[j] else -1 for i in range(n) for j in range(i + 1, n))
    return c / (n * (n - 1) / 2)
rng8 = np.random.default_rng(8)
taus = [kendall_tau(rng8.permutation(10)) for _ in range(20000)]
print("random ordering of 10 summaries: mean tau %.3f, sd %.3f; exact-order probability %.1e"
      % (np.mean(taus), np.std(taus), 1 / math.factorial(10)))
```

Several controls are essential because video benchmarks are easy to answer without the video. A **blind baseline** (the language model alone, given only the question and options) measures how much can be guessed from language priors; on some benchmarks it is far above chance. A **single-frame baseline** measures how much requires temporal information at all. **Shuffled-frame** controls test whether order matters. **Needle-in-a-haystack** tests insert a synthetic event at a known time to measure retrieval at different depths and lengths, but they test retrieval of a distinctive inserted item, not understanding of naturally occurring events. **Efficiency** must be reported with accuracy: visual tokens, peak memory, and end-to-end latency including retrieval and memory construction, on stated hardware, because compression methods trade one for the other.

**How large a difference is real.** Video benchmarks are small by the standards of text benchmarks: Video-MME has 2,700 questions over 900 videos, and many long-video and egocentric suites have a few hundred to a few thousand. For accuracy near 60 percent on $n$ questions, the binomial standard error is $\sqrt{0.6\times0.4/n}$: 2.2 points at 500 questions, 1.6 at 900 and 0.9 at 2,700, so a 95 percent interval is about $\pm4.3$, $\pm3.2$ and $\pm1.8$ points. Comparing two models on the *same* questions is more precise than these figures suggest, because the models' errors are correlated: both fail on hard questions. The correct analysis is paired. If $\hat\delta$ is the difference in accuracy and $d$ the share of questions on which exactly one model is right (the discordant pairs), the standard error of $\hat\delta$ is approximately $\sqrt{d/n}$ (McNemar's setting). In the laboratory, two models two points apart on 900 shared questions, with errors driven by a common difficulty, disagree on 17 percent of questions; the observed difference has standard deviation 1.4 points, which the paired formula gives, while the unpaired formula would give 2.3. A 2-point gain is therefore not significant even with the paired analysis at this size, and claims of one- or two-point improvements on a single video benchmark need several benchmarks, several seeds and paired intervals. Answer-order and prompt variations add further variance and should be included in the evaluation, for example by permuting the multiple-choice options.

```python
for n_q in (500, 900, 2700):
    se = math.sqrt(0.6 * 0.4 / n_q)
    print("benchmark of %4d questions at 60%% accuracy: standard error %.1f points, 95%% interval +/- %.1f" % (n_q, 100 * se, 196 * se))
re_ = np.random.default_rng(1544); n_q = 900; diffs, discord = [], []
for _ in range(4000):
    hard = re_.random(n_q)                                                 # difficulty shared by both models
    a = hard + 0.15 * re_.normal(size=n_q) < 0.55; b = hard + 0.15 * re_.normal(size=n_q) < 0.57
    diffs.append(b.mean() - a.mean()); discord.append((a != b).mean())
se_paired = math.sqrt(np.mean(discord) / n_q)
print("two models 2 points apart, 900 shared questions: sd of observed difference %.1f points; unpaired formula %.1f; paired (discordant) formula %.1f; discordant share %.2f"
      % (100 * np.std(diffs), 100 * math.sqrt(2 * 0.56 * 0.44 / n_q), 100 * se_paired, np.mean(discord)))
```

## Systems: decoding, storage and where to compute

**Decoding** is easy to overlook and often dominates the cost of sparse sampling. Video codecs (H.264, HEVC, AV1) compress most frames as predictions from other frames; only intra-coded frames (I-frames) can be decoded alone, and a group of pictures (GOP) of $G$ frames starts with one. To obtain frame $j$ of a GOP coded as I, P, P, ..., the decoder must decode frames 0 to $j$. Sampling one frame per second from a 30 frames-per-second stream therefore decodes far more than one frame in thirty. The laboratory counts: with a GOP of 30 frames (one I-frame per second), sampling at the I-frames decodes 3 percent of all frames; with a GOP of 60, the second sample of each GOP sits at frame 30, so 52 percent of the frames are decoded; with a GOP of 250, common for streaming and storage, 96 percent. B-frames, which reference future frames, make it worse. Three remedies follow: sample at I-frames when exact timing does not matter (decoding 1 frame in 60 or 250, at the cost of irregular sampling times fixed by the encoder's scene-cut decisions); transcode once at ingestion into a low-resolution analysis proxy with a short GOP, so that every later pass decodes cheaply; and use hardware decoders (NVDEC on NVIDIA GPUs, the media engines of phones and embedded chips), which free the CPU and keep decoded frames in GPU memory, avoiding a copy. Decoding at full resolution only to resize to 448 pixels is wasted work, and so is decoding on the CPU and copying to the GPU when both steps can run on the GPU.

**Storage and indexing.** One hour of 1080p video at 5 Mb/s occupies 2.25 GB; one 1,024-dimensional embedding per second in 16-bit floats occupies 7.4 MB, about 300 times less, and captions a few hundred kilobytes. A memory service therefore keeps raw video in a cold, cheap tier (object storage, with lifecycle deletion according to the user's retention setting), proxies and keyframes in a warm tier, and embeddings, captions and graphs in a hot tier that serves queries. Vector indexes over years of per-second embeddings reach billions of vectors for a large user base, which calls for approximate nearest-neighbour indexes with compressed vectors (Chapter 34) and per-user partitioning, which is also what deletion and privacy require.

**On the device or in the cloud.** Camera glasses have a battery of a few watt-hours and a thermal budget of a few watts, so they cannot run a large video model continuously, and uploading raw video continuously at several megabits per second is costly in energy and bandwidth. The usual split puts capture, keyframe selection by cheap change detection, privacy filtering (blurring bystanders, suppressing recording in sensitive places) and perhaps a small captioner or embedder on the device or the paired phone, and the large models in the cloud; one keyframe per second as a 100 KB JPEG is 0.8 Mb/s. Latency-critical, privacy-sensitive questions ("what did I just pick up?") favour on-device processing of the recent window, while questions over weeks need the cloud memory.

```python
def frames_decoded(gop, fps=30, sample_every_s=1.0):
    # IPPP coding: frame j of a GOP needs frames 0..j; count frames decoded to reach every sampled frame
    offsets = np.arange(0, gop, fps * sample_every_s).astype(int)
    return (offsets.max() + 1) / gop if len(offsets) else 0.0
for gop in (30, 60, 250):
    print("GOP %3d frames at 30 fps, sampling 1 fps: fraction of all frames decoded %.2f (keyframe-only %.3f)" % (gop, frames_decoded(gop), 1 / gop))
video_gb = 5e6 * 3600 / 8 / 1e9; emb_mb = 3600 * 1024 * 2 / 1e6
print("one hour: 1080p video at 5 Mb/s %.2f GB; 1024-d fp16 embedding per second %.1f MB; ratio %.0f" % (video_gb, emb_mb, video_gb * 1e3 / emb_mb))
```

## Worked design: a lifelong video memory service

**Problem.** Users wear camera glasses that record their day; they want to ask questions ("where did I leave the charger?", "what did Sara recommend at lunch last week?") and get answers within a few seconds, with evidence clips.

**Ingestion.** Video is processed on a phone or in the cloud as it is uploaded: shots are segmented, frames sampled adaptively (more when the scene changes), and a captioner produces timestamped descriptions at several granularities; speech is transcribed with speaker diarisation; objects and people are detected and tracked, and identities are linked only for people who have consented, with face data handled under the applicable privacy law. A metric reconstruction of frequently visited places (home, office) anchors objects to locations.

**Memory.** Three stores, linked by time and clip identifiers: a vector index over captions and clip embeddings (for semantic search), a graph of entities, places, events and relations extracted from captions and transcripts (for multi-hop questions), and a spatial memory of object positions per place with the time last seen (for "where" questions). Raw video is retained according to the user's settings; derived text is smaller and is what most questions use.

**Answering.** A router classifies the question (where, when, who, what was said, summary over a period). An agent retrieves from the appropriate stores, with time filters parsed from the question, expands candidates with Personalized PageRank over the graph when the question is relational, re-examines the top clips with a vision-language model at higher frame rate when captions are insufficient, and answers with citations to clips. A step budget bounds latency.

**Evaluation.** A held-out set of real users' questions with verified answers and evidence clips, stratified by type and time span; metrics are answer accuracy, evidence precision (do cited clips support the answer), latency, and cost per question; blind and recency baselines; and simulated life logs for scale tests. Privacy review and red-teaming cover recording of bystanders and sensitive locations.

**Trade-offs.** Captions are cheap to search but lossy; storing clip embeddings keeps more information at more cost; re-examining video at query time is accurate but slow. The design keeps all three and lets the agent escalate, which is the same retrieve-then-inspect pattern as compression-aware models, applied at system level.

## Interview questions with model answers

**"How many visual tokens does an hour of video cost, and what do you do about it?"** With 256 tokens per two-frame group at one frame per second, about 460,000 tokens and tens of gigabytes of key–value cache for a 7-billion-parameter model. Remedies: sample fewer frames or adaptively; lower resolution where detail does not matter; merge or prune tokens; learn compressed representations; and, most effectively for question answering, retrieve the relevant segments or maintain a memory so the model reads only what the question needs.

**"Why might training-free token merging hurt accuracy, and what does learned compression change?"** Merging chooses what to discard by feature similarity, which is unrelated to the question; small objects, text and brief events are merged away, and the model was never trained on merged inputs. Learned compression optimises the model to answer from fewer tokens, through distillation from a full-token teacher or reinforcement learning on answers, so the compressed representation keeps what the task needs.

**"Similarity retrieval or graph memory for life-log questions?"** Similarity retrieval suits questions whose answer is in a passage similar to the question. Questions that connect entities across time ("who did I meet after the conference") need multi-hop links that similarity misses; a graph of entities, events and relations with Personalized PageRank from the question's entities surfaces nodes connected through several short paths. Most systems combine both and add time filters.

**"How would you test whether a video model actually uses the video?"** Compare with a blind baseline (question only), a single-frame baseline, and shuffled frames; insert synthetic events at known times; ask reversed or counterfactual versions of questions; and check that cited evidence supports answers.

**"What is fusion-as-teacher distillation?"** Train an embedding of the full multimodal tuple, then align each single-modality encoder to a frozen copy of the fused embedding with a contrastive loss, so every modality maps to the same evidence-rich target and pairs that were rarely or never trained together become aligned.

**"Why is 'left of' a hard question for a video model?"** It depends on the viewpoint, which changes continuously in egocentric video, and the question rarely states the frame of reference. Metric 3D memory with explicit camera poses lets the system compute the relation in the intended frame, and an allocentric representation (relative to room structure) gives viewpoint-independent answers.

**"Mamba or Transformer for a video encoder?"** State-space layers have linear cost in sequence length and suit long token sequences, but a fixed-size state limits precise recall and images have no natural scan order; hybrids with some attention layers recover recall. Compare at equal compute and data, in the long-sequence regime where the linear advantage applies.

## Hard interview questions with worked answers

**Q1 (compression claim). "A method reports matching a 64-frame baseline with 95 percent fewer visual tokens. What would you check?"** Whether the baseline was fine-tuned on the same data and with the same reinforcement learning (otherwise the gain may come from training, not compression); the benchmarks' blind and single-frame baselines (if a benchmark is answerable from one frame, compression costs little there); performance by video length and question type; end-to-end latency including retrieval and memory; and variance across seeds and evaluation runs.

**Q2 (retrieval failure). "The system answers 'what happened just before the fire alarm?' with events from after it. Diagnose."** Similarity retrieval found clips matching "fire alarm" and the model read clips around them without reliable time information, or retrieval returned only the alarm clips and the model inferred the rest. Fix: parse temporal relations in the question and retrieve a window before the anchor event; give the model timestamps aligned to absolute time; and evaluate with questions whose answer requires the order of events.

**Q3 (memory errors). "A life-log assistant insists the user's keys are in the kitchen; they are in the car. The caption store says 'placed keys on the counter' from yesterday. What went wrong and how do you design against it?"** The memory is stale and the system did not track later events or verify recency; captions may also have missed the later event. Store the time last seen for objects, prefer the most recent observation, return uncertainty when the most recent evidence is old, cite the clip so the user can check, and re-examine recent video when the question concerns current state.

**Q4 (benchmark). "A long-video benchmark shows your model improved by 3 points. The blind baseline improved by 2.5 points with the same language model change. Interpret."** Most of the gain comes from the language model's priors, not from better use of video. Report gains relative to the blind baseline, analyse questions that require visual evidence, and consider reweighting or filtering questions answerable without video.

**Q5 (system). "Design the token budget for answering questions over a 10-hour video within 5 seconds on one GPU."** Precompute an index at ingestion (captions at several granularities, clip embeddings, entity graph). At query time, retrieve candidate segments (tens of milliseconds), select a fixed budget of clips (for example 32 frames at 256 tokens, about 8,000 tokens), and run one model call with prefill of about 10,000 tokens, within budget for a mid-size model; escalate to a second call with denser sampling only if confidence is low. Measure retrieval recall separately, because the model cannot answer from evidence it never sees.

**Q6 (cost). "Your hour-long video QA service has a time to first token of two minutes and a decode speed of 80 tokens per second. Product wants follow-up questions to feel instant. What do you change?"** Separate the costs. Two minutes is prefill, dominated by attention once the prompt exceeds about 76,000 tokens, so the first lever is fewer tokens (retrieval or compression) and the second is never paying it twice: cache the video's key–value states after the first question, keep the video before the question in the prompt so the prefix is reusable, and offload the cache to host memory when it does not fit, since reloading 26 GB takes under a second while recomputing takes minutes. Decode at 80 tokens per second (12.5 ms per token) is bandwidth-bound and dominated by reading the cache, so a per-channel-key, per-token-value cache quantisation to 4 bits roughly halves it; validate on long-video accuracy, not perplexity, because quantisation errors grow with the number of attended tokens. Report time to first token and decode speed separately.

**Q7 (positions). "Your model was trained on videos sampled at 2 frames per second. In deployment you sample a 3-hour video at 0.2 frames per second to fit the context, and its answers about durations and ordering degrade. Why?"** With group-index temporal positions, each step now spans ten times more time than in training, so learned associations between positional distance and elapsed time are wrong by a factor of ten. With absolute-time positions, the per-step meaning is preserved but the temporal range (and individual gaps) far exceed those seen in training, an extrapolation failure like a text model's beyond its trained length. Remedies: train with variable frame rates and long ranges, scale temporal positions as for context extension, or switch to textual timestamps, which tell the model the time directly; and test explicitly at deployment sampling rates.

**Q8 (pruning). "A training-free pruning method keeps 25 percent of visual tokens by text-to-visual attention and loses 1 point on average, but 9 points on questions about the start of long videos. Explain."** Attention scores contain a content-independent positional term; with rotary positions it favours tokens close to the question, which follows the video, so pruning keeps late frames preferentially (the laboratory's 0.74 against 0.14 retention). Averages hide this because many benchmark questions concern the whole video or its end. Fix by scoring before the language model (vision-encoder attention, similarity-based merging), enforcing temporal coverage (a per-frame quota), or comparing against uniform pooling, which is a strong baseline; and always break results down by the position of the evidence.

**Q9 (streaming). "Design the memory of an assistant that watches a 12-hour shift through a body camera and must answer 'when did I last check the pressure gauge?' at any time."** Bounded GPU memory cannot hold 12 hours, and an exact store loses almost everything old, so the design is hierarchical: a sink-plus-window cache for the current minutes, with positions assigned within the cache; consolidation of older content into per-minute summaries (captions and pooled embeddings) indexed by time; offloaded key–value blocks or raw keyframes kept in host memory or storage for re-reading; and an event index for task-relevant objects (the gauge) fed by a detector, so "last checked" is a lookup, not a search. Questions trigger retrieval over summaries, then re-reading of the selected interval. Evaluate recall as a function of the age of the evidence, which reveals the policy's bias, and end-to-end latency.

**Q10 (when to respond). "Your proactive cooking assistant announces 'the water is boiling' either too early or too late. How do you reason about the threshold?"** This is change detection: the false-alarm interval grows exponentially in the decision threshold and the delay linearly, with a slope set by how informative one frame is about the event (the KL divergence per frame). Lower thresholds speak early and wrongly; higher ones are late. Improve per-frame evidence (higher frame rate around the pot, audio of boiling, a dedicated detector) to steepen the trade-off, choose the threshold from the cost of each error type, and evaluate on streams with annotated event times by both false-alarm rate per hour and median delay, not by accuracy on clipped questions.

**Q11 (grounding with RL). "You train temporal grounding with GRPO and a tIoU reward. Training is unstable early and many batches produce no gradient. What is happening, and is a shaped reward the fix?"** When no sample in a group overlaps the target, all rewards are zero and so are all advantages; the probability is high early, when predictions are poor or exploration is narrow (the laboratory measured 42 to 57 percent of groups). Remedies: a supervised warm start so most groups overlap, broader exploration, filtering prompts whose groups have identical rewards, or shaping with gIoU or boundary distance. Shaping removes the dead groups but changes the objective: in the laboratory it helped slightly early and ended worse on R1@0.5 (0.69 against 0.78 at low exploration noise). A common compromise is to anneal from the shaped reward to the metric, and always to evaluate with the metric and a prior-only baseline.

**Q12 (benchmark validity). "A spatial benchmark built from 3D scans shows your model at 60 percent. How would you find out how much of that the video explains?"** Run blind baselines, but stronger than a zero-shot language model: fine-tune a text-only model on the benchmark's own questions by cross-validation, which measures what the templates leak, and score each question's bias; check category-prior predictors for numeric questions (a category-mean size predictor scored 0.65 MRA in the laboratory); and report results on the debiased subset. Then test sensitivity to the video: shuffled frames, frames from a different scene with the same object categories, and single frames. Only the accuracy above these controls is evidence of spatial understanding.

## Exercises

**Exercise 153.1.** Derive the per-token key–value cache size for a model with $L$ layers, $h_{kv}$ key–value heads of dimension $d_h$, stored in $b$ bytes, and compute it for $L=28$, $h_{kv}=4$, $d_h=128$, $b=2$.

*Solution.* Each layer stores one key and one value vector per head: $2Lh_{kv}d_hb$ bytes per token, $2\cdot28\cdot4\cdot128\cdot2=57{,}344$ bytes.

**Exercise 153.2.** Show that Personalized PageRank satisfies $r=\alpha(I-(1-\alpha)P)^{-1}s$ and that $r$ sums to 1 when $P$ is column-stochastic.

*Solution.* The fixed point $r=\alpha s+(1-\alpha)Pr$ gives $(I-(1-\alpha)P)r=\alpha s$; the matrix is invertible because $(1-\alpha)P$ has spectral radius below 1. Summing the fixed-point equation's entries: $\mathbf 1^\top r=\alpha\mathbf 1^\top s+(1-\alpha)\mathbf 1^\top Pr=\alpha+(1-\alpha)\mathbf 1^\top r$, since $\mathbf 1^\top P=\mathbf 1^\top$, so $\mathbf 1^\top r=1$.

**Exercise 153.3.** Uniform sampling of $k$ frames from a video of $T$ seconds, at evenly spaced times, sees an event of duration $\delta$ with what probability, if the event starts uniformly at random?

*Solution.* Samples are spaced $T/k$ apart; the event contains a sample if a sample time falls within it, which happens with probability $\min(1,\delta k/T)$. For $\delta=8$, $T=3600$, $k=64$: $0.142$, consistent with the laboratory's $0.13$.

**Exercise 153.4.** Show that ToMe's size-weighted averaging preserves the sum of features weighted by size, and explain why proportional attention adds $\log(\mathrm{size})$ to attention logits.

*Solution.* A merged token is $(s_ax_a+s_bx_b)/(s_a+s_b)$ with size $s_a+s_b$, so its size-weighted feature equals $s_ax_a+s_bx_b$. A token standing for $s$ identical tokens should receive the attention mass of $s$ tokens: $s\exp(q^\top k)=\exp(q^\top k+\log s)$.

**Exercise 153.5.** Design an evaluation that separates retrieval errors from reasoning errors in a retrieve-then-reason video model.

*Solution.* Annotate evidence intervals for each question. Measure retrieval recall (does the retrieved set overlap the evidence), then answer accuracy conditional on successful retrieval, and accuracy when the oracle evidence is given directly. The oracle comparison measures the effect of replacing retrieved clips with annotated evidence, under the same token budget and prompt format. That intervention can remove distractors as well as recover missing evidence. Errors with oracle clips still include perception and reasoning failures, and possibly incomplete annotations.

**Exercise 153.6.** A spatial question asks "is the lamp to the left of the sofa?" Specify how the system should choose the frame of reference and what it should answer when the question is ambiguous.

*Solution.* If the question refers to a viewpoint ("as I enter the room"), compute in that camera frame; if it refers to the room ("on the left wall"), use the allocentric frame; otherwise use the viewpoint of the most recent observation of both objects and state the assumption, or answer with the relation in both frames. Never silently choose a frame that changes the answer.

**Exercise 153.7.** Show that the attention-to-weight FLOP ratio in prefill is $Lhd_h n/P$, and find the prompt length at which the two are equal for $L=28$, $hd_h=3{,}584$, $P=7.6\times10^9$. How does grouped-query attention change your answer?

*Solution.* Weights cost $2Pn$ FLOPs; causal attention costs $2\cdot n^2hd_h/2$ multiply–adds, i.e. $2n^2hd_h$ FLOPs, per layer for $QK^\top$ and $AV$ together, so $2Ln^2hd_h$ in total, and the ratio is $Lhd_hn/P$. Equality at $n=P/(Lhd_h)=7.6\times10^9/(28\times3{,}584)\approx75{,}700$ tokens. Grouped-query attention does not change it, because the number of query heads, which sets the attention FLOPs, is unchanged; it reduces only the cache and the bandwidth of decode.

**Exercise 153.8.** Under random masking with ratio $\rho$ over $T'$ temporal slots, what fraction of masked locations has the same location visible in the *adjacent* slots only, and why does tube masking make the copy shortcut impossible but not the interpolation shortcut?

*Solution.* For an interior slot, each of the two neighbours is visible independently with probability $1-\rho$, so at least one is visible with probability $1-\rho^2$, 0.19 at $\rho=0.9$. Tube masking hides a location in every slot, so no temporal copy exists; but spatially neighbouring locations may be visible in the same frame, and for smooth textures they can be interpolated, which is why masking ratios are high and why patches are large enough that interpolation across a masked patch is not trivial.

**Exercise 153.9.** Prove that relevance-weighted facility location $f(S)=\sum_iw_i\max_{j\in S}s_{ij}$ with $s_{ij}\ge0$, $w_i\ge0$ and $f(\varnothing)=0$ is monotone and submodular.

*Solution.* Monotone: adding $j$ can only increase each $\max$. Submodular: for $A\subseteq B$ and $j\notin B$, the gain at item $i$ is $\max(0,s_{ij}-m_i(\cdot))$ where $m_i(S)=\max_{l\in S}s_{il}$; since $m_i(A)\le m_i(B)$, the gain is at least as large for $A$ as for $B$, and summing with non-negative weights preserves the inequality.

**Exercise 153.10.** A streaming model has a cache budget of $B$ exact entries, and questions refer to a past token chosen uniformly at random. Show that no eviction policy that ignores future questions can have expected recall above $B/N$ after $N$ tokens, and explain how consolidation and offloading escape the bound.

*Solution.* Whatever the policy, at most $B$ tokens are stored; the question picks one of $N$ uniformly and independently of the policy's choices, so the probability it is stored is $(\text{number stored})/N\le B/N$. Consolidation stores approximate information about more than $B$ tokens (each slot represents several), so it can locate older content without storing it exactly; offloading removes the budget on the fast memory by keeping everything in a slower tier. Neither escapes the trade-off entirely: consolidation loses precision with the group size, and offloading pays retrieval error and transfer time.

**Exercise 153.11.** For 4-option multiple-choice questions, derive the share of rewarded answers that are lucky guesses when the model knows the answer with probability $\kappa$, and suggest two reward designs that reduce it.

*Solution.* $P(\text{correct})=\kappa+(1-\kappa)/4$ and $P(\text{correct and guessed})=(1-\kappa)/4$, so the share is $(1-\kappa)/(1+3\kappa)$: 0.50 at $\kappa=0.2$. Reduce it by converting questions to open-ended answers checked against a key (counts, timestamps, names), by asking the same question with permuted options and rewarding only consistent answers, or by penalising wrong answers relative to abstention so that guessing has negative expected reward.

**Exercise 153.12.** Two models score 61.0 and 63.0 percent on the same 900 questions and disagree on 160 of them. Is the difference significant at the 5 percent level?

*Solution.* With $d=160/900=0.178$, the paired standard error is $\sqrt{0.178/900}\approx0.0141$, 1.4 points; the difference of 2.0 points is $1.4$ standard errors, below the 1.96 needed, so it is not significant. (Exactly: of the 160 discordant questions, the better model wins 89 and the other 71; a two-sided binomial test of 89 out of 160 gives $p\approx0.18$.)

## Fundamentals and follow-up

### Long-video token budgets

**Fundamentals.** A tokenizer produces 16 tokens for each of 100 sampled frames. How many visual tokens enter the model before compression?

**Follow-up.** A policy retains one token per frame, reducing visual length from 1,600 to 100. For full self-attention over visual tokens only, how does the number of query-key pairs change?

### Worked solutions

**Fundamentals.** It receives $16\cdot100=1600$ visual tokens. Text and special tokens would add to that count.

**Follow-up.** Pair count is the square of sequence length because every query considers all keys. The ratio is $(1600/100)^2=256$, so the compressed visual attention computes one 256th as many pairs. This measures pair count under the stated visual-only model. Test temporal localization on brief events to see what the compressed sequence preserves.

## Further reading

Peiran Wu et al., "MARC: memory-augmented RL token compression for efficient video understanding" (ICLR 2026); Peiran Wu et al., "O-MARC: omni memory-augmented compression distillation for efficient video understanding" (2026); Yunze Liu et al., "OmniRetriever: any-to-any audio-video-text retrieval via fusion-as-teacher distillation" (2026); Jiazheng Li et al., "Bridging modalities, spanning time: structured memory for ultra-long agentic video reasoning" (MAGIC-Video, 2026); the SpatialMem paper on metric-anchored 3D memory for egocentric video (2026); Junxiao Shen, John Dudley and Per Ola Kristensson, "Encode-Store-Retrieve" (2023); Wenqi Zhou et al., "X-LeBench" (Findings of EMNLP 2025); Peiran Wu et al., "ST-Think" (WACV 2026); Yunze Liu et al., "VideoMAP: toward scalable Mamba-based video autoregressive pretraining" (2025); Zihan Ding et al., "Prompt-driven agentic video editing system" (2025); Zhan Tong et al., "VideoMAE" (NeurIPS 2022); Adrien Bardes et al., "Revisiting feature prediction for learning visual representations from video" (V-JEPA, 2024); Albert Gu and Tri Dao, "Mamba: linear-time sequence modeling with selective state spaces" (2023); Kunchang Li et al., "VideoMamba" (ECCV 2024); Daniel Bolya et al., "Token merging: your ViT but faster" (ICLR 2023); Liang Chen et al., "An image is worth 1/2 tokens after layer 2" (FastV, ECCV 2024); Yanwei Li et al., "LLaMA-VID" (ECCV 2024); Enxin Song et al., "MovieChat" (CVPR 2024); Peng Wang et al., "Qwen2-VL" (2024), for M-RoPE and dynamic resolution; Bernal Jiménez Gutiérrez et al., "HippoRAG" (NeurIPS 2024); Rohit Girdhar et al., "ImageBind" (CVPR 2023); Kristen Grauman et al., "Ego4D" (CVPR 2022); Karttikeya Mangalam et al., "EgoSchema" (NeurIPS 2023 Datasets and Benchmarks); Jihan Yang et al., "Thinking in space" (VSI-Bench, CVPR 2025); Chaoyou Fu et al., "Video-MME" (2024); Haoning Wu et al., "LongVideoBench" (NeurIPS 2024 Datasets and Benchmarks); Jie Lei et al., "Detecting moments and highlights in videos via natural language queries" (QVHighlights and Moment-DETR, NeurIPS 2021). On serving costs: Zirui Liu et al., "KIVI: a tuning-free asymmetric 2bit quantization for KV cache" (ICML 2024); Woosuk Kwon et al., "Efficient memory management for large language model serving with PagedAttention" (SOSP 2023); Shangzhe Di et al., "Streaming video question-answering with in-context video KV-cache retrieval" (ReKV, ICLR 2025). On positions: Jianlin Su et al., "RoFormer" (2021); Xilin Wei et al., "VideoRoPE: what makes for good video rotary position embedding?" (ICML 2025); Qwen Team, "Qwen2.5-VL technical report" (2025) and "Qwen3-VL technical report" (arXiv:2511.21631, 2025; its timestamp and interleaved-M-RoPE design was read from the abstract, summaries and the `transformers` implementation); Jin Xu et al., "Qwen2.5-Omni technical report" (2025), for TMRoPE and time interleaving. On pretraining: Mido Assran et al., "V-JEPA 2: self-supervised video models enable understanding, prediction and planning" (arXiv:2506.09985, 2025; figures from the abstract). On selection and pruning: Jaime Carbonell and Jade Goldstein, "The use of MMR, diversity-based reranking" (SIGIR 1998); Alex Kulesza and Ben Taskar, "Determinantal point processes for machine learning" (2012); George Nemhauser, Laurence Wolsey and Marshall Fisher, "An analysis of approximations for maximizing submodular set functions" (1978); Qizhe Zhang et al., "[CLS] attention is all you need for training-free visual token pruning" (FasterVLM, arXiv:2412.01818, 2024); Zichen Wen et al., "Token pruning in multimodal large language models: are we solving the right problem?" (Findings of ACL 2025). On streaming: Guangxuan Xiao et al., "Efficient streaming language models with attention sinks" (StreamingLLM, ICLR 2024); Zhenyu Zhang et al., "H2O: heavy-hitter oracle for efficient generative inference" (NeurIPS 2023); Joya Chen et al., "VideoLLM-online: online video large language model for streaming video" (CVPR 2024); "StreamingVLM: real-time understanding for infinite video streams" (arXiv:2510.09608, 2025; ICLR 2026); Junbo Niu et al., "OVO-Bench" (CVPR 2025); E. S. Page, "Continuous inspection schemes" (1954) and Gary Lorden, "Procedures for reacting to a change in distribution" (1971), for CUSUM and its optimality. On long context: Peiyuan Zhang et al., "Long context transfer from language to vision" (LongVA, 2024); Yuanhan Zhang et al., "Video instruction tuning with synthetic data" (LLaVA-Video-178K, 2024). On grounding and RL: Mayu Otani et al., "Uncovering hidden challenges in query-based video moment retrieval" (BMVC 2020); Shuhuai Ren et al., "TimeChat" (CVPR 2024); Ye Wang et al., "Time-R1", first posted as "TimeZero" (arXiv:2503.13377, 2025); Kaituo Feng et al., "Video-R1: reinforcing video reasoning in MLLMs" (arXiv:2503.21776, 2025); Zhihong Shao et al., "DeepSeekMath" (2024), for GRPO. On egocentric and spatial tasks: Santhosh Kumar Ramakrishnan, Ziad Al-Halah and Kristen Grauman, "NaQ: leveraging narrations as queries to supervise episodic memory" (CVPR 2023); Yining Hong et al., "3D-LLM" (NeurIPS 2023); Jiangyong Huang et al., "An embodied generalist agent in 3D world" (LEO, ICML 2024); Ellis Brown et al., "Benchmark designers should 'train on the test set' to expose exploitable non-visual shortcuts" (arXiv:2511.04655, 2025; figures from the abstract). Chapters 16, 17, 19, 25, 26, 34, 36, 39, 42, 44, 85, 151, 152, 157, 158 and 160 develop related topics.
