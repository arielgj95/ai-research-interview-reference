# Long-video understanding with multimodal models: tokens, compression, memory, retrieval and spatial reasoning

Imagine searching an hour of workshop video for the moment a red tool was put away. Most frames are irrelevant. The few useful ones must show which tool was moved, where it ended up, and whether someone took it out again later. One system compresses the whole recording. Another retrieves a few clips. A third stores a running summary. All three can answer the question, but each can lose different evidence.

This chapter follows that hour of video through a model. We first count what it costs to read all of it. The cost is too high, so the rest of the chapter is about spending less without losing the answer: choosing frames, compressing them, remembering a stream, searching a long recording, and connecting events that are far apart. The last sections add sound and space, and then ask how to measure whether a system really used the video.

Three questions decide most designs. Is the question known before the video is processed, or does it come later? How precisely must the answer be located in time? Can the system go back to the original recording? Keep them in mind, because the best method changes with the answers.

Several recent research systems appear as examples: MARC and O-MARC for compression, OmniRetriever for search across sound, video and text, MAGIC-Video and Encode-Store-Retrieve for long memory, SpatialMem, ST-Think and X-LeBench for space and time, and VideoMAP for encoders. Results attributed to a project are the ones its authors report. We did not repeat them. The small experiments in the code blocks are ours, and they use artificial data. They show how a mechanism works, and not how large an effect is in a real product.

The next section explains the words and the few formulas that everything else uses. A reader who knows attention, key–value caches and contrastive encoders can start at "Why long video is hard".

```python
import math
import numpy as np
import torch
import torch.nn.functional as F
torch.set_num_threads(4)
```

## The vocabulary, with small numbers

### Frames, patches and tokens

A video is a list of still images called **frames**. A camera that records 30 frames per second produces $30\times60=1{,}800$ frames in one minute. Neighbouring frames are almost the same, so a model usually looks at only some of them. Keeping one frame per second, called **sampling** at 1 fps, leaves 60 frames for that minute.

A neural network does not read an image as one object. The image is cut into small squares called **patches**. Each patch, or a small group of patches, becomes a list of numbers called a **token** or an **embedding**. A **visual token** is therefore a vector that describes one piece of an image or a short piece of video. Text is also cut into tokens, usually pieces of words, and each has its own vector. A multimodal model can put both kinds in one sequence.

*By hand.* An image of 56 by 56 pixels with patches of 14 by 14 pixels has $56/14=4$ patches on each side, so $4\times4=16$ patches. If each block of 2 by 2 patches is joined into one token, $16/4=4$ tokens remain.

### Comparing two vectors

The **dot product** multiplies matching entries and adds the results. For $a=(1,0)$ and $b=(0.6,0.8)$ it is $1\times0.6+0\times0.8=0.6$. The **cosine similarity** divides the dot product by the lengths of the two vectors. Both vectors here have length 1, because $0.6^2+0.8^2=1$, so their cosine similarity is also $0.6$. It is 1 for vectors that point the same way, 0 for perpendicular vectors and $-1$ for opposite ones.

A **contrastive encoder** such as CLIP makes this comparison useful across images and text. It has one network for images and one for sentences. Training pushes the vector of an image toward the vector of its own caption and away from the captions of other images. Afterwards the sentence "a red hammer" can be compared directly with every frame. Chapter 26 explains this training.

### Attention

In **attention**, each token produces three vectors. Its **query** says what it is looking for. Its **key** says what it offers to others. Its **value** is the content it passes on. A token compares its query with all keys, turns the scores into weights that add to 1, and takes the weighted average of the values.

*By hand.* Let the query be $(1,0)$ and let two earlier tokens have the keys $(1,0)$ and $(0,1)$. The scores are 1 and 0. The **softmax** turns scores into weights: raise $e$ to each score, then divide by the sum. This gives $e^1/(e^1+e^0)=2.718/3.718=0.731$ and $0.269$. If the two values are the numbers 10 and 20, the result is $0.731\times10+0.269\times20=12.69$. The token that matched better contributed more. Real models first divide the scores by $\sqrt{d}$, where $d$ is the length of the key, so that long vectors do not give extreme scores.

A model performs attention several times in parallel with different learned queries, keys and values. Each copy is a **head**. In a language model, a token may look only at itself and at earlier tokens. This rule is called a **causal mask**.

### Generating an answer

A language model answers one token at a time. It first processes the whole prompt, here the video and the question. This step is called **prefill**. Then it produces the answer token by token, and this is **decode**.

The keys and values of old tokens do not change when a new token arrives. So the model saves them and computes only the query, key and value of the new token. The saved numbers form the **key–value cache**, or KV cache. It saves a great deal of repeated work, but it takes memory for every token of the video.

### Memory, work and speed

One **byte** has 8 bits. A number stored with 16 bits takes 2 bytes. Here a gigabyte, GB, means $10^9$ bytes and a terabyte, TB, means $10^{12}$ bytes.

Work is counted in **FLOPs**, floating-point operations. One multiplication followed by one addition counts as two. Multiplying a table of 1,000 by 1,000 weights by one vector needs a million multiply–adds, so 2 million FLOPs. A chip has two speed limits. One is how many FLOPs it can do each second. The other is its **memory bandwidth**, the number of bytes it can read from its memory each second. We will see that prefill meets the first limit and decode the second.

### Evidence, precision and recall

The part of the video that is needed to answer a question is its **evidence**. Suppose 10 frames of a recording show the evidence. A search returns 8 frames, and 6 of these are among the 10. **Precision** is the correct share of what was returned, $6/8=0.75$. **Recall** is the share of the evidence that was found, $6/10=0.60$. For long video, recall usually matters first. A model cannot use a frame it never received.

## Why long video is hard: the token budget

Now count a real case. Preprocessing resizes each frame to 448 by 448 pixels and cuts it into patches with a side of 14 pixels. There are $448/14=32$ patches along each side and $32^2=1{,}024$ patches in total. Joining blocks of 2 by 2 patches leaves $16\times16=256$ tokens. The model also joins two consecutive frames before it makes the tokens, so these 256 tokens describe a **frame group** of two frames. These steps follow the design of [Qwen2-VL, Section 2](https://arxiv.org/abs/2409.12191).

At one frame per second, an hour has 3,600 frames. They form 1,800 groups, and $1{,}800\times256=460{,}800$ visual tokens. A long novel has perhaps 200,000 words, so one hour of video at this modest rate is already longer than a long novel.

The cache comes next. Our example model has 28 layers. Each layer stores keys and values for four heads, with 128 numbers per head and 2 bytes per number. One token therefore needs

```math
\underbrace{2}_{\text{key and value}}\times\underbrace{28}_{\text{layers}}\times\underbrace{4}_{\text{heads}}\times\underbrace{128}_{\text{numbers}}\times\underbrace{2}_{\text{bytes}}=57{,}344\ \text{bytes}.
```

The hour needs $460{,}800\times57{,}344=26{,}424{,}115{,}200$ bytes, about 26.4 GB. Doubling the sampling rate doubles this. The weights of the model, the image encoder and the text need more memory on top.

Why only four heads? Many models let several query heads share one key–value head, which is called **grouped-query attention**. Our model has 28 query heads and only 4 key–value heads. Count the key–value heads when you compute the cache, or the answer will be seven times too large.

The code below does this count. It makes two choices explicit. If one frame is left over, it repeats that frame to fill the last group. If the image size does not fit the patch grid, it stops with an error, because silently cropping would change the input. When the sampler reports how many frames it kept, use that number and not duration times rate.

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

Three difficulties follow, and they organise the rest of the chapter.

First, the model cannot simply read everything. It has to sample frames, compress tokens or retrieve parts of the video, and each choice can throw away what the question needs. Better encoders and compression address this.

Second, the evidence is rare, and its place depends on the question. "What did I put in the drawer on Tuesday?" concerns a few seconds of a week. Search and memory address this.

Third, many questions connect distant moments: the order of two events, how a room changed, what someone said before doing something. Processing short clips one by one cannot answer them. Structured memory and reasoning address this.

### What prefill costs

Memory is one cost. Work is another. Let $P$ be the number of weights of the language model, $n$ the number of tokens in the prompt, $L$ the number of layers, $h$ the number of query heads and $d_h$ the size of a head.

Every token passes through every weight once, with one multiply–add each. That is $Pn$ multiply–adds, or $2Pn$ FLOPs. This part grows in proportion to the length of the video.

Attention also compares tokens in pairs. With a causal mask, token 1 sees one token, token 2 sees two, and so on. The number of pairs is $1+2+\dots+n\approx n^2/2$. For each pair and each layer, all heads together need $hd_h$ multiply–adds to compute the score, and $hd_h$ more to add up the values. So one layer needs $2\times\frac{n^2}{2}hd_h=n^2hd_h$ multiply–adds, and $L$ layers need $2Ln^2hd_h$ FLOPs. This part grows with the square of the length.

Divide the second cost by the first:

```math
\frac{\text{attention}}{\text{weights}}=\frac{2Ln^2hd_h}{2Pn}=\frac{Lhd_h}{P}\thinspace n .
```

*By hand.* Take a toy model with $P=100$ weights, $L=2$ layers and $hd_h=10$. For $n=5$ tokens the weights cost $2\times100\times5=1{,}000$ FLOPs and attention costs $2\times2\times25\times10=1{,}000$. The ratio is 1. With $n=10$ the weights cost 2,000 and attention 4,000. Twice the tokens gave twice the first cost and four times the second.

For the model above, $L=28$, $hd_h=3{,}584$ and $P=7.6\times10^9$. The two costs are equal at $n=7.6\times10^9/(28\times3{,}584)\approx76{,}000$ tokens. That is ten minutes of video. For shorter videos the weights dominate, and for longer ones attention does.

For ten minutes, each part costs about $1.2\times10^{15}$ FLOPs. For an hour, the weights cost $7.0\times10^{15}$ and attention $4.3\times10^{16}$. Assume that the chip really delivers $4\times10^{14}$ FLOPs per second, about 40 percent of the 16-bit peak of an NVIDIA H100. The hour then takes $5.0\times10^{16}/(4\times10^{14})\approx124$ seconds before the first word of the answer. Grouped-query attention does not help here. It makes the cache smaller, but every query head still looks at every token.

The image encoder adds its own work. A vision transformer with $0.6\times10^9$ weights reads 1,024 patches for each of 1,800 groups. This costs about $2\times0.6\times10^9\times1{,}024\times1{,}800\approx2.2\times10^{15}$ FLOPs, much less than the language model at this length.

### What decode costs

Decode behaves differently. To produce one token, the chip reads all $2P$ bytes of 16-bit weights and the whole cache. But it uses each weight for only one multiply–add, 2 FLOPs for 2 bytes. That is about 1 FLOP per byte. An H100 can perform about 300 FLOPs in the time it reads one byte. So the arithmetic units mostly wait for memory, and the time is set by the bandwidth $\beta$:

```math
\text{time per token}\ \ge\ \frac{2P+M}{\beta},
```

where $M$ is the size of the cache. For the hour of video this is $(15.2+26.4)\ \text{GB}/(3{,}350\ \text{GB/s})=12.4$ milliseconds. Most of this time goes to reading the video's cache, and not to reading the model.

What if two users ask about two different videos together? The weights are read once for both, but each cache is read separately. The step takes $(15.2+2\times26.4)/3{,}350=20.3$ milliseconds. The cache also limits how many users fit. On a device with 80 GB, $80-15.2=64.8$ GB remain, which is enough for two such videos and not for three.

Three engineering answers follow from these formulas: make the cache smaller, waste less of it, and use it again.

### Making the cache smaller: quantisation

**Quantisation** stores each number with fewer bits. With 2 bits there are only four possible levels. A simple method takes the smallest and the largest number of a group, places the levels evenly between them, and rounds every number to the nearest level.

For our hour, 8, 4 and 2 bits reduce the cache to 13.2, 6.6 and 3.3 GB. The time per token falls to 8.5, 6.5 and 5.5 milliseconds. It cannot fall below $15.2/3{,}350=4.5$ milliseconds, which is the time to read the weights.

The important choice is which numbers share a group. Take one key with the four entries $0.1,\ 0.3,\ -0.2,\ 8$. The last one is an **outlier**, much larger than the rest. With 2 bits, the levels run from $-0.2$ to 8 in steps of $8.2/3=2.73$: they are $-0.2,\ 2.53,\ 5.27,\ 8$. The first three entries all become $-0.2$. Their differences are lost.

Real keys often have such outliers, and they sit in the same position, called a **channel**, for nearly every token. So group by channel. The first channel over four tokens may contain $0.1,\ 0.3,\ -0.2,\ 0.2$. Now the levels run from $-0.2$ to $0.3$ in steps of $0.167$: $-0.2,\ -0.033,\ 0.133,\ 0.3$. The rounded values are $0.133,\ 0.3,\ -0.2,\ 0.133$, and no error is above $0.07$. The outlier channel gets its own group and hurts nobody else.

KIVI (Liu et al., ICML 2024) uses this observation. It quantises keys per channel and values per token. Values do not have the same outlier pattern, and one value can be quantised as soon as it arrives. A group of keys needs several tokens, so the newest tokens stay in full precision until a block is full.

Our experiment uses artificial keys with four outlier channels. It measures two errors. The first is the relative error of the attention output. The second is the **total variation distance** between the attention weights, half the sum of their absolute differences. At 4 bits, grouping keys per token gives errors of $0.276$ and $0.105$. Grouping per channel gives $0.111$ and $0.033$. At 2 bits the first method destroys the output, with an error of $3.79$, against $0.589$ per channel. Our outliers are exaggerated, and we keep no recent tokens in full precision. The experiment shows why the axis matters, and does not predict the quality of 2-bit storage in a real model.

### Wasting less: paging

A simple server reserves room for the longest possible request. If 1,000 tokens are reserved and a request uses 100, then 900 places are wasted. **PagedAttention** (Chapter 44) gives out memory in small blocks when they are needed. With blocks of 16 tokens, the request takes 7 blocks, which is 112 places, and only 12 are wasted. In the experiment, request lengths vary between 2,000 and 120,000 tokens. Reserving the maximum wastes 47 percent of the memory. Blocks waste 0.011 percent.

### Using it again: the second question

The largest saving comes from not reading the video twice. If a user asks a second question about the same video, the server can keep the video's cache and process only the new words. This is **prefix caching**, and it has a condition. The cache of a token depends on everything before it. So the video must come before the question in the prompt. If the question comes first, a new question changes the cache of every video token, and nothing can be reused. There is a real choice here: reading the video with the question in mind may help the model, but it makes the second question as expensive as the first.

If the cache does not fit on the GPU, it can move to the main memory of the computer and return later. At 64 GB per second, a common speed for a PCIe 5.0 connection with 16 lanes, 26.4 GB take about $0.4$ seconds. Computing them again takes 124 seconds. ReKV (Di et al., ICLR 2025) goes a step further for streaming video. It stores the cache in blocks and loads only those that look relevant to the question.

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

### Before transformers: recognising an action in a short clip

Interviewers often begin here, because these older models show clearly what video adds to images. Keep three tasks apart. **Action recognition** gives one label to a short clip that is already cut out: "opening a door". **Temporal action localisation** also has to find the start and the end in a long recording. **Spatio-temporal detection** adds a box around the person in each frame.

The simplest model classifies each frame and averages the answers. It works surprisingly often, because a swimming pool already suggests swimming. But it cannot tell opening a door from closing it. The two clips contain the same frames in the opposite order, and an average ignores order. Good test questions for a video model have this property.

**Two-stream networks** ([Simonyan and Zisserman, 2014](https://arxiv.org/abs/1406.2199)) add motion explicitly. One network sees a normal frame, which shows the objects and the place. A second network sees **optical flow**, which gives for each pixel its horizontal and vertical movement to the next frame (Chapter 50). Ten flow fields give $2\times10=20$ input channels. The two answers are averaged. Suppose the image network gives opening and closing the probabilities $0.6$ and $0.4$, and the flow network gives $0.1$ and $0.9$. The averages are $0.35$ and $0.65$, so motion corrects the answer. The weak point is cost: classical optical flow has to be computed before the network can start, and the short stack covers only a fraction of a second.

**Three-dimensional convolution** learns motion from the pixels. An image filter covers a small square, for example 3 by 3 pixels, so 9 weights per input channel. A 3D filter also covers three neighbouring frames, $3\times3\times3=27$ weights. How can a filter see motion? Let one pixel have the brightness $2,5,8$ in three frames. The time weights $-1,0,1$ give $-2+0+8=6$, a strong response to change. If the pixel stays at 5, they give 0. The price is three times as many weights, and work in every frame. Splitting the filter into a 2D filter in space and a 1D filter in time makes it cheaper.

3D networks need much video to train, and labelled images were easier to get. **I3D** ([Carreira and Zisserman, 2017](https://arxiv.org/abs/1705.07750)) therefore starts from a trained image network. It copies each 2D filter along $N$ frames and divides the weights by $N$. Why divide? Show the new filter a still video, the same image repeated. If the 2D filter gave 12, then with $N=3$ the 3D filter gives $12/3+12/3+12/3=12$. The new network begins with exactly the behaviour of the image network on still video and then learns motion. This step is called **inflation**.

**SlowFast** ([Feichtenhofer et al., 2019](https://arxiv.org/abs/1812.03982)) starts from the fact that what a thing *is* changes slowly and how it *moves* changes fast. A slow path sees few frames with many channels. A fast path sees, for example, eight times as many frames with one eighth of the channels. The fast path is light because the work of a convolution grows with the number of input channels times the number of output channels. Eight times the frames with one sixty-fourth of the work per frame is one eighth of the work. The paper reports about 20 percent of the total work for the fast path, because it also has connections and layers that this simple count leaves out.

All these networks see only a few seconds. A temporal filter of size 3 sees 3 frames, two layers see 5, and five layers see 11. A question about an hour needs something else. A common answer is a **hierarchy**: a frame encoder makes one vector per frame, a clip encoder combines the frames of a few seconds, and a third model reads the sequence of clip vectors. It is cheap, and the clip vectors can be stored for search. But each level has to decide what to keep before it knows the question. The same trade-off will return in compression and in memory.

Attention connects distant times in one layer, so most current systems use transformers. Convolution still has a place for short clips on small devices, where its built-in preference for nearby pixels and frames saves data and work.

### Turning video into tokens for a transformer

A vision transformer (Chapters 14 and 16) can process each frame alone. This keeps everything it learned from images, but no token has seen motion. A video transformer can instead cut the video into **tubelets**, small blocks that cover a patch in space and a few frames in time. Each token then already describes a little motion.

Next decide which tokens may look at each other. In **joint attention**, each token looks at all tokens of all frames. In **factorised attention**, a token first looks at its own frame and then at its own place in the other frames.

*Count the pairs by hand.* Let there be $N_s=2$ tokens per frame and $T=3$ frames, six tokens in total. Joint attention compares $6\times6=36$ pairs. Factorised attention compares $2\times2=4$ pairs in each of three frames, so 12, and then $3\times3=9$ pairs at each of two places, so 18. The total is 30. In general,

```math
\text{joint}=(TN_s)^2,\qquad \text{factorised}=TN_s^2+N_sT^2=TN_s(N_s+T).
```

Dividing gives the ratio $TN_s/(N_s+T)$. For the small case it is only $6/5=1.2$. With $N_s=256$ and $T=64$ it is $16{,}384/320\approx51$.

The saving has a price. Let a ball be at the left in frame 1 and at the right in frame 2. In factorised attention, the token at the right in frame 2 cannot look at the left in frame 1 directly. The information must take two steps through a token in between. Joint attention does it in one step.

Many video language models avoid this choice. They encode each frame, or each group of two frames, alone. The language model then relates all of them with its own attention. The quadratic cost has not disappeared. It has moved into the language model, where we counted it above.

### Telling the model where a token is: rotary positions

Attention compares contents. By itself it does not know which frame came first. **Rotary position embedding**, RoPE (Chapter 17), adds this by rotating queries and keys. Two consecutive entries of a vector are treated as an arrow in the plane. At position $m$ the arrow is turned by the angle $m\theta$.

*By hand.* Let the query and the key both be the arrow $(1,0)$ and let $\theta=0.5$ radians. The query at position 2 is turned by $1.0$ and the key at position 3 by $1.5$. The dot product of two arrows of length 1 is the cosine of the angle between them, $\cos(0.5)=0.878$. Now move both by 10 positions. The angles are $6.0$ and $6.5$, and the difference is still $0.5$. So the score depends on the distance between the tokens and not on where they are.

A vector of length $d$ has $d/2$ such pairs. Pair $i$ uses its own speed $\theta_i=b^{-2i/d}$, for $i=0,1,\dots,d/2-1$. The first pairs turn fast and the last ones very slowly, like the hands of a clock. The number $b$ is called the base. Write $R(m)$ for the matrix that turns all pairs at position $m$. Turning back is the transpose, $R(m)^\top=R(-m)$, and two turns add. Therefore

```math
(R(m)q)^\top R(n)k=q^\top R(-m)R(n)k=q^\top R(n-m)k ,
```

which says the same as the example for all pairs together.

A video token has three positions: time, height and width. **Multimodal RoPE**, M-RoPE, gives each token three indices $(t,h,w)$ and divides the pairs into three sections. One section turns with $t$, one with $h$ and one with $w$. The score then depends on the distance in time, in height and in width. The released Qwen2-VL and Qwen2.5-VL models have $d=128$, so 64 pairs, divided as 16 for time, 24 for height and 24 for width. The 16 for time are the fastest ones. We read this in the public implementation.

*An example of the indices.* A sequence has four words, then a video with three frame groups of 2 by 2 tokens, then two words.

| Tokens | $t$ | $h$ | $w$ |
|---|---|---|---|
| four words | 0, 1, 2, 3 | 0, 1, 2, 3 | 0, 1, 2, 3 |
| group 1, four tokens | 4 4 4 4 | 4 4 5 5 | 4 5 4 5 |
| group 2, four tokens | 6 6 6 6 | 4 4 5 5 | 4 5 4 5 |
| group 3, four tokens | 8 8 8 8 | 4 4 5 5 | 4 5 4 5 |
| two words | 9, 10 | 9, 10 | 9, 10 |

A word has the same number in all three columns. For pure text, M-RoPE is then exactly the ordinary RoPE that the language model learned with. All video indices start at 4, the next free number. Height and width count inside the grid. Time increases by 2 per group in this example, for a reason explained in a moment. The next word starts at one more than the largest index used, so at 9.

This also saves positions. The 12 video tokens used only the indices 4 to 8. A still image with a grid of 32 by 32 tokens moves the text position by 32 and not by 1,024. So a long input stays longer in the range the model saw in training.

### Time in seconds or time in frames

What should one step in time mean? If it means one frame group, its length depends on the sampling rate. A model trained at two frames per second and used at half a frame per second sees four times as much real time in each step. It will misjudge speeds and durations.

Qwen2.5-VL ties the index to seconds. In the public code, group $k$ gets the time index $\lfloor k\cdot r\cdot s\rfloor$. Here $s$ is the number of seconds in a group, $r$ is the number of index steps per second, and $\lfloor\cdot\rfloor$ rounds down. The released value is $r=2$, so one step always means half a second. In the table each group lasts one second, and the index grows by 2.

Compare the two rules for two moments that are 2 seconds apart, with one frame per group. At 1, 2 and 4 frames per second, counting groups gives a distance of 1, 2 and 4 steps. The rule in seconds gives 4 steps each time. This does not remove all problems. A three-hour video still produces indices and gaps that were never seen in training.

The alternative is to write the time as text before each frame, for example "<12.5 seconds>". This costs a few tokens per frame. But the model can read the time and copy it into its answer, and nothing depends on a rotation at a very large position. The weakness is that the model must learn arithmetic on written numbers to say how much time passed. The published implementation of Qwen3-VL uses such timestamps. It also mixes time, height and width over all speeds, instead of giving each a continuous section. (We checked the implementation. For the technical report itself we read the abstract and summaries.)

### Which speeds should represent time?

A clock hand returns to the same place after one turn. A watch without a date cannot distinguish 3 o'clock today from 3 o'clock tomorrow. A rotary pair has the same limit. With $\theta=0.5$, a gap of $2\pi/0.5=12.6$ steps looks like no gap at all. This confusion is called **temporal aliasing**.

Several speeds together reduce the problem, as an hour hand and a minute hand do. But if time receives only fast pairs, long gaps are still confused. To measure this, take a query and a key with equal content spread evenly over the 16 time pairs. Their score at gap $\Delta$ is the average cosine

```math
s(\Delta)=\frac1{16}\sum_{i}\cos(\theta_i\Delta).
```

A value of 1 means that the gap cannot be seen. For $b=10^6$ and $d=128$, the 16 fastest pairs have full turns of about 6 to 160 steps. The score is $0.92$ at a gap of 1 and $0.11$ at a gap of 10. But somewhere between 100 and 20,000 steps it rises to $0.62$ again. A frame far away can look closer than one that is 10 steps away.

The 16 slowest pairs have the opposite problem. Their score stays above $0.96$ up to 20,000 steps, so nothing returns falsely. But at a gap of 10 it is $1.0000$, so short distances are invisible. The model would have to guess the short-range order from the content.

VideoRoPE (Wei et al., ICML 2025) gives time the slow pairs and changes how the space and time indices are laid out. Its authors also built a test with repeating distractors, which are frames that recur at a regular distance. Mixing the axes, as Qwen3-VL does, gives time both fast and slow pairs. Whichever is used, test the model with repeated similar scenes, because this is where the fault appears.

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

### Learning from video without labels

Labelled video is expensive, and unlabelled video is not. **Self-supervised** training hides a part of the video and asks the network to predict it from the rest. Four families differ in what they predict.

**Masked video modelling**, as in VideoMAE (Tong et al., 2022), hides about 90 percent of the tubelets and predicts their pixels. **Feature prediction**, as in V-JEPA (Bardes et al., 2024), predicts a learned description of the hidden parts and not their pixels. **Autoregressive** training predicts the next frame from the earlier ones. **Contrastive video–text** training brings a clip and its caption or transcript together. We look at the first two more closely, because they contain ideas that interviewers ask about.

**Why the shape of the mask matters.** A prediction task teaches something only if it has no shortcut. Video has an easy one: copying. If a patch is hidden in frame 5 but visible in frame 6, the network can copy it. It needs to understand nothing.

How often is this possible? Hide each patch independently with probability $\rho$. A hidden patch cannot be copied only if the same place is hidden in all other time slots. With $T'$ slots there are $T'-1$ others, and all are hidden with probability $\rho^{T'-1}$. So a copy exists with probability $1-\rho^{T'-1}$. For three slots and $\rho=0.9$ this is $1-0.81=0.19$. For eight slots, 16 frames in groups of two, it is $0.52$ at $\rho=0.9$ and still $0.30$ at $\rho=0.95$.

**Tube masking** hides the same places in every frame. Then no copy exists. Our experiment makes a texture that drifts slowly, hides 90 percent and fills each hidden patch with the nearest visible copy, or with the frame average if there is none. An error of 1 means no better than the average. The copying rule reaches $0.63$ with independent masks and $1.06$ with tubes. So with independent masks a rule without any understanding already solves part of the task.

Hiding much also saves work, because the encoder reads only the visible tenth of the tokens. The work in the weights falls ten times, and the work in attention a hundred times.

**Predicting features.** V-JEPA uses three networks. The context encoder $E$ reads the visible tokens $`x_{\mathrm{vis}}`$. The target encoder $\bar E$ reads the whole video $x$. The predictor $Q$ receives the output of $E$ and the hidden places $m$, and must predict what $\bar E$ says there:

```math
\text{loss}=\left\Vert Q\left(E(x_{\text{vis}}),m\right)-\text{stop}\left(\bar E(x)\right)_m\right\Vert_1 .
```

The double bars with index 1 mean the sum of the absolute differences. The word "stop" means that no gradient flows into the target. After each step the weights of the target move a little toward those of the context encoder: new target $=0.99\times$ old target $+\ 0.01\times$ context, for example.

There is a trap. If both encoders always output the same constant, the loss is zero and nothing has been learned. This is **collapse**. The separate predictor, the stopped gradient and the slow target prevent it in practice. Chapter 25 discusses why; complete proofs exist only for simplified models.

Why predict features and not pixels? Think of a tree in the wind. No model can predict every leaf, but a pixel loss punishes it for each one. A feature can say "tree, moving" and ignore the leaves. V-JEPA 2 (Assran et al., 2025) used over a million hours of video and images. Its authors then trained a predictor that also receives actions, on less than 62 hours of robot video, and used it for planning. These figures come from the paper's abstract.

**What each family tends to learn.** Pixel prediction gives good features after **fine-tuning**, when all weights are trained further for the new task. Its features are weaker when they are kept **frozen** and only a small classifier is trained on top. Feature prediction is stronger in the frozen test, especially for tasks about motion, according to its authors. Video–text training allows search by words at once, but learns only what captions mention, and captions name objects far more often than movements. Autoregressive training fits streaming, because it never looks into the future. Since the order of the methods can change between the frozen and the fine-tuned test, ask which one was used before you accept that one objective is better.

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

### Encoders with a running state

Attention compares all pairs. A **state-space model** such as Mamba (Chapter 19) reads the sequence once and keeps a summary of fixed size, the state. In its simplest form the state is one number:

```math
h_t=a_th_{t-1}+u_t .
```

Here $u_t$ is the new input and $a_t$ says how much of the old state to keep. In Mamba, $a_t$ depends on the input, so the model can decide to remember or to forget.

*By hand.* Let $a_t=0.5$ and let the inputs be $4,2,1$. The states are $4$, then $0.5\times4+2=4$, then $0.5\times4+1=3$. Written out, the last state is $0.25\times4+0.5\times2+1=3$. Each older input has been multiplied by all the later factors.

It seems that step 3 has to wait for step 2, which would be slow on a GPU. But two steps can be combined into one step of the same form. If step 1 is "multiply by $a_1$, add $u_1$" and step 2 is "multiply by $a_2$, add $u_2$", both together are "multiply by $a_1a_2$, add $a_2u_1+u_2$". So neighbouring steps can be combined in pairs, then pairs of pairs, all in parallel. This is a **parallel scan**. The code checks that it gives the same states as the simple loop.

The cost is proportional to the length $\ell$ of the sequence. For a layer of width 1,024 with 16 state numbers per channel, attention needs about $\ell/4$ times as many FLOPs as the scan needs state updates. That is a factor of about 1,000 at 4,096 tokens and about 260,000 at a million. One state update costs a few FLOPs, so the real advantage is several times smaller, and the ordinary weight matrices, which both designs have, are not counted.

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

The fixed state is also the weakness. Everything seen so far must fit into it, so an exact detail from long ago may be gone. Attention can still look it up. Images add a second problem: they have no natural reading order. Reading row by row puts two patches that touch vertically far apart in the sequence. Video models therefore scan in several directions.

**Hybrid** encoders use mostly state-space layers and add an attention layer from time to time. VideoMAP (Liu et al., 2025) uses four Mamba blocks for each transformer block and learns by predicting the next frame. Its authors report that this objective mattered most, and that the masking ratio mattered little. When you compare two encoders, use the same training data and the same amount of computation. Also state the sequence length, because for short inputs the advantage of the scan is small.

## The video language model and where its tokens go

We can now assemble the full model. An **encoder** turns frames into visual tokens. A **connector** changes these vectors so that they fit the language model. It can be a small network, a **resampler** in which a few learned queries collect the information, or an extra attention layer (Chapter 158). A **language model** then reads visual and text tokens and writes the answer.

Training usually goes in stages. First only the connector learns, on images and videos with captions, while the large parts stay fixed. Then the model learns to follow instructions and answer questions about video. A third stage may use reinforcement learning with answers that can be checked, such as multiple choice, times or counts. An **omni** model adds an audio encoder and mixes the sound tokens with the visual tokens in time order.

The token count is a product: number of frames times tokens per frame. So there are only a few ways to reduce it.

Take fewer frames. Regular sampling is simple, but misses short events. Adaptive sampling takes more frames where the picture changes.

Use smaller images. Halving both sides of the image divides the tokens by four, but small text and small objects may disappear.

Join tokens inside a frame, or across frames where nothing moves. This is compression, and it has its own section.

Show only the parts that matter for the question. This is retrieval, and it has the largest effect on very long video.

The next sections take them in this order.

## Choosing frames: relevance, diversity and coverage

### What regular sampling misses

Suppose we may show the model $k$ frames of a video with length $T$ seconds. **Uniform sampling** spaces them evenly, $T/k$ seconds apart. An event that lasts $\delta$ seconds and starts at a random time is seen with probability

```math
\min\left(1,\frac{\delta}{T/k}\right)=\min\left(1,\frac{k\delta}{T}\right).
```

For an 8-second event in an hour and 64 frames, the spacing is $56.25$ seconds and the probability is $8/56.25=0.14$. If a question needs two such events at independent places, the probability is about $0.14^2=0.02$.

### Relevance alone repeats itself

If the question is known, use it. Compute the similarity $r_i$ between frame $i$ and the question with a contrastive encoder and keep the $k$ highest. This is **query-aware selection**, or top-$`k`$ selection.

Its typical fault is repetition. The most similar frames often come from the same second. Say the question is "Did the cook add salt before the pasta?" The ten best frames may all show pasta. The salt frame matches a little less well and is never chosen. So a good selection must be relevant and also varied. There are three common ways to say this in a formula.

### Maximal marginal relevance

**Maximal marginal relevance**, MMR (Carbonell and Goldstein, 1998), picks one frame at a time. Each candidate gets a bonus for relevance and a penalty for being like a frame that is already in the set $S$:

```math
\text{score}(i)=\lambda r_i-(1-\lambda)\max_{j\in S}\text{sim}(i,j).
```

The number $\lambda$ between 0 and 1 sets the balance.

*By hand.* Three frames have relevance $0.90$ (A, pasta), $0.88$ (B, pasta again) and $0.60$ (C, salt). The similarity of A and B is $0.95$, and that of A and C is $0.20$. Use $\lambda=0.5$. A is chosen first. Then B scores $0.5\times0.88-0.5\times0.95=-0.035$, and C scores $0.5\times0.60-0.5\times0.20=0.20$. C wins. Relevance alone would have taken B.

### A determinant that measures variety

A **determinantal point process**, DPP, scores a whole set. Give frame $i$ a quality $q_i$, for example its relevance. Build a table with the entries $L_{ij}=q_i\thinspace\text{sim}(i,j)\thinspace q_j$ for the chosen frames. The score is its determinant. For two frames, each with similarity 1 to itself, the table is

```math
L=\begin{pmatrix}q_1^2&q_1q_2s\\ q_1q_2s&q_2^2\end{pmatrix},\qquad \det L=q_1^2q_2^2-q_1^2q_2^2s^2=(q_1q_2)^2(1-s^2),
```

where $s$ is the similarity of the two. The first factor rewards quality. The second is 0 for identical frames and 1 for unrelated ones. For A and B the score is $(0.90\times0.88)^2(1-0.95^2)=0.061$. For A and C it is $(0.90\times0.60)^2(1-0.20^2)=0.280$. Again A and C win. Geometrically, the determinant is the squared volume spanned by the frame vectors, and nearly parallel vectors span almost no volume. For larger sets the best choice is found approximately, by adding one frame at a time.

### Coverage

The third idea asks a different question: is every important frame of the video well represented by some chosen frame? The **facility location** function adds this up:

```math
f(S)=\sum_{i}w_i\max_{j\in S}\text{sim}(i,j).
```

The sum runs over all frames of the video, and $w_i$ says how relevant frame $i$ is. The name comes from planning: customers $i$ each use their nearest facility $j$.

*By hand.* Let all weights be 1. Frames A and B are $0.9$ similar, and both are $0.1$ similar to C. Choosing A gives $1+0.9+0.1=2.0$. Adding B raises the sum to $1+1+0.1=2.1$, a gain of $0.1$. Adding C instead gives $1+0.9+1=2.9$, a gain of $0.9$.

Two properties hold for this function when similarities and weights are not negative. It is **monotone**: adding a frame never lowers it. And it has **diminishing returns**: a frame adds less to a larger set. C adds $1.2$ to the empty set but only $0.9$ once A is chosen. The second property is called **submodularity**.

Checking all sets of 32 frames is impossible. The **greedy** method adds the frame with the largest gain at each step. For monotone submodular functions with $f(\varnothing)=0$, it always reaches at least $1-1/e\approx0.632$ of the best possible value (Nemhauser, Wolsey and Fisher, 1978). Here is why.

Let $O$ be the best set of $k$ frames and $S_t$ the greedy set after $t$ steps. Call the missing value $D_t=f(O)-f(S_t)$. Add all frames of $O$ to $S_t$, one after another. The result contains $O$, so by monotonicity its value is at least $f(O)$. The total gain is therefore at least $D_t$. Because of diminishing returns, each of the $k$ frames gains no more than it would if it were added directly to $S_t$. So at least one of them has a direct gain of $D_t/k$ or more. Greedy takes the best frame, so it gains at least this much:

```math
D_{t+1}\le D_t-\frac{D_t}{k}=\left(1-\frac1k\right)D_t .
```

After $k$ steps the missing value is at most $(1-1/k)^kf(O)$. For $k=2$ this is $f(O)/4$, so greedy reaches at least 75 percent. For large $k$ the factor grows toward $1/e\approx0.368$, and it never exceeds it.

### What the experiment shows

On 200 small random problems where we can check every set, greedy never fell below $0.938$ of the best. The guarantee describes the worst possible case, and typical cases are much better.

The second experiment simulates a 30-minute video with two pieces of evidence. One matches the question strongly and the other weakly. We count how often both are selected.

| Method | 8 frames | 32 frames |
|---|---|---|
| uniform | 0.00 | 0.02 |
| highest relevance | 0.19 | 0.46 |
| MMR | 0.40 | 0.87 |
| relevance-weighted coverage | 0.20 | 0.84 |

Variety matters when the answer needs two moments. The last row is also instructive. With 8 frames, coverage is no better than plain relevance. The strongly matching event has the large weights, so the method spends its few frames there. The weights decide as much as the formula does.

All these methods depend on the relevance score, and the score has limits. A contrastive encoder matches the things that a question names, and often misses its logic. "What happened before the alarm?" is most similar to frames of the alarm. The system must first translate the question into a plan: find the alarm, then take the minute before it. The same holds for "how many times" and "which one was not used". So measure the selection separately. Mark the evidence in some test videos and report how often it was selected at each budget, before you look at the answers.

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

### Practice: an event shorter than the gap between frames

A half-second action answers the question. The sampler keeps one frame every two seconds. If the action starts at a random moment, a frame falls inside it with probability $0.5/2=1/4$. This is only the probability of *having* the evidence. The model may still fail to recognise it. A sampler that uses the question may find common actions more often and still miss an unusual one. So mark the correct intervals in a test set and measure two things: how often a frame falls inside, and how often the answer is right when it does. Compare regular sampling, selection by the question, and a mixture, with the same number of frames.

### Practice: an odd number of frames and two pieces of evidence

A workshop video is sampled at 0, 2, 4, 6 and 8 seconds. A tool goes into a drawer from 2.8 to 3.2 seconds. The drawer is closed at 4 seconds and still closed at 6. At 8 seconds a different red tool appears. The question is: "What was put into the drawer, and was the drawer closed afterwards?" A complete answer needs one frame that shows the tool going in, and one later frame that shows the drawer. How many tokens are there, and how do you score the result?

*Count first.* Five frames give two pairs and one frame left over. The left-over frame is repeated, so there are three groups and $3\times256=768$ tokens. Their cache takes $768\times57{,}344=44{,}040{,}192$ bytes, about 44 MB. The repeated frame costs space and shows nothing new. If the system drops the fifth frame instead, 512 tokens remain, and whatever appears only in the last frame is lost.

*Then look for the evidence.* No sampled time lies between 2.8 and 3.2. The frames at 4 and 6 seconds show the closed drawer, which is one of the two pieces. Seeing it twice does not replace the other. So the evidence is not complete, and the score for complete evidence is 0. The red tool at 8 seconds is a distractor, and a model may well name it.

*Then decide what to repair.* If the original video is available, the system can ask for a frame at 3.0 seconds and one at 4. Give the model exactly these. If it still names the wrong tool, the fault lies in recognition and not in sampling. Report separately the answers that were right although the evidence was missing. They are guesses.

## Compressing visual tokens

### Merging similar tokens

**Token merging**, ToMe (Bolya et al., 2023), joins tokens that look alike, inside a transformer that is already trained. In each round it splits the tokens into two sets, takes the most similar partner in the second set for each token in the first, and merges the $r$ best pairs.

A merged token is an average. But an average of what? Suppose one token stands for a single patch and has the value 2, and another already stands for three patches and has the value 6. The plain average would be 4 and would forget that the second one represents more. ToMe weights by **size**: $(1\times2+3\times6)/4=5$, with the new size 4. The sum of size times value is 20 before and after. This sum is all that is preserved. The two original values cannot be recovered.

The size also has to enter attention. A token that stands for $s$ equal patches should receive the attention that $s$ separate tokens would have received. Since $s\thinspace e^{x}=e^{x+\log s}$, it is enough to add $\log s$ to its score. This is called **proportional attention**. For example, two tokens with equal scores and sizes 1 and 3 get the weights $1/4$ and $3/4$.

**Pruning** removes tokens instead of merging them. FastV (Chen et al., 2024) removes visual tokens that receive little attention after the first few layers of the language model. Other methods remove tokens that hardly differ from the same place in the previous frame.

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

These methods need no training, so they can be tried on any model in an afternoon. The danger is in the rule. Similarity and attention are not the same as importance for the question. A small label on a machine, or a light that blinks once, looks like its surroundings and is merged away.

### Why pruning by attention keeps the end of the video

Pruning by attention assumes that attention means relevance. It also contains position. Split a query and a key into a changing part, the content $c$, and a constant part, the mean $\mu$ over all tokens: $q=c_q+\mu_q$ and $k=c_k+\mu_k$. In trained models these means are not zero. The rotary score at distance $\Delta$ is $q^\top R(\Delta)k$. Multiplying out gives four terms:

```math
c_q^\top R(\Delta)c_k+c_q^\top R(\Delta)\mu_k+\mu_q^\top R(\Delta)c_k+\mu_q^\top R(\Delta)\mu_k .
```

The first term compares contents, which is what we want. The last one contains no content. It is the same for every token at distance $\Delta$. If the two means are equal and have length 1 in each rotary pair, it is $\sum_i\cos(\theta_i\Delta)$.

*By hand.* Use three pairs with the speeds $1$, $0.1$ and $0.01$. At distance 0 the sum is 3. At distance 1 it is $0.540+0.995+1.000=2.54$. At distance 10 it is $-0.839+0.540+0.995=0.70$. A token far away has a lower score although its content was never considered.

In the prompt, the question comes after the video. The last frames are nearest to the question, so they get this bonus. A rule that keeps the highest scores keeps the end of the video.

Our experiment hides one piece of evidence in a random frame out of 32, gives the query a matching content and keeps a quarter of the tokens.

| Rule | kept overall | evidence in first 8 frames | evidence in last 8 frames |
|---|---|---|---|
| highest attention | 0.36 | 0.14 | 0.74 |
| uniform pooling | 0.21 | 0.24 | 0.20 |
| random | 0.22 | 0.25 | 0.20 |

Attention is best on average and worst for early evidence. An average over questions would hide this. The authors of FasterVLM (Zhang et al., 2024) reported the same shift in real models. They score tokens with the image encoder, before any text is read. Wen et al. (Findings of ACL 2025) found that several attention-based methods do worse than random or pooled selection, which spread their tokens over the image. (We read the abstracts and summaries of these two papers.)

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

### Two details that are easy to get wrong

**Fewer FLOPs can take more time.** Fast attention programs never write out the full table of scores. A pruning method that needs this table must use a slower program or compute the scores again. So measure seconds and memory, and not only the number of kept tokens.

**Survivors need the right position.** When tokens are removed inside the language model, each remaining token keeps its original position, and the gaps do no harm. When tokens are merged before the language model, the new token needs one position. Take the average weighted by size. A token of size 1 at time 4 and one of size 3 at time 8 give $(4+24)/4=7$. Rotary angles are continuous, so fractional positions are allowed too. The mistake is to renumber the survivors $0,1,2,\dots$. Then a frame from minute 5 and one from minute 50 become neighbours, and every judgement about time is wrong.

### Learning to compress

A model can also be trained to work with fewer tokens. LLaMA-VID (Li et al., 2024) represents each frame by two tokens. One collects what matters for the text and the other what the frame contains. MovieChat (Song et al., 2024) joins similar neighbouring frames in a memory while the video plays. In **distillation**, a teacher reads all tokens, and a student with compressed input learns to give the same answers.

MARC (Wu et al., ICLR 2026) combines search and compression. A retriever first picks the clips. Then the student is trained with a form of GRPO, a reinforcement-learning method explained below, while a teacher with all tokens guides it. The authors report results close to a 64-frame baseline on six benchmarks with 95 percent fewer visual tokens, 72 percent less GPU memory and about 24 percent less delay. O-MARC extends this to sound and video. One version needs no training: it keeps a small visual memory and some audio anchors, and gives more audio tokens where the visual memory needs them. In the trained version a full-token answer teaches a compressed one. The authors report slightly better results than with all tokens, with about a third less delay and memory, after training on about 3,000 examples. They also release a benchmark of user videos whose questions need both sound and picture.

Why use reinforcement learning, and not simply copy the teacher? Copying the teacher's words also copies its style, and some of its reasoning may rely on details that the student cannot see. A reward for the correct answer lets the student find its own way from the compressed input.

The comparison has to be fair. If the compressed model received extra training, give the same training to the model with all tokens. Otherwise you cannot know whether compression or training caused the result. Ask also for several training runs, for other benchmarks, and for the time of the whole system including the search.

## Streaming video models

So far the whole video was available before the question. A **streaming** model receives frames all the time, from a camera, a broadcast or a robot. Someone may ask a question at any moment, and the model may have to speak on its own: "Tell me when the pasta boils." Four things become harder. The stream grows without end, but memory does not. Positions must stay in the range the model knows. The model must decide when to speak. And it must be trained in the way it will be used.

### What a limited memory must lose

Suppose the cache can hold $B$ tokens and $N$ have arrived, with $N$ much larger than $B$. A question needs one past token, and every token is equally likely. The system does not know the question in advance and stores tokens exactly. Then the needed token is still there with probability at most $B/N$. With $B=500$ and $N=5{,}000$ that is 10 percent. No clever rule changes this number. A rule can only choose *which* tokens survive, and it helps if some tokens are more likely to be needed than others.

A **sliding window** keeps the newest $B$ tokens. It remembers the recent past perfectly and nothing older.

**Reservoir sampling** keeps a random sample of the whole past in which every token has the same chance. It works without knowing how long the stream will be. Fill the memory with the first $B$ items. When item $t$ arrives, accept it with probability $B/t$, and if it is accepted, throw out a random stored item. Check it for $B=1$. Item 2 replaces item 1 with probability $1/2$. Item 3 enters with probability $1/3$, so the stored item survives with probability $2/3$. Items 1 and 2 are then each present with probability $\frac12\times\frac23=\frac13$, the same as item 3.

**Heavy-hitter** rules such as H2O (Zhang et al., NeurIPS 2023) keep the tokens that received most attention so far. This works if later questions resemble earlier ones. It works poorly for the first question about something new.

**Consolidation** gives up exactness. Old tokens are joined into summary tokens, so more of the past is represented, but less precisely. How many can be joined? Add $g$ random keys of length 1 with $d$ entries each. A query that equals one of them gets the score 1 from it. The other $g-1$ keys add random noise with a typical size of $\sqrt{(g-1)/d}$. For $d=64$ this is $0.33$ with $g=8$ and $0.59$ with $g=23$. The more tokens share a slot, the harder it is to see that the right one is there.

**Offloading** keeps everything in slower memory and loads parts when a question arrives, as ReKV does. The limit $B/N$ no longer applies, but loading takes time and the search may choose the wrong part.

The experiment streams 6,000 random keys, keeps 512 entries, and asks for 400 random past tokens with a noisy version of their key.

| Rule | younger than 256 | older |
|---|---|---|
| sliding window | 1.00 | 0.00 |
| heavy hitters | 1.00 | 0.04 |
| reservoir plus window | 1.00 | 0.03 |
| groups of 8 (974 entries) | 1.00 | 0.27 |
| groups of 23 (505 entries) | 1.00 | 0.07 |

The third row fits the theory: 256 random places for 5,744 older tokens give $0.045$. The questions of the heavy-hitter test were unrelated to earlier ones, so its rule could not help. For the last two rows, a success means only that the right *group* was found. The system must still open the original frames of that group to see the answer. This two-step design, a rough index and then the original, returns in every memory system below.

### Attention sinks

StreamingLLM (Xiao et al., ICLR 2024) made a surprising observation. Removing the first few tokens of a text makes the model fail, although these tokens say almost nothing. The reason is the softmax. Its weights must add to 1, so a head that finds nothing useful must still put its weight somewhere. Models learn to put it on the first tokens, which are called **attention sinks** (Chapter 16). If these tokens disappear, the weight falls on others and disturbs them.

The cure is to keep about four sink tokens and a sliding window. In our experiment this remembers exactly what the window remembers. Sinks keep the computation stable. They are not a memory.

StreamingLLM also numbers positions by the place *in the cache* and not in the stream. The largest distance then never exceeds the cache length, however long the stream runs. A video model that uses real time for its positions must decide what time means here: seconds since the start, which grow without limit, or seconds inside the window.

**StreamingVLM** (2025) combines these parts. It keeps sink tokens, a short window of recent video and a longer window of recent text. So its spoken commentary stays coherent while old frames are dropped. For training it uses short overlapping pieces with full attention, which imitate what the model will see in use. The authors report up to 8 frames per second on one H100, and that their model won 66 percent of comparisons with GPT-4o mini on their own commentary benchmark.

### When to speak

An assistant that watches a pot must decide at each frame whether to say something. VideoLLM-online (Chen et al., CVPR 2024) trains this directly. At each frame the model learns either to output a token that means "stay silent" or to begin an answer. The authors report more than 10 frames per second for a model with 7 billion weights on an A100.

There is a classical way to see what any such model has to balance. Let $x_t$ be a measurement from frame $t$, for example how much steam it shows. Before the event it follows a distribution $p_0$ and after the event $p_1$. The **log-likelihood ratio** $\log\frac{p_1(x_t)}{p_0(x_t)}$ is positive if the frame looks more like "after", and negative otherwise. The **CUSUM** rule (Page, 1954) adds these numbers and never lets the sum fall below zero:

```math
S_t=\max\left(0,\ S_{t-1}+\log\frac{p_1(x_t)}{p_0(x_t)}\right),\qquad \text{speak when }S_t>h .
```

*By hand.* Let $x_t$ be normal with standard deviation 1, mean 0 before and mean $0.5$ after. The logarithm of the normal density is $-\frac12(x-\text{mean})^2$ plus a constant. So the ratio is

```math
-\frac12(x-0.5)^2+\frac12x^2=0.5x-0.125 .
```

The measurements $-0.25,\ 1.25,\ 0.25,\ 2.25,\ 1.25$ give the steps $-0.25,\ 0.5,\ 0,\ 1,\ 0.5$. The sum goes $0,\ 0.5,\ 0.5,\ 1.5,\ 2.0$. The first step would make it negative, so it stays at 0. With the threshold $h=1.2$ the assistant speaks at the fourth frame. With $h=0.4$ it would have spoken at the second.

After the event, the average step is $0.5\times0.5-0.125=0.125$. This is the **Kullback–Leibler divergence** $D$ between $p_1$ and $p_0$, a measure of how easily one frame tells the two apart. The sum has to climb to $h$, so the delay is about $h/D$, here 8 frames for each unit of $h$. The time between false alarms, in contrast, grows exponentially with $h$. Lorden (1971) showed that for rare false alarms no rule does essentially better: if false alarms may come once in $\gamma$ frames on average, the worst average delay is about $\log\gamma/D$.

The experiment uses these two distributions.

| Threshold | false alarms per 1,000 quiet frames | average delay in frames |
|---|---|---|
| 2 | 13.04 | 10.3 |
| 4 | 1.44 | 25.6 |
| 6 | 0.12 | 39.4 |
| 8 | 0.04 | 55.4 |

The delay grows by about $7.5$ frames per unit, close to the predicted 8, while false alarms fall very quickly at first. The last value rests on only a handful of alarms, so it is rough.

So a late answer is not always a slow computer. Part of the delay is the time needed to be sure enough. A trained response head also has a threshold, even if nobody chose it. Better evidence per frame, such as the sound of boiling, raises $D$ and improves both sides. Always report early answers and delays together. OVO-Bench (Niu et al., CVPR 2025) follows this idea. Its questions about 644 videos ask about the past, about the present moment, and about events the model has to wait for.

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

## Training on long video

A model that has only seen short inputs may fail on long ones even if they fit in memory. Three things help.

The first is **context extension** of the language model. The rotary speeds are adjusted so that larger positions stay in a known range, and training continues on long texts (Chapter 17).

The second is transfer from text. LongVA (Zhang et al., 2024) extended a language model to 224,000 tokens with text only. Then it was trained on images, and never on long video. It could still find a frame hidden among about 2,000 others. The authors conclude that the ability to use a long context lies mostly in the language model. The result supports this idea but does not prove it.

The third is long video with good questions, which is rare. Much of the available data is made by models: one model describes clips, and a language model writes questions about the descriptions, as in LLaVA-Video-178K (2024). Two problems follow. Errors in the descriptions become wrong answers in the training data. And every question can be answered from the descriptions, so the model never practises looking for what a description would omit.

Memory is the practical limit. To compute gradients, training must keep intermediate results. For a million tokens with 3,584 numbers of 2 bytes, one such table needs 7.2 GB. **Activation checkpointing** keeps only the input of each layer and computes the rest again when it is needed. With 28 layers this still takes $28\times7.2\approx200$ GB. So the sequence is divided over several GPUs. Chapter 42 derives the two main methods. In **ring attention**, each GPU holds a part of the sequence, and the keys and values travel around a ring until every part has seen the others. In **Ulysses**, the GPUs exchange data so that each one computes complete attention for some of the heads. The number of heads limits how many GPUs can share the work. In our model only four key–value heads exist, so beyond four GPUs they have to be copied.

Video adds an imbalance that text does not have. The image encoder works per frame, and the language model per sequence. If one GPU has many frames and another has only text, one waits for the other. LongVILA (2024) describes a system that divides both kinds of work.

## Temporal grounding: finding when it happened

"When does the person pour the milk?" asks for an interval of time. This task is called **temporal grounding** or **moment retrieval**. It is also how a system can cite its evidence.

### Scoring an interval

Let the prediction be the interval from $s_p$ to $e_p$ and the correct answer the interval from $s_g$ to $e_g$. The **temporal intersection over union**, tIoU, divides the time they share by the time covered by at least one of them. The shared time runs from the later start to the earlier end:

```math
\text{shared}=\max\left(0,\ \min(e_p,e_g)-\max(s_p,s_g)\right),\qquad \text{tIoU}=\frac{\text{shared}}{(e_p-s_p)+(e_g-s_g)-\text{shared}} .
```

*By hand.* Predict 10 to 20 seconds when the answer is 15 to 25. The shared time is $20-15=5$, the covered time is $10+10-5=15$, and $\text{tIoU}=1/3$. If the prediction is 0 to 10, nothing is shared and the score is 0.

Benchmarks usually report **R1@0.5**: the share of questions for which the first prediction has a tIoU of at least $0.5$. If a question may have several correct moments, they report average precision over several thresholds. For highlights, HIT@1 asks whether the best-scored clip is really a highlight.

Plain tIoU has a fault as a training signal. Let the answer be 15 to 20. The predictions 0 to 10 and 5 to 15 both get 0, although the second is closer. **Generalised IoU** subtracts a penalty for the empty space between the intervals. Let $H$ be the smallest interval that contains both, and $U$ the covered time:

```math
\text{gIoU}=\text{IoU}-\frac{|H|-U}{|H|} .
```

For 0 to 10, $|H|=20$ and $U=15$, so the score is $0-5/20=-0.25$. For 5 to 15, $|H|=15$ and $U=15$, so it is 0. The closer guess now scores better.

### Three ways to predict it

**As detection.** Moment-DETR (Lei et al., NeurIPS 2021) treats moments like objects on a line. A transformer reads the clips and the question and outputs a fixed number of candidate intervals. During training each correct interval must be assigned to one candidate. The **Hungarian algorithm** finds the assignment with the smallest total cost. Suppose candidate 1 costs $0.2$ for answer A and $0.9$ for B, and candidate 2 costs $0.1$ and $0.3$. Taking the smallest number first gives candidate 2 to A, then candidate 1 to B, in total $1.0$. The best assignment is 1 to A and 2 to B, in total $0.5$. The assigned pairs are then trained with the distance of their boundaries and the gIoU.

**As text.** A language model can write "from 12.5 to 18.0 seconds". It must first know the time of each frame, through written timestamps or time positions. It can also use special time tokens, each standing for a part of the video, as Vid2Seq does. Or it can give frame numbers, which mean nothing without the sampling rate. A typical error is a time that sounds plausible and is invented. If the model never received timestamps, it can do nothing else.

**As a number.** A small extra network can predict start and end from the hidden states. This gives exact numbers, but it no longer works like ordinary text generation. TimeChat (Ren et al., CVPR 2024) improves the input side: it binds the timestamp to the features of each frame.

### Rewarding a good interval

A model can also learn grounding by trial and reward. **GRPO** (Chapter 36) asks the current model for several answers to the same question, called a group. Each answer gets a reward. Its **advantage** is the reward minus the group's average, divided by the group's standard deviation. Answers with a positive advantage become more likely and the others less likely. Time-R1 (2025) uses the tIoU as the reward, plus a small reward for the correct format. Its authors report better results than supervised training, with a few thousand examples.

There is a trap. If all eight answers miss the interval, all rewards are 0. The average is 0 and all advantages are 0. The model learns nothing from this question, although some answers were closer. With gIoU the rewards could be $-0.25,-0.10,0,-0.40$ and so on, and the closest answer would be reinforced.

So is gIoU the better reward? The experiment trains a small network that reads 64 similarity scores and proposes an interval. The **noise** says how widely the answers of a group differ.

| Method | groups without signal, first 50 steps | R1@0.5 after 50 steps | after 600 steps |
|---|---|---|---|
| tIoU, noise 0.4 | 42% | 0.33 | 0.71 |
| gIoU, noise 0.4 | 0% | 0.35 | 0.65 |
| tIoU, noise 0.1 | 57% | 0.30 | 0.78 |
| gIoU, noise 0.1 | 0% | 0.35 | 0.69 |
| supervised | – | – | 0.68 |

The gIoU reward removes the empty groups and helps a little at the start. At the end it is worse. It rewards something slightly different from what we measure. This is one run of a toy problem, so it shows that the trade-off exists and not how large it is. A sensible plan is to begin with supervised training or a shaped reward and to finish with the real metric.

### A good score without watching

Otani et al. (BMVC 2020) found that some models reach competitive scores on popular benchmarks without looking at the video. The correct moments often have typical places and lengths, so a guess from habit is often right. We can reproduce this. If all moments start in the first quarter of the video, always answering with the average training interval gives R1@0.5 of $0.42$ and an average tIoU of $0.44$. So report such a **prior-only baseline** next to every grounding result. Use tests where the moments are spread out, and ask several people to mark each event, because they often disagree about where it begins.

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

### Rewards for video reasoning in general

The full GRPO objective, for $G$ answers $o_1,\dots,o_G$ to one question, is

```math
J=\text{average over questions of}\ \frac1G\sum_{i=1}^G\frac1{|o_i|}\sum_t\min\left(\rho_{i,t}A_i,\ \text{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)A_i\right)-\beta D_{\text{KL}} .
```

Read it from the inside. $A_i$ is the advantage of answer $i$. The ratio $\rho_{i,t}$ divides the new probability of token $t$ by the old one, so it says how much training has changed the model. The clip keeps this ratio near 1, so that one batch cannot change the model too much. Dividing by the length $|o_i|$ keeps long answers from dominating. The last term punishes a large distance from a reference model. Chapter 36 derives each part. What is special for video is the reward.

**Rewards that can be checked** exist for several question types: the right letter for multiple choice, a number within a tolerance for counting, tIoU for intervals, a rank correlation for the order of events, and relative accuracy for distances. Each has a weakness.

*Multiple choice rewards guessing.* Suppose a model knows the answer to a share $\kappa$ of the questions and guesses among four options otherwise. It is right with probability $\kappa+(1-\kappa)/4$. For $\kappa=0.5$ this is $0.5+0.125=0.625$, and $0.125/0.625=20$ percent of the rewarded answers were luck. For $\kappa=0.2$ it is 50 percent. Early in training, half of what gets reinforced is reasoning that led nowhere and happened to end on the right letter.

*Easy and impossible questions teach nothing.* If all $G$ answers are right, or all wrong, every advantage is 0. With probability $p$ of a right answer this happens with probability $p^G+(1-p)^G$. For $p=0.9$ and $G=8$ it is $0.43$. Some training systems leave out such questions, or choose questions of medium difficulty.

*The right answer does not show that the video was used.* The model may know from general experience that people usually open the fridge before they take out the milk.

Video-R1 (Feng et al., 2025) addresses the last point. It lets the model answer once with the frames in order and once with shuffled frames. If the ordered version is more often correct, its correct answers get an extra reward. So the model is paid for using the order. (The details of the bonus differ between versions of the paper, and we follow the later ones.) The same idea is a good test for any model: compare its accuracy with ordered frames, shuffled frames, one frame and no video.

For a fair comparison, give supervised training the same data and computing time. Also run the same reinforcement learning on a model that does not see the video. What this blind model gains is not video understanding. Chapter 152 explains why several runs are needed.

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

If the question is known, the cheapest method is to find the relevant moments and give only those to the model. The experiment simulates an hour with 40 scenes of 90 seconds, puts in one event of 8 seconds, and asks whether at least one chosen frame shows it.

| Frames | uniform | most similar to the question |
|---|---|---|
| 16 | 0.05 | 0.49 |
| 64 | 0.13 | 0.69 |
| 256 | 0.58 | 0.90 |

Search wins clearly when few frames are allowed. But it fails in a different way. Regular sampling misses events by bad luck. Search misses the events that the question describes badly. "What happened before the argument?" needs the frames before those that look like an argument. The later model cannot notice this error. It receives the wrong frames and answers with confidence.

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

### Memory written in words

What if the questions come after the recording, as in a diary made by a camera? Then the video has to be stored in a form that can serve questions nobody knows yet.

**Encode-Store-Retrieve** (Shen, Dudley and Kristensson, first posted 2023) stores text. A vision-language model, trained further on first-person video, describes each part. The text is cut into pieces, each piece gets an embedding, and the embeddings go into a database. A question is embedded too, the most similar pieces are found, and a language model answers from them. This is retrieval-augmented generation (Chapter 34) over descriptions written by a machine. The authors argue that text is small, easy to search and kinder to privacy than raw video.

Two limits come with it. What the captioner did not mention cannot be found later. If the text says "a person works at a bench", no search will find the red screwdriver on it. And a mistake in a caption becomes a fact in the memory. A better store keeps descriptions at several levels, for seconds, minutes, hours and days, and with each one a link to the original clip. Then the system can look again when the words are not enough.

### Memory as a graph

"Who did I meet most often after the conference?" cannot be answered from one passage. The answer needs people, places and events from several days, and the links between them. A **graph** stores such links. Its **nodes** are people, objects, places, events, clips and captions. Its **edges** connect nodes that belong together. Many edges come from **triples** taken from captions, for example (Sara, recommended, the noodle bar).

How do we search a graph? **Personalized PageRank** imagines a walker. The walker starts at nodes that match the question, the **seeds**. At each step it either jumps back to a seed, with probability $\alpha$, or follows a random edge. Nodes where the walker spends much time are closely connected to the question.

Let $r$ be the list of the shares of time spent at each node. Let $s$ be the list of starting probabilities, which add to 1. Let $P$ be a table in which column $j$ gives the probabilities of moving from node $j$ to each other node. Then $r$ must satisfy

```math
r=\alpha s+(1-\alpha)Pr .
```

*By hand.* Three nodes form a line A – B – C, and A is the seed. From A the walker can only go to B, from C only to B, and from B to A or C with probability $1/2$ each. Take $\alpha=0.5$. Reading the equation for each node gives

```math
r_A=0.5+0.5\cdot\tfrac12r_B,\qquad r_B=0.5(r_A+r_C),\qquad r_C=0.5\cdot\tfrac12r_B .
```

So $r_A=0.5+0.25r_B$ and $r_C=0.25r_B$. Put both into the middle equation: $r_B=0.5(0.5+0.5r_B)=0.25+0.25r_B$. Therefore $r_B=1/3$, $r_A=7/12$ and $r_C=1/12$. They add to 1, and the node two steps away gets the least.

In general, move the terms with $r$ to one side, $(I-(1-\alpha)P)r=\alpha s$, and solve:

```math
r=\alpha\left(I-(1-\alpha)P\right)^{-1}s .
```

Here $I$ is the identity matrix. For large graphs one does not invert anything. One starts with $r=s$ and applies the first equation again and again. The error shrinks by at least the factor $1-\alpha$ each time. The code checks that both ways agree.

Why is this better than similarity? A node can be important because several short paths lead to it, even if its own text shares no word with the question. HippoRAG (Gutiérrez et al., 2024) used the method for text. MAGIC-Video (Li et al., 2026) builds a graph of captions, clips, entities and triples with six kinds of edges. It adds chains of topics and events written by a language model. Then a reasoning model repeatedly searches the part of the graph from the relevant time, and either searches again or answers. The authors report gains of several points over earlier systems of this kind on first-person life-log benchmarks.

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

### Letting the model search

In **agentic** video reasoning, the model itself decides where to look. It reads a rough summary, calls a tool, looks at the result, and continues until it has enough evidence. Tools can search captions, load the clip from a certain time, look at a clip with more frames per second, or run a detector or a speech recogniser. This is the agent loop of Chapter 151.

The gain is that easy questions stay cheap, hard ones get more attention, and we can see which evidence was used. The price is time, because the calls come one after another, and errors add up. If each of five steps is right with probability $0.95$ and all are needed, all five are right with probability $0.95^5=0.77$. So the system needs a limit on the number of steps, a check for endless loops, and an evaluation of the evidence as well as the answer.

### What it costs to build the memory

Writing captions is the slow part, because text is generated token by token. A captioner that writes 100 tokens for each 10-second clip writes $360\times100=36{,}000$ tokens per hour of video. At 50 tokens per second this takes $720$ seconds, 12 minutes of generation for one stream. So a service must process many clips together, and summaries for minutes and hours cost another pass each. Embeddings are much cheaper, with one pass of the encoder per frame. It is therefore sensible to write long captions only where something happens, and to leave expensive analysis until a question needs it.

### Is it the same person?

On Monday the memory contains "the man in the blue jacket". On Thursday it contains "Sam". Are they the same person? This is **entity linking**. A common method compares each new observation with all known identities. If the best similarity is above a threshold, the observation joins that identity. Otherwise it starts a new one.

The threshold balances two errors. A **merge** error puts two people into one node, and Sam's words are then reported as Tom's. A **split** error divides one person into several nodes, and a question about them finds only a part of the evidence.

Both are measured on pairs of observations. *By hand:* let observations 1, 2, 3 show Sam and observation 4 show Tom. The system makes the groups (1, 2) and (3, 4). It has linked two pairs, and one of them, 1–2, is correct, so the pair precision is $1/2$. Truly there are three pairs of Sam: 1–2, 1–3 and 2–3. One was found, so the pair recall is $1/3$.

The experiment has 60 people, some of whom look alike, seen 1,500 times in five days. Their appearance changes from day to day.

| Threshold | identities | precision | recall |
|---|---|---|---|
| 0.5 | 45 | 0.654 | 0.982 |
| 0.6 | 60 | 0.914 | 0.977 |
| 0.7 | 84 | 0.999 | 0.874 |
| 0.8 | 242 | 0.993 | 0.303 |

At $0.6$ the number of identities is exactly right, and still about 9 percent of the linked pairs are wrong. So a correct count proves little. No threshold is free of errors. Many systems prefer a few splits, because they can be repaired later with other evidence: a name spoken aloud, the place and time, or a confirmation by the user. A merge is harder to undo.

The order also matters. A may resemble B, and B may resemble C, while A does not resemble C. So the groups should be computed again from time to time with all observations. And there is a limit that is not technical. Identifying other people needs their consent and must respect privacy law. In practice this restricts linking to people who have agreed to be enrolled.

### Changing facts and forgetting

The keys were on the counter yesterday and are in the car today. If the memory stores "the keys are on the counter" as a fact, it will give a wrong answer. Store an **observation with a time** instead: "keys seen on the counter, Monday 18:05". A question about the present uses the newest observation and says how old it is. Observations that disagree are both kept, and the time and the confidence decide between them, not the accident of which one the search finds first.

Forgetting has two reasons. Raw video is expensive to keep, about 300 times larger than its embeddings, as we compute below. And users have a right to have things deleted. A deletion must reach everything made from the video: captions, embeddings, graph nodes and saved caches. This is easy to miss when different services own these stores.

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

## Searching between sound, video and text

A user may want to find a video with a sentence, a sound with a video, or a sentence with a sound. All of this needs one shared space of embeddings.

Contrastive training (Chapter 26) brings two kinds of data together. For each video in a batch, the loss is

```math
-\log\frac{e^{\text{sim}(\text{video},\ \text{own text})/\tau}}{\sum_{\text{all texts in the batch}}e^{\text{sim}(\text{video},\ \text{text})/\tau}} .
```

This is called **InfoNCE**. The fraction is a softmax, the probability of picking the right text. The number $\tau$, the **temperature**, says how strongly differences count. *By hand:* let the similarities be $0.8$ with the own text and $0.6$ with one other text. With $\tau=0.1$ the exponents are 8 and 6, so the probability is $1/(1+e^{-2})=0.881$ and the loss is $-\ln0.881=0.127$.

With three kinds of data there are three kinds of pairs: text–video, text–audio and video–audio. Data for the first two are common. Good data for the third are rarer. ImageBind (Girdhar et al., 2023) showed that not every pair has to be trained. It aligned several kinds of data only to images, and pairs that had never been trained together still matched to some degree.

**Fusion as a teacher**, used by OmniRetriever (Liu et al., 2026), goes further. A first model sees text, video and audio together and makes one fused embedding. This is the teacher. Then the embedding of each single kind is pulled toward the teacher's embedding, with a stopped gradient so that the teacher does not move. All three now aim at the same target, and this target contains what no single one shows. The authors release their model as a small add-on to a model with 7 billion weights. They report large gains for audio–text search without training on the test's own data. They also say that they did not test clips longer than about 16 seconds.

Our experiment makes three noisy views of the same hidden content and uses simple linear encoders. It measures **recall at 1**, the share of queries whose correct partner is in first place, on new clips.

| Training | video to audio | text to video |
|---|---|---|
| text–video and text–audio pairs only | 0.744 | 0.790 |
| every kind toward the fused teacher | 0.798 | 0.778 |

Video and audio, the pair that was never trained directly, gain about 5 points. Text and video, which were trained directly before, lose about 1 point. This is one run with 500 test clips, where one measured value has a standard error of nearly 2 points, so the small loss may be chance. Also, our teacher is ideal, because we know how the data were made. Whether a learned teacher is good enough is the open question for the real method.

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

Search results are measured in each direction with **recall at K**, the share of queries whose correct item is among the first $K$, and with the **mean reciprocal rank**, MRR, the average of 1 divided by the rank. If the correct items of three queries have the ranks 1, 2 and 4, then recall at 1 is $1/3$ and the MRR is $(1+0.5+0.25)/3=0.583$. Be careful with small differences. Many test sets contain several almost identical captions, so a "wrong" result may be right.

## Audio and video together

### How sound becomes tokens

A microphone signal is a list of numbers, often 16,000 per second. An audio encoder such as the one in Whisper takes windows of 30 seconds. It first computes a **log-mel spectrogram**, a picture that shows how much energy each range of pitch has at each moment. A network turns this into 50 vectors per second, and joining neighbours leaves 25 per second. An hour of sound is then $25\times3{,}600=90{,}000$ tokens. This is about a fifth of the 460,800 visual tokens, so sound is not free either.

### Which sound belongs to which picture?

If all visual tokens come first and all audio tokens follow, the model must guess which belong together. Qwen2.5-Omni (2025) tells it in two ways, according to its technical report. Both kinds share one time axis, where one step is 40 milliseconds. And the sequence is built from pieces of two seconds: first the visual tokens of these two seconds, then their audio tokens. So what happened together is also close together in the input.

Recordings often have an **offset**: the sound is some tens or hundreds of milliseconds early or late, and in long recordings the offset may drift. A model that learned from clean data then connects words with the wrong lips. The offset can be estimated. A clap makes a peak in the loudness of the sound and a peak in the motion of the picture. Shift one signal against the other and see where the peaks fit best.

*By hand.* Let the motion be $0,1,0,0,1,0,0,0$ and the sound $0,0,0,1,0,0,1,0$. For each shift, multiply matching entries and add. Without a shift no peaks meet and the sum is 0. If the sound is moved two steps earlier, both peaks meet and the sum is 2. So the sound is two frames late. This sum as a function of the shift is the **cross-correlation**. SyncNet uses the same idea for speech, with learned features of sound and lips.

In the experiment a shift of 7 frames is found exactly when the events are irregular, and the next best shift reaches only $0.24$ of the peak. Then we use a metronome that beats every 25 frames. Now the best shift is $-18$, which is $7-25$, and the true one reaches $0.84$ of it. If all beats look alike, we cannot know which belongs to which. So use irregular events, or limit the search to offsets that are possible.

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

### Errors in speech become errors in memory

If transcripts are stored in a memory, a wrongly recognised word becomes a fact. It is worse when the wrong speaker is stored. "Sara said X" may be false although every word is right, and it will be repeated with confidence. Deciding who spoke when is called **diarisation**. Store the confidence of the words and of the speaker with the text. If a question asks for the exact words, listen to the recording again.

### Does the model listen, and does it look?

A model that receives sound, picture and text may rely on only one of them. During training, the easiest one is learned first and the others are neglected. This is called **modality imbalance**. The accuracy on normal test questions does not show it. A small set of controlled changes does.

Mute the sound, and answers that need it should change. Replace the picture by one from another recording, and answers that need it should change. Take the sound from one recording and the picture from another, and the model should notice the conflict or say which one it used. An answer that never changes was not based on the evidence. Report the results separately for questions that need the picture, the sound or both. A test whose questions can all be answered from the transcript measures speech recognition and reading.

In real use an input may be **missing**: the microphone is covered or the camera fails. A model trained only on complete inputs can behave unpredictably. So leave out one input at random in part of the training, tell the model which inputs exist, and allow it to say that it cannot know. Filling in silence or black frames without a mark is dangerous, because the model cannot distinguish "nothing happened" from "nothing was recorded".

## First-person video and space

### What is different about a head-worn camera

First-person video is also called **egocentric** video. The camera moves with the head, the wearer is almost never visible, hands and objects fill the picture, and recordings are long and uncut.

**Ego4D** (Grauman et al., 2022) collected thousands of hours and defined tasks. Three of them ask about the past, and their measures come up in interviews.

*Natural language queries.* "Where did I put the scissors?" The answer is the interval that shows it. The measure is the share of questions for which the best guess, or one of the best five, reaches a tIoU of $0.3$ or $0.5$. The main number is the mean of the two results for one guess. The correct intervals are short in long clips, so guessing scores very low, and published results have stayed modest, in the tens of percent.

*Visual queries.* The question is a picture of an object. The answer is where it was seen *last*, with a box in every frame. This is scored with average precision at an overlap of $0.25$, once for time alone and once for time and space together.

*Moment queries.* All moments of an activity must be found, for example every "cutting vegetables". This is scored with average precision, averaged over tIoU thresholds from $0.1$ to $0.5$, and with recall when the number of guesses equals the number of true moments.

Such annotations are expensive. NaQ (Ramakrishnan et al., CVPR 2023) used what already existed: Ego4D contains short narrations with times, and these can be turned into many more training questions.

**EgoSchema** (Mangalam et al., 2023) asks multiple-choice questions about clips of three minutes. Its authors introduced a useful idea, the **temporal certificate**: the shortest part of the video that a person must watch to verify the answer. If a question about a two-hour film can be answered from five seconds, it is a search problem and not a question about long video. EgoLife and similar projects record several days. **X-LeBench** (Zhou et al., 2025) builds artificial days from 23 minutes to 16.4 hours by joining Ego4D clips according to a daily plan. One of its tasks is to put shuffled summaries in order. Its authors report that models did much better on short logs than on long ones.

### Left of what?

"Is the lamp left of the sofa?" has no answer until we know where the viewer stands. Let the sofa be at the origin of a map and the lamp at $(1,0)$, one metre to the east. A person who stands south of them and looks north sees the lamp on the right. A person who stands north and looks south sees it on the left.

In a formula, let the viewer look in the direction $(d_x,d_y)$. Turning this arrow by 90 degrees clockwise gives the viewer's right, $(d_y,-d_x)$. The dot product of this arrow with the vector from the sofa to the lamp is positive when the lamp is on the right. Looking north, $d=(0,1)$ and right is $(1,0)$, so the product is $1$. Looking south, $d=(0,-1)$ and right is $(-1,0)$, so it is $-1$.

A description relative to a person is **egocentric**. A description relative to the room, such as "on the window side", is **allocentric**. The distance between two objects and the relation "above" do not depend on where the person looks.

Text and image models are weak at such questions. Two remedies follow. **Metric memory** rebuilds the scene in three dimensions (Chapter 51) and stores objects with their positions in metres. SpatialMem (Zheng et al., 2026) stores a tree. Walls, doors and windows form the first layer, and objects and descriptions hang from them. Distance, direction and visibility are then *calculated*, and not guessed by the language model. The second remedy is to always state the **frame of reference**. The experiment uses one map and two viewers. From the entrance the lamp is to the right of the sofa. From the opposite door it is to the left. In both cases it is above the sofa and $2.39$ metres away.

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

### Four ways to give a model a 3D scene

The first is to build features of 3D points from many images and turn them into tokens, as in 3D-LLM (Hong et al., NeurIPS 2023) and LEO (Huang et al., ICML 2024). The model receives real geometry, but needs a reconstruction, and there is much less 3D training data than image data.

The second keeps ordinary video tokens and adds the 3D position that each one shows, computed from depth and camera pose. Two frames that see the same table then have tokens with nearby positions.

The third writes the scene as text: "sofa, position (0, 0), 2.1 m wide; lamp on table, position (1, 0)". This is short, and a language model can reason with it. But it contains only what a detector found.

The fourth leaves geometry outside. The model asks a tool, "distance between lamp and sofa?", and uses the reply. SpatialMem works this way.

So video tokens are closest to what the model knows, explicit geometry is most precise, and lists of objects are most compact but incomplete.

### How a spatial test can be solved without looking

VSI-Bench (Yang et al., 2025) makes its questions from indoor scans, with templates for counts, distances, sizes, directions, routes and order of appearance. Number answers get the **mean relative accuracy**:

```math
\text{MRA}=\frac1{10}\sum_{\theta}\left[\frac{|\hat y-y|}{y}<1-\theta\right],\qquad \theta=0.50,\ 0.55,\dots,0.95 .
```

The bracket is 1 if the condition is true and 0 if not. So the score is the share of ten tests that the answer passes, from an allowed error of 50 percent down to 5 percent.

*By hand.* The true distance is 2.0 m and the answer is 2.5 m. The relative error is $0.5/2.0=0.25$. The allowed errors are $0.50,0.45,0.40,0.35,0.30,0.25,\dots,0.05$. The error is smaller than the first five, and not smaller than the sixth, so the score is $0.5$.

Now a trick. Most chairs are about 0.9 m high. A program that ignores the video and gives each object the average size of its kind reaches $0.65$ in our experiment. A real measurement with 40 percent noise reaches only $0.45$. With 10 percent noise it reaches $0.89$.

Brown et al. (2025) turned this observation into a method. They trained a language model on the *text* of the test questions, in cross-validation, so that each question was judged by a model that had not seen it. Questions that this blind model could answer were removed step by step. From VSI-Bench this removed 937 questions, 30.7 percent. On the rest, blind models did much worse, and the distance to models with video grew. (These figures come from the abstract and summaries.) The lesson is general. To learn what a test gives away, train the strongest blind model you can on the test itself.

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

### Routes, forward and backward

ST-Think (Wu et al., WACV 2026) asks over 5,000 questions about walked routes, directions, landmarks and actions. Each exists forward and in reverse. The model is trained first on written reasoning and then with GRPO, and it also reasons about the way back. The authors found that existing models are weakest at directions. The reverse question is a good test for any system. If you turned left on the way there, you turn right at the same corner on the way back. A model that gives both answers correctly probably has some map of the route. One that contradicts itself does not.

## Captions, security video and editing

**Detailed captions** say what happens, who speaks, which words, music and texts appear, and when. Short videos made by users are hard, because the meaning often lies in the combination of fast pictures, speech and music. UGC-VideoCaptioner addresses such videos. How can a long caption be scored? Counting shared word sequences with a reference, as CIDEr does, punishes correct details written in other words. A better way divides the caption into single claims and checks each one. If a caption makes 10 claims and 8 are true, its precision is $0.8$. If the video has 16 important facts and the caption states those 8, its coverage is $0.5$. When a model does the checking, compare the checker with people first (Chapter 151). Captions are also used to train other models, so their errors spread.

**Security video** has fixed cameras, long quiet periods, rare important events, many streams at once and strong privacy duties. A cheap detector finds motion, people or vehicles, and expensive models look only there. The important measures are the share of rare events found and the number of false alarms per camera and day. One false alarm per camera and day sounds small. With 500 cameras it is 500 per day, one every three minutes. Memories-S0 describes a model with 3 billion weights for this field. It uses artificial training data and reinforcement learning with shuffled events, so that the model learns their order. Judge such a system by the measures just named.

**Video editing by instruction** turns "make a three-minute highlight of the product news" into a cut. The system builds an index of shots, speakers, transcript and scenes, searches for candidates, puts them in order, trims them and renders the result. Ding et al. (2025) tested such a system on hundreds of long videos with user studies and with the accuracy of times. They name delay and fine control as open problems. There is no single right answer here, so combine the judgement of people with things that can be measured, such as length and correct times.

## Evaluating long-video understanding

### Tests and controls

Well-known tests are Video-MME (from short clips to about an hour, multiple choice), LongVideoBench and MLVU (long videos), EgoSchema and the life-log tests above, and QVHighlights for finding moments.

Many questions can be answered without the video. So every result needs controls. The **blind baseline** gets only the question and the options. On some tests it is far above chance. The **single-frame baseline** shows how much needs no time at all. **Shuffled frames** show whether the order matters. A **needle test** inserts a strange picture at a known time and asks for it. It measures whether the model can find something at each depth, but only something conspicuous, and not whether it understands natural events.

*By hand.* A model scores 62 percent. The blind baseline scores 45, one frame 55, shuffled frames 60. The gain from the video is 17 points. Ten of them need only one frame, and only 2 depend on the order. A report that says "62 percent on long-video understanding" hides this.

Always report the cost with the accuracy: visual tokens, peak memory, and the full delay including search and the building of the memory, on named hardware.

### Scoring an order

To score how well a model orders events, use **Kendall's** $\tau$. Look at every pair of events. A pair is right if the model puts it in the true order.

```math
\tau=\frac{\text{right pairs}-\text{wrong pairs}}{\text{all pairs}} .
```

*By hand.* The true order is 1, 2, 3, 4 and the model says 2, 1, 3, 4. There are six pairs. Only the pair 1–2 is wrong, so $\tau=(5-1)/6=0.67$. The perfect order gives 1 and the reversed order $-1$. For ten items, a random order gives about 0 with a standard deviation of about $0.25$. The chance to guess the exact order is $1/10!\approx2.8\times10^{-7}$. So exact order is a hard measure and gives no credit for nearly right answers, while $\tau$ does.

```python
def kendall_tau(order):
    n = len(order); c = sum(1 if order[i] < order[j] else -1 for i in range(n) for j in range(i + 1, n))
    return c / (n * (n - 1) / 2)
rng8 = np.random.default_rng(8)
taus = [kendall_tau(rng8.permutation(10)) for _ in range(20000)]
print("random ordering of 10 summaries: mean tau %.3f, sd %.3f; exact-order probability %.1e"
      % (np.mean(taus), np.std(taus), 1 / math.factorial(10)))
```

### Is the difference real?

Video tests are often small. Video-MME has 2,700 questions about 900 videos, and many others have a few hundred. If a model is right with probability $p$ on each of $n$ independent questions, the measured accuracy varies with the standard error $\sqrt{p(1-p)/n}$. For $p=0.6$ this is $2.2$ points at $n=500$, $1.6$ at 900 and $0.9$ at 2,700. A 95 percent interval is about twice as wide on each side: $\pm4.3$, $\pm3.2$ and $\pm1.8$ points.

Two models on the *same* questions can be compared more precisely, because both find the same questions easy and the same ones hard. Only the questions on which they disagree carry information. For each question, write $+1$ if only model A is right, $-1$ if only B is right, and 0 if they agree. The average of these numbers is the difference $\hat\delta$. Their squares are 1 on the share $d$ of questions with disagreement and 0 elsewhere, so the variance is $d-\hat\delta^2\approx d$. The standard error is therefore about

```math
\sqrt{\frac dn} .
```

This is the setting of **McNemar's test**. In the experiment, two models differ by 2 points on 900 questions and disagree on 17 percent of them. The paired error is $\sqrt{0.17/900}=1.4$ points. If we ignored the pairing, we would compute $2.3$. Even with the better number, 2 points are only $1.5$ standard errors, so the difference may be luck.

One more caution. Three questions about the same video are not independent, because a hard video is hard for all three. So the true uncertainty of a test with 900 videos is larger than the formula for 2,700 questions says. Resample whole videos and not single questions when you compute intervals. A claim of one or two points needs several tests, several training runs and paired intervals. Change the order of the answer options too, since this alone can change the score.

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

### Decoding costs more than it seems

A video file does not contain complete pictures. A few frames, the **I-frames**, are complete. The others store only the changes from other frames. A group that starts with an I-frame is a **group of pictures**, GOP. To see frame 30 of a group, the decoder must first decode the frames 0 to 29.

Suppose we want one frame per second from a video with 30 frames per second. With a GOP of 30 frames, each wanted frame is an I-frame, and we decode 1 of 30, about 3 percent. With a GOP of 60, we want the frames 0 and 30 of each group. For frame 30 we must decode 31 frames, so $31/60=52$ percent. With a GOP of 250, which is common, 96 percent must be decoded. We asked for 3 percent of the frames and paid for almost all. Files may also contain **B-frames**, which depend on later frames as well, and these make it slightly worse.

There are three remedies. Take only I-frames, if exact times do not matter. Or convert the video once when it arrives into a small copy with short groups, so that every later reading is cheap. Or use the special decoding hardware in GPUs, phones and small chips, which also saves copying frames from the CPU. Decoding a frame at full size only to shrink it to 448 pixels is wasted work in any case.

### Storage

One hour of 1080p video at 5 megabits per second needs $5\times10^6\times3{,}600/8=2.25\times10^9$ bytes, 2.25 GB. One embedding per second with 1,024 numbers of 2 bytes needs $3{,}600\times2{,}048=7.4$ MB. That is about 300 times less, and the captions need only some hundred kilobytes.

So use three levels. Raw video goes to slow, cheap storage and is deleted after the time the user has chosen. Small copies and key frames go to a middle level. Embeddings, captions and graphs stay in fast storage that answers questions. With many users and years of video there are billions of vectors. This calls for approximate search with compressed vectors (Chapters 34 and 82), and for separate parts per user, which also makes deletion simpler.

### On the device or in the cloud

Camera glasses have a battery of a few watt-hours and can give off only a few watts of heat. They cannot run a large model all day. Sending all raw video costs energy and bandwidth too. One picture of 100 kilobytes per second, in contrast, needs only $0.8$ megabits per second.

A usual division lets the glasses or the phone record, choose key frames by a cheap test for change, and hide faces or stop recording in sensitive places. Large models run in the cloud. "What did I just pick up?" is urgent and private, so the device should answer it from the last minutes. A question about last month needs the memory in the cloud.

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

## Worked design: a memory for a whole life

**The problem.** People wear camera glasses all day. They ask "where did I leave the charger?" or "what did Sara recommend at lunch last week?" and expect an answer in a few seconds, with a clip as evidence.

**Start with the questions, and not with the model.** The first example needs the last place where an object was seen. The second needs a person, a time and spoken words. Others ask for a summary or a count. These types decide which stores we need. Ask also how many users there are, how long the data is kept, and who must give consent.

**Taking in the video.** The recording is cut into shots. Frames are sampled more densely where the picture changes. A captioner writes descriptions with times at several levels. Speech becomes text with speakers. Objects and people are detected and followed, but people are identified only if they agreed. For places visited often, such as the home, a 3D reconstruction gives objects a position.

**Storing it.** Three stores share the same times and clip numbers. A vector index over captions and clip embeddings serves search by meaning. A graph of people, places, events and relations serves questions with several links. A table of positions, "object, place, last seen", serves "where" questions. The raw video stays as long as the user allows.

**Answering.** A small model decides the type of question and reads the time in it: "last week" becomes two dates. The right store returns candidates. For questions about relations, Personalized PageRank adds connected nodes. If the captions are not enough, a vision-language model looks at the best clips again with more frames. The answer cites its clips. If the newest evidence is old or weak, the answer says so. A limit on the number of steps keeps the delay under control.

**Testing.** Use real questions with checked answers and evidence clips, sorted by type and by the age of the evidence. Measure whether the evidence was found, whether the cited clips support the answer, the accuracy, the delay and the cost per question. Compare with a blind model and with one that always uses the last hour. Use artificial days to test scale. Review separately how the system treats bystanders and private places.

**What we give up.** Captions are cheap to search but leave things out. Clip embeddings keep more and cost more. Looking again is accurate but slow. The design uses all three, from cheap to expensive, and moves on only when it has to.

## Interview questions with model answers

**"How many visual tokens does an hour of video cost, and what do you do about it?"** One frame per second gives 3,600 frames. With two frames per group and 256 tokens per group this is $1{,}800\times256=460{,}800$ tokens. For our model with 7.6 billion weights the cache alone takes about 26 GB. I can take fewer frames, use smaller images where detail does not matter, or merge tokens. If the question is known, the best step is usually to search first and let the model read only the relevant parts.

**"Why can merging tokens without training hurt accuracy, and what changes when compression is learned?"** Merging decides by similarity, and similarity knows nothing about the question. A small label or a brief flash looks like its surroundings and disappears. The model was also never trained on merged tokens. Learned compression trains the model to answer from few tokens, with a teacher that sees all of them or with a reward for correct answers. So it learns to keep what the task needs. It still loses details that the training questions never asked about.

**"Similarity search or a graph memory for questions about someone's life?"** Similarity works when one passage contains the answer. "Who did I meet after the conference?" needs several links, from the conference to a day, to places, to people. A graph follows such links, and Personalized PageRank finds nodes that several short paths connect to the question. I would use both and filter by time first. I would also check that the graph is worth its cost, because each wrong edge can mislead the search.

**"How would you test whether a video model really uses the video?"** I would compare it with the same model without video, with one frame, and with shuffled frames. I would replace the video by another one and check that the answer changes. I would ask the question also in reverse, and check that the cited clips support the answer. If the accuracy stays the same without the video, it says nothing about video understanding.

**"What is fusion-as-teacher distillation?"** One model sees text, video and sound together and makes a fused embedding. The encoder of each single kind is then trained to come close to it, with a contrastive loss and without changing the teacher. All kinds share one target. So sound and video can match even if they were rarely paired in training.

**"Why is 'left of' hard for a video model?"** It depends on where the viewer stands and looks, and a head-worn camera changes this all the time. The question often does not say whose left is meant. If the objects have positions in a 3D map and the camera pose is known, the relation can be calculated for the intended viewer. A relation to the room, such as "on the window side", avoids the problem.

**"Mamba or a transformer for a video encoder?"** The cost of a state-space model grows in proportion to the length, and that of attention with its square. For very long sequences this matters. But a state of fixed size can lose an old detail that attention could still look up, and an image has no natural reading order. A hybrid with some attention layers is a reasonable middle way. I would compare them with equal data and equal computation, at the length we really use.

## Hard interview questions with worked answers

**Q1 (a claim about compression). "A method matches a 64-frame baseline with 95 percent fewer visual tokens. What would you check?"**

First the training. If the compressed model received extra reinforcement learning, the baseline must receive it too. Otherwise training and compression are mixed. Then the test. If one frame is enough to answer most questions, throwing away 95 percent costs little and proves little, so I ask for the blind and the single-frame baseline. Then the average. I want the results by video length, by type of question and by the time at which the evidence appears. Then the cost. Tokens are not seconds, so I ask for the delay with search and memory included. Finally the noise: several training runs, and an interval for the difference.

**Q2 (a failure of search). "Asked what happened just before the fire alarm, the system describes events after it. Diagnose."**

Two faults are likely. The search looked for frames similar to "fire alarm" and returned the alarm itself and what follows, because the alarm can still be seen or heard then. The words "just before" had no effect. Or the right clips were found, but the model had no reliable times. To separate the two, look at the retrieved clips. If the minute before the alarm is missing, the search failed. If it is there, give the model only that minute, with timestamps, and see whether the answer becomes right. The repair is to split the question into an anchor and a relation: find the start of the alarm, then load the interval before it. Test with questions whose answer changes when "before" is replaced by "after".

**Q3 (an old memory). "The assistant says the keys are in the kitchen. They are in the car. The memory contains 'placed keys on the counter' from yesterday. What went wrong?"**

The sentence was true yesterday and was used as if it were true now. Either the system did not look for later observations, or the captioner missed the moment when the keys were taken. These need different repairs. For the first, store observations with times, and answer questions about the present from the newest one. For the second, search the later video for the object again, and not only the captions. In both cases the answer should show its age: "I last saw them on the counter yesterday at 18:05", with the clip. Then the user can judge it.

**Q4 (a gain that is not one). "Your model improved by 3 points. The blind baseline improved by 2.5 with the same new language model. Interpret."**

Of the 3 points, 2.5 also appear without video. The part beyond the blind baseline grew by only half a point. This may be noise: with 1,000 questions and 10 percent disagreement, the paired standard error is already $\sqrt{0.1/1{,}000}=1$ point. So most of the gain comes from better guessing or better general knowledge. The product may still be better, and this is worth saying. But it is not evidence of better video understanding. I would look at the questions that people cannot answer without the video, and measure there.

**Q5 (a budget). "Answer questions about a 10-hour video within 5 seconds on one GPU."**

Reading everything is impossible: 4.6 million tokens. So the work is divided. When the video arrives, build captions at several levels, clip embeddings and an entity graph. This may take time, because nobody waits. When the question arrives, search the index in some tens of milliseconds, and choose 32 frames. At 256 tokens per frame, to be safe, this is about 8,000 tokens, and with the text about 10,000. Prefill then costs $2\times7.6\times10^9\times10^4=1.5\times10^{14}$ FLOPs for the weights and $2\times28\times10^8\times3{,}584=2.0\times10^{13}$ for attention. At $4\times10^{14}$ per second this is $0.43$ seconds. An answer of 100 tokens at about 5 milliseconds each adds half a second. So about one second is used for the first attempt, and there is time to load and decode the clips and for a second look with more frames if the first is not sure. Measure separately how often the evidence was among the 32 frames. No model can repair a miss there.

**Q6 (cost). "The first word takes two minutes, then the answer comes at 80 tokens per second. Follow-up questions must feel instant. What do you change?"**

These are two different problems. The two minutes are prefill, and beyond about 76,000 tokens attention dominates it. The first remedy is to read fewer tokens. The second is not to read them again: put the video before the question and keep its cache. If the 26 GB do not stay on the GPU, move them to main memory. Loading them again takes about $0.4$ seconds instead of two minutes. Decode at 80 tokens per second means $12.5$ milliseconds per token, and most of this is reading the cache. Storing the cache with 4 bits, keys grouped by channel and values by token, reduces the step to about $6.5$ milliseconds. Test this on questions about long videos, because general text quality may not show the damage. Report the time to the first word and the speed afterwards separately.

**Q7 (positions). "Your model was trained at 2 frames per second. In use you sample a 3-hour video at 0.2 frames per second, and answers about durations and order get worse. Why?"**

It depends on what one position step means. If it means one frame, a step was half a second in training and is five seconds now. All learned durations are wrong by a factor of ten. If the step means real time, that error disappears, but another one remains: with two steps per second, three hours reach position 21,600, and neighbouring frames are ten steps apart. The model may never have seen such large positions or such gaps. The remedies are training with varied sampling rates and long videos, scaling the positions, or writing the time as text before each frame. There is also a simple cause to check first: at one frame per five seconds, short events may not be in the input at all.

**Q8 (pruning). "Keeping the 25 percent of visual tokens with most text attention costs 1 point on average but 9 points on questions about the start of long videos. Explain."**

Attention scores contain a part that depends only on distance. The question comes after the video, so the last frames are nearest and get a bonus. The rule therefore keeps the end and drops the beginning. In our experiment late evidence was kept with probability $0.74$ and early evidence with $0.14$. The average hides this when few questions concern the start. To confirm it, plot the share of kept tokens against the time of the frame, for a video with one still picture. Any slope there cannot come from the content. The remedies are to score with the image encoder before the text is read, to give each part of the video a minimum number of tokens, and to compare with plain pooling, which is a strong baseline.

**Q9 (streaming). "Design the memory of an assistant that watches a 12-hour shift through a body camera and must answer at any time: when did I last check the pressure gauge?"**

GPU memory cannot hold 12 hours, and exact storage would lose nearly everything old. So I use levels. The last minutes stay in the cache, with a few sink tokens and positions counted inside the window. Older video becomes one short description and one pooled embedding per minute, $12\times60=720$ entries for the shift. Key frames go to slower storage so that a moment can be seen again. The question also tells us something in advance: the gauge matters. So a detector for the gauge writes each inspection into a list with its time. "Last checked" is then a look at the last entry, and not a search. Seeing the gauge is not the same as checking it, so define the event with the users, for example looking at it for two seconds. For the test, plot the share of right answers against the age of the event, and measure the delay.

**Q10 (when to speak). "Your cooking assistant says 'the water is boiling' too early or too late. How do you think about the threshold?"**

This is detection of a change. The evidence grows by some amount $D$ per frame after the event. A threshold $h$ is reached after about $h/D$ frames, so the delay grows in proportion to $h$. The time between false alarms grows exponentially. A low threshold speaks early and is often wrong, and a high one is late. Moving the threshold only exchanges one error for the other. Better evidence improves both: more frames of the pot, the sound of boiling, a special detector. Then choose the threshold from the costs. A false "it is boiling" may ruin the pasta, and ten seconds of delay harm nobody. Test on whole streams with marked times, and report false alarms per hour and the median delay.

**Q11 (reward). "You train temporal grounding with GRPO and tIoU. Early training is unstable and many groups give no gradient. What happens, and is a shaped reward the solution?"**

If all answers of a group miss the interval, all rewards are 0 and all advantages are 0. In our experiment this happened in 42 to 57 percent of the groups at the start. First I would train with labels for a while, so that most groups contain some overlap. I can also sample more varied answers, or skip groups with equal rewards. A shaped reward such as gIoU gives a signal without overlap. But it changes the goal. In our experiment it helped a little at the start and ended lower, $0.69$ against $0.78$ with low noise. So I would use it at the beginning only and finish with tIoU. In every case I report the real metric and a baseline that never sees the video.

**Q12 (what does the score mean?). "On a spatial test made from 3D scans your model reaches 60 percent. How much of this comes from the video?"**

I would try to reach a high score without the video. A language model that has never seen the test is too weak for this. So I train a text-only model on the test's own questions, in cross-validation, which shows what the templates give away. For questions about sizes I also try the average size of each kind of object. This reached a relative accuracy of $0.65$ in our experiment. Then I change the video: shuffled frames, one frame, or another room with the same kinds of objects. If the last change leaves the score at 55, only 5 points depend on this particular room. Finally I report the score on the questions that the blind model could not answer.

**Q13 (a real design question). "Design a search system for a very large video collection. Users type a sentence or give a clip and expect the matching segments."**

Versions of this question are asked in machine-learning interviews at video companies, and it is also a standard case in preparation courses. A good answer moves from the user to the model and then to the operation.

*Clarify.* Do users want whole videos or moments? Are queries text, clips or both? Which languages? How many videos, how fresh must new ones be, how quick must the answer be? Suppose the answers are: 100 million videos of 3 minutes on average, search for segments, text and clips, results within 300 milliseconds, new videos searchable after ten minutes.

*Count.* Cut each video at changes of shot, about one segment every 6 seconds. This gives 30 per video and 3 billion segments. One embedding of 512 numbers with 2 bytes needs 1,024 bytes, so together $3.07$ TB. Compressed to 64 bytes per vector it is $192$ GB, which fits on a few machines. These two numbers already decide that the vectors must be compressed and divided over machines.

*Model.* Use a **dual encoder**: one network for text and one for segments, trained so that matching pairs are close. For a segment, encode some frames and combine them, by averaging or by a small transformer over time. Averaging ignores order, as we saw with the door, and the transformer does not. A clip given as a query goes through the segment encoder. Segment vectors are computed once, in advance, and at query time only the query has to be encoded. This is why we do not begin with a more exact model that reads query and video together, a **cross-encoder**. It would have to read 3 billion segments for each query. It may, however, reorder the best 100.

*Training data.* Use pairs of segments with captions, titles, spoken words, and queries with clicked results. Clicks are biased, because people click what stands at the top. The loss is InfoNCE. The other texts of the batch are the wrong answers, but most of them are too easy. Add **hard negatives**, segments that look right and are not: for "a person opens a door", a person who closes one. Some supposed negatives are in truth correct, so remove near duplicates. Split the data by source video, because two segments of one video in training and test would give a false success.

*Search.* An embedding is poor at exact names, numbers and quotations. So run a second search over titles, spoken words (from speech recognition) and text visible in the picture (from character recognition). Join the two lists. A simple way adds $1/(60+\text{rank})$ from each list for every item. A segment at ranks 1 and 3 gets $1/61+1/63=0.0323$, and one that is first in only one list gets $0.0164$. Then reorder the best 100 with the cross-encoder, join neighbouring segments of one video, and filter by rights, safety and access. The approximate vector index is explained in Chapters 34 and 82.

*Evaluation.* For a query with one correct segment, use recall at 10 and the mean reciprocal rank. Precision at 10 is a poor measure here, because even a perfect list has only one correct item and gets $0.1$. For moments also use the tIoU. Report queries about order, about names, and about rare things separately, and compare with text search alone. Measure the approximate index against exact search, so that an error of the index is not blamed on the model. Online, test with users: do they play the result, and do they search again?

*Operation.* If the load grows ten times, the reordering on GPUs is probably the first limit, because its work grows with each query. Cache frequent queries and reorder fewer candidates. The intake of videos is the other, so give it a queue. If the cross-encoder fails, show the joined list without it. If the vector index fails, use text search, and mark this in the log. Watch the delay of each stage, the age of the newest searchable video, the share of queries without results, and the recall on a fixed set of questions. A new encoder makes vectors that cannot be compared with the old ones. So build a second index completely, test it with a part of the traffic, and then switch.

## Exercises

**Exercise 153.1.** Derive the per-token key–value cache size for a model with $L$ layers, $h_{kv}$ key–value heads of dimension $d_h$, stored in $b$ bytes, and compute it for $L=28$, $h_{kv}=4$, $d_h=128$, $b=2$.

*Solution.* One token stores a key and a value, so 2 vectors, in each of $L$ layers and for each of $h_{kv}$ heads. Each vector has $d_h$ numbers of $b$ bytes. Multiply: $2Lh_{kv}d_hb$ bytes. With the given values, $2\times28=56$, $56\times4=224$, $224\times128=28{,}672$, and $28{,}672\times2=57{,}344$ bytes.

**Exercise 153.2.** Show that Personalized PageRank satisfies $r=\alpha(I-(1-\alpha)P)^{-1}s$ and that $r$ sums to 1 when $P$ is column-stochastic.

*Solution.* Start with $r=\alpha s+(1-\alpha)Pr$. Bring the second term to the left: $r-(1-\alpha)Pr=\alpha s$, which is $(I-(1-\alpha)P)r=\alpha s$. If the matrix can be inverted, the claimed formula follows.

It can. Suppose $(I-(1-\alpha)P)x=0$, so $x=(1-\alpha)Px$. The columns of $P$ are not negative and add to 1, so $P$ never increases the sum of absolute values. Hence the sum for $x$ is at most $1-\alpha$ times itself. For $\alpha>0$ this is possible only if $x=0$. A square matrix that sends only 0 to 0 is invertible.

For the sum, add all entries of the first equation. The entries of $s$ add to 1. Column-stochastic means that each column of $P$ adds to 1, so $Pr$ has the same sum as $r$. With $R$ for the sum of $r$ this gives $R=\alpha+(1-\alpha)R$, so $\alpha R=\alpha$ and $R=1$.

**Exercise 153.3.** Uniform sampling of $k$ frames from a video of $T$ seconds, at evenly spaced times, sees an event of duration $\delta$ with what probability, if the event starts uniformly at random?

*Solution.* The samples are $g=T/k$ seconds apart. Look at the time from the start of the event to the next sample. The start is random, so this waiting time is spread evenly between 0 and $g$. The event is seen if the wait is at most $\delta$. This has probability $\delta/g=k\delta/T$ if $\delta< g$, and 1 otherwise. So the answer is $\min(1,k\delta/T)$. For $\delta=8$, $T=3{,}600$ and $k=64$ it is $512/3{,}600=0.142$. The simulation gave $0.13$, which agrees within its random error.

**Exercise 153.4.** Show that ToMe's size-weighted averaging preserves the sum of features weighted by size, and explain why proportional attention adds $\log(\mathrm{size})$ to attention logits.

*Solution.* Let the tokens have the features $x_a,x_b$ and the sizes $s_a,s_b$. The merged feature is $x=(s_ax_a+s_bx_b)/(s_a+s_b)$ and its size is $s=s_a+s_b$. Multiply: $sx=s_ax_a+s_bx_b$. This is the contribution of the two tokens before merging, so the total does not change.

For attention, let $s$ equal tokens have the same key $k$. Together they add $s\thinspace e^{q^\top k}$ to the sum in the softmax. Since $s=e^{\log s}$, this equals $e^{q^\top k+\log s}$. One token with $\log s$ added to its score therefore receives exactly the attention of all $s$. If the merged tokens were only similar and not equal, this is an approximation.

**Exercise 153.5.** Design an evaluation that separates retrieval errors from reasoning errors in a retrieve-then-reason video model.

*Solution.* Mark for each question the interval that contains the evidence. Then run three measurements. First, how often do the retrieved clips contain the evidence? Second, how often is the answer right when they do? Third, how often is the answer right when the model receives the marked evidence instead of the retrieved clips, with the same number of tokens and the same prompt?

Suppose the evidence is found for 60 percent of the questions, the accuracy with found evidence is 80 percent, and with the marked evidence 85 percent. Then search is the main problem. The remaining 15 percent are errors of seeing or reasoning, or wrong marks. The third measurement also removes distracting clips. So the step from 80 to 85 may come from fewer distractions, or from the fact that the questions with found evidence are a special selection.

**Exercise 153.6.** A spatial question asks "is the lamp to the left of the sofa?" Specify how the system should choose the frame of reference and what it should answer when the question is ambiguous.

*Solution.* Use what the question says. "As I enter the room" names a viewer, so compute left and right in the camera frame of that moment. "On the left wall" speaks about the room and uses its fixed directions, which first need a definition. If nothing is said, take the viewpoint of the newest frame that shows both objects and say so: "From where you stood at the door, the lamp was left of the sofa." If the user may have moved, give both answers or a relation that does not depend on the viewer: "The lamp is between the sofa and the window." The system should never choose silently, because the opposite viewpoint gives the opposite answer.

**Exercise 153.7.** Show that the attention-to-weight FLOP ratio in prefill is $Lhd_h n/P$, and find the prompt length at which the two are equal for $L=28$, $hd_h=3{,}584$, $P=7.6\times10^9$. How does grouped-query attention change your answer?

*Solution.* For the weights, each of $n$ tokens meets each of $P$ weights once. That is $Pn$ multiply–adds and $2Pn$ FLOPs.

For attention, the causal mask leaves about $n^2/2$ pairs. In each layer a pair needs $hd_h$ multiply–adds for the score and $hd_h$ for adding the values, so $n^2hd_h$ multiply–adds, or $2n^2hd_h$ FLOPs, for all pairs. For $L$ layers this is $2Ln^2hd_h$.

The ratio is $2Ln^2hd_h/(2Pn)=Lhd_hn/P$. It equals 1 at $n=P/(Lhd_h)=7.6\times10^9/(28\times3{,}584)=7.6\times10^9/100{,}352\approx75{,}700$ tokens.

Grouped-query attention does not change this count. The number of query heads is the same, and each still compares its query with all keys. Only the number of stored keys and values falls, which helps the memory and the decode speed.

**Exercise 153.8.** Under random masking with ratio $\rho$ over $T'$ temporal slots, what fraction of masked locations has the same location visible in the *adjacent* slots only, and why does tube masking make the copy shortcut impossible but not the interpolation shortcut?

*Solution.* A slot in the middle has two neighbours in time. Each hides the place with probability $\rho$, independently. Both hide it with probability $\rho^2$, so at least one shows it with probability $1-\rho^2$. For $\rho=0.9$ this is $0.19$.

Tube masking hides a place in all slots, so no moment shows it and it cannot be copied over time. But a place *beside* it in the same frame may be visible. On a smooth surface the missing patch can then be filled in from its neighbours. High ratios make visible neighbours rare, and large patches make the filling harder. So tube masking closes the first shortcut and only narrows the second.

**Exercise 153.9.** Prove that relevance-weighted facility location $f(S)=\sum_iw_i\max_{j\in S}s_{ij}$ with $s_{ij}\ge0$, $w_i\ge0$ and $f(\varnothing)=0$ is monotone and submodular.

*Solution.* Write $m_i(S)$ for the best similarity of frame $i$ to the chosen set, with $m_i(\varnothing)=0$. Adding a frame $j$ changes it to $\max(m_i(S),s_{ij})$, so the gain is $\max(0,s_{ij}-m_i(S))$.

*Monotone.* The gain is never negative, and neither are the weights. So adding a frame never lowers $f$.

*Submodular.* Let $A$ be a part of $B$. The maximum over a larger set is at least as large, so $m_i(A)\le m_i(B)$. Then $s_{ij}-m_i(A)\ge s_{ij}-m_i(B)$, and the same holds after cutting off at 0. So for each $i$ the gain from $j$ is at least as large for $A$ as for $B$. Multiplying by $w_i\ge0$ and adding over $i$ keeps the inequality. This is the definition of diminishing returns.

**Exercise 153.10.** A streaming model has a cache budget of $B$ exact entries, and questions refer to a past token chosen uniformly at random. Show that no eviction policy that ignores future questions can have expected recall above $B/N$ after $N$ tokens, and explain how consolidation and offloading escape the bound.

*Solution.* After $N$ tokens, any rule stores at most $B$ of them. The question picks one of the $N$ with equal chance and independently of the rule. Whatever set is stored, the chosen token is in it equal to the number stored divided by $N$, so at most $B/N$. If the rule uses random numbers, this holds for each result of them, and so also on average.

Consolidation leaves the assumption that each place stores one exact token. A place that describes several tokens can still show roughly where to look. The price is noise that grows with the group, as computed in the text. Offloading leaves the assumption that only $B$ tokens exist somewhere. Everything is kept in slower memory, and the price is the time to load it and the errors of the search.

**Exercise 153.11.** For 4-option multiple-choice questions, derive the share of rewarded answers that are lucky guesses when the model knows the answer with probability $\kappa$, and suggest two reward designs that reduce it.

*Solution.* The model is right in two ways. It knows the answer, with probability $\kappa$. Or it does not know and guesses right, with probability $(1-\kappa)/4$. The share of guesses among right answers is

```math
\frac{(1-\kappa)/4}{\kappa+(1-\kappa)/4}=\frac{1-\kappa}{4\kappa+1-\kappa}=\frac{1-\kappa}{1+3\kappa}.
```

For $\kappa=0.2$ this is $0.8/1.6=0.50$.

One remedy is to ask for an open answer that can be checked, such as a number, a time or a name. Another is to ask the same question twice with the options in a different order and to reward only two right answers. If the guesses are independent, a guess then passes with probability $1/16$. A third is to subtract points for wrong answers. With $+1$ and $-1/3$, a guess is worth $\frac14-\frac34\times\frac13=0$ on average.

**Exercise 153.12.** Two models score 61.0 and 63.0 percent on the same 900 questions and disagree on 160 of them. Is the difference significant at the 5 percent level?

*Solution.* They disagree on the share $d=160/900=0.178$ of the questions. The standard error of the difference is $\sqrt{0.178/900}=0.0141$, so $1.4$ points. The difference of 2 points is $2/1.41=1.42$ standard errors. The 5 percent level needs $1.96$, so the difference is not significant.

An exact check uses only the 160 questions with disagreement. A difference of 2 points is 18 questions, so one model wins 89 and the other 71. If both were equally good, each win would be a fair coin toss. A result at least as uneven as 89 to 71 has probability about $0.18$. Not significant does not mean that the models are equal. It means that 900 questions cannot decide.

### More practice, from easy to hard

We searched for published interview reports. Reports on question answering over hour-long video were not to be found. For video search there are two good sources, a machine-learning interview question collected by PracHub and the YouTube video search case of ByteByteGo. Question 13 above and Exercises 153.24 and 153.25 follow their themes with our own numbers and solutions. The other exercises are ours, built from what the chapter teaches.

**Exercise 153.13 (easy).** A 10-minute video is sampled at 0.5 frames per second. Two frames form a group, and each group gives 144 tokens. How many tokens are there, and how large is the cache at 57,344 bytes per token?

*Solution.* Ten minutes are 600 seconds, so there are $600\times0.5=300$ frames and 150 groups. They give $150\times144=21{,}600$ tokens. The cache needs $21{,}600\times57{,}344=1{,}238{,}630{,}400$ bytes, about 1.24 GB.

**Exercise 153.14 (easy).** A model sees "a man sits down" and "a man stands up". It averages its predictions over the frames. Why can it not tell the two apart, and name two repairs.

*Solution.* The second clip can contain the same frames as the first in the opposite order. An average gives the same result for every order, so both clips get the same prediction. Repairs: give the model motion, by optical flow or by filters that cover several frames, or give it the time of each frame and let attention compare them. A test for the repair is to play the clip backwards. The answer should change.

**Exercise 153.15 (easy).** The prediction is the interval from 30 to 50 seconds. The truth is 40 to 60. Compute tIoU and gIoU. Does the prediction count for R1@0.5?

*Solution.* They share $50-40=10$ seconds. Together they cover $20+20-10=30$, so $\text{tIoU}=10/30=0.33$. The smallest interval that contains both runs from 30 to 60 and is 30 long. There is no empty space, so gIoU is also $0.33$. The prediction does not reach $0.5$ and does not count.

**Exercise 153.16 (easy).** A 2D filter gives the value 20 on an image. It is inflated to four frames, as in I3D. What does the 3D filter give on a video that shows this image for four frames? What does it give if the last two frames are black, with all values 0 and no bias?

*Solution.* Each of the four copies has its weights divided by 4, so each frame contributes $20/4=5$. The still video gives $4\times5=20$, the same as the image. With two black frames the result is $5+5+0+0=10$. At the start this filter averages over time. It has to learn different weights for different frames before it can recognise motion.

**Exercise 153.17 (medium).** Prove that reservoir sampling with $B$ places keeps every one of the first $t$ items with probability $B/t$, for every $t\ge B$.

*Solution.* Use induction. For $t=B$ all items are stored, and $B/B=1$. Assume the claim for $t-1$. Item $t$ is accepted with probability $B/t$, so the claim holds for it. An older item was stored with probability $B/(t-1)$. It is thrown out only if item $t$ is accepted, with probability $B/t$, and exactly its place is chosen, with probability $1/B$. Together this is $1/t$. So it survives with probability $1-1/t=(t-1)/t$. The product is $\frac{B}{t-1}\times\frac{t-1}{t}=\frac Bt$.

**Exercise 153.18 (medium).** Greedy selection is not always the best. Three frames cover these moments, all of equal weight: A covers 1, 2, 3, 4. B covers 1, 2, 5. C covers 3, 4, 6. Two frames may be chosen. Compare greedy with the best choice and with the guarantee.

*Solution.* Greedy takes A first, with 4 moments. B then adds moment 5, and C would add moment 6, one each. The total is 5. The best choice is B and C, which cover all 6. Greedy reaches $5/6=0.83$ of the best. For two steps the guarantee is $1-(1-1/2)^2=0.75$, so this is allowed. The mistake was made at the first step: A looked best alone, but the other two together make it unnecessary.

**Exercise 153.19 (medium).** Two answers per question are sampled in GRPO. The rewards are the tIoU values 0.2 and 0.6. Compute the advantages, with the standard deviation taken over the two values. Then do the same for 0.02 and 0.06. What do you notice?

*Solution.* The average is $0.4$ and both values lie $0.2$ from it, so the standard deviation is $0.2$. The advantages are $-1$ and $+1$. In the second case the average is $0.04$, the deviation $0.02$, and the advantages are again $-1$ and $+1$. Dividing by the standard deviation removes the size of the rewards. A group of two poor answers pushes the model as strongly as a group with a good one. This helps early learning and makes noise in small differences stronger. If both rewards are equal, the deviation is 0, and implementations add a small number to the denominator so that the advantages become 0.

**Exercise 153.20 (medium).** A video has 25 frames per second and groups of 100 frames that begin with an I-frame, without B-frames. You need one frame per second. Which share of all frames must be decoded? What changes if you need only one frame every four seconds?

*Solution.* The frames needed in each group are 0, 25, 50 and 75. To reach frame 75, the frames 0 to 75 must be decoded, 76 of 100, so 76 percent. The other three are passed on the way. One frame every four seconds is one per group, and it can be the I-frame. Then only 1 percent is decoded. A quarter of the wanted frames cost one seventy-sixth of the decoding, because only one frame per group had to be complete.

**Exercise 153.21 (medium).** A video assistant uses sound and picture. On 200 questions that need the sound it scores 70 percent. With muted sound it scores 66. With the sound of another video it scores 67. What do you conclude, and what would you check next?

*Solution.* The answers hardly depend on the sound, although the questions need it. The model probably uses the picture, subtitles in the picture or general knowledge. The differences of 3 and 4 points may also be noise: with 200 questions the standard error of one score is $\sqrt{0.7\times0.3/200}=3.2$ points. Check first that the sound really reaches the model, by asking what is said in a clip with a black picture. A bug in the input would explain everything. Then check whether the questions really need the sound, by letting people answer them without it. If both are fine, the model neglects the sound. Train with examples in which only the sound contains the answer, and leave out the picture in a part of the training.

**Exercise 153.22 (hard).** CUSUM adds $0.5x-0.125$ per frame for a change of the mean from 0 to $0.5$ with standard deviation 1. A new sensor doubles the change to a mean of 1. How do the step and the average delay at threshold 6 change?

*Solution.* For a mean of $m$ after the change, the log-likelihood ratio is $-\frac12(x-m)^2+\frac12x^2=mx-\frac{m^2}2$. For $m=1$ the step is $x-0.5$. After the change the average of $x$ is $m$, so the average step is $m^2-m^2/2=m^2/2$. This is $1/8$ for $m=0.5$ and $1/2$ for $m=1$. The delay $h/D$ falls from about 48 to about 12 frames. Twice the signal gives a quarter of the delay. This is the simple estimate. It leaves out that the sum may already be above 0 when the change happens, and that it overshoots the threshold. In the experiment of this chapter, the measured delay for the first case was $39.4$ and not 48.

**Exercise 153.23 (hard).** Token A stands for one patch, token B for three. The similarity scores of a query with them are $\ln2$ and $0$. Compute the attention weights with and without proportional attention. Which ones agree with the unmerged tokens, if the three patches in B were identical?

*Solution.* Without correction the exponentials are 2 and 1, so the weights are $2/3$ and $1/3$. With the correction, $\log3$ is added to the score of B, and its exponential becomes 3. The weights are $2/5$ and $3/5$. Before merging there were four tokens with the exponentials 2, 1, 1, 1 and the sum 5. A received $2/5$ and the three patches together $3/5$. So the corrected version agrees exactly. Without it, merging would have changed the result, although no information was lost.

**Exercise 153.24 (interview, coding).** A search returns intervals with scores, and many overlap. Write a function that keeps the best interval, removes those that overlap it with a tIoU above a threshold, and continues with the rest. What is the cost, and when does the method fail?

*Solution.* This is temporal **non-maximum suppression**. Sort by score, then compare each interval with those already kept.

```python
def temporal_nms(items, threshold):
    """items: list of (start, end, score). Returns the kept items, best first."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must lie in [0, 1]")
    if any(e <= s for s, e, _ in items):
        raise ValueError("each interval needs end > start")
    kept = []
    for s, e, score in sorted(items, key=lambda x: -x[2]):
        ok = True
        for a, b, _ in kept:
            shared = max(0.0, min(e, b) - max(s, a))
            if shared / ((e - s) + (b - a) - shared) > threshold:
                ok = False
                break
        if ok:
            kept.append((s, e, score))
    return kept

found = [(10, 20, 0.9), (11, 21, 0.8), (30, 40, 0.7), (12, 14, 0.6)]
assert temporal_nms(found, 0.5) == [(10, 20, 0.9), (30, 40, 0.7), (12, 14, 0.6)]
assert temporal_nms([], 0.5) == []
print("temporal NMS keeps", temporal_nms(found, 0.5))
```

The second interval shares 9 seconds with the first and both cover 11, so its tIoU is $0.82$ and it is removed. The last one lies completely inside the first, but its tIoU is only $2/10=0.2$, so it stays. An interviewer may ask about this: if such short pieces are unwanted, divide the shared time by the shorter interval instead. Sorting costs $n\log n$, and the comparisons cost at most $n$ times the number of kept intervals, so $n^2$ in the worst case. The method fails when two real events overlap in time, because one of them is removed. Then lower scores instead of deleting, or compare only intervals with the same label.

**Exercise 153.25 (interview, design).** In the search system of Question 13, a user reports that the search "goal in the last minute" returns many goals, but not from the last minute. Where is the fault, and how do you repair it without training a new encoder?

*Solution.* The segment embedding describes what can be seen in six seconds. A goal in minute 5 looks like a goal in minute 90, so the information is not in the vector. A better encoder for segments cannot repair this, because the segment does not contain its place in the match. The information exists elsewhere: the time in the video, the match clock on the screen, the words of the commentator. So store such facts next to each segment. A small language model splits the query into a content part, "goal", and a condition, "last minute". The content part searches the vectors and the condition filters by the stored time. Note that the last minute of the match is not the last minute of the video, because an interview may follow. The clock on the screen is the better source. For evaluation, collect queries with conditions as a separate group, since the average over all queries would hide them.

**Exercise 153.26 (hard, open).** You have a budget of 64 frames for one hour. Method A searches with the question. Method B samples regularly. Method C uses 48 frames from A and 16 from B. Design an experiment that can show that C is *not* better than A.

*Solution.* State the claim first: "C gives more right answers than A at 64 frames." C can win only where search fails, so collect three groups of questions: those that name the event, those that point to a time near a named event ("just before…"), and those that ask about the whole hour. Mark the evidence. For each group measure how often the evidence is among the frames and how often the answer is right. Use the same model, the same prompt and the same frame size, and test on the same questions so that the comparison is paired. Decide the number of questions before: if A and C disagree on 15 percent of the questions, a difference of 3 points needs a standard error of about $1.1$ points for a power of 80 percent, because $3/(1.96+0.84)=1.07$. From $\sqrt{0.15/n}=0.0107$ we get $n\approx1{,}310$. Add two controls. One is A with 48 frames, which shows what the last 16 frames of A were worth. The other is A plus 16 random frames, which shows whether the regular spacing matters. The claim fails if the interval of C minus A contains 0 or lies below it. It is also possible that C wins in one group and loses in another. Then the right conclusion is to choose the method by the type of question.

### Check the small calculations of this chapter

The following script repeats the hand calculations. It stops with an error if one of them is wrong.

```python
import math
import numpy as np

def check_hand_numbers():
    ok = lambda a, b, tol: np.testing.assert_allclose(a, b, rtol=0, atol=tol)
    # vocabulary and token budget
    w = np.exp([1.0, 0.0]); w /= w.sum()
    ok(w, [0.731, 0.269], 5e-4); ok(w @ [10, 20], 12.69, 5e-3)
    assert (448 // 14) ** 2 // 4 == 256 and 1800 * 256 == 460_800
    assert 2 * 28 * 4 * 128 * 2 == 57_344 and 460_800 * 57_344 == 26_424_115_200
    assert 768 * 57_344 == 44_040_192 and 21_600 * 57_344 == 1_238_630_400
    # prefill and decode
    n, P, L, d = 460_800, 7.6e9, 28, 3584
    ok(P / (L * d), 76_000, 400); ok(2 * P * n, 7.0e15, 5e13); ok(2 * L * n**2 * d, 4.3e16, 5e14)
    ok((2 * P * n + 2 * L * n**2 * d) / 4e14, 124, 0.6)
    ok(2 * 0.6e9 * 1024 * 1800, 2.2e15, 2e13)
    ok([(15.2 + c) / 3.35 for c in (26.4, 52.8, 13.2, 6.6, 3.3, 0)], [12.4, 20.3, 8.5, 6.5, 5.5, 4.5], 0.05)
    # quantisation with four levels
    def q2(x):
        x = np.array(x); lo, step = x.min(), (x.max() - x.min()) / 3
        return lo + step * np.round((x - lo) / step)
    ok(q2([0.1, 0.3, -0.2, 8]), [-0.2, -0.2, -0.2, 8], 1e-12)
    ok(q2([0.1, 0.3, -0.2, 0.2]), [0.133, 0.3, -0.2, 0.133], 5e-4)
    # classical video models, attention pairs, rotary positions
    ok(np.mean([[0.6, 0.4], [0.1, 0.9]], axis=0), [0.35, 0.65], 1e-12)
    assert np.dot([-1, 0, 1], [2, 5, 8]) == 6
    assert (3 * 2) ** 2 == 36 and 3 * 2 * (2 + 3) == 30
    ok(64 * 256 / 320, 51, 0.3); ok(math.cos(0.5), 0.878, 5e-4); ok(2 * math.pi / 0.5, 12.6, 0.05)
    ok([1 - 0.9**2, 1 - 0.9**7, 1 - 0.95**7], [0.19, 0.52, 0.30], 5e-3)
    # state-space recursion and pairwise combination
    h = 0
    for u in (4, 2, 1): h = 0.5 * h + u
    assert h == 3
    # frame selection
    ok(8 / 56.25, 0.14, 3e-3)
    ok([0.5 * 0.88 - 0.5 * 0.95, 0.5 * 0.60 - 0.5 * 0.20], [-0.035, 0.20], 1e-12)
    ok([(0.9 * 0.88) ** 2 * (1 - 0.95**2), (0.9 * 0.6) ** 2 * (1 - 0.2**2)], [0.061, 0.280], 5e-4)
    sim = np.array([[1, 0.9, 0.1], [0.9, 1, 0.1], [0.1, 0.1, 1]])
    f = lambda S: sim[:, S].max(axis=1).sum()
    ok([f([0]), f([0, 1]), f([0, 2]), f([2])], [2.0, 2.1, 2.9, 1.2], 1e-12)
    cover = {"A": {1, 2, 3, 4}, "B": {1, 2, 5}, "C": {3, 4, 6}}
    assert len(cover["A"] | cover["B"]) == 5 and len(cover["B"] | cover["C"]) == 6
    # merging, positional bonus
    assert (1 * 2 + 3 * 6) / 4 == 5 and (1 * 4 + 3 * 8) / 4 == 7
    ok([sum(math.cos(t * D) for t in (1, 0.1, 0.01)) for D in (1, 10)], [2.54, 0.70], 5e-3)
    x = np.array([math.log(2), math.log(3)]); ok(np.exp(x) / np.exp(x).sum(), [0.4, 0.6], 1e-12)
    # streaming
    ok([math.sqrt(7 / 64), math.sqrt(22 / 64), 256 / 5744], [0.33, 0.59, 0.045], 5e-3)
    s, path = 0.0, []
    for v in (-0.25, 1.25, 0.25, 2.25, 1.25):
        s = max(0.0, s + 0.5 * v - 0.125); path.append(s)
    ok(path, [0, 0.5, 0.5, 1.5, 2.0], 1e-12)
    # intervals
    def iou(a, b, c, e):
        shared = max(0, min(b, e) - max(a, c)); union = b - a + e - c - shared; hull = max(b, e) - min(a, c)
        return shared / union, shared / union - (hull - union) / hull
    ok(iou(10, 20, 15, 25)[0], 1 / 3, 1e-12); ok(iou(0, 10, 15, 20)[1], -0.25, 1e-12)
    ok(iou(5, 15, 15, 20)[1], 0, 1e-12); ok(iou(30, 50, 40, 60), [1 / 3, 1 / 3], 1e-12)
    ok([0.125 / 0.625, 0.2 / 0.4, 0.9**8 + 0.1**8], [0.20, 0.50, 0.43], 5e-3)
    # graph walk on A - B - C
    T = np.array([[0, 0.5, 0], [1, 0, 1], [0, 0.5, 0]]); e = np.array([1.0, 0, 0]); r = e
    for _ in range(80): r = 0.5 * e + 0.5 * T @ r
    ok(r, [7 / 12, 1 / 3, 1 / 12], 1e-12); ok(0.95**5, 0.77, 5e-3)
    # retrieval across modalities, sound, space
    p = 1 / (1 + math.exp(-2)); ok([p, -math.log(p)], [0.881, 0.127], 5e-4)
    ok(np.mean([1, 1 / 2, 1 / 4]), 0.583, 5e-4)
    motion, sound = np.array([0, 1, 0, 0, 1, 0, 0, 0]), np.array([0, 0, 0, 1, 0, 0, 1, 0])
    assert [int(motion[:8 - k] @ sound[k:]) for k in (0, 2)] == [0, 2]
    assert sum(25 < 100 - t for t in range(50, 100, 5)) == 5
    # evaluation and systems
    order = [2, 1, 3, 4]; pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    ok(sum(1 if order[i] < order[j] else -1 for i, j in pairs) / 6, 0.67, 5e-3)
    ok([math.sqrt(0.24 / m) for m in (500, 900, 2700)], [0.022, 0.016, 0.009], 6e-4)
    ok([math.sqrt(0.17 / 900), math.sqrt(0.21 / 200)], [0.014, 0.032], 5e-4)
    ok([31 / 60, 76 / 100, 5e6 * 3600 / 8 / 1e9, 3600 * 2048 / 1e6], [0.52, 0.76, 2.25, 7.4], 5e-3 + 0.03)
    ok(math.sqrt(0.784 * 0.216 / 500), 0.018, 5e-4)
    # question 5, question 13, exercise 26
    ok((2 * P * 1e4 + 2 * L * 1e8 * d) / 4e14, 0.43, 5e-3)
    ok([3e9 * 1024 / 1e12, 3e9 * 64 / 1e9, 1 / 61 + 1 / 63, 1 / 61], [3.07, 192, 0.0323, 0.0164], 5e-3)
    ok(0.15 / (0.03 / 2.80) ** 2, 1310, 5)

check_hand_numbers()
print("all hand calculations of the small examples are confirmed")
```

## Fundamentals and follow-up

### Long-video token budgets

**Fundamentals.** A tokenizer produces 16 tokens for each of 100 sampled frames. How many visual tokens enter the model before compression?

**Follow-up.** A policy retains one token per frame, reducing visual length from 1,600 to 100. For full self-attention over visual tokens only, how does the number of query-key pairs change?

### Worked solutions

**Fundamentals.** It receives $16\cdot100=1600$ visual tokens. Text and special tokens would add to that count.

**Follow-up.** Pair count is the square of sequence length because every query considers all keys. The ratio is $(1600/100)^2=256$, so the compressed visual attention computes one 256th as many pairs. This measures pair count under the stated visual-only model. Test temporal localization on brief events to see what the compressed sequence preserves.

## Further reading

Peiran Wu et al., "MARC: memory-augmented RL token compression for efficient video understanding" (ICLR 2026); Peiran Wu et al., "O-MARC: omni memory-augmented compression distillation for efficient video understanding" (2026); Yunze Liu et al., "OmniRetriever: any-to-any audio-video-text retrieval via fusion-as-teacher distillation" (2026); Jiazheng Li et al., "Bridging modalities, spanning time: structured memory for ultra-long agentic video reasoning" (MAGIC-Video, 2026); the SpatialMem paper on metric-anchored 3D memory for egocentric video (2026); Junxiao Shen, John Dudley and Per Ola Kristensson, "Encode-Store-Retrieve" (2023); Wenqi Zhou et al., "X-LeBench" (Findings of EMNLP 2025); Peiran Wu et al., "ST-Think" (WACV 2026); Yunze Liu et al., "VideoMAP: toward scalable Mamba-based video autoregressive pretraining" (2025); Zihan Ding et al., "Prompt-driven agentic video editing system" (2025); Zhan Tong et al., "VideoMAE" (NeurIPS 2022); Adrien Bardes et al., "Revisiting feature prediction for learning visual representations from video" (V-JEPA, 2024); Albert Gu and Tri Dao, "Mamba: linear-time sequence modeling with selective state spaces" (2023); Kunchang Li et al., "VideoMamba" (ECCV 2024); Daniel Bolya et al., "Token merging: your ViT but faster" (ICLR 2023); Liang Chen et al., "An image is worth 1/2 tokens after layer 2" (FastV, ECCV 2024); Yanwei Li et al., "LLaMA-VID" (ECCV 2024); Enxin Song et al., "MovieChat" (CVPR 2024); Peng Wang et al., "Qwen2-VL" (2024), for M-RoPE and dynamic resolution; Bernal Jiménez Gutiérrez et al., "HippoRAG" (NeurIPS 2024); Rohit Girdhar et al., "ImageBind" (CVPR 2023); Kristen Grauman et al., "Ego4D" (CVPR 2022); Karttikeya Mangalam et al., "EgoSchema" (NeurIPS 2023 Datasets and Benchmarks); Jihan Yang et al., "Thinking in space" (VSI-Bench, CVPR 2025); Chaoyou Fu et al., "Video-MME" (2024); Haoning Wu et al., "LongVideoBench" (NeurIPS 2024 Datasets and Benchmarks); Jie Lei et al., "Detecting moments and highlights in videos via natural language queries" (QVHighlights and Moment-DETR, NeurIPS 2021). On serving costs: Zirui Liu et al., "KIVI: a tuning-free asymmetric 2bit quantization for KV cache" (ICML 2024); Woosuk Kwon et al., "Efficient memory management for large language model serving with PagedAttention" (SOSP 2023); Shangzhe Di et al., "Streaming video question-answering with in-context video KV-cache retrieval" (ReKV, ICLR 2025). On positions: Jianlin Su et al., "RoFormer" (2021); Xilin Wei et al., "VideoRoPE: what makes for good video rotary position embedding?" (ICML 2025); Qwen Team, "Qwen2.5-VL technical report" (2025) and "Qwen3-VL technical report" (arXiv:2511.21631, 2025; its timestamp and interleaved-M-RoPE design was read from the abstract, summaries and the `transformers` implementation); Jin Xu et al., "Qwen2.5-Omni technical report" (2025), for TMRoPE and time interleaving. On pretraining: Mido Assran et al., "V-JEPA 2: self-supervised video models enable understanding, prediction and planning" (arXiv:2506.09985, 2025; figures from the abstract). On selection and pruning: Jaime Carbonell and Jade Goldstein, "The use of MMR, diversity-based reranking" (SIGIR 1998); Alex Kulesza and Ben Taskar, "Determinantal point processes for machine learning" (2012); George Nemhauser, Laurence Wolsey and Marshall Fisher, "An analysis of approximations for maximizing submodular set functions" (1978); Qizhe Zhang et al., "[CLS] attention is all you need for training-free visual token pruning" (FasterVLM, arXiv:2412.01818, 2024); Zichen Wen et al., "Token pruning in multimodal large language models: are we solving the right problem?" (Findings of ACL 2025). On streaming: Guangxuan Xiao et al., "Efficient streaming language models with attention sinks" (StreamingLLM, ICLR 2024); Zhenyu Zhang et al., "H2O: heavy-hitter oracle for efficient generative inference" (NeurIPS 2023); Joya Chen et al., "VideoLLM-online: online video large language model for streaming video" (CVPR 2024); "StreamingVLM: real-time understanding for infinite video streams" (arXiv:2510.09608, 2025; ICLR 2026); Junbo Niu et al., "OVO-Bench" (CVPR 2025); E. S. Page, "Continuous inspection schemes" (1954) and Gary Lorden, "Procedures for reacting to a change in distribution" (1971), for CUSUM and its optimality. On long context: Peiyuan Zhang et al., "Long context transfer from language to vision" (LongVA, 2024); Yuanhan Zhang et al., "Video instruction tuning with synthetic data" (LLaVA-Video-178K, 2024). On grounding and RL: Mayu Otani et al., "Uncovering hidden challenges in query-based video moment retrieval" (BMVC 2020); Shuhuai Ren et al., "TimeChat" (CVPR 2024); Ye Wang et al., "Time-R1", first posted as "TimeZero" (arXiv:2503.13377, 2025); Kaituo Feng et al., "Video-R1: reinforcing video reasoning in MLLMs" (arXiv:2503.21776, 2025); Zhihong Shao et al., "DeepSeekMath" (2024), for GRPO. On egocentric and spatial tasks: Santhosh Kumar Ramakrishnan, Ziad Al-Halah and Kristen Grauman, "NaQ: leveraging narrations as queries to supervise episodic memory" (CVPR 2023); Yining Hong et al., "3D-LLM" (NeurIPS 2023); Jiangyong Huang et al., "An embodied generalist agent in 3D world" (LEO, ICML 2024); Ellis Brown et al., "Benchmark designers should 'train on the test set' to expose exploitable non-visual shortcuts" (arXiv:2511.04655, 2025; figures from the abstract). On models before transformers: Karen Simonyan and Andrew Zisserman, "Two-stream convolutional networks for action recognition in videos" (NeurIPS 2014); Joao Carreira and Andrew Zisserman, "Quo vadis, action recognition?" (I3D, CVPR 2017); Christoph Feichtenhofer et al., "SlowFast networks for video recognition" (ICCV 2019). On video search as an interview question: PracHub, ["Design a scalable video search system"](https://prachub.com/interview-questions/design-a-scalable-video-search-system), and ByteByteGo, ["YouTube video search"](https://bytebytego.com/courses/machine-learning-system-design-interview/youtube-video-search). Chapters 14, 16, 17, 19, 25, 26, 34, 36, 42, 44, 50, 51, 82, 85, 151, 152, 157, 158 and 160 develop related topics.
