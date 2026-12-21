# Building multimodal language models: architectures, data engines and training infrastructure

Consider a model asked to read the total on an invoice. To answer correctly it must receive an image sharp enough to keep the small print, turn that image into features the language model can use, and learn from examples where reading the image matters. A larger language model can still fail if preprocessing has already erased the price.

A **modality** is a kind of input or output, such as text, an image, or audio. A **multimodal language model** processes more than one of these. A photograph might be divided into patches, which a vision encoder converts into vectors. A connector then adapts those vectors to the model that produces the answer. The same system also needs training data that pairs the right media with the right descriptions, and enough compute to handle examples that vary from one image to a long video. This chapter follows decisions about those representations, the training examples that teach the model to use them, and the cost of serving them.

```python
import hashlib
import math
import numpy as np
rng = np.random.default_rng(158)
```

## Architectures

### The vision encoder

A **vision encoder** turns pixels into a sequence of vectors. A vision transformer can divide a photo into a grid of patches, project each patch to a vector and give each vector a position. Its attention layers let a patch draw information from the rest of the image. When an answer depends on the bottom row of a table, the connector may need patch-level features from that part of the image. A single vector pooled over the page is easier to pass to the language model, but it may conceal where a figure appeared.

Many systems begin with an encoder trained on paired images and captions. This **contrastive pretraining** rewards an image and its own caption for having more similar representations than an image and an unrelated caption. Candidate encoders may be compared by reading accuracy, localisation error and visual-token cost. An encoder whose parameters stay fixed is called **frozen**. Freezing keeps training cheaper. Updating the encoder gives it a chance to improve on fine detail in the downstream data. Some encoders restrict most layers to nearby patches and use a few layers that view the whole page. Studies of Prismatic VLMs, Idefics2 and Cambrian-1 compare choices such as resolution, layer selection and combining encoders.

### Contrastive objectives, derived

In a batch of $B$ matched image–caption pairs, let $c_{ij}$ be the cosine similarity of image $i$ and text $j$. For unit-length vectors, cosine similarity is their dot product. A learned scale $\kappa$ makes the score $s_{ij}=\kappa c_{ij}$. The image-to-text softmax divides the exponential of each score by the sum of those exponentials for the same image. The matched caption of image $i$ has probability

```math
q_{ii}=\frac{\exp(s_{ii})}{\sum_{j=1}^B\exp(s_{ij})},\qquad
\mathcal L_B=-\frac1B\sum_{i=1}^B\log q_{ii}.
```

If all scores are equal, every caption gets probability $1/B$ and the loss is $\log B$. If each matched caption gets probability close to one, the loss approaches zero. Under the InfoNCE sampling assumptions, draw a positive caption from the image's conditional distribution and draw the other captions independently from their marginal distribution. The expected row loss then gives the mutual-information lower bound $I(\text{image};\text{text})\ge\log B-\mathbb E[\mathcal L_B]$. Mutual information measures how much observing one variable reduces uncertainty about the other. The bound can certify at most $\log B$ nats because the loss is nonnegative. This ceiling is about 2.8 nats at $B=16$, 6.9 at 1,024 and 10.4 at 32,768. It is a limit on the certificate. Downstream accuracy still needs to be measured. [Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748)

The row denominator couples the pair losses. One way to compute a global softmax is to collect embeddings from all workers and multiply them in a single batch. A blocked implementation can instead accumulate the normalising sums across pieces and recompute scores for the backward pass. In either case all chosen negatives must contribute to the denominator.

SigLIP assigns each pair its own binary loss. Let $y_{ij}=+1$ for a matched pair and $-1$ otherwise, let $b$ be a bias, and define the sigmoid $\sigma(x)=1/(1+e^{-x})$. Its loss is $-\frac1B\sum_{i,j}\log\sigma(y_{ij}(\kappa c_{ij}+b))$. Each summand uses one score and one label. A worker can process blocks of caption embeddings and add the resulting losses, with no row denominator. The synthetic retrieval laboratory below compares the two objectives across batches of 16, 128 and 1,024 pairs. The held-out rank-1 scores differ by at most about one percentage point in this toy problem. Larger-scale training comparisons belong to the paper's setting. [SigLIP](https://arxiv.org/abs/2303.15343)

**What the encoder's layers carry, and how newer encoders change it.** Contrastive training optimises only a global embedding, so the last layers specialise towards whatever the pooled vector needs and patch features lose spatial detail; vision–language models therefore take features from the penultimate or an earlier layer, and combine several layers or encoders when dense detail matters. SigLIP 2 (Tschannen et al., 2025) adds to the sigmoid loss a captioning decoder with localisation tasks (from LocCa) and self-distillation with masked prediction (from SILC), which its authors report improves dense features, OCR and localisation; it also offers a native-aspect-ratio variant (NaFlex) and multilingual data (from the paper's abstract and release notes). The general lesson is that an encoder for a multimodal LLM should be selected by the downstream LLM's performance on dense tasks, not by zero-shot classification accuracy.

```python
import torch
import torch.nn.functional as F
torch.set_num_threads(4)
def contrastive_lab():
    g = torch.Generator().manual_seed(1581)
    N, D, k = 30000, 64, 24
    z = torch.randn(N, k, generator=g)
    img = z @ torch.randn(k, D, generator=g) + 6.0 * torch.randn(N, D, generator=g)
    txt = z @ torch.randn(k, D, generator=g) + 6.0 * torch.randn(N, D, generator=g)
    test = torch.arange(N - 2000, N)
    def r1(a, b):
        s = F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T
        return (s.argmax(1) == torch.arange(len(a))).float().mean().item()
    out = {}
    for loss_name in ("softmax", "sigmoid"):
        for B in (16, 128, 1024):
            torch.manual_seed(1582)
            fi, ft = torch.nn.Linear(D, 32), torch.nn.Linear(D, 32)
            log_t = torch.nn.Parameter(torch.tensor(math.log(10.0))); bias = torch.nn.Parameter(torch.tensor(-math.log(B)))
            opt = torch.optim.Adam(list(fi.parameters()) + list(ft.parameters()) + [log_t, bias], 3e-3)
            steps = max(300, 300 * 1024 // B // 4)
            for _ in range(steps):
                b = torch.randint(0, N - 2000, (B,))
                u, w = F.normalize(fi(img[b]), dim=-1), F.normalize(ft(txt[b]), dim=-1)
                logits = log_t.exp() * u @ w.T
                if loss_name == "softmax":
                    loss = 0.5 * (F.cross_entropy(logits, torch.arange(B)) + F.cross_entropy(logits.T, torch.arange(B)))
                else:
                    y = 2 * torch.eye(B) - 1
                    loss = -F.logsigmoid(y * (logits + bias)).sum() / B
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad(): out[(loss_name, B)] = r1(fi(img[test]), ft(txt[test]))
    for B in (16, 128, 1024):
        print("batch %4d: image->text R@1 on 2,000 held-out pairs: softmax %.3f, sigmoid %.3f" % (B, out[("softmax", B)], out[("sigmoid", B)]))
    for B in (16, 128, 1024, 32768):
        print("  InfoNCE mutual-information bound saturates at log B = %.1f nats for B = %d" % (math.log(B), B))
contrastive_lab()
```

### Resolution: tiling or native

Two strategies handle images of arbitrary size. **Tiling** (as in LLaVA-NeXT) resizes the image to a grid of fixed-size tiles (for example 336 by 336 pixels), encodes each with the ViT at its pretraining resolution, and adds a low-resolution thumbnail for global context; it reuses a fixed-resolution encoder but wastes tokens on padding and distorts aspect ratios. **Native resolution** (NaViT, Dehghani et al., 2023; Qwen2-VL) trains the ViT with two-dimensional rotary position embeddings on images at their own aspect ratio and size, packing patches of different images into one sequence, and typically merges each 2 by 2 block of patch tokens into one before the language model. The laboratory compares the token counts of a LLaVA-NeXT-style tiling (576 tokens per tile, at most six tiles plus a thumbnail) with a native scheme with 2 by 2 merging and a cap of about one megapixel: a 336 by 336 image costs 1,152 tokens tiled against 144 native; a 1,344 by 896 photo 4,032 against 1,276; an A4 page scanned at 300 dpi 4,032 against 1,290 (both schemes downscale it, which may lose small print); and a wide banner (1,920 by 200) 4,032 against 483. Part of the native scheme's advantage comes from merging rather than from native resolution itself; the comparison shows that token cost, which dominates inference cost, is an architectural choice.

```python
def tiled_tokens(w, h, tile=336, patch=14, max_tiles=6):
    nx, ny = math.ceil(w / tile), math.ceil(h / tile)
    while nx * ny > max_tiles:                       # shrink the grid to the tile budget
        if nx >= ny: nx -= 1
        else: ny -= 1
    return (nx * ny + 1) * (tile // patch) ** 2        # tiles plus a global thumbnail
def native_tokens(w, h, patch=14, merge=2, max_pixels=1_003_520):
    scale = min(1.0, math.sqrt(max_pixels / (w * h)))
    w2 = max(patch * merge, round(w * scale / (patch * merge)) * patch * merge)
    h2 = max(patch * merge, round(h * scale / (patch * merge)) * patch * merge)
    return (w2 // patch) * (h2 // patch) // merge ** 2
for (w, h) in ((336, 336), (1344, 896), (2480, 3508), (1920, 200)):
    print("%4dx%4d image: tiling %5d tokens, native resolution %5d tokens" % (w, h, tiled_tokens(w, h), native_tokens(w, h)))
```

**How much resolution text needs.** The controlled comparisons support a simple ordering: MM1 (McKinzie et al., 2024) found that image resolution had the largest effect on downstream results, followed by the encoder's size and pretraining data, with connector design comparatively negligible. The arithmetic of documents explains why. With an x-height of about half the point size, 10-point text on an A4 page scanned at 300 dpi and resized to a 1-megapixel budget has an x-height of 7.1 pixels, half of a 14-pixel patch; 8-point text has 5.7 pixels. At a quarter megapixel these fall to 3.5 and 2.8 pixels, below what any recogniser can read reliably, and at 4 megapixels they rise to 14.1 and 11.3 pixels, at the cost of 5,102 visual tokens instead of 1,275 (after 2 by 2 merging), as the laboratory computes. Document-heavy models therefore allow a larger pixel budget for documents than for photos, or crop and zoom into regions on demand. **Pixel shuffle** (as in InternVL), which moves each 2 by 2 block of patch features into the channel dimension before the projector, is a lossless rearrangement; the compression happens in the projector that maps the four-times-wider features to one token, which is learned and so keeps what training finds useful.

```python
for budget_mp, label in ((0.25, "0.25 MP"), (1.0, "1 MP"), (4.0, "4 MP")):
    scale = math.sqrt(budget_mp * 1e6 / (2480 * 3508))                         # an A4 page scanned at 300 dpi
    for pt in (8, 10):
        x_height_mm = pt * 0.3528 * 0.5                                         # x-height about half the point size
        px = x_height_mm / 25.4 * 300 * scale
        print("A4 page at %-7s: %2d-pt text has an x-height of %4.1f px (%.2f of a 14-px patch); %5d visual tokens after 2x2 merging"
              % (label, pt, px, px / 14, int(budget_mp * 1e6 / 14 ** 2 / 4)))
```

### Connectors and fusion

The **connector** maps visual features into the language model. A two-layer multilayer perceptron applied to each visual token (LLaVA; Liu et al., 2023) is simple and strong; a **resampler** with a fixed number of learned queries attending to the visual features (the Q-Former of BLIP-2, Li et al., 2023; the Perceiver resampler of Flamingo, Alayrac et al., 2022) compresses any number of visual tokens to a fixed budget, at some loss of fine detail; **cross-attention layers** inserted into the language model (Flamingo; some Llama vision models) keep the language model's sequence short by letting text attend to visual features without placing them in the sequence. Comparative studies have found that, given enough visual tokens, the simple projector performs as well as more elaborate connectors, so the number of visual tokens and the data matter more than the connector's form.

**Why the connector matters less than expected.** The connector's output is consumed by a language model with billions of parameters that can learn to use whatever representation arrives, so the connector's form is secondary to the information it passes through: the number of visual tokens and the encoder's features. A resampler with $Q$ learned queries of width $d$ is an information bottleneck of $Q$ vectors whatever the image size, which is acceptable for natural images and harmful for documents; the MLP projector keeps every token. MM1's ablations (average pooling, attention pooling and a convolutional abstractor at equal token counts) and Cambrian-1's comparisons point the same way: given the token count, connector design changes results little. Where connectors do matter is in *spatial* compression: methods that pool neighbouring tokens (convolutional abstractors, pixel shuffle followed by an MLP, Cambrian-1's spatial vision aggregator) preserve local structure, while global resamplers mix it.

**Early fusion** removes the separate encoder: images are tokenised into discrete codes (Chameleon) or fed as raw patches (Fuyu) into one transformer trained on interleaved sequences from the start, which allows generating images as well as reading them. **Unified understanding and generation** models combine next-token prediction for text with diffusion or discrete-token generation for images in one model (Transfusion, Zhou et al., 2025; Emu3; Janus, which uses separate visual encoders for understanding and generation because the two benefit from different representations).

### Audio, video and omni models

Audio enters through a speech encoder (often Whisper's), whose frames are projected like visual tokens; video adds time (Chapter 153). **Omni** models that perceive text, image, audio and video together must align modalities in time: Qwen2.5-Omni's time-aligned multimodal rotary embedding interleaves audio and video tokens by timestamp and splits the model into a "thinker" that produces text and a "talker" that produces streaming speech (Chapter 159 treats speech generation). Each added modality multiplies data-pipeline and evaluation work and raises the question of interference: training on one modality can degrade another, which is measured by keeping per-modality benchmarks in every evaluation.

### Long context and reasoning

Documents, multi-image conversations and video push sequence lengths to hundreds of thousands of tokens. Positional extension methods (position interpolation, YaRN; Chapter 17), efficient attention kernels, context parallelism during training, and visual token compression keep this tractable. Reasoning ability, inherited from the language model and strengthened by chain-of-thought data and reinforcement learning with verifiable rewards on visual mathematics, charts and grounding (Chapters 36 and 152), increasingly distinguishes models; the main multimodal-specific failure is reasoning on misperceived inputs.

### Mixture-of-experts multimodal models

Mixture-of-experts (MoE) language models (Chapter 20) replace each MLP with $E$ experts and a router that sends each token to its top-$`k`$ experts, so parameters grow without growing per-token compute. Multimodal models adopted them quickly: MM1 trained MoE variants, DeepSeek-VL2 uses an MoE language model, Qwen3-VL is released in dense and MoE versions (30B with 3B active and 235B with 22B active parameters), and Llama 4 combines MoE with early fusion of image tokens. Images create a routing problem that text alone does not. A single image contributes hundreds to thousands of tokens that are similar to each other, so the router tends to send them to a few experts, and the share of image tokens varies widely between batches. Experts have a fixed **capacity** of $c\cdot n/E$ tokens per batch for capacity factor $c$; tokens beyond it are dropped (passed through the residual connection unprocessed) or rerouted. The laboratory routes 8,192 tokens over 8 experts, with image tokens preferring two experts: at 20 percent image tokens the busiest expert has 1.35 times the mean load and 2.2 percent of tokens are dropped at capacity factor 1.25; at 50 percent, 1.92 times and 16.3 percent; at 80 percent, 2.44 times and 29.1 percent. The Switch-Transformer balancing loss $E\sum_if_iP_i$ (fraction of tokens routed to expert $i$ times the mean router probability for it), which equals 1 when balanced, rises from 1.04 to 1.71, so it detects the problem, but enforcing it pushes image tokens onto experts that do not suit them. Remedies are dropless routing with variable-size expert batches, balancing per modality, modality-specific or shared experts, and batching that keeps the image-token share stable.

```python
rm = np.random.default_rng(1583)
E, cap_factor = 8, 1.25
for frac_img in (0.2, 0.5, 0.8):
    n = 8192; img_tok = rm.random(n) < frac_img
    p_img = np.array([0.35, 0.35, 0.1, 0.1, 0.025, 0.025, 0.025, 0.025])       # image tokens prefer two experts
    p_txt = np.full(E, 1 / E)
    choice = np.where(img_tok, rm.choice(E, n, p=p_img), rm.choice(E, n, p=p_txt))
    load = np.bincount(choice, minlength=E); capacity = int(cap_factor * n / E)
    dropped = np.maximum(load - capacity, 0).sum() / n
    f = load / n; P = np.where(img_tok[:, None], p_img, p_txt).mean(0)
    print("image-token share %.1f: max expert load %.2fx the mean, tokens dropped at capacity factor 1.25: %.1f%%, Switch balance loss %.2f (1 = balanced)"
          % (frac_img, load.max() / (n / E), 100 * dropped, E * (f * P).sum()))
```

## Training stages

A typical recipe has four stages. **Alignment**: train only the connector on image–caption pairs with the encoder and language model frozen, so that visual tokens land in the language model's embedding space. **Multimodal pretraining**: unfreeze more (often everything) and train on a large mixture of captions, interleaved image–text documents, OCR and document data, charts, grounding and video, while continuing text-only data to preserve language ability. **Supervised fine-tuning**: instruction-following conversations, visual question answering, reasoning traces, and task formats. **Preference and reinforcement learning**: reduce hallucination and improve helpfulness with preference optimisation (Chapter 36) and improve reasoning with verifiable rewards. The loss is next-token prediction on text tokens only; visual tokens are inputs, not targets, unless the model also generates images. Learning rates for the vision encoder are usually lower than for the connector, and the language model's text ability is monitored throughout because multimodal training can erode it.

**A concrete recipe, with reasons.** The LLaVA-1.5 recipe is a useful baseline to know in numbers: in the alignment stage only the MLP projector is trained, on about 558,000 caption pairs, at learning rate $10^{-3}$ and batch size 256, which is high because a freshly initialised projector must move far and nothing else can be damaged; in instruction tuning the projector and language model are trained together on about 665,000 conversations at learning rate $2\times10^{-5}$ and batch size 128, the usual range for fine-tuning a 7- or 13-billion-parameter language model, with a cosine schedule and a few percent of warm-up, for one epoch. Later recipes add stages and unfreeze the encoder at a learning rate several times lower than the language model's, because the encoder's pretrained features are valuable and easily damaged by large updates from a noisy multimodal loss. MM1's data ablations found that captions drive zero-shot captioning performance, interleaved documents drive few-shot and multi-image performance, and text-only data preserves language ability and few-shot behaviour, and its final mixture combined all three (about 45 percent captions, 45 percent interleaved and 10 percent text, as reported). LLaVA-OneVision trains a curriculum from single images to multiple images and video, so that skills transfer from abundant image data to scarce video data; Molmo (Deitke et al., 2024) showed that a fully open model trained on newly collected human data, including dense captions that annotators spoke aloud rather than typed and pointing annotations, can be competitive without distilling from proprietary models. Each of these is evidence about data, not about architecture, which is where most of the remaining gains have been found.

## The data engine

### Sources

Image–text pairs from the web (alt text; LAION-5B, Schuhmann et al., 2022; DataComp, Gadre et al., 2023) give scale but noisy, short captions; **interleaved** web documents (OBELICS, MMC4) teach multi-image reasoning and in-context use; **OCR, document, chart and table** data, much of it rendered synthetically with known ground truth, teach reading; **grounding** data (boxes, points, referring expressions) teach localisation; **video–text** data with transcripts and captions teach temporal understanding; and **instruction** data, written by people or generated by strong models and verified, teach the conversational format and reasoning.

### Cleaning and filtering

Filtering often matters more than scale: DataComp showed that, at fixed compute, the choice of filtering method changes downstream accuracy substantially, and that filtering by the similarity of image and caption embeddings (CLIP score) with a well-chosen threshold is a strong baseline. A pipeline removes corrupt and tiny images, detects languages, filters unsafe content and personal data (faces, licence plates, documents), excludes content whose licence or robots directives forbid use, removes images and text overlapping with evaluation benchmarks (**decontamination**), and **deduplicates**.

**How filtering works and what it buys.** CLIP-score filtering computes, for each pair, the cosine similarity between the image's and the caption's embeddings under a pretrained contrastive model and keeps pairs above a threshold or in the top fraction; in DataComp's experiments keeping roughly the top 30 percent by CLIP score was a strong baseline, and combining it with image-based clustering that keeps images similar to a target distribution was better. The filter's model determines what survives: a CLIP filter keeps pairs that CLIP already understands, which biases the data towards the filter's own knowledge and against unusual but correct pairs, and against non-English text. Data filtering networks (Fang et al., 2023) train the filter itself on a small set of high-quality pairs and found that a filter's quality as a filter is not predicted by its accuracy as a classifier, so filters should be evaluated by the models trained on their output. Quality classifiers (aesthetics, text-in-image detectors, watermark detectors) and rules (minimum size, aspect ratio, caption length, language) complete the pipeline. Safety and privacy filters detect unsafe content, faces, licence plates and documents with personal data, and are tuned for recall at the cost of discarding some acceptable data, because errors in the other direction are not recoverable after training.

Deduplication at web scale uses hashing. A shingle is a substring of fixed length. For two shingle sets $A$ and $B$ whose union is nonempty, Jaccard similarity is $s=|A\cap B|/|A\cup B|$. Imagine a random ordering of all the possible shingles. The first element of $A\cup B$ in that ordering is equally likely to be any element of the union. The minima of $A$ and $B$ agree exactly when that first element is in the intersection. This gives a match probability of $s$ for one ideal random permutation. MinHash estimates $s$ by averaging matches across multiple orderings. The laboratory uses inexpensive affine hashes as an approximation to those orderings. In the laboratory, two captions differing by two words have Jaccard similarity 0.64 and a 256-hash MinHash estimate of 0.64; an unrelated caption 0.01 and 0.01. Comparing all pairs is infeasible at billions of documents, so **locality-sensitive hashing** splits the signature into $b$ bands of $r$ rows and makes two documents candidates if any band matches exactly, which under independent ideal MinHash rows happens with probability $1-(1-s^r)^b$ for similarity $s$: with 32 bands of 8 rows, pairs at similarity 0.5 become candidates with probability 0.12, at 0.7 with 0.85 and at 0.8 with 0.997, a steep threshold chosen by $b$ and $r$. Images are deduplicated with perceptual hashes (robust to resizing and compression) or by clustering embeddings, which also finds semantic near-duplicates (the same meme with different text).

```python
def shingles(text, k=5): return {text[i:i + k] for i in range(len(text) - k + 1)}
P = (1 << 61) - 1                                      # a Mersenne prime for universal hashing
A_ = [int(a) for a in rng.integers(1, P, 256)]; B_ = [int(b) for b in rng.integers(0, P, 256)]
def h64(s): return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")
def minhash(sh):
    if not sh:
        return None
    hs = [h64(s) for s in sh]
    return np.array([min((a * h + b) % P for h in hs) for a, b in zip(A_, B_)])
base = "the quick brown fox jumps over the lazy dog while the cat watches from the window sill " * 3
near = base.replace("lazy", "sleepy").replace("window", "kitchen")
other = "a completely different caption about a red bicycle parked beside a blue door in the rain " * 3
sb, sn, so = shingles(base), shingles(near), shingles(other)
def jac(a, b):
    union = a | b
    return len(a & b) / len(union) if union else None

assert minhash(shingles("cat")) is None
assert jac(set(), set()) is None
assert jac(set(), {"abcde"}) == 0.0
mb, mn, mo = minhash(sb), minhash(sn), minhash(so)
print("Jaccard near-duplicate %.2f (MinHash estimate %.2f); unrelated %.2f (estimate %.2f)"
      % (jac(sb, sn), np.mean(mb == mn), jac(sb, so), np.mean(mb == mo)))
b_, r_ = 32, 8                                        # 32 bands of 8 rows = 256 hashes
for s in (0.5, 0.7, 0.8, 0.9):
    print("pair with Jaccard %.1f becomes a candidate with probability %.3f" % (s, 1 - (1 - s ** r_) ** b_))
```

A caption shorter than the shingle length has no shingles. This pipeline does not place it in a MinHash band. Two different short captions can both have empty shingle sets, so using a shared empty signature would make them look identical. Compare normalized short captions directly or use a separately calibrated short-text method. The laboratory reports no Jaccard score for two empty sets and zero when only one set is empty. This policy distinguishes absence of evidence from visible disagreement.

### Recaptioning, synthesis and annotation

Alt text describes what the page author wanted, not what the image shows. **Recaptioning** with a strong captioner produces detailed, accurate descriptions and was shown to improve both text-to-image generation (DALL·E 3) and understanding (ShareGPT4V; Chen et al., 2024); the risk is that captioner errors and stylistic habits are learned at scale, so captions are spot-checked, the captioner is evaluated for hallucination, and a share of original text is kept. **Synthetic** data renders charts, tables, documents and diagrams with known content, generates question–answer pairs from them, and produces reasoning traces verified by programs; it is precise but can be narrow, so it is mixed with real data. **Human annotation** remains essential for evaluation sets, preferences and hard cases; quality control uses clear guidelines, qualification tests, gold questions with known answers inserted among tasks, inter-annotator agreement (Cohen's or Fleiss' kappa), adjudication of disagreements, and feedback to annotators.

**Synthetic data pipelines and how they fail.** A typical pipeline renders a chart, table or document from structured data with randomised styles, generates questions from templates or with a language model given the structured data, computes answers by program, and verifies them. Its failure modes are specific. *Narrowness*: rendered data covers the renderer's style space, so a model trained on it fails on scanned, photographed or hand-drawn inputs unless real data is mixed in. *Template leakage*: templated questions can be answerable from the question text or from regularities of the generator (the answer to "which bar is highest" is often the first category), which a blind baseline on the synthetic data detects. *Verifier gaps*: model-generated reasoning traces are only as correct as the check applied to them, and a check of the final answer passes traces whose reasoning is wrong. *Feedback loops*: data generated by the model being trained, or by its predecessors, narrows the output distribution over generations (model collapse), so synthetic data is drawn from strong, diverse generators and mixed with real data.

**Agreement and label noise, quantified.** Raw agreement between two annotators overstates reliability when some labels are common. **Cohen's kappa** corrects for chance: $\kappa=(p_o-p_e)/(1-p_e)$, where $p_o$ is the observed agreement and $p_e=\sum_kp_k^{(1)}p_k^{(2)}$ the agreement expected if both labelled independently with their own label frequencies; Fleiss' kappa extends it to many annotators. Agreement does not say which annotator is right. The **Dawid–Skene** model (1979) does: each item has an unknown true class, each annotator $j$ has a confusion matrix $`\pi^{(j)}_{kl}=P(\text{label }l\mid\text{true }k)`$, and expectation–maximisation alternates between computing the posterior over each item's true class given all its labels and re-estimating the class prior and every annotator's confusion matrix from those posteriors. It downweights unreliable annotators automatically and estimates their accuracy without gold labels. The laboratory simulates five annotators with accuracies 0.90, 0.85, 0.75, 0.55 and 0.40 on 2,000 three-class items: Cohen's kappa is 0.68 between the two best annotators (raw agreement 0.78) and 0.11 between the best and the worst (raw agreement 0.41); majority vote recovers the true label for 89.9 percent of items and Dawid–Skene for 94.7 percent, and its estimated annotator accuracies (0.90, 0.86, 0.77, 0.54, 0.42) match the true ones. The model assumes annotators err independently given the true class; correlated errors, for example all annotators misreading the same blurry chart, are invisible to it and must be found by gold questions and adjudication. Chapter 72 places these methods in a labelling pipeline.

```python
def annotation_lab():
    ra = np.random.default_rng(1584); n_items, K = 2000, 3
    truth = ra.integers(0, K, n_items)
    acc = np.array([0.9, 0.85, 0.75, 0.55, 0.4])                                 # five annotators of varying quality
    labels = np.array([[t if ra.random() < p else ra.choice([k for k in range(K) if k != t]) for t in truth] for p in acc]).T
    def kappa(x, y):
        po = np.mean(x == y); pe = sum(np.mean(x == k) * np.mean(y == k) for k in range(K)); return (po - pe) / (1 - pe)
    print("Cohen's kappa, annotators 1-2 %.2f, 1-5 %.2f (raw agreement %.2f, %.2f)"
          % (kappa(labels[:, 0], labels[:, 1]), kappa(labels[:, 0], labels[:, 4]), np.mean(labels[:, 0] == labels[:, 1]), np.mean(labels[:, 0] == labels[:, 4])))
    mv = np.array([np.bincount(r, minlength=K).argmax() for r in labels])
    T = np.eye(K)[mv].astype(float)                                              # E-step initialised by majority vote
    for _ in range(50):
        prior = T.mean(0)
        conf = np.stack([(T.T @ np.eye(K)[labels[:, j]]) + 0.01 for j in range(5)])   # annotator confusion counts
        conf /= conf.sum(2, keepdims=True)
        logp = np.log(prior)[None] + sum(np.log(conf[j][:, labels[:, j]]).T for j in range(5))
        T = np.exp(logp - logp.max(1, keepdims=True)); T /= T.sum(1, keepdims=True)
    ds = T.argmax(1)
    est_acc = [np.trace(conf[j] * prior[:, None]) for j in range(5)]
    print("label accuracy: majority vote %.3f, Dawid-Skene %.3f; estimated annotator accuracies %s (true %s)"
          % (np.mean(mv == truth), np.mean(ds == truth), np.round(est_acc, 2), acc))
annotation_lab()
```

### Versioning and reproducibility

A training dataset is an artefact assembled from many sources by many filters. Reproducibility requires a **manifest** for each version: the list of sources with their snapshots, every filter with its code version and thresholds, the deduplication parameters, the mixture weights, and content hashes of the resulting shards; lineage from each training example back to its source and licence; and immutable storage of released versions. Without this, a regression cannot be traced to its cause, and a takedown request cannot be honoured.

### Mixtures

The share of each source in training determines what the model learns. A common heuristic samples source $i$ with probability proportional to $n_i^{1/T}$, where $n_i$ is its size and $T$ a temperature: $T=1$ samples in proportion to size, larger $T$ flattens toward uniform. With five sources from 10 million to 5 billion examples and a budget of 2 billion samples, the laboratory shows that $T=1$ gives the smallest source (grounding data) 0.2 percent of the mixture and 0.4 epochs; $T=2$ gives it 2.7 percent and 5.5 epochs; $T=5$, 10 percent and 20.5 epochs. Small, valuable sources therefore get repeated many times when up-weighted, and repetition has limits: for language models, up to about four epochs of repeated data were found nearly as useful as new data, with value decaying after that (Muennighoff et al., 2023). Mixtures are chosen by ablations on small models (whose conclusions must be checked for transfer to large ones), by learned reweighting such as DoReMi (Xie et al., 2023), and by fitted relations between mixture proportions and loss, then refined by the feedback loop below.

```python
sizes = {"web image-text": 5e9, "interleaved docs": 4e8, "OCR / charts": 5e7, "video-text": 2e8, "grounding": 1e7}
budget = 2e9
n = np.array(list(sizes.values()))
for T in (1.0, 2.0, 5.0):
    p = n ** (1 / T); p /= p.sum()
    epochs = p * budget / n
    print("T=%.0f: mixture %s | epochs over smallest source %.1f" % (T, np.round(p, 3), epochs[-1]))
```

**DoReMi, derived.** DoReMi (Xie et al., 2023) chooses domain weights by distributionally robust optimisation. A small reference model is trained with default weights. A proxy model of the same size is then trained while the weights $\alpha$ over $k$ domains are adjusted to solve $\min_\theta\max_\alpha\sum_d\alpha_d[\ell_d(\theta)-\ell_d(\theta_\text{ref})]$: the proxy should minimise its worst-case *excess* loss over the reference, domain by domain. The inner maximisation is solved by exponentiated-gradient ascent, $\alpha\leftarrow\alpha\odot\exp(\eta\lambda)$ renormalised and smoothed towards uniform, where $\lambda_d$ is the domain's current clipped excess loss; the final weights are the average over training, and they are used to train the large model. Using the excess over a reference rather than the raw loss is the key idea: a domain whose loss is high because it is noisy (high irreducible loss) has no excess over the reference and is not upweighted, while a domain whose loss is still falling is. The laboratory models five domains with loss $c_d+a_dn^{-0.3}$ after $n$ samples, with irreducible parts $c$ = (1.0, 1.2, 0.3, 3.0, 0.5) and learnable parts $a$ = (3, 4, 6, 1, 5), the fourth being noisy alt-text. Weights proportional to source size give a mean loss of 1.328 and leave one domain 0.236 worse than uniform weights; temperature $T=5$ gives 1.254; the DoReMi-style procedure moves weight away from the noisy domain (to 0.059) and towards the learnable synthetic OCR (0.289) and grounding (0.257) domains, with mean loss 1.248 against uniform's 1.249 and no domain more than 0.006 worse. The gain in mean loss is small in this toy because uniform weights are already near-optimal for it; what the procedure reliably does is avoid spending data on irreducible noise, and in the original paper its weights improved downstream accuracy and training speed for language models (as reported).

```python
def doremi_lab():
    # each domain's loss after n effective samples: c_d + a_d n^-0.3; c_d is irreducible (noise), a_d the learnable part
    a = np.array([3.0, 4.0, 6.0, 1.0, 5.0]); c = np.array([1.0, 1.2, 0.3, 3.0, 0.5]); total = 1e7
    def losses(w, frac=1.0): return c + a * (w * frac * total) ** -0.3
    ref = losses(np.full(5, 0.2))                                                  # reference model: uniform weights, fully trained
    alpha = np.full(5, 0.2); eta, smooth = 2.0, 1e-3; hist = []
    for frac in np.linspace(0.01, 1.0, 300):                                      # the proxy model trains while the weights adapt
        excess = np.maximum(losses(alpha, frac) - ref, 0)                          # per-domain excess loss of the proxy now
        alpha = alpha * np.exp(eta * excess); alpha /= alpha.sum()
        alpha = (1 - smooth) * alpha + smooth / 5; hist.append(alpha)
    w_doremi = np.mean(hist, 0)                                                   # DoReMi returns the average weights
    sizes = np.array([5e9, 4e8, 5e7, 3e9, 1e7]); w_size = sizes / sizes.sum()
    w_t5 = sizes ** 0.2 / (sizes ** 0.2).sum()
    for nm, w in (("uniform", np.full(5, 0.2)), ("proportional to size", w_size), ("temperature T=5", w_t5), ("DoReMi-style", w_doremi)):
        L = losses(w)
        print("%-21s weights %s | mean loss %.3f, worst-domain excess over uniform %+.3f" % (nm, np.round(w, 3), L.mean(), (L - ref).max()))
    print("  domains: web pairs, interleaved, OCR synthetic, noisy alt-text, grounding; learnable a = %s, irreducible c = %s" % (a, c))
doremi_lab()
```

### Feedback-driven curation

The most effective data work starts from failures. Evaluate the model on many slices; categorise errors by reading them (misread small text, wrong counts, hallucinated objects, weak multilingual OCR); trace each category to missing or noisy data; add targeted data (collected, synthesised or annotated) or fix filters; retrain or continue training; and check that the slice improved without regressions elsewhere. This loop, applied repeatedly, is how mature teams improve models between architecture changes.

## Training infrastructure

### Packing and masking

A batch may contain a short caption, a scanned book and a video. If each example gets a row of 4,096 positions, a 300-token example uses only $300/4096\approx7.3$ percent of its row. **Packing** concatenates complete examples into one row to fill spare positions. First-fit decreasing sorts examples longest first and places each in the first row with enough unused positions. On the synthetic lengths below, it reduces 4,000 padded rows to 884.

Packed examples still need to remain separate for attention. Suppose three lengths are 300, 900 and 500. A token of the second example can incorrectly see 300 preceding tokens, so that gives $900\cdot300=270{,}000$ cross-example pairs. A token of the third can see $300+900=1{,}200$ preceding tokens, giving $500\cdot1{,}200=600{,}000$ more. An ordinary causal mask lets each position see itself as well as positions before it, so there are $1{,}700(1{,}701)/2=1{,}445{,}850$ permitted pairs in total. About 60 percent cross an example boundary. A document mask retains a pair only if both positions belong to the same example as well as satisfying the causal order. Position indices can then restart at each example, and a variable-length kernel can enforce the same mask through segment boundaries.

```python
lengths = np.clip(rng.lognormal(6.5, 0.8, 4000).astype(int), 64, 4096)
max_len = 4096
pad_eff = lengths.sum() / (len(lengths) * max_len)
bins = []
for L in sorted(lengths, reverse=True):
    for i, used in enumerate(bins):
        if used + L <= max_len: bins[i] += L; break
    else: bins.append(L)
pack_eff = lengths.sum() / (len(bins) * max_len)
print("token utilisation: pad to max %.2f, first-fit-decreasing packing %.3f (%d sequences instead of %d)"
      % (pad_eff, pack_eff, len(bins), len(lengths)))
# Without document masking, a packed token attends across example boundaries.
docs = [300, 900, 500]
cross = sum(L * (sum(docs[:i])) for i, L in enumerate(docs))
total = sum(docs) * (sum(docs) + 1) // 2
print("causal pairs crossing document boundaries in one packed sequence: %.0f%% of all attended pairs" % (100 * cross / total))
```

### Heterogeneous compute and stragglers

In data-parallel training, every rank must finish its micro-batch before the gradients are averaged, so the step time is set by the slowest rank. Multimodal samples differ in cost because the number of images or video frames varies, and the vision encoder's cost scales with it. In the laboratory, with 64 ranks each receiving 16 samples whose image counts vary from 0 to 16, random assignment yields a mean data-parallel efficiency (mean rank load divided by the slowest rank's load) of 0.60; sorting the global batch by cost and assigning samples to ranks in a snake order raises it to 0.89. Production systems balance by estimated cost when forming batches, cap images per sample, run the vision encoder with its own parallelism, and bucket video by length.

```python
ranks, per_rank = 64, 16
imgs = rng.choice([0, 1, 1, 2, 4, 16], size=(2000, ranks * per_rank), p=[0.3, 0.3, 0.2, 0.1, 0.07, 0.03])
cost = 1.0 + 0.6 * imgs                                # LLM cost per sample + vision encoder cost per image
step_random = cost.reshape(2000, ranks, per_rank).sum(2)
sorted_cost = np.sort(cost, axis=1)
balanced = np.zeros((2000, ranks))
for k in range(per_rank):                               # snake assignment of sorted samples
    idx = np.arange(ranks) if k % 2 == 0 else np.arange(ranks)[::-1]
    balanced[:, idx] += sorted_cost[:, k * ranks:(k + 1) * ranks]
eff = lambda s: (s.mean(1) / s.max(1)).mean()
print("data-parallel efficiency (mean rank load / slowest rank): random %.2f, balanced %.2f" % (eff(step_random), eff(balanced)))
```

### The rest of the stack

Large MLLMs are trained with fully sharded data parallelism or tensor and pipeline parallelism for the language model (Chapters 41–42), with the vision encoder often replicated or sharded separately because its shapes differ; activation checkpointing and mixed precision (Chapter 40); context parallelism for long sequences; and fault tolerance with frequent asynchronous checkpoints (Chapter 43). Data loading is a common bottleneck: images and video are decoded and resized by CPU workers (or GPU decoders) from sequential shards in object storage, with prefetching and caching. Utilisation is tracked as model FLOPs utilisation (useful FLOPs divided by peak), together with input-pipeline stall time and per-rank step-time variance. Cluster scheduling (Slurm or Kubernetes with gang scheduling) must handle preemption, node failures and fair sharing among experiments. Open-source frameworks (Megatron-LM, DeepSpeed, PyTorch's FSDP and TorchTitan, and model-specific training code released with LLaVA, InternVL and Qwen-VL) provide these components. Serving MLLMs adds encoder caching (the same image across turns or users), prefix caching of visual tokens, separate scaling of encoder and decoder, and admission control by token cost (Chapter 89).

### Parallelism and serving, quantified

**The encoder–LLM imbalance.** The vision encoder is small in parameters but not in cost. For a 0.4-billion-parameter ViT with 27 layers of width 1,152 and 14-pixel patches, a quarter-megapixel image has 1,275 patches, 318 language-model tokens after 2 by 2 merging, and costs about $1.2\times10^{12}$ FLOPs in the encoder (counting global attention in every layer, an upper bound) against $4.5\times10^{12}$ for a 7-billion-parameter language model on its tokens; at 4 megapixels, 20,408 patches cost $6.8\times10^{13}$ FLOPs in the encoder, about as much as the language model's $7.1\times10^{13}$, because encoder attention grows quadratically in patches while language-model cost grows linearly in merged tokens. Without activation checkpointing the encoder's stored activations for one 4-megapixel image are on the order of 20 GB (assuming about 16 stored tensors of the model width per layer in BF16), so high-resolution training needs checkpointing or windowed attention in the encoder. In **pipeline parallelism**, placing the encoder in the first stage makes that stage's work depend on how many images each micro-batch contains, so the pipeline runs at the pace of the image-heaviest micro-batch; systems either give the encoder its own data-parallel group whose outputs are sent to the language-model pipeline, or balance micro-batches by image count, the same balancing problem as the straggler laboratory above.

**Serving.** A multi-turn conversation about one image repeats work unless it is cached. The laboratory's cost model for an 8-turn chat about one image, with 40 ms of encoding, 1,280 visual tokens, 60 text tokens per turn, 150 output tokens per turn and 0.05 ms per prefilled token, gives 1.15 s of encoding and prefill with no caching, 0.87 s with the encoder output cached, and 0.13 s with the prefix (visual tokens and earlier turns) cached as key–value states, against 14.4 s of decoding. Decode dominates total time, but prefill and encoding dominate time to first token, which is what users notice. Production systems therefore cache encoder outputs by image hash, cache key–value prefixes across turns and users, and increasingly **disaggregate** encoding, prefill and decoding onto separately scaled pools (Chapter 89), because their compute profiles differ: encoding and prefill are compute-bound and bursty, decoding is bandwidth-bound and steady.

```python
vit_params, vit_layers, vit_width = 0.4e9, 27, 1152
llm_params = 7e9
for mp in (0.25, 1.0, 4.0):
    patches = int(mp * 1e6 / 14 ** 2); llm_tok = patches // 4
    vit_flops = 2 * vit_params * patches + 4 * vit_layers * patches ** 2 * vit_width   # global attention in every layer (upper bound)
    llm_flops = 2 * llm_params * llm_tok
    act_gb = patches * vit_width * vit_layers * 2 * 16 / 1e9                       # ~16 stored tensors of width per layer, bf16, no checkpointing
    print("%.2f MP image: %5d patches -> %4d LLM tokens; ViT %.1e FLOPs vs LLM %.1e on its tokens; ViT activations without checkpointing %.1f GB"
          % (mp, patches, llm_tok, vit_flops, llm_flops, act_gb))
def serving(turns, cache_encoder, cache_prefix, img_tok=1280, text_per_turn=60, out_tok=150, enc_ms=40.0, prefill_ms_per_tok=0.05, decode_ms=12.0):
    t = 0.0; ctx = 0
    for k in range(turns):
        if k == 0 or not cache_encoder: t += enc_ms
        new = img_tok + text_per_turn if k == 0 else text_per_turn
        ctx += new
        t += prefill_ms_per_tok * (new if cache_prefix else ctx)                 # without prefix caching the whole context is re-prefilled
        t += out_tok * decode_ms; ctx += out_tok
    return t / 1000, turns * out_tok * decode_ms / 1000                          # total and the decode part
for ce, cp in ((False, False), (True, False), (True, True)):
    total, dec = serving(8, ce, cp)
    print("8-turn chat about one image, encoder cache %-5s prefix cache %-5s: encode + prefill %.2f s, decode %.1f s" % (ce, cp, total - dec, dec))
```

## Evaluation

Benchmarks cover general understanding (MMBench, MMMU for college-level multidisciplinary questions; Yue et al., 2024), documents and text in images (DocVQA, TextVQA, ChartQA, OCRBench), mathematics with diagrams (MathVista), grounding (RefCOCO), video (Video-MME) and hallucination. Hallucination probes such as POPE (Li et al., 2023) ask yes/no questions about the presence of objects; accuracy alone can hide a bias toward "yes". In the laboratory, a model that answers "yes" for 10 percent of absent objects has accuracy 0.885 and a yes-ratio of 0.47 on a balanced probe set; one that does so for 40 percent has accuracy 0.712, precision 0.663, and a yes-ratio of 0.61, and reporting precision and the yes-ratio alongside accuracy exposes the bias. Captioning hallucination is measured by the fraction of mentioned objects absent from the image (CHAIR; Rohrbach et al., 2018) or by claim-level verification. The controls of Chapter 153 (blind, language-only baselines and contamination checks) apply to every benchmark, and an internal evaluation set built from the product's real traffic is the final arbiter.

```python
truth = rng.random(3000) < 0.5                         # half the probed objects are present
def model(bias):                                        # says "yes" when present w.p. 0.85, when absent w.p. bias
    return np.where(truth, rng.random(3000) < 0.85, rng.random(3000) < bias)
for bias in (0.10, 0.40):
    pred = model(bias); tp = np.sum(pred & truth); fp = np.sum(pred & ~truth); fn = np.sum(~pred & truth)
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    print("false-yes rate %.2f: accuracy %.3f, precision %.3f, recall %.3f, yes-ratio %.2f"
          % (bias, np.mean(pred == truth), prec, rec, pred.mean()))
```

**Benchmark pitfalls.** Many multimodal benchmark questions can be answered without the image, from the question, the options or world knowledge. MMMU-Pro (Yue et al., 2024) rebuilt MMMU by removing questions that text-only models answered, expanding options from four to ten to reduce guessing, and adding a setting in which the question and options are themselves shown inside an image, so the model must read before it reasons; scores dropped substantially across models, which measures how much the original benchmark rewarded shortcuts. **Model judges** grade open-ended answers cheaply but have biases (towards longer answers, their own family's style, the first option shown) and must be validated against human judgements on a sample (Chapter 151). **Statistical comparison** follows Chapter 153: benchmarks of a few thousand questions have standard errors of about one point, comparisons between models should be paired, and claims of improvement should hold across benchmarks and seeds.

### Interview follow-up on clocks and missing images

Two recordings have the same sound and picture, one taken by an independent clock. A hand clap is timestamped 10,030 ms in the audio and 10,000 ms in the video. A second clap has audio time 30,070 ms and video time 30,000 ms. Assuming clock offsets change linearly and capture and matching error are negligible, where should an audio event stamped 20,050 ms be placed on the video timeline? How would you measure whether the picture contributes to the answer when some items have no image?

Between the two claps the video advances 20,000 ms, while the audio clock advances $30{,}070-10{,}030=20{,}040$ ms. One audio millisecond corresponds to $20{,}000/20{,}040$ video milliseconds. The event is $20{,}050-10{,}030=10{,}020$ audio milliseconds beyond the first clap. Its video timestamp is $10{,}000+(10{,}020)(20{,}000/20{,}040)=20{,}000$ ms. A single constant offset fit at the first clap would instead report 20,020 ms. In collected data, validate a mapping against additional shared events and leave room for jitter or a dropped frame.

For the second question, use paired versions of each image-dependent item. Keep the question and scoring fixed. Supply the correct image in one run and a documented missing-image representation in the other, such as an absent vision field. Track actual missing-image traffic as a separate group. In a toy set of 40 attempts, suppose 19 questions are answered correctly in both runs, 12 only with the image, three only without it and six in neither run. Accuracy rises from $(19+3)/40$ to $(19+12)/40$. The paired lift is $(12-3)/40=22.5$ percentage points. The three regressions deserve review even though the net effect is positive.

```python
from fractions import Fraction

first_audio_ms, second_audio_ms = 10_030, 30_070
first_video_ms, second_video_ms = 10_000, 30_000
rate = Fraction(second_video_ms - first_video_ms, second_audio_ms - first_audio_ms)
assert first_video_ms + (20_050 - first_audio_ms) * rate == 20_000
assert 20_050 - (first_audio_ms - first_video_ms) == 20_020
both, image_only, text_only, neither = 19, 12, 3, 6
total = both + image_only + text_only + neither
assert Fraction(both + image_only, total) - Fraction(both + text_only, total) == Fraction(9, 40)
```

### Reducing hallucination

Object hallucination, naming things that are not in the image, has several causes and a matching set of remedies. **Language priors**: a model that has seen "a kitchen with a refrigerator" thousands of times completes the scene. **Visual contrastive decoding** (VCD; Leng et al., CVPR 2024) counters this at inference without training: it runs the model on the image and on a distorted version (with noise added) whose evidence is largely destroyed, and decodes from $(1+a)\ell(v)-a\ell(v')$, where $\ell$ are the logits; tokens supported by the language prior score similarly in both runs and are suppressed, tokens supported by visual evidence are amplified, and an adaptive plausibility constraint restricts the choice to tokens that were plausible under the original image. The laboratory builds this situation with logits that are a language prior favouring five typical objects plus evidence for the object actually present: plain decoding names the present object 31.3 percent of the time and a typical absent object 60.9 percent; with contrastive weight $a=1$, 72.7 percent and 23.8 percent. Its costs are a second forward pass per token and sensitivity to the distortion and the weight; its authors report gains on POPE and MME across model families. **Training data**: recaptioned data that itself hallucinates teaches hallucination, so captioners are evaluated at claim level and captions filtered. **Preference optimisation** on pairs of faithful and hallucinated responses (RLHF-V and RLAIF-V collect fine-grained corrections of hallucinated segments; other methods construct hallucinated negatives automatically) teaches the model to prefer what it can see. **Grounding**: training the model to point to or box the objects it names couples language to evidence. **Resolution**: objects too small to see are guessed from context, so some hallucination is a perception failure that more pixels fix. Each remedy should be evaluated with precision-aware metrics (POPE with yes-ratio, CHAIR, claim-level verification) and checked for loss of recall, since the easiest way to stop hallucinating is to stop describing.

```python
def vcd_lab():
    rv = np.random.default_rng(1585); V = 50; trials = 4000; hall = {0.0: 0, 1.0: 0}; correct = {0.0: 0, 1.0: 0}
    for _ in range(trials):
        prior = rv.normal(0, 1, V); prior[:5] += 2.0                              # language prior favours typical objects 0-4
        present = rv.choice(V, 1)[0]                                              # the object actually in the image
        evidence = np.zeros(V); evidence[present] = 2.5                           # visual evidence
        logits_img = prior + evidence + rv.normal(0, 0.3, V)
        logits_dist = prior + 0.3 * evidence + rv.normal(0, 0.3, V)               # distorted image: evidence mostly destroyed
        for a in (0.0, 1.0):
            l = (1 + a) * logits_img - a * logits_dist
            top = np.argmax(l)
            correct[a] += top == present; hall[a] += (top != present) and top < 5
    for a in (0.0, 1.0):
        print("contrastive weight %.0f: names the present object %.3f, names a typical absent object %.3f" % (a, correct[a] / trials, hall[a] / trials))
vcd_lab()
```

### Reinforcement learning for multimodal reasoning

Verifiable-reward reinforcement learning (GRPO and its variants, Chapter 36) extends to images when answers can be checked: mathematics with diagrams (exact answers), charts (numerical answers within a relative tolerance), counting (exact counts), grounding (IoU of predicted boxes, as for temporal grounding in Chapter 153), and puzzles with programmatic checkers. The multimodal-specific difficulty is that reasoning can only be as good as perception: a model that misreads a chart's axis reasons correctly to a wrong answer, and RL on the final answer cannot tell perception errors from reasoning errors. Diagnostics therefore separate them, by asking the model to transcribe the relevant values before reasoning and checking the transcription, or by giving it the ground-truth values and measuring how much accuracy rises. Reward hacking takes familiar forms: guessing in multiple-choice formats (the share of rewarded guesses is derived in Chapter 153), formatting tricks that satisfy answer parsers, and very long chains that help on the training distribution and hurt elsewhere. A fair evaluation compares with supervised fine-tuning on the same data, reports blind (text-only) controls, and checks that general perception benchmarks do not regress.

## Worked design: training a 7-billion-parameter vision–language model

**Constraints.** 512 GPUs for six weeks; an existing 7B language model; goals of strong document understanding and general visual chat in English and five other languages.

**Architecture.** A SigLIP-style ViT at native resolution with 2D rotary embeddings, 2 by 2 token merging, a two-layer MLP connector, and the language model; maximum one megapixel per image by default, with a high-resolution mode for documents.

**Data.** 1.5 billion recaptioned and filtered image–text pairs; 200 million interleaved documents; 300 million synthetic and real OCR, chart and table examples; grounding and video subsets; multilingual data with machine-translated and native captions; text-only data at 20 percent of tokens. Dedup within and across sources, decontaminate against all evaluation sets, and version the manifest.

**Schedule.** Connector alignment (a few hours); pretraining with gradually increasing resolution and sequence length; supervised fine-tuning; preference optimisation for hallucination and helpfulness; and verifiable-reward reinforcement learning for charts and mathematics.

**Infrastructure.** FSDP with packing and variable-length attention; cost-balanced batching by image count; asynchronous checkpointing every 30 minutes; dashboards for MFU, data-loader stall and loss by data source.

**Evaluation.** Public benchmarks with blind baselines; internal document and chat sets by language; hallucination probes with precision and yes-ratio; text-only benchmarks to detect regressions; human preference studies before release.

## Interview questions with model answers

**"Tiling or native resolution?"** Tiling reuses a fixed-resolution encoder but wastes tokens and distorts aspect ratio; native resolution with 2D rotary embeddings and token merging uses fewer tokens and preserves geometry but requires training the encoder accordingly. For documents, either must give enough pixels per character.

**"Does the connector matter?"** Less than the number of visual tokens, the encoder and the data; a simple MLP projector is a strong default. Resamplers compress tokens at a cost to fine detail; cross-attention keeps the sequence short.

**"How do you deduplicate a billion captions?"** MinHash signatures of shingles with locality-sensitive hashing to find candidate pairs, verification of candidates, and clustering of near-duplicates, keeping one representative; images by perceptual hashes or embedding clustering.

**"How do you choose a data mixture?"** Start from proportions informed by the goals, run small-scale ablations, consider temperature sampling or learned reweighting, watch repetition of small sources, monitor per-source loss and per-slice evaluations, and adjust with the error-driven curation loop; confirm that small-scale conclusions transfer.

**"Why pack sequences and what can go wrong?"** Packing removes padding waste; without document masking and position resets, examples attend to each other, which leaks information and teaches spurious dependencies.

**"Your MLLM's text benchmarks dropped after multimodal training. Why and what do you do?"** Catastrophic forgetting from a mixture with too little text, too high a learning rate for the language model, or low-quality synthetic text. Add text-only data, lower the language model's learning rate or freeze early layers in some stages, and monitor text benchmarks throughout.

## Hard interview questions with worked answers

**Q1 (hallucination). "Your model hallucinates objects in detailed captions. Where would you look?"** Training captions (recaptioned data that itself hallucinates), insufficient grounding data, language priors that complete typical scenes, decoding settings (long captions at high temperature), and resolution (small objects invisible). Measure with claim-level verification and POPE with precision and yes-ratio; fix captions, add negative examples and grounding, apply preference optimisation against hallucinated responses, and evaluate again.

**Q2 (contamination). "The model scores 15 points above competitors on a public benchmark. What do you check?"** Image and text overlap with training data (perceptual hashes, n-gram overlap, and paraphrase detection), blind baseline performance, performance on a fresh held-out set built the same way, and whether the gain transfers to related benchmarks.

**Q3 (efficiency). "MFU is 25 percent. Diagnose."** Measure input stall (data loading, decoding), straggler variance between ranks (heterogeneous image counts), communication time not overlapped, padding waste, small kernels in the vision encoder, and activation recomputation overhead. Fix with packing, cost-balanced batching, prefetching, overlapping communication, and fusing or compiling the encoder.

**Q4 (data quality). "Annotators disagree on 30 percent of chart question answers. What now?"** Inspect disagreements to see whether guidelines are ambiguous, questions are ill-posed, or annotators are unqualified; revise guidelines, add gold questions and qualification tests, use adjudication for disagreements, and drop questions that remain ambiguous. Measure agreement again before using the data for evaluation.

**Q5 (multilingual OCR). "OCR quality is poor in Thai and Arabic. Plan the fix."** Check tokenizer coverage and the vision encoder's training data; render synthetic documents in those scripts with varied fonts and layouts; collect real scanned documents with verified transcriptions; check right-to-left and complex-script handling in the data pipeline; increase resolution for small glyphs; and add per-language evaluation slices.

**Q6 (contrastive loss). "Your team can only afford a batch of 2,048 for training a new image–text encoder. Softmax or sigmoid loss?"** The InfoNCE bound limits what a softmax batch of 2,048 can certify to $\log2048\approx7.6$ nats, and its normalisation needs the full similarity matrix after an all-gather; the sigmoid loss treats pairs independently, can be computed blockwise without the full matrix, and its authors report it is better than softmax at small and moderate batch sizes. Choose sigmoid, initialise its bias to about $-\log B$ (Chapter 26), and verify the choice on downstream tasks rather than relying on toy comparisons, in which the two often behave the same.

**Q7 (resolution). "Document VQA accuracy plateaus at 70 percent. Inspection shows errors on small print. The model resizes pages to one megapixel. What do you change, and what does it cost?"** At one megapixel, 8-point text on an A4 page has an x-height under 6 pixels, under half a patch, which is below reliable reading. Raise the pixel budget for documents (4 megapixels gives about 11 pixels for 8-point text) at four times the visual tokens, or keep a global low-resolution view and let the model request crops of regions it needs; train with the higher budget, since a model trained at one resolution does not automatically use more pixels well. Measure accuracy as a function of font size to confirm the diagnosis.

**Q8 (MoE). "After switching to a mixture-of-experts language model, training on image-heavy batches becomes unstable and throughput drops. Why?"** Image tokens are numerous and similar, so the router concentrates them on a few experts; with a fixed capacity factor, those experts overflow and tokens are dropped (the laboratory drops 29 percent at 80 percent image tokens), and the imbalance stalls expert-parallel all-to-all communication. Use dropless routing or a higher capacity factor, balance load per modality, add shared or modality-specific experts, and keep the image-token share of each batch stable; monitor per-expert load and the dropped-token rate by modality.

**Q9 (annotation). "Five annotators label chart answers; kappa between pairs ranges from 0.1 to 0.7. How do you produce training labels and estimate their quality?"** Low kappa for some pairs indicates unreliable annotators or ambiguous items. Fit a Dawid–Skene model to estimate each annotator's confusion matrix and the posterior over true labels, which downweights unreliable annotators (in the laboratory it lifts label accuracy from 89.9 to 94.7 percent over majority vote); check it against gold questions, since it cannot see correlated errors; send items with uncertain posteriors to adjudication; and retrain or remove annotators whose estimated accuracy stays low.

**Q10 (hallucination). "Contrastive decoding reduced hallucination on POPE, but users say descriptions became terse and miss objects. Explain."** Contrastive decoding suppresses tokens that are likely without the image, and some correct objects are also predictable from context, so their scores fall too; with a high contrastive weight or no plausibility constraint, recall drops. Evaluate precision and recall together (yes-ratio on POPE, coverage of annotated objects in captions), tune the weight and the plausibility threshold on that trade-off, and prefer training-time fixes (better captions, preference data, grounding) that do not tax every token at inference.

**Q11 (pipeline parallelism). "Pipeline-parallel training of your VLM has 40 percent bubble time, much more than for the text-only model. Why?"** The encoder in the first stage makes that stage's time proportional to the number and resolution of images in each micro-batch, which varies widely, so stages wait for the slowest micro-batch. Give the encoder its own data-parallel group, balance micro-batches by estimated cost, cap images per sample or bucket by resolution, and use checkpointing or windowed attention to keep high-resolution encoder activations within memory; measure per-stage time by micro-batch to confirm.

**Q12 (benchmarks). "A new model gains 5 points on MMMU but nothing on MMMU-Pro. Interpret."** MMMU-Pro removes questions answerable without the image, expands options to ten and adds a vision-only format, so a gain that disappears there was probably achieved through text priors, option elimination or contamination rather than better perception and reasoning. Check a blind baseline on MMMU, contamination of MMMU questions in training data, and paired statistics on both benchmarks before claiming an improvement.

## Exercises

**Exercise 158.1.** Prove that for a random hash function, the probability that two sets have the same minimum hash equals their Jaccard similarity.

*Solution.* Consider the element of $A\cup B$ with the smallest hash; each element is equally likely to be it. The minima agree exactly when this element lies in $A\cap B$, which has probability $|A\cap B|/|A\cup B|$.

**Exercise 158.2.** For LSH with $b$ bands of $r$ rows, find the similarity at which the candidate probability is 0.5 for $b=32$, $r=8$.

*Solution.* Solve $1-(1-s^8)^{32}=0.5$: $s^8=1-0.5^{1/32}=0.0214$, so $s\approx0.62$. (The common approximation $(1/b)^{1/r}=0.65$ is close.)

**Exercise 158.3.** A source has $10^7$ examples and receives 5 percent of a $2\times10^9$-sample budget. How many epochs is that, and what would you do if evaluations showed overfitting to it?

*Solution.* $10^8/10^7=10$ epochs. Reduce its weight, augment or regenerate it (new synthetic instances rather than repeats), or add related data; check that held-out examples from the same source still improve.

**Exercise 158.4.** Why should position indices restart at each document in a packed sequence?

*Solution.* Otherwise the second document sees positions that depend on the length of the first, which the model never sees at inference, and relative-position models still learn spurious offsets; restarting matches the unpacked distribution.

**Exercise 158.5.** Design a decontamination procedure for an image benchmark.

*Solution.* Compute perceptual hashes and embeddings of all benchmark images and of training images; flag exact and near matches (Hamming distance threshold, cosine similarity threshold); check text overlap of questions and answers with training captions and instructions by n-grams; remove matches from training, report the procedure and residual risk, and keep a private held-out set.

**Exercise 158.6.** Show that the InfoNCE estimate of mutual information can never exceed $\log B$, and explain what this implies for small batches.

*Solution.* The estimate is $\log B-\mathcal L_B$, and $\mathcal L_B$ is a cross-entropy, so $\mathcal L_B\ge0$; hence the estimate is at most $\log B$. Once the encoders separate the positive from $B-1$ negatives, the loss approaches zero and gives no further signal, even if the true mutual information is far larger, so small batches saturate early and cannot drive fine-grained alignment.

**Exercise 158.7.** Compute Cohen's kappa for two annotators who agree on 80 percent of binary items when each says "yes" 90 percent of the time, and interpret it.

*Solution.* $p_e=0.9\cdot0.9+0.1\cdot0.1=0.82$, so $\kappa=(0.80-0.82)/(1-0.82)=-0.11$: less agreement than chance, despite 80 percent raw agreement. With such skewed labels, raw agreement is uninformative.

**Exercise 158.8.** Write the E-step and M-step of Dawid–Skene for $K$ classes and $J$ annotators.

*Solution.* E-step: for each item $i$ with labels $l_{ij}$, $`T_{ik}\propto p_k\prod_j\pi^{(j)}_{k,l_{ij}}`$, normalised over $k$. M-step: $p_k=\frac1n\sum_iT_{ik}$ and $`\pi^{(j)}_{kl}=\sum_iT_{ik}\mathbf 1[l_{ij}=l]/\sum_iT_{ik}`$ (with smoothing). Iterate from majority-vote posteriors until the log-likelihood stops increasing.

**Exercise 158.9.** In DoReMi, why is the excess loss over a reference model used instead of the proxy model's raw loss?

*Solution.* Raw loss is high both for domains that are hard to learn yet and for domains that are noisy (high irreducible loss); upweighting by raw loss would spend data on noise. The excess over a reference trained with default weights is high only where the proxy is behind what is achievable, so weight goes to learnable domains, and noise is not chased.

**Exercise 158.10.** A router sends 50 percent of tokens to one of 8 experts in an MoE layer with capacity factor 1.25. What fraction of all tokens is dropped?

*Solution.* Capacity per expert is $1.25/8=0.156$ of the tokens; the busy expert receives 0.5, so $0.5-0.156=0.344$ of all tokens are dropped, unless other experts are also over capacity, in which case more.

**Exercise 158.11.** For a 1,280-token image, 60-token turns and 150-token answers, how many tokens are prefilled over 8 turns with and without prefix caching?

*Solution.* With caching, each turn prefills only its new tokens: $1{,}280+60$ in the first turn and $60$ in each later one, $1{,}760$ in total. Without caching, turn $k$ prefills the whole context, $1{,}340+210(k-1)$ tokens for $k=1..8$, a total of $8\cdot1{,}340+210\cdot28=16{,}600$, about 9.4 times more.

## Fundamentals and follow-up

### Multimodal data engines

**Fundamentals.** A batch contains three examples with 8 visual tokens each and two text-only examples. How many visual tokens are processed before padding?

**Follow-up.** An apparent multimodal improvement comes from a data mixture that also increases caption length. Propose a study that isolates the image contribution.

### Worked solutions

**Fundamentals.** There are $3\cdot8=24$ visual tokens. The text-only samples contribute none.

**Follow-up.** Compare runs matched on text data, tokenizer conventions and training budget with the visual content included, removed or permuted under a defined control. Evaluate on held-out examples requiring the image and a text-solvable comparison slice. Track text and image token counts and report the behavior of each control alongside the main comparison.

## Further reading

Haotian Liu et al., "Visual instruction tuning" (LLaVA, NeurIPS 2023) and "Improved baselines with visual instruction tuning" (CVPR 2024); Junnan Li et al., "BLIP-2" (ICML 2023); Jean-Baptiste Alayrac et al., "Flamingo" (NeurIPS 2022); Xiaohua Zhai et al., "Sigmoid loss for language image pre-training" (SigLIP, ICCV 2023); Mostafa Dehghani et al., "Patch n' Pack: NaViT" (NeurIPS 2023); Peng Wang et al., "Qwen2-VL" (2024); Shuai Bai et al., "Qwen2.5-VL technical report" (2025); Jin Xu et al., "Qwen2.5-Omni technical report" (2025); Zhe Chen et al., "InternVL" (CVPR 2024); Siddharth Karamcheti et al., "Prismatic VLMs" (ICML 2024); Hugo Laurençon et al., "What matters when building vision-language models?" (Idefics2, 2024); Shengbang Tong et al., "Cambrian-1" (NeurIPS 2024); Chameleon Team, "Chameleon: mixed-modal early-fusion foundation models" (2024); Chunting Zhou et al., "Transfusion" (ICLR 2025); Chengyue Wu et al., "Janus" (2024); Christoph Schuhmann et al., "LAION-5B" (NeurIPS 2022); Samir Gadre et al., "DataComp" (NeurIPS 2023); Hugo Laurençon et al., "OBELICS" (NeurIPS 2023); Lin Chen et al., "ShareGPT4V" (ECCV 2024); James Betker et al., "Improving image generation with better captions" (DALL·E 3, 2023); Andrei Broder, "On the resemblance and containment of documents" (1997); Jure Leskovec, Anand Rajaraman and Jeffrey Ullman, *Mining of Massive Datasets*, chapter 3; Sang Michael Xie et al., "DoReMi" (NeurIPS 2023); Niklas Muennighoff et al., "Scaling data-constrained language models" (NeurIPS 2023); Tri Dao, "FlashAttention-2" (ICLR 2024); Yifan Li et al., "Evaluating object hallucination in large vision-language models" (POPE, EMNLP 2023); Anna Rohrbach et al., "Object hallucination in image captioning" (EMNLP 2018); Xiang Yue et al., "MMMU" (CVPR 2024) and "MMMU-Pro: a more robust multi-discipline multimodal understanding benchmark" (arXiv:2409.02813, 2024). On contrastive objectives: Aaron van den Oord, Yazhe Li and Oriol Vinyals, "Representation learning with contrastive predictive coding" (2018), for the InfoNCE bound; Michael Tschannen et al., "SigLIP 2" (arXiv:2502.14786, 2025; read from the abstract). On recipes and data: Brandon McKinzie et al., "MM1: methods, analysis and insights from multimodal LLM pre-training" (ECCV 2024); Bo Li et al., "LLaVA-OneVision" (2024); Matt Deitke et al., "Molmo and PixMo" (2024); Alex Fang et al., "Data filtering networks" (ICLR 2024). On mixture of experts: William Fedus, Barret Zoph and Noam Shazeer, "Switch Transformers" (JMLR 2022), for capacity and the balancing loss; Zhiyu Wu et al., "DeepSeek-VL2" (2024); Qwen Team, "Qwen3-VL technical report" (arXiv:2511.21631, 2025). On annotation: A. P. Dawid and A. M. Skene, "Maximum likelihood estimation of observer error-rates using the EM algorithm" (Applied Statistics, 1979); Jacob Cohen, "A coefficient of agreement for nominal scales" (1960). On hallucination: Sicong Leng et al., "Mitigating object hallucinations in large vision-language models through visual contrastive decoding" (CVPR 2024); Tianyu Yu et al., "RLHF-V" (CVPR 2024) and "RLAIF-V" (2024). Chapters 20, 26, 36, 41–43, 72, 89, 93, 151, 153 and 159 develop related topics.
