# Building multimodal language models: architectures, data engines and training infrastructure

Consider a model asked to read the total on an invoice. To answer correctly it must receive an image sharp enough to keep the small print, turn that image into features the language model can use, and learn from examples where reading the image matters. A larger language model can still fail if preprocessing has already erased the price.

A **modality** is a kind of input or output, such as text, an image, or audio. A **multimodal language model** processes more than one of these. A photograph might be divided into patches, which a vision encoder converts into vectors. A connector then adapts those vectors to the model that produces the answer. The same system also needs training data that pairs the right media with the right descriptions, and enough compute to handle examples that vary from one image to a long video.

This chapter follows the invoice through the whole system. We first look at the parts of the model and count what they cost. Then we ask in which order the parts are trained, where the training examples come from, and how the computers are kept busy. At the end we ask how to find out whether the model really looks at the image, and we design a complete system with numbers.

```python
import hashlib
import math
import numpy as np
rng = np.random.default_rng(158)
```

## One example from pixels to loss

Before the details, it helps to follow one small training example completely. It shows all the parts and all the words that we need later.

### Counting patches

A **vision transformer** (ViT) cuts an image into small squares, the **patches**. Take an image of 224 by 224 pixels and patches of 16 by 16 pixels. There are $224/16=14$ patches along each side, so $14\cdot14=196$ patches. Each patch has 16 · 16 pixels with 3 colour values, together 768 numbers. A matrix maps these numbers to one vector, for example with 1,152 entries. From now on the patch is a vector, and the transformer treats it like a word of a sentence. We call such a vector a **visual token**.

Now double both sides of the image to 448. There are 28 patches along each side and 784 in total. That is four times as many. In **attention**, every token compares itself with every other token (Chapter 16). The number of comparisons grows with the square of the number of tokens: 196² = 38,416 before, 784² = 614,656 after. So twice the side length means four times the tokens and sixteen times the attention pairs. Much of this chapter deals with the consequences of this sentence.

### From patches to one sequence

The language model expects vectors of its own width, say 4,096 numbers. The encoder gives vectors with 1,152 numbers. The **connector** is the small network between them. In the simplest case it is a matrix with 1,152 inputs and 4,096 outputs, applied to each visual token separately.

The visual tokens are then put between the text tokens. Suppose, to keep it small, that an image gives only 3 visual tokens. The question is “Total ?” and the answer is “42 EUR”. The model sees this sequence:

| Position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Input | image | image | image | Total | ? | 42 | EUR | end |
| Should predict | – | – | – | – | 42 | EUR | end | – |

The model predicts at each position the *next* token. But we do not grade every prediction. Nobody wants the model to predict image vectors as if they were words. And the question comes from the user, so the model does not have to learn to ask it. We therefore count only the positions where an answer token comes next: positions 5, 6 and 7. This selection is called the **loss mask**: 1 for a position that counts and 0 for the others.

Suppose the model gives the correct next tokens the probabilities 0.5, 0.8 and 1.0. The loss of a token is the negative logarithm of its probability: 0.693, 0.223 and 0. The training loss is the mean over the three positions that count, $(0.693+0.223+0)/3=0.305$. If we divided by all 8 positions, we would get 0.115. The loss would then look small only because the image is long.

### What a stored example must contain

For a real system this table is not enough. A program that reads millions of examples must know for each position what it is. A common format holds the following: the list of segments in their order (text, image, audio, video); for each segment a reference to the media file, with its size or its time range; the token numbers of the text; a mark for the modality of each position; position numbers (for an image row and column, for a video also time); the loss mask; and the boundaries between examples, if several examples share one row.

It pays to have one such format for all sources. Otherwise every data source has its own small program with its own mistakes. A classic mistake is to forget the visual tokens when computing the loss mask. All labels are then shifted by the length of the image, and the model learns to answer the wrong question. No error message appears. A good test decodes a finished batch back to text and media and shows it to a person.

## Architectures

### The vision encoder

A **vision encoder** turns pixels into a sequence of vectors. A vision transformer divides a photo into a grid of patches, projects each patch to a vector and gives each vector a position. Its attention layers let a patch draw information from the rest of the image. When an answer depends on the bottom row of a table, the connector may need patch-level features from that part of the image. A single vector pooled over the page is easier to pass to the language model, but it may conceal where a figure appeared.

Many systems begin with an encoder trained on paired images and captions. This **contrastive pretraining** rewards an image and its own caption for having more similar representations than an image and an unrelated caption. Candidate encoders may be compared by reading accuracy, localisation error and visual-token cost. An encoder whose parameters stay fixed is called **frozen**. Freezing keeps training cheaper. Updating the encoder gives it a chance to improve on fine detail in the downstream data. Some encoders restrict most layers to nearby patches and use a few layers that view the whole page. Studies of Prismatic VLMs, Idefics2 and Cambrian-1 compare choices such as resolution, layer selection and combining encoders.

### Contrastive objectives, derived

In a batch of $B$ matched image–caption pairs, let $c_{ij}$ be the cosine similarity of image $i$ and text $j$. For unit-length vectors, cosine similarity is their dot product. A learned scale $\kappa$ makes the score $s_{ij}=\kappa c_{ij}$. The image-to-text softmax divides the exponential of each score by the sum of those exponentials for the same image. The matched caption of image $i$ has probability

```math
q_{ii}=\frac{\exp(s_{ii})}{\sum_{j=1}^B\exp(s_{ij})},\qquad
\mathcal L_B=-\frac1B\sum_{i=1}^B\log q_{ii}.
```

**A batch of two.** Image 1 shows a dog and image 2 a car. The dog image has similarity 0.8 with the caption “a dog” and 0.2 with “a car”. The car image has 0.3 with “a dog” and 0.6 with “a car”. Let the scale be 5. The scores of the dog image are 4 and 1. Its own caption gets the probability $e^4/(e^4+e^1)=0.953$, and the loss is 0.049. The scores of the car image are 1.5 and 3, so its caption gets $e^3/(e^3+e^{1.5})=0.818$ and the loss 0.201. The mean is 0.125. The car image contributes more, because its two captions are harder to tell apart. In practice the same loss is also computed in the other direction, from each caption to the images, and the two are averaged.

**The largest and smallest value.** If all scores are equal, every caption gets probability $1/B$ and the loss is $\log B$. If each matched caption gets probability close to one, the loss approaches zero.

**What the loss says about information.** **Mutual information** measures how much observing one variable reduces the uncertainty about the other. This loss, called InfoNCE, gives a lower bound for it:

```math
I(\text{image};\text{text})\ \ge\ \log B-\mathbb E[\mathcal L_B].
```

The bound assumes that the matched caption is drawn from the captions that fit this image, and that the other captions are drawn independently from all captions. Since the loss is never negative, the right side is at most $\log B$. This ceiling is about 2.8 nats at a batch of 16, 6.9 at 1,024 and 10.4 at 32,768. (A nat is the unit of information when we use the natural logarithm.) A picture may tell us much more about its caption than 2.8 nats, but a batch of 16 cannot prove it: among 16 captions one can only show that one can tell 16 captions apart. It is a limit on the certificate, not on the model. Downstream accuracy still needs to be measured. [Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748)

**What this means on many GPUs.** The denominator couples all pairs of a batch. Suppose 8 GPUs hold 1,024 pairs each. If every GPU uses only its own captions, an image has 1,023 wrong captions to compare with. If all GPUs exchange their embeddings, it has 8,191. The exchange itself is cheap. With 512 numbers of 4 bytes per embedding, 8,192 captions need 16 MiB. The images and activations stay where they are. One more detail matters: the exchange function must pass gradients back to the GPU that produced an embedding, or the implementation must correct for this in another way. If one forgets it, the training runs with a wrong gradient and no error message. A blocked implementation can also add up the denominators piece by piece and recompute scores for the backward pass. In either case all chosen negatives must contribute to the denominator.

**The sigmoid alternative.** SigLIP asks a yes–no question about each pair instead: do these two belong together? Let $y_{ij}=+1$ for a matched pair and $-1$ otherwise, let $b$ be a learned number, the bias, and let $\sigma(x)=1/(1+e^{-x})$ be the sigmoid function. The loss is

```math
\mathcal L_{\text{sig}}=-\frac1B\sum_{i,j}\log\sigma\big(y_{ij}(\kappa c_{ij}+b)\big).
```

Take the dog and car example with $b=-2$. The scores 4, 1, 1.5 and 3 become 2, −1, −0.5 and 1. The two matched pairs contribute $-\log\sigma(2)=0.127$ and $-\log\sigma(1)=0.313$. The two wrong pairs have the label −1, which turns the sign around: $-\log\sigma(1)=0.313$ and $-\log\sigma(0.5)=0.474$. The sum is 1.228, and divided by $B=2$ it is 0.614.

Each summand uses one score and one label. A worker can process blocks of caption embeddings and add the resulting losses, with no row denominator. The bias has a simple purpose. A batch of 1,024 has 1,024 matched and more than a million wrong pairs. A strongly negative bias says from the start that a random pair probably does not match (Chapter 26 computes a good starting value). [SigLIP](https://arxiv.org/abs/2303.15343)

**Wrong negatives.** Both losses treat every other caption of the batch as wrong. If two photos show a brown dog on grass, the caption of one also fits the other, but the loss punishes this. Large batches from the web contain more such cases. One can remove near-duplicate captions from a batch, or allow several correct captions for one image. In the softmax loss the target is then spread over all correct captions.

The synthetic retrieval laboratory below compares the two losses across batches of 16, 128 and 1,024 pairs. For 2,000 new images it asks how often the right caption is ranked first. The two losses differ by at most about one percentage point in this toy problem. It cannot tell us which one is better for real images and large batches. For that one must read the comparisons in the paper.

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

### What the encoder's layers carry

The contrastive loss looks at one vector per image. Only this summary is rewarded. So the last layers of the encoder may collect everything into the summary and let the individual patches lose their local detail. For classification this does no harm. For reading the total on an invoice it does.

There are three common answers. The first is to take the patch vectors from an earlier layer, often the second to last. LLaVA does this. The second is to use several layers. Early layers know more about edges and strokes, late layers more about objects. The third is to train the encoder with additional tasks that need local detail. [SigLIP 2](https://arxiv.org/abs/2502.14786) adds to the sigmoid loss a small text decoder that must describe the image and regions in it, and tasks where the model must predict features of hidden patches. Its authors report better reading, localisation and dense features. It also offers a version for images in their own aspect ratio.

**DeepStack** is a more recent way to use several layers. Usually all visual information enters the language model at the bottom, before layer 1. DeepStack adds features from several encoder layers to the hidden states of the visual tokens in the first few layers of the language model. Let us count. An image has 256 visual tokens, and we want features from 4 encoder layers. If we placed all of them in the sequence, we would need 1,024 tokens. DeepStack keeps 256 positions: one feature map enters at the bottom, and the other three are *added* at the first three layers. The sequence does not become longer. [Qwen3-VL](https://arxiv.org/abs/2511.21631) uses this idea.

For a choice between encoders this gives a practical rule. Do not compare them by classification accuracy, because this measures the summary vector. Connect each candidate to the language model, train both in the same short way, and compare on tasks that need detail, such as reading and pointing.

### Resolution: tiling or native

Real images have all sizes. An encoder trained on 336 by 336 pixels cannot simply take a scanned page. There are two common solutions.

**Tiling.** Cut the image into tiles of the size that the encoder knows, and encode each tile separately. Add a small version of the whole image, the **thumbnail**, so that the model also sees how the tiles belong together. LLaVA-NeXT works like this. With patches of 14 pixels, a tile of 336 pixels has $24\cdot24=576$ tokens. An image of 1,344 by 896 pixels would need 4 by 3 tiles. If at most six tiles are allowed, the image is first made smaller, and then six tiles and one thumbnail give $7\cdot576=4{,}032$ tokens. Tiling reuses an existing encoder. But a word can be cut in two at a tile border, small images are enlarged without gaining information, and images that do not fit the grid are padded or distorted.

**Native resolution.** Train the encoder on images of their own size and shape. The number of patches then varies from image to image. Positions are given by row and column (a two-dimensional rotary embedding, Chapter 17), and patches of several images are packed into one row, where a mask separates them. [NaViT](https://arxiv.org/abs/2307.06304) introduced this packing, and Qwen2-VL and many later models use it. In addition, each group of 2 by 2 neighbouring patches is usually merged into one token before the language model. The same 1,344 by 896 image has 96 by 64 patches, so $6{,}144$. If the limit is about one megapixel, it is scaled down a little, and after merging 1,276 tokens remain.

The laboratory compares the two for four images.

| Image | Tiling | Native with merging |
|---|---|---|
| 336 × 336 | 1,152 | 144 |
| 1,344 × 896 photo | 4,032 | 1,276 |
| A4 page at 300 dpi, 2,480 × 3,508 | 4,032 | 1,290 |
| Banner, 1,920 × 200 | 4,032 | 483 |

This comparison is not entirely fair, and it is good to say so in an interview. The native column contains the 2 by 2 merging, which alone gives a factor of four. One could merge the tokens of tiles too. After dividing the first column by four, the photo would cost 1,008 tokens with tiles and 1,276 native. What remains as the real advantage of native resolution is the correct shape and the absence of cuts and enlargements. The large factor comes from merging.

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

### How much resolution text needs

For small print we can compute what survives. The **x-height** is the height of a small letter such as “x”. It is about half of the font size. One point is 0.3528 mm, so a letter of 10-point text has an x-height of about 1.76 mm. An inch has 25.4 mm. At 300 dots per inch this is $1.76/25.4\cdot300=20.8$ pixels.

An A4 page at 300 dpi has $2{,}480\cdot3{,}508=8.7$ million pixels. If we reduce it to 1 million, the *area* shrinks by the factor 8.7, but every *length* shrinks only by the square root, 2.95. The x-height falls to $20.8/2.95=7.1$ pixels. That is half of a patch of 14 pixels.

| Pixels per page | 10-point text | 8-point text | Visual tokens after merging |
|---|---|---|---|
| 0.25 million | 3.5 px | 2.8 px | 318 |
| 1 million | 7.1 px | 5.7 px | 1,275 |
| 4 million | 14.1 px | 11.3 px | 5,102 |

With 3 pixels an “e” and a “c” can hardly be distinguished, whatever model comes afterwards. How many pixels a given model needs must be measured, for example by plotting the reading accuracy against the letter height. The table shows the price of a remedy: twice the letter height costs four times the tokens. This is why models for documents allow more pixels for pages than for photos, or first look at a small version and then cut out the region they need. We return to this second idea at the end of the chapter. Controlled comparisons agree that this choice matters: in the study [MM1](https://arxiv.org/abs/2403.09611) image resolution had the largest effect of the encoder choices, and the form of the connector had little.

```python
for budget_mp, label in ((0.25, "0.25 MP"), (1.0, "1 MP"), (4.0, "4 MP")):
    scale = math.sqrt(budget_mp * 1e6 / (2480 * 3508))                         # an A4 page scanned at 300 dpi
    for pt in (8, 10):
        x_height_mm = pt * 0.3528 * 0.5                                         # x-height about half the point size
        px = x_height_mm / 25.4 * 300 * scale
        print("A4 page at %-7s: %2d-pt text has an x-height of %4.1f px (%.2f of a 14-px patch); %5d visual tokens after 2x2 merging"
              % (label, pt, px, px / 14, int(budget_mp * 1e6 / 14 ** 2 / 4)))
```

### Merging and compressing visual tokens

**Pixel shuffle** makes one token from four neighbours. Suppose each of four neighbouring patches has a vector with 2 numbers: $(1,2)$, $(3,4)$, $(5,6)$ and $(7,8)$. Pixel shuffle writes them one after the other: $(1,2,3,4,5,6,7,8)$. There is one token instead of four, and it is four times as wide. So far nothing is lost. The loss can happen in the next step, when a small network maps the wide vector to the width of the language model. This network is trained, so it can keep what the task needs. Averaging the four vectors to $(4,5)$ also gives one token, but the differences between the neighbours are gone before any training can save them.

How far can compression go? An unusual experiment is [DeepSeek-OCR](https://arxiv.org/abs/2510.18234). It writes text *into an image* and asks how many visual tokens are needed to read it back. Suppose a page has 1,000 text tokens and is shown to the model with 100 visual tokens. The compression is a factor of ten. The authors report a reading precision of above 96 percent at a factor of nine to ten, and about 60 percent at a factor of twenty. So one picture token can carry about ten text tokens. Some people see in this a new kind of memory for long contexts.

There is a catch. A strong language model can guess words that it cannot see. [A later study](https://arxiv.org/abs/2601.03714) replaced words and sentences so that the text no longer made sense and guessing did not help. The authors report that performance fell from about 90 to 20 percent. So part of the “reading” was guessing. For novels this may be acceptable. For invoice numbers it is dangerous, because a number cannot be guessed, and a wrong one looks as good as a right one. A good test of a reading model therefore contains random numbers and names.

**Removing tokens inside the language model.** Many visual tokens show empty background. [FastV](https://arxiv.org/abs/2403.06764) lets all tokens pass through the first layers, looks at how much attention each visual token receives, and drops the weakest. If an image has 576 tokens and half are dropped after layer 2 of 32, the total number of token-layer steps falls from $576\cdot32=18{,}432$ to $576\cdot2+288\cdot30=9{,}792$, that is, by 47 percent. The authors report almost no loss at this setting. With much stronger pruning, a [benchmark of such methods](https://arxiv.org/abs/2511.02650) finds clear losses. Two checks belong to every such method. Compare it with simply making the image smaller, which also saves tokens. And test on small text, because a question about a small number needs exactly the tokens that look unimportant before the question is understood.

### Connectors

The **connector** (or projector) maps visual features into the language model. Three designs are common.

**A small MLP.** Each visual token passes separately through two matrices with a nonlinearity between them. [LLaVA](https://arxiv.org/abs/2304.08485) made this design popular. With 1,152 inputs and a width of 4,096, the two matrices have $1{,}152\cdot4{,}096+4{,}096\cdot4{,}096=21.5$ million weights. That is 0.3 percent of a language model with 7 billion. The number of tokens stays the same.

**A resampler.** Here the network owns a fixed number of learned query vectors, for example 64. Each query looks at all visual tokens by attention and collects something. The result is always 64 tokens, whether the image was a stamp or a page. The Q-Former of [BLIP-2](https://arxiv.org/abs/2301.12597) and the Perceiver resampler of [Flamingo](https://arxiv.org/abs/2204.14198) work like this. The cost is predictable. But a page with 600 words must now pass through 64 vectors, and the queries are fixed before the question is known. For photos this can be enough. For documents it is a bottleneck.

**Cross-attention layers.** The visual tokens do not enter the text sequence at all. Extra layers inside the language model let each text token look at the visual features. The text sequence stays short. The language model gets new layers, though, and these must be trained.

Why does the form of the connector often matter so little? After the connector comes a language model with billions of weights. It can adapt to many ways of presenting the same information. It cannot bring back information that is no longer there. So we should ask what passes through: how many tokens, from which layers, at which resolution. The comparisons in MM1 at equal numbers of tokens and those of [Cambrian-1](https://arxiv.org/abs/2406.16860) point in this direction. When tokens must be reduced, methods that combine *neighbours* keep the local order of the picture, while queries that look everywhere mix it.

### Early and late fusion

So far the image first passed through its own encoder and met the text afterwards. This is called **late fusion**. In **early fusion** there is no separate pretrained encoder. The image goes almost directly into one common transformer. There are two forms. Fuyu maps raw patches with one matrix into the model. [Chameleon](https://arxiv.org/abs/2405.09818) first turns the image into **discrete codes**: it has a table of, say, 8,192 learned vectors, and each small region is replaced by the number of the closest one. An image is then a sequence of numbers, like a text. The model can predict such numbers too, and so it can also draw.

The word “early” is used in a second sense, and the two are easily confused. Some reports call it early fusion if *images are part of the pretraining from the beginning*, although the model has a separate encoder. So one should ask: early in the network, or early in the training?

**Early in the network.** An encoder brings knowledge from its own pretraining, but it fixes what the language model gets to see. A common model must learn seeing from nothing. One study trained [457 models](https://arxiv.org/abs/2504.07951) of different sizes to compare the two. The authors found no general advantage of late fusion. Early fusion was better for small models, and the difference shrank with size. In their mixture-of-experts models, experts specialised in one modality without being told to. This result holds for the amounts of data and the tasks in that study. A team with little image data still gains much from a pretrained encoder.

**Early in the training.** The report on [Kimi K2.5](https://arxiv.org/abs/2602.02276) compares three plans with a fixed number of text and image tokens. Images can be mixed in from the start, at a share of 10 percent. Or they come after half of the training at 20 percent, or after 80 percent of it at 50 percent. Let us check that these are the same amounts. With 100 units in total, the first plan has $100\cdot0.1=10$ units of image tokens, the second $50\cdot0.2=10$ and the third $20\cdot0.5=10$. The early plan was best in most of their tests, for example 65.7 against 61.5 points in reading text from images between the first and the last. The model itself still has a vision encoder, so this says nothing about the first question.

### Reading and drawing in one model

A model that can also produce images has to solve two different tasks with visual features. To *understand* an image, it should ignore unimportant details: two photos of the same dog should look similar. To *draw* an image, it needs exactly these details, such as the texture of the fur. This is why a single visual representation is difficult.

There are several answers. Janus uses two encoders, one for each task, and one common transformer. Emu3 turns images into discrete codes and simply predicts the next code. [Transfusion](https://arxiv.org/abs/2408.11039) uses one transformer with two losses: next-token prediction for text, and a diffusion loss for image patches (Chapter 24 explains diffusion). [BAGEL](https://arxiv.org/abs/2505.14683) has separate experts for understanding and for drawing that see the same sequence through common attention, and it learns from long sequences where text, images, video and web pages alternate. Newer work looks for one representation that serves both, for example codes in two levels, one for meaning and one for detail ([SemHiTok](https://arxiv.org/abs/2503.06764)).

An interviewer may ask what one gains. A possible gain is editing: “make the car red and keep everything else” needs understanding and drawing at the same time. A possible loss is that the two losses disturb each other. A fair test compares the common model with two separate models that together have the same number of weights and the same training cost.

### Audio, video and omni models

**Audio** enters through a speech encoder, often the one from Whisper. The sound is cut into short time steps, each step becomes a vector, and a connector maps it to the language model. Suppose the encoder gives 25 vectors per second. One minute then costs 1,500 tokens. The same minute as written text, at 150 words, costs about 200. So listening is expensive compared with reading a transcript, but the transcript has lost the tone of voice, the pauses and the noises.

**Video** adds time. At one image per second and 256 tokens per image, a minute costs 15,360 tokens. Neighbouring images are similar, so several can be combined. Kimi K2.5 takes up to four consecutive frames together and averages them at each place, which gives four times fewer tokens. Chapter 153 treats video in detail.

An **omni model** takes text, images, sound and video together and may answer with speech. The parts must fit in time. If a glass breaks at second 7, the sound of second 7 and the picture of second 7 should carry the same time position. Qwen2.5-Omni therefore orders sound and picture tokens by their time and gives them common time positions. It also divides the work between a “thinker”, which writes text, and a “talker”, which turns it into speech while the text is still being produced (Chapter 159).

Every new modality also adds a data pipeline and a set of tests. It can also harm the others. We come back to this under training.

### Long context and reasoning

A document of 100 pages with 1,275 tokens each needs 127,500 tokens. Long inputs need suitable position encodings (Chapter 17), attention that is computed in parts on several GPUs (Chapter 42), and fewer tokens per page. A long context window alone does not mean that the model uses it well. One should place the needed information on different pages and check whether the accuracy depends on the place.

Reasoning comes mainly from the language model and is strengthened by training with checkable answers (Chapters 36 and 152). A special failure of multimodal models is correct reasoning about a wrongly seen picture. We study it near the end of the chapter.

### Mixture-of-experts multimodal models

In a **mixture of experts** (MoE, Chapter 20) each MLP is replaced by $E$ smaller networks, the experts. A **router** sends each token to its best $k$ experts. The model has many weights but uses only a few of them for each token. Llama 4, DeepSeek-VL2, Kimi K2.5 and the large versions of Qwen3-VL are built like this. The version of Qwen3-VL with about 235 billion weights uses about 22 billion per token.

Images create a problem that text alone does not have. One image brings hundreds of tokens, and they resemble each other. So the router may send most of them to the same few experts. Suppose there are 8 experts and 8,000 tokens. On average each expert gets 1,000. In many systems an expert has a fixed limit, the **capacity**. With the capacity factor 1.25 the limit is 1,250 tokens. If an expert is sent 2,000 tokens, 750 are too many. They are **dropped**: they skip the expert and keep only their residual connection (Chapter 18). They are not lost completely, but they miss one step of processing.

The laboratory uses 8,192 tokens. Text tokens choose the 8 experts equally often. Image tokens choose two of them with probability 0.35 each.

| Share of image tokens | Busiest expert compared with the mean | Dropped tokens | Balance loss |
|---|---|---|---|
| 20 % | 1.35 times | 2.2 % | 1.04 |
| 50 % | 1.92 times | 16.3 % | 1.29 |
| 80 % | 2.44 times | 29.1 % | 1.71 |

The first number can be found by hand. At 20 percent image tokens, a favoured expert gets the share $0.2\cdot0.35+0.8\cdot0.125=0.17$. The mean share is 0.125, and $0.17/0.125=1.36$. The simulation gives almost the same.

The last column is the balancing loss of the Switch Transformer, $E\sum_i f_iP_i$. Here $f_i$ is the fraction of tokens that go to expert $i$ and $P_i$ is the mean probability that the router gives it. If all are equal, each term is $\frac1E\cdot\frac1E$, there are $E$ of them, and with the factor $E$ in front the result is 1. Larger values show imbalance. One can add this loss to the training. But then the router is pushed to send image tokens to experts that do not suit them.

Other remedies are to remove the limit and let experts process batches of different size, to balance text and image tokens separately, to have experts for one modality together with common ones, and to keep the share of image tokens similar in all batches. Whatever one chooses, load and dropped tokens should be recorded *for each modality*. An average over all tokens can hide that only image tokens are dropped.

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

### The order of the work

We now have an encoder that knows pictures, a language model that knows language, and a connector that knows nothing. Its weights are random. If we trained everything together from the first step, the random connector would send noise into the language model, and the large errors would change weights that were good before. This suggests an order.

**Stage 1: alignment.** Freeze the encoder and the language model. Train only the connector on images with captions. It learns to place the visual vectors where the language model can use them.

**Stage 2: multimodal pretraining.** Now more parts, often all, are trained on a large mixture: captions, documents where text and images alternate, scanned pages, charts, boxes around objects, and video. Text without images stays in the mixture, so that the language ability is kept.

**Stage 3: supervised fine-tuning.** The model learns the form of a dialogue from examples: a question about an image, and a good answer.

**Stage 4: preferences and rewards.** The model compares better and worse answers, for example with and without invented objects (Chapter 36). For tasks with a checkable answer it can learn from rewards.

The loss in the first three stages is the masked loss from the beginning of this chapter. Visual tokens are inputs and not targets, unless the model should also draw.

### A recipe with numbers

[LLaVA-1.5](https://arxiv.org/abs/2310.03744) is a small recipe that is worth knowing. The first stage trains the connector on about 558,000 image–caption pairs with a batch of 256 and a learning rate of 0.001. These are $558{,}000/256\approx2{,}180$ steps. The learning rate is high, because the new connector must move far and nothing else can be damaged. The second stage trains the connector and the language model on about 665,000 dialogues with a batch of 128 and a learning rate of 0.00002, fifty times smaller. This gives about 5,195 steps. The encoder stays frozen in both stages.

Later recipes also train the encoder, usually with a smaller learning rate than the rest. Its knowledge is valuable, and at the beginning the signal that arrives through the language model is noisy.

Studies of the data have taught at least as much as studies of the architecture. In MM1, captions helped most with describing images, and documents with alternating text and images helped with several images and with examples in the prompt. Pure text kept the language ability. The final mixture had about 45 percent captions, 45 percent alternating documents and 10 percent text. LLaVA-OneVision goes from single images to several images and then to video, so that the scarce video data can build on skills learned from many images. [Molmo](https://arxiv.org/abs/2409.17146) collected new data from people. They *spoke* their image descriptions, because people say more than they type, and they pointed at objects. The authors reached competitive results without copying the answers of closed models.

### Frozen or trainable?

This is a frequent interview question, and the answer depends on what we can afford. Suppose the features of a 1,000-token image with 1,152 numbers in 2 bytes are stored on disk. That is 2.3 MB per image, often more than the JPEG file itself. With a frozen encoder we can compute these features once and reuse them. The GPUs then never run the encoder during training. But we can no longer change the image by random crops, and when the encoder or the image preparation changes, all stored features are out of date.

So a stored feature must carry the versions of everything that produced it: the raw image, the preparation program with its settings, and the encoder. If one of them differs from what the training expects, the program should stop. Otherwise the model learns from one encoder and is used with another.

If the encoder is trained, features must be computed fresh in every step. A middle way freezes the encoder first and opens it later, or trains only its last layers. The decision should follow an experiment: train both versions on the same data and compare on tasks that need detail and on the cost.

### When one modality wins

A model with two inputs can take the easy way. Suppose 70 percent of the training questions can be answered from the text alone. The model quickly learns to do this. The loss falls, and the image contributes little. The remaining questions produce only a weak signal to look at the picture. This is **modality imbalance**. In the extreme case the model ignores one input, which is called **modality collapse**. The training loss does not warn us. To find it, one can exchange the image for a wrong one and see whether the answers change.

There is also interference between the tasks. A test for this looks at the gradients. Take a batch with images and a batch with text only, and compute the gradient of the same weights for each. Suppose they are $g_v=(3,1)$ and $g_t=(-1,2)$. Their inner product is $-3+2=-1$, and the cosine is $-1/(\sqrt{10}\sqrt5)=-0.14$. A small step against $g_v$ would thus make the text loss slightly larger. If this cosine is often strongly negative for some layers, the two tasks fight over them. Remedies are a different mixture, a smaller learning rate for these layers, or separate weights for each modality in some places. Single batches are noisy, so such a measurement needs averages over many of them.

What can one change? First the data: more questions that need the image. Second the training: drop the text or the image for a small part of the examples (**modality dropout**). This also teaches the model to handle a missing input. It must then learn to say that information is missing, and not to guess. Third the weights of the losses, which we look at now.

### Sampling probability or loss weight?

There are two ways to give a source more influence: show it more often, or multiply its loss. On average they can have the same effect. Suppose source A is drawn with probability $p_A$ and its loss is multiplied by $w_A$. Its expected gradient is

```math
p_A\,w_A\,\mathbb E[g_A].
```

Drawing it with probability 0.2 and weight 1 gives the same average as probability 0.1 and weight 2. But three things differ. The sampled version sees twice as many different examples. The weighted version has larger single steps and therefore more noise: the mean square of the contribution is $0.2\cdot1^2=0.2$ in one case and $0.1\cdot2^2=0.4$ in the other, for gradients of size 1. And the costs differ, because each drawn example must be computed. With an optimizer such as Adam, which divides by the size of recent gradients, even the average effect is no longer exactly the same.

One must also say *what* is counted. Suppose a batch has 50 captions with 300 tokens each and 50 text documents with 1,000 tokens each. By examples it is half and half. By tokens the captions have $15{,}000/65{,}000=23$ percent. And if only 30 tokens of each caption example count in the loss, while all text tokens count, the captions have $1{,}500/51{,}500=2.9$ percent of the loss terms. A sentence like “half of our data has images” therefore says little. One should report the share of examples, of tokens, of loss terms and of computing time.

The mixture need not be constant. A schedule can begin with simple captions and small images and add documents and higher resolution later. This saves computing time early. But the end of the training has the strongest influence on the final model, and a source that disappears can be forgotten. A small share of every important source should stay until the end.

## The data engine

### Sources

A model can only learn what its data shows. Different sources teach different skills.

**Image–text pairs from the web.** Many websites give an image a short text for people who cannot see it, the alt text. Collections such as [LAION-5B](https://arxiv.org/abs/2210.08402) contain billions of such pairs. There are many of them, but the texts are short and often say little (“IMG_2041”).

**Documents where text and images alternate.** Web pages and articles keep the order of paragraphs and pictures ([OBELICS](https://arxiv.org/abs/2306.16527)). They teach how several images relate to each other and to a longer text.

**Documents, tables and charts.** Many of them are produced by programs, so that the correct text is known. They teach reading.

**Grounding data.** Here a phrase is linked to a place: “the left cup” belongs to a box or a point. It teaches where things are.

**Video with text.** Transcripts and descriptions with times teach what happens in which order.

**Instruction data.** Questions with good answers, written by people or by strong models and then checked, teach how to answer.

[FineVision](https://arxiv.org/abs/2510.17269) shows how much work lies between “public data exists” and “we can train on it”. The authors brought more than 200 public sources into one format, with 24 million examples. They removed duplicates and searched for overlap with 66 public tests.

### From raw files to training examples

It is useful to keep three layers of data. The **raw layer** holds the files as they arrived, with their source, date and licence, and is never changed. The **cleaned layer** holds decoded and checked images and texts in one format. The **derived layer** holds everything computed from them: captions, quality scores, hashes, stored features, finished training files. When a better filter appears, we can compute the derived layer again without asking the web a second time. If someone demands that a picture be deleted, we can follow it from the raw layer into every derived file.

The cleaning follows an order that puts cheap checks first. Suppose we start with one billion pairs. A check of file and size costs almost nothing and removes 20 percent. A language and safety check removes 15 percent of the rest. Removing duplicates leaves 70 percent of what is then there. Finally a neural network scores the remaining pairs, and we keep the best 30 percent. The result is $10^9\cdot0.8\cdot0.85\cdot0.7\cdot0.3=143$ million. The expensive network had to look at only 476 million pairs instead of one billion. These shares are invented for the example. A real pipeline must measure them and look at a sample of what each step throws away.

### Filtering by a model

A model with a contrastive loss gives each pair a similarity. A photo of a bridge with the text “stone bridge in autumn” may score 0.31, and with “click here to enlarge” 0.12. **CLIP-score filtering** keeps the pairs with the highest scores. In the experiments of [DataComp](https://arxiv.org/abs/2304.14108) the training program was fixed and only the choice of data changed. Keeping about the best 30 percent was a strong simple method. Better selection gave better models at the same computing cost.

But the filter has its own taste. It keeps what it already understands. A correct text in a rare language, a technical drawing or a page of dense print may get a low score, because the filter model never learned them. The new model then inherits these gaps. So thresholds should be set separately by language and by type of image. For documents one needs other filters, for example one that compares the text in the caption with text that a reader finds in the image.

[Data filtering networks](https://arxiv.org/abs/2309.17425) are models trained only for this selection. Their authors found that a model that classifies images better is not always a better filter. A filter must therefore be judged by its product: train a small model on the selected data and test *that*.

Rules for size, language and watermarks complete the pipeline, together with filters for unsafe content and for personal data such as faces, licence plates and identity papers. For the last group, the two mistakes are not equally bad. A harmless picture thrown away costs little. A private one that has been learned cannot easily be removed again. So one accepts more false alarms.

**Quality or quantity?** Is it better to train on 100 million excellent pairs or on 400 million mixed ones? The answer can change with the training budget. With 100 million training samples, each excellent pair is seen once. With 1.2 billion samples it is seen 12 times, while the larger set repeats only 3 times. Repeated examples teach less and less. So a strict filter that wins in a short experiment can lose in the long training. The experiment should be done with several sizes and several filter strengths, so that one sees whether the curves cross.

### Finding near-duplicates

The same text appears on the web thousands of times with small changes. Exact comparison misses them. We need a measure of similarity, and a way to avoid comparing all pairs.

**The measure.** Cut a text into all pieces of $k$ neighbouring characters, the **shingles**. With $k=2$, “banana” gives ba, an, na (repetitions count once). “bandana” gives ba, an, nd, da, na. The two sets share 3 pieces, and together they have 5. The **Jaccard similarity** is the shared number divided by the total, $s=|A\cap B|/|A\cup B|=3/5=0.6$.

**A short fingerprint.** Give every possible shingle a random place in a queue. For each text, write down which of its shingles comes first. When do the two texts write down the same one? Look at the five pieces of both together. Each has the same chance to be the very first. If it is one of the 3 shared pieces, it is the first for both texts. If it is one of the other two, only one text has it, and the other must write down something else. So the chance of agreement is exactly $3/5$, the Jaccard similarity. This is **MinHash**.

One queue gives only yes or no. With 256 independent queues we count how often the texts agree and divide by 256. The result varies around the true value. Its standard deviation is $\sqrt{s(1-s)/256}$, which is 0.03 for $s=0.6$. Each text is now represented by 256 numbers, however long it is. In the laboratory, two captions that differ in two words have a similarity of 0.64, and the estimate is 0.64 too. An unrelated caption has 0.01 in both. The queues are produced by simple hash functions, which are only an approximation to perfect random orders.

**Avoiding all pairs.** A billion texts have about $5\cdot10^{17}$ pairs. **Locality-sensitive hashing** (LSH) sorts similar texts into the same drawer. Divide the 256 numbers into $b$ bands with $r$ numbers each, for example 32 bands of 8. Two texts become *candidates* if at least one band agrees completely. Only candidates are compared.

We follow the probability step by step for $s=0.8$. All 8 numbers of one band agree with probability $0.8^8=0.168$. The band differs somewhere with probability $0.832$. All 32 bands differ with probability $0.832^{32}=0.003$. So at least one agrees with probability 0.997. In general:

```math
P(\text{candidate})=1-(1-s^r)^b .
```

For $s=0.5$ this is only 0.12, and for $s=0.7$ it is 0.85. The curve rises steeply in between. More numbers per band make the test stricter, and more bands make it more generous. For $s=0.5$, 12 percent of the pairs are still candidates, and so the second step, the real comparison, is needed.

**Groups.** If A resembles B and B resembles C, the three form a group, although A and C may differ more. Usually one keeps the best member of a group, for example the image with the highest resolution and the longest correct caption. Very long chains can connect texts that have nothing to do with each other, so large groups should be checked.

**Images.** For images one can use a **perceptual hash**: make the picture very small and grey, and write down for each place whether it is brighter than its neighbour. This gives, for example, 64 bits that hardly change when the image is scaled or compressed. Two images are compared by the number of different bits. Embeddings from a network find more distant copies, such as the same picture with another text on it.

For pairs we must decide what a duplicate is. The same photo with two different good descriptions may be useful twice. The same standard text (“product image”) under a million different photos is almost worthless. So one looks at image and text separately and then at the combination.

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

**Decontamination** uses the same tools for another purpose. Here we compare the training data with the test sets and remove what matches. A test question that the model has seen during training measures memory and not ability.

### Better captions and synthetic data

Alt text says what the author of the page wanted to say. Under a photo of a kitchen may stand “Our summer sale”. **Recaptioning** lets a strong model write a new description of what can be seen. Studies such as [ShareGPT4V](https://arxiv.org/abs/2311.12793) report clear gains from detailed captions. The danger is that the mistakes of this model are copied a million times. If it invents a chair in 5 percent of the kitchens, the new model learns that kitchens have chairs. So one checks samples of the captions statement by statement, and keeps a part of the original texts, which contain names and facts that no captioner can see.

**Synthetic data** turns the direction around. A program chooses a table of numbers, draws a chart from it and asks questions. The correct answer is known, because we made the chart. There are four typical ways to fail.

The first is *narrowness*. The program draws in ten styles, and a photographed chart on crumpled paper looks different. The remedy is variation and a share of real data. The second is *a pattern in the questions*. If the generator lists the largest bar first in 60 percent of the charts, a model can answer “which bar is highest?” without looking and is right in 60 percent. A test without the image discovers this. The third is *a weak check*. A program confirms that the final answer is 42, but the reasoning that led there may be wrong. The fourth is *feedback*. If each model learns from the texts of the previous one, rare things disappear step by step. Fresh real data and several different generators work against this.

**People** remain necessary for test sets, for preferences and for hard cases. They need a clear guide with examples, a short test before they begin, and hidden questions with known answers during the work. Unclear cases go to an experienced person.

### Do the annotators agree?

Two people label 100 images as “chart” or “no chart”. The table shows how often each combination occurred.

| | Second: chart | Second: no chart |
|---|---|---|
| First: chart | 40 | 10 |
| First: no chart | 5 | 45 |

They agree on 85 of 100 images. But some agreement happens by luck. The first person says “chart” in 50 percent of the cases and the second in 45 percent. If both guessed with these frequencies, both would say “chart” in $0.5\cdot0.45=0.225$ of the cases and both “no chart” in $0.5\cdot0.55=0.275$. Together this is 0.5. **Cohen's kappa** asks which part of the possible improvement over luck was reached:

```math
\kappa=\frac{p_o-p_e}{1-p_e}=\frac{0.85-0.5}{1-0.5}=0.7 .
```

Here $p_o$ is the observed agreement and $p_e$ the agreement by luck. A value of 1 is perfect agreement and 0 is what luck gives. For more than two people there is a related measure, Fleiss' kappa.

**Who is right?** Kappa does not answer this. Take one image and three annotators. From earlier work we know that they are right in 90, 60 and 60 percent of the cases, and both classes are equally common. The first says “chart”, the two others say “no chart”. The majority says “no chart”. Now compare the two explanations. If it is a chart, the first is right and two are wrong: $0.9\cdot0.4\cdot0.4=0.144$. If it is no chart, the first is wrong and two are right: $0.1\cdot0.6\cdot0.6=0.036$. The probability of “chart” is $0.144/(0.144+0.036)=0.8$. One good annotator outweighs two weak ones.

But how do we know who is good? The method of **Dawid and Skene** (1979) finds it from the labels alone. Start with the majority vote as a first guess of the truth. Count for each annotator how often they agree with this guess. This gives a first estimate of their quality. With these qualities, compute the probability of each class for each item, as we just did. Now we have a better guess of the truth, and we repeat until nothing changes. This alternation is the EM algorithm. The full method stores for each annotator $j$ a table $`\pi^{(j)}_{kl}`$: the probability of saying class $l$ when class $k$ is true. So it can also learn that somebody always confuses two particular classes.

The laboratory simulates 2,000 items with three classes and five annotators who are right in 90, 85, 75, 55 and 40 percent of the cases. The two best agree on 78 percent of the items, with kappa 0.68. The best and the worst agree on 41 percent, with kappa 0.11. The majority vote finds the right class for 89.9 percent and Dawid–Skene for 94.7 percent. The estimated qualities are 0.90, 0.86, 0.77, 0.54 and 0.42, close to the truth.

The method has a weak point. It assumes that the annotators make their mistakes independently. If the chart is blurred and everybody reads 8 instead of 3, all agree, and the method is sure of a wrong answer. Only questions with known answers or a careful second look can find this. Chapter 72 places these methods in a complete labelling process.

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

### Versions and traces

Six weeks after a training run somebody asks why the model has become worse at reading Thai. To answer, we must know exactly which data it saw. Each version of a data set therefore gets a **manifest**, a file that describes it completely: the sources with their dates, every filter with its program version and threshold, the settings of the duplicate search, the mixture, and a checksum of each finished file. A finished version is never changed. A correction makes a new version.

In addition, every training example should point back to its source and licence. If a photographer demands removal, we must find all examples made from the photo: the cut-outs, the new captions and the stored features. Deleting it from the data does not remove it from a model that was already trained. The honest answer names both: from which version on it is gone, and which models have seen it.

### Mixtures

In which proportion should the sources be mixed? A simple rule has one dial. Let source $i$ have $n_i$ examples, and give it a weight proportional to $n_i^{1/T}$. $T$ is called the **temperature**.

Take two sources with 10,000 and 100 examples. With $T=1$ the weights are 10,000 and 100, and the small source gets 1 percent. With $T=2$ we take square roots, 100 and 10. The small source gets $10/110=9$ percent. With a very large $T$ both weights approach 1, and each source gets half.

A larger share for a small source means repetition. The number of passes, or **epochs**, is the number of drawn samples divided by the size of the source. The laboratory has five sources, from 5 billion web pairs down to 10 million grounding examples, and draws 2 billion samples.

| Temperature | Share of the smallest source | Passes over it |
|---|---|---|
| 1 | 0.2 % | 0.4 |
| 2 | 2.7 % | 5.5 |
| 5 | 10 % | 20.5 |

Is repetition harmful? For language models one [study](https://arxiv.org/abs/2305.16264) found that up to about four passes were nearly as good as new data and that later passes helped less and less. For images with changing crops, or synthetic data that can be made new each time, the limit may be different.

The best mixture is found by experiments with small models. Two cautions apply. A mixture that is best for a small model may not be best for a large one, so the final candidates should be tested at a second size. And more grounding means less of something else, since the shares add up to one. So the result always needs all tests and not only the one that should improve.

```python
sizes = {"web image-text": 5e9, "interleaved docs": 4e8, "OCR / charts": 5e7, "video-text": 2e8, "grounding": 1e7}
budget = 2e9
n = np.array(list(sizes.values()))
for T in (1.0, 2.0, 5.0):
    p = n ** (1 / T); p /= p.sum()
    epochs = p * budget / n
    print("T=%.0f: mixture %s | epochs over smallest source %.1f" % (T, np.round(p, 3), epochs[-1]))
```

### Learning the mixture: DoReMi

Could a program find the weights? A first idea: give more weight to the source with the highest loss. This fails. Suppose clean documents have loss 1.2 and random strings have loss 3.0. The random strings have a high loss because nobody can predict them. More of them teaches nothing.

The idea of [DoReMi](https://arxiv.org/abs/2305.10429) is to compare with what is *reachable*. First train a small **reference model** with ordinary weights. Say it reaches 1.0 on the documents and 3.0 on the random strings. Then train a second small model, the **proxy**, and look at the difference. Documents: $1.2-1.0=0.2$. Random strings: $3.0-3.0=0$. This difference is the **excess loss**. Only the documents promise an improvement, so they get more weight.

The weights change by multiplication. Let both sources have the weight 0.5. For a step size of $\eta=2$ the documents get the factor $e^{2\cdot0.2}=1.49$ and the strings $e^0=1$. The weights 0.746 and 0.5 are divided by their sum, 1.246, and become 0.599 and 0.401. In symbols, for source $d$ with excess $\lambda_d$,

```math
\alpha_d\ \leftarrow\ \frac{\alpha_d\,e^{\eta\lambda_d}}{\sum_j\alpha_j\,e^{\eta\lambda_j}} .
```

A little equal weight is mixed in, so that no source disappears. The proxy trains with the current weights, and these change in every step. At the end the *average* weights over the whole training are used for the large model.

Behind this stands a game. One player chooses the weights to make the worst excess large, and the other, the model, tries to make it small:

```math
\min_\theta\ \max_\alpha\ \sum_d\alpha_d\big[\ell_d(\theta)-\ell_d(\theta_{\text{ref}})\big].
```

Here $\ell_d$ is the loss on source $d$ and $\theta$ stands for the weights of the proxy. The goal is thus a model without a very weak source, and not necessarily the best average.

The laboratory gives each of five sources a loss of the form $c_d+a_dm^{-0.3}$ after $m$ examples. The part $c_d$ can never be learned, and the part $a_d$ shrinks with more data. The fourth source is noise: $c=3.0$ and $a=1$.

| Weights | Mean loss | Largest loss above equal weights |
|---|---|---|
| Equal | 1.249 | 0 |
| By size | 1.328 | 0.236 |
| Temperature 5 | 1.254 | 0.017 |
| DoReMi-style | 1.248 | 0.006 |

The procedure reduces the noisy source to 0.059 and raises synthetic documents to 0.289 and grounding to 0.257. The mean loss, however, is almost the same as with equal weights. We should say this openly: in this small example the method avoids noise, but it does not beat the simplest choice in a useful way. The original authors report gains for language models. Another weakness is that the reference must be good enough. A source that the small reference cannot learn, but a large model could, looks like noise.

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

### Learning from failures

The most useful data often comes from looking at mistakes. Test the model on many separate groups of questions. Read the wrong answers and sort them: small text misread, wrong count, invented object, poor Thai. Suppose 200 wrong answers contain 90 with small text, 50 with counting, 40 with invented objects and 20 others. Small text explains 45 percent.

Now look for the cause before collecting data. If the letters are too small after resizing, more examples will not help. If they are large enough, look in the training data: are there few such pages, or are their labels wrong? Then add or repair, train again, and check two things: did this group improve on *new* examples, and did any other group become worse? The new test examples must not come from the same documents as the added training examples.

## Training infrastructure

### Packing: no empty seats

A batch contains a short caption, a scanned book and a video. A GPU works with rectangular tables, so every row must have the same length. If each example gets its own row of 4,096 positions, an example with 300 tokens uses only $300/4096\approx7.3$ percent of it. The rest is **padding**: the GPU computes, and nobody learns.

**Packing** puts several complete examples into one row. Finding the best packing is hard in general, but a simple rule works well. Sort the examples from long to short, and put each into the first row that still has room. This is *first-fit decreasing*.

Take rows of length 10 and examples of length 7, 5, 4, 3 and 1. The 7 opens row one and the 5 opens row two. The 4 does not fit into row one, which has 3 places left, but it fits into row two. The 3 fills row one. The 1 fills row two. Two full rows are enough. Without packing we would need five rows, and only 20 of 50 places would be used. In the laboratory 4,000 padded rows become 884.

**The examples must not see each other.** Suppose three examples of 300, 900 and 500 tokens share a row. The ordinary causal mask lets each token see everything before it. Each of the 900 tokens of the second example would then see the 300 tokens of the first, which gives $900\cdot300=270{,}000$ wrong pairs. Each of the 500 tokens of the third would see $300+900=1{,}200$ foreign tokens, which gives another $500\cdot1{,}200=600{,}000$.

How many pairs does the causal mask allow in total? The first token sees 1 position (itself), the second 2, and the last 1,700. The sum is $1{,}700\cdot1{,}701/2=1{,}445{,}850$. So 870,000 of 1,445,850 pairs, about 60 percent, connect different examples. A question about a cat would be answered while looking at an unrelated invoice.

The repair is a second condition. A token may look at an earlier token only if both belong to the *same* example. Written as a table, the allowed pairs form separate triangles along the diagonal. Attention programs for examples of different length receive the borders between the examples and never compute the other pairs. The position numbers also start again in each example, so that a packed example looks exactly as it does alone.

A simple test finds mistakes here: compute the loss of an example alone and inside a packed row. The two values must agree up to rounding.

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

If the examples are very long, or a program cannot handle borders, one can use **bucketing** instead: collect examples of similar length and pad only to the longest of the group. This wastes a little more. The buckets must be mixed over time. Otherwise the model sees only short examples for an hour and then only long ones.

### The slowest GPU decides

In data-parallel training each GPU computes the gradient of its own examples. Then all gradients are averaged. Nobody can continue before the last one has finished.

Suppose eight examples need 8, 6, 5, 4, 3, 2, 2 and 2 units of work, 32 in total. Four GPUs get two each. If we deal them out in this order, the GPUs have $8+6=14$, $5+4=9$, $3+2=5$ and $2+2=4$ units. The step takes 14 units, but on average each GPU works only 8. The **efficiency** is $8/14=57$ percent.

A better way deals them out like a snake. In the first round the GPUs one to four receive 8, 6, 5 and 4. In the second round we go backwards: GPU four receives the 3, and the others receive 2 each. The loads are 10, 8, 7 and 7. The efficiency is $8/10=80$ percent, with exactly the same work.

The laboratory has 64 GPUs with 16 examples each, and an example has between 0 and 16 images. Random assignment reaches an efficiency of 0.60 and the snake 0.89. In practice one also limits the number of images per example.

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

**What does an example cost?** To balance the work we must know it in advance. The number of tokens alone is not enough. A useful estimate has one part for the language model and one for the encoder:

```math
t\ \approx\ t_0+a\,n_{\text{tokens}}+b\,n_{\text{patches}}+c\,n_{\text{patches}}^2 .
```

Here $n_{\text{tokens}}$ is the length for the language model, and $n_{\text{patches}}$ the number of patches of one image. The square comes from the attention between all pairs of patches. (For very long texts the language model needs a square term too.) The constants depend on the machine, so one measures the time for a few hundred examples and fits them. With several images, each contributes its own square. Four images with 1,000 patches need $4\cdot1{,}000^2$ pairs, and one image with 4,000 patches needs four times as many.

There is a second trap. If one batch contains only text, the encoder has nothing to do and its weights get no gradient. Some training programs then wait forever, because they expect a gradient from every GPU. A common trick is to send a tiny blank image through the encoder and to multiply its loss by zero.

### From storage to the GPU

**How much data is it?** Ten billion small images of 64 kilobytes need 640 terabytes. Video is far larger. At 5 megabits per second, one hour has $5\cdot10^6/8\cdot3{,}600=2.25$ gigabytes. One hundred million hours would need 225 petabytes. This is why video collections often store selected scenes at low resolution.

**Large files instead of tiny ones.** Reading a billion small files is slow, because each request has a waiting time. So thousands of examples are written one after the other into one larger file, a **shard**, which is read from beginning to end.

**Shuffling.** But now neighbours in the file stay neighbours. A perfect random order would again need single requests. The usual compromise has two parts. First, the order of the shards is random. Second, the program keeps a buffer of, say, 10,000 examples in memory, always takes a random one and refills the empty place. If a shard contains only pages from one website, the buffer should hold examples from many shards at the same time. It is better still to mix the examples once when the shards are written.

**Decoding.** A JPEG must be unpacked, resized and cut before the GPU can use it. Suppose eight GPUs together consume 2,000 images per second and one processor core prepares 100 per second. Then 20 cores are busy only with this. If just 10 cores are available, the GPUs wait half of the time, however fast they are. Remedies are more cores, decoding on the GPU, images stored at the size that is needed, and preparing the next batches in advance.

**Restarting.** After a failure, training must continue with the data that has not been seen yet. So a checkpoint also stores the position in the data and the state of the random numbers, and not only the weights.

### Many GPUs, two different networks

The language model is distributed over many GPUs with the methods of Chapters 40 to 43. The encoder makes this harder, because its work changes with the images.

**How large is the encoder's part?** Take an encoder with 0.4 billion weights, 27 layers and width 1,152, and a language model with 7 billion weights. One pass costs about two operations per weight and token, one multiplication and one addition. An image with 0.25 megapixels has 1,275 patches. The matrix layers of the encoder cost $2\cdot0.4\cdot10^9\cdot1{,}275=1.0\cdot10^{12}$ operations. The attention between all pairs of patches adds about $4\cdot27\cdot1{,}275^2\cdot1{,}152=0.2\cdot10^{12}$. After merging, 318 tokens go to the language model, which needs $2\cdot7\cdot10^9\cdot318=4.5\cdot10^{12}$. The encoder is thus the smaller part.

Now take 4 megapixels. The number of patches is 16 times as large, 20,408. The matrix layers cost 16 times as much, but the attention costs $16^2=256$ times as much. Together the encoder needs $6.8\cdot10^{13}$ operations, about the same as the language model with $7.1\cdot10^{13}$. Although it has seventeen times fewer weights, it does half of the work.

Memory grows too. For the backward pass, about 16 intermediate tables per layer must be kept (a rough assumption). This is $20{,}408\cdot1{,}152\cdot27\cdot16\cdot2$ bytes, about 20 gigabytes for one image. **Checkpointing** (Chapter 40) stores fewer of them and computes the others again. **Windowed attention** lets most layers look only at a neighbourhood, so that the square term almost disappears.

**The assembly line.** In pipeline parallelism the first group of GPUs computes the first layers and hands the result to the second group, and so on. Such a line runs at the speed of its slowest station. If the encoder sits in the first station, a batch with many images holds up the whole line.

The training of [Kimi K2.5](https://arxiv.org/abs/2602.02276) solves this in three steps. First, the images of the whole batch are divided over *all* GPUs, balanced by the number of patches. The encoder computes its output vectors, and the intermediate values are thrown away. The vectors are sent to the first station of the line. Second, the language model runs forwards and backwards as if it had only text. At its input we obtain the gradient with respect to the visual vectors. Third, the images are again divided over all GPUs. The encoder repeats its forward pass, and the backward pass begins with the gradient that was collected. The price is one additional forward pass of the encoder. The gain is that the line never waits for images. The authors report 90 percent of the speed of training with text alone.

Why is the result correct? By the chain rule, the encoder needs only one thing from the language model: the gradient at the place where the two meet. When and where it was computed does not matter, as long as the weights have not changed in between.

**What to watch.** Useful measurements are the share of the theoretical computing speed that is really used, the time spent waiting for data, the time per step for each GPU, the share of padding and the loss for each source. With hundreds of GPUs something fails regularly. So checkpoints are written often and in the background (Chapter 43).

### Serving a model that sees

At use, a request passes through three phases. The image is **encoded**. All input tokens are read at once, which is called **prefill**. Then the answer is written token by token, which is called **decode**.

Consider a conversation with 8 questions about one image. Encoding takes 40 ms. The image has 1,280 tokens, each question 60 and each answer 150. Reading costs 0.05 ms per token and writing 12 ms per token. Without any memory, the whole conversation is read again in every turn. Turn one reads $1{,}280+60=1{,}340$ tokens, and each later turn has $60+150=210$ more. Together this is $8\cdot1{,}340+210\cdot(0+1+\cdots+7)=10{,}720+5{,}880=16{,}600$ tokens.

| What is remembered | Encoding | Reading | Together |
|---|---|---|---|
| Nothing | 8 · 40 = 320 ms | 16,600 · 0.05 = 830 ms | 1.15 s |
| Output of the encoder | 40 ms | 830 ms | 0.87 s |
| Keys and values of the conversation | 40 ms | 1,760 · 0.05 = 88 ms | 0.13 s |

In the last row, only new tokens are read: 1,340 at first and then 60 in each of 7 turns, together 1,760. Writing the answers takes $8\cdot150\cdot12$ ms $=14.4$ s in every case. So caching hardly changes the total time. But it changes how long the user waits until the first word appears, and this is what feels slow.

If many users ask about the same picture, the encoder's output can be stored under a hash of the image. The key must also contain the preparation settings and the encoder version. For private images, the store must be separated by user, since even the speed of an answer can reveal that somebody else has sent the same picture.

**Three phases on separate machines.** Encoding and reading are heavy computations that come in bursts. Writing is steady and limited by memory speed. If all happens on one GPU, a user who sends 20 photos interrupts the answers of all others. In **encode–prefill–decode disaggregation**, each phase has its own group of GPUs, which can grow separately. The authors of one [study](https://arxiv.org/abs/2501.05460) report up to 71 percent less waiting before the first token. But vectors and caches must be sent between the machines. For small images or few users this may not pay, and [NVIDIA's own guide](https://developer.nvidia.com/blog/when-to-use-encode-prefill-decode-disaggregation-to-accelerate-multimodal-model-serving/) says that the gain depends on the traffic. Chapter 89 treats such platforms in detail.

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

### Benchmarks and what they measure

No single number describes such a model. Public tests cover different abilities: MMMU asks university questions with pictures from many subjects, DocVQA and OCRBench test reading, ChartQA tests charts, MathVista tests mathematics with figures, RefCOCO asks for the place of an object, and Video-MME uses videos. A team also needs its own test, made from the real tasks of its users. This one should decide.

**Does the model invent objects?** The test POPE asks yes-or-no questions such as “Is there a dog in the picture?”. Suppose there are 100 questions where the answer is yes and 100 where it is no. A model says yes to 85 of the first group. Of the second it also says yes to 40.

The accuracy is $(85+60)/200=72.5$ percent. This does not show *how* the model fails. **Precision** asks: when it says yes, how often is that true? Here $85/(85+40)=68$ percent. The **yes ratio** is the share of yes among all answers, $125/200=62.5$ percent, although only half should be yes. The model likes to say yes. The laboratory shows the same with random answers: with 10 percent false yes the accuracy is 0.885 and the yes ratio 0.47. With 40 percent they are 0.712 and 0.61, and the precision falls to 0.663.

For free descriptions, the measure CHAIR counts which share of the mentioned objects is not in the picture. With a long text one checks each statement separately. Always count too how many of the *present* objects were mentioned. A model that says nothing invents nothing.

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

### Did the model look at the picture?

A model can answer correctly without looking. “What colour is the banana?” needs no eyes. The following controls find this. Each keeps the question the same and changes only the picture.

| Control | What it shows |
|---|---|
| No image | How much can be answered from the text alone |
| Image of another question | Whether the model follows the picture or its expectation |
| Grey or blurred image | Whether details are needed |
| The important region covered | Whether the model used the right place |
| Another region of the same size covered | Whether covering as such disturbs the model |

Suppose a model reaches 70 percent with the image and 52 percent without it. Then only 18 points are gained by seeing. If a new model reaches 73 with and 57 without, its total is higher, but its gain from seeing is smaller, only 16.

Such numbers are not invented out of nowhere. One [study](https://arxiv.org/abs/2605.22903) removed 75 percent of the visual tokens, and the accuracy on POPE fell by only about 3 percent for two models. The authors also covered the object that was asked for. One large model still said yes in 90 percent of the cases, compared with 96 percent before. The test was thus partly measuring what is *likely* in such a scene. In another [test with scientific pictures](https://arxiv.org/abs/2608.06931), 28 models lost 14.5 points on average without the image. Only 9.2 percent of the answers mentioned that something was missing.

This gives another useful requirement. Without the picture a good model should say “I cannot see an image”. The covered picture is a separate case: here the right answer may be “this part is hidden”.

One caution belongs to all these controls. A blank or covered image is unusual, and the model never saw one in training. A drop may come from the strange input and not only from the missing information. This is the reason for the last row of the table, and for comparing several controls.

### Traps in benchmarks

**Shortcuts.** The authors of MMMU-Pro removed questions that text models could answer. They increased the choices from four to ten, so that pure guessing gives 10 percent and no longer 25. They also put the whole question into the picture, so that the model must read first. The scores of the tested models fell clearly.

**Judges.** Free answers are often graded by another model. Such a judge may prefer long answers, the first of two answers, or the style of its own family. So one compares it with people on a sample and swaps the order of the answers (Chapter 151).

**Chance.** With 2,000 questions and an accuracy of 70 percent, the standard error is $\sqrt{0.7\cdot0.3/2000}=0.010$, one percentage point. A difference of one point between two models can then easily be luck. If both answered the same questions, one should compare them question by question (Chapter 153).

**The test in the training data.** Pictures and questions of public tests are on the web. One searches the training data for them with hashes and embeddings, as in the data section. A fresh test with the same construction is a second check.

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

### Why models see things that are not there

A model describes a kitchen and mentions a refrigerator. There is none. Four causes are common, and each has its own remedy.

**Expectation.** In the training texts, kitchens usually have refrigerators. The language model completes the scene. **Wrong teachers.** The captions were written by a model that invented objects itself. Such captions must be checked statement by statement. **Too few pixels.** The object is so small that the model must guess, and only more resolution helps. **No reward for restraint.** The model never learned that “I cannot tell” is a good answer. Here one trains with pairs: the same answer once with and once without the invented object (Chapter 36). [RLHF-V](https://arxiv.org/abs/2312.00849) collected corrections of exactly the wrong parts from people. Training the model to point at each object that it names also ties the words to the picture.

**Subtracting the expectation.** **Visual contrastive decoding** (VCD) works without new training. We run the model twice: once with the picture, and once with a picture that is almost destroyed by noise. What the model says in the second case is mostly expectation.

Suppose the model gives these scores (logits) for the next word:

| | Refrigerator | Cat |
|---|---|---|
| Real picture | 3.0 | 2.5 |
| Destroyed picture | 2.9 | 1.0 |

With the real picture the refrigerator wins. But its score hardly depends on the picture, while the score of the cat rises by 1.5. We add this difference once more: refrigerator $3.0+(3.0-2.9)=3.1$ and cat $2.5+(2.5-1.0)=4.0$. Now the cat wins. With a strength $a$ the rule is

```math
\ell_{\text{new}}=\ell(v)+a\,[\ell(v)-\ell(v')]=(1+a)\,\ell(v)-a\,\ell(v'),
```

where $\ell(v)$ are the logits with the real picture $v$, and $\ell(v')$ those with the destroyed one.

There is a danger. A word that is very unlikely in both cases can have a large difference by accident. Therefore only words may be chosen that already have a reasonable probability with the real picture.

In the laboratory, expectation favours five typical objects. Ordinary decoding names the object that is really present in 31.3 percent of the cases and a typical absent one in 60.9 percent. With $a=1$ the shares are 72.7 and 23.8 percent. The laboratory was built so that the assumption of the method holds. Real gains are smaller and depend on the noise and on $a$. The method also needs two passes for every word. And if a refrigerator really *is* there, its score is lowered as well, since it was expected. So one must always check whether correct objects disappear too.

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

### Learning from rewards

If an answer can be checked by a program, the model can learn by trying (Chapter 36). For images there are many such tasks. A chart question has a number, and one accepts it within, for example, 5 percent. For counting, the reward can fall with the distance from the right number. For a box one uses the overlap: the common area divided by the total area of both boxes, called IoU. Two boxes of 10 by 10 that are shifted by 5 share 50 and cover 150 together, so the IoU is $1/3$. For reading one uses the edit distance, the number of letters to change, divided by the length. Kimi K2.5 uses rewards of these kinds for boxes, points, counting and text.

**Seeing or thinking?** A model reads 40 instead of 60 from a chart and then calculates perfectly. The answer is wrong, and the reward is zero. The reward does not say that the *reading* was the problem. The opposite also happens: a wrong reading and a wrong calculation can cancel, and the reward is one. To separate the two, let the model first write down the values it reads and check them. Or give it the correct values and see how much better it becomes. If accuracy rises from 55 to 85 percent with the correct values, most mistakes come from seeing.

[Perception-R1](https://arxiv.org/abs/2506.07218) turns this into a reward of its own. The important facts of a picture are written down once. During training, a judge model compares the description in the model's solution with them, and the agreement is added to the reward for the final answer.

**Can text teach seeing?** Kimi K2.5 gives a surprising report. Its supervised fine-tuning used text only, with image operations written as small programs. The visual abilities appeared nevertheless, and early experiments with visual examples in this stage were worse. The authors give no numbers for that comparison. They had also trained on images and text together before, so this does not show that images are unnecessary. They also name a weakness: sometimes the model ignores the image.

**Rewards invite tricks.** With four choices, guessing is right in a quarter of the cases, and the wrong reasoning before it is rewarded too. A model can also learn a format that confuses the checker. A fair test therefore compares with supervised training on the same data, includes the run without images, and repeats the general tests of seeing.

### Looking again

People do not read a street sign at a glance from far away. They go closer. In **thinking with images** the model can do something similar. While it reasons, it calls a tool that cuts out and enlarges a region. The new image is added to the context, and the reasoning continues.

This saves tokens. Suppose a photo has 16 megapixels. At one token per $28\times28$ pixels it would need about 20,400 tokens. An overview with one megapixel has about 1,275, and three cut-outs with $448\times448$ pixels have 256 each. Together this is about 2,040, ten times fewer. The cost is time, because each look needs another round. And a region that seems unimportant in the overview is never enlarged.

[DeepEyes](https://arxiv.org/abs/2505.14362) learned this behaviour with rewards. The authors saw that the model hardly used the tool at first. That is understandable: a beginner's cut-out misses the target, brings no advantage and costs effort. So the model learns to avoid the tool before it can use it well. [Pixel Reasoner](https://arxiv.org/abs/2505.15966) describes the same trap and gives a temporary bonus for looking. Such a bonus must end or stay small, or the model enlarges things without need.

When testing such a system, one compares it with the same model at high resolution and with random cut-outs. Only then do we know whether *choosing* the place helps, and not just the additional pixels.

## Worked design: training a 7-billion-parameter vision–language model

**The question.** You have 512 GPUs for six weeks and a finished language model with 7 billion weights. Build a model that is strong at documents and good at general questions about images, in English and five other languages. What do you do?

**First, ask.** Which languages and which kinds of documents? How long may an answer take? May the data leave the company? Which existing model must be beaten? We assume ordinary office documents and photos taken with a phone, and a first word within one second.

**The model.** A pretrained encoder that accepts images in their own shape, merging of $2\times2$ patches, and an MLP with two layers as connector. For photos up to one megapixel, and for documents up to four. The size calculation in the section on resolution supports this: at one megapixel, small print would be only about half a patch high.

**How much can we compute?** Six weeks are $42\cdot24=1{,}008$ hours, so we have about 516,000 GPU hours. Assume a peak speed of $10^{15}$ operations per second, of which 35 percent are really used. The whole cluster then does $512\cdot0.35\cdot10^{15}=1.8\cdot10^{17}$ operations per second.

**How much data?** The numbers in this table are a plan and not a law.

| Source | Examples | Tokens each | Tokens |
|---|---|---|---|
| Image–text pairs | 1.5 billion | 500 (400 visual) | 0.75 trillion |
| Alternating documents | 0.2 billion | 3,000 (1,500 visual) | 0.60 trillion |
| Pages, tables, charts | 0.3 billion | 2,000 (1,500 visual) | 0.60 trillion |
| Text only, 20 percent | | | 0.49 trillion |
| Together | | | 2.44 trillion |

The first three sum to 1.95 trillion. They should be 80 percent of all, so the total is $1.95/0.8=2.44$ trillion.

**Does it fit?** Training costs about 6 operations per weight and token: 2 forwards and 4 backwards. For the language model this is $6\cdot7\cdot10^9\cdot2.44\cdot10^{12}=1.0\cdot10^{23}$ operations. The encoder sees four patches for each of 1.35 trillion visual tokens, with 0.4 billion weights: $6\cdot0.4\cdot10^9\cdot5.4\cdot10^{12}=1.3\cdot10^{22}$, and somewhat more for its attention. We calculate with $1.2\cdot10^{23}$ in total. This takes $1.2\cdot10^{23}/1.8\cdot10^{17}\approx670{,}000$ seconds, or almost 8 days.

So the main run needs less than a fifth of the time. This is good and not a waste. The rest is needed for small experiments, a repeated run after a mistake, fine-tuning and tests. If the plan had needed 40 of 42 days, we would have to make it smaller.

**Can the data arrive fast enough?** The sources have about 2.2 billion images, if an alternating document has two. In 670,000 seconds this is about 3,300 images per second, or 6 to 7 for each GPU. At 150 kilobytes each, we read 0.5 gigabytes per second and store 330 terabytes. This is possible, but it must be tested before the first day.

**The order of the work.** In week one, build the tests and the runs without images, clean a sample of the data, and find mistakes on 8 GPUs. In week two, train small models to compare two or three mixtures and filter strengths. In weeks three and four, run the main training: first the connector for some hours, then everything, with images that become larger over time. In week five, supervised fine-tuning, pairs against invented objects, and rewards for charts. Week six is a reserve and the time for the final tests.

**Keeping it running.** Packing with separated examples, balancing by estimated cost, and a checkpoint every 30 minutes. With 7.4 billion weights and 12 bytes each (the weight and two numbers of the Adam optimizer, 4 bytes each), a checkpoint has 89 gigabytes. One keeps the newest few and one per day.

**When do we release?** The conditions are written down *before* the run. For example: better than the present model on our own documents in each of the six languages, at most one point worse on text tests, a clear gain compared with the run without images, and fewer invented objects without fewer correct ones. A gain on average must not hide a loss in one language.

**What can go wrong?** The text ability falls: raise the share of text or lower the learning rate. Small print fails: check the pixels first and then the data. The loss of one source jumps: look for a broken shard. The GPUs wait: measure loading, balance and padding separately. In an interview, naming the measurement that would tell these cases apart is worth more than a long list of methods.

## Interview questions with model answers

These are short answers of the length that fits a first question in an interview. The longer questions follow below.

**"Tiling or native resolution?"** Tiling cuts a large image into squares, so that an encoder with a fixed input size can be reused. It costs many tokens, and objects can be cut at a border. A model with native resolution accepts the image in its own shape and usually merges neighbouring patches. This saves tokens and keeps the geometry, but the encoder must be trained for it. In both cases I would first calculate how many pixels a small letter receives.

**"Does the connector matter?"** Usually less than the encoder, the number of visual tokens and the data. An MLP with two layers is a good beginning. A resampler reduces the number of tokens but can lose small details. Cross-attention keeps images out of the token sequence, at the price of additional layers.

**"How do you remove duplicates from a billion captions?"** I cut each text into short pieces and compute a MinHash fingerprint, so that the share of equal entries estimates the Jaccard similarity. Locality-sensitive hashing puts similar fingerprints into common groups, and only pairs inside a group are compared. From each cluster I keep the best example. Images get a perceptual hash or an embedding. Very short captions need separate treatment.

**"How do you choose a data mixture?"** I begin with the abilities that we need and check how often each source would be repeated. Then I train small models with a few mixtures and compare them on separate groups of tests. I test the best two at a larger size, since the order can change. During the main run I watch the loss of each source.

**"Why pack sequences, and what can go wrong?"** Packing fills places that would otherwise be padding. Without a mask between the examples, tokens see foreign text. The positions should also start again in each example. I would test that an example has the same loss alone and in a packed row.

**"The text ability of your multimodal model has fallen. Why, and what do you do?"** Probably the mixture had too little text, or the learning rate for the language model was too high. Poor synthetic captions can also change its style. I would compare the checkpoints to find when the fall began, add good text, lower the learning rate and test text after every stage.

**"What is the difference between a contrastive model and a multimodal language model?"** A contrastive model such as CLIP gives an image and a text one vector each, and the vectors can be compared. It is fast for search and classification, but it cannot write an answer. A multimodal language model reads many vectors per image and produces text. It often uses the image part of a contrastive model as its encoder.

**"How do you know that the model uses the image?"** I ask the same questions without the image, with a wrong image and with the important region covered. The gain from the correct image counts, and not the total accuracy alone.

## Hard interview questions with worked answers

The following answers are longer. They name what to measure first, then a cause, and then a remedy.

**Q1 (hallucination). "Your model invents objects in long descriptions. Where would you look?"** I would first look at when it happens. If the invented objects come mostly near the end of long answers, the model continues from its own text and less from the picture. If they are typical for the scene, expectation is the likely cause. If they are small or blurred, the model may not have enough pixels.

Then I would check the training captions. I take a few hundred, split them into statements and compare each with the image. If 8 percent of the statements are wrong, the model has learned exactly what we taught it.

The remedy follows the cause: better captions, more pixels, pairs with and without the invented object, or training to point at the objects. I would measure the share of wrong statements *and* the share of present objects that are mentioned. Otherwise shorter answers would look like progress.

**Q2 (contamination). "The model is 15 points above all others on a public test. What do you check?"** Such a large distance is possible, but a mistake is more likely. I would first look for the test in our training data: equal and similar images by hash and embedding, and equal or rewritten questions. I would then divide the test into items with and without a match and compare the accuracy.

Second, I would run the test without images. If the model still reaches almost the same result, it knows the answers or uses the wording. Third, I would check the evaluation itself: the same prompt, the same rule for reading the answer, the same number of attempts for all models. Finally I would build a small new test with the same rules. If the lead disappears there, I would not report the first number as an ability.

**Q3 (efficiency). "Only 25 percent of the computing power is used. Find the reason."** I would separate one step into its parts. How long does the GPU wait for data? How long do the fast GPUs wait for the slowest? How much of the time is communication? Which share of the tokens is padding?

One experiment is quick: train on random data that already lies in memory. If this is much faster, reading and decoding are the problem. If not, I give all GPUs identical examples. If this helps, the balance was bad. What remains lies in the program itself: small operations in the encoder, repeated computation because of checkpointing, or communication that does not overlap with computing.

The factors multiply. With 60 percent balance, 70 percent real tokens and 60 percent speed of the kernels we have $0.6\cdot0.7\cdot0.6=25$ percent. So three moderate problems are enough, and each repair helps only by its own factor.

**Q4 (data quality). "Annotators disagree on 30 percent of the answers about charts. What now?"** I would read 50 of the disagreements before computing anything. Often the task is unclear: is 41.8 the same as 42? Then the guide needs a rule about rounding. Some questions have two correct answers and should be removed or rewritten.

If the task is clear, I look at the people. Questions with known answers show who makes many mistakes. Kappa between pairs shows whether one person differs from all others. For the open cases an experienced person decides. Then I measure again with a new sample. For training I could keep uncertain examples with a lower weight. For a test set I would remove them.

**Q5 (several languages). "The model reads Thai and Arabic badly. Make a plan."** First I would find where the information is lost. I ask the model to answer the same questions with the correct text given as text. If it is good then, the language model knows the language, and the seeing is the problem. If it is bad, more scanned pages will not solve it.

For the seeing part I check the number of pixels. Thai has small signs above and below the letters, and Arabic dots distinguish letters. Then I look for errors in the data program. Arabic is written from right to left, and its letters change their form when they are connected. A drawing program without support for this produces training images that no reader would ever see.

Then I would create pages with many fonts and layouts, add real scans with checked text, and test each language separately, with printed and photographed pages. The number of tokens per word should be checked too. If a word needs ten tokens, answers are slow and can be cut off.

**Q6 (contrastive loss). "You can afford only a batch of 2,048 for a new image–text encoder. Softmax or sigmoid?"** With softmax, each image must find its text among 2,048. The measurable mutual information is limited to $\ln2{,}048=7.6$ nats, and all vectors must be collected from all GPUs for the normalization. The sigmoid loss makes one yes-or-no decision for each pair. It can be computed block by block, and its authors report better results for small batches.

I would choose the sigmoid loss. The start value of the bias is important, because only one of 2,048 pairs in each row is right. A value near $-\ln2{,}048$ prevents a huge loss at the beginning (Chapter 26). But the limit of 7.6 nats is not a direct statement about the quality of the encoder. So I would compare both losses on our own tasks with equal cost.

**Q7 (resolution). "The accuracy on documents stays at 70 percent. The mistakes are in small print. The pages are reduced to one megapixel. What do you change, and what does it cost?"** I would calculate first. Small 8-point text has letters with a height of about 5.7 pixels at this size, less than half a patch of 14 pixels. The information is almost gone before the encoder begins.

With four megapixels each length doubles, and the letters have about 11.3 pixels. The price is four times as many visual tokens, about 5,100 instead of 1,275 per page. The attention in the encoder even costs 16 times as much, if it is global.

A cheaper way is an overview with selected cut-outs. This works if the model finds the right region. I would train with the new size, because a model does not automatically use pixels that it never had in training. As a check I would plot the accuracy against the font size. If my explanation is right, the curve should move to smaller letters. If mistakes with large print stay, there is another cause.

**Q8 (mixture of experts). "Since you changed to a mixture of experts, training with many images is unstable and slow. Why?"** Image tokens are numerous and similar. The router sends them to a few experts. When these are full, tokens are dropped. In our laboratory 29 percent are lost if 80 percent of the tokens come from images. It is slow for the same reason: the GPUs with the popular experts work while the others wait.

I would record load and dropped tokens separately for text and images. Then I could raise the capacity or remove the limit, balance each modality separately, or give the model some experts for images only. I would also keep the share of image tokens similar in all batches, because sudden changes disturb the router.

**Q9 (annotation). "Five people label charts. The kappa of the pairs lies between 0.1 and 0.7. How do you get training labels, and how good are they?"** Low values with *one* person in all pairs point to this person. Low values everywhere point to an unclear task. In the second case I repair the guide first.

Then I would use the method of Dawid and Skene. It estimates for each person how often they confuse which classes, and weights the votes accordingly. In our simulation the share of correct labels rises from 89.9 to 94.7 percent compared with the majority vote.

The method does not see mistakes that all people share. So I need a random sample checked by experts, and only this gives an honest estimate of the quality. If 190 of 200 checked labels are right, this is 95 percent with a standard error of about 1.5 points. Labels with an uncertain result go to an expert.

**Q10 (decoding). "Contrastive decoding improved POPE, but users say that descriptions are shorter and objects are missing. Explain."** The method lowers words that are likely without the picture. But expected things are often really there. A kitchen usually *does* have a refrigerator. The method cannot distinguish a wrong expectation from a correct one.

Suppose the refrigerator has 3.0 with the picture and 2.9 without, although it is clearly visible. After the correction it has 3.1, while a rare object rises from 2.5 to 4.0. POPE asks for one object at a time and does not see this loss. I would measure how many present objects are mentioned, lower the strength $a$, and choose the value where both measures are acceptable. In the long run, better training data is preferable, because it costs nothing at use.

**Q11 (pipeline). "In your pipeline training the GPUs are idle 40 percent of the time, much more than with text alone. Why?"** The encoder probably sits in the first station. Its time depends on the images in the batch. If one batch needs 100 ms and the next 300 ms, the later stations wait.

I would plot the time of each station against the number of patches. If the first one follows the images, I have the reason. A simple repair balances the batches by estimated cost. The better one takes the encoder out of the line: compute it on all GPUs with a balanced division, send the results into the line, collect the gradient at the border and compute the encoder's backward pass separately. This needs a second forward pass, but no station waits for images any more.

**Q12 (benchmarks). "A new model gains 5 points on MMMU and nothing on MMMU-Pro. What does this mean?"** MMMU-Pro removed questions that can be solved from text and offers more choices. So the gain may come from better guessing, more knowledge in the language model, or known questions. It may also be chance. With 900 questions the standard error at 60 percent is about 1.6 points.

I would run MMMU without images for both models. If the gain appears there as well, it did not come from seeing. Then I would check the training data for the questions and compare question by question. Before that I would only say: the improvement did not appear on the stricter test.

**Q13 (frozen encoder). "Should we compute the image features in advance?"** This is attractive if the encoder stays frozen, the same images are used many times, and the encoder is a large part of the cost. The price is storage. With 1,000 vectors of 1,152 numbers in 2 bytes, one image needs 2.3 megabytes. For 100 million images this is 230 terabytes.

It also fixes many decisions: the size of the image, the cut-out and the encoder. I would use it for quick experiments with the connector. For the main training I would compute the features fresh, because I want to vary the images and perhaps train the encoder. If features are stored, their versions must be checked at each start.

**Q14 (missing input). "In our product 10 percent of the requests have no image, although the question needs one. How should the model behave?"** It should say that the image is missing and ask for it. Models often answer anyway, because every question in training had an answer.

I would add examples without an image where the right answer is such a request. I would also add text questions that can be answered without an image. Otherwise the model learns to refuse whenever no image is there. The test then has two numbers: how often it correctly notices the missing image, and how often it wrongly refuses. Before the model, the program should report a failed upload as such. A missing file must not silently become a black picture.

**Q15 (two losses). "Your model trains on image captions and text. Captioning improves and text becomes worse. How do you investigate?"** I would first compare shares by loss tokens and not by examples. Perhaps only 3 percent of the loss comes from text. Then the explanation is simple.

If the shares are reasonable, I measure the gradients of both tasks on the same weights, averaged over many batches. A strongly negative cosine in some layers shows a conflict. A much larger gradient norm of one task shows that it dominates. Then I try one change at a time: more text, a smaller learning rate for the language model, separate layers. As a control I train the same number of steps with text alone. If the text ability falls there too, the images are not the cause.

**Q16 (search with images). "The accuracy with a zoom tool is higher than without. Is the model now better at seeing?"** Not necessarily. With the tool it receives more pixels, more tokens and more time. I would compare four versions: without the tool, with the same number of additional tokens in one high-resolution image, with random cut-outs, and with the chosen ones.

If random cut-outs help as much, choosing is not the reason. I would also look at how often the tool is used, whether the cut-out contains the answer, and how long an answer takes. The result should be shown as accuracy at equal cost.

**Q17 (research). "How would you show that more synthetic charts help?"** I would write down the claim precisely: at equal training cost, replacing 5 percent of the mixture by synthetic charts raises the accuracy on *real* charts. The replaced part matters, since adding data without removing something changes the cost.

I train three small models with different seeds for each version, or more if the differences between seeds are large. The test charts come from other programs and from photos, and not from my generator. I also test questions without images, because my generator could teach patterns. Finally I repeat the comparison at a second model size. If the gain appears only on charts from my own generator, the claim has failed, and I would report this.

**Q18 (system design). "One user sends 30 photos, and the answers of all other users stop for a second. What do you change?"** The encoding and reading of the 30 photos occupy the GPU that also writes the answers of others. The quickest repair is a limit on how much encoding is done between two writing steps. The photos are then processed in small portions.

Next, the encoder can move to its own GPUs, so that writing is not disturbed. Reading can also be separated. I would count the cost of a request in tokens and patches and not as “one request”, and limit each user accordingly. I would compare the time to the first word and the longest pause between words, for small and large requests separately. An average would hide the problem.

## Exercises

**Exercise 158.1.** Prove that for a random hash function, the probability that two sets have the same minimum hash equals their Jaccard similarity.

*Solution.* *The setting.* A random hash function gives every element of $A\cup B$ a random number, and no two are equal. So every element has the same chance to receive the smallest one.

*When are the two minima equal?* Let $m$ be the element with the smallest number in the whole union. If $m$ lies in both sets, it is the minimum of $A$ and also of $B$. The minima agree. If $m$ lies only in $A$, it is the minimum of $A$. The minimum of $B$ is another element with a larger number. They do not agree. The same holds if $m$ lies only in $B$.

*The probability.* The minima agree exactly if $m$ is one of the $|A\cap B|$ shared elements. There are $|A\cup B|$ equally likely candidates. So the probability is $|A\cap B|/|A\cup B|$, the Jaccard similarity.

**Exercise 158.2.** For LSH with $b$ bands of $r$ rows, find the similarity at which the candidate probability is 0.5 for $b=32$, $r=8$.

*Solution.* We solve step by step. From $1-(1-s^8)^{32}=0.5$ follows $(1-s^8)^{32}=0.5$. The 32nd root gives $1-s^8=0.5^{1/32}=0.9786$. So $s^8=0.0214$, and the eighth root is $s\approx0.62$.

There is a quick estimate, $(1/b)^{1/r}=(1/32)^{1/8}=0.65$. At this point $s^8=1/32$, so on average one band agrees. The probability of at least one is then already about 64 percent, and so the point for 50 percent lies a little lower.

**Exercise 158.3.** A source has $10^7$ examples and receives 5 percent of a $2\times10^9$-sample budget. How many epochs is that, and what would you do if evaluations showed overfitting to it?

*Solution.* Five percent of $2\cdot10^9$ are $10^8$ samples. Divided by $10^7$ examples these are 10 passes.

First I check that it is really overfitting: the loss on training examples of this source falls, while the loss on held-out ones rises. Then I would reduce the weight, or create new variants. For drawn charts, new examples with other numbers are better than repetition. For photos, changed crops help a little. I would also look for related data. The general tests must be repeated, because the free share now goes to other sources.

**Exercise 158.4.** Why should position indices restart at each document in a packed sequence?

*Solution.* Suppose the first example has 300 tokens. Without a restart, the first token of the second example has the position 300. But when the model is used, each text begins at position 0.

With learned absolute positions, the model would connect the beginning of a text with many random positions. With relative positions such as RoPE only distances matter. Inside one example they do not change if all numbers are shifted, and foreign examples are hidden by the mask. So the result is the same up to rounding. A restart is still useful. It avoids very large position numbers, which the model may not have seen, and it makes the packed example equal to the single one.

**Exercise 158.5.** Design a decontamination procedure for an image benchmark.

*Solution.* *Images.* Compute a perceptual hash and an embedding for each test image and each training image. A small number of different bits finds resized copies. A high similarity of the embeddings finds cut or changed ones. The limits are set with examples that people have checked.

*Texts.* Compare questions and answers with the training texts by shared word sequences. A new caption can also contain a test answer although the image is different.

*Decision.* Pairs near the limit are looked at. Matches are removed from the training data, and not from the test, since otherwise the test would change for everybody.

*Report.* Write down the methods, the limits and the number of matches. Some copies will be missed, for example translated questions. So we also keep a private test that never appeared on the web.

**Exercise 158.6.** Show that the InfoNCE estimate of mutual information can never exceed $\log B$, and explain what this implies for small batches.

*Solution.* *The bound.* The estimate is $\log B-\mathcal L_B$. The loss is the average of $-\log p$ for a probability $p\le1$. So each term is at least zero, and $\mathcal L_B\ge0$. The estimate is therefore at most $\log B$.

*An example.* With $B=16$ the limit is $\ln16=2.8$ nats. Assume that the true value is 10 nats. The best possible estimate is still 2.8.

*What it means.* When the model finds the right text among 16 almost surely, the loss is near zero and the gradients are small. The task has become too easy. With a larger batch, more similar wrong texts appear and there is again something to learn. But the bound speaks about the *measurement* of mutual information. A small batch can still give good encoders, so it does not prove that large batches are always needed.

**Exercise 158.7.** Compute Cohen's kappa for two annotators who agree on 80 percent of binary items when each says "yes" 90 percent of the time, and interpret it.

*Solution.* *Agreement by luck.* Both say yes with probability $0.9\cdot0.9=0.81$, and both say no with $0.1\cdot0.1=0.01$. Together $p_e=0.82$.

*Kappa.* $\kappa=(0.80-0.82)/(1-0.82)=-0.02/0.18=-0.11$.

*Meaning.* 80 percent agreement sounds good. But two people who say yes in 90 percent of the cases without looking would agree even slightly more often. These labels show no common judgement. One should look at the rare class: how often does the second person say no when the first says no?

**Exercise 158.8.** Write the E-step and M-step of Dawid–Skene for $K$ classes and $J$ annotators.

*Solution.* Let $p_k$ be the share of class $k$, $l_{ij}$ the label of annotator $j$ for item $i$, and $`\pi^{(j)}_{kl}`$ the probability that $j$ says $l$ when $k$ is true.

*E-step: how likely is each class?* For item $i$ and class $k$, multiply the share of the class by the probability of each label that was given:

```math
T_{ik}=\frac{p_k\prod_j\pi^{(j)}_{k,l_{ij}}}{\sum_{m}p_m\prod_j\pi^{(j)}_{m,l_{ij}}}.
```

The denominator makes the values of one item add up to 1. This is Bayes' rule, and it uses the assumption that the annotators make their errors independently.

*M-step: how good is each annotator?* Now treat $T_{ik}$ as a fractional count. The share of class $k$ is the mean of $T_{ik}$ over all $n$ items. The table of annotator $j$ is

```math
p_k=\frac1n\sum_iT_{ik},\qquad \pi^{(j)}_{kl}=\frac{\sum_iT_{ik}\,\mathbf 1[l_{ij}=l]}{\sum_iT_{ik}} .
```

The symbol $\mathbf 1[\cdot]$ is 1 if the condition holds and 0 otherwise. So the fraction says: among all items that probably belong to $k$, how often did $j$ say $l$?

*Repeat.* Begin with the majority vote as $T$ and alternate until the likelihood hardly increases. A small number is added to each count, so that no probability becomes exactly zero.

**Exercise 158.9.** In DoReMi, why is the excess loss over a reference model used instead of the proxy model's raw loss?

*Solution.* A high loss can have two reasons. Either the model has not learned the source yet, or the source cannot be learned, like random strings. The raw loss does not distinguish them.

*Example.* Documents have loss 1.2 and random strings 3.0. By raw loss, the strings would get more weight. A reference model reaches 1.0 and 3.0. The differences are 0.2 and 0. Now only the documents get more weight, and there the model can still improve.

*Limit.* The reference shows what *it* could reach. If it is too small to learn mathematics, for example, mathematics looks like noise.

**Exercise 158.10.** A router sends 50 percent of tokens to one of 8 experts in an MoE layer with capacity factor 1.25. What fraction of all tokens is dropped?

*Solution.* Each expert may take $1.25/8=0.156$ of all tokens. The busy one receives 0.5. So $0.5-0.156=0.344$ of all tokens are dropped, more than a third.

The other half is divided among seven experts. If it is divided equally, each gets $0.5/7=0.071$ and stays below the limit. If one of them is also too full, even more is lost.

**Exercise 158.11.** For a 1,280-token image, 60-token turns and 150-token answers, how many tokens are prefilled over 8 turns with and without prefix caching?

*Solution.* *With the cache.* The first turn reads the image and the question, $1{,}280+60=1{,}340$ tokens. Each of the 7 later turns reads only the new question. Together $1{,}340+7\cdot60=1{,}760$.

*Without.* Each turn reads everything again. After each turn the conversation is longer by the answer and the next question, $150+60=210$ tokens. Turn $k$ reads $1{,}340+210(k-1)$. The sum over 8 turns is $8\cdot1{,}340+210\cdot(0+1+\cdots+7)=10{,}720+210\cdot28=16{,}600$.

This is $16{,}600/1{,}760\approx9.4$ times as much.

### More practice, from easy to hard

All questions, numbers and solutions below are ours. Tables of measurements inside an exercise are invented for the exercise. The label "interview topic" marks subjects that public interview guides name, not questions reported from a particular company.

**Exercise 158.12 (easy).** An encoder uses patches of 14 by 14 pixels. An image has 896 by 448 pixels. How many patches are there, and how many tokens remain after merging $2\times2$ patches?

*Solution.* Along the width there are $896/14=64$ patches and along the height $448/14=32$. Together $64\cdot32=2{,}048$. Four patches become one token, so $512$ tokens remain.

**Exercise 158.13 (easy).** A training row has 512 visual tokens, 40 tokens of a question and 25 tokens of the answer. Only the answer is learned. Which share of the positions contributes to the loss? May the other positions be removed to save time?

*Solution.* The row has $512+40+25=577$ positions. $25/577=4.3$ percent contribute. The others must stay. The answer tokens look at the image and the question, and the gradient flows back through them to the connector.

**Exercise 158.14 (easy).** The shingles of two texts are {ab, bc, cd, de} and {ab, bc, cx}. Compute the Jaccard similarity.

*Solution.* Shared are ab and bc, so 2. Together there are ab, bc, cd, de and cx, so 5. The similarity is $2/5=0.4$.

**Exercise 158.15 (easy, interview topic).** A probe has 50 objects that are present and 50 that are absent. The model says yes 45 times in the first group and 15 times in the second. Compute accuracy, precision, recall and yes ratio.

*Solution.* Correct are 45 yes and $50-15=35$ no. The accuracy is $80/100=0.80$. Of 60 yes answers 45 are right, so the precision is $0.75$. Of 50 present objects 45 were found, so the recall is $0.90$. The yes ratio is $60/100=0.60$. Half would be right, so the model says yes too often.

**Exercise 158.16 (easy).** Two sources have 1,000,000 and 10,000 examples. What share does the small one get with temperature $T=1$ and with $T=2$? How often is it repeated if 2,020,000 samples are drawn?

*Solution.* With $T=1$: $10{,}000/1{,}010{,}000=1/101$, or 0.99 percent. This is 20,000 samples and 2 passes. With $T=2$ the weights are the roots 1,000 and 100. The share is $100/1{,}100=1/11$, or 9.1 percent. This is about 183,600 samples and more than 18 passes. Going from $T=1$ to $T=2$ therefore needs a check of the repetition.

**Exercise 158.17 (medium, interview topic).** Three image–text pairs have the similarities below. The rows are images, the columns texts, and the correct pairs are on the diagonal. The scale is already included. Compute the softmax loss for the first image.

| | Text 1 | Text 2 | Text 3 |
|---|---|---|---|
| Image 1 | 3 | 1 | 1 |
| Image 2 | 0 | 2 | 1 |
| Image 3 | 1 | 0 | 3 |

*Solution.* We need the probability of text 1 in the first row: $e^3/(e^3+e^1+e^1)=20.09/(20.09+2.72+2.72)=20.09/25.52=0.787$. The loss is $-\ln0.787=0.240$.

For the complete loss one does the same with the other rows, and also with the columns, since each text must find its image. Then one takes the mean of all six values.

**Exercise 158.18 (medium).** Rows have 10 positions. Pack examples of length 6, 6, 4, 3 and 1 with first-fit decreasing. Which share of the positions is used, and which without packing?

*Solution.* The first 6 opens row one, and the second 6 row two. The 4 fits into row one, which is then full. The 3 fits into row two, which now has 9. The 1 fills row two. Two rows with 20 positions contain 20 tokens, so 100 percent. Without packing five rows have 50 positions, so 40 percent.

**Exercise 158.19 (medium, interview topic).** An A4 page has $2{,}480\cdot3{,}508$ pixels at 300 dpi. How many pixels must the reduced page have, so that 8-point text keeps an x-height of 10 pixels? Assume that the x-height is half of the font size.

*Solution.* 8 points are $8\cdot0.3528=2.82$ mm, and half of this is 1.41 mm. At 300 dpi this is $1.41/25.4\cdot300=16.7$ pixels. (Shorter: one point is $1/72$ inch, so $4/72\cdot300=16.7$.) To reach 10 pixels, we may shrink all lengths by the factor $0.6$. The area shrinks by $0.6^2=0.36$. The page has 8.7 million pixels, and $0.36\cdot8.7=3.1$ million remain. With one token per $28\times28$ pixels these are about 4,000 tokens.

**Exercise 158.20 (medium).** A fingerprint has 128 hash values. Compare 16 bands of 8 with 32 bands of 4. What is the probability that a pair with similarity 0.8, and one with 0.4, becomes a candidate? Which choice do you prefer?

*Solution.* For 16 bands of 8: $0.8^8=0.168$ and $1-0.832^{16}=0.947$. For the other pair $0.4^8=0.00066$, which gives $0.010$.

For 32 bands of 4: $0.8^4=0.410$, and $1-0.590^{32}$ is practically 1. For the other pair $0.4^4=0.0256$ and $1-0.9744^{32}=0.564$.

The second choice misses almost nothing but compares more than half of the pairs with similarity 0.4. The first misses 5 percent of the similar pairs and has far less work. With billions of texts, the first is usually better. If each missed copy is serious, as with test questions in the training data, one accepts the additional work.

**Exercise 158.21 (medium).** Two annotators label 200 images as good or bad. Both say good 90 times, both say bad 70 times. The first says good and the second bad 30 times, and the reverse happens 10 times. Compute kappa.

*Solution.* The observed agreement is $160/200=0.8$. The first says good $120/200=0.6$, the second $100/200=0.5$. The agreement by luck is $0.6\cdot0.5+0.4\cdot0.5=0.5$. So $\kappa=(0.8-0.5)/(1-0.5)=0.6$.

**Exercise 158.22 (medium).** Three annotators with accuracies 0.8, 0.7 and 0.6 decide between two equally common classes. They vote A, B and B. Which class is more likely?

*Solution.* If A is true: $0.8\cdot0.3\cdot0.4=0.096$. If B is true: $0.2\cdot0.7\cdot0.6=0.084$. The probability of A is $0.096/0.180=0.53$. So A is slightly more likely, against the majority. But 0.53 is almost a coin toss, and this item should go to another person.

**Exercise 158.23 (medium).** Two sources have weights 0.5 and 0.5 and the excess losses 0.3 and 0.1. Do one DoReMi step with $\eta=1$ without the equal part. What happens if we add 0.05 to both excess losses?

*Solution.* The factors are $e^{0.3}=1.350$ and $e^{0.1}=1.105$. The new weights are $1.350/2.455=0.550$ and $0.450$. If we add 0.05 to both, each factor is multiplied by $e^{0.05}$. This cancels in the division, and nothing changes. Only differences between the sources matter.

**Exercise 158.24 (medium, interview topic).** Three GPUs get six examples with costs 9, 7, 6, 3, 3 and 2. Compare assignment in the given order, two per GPU, with the snake. What is the smallest possible step time?

*Solution.* In the given order the loads are 16, 9 and 5. The mean is 10, so the efficiency is $10/16=0.63$. The snake gives first 9, 7, 6 and then, backwards, 3 to the third, 3 to the second and 2 to the first. The loads are 11, 10 and 9, and the efficiency is $10/11=0.91$.

Can the maximum be 10? The GPU with the 9 would need an example of cost 1, which does not exist. If it stays alone, it has 9, and the two others would have to share 21, so one of them has at least 11. So 11 is the best possible.

**Exercise 158.25 (medium).** Real picture: “dog” has the logit 2.0, “cat” 2.4 and “lamp” 0.5. Destroyed picture: “dog” 1.0, “cat” 2.3 and “lamp” −2.0. Apply contrastive decoding with $a=1$, first without and then with the rule that only words with at least half of the largest original probability are allowed.

*Solution.* The new values are $2\cdot2.0-1.0=3.0$ for dog, $2\cdot2.4-2.3=2.5$ for cat and $2\cdot0.5+2.0=3.0$ for lamp. Dog and lamp are equal, although the lamp was unlikely with the real picture.

Now the rule. Compared with the best word, cat, the probability of dog is $e^{2.0-2.4}=0.67$ and that of lamp is $e^{0.5-2.4}=0.15$ times as large. Only dog and cat are allowed, and dog wins. The rule protects against words whose difference is large only by accident.

**Exercise 158.26 (medium).** With images a model has 72 percent, without images 50 percent. A second model has 74 and 58 percent. All tests use the same 1,000 questions. Which model is better?

*Solution.* The second has the higher total, but it gains only 16 points from the image and the first gains 22. For a user who only wants right answers on such questions, the second may be better. As a measurement of seeing, the first is stronger. The standard error of one accuracy is about $\sqrt{0.72\cdot0.28/1000}=1.4$ points. So the difference of 2 points in the total should be checked question by question.

**Exercise 158.27 (medium, interview topic).** The GPUs need 3,000 images per second, and one processor core prepares 80. How many cores are needed? What share of the time do the GPUs work if 24 cores are available and all else is perfect?

*Solution.* $3{,}000/80=37.5$, so 38 cores and some reserve. With 24 cores, $1{,}920$ images per second arrive. The GPUs work $1{,}920/3{,}000=64$ percent of the time. A faster GPU would change nothing.

**Exercise 158.28 (hard, coding, interview topic).** Write a function that applies attention to a packed row, and a test that shows that the examples do not influence each other.

*Solution.* A pair is allowed if the second token is not later than the first *and* both have the same example number. The test compares the packed result with the separate ones. It is important that the test also fails when the borders are missing.

```python
# Packed attention with borders must give the same result as separate examples.
import numpy as np
def attend(x, seg):
    n, d = x.shape
    allowed = np.tril(np.ones((n, n), bool)) & (seg[:, None] == seg[None, :])
    s = np.where(allowed, x @ x.T / np.sqrt(d), -np.inf)
    w = np.exp(s - s.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    return w @ x
gen = np.random.default_rng(1); parts = [gen.normal(size=(m, 8)) for m in (3, 9, 5)]
row = np.concatenate(parts); seg = np.repeat([0, 1, 2], [3, 9, 5])
alone = np.concatenate([attend(p, np.zeros(len(p))) for p in parts])
assert np.allclose(attend(row, seg), alone)
assert not np.allclose(attend(row, np.zeros(17)), alone)       # without borders the result is wrong
print("packed row equals separate examples: passed")
```

**Exercise 158.29 (hard, coding, interview topic).** A text contains a placeholder where the image belongs. Write a function that replaces it by the visual vectors and builds the targets for the loss. Which mistakes should it detect?

*Solution.* The placeholder becomes as many rows as the image has vectors. All of them get a special target that the loss ignores. The question is ignored too. The targets are then moved by one place, since each position predicts the *next* token.

The number of placeholders must equal the number of images. Without this check, an image can silently disappear, for example when a long text is cut off.

```python
# Put visual vectors into the text and build the targets.
import numpy as np
IMAGE, IGNORE = -200, -100
def merge(ids, train, table, images):
    vec, lab, used = [], [], 0
    for tok, use in zip(ids, train):
        if tok == IMAGE:
            if used == len(images): raise ValueError("more image places than images")
            v = images[used]; used += 1
            vec.append(v); lab += [IGNORE] * len(v)
        else:
            vec.append(table[tok][None]); lab.append(tok if use else IGNORE)
    if used != len(images): raise ValueError("an image has no place in the text")
    lab = lab[1:] + [IGNORE]                                  # position t predicts the next token
    return np.concatenate(vec), np.array(lab)
table = np.arange(40.).reshape(10, 4); picture = np.ones((3, 4))
x, y = merge([1, IMAGE, 5, 7, 2], [0, 0, 0, 1, 1], table, [picture])
assert x.shape == (7, 4) and y.tolist() == [-100, -100, -100, -100, 7, 2, -100]
try: merge([1, 5], [0, 1], table, [picture]); raise SystemExit("error not found")
except ValueError as err: print("detected:", err)
```

In the example the picture has three vectors. The last input before the answer is token 5, and its target is 7, the first token of the answer.

**Exercise 158.30 (hard, coding).** Show with a small network that the gradients are correct if the encoder runs outside the pipeline. What must not change between the first and the second forward pass?

*Solution.* Let $v=f(w)$ be the output of the encoder with weights $w$, and $L(v)$ the loss. The chain rule gives $`\partial L/\partial w=(\partial v/\partial w)^\top\,\partial L/\partial v`$. The language model provides the last factor. The encoder needs only this vector for its backward pass.

```python
# Encoder outside the pipeline: forward, stop, collect the gradient, forward again, backward.
import torch
torch.manual_seed(0)
enc, lm = torch.nn.Linear(6, 4).double(), torch.nn.Linear(4, 1).double()
img = torch.randn(5, 6, dtype=torch.double)
loss = lambda v: (lm(torch.tanh(v)) ** 2).mean()
loss(enc(img)).backward()
want = [p.grad.clone() for p in (*enc.parameters(), *lm.parameters())]
enc.zero_grad(); lm.zero_grad()
with torch.no_grad(): v = enc(img)                            # 1. forward, nothing stored
v.requires_grad_(True); loss(v).backward()                    # 2. language model alone
enc(img).backward(v.grad)                                     # 3. forward again, then backward from the collected gradient
got = [p.grad for p in (*enc.parameters(), *lm.parameters())]
assert all(torch.allclose(a, b) for a, b in zip(want, got))
print("gradients of the split computation agree: passed")
```

The weights, the images and all random decisions must be the same in both passes. If the encoder uses dropout, the state of the random numbers must be restored. Otherwise the gradient belongs to another $v$.

**Exercise 158.31 (hard).** Model A was trained with 100 million excellent pairs and model B with 400 million mixed ones. Assume that the quality after $N$ samples is $q\cdot\min(N,3n)$, where $n$ is the number of different pairs and a pair seen more than three times teaches nothing. Let $q=1$ for A and $q=0.6$ for B. For which $N$ is B better?

*Solution.* In millions, A grows like $N$ up to $3\cdot100=300$ and then stays at 300. B grows like $0.6N$ up to $N=1{,}200$. Until $N=300$, A is better. After this B is better if $0.6N>300$, so $N>500$. At the end B has $0.6\cdot1{,}200=720$.

A test with $N=100$ would therefore choose A, although B is better for a long training. The model is much simpler than reality: the quality does not grow linearly, and repetition does not stop helping suddenly. But it shows why filters should be compared at the planned length.

**Exercise 158.32 (hard, interview topic).** The table shows accuracy in percent on 500 chart questions. What limits the model?

| Input | Accuracy |
|---|---|
| Chart as an image | 54 |
| Chart at double width and height | 57 |
| Table with the correct values as text | 88 |
| Question alone | 21 |

*Solution.* With the correct values the model reaches 88. So the calculation is mostly good, and at most 12 points are lost there. Without a picture it has 21, so the chart is really used. The distance between 54 and 88 is caused by turning the picture into values.

More pixels bring only 3 points. The standard error of each value is about $\sqrt{0.54\cdot0.46/500}=2.2$ points, so this could be chance. Resolution is probably not the main problem. But the model may not have been trained with large images, so the experiment does not exclude it.

Next I would let the model write down the values and look at the errors: wrong axis, wrong colour in the legend, or inexact numbers. Then I would create training data for the most common one.

**Exercise 158.33 (hard, research).** You believe that spoken image descriptions give better training data than typed ones, because they are longer. Plan an experiment that can show that you are wrong.

*Solution.* Two things are mixed: the way of recording and the length. I would collect both kinds for the *same* images by comparable people. Then I train four versions with an equal number of training tokens: typed, spoken, spoken but shortened to the length of the typed ones, and typed with the demand for the same length as the spoken ones.

If the third version is as good as the second, the length was not the reason. If the fourth is as good as the second, speaking was not needed, only more detail. My belief is wrong if spoken descriptions are no better than typed ones, or if the gain disappears at equal cost for the annotators.

I would measure the share of wrong statements, the share of present objects that are mentioned, and the results of the trained models with several seeds. The plan does not show whether the result holds for documents or for other languages.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
# The small hand calculations of this chapter.
import numpy as np
near = lambda x, y, tol=6e-4: np.allclose(x, y, atol=tol, rtol=0)
sig = lambda x: 1 / (1 + np.exp(-x))

# Patches, contrastive losses, tiles, letters, compression.
assert (224 // 16) ** 2 == 196 and (448 // 16) ** 2 == 784
assert 784 ** 2 // 196 ** 2 == 16 and 16 * 16 * 3 == 768
assert near([np.log(2), -np.log(0.8)], [0.6931, 0.2231]) and near([(np.log(2) - np.log(0.8)) / 3, (np.log(2) - np.log(0.8)) / 8], [0.305, 0.115], 1e-3)
p1, p2 = sig(4 - 1), sig(3 - 1.5)
assert near([p1, p2, -np.log(p1), -np.log(p2), -np.log(p1 * p2) / 2], [0.953, 0.818, 0.049, 0.201, 0.125], 1e-3)
s = -np.log(sig(np.array([2, 1, 1, 0.5]))); assert near([s.sum(), s.sum() / 2], [1.228, 0.614])
assert 8192 * 512 * 4 == 16 * 2 ** 20 and 24 ** 2 * 7 == 4032 and 4032 // 4 == 1008
x = 1.764 / 25.4 * 300; f = np.sqrt(2480 * 3508 / 1e6)
assert near([x, f, x / f, 0.8 * x / f], [20.8, 2.95, 7.1, 5.7], 0.06)
assert 1152 * 4096 + 4096 ** 2 == 21495808 and 100 * 1275 == 127500
assert near((0.2 * 0.35 + 0.8 * 0.125) / 0.125, 1.36)

# Training stages: steps, stored features, gradients, sampling.
assert near([558000 / 256, 665000 / 128, 1e-3 / 2e-5], [2180, 5195, 50], 1) and 1000 * 1152 * 2 == 2304000
assert near(-1 / np.sqrt(10 * 5), -0.1414) and near([15 / 65, 1500 / 51500], [0.2308, 0.0291])

# Data: funnel, Jaccard, bands, kappa, votes, temperature, DoReMi.
assert near([1e3 * 0.8 * 0.85 * 0.7, 1e3 * 0.8 * 0.85 * 0.7 * 0.3], [476, 142.8])
sh = lambda t: {t[i:i + 2] for i in range(len(t) - 1)}
jac = lambda a, b: len(a & b) / len(a | b)
assert near([jac(sh("banana"), sh("bandana")), np.sqrt(0.6 * 0.4 / 256)], [0.6, 0.0306])
band = lambda s, r, b: 1 - (1 - s ** r) ** b
assert near([band(0.8, 8, 32), band(0.5, 8, 32), band(0.7, 8, 32)], [0.997, 0.12, 0.85], 3e-3)
assert near([(0.85 - 0.5) / 0.5, 0.5 * 0.45 + 0.5 * 0.55, 0.144 / 0.18], [0.7, 0.5, 0.8])
assert near([100 / 10100, 10 / 110], [0.0099, 0.0909])
w = 0.5 * np.exp(2 * np.array([0.2, 0])); assert near([w[0], w.sum(), *(w / w.sum())], [0.746, 1.246, 0.599, 0.401])

# Infrastructure: foreign pairs, loads, storage, encoder, serving.
assert near((900 * 300 + 500 * 1200) / (1700 * 1701 / 2), 0.6017) and near([8 / 14, 8 / 10], [0.571, 0.8], 1e-3)
assert 1e10 * 64e3 == 640e12 and 5e6 / 8 * 3600 == 2.25e9 and 2.25e9 * 1e8 == 225e15
for P_, enc, dec in ((1275, 1.2e12, 4.5e12), (20408, 6.8e13, 7.1e13)):
    e_ = 2 * 0.4e9 * P_ + 4 * 27 * P_ ** 2 * 1152; assert near([e_ / enc, 2 * 7e9 * (P_ // 4) / dec], 1, 0.02)
assert near(20408 * 1152 * 27 * 16 * 2 / 1e9, 20.3, 0.05)
reads = sum(1340 + 210 * k for k in range(8)); assert reads == 16600 and 1340 + 7 * 60 == 1760
assert near([(320 + 830) / 1000, 0.87, 0.128, 8 * 150 * 0.012], [reads * 5e-5 + 0.32, reads * 5e-5 + 0.04, 0.04 + 1760 * 5e-5, 14.4])

# Evaluation, contrastive decoding, overlap, enlarged regions.
assert near([145 / 200, 85 / 125, 125 / 200, np.sqrt(0.21 / 2000)], [0.725, 0.68, 0.625, 0.0102])
assert near([2 * 3.0 - 2.9, 2 * 2.5 - 1.0, 50 / 150], [3.1, 4.0, 0.3333])
assert 16_000_000 // 784 == 20408 and 1275 + 3 * (448 // 28) ** 2 == 2043

# The worked design.
total_tok = (1.5e9 * 500 + 0.2e9 * 3000 + 0.3e9 * 2000) / 0.8; vis = 1.5e9 * 400 + 0.2e9 * 1500 + 0.3e9 * 1500
speed = 512 * 0.35e15; secs = 1.2e23 / 1.8e17
assert near([total_tok / 1e12, 0.2 * total_tok / 1e12, vis / 1e12, 512 * 1008 / 1e3], [2.44, 0.49, 1.35, 516.1], 0.01)
assert near([6 * 7e9 * total_tok / 1e23, 6 * 0.4e9 * 4 * vis / 1e22, speed / 1e17, secs / 86400], [1.02, 1.30, 1.79, 7.7], 0.02)
assert near([2.2e9 / secs, 2.2e9 / secs / 512, 2.2e9 * 150e3 / 1e12, 7.4e9 * 12 / 1e9], [3300, 6.4, 330, 88.8], 0.1)

# Questions and practice.
assert near([0.6 * 0.7 * 0.6, np.log(2048), np.sqrt(0.6 * 0.4 / 900), np.sqrt(0.95 * 0.05 / 200)], [0.252, 7.625, 0.0163, 0.0154])
assert near([25 / 577, 2020000 / 11, np.exp(3) / (np.exp(3) + 2 * np.e)], [0.0433, 183636.4, 0.787], 0.04)
assert near(-np.log(np.exp(3) / (np.exp(3) + 2 * np.e)), 0.240) and near([4 / 72 * 300, 0.36 * 2480 * 3508 / 1e6], [16.67, 3.13], 0.01)
assert near([band(0.8, 8, 16), band(0.4, 8, 16), band(0.8, 4, 32), band(0.4, 4, 32)], [0.947, 0.010, 1, 0.564], 1e-3)
assert near([0.096 / 0.180, np.exp(0.3) / (np.exp(0.3) + np.exp(0.1))], [0.533, 0.550])
from itertools import permutations
c = (9, 7, 6, 3, 3, 2); assert min(max(q[0] + q[1], q[2] + q[3], q[4] + q[5]) for q in permutations(c)) == 11
assert near([np.exp(-0.4), np.exp(-1.9), np.sqrt(0.54 * 0.46 / 500)], [0.67, 0.15, 0.022], 1e-3)
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### Multimodal data engines

**Fundamentals.** A batch contains three examples with 8 visual tokens each and two text-only examples. How many visual tokens are processed before padding?

**Follow-up.** An apparent multimodal improvement comes from a data mixture that also increases caption length. Propose a study that isolates the image contribution.

### Worked solutions

**Fundamentals.** There are $3\cdot8=24$ visual tokens. The two examples with text alone contribute none. After padding to equal length the row would contain more *positions*, but these are not visual tokens.

**Follow-up.** Two things changed at once: more images and longer captions. We must separate them. Train four small models: old captions with and without images, and longer captions with and without images. All get the same number of training tokens and the same text data.

If the longer captions help equally without images, the gain comes from the text. If they help only together with images, seeing contributes. A further run connects each caption with the *wrong* image. It has the same number of visual tokens and the same texts, but the pairs carry no information.

Test on questions that need the image and separately on questions that can be answered from text. Repeat with several seeds, and report the numbers of text and image tokens for each run.

## Further reading

Haotian Liu et al., "Visual instruction tuning" (LLaVA, NeurIPS 2023) and "Improved baselines with visual instruction tuning" (CVPR 2024); Junnan Li et al., "BLIP-2" (ICML 2023); Jean-Baptiste Alayrac et al., "Flamingo" (NeurIPS 2022); Xiaohua Zhai et al., "Sigmoid loss for language image pre-training" (SigLIP, ICCV 2023); Mostafa Dehghani et al., "Patch n' Pack: NaViT" (NeurIPS 2023); Peng Wang et al., "Qwen2-VL" (2024); Shuai Bai et al., "Qwen2.5-VL technical report" (2025); Jin Xu et al., "Qwen2.5-Omni technical report" (2025); Zhe Chen et al., "InternVL" (CVPR 2024); Siddharth Karamcheti et al., "Prismatic VLMs" (ICML 2024); Hugo Laurençon et al., "What matters when building vision-language models?" (Idefics2, 2024); Shengbang Tong et al., "Cambrian-1" (NeurIPS 2024); Chameleon Team, "Chameleon: mixed-modal early-fusion foundation models" (2024); Chunting Zhou et al., "Transfusion" (ICLR 2025); Chengyue Wu et al., "Janus" (2024); Christoph Schuhmann et al., "LAION-5B" (NeurIPS 2022); Samir Gadre et al., "DataComp" (NeurIPS 2023); Hugo Laurençon et al., "OBELICS" (NeurIPS 2023); Lin Chen et al., "ShareGPT4V" (ECCV 2024); James Betker et al., "Improving image generation with better captions" (DALL·E 3, 2023); Andrei Broder, "On the resemblance and containment of documents" (1997); Jure Leskovec, Anand Rajaraman and Jeffrey Ullman, *Mining of Massive Datasets*, chapter 3; Sang Michael Xie et al., "DoReMi" (NeurIPS 2023); Niklas Muennighoff et al., "Scaling data-constrained language models" (NeurIPS 2023); Tri Dao, "FlashAttention-2" (ICLR 2024); Yifan Li et al., "Evaluating object hallucination in large vision-language models" (POPE, EMNLP 2023); Anna Rohrbach et al., "Object hallucination in image captioning" (EMNLP 2018); Xiang Yue et al., "MMMU" (CVPR 2024) and "MMMU-Pro: a more robust multi-discipline multimodal understanding benchmark" (arXiv:2409.02813, 2024). On contrastive objectives: Aaron van den Oord, Yazhe Li and Oriol Vinyals, "Representation learning with contrastive predictive coding" (2018), for the InfoNCE bound; Michael Tschannen et al., "SigLIP 2" (arXiv:2502.14786, 2025; read from the abstract). On recipes and data: Brandon McKinzie et al., "MM1: methods, analysis and insights from multimodal LLM pre-training" (ECCV 2024); Bo Li et al., "LLaVA-OneVision" (2024); Matt Deitke et al., "Molmo and PixMo" (2024); Alex Fang et al., "Data filtering networks" (ICLR 2024). On mixture of experts: William Fedus, Barret Zoph and Noam Shazeer, "Switch Transformers" (JMLR 2022), for capacity and the balancing loss; Zhiyu Wu et al., "DeepSeek-VL2" (2024); Qwen Team, "Qwen3-VL technical report" (arXiv:2511.21631, 2025). On annotation: A. P. Dawid and A. M. Skene, "Maximum likelihood estimation of observer error-rates using the EM algorithm" (Applied Statistics, 1979); Jacob Cohen, "A coefficient of agreement for nominal scales" (1960). On hallucination: Sicong Leng et al., "Mitigating object hallucinations in large vision-language models through visual contrastive decoding" (CVPR 2024); Tianyu Yu et al., "RLHF-V" (CVPR 2024) and "RLAIF-V" (2024). Chapters 20, 26, 36, 41–43, 72, 89, 93, 151, 153 and 159 develop related topics.

*Added in December 2026.* On architecture: Shukor et al., [scaling laws for native multimodal models](https://arxiv.org/abs/2504.07951) (2025); Kimi Team, [Kimi K2.5](https://arxiv.org/abs/2602.02276) (2026); Deng et al., [BAGEL](https://arxiv.org/abs/2505.14683) (2025); Chen et al., [FastV](https://arxiv.org/abs/2403.06764) (2024). On data: Wiedmann et al., [FineVision](https://arxiv.org/abs/2510.17269) (2025). On serving: Singh et al., [encode-prefill-decode disaggregation](https://arxiv.org/abs/2501.05460) (2025). On the question whether a model really looks: Lan et al., [Seeing without Looking](https://arxiv.org/abs/2605.22903) (2026); [Science Edge Evaluation](https://arxiv.org/abs/2608.06931) (2026); [Benchmark designers should train on the test set](https://arxiv.org/abs/2511.04655) (2025). On rewards and enlarged regions: [Perception-R1](https://arxiv.org/abs/2506.07218), [DeepEyes](https://arxiv.org/abs/2505.14362) and [Pixel Reasoner](https://arxiv.org/abs/2505.15966) (2025). Several of these reports were read only in part, and the numbers quoted from them are those of their authors. We found no public list of questions that candidates reported for multimodal language models.

