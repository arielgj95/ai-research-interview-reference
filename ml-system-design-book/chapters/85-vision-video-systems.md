# Computer vision and video understanding systems

A video service has to find a small object in a high-resolution frame. Resizing the whole frame is cheap, but the object may shrink to a few pixels. Processing crops can preserve detail and change the amount of work by an order of magnitude.

We will use cases like this to decide where to spend compute. Follow the pixels from capture through decoding, resizing, inference and the output the caller actually uses. For video, track the capture time as carefully as the image size.

## The vision pipeline and where the cost goes

A typical image request decodes the image (JPEG, PNG, WebP, HEIC), resizes and normalizes it, runs one or more models, and post-processes the outputs (thresholds, non-maximum suppression for detections, embedding normalization). Each step has pitfalls. **Decoding** is CPU-intensive and often the bottleneck at high throughput; hardware decoders on accelerators (NVJPEG, NVDEC for video) or decoding at reduced resolution (JPEG supports decoding at 1/2, 1/4 or 1/8 scale directly) cut it substantially. **Preprocessing consistency** is a common source of silent errors (Chapter 76): resizing with a different interpolation method, a different colour-channel order, or a different normalization between training and serving changes predictions, so preprocessing code and parameters belong in the model bundle, and parity tests compare outputs on a fixed image set. **Resolution** trades accuracy against cost quadratically: doubling the side length quadruples the pixels and roughly the convolutional or patch computation, so systems choose the smallest resolution that preserves the information needed (text and small objects need more).

A rough cost model helps sizing. A ViT-B/16 image encoder at 224×224 resolution costs about $1.8\times10^{10}$ floating-point operations per image; an accelerator sustaining $4\times10^{14}$ FLOP/s processes on the order of 20,000 images per second in large batches, so model computation for billions of images per day needs only tens of accelerators, while decoding, resizing and data movement often need more CPU capacity than the models need accelerator capacity. The same arithmetic for video is in the video section below.

## Visual search and image embeddings

**Visual search** lets users search with an image: photograph a product to find it or similar items, find visually similar pins, identify a landmark. The system has the structure of embedding retrieval (Chapters 78 and 82). An image encoder maps images to embeddings in which visual similarity (or product identity) corresponds to vector similarity; catalogue images are embedded offline and indexed; a query image is embedded online and searched. Two refinements are essential for product search. **Object detection and cropping**: a user's photo contains a whole outfit or room, so a detector finds the objects, the user (or the system) selects one, and only the crop is embedded. **Training objective**: generic pretrained embeddings capture visual similarity (colour, texture, shape), but product search needs **instance-level** similarity (the same product photographed differently) and category consistency, so embeddings are fine-tuned with metric-learning losses on pairs of images of the same product (catalogue photo and user photo, different angles), with hard negatives of similar but different products. Multimodal embeddings (CLIP-style image and text towers trained jointly) allow text queries over images and image queries over text, and combining visual and text embeddings of products improves retrieval.

Embeddings must be versioned with their index (Chapter 82), catalogue images re-embedded when the encoder changes, and the query encoder kept consistent with the item encoder. Visual search quality is evaluated by recall at $K$ of the exact product or relevant products for a set of query photos, segmented by category and photo conditions (lighting, angle, clutter, phone camera versus studio images).

## Classification and detection services

Platforms run many visual classifiers: content categories and attributes for search and recommendation (product type, colour, style), quality signals (blur, low resolution, watermark), and policy classifiers for moderation (nudity, violence, weapons, drugs; Chapter 81). Two architectural patterns dominate. **One backbone, many heads**: a shared image encoder produces an embedding once per image, and many lightweight heads (linear probes or small MLPs) predict different attributes, which amortizes the expensive computation and lets teams add classifiers cheaply. **Specialized models** handle tasks the shared embedding serves poorly, such as fine-grained detection of small objects, text in images, or safety-critical categories needing high recall. A **cascade** applies a cheap model to all images and an expensive one only to uncertain or high-risk cases, which is especially important for moderation, where the expensive model may be a large multimodal model reading the policy.

**Object detection** outputs boxes with classes and confidences. Detections are post-processed by **non-maximum suppression**, which removes boxes that overlap a higher-scoring box of the same class by more than an intersection-over-union threshold, and thresholds per class are chosen from the costs of errors. **Segmentation** outputs pixel masks, used for background removal in product images, measurement, and editing tools.

**Open-vocabulary** models (detectors and classifiers conditioned on text prompts, such as CLIP-based zero-shot classification and open-vocabulary detection) recognize categories not in a fixed label set, which is valuable for new policy categories and long-tail product types, with lower accuracy than supervised models on well-defined classes; they are often used to bootstrap labels that then train specialized models.

### Preserve small objects with overlapping crops

A 1,920 by 1,080 image contains a mark 24 pixels wide. Resizing the full image to a width of 640 scales that mark to $24\cdot640/1920=8$ pixels. Suppose held-out data shows the detector is reliable on this type of mark only above 16 input pixels. One option is to run it on native-resolution crops of size 640 by 640.

In one dimension, start each crop 512 pixels after the last, adding a crop that ends exactly at the outer boundary. Two regular crops overlap by $640-512=128$ pixels. Any interval at most 128 pixels wide that crosses one crop's end must fit inside the following crop, since it starts no earlier than the beginning of their overlap. Apply the same rule to the vertical axis. This guarantee concerns crop geometry. A model may need more surrounding pixels, or a confident prediction can still be wrong.

For this frame the horizontal starting positions are 0, 512, 1,024 and 1,280. The vertical starting positions are 0 and 440. That makes eight crops. Compared with one detector call on a padded 640-by-640 input, the crop design processes eight times the detector input pixels, ignoring batching effects and decode overhead. Transform detections back into full-frame coordinates before merging duplicates from overlapping crops. Compare end-to-end recall by native object size and location, including objects near crop seams.

## Near-duplicate detection

Detecting copies and near-copies of images serves deduplication of catalogues, copyright and re-upload detection, spam detection, and matching against databases of known harmful content (Chapter 81). Exact duplicates are found by cryptographic hashes of the file, which break under any change. **Perceptual hashes** summarize the visual content so that small changes (resizing, compression, slight colour changes) change few bits: the average hash thresholds a downscaled grayscale image against its mean; the difference hash compares adjacent pixels of a downscaled image; DCT-based hashes threshold low-frequency coefficients. Near-duplicates are pairs within a small Hamming distance, found at scale by multi-index hashing or locality-sensitive hashing (Chapter 71). Perceptual hashes are fragile under crops, rotations, overlays and mirror images, which adversaries exploit, so robust matching combines them with learned embeddings trained to be invariant to such edits (self-supervised copy-detection descriptors). The laboratory measures a difference hash's robustness to resizing, noise and cropping.

### False matches at database scale, and sublinear lookup

A perceptual hash is useful only if unrelated images rarely fall within the matching threshold, and at database scale "rarely" must be computed. For an ideal $b$-bit hash whose bits are balanced and independent between unrelated images, the Hamming distance between two unrelated hashes is $\mathrm{Bin}(b,1/2)$, so the probability that a comparison falls within threshold $\tau$ is $P(\mathrm{Bin}(b,1/2)\le\tau)$, and checking a query against $N$ items produces about $N\thinspace P(\mathrm{Bin}(b,1/2)\le\tau)$ false matches. For 64 bits and $\tau=12$ that is $2.28\times10^{-7}$ per comparison, 228 false matches against a billion items; at $\tau=8$ it is $2.8\times10^{-10}$, under one. Real hashes are worse than ideal because their bits are correlated (neighbouring gradients in a dHash agree) and unbalanced, so the distance between unrelated images spreads more widely than the binomial. In the laboratory, hashes of 4,000 smoothed random images (a crude stand-in for the spatial correlation of natural images) have the ideal mean distance of 32 but a standard deviation of 5.01 instead of 4.00, and over all 8 million unrelated pairs the false-match rate at $\tau=12$ is $2.53\times10^{-5}$, 111 times the ideal value (25,256 false matches against a billion items instead of 228); at $\tau=16$ and 20 the measured rates are $7.70\times10^{-4}$ and $1.03\times10^{-2}$. The threshold must therefore be set from the measured distance distribution of unrelated pairs on the platform's own content, with the database size in the calculation, and matches above the strictest threshold are confirmed by a second, stronger signal (a learned copy-detection descriptor or human review).

Exhaustive comparison against billions of hashes is too slow, and **multi-index hashing** (Norouzi, Punjani and Fleet, 2012) makes lookup sublinear with an exact guarantee. Split the $b$ bits into $\tau+1$ disjoint blocks. If two hashes differ in at most $\tau$ bits, the differing bits fall into at most $\tau$ blocks, so by the pigeonhole principle at least one block is identical; looking up each of the query's blocks in a hash table of that block finds every match within $\tau$, and only the candidates that share a block need a full comparison. The laboratory splits 64-bit hashes into nine blocks for $\tau=8$, plants a near-copy of a database item (up to eight flipped bits) for each of 200 queries, and finds all 200 while checking 260.9 candidates per query out of 3,000. With correlated bits some blocks are far more common than others, which raises the candidate count; balancing blocks by bit entropy, or using more blocks with a substring threshold, is the usual refinement.

```python
import numpy as np
from scipy.stats import binom
from scipy.ndimage import gaussian_filter, zoom
# False matches of 64-bit perceptual hashes. For ideal hashes of unrelated images the Hamming distance is
# Binomial(64, 1/2). dHash bits of real images are correlated, so the distance spreads wider. Synthetic
# "images": smoothed random fields (a crude stand-in for natural images' spatial correlation).
ph_rng = np.random.default_rng(8501)
def ph_dhash(img):
    small = zoom(img, (8 / img.shape[0], 9 / img.shape[1]), order=1)
    return (small[:, 1:] > small[:, :-1]).ravel()
H = np.array([ph_dhash(gaussian_filter(ph_rng.standard_normal((64, 72)), 6)) for _ in range(4_000)])
packed = np.packbits(H, axis=1).view(np.uint64).ravel()      # one 64-bit word per hash
lut = np.array([bin(k).count("1") for k in range(256)], np.uint8)
hist = np.zeros(65)
for a in range(len(packed) - 1):                                 # all 8 million unrelated pairs
    x = (packed[a] ^ packed[a + 1:]).view(np.uint8).reshape(-1, 8)
    hist += np.bincount(lut[x].sum(1, dtype=np.int64), minlength=65)
cdf = np.cumsum(hist) / hist.sum(); k = np.arange(65)
mean = (k * hist).sum() / hist.sum(); sd = np.sqrt(((k - mean)**2 * hist).sum() / hist.sum())
print(f"{int(hist.sum()):,} unrelated pairs: mean Hamming distance {mean:.1f} (ideal 32), sd {sd:.2f} (ideal 4.00)")
for tau in [12, 16, 20]:
    emp = cdf[tau]; ideal = binom.cdf(tau, 64, 0.5)
    print(f"threshold {tau:2d}: false-match rate per comparison {emp:.2e} measured, {ideal:.2e} ideal; "
          f"expected false matches against 10^9 items: {1e9 * emp:,.0f} measured, {1e9 * ideal:,.1f} ideal")
# Multi-index hashing: split the 64 bits into tau + 1 blocks; two hashes within distance tau agree exactly on
# at least one block (pigeonhole), so exact lookups on the blocks find every match.
tau, blocks = 8, 9
db = H[:3_000]; q = H[3_000:3_200].copy()
flip = ph_rng.integers(0, tau + 1, len(q))
for r in range(len(q)):                                         # plant a near-copy of a database item
    q[r] = db[r].copy(); q[r][ph_rng.choice(64, flip[r], replace=False)] ^= True
edges = np.linspace(0, 64, blocks + 1).astype(int)
tables = [{} for _ in range(blocks)]
for k, h in enumerate(db):
    for b in range(blocks):
        tables[b].setdefault(h[edges[b]:edges[b + 1]].tobytes(), []).append(k)
found = cand = 0
for r, h in enumerate(q):
    c = set()
    for b in range(blocks): c.update(tables[b].get(h[edges[b]:edges[b + 1]].tobytes(), []))
    cand += len(c); found += r in c
print(f"multi-index lookup with {blocks} blocks: planted near-copies found {found}/{len(q)}; "
      f"candidates checked per query {cand / len(q):.1f} of {len(db)}")
```

## Optical character recognition and document understanding

Many business processes start with documents: invoices, receipts, identity documents, forms, contracts, shipping labels. **OCR** pipelines detect text regions, recognize text lines, and reconstruct reading order; **document understanding** then extracts structured fields (invoice number, total, date, line items) using layout-aware models that combine text, position and visual features (LayoutLM-style models), or, increasingly, multimodal language models that read the page image and output structured data directly. System concerns include **quality control** (confidence per field, validation against business rules such as totals matching line items, and human review for low-confidence fields), **template drift** (a supplier changes its invoice layout), **privacy** of sensitive documents (identity documents and financial records need strict access control and retention limits, Chapter 97), and **evaluation** at the field level (exact-match accuracy per field, not character error rate alone). Human-in-the-loop correction of extracted fields provides training labels, with the usual selection bias toward hard cases (Chapter 72).

## Video understanding

Video multiplies every cost by the number of frames: one hour at 30 frames per second is 108,000 frames. Systems therefore decide what to compute, how often, and when.

**Sampling.** Most video understanding does not need every frame. Uniform sampling at one frame per second or less captures scene content for tagging and recommendation; **shot-boundary detection** (large changes in colour histograms or embeddings between consecutive frames) finds scene changes, and sampling one or a few keyframes per shot covers content more efficiently than uniform sampling for edited video; motion-sensitive tasks (action recognition, sports events) need short clips at higher frame rates around regions of interest. The laboratory compares uniform and shot-aware sampling.

**Models.** Frame-level image models produce per-frame embeddings that are pooled over time (mean pooling, attention pooling) into video embeddings; temporal models (3D convolutions, video transformers that attend across space and time) capture motion and events at higher cost. **Audio** is often as informative as the pixels (speech, music, sounds) and is processed by audio models and speech recognition (Chapter 86); **text** in the video (captions, on-screen text) by OCR; and **metadata** (title, description, uploader) by text models. Multimodal fusion of these streams gives the best representations for recommendation and moderation.

**Economics.** Consider a platform receiving 500 hours of video per minute, 30,000 hours per hour. Sampling one frame per second and running a ViT-B-sized encoder costs $3{,}600\times1.8\times10^{10}\approx6.5\times10^{13}$ FLOPs per video hour, about $2\times10^{18}$ FLOPs per hour of uploads, or $5.4\times10^{14}$ FLOP/s: one or two accelerators. A full stack of models (several image models, a video transformer on clips, audio models, speech recognition, OCR) may cost a hundred times more, still a modest fleet. **Decoding** is frequently the larger cost: decoding high-resolution video on CPUs takes a large fraction of a core per stream in real time, so hardware decoders, decoding only keyframes when possible, and decoding at reduced resolution matter. **Transcoding** for playback (Chapter 71) already decodes every upload, and running analysis inside the transcoding pipeline on the decoded frames avoids decoding twice. Processing is prioritized: content gaining views is analysed more deeply and sooner; long-tail content may get only a cheap pass.

**Latency classes.** Some decisions must happen before or immediately after publication (blocking severe policy violations, hash matching against known harmful content), within minutes (initial tags and embeddings for recommendation of new content), or offline (deep analysis, re-processing when models improve). Live streams require streaming analysis with bounded delay, processing frames as they arrive.

**Re-processing.** When a new model version is deployed, the existing library (billions of videos) may need re-analysis, which is far more expensive than processing new uploads. Systems prioritize by popularity, store intermediate representations (frame embeddings) so that new heads can run without re-decoding, and version all derived data with the model that produced it.

### What sampling misses, and where deep analysis should go

Frame sampling is a detection problem with a closed form. Let an event of interest last $D$ seconds and begin at a uniformly random time relative to a sampling grid of interval $\Delta$, and let the classifier flag each sampled frame inside the event independently with probability $p$. The number $K$ of sampled frames inside the event is $\lfloor D/\Delta\rfloor$ or one more, the latter with probability equal to the fractional part $f$ of $D/\Delta$, so

```math
P(\text{detect})=1-\Big[(1-f)(1-p)^{\lfloor D/\Delta\rfloor}+f\thinspace(1-p)^{\lfloor D/\Delta\rfloor+1}\Big].
```

For a two-second event and a per-frame recall of 0.7, sampling at 2, 1, 0.5, 0.25 and 0.125 frames per second detects it with probability 0.992, 0.910, 0.700, 0.350 and 0.175, and the laboratory's simulation agrees to within 0.002. Below one sample per event duration, detection falls in proportion to the sampling rate; above it, extra frames buy little once $(1-p)^K$ is small. The formula assumes independent errors across frames, which overstates the benefit of dense sampling when the classifier fails for a reason that persists through the event (occlusion, an unusual style), so it is an upper bound on what more frames can achieve. It also tells where shot-aware sampling helps: placing samples where content changes raises $K$ for short events that begin at shot boundaries.

The same economics apply across videos. Harm and value scale with views, and views are heavy-tailed, so the expensive analysis should go where the views will be. In the laboratory, eventual views are log-normal with a log-scale standard deviation of 2.5, so the top 1% of a million videos receives 57.1% of all views. Deep analysis of a random 1%, 5% or 20% of uploads covers 1.1%, 4.8% and 21.2% of views; choosing by an early prediction of reach with a log-scale error of 1.0 covers 50.0%, 75.4% and 93.2%; perfect knowledge would cover 57.1%, 80.6% and 95.2%. A mediocre reach predictor therefore captures most of the value of a perfect one, and re-analysing a video when its view velocity rises (rather than only at upload) catches the cases the early prediction missed. Throughput sets the budget: a pipeline is limited by its slowest stage, so if CPU decoding runs at 2,000 images per second per server and the accelerator model at 20,000, ten decode servers feed one accelerator, and adding accelerators without hardware decoding or reduced-resolution decoding (the pipeline section above) adds no throughput.

```python
import numpy as np
# Detecting a short event under periodic sampling. An event lasts D seconds at a uniformly random time;
# frames are sampled every Delta seconds; the classifier flags each sampled frame inside the event with
# probability p, independently. The number of sampled frames inside the event is floor(D/Delta) or one more,
# the latter with probability frac(D/Delta), so P(detect) = 1 - E[(1 - p)^K].
fe_rng = np.random.default_rng(8502)
def fe_formula(D, Delta, p):
    k = np.floor(D / Delta); f = D / Delta - k
    return 1 - ((1 - f) * (1 - p)**k + f * (1 - p)**(k + 1))
D, p = 2.0, 0.7
for Delta in [0.5, 1.0, 2.0, 4.0, 8.0]:
    start = fe_rng.uniform(0, Delta, 200_000)                      # event start relative to the sampling grid
    K = np.ceil((start + D) / Delta - 1e-12) - np.ceil(start / Delta - 1e-12)
    det = fe_rng.random(len(K)) > (1 - p) ** K
    print(f"interval {Delta:3.1f} s ({1 / Delta:4.2f} fps): P(detect a 2 s event) simulated {det.mean():.3f}, "
          f"formula {fe_formula(D, Delta, p):.3f}; compute relative to 1 fps {1 / Delta:.2f}x")
```

```python
import numpy as np
# Reach-weighted processing. Eventual views of uploaded videos are log-normal with a heavy tail
# (sigma = 2.5 on the log scale). An expensive deep-analysis pass can process a fraction x of uploads.
# Share of all views that fall on processed videos, when videos are chosen by (a) random selection,
# (b) a noisy early prediction of views (log-scale error sd 1.0), (c) perfect knowledge of views.
rw_rng = np.random.default_rng(8503)
views = np.exp(rw_rng.normal(3.0, 2.5, 1_000_000))
pred = np.log(views) + rw_rng.normal(0, 1.0, len(views))
top_share = np.sort(views)[::-1]
print(f"top 1% of videos receive {top_share[:10_000].sum() / views.sum():.1%} of views")
for x in [0.01, 0.05, 0.20]:
    n = int(x * len(views))
    rand = views[rw_rng.choice(len(views), n, replace=False)].sum() / views.sum()
    noisy = views[np.argsort(-pred)[:n]].sum() / views.sum()
    perfect = top_share[:n].sum() / views.sum()
    print(f"process {x:4.0%} of uploads: share of views covered random {rand:.3f}, predicted reach {noisy:.3f}, perfect {perfect:.3f}")
```

### Practice with sampling and two clocks

The camera captures frames at 0, 100 and 200 ms, measured on the same clock as an audio event. The frames arrive at the server at 30, 240 and 225 ms. An audio event occurs at 155 ms. To choose the captured frame closest to that event in an offline job, compare capture times. The 200 ms frame is 45 ms away and the 100 ms frame is 55 ms away. A live decision at 230 ms can use the 200 ms frame but cannot use the 100 ms frame yet, even though its capture time is earlier. Log both times. If audio and video come from clocks with different offsets or drift, first estimate a conversion to a common clock and record its uncertainty.

Suppose the service processes 120 sampled frames per second. It needs 2 ms of decode, 1 ms of resize and 4 ms of inference per sampled frame on three dedicated resources. Under those timings, the respective loads are 240, 120 and 480 ms of resource time per second. If inter-frame dependencies force the decoder to process all 360 source frames per second, decode load becomes 720 ms per second, even though the other stages do the same work. Use per-stage measurements before estimating how much a lower sampling rate will save.

## Data and annotation

Vision models need labelled data, and annotation is expensive: bounding boxes and masks take seconds to minutes per object, video annotation more. Annotation pipelines (Chapter 72) use clear guidelines with visual examples, consensus labelling and adjudication for hard cases, gold questions to monitor quality, and **model-assisted labelling** (the model proposes boxes or masks, humans correct them), which multiplies throughput. **Active learning** selects images where the model is uncertain or where models disagree. **Synthetic data** (rendered scenes, augmented composites) helps for rare classes and controlled variations, with a domain gap that must be measured on real data. **Self-supervised pretraining** on unlabelled images (contrastive and masked-image methods, Chapter 25) and large pretrained foundation encoders reduce the labelled data needed for each task. Datasets are versioned with their images, labels and guidelines, and **coverage** of visual conditions (lighting, skin tones, regions, camera types) is measured explicitly because performance often varies across them (Chapter 59).

## Evaluation

Classification is evaluated per class with precision and recall at operating thresholds, since aggregate accuracy hides failures on rare classes. Detection uses **mean average precision**: for each class, detections are sorted by confidence, matched to ground-truth boxes when their intersection over union exceeds a threshold (0.5, or averaged over 0.5 to 0.95 as in COCO), precision is computed as a function of recall, and the area under the curve is averaged over classes. Retrieval uses recall at $K$. Beyond aggregate metrics, evaluation is **sliced** by conditions (low light, motion blur, small objects, occlusion, image source) and by demographic attributes where relevant (face-related systems in particular, which also raise legal and ethical constraints on whether to build them at all). For moderation, precision of automated actions and prevalence (Chapter 81) are the operational metrics. **Robustness** is tested with corruptions (noise, blur, compression, weather), adversarial edits for adversarial domains, and distribution shift between training sources and production (studio product photos versus user photos).

## Deployment on servers and devices

Server deployment batches images on accelerators, with dynamic batching by resolution bucket (Chapter 76), compiled models with reduced precision (FP16, INT8 with calibration on representative images), and preprocessing on accelerators to avoid CPU bottlenecks. **On-device** vision (camera features, on-device search, accessibility, AR) needs small models (MobileNet- and EfficientNet-class networks, distilled and quantized), runs within tight power and latency budgets, and keeps images on the device for privacy (Chapter 87). Hybrid designs run a small on-device model for immediate feedback and a server model for harder cases.

### Research state, 2022–2026

Two lines of work change these pipelines; the claims are taken from the papers' abstracts (checked 17 November 2026). For copy detection, learned descriptors now replace or complement perceptual hashes: Pizzi et al. (2022, SSCD) adapt self-supervised contrastive training to copy detection, with augmentations that combine images and an entropy regularizer that spreads descriptors apart, and report large margins over baselines on the DISC2021 benchmark while keeping a compact descriptor for web-scale search; such descriptors are matched by the vector-search methods of Chapter 82, with thresholds set from the measured distribution of unrelated pairs exactly as for hashes above. For segmentation and tracking in video, Ravi et al. (2024, SAM 2) present a promptable model with streaming memory for real-time video, reporting better accuracy with three times fewer user interactions than prior approaches on video segmentation and six times faster image segmentation than the original Segment Anything model. Foundation models of this kind are typically used in pipelines as teachers for annotation (model-assisted labelling) and as components behind cheaper filters, because their per-frame cost is far above that of the specialized classifiers the sampling and reach-weighting analysis above budgets for.

## Worked design: visual product search

*Framing.* A user photographs an item (or uploads a screenshot) and receives matching or similar products from a catalogue of 100 million products with 500 million images. Objective: purchases from visual search sessions; offline metric: recall at 20 of the exact product (when present) and of relevant similar products.

*Architecture.* The client uploads a downscaled image; the server detects objects and returns crop proposals (or auto-selects the most salient one); the chosen crop is embedded by an instance-level image encoder; the embedding searches an ANN index of catalogue image embeddings with metadata filters (category predicted from the crop, availability, region); results are re-ranked by a model combining visual similarity, predicted category agreement, text–image consistency of the product listing, and popularity and conversion signals; and products are deduplicated across images. A multimodal text encoder allows refining with text ("in blue").

*Training.* Metric learning on pairs of catalogue and user-generated photos of the same product (from reviews and user uploads), with hard negatives of visually similar products, plus a classification loss on categories; augmentation to mimic phone photos (blur, perspective, lighting).

*Scale and serving.* 500 million image embeddings of 256 dimensions in 8 bits take 128 GB, served by a sharded ANN index with replicas; queries at a few thousand per second need a modest accelerator fleet for detection and embedding; catalogue embedding of new products in near-real time, with full re-embedding when the encoder changes (a batch job of hours on a few hundred accelerators).

*Evaluation and monitoring.* Recall per category and photo condition on labelled query sets; online conversion and engagement; drift monitoring of query photo characteristics; recall audits of the index.

## Worked design: a video understanding pipeline for a video platform

*Framing.* For every uploaded video, produce within minutes: policy-violation signals (for blocking or review), content tags and embeddings (for search and recommendation), transcripts and on-screen text, and quality signals; and keep these up to date as models improve.

*Architecture.* The upload pipeline transcodes the video (Chapter 71) and, from the decoded frames, extracts shot boundaries and keyframes, samples one frame per second, and produces audio tracks. A fast pass runs hash matching against known violating content and a lightweight safety classifier on keyframes and audio, which can hold publication for high-confidence severe cases. A standard pass computes frame embeddings with a shared encoder, pools them into video embeddings, runs attribute and policy heads, speech recognition and OCR, and fuses modalities into video-level tags and embeddings for search and recommendation. A deep pass for videos gaining views runs expensive temporal and multimodal models and policy classifiers that read the platform's rules. Results are stored with model versions; frame embeddings are kept so that new heads can be applied without re-decoding.

*Capacity.* At 30,000 hours uploaded per hour, the fast and standard passes need tens to low hundreds of accelerators plus hardware decoders shared with transcoding; the deep pass is budgeted by reach. Re-processing the back catalogue after a model upgrade is scheduled by popularity.

*Monitoring.* Latency from upload to signals by tier, decode failures, per-class detection rates and precision on sampled reviews, prevalence for policy areas, and drift in content types (a new trend, a new format such as vertical video).

## Implementation laboratory

The laboratory implements intersection over union with non-maximum suppression and average precision, a difference hash with its robustness to edits, and a comparison of uniform and shot-aware frame sampling.

```python
import numpy as np
rng = np.random.default_rng(17)

# 1. IoU, non-maximum suppression, and average precision for one class.
def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter)
def nms(boxes, scores, thr=0.5):
    order = list(np.argsort(-scores)); keep = []
    while order:
        i = order.pop(0); keep.append(i)
        order = [j for j in order if iou(boxes[i], boxes[j]) < thr]
    return keep
def average_precision(dets, scores, gts, thr=0.5):
    order = np.argsort(-scores); matched = set(); tp = []
    for i in order:
        best = max(((iou(dets[i], g), k) for k, g in enumerate(gts) if k not in matched), default=(0, None))
        if best[0] >= thr: matched.add(best[1]); tp.append(1)
        else: tp.append(0)
    tp = np.array(tp); precision = np.cumsum(tp) / np.arange(1, len(tp) + 1); recall = np.cumsum(tp) / len(gts)
    # area under the interpolated precision-recall curve
    ap, prev_r = 0.0, 0.0
    for r_level in np.unique(recall):
        ap += (r_level - prev_r) * precision[recall >= r_level].max(); prev_r = r_level
    return ap
gts = [np.array([x, y, x + 40, y + 40]) for x, y in rng.uniform(0, 400, (20, 2))]
dets, scores = [], []
for g in gts:                                   # each object gets 3 jittered detections
    for _ in range(3):
        dets.append(g + rng.normal(0, 4, 4)); scores.append(rng.uniform(0.5, 1.0))
for _ in range(15):                             # false positives
    x, y = rng.uniform(0, 400, 2); dets.append(np.array([x, y, x + 40, y + 40])); scores.append(rng.uniform(0.3, 0.9))
dets, scores = np.array(dets), np.array(scores)
keep = nms(dets, scores)
print(f"detections {len(dets)} -> {len(keep)} after NMS; AP@0.5 without NMS {average_precision(dets, scores, gts):.3f}, "
      f"with NMS {average_precision(dets[keep], scores[keep], gts):.3f}")
```

```python
# 2. Difference hash (dHash): robustness to resizing, noise, brightness and cropping.
def resize(img, h, w):                          # nearest-neighbour resize, enough for the experiment
    ys = (np.arange(h) * img.shape[0] / h).astype(int); xs = (np.arange(w) * img.shape[1] / w).astype(int)
    return img[ys][:, xs]
def area_resize(img, h, w):                     # average over cells, as image libraries do when shrinking
    ys = np.linspace(0, img.shape[0], h + 1).astype(int); xs = np.linspace(0, img.shape[1], w + 1).astype(int)
    return np.array([[img[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].mean() for j in range(w)] for i in range(h)])
def dhash(img, size=8):
    small = area_resize(img, size, size + 1)
    return (small[:, 1:] > small[:, :-1]).flatten()
def hamming(a, b): return int(np.sum(a != b))
def smooth_image(seed):
    r = np.random.default_rng(seed); img = r.random((16, 16))
    return np.kron(img, np.ones((16, 16))) + 0.05 * r.random((256, 256))   # blocky natural-ish image
base = smooth_image(1)
variants = {"resized to 180x180": resize(base, 180, 180), "Gaussian noise": base + rng.normal(0, 0.05, base.shape),
            "brightness +0.2": base + 0.2, "cropped 10% each side": base[25:-25, 25:-25],
            "different image": smooth_image(2)}
h0 = dhash(base)
for name, img in variants.items():
    print(f"{name:22s}: Hamming distance {hamming(h0, dhash(img)):2d} of 64")
```

```python
# 3. Frame sampling: a 10-minute video of shots of varying length; an event of interest lasts one shot.
fps, seconds = 30, 600
lengths = rng.integers(2, 40, 60); bounds = np.cumsum(np.r_[0, lengths])
bounds = bounds[bounds < seconds]; shots = list(zip(bounds[:-1], bounds[1:]))
hist = np.concatenate([np.full((int(e - s) * fps, 8), rng.random(8)) for s, e in shots]) + 0.02 * rng.random(((bounds[-1]) * fps, 8))
diff = np.abs(np.diff(hist, axis=0)).sum(1)
detected = np.where(diff > 0.5)[0] + 1                         # shot boundaries from histogram differences
print(f"true shot boundaries {len(shots) - 1}, detected {len(detected)}")
budget = len(shots)                                            # same number of frames for both strategies
uniform = np.linspace(0, len(hist) - 1, budget).astype(int)
starts = np.r_[0, detected]; ends = np.r_[detected, len(hist)]
shot_aware = ((starts + ends) // 2).astype(int)
def shots_covered(frames):
    return len({int(np.searchsorted(bounds * fps, f, side="right")) for f in frames})
print(f"with {budget} frames: uniform sampling covers {shots_covered(uniform)} shots, "
      f"one keyframe per detected shot covers {shots_covered(shot_aware)} of {len(shots)}")
```

Non-maximum suppression reduces 75 detections to 34 and raises average precision from 0.82 to 0.96, because duplicates count as false positives once their object has been matched. The difference hash changes by 4 of 64 bits under resizing and not at all under noise or a brightness shift, while an unrelated image differs in 34 bits; a 10% crop on each side changes 31 bits, as much as an unrelated image, the known weakness that motivates learned copy-detection embeddings. Shot detection finds all 28 boundaries from histogram changes, and spending a budget of 29 frames on one keyframe per shot covers every shot, while uniform sampling covers 23 and misses short shots, where brief events of interest (a policy violation lasting two seconds) can hide.

## Interview questions with model answers

**"How would you build 'search by photo' for a store?"** Detect and crop the object, embed it with an instance-level image encoder fine-tuned with metric learning on catalogue and user photos of the same product, search an ANN index of catalogue embeddings with category and availability filters, and re-rank with visual similarity, category agreement and commerce signals.

**"Why is preprocessing a common source of production bugs in vision?"** Small differences in decoding, resizing interpolation, colour order or normalization change model inputs silently; preprocessing must be versioned with the model and tested for parity.

**"How do you process every uploaded video affordably?"** Sample frames (one per second, or keyframes per shot), share decoding with transcoding, use a shared encoder with many cheap heads, run expensive models only on videos gaining reach, and store frame embeddings for reuse.

**"How do you detect re-uploads of known harmful images?"** Perceptual hashes matched by Hamming distance for robustness to resizing and compression, plus learned copy-detection embeddings for crops, overlays and other edits.

**"How is object detection evaluated?"** Mean average precision: per class, detections are matched to ground truth by IoU threshold in order of confidence, precision is computed against recall, and the area under the curve is averaged across classes (and across IoU thresholds for COCO-style mAP).

## Hard interview questions with worked answers

**Q1 (domain shift). "A visual search model trained on catalogue photos performs poorly on users' phone photos. What do you do?"** The domains differ: studio lighting and clean backgrounds versus clutter, angles, blur and lighting. Collect paired data (user photos linked to products through reviews, returns and purchases after visual search), train with metric learning across domains, add augmentations that simulate phone captures, detect and crop objects before embedding, and evaluate on a held-out set of real user queries segmented by condition. Monitor the distribution of query photo characteristics over time.

**Q2 (cost). "Product asks to run a new 2-billion-parameter multimodal model on every uploaded video. Estimate and propose."** At one frame per second, a 2B model costing roughly $4\times10^9$ FLOPs per image token and hundreds of tokens per frame may cost $10^{12}$ FLOPs per frame, $3.6\times10^{15}$ per video hour, and $10^{20}$ per hour of uploads at 30,000 hours per hour: about 70 accelerators at $4\times10^{14}$ effective FLOP/s, plus decoding, before counting the back catalogue. Propose a tiered design: the large model on keyframes per shot rather than every second, only for videos that pass a reach threshold or are flagged by cheaper models, with results cached; distil it into a smaller model for the full stream; and measure the incremental value per tier.

**Q3 (moderation precision). "An image classifier for nudity removes many legitimate medical and art images. Fix it without losing recall on violations."** Refine the policy taxonomy with explicit categories for medical, educational and artistic contexts; collect labels for these hard negatives; use context (account type, surrounding text, community) as features; route borderline scores to human review or to a policy-reading multimodal model rather than automatic removal; set per-category thresholds from the costs of errors; and track precision of removals by sampled review and appeal overturn rates.

**Q4 (hash matching at scale). "We match uploads against 500 million known-violating images with 64-bit perceptual hashes at a Hamming threshold of 10, and reviewers say most matches are unrelated images. Why?"** For ideal hashes the chance that an unrelated image falls within distance 10 is $P(\mathrm{Bin}(64,1/2)\le10)\approx1.0\times10^{-8}$, so each upload would collect about five false matches against 500 million items even in the ideal case; real hashes have correlated bits, which widens the distance distribution and can raise the false-match rate by two orders of magnitude, as this chapter's laboratory shows. Measure the distance distribution of unrelated pairs on your own content, choose the threshold from it and the database size (and lower it for the bulk match, raising it only for curated high-severity sets), and require a second confirmation for matches near the threshold, either a learned copy-detection descriptor or a review. Use multi-index hashing so that a stricter threshold does not make lookup slower.

**Q5 (sampling budget). "To halve video-moderation cost, we plan to sample one frame every four seconds instead of every second. What do we lose?"** For events shorter than the interval, detection falls roughly in proportion to the sampling rate. With a per-frame recall of 0.7, a two-second event is detected with probability 0.91 at one frame per second and 0.35 at one frame every four seconds, so short violations would mostly be missed. Long events are barely affected. Rather than a uniform cut, keep dense sampling around shot changes and in videos predicted to reach many viewers, sample sparsely elsewhere, and re-analyse videos whose view counts rise; measure the policy by detection of a labelled set of short and long events, weighted by views.

## Exercises

**Exercise 85.1.** Two boxes $[0,0,10,10]$ and $[5,5,15,15]$: compute their IoU.

*Solution.* Intersection $5\times5=25$; union $100+100-25=175$; IoU $\approx0.143$.

**Exercise 85.2.** A platform ingests 10 million photos per day at an average of 3 megapixels. A model needs 224×224 inputs. Why decode at reduced resolution, and by how much does it cut decoded pixels?

*Solution.* Decoding full-resolution JPEGs only to downscale wastes CPU; decoding at 1/8 scale yields about 47,000 pixels per photo instead of 3 million, a 64-fold reduction, still above the 50,176 pixels of a 224×224 input (close to it, so 1/4 scale may be safer for quality).

**Exercise 85.3.** Video at 30 fps is sampled at 1 fps for an encoder costing $2\times10^{10}$ FLOPs per frame. What is the cost per hour of video, and at 30 fps?

*Solution.* $3{,}600\times2\times10^{10}=7.2\times10^{13}$ FLOPs at 1 fps; 30 times more, $2.2\times10^{15}$, at 30 fps.

**Exercise 85.4.** Why does a perceptual hash fail on a 10% crop, and what complements it?

*Solution.* The hash summarizes the global layout of a downscaled image; cropping shifts and rescales the content so the comparisons between regions change. Learned embeddings trained with crop augmentations, or local feature matching, are robust to crops.

**Exercise 85.5.** Into how many blocks must a 64-bit hash be split for multi-index hashing with threshold 5, and why?

*Solution.* Six. Two hashes within distance 5 differ in at most five bits, which can touch at most five of six disjoint blocks, so at least one block is identical and an exact lookup on it finds the match.

**Exercise 85.6.** An event lasts 3 seconds; frames are sampled every 2 seconds and the classifier's per-frame recall is 0.6. What is the detection probability?

*Solution.* Let $D$ be the visible duration and $\Delta$ the interval between samples. If the event starts at a phase uniform within one sampling interval, $D=1.5\Delta$ covers one or two sampled frames, each with probability one half. With per-visible-frame miss probability $0.4$ and independent misses conditional on the number of frames, the chance of at least one detection is $1-(0.5\cdot0.4+0.5\cdot0.4^2)=0.72$. If misses are perfectly correlated across visible frames with the same marginal probability, the second frame gives no extra chance and the event detection probability is $0.6$. Persistent occlusion can make the independence estimate optimistic.

## Fundamentals and follow-up

### Video frame selection

**Fundamentals.** A stream runs at 30 frames per second. The system analyzes every fifth frame. How many frames per second does it analyze?

**Follow-up.** A short event can appear for two consecutive frames only. Explain the risk of periodic subsampling and design a measurement for an adaptive policy.

### Worked solutions

**Fundamentals.** It analyzes $30/5=6$ frames per second in steady state.

**Follow-up.** A periodic stride of five can skip both event frames depending on their starting phase. Evaluate event-level recall across annotated durations and phases at matched compute, along with time-to-detection. Compare periodic sampling with a lightweight trigger that requests denser analysis around candidate activity.

## Further reading

Andrew Zhai et al., "Visual discovery at Pinterest" (WWW 2017), and Yushi Jing et al., "Visual search at Pinterest" (KDD 2015). Alec Radford et al., "Learning transferable visual models from natural language supervision" (CLIP, ICML 2021). Tsung-Yi Lin et al., "Microsoft COCO: common objects in context" (ECCV 2014), defines COCO detection metrics. Ed Pizzi et al., "A self-supervised descriptor for image copy detection" (CVPR 2022). Yiheng Xu et al., "LayoutLM" (KDD 2020). Gedas Bertasius, Heng Wang and Lorenzo Torresani, "Is space-time attention all you need for video understanding?" (ICML 2021). Sami Abu-El-Haija et al., "YouTube-8M: a large-scale video classification benchmark" (2016). Chapters 14, 50 and 51 develop the vision models. Mohammad Norouzi, Ali Punjani and David Fleet, "Fast search in Hamming space with multi-index hashing" (CVPR 2012). Nikhila Ravi et al., "SAM 2: segment anything in images and videos" (2024).

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D05: MIT 6.5940 TinyML and Efficient Deep Learning Computing, Fall 2024 slides](source:D05).
