# Multimodal learning and sensor fusion

An image search system can use a photograph and its caption to learn what the words “red kayak” look like. A robot can use two sensors to estimate the distance to the same wall. Both systems learn from more than one kind of input, but they have different needs. For search, the image and text must be comparable even when only one is available at query time. For distance estimation, the sensors are present together and their measurements have to agree in time and space. We will work through an example of each.

## Contrastive image-text pretraining

### Why image-text pairs supervise so well

Labelled datasets name a fixed set of classes. Captions on the web describe images in open vocabulary: objects, attributes, actions, styles, text in the image, and context, for billions of images, at no labelling cost. Using captions as supervision teaches representations aligned with language, so new concepts can be expressed by writing them down. The noise is substantial: many captions are unrelated to their images ("Latest travel deals for spring"), duplicated, or partial, which makes data filtering part of the objective in practice.

### The dual-encoder model and the symmetric loss

CLIP (Radford et al., 2021) trains an image encoder $f_I$ (a ViT or ResNet) and a text encoder $f_T$ (a Transformer) with linear projections into a shared $d$-dimensional space. For a batch of $N$ image-text pairs, let $u_i=f_I(x_i)/\Vert f_I(x_i)\Vert$ and $w_j=f_T(t_j)/\Vert f_T(t_j)\Vert$, and form the similarity matrix

```math
S_{ij}=\frac{u_i^\top w_j}{\tau},
```

with a learned temperature $\tau$ (parameterized as $\exp(\cdot)$ of a learned scalar, initialized to 0.07, and clamped so that $1/\tau\le100$). The matched pairs lie on the diagonal. The loss averages two cross-entropies, one over each row (image to text) and one over each column (text to image):

```math
\mathcal{L}=\frac12\Big[\frac1N\sum_i-\log\frac{e^{S_{ii}}}{\sum_je^{S_{ij}}}+\frac1N\sum_j-\log\frac{e^{S_{jj}}}{\sum_ie^{S_{ij}}}\Big].
```

A row of $S$ asks which caption goes with a fixed image. A column asks which image goes with a fixed caption. Let $R_{ij}=\exp(S_{ij})/\sum_k\exp(S_{ik})$ be the row probability and $C_{ij}=\exp(S_{ij})/\sum_k\exp(S_{kj})$ be the column probability at the same entry. The matched pair at $(i,i)$ is the correct class for both questions.

In the row term, entry $S_{ij}$ contributes to $\log \sum_k\exp(S_{ik})$ with derivative $R_{ij}$. It also appears with coefficient $-1$ in the target term when $i=j$. The corresponding column derivatives are $C_{ij}$ and $-1$ when $i=j$. Averaging both tasks over the batch gives

```math
\frac{\partial\mathcal L}{\partial S_{ij}}
=\frac{R_{ij}+C_{ij}-2\mathbf1[i=j]}{2N}.
```

Now hold the text vectors fixed and differentiate $S_{ij}=u_i^\top w_j/\tau$ with respect to the normalized image vector $u_i$. Its gradient is $w_j/\tau$. Thus

```math
\nabla_{u_i}\mathcal L
=\frac{1}{2N\tau}\left[\sum_j(R_{ij}+C_{ij})w_j-2w_i\right].
```

The row part compares the image to different captions. The column part also measures how often the image competes with the correct image for other captions. In code, the normalized vector sits inside the computation graph. Backpropagation continues through the division by its norm and into the image encoder.

**Quick exercise.** Suppose a batch has two different pairs and every logit in $S$ is initially zero. What are the loss and the four logit gradients?

**Solution.** Each row and column assigns probability $1/2$ to its target, so their average loss is $\log 2$. With $N=2$, the two diagonal logit gradients are $(1/2+1/2-2)/4=-1/4$. The off-diagonal gradients are $(1/2+1/2)/4=1/4$. A gradient step that could move each logit independently would raise the matched scores and lower the mismatched scores. The encoder parameters in the real model couple those moves.

**Learned temperature.** A fixed temperature must be tuned; learning it lets the model sharpen the softmax as its embeddings become more discriminative. Early in training, when embeddings are poor, a high temperature spreads gradient over many negatives; later, a low one focuses on hard negatives. The clamp prevents the temperature from collapsing to a value that makes logits overflow.

**Large batches.** CLIP used a batch of 32,768, giving 32,767 negatives per example and a hard discrimination task. Larger batches tighten the contrastive bound and present rarer confusable pairs, but they also increase false negatives and make the similarity matrix and communication costly. SigLIP (Zhai et al., 2023) replaces the softmax with independent sigmoid losses on every pair, $-\log\sigma\big(y_{ij}(S_{ij}+b)\big)$ with $y_{ij}=\pm1$, which removes the need for a global normalization over the batch, decouples batch size from the loss definition, and works well at smaller batch sizes.

### Zero-shot classification

To classify an image among $K$ classes without training on them, embed a text prompt for each class, such as "a photo of a {class}.", obtaining $w_1,\ldots,w_K$, and predict $\arg\max_ku^\top w_k$. The text encoder generates the weights of a linear classifier: CLIP is a dynamic linear classifier whose rows are written in language. Zero-shot CLIP matched a supervised ResNet-50 on ImageNet without using any ImageNet training labels and was far more robust to distribution shifts such as sketches and renditions.

**Prompt engineering and ensembling.** Accuracy depends on the prompt: "a photo of a {class}" outperforms the bare class name, and domain-specific templates help ("a satellite photo of {class}"). Averaging the normalized text embeddings of many templates per class (prompt ensembling) reduces the variance of the class prototype and typically improves accuracy by a few points, because no single phrasing is consistently best and averaging cancels template-specific noise. Text embeddings of the class set can be cached; changing the class set requires only recomputing them, which makes open-vocabulary classification cheap.

**Calibration and class-set dependence.** Zero-shot probabilities depend on the candidate set, since the softmax normalizes over whatever classes are offered: adding a distractor class changes every probability. Classes with frequent names in the pretraining data receive higher prior similarity (frequency bias), and polysemous names cause errors ("crane" the bird versus the machine). Hierarchical labels interact with the text encoder's semantics, so "dog" and "golden retriever" are not mutually exclusive classes to the model. Zero-shot prototypes are not optimal for a specific dataset; few-shot adaptation helps, through a linear probe on image features (initialized from the text prototypes), prompt tuning (learning continuous prompt tokens, CoOp), or lightweight adapters. Full fine-tuning risks destroying the robustness of the pretrained features (catastrophic forgetting); interpolating fine-tuned and pretrained weights (WiSE-FT) recovers much of it.

### What contrastive alignment learns and misses

The contrastive objective keeps information that helps match images with their captions, and discards what captions do not mention. Language thereby determines which visual variations the image encoder becomes invariant to: if captions rarely mention object counts, spatial relations, or exact colours, the representation tends not to encode them reliably. CLIP-style models struggle with compositional distinctions such as "a red cube on a blue sphere" versus "a blue cube on a red sphere", because bag-of-concepts features suffice to match most real captions. Text encoders trained contrastively also often ignore word order. Dense prediction tasks (segmentation, detection) suffer because the global image embedding aligns with the caption as a whole rather than with regions; patch-text alignment objectives and region-level training address this.

**The modality gap.** Image and text embeddings of trained CLIP models occupy separate regions (cones) of the shared sphere; matched pairs are closer to each other than to mismatched ones, but a large constant offset separates the modalities (Liang et al., 2022). It arises partly from initialization (each encoder's random outputs occupy a narrow cone) and is preserved by the contrastive loss at low temperature. It matters when mixing modalities, for example retrieving images with an image query among captions, and when composing embeddings arithmetically.

**Shared versus private information.** Alignment captures what modalities share. Information private to one modality (texture details absent from captions, prosody absent from transcripts) is not rewarded and may be lost, although the encoder backbone often retains some of it. Multimodal pretraining can therefore hurt fine-grained single-modality tasks relative to unimodal self-supervision, which is why some systems combine contrastive alignment with image-only objectives.

### Data

Data quality dominates. CLIP was trained on 400 million pairs gathered by querying for a broad vocabulary of concepts and balancing. Open reproductions (LAION, DataComp) showed that filtering by an existing model's image-text similarity, deduplication, and balancing concepts improve results more than raw scale; DataComp framed data curation itself as the research object. Duplicates inflate the influence of some examples and make in-batch false negatives likely. Re-captioning images with a captioning model to produce longer, more accurate descriptions improves alignment, at the risk of inheriting the captioner's biases.

### Distributed implementation

For a global batch of $N$ pairs across $P$ devices, each device encodes its $N/P$ images and texts, all-gathers the normalized embeddings, and computes the loss for its local rows (images) against all texts and its local columns (texts) against all images. The gradient must flow into the gathered embeddings; the standard approach computes the local rows' and columns' losses, whose gradients with respect to other devices' embeddings are returned by the backward of a differentiable all-gather (a reduce-scatter), or equivalently relies on each device computing the gradient for its own embeddings from all terms where they appear. The full $N\times N$ similarity matrix is never needed on one device: each holds an $(N/P)\times N$ block, $N^2/P$ entries, and the positive for local row $i$ sits at global column offset $(\text{rank}\cdot N/P)+i$, a classic indexing bug when wrong. For very large batches, the softmax denominators can be computed over candidate shards with a running log-sum-exp, and communication of embeddings (a few kilobytes per example) is small compared with encoder compute. Because the loss is a mean over the global batch, data-parallel gradient averaging must not divide by the number of devices twice.

## Beyond dual encoders

### Dual encoders, cross-encoders, and late interaction

A dual encoder embeds each modality independently, so the embeddings of a whole collection can be precomputed and indexed, and retrieval reduces to nearest-neighbour search: millions of candidates in milliseconds (Chapter 34). Its expressive power is limited: the match score is a single inner product, so the model must compress everything relevant about an image into one vector before seeing the query. A cross-encoder processes the image and text together, with attention between them, and outputs a match score; it can check fine-grained correspondences ("the man on the left holds a red umbrella"), but every query-candidate pair requires a full forward pass, so it is used to rerank a shortlist produced by the dual encoder. Late interaction (ColBERT-style) keeps a vector per token or patch and scores with $\sum_i\max_jq_i^\top d_j$, a middle ground in cost and expressivity. Cross-encoders can be distilled into dual encoders by training the dual encoder to match their scores.

### Fusion models and cross-attention

Tasks such as visual question answering, captioning, and grounded dialogue require joint reasoning. Fusion architectures let one modality's tokens attend to another's. Single-stream models concatenate image patches and text tokens into one Transformer sequence; dual-stream models keep separate streams connected by cross-attention layers. Cross-attention helps compositional reasoning because each word can attend to the specific regions it refers to, rather than matching a global summary.

### Generative vision-language models

Modern vision-language models connect a pretrained image encoder to a pretrained language model. LLaVA-style models project each patch embedding of a CLIP or SigLIP encoder through an MLP into the language model's token embedding space and prepend these "visual tokens" to the text; the language model then attends to them as it would to words. Flamingo inserts gated cross-attention layers into a frozen language model, attending to visual features compressed by a Perceiver resampler (Chapter 21); BLIP-2's Q-Former uses learned queries to extract a fixed number of visual tokens. Training typically proceeds in stages: align the connector on image-caption pairs with the encoders frozen, then instruction-tune on multimodal conversations with the language model partly or fully trainable. High-resolution images produce many visual tokens (a $336\times336$ image in $14\times14$ patches gives 576), so tiling strategies, token compression, and native-resolution encoders trade detail against context length. Natively multimodal models instead tokenize images (and audio) into discrete or continuous tokens and train one Transformer on interleaved sequences from the start, generating images as well as text.

**Contrastive versus generative objectives.** A captioning (generative) objective must account for every word of a caption, including grammar and details a contrastive objective can ignore, and it gives dense token-level supervision; but it spends capacity modelling language and can ignore visual detail not needed to predict typical captions. CoCa combines both, with a contrastive loss on unimodal embeddings and a captioning loss through a cross-attending decoder.

### Spurious correlations and shortcuts

Multimodal models can exploit one modality while ignoring another. A visual question answering model can answer "what colour is the banana?" with "yellow" without looking at the image, because language priors suffice; balanced datasets with counterfactual pairs (same question, different images, different answers) expose this. Always evaluate unimodal baselines: if a text-only model matches the multimodal one, the benchmark does not test fusion.

### Other modality pairs

The same contrastive recipe aligns video with text (with temporal pooling of frame features and a temporal dimension in the encoder), audio with text (CLAP), and more than two modalities, where one modality can serve as a hub: ImageBind aligns six modalities by pairing each with images, so audio and text become aligned through the shared image space ("image as interlingua") even without audio-text pairs. Multilingual text encoders aligned to the same image space yield cross-lingual retrieval, since captions in different languages describing the same image are pulled to the same point.

## Sensor fusion

Robots, autonomous vehicles, and many scientific and medical systems fuse heterogeneous sensors rather than web-scale pairs. The design questions differ.

### Where to fuse

Early fusion combines raw or low-level features, for example projecting lidar points into the camera image and stacking depth as an extra channel. It lets the network exploit fine-grained cross-modal correlations, but requires precise calibration and synchronization, handles missing sensors poorly, and forces modalities with very different structure into one representation. Late fusion runs a separate model per modality and combines their outputs (averaging predictions, voting, or combining detections). It is modular, robust to a missing sensor, and simple to train, but cannot exploit low-level interactions. Intermediate fusion combines learned features at one or more middle layers, by concatenation, attention, or a shared spatial representation; bird's-eye-view (BEV) fusion in autonomous driving lifts camera features into a top-down grid using predicted depth and combines them with lidar features in the same grid, giving a geometry-aware common frame (Chapter 51). Most high-performing systems use intermediate fusion with attention.

### Missing and unreliable modalities

A camera can be occluded, a microphone can be muted, and metadata can be missing. A model trained only on complete inputs may rely almost entirely on a modality that is easy to use during training. Modality dropout deliberately removes input channels from some training examples. The model learns how to use the remaining channels and can receive an explicit flag for missing data. At evaluation time, remove one channel at a time and separately test corrupted but present channels. Those cases give the model different information.

**Worked example of reliability weighting.** Two sensors measure a fixed scalar distance $m$. Let their readings be $Y_1=m+E_1$ and $Y_2=m+E_2$, with independent, zero-mean errors and known variances $v_1,v_2>0$. An estimate $\hat m=wY_1+(1-w)Y_2$ is unbiased because the coefficients sum to one. Its variance is $w^2v_1+(1-w)^2v_2$. Independence makes the covariance term vanish. Differentiate with respect to $w$ to obtain $2wv_1-2(1-w)v_2$. Setting this to zero gives

```math
w=\frac{v_2}{v_1+v_2}
 =\frac{1/v_1}{1/v_1+1/v_2}.
```

The second derivative $2(v_1+v_2)>0$ confirms the minimum. The coefficient on each sensor is proportional to the inverse of its own error variance. Suppose the first sensor reads $10$ m with variance $1\thinspace\mathrm{m}^2$, and the second reads $12$ m with variance $4\thinspace\mathrm{m}^2$. The fused estimate is $0.8\cdot10+0.2\cdot12=10.4$ m and its variance is $0.8^2\cdot1+0.2^2\cdot4=0.8\thinspace\mathrm{m}^2$. This argument works for minimum-variance linear unbiased fusion even if the errors are not Gaussian. With independent Gaussian errors it also gives the maximum-likelihood estimate. If the sensors share the same calibration error, their errors may be correlated. The variance then includes $2w(1-w)\mathop{\mathrm{Cov}}\nolimits (E_1,E_2)$, so the weights above may no longer be optimal.

### Synchronization and calibration

Streams arrive at different rates (cameras at 30 Hz, lidar at 10 Hz, inertial sensors at hundreds of Hz) with latencies and clock drift. Fusion requires aligning them in time, by interpolation, by nearest-timestamp matching with motion compensation, or by learned temporal attention over windows, and in space, through extrinsic calibration between sensors. Misalignment of tens of milliseconds at highway speed shifts objects by a metre. Calibration drift over time silently degrades early-fusion models, which is one argument for late or attention-based fusion that tolerates small misalignments.

An interview about serving an image–text retriever also needs a budget for the online path. Suppose the query encoder takes 12 ms, approximate nearest-neighbor search takes 6 ms, and a cross-encoder that reranks the candidates takes 15 ms. Add these serial stages to get 33 ms before overhead. Shrinking the rerank set can reduce its time. Candidate recall answers whether a relevant item is present in that set at all, so check it before interpreting the final ranked score. Caching a predetermined set of text queries saves work for those queries. It has no effect on a new photograph that still requires the image encoder.

### Match sensor times before fusing

Suppose a camera produces one frame every 100 milliseconds and a joint sensor produces one measurement every 10 milliseconds. At decision time 119 ms, available camera timestamps are 0 and 100 ms. The newest joint sample is at 110 ms. Attaching both newest records without their times pairs measurements taken 10 ms apart. To obtain the joint reading at the exposure, find the joint timestamp 100 ms, or interpolate between two available readings that bracket the exposure. With samples only at 90 and 110 ms and joint angles 9 and 11 degrees, linear interpolation gives 10 degrees at 100 ms.

For a stream without an exact match, binary-search the sorted timestamps to find the insertion point. In nearest-neighbor matching, the answer can only be the immediately preceding or following timestamp. In causal matching for a decision, exclude any measurement whose actual arrival time is after the decision. Set a maximum tolerated age. If the camera frame is 120 ms old and the budget is 80 ms, give the fusion layer a missing-camera flag and evaluate the fallback on held-out examples with the same kind of outage. A zero-valued camera feature is ambiguous unless the mask says the camera was absent.

### Evaluation

Report unimodal baselines alongside the fused model, ablations removing each modality, robustness to missing and corrupted inputs, and calibration of the fused prediction. A fusion model that outperforms each unimodal model on average can still be worse in the conditions that matter most (night, rain, sensor failure), so slice-based evaluation is essential (Chapter 11).

## Mechanisms in depth: temperature, bias, invariances and fusion rules

The contrastive and fusion recipes above contain several quantities that are easy to state and easy to get wrong: what the learned temperature optimizes, how SigLIP's bias should be initialized, why the modality gap survives training, how much prompt ensembling can help, and when combining sensor predictions double-counts evidence. This section derives each.

### What the learned temperature is optimizing

Write the image-to-text loss for one row with cosine similarities $c_j=u_i^\top w_j$ and inverse temperature $\kappa=1/\tau$: $\ell=-\kappa c_i+\log\sum_je^{\kappa c_j}$. Its derivative with respect to $\kappa$ is

```math
\frac{\partial\ell}{\partial\kappa}=\mathbb E_{j\sim p}[c_j]-c_i,
```

the softmax-weighted average similarity minus the positive similarity. A negative derivative pushes $\kappa$ up and sharpens that row. A positive derivative pushes it down. For example, take a positive similarity of $0.4$ and negative similarities of $0.9$ and $-0.5$. At $\kappa=0$ the weights are uniform, so the derivative is $(0.4+0.9-0.5)/3-0.4\approx-0.133$. At $\kappa=10$ the incorrect candidate with score $0.9$ gets nearly all the weight, and the derivative is about $0.497$. A row can have some useful separation and still penalize further sharpening. When the positive strictly exceeds every negative, the row loss approaches zero as $\kappa$ grows, even with fixed embeddings. CLIP caps this scale. The full training derivative averages contributions from rows and columns, which can disagree about where that scale should settle.

### Initializing SigLIP's bias from the positive rate

Suppose the binary pair loss weights all $N^2$ pairs equally and exactly the $N$ diagonal pairs are positive. In a constant-logit approximation at initialization, take $\kappa c_{ij}=0$ so every predicted probability is $\sigma(b)$. If $\pi$ is the positive fraction, the derivative of the average binary cross-entropy with respect to $b$ is $\sigma(b)-\pi$. Setting it to zero at $\pi=1/N$ gives

```math
b^\ast=\log\frac{1/N}{1-1/N}=-\log(N-1).
```

For $N=32{,}768$ this is about $-10.4$, consistent with the published initialization of $b=-10$ together with $\kappa=10$. Starting at $b=0$ instead makes the initial loss dominated by the $N^2-N$ negatives, each contributing about $\log2$, and the first updates spend their effort pushing all similarities down rather than learning which pairs match. This is the same prior-matching argument as initializing a classifier's output bias to the log-odds of a rare class (Chapter 11). The pair loss has no global softmax denominator, so its values can be added over blocks of pairs. Cross-device negatives still require exchanging representations or computing their pair scores where both representations are available. For example, if eight devices each use 32 pairs and only local negatives, the positive fraction in the compared pairs is $1/32$. With all cross-device pairs it is $1/256$. Their constant-logit initial biases are therefore $-\log31$ and $-\log255$, respectively.

### The contrastive loss is blind to some geometry

The softmax over a row is unchanged when the same constant is added to every logit in that row. Rotating all image embeddings and all text embeddings by the same orthogonal matrix leaves every similarity unchanged, so the loss cannot identify an absolute orientation. More relevant to the modality gap: if every text embedding is shifted by a common vector $a$ (setting renormalization aside for the moment), the image-to-text logits of row $i$ all change by $\kappa u_i^\top a$, a constant within that row, so the image-to-text term exerts no pressure on the offset. The text-to-image term does see it, because $u_i^\top a$ differs across the images in a column, but only through the variation of $u_i^\top a$, which is small when the image embeddings are concentrated in a narrow cone. With unit normalization the argument is approximate rather than exact, but it explains why an offset created at initialization, where each randomly initialized encoder maps inputs into its own narrow cone, receives weak corrective gradient and persists (Liang et al., 2022). The practical consequence is that comparing an image embedding directly with a text embedding is well calibrated only relative to other embeddings of the same modality; mixing modalities in one index, or using a text embedding as a substitute for an image embedding, needs the gap to be measured or corrected first.

### How much prompt ensembling can help

Suppose each prompt template $t$ produces a class embedding $w_k+\varepsilon_{k,t}$, with template-specific noise of covariance $\sigma^2I/d$ around a true class direction $w_k$. Averaging $m$ templates reduces the noise covariance to $\sigma^2I/(md)$, so the expected squared distance between the ensemble prototype and $w_k$ falls by a factor of $m$. The reduction applies only to the variation that differs between templates. A bias shared by all templates, for example the frequency bias of a class name or the wrong sense of a polysemous word, is not averaged away. This is why ensembling helps by a few points and then saturates, while rewriting class names or adding disambiguating descriptions can help more for specific classes. The mean of normalized embeddings is then renormalized; for embeddings concentrated on a small region of the sphere, this is close to the spherical mean.

### Late fusion is a product of experts only under conditional independence

Two sensors $a$ and $b$ each provide a classifier, $p(y\mid a)$ and $p(y\mid b)$. If the observations are conditionally independent given the label, $p(a,b\mid y)=p(a\mid y)p(b\mid y)$, Bayes' rule gives

```math
p(y\mid a,b)\propto\frac{p(y\mid a)\thinspace p(y\mid b)}{p(y)}.
```

With a uniform prior over two classes and each sensor reporting probability $0.8$ for class 1, the fused probability is $0.64/(0.64+0.04)\approx0.94$: agreement between independent sensors is strong evidence. If the two sensors are in fact the same camera processed by two models, their errors are correlated, and the product counts the same evidence twice, producing overconfident fused predictions. The correct fusion of perfectly redundant sources is to use one of them, $0.8$. Real sensors lie between these extremes, which is why learned fusion with calibration on held-out data is safer than a fixed product rule, and why reported fused probabilities must be checked for calibration (Chapter 11).

For continuous estimates with independent Gaussian errors, the same principle gives inverse-variance weighting. Two range estimates with variances $\sigma_1^2$ and $\sigma_2^2$ combine to

```math
\hat x=\frac{\hat x_1/\sigma_1^2+\hat x_2/\sigma_2^2}{1/\sigma_1^2+1/\sigma_2^2},\qquad
\sigma^2=\Big(\frac1{\sigma_1^2}+\frac1{\sigma_2^2}\Big)^{-1}.
```

A lidar range with standard deviation 5 cm and a stereo-camera range with standard deviation 20 cm fuse to a standard deviation of about 4.9 cm: the camera adds little to a much more precise sensor, but it provides a fallback when the lidar fails. The Kalman filter's update step is this formula applied to a prediction and a measurement. A sensor whose variance is underestimated, for example a camera in rain whose model still reports daytime confidence, receives too much weight; estimating variance per condition, or learning it as an output, is part of the fusion design, not a detail.

### A worked investigation: a vision-language model hallucinates objects

A LLaVA-style assistant describes a kitchen photograph and mentions a toaster that is not present. The interviewer asks how to diagnose and reduce such errors.

Start by separating language priors from visual evidence. Ask the same question with the image removed or replaced by a blank or unrelated image; if the model still mentions toasters in kitchens, the answer is driven by co-occurrence statistics learned from text and captions. Next, probe the visual encoder: a linear classifier or retrieval test on the frozen image features shows whether "toaster present" is decodable from them; if it is not, the encoder lacks the information, often because of low input resolution or a small number of visual tokens. If the information is present but unused, the projection or the language model's attention to visual tokens is at fault, which attention or ablation studies over the visual tokens can test.

The interventions follow from the diagnosis. Training data with negative and counterfactual examples (questions about absent objects with "no" answers) reduce reliance on priors; higher-resolution tiling of the image adds visual detail; evaluation with object-presence benchmarks such as POPE measures the rate of false mentions directly rather than through caption similarity metrics, which reward plausible but unfaithful descriptions. The decision criterion should be the false-mention rate on images where the object is absent but contextually likely, because that slice isolates the failure.

### Executable multimodal checks

```python
# Multimodal derivation checks: temperature gradient, SigLIP bias, invariances, fusion rules.
def multimodal_derivation_checks():
    import numpy as np
    rng = np.random.default_rng(0)
    c = np.array([.6, .2, .1, -.1]); kappa = 10.
    loss = lambda k: -k * c[0] + np.log(np.exp(k * c).sum())
    p = np.exp(kappa * c) / np.exp(kappa * c).sum()
    numeric = (loss(kappa + 1e-6) - loss(kappa - 1e-6)) / 2e-6
    assert np.isclose(numeric, p @ c - c[0]) and numeric < 0
    N = 32768
    b = -np.log(N - 1)
    assert np.isclose(1 / (1 + np.exp(-b)), 1 / N) and -10.5 < b < -10.3
    U = rng.normal(size=(5, 8)); W = rng.normal(size=(5, 8))
    R = np.linalg.qr(rng.normal(size=(8, 8)))[0]
    assert np.allclose(U @ W.T, (U @ R) @ (W @ R).T)
    a = rng.normal(size=8)
    def row_loss(U, W):
        S = U @ W.T; S -= S.max(1, keepdims=True)
        return -np.mean(np.diag(S) - np.log(np.exp(S).sum(1)))
    assert np.isclose(row_loss(U, W), row_loss(U, W + a))        # image-to-text term ignores a text offset
    col = lambda U, W: row_loss(W, U)
    assert not np.isclose(col(U, W), col(U, W + a))              # the other direction does not
    m, d, sigma = 16, 512, 1.
    noise = rng.normal(scale=sigma / np.sqrt(d), size=(2000, m, d))
    single = (noise[:, 0]**2).sum(1).mean(); ens = (noise.mean(1)**2).sum(1).mean()
    assert abs(single / ens - m) < .5
    fused = .8 * .8 / (.8 * .8 + .2 * .2)
    assert np.isclose(fused, .64 / .68)
    s1, s2 = .05, .20
    assert np.isclose(np.sqrt(1 / (1 / s1**2 + 1 / s2**2)), .0485, atol=1e-4)
    print('Multimodal: dlog-loss/dkappa', numeric, 'SigLIP bias', b, 'ensemble variance ratio', single / ens,
          'fused probability', fused)
multimodal_derivation_checks()
```

The invariance checks are exact; the ensemble check is a Monte Carlo estimate of a ratio whose exact value is $m$ under the stated isotropic-noise model.

## Theory in depth: what alignment learns, how data are balanced, why joint training fails, and how to fuse

The sections above describe the models and the recipes. Expert interviews for multimodal roles probe what the objectives provably recover, how the data distribution is designed, why multimodal models often fail to use all their inputs, which kinds of cross-modal information an architecture can and cannot capture, and how to fuse estimates whose errors are not independent. Each is derived here, with a laboratory where a CPU can test it. The section ends with the architecture arithmetic of vision-language models and the 2024–2025 unified models.

### What a contrastive image–text model learns

**The optimal logits.** Pointwise mutual information, written $\mathrm{PMI}(x,y)=\log[p(x,y)/(p(x)p(y))]$, compares how often an image and text co-occur with how often they would meet if drawn independently. Consider many negatives sampled independently from $p(y)$. The image-to-text population objective asks the normalized model distribution $`\mathrm{softmax}_y(\ell(x,y)+\log p(y))`$ to match $p(y\mid x)$. The $\log p(y)$ term accounts for candidate frequencies. Choose $\ell(x,y)=\log[p(y\mid x)/p(y)]+c(x)$. Multiplying its exponential by $p(y)$ gives $e^{c(x)}p(y\mid x)$, and the denominator cancels $e^{c(x)}$. So any row constant $c(x)$ achieves the same one-way optimum. The text-to-image direction similarly permits a constant $d(y)$ in each column. When one shared, unrestricted score table optimizes both directions and the joint probabilities are strictly positive, every cell requires $c(x)=d(y)$. Only one global offset is free.

In the sigmoid objective, give a positive pair weight $p(x,y)$ and a negative pair weight $(N-1)p(x)p(y)$, where $N-1$ is the number of independent negatives per positive. The optimal sigmoid probability is the positive weight divided by the sum of the two weights. Its odds are the positive weight divided by the negative weight. Taking the log of those odds gives

```math
\ell^\ast(x,y)=\mathrm{PMI}(x,y)-\log(N-1).
```

The offset is fixed for this population objective, which explains the batch-size term in the bias initialization. The lab tests the one-way row invariance and the sigmoid solution.

```python
# Optimal logits of the sigmoid and softmax image-text losses on a discrete joint distribution.
def optimal_logit_checks():
    import numpy as np
    from scipy.optimize import minimize, minimize_scalar
    rng = np.random.default_rng(2602)
    P = rng.dirichlet(np.ones(36) * 2.0).reshape(6, 6); px, py = P.sum(1), P.sum(0)
    pmi = np.log(P / np.outer(px, py))
    for N in (16, 1024):                                       # batch size: one positive and N - 1 negatives per anchor
        # per pair, minimise p(x,y)(-log sig(l)) + (N-1) p(x)p(y)(-log sig(-l)); the sum separates over pairs
        a, b = P.ravel(), (N - 1) * np.outer(px, py).ravel()
        l_opt = np.array([minimize_scalar(lambda l: ai * np.logaddexp(0, -l) + bi * np.logaddexp(0, l), bounds=(-30, 30), method='bounded',
                                          options={'xatol': 1e-10}).x for ai, bi in zip(a, b)]).reshape(6, 6)
        print(f"sigmoid loss, batch {N:5d}: max |optimal logit - (PMI - log(N-1))| = {np.abs(l_opt - (pmi - np.log(N - 1))).max():.1e}")
        assert np.abs(l_opt - (pmi - np.log(N - 1))).max() < 1e-3
    # Softmax over candidates y for each x, many negatives from p(y): the population loss is the cross-entropy of
    # softmax_y(l(x, y) + log p(y)) against p(y | x), minimised when l = PMI + c(x): any per-row constant is free.
    def ce(lflat):
        l = lflat.reshape(6, 6); z = l + np.log(py)[None]
        return -(P * (z - np.log(np.exp(z).sum(1, keepdims=True)))).sum()
    l_soft = minimize(ce, rng.normal(size=36), method='BFGS', options={'gtol': 1e-10}).x.reshape(6, 6)
    resid = l_soft - pmi; row_spread = (resid.max(1) - resid.min(1)).max()
    print(f"softmax loss: optimal logits equal PMI up to a per-row constant (largest within-row spread of the residual {row_spread:.1e}; "
          f"row constants {np.round(resid.mean(1), 2).tolist()})")
    assert row_spread < 1e-3
optimal_logit_checks()
```

**The linear case: contrastive learning is canonical correlation analysis.** Take linear encoders $f(x)=Wx$ and $g(y)=Vy$ with $k$ output dimensions and the spectral contrastive loss of HaoChen et al. (Chapter 25), $\mathcal L=-2\mathbb E[f(x)^\top g(y)]+\mathbb E_{x\perp y'}[(f(x)^\top g(y'))^2]$, where $x$ and $y'$ are drawn independently. With centred data, covariances $\Sigma_{xx},\Sigma_{yy}$ and cross-covariance $\Sigma_{xy}$, and the bilinear critic $M=W^\top V$,

```math
\mathcal L(M)=-2\thinspace\mathrm{tr}(M^\top\Sigma_{xy})+\mathrm{tr}(M\Sigma_{yy}M^\top\Sigma_{xx}).
```

Substituting $M=\Sigma_{xx}^{-1/2}\tilde M\Sigma_{yy}^{-1/2}$ turns this into $\Vert\tilde M\Vert_F^2-2\thinspace\mathrm{tr}(\tilde M^\top C)=\Vert\tilde M-C\Vert_F^2-\Vert C\Vert_F^2$ with $C=\Sigma_{xx}^{-1/2}\Sigma_{xy}\Sigma_{yy}^{-1/2}$, the whitened cross-covariance. Under the rank constraint $\mathrm{rank}\thinspace\tilde M\le k$, the Eckart–Young theorem gives $\tilde M$ as the truncated singular-value decomposition of $C$, whose singular values are the canonical correlations. The minimiser is rank-$`k`$ canonical correlation analysis: the encoders keep the directions in which the two modalities are most correlated, regardless of how much variance each modality has elsewhere. Nakada et al. (2023) give a related analysis of the CLIP loss with linear encoders as a singular-value decomposition of a contrastive cross-covariance; the softmax loss is not exactly the spectral loss, so this is the clean case, not a theorem about CLIP.

The laboratory builds paired data with three shared factors and two private, high-variance factors per modality. The spectral loss trained by gradient descent recovers the CCA critic to a relative error of 0.019; a three-dimensional embedding from rank-3 CCA, from the spectral loss, or from symmetric InfoNCE trained on minibatches explains 98 percent of the shared factors' variance and essentially none of the private factors' (at most 0.4 percent), while the top three principal components of the image modality alone explain 36 percent of the shared and 96 percent of the private factors. This is the quantitative form of the earlier statement that alignment keeps what the modalities share and discards what is private.

**Identifiability.** Daunhawer et al. (2023) extend the identifiability results for contrastive learning (Chapter 25) to two modalities generated from a shared content block and modality-specific blocks by different nonlinear maps: under their assumptions, the contrastive objective recovers the shared content block up to an invertible transformation, and discards the modality-specific factors. The guarantee concerns the block, not individual factors within it, and it assumes the pairs are true views of the same content; noisy web captions violate it, which is one reason data curation matters as much as the objective.

```python
# What a linear dual encoder learns: the spectral contrastive loss is solved by CCA; InfoNCE finds the shared subspace, PCA does not.
def linear_clip_checks():
    import numpy as np, torch
    rng = np.random.default_rng(2601); g = torch.Generator().manual_seed(2601)
    n, k, dx, dy = 20000, 3, 12, 10
    s = rng.normal(size=(n, k)) * np.sqrt([3.0, 2.0, 1.0])            # shared content
    px, py = 4.0 * rng.normal(size=(n, 2)), 4.0 * rng.normal(size=(n, 2))   # private, high-variance factors
    A, B = rng.normal(size=(dx, k)), rng.normal(size=(dy, k)); Pa, Pb = rng.normal(size=(dx, 2)), rng.normal(size=(dy, 2))
    X = s @ A.T + px @ Pa.T + 0.5 * rng.normal(size=(n, dx)); Y = s @ B.T + py @ Pb.T + 0.5 * rng.normal(size=(n, dy))
    X -= X.mean(0); Y -= Y.mean(0)
    Sxx, Syy, Sxy = X.T @ X / n, Y.T @ Y / n, X.T @ Y / n
    def inv_sqrt(S): w, U = np.linalg.eigh(S); return U @ np.diag(w ** -0.5) @ U.T
    Ux, sv, Vt = np.linalg.svd(inv_sqrt(Sxx) @ Sxy @ inv_sqrt(Syy))
    W_cca = (inv_sqrt(Sxx) @ Ux[:, :k]).T                            # rank-k CCA projection of x (rows)
    def r2(Wm, F):                                                   # fraction of the variance of factors F explained by X W^T
        E = X @ Wm.T; coef = np.linalg.lstsq(E, F, rcond=None)[0]; return 1 - ((F - E @ coef) ** 2).sum() / (F ** 2).sum()
    # (a) the spectral contrastive loss -2 E[f(x).g(y)] + E_{x, y' independent}[(f(x).g(y'))^2] with linear f, g
    Xt, Yt = torch.tensor(X), torch.tensor(Y)
    W = (0.1 * torch.randn(k, dx, generator=g, dtype=torch.float64)).requires_grad_(); V = (0.1 * torch.randn(k, dy, generator=g, dtype=torch.float64)).requires_grad_()
    opt = torch.optim.Adam([W, V], lr=0.01); Sxx_t, Syy_t = torch.tensor(Sxx), torch.tensor(Syy)
    for step in range(4000):
        M = W.T @ V                                                  # the bilinear critic x^T M y
        loss = -2 * torch.trace(M.T @ torch.tensor(Sxy)) + torch.trace(M @ Syy_t @ M.T @ Sxx_t)
        opt.zero_grad(); loss.backward(); opt.step()
    M_star = W_cca.T @ np.diag(sv[:k]) @ (inv_sqrt(Syy) @ Vt[:k].T).T
    print(f"spectral contrastive loss: learned critic vs rank-{k} CCA solution, relative error {np.linalg.norm(M.detach().numpy() - M_star) / np.linalg.norm(M_star):.1e}")
    # (b) symmetric InfoNCE with a temperature, on unnormalised linear embeddings, minibatches of 256
    W2 = (0.1 * torch.randn(k, dx, generator=g, dtype=torch.float64)).requires_grad_(); V2 = (0.1 * torch.randn(k, dy, generator=g, dtype=torch.float64)).requires_grad_()
    opt = torch.optim.Adam([W2, V2], lr=0.01)
    for step in range(3000):
        idx = torch.randint(0, n, (256,), generator=g); logits = (Xt[idx] @ W2.T) @ (Yt[idx] @ V2.T).T / 4.0
        lab = torch.arange(256); loss = 0.5 * (torch.nn.functional.cross_entropy(logits, lab) + torch.nn.functional.cross_entropy(logits.T, lab))
        opt.zero_grad(); loss.backward(); opt.step()
    W_pca = np.linalg.svd(X, full_matrices=False)[2][:k]            # top-k principal directions of x alone
    for name, Wm in (('rank-3 CCA', W_cca), ('spectral contrastive', W.detach().numpy()), ('InfoNCE', W2.detach().numpy()), ('PCA of x alone', W_pca)):
        print(f"{name:21s}: R^2 of the shared factors from the 3-d embedding {r2(Wm, s):.3f}, of the private factors {r2(Wm, px):.3f}")
    assert r2(W2.detach().numpy(), s) > 0.9 and r2(W_pca, px) > 0.5 and r2(W2.detach().numpy(), px) < 0.1
    print(f"canonical correlations: {np.round(sv[:k + 1], 3).tolist()} (the fourth is noise)")
linear_clip_checks()
```

### Data curation as distribution design

What a contrastive model learns is the PMI of its training distribution, so the training distribution is a design decision. Web data are heavy-tailed: a few concepts ("photo", "people", "background") match a large share of captions while most concepts are rare. MetaCLIP (Xu et al., 2023) makes the curation of CLIP's data explicit: build a list of about 500,000 metadata entries (from WordNet, Wikipedia titles and frequent n-grams), match captions to entries by substring, and keep each matched pair with probability $\min(1,t/c_e)$ where $c_e$ is the number of matches of entry $e$, with a cap $t$ of 20,000 for the 400-million-pair scale. The effect is to replace each concept's count $c_e$ by $\min(c_e,t)$: the head is flattened to the cap and the tail is kept whole, raising the entropy of the concept distribution. Meta CLIP 2 (Chuang et al., 2025) extends the recipe to worldwide, multilingual data. Model-based filtering is the other family: CLIP-score thresholds, and data filtering networks (Fang et al., 2023) trained specifically to score pairs for downstream quality; the DataComp benchmark (Gadre et al., 2023) holds the model and training fixed so that filtering methods can be compared.

The laboratory applies the cap to a Zipf pool of concept counts. Without a cap the 100 most frequent concepts hold 54 percent of the matches and the effective number of concepts, $\exp$ of the entropy, is about 1,500; a cap of 20,000 keeps 40 percent of the matches, cuts the top-100 share to 3.2 percent and raises the effective number of concepts to about 50,000. A smaller cap balances more but discards more data, which is the trade-off the cap's value sets.

```python
# Concept balancing as in MetaCLIP: cap each concept at t matches; what it does to a Zipf-distributed pool.
def balancing_checks():
    import numpy as np
    ranks = np.arange(1, 500_001)
    counts = np.floor(2e7 / ranks ** 1.1)                               # matches per concept in a raw pool (Zipf, exponent 1.1)
    counts = counts[counts > 0]
    def stats(c):
        p = c / c.sum(); top = np.sort(p)[::-1]
        return c.sum(), top[:100].sum(), np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())
    for t in (None, 200_000, 20_000, 2_000):
        kept = counts if t is None else np.minimum(counts, t)           # sample each match with probability min(1, t / count)
        total, head, eff = stats(kept)
        print(f"cap {'none' if t is None else t:>7}: matches kept {total / counts.sum():.3f} of the pool, share of the top 100 concepts {head:.3f}, "
              f"effective number of concepts exp(H) {eff:,.0f}")
balancing_checks()
```

### Why joint multimodal training underuses its inputs

A multimodal model should be at least as good as its best unimodal part, yet jointly trained models often are not, and frequently ignore one modality. Wang, Tran and Feiszli (2019) observed this in video classification and attributed it to the modalities overfitting and generalising at different rates, proposing gradient blending, which weights each modality's loss by an estimate of its generalisation-to-overfitting ratio. Peng et al. (2022) modulate each modality's gradient on the fly according to how dominant it is (OGM-GE). Huang et al. (2022) prove, for a class of two-layer networks, a phenomenon they call modality competition: under joint training the encoders learn features from only a subset of the modalities, determined by which modality's features are learned fastest. Huang et al. (2021) give the complementary positive result: under their assumptions, using more modalities provably yields a better latent representation and lower population risk, when the model is trained to its optimum.

The mechanism is visible in the gradient of the logistic loss. For a late-fusion linear model $\ell=w_A^\top a+w_B^\top b$ and labels $y\in\lbrace\pm1\rbrace$,

```math
\nabla_{w_B}\mathcal L=-\frac1n\sum_i\sigma(-y_i\ell_i)\thinspace y_ib_i ,
```

and every example's weight $\sigma(-y_i\ell_i)$ decays exponentially in its margin. Once the faster modality $A$ separates the training data, all margins grow with $w_A$, and the total gradient that $w_B$ will ever receive is bounded: $B$'s weight stops growing at a size set by how quickly $A$'s margin grew, not by how informative $B$ is (gradient starvation). The model then relies almost entirely on $A$, which is harmless while $A$ is reliable and harmful when $A$ is missing or corrupted at test time. Modality dropout removes $A$ from a random half of the training examples, so those examples keep their gradient and $B$ is learned as if alone.

The laboratory trains a linear late-fusion model on 400 examples in which modality $A$ is a single strong feature that separates the training data and modality $B$ carries a weak signal in 50 noisy dimensions. Trained alone, $B$ reaches test accuracy 0.747 with weight norm 1.77. Trained jointly, the model is perfect with both inputs, but $B$'s weight norm is 0.51, its accuracy alone falls to 0.736, and when $A$'s noise is raised from 0.5 to 4 at test time the model scores 0.786. With modality dropout ($p=0.5$) $B$'s weight norm is 1.75, its accuracy alone 0.747 and the corrupted-$`A`$ accuracy 0.803. In this linear model the competition shows up mainly in the size of $B$'s weight, not its direction, so the effects are a few points; in deep networks, where $B$'s encoder must learn its features, the starvation also stops feature learning, which is the case Huang et al. analyse and the reason the gaps reported on real data are larger.

```python
# Modality competition: when one modality separates the training data, joint training starves the other.
def modality_competition_lab():
    import numpy as np
    rng = np.random.default_rng(2603)
    n, db = 400, 50
    u = np.zeros(db); u[0] = 1.0                                         # the informative direction of modality B
    def make(m):
        y = rng.choice([-1.0, 1.0], m)
        a = 3.0 * y + 0.5 * rng.normal(size=m)                           # modality A: one strong feature (separates the data)
        b = 0.8 * y[:, None] * u + rng.normal(size=(m, db))              # modality B: weak signal in 50 noisy dimensions
        return y, a, b
    ytr, atr, btr = make(n); yte, ate, bte = make(20000)
    ate_bad = 3.0 * yte + 4.0 * rng.normal(size=20000)                  # test-time corruption of modality A (noise 0.5 -> 4)
    def train(use_a, use_b, p_drop_a=0.0, steps=3000, lr=0.1, seed=0):
        r = np.random.default_rng(seed); wa, wb, c = 0.0, np.zeros(db), 0.0
        for _ in range(steps):
            keep = (r.random(n) >= p_drop_a) if p_drop_a > 0 else np.ones(n, bool)   # modality dropout on A
            la = use_a * keep * wa * atr; logit = la + use_b * (btr @ wb) + c
            g = -ytr / (1 + np.exp(ytr * logit))                         # d loss / d logit for the logistic loss
            wa -= lr * use_a * np.mean(g * keep * atr); wb -= lr * use_b * (btr.T @ g) / n; c -= lr * np.mean(g)
        return wa, wb, c
    def acc(wa, wb, c, a=None):
        return np.mean(np.sign((0 if a is None else wa * a) + bte @ wb + c) == yte)
    res = {}
    for name, kw in (('B alone', dict(use_a=0, use_b=1)), ('A and B jointly', dict(use_a=1, use_b=1)),
                     ('jointly, A dropped with p = 0.5', dict(use_a=1, use_b=1, p_drop_a=0.5))):
        wa, wb, c = train(**kw)
        cos = wb @ u / (np.linalg.norm(wb) + 1e-12)
        res[name] = (acc(wa, wb, c, ate), acc(wa, wb, c), acc(wa, wb, c, ate_bad), wa, np.linalg.norm(wb), cos)
        print(f"{name:31s}: accuracy with both {res[name][0]:.3f}, B only {res[name][1]:.3f}, A corrupted {res[name][2]:.3f}; "
              f"w_A {wa:.2f}, |w_B| {res[name][4]:.3f}, cosine(w_B, signal) {cos:.3f}")
    j, d = res['A and B jointly'], res['jointly, A dropped with p = 0.5']
    assert j[4] < 0.5 * d[4] and d[2] > j[2] and d[1] > j[1]
modality_competition_lab()
```

### What kinds of cross-modal information exist

Two modalities $X_1$ and $X_2$ can carry information about a target $Y$ in three ways. The **partial information decomposition** (Williams and Beer, 2010) splits $I(X_1,X_2;Y)$ into redundancy $R$ (available from either modality), unique information $U_1$ and $U_2$ (available from one only) and synergy $S$ (available only from both together), with $I(X_1;Y)=R+U_1$, $I(X_2;Y)=R+U_2$ and $I(X_1,X_2;Y)=R+U_1+U_2+S$. Three equations do not fix four unknowns, so a definition of redundancy is needed; Williams and Beer's $I_{\min}$ uses the specific information $I(Y=y;X_i)$ and sets $R=\sum_yp(y)\min_iI(Y=y;X_i)$. Other definitions exist and disagree on some distributions; the three textbook cases below are unambiguous. Liang et al. (2023) estimate these quantities for real multimodal datasets and use them to choose models.

The decomposition explains what different architectures can learn. Contrastive alignment between the modalities maximises a bound on $I(X_1;X_2)$, information the two inputs share; it is suited to redundant information and blind to synergy, because synergistic inputs can be independent of each other. In the XOR task $Y=X_1\oplus X_2$ the laboratory finds synergy 1 bit, all other terms 0, and $I(X_1;X_2)=0$: an aligned embedding space contains nothing that relates the inputs, and only a fusion model that combines them nonlinearly can predict $Y$. In the copy task $X_1=X_2=Y$, redundancy is 1 bit and $I(X_1;X_2)=1$; in the task $Y=X_1$ with independent $X_2$, the 1 bit is unique to $X_1$. Late fusion, which combines per-modality predictions, captures redundancy and unique information but cannot represent synergy unless the combination is itself nonlinear in the joint features; cross-attention and early fusion can.

```python
# Redundancy, uniqueness and synergy (Williams-Beer I_min) for three two-modality tasks, and what alignment can see.
def information_decomposition_checks():
    import itertools, numpy as np
    def mi(pj):                                                    # mutual information (bits) of a 2-D joint table
        pa, pb = pj.sum(1, keepdims=True), pj.sum(0, keepdims=True); m = pj > 0
        return float((pj[m] * np.log2(pj[m] / (pa @ pb)[m])).sum())
    def pid(p):                                                    # p[x1, x2, y]
        py = p.sum((0, 1))
        def specific(axis_keep):                                   # I(Y = y; X_i) for each y
            pxy = p.sum(axis=1 - axis_keep)                          # joint of (x_i, y)
            px = pxy.sum(1, keepdims=True); out = []
            for y in range(p.shape[2]):
                pxgy = pxy[:, y] / py[y]; m = pxgy > 0
                out.append(float((pxgy[m] * np.log2((pxy[m, y] / px[m, 0]) / py[y])).sum()))
            return np.array(out)
        red = float((py * np.minimum(specific(0), specific(1))).sum())
        i1, i2 = mi(p.sum(1)), mi(p.sum(0)); i12 = mi(p.reshape(-1, p.shape[2]))
        return dict(redundant=red, unique1=i1 - red, unique2=i2 - red, synergy=i12 - i1 - i2 + red, I_x1_x2=mi(p.sum(2)))
    tasks = {}
    p = np.zeros((2, 2, 2))
    for a, b in itertools.product([0, 1], repeat=2): p[a, b, a ^ b] = 0.25
    tasks['XOR: y = x1 xor x2'] = p
    p = np.zeros((2, 2, 2))
    for a in (0, 1): p[a, a, a] = 0.5
    tasks['copy: x1 = x2 = y'] = p
    p = np.zeros((2, 2, 2))
    for a, b in itertools.product([0, 1], repeat=2): p[a, b, a] = 0.25
    tasks['unique: y = x1, x2 independent'] = p
    for name, p in tasks.items():
        r = pid(p)
        print(f"{name:31s}: redundancy {r['redundant']:.2f}, unique x1 {r['unique1']:.2f}, unique x2 {r['unique2']:.2f}, "
              f"synergy {r['synergy']:.2f} bits;  I(x1; x2) = {r['I_x1_x2']:.2f}")
    assert abs(pid(tasks['XOR: y = x1 xor x2'])['synergy'] - 1) < 1e-9 and abs(pid(tasks['copy: x1 = x2 = y'])['redundant'] - 1) < 1e-9
information_decomposition_checks()
```

### Fusing estimates whose errors are correlated

The earlier fusion rules assume independent errors. Two estimates $\hat x_1,\hat x_2$ of the same quantity with error covariances $P_1,P_2$ and cross-covariance $P_{12}$ are often correlated in practice: two networks on the same camera, two tracks that share a prior or a motion model, or a map and a localiser built from overlapping data.

**Known correlation.** The best linear unbiased combination $\hat x=\hat x_1+K(\hat x_2-\hat x_1)$ has error $e_1+K(e_2-e_1)$, and minimising its covariance gives (Bar-Shalom and Campo, 1986)

```math
K=(P_1-P_{12})(P_1+P_2-P_{12}-P_{12}^\top)^{-1},\qquad P=P_1-K(P_1-P_{12})^\top,
```

which reduces to inverse-covariance weighting when $P_{12}=0$. Ignoring a positive correlation and fusing as if independent produces a claimed covariance that is too small: the fused estimate is overconfident and a downstream filter or planner trusts it too much.

**Unknown correlation: covariance intersection.** When $P_{12}$ is unknown, covariance intersection (Julier and Uhlmann, 1997) fuses with

```math
P_{\mathrm{CI}}^{-1}=\omega P_1^{-1}+(1-\omega)P_2^{-1},\qquad\hat x=P_{\mathrm{CI}}\big(\omega P_1^{-1}\hat x_1+(1-\omega)P_2^{-1}\hat x_2\big),\qquad\omega\in[0,1],
```

choosing $\omega$ to minimise the trace or determinant of $P_{\mathrm{CI}}$. The result is consistent for every cross-covariance compatible with $P_1$ and $P_2$. Proof: the error is $P_{\mathrm{CI}}u$ with $u=\omega P_1^{-1}e_1+(1-\omega)P_2^{-1}e_2$, and, writing $M_i=P_i^{-1}$,

```math
\omega M_1+(1-\omega)M_2-\mathbb E[uu^\top]=\omega(1-\omega)\thinspace\mathbb E\big[(M_1e_1-M_2e_2)(M_1e_1-M_2e_2)^\top\big]\succeq0,
```

so $\mathbb E[uu^\top]\preceq P_{\mathrm{CI}}^{-1}$ and the error covariance $P_{\mathrm{CI}}\mathbb E[uu^\top]P_{\mathrm{CI}}\preceq P_{\mathrm{CI}}$. The price is conservatism: when the errors are in fact independent, covariance intersection claims a larger covariance than necessary.

The laboratory fuses two-dimensional estimates with complementary accuracies at error correlations 0, 0.5 and 0.9. Naive independent fusion always claims a total variance of 1.55; its actual mean squared error is 1.55, 2.20 and 2.71, and its normalised estimation error squared, which should be 2 for a consistent two-dimensional estimate, rises to 2.84 and 3.50. Covariance intersection claims 3.09 and is never exceeded (actual errors 1.57, 2.21 and 2.71, normalised error at most 1.75). The known-correlation combination is both accurate and correctly calibrated (1.55, 1.99 and 1.19 against claimed 1.55, 1.99 and 1.19); at high correlation it does better than at moderate correlation, because a strongly correlated error can be partly cancelled by extrapolating from the two estimates.

```python
# Fusing two estimates whose errors are correlated: naive independent fusion, the known-correlation BLUE, covariance intersection.
def correlated_fusion_checks():
    import numpy as np
    from scipy.optimize import minimize_scalar
    rng = np.random.default_rng(2604)
    P1, P2 = np.array([[1.0, 0.0], [0.0, 4.0]]), np.array([[3.0, 0.0], [0.0, 1.0]])
    for rho in (0.0, 0.5, 0.9):
        P12 = rho * np.diag(np.sqrt(np.diag(P1) * np.diag(P2)))    # cross-covariance of the two errors (unknown to naive and CI)
        J = np.block([[P1, P12], [P12.T, P2]])
        E = rng.multivariate_normal(np.zeros(4), J, size=200000); e1, e2 = E[:, :2], E[:, 2:]
        I1, I2 = np.linalg.inv(P1), np.linalg.inv(P2)
        P_naive = np.linalg.inv(I1 + I2); err_naive = (P_naive @ (I1 @ e1.T + I2 @ e2.T)).T
        w = minimize_scalar(lambda w: np.trace(np.linalg.inv(w * I1 + (1 - w) * I2)), bounds=(0, 1), method='bounded').x
        P_ci = np.linalg.inv(w * I1 + (1 - w) * I2); err_ci = (P_ci @ (w * I1 @ e1.T + (1 - w) * I2 @ e2.T)).T
        K = (P1 - P12) @ np.linalg.inv(P1 + P2 - P12 - P12.T)          # Bar-Shalom-Campo: x1 + K (x2 - x1)
        P_bc = P1 - K @ (P1 - P12).T; err_bc = e1 + (K @ (e2 - e1).T).T
        nees = lambda err, P: np.mean(np.einsum('ni,ij,nj->n', err, np.linalg.inv(P), err))   # expected value 2 if P is right
        print(f"rho={rho}: actual MSE naive {np.mean((err_naive ** 2).sum(1)):.3f} (claimed {np.trace(P_naive):.3f}, NEES {nees(err_naive, P_naive):.2f}); "
              f"CI w={w:.2f} MSE {np.mean((err_ci ** 2).sum(1)):.3f} (claimed {np.trace(P_ci):.3f}, NEES {nees(err_ci, P_ci):.2f}); "
              f"known-correlation BLUE MSE {np.mean((err_bc ** 2).sum(1)):.3f} (claimed {np.trace(P_bc):.3f})")
        assert np.all(np.linalg.eigvalsh(P_ci - np.cov(err_ci.T)) > -0.02)       # CI is consistent: claimed covariance dominates
correlated_fusion_checks()
```

### Vision-language architectures in numbers, and unified models

**Visual tokens dominate the cost.** A ViT with $14\times14$ patches on a $336\times336$ image produces $24^2=576$ tokens; at 672 pixels it produces 2,304. During prefill, projection and feed-forward work grow linearly with total token count, as does the persistent KV cache when every token is kept. Full causal attention still compares about half of all token pairs, so its work grows quadratically with the combined text and visual sequence length. Common reductions merge neighbouring patches (a $2\times2$ merge with a small MLP divides the count by four, so 576 becomes 144), resample to a fixed number of learned queries (the Perceiver resampler of Flamingo and the Q-Former of BLIP-2, Chapter 21), or tile a high-resolution image into crops encoded separately plus a low-resolution overview, so that cost grows with the number of tiles. Native-resolution encoders process images at their own aspect ratio and size, with two-dimensional rotary positions, instead of resizing to a square; Qwen2.5-VL (Bai et al., 2025) uses such an encoder with window attention to keep the cost of large images manageable. Which encoder layer to read also matters: the Perception Encoder study (Bolya et al., 2025) reports that the best visual embeddings for many tasks are not at the output of a contrastively trained network but in intermediate layers, and introduces alignment methods to bring them to the output. SigLIP 2 (Tschannen et al., 2025) adds captioning-based and self-supervised objectives to the sigmoid loss to improve localisation and dense features, which the global contrastive objective neglects (the earlier section on what alignment misses).

**Unified understanding and generation.** Three designs combine a language model with image generation. *Early fusion with discrete tokens* (Chameleon, 2024) tokenises images with a VQ tokenizer (Chapter 22) and trains one Transformer on interleaved text and image tokens with the next-token loss; it is simple, but the quantiser limits image fidelity and the authors report needing architectural changes for training stability. *Mixed objectives in one model* (Transfusion; Zhou et al., 2024) keeps images as continuous latent patches, applies the next-token loss to text and a diffusion loss to image patches in the same Transformer, $\mathcal L=\mathcal L_{\mathrm{LM}}+\lambda\mathcal L_{\mathrm{diffusion}}$, and uses causal attention across the sequence with bidirectional attention within each image. *Decoupled visual pathways* (Janus; Wu et al., 2024) give understanding and generation different visual encoders, a semantic encoder for understanding and a VQ tokenizer for generation, because the two tasks want different representations, while sharing the Transformer. BAGEL (Deng et al., 2025) scales unified pretraining on interleaved data and reports emergent abilities such as free-form image manipulation. The open question these designs share is the one Chapter 22 raises for tokenizers: whether one visual representation can serve both understanding (semantic, invariant) and generation (complete, reconstructive), or whether the two must stay separate.

## Implementation laboratory

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

# Synthetic paired data: images and captions are noisy views of shared latent concepts.
K, d_lat, N = 20, 32, 4096
concepts = torch.randn(K, d_lat)
def pairs(n):
    c = torch.randint(0, K, (n,))
    img = concepts[c] + 0.5 * torch.randn(n, d_lat)
    txt = concepts[c] + 0.5 * torch.randn(n, d_lat)
    return torch.cat([img, torch.randn(n, 16)], 1), torch.cat([txt.flip(1), torch.randn(n, 8)], 1), c

class CLIP(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.fi = nn.Sequential(nn.Linear(48, 128), nn.GELU(), nn.Linear(128, d))
        self.ft = nn.Sequential(nn.Linear(40, 128), nn.GELU(), nn.Linear(128, d))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
    def forward(self, img, txt):
        u, w = F.normalize(self.fi(img), dim=1), F.normalize(self.ft(txt), dim=1)
        scale = self.logit_scale.exp().clamp(max=100)
        S = scale * u @ w.T
        labels = torch.arange(len(img))
        return (F.cross_entropy(S, labels) + F.cross_entropy(S.T, labels)) / 2, u, w

model = CLIP(); opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.1)
for step in range(1500):
    img, txt, _ = pairs(512)
    loss, _, _ = model(img, txt); opt.zero_grad(); loss.backward(); opt.step()
print("CLIP loss:", round(loss.item(), 3), " learned 1/tau:", round(model.logit_scale.exp().item(), 1))

# Retrieval recall@1 and zero-shot classification with text "prompts" (prototype captions per concept).
with torch.no_grad():
    img, txt, c = pairs(1000)
    _, u, w = model(img, txt)
    r1 = ((u @ w.T).argmax(1) == torch.arange(1000)).float().mean()
    protos = torch.stack([F.normalize(model.ft(torch.cat([(concepts[k] + 0.5 * torch.randn(8, d_lat)).flip(1),
                                                            torch.randn(8, 8)], 1)), dim=1).mean(0) for k in range(K)])
    zs = ((u @ F.normalize(protos, dim=1).T).argmax(1) == c).float().mean()
    print(f"image->text recall@1 {r1:.3f} (pairs of the same concept are indistinguishable), zero-shot accuracy {zs:.3f}")

# Modality gap: distance between the mean image and mean text embedding.
print("modality gap ||mean(u) - mean(w)||:", (u.mean(0) - w.mean(0)).norm().item())

# Sharded loss equals the full loss (simulate 4 devices; each computes its local rows and columns).
def sharded_loss(u, w, scale, P=4):
    N = len(u); n = N // P; total = 0.0
    for r in range(P):
        rows = slice(r * n, (r + 1) * n)
        S_rows = scale * u[rows] @ w.T                         # local images vs all texts
        S_cols = scale * w[rows] @ u.T                         # local texts vs all images
        tgt = torch.arange(r * n, (r + 1) * n)                 # positive is at the global offset
        total = total + F.cross_entropy(S_rows, tgt, reduction="sum") + F.cross_entropy(S_cols, tgt, reduction="sum")
    return total / (2 * N)
with torch.no_grad():
    scale = model.logit_scale.exp()
    full = (F.cross_entropy(scale * u @ w.T, torch.arange(1000)) + F.cross_entropy(scale * w @ u.T, torch.arange(1000))) / 2
    print("full loss", full.item(), " sharded loss", sharded_loss(u, w, scale).item())

# Inverse-variance fusion of two independent noisy estimates.
truth = 3.0; s1, s2 = 1.0, 0.5
e1 = truth + s1 * torch.randn(100000); e2 = truth + s2 * torch.randn(100000)
w1, w2 = 1 / s1 ** 2, 1 / s2 ** 2
fused = (w1 * e1 + w2 * e2) / (w1 + w2)
print("std: sensor1", e1.std().item(), " sensor2", e2.std().item(), " fused", fused.std().item(),
      " theory", (1 / (w1 + w2)) ** 0.5)
```

## Interview questions with model answers

**"Write the CLIP loss and explain why it is symmetric."** Cosine similarities scaled by a learned temperature form an $N\times N$ matrix; average the cross-entropy over rows (image to text) and columns (text to image) with the diagonal as targets. Symmetry trains both encoders as queries and as candidates.

**"How does zero-shot classification work?"** Embed one prompt per class with the text encoder; these embeddings are the weights of a linear classifier applied to the normalized image embedding. Prompt ensembling averages several templates per class.

**"Dual encoder or cross-encoder for search?"** Dual encoders allow precomputed indexes and fast nearest-neighbour retrieval but compress each item to one vector; cross-encoders model fine interactions but need a forward pass per pair. Use a dual encoder to retrieve and a cross-encoder to rerank.

**"What can CLIP not do well?"** Compositional and relational distinctions, counting, fine spatial reasoning, and dense prediction; it inherits frequency biases and caption noise, and its zero-shot probabilities depend on the candidate class set.

**"How do you handle a missing sensor at deployment?"** Train with modality dropout and learned null tokens, use late or attention-based fusion that can down-weight unavailable inputs, estimate per-modality reliability, and evaluate with each modality removed.

**"Early versus late fusion?"** Early fusion exploits low-level correlations but needs precise synchronization and calibration and is brittle to missing data; late fusion is modular and robust but misses interactions; intermediate attention-based fusion is the usual compromise.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Multimodal questions range from contrastive pre-training details to how vision-language models are wired, and, for robotics and autonomous-driving roles, how to fuse sensors with different noise and timing.

**Q1 (math). "Two sensors measure the same quantity with independent Gaussian errors of variances $\sigma_1^2$ and $\sigma_2^2$. What is the best linear fusion, and what is its variance?"** For an unbiased combination $\hat x=wz_1+(1-w)z_2$, the variance is $w^2\sigma_1^2+(1-w)^2\sigma_2^2$, minimized at $w=\sigma_2^2/(\sigma_1^2+\sigma_2^2)$, that is, weights inversely proportional to the variances. The fused variance is $\sigma_1^2\sigma_2^2/(\sigma_1^2+\sigma_2^2)$, equivalently $1/\sigma^2=1/\sigma_1^2+1/\sigma_2^2$: precisions add, and the result is always better than the better sensor. With $\sigma_1=1$ m and $\sigma_2=2$ m, the weights are $0.8$ and $0.2$ and the fused standard deviation is $0.89$ m. This is the Kalman filter's measurement update in one dimension, and the posterior of a Gaussian mean with Gaussian prior. Two caveats matter in practice: if the errors are correlated, the gain is smaller and naive fusion becomes overconfident (covariance intersection handles unknown correlation), and if one sensor can fail grossly (an outlier, a reflection), Gaussian fusion is not robust, so gating or heavy-tailed noise models are needed.

**Q2 (depth). "CLIP's temperature is learned. Why, and why is it clipped?"** The logits are $s\thinspace\langle u,v\rangle$ with normalized embeddings, so they lie in $[-s,s]$, and the scale $s=1/\tau$ controls how sharply the softmax distinguishes the positive from the negatives. A fixed small scale makes the loss insensitive to small differences in similarity, and a fixed large scale makes early training unstable. Learning $\log s$ lets the model sharpen the distribution as its embeddings improve; CLIP initializes $\tau=0.07$ and clips the scale at $100$ to prevent instability, and the learned value reaches the clip during training. With a batch of $32{,}768$, each image is contrasted with $32{,}767$ negative captions, and the large batch is essential for the bound of Chapter 25, Q1. SigLIP replaces the softmax with independent sigmoid losses per pair, with a learned temperature and bias, which removes the need for the global normalization across the batch and works well at smaller batch sizes.

**Q3 (depth). "What is the modality gap in contrastive vision-language models?"** Liang et al. (2022) observed that in CLIP's shared embedding space, image embeddings and text embeddings occupy two separate narrow cones: every image embedding is closer to other image embeddings than to any text embedding, even its own caption. The gap appears already at initialization, because randomly initialized networks map their inputs into narrow cones, and contrastive training with a low temperature preserves it, since the loss only requires the correct pairs to be relatively closer. Consequences: cross-modal cosine similarities are all in a narrow range (around $0.2$ to $0.35$ for CLIP), so absolute thresholds on similarity are unreliable, and mixing image and text embeddings in one index, for instance for retrieval-augmented generation over both, gives biased results unless the gap is corrected, for example by centring each modality separately.

**Q4 (math). "How many visual tokens does a LLaVA-style model feed into the language model, and what does that imply?"** LLaVA-1.5 uses a CLIP ViT-L/14 encoder at $336\times336$ resolution, giving $(336/14)^2=24^2=576$ patch tokens, which a two-layer MLP projects into the language model's embedding space. A single image therefore occupies 576 positions of the context, comparable to a page of text, and high-resolution variants that tile an image into several crops multiply this, to several thousand tokens per image. Prefill cost and KV-cache memory scale accordingly, which is why some architectures compress visual tokens: Flamingo uses a Perceiver resampler to produce a fixed 64 tokens and injects them through gated cross-attention layers, and BLIP-2's Q-Former produces 32 learned query tokens. The trade-off is between token count and fine detail: compressing to few tokens loses small text and spatial precision, which is what document and chart understanding needs.

**Q5 (depth). "In a multimodal classifier, one modality dominates and the others are ignored. Why, and how do you fix it?"** In joint training, the modality that reduces the loss fastest early on, often the one with the most direct signal, dominates the gradients; once the loss is low, the other encoders receive little signal and stay undertrained, so the multimodal model can be worse than the best unimodal model on examples where the dominant modality is uninformative ("greedy" learning, Wu et al., 2022; modality imbalance, Peng et al., 2022). Diagnostics are to evaluate each encoder with a linear probe and compare with unimodal training, and to measure performance with each modality removed. Remedies include modality dropout during training, which forces the model to use each modality alone; per-modality auxiliary losses; gradient modulation that slows the dominant modality's updates; and pre-training each encoder before fusion. Modality dropout also makes the model robust to sensors that fail at deployment (Chapter 26's main text).

**Q6 (depth). "Your camera–lidar fusion model degrades on one vehicle in the fleet but not on others. What do you suspect?"** Calibration and synchronization. Fusion requires the extrinsic transform between sensors (their relative pose) and the intrinsics of the camera; an extrinsic rotation error of $0.5^\circ$ displaces a lidar point at 50 m by about $0.44$ m in the image, enough to paint pedestrians' points onto the background. Time offsets matter similarly: at 20 m/s, a 50 ms offset between camera exposure and lidar sweep is 1 m of motion, and rolling-shutter cameras and spinning lidars have different exposure times across the image and sweep. Diagnostics are projecting lidar points onto images for that vehicle and checking edge alignment, comparing calibration files and timestamps with the fleet, and checking whether errors grow with distance (rotation) or with speed (timing). Models can be made more robust by training with perturbed calibrations, but the root cause should be fixed by recalibration, and calibration drift should be monitored online.

**Q7 (depth). "Explain lift-splat-shoot style camera-to-BEV fusion and its main error source."** Camera features are lifted into 3D by predicting, for each pixel, a categorical distribution over discrete depths; each pixel's feature is placed along its camera ray weighted by these depth probabilities, forming a frustum of features; the frustum points from all cameras are "splatted" into a bird's-eye-view grid by sum-pooling over vertical pillars. The BEV representation can then be fused with lidar BEV features, used for detection and segmentation, and fed to planning. The main error source is depth: monocular depth is ambiguous and errors grow with distance, so features are smeared along rays, which BEVDepth addressed with explicit depth supervision from lidar during training. Other issues are the fixed BEV grid resolution and range, and occlusion, which the splatting step does not model.

**Q8 (stats). "How do you evaluate cross-modal retrieval, and what is hubness?"** Report recall@$`K`$ in both directions (image-to-text and text-to-image), typically for $K=1,5,10$, along with median rank, on held-out pairs; with several captions per image, define a hit as retrieving any of them. Hubness is a property of high-dimensional nearest-neighbour search: a few points, "hubs," appear among the nearest neighbours of very many queries, while many points are never retrieved, which lowers recall and makes retrieval dominated by generic items. It is partly a consequence of distance concentration (Chapter 8, Q7) and of the modality gap (Q3). Corrections include inverted softmax or cross-domain similarity local scaling, which normalize each candidate's similarities by its average similarity to other queries, and dual softmax over the similarity matrix. Evaluations should also check robustness to paraphrased queries and report performance per category, since aggregate recall hides failures on rare concepts.

```python
# Checks for the interview answers of this section.
import numpy as np, torch
rng = np.random.default_rng(0)

# Q1: inverse-variance fusion.
s1, s2 = 1.0, 2.0; w = s2 ** 2 / (s1 ** 2 + s2 ** 2)
z1 = rng.normal(0, s1, 1_000_000); z2 = rng.normal(0, s2, 1_000_000); fused = w * z1 + (1 - w) * z2
print("Q1 weight on sensor 1:", w, " fused sd: empirical", round(fused.std(), 4), " theory", round(np.sqrt(s1 ** 2 * s2 ** 2 / (s1 ** 2 + s2 ** 2)), 4))
for wt in (0.5, 0.9):
    print(f"Q1 weight {wt}: sd {np.std(wt * z1 + (1 - wt) * z2):.4f}")

# Q2: symmetric CLIP loss with a scale clipped at 100.
torch.manual_seed(0); B, d = 8, 32; u = torch.nn.functional.normalize(torch.randn(B, d), dim=-1); v = torch.nn.functional.normalize(u + 0.3 * torch.randn(B, d), dim=-1)
for scale in (1 / 0.07, 100.0):
    logits = scale * u @ v.T; lab = torch.arange(B)
    loss = (torch.nn.functional.cross_entropy(logits, lab) + torch.nn.functional.cross_entropy(logits.T, lab)) / 2
    print(f"Q2 logit scale {scale:.1f}: symmetric loss {loss.item():.4f}")

# Q4: visual tokens.
print("Q4 tokens at 336 px with patch 14:", (336 // 14) ** 2)

# Q6: image displacement from a 0.5 degree extrinsic error at 50 m, and motion in 50 ms at 20 m/s.
print("Q6 lateral error at 50 m:", round(50 * np.tan(np.radians(0.5)), 3), "m;  motion:", 20 * 0.05, "m")
```

**Q9 (math). "What does a CLIP model's similarity estimate, and how do the softmax and sigmoid losses differ in that respect?"** Both estimate the pointwise mutual information $\log\frac{p(x,y)}{p(x)p(y)}$ of the training distribution. The softmax loss identifies it only up to a constant per anchor (a row or column of the batch), because adding a constant to every logit in a row leaves its softmax unchanged; the sigmoid loss, which classifies each pair with one positive against $N-1$ negatives, pins the optimum at $\mathrm{PMI}-\log(N-1)$, so its bias depends on the batch size and its scores are comparable across anchors. Consequences: absolute CLIP similarities are not calibrated probabilities and should be compared within a query, not thresholded globally, while a sigmoid model's scores can be thresholded after correcting for the batch-size offset; and both learn the PMI of whatever distribution the data pipeline produces, which is why curation changes what is learned.

**Q10 (math). "With linear encoders, what does contrastive learning on paired data compute?"** For the spectral contrastive loss, the bilinear critic $M=W^\top V$ minimises $-2\thinspace\mathrm{tr}(M^\top\Sigma_{xy})+\mathrm{tr}(M\Sigma_{yy}M^\top\Sigma_{xx})$; whitening both sides reduces this to $\Vert\tilde M-C\Vert_F^2$ with $C=\Sigma_{xx}^{-1/2}\Sigma_{xy}\Sigma_{yy}^{-1/2}$, and the rank-$`k`$ minimiser is the truncated SVD of $C$, that is, rank-$`k`$ CCA. The encoders keep the most correlated directions across modalities and ignore high-variance directions private to one modality, unlike PCA of either modality. In the laboratory a 3-dimensional contrastive embedding explains 98 percent of the shared factors' variance and under 1 percent of the private factors', against 36 and 96 percent for PCA. For the softmax CLIP loss the analysis is approximate (gradient steps act like an SVD of a contrastive cross-covariance, per Nakada et al.), but the qualitative conclusion holds.

**Q11 (depth). "Your audio–video classifier ignores audio. Explain the mechanism and give two fixes, with their trade-offs."** With the logistic loss every example's gradient weight $\sigma(-y\ell)$ decays exponentially in its margin. If video separates the training data quickly, all margins grow through the video weights and the gradient reaching the audio branch shrinks before audio has been learned: the total gradient audio ever receives is bounded (gradient starvation), and in deep networks the audio encoder may never learn its features (modality competition, Huang et al., 2022). Fixes: modality dropout, which keeps examples with video removed so that audio receives full gradient on them, at the cost of some training signal for the fused model; gradient modulation (OGM-GE) or gradient blending, which rescale each modality's gradient by its dominance or its overfitting behaviour, at the cost of extra hyperparameters; or unimodal pretraining or auxiliary unimodal heads. Evaluate with each modality removed and corrupted; the laboratory shows the joint model's weaker modality reaching only 29 percent of its standalone weight norm, and modality dropout restoring it.

**Q12 (math). "Two perception modules on the same camera each output a pedestrian position with covariance $P$. How should you fuse them?"** Their errors are correlated because they see the same pixels, so independent (inverse-covariance) fusion, which would claim covariance $P/2$, is overconfident. If the cross-covariance $P_{12}$ can be estimated on held-out data, use the best linear unbiased combination $\hat x_1+K(\hat x_2-\hat x_1)$ with $K=(P_1-P_{12})(P_1+P_2-P_{12}-P_{12}^\top)^{-1}$; with equal covariances and symmetric cross-covariance, it gives $K=\tfrac12I$ when the difference covariance is invertible. The fused covariance is $\tfrac12(P+P_{12})$. If the errors are identical, the difference covariance is zero, the inverse formula does not apply, and averaging leaves covariance $P$. If it cannot, use covariance intersection, whose covariance $(\omega P^{-1}+(1-\omega)P^{-1})^{-1}=P$ is consistent for any correlation, proven by the convexity argument in the text. In either case, check calibration of the fused covariance with the normalised estimation error squared on real data.

```python
# Checks for Q9-Q12.
import numpy as np
P = np.diag([1.0, 2.0]); P12 = 0.6 * P                                   # equal covariances, correlation 0.6
K = (P - P12) @ np.linalg.inv(2 * P - 2 * P12)
print("Q12 gain", np.round(np.diag(K), 3), " fused covariance", np.round(np.diag(P - K @ (P - P12).T), 3), " = (P + P12)/2:", np.round(np.diag((P + P12) / 2), 3))
print("Q9 sigmoid-loss bias at the optimum for batch sizes 256 and 32768:", [round(-np.log(N - 1), 3) for N in (256, 32768)])
```

## Exercises

**Exercise 26.1.** With a global batch of 32,768 and 64 devices, how large is each device's block of the similarity matrix, and how much memory does it take in fp32?

*Solution.* $512\times32{,}768=16.8$ million entries per direction, 64 MiB in fp32; both directions need about 128 MiB plus softmax intermediates.

**Exercise 26.2.** Show that dividing all logits by a positive temperature does not change zero-shot predictions but changes their probabilities.

*Solution.* Argmax is invariant to positive scaling; the softmax probabilities sharpen or flatten with $1/\tau$.

**Exercise 26.3.** Two sensors estimate a distance with independent Gaussian errors of standard deviation 1.0 m and 0.5 m. What are the optimal weights and the fused standard deviation?

*Solution.* Weights proportional to $1/\sigma^2$: 1 and 4, normalized to 0.2 and 0.8. Fused variance $1/(1+4)=0.2$, standard deviation $\approx0.447$ m.

**Exercise 26.4.** A VQA model scores 70% while a question-only model scores 66%. What does this tell you, and what would you do?

*Solution.* Most of the performance comes from language priors; the benchmark barely tests vision. Evaluate on balanced or counterfactual splits, report the gap to the question-only baseline, and analyse the questions where the image is necessary.

**Exercise 26.5.** Derive the optimal logit of the sigmoid image–text loss for a pair $(x,y)$ when each anchor sees one positive and $N-1$ negatives drawn independently from the marginals.

*Solution.* The expected loss contributed by the pair is $a\log(1+e^{-\ell})+b\log(1+e^{\ell})$ with $a=p(x,y)$ and $b=(N-1)p(x)p(y)$. Its derivative is $-a\sigma(-\ell)+b\sigma(\ell)$, which vanishes when $\sigma(\ell)/\sigma(-\ell)=e^\ell=a/b$, so $\ell^\ast=\log\frac{p(x,y)}{p(x)p(y)}-\log(N-1)$.

**Exercise 26.6.** Show that the minimiser of $\Vert\tilde M-C\Vert_F^2$ over matrices of rank at most $k$ is the truncated SVD of $C$, and conclude that the spectral contrastive loss with linear encoders is solved by CCA.

*Solution.* This is the Eckart–Young–Mirsky theorem: for $C=\sum_i\sigma_iu_iv_i^\top$, the best rank-$`k`$ approximation in Frobenius norm is $\sum_{i\le k}\sigma_iu_iv_i^\top$, with error $\sum_{i>k}\sigma_i^2$. Since $C$ is the whitened cross-covariance, its singular vectors mapped back by $\Sigma_{xx}^{-1/2}$ and $\Sigma_{yy}^{-1/2}$ are the canonical directions and its singular values the canonical correlations.

**Exercise 26.7.** Compute the partial information decomposition (with $I_{\min}$) for $Y=X_1\wedge X_2$ (logical AND) with independent uniform bits, and say whether contrastive alignment of $X_1$ and $X_2$ would help predict $Y$.

*Solution.* $I(X_1,X_2;Y)=H(Y)=h(0.25)\approx0.811$ bits, and each $I(X_i;Y)\approx0.311$ bits. The specific information is $I(Y=y;X_i)=\sum_xp(x\mid y)\log_2\frac{p(y\mid x)}{p(y)}$. For $y=1$ the input must be 1, and $p(y=1\mid x_i=1)=0.5$, so $I(Y=1;X_i)=\log_2(0.5/0.25)=1$ bit. For $y=0$, $p(x_i=0\mid y=0)=\frac23$ with $p(y=0\mid x_i=0)=1$, and $p(x_i=1\mid y=0)=\frac13$ with $p(y=0\mid x_i=1)=0.5$, so $I(Y=0;X_i)=\frac23\log_2\frac43+\frac13\log_2\frac23\approx0.082$ bits. The two inputs have equal specific information, so $R=0.25\cdot1+0.75\cdot0.082\approx0.311$, $U_1=U_2=0$ and $S\approx0.811-0.311=0.5$ bits. The inputs are independent, so $I(X_1;X_2)=0$ and aligning them carries nothing; half a bit of the task is synergistic and needs a model that combines the inputs.

**Exercise 26.8.** Prove that covariance intersection with $\omega=1$ or $\omega=0$ is consistent, and explain why minimising the trace over $\omega$ never gives a larger claimed covariance than the better of the two inputs.

*Solution.* At $\omega=1$ the fused estimate is $\hat x_1$ with covariance $P_1$, which is consistent by assumption; likewise at $\omega=0$. The trace of $P_{\mathrm{CI}}(\omega)$ is minimised over $[0,1]$, a set that contains both endpoints, so the minimum is at most $\min(\mathrm{tr}P_1,\mathrm{tr}P_2)$, and the general consistency proof covers every $\omega$ in between.

## Fundamentals and follow-up

### Fusion and paired interventions

**Fundamentals.** A classifier's output changes for 12 of 100 examples after their images are shuffled. What fraction changed?

**Follow-up.** Before and after the shuffle, accuracy is 70%. Among the changed predictions, six went from correct to incorrect. How many went from incorrect to correct? What should you test next?

### Worked solutions

**Fundamentals.** The fraction is $12/100=0.12$. This detects a dependence of predictions on the intervention on these examples.

**Follow-up.** Each correct-to-incorrect transition removes one correct answer. Equal accuracy means the six losses are offset by six gains. To evaluate useful visual grounding, hold the text fixed while changing a decisive visual feature on examples that require it. Score whether predictions shift toward the corresponding changed labels.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Primary sources: Radford et al., "Learning transferable visual models from natural language supervision" (CLIP, 2021); Jia et al., "ALIGN" (2021); Zhai et al., "Sigmoid loss for language image pre-training" (SigLIP, 2023); Liang et al., "Mind the gap" (2022) on the modality gap; Zhou et al., "CoOp" (2022); Wortsman et al., "Robust fine-tuning of zero-shot models" (WiSE-FT, 2022); Gadre et al., "DataComp" (2023); Yu et al., "CoCa" (2022); Alayrac et al., "Flamingo" (2022); Li et al., "BLIP-2" (2023); Liu et al., "Visual instruction tuning" (LLaVA, 2023); Girdhar et al., "ImageBind" (2023); Khattab and Zaharia, "ColBERT" (2020); Goyal et al. (2017) on balanced VQA; Liu et al., "BEVFusion" (2022) for sensor fusion in driving; Baltrušaitis, Ahuja, and Morency, "Multimodal machine learning: a survey and taxonomy" (2019).
