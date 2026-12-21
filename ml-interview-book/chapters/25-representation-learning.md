# Representation learning: contrastive, non-contrastive, masked, and predictive

Imagine that you have a million unlabeled photographs and only a few hundred labeled examples of plant diseases. You can train an encoder on the larger collection before using the labels. For instance, make two crops of each photograph and ask the encoder to bring their vectors close together, or hide some patches and train it to predict what is missing. These are forms of self-supervised learning. We construct the training target from the input itself. The test is whether those vectors make a later task easier with the labels and compute we actually have.

## What makes a good representation

An encoder turns an input into a vector. Write $x$ for an input photograph and $z=f(x)$ for the vector the encoder produces. If the vector has $d$ numbers, write $z\in\mathbb R^d$. We call $z$ an **embedding**. A useful embedding makes a later task easier. For example, the encoder might put healthy leaves on one side of a flat boundary in the vector space, where a simple classifier can separate them from diseased leaves using a small labeled dataset.

**Which changes should the encoder preserve?** Moving a leaf to another part of the photograph should leave its disease label unchanged. Moving it should change the location reported by a detector. Let $T$ be a transformation of the input, such as a shift. If $f(Tx)=f(x)$, the embedding is *invariant* to that change. If applying $T$ to the input predictably applies a corresponding transformation $T'$ to the output, so that $f(Tx)=T'f(x)$, the map is *equivariant*. In this example, $T'$ might shift the detector's coordinates by the same number of pixels. Decide which property the task requires before choosing training transformations. Removing color helps when camera lighting varies and color carries little signal. It can hurt when color distinguishes ripe fruit from unripe fruit.

**Which information should survive?** For discrete variables, mutual information $I(Z;Y)$ measures how much observing the embedding $Z$ reduces uncertainty about a target $Y$, on average. For a representation of input $X$, the information-bottleneck objective rewards retaining information about $Y$ and penalizes retaining information about $X$. It maximizes $I(Z;Y)-\beta I(Z;X)$, where $\beta\ge0$ controls the strength of the penalty. In self-supervised learning, we may have no labels for the eventual target, so we use the training task to encourage useful information to survive. An encoder that copies a discrete input preserves every detail, including background pixels. A simple classifier may still struggle to extract the label from the copy. A smaller vector that puts related examples near each other can be easier to use even though it preserves less information. For continuous variables, a deterministic encoder with a continuously distributed output can give infinite $I(Z;X)$, so an information penalty also needs a well-defined observation or noise model.

**What makes examples close?** For two embedding vectors $u$ and $v$, their dot product $u^\top v$ is the sum of products of corresponding entries. Their Euclidean norms $\lVert u\rVert$ and $\lVert v\rVert$ describe their lengths. Normalize each nonzero vector by dividing it by its length. The resulting vectors have length one. Their dot product is their cosine similarity, and their squared Euclidean distance simplifies to

```math
\lVert u-v\rVert^2
  = \lVert u\rVert^2+\lVert v\rVert^2-2u^\top v
  = 2-2u^\top v .
```

So a larger dot product gives a smaller distance, and the two methods rank candidates in the same order under unit normalization. If the original lengths contain useful information, such as a signal correlated with confidence, normalization throws that information away. Check whether the lengths carry useful signal before dropping them.

### Collapse

The central failure of self-supervised learning is collapse. If the objective only asks that two views of the same input map to similar representations, the constant map $f(x)=c$ achieves a perfect score. Complete collapse makes all representations identical. Dimensional collapse is subtler: representations vary, but only within a low-dimensional subspace, so most dimensions carry no information (Jing et al., 2022). Each method's design is best understood as a mechanism against collapse: negatives in contrastive learning, asymmetry and stop-gradients in BYOL and SimSiam, centering and sharpening in DINO, and variance and covariance regularization in VICReg and Barlow Twins.

**Diagnosing collapse.** Let $Z$ be the $B\times d$ matrix obtained by stacking $B$ embeddings, one per row, and subtracting the batch mean from every row. Centering is important here. If every row has the same value, the raw matrix can have rank one even though the examples have no variation at all. Track the per-coordinate standard deviations as well as the singular values $\sigma_i$ of $Z$. When $Z$ is nonzero, define

```math
p_i=\frac{\sigma_i}{\sum_j\sigma_j},\qquad
\mathrm{erank}(Z)=\exp\left(-\sum_{i:p_i>0}p_i\log p_i\right).
```

The weights $p_i$ are nonnegative and sum to one. If there are $r$ positive singular values, the entropy of these weights lies between zero and $\log r$. The lower bound follows from $-p_i\log p_i\ge0$. For the upper bound, the KL divergence from the weights to the uniform distribution on the $r$ positive entries is $\log r+\sum_i p_i\log p_i\ge0$. The effective rank is therefore between $1$ and $r$, with equality at the upper end when all positive singular values match. If $Z$ is zero, the weights are undefined, and the zero standard deviations already identify complete collapse. An almost collapsed model can have high effective rank when the variation that remains is spread evenly but has a tiny overall magnitude.

### Effective rank of embeddings and of their covariance

Some reports calculate effective rank from the covariance spectrum. This is a different diagnostic from the singular-value version above. With $B>1$ centered examples arranged in $Z$, the sample covariance is $C=Z^\top Z/(B-1)$. Write the singular value decomposition as $Z=U\Sigma V^\top$, where the columns of $U$ and $V$ are orthonormal. Then

```math
C = \frac{V\Sigma^\top U^\top U\Sigma V^\top}{B-1}
  = V\,\frac{\Sigma^\top\Sigma}{B-1}\,V^\top .
```

So the covariance eigenvalue in direction $i$ is $\lambda_i=\sigma_i^2/(B-1)$. Dividing those eigenvalues by their sum cancels the common factor $1/(B-1)$. It does not cancel the squaring. For singular values 3 and 1, the embedding version normalizes to $(3/4,1/4)$. The covariance version uses $(9/10,1/10)$. Exponentiating the two entropies gives about 1.75 and 1.38 respectively. Both indicate more than one active direction, and the covariance version falls closer to one because the leading direction carries most of the variance. Record which spectrum you used and report its overall scale as well.

### Evaluating representations

The standard protocols are linear probing (train only a linear classifier on frozen features; measures how linearly accessible information is), $k$-nearest-neighbour classification on frozen features (no training, sensitive to geometry), fine-tuning the whole network (measures the representation as an initialization, usually higher accuracy but less diagnostic), few-shot transfer, and retrieval metrics. Linear probing and fine-tuning can rank methods differently: masked autoencoders probe poorly but fine-tune well, while contrastive methods probe well. A pretext loss is only a proxy: reconstruction losses can be minimized by modelling low-level details irrelevant to semantics, and a model can be excellent at its pretext task and poor downstream. Evaluating invariances directly (does the representation change under a transformation that should not matter?) and equivariances (does it change predictably under one that should?) complements task metrics, as does checking for shortcuts, such as reliance on backgrounds or watermarks.

## Contrastive learning

### From pairs and triplets to InfoNCE

Start with a pair of inputs, such as two crops of one photograph. A **positive pair** contains inputs that training should bring together. A **negative pair** contains inputs that training should separate. Write $z_1$ and $z_2$ for the embeddings and $D=\lVert z_1-z_2\rVert$ for their distance. Let $y=1$ for a positive pair and $y=0$ for a negative pair. A **margin** $m>0$ specifies how far apart negatives should be. The pairwise loss is

```math
\ell=yD^2+(1-y)\max(0,m-D)^2 .
```

When $y=1$, the second term is zero and the loss is $D^2$. When $y=0$, the first term is zero. The remaining penalty is positive only if the negative pair is closer than $m$. With $m=1$ and $D=0.4$, the positive-pair loss is $0.4^2=0.16$ and the negative-pair loss is $(1-0.4)^2=0.36$. Once a negative distance reaches 1, it contributes no loss. (Hadsell, Chopra, and LeCun, 2006.)

A **triplet** adds a second comparison. Use the same input $a$ as the reference for a positive input $p$ and a negative input $n$. We want the squared negative distance to exceed the squared positive distance by at least $m$. Subtract the actual gap from the desired gap and keep only a positive shortfall:

```math
\ell=\max\big(0,\ \lVert f(a)-f(p)\rVert^2-\lVert f(a)-f(n)\rVert^2+m\big).
```

If the squared distances are 0.3 and 0.6 with a margin of 0.5, the gap is 0.3 and the loss is $0.5-0.3=0.2$. A negative with squared distance 0.9 already satisfies the margin and has zero loss. A *semi-hard* negative lies farther away than the positive but still violates the margin, as the 0.6 example does. Selecting such negatives can give training more useful comparisons. Check that the selected examples really are negative under the task definition. (Schroff, Kobak, and Philbin, 2015.)

**InfoNCE as a choice among candidates.** Use one reference embedding $z_i$, called the **anchor**, its paired embedding $z_i^+$, and $K$ candidate negatives $z_1^-,\ldots,z_K^-$. On unit-length embeddings, define the score $s(u,v)=u^\top v/\tau$. The positive constant $\tau$, called the temperature, controls how strongly score differences affect the probability. Turn the scores into probabilities by exponentiating each score and dividing by the sum of all exponentials. Then penalize low probability on the positive candidate by taking its negative log:

```math
\mathcal{L}_{\text{InfoNCE}}=-\log\frac{\exp\big(s(z_i,z_i^+)\big)}{\exp\big(s(z_i,z_i^+)\big)+\sum_{k=1}^{K}\exp\big(s(z_i,z_k^-)\big)}.
```

This is a softmax classification loss. Its possible classes are the candidates shown with this anchor. For example, give the positive score $\log 2$ and two negatives score 0 each. Their exponentials are 2, 1 and 1. The positive gets probability $2/4=1/2$, so the loss is $\log 2$. With all three scores equal, the positive gets probability $1/3$ and the loss is $\log 3$. (van den Oord, Li, and Vinyals, 2018.)

### Gradients and temperature

Let $p_j=\exp(s_j)/\sum_k\exp(s_k)$ over all candidates, with $s_j=z_i^\top z_j/\tau$. The loss is $-s_++\log\sum_k\exp(s_k)$. Differentiating the first term with respect to candidate logit $s_j$ gives $-1$ for the positive and zero otherwise. The derivative of the second term is $\exp(s_j)/\sum_k\exp(s_k)=p_j$. Each $s_j$ depends on the anchor $z_i$ through a linear dot product with derivative $z_j/\tau$. Holding the candidate vectors fixed and adding their contributions gives

```math
\frac{\partial\mathcal{L}}{\partial z_i}=\frac1\tau\Big(\sum_jp_jz_j-z_i^+\Big)=-\frac{1}{\tau}\Big((1-p_+)z_i^+-\sum_{j\neq+}p_jz_j\Big).
```

The anchor is pulled toward its positive with weight $1-p_+$ and pushed from each negative with weight $p_j$. Negatives that are currently similar to the anchor receive large $p_j$: InfoNCE performs soft hard-negative mining automatically. The temperature controls how concentrated this weighting is. A small $\tau$ sharpens the softmax so the hardest negatives dominate, which encourages uniformly spread embeddings and fine discrimination but amplifies the effect of false negatives and noise; a large $\tau$ spreads gradient over many negatives and tolerates near-duplicates. The $1/\tau$ factor also scales the gradient's magnitude. Typical values are 0.05 to 0.2; CLIP learns $\tau$ (Chapter 26).

Normalization matters. Without it, the loss could be reduced by inflating norms, which scales all similarities, and very small pre-normalization norms make the normalization's gradient blow up (the gradient of $u/\Vert u\Vert$ scales as $1/\Vert u\Vert$). Wang and Isola (2020) decomposed contrastive objectives on the sphere into alignment (positives close) and uniformity (embeddings spread uniformly over the sphere), and showed that both correlate with downstream performance.

### InfoNCE, density ratios, and mutual information

Suppose the anchor is a draw $X$ and there are $n=K+1$ candidates $Y_1,\ldots,Y_n$. Choose the positive index $J$ uniformly. Draw $Y_J$ from $p(y\mid X)$, and draw the other candidates independently from the marginal $p(y)$. The following claim uses these sampling assumptions. For any fixed $x$, assume the conditional has a density relative to the marginal and let $r(x,y)=p(y\mid x)/p(y)$ on the marginal's support.

To find the correct softmax target, calculate the likelihood of each hypothetical index $j$. Under $J=j$, the joint candidate density is $p(y_j\mid x)\prod_{i\ne j}p(y_i)$. Divide every candidate-index likelihood by the same factor $\prod_i p(y_i)$. By Bayes' rule, the posterior probability that index $j$ is positive is then $r(x,y_j)/\sum_i r(x,y_i)$. An unrestricted softmax scorer can represent this posterior with scores $\log r(x,y_j)$, taking a limit at a zero ratio.

The same setup gives a mutual-information bound. Write $W=(X,Y_1,\ldots,Y_n)$. Let $P$ denote the experiment above. Let $Q$ have the same law for $X,J$, with every candidate drawn from the marginal independently. Their joint ratio is $r(X,Y_J)$. Since $(X,Y_J)$ under $P$ is a real pair, the expected log ratio is $I(X;Y)$, the mutual information of that pair. Now split the joint log ratio into the ratio for $W$ and the ratio for $J$ given $W$. This gives

```math
I(X;Y)=D_{\mathrm{KL}}(P_W\Vert Q_W)
       +\mathbb E_{P_W}\!\left[D_{\mathrm{KL}}\big(P(J\mid W)\Vert \mathrm{Uniform}(1,\ldots,n)\big)\right].
```

The first term is nonnegative. Expanding the second term gives $\log n-H_P(J\mid W)$, where $H_P(J\mid W)=\mathbb E_P[-\log P(J\mid W)]$. A learned softmax probability $\hat p(J\mid W)$ has cross-entropy $\mathcal L=\mathbb E_P[-\log\hat p(J\mid W)]$. Its excess above $H_P(J\mid W)$ is the expected KL divergence from the true posterior to the learned probabilities, so $\mathcal L\ge H_P(J\mid W)$. Combining the inequalities gives $I(X;Y)\ge\log(K+1)-\mathcal L$. The loss on the right is the population average under this candidate experiment. The lower bound cannot exceed $\log(K+1)$ even if the classifier identifies the positive perfectly.

**Quick exercise.** There are four candidates. The positive has logit $\log 3$ and each negative has logit $0$. What are the positive probability and the loss? If all four logits are $0$, what changes?

**Solution.** The denominator is $3+1+1+1=6$, so the positive has probability $1/2$ and the loss is $\log 2$. With all logits equal, the probability is $1/4$ and the loss is $\log 4$. This is the loss of uniform guessing, which supplies a zero lower bound when it is also the expected loss.

For transfer, a pretraining task also has to reward the right distinctions. Two almost identical image crops may allow the model to match color histograms. Two crops with no shared subject may leave very little evidence that they belong together. Cropping and color jitter change the cues that the encoder can use. The best setting depends on the downstream task. If the task is to identify ripe fruit, removing color information can make the representation worse.

### SimCLR

SimCLR (Chen et al., 2020) takes a batch of $N$ images, creates two augmented views of each ($2N$ views), passes them through an encoder (a ResNet) and a small projection MLP, normalizes the outputs, and applies InfoNCE where each view's positive is the other view of the same image and its negatives are the remaining $2N-2$ views (the NT-Xent loss). The loss is symmetric over both views. The projection head is discarded after training, and the encoder's output (before the projection) is used downstream; the representation before the head performs better, presumably because the head discards information that the contrastive task makes irrelevant (such as augmentation-specific details) but downstream tasks need. SimCLR benefits from large batches (thousands) because more negatives enrich the discrimination task and raise the ceiling of the mutual-information lower bound, from long training, and from strong augmentation.

**Batch size is not unconditionally better.** More negatives increase the number of false negatives (other images of the same class are treated as negatives), and very large batches shift optimization dynamics. A false negative's gradient pushes semantically similar images apart; debiased contrastive losses correct the expected contribution of false negatives under a class-prior assumption, and supervised contrastive learning, when labels exist, treats all same-class examples as positives.

### When a batch labels the wrong pair as negative

A **false negative** is a pair the loss pushes apart even though the task treats it as a match. If an image has two valid captions and the batch design designates only one as positive, the other caption is a false negative. Before deciding how to change the loss, ask whether the task rewards giving credit for any correct match or learning to retrieve each known match.

Suppose an image has two correct captions and one unrelated caption. Let the exponentials of their scores be 3, 2 and 1, so that the denominator is 6. With the first correct caption as the only target, the loss is $-\log(3/6)=\log 2$. The second caption appears only in the denominator, so increasing its score worsens that loss. If the task gives credit for returning **either** correct caption, add both probabilities and use $-\log((3+2)/6)=\log(6/5)$. A different objective averages the negative log-probabilities of the two targets, giving $-\big(\log(3/6)+\log(2/6)\big)/2$. That objective rewards giving each known match probability, since assigning probability zero to either would make its loss infinite. A batch that accidentally duplicates a training item can create this problem even when the dataset stored each item only once.

**Choose negative examples that answer the task.** In-batch negatives reuse the other examples already encoded for the batch. A batch drawn from the same product family or label can contain many near-duplicates. As a simple model, suppose the anchor comes from a class with population share $q$ and each negative candidate is drawn independently from that same population. The chance a candidate shares the anchor's class is $q$, so with $K$ candidates the expected same-class count is $Kq$. This matters if class identity defines a true match. With 20 candidates, a class making up half the dataset sees 10 same-class candidates on average, while a class making up one tenth sees 2. Report how batches are formed and compare retrieval by class when the sample is imbalanced.

An alternative is **offline hard-negative mining**. Train an initial encoder, use it to index the training corpus, and retrieve high-scoring candidates that do not match each anchor. Check candidate identities and any available relevance labels before using them in another round of training. Refresh the index if the encoder changes enough that its neighbours no longer reflect the current model. A **class proxy** is a learned vector standing in for a class. A proxy-based loss compares an example with these vectors instead of searching over individual training items. With unit vectors and a softmax over dot products, the class proxies act like the weight vectors of a cosine classifier. Individual comparison examples still help when a class has several distinct groups that a single vector would represent poorly.

### MoCo: momentum encoders and queues

MoCo (He et al., 2020) decouples the number of negatives from the batch size. Negatives come from a queue of embeddings from recent batches, encoded by a key encoder whose weights are an exponential moving average of the query encoder's, $\theta_k\leftarrow m\theta_k+(1-m)\theta_q$ with $m=0.999$. The slowly moving key encoder keeps queued embeddings consistent with each other even though they were computed at different steps; a queue filled by the rapidly changing query encoder itself would contain inconsistent, stale keys. The trade-off is staleness versus queue size. An EMA with decay $m$ has an effective memory of about $1/(1-m)$ steps, 1,000 for $m=0.999$.

### Distributed contrastive learning

The contrastive loss over a global batch needs every embedding on every device. Each device computes its local embeddings, an all-gather collects all of them, and each device computes the loss for its local anchors against all candidates. Gradients must flow through the gathered embeddings of other devices; a plain `all_gather` returns tensors detached from the autograd graph, so implementations use a differentiable all-gather (whose backward is a reduce-scatter of the gradients) and compute a mean loss for local anchors. Symmetric losses on the other ranks do not repair a detached gather: remote candidates still affect each anchor's softmax gradient, but gradients from remote anchors into a candidate's encoder are missing. The derivation below accounts for both paths and DDP's averaging. The similarity matrix is $B_{\text{global}}\times B_{\text{global}}$, so memory grows quadratically with the global batch; chunked computation (processing the softmax in blocks with a running log-sum-exp) and sharding candidates across devices keep it manageable. BatchNorm in the encoder leaks information between the views through batch statistics, letting the model identify positives by statistics rather than content; SimCLR uses global BatchNorm across devices, and MoCo shuffles samples between devices.

## Non-contrastive methods

Contrastive methods need many negatives and suffer from false negatives. Non-contrastive methods learn from positive pairs only and prevent collapse by other means.

### BYOL and SimSiam: asymmetry and stop-gradient

BYOL (Grill et al., 2020) has an online network (encoder, projector, and an extra predictor $q$) and a target network (encoder and projector only) whose weights are an EMA of the online network's. For two views $v,v'$, it minimizes

```math
\mathcal{L}=\Big\Vert\overline{q(z_\theta(v))}-\overline{z_\xi(v')}\Big\Vert^2=2-2\frac{q(z_\theta(v))^\top z_\xi(v')}{\Vert q(z_\theta(v))\Vert\thinspace \Vert z_\xi(v')\Vert},
```

with bars denoting normalization, symmetrized over the two views, and gradients flowing only into the online network. The target is treated as a constant: a stop-gradient. The target network starts from the online weights and follows them slowly.

Why does BYOL not collapse, when the constant solution has zero loss? It is not because collapse is impossible: it is a fixed point of the objective. The dynamics avoid it. SimSiam (Chen and He, 2021) showed that the EMA is not necessary: with a predictor and a stop-gradient on one branch, a Siamese network with shared weights does not collapse, while removing either the predictor or the stop-gradient collapses immediately. One explanation is that the stop-gradient turns the method into an alternating optimization, like EM: one step fixes the targets and fits the predictions, the other updates the targets, and this procedure does not follow the gradient of any objective that collapse minimizes. Analyses of linear models (Tian, Chen, and Ganguli, 2021) show that the predictor learns to align with the eigenspace of the representation's correlation matrix, and the dynamics preserve directions with large eigenvalues while letting small ones decay, so non-trivial representations are stable fixed points when the predictor's learning rate and weight decay are balanced. In PyTorch, the stop-gradient is `.detach()`, and the EMA update must happen outside the autograd graph, under `torch.no_grad()`. EMA momentum in BYOL (a weight average) is distinct from optimizer momentum (a gradient average).

### DINO: self-distillation with centering and sharpening

DINO (Caron et al., 2021) trains a student network to match a teacher network's output distribution over $K$ prototypes (a softmax over a $K$-dimensional head, with $K$ in the tens of thousands), where the teacher is an EMA of the student and sees global crops while the student also sees small local crops (multi-crop):

```math
\mathcal{L}=-\sum_kP_t(x)_k\log P_s(x')_k,\qquad P_t=\mathrm{softmax}\big((g_t(x)-c)/\tau_t\big),\quad P_s=\mathrm{softmax}\big(g_s(x')/\tau_s\big).
```

Two opposing operations prevent collapse. Sharpening the teacher with a low temperature $\tau_t$ (0.04 to 0.07) pushes its outputs toward confident, near-one-hot distributions, which alone would collapse to a single prototype. Centering subtracts a running mean $c$ of the teacher's outputs, which pushes toward uniform outputs and alone would collapse to the uniform distribution. Together they balance: each input is assigned confidently, but different inputs use different prototypes. DINO can be read as online clustering in which the teacher provides soft assignments. Its vision Transformer features show emergent object segmentation in attention maps, and DINOv2, trained on curated data at scale, provides general-purpose visual features competitive with supervised and multimodal models.

### Redundancy reduction: Barlow Twins and VICReg

**Barlow Twins** (Zbontar et al., 2021) computes the $d\times d$ cross-correlation matrix $C$ between the batch-standardized embeddings of two views, $C_{ij}=\frac{1}{N}\sum_bz^A_{b,i}z^B_{b,j}$, and minimizes

```math
\mathcal{L}=\sum_i(1-C_{ii})^2+\lambda\sum_{i\neq j}C_{ij}^2.
```

The diagonal term makes each feature invariant across views (correlation 1), and the off-diagonal term decorrelates different features, so that they carry non-redundant information. A constant representation cannot satisfy the diagonal term: standardization divides by each feature's standard deviation, so a constant feature has undefined correlation, and the per-dimension variance must be positive for the loss to be minimized. The objective approximates whitening the representation, which is why it resists dimensional collapse.

**VICReg** (Bardes, Ponce, and LeCun, 2022) makes the three requirements explicit as separate terms on the embeddings $Z,Z'$ of two views:

```math
\mathcal{L}=\lambda\underbrace{\frac1N\sum_b\Vert z_b-z'_b\Vert^2}_{\text{invariance}}+\mu\underbrace{\big[v(Z)+v(Z')\big]}_{\text{variance}}+\nu\underbrace{\big[c(Z)+c(Z')\big]}_{\text{covariance}},
```

with the variance term $v(Z)=\frac1d\sum_j\max\big(0,\gamma-\sqrt{\mathrm{Var}(z_{\cdot j})+\epsilon}\big)$, a hinge keeping each dimension's standard deviation above $\gamma=1$, and the covariance term $`c(Z)=\frac1d\sum_{i\neq j}\mathrm{Cov}(Z)_{ij}^2`$, decorrelating dimensions. The variance term prevents complete collapse; the covariance term prevents dimensional collapse, since highly correlated dimensions would otherwise all encode the same information. Covariance alone is not enough: decorrelated dimensions can still all be nearly constant. Both terms use batch statistics. Centering $N$ rows makes their sum zero, so the centered data matrix and its covariance have rank at most $N-1$. When $d>N-1$, a diagonal covariance can still have zero off-diagonal penalty if some dimensions have zero variance. It cannot be diagonal with positive variance in all $d$ dimensions, because that would give full rank. The variance and covariance losses therefore pull against each other on a small batch. Distributed VICReg gathers embeddings across devices to compute these statistics. Non-contrastive methods are typically less sensitive to batch size than contrastive ones because they have no explicit negatives, though they still depend on batch statistics.

**A unified view.** Contrastive and non-contrastive objectives are closer than they look: on normalized embeddings, InfoNCE's uniformity term and VICReg's variance-covariance terms both push representations to fill the available space, while their alignment and invariance terms make views agree. Garrido et al. (2023) showed that with appropriate hyperparameters they behave similarly; the differences lie in what statistics they use (pairs within a batch versus dimensions across a batch).

## Masked modelling

### Masked language modelling

BERT (Devlin et al., 2019) masks 15% of input tokens and trains a bidirectional Transformer encoder to predict them from context, with cross-entropy computed only at masked positions (normalized by the number of masked tokens, which must be computed globally across devices to weight examples correctly). Of the selected positions, 80% are replaced by a [MASK] token, 10% by a random token, and 10% left unchanged. The mix reduces the mismatch between pretraining, where [MASK] appears, and fine-tuning, where it never does; and because unchanged tokens are also predicted, the model must build a good representation for every token, not only for masked ones. Bidirectional attention makes BERT an excellent encoder for classification, tagging, and retrieval, where the whole input is available.

BERT is not a natural generator. MLM predicts each masked token independently given the unmasked ones, so it learns conditionals $p(x_i\mid x_{\setminus M})$ that need not be consistent with any joint distribution, and it does not define a normalized likelihood for whole sequences. Generating from it requires iterative refinement or Gibbs-like sampling. Masking more tokens per example makes the independence assumption more damaging, since masked tokens that depend on each other (both words of "New York") are predicted separately. Whole-word masking (masking all subword pieces of a word) and span masking (SpanBERT) make prediction harder and more semantic; T5's span corruption replaces spans with sentinel tokens and trains an encoder-decoder to generate the missing spans. Next-sentence prediction in the original BERT was later found unhelpful (RoBERTa), and RoBERTa also showed that dynamic masking (resampling masks each epoch), more data, and longer training matter. MLM learns from only 15% of tokens per sequence, while a causal language model gets a prediction target at every position, a denser signal.

**ELECTRA** (Clark et al., 2020) replaces masked prediction with replaced-token detection. A small generator (an MLM) fills masked positions with plausible tokens, and the main model, the discriminator, classifies every token as original or replaced. Every position provides a training signal, making ELECTRA far more compute-efficient than BERT. The generator must be weaker than the discriminator (about a quarter to a half its size): a too-weak generator produces obvious replacements, while a too-strong one produces replacements that are often correct or indistinguishable, making the task uninformative. The generator is trained by maximum likelihood, not adversarially.

**Why masking teaches representations.** Masked prediction is denoising (Vincent et al., 2008): to reconstruct missing parts from context, the model must learn the dependencies in the data. What it learns depends on the masking pattern, which encodes assumptions about which parts are predictable from which.

### Masked image modelling and MAE

Images are far more redundant than text: a missing patch can often be inferred by interpolating its neighbours, which teaches little. The masked autoencoder (MAE; He et al., 2022) therefore masks a very high ratio, 75% of patches, at random. A ViT encoder processes only the 25% visible patches, without mask tokens, and a lightweight Transformer decoder receives the encoded visible patches plus mask tokens at the masked positions (with positional embeddings for all positions, restored to the original order using the saved permutation, `ids_restore`) and reconstructs the pixels of the masked patches. The loss is the mean squared error on masked patches only, with each target patch's pixels normalized by that patch's mean and variance, which emphasizes local structure over absolute brightness and improves representations.

The high masking ratio makes the task require semantic understanding rather than interpolation, and it gives MAE a large systems advantage: the encoder processes only a quarter of the tokens, so pretraining is roughly three times faster and uses less memory. MAE representations probe linearly worse than contrastive ones but fine-tune very well and scale with model size. Positional information must be applied before dropping tokens, so that each visible patch knows where it came from, and the decoder must know where each masked patch belongs.

**Targets matter.** Pixel reconstruction spends capacity on low-level details and, with squared error, averages over uncertainty, producing blurry predictions of ambiguous regions (Chapter 22). BEiT predicts discrete visual tokens from a pretrained tokenizer (a dVAE) at masked positions, a more semantic target. iBOT and data2vec predict an EMA teacher's features at masked positions, combining masked modelling with self-distillation. Teacher-feature targets handle ambiguity better because the teacher's features already abstract away unpredictable details, but they can propagate the teacher's biases, and an online teacher can drift, so target quality and stability must be monitored.

## Joint-embedding predictive architectures

A joint-embedding predictive architecture (JEPA) predicts the representation of a target from the representation of a context, rather than predicting the target's pixels or tokens (LeCun, 2022). It sits between the two families above. Like masked modelling it is a prediction task, so it needs no hand-designed augmentations or negative pairs; like the joint-embedding methods it compares representations rather than inputs, so it does not have to model every detail of the input. This section develops the idea from its energy-based motivation through I-JEPA, the theory of what representation-space prediction learns, collapse, video and action-conditioned world models, the regularized variant LeJEPA, and the uses outside vision. Interviews at laboratories that work on world models probe each of these, usually by asking why the design choices are needed rather than what they are.

### Three ways to learn from a pair of views

Take an input split into a context $x$ and a target $y$: two crops of an image, the visible and the masked part of a video, a sentence and its code translation. Write $s_x=f_\theta(x)$ and $s_y=f_{\bar\theta}(y)$ for their representations. Three objectives use the pair.

A **generative** (reconstruction) objective predicts $y$ itself from $s_x$, as MAE does. The model must spend capacity on every detail of $y$, including details that cannot be predicted from $x$; with a squared loss, it predicts their conditional mean, which is blurry where the target is uncertain (Chapter 22).

A **joint-embedding** objective asks that $s_x$ and $s_y$ be similar, as SimCLR, BYOL, DINO and VICReg do. The representation becomes invariant to whatever differs between $x$ and $y$, which is why the augmentations define what is learned (Question 4 below).

A **joint-embedding predictive** objective asks that a predictor $g_\phi$ map $s_x$, together with information about where or when the target is, to $s_y$. The representation need not be invariant to the difference between $x$ and $y$, because the predictor can model the transformation; and it need not encode unpredictable detail, because the target is itself a representation that can discard it.

LeCun's position paper states all three in energy-based terms. An energy $E(x,y)$ should be low for compatible pairs and high for incompatible ones; for a JEPA it is the prediction error

```math
E(x,y)=\min_{z}\thinspace D\big(s_y,\thinspace g_\phi(s_x,z)\big),
```

where the optional latent variable $z$ carries what the context cannot determine (which of several plausible futures occurs) and $D$ is a distance. Collapse is the degenerate solution in which the energy is low everywhere: a constant encoder makes every pair compatible. Two families of training methods prevent it. *Contrastive* methods push up the energy of selected incompatible pairs (negatives). *Regularized* methods limit the volume of input space that can have low energy, either explicitly (VICReg's variance and covariance terms, SIGReg below) or implicitly through architectural asymmetry (stop-gradient, a predictor, and an exponential moving average teacher, as in BYOL). The latent $z$ needs the same care: if it can carry arbitrary information, the predictor can explain any target and the energy is again flat, so its information content must be limited, for example by making it low-dimensional, sparse, or noisy.

### I-JEPA in detail

I-JEPA (Assran et al., 2023) applies the idea to images with Vision Transformers and no augmentations beyond the masking.

**Architecture.** The context encoder $f_\theta$ is a ViT that processes only the context patches. The target encoder $f_{\bar\theta}$ has the same architecture, processes the full image, and is an exponential moving average of the context encoder, $\bar\theta\leftarrow m\bar\theta+(1-m)\theta$ with $m$ increased from 0.996 to 1 during training; it receives no gradient. The predictor $g_\phi$ is a narrower ViT. For each target block it receives the context tokens together with one learnable mask token per target patch, each carrying the positional embedding of the patch to be predicted, and outputs a prediction for each.

**Masking.** Four target blocks are sampled per image, each covering 15 to 20 percent of the patch grid with aspect ratio between 0.75 and 1.5; the context is one large block covering 85 to 100 percent of the image with every target patch removed, so that the task cannot be solved by copying. The design matters: targets must be large enough to be semantic (a single patch can be predicted from its neighbours by low-level continuity), and the context must be large and spatially spread so that the targets are predictable at all. With these settings, the sampler in the laboratory leaves about half the grid as context and puts about half inside the union of the targets.

**Loss.** With target patches indexed by $i$ in blocks $B_1,\ldots,B_4$,

```math
\mathcal{L}(\theta,\phi)=\frac14\sum_{k=1}^{4}\frac{1}{\vert B_k\vert}\sum_{i\in B_k}\Big\Vert g_\phi\big(f_\theta(x_C),\thinspace\mathrm{pos}_i\big)-\mathrm{sg}\big(f_{\bar\theta}(x)_i\big)\Big\Vert_2^2,
```

where $\mathrm{sg}$ is the stop-gradient. The predictor must be told where each target is; without the positional tokens the task is ill-posed, since the same context is compatible with many targets at different locations.

**Cost and results.** Because the context encoder sees only part of the image and there are no augmented views, training is cheap: the paper trained a ViT-H/14 on ImageNet in under 72 hours on 16 A100 GPUs. It reports competitive linear-probe and low-shot classification, and better results than augmentation-based joint-embedding methods on low-level tasks such as object counting and depth prediction on CLEVR, consistent with the idea that the representation keeps spatial information that invariance objectives discard.

### What representation-space prediction learns: a solvable model

The informal argument, that predicting representations lets the model ignore unpredictable detail, has a precise version for deep linear networks (Littwin et al., 2024). The model is small enough to solve, and its conclusion explains a measurable difference between JEPA and MAE.

**Setting.** Let $x,y\in\mathbb{R}^d$ be two views, centred, with diagonal covariances $\mathbb{E}[x_ix_i]=\sigma_i^2$ and cross-covariance $\mathbb{E}[y_ix_i]=\lambda_i$. Define the regression coefficient

```math
\rho_i=\frac{\lambda_i}{\sigma_i^2},
```

the slope of the best linear prediction of $y_i$ from $x_i$. A feature with large $\lambda_i$ covaries strongly between views; a feature with large $\rho_i$ is one whose target value is well predicted from the context. A noisy pixel-level feature can have large variance and covariance but small $\rho$. The encoder is a deep linear network $\bar W=W_L\cdots W_1$ and the predictor is linear, $V$. The two objectives are

```math
\mathcal{L}_{\mathrm{JEPA}}=\tfrac12\thinspace\mathbb{E}\big\Vert V\bar Wx-\mathrm{sg}(\bar W)y\big\Vert^2,\qquad \mathcal{L}_{\mathrm{MAE}}=\tfrac12\thinspace\mathbb{E}\big\Vert V\bar Wx-y\big\Vert^2.
```

**Reduced dynamics.** With small balanced initialization $W_a(0)=\epsilon^{1/L}U_a$ ($U_a$ orthogonal, $0< \epsilon\ll1$) and gradient flow, the problem decouples into one scalar per feature, $\bar w_i(t)=\Vert\bar We_i\Vert$, which obeys

```math
\text{JEPA: }\ \dot{\bar w}=\lambda\thinspace\bar w^{3-1/L}-\frac{\lambda}{\rho}\thinspace\bar w^{3},\qquad \text{MAE: }\ \dot{\bar w}=\lambda\thinspace\bar w^{2-1/L}-\frac{\lambda}{\rho}\thinspace\bar w^{3}.
```

**Fixed points.** Setting the right-hand sides to zero and dividing by the common nonzero factor: for JEPA, $\bar w^{-1/L}=\rho^{-1}$, so $\bar w_\infty=\rho^L$; for MAE, $\bar w^{1+1/L}=\rho$, so $\bar w_\infty=\rho^{L/(L+1)}$. Both encoders end with larger weight on more predictable features, but the JEPA encoder suppresses low-$`\rho`$ features much more strongly as depth grows: with $L=2$ and $\rho=0.3$, JEPA's weight is $0.09$ and MAE's is $0.45$.

**Order of learning.** The more important difference is in time. Define $t^\ast$ as the time at which $\bar w$ reaches a fixed fraction of its final value. Integrating the ODEs, MAE's critical time is $t^\ast_{\mathrm{MAE}}=\frac{L}{\lambda(L-1)\epsilon^{(L-1)/L}}+\Theta(1)$ for $L>1$: to leading order it depends only on $\lambda$, so features with equal covariance are learned together however noisy they are. JEPA's critical time is

```math
t^\ast_{\mathrm{JEPA}}=\frac1\lambda\sum_{n=1}^{2L-1}\frac{L}{n\thinspace\rho^{2L-n-1}\thinspace\epsilon^{n/L}}+\Theta(\log\epsilon),
```

whose next-to-leading term grows with $1/\rho$. For two features with equal $\lambda$ and $\rho'>\rho$, the ratio of JEPA's critical times is $1+\frac{2L-1}{2L-2}\big(\frac1\rho-\frac1{\rho'}\big)\epsilon^{1/L}+\Theta(\epsilon^{2/L})$: the more predictable feature is learned first, and the effect strengthens with depth. JEPA therefore has an implicit bias toward *influential* features, those with large regression coefficients, while MAE has a bias toward features with large covariance, even when they are noisy.

The laboratory below trains both objectives by gradient descent on the population loss with $L=2$, $\epsilon=0.01$, $\lambda=(0.5,0.5)$ and $\rho=(0.9,0.3)$. The JEPA weights converge to $(0.81,0.09)=\rho^2$ and MAE's to $(0.93,0.45)=\rho^{2/3}$. JEPA reaches half of its final weight on the low-$`\rho`$ feature 1.36 times later than on the high-$`\rho`$ one, against 1.33 from the first-order formula. MAE reaches it on the high-$`\rho`$ feature slightly *later* (ratio 0.94), because the target values differ.

**What this does and does not establish.** The result is a theorem about linear encoders, diagonal (simultaneously diagonalizable) statistics, small initialization, and gradient flow. It does not prove that a ViT trained by I-JEPA learns semantic features first. It does give a concrete mechanism for the empirical observation that representation-space prediction is less driven by high-variance low-level detail than pixel reconstruction, and it predicts that the effect depends on encoder depth, which the paper also reports: with a shallow encoder the bias largely disappears.

### Collapse and the stop-gradient

In the same linear model, remove the stop-gradient so that the target branch is also trained. The loss becomes $\frac12\mathbb{E}\Vert V\bar Wx-\bar Wy\Vert^2$, which is zero at $\bar W=0$ for every predictor: collapse is a global minimizer, and gradient descent finds it. The laboratory confirms that without the stop-gradient both encoder weights shrink to below $10^{-3}$. With the stop-gradient, the parameter updates are no longer the gradient of any single function of all parameters (the target is treated as a constant at each step but moves with the encoder), so "the collapsed solution has zero loss" does not imply "gradient descent goes there". The non-collapsed fixed points $\rho^L$ are attractors of the stop-gradient dynamics from small positive initialization.

The analysis of BYOL and SimSiam by Tian, Chen and Ganguli (2021) gives the corresponding picture for linear networks with a linear predictor: the predictor's eigenvectors align with those of the correlation matrix of the online representations, after which each eigenmode evolves on its own, and the weight decay and the predictor's relative learning rate decide whether a mode survives or decays to zero. Decayed modes are dimensional collapse. The practical consequences carry over to JEPAs: the EMA rate must be slow enough that the target does not chase the online network into the trivial solution, the predictor's learning rate and weight decay matter, and collapse must be monitored rather than assumed absent. A constant representation is perfectly predictable, so a falling JEPA loss is not evidence of learning. Track the per-dimension standard deviation and the effective rank of the target embeddings over a large batch (Section on collapse at the start of the chapter); RankMe (Garrido et al., 2023) shows that the effective rank of the representation correlates with downstream performance across many self-supervised methods, which makes it a label-free model-selection signal.

### Video: V-JEPA and V-JEPA 2

Video is where prediction in representation space has the clearest advantage, because most pixel detail of a future frame (texture, lighting, the motion of leaves) is unpredictable and irrelevant to what happens.

**V-JEPA** (Bardes et al., 2024) predicts the representations of masked spatio-temporal regions of a clip from the visible ones, with masks that remove the same spatial blocks across all frames so that the target cannot be copied from a neighbouring frame (the same temporal-redundancy argument as for VideoMAE in Chapter 153). Its loss is an $\ell_1$ distance to the EMA target encoder's features, and the encoder is evaluated frozen with an attentive probe, a small cross-attention layer that pools the patch features, because a linear probe on mean-pooled features discards spatial and temporal structure.

**V-JEPA 2** (Assran et al., 2025) scales the recipe. The encoder grows from ViT-L (300 million parameters) to ViT-g (over one billion); patches become $2\times16\times16$ tubelets with three-dimensional rotary position embeddings; and the data mix, VideoMix22M, has about 22 million samples and over one million hours of video together with ImageNet images. Training uses a warmup-constant-decay schedule, and the resolution increases only in the final cooldown: the warmup and constant phases use 16 frames at $256\times256$, the last 12,000 iterations use 64 frames at $384\times384$, which the paper reports reduces GPU time 8.4-fold relative to training at the final resolution throughout. The paper reports 77.3 percent top-1 accuracy on Something-Something v2, a benchmark that requires motion understanding; 39.7 recall-at-5 on Epic-Kitchens-100 action anticipation; and, after alignment with a language model at the 8-billion-parameter scale, 84.0 on PerceptionTest and 76.9 on TempCompass. These are the authors' reported numbers on benchmarks they chose, and comparisons across papers depend on probe and resolution choices.

### Action-conditioned world models and planning in representation space

A world model predicts how the state of the environment changes in response to actions (Chapter 30). An action-conditioned JEPA does this in representation space: given the current representation $z_k$ and an action $a_k$, the predictor outputs $\hat z_{k+1}=P_\phi(z_k,a_k)$.

**V-JEPA 2-AC.** The V-JEPA 2 encoder is frozen and a new 300-million-parameter predictor (24 Transformer layers) is trained on about 62 hours of unlabelled robot video from the DROID dataset, roughly 23,000 trajectories including failures, with no reward and no task labels. Actions are seven-dimensional changes of the end-effector state between frames; the predictor attends block-causally, so the patches of each time step see the action, the end-effector state, and the patches of the same and earlier steps. The loss sums two terms. A *teacher-forcing* term predicts each next representation from the true previous one over 15 steps; a *rollout* term feeds the predictor its own predictions for two steps. The rollout term exists for the reason exposure bias matters in sequence models (Chapter 30): at planning time the predictor consumes its own outputs, and a model trained only on true inputs can drift off the manifold of real representations after one step.

**Planning as energy minimization.** A goal is given as an image, encoded to $z_g$. The planner searches for an action sequence whose predicted outcome is closest to the goal,

```math
\hat a_{1:T}=\arg\min_{a_{1:T}}\thinspace E(a_{1:T})=\arg\min_{a_{1:T}}\Big\Vert P_\phi(a_{1:T};z_k)-z_g\Big\Vert_1,
```

with the cross-entropy method (CEM): sample action sequences from a Gaussian, keep the lowest-energy elite fraction, refit the Gaussian to the elites, repeat, and execute only the first action before replanning (model-predictive control). The paper constrains each action to an $\ell_1$ ball of radius 0.075, about 13 centimetres of displacement, and plans with 800 samples, 10 iterations and horizon 1, at 16 seconds per action. Deployed without any data from the test robots, it reports reaching within 4 centimetres of goal positions and pick-and-place success of 80 percent for a cup and 65 percent for a box averaged over two laboratories, while in the laboratory where a video-generation world model (Cosmos) was also tested, that model succeeded in 0 percent of pick-and-place attempts and needed 4 minutes per action.

**Why constrain the planner.** A planner optimizes against the model, so it seeks the model's errors: any action sequence for which the predictor is wrong in the favourable direction looks excellent. Small action radii, short horizons, sampling-based optimizers that do not follow sharp gradients of the predictor, and replanning after every step all limit this exploitation. The same issue appears in model-based RL as model exploitation (Chapter 30) and in reward hacking (Chapter 35).

**Relation to other world models.** Dreamer learns a latent state with a reconstruction and KL objective, so its latent must explain pixels. MuZero learns a latent trained only to predict rewards, values and policies, so its latent need not describe the scene at all. A JEPA world model sits between them: its latent is trained to be predictable and informative about the future representation, with no pixel decoder and no reward. DINO-WM (Zhou et al., 2025) shows that frozen features from a pretrained image encoder (DINOv2) plus a learned latent predictor suffice for zero-shot goal-reaching by model-predictive control in navigation and manipulation tasks. The open problems are long horizons (a one-step planner cannot solve tasks that require moving away from the goal first) and goal specification (an image goal is not a language instruction). LeCun's hierarchical JEPA proposal, in which higher levels predict over longer horizons with more abstract representations, addresses the first; it is a research programme, not a demonstrated system at scale.

### LeJEPA: replacing heuristics with an explicit distribution target

The EMA teacher, stop-gradient and predictor work, but they are heuristics with sensitive hyperparameters. LeJEPA (Balestriero and LeCun, 2025) removes all three and prevents collapse with an explicit regularizer.

**Which embedding distribution to aim for.** The paper argues that the isotropic Gaussian is the best distribution for embeddings when the downstream task is unknown. Its supporting results are specific. For a ridge-regularized linear probe, anisotropic embeddings with the same span and total energy have larger bias for some downstream target, and with no regularization the estimator's total variance is minimized by isotropic embeddings. For $k$-NN and kernel regression probes, under a constraint on the trace of the covariance, the isotropic Gaussian uniquely minimizes the integrated squared bias. The general slogan, that it minimizes downstream risk, is a summary of these bias and variance results under their assumptions, not a theorem about every task.

**Testing Gaussianity in high dimension by slicing.** Matching a $d$-dimensional distribution is hard; matching one-dimensional distributions is easy. The Cramér-Wold theorem says two distributions are equal if and only if all their one-dimensional projections are equal. SIGReg (sketched isotropic Gaussian regularization) projects the batch of embeddings onto random unit directions $a\in\mathbb{A}$, resampled at every step, and applies a univariate goodness-of-fit statistic $T$ to each projection:

```math
\mathrm{SIGReg}\big(\mathbb{A},\lbrace z_n\rbrace\big)=\frac{1}{\vert\mathbb{A}\vert}\sum_{a\in\mathbb{A}}T\big(\lbrace a^\top z_n\rbrace_{n=1}^{N}\big).
```

The recommended statistic is the Epps-Pulley test, which compares the empirical characteristic function $\hat\varphi(t)=\frac1N\sum_n e^{\mathrm{i}t\thinspace a^\top z_n}$ with the standard Gaussian's $e^{-t^2/2}$:

```math
T=N\int_{-\infty}^{\infty}\big\vert\hat\varphi(t)-e^{-t^2/2}\big\vert^2\thinspace e^{-t^2/\sigma^2}\thinspace dt,
```

computed by the trapezoidal rule on 17 points in $[-5,5]$. Characteristic functions are bounded, so the statistic and its gradients are bounded, unlike moment-matching losses whose gradients grow with outliers; it costs time linear in the batch; and it needs only per-direction averages, which are easy to all-reduce across devices. The paper uses 256 directions by default and up to 1,024 for ViTs.

**The objective.** With $V$ views per image, of which $V_g$ are global crops, the prediction term pulls every view's embedding toward the mean of the global views, $\mu_n=\frac1{V_g}\sum_{v\le V_g}z_{n,v}$, and the total loss is

```math
\mathcal{L}=\frac{\lambda}{V}\sum_{v=1}^{V}\mathrm{SIGReg}\big(\lbrace z_{n,v}\rbrace_{n}\big)+\frac{1-\lambda}{B}\sum_{n=1}^{B}\frac1V\sum_{v=1}^{V}\Vert\mu_n-z_{n,v}\Vert_2^2,
```

with $\lambda=0.05$ recommended, two global and eight local views. There is no teacher, no stop-gradient and no predictor network: collapse is impossible at the optimum because a collapsed batch is maximally non-Gaussian. The paper reports 79 percent ImageNet linear-probe accuracy for a ViT-H/14 and stable training across many architectures with the single hyperparameter $\lambda$.

**Relation to VICReg.** VICReg's variance and covariance terms match the first two moments, so they make the covariance isotropic but leave the rest of the distribution free (a batch on a few clusters can have identity covariance). SIGReg matches each one-dimensional marginal in full. The laboratory computes the statistic for 1,024 embeddings in 32 dimensions: 0.65 for isotropic Gaussian samples, 5.3 for anisotropic ones, 32.6 for embeddings of rank 4, and 134 for nearly collapsed ones.

### Beyond vision, and choosing a method

**Language.** Language models are trained almost entirely with input-space objectives. LLM-JEPA (Huang, LeCun and Balestriero, 2025) adds a JEPA term to fine-tuning and pretraining on data that comes with two views of the same content, such as a natural-language description and the corresponding regular expression or SQL query: the model's embedding of one view, passed through a predictor, should match its embedding of the other, in addition to the next-token loss. The authors report gains over standard fine-tuning on NL-RX, GSM8K, Spider and RottenTomatoes across Llama 3, Gemma 2, OpenELM and OLMo models, and more robustness to overfitting. The evidence is the authors' and limited to datasets with natural paired views.

**When to choose which.** Use a reconstruction objective when the downstream task needs fine detail the representation must retain (dense prediction at full resolution, generation) or when a decoder for inspection is valuable. Use augmentation-based joint embedding when the desired invariances are known and cheap to encode as augmentations (classification of object identity). Use a JEPA when invariances are unknown or harmful (counting, localization, physical prediction), when the target is high-dimensional and mostly unpredictable (video), or when the representation will drive a predictor for planning. In every case, monitor collapse, evaluate with several probes (linear, attentive, $k$-NN, fine-tuning), and compare at matched compute, since JEPAs are often cheaper per epoch and an unequal budget can reverse a ranking.

### Executable JEPA checks

```python
# JEPA checks: implicit bias of linear JEPA vs MAE, collapse without stop-gradient,
# the Epps-Pulley statistic behind SIGReg, multi-block masks, and CEM planning in latent space.
import numpy as np, torch
torch.manual_seed(0); np.random.seed(0)

# 1. Deep linear encoder, two features with equal cross-covariance lambda but different
#    regression coefficients rho = lambda / sigma^2 (Littwin et al., 2024).
lam = torch.tensor([0.5, 0.5]); rho = torch.tensor([0.9, 0.3])     # feature 0 is "influential"
Sxx = torch.diag(lam / rho); Sxy = torch.diag(lam)                   # E[x x^T], E[x y^T]
Syy = torch.diag(lam * rho) + 0.2 * torch.eye(2)                     # E[y y^T]: predictable part plus noise
def train(kind, L=2, eps=0.01, lr=0.05, steps=60000):
    Ws = [(torch.eye(2) * eps ** (1 / L)).requires_grad_() for _ in range(L)]
    V = (torch.eye(2) * eps ** (1 / L)).requires_grad_(); hist = []
    for t in range(steps):
        Wb = Ws[0]
        for W in Ws[1:]: Wb = W @ Wb
        A = V @ Wb
        if kind == 'jepa':      # population loss 1/2 E||A x - sg(Wb) y||^2, constants dropped
            loss = 0.5 * torch.trace(A @ Sxx @ A.T) - torch.trace(A @ Sxy @ Wb.detach().T)
        elif kind == 'mae':     # 1/2 E||A x - y||^2
            loss = 0.5 * torch.trace(A @ Sxx @ A.T) - torch.trace(A @ Sxy)
        else:                   # JEPA with gradients through the target branch
            loss = (0.5 * torch.trace(A @ Sxx @ A.T) - torch.trace(A @ Sxy @ Wb.T)
                    + 0.5 * torch.trace(Wb @ Syy @ Wb.T))
        g = torch.autograd.grad(loss, Ws + [V])
        with torch.no_grad():
            for p, gp in zip(Ws + [V], g): p -= lr * gp
        if t % 10 == 0: hist.append(torch.diagonal(Wb.detach()).clone())
    return torch.stack(hist)
L, eps = 2, 0.01
for kind, target in [('jepa', rho ** L), ('mae', rho ** (L / (L + 1)))]:
    h = train(kind); final = h[-1]
    t_half = [(h[:, i] >= 0.5 * final[i]).nonzero()[0].item() * 10 for i in range(2)]
    ratio = t_half[1] / t_half[0]
    print(f"{kind}: final weights {final.numpy().round(3)}, theory {target.numpy().round(3)}, "
          f"time ratio low-rho / high-rho {ratio:.2f}")
    assert torch.allclose(final, target, atol=0.02)
    if kind == 'jepa':
        first_order = 1 + (2 * L - 1) / (2 * L - 2) * (1 / rho[1] - 1 / rho[0]) * eps ** (1 / L)
        print(f"  first-order prediction {first_order:.2f}")
        assert ratio > 1.25 and abs(ratio - first_order) < 0.1          # influential feature first
    else:
        assert ratio < 1.0                                               # no head start for high rho
h = train('jepa_no_stopgrad')
print("no stop-gradient, final encoder weights:", h[-1].numpy().round(4)); assert h[-1].abs().max() < 1e-3

# 2. Epps-Pulley statistic on random 1D projections (the SIGReg sketch).
def epps_pulley(x, knots=17, lim=5., sigma=1.):
    t = torch.linspace(-lim, lim, knots)
    ecf = torch.exp(1j * t[None, :] * x[:, None]).mean(0)
    w = torch.exp(-t ** 2 / sigma ** 2); phi = torch.exp(-t ** 2 / 2)
    return len(x) * torch.trapezoid((ecf - phi).abs() ** 2 * w, t)
def sigreg(Z, n_dir=256):
    A = torch.randn(Z.shape[1], n_dir); A = A / A.norm(dim=0)
    return torch.stack([epps_pulley(Z @ A[:, j]) for j in range(n_dir)]).mean()
N, d = 1024, 32
cases = {'isotropic': torch.randn(N, d),
         'anisotropic': torch.randn(N, d) * torch.linspace(0.2, 1.8, d),
         'rank-4': torch.randn(N, 4) @ torch.randn(4, d) / 2,
         'collapsed': 0.01 * torch.randn(N, d)}
vals = {k: sigreg(Z).item() for k, Z in cases.items()}
print("SIGReg:", {k: round(v, 2) for k, v in vals.items()})
assert vals['isotropic'] < vals['anisotropic'] < vals['collapsed'] and vals['isotropic'] < vals['rank-4']

# 3. I-JEPA multi-block masking on a 14x14 grid: four target blocks, one context block minus targets.
def block(rng, g, scale, ar):
    s = rng.uniform(*scale) * g * g; a = rng.uniform(*ar)
    h = max(1, min(g, int(round(np.sqrt(s * a))))); w = max(1, min(g, int(round(np.sqrt(s / a)))))
    r, c = rng.integers(0, g - h + 1), rng.integers(0, g - w + 1)
    m = np.zeros((g, g), bool); m[r:r + h, c:c + w] = True; return m
rng = np.random.default_rng(0); g = 14; fr = []
for _ in range(2000):
    tgt = [block(rng, g, (0.15, 0.2), (0.75, 1.5)) for _ in range(4)]
    ctx = block(rng, g, (0.85, 1.0), (1., 1.)) & ~np.any(tgt, 0)
    assert not (ctx & np.any(tgt, 0)).any()                               # no context leakage
    fr.append((ctx.mean(), np.any(tgt, 0).mean()))
fr = np.array(fr); print("context fraction %.2f, union of targets %.2f" % tuple(fr.mean(0)))
assert 0.3 < fr[:, 0].mean() < 0.6

# 4. Planning in latent space with the cross-entropy method: energy = L1 distance to the goal embedding.
B = torch.tensor([[1., 0.3], [0., 1.], [0.5, -0.2]])                   # latent dynamics z' = z + B a
z0, zg = torch.zeros(3), torch.tensor([0.6, 0.5, 0.1])
def energy(a, H):  # a: (n, H, 2)
    z = z0.expand(a.shape[0], 3)
    for k in range(H): z = z + a[:, k] @ B.T
    return (z - zg).abs().sum(-1)
def cem(H=2, n=400, elite=40, iters=10, radius=0.4):
    mu, sd = torch.zeros(H, 2), torch.ones(H, 2) * radius
    for _ in range(iters):
        a = (mu + sd * torch.randn(n, H, 2)).clamp(-radius, radius)   # actions stay in the box
        idx = energy(a, H).argsort()[:elite]
        mu, sd = a[idx].mean(0), a[idx].std(0) + 1e-4
    return mu, energy(mu[None], H).item()
mu, e = cem(); e0 = energy(torch.zeros(1, 2, 2), 2).item()
print("CEM plan", mu.numpy().round(3), "energy", round(e, 4), "from", round(e0, 4))
assert e < 0.25 * e0
```

## A complete finite-sample InfoNCE argument

The density-ratio intuition is useful, but it is not a proof of the mutual-information inequality. Here is an argument that makes every sampling assumption explicit and avoids replacing a finite random denominator by its expectation.

### Turn contrastive learning into index prediction

Draw an index $C$ uniformly from $`\lbrace 1,\dots,N\rbrace`$. Draw $X\sim p(x)$, the positive $Y_C\sim p(y\mid X)$, and the remaining $Y_j$ independently from the marginal $p(y)$, independently of $X$ and each other. Let $W=(X,Y_1,\dots,Y_N)$. Assume the relevant distributions admit densities or mass functions and the density ratios are well defined on the sampled support. If the mutual information is infinite, the finite lower bound is still valid but cannot characterize its magnitude.

By Bayes' rule, common factors cancel:

```math
P(C=i\mid W)
=\frac{p(y_i\mid x)\prod_{j\ne i}p(y_j)}
{\sum_kp(y_k\mid x)\prod_{j\ne k}p(y_j)}
=\frac{r(x,y_i)}{\sum_kr(x,y_k)},\qquad
r(x,y)=\frac{p(y\mid x)}{p(y)}.
```

A softmax critic $q_f(i\mid W)=e^{f(x,y_i)}/\sum_je^{f(x,y_j)}$ is therefore correctly specified at $f(x,y)=\log r(x,y)+c(x)$. The offset cancels within each softmax. Its expected cross-entropy decomposes as

```math
L_f=\mathbb{E}[-\log q_f(C\mid W)]
=H(C\mid W)+\mathbb{E}_W\mathrm{KL}(P(C\mid W)\Vert q_f(C\mid W)).
```

Hence $\log N-L_f\le\log N-H(C\mid W)=I(C;W)$. This is the first inequality, and it already identifies the approximation cost of a limited critic.

### Compare the index information with the pair information

Define a reference distribution $Q$ in which $C$ remains uniform but $X,Y_1,\dots,Y_N$ are all independent with their respective marginals. Conditional on any $C=i$, the only difference between $P$ and $Q$ is that one pair is drawn jointly rather than independently. Therefore

```math
\mathrm{KL}(P_{C,W}\Vert Q_{C,W})
=\mathbb{E}_{p(x,y)}\log\frac{p(y\mid x)}{p(y)}=I(X;Y).
```

Now apply the KL chain rule, using $Q_{C,W}=P_CQ_W$:

```math
\begin{aligned}
I(X;Y)
&=\mathrm{KL}(P_{C,W}\Vert P_CQ_W)\\
&=I(C;W)+\mathrm{KL}(P_W\Vert Q_W)\\
&\ge I(C;W)\ge\log N-L_f.
\end{aligned}
```

This proves the desired bound for every critic, not only the optimal one. There are two separate gaps: imperfect index prediction by the critic, and the remaining divergence of the candidate-set distribution from the independent reference. Since cross-entropy is nonnegative, $\log N-L_f\le\log N$. For a collapsed constant representation, $q_f$ is uniform, $L_f=\log N$, and the lower bound is zero even if the original views share information.

**Which changes break this proof?** Negatives drawn from a hard-negative distribution $q(y\mid x)$ no longer follow the reference construction. The posterior index ratio changes, and the same numerical loss does not automatically bound the original $I(X;Y)$. Independently sampled marginal negatives can be semantic false negatives without invalidating this bound. Filtering them out based on the anchor changes the negative distribution and needs a new argument. Correlated negatives and repeated views likewise require their sampling model to be stated. The contrastive loss can remain useful without carrying this particular information-theoretic guarantee. The original CPC paper motivates the density-ratio result; the argument here supplies the finite-sample KL steps rather than an informal large-batch substitution. See [van den Oord, Li, and Vinyals](https://arxiv.org/abs/1807.03748).

### What the loss gradient says about false negatives

For an anchor $z$, normalized candidates $z_j$, temperature $\tau$, and positive index $c$, the gradient in the anchor before accounting for the normalization Jacobian is $(\sum_jq_jz_j-z_c)/\tau$. A semantically matching negative with a high similarity receives a large repulsive weight. A larger negative set can therefore both improve discrimination and increase contradictory supervision. Increasing $N$ raises the information bound's ceiling; it does not prove that downstream accuracy improves monotonically.

The normalization derivative is another common follow-up. If $`z=u/\Vert u\Vert`$, then

```math
\frac{\partial z}{\partial u}
=\frac{I-zz^\top}{\Vert u\Vert }.
```

The projection removes the radial component of the gradient, and the reciprocal norm can amplify it when $u$ is small. A numerical epsilon changes the derivative near zero; state whether the implementation clamps the norm or adds epsilon inside a square root. A gradient derived for unconstrained embeddings is not automatically the gradient of their normalized parameters.

### Evaluate the representation without changing the experiment

A linear probe tests what is linearly accessible under a particular regularization and training budget. A k-NN probe tests the metric geometry, including normalization and neighborhood scale. Fine-tuning tests adaptability under a tuning budget. They are different estimands. Freeze normalization statistics as well as parameters for a genuinely frozen probe; otherwise the supposedly frozen representation can depend on the evaluation batches. Fit probe hyperparameters on a validation split, separate pretraining overlap from label leakage, and compare both encoders under matched search effort. If only one metric improves, inspect whether the change improves semantic content, merely rescales the embeddings, or changes optimization for the downstream head.

### Laboratory: exact index-prediction bound and normalization gradient

```python
def contrastive_depth_checks():
    import itertools
    import numpy as np
    px = np.array([0.4, 0.6])
    py_given_x = np.array([[0.9, 0.1], [0.2, 0.8]])
    py = px @ py_given_x
    ratio = py_given_x / py
    mi = sum(px[x]*py_given_x[x,y]*np.log(ratio[x,y])
             for x in range(2) for y in range(2))
    for size in (2, 3, 4):
        loss = 0.0
        for x in range(2):
            for c in range(size):
                for ys in itertools.product(range(2), repeat=size):
                    mass = px[x] / size
                    for j,y in enumerate(ys):
                        mass *= py_given_x[x,y] if j == c else py[y]
                    probs = ratio[x, list(ys)]
                    probs = probs / probs.sum()
                    loss -= mass * np.log(probs[c])
        lower = np.log(size) - loss
        assert -1e-12 <= lower <= mi + 1e-12
    u = np.array([1., 2., -1.])
    norm = np.linalg.norm(u)
    z = u / norm
    jac = (np.eye(3) - np.outer(z, z)) / norm
    step = 1e-6
    numerical = np.column_stack([
        ((u + step*np.eye(3)[j])/np.linalg.norm(u + step*np.eye(3)[j])
         - (u - step*np.eye(3)[j])/np.linalg.norm(u - step*np.eye(3)[j]))/(2*step)
        for j in range(3)])
    assert np.allclose(jac, numerical, atol=1e-8)
    assert np.allclose(jac @ u, 0)
    print("contrastive depth: exact finite-candidate bound and normalization passed")
contrastive_depth_checks()
```

## Mechanisms in depth: limits, gradients, collapse, and geometry

The sections above state what each method does. This section derives why, in the order an interviewer usually probes: what the contrastive loss becomes with many negatives, how false negatives bias it, what the gradient of a distributed contrastive loss must contain, how much an EMA teacher remembers, what centring and sharpening each prevent in DINO, why redundancy reduction penalizes dimensional collapse, what masked prediction can and cannot represent, and why high-dimensional embeddings develop anisotropy and hubs. Each numerical statement is reproduced by the code at the end of the section.

### The many-negative limit of InfoNCE

Write $s(x,y)=f(x)^\top f(y)/\tau$ for unit-norm embeddings $f$, so $\vert s\vert\le1/\tau$. With one positive $y$ and $K$ negatives $y_1,\dots,y_K$ drawn independently from the marginal, the expected loss is

```math
L_K=\mathbb{E}\Big[-s(x,y)+\log\Big(e^{s(x,y)}+\sum_{k=1}^Ke^{s(x,y_k)}\Big)\Big].
```

Subtracting the constant $\log K$ and moving it inside the logarithm gives

```math
L_K-\log K=\mathbb{E}\Big[-s(x,y)+\log\Big(\frac{e^{s(x,y)}}{K}+\frac1K\sum_{k=1}^Ke^{s(x,y_k)}\Big)\Big].
```

As $K\to\infty$, the first term inside the logarithm vanishes, and the average converges almost surely to $`\mathbb{E}_{y^-}[e^{s(x,y^-)}]`$ by the law of large numbers. Because the similarities are bounded, the logarithm's argument stays between $e^{-1/\tau}$ and $e^{1/\tau}+e^{1/\tau}/K$, so bounded convergence lets the limit pass through the outer expectation:

```math
\lim_{K\to\infty}\big(L_K-\log K\big)=-\frac1\tau\mathbb{E}\big[f(x)^\top f(y)\big]+\mathbb{E}_x\log\mathbb{E}_{y^-}\Big[e^{f(x)^\top f(y^-)/\tau}\Big].
```

This is the decomposition of Wang and Isola (2020). The first term is alignment, since $\Vert u-v\Vert^2=2-2u^\top v$ on the sphere, so maximizing the positive similarity is minimizing the expected squared distance of positive pairs. The second term is a uniformity term: by the same identity, $e^{u^\top v/\tau}=e^{1/\tau}e^{-\Vert u-v\Vert^2/(2\tau)}$, so it is, up to a constant, the log of a Gaussian potential between an anchor and the marginal, which is smallest when the embeddings spread out over the sphere. Wang and Isola show that, when perfectly aligned encoders whose embeddings are uniformly distributed exist, they minimize this limit.

Two consequences matter in interviews. The constant $\log K$ is the reason InfoNCE values cannot be compared across batch sizes; the comparable quantity is $L_K-\log K$. And with finite $K$ the loss is a biased estimate of this limit, with the bias shrinking as $K$ grows. In the laboratory ($d=8$, $\tau=0.5$, positives formed by perturbing a uniform anchor), $L_K-\log K$ is $-0.921$ at $K=16$, $-1.080$ at $K=256$, and $-1.090$ at $K=4096$, against a limit of $-1.091$ computed with 400,000 negatives. These values approach a common limiting objective. At finite batch sizes the expected objectives and gradients do differ, so subtracting the constant does not make training batch-size invariant; false negatives, batch statistics, and optimization also change with the batch.

### False negatives: supervised and debiased objectives

When labels exist, supervised contrastive learning (Khosla et al., 2020) treats all other same-class samples in the batch as positives. For anchor $i$ with positive set $P(i)$ and all other batch elements $A(i)$,

```math
\mathcal{L}_i=-\frac{1}{\vert P(i)\vert}\sum_{p\in P(i)}\log\frac{\exp(z_i^\top z_p/\tau)}{\sum_{a\in A(i)}\exp(z_i^\top z_a/\tau)}.
```

Khosla et al. compared placing the average over positives outside the logarithm, as here, with placing it inside, and found the outside form trains better; the outside form assigns each positive an equal target weight, whereas the inside form allocates positive attraction according to its exponentiated similarity and can emphasize positives that are already easy.

Without labels, the false negatives cannot be removed, but their expected contribution can be. Suppose negatives are drawn from the data marginal $p=\tau^+p^++(1-\tau^+)p^-$, a mixture of the anchor's class, with prior $\tau^+$, and all other classes. The quantity the loss should contain is the true-negative term $`\mathbb{E}_{p^-}[e^{s}]`$, and linearity of expectation gives

```math
\mathbb{E}_{p^-}\big[e^{s(x,y)}\big]=\frac{\mathbb{E}_{p}\big[e^{s(x,y)}\big]-\tau^+\thinspace\mathbb{E}_{p^+}\big[e^{s(x,y)}\big]}{1-\tau^+}.
```

The debiased contrastive loss of Chuang et al. (2020) replaces both expectations by sample averages, using $N$ ordinary negatives and $M$ samples meant to come from $p^+$, and clamps the estimate below at $e^{-1/\tau}$, the smallest value the term can take on the sphere, because a difference of averages can be negative. In practice the $p^+$ samples are extra augmentations of the anchor, which assumes that augmentations of an image are distributed like other members of its class; this is an assumption, not a fact about the data. In the laboratory, with 10 balanced classes and genuine same-class samples standing in for $p^+$, the plain average over 256 random negatives overestimates the true-negative term by 14.3% on average, and the debiased estimate is within 0.3%. The correction needs the class prior $\tau^+$, which is unknown for unlabelled data and is usually treated as a hyperparameter.

Hard-negative weighting (Robinson et al., 2021) goes the other way: it reweights negatives by $e^{\beta s}$ to emphasize similar ones, combined with the same debiasing so that the extra weight does not fall mostly on false negatives. The two corrections show the tension stated earlier. The most informative negatives are the similar ones, and the similar ones are the most likely to be false negatives.

### The exact gradient of a distributed contrastive loss

Let $R$ ranks each hold $b$ anchors $u_i$ and their positives $v_i$, and define the global loss as the mean over all $Rb$ anchors of $\ell_i=-\log\big(e^{u_i^\top v_i/\tau}/\sum_je^{u_i^\top v_j/\tau}\big)$, where $j$ ranges over all $Rb$ candidates. The gradient with respect to a candidate $v_j$ is

```math
\frac{\partial L}{\partial v_j}=\frac{1}{Rb}\sum_{i=1}^{Rb}\frac{\partial\ell_i}{\partial v_j}=\frac{1}{Rb\tau}\sum_{i=1}^{Rb}\big(p_{ij}-\mathbf 1[i=j]\big)u_i,\qquad p_{ij}=\frac{e^{u_i^\top v_j/\tau}}{\sum_ke^{u_i^\top v_k/\tau}}.
```

Every anchor on every rank pushes on $v_j$, and $v_j$ lives on one rank. A correct implementation has each rank $r$ gather all candidates, compute its local loss $L_r$ (the mean of its $b$ terms), and back-propagate through the gather. The backward of an all-gather is a reduce-scatter: the rank that owns $v_j$ receives $\sum_r\partial L_r/\partial v_j$. DDP then averages parameter gradients over the $R$ ranks, and since $L=\frac1R\sum_rL_r$, the result is exactly $\partial L/\partial\theta$. In PyTorch, `torch.distributed.nn.functional.all_gather` is differentiable in this way; `torch.distributed.all_gather` returns tensors outside the autograd graph.

If the gathered candidates are detached, or a hand-written gather layer returns only the local slice of the incoming gradient without summing it across ranks, rank $r$ receives only $\partial L_r/\partial v_j$ for its own candidates. The repulsion that anchors on other ranks exert on them is lost, while the forward loss value is unchanged, so nothing looks wrong in the logs. The laboratory simulates four ranks with eight pairs each and a linear encoder: the differentiable gather reproduces the single-process gradient to a relative error of $1.9\times10^{-7}$, and the detached gather is off by 21.4%. Loss scaling is a second trap: if each rank sums instead of averaging its anchors, or the loss is divided by the global batch while DDP also averages, the gradient is rescaled by $R$, which interacts with the learning rate.

The similarity matrix is $Rb\times Rb$, so its memory grows with the square of the global batch. Two exact techniques remove the quadratic memory. The first computes each anchor's log-sum-exp over candidate blocks with a running maximum: with current maximum $m$ and accumulated sum $a$, a block of scores $s$ updates $m'=\max(m,\max s)$ and $a'=ae^{m-m'}+\sum e^{s-m'}$, and the result $m+\log a$ is identical to the full computation (the laboratory finds a maximum difference of 0.0 for scores of scale 20 over 10,000 candidates in float32). The backward recomputes each block's probabilities $`p_{ij}=e^{s_{ij}-\mathrm{LSE}_i}`$ from the saved log-sum-exp, as FlashAttention does for attention (Chapter 39). The second shards candidates instead of anchors: each rank holds a slice of the candidates, and the softmax needs only an all-reduce of the per-anchor maximum, an all-reduce of the per-anchor sum, and the positive logit from the rank that holds it. Both change cost, not the objective.

### What an EMA teacher remembers

The target update $\xi_t=m\xi_{t-1}+(1-m)\theta_t$ unrolls to $\xi_t=(1-m)\sum_{k\ge0}m^k\theta_{t-k}$ plus a decaying contribution of the initialization. The weights $(1-m)m^k$ form a geometric distribution over the age $k$ of the student snapshot, whose mean is $m/(1-m)$ and whose half-life (the age at which the weight halves) is $\ln0.5/\ln m$. For $m=0.99$, $0.996$, and $0.999$ the mean ages are 99, 249, and 999 steps and the half-lives 69, 173, and 693 steps. The teacher is therefore an average of recent student parameters. This smooths parameter changes; it is not an exact ensemble of their predictions through a nonlinear network, nor a guarantee of better accuracy. Queue consistency still depends on how fast the underlying representation changes.

BYOL increases $m$ from $0.996$ toward 1 during training with a cosine schedule, $m_t=1-(1-m_0)\big(\cos(\pi t/T)+1\big)/2$, so the target becomes more stable as the student converges. The two endpoints are informative. At $m=1$ the target never changes, and BYOL reports that predicting a fixed randomly initialized network's projections already yields 18.8% top-1 linear-probe accuracy on ImageNet, far above the 1.4% of the random network itself: a slowly improving target bootstraps from there. At $m=0$ the target equals the current online network, and without the SimSiam-style balance of predictor and stop-gradient the training is unstable.

### DINO: what centring and sharpening each prevent

Because the teacher receives no gradient, the student minimizes the cross-entropy $H(P_t,P_s)=H(P_t)+\mathrm{KL}(P_t\Vert P_s)$, that is, the KL divergence to the teacher. The teacher's own distribution is shaped only by centring and sharpening, and the right way to read their effect is through two entropies over a batch: the average per-sample entropy $\bar H=\frac1B\sum_bH(P_t(x_b))$ and the entropy $H(\bar P)$ of the batch-averaged distribution $\bar P=\frac1B\sum_bP_t(x_b)$. Their difference is the mutual information between the input and the prototype assignment under the empirical distribution of the batch,

```math
I(x;k)=H(\bar P)-\bar H,
```

which is at most $\log K$. Both collapse modes make it zero. Collapse to one prototype makes both entropies zero; collapse to uniform outputs makes both equal $\log K$. A useful assignment needs low $\bar H$ (confident per input) and high $H(\bar P)$ (different inputs use different prototypes).

At fixed logits, sharpening lowers per-sample entropy. Centring counteracts shared prototype biases and can raise $H(\bar P)$; it does not impose balanced assignments or guarantee that entropy rises on every batch. The laboratory makes the shared component explicit, with teacher logits for $K=64$ prototypes that carry a common bias toward prototype 0. Sharpening alone ($\tau_t=0.04$, no centring) gives $\bar H=0.04$ and $H(\bar P)=0.53$ nats, nearly one prototype for everything, so $I=0.49$. Centring alone (temperature 1) gives $\bar H=4.04$ and $H(\bar P)=4.16=\log64$, nearly uniform outputs, so $I=0.12$. Both together give $\bar H=0.34$ and $H(\bar P)=4.15$, so $I=3.81$ nats of the possible 4.16. Centring works because subtracting the mean logit removes exactly the input-independent component, which is what collapse to one prototype consists of. DINO uses a running mean $c\leftarrow\mu c+(1-\mu)\frac1B\sum_bg_t(x_b)$ rather than the current batch mean, which makes the centre depend weakly on batch composition. The two entropies, logged during training, are the direct diagnostics for both collapse modes.

### Redundancy reduction and the spectrum

Suppose the two views give identical embeddings, perfect invariance, and each feature is standardized over the batch. The Barlow Twins cross-correlation matrix is then the correlation matrix $C$ of the features: symmetric, positive semidefinite, with unit diagonal, so its eigenvalues $\lambda_1,\dots,\lambda_r$ are positive, number at most the rank $r$ of the embeddings, and sum to $\mathrm{tr}\thinspace C=d$. By the Cauchy–Schwarz inequality, $\sum_i\lambda_i^2\ge(\sum_i\lambda_i)^2/r=d^2/r$, so the off-diagonal penalty satisfies

```math
\sum_{i\neq j}C_{ij}^2=\Vert C\Vert_F^2-d\ \ge\ d\Big(\frac dr-1\Big),
```

with equality when the $r$ nonzero eigenvalues are equal. The diagonal term is already zero, so the off-diagonal term alone measures dimensional collapse: a representation of rank $r< d$ pays at least $d(d/r-1)$, and only a whitened representation ($C=I$) pays nothing. In the laboratory with $d=32$, embeddings of rank 16 and 4 pay 66.7 and 278.6, above their bounds of 32 and 224, and a full-rank but correlated embedding pays 32.8. Since the off-diagonal sum has $d(d-1)$ terms against $d$ diagonal terms, its weight must be small; Barlow Twins uses $\lambda=5\times10^{-3}$.

The same reasoning explains two VICReg design choices. The variance term is a hinge on the standard deviation rather than the variance: the derivative of $\sqrt{v+\epsilon}$ with respect to the variance is $1/(2\sqrt{v+\epsilon})$, which grows as a dimension approaches collapse, which provides stronger pressure near small nonzero variance than a hinge on variance. The chain rule still multiplies this by the centred features: at exact constant collapse that feature gradient is zero, especially with the stabilizing epsilon, so this is not a proof that optimization must escape every collapsed stationary point. The rank restriction gives a small practice example. A batch has two samples and two features. Its centered rows must have the form $(a,b)$ and $(-a,-b)$. With the sample covariance divisor $N-1=1$, the covariance is $`2\begin{bmatrix}a^2&ab\cr ab&b^2\end{bmatrix}`$. Both variances are positive when $a$ and $b$ are nonzero. The off-diagonal entry is then also nonzero. Setting $b=0$ makes the covariance penalty zero and leaves the second dimension collapsed. The two loss terms catch different failures.

### What masked prediction can and cannot represent

Masked language modelling maximizes $\sum_{i\in M}\log p_\theta(x_i\mid x_{\setminus M})$, a sum of conditionals; with one masked position at a time this is Besag's pseudo-likelihood. Two facts limit what such conditionals represent. First, a set of conditionals need not come from any joint distribution. For two finite variables with strictly positive conditional probabilities, conditionals $p(a\mid b)$ and $p(b\mid a)$ are compatible with a joint if and only if their ratio $p(a\mid b)/p(b\mid a)$, which must equal $p(a)/p(b)$, factorizes into a function of $a$ times a function of $b$, so the matrix of ratios has rank one (Arnold and Press, 1989). In the laboratory, conditionals computed from a joint give ratio-matrix singular values 2.04 and 0, and an arbitrary pair gives 2.02 and 1.39: incompatible. A neural MLM is not constrained to compatibility, which is one reason it does not define a sequence likelihood.

Second, predicting several masked tokens independently loses their dependence. The expected loss of independent predictions is $H(x_1\mid c)+H(x_2\mid c)$, which exceeds the joint conditional entropy $H(x_1,x_2\mid c)$ by exactly the conditional mutual information $I(x_1;x_2\mid c)$. For two masked tokens that agree with probability 0.9, such as the two pieces of "New York", the laboratory gives 1.386 nats for independent predictions against a joint entropy of 1.018, a gap of 0.368 nats. This quantifies the masking-ratio trade-off: masking more tokens gives more targets per sequence but less context per target and more mutual dependence among targets, both of which make the targets less predictable; masking fewer gives too few targets. The 15% of BERT and the 75% of MAE reflect the redundancy of text and images, not a universal constant.

ELECTRA turns every position into a target. A small generator samples replacements $\tilde x_i$ at masked positions, and the discriminator $D$ predicts, for every position $t$, whether the token is original:

```math
\mathcal{L}_{\text{disc}}=-\sum_{t=1}^n\Big(\mathbf 1[\tilde x_t=x_t]\log D(\tilde x,t)+\mathbf 1[\tilde x_t\neq x_t]\log\big(1-D(\tilde x,t)\big)\Big),
```

trained jointly with the generator's MLM loss as $`\mathcal{L}_{\text{MLM}}+\lambda\mathcal{L}_{\text{disc}}`$, with $\lambda=50$ in the paper. A sampled token that happens to equal the original is labelled original, which keeps the task well posed. The supervision covers all $n$ positions instead of about $0.15n$, the main reason for ELECTRA's compute efficiency.

### Anisotropy and hubness in embedding spaces

Trained embeddings often share a large common component. If $x=\mu+\varepsilon$ with isotropic noise of variance $\sigma^2$ per dimension in $d$ dimensions, then for two independent embeddings $\mathbb{E}[x^\top y]=\Vert\mu\Vert^2$ and $\Vert x\Vert^2\approx\Vert\mu\Vert^2+d\sigma^2$, so the cosine similarity of unrelated items concentrates near $\Vert\mu\Vert^2/(\Vert\mu\Vert^2+d\sigma^2)$ instead of zero. With $\Vert\mu\Vert=8$, $d=256$, and $\sigma=1$, the prediction is 0.200 and the laboratory measures 0.199; after subtracting the mean, $-0.002$. Ethayarajh (2019) found such anisotropy in contextual word embeddings. It compresses the useful range of similarities, which is why centring, and sometimes removing a few dominant principal directions, improves retrieval and semantic-similarity scores.

Hubness is a separate high-dimensional effect (Radovanović, Nanopoulos, and Ivanović, 2010). Count, for each point, how often it appears among the $k$ nearest neighbours of the others. In low dimension this $k$-occurrence count is roughly symmetric around $k$; in high dimension, points near the centre of the data are close to everything and become hubs, while many points are never anyone's neighbour. For 3,000 Gaussian points and $k=10$, the laboratory finds a skewness of $-0.31$ and a maximum of 19 in 3 dimensions, a skewness of 3.60 and a maximum of 164 in 30 dimensions, and a skewness of 13.24 and a maximum of 894 in 300 dimensions, where 28.2% of the points are never a nearest neighbour. For retrieval this means a few items are returned for most queries. Centring can remove an anisotropic mean, but a translation leaves Euclidean nearest neighbours unchanged and therefore cannot repair the Gaussian Euclidean hubness measured here. Cosine neighbours can change after centring and renormalization. Cross-domain similarity local scaling (CSLS; Conneau et al., 2018) corrects for it directly: $\mathrm{CSLS}(x,y)=2\cos(x,y)-r_T(x)-r_S(y)$, where $r_T(x)$ is the mean cosine of $x$ to its $k$ nearest neighbours among the targets and $r_S(y)$ the same for $y$ among the sources, so items that are close to everything are penalized.

These effects also bear on evaluation. The weighted $k$-NN classifier used for self-supervised features (Wu et al., 2018; adopted by DINO with $k=20$) weights each neighbour's vote by $e^{s/T}$ with $T=0.07$ on cosine similarities, so it measures neighbourhood structure that anisotropy and hubs distort, while a linear probe is unaffected by a shared mean, which its bias absorbs. A representation can therefore rank differently under the two protocols for reasons of geometry rather than content.

```python
# Checks for the derivations of this section.
import numpy as np, torch, torch.nn.functional as F
torch.manual_seed(0); rng = np.random.default_rng(0)

# 1. InfoNCE minus log K approaches the alignment-uniformity limit as K grows.
d, tau = 8, 0.5
x = F.normalize(torch.randn(4000, d), dim=1); y = F.normalize(x + 0.4 * torch.randn(4000, d), dim=1)   # y is uniform on the sphere by symmetry
s_pos = (x * y).sum(1) / tau
big = F.normalize(torch.randn(400000, d), dim=1)
limit = (-s_pos.mean() + torch.log(torch.exp(x[:200] @ big.T / tau).mean(1)).mean()).item()
for K in (16, 256, 4096):
    neg = F.normalize(torch.randn(4000, K, d), dim=2) if K <= 256 else None
    if neg is None:
        losses = []
        for i in range(0, 4000, 250):
            nb = F.normalize(torch.randn(250, K, d), dim=2); sn = torch.einsum('bd,bkd->bk', x[i:i+250], nb) / tau
            losses.append(-s_pos[i:i+250] + torch.logsumexp(torch.cat([s_pos[i:i+250, None], sn], 1), 1))
        L = torch.cat(losses).mean().item()
    else:
        sn = torch.einsum('bd,bkd->bk', x, neg) / tau; L = (-s_pos + torch.logsumexp(torch.cat([s_pos[:, None], sn], 1), 1)).mean().item()
    print(f"1. K={K:5d}: InfoNCE - log K = {L - np.log(K):.4f}   limit (alignment + uniformity) = {limit:.4f}")

# 2. Debiased negatives: the plain average over 'negatives' is biased by same-class samples; the debiased estimator removes it.
C, n_per = 10, 2000; centers = F.normalize(torch.randn(C, 16), dim=1)
lab = torch.arange(C).repeat_interleave(n_per); emb = F.normalize(centers[lab] + 0.5 * torch.randn(C * n_per, 16), dim=1)
t = 0.2; tp = 1 / C; biased, debiased, truth = [], [], []
for trial in range(300):
    a = int(rng.integers(C * n_per)); same = (lab == lab[a]).nonzero().flatten(); diff = (lab != lab[a]).nonzero().flatten()
    negs = emb[torch.from_numpy(rng.integers(0, C * n_per, 256))]; poss = emb[same[torch.from_numpy(rng.integers(0, len(same), 16))]]
    en = torch.exp(emb[a] @ negs.T / t).mean(); ep = torch.exp(emb[a] @ poss.T / t).mean()
    biased.append(en.item()); debiased.append(((en - tp * ep) / (1 - tp)).clamp(min=np.exp(-1 / t)).item())
    truth.append(torch.exp(emb[a] @ emb[diff].T / t).mean().item())
b, db, tr = map(np.array, (biased, debiased, truth))
print(f"2. mean relative error of the negative term: plain {np.mean((b - tr) / tr):+.3f}, debiased {np.mean((db - tr) / tr):+.3f}")

# 3. Distributed InfoNCE: a differentiable gather reproduces the global gradient; a detached gather does not.
R, bsz, din, dout = 4, 8, 12, 6; W = torch.randn(dout, din, requires_grad=True)
xa, xb = torch.randn(R * bsz, din), torch.randn(R * bsz, din)
enc = lambda inp: F.normalize(inp @ W.T, dim=1)
def global_loss():
    u, v = enc(xa), enc(xb); return F.cross_entropy(u @ v.T / 0.1, torch.arange(R * bsz))
g_true, = torch.autograd.grad(global_loss(), W)
def rank_grad(r, detach_others):
    u, v = enc(xa[r*bsz:(r+1)*bsz]), enc(xb)
    if detach_others:
        mask = torch.zeros(R * bsz, 1, dtype=torch.bool); mask[r*bsz:(r+1)*bsz] = True
        v = torch.where(mask, v, v.detach())
    loss = F.cross_entropy(u @ v.T / 0.1, torch.arange(r * bsz, (r + 1) * bsz))
    return torch.autograd.grad(loss, W)[0]
g_diff = sum(rank_grad(r, False) for r in range(R)) / R      # every rank back-propagates into all candidates (reduce-scatter of gradients)
g_det = sum(rank_grad(r, True) for r in range(R)) / R        # gradients reach only a rank's own candidates
rel = lambda g: ((g - g_true).norm() / g_true.norm()).item()
assert rel(g_diff) < 1e-5 and rel(g_det) > 0.01
print(f"3. relative gradient error: differentiable gather {rel(g_diff):.2e}, detached gather {rel(g_det):.3f}")

# 3b. Chunked log-sum-exp with a running maximum equals the full one.
s = torch.randn(3, 10000) * 20; m = torch.full((3,), -float('inf')); acc = torch.zeros(3)
for blk in s.split(1024, dim=1):
    m_new = torch.maximum(m, blk.max(1).values); acc = acc * torch.exp(m - m_new) + torch.exp(blk - m_new[:, None]).sum(1); m = m_new
assert torch.allclose(m + torch.log(acc), torch.logsumexp(s, 1), atol=1e-5)
print("3b. chunked LSE max abs error:", (m + torch.log(acc) - torch.logsumexp(s, 1)).abs().max().item())

# 4. EMA memory: weights (1-m) m^k; mean age m/(1-m), half-life ln 0.5 / ln m.
for mom in (0.99, 0.996, 0.999):
    print(f"4. m={mom}: mean age {mom/(1-mom):.0f} steps, half-life {np.log(0.5)/np.log(mom):.0f} steps")

# 5. DINO: centering and sharpening. Teacher logits with a shared dominant bias toward prototype 0.
B, K = 4096, 64; g = torch.randn(B, K) * 0.5; g[:, 0] += 2.0
H = lambda p: -(p * torch.log(p + 1e-12)).sum(-1)
for name, centre, tt in (("sharpen only", False, 0.04), ("centre only", True, 1.0), ("centre + sharpen", True, 0.04)):
    z = g - g.mean(0) if centre else g; P = torch.softmax(z / tt, 1)
    print(f"5. {name:16s}: mean per-sample entropy {H(P).mean():.2f}, entropy of the batch-mean distribution {H(P.mean(0)):.2f} (log K = {np.log(K):.2f})")

# 6. Barlow Twins: with perfectly invariant but rank-r standardized features, the off-diagonal sum is at least d(d/r - 1).
N, dd = 4096, 32
for r in (32, 16, 4):
    Z = torch.randn(N, r) @ torch.randn(r, dd); Z = (Z - Z.mean(0)) / Z.std(0, unbiased=False)
    Cm = Z.T @ Z / N; off = (Cm ** 2).sum() - (torch.diagonal(Cm) ** 2).sum()
    assert off.item() >= dd * (dd / r - 1) - 1e-3
    print(f"6. rank {r:2d}: off-diagonal sum {off:.1f}, lower bound {dd * (dd / r - 1):.1f}")
Zs = torch.randn(64, 256); print("6b. rank of the covariance of 64 samples in 256 dimensions:", torch.linalg.matrix_rank(torch.cov(Zs.T)).item())

# 7. Masked modelling. (a) Two conditionals are compatible with a joint iff p(a|b)/p(b|a) factorizes (rank 1).
P_joint = torch.tensor([[0.3, 0.1], [0.2, 0.4]])
c1 = P_joint / P_joint.sum(0, keepdim=True); c2 = P_joint / P_joint.sum(1, keepdim=True)   # p(x1|x2), p(x2|x1)
print("7a. singular values of the ratio matrix, compatible:", torch.linalg.svdvals(c1 / c2).round(decimals=4).tolist())
c1_bad = torch.tensor([[0.9, 0.2], [0.1, 0.8]]); c2_bad = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
print("7a. singular values of the ratio matrix, incompatible:", torch.linalg.svdvals(c1_bad / c2_bad).round(decimals=4).tolist())
# (b) Predicting two masked tokens independently loses exactly their mutual information.
J = torch.tensor([[0.45, 0.05], [0.05, 0.45]]); px, py = J.sum(1), J.sum(0)
print(f"7b. joint entropy {H(J.flatten()):.4f} nats, sum of marginal entropies {H(px) + H(py):.4f}, mutual information {(J * torch.log(J / (px[:, None] * py[None]))).sum():.4f}")

# 8. Geometry: a shared mean makes random pairs similar; centering removes it. Hubness grows with dimension.
mu = torch.zeros(256); mu[0] = 8.0; E = mu + torch.randn(5000, 256)
cos = lambda A: (F.normalize(A[:2500], dim=1) * F.normalize(A[2500:], dim=1)).sum(1).mean().item()
print(f"8. mean cosine of random pairs: raw {cos(E):.3f} (predicted {64 / (64 + 256):.3f}), centred {cos(E - E.mean(0)):.3f}")
from scipy.stats import skew
for dim in (3, 30, 300):
    X = torch.randn(3000, dim); D = torch.cdist(X, X); D.fill_diagonal_(float('inf'))
    occ = torch.bincount(D.topk(10, largest=False).indices.flatten(), minlength=3000).float()
    print(f"8b. d={dim:3d}: skewness of 10-occurrence {skew(occ.numpy()):.2f}, max {int(occ.max())}, points never a neighbour {(occ == 0).float().mean():.3f}")
```

## Theory in depth: guarantees, learning dynamics, identifiability, clustering objectives and scaling

The mechanisms above explain why each objective avoids collapse and what its terms estimate. Three further bodies of theory are asked about in research interviews: when a self-supervised representation provably supports a linear probe, how the representation develops during training, and under what assumptions it recovers the factors that generated the data. Two families of methods also need their mechanisms derived, the clustering objectives with Sinkhorn equipartition and the KoLeo regulariser used by DINOv2, and the 2025 results on scaling self-supervised vision (DINOv3's Gram anchoring and language-free scaling). Each claim a CPU can test is checked by a laboratory.

### When does a self-supervised representation support a linear probe?

**Latent classes (Arora et al., 2019).** The first guarantee assumes that positive pairs are two independent draws from the same latent class and that negatives are drawn from the marginal. Under these assumptions the supervised loss of the mean classifier, which uses each class's average embedding as its weight vector, is bounded by an affine function of the unsupervised contrastive loss, with a penalty for "collisions", the probability $\tau$ that a negative comes from the anchor's own class: roughly, $L_{\mathrm{sup}}(f)\le\frac{1}{1-\tau}\big(L_{\mathrm{un}}(f)-\tau\big)$ for a binary task. The assumption that positives are conditionally independent given the class is unrealistic for augmentations, which produce two strongly correlated views of the same image.

**The augmentation graph (HaoChen et al., 2021).** Define a graph whose vertices are all possible augmented inputs and whose edge weight $A_{xx'}$ is the probability that $x$ and $x'$ appear as a positive pair; its degrees $w_x=\sum_{x'}A_{xx'}$ are the marginal probabilities. Classes should appear as sets of vertices with few edges between them. The *spectral contrastive loss*

```math
\mathcal L(f)=-2\thinspace\mathbb E_{(x,x^+)}\big[f(x)^\top f(x^+)\big]+\mathbb E_{x,x'}\big[(f(x)^\top f(x'))^2\big],
```

with $x,x'$ independent draws from the marginal, is a contrastive objective: the first term aligns positives, the second spreads independent pairs. Writing $F$ for the matrix whose rows are $\sqrt{w_x}\thinspace f(x)$, the loss becomes $-2\thinspace\mathrm{tr}(F^\top\bar AF)+\Vert F^\top F\Vert_F^2=\Vert\bar A-FF^\top\Vert_F^2-\Vert\bar A\Vert_F^2$ with $\bar A=D^{-1/2}AD^{-1/2}$ the normalised adjacency matrix. By the Eckart–Young theorem the minimiser over $k$-dimensional embeddings is spanned by the top $k$ eigenvectors of $\bar A$, scaled by the square roots of their eigenvalues: **minimising this contrastive loss is spectral clustering of the augmentation graph.** HaoChen et al. then bound the linear-probe error of the minimiser by a quantity that grows with $\phi$, the probability that a positive pair crosses classes, and shrinks with $\lambda_{k+1}$, the $(k+1)$-th smallest eigenvalue of the normalised Laplacian $I-\bar A$ (the ratio $\phi/\lambda_{k+1}$ is the quantity to remember; the exact constants are in the paper), and show that the guarantee transfers to finite samples by standard generalisation bounds. The bound says what an augmentation must do: rarely connect different classes (small $\phi$) while connecting each class internally well enough that the graph has $k$ well-separated clusters (large $\lambda_{k+1}$ with $k$ at least the number of classes).

The laboratory builds a graph of 48 inputs in 4 classes and minimises the spectral loss by gradient descent. In every case the learned embedding spans exactly the top-$`k`$ eigenvectors (smallest principal cosine 1.0000). With 6.4 percent of the positive mass crossing classes, $k=4$ gives Laplacian eigenvalue 0.843, ratio $\phi/\lambda_5=0.076$ and a perfect probe, while $k=2$ gives eigenvalue 0.083, ratio 0.766 and probe accuracy 0.750: too few dimensions to separate four clusters, as the bound predicts. With 49 percent of the mass crossing classes the bound becomes vacuous (ratio 0.531 at $k=4$) although this probe still succeeds, a reminder that the result is an upper bound.

```python
# The augmentation graph: the spectral contrastive loss is minimised by the top eigenvectors, and probe error tracks the eigengap.
def augmentation_graph_checks():
    import numpy as np, torch
    rng = np.random.default_rng(2501); g = torch.Generator().manual_seed(2501)
    C, m = 4, 12; N = C * m; cls = np.repeat(np.arange(C), m)
    def graph(alpha):                                               # P(positive pair crosses classes) is about alpha
        A = rng.random((N, N)) * (cls[:, None] == cls[None]) + alpha * rng.random((N, N)) * (cls[:, None] != cls[None])
        A = (A + A.T) / 2; np.fill_diagonal(A, 0); return A / A.sum()   # joint distribution of positive pairs
    def spectral_min(A, k, steps=3000):                              # minimise -2 tr(F^T A F) + ||F^T diag(w) F||_F^2 over F (N x k)
        w = torch.tensor(A.sum(1)); At = torch.tensor(A)
        F = (0.1 * torch.randn(N, k, generator=g, dtype=torch.float64)).requires_grad_(); opt = torch.optim.Adam([F], lr=0.01)
        for _ in range(steps):
            loss = -2 * torch.trace(F.T @ At @ F) + ((F.T @ torch.diag(w) @ F) ** 2).sum()   # = sum_{x,x'} w_x w_x' (f_x . f_x')^2
            opt.zero_grad(); loss.backward(); opt.step()
        return F.detach().numpy()
    def probe_acc(Z):                                                # least-squares linear probe on one-hot labels, train = test
        Y = np.eye(C)[cls]; Zb = np.c_[Z, np.ones(N)]; coef = np.linalg.lstsq(Zb, Y, rcond=None)[0]
        return np.mean((Zb @ coef).argmax(1) == cls)
    for alpha in (0.02, 0.3):
        A = graph(alpha); w = A.sum(1); An = A / np.sqrt(np.outer(w, w))
        lam, U = np.linalg.eigh(An); lam, U = lam[::-1], U[:, ::-1]
        cross = A[cls[:, None] != cls[None]].sum()
        for k in (2, 4):
            F = spectral_min(A, k); Fs = F * np.sqrt(w)[:, None]          # learned embedding in the normalised coordinates
            Q = np.linalg.qr(Fs)[0]; overlap = np.linalg.svd(Q.T @ U[:, :k], compute_uv=False).min()
            gap = 1 - lam[k]                                              # (k+1)-th smallest eigenvalue of the normalised Laplacian
            print(f"cross-class mass {cross:.3f}, k={k}: Laplacian eigenvalue {gap:.3f}, ratio {cross / gap:.3f}; learned span vs top-{k} eigenvectors: "
                  f"smallest principal cosine {overlap:.4f}; linear-probe accuracy {probe_acc(F):.3f}")
            assert overlap > 0.999
augmentation_graph_checks()
```

### How the representation develops: stepwise learning and dimensional collapse

**Stepwise learning (Simon et al., 2023).** Linearise Barlow Twins: embeddings $z=Wx$ and the loss $\Vert WGW^\top-I\Vert_F^2$, where $G$ is the cross-correlation of the two views' inputs, with eigenvalues $\lambda_1>\lambda_2>\dots$. From a small initialisation, align $W$ with $G$'s eigenvectors (the dynamics do so) and follow one mode with weight $w_i$ and embedding eigenvalue $e_i=w_i^2\lambda_i$. Gradient descent with learning rate $\eta$ gives

```math
\dot w_i=-\eta\thinspace\partial_{w_i}(w_i^2\lambda_i-1)^2=-4\eta\lambda_iw_i(w_i^2\lambda_i-1)\approx4\eta\lambda_iw_i\quad\text{while }e_i\ll1,
```

so $e_i$ grows like $e^{8\eta\lambda_it}$ and then saturates at 1: a sigmoid step. The time to rise from the initial scale $e_0$ is $t_i\approx\frac{\log(1/e_0)}{8\eta\lambda_i}$, inversely proportional to the eigenvalue. Modes are therefore learned one at a time, in order of eigenvalue, with plateaus between them. Simon et al. solve the dynamics in closed form for this model in the infinite-width (kernel) limit, describe the learned representation as kernel PCA of a "contrastive kernel", and observe the same stepwise growth of the embedding eigenvalues when training ResNets with Barlow Twins, SimCLR and VICReg. Two practical consequences follow: the effective rank of the embedding grows during training, so stopping early yields a lower-rank representation; and small-eigenvalue directions, which are the fine-grained features, are learned last. The laboratory trains the linearised model with eigenvalues $(4,2,1,0.5)$ from initial scale $10^{-4}$: the four embedding eigenvalues pass 0.5 at steps 103, 233, 472 and 949, against first-order predictions 111, 222, 443 and 886 (ratios 1 : 2.26 : 4.58 : 9.21 against 1 : 2 : 4 : 8; the deviation is the nonlinear term neglected in the prediction).

**Dimensional collapse in contrastive learning (Jing et al., 2021).** Contrastive methods use negatives, yet their embeddings also occupy fewer dimensions than available. Jing et al. attribute this to two mechanisms: augmentation that varies some feature directions more strongly than the data do, so that the contrastive objective prefers to ignore them, and the implicit low-rank bias of gradient descent in deep linear networks (the same effect as in the stepwise analysis). They propose DirectCLR, which applies the loss to a subvector of the representation without a trainable projector. The first mechanism is easy to see in a one-layer linear model: the gradient of InfoNCE rewards directions in which the variation between examples exceeds the variation between views, and penalises directions in which augmentation dominates. In the laboratory, input directions whose data-to-augmentation variance ratio is 8, 6 and 4 receive embedding weights 1.12, 1.16 and 1.22, those with ratios 0.5, 0.25 and 0.12 receive 0.50, 0.39 and 0.31, and the normalised singular values of the embedding fall from 1 to 0.069. The noisy directions are strongly down-weighted but, in this shallow model trained for 2,000 steps, not driven exactly to zero; the full collapse Jing et al. describe involves the depth-dependent mechanism as well.

```python
# Learning dynamics: stepwise learning of eigenmodes, and dimensional collapse under strong augmentation.
def ssl_dynamics_checks():
    import numpy as np, torch
    g = torch.Generator().manual_seed(2502)
    # 1. Linearised Barlow Twins, L = ||W G W^T - I||_F^2 with view cross-correlation G; small init; plain gradient descent.
    lam = torch.tensor([4.0, 2.0, 1.0, 0.5], dtype=torch.float64)
    Q = torch.linalg.qr(torch.randn(6, 6, generator=g, dtype=torch.float64))[0]
    G = Q[:, :4] @ torch.diag(lam) @ Q[:, :4].T                           # rank-4 cross-correlation in 6 dimensions
    W = (1e-4 * torch.randn(4, 6, generator=g, dtype=torch.float64)).requires_grad_()
    lr, t_half = 0.005, [None] * 4
    for step in range(6000):
        loss = ((W @ G @ W.T - torch.eye(4, dtype=torch.float64)) ** 2).sum()
        gW, = torch.autograd.grad(loss, W)
        with torch.no_grad():
            W -= lr * gW
            ev = torch.sort(torch.linalg.eigvalsh(W @ G @ W.T), descending=True).values
            for i in range(4):
                if t_half[i] is None and ev[i] > 0.5: t_half[i] = step
    pred = [np.log(0.5 / 1e-8) / (8 * lr * l.item()) for l in lam]       # e_i grows like exp(8 lr lambda_i t) from ~1e-8
    print("time steps at which embedding eigenvalue i passes 0.5:", t_half, " predicted (same order, ratios 1:2:4:8):", [round(p) for p in pred])
    ratios = [t_half[i] / t_half[0] for i in range(4)]
    print("measured ratios to the first mode:", [round(r, 2) for r in ratios])
    assert all(t_half[i] < t_half[i + 1] for i in range(3))
    # 2. Linear InfoNCE with augmentation noise larger than the data variance in some directions.
    rng = np.random.default_rng(2503)
    data_var = np.array([4.0, 3.0, 2.0, 1.0, 0.5, 0.25]); aug_var = np.array([0.5, 0.5, 0.5, 2.0, 2.0, 2.0])
    X = torch.tensor(rng.normal(size=(20000, 6)) * np.sqrt(data_var))
    Wc = (0.1 * torch.randn(6, 6, generator=g, dtype=torch.float64)).requires_grad_(); opt = torch.optim.Adam([Wc], lr=0.01)
    noise = lambda m: torch.tensor(rng.normal(size=(m, 6)) * np.sqrt(aug_var))
    for step in range(2000):
        idx = torch.tensor(rng.integers(0, 20000, 256)); x = X[idx]
        z1, z2 = (x + noise(256)) @ Wc.T, (x + noise(256)) @ Wc.T
        z1 = z1 / z1.norm(dim=1, keepdim=True); z2 = z2 / z2.norm(dim=1, keepdim=True)
        logits = z1 @ z2.T / 0.2; lab = torch.arange(256)
        loss = 0.5 * (torch.nn.functional.cross_entropy(logits, lab) + torch.nn.functional.cross_entropy(logits.T, lab))
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        sens = torch.linalg.norm(Wc, dim=0).numpy()                      # how strongly the embedding reads each input direction
        Z = X @ Wc.T; spec = torch.linalg.svdvals(Z - Z.mean(0)).numpy(); spec = spec / spec.max()
    print("data variance / augmentation variance per input direction:", np.round(data_var / aug_var, 2).tolist())
    print("embedding weight on each input direction (column norms of W):", np.round(sens, 3).tolist())
    print("normalised singular values of the embedding:", np.round(spec, 3).tolist())
    assert sens[:3].min() > 2 * sens[3:].max() and spec.min() < 0.1
ssl_dynamics_checks()
```

### Identifiability: when does a representation recover the generating factors?

The negative result of Chapter 22 (Locatello et al., 2019) says that without assumptions, no unsupervised method can recover the factors that generated the data. Contrastive learning comes with such assumptions, and two results make them explicit. **Zimmermann et al. (2021)** assume that observations are an injective function of latent variables distributed uniformly on a hypersphere, and that positive pairs are drawn from a conditional distribution concentrated around the anchor's latent (a von Mises–Fisher distribution). Then an encoder that minimises InfoNCE with a matching critic recovers the latent variables up to an orthogonal transformation: contrastive learning inverts the generative process. They report that the conclusion holds empirically even when the assumptions are violated substantially. **Von Kügelgen et al. (2021)** split the latent variables into content, which augmentations leave unchanged, and style, which they may change, and allow statistical and causal dependence between the two. They prove that, under sufficient conditions, learning from pairs of views identifies the content block up to an invertible map, in both generative and discriminative settings. Two readings matter in an interview. Identification is of a *block*, not of individual factors, so disentanglement within the content block is not implied. And what counts as content is decided by the augmentations: the theorem formalises the earlier observation that augmentations are the supervision. Chapter 26 gives the multimodal version (Daunhawer et al., 2023), where the "augmentation" is the other modality.

### Clustering objectives: Sinkhorn equipartition and the KoLeo regulariser

**Swapped assignments with equipartition.** SwAV (Caron et al., 2020) computes, for a batch of $B$ embeddings and $K$ prototypes, scores $S_{bk}$ and soft assignments $Q$, and trains each view to predict the other view's assignment. If $Q$ were the softmax of the scores, the trivial solution, every example assigned to the same prototype, would be available. SwAV instead constrains the assignments to use every prototype equally within the batch,

```math
\max_{Q\ge0}\ \mathrm{tr}(Q^\top S)+\varepsilon H(Q)\quad\text{subject to}\quad Q\mathbf 1_K=\tfrac1B\mathbf 1_B,\ \ Q^\top\mathbf 1_B=\tfrac1K\mathbf 1_K,
```

an entropy-regularised optimal-transport problem (Chapter 24) whose solution is $Q=\mathrm{diag}(u)\thinspace e^{S/\varepsilon}\mathrm{diag}(v)$, computed by a few Sinkhorn–Knopp iterations that rescale columns and rows alternately. Equipartition is the explicit version of what DINO's centring does approximately: in the two-entropy diagnostic of the DINO section, it forces the entropy of the batch-averaged assignment to its maximum $\log K$ while leaving each example's assignment sharp. DINOv2 replaces centring of the teacher by a Sinkhorn–Knopp step for this reason. In the laboratory, with a shared bias towards one prototype, the softmax gives that prototype 27.6 percent of the batch (uniform would be 6.25 percent) and mutual information 1.41 nats between input and prototype, while Sinkhorn's assignment gives every prototype 6.3 percent at most and mutual information 1.55 nats.

**KoLeo.** DINOv2 adds the regulariser $\mathcal L_{\mathrm{KoLeo}}=-\frac1n\sum_i\log\min_{j\ne i}\Vert z_i-z_j\Vert$ on the normalised features in a batch (Sablayrolles et al., 2018). It is, up to constants, the negative of the Kozachenko–Leonenko estimator of differential entropy, $\hat H=\frac dn\sum_i\log\rho_i+\log V_d+\psi(n)-\psi(1)$, where $\rho_i$ is the distance to the nearest neighbour and $V_d$ the volume of the unit ball. Minimising it maximises an entropy estimate, spreading features uniformly so that nearby but distinct images keep distinct embeddings, which matters for retrieval. The laboratory checks the estimator on Gaussian samples (2.887 nats against the exact 2.838 in two dimensions, 11.223 against 11.352 in eight) and shows the regulariser's value rising from 0.29 for uniform features on the sphere to 1.88 when half of them sit in one tight cluster.

### Scaling self-supervised vision, 2025

**Language-free scaling.** Fan et al. (2025) trained visual self-supervised models and CLIP models on the same MetaCLIP data and evaluated both as encoders for visual question answering. They report that the self-supervised models scale better with data and model size, do not saturate up to 7 billion parameters, and reach CLIP-level performance on a broad range of VQA and classic vision benchmarks; the gap previously attributed to language supervision was, in their controlled comparison, largely a difference in training data.

**Gram anchoring (DINOv3).** Long self-supervised training at scale improves global features while the dense, patch-level features degrade: patch similarities become noisy and lose locality, which hurts segmentation and correspondence. DINOv3 (Siméoni et al., 2025) adds a Gram-anchoring loss that keeps the student's patch-similarity structure close to that of an earlier checkpoint whose dense features were good,

```math
\mathcal L_{\mathrm{Gram}}=\big\Vert X_SX_S^\top-X_GX_G^\top\big\Vert_F^2,
```

where $X_S$ and $X_G$ are the $L_2$-normalised patch features of the student and of the "Gram teacher" for the same image. The design choice is in what this constrains. The Gram matrix is invariant to any orthogonal transformation of the feature space, $XR(XR)^\top=XX^\top$, so the student's features may keep changing, rotating and improving for the global objective, as long as the pairwise similarities between patches, which carry the dense structure, are preserved. The laboratory confirms the invariance (loss $4\times10^{-28}$ after a random rotation) and the sensitivity to the degradation it targets: pulling each patch halfway towards the image mean gives loss 12.7, and independent noise of 0.1 per coordinate 471.7. DINOv3 reports that, combined with data curation and post-hoc adaptation to resolution, model size and text alignment, the method yields dense features that surpass specialised models across many tasks without fine-tuning; these are the authors' reported results.

```python
# Clustering-based SSL and DINOv3's regulariser: Sinkhorn equipartition, the KoLeo entropy estimator, Gram-matrix invariances.
def clustering_and_gram_checks():
    import numpy as np
    from scipy.special import gammaln, digamma
    rng = np.random.default_rng(2504)
    # 1. Sinkhorn-Knopp (SwAV, DINOv2 teacher): equal prototype usage; softmax keeps a shared bias.
    B, K, eps = 512, 16, 0.05
    S = rng.normal(0, 0.1, (B, K)); S[:, 0] += 0.15; S[np.arange(B), rng.integers(0, K, B)] += 0.2   # shared bias + per-sample signal
    def two_entropies(Q):
        Q = Q / Q.sum(1, keepdims=True); pbar = Q.mean(0)
        return -(Q * np.log(Q + 1e-12)).sum(1).mean(), -(pbar * np.log(pbar + 1e-12)).sum()
    P_soft = np.exp((S - S.max(1, keepdims=True)) / eps); P_soft /= P_soft.sum(1, keepdims=True)
    Q = np.exp((S - S.max()) / eps)
    for _ in range(50):                                             # alternate: columns sum to 1/K, rows to 1/B
        Q /= Q.sum(0, keepdims=True); Q /= K; Q /= Q.sum(1, keepdims=True); Q /= B
    for name, M in (('softmax', P_soft), ('Sinkhorn', Q * B)):
        h_bar, h_pbar = two_entropies(M)
        print(f"{name:8s}: largest prototype share {(M / M.sum(1, keepdims=True)).mean(0).max():.3f} (uniform {1 / K:.3f}), "
              f"mean per-sample entropy {h_bar:.2f}, entropy of the mean {h_pbar:.2f} (log K = {np.log(K):.2f}), I(x; k) = {h_pbar - h_bar:.2f} nats")
    # 2. KoLeo: the Kozachenko-Leonenko estimator from nearest-neighbour distances recovers a Gaussian's entropy.
    for d in (2, 8):
        X = rng.normal(size=(4000, d)); D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); np.fill_diagonal(D, np.inf)
        rho = D.min(1); logV = d / 2 * np.log(np.pi) - gammaln(d / 2 + 1)
        H_kl = d * np.mean(np.log(rho)) + logV + digamma(4000) - digamma(1)
        print(f"d={d}: Kozachenko-Leonenko entropy {H_kl:.3f} nats, exact {0.5 * d * np.log(2 * np.pi * np.e):.3f}")
    Z = rng.normal(size=(1000, 16)); Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    Zc = Z.copy(); Zc[:500] = Zc[0] + 0.01 * rng.normal(size=(500, 16)); Zc /= np.linalg.norm(Zc, axis=1, keepdims=True)
    def koleo(Z): D = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1)); np.fill_diagonal(D, np.inf); return -np.mean(np.log(D.min(1)))
    print(f"KoLeo loss on the sphere: uniform {koleo(Z):.2f}, half the points in one tight cluster {koleo(Zc):.2f}")
    # 3. Gram anchoring: ||X_s X_s^T - X_g X_g^T||_F^2 on L2-normalised patch features.
    n, d = 196, 64
    Xg = rng.normal(size=(n, d)); Xg /= np.linalg.norm(Xg, axis=1, keepdims=True)
    gram = lambda X: X @ X.T
    loss = lambda Xs: ((gram(Xs) - gram(Xg)) ** 2).sum()
    Rot = np.linalg.qr(rng.normal(size=(d, d)))[0]
    blur = 0.5 * Xg + 0.5 * Xg.mean(0); blur /= np.linalg.norm(blur, axis=1, keepdims=True)
    noisy = Xg + 0.1 * rng.normal(size=(n, d)); noisy /= np.linalg.norm(noisy, axis=1, keepdims=True)
    print(f"Gram loss: rotated features {loss(Xg @ Rot):.1e}; features pulled halfway to the image mean {loss(blur):.1f}; "
          f"independent noise of 0.1 per coordinate {loss(noisy):.1f}")
    assert loss(Xg @ Rot) < 1e-20
clustering_and_gram_checks()
```

## The information bottleneck

The information bottleneck (Tishby, Pereira and Bialek, 1999) formalises a good representation $Z$ of an input $X$ for predicting $Y$ as one that keeps the information relevant to $Y$ and discards the rest:

```math
\min_{p(z\mid x)}\ I(X;Z)-\beta\thinspace I(Z;Y),
```

where $I$ is mutual information and $\beta$ trades compression against prediction. Because $Z$ is computed from $X$ alone, the Markov chain $Y\to X\to Z$ and the data-processing inequality give $I(Z;Y)\le I(X;Y)$: no representation can contain more information about the label than the input does. A **minimal sufficient** representation achieves $I(Z;Y)=I(X;Y)$ with the smallest $I(X;Z)$.

**Variational information bottleneck.** Mutual information is hard to estimate in high dimension, so Alemi et al. (2017) optimise variational bounds: with a stochastic encoder $p(z\mid x)$, a decoder $q(y\mid z)$ and a prior $r(z)$, $I(Z;Y)\ge\mathbb{E}[\log q(y\mid z)]+H(Y)$ and $`I(X;Z)\le\mathbb{E}_x[\mathrm{KL}(p(z\mid x)\thinspace\Vert\thinspace r(z))]`$. The resulting loss, cross-entropy plus $\beta^{-1}$ times a KL term, has the same form as a $\beta$-VAE's (Chapter 22) with a label-prediction term instead of reconstruction, and it improves robustness and calibration in some settings by limiting the information the network can encode.

**The deep-learning claim and its status.** Shwartz-Ziv and Tishby (2017) reported that networks first fit the labels and then compress (reduce $I(X;Z)$ of hidden layers), and proposed this compression as an explanation of generalisation. Later work showed that the observed compression depended on saturating activations and on how mutual information was estimated by binning; for deterministic networks with continuous inputs, $I(X;Z)$ is infinite or constant, so the measured quantity reflects the estimator rather than the network (Saxe et al., 2018). The bottleneck remains a useful objective and a way to think about invariance (contrastive objectives can be read as maximising $I$ between views while discarding view-specific information, Chapter 25's analysis of InfoNCE), but it is not an established explanation of why deep networks generalise. An interviewer asking about it usually wants this distinction.

### Trace the paired views by index

With two original examples A and B, concatenate the views in order $(A_1,B_1,A_2,B_2)$. The row for $A_1$ masks column 0 (itself), takes column 2 as its positive, and keeps columns 1 and 3 as negatives. The remaining positive indices are 3, 0 and 1. In a batch of size $B$ before concatenation, adding $B$ to the row index modulo $2B$ gives the matching view. With $B=1$ the only eligible column is the positive. Its softmax probability is 1, so that batch contributes zero loss and no useful training signal.

Now suppose an anchor has two valid positives. After masking the anchor itself, give the two positives and a negative softmax probabilities $1/2,1/4,1/4$. The loss based on total positive probability is $-\log(3/4)$. If the objective is the mean negative log-probability of the positives, its value is $-[\log(1/2)+\log(1/4)]/2$. The first can be small when one correct answer receives nearly all the mass. The second keeps charging for any labeled positive that receives very little. Choose based on whether retrieving any valid match is enough or each valid match matters. Negatives selected because they resemble the anchor may improve training. The finite-sample information bound earlier in the chapter assumes independent draws from the marginal candidate distribution.

## Implementation laboratory

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

# InfoNCE / NT-Xent for a batch of paired views, and its gradient structure.
def nt_xent(z1, z2, tau=0.1):
    z = F.normalize(torch.cat([z1, z2]), dim=1)          # (2N, d)
    N = z1.shape[0]
    sim = z @ z.T / tau
    sim.fill_diagonal_(float("-inf"))                     # a view is not its own candidate
    targets = (torch.arange(2 * N, device=z.device) + N) % (2 * N)
    return F.cross_entropy(sim, targets)

# One pair has no negatives. Two orthogonal pairs have two logit-zero negatives.
pairs = torch.eye(2)
torch.testing.assert_close(nt_xent(pairs[:1], pairs[:1]), torch.tensor(0.0))
expected_pair_loss = torch.log1p(2 * torch.exp(torch.tensor(-1.0)))
torch.testing.assert_close(nt_xent(pairs, pairs, tau=1.0), expected_pair_loss)

z1 = torch.randn(8, 16, requires_grad=True); z2 = z1.detach() + 0.1 * torch.randn(8, 16)
loss = nt_xent(z1, z2); loss.backward()
print("NT-Xent:", loss.item())

# Temperature sharpens the weighting of negatives.
anchor = F.normalize(torch.randn(16), dim=0)
cands = F.normalize(torch.randn(100, 16), dim=1)
for tau in [1.0, 0.1, 0.02]:
    p = torch.softmax(cands @ anchor / tau, 0)
    print(f"tau={tau}: weight on hardest negative {p.max().item():.3f}, effective number of negatives {1 / (p ** 2).sum().item():.1f}")

# Collapse diagnostics: per-dimension std and effective rank.
def effective_rank(Z):
    s = torch.linalg.svdvals(Z - Z.mean(0)); p = s / s.sum()
    return torch.exp(-(p * torch.log(p + 1e-12)).sum()).item()
healthy = torch.randn(512, 64); dim_collapsed = torch.randn(512, 4) @ torch.randn(4, 64); collapsed = torch.ones(512, 64) + 1e-4 * torch.randn(512, 64)
for name, Z in [("healthy", healthy), ("dimensional collapse", dim_collapsed), ("complete collapse", collapsed)]:
    print(f"{name:22s} mean std {Z.std(0).mean().item():.4f}  effective rank {effective_rank(Z):.1f}")
# For complete collapse the effective rank of the centered residual noise is meaningless: check the std first.

# VICReg terms.
def vicreg(z1, z2, lam=25.0, mu=25.0, nu=1.0, gamma=1.0):
    inv = F.mse_loss(z1, z2)
    def var(z): return F.relu(gamma - torch.sqrt(z.var(0) + 1e-4)).mean()
    def cov(z):
        zc = z - z.mean(0); c = (zc.T @ zc) / (len(z) - 1)
        return (c - torch.diag(torch.diag(c))).pow(2).sum() / z.shape[1]
    return lam * inv + mu * (var(z1) + var(z2)) + nu * (cov(z1) + cov(z2))
print("VICReg collapsed:", vicreg(collapsed, collapsed).item(), " healthy pair:", vicreg(healthy, healthy + 0.1 * torch.randn_like(healthy)).item())

# Barlow Twins loss on standardized embeddings.
def barlow(z1, z2, lam=5e-3):
    z1 = (z1 - z1.mean(0)) / z1.std(0); z2 = (z2 - z2.mean(0)) / z2.std(0)
    c = z1.T @ z2 / len(z1)
    on = (torch.diagonal(c) - 1).pow(2).sum(); off = (c - torch.diag(torch.diagonal(c))).pow(2).sum()
    return on + lam * off
print("Barlow, independent views:", barlow(healthy, torch.randn(512, 64)).item(), " aligned views:", barlow(healthy, healthy + 0.05 * torch.randn_like(healthy)).item())

# A miniature BYOL/SimSiam on 2D data: the stop-gradient matters.
def train_siamese(stop_grad, predictor=True, steps=600):
    torch.manual_seed(0)
    enc = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 16))
    pred = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 16)) if predictor else nn.Identity()
    opt = torch.optim.SGD(list(enc.parameters()) + list(pred.parameters()), lr=0.05, momentum=0.9, weight_decay=1e-4)
    X = torch.randn(1024, 8)
    for _ in range(steps):
        v1, v2 = X + 0.3 * torch.randn_like(X), X + 0.3 * torch.randn_like(X)
        z1, z2 = enc(v1), enc(v2); p1, p2 = pred(z1), pred(z2)
        t1, t2 = (z1.detach(), z2.detach()) if stop_grad else (z1, z2)
        loss = -(F.cosine_similarity(p1, t2).mean() + F.cosine_similarity(p2, t1).mean()) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    Z = F.normalize(enc(X), dim=1)
    return round(loss.item(), 3), round(Z.std(0).mean().item(), 4), round(effective_rank(Z), 2)
print("SimSiam (stop-grad + predictor): loss, std, erank =", train_siamese(True))
print("no stop-gradient:                loss, std, erank =", train_siamese(False))
# Without the stop-gradient the per-dimension std of normalized embeddings drops toward zero: collapse.

# MAE-style random masking with ids_restore.
def random_masking(x, ratio=0.75):
    B, N, D = x.shape; keep = int(N * (1 - ratio))
    noise = torch.rand(B, N); ids_shuffle = noise.argsort(1); ids_restore = ids_shuffle.argsort(1)
    visible = torch.gather(x, 1, ids_shuffle[:, :keep, None].expand(-1, -1, D))
    mask = torch.ones(B, N); mask[:, :keep] = 0; mask = torch.gather(mask, 1, ids_restore)
    return visible, mask, ids_restore
x = torch.arange(2 * 16 * 3, dtype=torch.float).view(2, 16, 3)
vis, mask, ids_restore = random_masking(x)
full = torch.cat([vis, torch.zeros(2, 16 - vis.shape[1], 3)], 1)
restored = torch.gather(full, 1, ids_restore[:, :, None].expand(-1, -1, 3))
assert torch.equal(restored[mask == 0], x[mask == 0])
assert (restored[mask == 1] == 0).all()
assert (mask.sum(1) == 12).all()
print("visible tokens:", vis.shape[1], " restoration puts visible tokens back in place:",
      torch.equal(restored[mask == 0], x[mask == 0]))
```

## Interview questions with model answers

**"Why does InfoNCE not collapse?"** Negatives in the denominator penalize making all embeddings similar: a constant representation gives every candidate the same score, so the loss stays at $\log(K+1)$. The gradient pushes the anchor away from negatives in proportion to their current similarity.

**"What does the temperature do?"** It scales similarities before the softmax: small $\tau$ concentrates gradient on the hardest negatives and encourages uniformity, but amplifies false negatives; large $\tau$ spreads gradient and is more tolerant.

**"Why do BYOL and SimSiam avoid collapse without negatives?"** Collapse remains a fixed point, but the asymmetric predictor and the stop-gradient make the training dynamics avoid it; removing either causes collapse in SimSiam.

**"How do VICReg and Barlow Twins prevent collapse?"** By constraining batch statistics: VICReg keeps each dimension's variance above a threshold and decorrelates dimensions; Barlow Twins pushes the cross-view correlation matrix toward the identity, which requires invariant, non-redundant features.

**"Why does MAE mask 75% of patches?"** Images are redundant, so low masking ratios allow interpolation; a high ratio forces semantic reasoning and lets the encoder process only a quarter of the tokens.

**"BERT versus GPT as representation learners?"** BERT's bidirectional context gives strong encodings for understanding tasks but no normalized joint likelihood and only 15% of tokens as targets; causal language models get a target at every position and generate naturally, and at scale they also learn excellent representations.

**"What is a JEPA, and why predict in representation space?"** A predictor maps a context's representation to a target's representation; predicting representations rather than pixels lets the model ignore unpredictable detail. Collapse must be prevented by EMA targets and asymmetry, and the predictor must be told where the target is.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Self-supervised learning is a frequent research-interview topic (InfoNCE is mentioned explicitly in candidate reports from DeepMind interviews), and the hard questions concern what the objectives actually estimate, why they do not collapse, and how to evaluate the result.

**Q1 (math). "Show that InfoNCE gives a lower bound on mutual information, and explain why the bound saturates at $\log N$."** InfoNCE with one positive and $N-1$ negatives is $L=-\mathbb{E}[\log\frac{e^{f(x,y^+)}}{\sum_{j=1}^Ne^{f(x,y_j)}}]$, a cross-entropy for identifying the positive among $N$ candidates. Oord et al. (2018) and Poole et al. (2019) showed $I(X;Y)\ge\log N-L$. The complete finite-sample proof is given in "A complete finite-sample InfoNCE argument" above. The optimal critic is $f(x,y)=\log p(y\mid x)/p(y)+c(x)$, and with it the loss is the expected negative log-probability that the true pair is identified; that probability is at most one, so $L\ge0$ and the bound can never exceed $\log N$. With a batch of 256, the bound is at most $\log256\approx5.5$ nats, however much information the views share. This is one explanation for why contrastive methods benefit from many negatives (large batches in SimCLR, a queue in MoCo), and also a caution: InfoNCE performance is not explained by mutual information alone, since Tschannen et al. (2020) showed that maximizing tighter MI estimators can give worse representations; the inductive biases of the encoder and the critic matter at least as much.

**Q2 (math). "What are alignment and uniformity?"** Wang and Isola (2020) decomposed the contrastive loss with normalized embeddings, in the limit of many negatives, into two terms. Alignment, $\mathbb{E}\Vert f(x)-f(x^+)\Vert^2$, measures how close positive pairs are. Uniformity, $\log\mathbb{E}[e^{-t\Vert f(x)-f(y)\Vert^2}]$ over independent pairs, measures how evenly embeddings spread over the unit sphere; it is minimized by the uniform distribution. Alignment alone is trivially optimized by a constant embedding, which is complete collapse; uniformity alone ignores the semantics; the negatives in InfoNCE supply the uniformity term. Both metrics are cheap to compute on a held-out set and correlate with downstream linear-probe accuracy, so they are useful diagnostics during training. The decomposition also explains the role of temperature: a low temperature weights nearby negatives heavily, sharpening uniformity locally.

**Q3 (depth). "Why does SimCLR discard the projection head after training?"** SimCLR passes the encoder's representation $h$ through a small MLP $g$ to get $z=g(h)$, applies the contrastive loss to $z$, and uses $h$ for downstream tasks. Linear-probe accuracy on $h$ is substantially higher than on $z$ (by more than ten points in the paper). The contrastive loss makes $z$ invariant to the augmentations, removing information such as colour or orientation that augmentations vary but that some downstream tasks need; the projection head lets $h$ keep that information while $z$ discards it. Analyses also show that the head absorbs much of the dimensional collapse (Q5), so $h$ has a richer spectrum. The general lesson is that the layer where a self-supervised loss is applied is not necessarily the best layer for transfer, which is why probing several layers is standard.

**Q4 (depth). "How do the augmentations determine what a contrastive model learns?"** The objective makes representations invariant to the transformations used to create positive pairs and discriminative between different images, so the augmentation set defines the invariances. SimCLR's ablations found that random cropping combined with colour distortion was crucial: with crops alone, the network can identify positive pairs by matching colour histograms, a shortcut that solves the task without learning object features. Augmentations that destroy task-relevant information hurt downstream tasks that need it, for instance colour invariance is harmful for flower species classification, and rotation invariance for tasks where orientation matters. For new modalities (audio, time series, medical images), choosing augmentations is the main design problem, and masked prediction (MAE, Q7) or predictive objectives in latent space (JEPA) are attractive partly because they need fewer hand-designed invariances.

**Q5 (debugging). "Your self-supervised model has not collapsed to a constant, but downstream performance is poor. What do you check?"** Dimensional collapse: the embeddings may occupy only a low-dimensional subspace of the embedding space, which satisfies the loss partially without being a constant (Jing et al., 2022). Compute the effective rank of the centered embeddings or of their covariance and state which spectrum you normalized; a spectrum that falls off steeply, with most dimensions near zero, indicates collapse. Also check alignment and uniformity (Q2), the variance of each embedding dimension across a batch (VICReg's variance term targets this directly), and whether a trivial shortcut exists in the augmentations (Q4). For non-contrastive methods, check the predictor and the EMA schedule, since BYOL-style methods collapse if the predictor is removed or the target network is updated too fast.

**Q6 (depth). "How does DINO avoid collapse without negatives?"** DINO trains a student to match the output distribution of a teacher, an exponential moving average of the student, across different crops, with a cross-entropy between softmax outputs over $K$ prototype dimensions. Two operations on the teacher's outputs prevent collapse. Centering subtracts a running mean of the teacher's logits, which prevents any single dimension from dominating, but on its own encourages a uniform output. Sharpening uses a low teacher temperature, which pushes the teacher towards confident outputs, but on its own encourages a one-hot collapse. Together they balance: the teacher's output is neither uniform nor constant. The multi-crop strategy, in which the student sees small local crops and the teacher only global crops, forces local-to-global correspondence. DINO's attention maps segment objects without supervision, which made it a standard visual backbone, and DINOv2 scaled it with curated data.

**Q7 (math). "MAE masks 75% of patches. How much faster is its encoder than an encoder that sees all patches?"** The MAE encoder processes only the visible patches, without mask tokens, and a lightweight decoder processes the full set. With $n$ patches and keep ratio $r=0.25$, the encoder's linear layers cost $r$ times as much and its attention $r^2$ times as much: for a ViT-L at $224\times224$ with 196 patches, the encoder sees 49 tokens, about four times less compute for the MLP and projections and sixteen times less for attention. He et al. (2022) reported overall pre-training speedups of about three times or more, depending on decoder size. The high masking ratio is also what makes the task hard enough: images are spatially redundant, so with low masking, missing patches can be inferred by interpolating neighbours without semantic understanding. BERT masks only 15% because language is information-dense and each token is harder to infer. Masked modelling transfers well with fine-tuning but gives weaker linear-probe accuracy than contrastive methods, because its features are not trained to be linearly separable.

**Q8 (stats). "Linear probe, $k$-NN, or fine-tuning: how should you evaluate a self-supervised representation?"** A linear probe trains a linear classifier on frozen features and measures how linearly accessible the label information is; it is cheap and widely reported, but sensitive to feature normalization and probe regularization, and it penalizes features that contain the information non-linearly. $k$-NN classification on frozen features needs no training and measures whether neighbourhoods are semantically meaningful, with few hyperparameters. Fine-tuning measures how good the representation is as an initialization, which is what matters for many applications, but it can hide poor frozen features, since a large fine-tuning dataset can compensate. The methods can rank models differently (MAE versus contrastive models, Q7). A sound evaluation reports more than one, tunes the probe's hyperparameters on a validation split, uses several downstream tasks and low-label regimes (1% and 10% of labels), and controls pre-training compute when comparing methods.

**Q9 (depth). "What are false negatives in contrastive learning, and how are they handled?"** In instance discrimination, every other image in the batch is treated as a negative, including images of the same class or even near-duplicates. With $C$ roughly balanced classes, a fraction of about $1/C$ of negatives are semantically positive: 10% for CIFAR-10. Pushing them apart conflicts with the semantic structure that downstream tasks need. Remedies include debiased contrastive losses, which correct the negative term for an estimated class prior (Chuang et al., 2020); removing or down-weighting negatives that are too similar to the anchor; supervised contrastive learning, which treats all same-label examples as positives when labels exist; and clustering-based methods (SwAV, DINO) that contrast against prototypes rather than individual instances. Hard-negative mining, which emphasizes the most similar negatives, sharpens learning but increases the risk of selecting false negatives, so it is usually combined with one of these corrections.

```python
# Checks for the interview answers of this section.
import numpy as np, torch
torch.manual_seed(0)

# Q1: log N - InfoNCE <= log N, approached as the critic separates pairs; true MI here is large.
def infonce(z1, z2, tau):
    logits = z1 @ z2.T / tau; return torch.nn.functional.cross_entropy(logits, torch.arange(len(z1))).item()
for N in (16, 256, 4096):
    x = torch.nn.functional.normalize(torch.randn(N, 64), dim=-1); y = torch.nn.functional.normalize(x + 0.05 * torch.randn(N, 64), dim=-1)
    L = infonce(x, y, 0.05); print(f"Q1 N={N:>4}: log N - L = {np.log(N) - L:.3f}  (log N = {np.log(N):.3f})")

# Q2 and Q5: alignment, uniformity, and effective rank for healthy vs dimensionally collapsed embeddings.
def metrics(z, zp):
    z = torch.nn.functional.normalize(z, dim=-1); zp = torch.nn.functional.normalize(zp, dim=-1)
    align = (z - zp).pow(2).sum(-1).mean().item(); unif = torch.log(torch.exp(-2 * torch.pdist(z).pow(2)).mean()).item()
    s = torch.linalg.svdvals(z - z.mean(0)); p = s / s.sum(); erank = torch.exp(-(p * torch.log(p)).sum()).item()
    return align, unif, erank
base = torch.randn(2000, 128); collapsed = base[:, :4] @ torch.randn(4, 128)
for name, z in (("healthy", base), ("collapsed to 4 dims", collapsed)):
    a, u, e = metrics(z, z + 0.1 * torch.randn_like(z)); print(f"Q2/Q5 {name}: alignment {a:.3f}, uniformity {u:.3f}, effective rank {e:.1f}")

# Q7: MAE encoder cost ratios for keep ratio 0.25 with 196 patches.
n = 196; r = 0.25; print("Q7 tokens seen:", int(n * r), " linear-cost ratio:", 1 / r, " attention-cost ratio:", 1 / r ** 2)

# Q9: fraction of same-class negatives with C balanced classes.
for C in (10, 100, 1000):
    labels = np.random.default_rng(0).integers(0, C, 4096); same = (labels[:, None] == labels[None, :]).sum() - len(labels)
    print(f"Q9 C={C}: fraction of negatives from the same class {same / (len(labels) * (len(labels) - 1)):.4f}")
```

**Q10 (math). "In a linear JEPA, why does removing the stop-gradient cause collapse, while keeping it does not, even though the collapsed encoder has zero loss in both cases?"** Without the stop-gradient the loss $\frac12\mathbb{E}\Vert V\bar Wx-\bar Wy\Vert^2$ is a function of all parameters with global minimum zero at $\bar W=0$, and gradient descent on it shrinks the encoder because the target term $\frac12\mathbb{E}\Vert\bar Wy\Vert^2$ is minimized by a small encoder. With the stop-gradient the update is not the gradient of any fixed function: the target is frozen within each step but moves with the encoder, so the existence of a zero-loss collapsed point says nothing about where the dynamics go. For small positive initialization the scalar dynamics $\dot{\bar w}=\lambda\bar w^{3-1/L}-(\lambda/\rho)\bar w^3$ have a repelling fixed point at zero and an attracting one at $\rho^L$. The check below runs both versions and also confirms the fixed point.

**Q11 (depth). "JEPA and MAE both predict masked content. Which features does each learn first, and why does depth matter?"** In the deep linear model, MAE's critical time depends to leading order only on the cross-covariance $\lambda$, so features that covary strongly between views are learned first even when they are noisy. JEPA's critical time has a next-to-leading term proportional to $1/\rho$, where $\rho=\lambda/\sigma^2$ is the regression coefficient, so among features with equal covariance, the more predictable ones are learned first, and the term's weight grows with encoder depth $L$. The difference comes from the target: MAE's target $y$ is fixed, while JEPA's target $\bar Wy$ grows with the encoder, which multiplies the growth rate by an extra power of $\bar w$ and makes the dynamics sensitive to the ratio $\lambda/\sigma^2$. State the limits: linear networks, simultaneously diagonal statistics, small initialization, gradient flow.

**Q12 (design). "You have a frozen video JEPA encoder and 50 hours of unlabelled robot video with actions. Design a planner and say what will fail first."** Train an action-conditioned predictor on top of the frozen encoder with teacher forcing and a short rollout loss, so that it is trained on its own outputs. Specify goals as images, define the energy as the $\ell_1$ distance between predicted and goal representations, and optimize short action sequences with the cross-entropy method inside a model-predictive-control loop, constraining each action to a small set. What fails first: tasks that need moves away from the goal before reaching it (a greedy one-step energy cannot represent them), regions of action space the data never covered (the planner will find actions where the predictor is wrongly optimistic), and changes of camera or embodiment that move the representation. Evaluate by success rate on held-out goals and scenes, report planning time per action, and compare with a behaviour-cloning baseline trained on the same data.

**Q13 (math). "Why does LeJEPA test Gaussianity on random one-dimensional projections, and why a characteristic-function statistic rather than matching moments?"** By the Cramér-Wold theorem, two distributions on $\mathbb{R}^d$ are equal if and only if every one-dimensional projection is equal, so averaging a univariate test over random directions resampled each step tests the full distribution without estimating $d$-dimensional densities or a $d\times d$ covariance. The Epps-Pulley statistic integrates the weighted squared difference between the empirical and Gaussian characteristic functions; since $\vert e^{\mathrm{i}tx}\vert=1$, every sample's contribution and gradient are bounded, while moment-based statistics have gradients that grow polynomially with outliers. It costs time linear in the batch and needs only averages that can be summed across devices. VICReg matches only the first two moments, which leaves non-Gaussian clustered batches with identity covariance unpenalized.

```python
# Checks for Q10-Q13.
import numpy as np, torch

# Q10: scalar JEPA dynamics have an unstable fixed point at 0 and a stable one at rho**L.
lam, rho, L = 0.5, 0.6, 3
f = lambda w: lam * w ** (3 - 1 / L) - lam / rho * w ** 3
w = 0.05
for _ in range(200000): w += 0.05 * f(w)
print("Q10 JEPA fixed point", round(w, 4), "rho**L", rho ** L); assert abs(w - rho ** L) < 1e-3
eps = 1e-3; print("Q10 derivative at w=1e-3 (positive: zero repels small weights):", f(eps) > 0)

# Q11: with equal lambda, MAE dynamics do not depend on rho at leading order; JEPA's do.
def t_half(kind, rho, L=2, eps=0.01, lam=0.5, dt=0.05):
    w, t, target = eps, 0., (rho ** L if kind == 'jepa' else rho ** (L / (L + 1)))
    p = 3 - 1 / L if kind == 'jepa' else 2 - 1 / L
    while w < 0.5 * target: w += dt * (lam * w ** p - lam / rho * w ** 3); t += dt
    return t
for kind in ('jepa', 'mae'):
    print(f"Q11 {kind}: time ratio rho=0.3 vs rho=0.9 = {t_half(kind, 0.3) / t_half(kind, 0.9):.2f}")

# Q13: a clustered batch with identity covariance passes VICReg's moment terms but not a slice test.
rng = np.random.default_rng(0); N, d = 4096, 8
Z = rng.choice([-1., 1.], size=(N, d))              # mean 0, covariance I, far from Gaussian
cov = np.cov(Z.T); print("Q13 max |cov - I|", np.abs(cov - np.eye(d)).max().round(3))
t = np.linspace(-5, 5, 17); w = np.exp(-t ** 2)
def ep(x): return len(x) * np.trapz(np.abs(np.exp(1j * t[None] * x[:, None]).mean(0) - np.exp(-t ** 2 / 2)) ** 2 * w, t)
a = rng.normal(size=d); a /= np.linalg.norm(a); e1 = rng.normal(size=N)
print("Q13 Epps-Pulley, binary batch on a random direction:", round(ep(Z @ a), 2), " Gaussian:", round(ep(e1), 2),
      " binary batch along a coordinate axis:", round(ep(Z[:, 0]), 1))
```

**Q14 (math). "Give a contrastive loss whose minimiser you can write down, and say what guarantee it gives."** The spectral contrastive loss $-2\mathbb E[f(x)^\top f(x^+)]+\mathbb E[(f(x)^\top f(x'))^2]$, in coordinates $F_x=\sqrt{w_x}f(x)$, equals $\Vert\bar A-FF^\top\Vert_F^2$ up to a constant, where $\bar A$ is the normalised adjacency matrix of the augmentation graph. By Eckart–Young, its $k$-dimensional minimiser spans the top-$`k`$ eigenvectors of $\bar A$: contrastive learning with this loss is spectral clustering of the graph that augmentations define. HaoChen et al. bound the linear-probe error by a quantity that grows with the probability that a positive pair crosses classes and shrinks with the $(k+1)$-th eigenvalue of the normalised Laplacian, so augmentations must rarely mix classes and the embedding must have at least as many dimensions as there are well-separated clusters; the laboratory shows a probe failing at $k=2$ and succeeding at $k=4$ for four classes. The guarantee is about the population minimiser; it says nothing about how fast a network reaches it.

**Q15 (depth). "During SSL training the effective rank of the embedding rises in steps. Why?"** In a linearised model, each eigenmode of the views' cross-correlation grows from a small initial value at a rate proportional to its eigenvalue, $e_i\propto e^{8\eta\lambda_it}$, and saturates at its target, so modes switch on one at a time at times $t_i\approx\log(1/e_0)/(8\eta\lambda_i)$ in decreasing order of eigenvalue (Simon et al., 2023); the same steps appear when ResNets are trained with Barlow Twins, SimCLR and VICReg. Implications: early checkpoints have lower-rank embeddings, small initialisation lengthens the plateaus, the fine-grained low-eigenvalue features come last, and a rank that stops rising can mean either convergence or that the remaining modes are too weak to learn within the budget, which is a signal to examine augmentation strength (strongly augmented directions are down-weighted, the dimensional-collapse mechanism of Jing et al.).

**Q16 (depth). "What does DINOv3's Gram anchoring constrain, and why not simply distil the earlier checkpoint's features?"** It penalises the difference between the student's and an earlier checkpoint's Gram matrices of normalised patch features, $\Vert X_SX_S^\top-X_GX_G^\top\Vert_F^2$, which preserves the patch-to-patch similarity structure that dense tasks use. The Gram matrix is invariant to orthogonal transformations of the feature space, so the student remains free to rotate and refine its features for the global objective; distilling the features themselves would pin them to the old checkpoint's coordinates and stop that improvement. The laboratory shows the invariance (zero loss after a random rotation) and the sensitivity to the degradations Gram anchoring targets, features drifting towards the image mean or becoming noisy.

```python
# Checks for Q14-Q16.
import numpy as np
lam = np.array([4.0, 2.0, 1.0, 0.5]); eta, e0 = 0.005, 1e-8
print("Q15 predicted step times:", np.round(np.log(1 / e0) / (8 * eta * lam)).astype(int).tolist())
rng = np.random.default_rng(2505); X = rng.normal(size=(10, 6)); R = np.linalg.qr(rng.normal(size=(6, 6)))[0]
print("Q16 Gram invariance under rotation:", np.abs(X @ X.T - (X @ R) @ (X @ R).T).max() < 1e-12)
```

## Exercises

**Exercise 25.1.** Show that for a collapsed representation, InfoNCE with $K$ negatives equals $\log(K+1)$.

*Solution.* All similarities are equal, so the softmax is uniform over $K+1$ candidates and the loss is $-\log\frac{1}{K+1}$.

**Exercise 25.2.** Derive $\partial\mathcal{L}/\partial s_j=p_j-\mathbf 1[j=+]$ for InfoNCE and interpret the size of the push from a negative.

*Solution.* Let $s_j$ be the similarity score after division by the positive temperature $\tau$. The index $+$ names the positive candidate. If $p_j=e^{s_j}/\sum_k e^{s_k}$, then the loss is $-\log p_+=-s_++\log\sum_k e^{s_k}$. The first term contributes $-1$ only for the positive score, and the derivative of the logarithm is $e^{s_j}/\sum_k e^{s_k}=p_j$. This gives the stated derivative with respect to the scaled score. For an unscaled negative similarity the derivative is $p_j/\tau$ by the chain rule, so a higher-scoring negative receives a larger gradient under the same normalization.

**Exercise 25.3.** With batch size 128 and embedding dimension 2,048, can VICReg's covariance term reach zero? What is the rank of the batch covariance?

*Solution.* The centered batch matrix has rank at most 127, so the covariance has at most 127 nonzero eigenvalues and cannot be the identity in 2,048 dimensions; the covariance term can only be partially satisfied, which is one reason these methods use large batches or smaller projector dimensions.

**Exercise 25.4.** An MLM is trained with the loss averaged over all positions, including unmasked ones, which are set to label $-100$ but whose count is still used in the denominator. What goes wrong?

*Solution.* The loss is divided by the total number of tokens instead of the number of masked tokens, scaling it by about 0.15 and making the effective learning rate depend on sequence length and padding; the per-example weighting also changes. Normalize by the global count of masked tokens.

**Exercise 25.5.** Why does BatchNorm in a contrastive encoder allow a shortcut, and how do SimCLR and MoCo avoid it?

*Solution.* Batch statistics differ slightly between subsets of the batch, so samples processed together can be matched through those statistics rather than their content. SimCLR computes BatchNorm statistics over the global batch, so both views of an image share the same statistics as everything else; MoCo shuffles samples across devices for the key encoder.

**Exercise 25.6.** In the linear JEPA model, derive the fixed point $\bar w_\infty=\rho^L$ and the MAE fixed point $\rho^{L/(L+1)}$, and compute both for $L=1,2,4$ with $\rho=0.5$. What happens to the ratio as $L$ grows?

*Solution.* Setting $\lambda\bar w^{3-1/L}=(\lambda/\rho)\bar w^3$ gives $\bar w^{-1/L}=1/\rho$, so $\bar w=\rho^L$; for MAE, $\bar w^{2-1/L}=\bar w^3/\rho$ gives $\bar w^{1+1/L}=\rho$. For $\rho=0.5$: JEPA $0.5,0.25,0.0625$; MAE $0.71,0.63,0.57$. The ratio JEPA/MAE is $\rho^{L^2/(L+1)}$, which tends to zero: deeper JEPA encoders suppress weakly predictable features far more than MAE does.

**Exercise 25.7.** I-JEPA removes from the context every patch that belongs to a target block. Describe what the network would learn if this step were omitted, and how a training curve would reveal it.

*Solution.* The predictor could copy the context encoder's features of the target patches through attention, and the context encoder's features would only need to match the EMA encoder's at the same positions, which an almost identity-like mapping achieves. The loss would fall quickly to a low value while linear-probe accuracy stayed low; a probe evaluated during training, or the loss on a validation set with the overlap removed, exposes the shortcut.

**Exercise 25.8.** A planner using an action-conditioned JEPA reaches a low energy in simulation but the robot does not reach the goal. Give three causes and a test for each.

*Solution.* Model exploitation: the selected actions lie where the predictor is wrong; test by executing them and comparing predicted with encoded actual representations. Energy that does not reflect task success: distances in representation space can be dominated by irrelevant factors such as lighting; test by plotting energy against measured distance to goal on real rollouts. Compounding prediction error over the horizon: test by measuring prediction error as a function of rollout length, and compare a shorter horizon with replanning.

**Exercise 25.9.** Show that for a batch of embeddings that is exactly isotropic in covariance but takes only the values $\pm1$ in each coordinate, VICReg's variance and covariance terms are zero (with $\gamma=1$), yet the batch is not Gaussian. What does a sliced test detect?

*Solution.* Each coordinate has variance 1 and coordinates are independent, so the variance hinge is zero and the off-diagonal covariances vanish. Along a coordinate axis the projection is a two-point distribution whose characteristic function is $\cos t$, far from $e^{-t^2/2}$. Along a random direction the projection is a weighted sum of $d$ independent signs, which the central limit theorem pulls toward a Gaussian as $d$ grows, so the deviation is weaker there and the test relies on averaging many directions. In the Q13 check with $d=8$ and 4,096 samples, the statistic is 64 along a coordinate axis, 2.4 along a random direction, and 0.08 for Gaussian samples.

**Exercise 25.10.** Show that the spectral contrastive loss equals $\Vert\bar A-FF^\top\Vert_F^2-\Vert\bar A\Vert_F^2$ with $F_x=\sqrt{w_x}f(x)$ and $\bar A=D^{-1/2}AD^{-1/2}$.

*Solution.* $\mathbb E_{(x,x^+)}[f(x)^\top f(x^+)]=\sum_{x,x'}A_{xx'}f(x)^\top f(x')=\sum_{x,x'}\bar A_{xx'}F_x^\top F_{x'}=\mathrm{tr}(F^\top\bar AF)$, and $\mathbb E_{x,x'}[(f(x)^\top f(x'))^2]=\sum_{x,x'}w_xw_{x'}(f(x)^\top f(x'))^2=\sum_{x,x'}(F_x^\top F_{x'})^2=\Vert FF^\top\Vert_F^2$. Expanding $\Vert\bar A-FF^\top\Vert_F^2=\Vert\bar A\Vert_F^2-2\mathrm{tr}(F^\top\bar AF)+\Vert FF^\top\Vert_F^2$ gives the result.

**Exercise 25.11.** Show that the Sinkhorn–Knopp solution $Q=\mathrm{diag}(u)e^{S/\varepsilon}\mathrm{diag}(v)$ follows from the Lagrangian of the entropy-regularised assignment problem.

*Solution.* With multipliers $\alpha_b$ and $\beta_k$ for the row and column constraints, the Lagrangian is $\sum_{bk}Q_{bk}S_{bk}-\varepsilon\sum_{bk}Q_{bk}(\log Q_{bk}-1)+\sum_b\alpha_b(\frac1B-\sum_kQ_{bk})+\sum_k\beta_k(\frac1K-\sum_bQ_{bk})$. Setting the derivative in $Q_{bk}$ to zero gives $S_{bk}-\varepsilon\log Q_{bk}-\alpha_b-\beta_k=0$, so $Q_{bk}=e^{-\alpha_b/\varepsilon}e^{S_{bk}/\varepsilon}e^{-\beta_k/\varepsilon}$; the factors $u_b=e^{-\alpha_b/\varepsilon}$ and $v_k=e^{-\beta_k/\varepsilon}$ are found by alternately enforcing the two constraints.

**Exercise 25.12.** In the linearised Barlow Twins model, how much later is a mode with eigenvalue $\lambda/10$ learned than one with eigenvalue $\lambda$, and how does halving the initialisation scale change both times?

*Solution.* Times scale as $1/\lambda$, so the weaker mode takes ten times longer. Halving the initial weight scale multiplies the initial eigenvalue $e_0$ by $\frac14$ and adds $\log4/(8\eta\lambda_i)$ to each time, a fixed fraction $\log4/\log(1/e_0)$ of each.

## Fundamentals and follow-up

### Representation collapse

**Fundamentals.** An encoder maps every example to the vector $(1,0)$. What is the Euclidean distance between representations of two different examples?

**Follow-up.** A loss rewards only small squared distances between paired encoded views. Explain why a constant encoder is a global minimizer and describe a check that detects complete collapse.

### Worked solutions

**Fundamentals.** The distance is zero because their representations coincide. The encoded features supply no information that separates the examples.

**Follow-up.** Squared distance is nonnegative. A constant encoder achieves distance zero on every pair and reaches that lower bound. On a diverse held-out batch, measure the variance of each feature across examples. Zero variance in every feature indicates complete collapse on the batch. Nonzero variance alone leaves open whether the representation is informative for the task.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Deep Learning (Fall 2026)](source:C02). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

*Understanding Deep Learning* ([B01](source:B01)) and *Dive into Deep Learning* ([B02](source:B02)) cover self-supervised learning and BERT; Murphy's advanced-topics book ([B04](source:B04)) treats representation learning and its information-theoretic interpretations. Balestriero et al., "A cookbook of self-supervised learning" (2023), is a practical survey. Primary sources: van den Oord, Li, and Vinyals, "CPC" (2018); Chen et al., "SimCLR" (2020); He et al., "MoCo" (2020); Wang and Isola (2020) on alignment and uniformity; Tschannen et al. (2020) on mutual information; Grill et al., "BYOL" (2020); Chen and He, "SimSiam" (2021); Tian, Chen, and Ganguli (2021); Caron et al., "DINO" (2021); Oquab et al., "DINOv2" (2024); Zbontar et al., "Barlow Twins" (2021); Bardes, Ponce, and LeCun, "VICReg" (2022); Jing et al. (2022) on dimensional collapse; Devlin et al., "BERT" (2019); Liu et al., "RoBERTa" (2019); Clark et al., "ELECTRA" (2020); He et al., "MAE" (2022); Bao et al., "BEiT" (2022); LeCun, "A path towards autonomous machine intelligence" (2022); Assran et al., "I-JEPA" (2023); Bardes et al., "V-JEPA" (2024); Assran et al., "V-JEPA 2: self-supervised video models enable understanding, prediction and planning" (2025, arXiv:2506.09985); Littwin et al., "How JEPA avoids noisy features: the implicit bias of deep linear self distillation networks" (NeurIPS 2024); Garrido et al., "RankMe" (ICML 2023); Zhou, Pan, LeCun, and Pinto, "DINO-WM" (ICML 2025); Balestriero and LeCun, "LeJEPA: provable and scalable self-supervised learning without the heuristics" (2025, arXiv:2511.08544); Huang, LeCun, and Balestriero, "LLM-JEPA" (ICLR 2026).
