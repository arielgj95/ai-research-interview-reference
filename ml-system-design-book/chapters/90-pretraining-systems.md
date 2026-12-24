# Pretraining system design

Pretraining is the first and by far the most expensive stage of building a large language model: a network with tens or hundreds of billions of parameters learns to predict the next token on trillions of tokens of text, code and other data. A training plan states a model size, a dataset and a token target, but those numbers do not say how many days the run will take. The input pipeline may leave devices idle, long sequences cost more than short ones, and checkpoints, evaluations and restarts take time without advancing training. So we separate two things throughout: the work the model needs, and the progress the cluster actually delivers.

The result of pretraining is a **base model** that later stages adapt to follow instructions (Chapter 91) and that is finally served (Chapter 89). A pretraining system therefore has three parts, and the chapter follows them in order. The **plan** turns a budget into a model size, a token count and a number of days. The **data system** turns raw web pages, books and code into a clean, deduplicated, well-mixed stream of tokens. The **training system** turns that stream into weights on thousands of accelerators without wasting days on idle hardware, failures and restarts. Interviewers for training-infrastructure and research-engineering roles ask about all three, usually as one design question: "How would you pretrain a 100-billion-parameter model?"

**The running example.** We answer exactly that question throughout. The model is a dense transformer with $P=10^{11}$ parameters, trained on $T=2\times10^{12}$ tokens, on 4,096 accelerators of the H100 class (989 trillion dense BF16 operations per second each). Every section adds one piece: the compute and the days, the model's shape, the data budget, the batch and the number of steps, the memory per device, the parallel layout, the checkpoint size, the expected failures and the time to finish. The section "Worked design" near the end puts the pieces together.

## Planning the run

### Compute: where $6PT$ comes from

Start from the objective and the budget, not from architecture dimensions. The objective is a base model with certain capabilities (general knowledge, code, reasoning, languages, long context) to be post-trained and served. The budget is accelerator time. The training compute of a dense transformer is approximately

```math
C\approx6PT
```

floating-point operations for $P$ parameters and $T$ training tokens (Chapter 12), plus an attention term that matters at long contexts. The factor 6 is worth deriving, because interviewers ask for it. Almost all parameters sit in weight matrices, and a weight matrix of shape $m\times n$ applied to one token's activation vector costs $mn$ multiplications and $mn$ additions, that is, 2 operations per parameter per token in the forward pass. The backward pass computes two products of the same size for each matrix: the gradient with respect to the layer's input (to continue backpropagation) and the gradient with respect to the weights (to update them). That is 4 more operations per parameter per token, and $2+4=6$.

For the running example, $C=6\times10^{11}\times2\times10^{12}=1.2\times10^{24}$ operations. No real run achieves the accelerator's peak. The fraction it achieves is the **model FLOPs utilization**,

```math
\mathrm{MFU}=\frac{\text{model operations per token}\times\text{tokens per second}}{\text{number of accelerators}\times\text{peak operations per second}},
```

where "model operations" counts only the operations the model needs ($6P$ per token plus attention), not recomputations or overheads; 35 to 50% is typical for well-tuned dense training. An accelerator with $989\times10^{12}$ dense BF16 FLOP/s at 40% MFU delivers about $4\times10^{14}$ useful operations per second, so the run needs $1.2\times10^{24}/(3.96\times10^{14})=3.0\times10^9$ accelerator-seconds, about 840,000 accelerator-hours. Divided over 4,096 accelerators, that is 8.6 days at perfect availability, and about 10 days with a realistic **goodput** of 85% (goodput is the fraction of wall-clock time spent on training that is not lost to failures, restarts and checkpointing; a later section derives how it scales). Equivalently, the cluster must process $4096\times3.96\times10^{14}/(6\times10^{11})=2.7$ million tokens per second.

### How to split compute between parameters and tokens

The same compute can buy a large model trained on few tokens or a small model trained on many. **Scaling laws** (Kaplan et al., 2020; Hoffmann et al., 2022) describe the loss as a smooth function of $P$ and $T$, so the split can be optimized. The compute-optimal allocation of the Chinchilla analysis grows both in proportion, about 20 tokens per parameter. Combined with $C=6PT$, setting $T=20P$ gives $C=120P^2$, so $P=\sqrt{C/120}$: for $1.2\times10^{24}$ operations, $P=10^{11}$ and $T=2\times10^{12}$, exactly the running example, and for $10^{24}$ operations, $P\approx9\times10^{10}$ and $T\approx1.8\times10^{12}$.

Compute-optimal is not cost-optimal for deployment. A model that will serve trillions of tokens is cheaper to run if smaller, so production models are often trained far beyond 20 tokens per parameter (smaller models on many more tokens), accepting more training compute for lower inference cost; a later section quantifies the trade-off. Data availability is the other constraint: high-quality unique tokens are limited, and repeating data beyond a few epochs yields diminishing returns, which motivates better filtering, synthetic data, and multimodal and code sources. A later section models repetition.

### Model shape

A standard transformer layer with model width $d$ and a feed-forward expansion of four has about $12d^2$ parameters. The count is simple: attention has four $d\times d$ projections (queries, keys, values and output), $4d^2$; the feed-forward block maps $d$ to $4d$ and back, $2\times4d^2=8d^2$. So $P\approx12Ld^2$ for $L$ layers, plus embeddings (vocabulary size times $d$). For the running example, 80 layers of width 10,240 give $12\times80\times10{,}240^2=1.007\times10^{11}$. With gated feed-forward blocks (SwiGLU) the expansion is usually about $8/3$ with three matrices, which keeps the same $8d^2$.

Shape choices have operational consequences. Width should divide evenly by the tensor-parallel degree and match accelerator tile sizes (multiples of 128 are safe). Depth determines pipeline stage balance: 80 layers split evenly into 8 stages of 10. The number of key–value heads (grouped-query attention) sets the inference KV-cache size (Chapter 89). Vocabulary size affects embedding memory and tokenization efficiency. Architecture variants (mixture of experts, Chapter 20) change the compute-per-token and memory relationship and the parallel layout: a mixture-of-experts model with 400 billion parameters of which 40 billion are active per token costs about $6\times4\times10^{10}$ operations per token, like a dense 40-billion model, but needs memory for all 400 billion.

### Pilots and scaling curves

Before committing the full budget, train a ladder of smaller models (for example from 100 million to 10 billion parameters) on the same data and recipe, fit scaling curves, and check that the full run's predicted loss is on the curve. A common form for the loss as a function of compute is $L(C)=E+AC^{-\alpha}$, where $E$ is the irreducible loss (the entropy of text that no model can remove) and $A$ and $\alpha$ describe how fast the rest falls. Fitting three numbers from five pilots and extrapolating over three or four orders of magnitude is delicate, so the prediction needs an uncertainty band, which a bootstrap over the pilots' noise provides.

The next program shows both the plan arithmetic and the extrapolation. It confirms the numbers above (8.57 days ideal, 10.1 days at 85% goodput, 2.7 million tokens per second). Then it fits $L(C)$ to five noisy pilot losses between $10^{19}$ and $10^{21}$ operations, generated from a known law, and predicts the loss at $1.2\times10^{24}$. In our run the prediction was 2.131 against a true 2.106, with a 90% bootstrap band from 2.041 to 2.159 that contains the truth. Note that the fitted exponent (0.129) and irreducible loss (1.887) are both off from the truth (0.115 and 1.8): the three parameters trade off against each other, and only their combination within the fitted range is well determined.

Pilots also tune hyperparameters that transfer. With standard parameterization, the best learning rate shrinks as the model gets wider, so a learning rate tuned on a small model is wrong for the large one. **μP** (the maximal update parameterization; Yang et al., 2022) changes how weights are initialized and how learning rates scale per layer (for Adam, the learning rate of hidden matrices scales as one over the width) so that the optimal values stay nearly constant across width, and can be tuned on a small proxy. Pilots also validate the data mixture and expose instabilities at smaller cost.

```python
import numpy as np
# The running example: a dense 100B-parameter model on 2T tokens, 4,096 accelerators.
P, T, gpus, peak, mfu = 1e11, 2e12, 4096, 989e12, 0.40
C = 6 * P * T
per_gpu = peak * mfu
gpu_seconds = C / per_gpu
print(f"C = 6PT = {C:.2e} FLOPs; {per_gpu:.2e} FLOP/s per GPU at {mfu:.0%} MFU")
print(f"{gpu_seconds:.2e} GPU-seconds = {gpu_seconds / 3600:,.0f} GPU-hours = {gpu_seconds / gpus / 86400:.2f} days on {gpus} GPUs; "
      f"{gpu_seconds / gpus / 86400 / 0.85:.2f} days at 85% goodput")
print(f"cluster throughput {gpus * per_gpu / (6 * P):.3e} tokens/s; shape 80 x 10,240 gives P = {12 * 80 * 10240 ** 2:.3e}")
# Chinchilla rule of thumb: D = 20 N and C = 6 N D  ->  N = sqrt(C / 120).
N = np.sqrt(C / 120); print(f"20-tokens-per-parameter split of {C:.1e} FLOPs: N = {N:.2e}, D = {20 * N:.2e}")
# Pilot ladder: fit L(C) = E + A C^-alpha on five small runs and extrapolate 3-4 orders of magnitude.
rng = np.random.default_rng(90)
true = lambda c: 1.8 + 180 * c ** -0.115
Cs = np.logspace(19, 21, 5); Ls = true(Cs) + 0.004 * rng.normal(size=5)
def fit(Cs, Ls):
    best = None
    for a in np.linspace(0.05, 0.25, 401):                   # grid over the exponent, linear least squares for E and A
        Z = np.c_[np.ones_like(Cs), Cs ** -a]; coef = np.linalg.lstsq(Z, Ls, rcond=None)[0]
        r = np.sum((Z @ coef - Ls) ** 2)
        if best is None or r < best[0]: best = (r, a, coef)
    return best[1], best[2]
preds = []
for b in range(200):                                          # bootstrap over pilot noise for an uncertainty band
    a, (E, A) = fit(Cs, true(Cs) + 0.004 * rng.normal(size=5)); preds.append(E + A * 1.2e24 ** -a)
a, (E, A) = fit(Cs, Ls)
print(f"fit: E = {E:.3f}, A = {A:.1f}, alpha = {a:.3f}; predicted loss at 1.2e24: {E + A * 1.2e24 ** -a:.3f} "
      f"(true {true(1.2e24):.3f}); bootstrap 90% band [{np.quantile(preds, .05):.3f}, {np.quantile(preds, .95):.3f}]")
```

**Practice.** (a) Show that a matrix multiplication by an $m\times n$ weight costs $2mn$ operations per token, and why the backward pass costs twice the forward. (b) The same run achieves only 30% MFU. How many days does it take at 85% goodput? (c) A mixture-of-experts model has 200 billion parameters in total and 20 billion active per token. What is its training compute on 10 trillion tokens?

**Solutions.** (a) Each of the $m$ outputs is a dot product of length $n$: $n$ multiplications and $n-1$ additions, about $2n$; times $m$ outputs, $2mn$. The backward pass needs the gradient for the input ($W^\top$ times the output gradient, $2mn$) and for the weights (the outer product summed over tokens, $2mn$ per token), so $4mn$. (b) Time scales inversely with MFU: $8.57\times40/30=11.4$ days ideal, and $11.4/0.85=13.4$ days. (c) $6\times2\times10^{10}\times10^{13}=1.2\times10^{24}$, the same as the dense running example, with five times its parameter memory.

## Compute beyond $6PT$, and training for inference

The estimate $C\approx6PT$ answered the first planning question. Two refinements change the plan in practice: long sequences add work that $6PT$ does not count, and a model that will be served for a long time should be chosen by its total cost over its life, not by its training cost alone.

### The attention term

The count $6PT$ covers the matrix multiplications whose weights are the parameters: each parameter takes part in one multiply–add per token in the forward pass (2 operations) and two in the backward pass (4 operations). Attention adds work whose operands are both activations, the queries, keys and values computed for the current sequence, so it is not proportional to the number of parameters.

Count it for one layer and one query token that attends to $s$ earlier tokens, with total attention width $d$ (the number of heads times the head dimension). The scores $q^\top k_j$ for all $s$ keys are $s$ dot products of length $d$: $2sd$ operations. The weighted sum of the $s$ value vectors is another $2sd$. That is $4sd$ for full attention. With causal masking a token sees on average half of the sequence, and kernels that skip the masked tiles do only that work, so the forward cost is about $2sd$ per layer. The backward pass costs about twice the forward pass, as for any matrix product, so training costs about $6sd$ per layer and token. Over $L$ layers:

```math
C_{\text{token}}\approx6P+6Lsd .
```

To see when the second term matters, divide it by the first and use $P\approx12Ld^2$:

```math
\frac{6Lsd}{6P}\approx\frac{Lsd}{12Ld^2}=\frac{s}{12d}.
```

The ratio grows linearly with the context length $s$ and falls with the width $d$. For the running example ($d=10{,}240$, so $12d=122{,}880$) at $s=8{,}192$ it is $8{,}192/122{,}880=0.067$: attention adds 6.7%, and $6PT$ is a good estimate. At 131,072 tokens the ratio is above 1: a long-context phase costs about twice per token what $6PT$ predicts. A narrower model suffers more. For an 8-billion-parameter model of width 4,096, the program below measures 13% at 8,192 tokens and 215% at 131,072 (somewhat below $s/12d$, because its embeddings make $P$ larger than $12Ld^2$). This is why long-context extension of small models is so expensive per token and why it is done on a small fraction of the tokens. It also means that an MFU computed with $6P$ alone understates the hardware's work in that phase, and that a budget which ignores the term can be wrong by up to a factor of three.

The program computes the ratio exactly from the layer shapes. Look at the two columns: the exact ratio and the shortcut $s/12d$.

| Model | Context | Attention / dense work | $s/(12d)$ |
| --- | --- | --- | --- |
| 100B, 80 layers × 10,240 | 8,192 | 0.067 | 0.067 |
| 100B | 32,768 | 0.268 | 0.267 |
| 100B | 131,072 | 1.074 | 1.067 |
| 8B, 32 layers × 4,096 | 8,192 | 0.134 | 0.167 |
| 8B | 32,768 | 0.537 | 0.667 |
| 8B | 131,072 | 2.147 | 2.667 |

```python
import numpy as np

# Lab 90.A: attention FLOPs per training token relative to the 6P of the dense layers.
def r90a_flops_per_token(P, L, d, s, causal=True):
    attn = (6 if causal else 12)*L*s*d          # QK^T and AV, forward and backward
    return 6*P, attn

for r90a_name, r90a_P, r90a_L, r90a_d in (('100B, 80 x 10240', 1.0e11, 80, 10240), ('8B, 32 x 4096', 8.0e9, 32, 4096)):
    for r90a_s in (8192, 32768, 131072):
        r90a_lin, r90a_att = r90a_flops_per_token(r90a_P, r90a_L, r90a_d, r90a_s)
        print(f"{r90a_name:17s} context {r90a_s:6d}: attention/linear = {r90a_att/r90a_lin:5.3f} "
              f"(s/(12d) = {r90a_s/(12*r90a_d):5.3f} if P = 12Ld^2)")
```

### Training past the compute-optimal point

The compute-optimal split minimizes the loss for a fixed training budget. A model that will be served for a long time is better chosen by minimizing the cost of reaching a target quality over its whole life, training plus inference.

To make this precise, use the parametric scaling law fitted by Hoffmann et al. (ML Chapter 12),

```math
L(N,D)=E+AN^{-\alpha}+BD^{-\beta},
```

where $N$ is the number of parameters, $D$ the number of training tokens, $E$ the irreducible loss, and the two other terms the penalties for a finite model and finite data. A deployed model with $N$ parameters spends about $2N$ operations per token it processes (forward pass only), and over its lifetime it processes $T_{\text{inf}}$ tokens. Fix a target loss $\ell^\ast$. For every $N$ large enough, there is exactly one $D$ that reaches it; solve $\ell^\ast=E+AN^{-\alpha}+BD^{-\beta}$ for $D$:

```math
D(N)=\Big(\frac{B}{\ell^\ast-E-AN^{-\alpha}}\Big)^{1/\beta}.
```

The lifetime cost is training plus inference, $6N\thinspace D(N)+2N\thinspace T_{\text{inf}}$, and we choose $N$ to minimize it. Sardana et al. (2023) make this argument with the Chinchilla law and conclude that models expecting large inference demand should be smaller and trained longer.

The shape of the answer is visible without computation. As $N$ shrinks toward the size at which the model term $AN^{-\alpha}$ alone uses up the whole loss budget $\ell^\ast-E$, the denominator in $D(N)$ goes to zero and $D(N)$ explodes; so the optimum is never the smallest possible model. As $T_{\text{inf}}$ grows, the inference term $2NT_{\text{inf}}$ penalizes large $N$ more and more, so the optimum moves toward smaller models that buy back the lost quality with more training tokens.

**A caution about the constants.** The laboratory uses Hoffmann et al.'s published fit, $E=1.69$, $A=406.4$, $B=410.7$, $\alpha=0.34$ and $\beta=0.28$. With these numbers the compute-optimal point for $1.2\times10^{24}$ operations is $N=4.5\times10^{10}$ and $D=4.5\times10^{12}$, about 100 tokens per parameter, not the 20 used in the planning section. The 20 comes from Hoffmann et al.'s two other estimation methods, and a replication (Besiroglu et al., 2024) reports that the parametric fit is inconsistent with them and fits the underlying data poorly. So fitted constants move the answer by large factors. What transfers is the method; the plan should re-fit the law on the organization's own ladder of pilot runs, with its uncertainty.

**What the laboratory shows.** Holding the loss fixed at the compute-optimal model's 1.9051, the program finds the cheapest model for four lifetime inference volumes. Look at how the best size shrinks and the tokens per parameter grow.

| Lifetime inference tokens | Best $N$ | Training tokens $D$ | $D/N$ | Total cost | Saving vs compute-optimal model |
| --- | --- | --- | --- | --- | --- |
| 0 | $4.5\times10^{10}$ | $4.5\times10^{12}$ | 100 | $1.2\times10^{24}$ | 0 |
| $10^{12}$ | $4.1\times10^{10}$ | $5.0\times10^{12}$ | 123 | $1.28\times10^{24}$ | 0.4% |
| $10^{13}$ | $2.7\times10^{10}$ | $8.2\times10^{12}$ | 303 | $1.86\times10^{24}$ | 11.3% |
| $10^{14}$ | $1.5\times10^{10}$ | $2.5\times10^{13}$ | 1,676 | $5.11\times10^{24}$ | 49.8% |

A trillion inference tokens barely matter, because $2N\times10^{12}$ is small next to the training cost. At $10^{14}$ tokens, inference dominates, and a model a third the size trained on five times the tokens halves the total cost.

Two practical limits cap the argument. The extra tokens must exist: the optimum at $10^{14}$ inference tokens asks for 25 trillion training tokens, which brings in the repetition problem of the next sections. And the law is extrapolated far from where it was fitted, at hundreds or thousands of tokens per parameter, so the plan needs pilot runs in that regime.

```python
# Lab 90.B: inference-aware allocation on the Chinchilla law L(N, D) = E + A/N^a + B/D^b.
R90B_E, R90B_A, R90B_B, R90B_AL, R90B_BE = 1.69, 406.4, 410.7, 0.34, 0.28    # Hoffmann et al.'s fit

def r90b_loss(N, D):
    return R90B_E + R90B_A/N**R90B_AL + R90B_B/D**R90B_BE

def r90b_tokens_for(N, target):
    gap = target - R90B_E - R90B_A/N**R90B_AL
    return np.where(gap > 0, (R90B_B/np.maximum(gap, 1e-300))**(1/R90B_BE), np.inf)

# Chinchilla-optimal point for C = 1.2e24 FLOPs, by grid search along D = C/(6N).
r90b_C = 1.2e24
r90b_N = np.logspace(10, 12.5, 4000)
r90b_i = np.argmin(r90b_loss(r90b_N, r90b_C/(6*r90b_N)))
r90b_N0, r90b_D0 = r90b_N[r90b_i], r90b_C/(6*r90b_N[r90b_i])
r90b_target = r90b_loss(r90b_N0, r90b_D0)
print(f"compute-optimal at C = 1.2e24: N = {r90b_N0:.3g}, D = {r90b_D0:.3g}, D/N = {r90b_D0/r90b_N0:.1f}, loss {r90b_target:.4f}")
for r90b_inf in (0.0, 1e12, 1e13, 1e14):
    r90b_D = r90b_tokens_for(r90b_N, r90b_target)
    r90b_cost = 6*r90b_N*r90b_D + 2*r90b_N*r90b_inf               # training plus lifetime inference FLOPs
    r90b_j = np.argmin(r90b_cost)
    r90b_ref = 6*r90b_N0*r90b_D0 + 2*r90b_N0*r90b_inf
    print(f"lifetime inference {r90b_inf:7.0e} tokens: N = {r90b_N[r90b_j]:.3g}, D = {r90b_D[r90b_j]:.3g}, "
          f"D/N = {r90b_D[r90b_j]/r90b_N[r90b_j]:6.1f}, total {r90b_cost[r90b_j]:.3g} FLOPs "
          f"({max(0.0, 100*(1 - r90b_cost[r90b_j]/r90b_ref)):4.1f}% below the compute-optimal model)")
```

## The data pipeline

Data quality and composition are the largest determinants of model quality after scale, and the data pipeline is a large distributed system in its own right (Figure 90.1). For the running example, the pipeline must deliver 2 trillion tokens of good text. Since filtering and deduplication typically discard most of a raw web crawl, the crawl it starts from is many times larger.

![Figure 90.1. A pretraining data pipeline. Each stage is versioned and auditable; deduplication and decontamination run at corpus scale; the mixture and tokenization produce deterministic, checksummed shards that the training input pipeline streams.](../diagrams/sd-pretraining-data.pdf)

### Sources and extraction

**Sources.** The raw material comes from web crawls (Common Crawl and proprietary crawls, Chapter 71), books, scientific articles, code repositories, curated reference sources, conversational and question-answering data, multilingual sources, and, increasingly, synthetic data generated by earlier models. Every source carries a provenance record: where the data came from, when it was collected, under what terms, and whether opt-outs such as robots.txt directives and removal requests were honoured.

**Extraction.** HTML must be converted to text, removing navigation, boilerplate and advertising while keeping content structure (headings, lists, code blocks, tables); extraction quality strongly affects downstream quality, and two extractors run on the same crawl can produce corpora that train measurably different models. PDFs and scanned documents need layout-aware extraction and OCR. Code is extracted with repository structure and licences.

### Filtering

**Language identification and heuristic filters.** Documents are tagged by language with a fast classifier. Heuristic filters remove pages with too little text, too many symbols, repeated lines, or excessive boilerplate (as in the Gopher and C4 rules). Each rule is a cheap test with a threshold, for example "drop the page if more than 30% of its lines are duplicates of each other", and each is justified by an ablation rather than by intuition.

**Model-based quality filters.** A classifier scores each document by similarity to high-quality references (for example, a linear classifier on hashed word features trained to separate reference text from random web pages) or by an educational-value rating produced by a strong model (as in FineWeb-Edu, where a large model rated a sample of pages and a small classifier trained on those ratings scores the rest). The threshold trades quality against quantity: keeping the top 10% by score gives better tokens but ten times fewer of them, which matters when the token budget is fixed. **Perplexity filters** score each document with a small language model trained on clean text and remove those it finds very unlikely, which catches gibberish and machine-generated spam. **Safety and privacy filters** remove content such as sexual material involving minors (with hash matching against known content), and redact or remove personal data such as email addresses and phone numbers.

Every filter is evaluated by training small models with and without it, because intuitive filters sometimes remove useful data. A rule that drops pages with many numbers, for instance, can remove tables, sports results and much of the mathematics.

### Deduplication with MinHash

Web data contains massive duplication: mirrors, templates, syndicated content, boilerplate repeated across pages. Duplicates waste compute, raise memorization of repeated text (a privacy and copyright risk), and can harm quality. **Exact deduplication** uses hashes of documents or of normalized lines and paragraphs: two documents with the same hash are identical, and a distributed group-by on the hash keeps one copy. **Near-duplicate deduplication** must find pages that are almost the same (a news story with a different header, a template with different names), and comparing every pair of billions of documents is impossible. MinHash with locality-sensitive hashing (LSH) solves this; interviewers often ask for its mathematics, so we derive it.

Represent a document by its set of **shingles**, the overlapping windows of $k$ consecutive words (5 is common). The similarity of two documents is the **Jaccard index** of their shingle sets, $J(A,B)=\vert A\cap B\vert/\vert A\cup B\vert$. Now pick a random hash function $h$ and record the smallest hash value over each set, $m(A)=\min_{x\in A}h(x)$. The key fact is

```math
\Pr\big[m(A)=m(B)\big]=J(A,B).
```

The reason: the shingle with the smallest hash in $A\cup B$ is equally likely to be any element of the union, and the two minima agree exactly when that element lies in both sets, which happens for $\vert A\cap B\vert$ of the $\vert A\cup B\vert$ elements. So with $n$ independent hash functions, the fraction of agreeing minima estimates $J$ with standard error $\sqrt{J(1-J)/n}$, about 0.05 for $n=100$. The **signature** of a document is its $n$ minima, a fixed-size summary however long the document.

Signatures make comparisons cheap but there are still too many pairs. **LSH banding** avoids comparing them: split the $n$ minima into $b$ bands of $r$ rows ($n=br$), hash each band, and call two documents a candidate pair only if they agree on all $r$ rows of at least one band. For one band, all rows agree with probability $J^r$, so

```math
\Pr[\text{candidate}]=1-(1-J^r)^b .
```

With $r=5$ and $b=20$, a pair with $J=0.8$ becomes a candidate with probability 0.9996, one with $J=0.5$ with probability 0.47, and one with $J=0.3$ with probability 0.047. The curve is an S shape whose steep part sits near $(1/b)^{1/r}=0.55$, and choosing $r$ and $b$ moves the threshold. Candidates are then verified (by estimated or exact Jaccard), grouped into clusters by a connected-components computation, and one representative per cluster is kept. Deduplication at the substring level (suffix arrays) additionally removes long repeated spans inside otherwise different documents, such as licence texts and boilerplate footers.

### Contamination control

Evaluation benchmarks leak into web crawls, and a model trained on a benchmark's test set reports inflated scores. Decontamination searches the corpus for $n$-gram overlaps (for example 13-grams) with every evaluation set and removes or flags matching documents, maintained as new benchmarks appear. Why 13? Shorter windows match common phrases ("one of the most important") and remove innocent text; longer windows miss copies with small edits. It cannot be perfect: paraphrases and translations evade $n$-gram matching, as the next program shows, so evaluation also uses held-out, private and newly created test sets (Chapter 95).

The next program checks the MinHash estimate against the exact Jaccard index for documents with 2%, 5% and 15% of their words changed, prints the LSH candidate probabilities above, and runs a 13-gram decontamination check that catches a verbatim copy of a benchmark item but not a paraphrase of it.

```python
import hashlib, random, re
import numpy as np
random.seed(2)
def shingles(text, k=5):                                     # sets of k-word windows
    w = text.lower().split(); return {" ".join(w[i:i + k]) for i in range(len(w) - k + 1)}
def jaccard(a, b): return len(a & b) / len(a | b)
def minhash(sh, n=100):                                       # n salted hash functions; keep the minimum of each
    return np.array([min(int.from_bytes(hashlib.blake2b(f"{s}|{x}".encode(), digest_size=8).digest(), "big") for x in sh)
                     for s in range(n)], dtype=np.uint64)
vocab = [f"w{i}" for i in range(400)]
base = " ".join(random.choice(vocab) for _ in range(300))
words = base.split()
def edit(frac):                                               # replace a fraction of the words
    w = words.copy()
    for i in random.sample(range(len(w)), int(frac * len(w))): w[i] = random.choice(vocab)
    return " ".join(w)
A = shingles(base)
for frac in (0.02, 0.05, 0.15):
    B = shingles(edit(frac)); J = jaccard(A, B)
    est = np.mean(minhash(A) == minhash(B))
    print(f"{frac:.0%} of words changed: Jaccard {J:.3f}, MinHash estimate (100 hashes) {est:.2f}")
# LSH banding: b bands of r rows; a pair becomes a candidate if any band matches exactly.
p = lambda J, r=5, b=20: 1 - (1 - J ** r) ** b
print("candidate probability with r = 5, b = 20:", {J: round(p(J), 4) for J in (0.3, 0.5, 0.8)}, "threshold ~", round((1 / 20) ** (1 / 5), 3))
# Decontamination: flag a training document if it shares any 13-gram with a benchmark item.
def ngrams(text, n=13):
    w = re.findall(r"\w+", text.lower()); return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
bench = "the quick brown fox jumps over the lazy dog while the farmer counts seventeen sheep in the field"
docs = {"copy": "Answers: " + bench + " and more text.",
        "paraphrase": "a fast brown fox leaps over a sleepy dog while the farmer counts 17 sheep in the field",
        "unrelated": " ".join(random.choice(vocab) for _ in range(40))}
B13 = ngrams(bench)
print({k: bool(ngrams(v) & B13) for k, v in docs.items()})
```

### Mixtures

The training stream mixes sources in chosen proportions, and sampling in proportion to raw size is rarely best: web text would dominate, while code, mathematics, books and low-resource languages would be underrepresented. Mixture weights are chosen by small-scale ablations or by optimization methods that learn weights from proxy models (DoReMi), with **temperature sampling** across languages to upweight small languages. Temperature sampling draws source $i$ with probability proportional to $n_i^{\alpha}$, where $n_i$ is its size and $\alpha<1$. For two languages with 900 and 100 billion tokens, $\alpha=1$ gives shares 90% and 10%; $\alpha=0.5$ gives $\sqrt{900}:\sqrt{100}=30:10$, that is 75% and 25%; $\alpha=0$ gives 50% each.

Mixtures affect the number of **epochs** over each source: upweighting a small high-quality source means repeating it, which is useful up to a few epochs and harmful beyond. In the example above, with 1 trillion training tokens and $\alpha=0.5$, the small language supplies 250 billion tokens from 100 billion unique ones, 2.5 epochs. Mixtures often change during training: an **annealing** phase near the end, at low learning rate, upweights the highest-quality data and domain data (mathematics, code, instruction-like text), which improves benchmarks substantially. A later section treats the mixture as an optimization problem.

### Tokenization, packing and versioning

**Tokenization.** The tokenizer is part of the model: it determines sequence lengths (and therefore compute per document), the treatment of numbers, code and whitespace, and the efficiency across languages, since a tokenizer trained mostly on English splits other scripts into many more tokens. The **fertility** of a tokenizer, its average number of tokens per word, measures this. As an illustrative assumption, if a tokenizer produces 1.3 tokens per English word but 3 tokens per word of another language, a document in that language costs $3/1.3=2.3$ times as much compute and fills 2.3 times as much of the context window. Byte-level BPE or unigram tokenizers with vocabularies of 100,000–250,000 tokens are typical; a larger vocabulary lowers fertility but adds embedding parameters ($V\times d$, about 1.3 billion for $V=128{,}000$ and $d=10{,}240$). The tokenizer is trained on a sample of the mixture and fixed before training, because changing it requires retraining.

**Packing and sharding.** Tokenized documents are concatenated and cut into fixed-length training sequences (packing), with end-of-document tokens and, ideally, attention masks that prevent attending across document boundaries (Chapter 18), which avoids cross-document contamination of context. Packing matters for efficiency: padding each document to the sequence length would waste most of the compute when documents are short. Sequences are written to shards in a compact binary format with checksums, together with an index, so that the input pipeline can stream them and resume deterministically. **Dataset versioning** records every stage's code, parameters and outputs, so that a model can be traced to its data and a problem found in data can be traced to the models it affected.

**Practice.** (a) Two documents have shingle sets of sizes 90 and 110 that share 60 shingles. What is their Jaccard index, and with what probability does one MinHash agree? (b) With $r=10$ and $b=10$, where does the LSH threshold sit, and what happens to pairs with $J=0.5$? (c) Why is decontamination by $n$-gram overlap a lower bound on contamination?

**Solutions.** (a) The union has $90+110-60=140$ shingles, so $J=60/140=0.43$, and one MinHash agrees with probability 0.43. (b) The threshold is near $(1/10)^{1/10}=0.79$. A pair with $J=0.5$ is a candidate with probability $1-(1-0.5^{10})^{10}=0.0097$, so moderately similar pages are kept, which suits a policy of removing only near-copies. (c) It finds only verbatim overlaps of the chosen length. Paraphrased, translated or reformatted copies, and solutions discussed in other words, are missed, so true contamination is at least what the check finds.

### Practice with causal attention and compute accounting

Let $S$ be the sequence length and $d$ the total query width, summed over all heads, and count a multiply and an add as two operations. With full attention, all $S^2$ query–key pairs are computed. Each pair needs about $2d$ operations for its dot product, and applying the attention weights to the values needs about another $2d$ per pair, so the two products cost $4S^2d$ operations in the forward pass.

In causal attention, query $i$ sees only keys $1,\dots,i$. The number of visible pairs, counting the diagonal, is $1+2+\cdots+S=S(S+1)/2$. A kernel that skipped every invisible pair would therefore use $4d\cdot S(S+1)/2=2S(S+1)d$ operations for the same two products, a little more than half of the full count.

Check with four tokens: full attention has $4^2=16$ pairs, causal attention $1+2+3+4=10$, and the ideal causal count is $`10/16=62.5\%`$ of the full one. Two cautions keep this honest. A dense implementation may compute the masked pairs anyway and throw them away, and tiled kernels compute some masked work at the boundaries of their blocks, so the arithmetic ratio is not a prediction of the speedup. And projections, the softmax and the backward pass are separate costs. State which count you are estimating, then time the actual kernel, including its memory traffic, before planning a run.

## Repeated data and the mixture as an allocation problem

When the token budget exceeds the supply of good unique tokens, the mixture decides how often each source is repeated, and a repeated token is worth less than a fresh one. How much less? Muennighoff et al. (2023) trained hundreds of models on repeated data and fitted a simple formula for the **effective data** of $U$ unique tokens seen for $1+R$ epochs (one fresh pass plus $R$ repetitions):

```math
D'=U+U\thinspace R^\ast\big(1-e^{-R/R^\ast}\big),
```

with a fitted constant $R^\ast\approx15.4$.

**Where the formula comes from.** Assume that the $k$-th repetition is worth a fraction $(1-1/R^\ast)^k\approx e^{-k/R^\ast}$ of a fresh epoch: each repetition loses a constant share of the value of the previous one. The value of $R$ repetitions is then a geometric sum, which for large $R^\ast$ is close to an integral:

```math
U\sum_{k=1}^Re^{-k/R^\ast}\approx U\int_0^Re^{-x/R^\ast}dx=UR^\ast\big(1-e^{-R/R^\ast}\big).
```

Adding the first, fresh epoch $U$ gives the formula.

**Three consequences, with numbers.** The first few repetitions are nearly free: four epochs ($R=3$) are worth $1+15.4(1-e^{-3/15.4})=3.73$ fresh epochs, and the fourth epoch alone is worth $`e^{-3/15.4}=82\%`$ of a fresh one. Value saturates: forty epochs are worth 15.2, and the fortieth adds only 8%. And there is a ceiling, $U(1+R^\ast)=16.4U$, beyond which no amount of repetition helps. The constants were fitted on web text with models up to about 9 billion parameters, and they may differ by source and by scale, so $R^\ast$ is a parameter to measure per source, not a law of nature.

**The mixture as a concave allocation.** Give each source $i$ a value per effective token $q_i$, a stand-in for what proxy runs measure (the effect of a source's tokens on the target evaluations), and a supply of $U_i$ unique tokens. Divide a budget of $T$ training tokens as $T_i=p_iT$. We want to maximize the total value $`\sum_iq_iD'_i(T_i)`$ subject to $\sum_iT_i=T$. Each $`D'_i`$ grows ever more slowly, that is, it is concave, so the problem has a clean optimum.

At the optimum, moving one token from one used source to another cannot help, so the **marginal value** of a token must be equal across all sources that receive tokens. In the first epoch of source $i$ a token is worth $q_i$; in epoch $1+R$ it is worth $q_ie^{-R/R^\ast}$. Call the common marginal value $\lambda$ (it is the Lagrange multiplier of the budget constraint). Every used source then has $q_ie^{-R_i/R^\ast}=\lambda$, so $R_i=R^\ast\ln(q_i/\lambda)$ and

```math
T_i=U_i\big(1+R^\ast\ln(q_i/\lambda)\big)\quad\text{for}\ q_i>\lambda .
```

Sources whose first epoch is worth less than $\lambda$ get nothing. The procedure is **water-filling**: lower $\lambda$ until the allocated tokens add up to the budget. For example, with $R^\ast=15.4$, a source with $q=2$ when $\lambda=1$ receives $1+15.4\ln2=11.7$ epochs.

Temperature sampling ($p_i\propto U_i^{\alpha}$ with $\alpha<1$) is a heuristic that moves toward small sources without knowing their value. DoReMi (Xie et al., 2023), mixing laws (Ye et al., 2024) and RegMix (Liu et al., 2024) instead estimate the effect of the proportions from small proxy runs.

**The laboratory.** Five sources with assumed sizes and values, and a budget of 4 trillion tokens, twice the web supply. The point is the shape of the answer, not the assumed values.

| Source | Unique tokens | Assumed value $q$ |
| --- | --- | --- |
| Web | 2.0T | 1.0 |
| Code | 0.3T | 1.6 |
| Books | 0.15T | 1.5 |
| Mathematics | 0.05T | 2.0 |
| Multilingual | 0.4T | 0.8 |

The program first prints the effective-data curve (4 epochs worth 3.73, 40 worth 15.18), then compares four mixtures. Look at the value (in trillions of value-weighted effective tokens) and at the epochs of each source.

| Mixture | Value | Web | Code | Books | Math | Multilingual (epochs) |
| --- | --- | --- | --- | --- | --- | --- |
| Proportional to size | 4.296 | 1.4 | 1.4 | 1.4 | 1.4 | 1.4 |
| Temperature 0.5 | 4.642 | 0.9 | 2.3 | 3.2 | 5.6 | 2.0 |
| Optimal (water-filling) | 5.359 | 0 | 8.0 | 7.0 | 11.4 | 0 |
| Optimal, at most 4 epochs | 4.999 | 1.0 | 4.0 | 4.0 | 4.0 | 0 |

The unconstrained optimum is degenerate: it drops the web and the multilingual data entirely. The arithmetic is right; the model is wrong as a description of training, because it assumes that a source's value does not depend on what else is in the mixture. A model trained without web text loses breadth that no number of mathematics epochs restores. Production mixtures therefore impose floors and epoch caps and check the result with proxy runs: with at most four epochs per source, the optimum keeps half the budget on the web and scores 4.999. Multilingual data, valued below the web here, is dropped by both optima, which shows the other use of floors: coverage commitments (languages, domains) are constraints, not values to be traded at the margin.

```python
# Lab 90.C: repeated data. Effective tokens U + U R* (1 - exp(-R/R*)) and an epoch-aware mixture.
R90C_RSTAR = 15.4                                 # Muennighoff et al.'s fitted decay constant for repeated data

def r90c_effective(unique, tokens):
    reps = np.maximum(tokens/unique - 1, 0)      # repetitions beyond the first epoch
    first = np.minimum(tokens, unique)
    return first + unique*R90C_RSTAR*(1 - np.exp(-reps/R90C_RSTAR))

for r90c_ep in (1, 2, 4, 8, 16, 40):
    print(f"{r90c_ep:3d} epochs: effective/unique = {r90c_effective(1.0, r90c_ep):6.2f}, value of the last epoch "
          f"{np.exp(-(r90c_ep - 1)/R90C_RSTAR) if r90c_ep > 1 else 1:.3f}")

# Five sources (unique tokens, assumed value per effective token) and a budget of 4T training tokens.
r90c_src = {'web': (2.0e12, 1.0), 'code': (0.3e12, 1.6), 'books': (0.15e12, 1.5), 'math': (0.05e12, 2.0),
            'multilingual': (0.4e12, 0.8)}
r90c_U = np.array([v[0] for v in r90c_src.values()]); r90c_q = np.array([v[1] for v in r90c_src.values()])
R90C_T = 4.0e12

def r90c_value(p):
    return float(np.sum(r90c_q*r90c_effective(r90c_U, p*R90C_T)))

def r90c_waterfill(cap_epochs=None):
    # maximize sum q_i D'_i(T_i) s.t. sum T_i = T: equalize marginal values q_i * dD'/dT (concave), by bisection
    def tokens_at(lam):
        t = np.empty_like(r90c_U)
        for k, (u, q) in enumerate(zip(r90c_U, r90c_q)):
            if q < lam: t[k] = 0.0                          # marginal value of the first epoch is q
            else: t[k] = u*(1 + R90C_RSTAR*np.log(q/lam))   # q*exp(-R/R*) = lam beyond the first epoch
        if cap_epochs is not None: t = np.minimum(t, cap_epochs*r90c_U)
        return t
    lo, hi = 1e-6, r90c_q.max()
    for _ in range(200):
        mid = 0.5*(lo + hi)
        if tokens_at(mid).sum() > R90C_T: lo = mid
        else: hi = mid
    t = tokens_at(hi)
    return t/t.sum()

r90c_policies = {'proportional to size': r90c_U/r90c_U.sum(),
                 'temperature 0.5': r90c_U**0.5/np.sum(r90c_U**0.5),
                 'optimal (water-filling)': r90c_waterfill(),
                 'optimal, at most 4 epochs': r90c_waterfill(4)}
for r90c_name, r90c_p in r90c_policies.items():
    r90c_ep = r90c_p*R90C_T/r90c_U
    print(f"{r90c_name:26s} value {r90c_value(r90c_p)/1e12:5.3f}T; shares " +
          ', '.join(f"{k} {100*x:4.1f}%" for k, x in zip(r90c_src, r90c_p)) +
          "; epochs " + ', '.join(f"{e:4.1f}" for e in r90c_ep))
```

## Training configuration

### Batch size and the critical batch

**Batch size** is specified in tokens: the global batch of, say, 4–16 million tokens per optimizer step. In the running example we use 1,024 sequences of 8,192 tokens, $8{,}388{,}608$ tokens per step, so 2 trillion tokens take about 238,000 optimizer steps (250,000 with a round 8.0 million). The batch decomposes as global batch = micro-batch × sequence length × gradient-accumulation steps × data-parallel degree, which ties it to the parallel layout of the next section.

Why not simply use a huge batch and fewer steps? Because beyond some size a larger batch stops reducing the number of steps. McCandlish et al. (2018) made this precise with the **gradient noise scale**. A mini-batch gradient is an average of per-example gradients; its mean is the true gradient $G$ and its covariance is $\Sigma/B$, where $\Sigma$ is the covariance of a single example's gradient. Averaging $B$ examples reduces the noise but not the signal, and the noise matters only while it is comparable to the signal. The natural comparison is

```math
B_{\mathrm{noise}}=\frac{\mathrm{tr}(\Sigma)}{\Vert G\Vert^2},
```

the batch at which the noise variance $\mathrm{tr}(\Sigma)/B$ equals the squared signal. Their analysis predicts that the number of steps $S$ and the number of examples $E$ needed to reach a given loss trade off as $S=S_{\min}(1+B_{\mathrm{noise}}/B)$ and $E=E_{\min}(1+B/B_{\mathrm{noise}})$. Well below $B_{\mathrm{noise}}$, doubling the batch halves the steps at no extra data cost; well above it, doubling the batch doubles the data and barely saves steps. At $B=B_{\mathrm{noise}}$ both are twice their minimum, a reasonable compromise called the **critical batch size**. For example, if $B_{\mathrm{noise}}$ is 2 million tokens and we train with 8 million, we need $1.25S_{\min}$ steps but $5E_{\min}$ tokens.

Two facts shape practice. First, $\Vert G\Vert$ shrinks as the loss falls while $\Sigma$ does not, so the critical batch grows during training; runs therefore often **ramp** the batch size up. Second, the noise scale can be measured during training from the gradients the run already computes (for example by comparing gradient norms at two batch sizes), so the batch need not be guessed.

The next program measures the noise scale for a linear regression with noisy labels and then counts, for six batch sizes, the steps needed to reach a target loss (each batch size with its best learning rate from a grid). At the start, $B_{\mathrm{noise}}\approx25$; near the optimum it is about 1,000, forty times larger. The counts show the predicted shape: from batch 1 to 4 the steps fall fourfold (180 to 45) at the same number of examples; from 16 on, each fourfold increase in batch saves fewer steps and costs more examples, until at 1,024 the run uses 3,072 examples for 3 steps where 180 examples sufficed at batch 1.

```python
import numpy as np
np.seterr(all='ignore')
rng = np.random.default_rng(3)
# Linear regression with noisy labels: per-example gradients have a mean G and a covariance Sigma.
n, d = 4000, 20
X = rng.normal(size=(n, d)); w_true = rng.normal(size=d); y = X @ w_true + 2.0 * rng.normal(size=n)
def grads(w, idx):                                            # per-example gradients of 0.5 (x.w - y)^2
    return (X[idx] @ w - y[idx])[:, None] * X[idx]
w0 = np.zeros(d); g = grads(w0, np.arange(n)); G = g.mean(0)
B_noise = np.trace(np.cov(g.T)) / (G @ G)
print(f"at the start: |G|^2 = {G @ G:.1f}, tr(Sigma) = {np.trace(np.cov(g.T)):.1f}, B_noise = {B_noise:.2f}")
w_mid = w_true + 0.05 * rng.normal(size=d); gm = grads(w_mid, np.arange(n)); Gm = gm.mean(0)
print(f"near the optimum: B_noise = {np.trace(np.cov(gm.T)) / (Gm @ Gm):.0f}  (the critical batch grows as the loss falls)")
# Steps to reach a target loss for several batch sizes, each with its best learning rate from a small grid.
loss = lambda w: 0.5 * np.mean((X @ w - y) ** 2)
target = loss(w_true) * 1.10
def steps_to_target(B, lr, seed, max_steps=3000):
    r = np.random.default_rng(seed); w = np.zeros(d)
    for s in range(1, max_steps + 1):
        idx = r.integers(0, n, B); w -= lr * grads(w, idx).mean(0)
        L = loss(w)
        if L < target: return s
        if not np.isfinite(L) or L > 1e6: return max_steps      # diverged: this learning rate is too large
    return max_steps
for B in (1, 4, 16, 64, 256, 1024):
    S = min(np.median([steps_to_target(B, lr, seed) for seed in range(3)]) for lr in (0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64))
    print(f"batch {B:5d}: steps {S:6.0f}, examples {S * B:9.0f}")
```

### Learning-rate schedule

A **warmup** of a few thousand steps raises the learning rate linearly from near zero to its peak; early in training the gradients are large and Adam's moment estimates are unreliable, and starting at the full rate can diverge. After warmup, two schedules dominate. **Cosine decay** lowers the rate smoothly to a small floor,

```math
\eta(t)=\eta_{\min}+\tfrac12(\eta_{\max}-\eta_{\min})\Big(1+\cos\frac{\pi(t-t_w)}{t_{\mathrm{end}}-t_w}\Big),
```

where $t_w$ is the end of warmup. Its drawback is that the whole curve depends on the planned length $t_{\mathrm{end}}$, so extending a run means restarting the schedule. **Warmup–stable–decay** (WSD; used in MiniCPM, Hu et al., 2024) keeps the rate constant for most of training and decays it only in a short final phase, often the last 10 to 20% of steps. Because the stable-phase rate does not depend on the total length, a run can be extended from any stable-phase checkpoint, and several decay phases can branch from one stable run to produce models of different training lengths cheaply. The decay phase coincides naturally with an annealing data mixture.

With a peak of $3\times10^{-4}$, a floor of $3\times10^{-5}$, 2,000 warmup steps and 100,000 steps in total, the two schedules give the same rate during warmup; at step 50,000 cosine is at $1.69\times10^{-4}$ while WSD is still at $3\times10^{-4}$; at step 95,000, halfway through WSD's final 10%, cosine is at $3.17\times10^{-5}$ and WSD at $1.65\times10^{-4}$; both end at $3\times10^{-5}$. Peak learning rates are transferred from pilots, as described in the planning section.

### Optimizer and its memory

**AdamW** with weight decay and gradient clipping at a global norm of about 1 is the standard optimizer. It keeps two moment estimates per parameter (the running mean of gradients and of their squares), and in mixed-precision training these are stored in FP32 together with an FP32 master copy of the weights. The memory per parameter is therefore 2 bytes (BF16 weights) + 2 (BF16 gradients) + 4 (FP32 master) + 4 + 4 (two FP32 moments) = 16 bytes, so the model state of the running example is $16\times10^{11}=1.6$ terabytes before activations, which is why it must be sharded (next section and Chapter 40). **Gradient clipping** rescales the gradient if its global norm (computed across all shards, which requires a reduction) exceeds a threshold, which bounds the damage of a single bad batch.

**Muon**, an optimizer introduced by Keller Jordan in 2024, is the most discussed alternative. For each two-dimensional weight matrix it keeps a momentum matrix $M$, as SGD with momentum does, but instead of stepping along $M$ it steps along the nearest **orthogonal** matrix to it, $UV^\top$ where $M=U\Sigma V^\top$ is the singular value decomposition. All singular values of the update are then 1: the update moves the weights by the same amount in every direction that the momentum indicates, instead of mostly along the few directions with the largest singular values. Computing an SVD every step would be too slow, so Muon approximates $UV^\top$ with a few **Newton–Schulz iterations**, which use only matrix products. Normalize $X=M/\Vert M\Vert_F$ so that all singular values are at most 1, and iterate $X\leftarrow\frac32X-\frac12XX^\top X$. Each step maps a singular value $\sigma$ to $\frac32\sigma-\frac12\sigma^3$, which has fixed point 1 and pushes every $\sigma$ in $(0,\sqrt3)$ toward it. Small singular values grow slowly under this cubic map, so the reference implementation uses a quintic polynomial with tuned coefficients and five iterations, which brings all singular values into roughly $[0.7,1.2]$, close enough to 1 for an optimizer step. Moonshot's study (Liu et al., 2025) reported that, with added weight decay and per-matrix scaling of the update, Muon was about twice as computationally efficient as AdamW in their compute-optimal scaling experiments, and trained a 16-billion-parameter mixture-of-experts model with it; this is the authors' result, and independent confirmation at the largest scales is still limited. Embeddings, normalization gains and the output layer are usually still trained with AdamW.

### Precision

BF16 matrix multiplications with FP32 master weights, optimizer states and reductions are standard. BF16 has the same exponent range as FP32 (8 bits of exponent) and only 7 bits of mantissa, so it rarely overflows but rounds coarsely; that is acceptable for activations and products and unacceptable for accumulating many small weight updates, which is why the master weights stay in FP32. **FP8** matrix multiplications with per-tensor or block scaling, on hardware that supports them, raise throughput substantially and require careful scaling management and monitoring (Chapter 40). The E4M3 format has a largest finite value of 448 and only 3 mantissa bits, so a tensor must be multiplied by a scale before conversion: with per-tensor scaling, the scale is $448/\mathrm{amax}$, where amax is the largest absolute value (often taken from recent steps). A tensor whose largest entry is 2.845 gets the scale 157.5, so a small entry 0.01 becomes 1.58 before rounding, comfortably inside the representable range. A single outlier makes amax large and pushes all other values toward the bottom of the range, which is why block-wise scaling (one scale per small tile) is used for activations with outliers. DeepSeek-V3 (2024) reported training a large mixture-of-experts model with FP8 mixed precision of this fine-grained kind.

### Stability

Large runs experience loss spikes and divergences. Architectural choices reduce them: pre-normalization with RMSNorm, QK-normalization (normalizing queries and keys before their dot product, so attention logits cannot grow without bound), careful initialization, and removing biases. Two further tricks act on logits. The **z-loss** (used in PaLM) adds $10^{-4}(\log Z)^2$ to the loss, where $Z=\sum_j e^{z_j}$ is the softmax normalizer of the output logits $z$; it keeps $\log Z$ near zero, which keeps the logits from drifting to large magnitudes that BF16 represents poorly. For logits $(12,3,-1)$, $\log Z=12.000$ and the added loss is 0.0144. **Logit soft-capping** replaces a logit $x$ by $c\tanh(x/c)$: values much smaller than $c$ pass almost unchanged and large ones saturate at $c$; with $c=30$, the logits 5, 30 and 100 become 4.95, 22.85 and 29.92.

The training system monitors, every step, the loss, the gradient norm (global and per layer), the update-to-weight ratio, activation and attention-logit statistics, and the fraction of non-finite values. A spike is handled by automatic or human intervention: skip the offending batches, rewind to a checkpoint before the spike, lower the learning rate temporarily, or tighten clipping. Per-batch **data tracing**, recording which documents were in each batch, makes it possible to inspect the data responsible for a spike.

The next program prints the two schedules at selected steps, runs the cubic and quintic Newton–Schulz iterations on an ill-conditioned matrix, and computes the z-loss, soft-capping and FP8 scaling examples above.

```python
import numpy as np
rng = np.random.default_rng(4)
# 1. Learning-rate schedules: cosine versus warmup-stable-decay (WSD), 100,000 steps, peak 3e-4.
peak, total, warm = 3e-4, 100_000, 2_000
def cosine(t, lo=3e-5):
    return peak * t / warm if t < warm else lo + 0.5 * (peak - lo) * (1 + np.cos(np.pi * (t - warm) / (total - warm)))
def wsd(t, decay=0.1, lo=3e-5):
    start = int(total * (1 - decay))
    if t < warm: return peak * t / warm
    return peak if t < start else peak + (lo - peak) * (t - start) / (total - start)
for t in (1_000, 50_000, 90_000, 95_000, 100_000):
    print(f"step {t:6d}: cosine {cosine(t):.2e}, WSD {wsd(t):.2e}")
# 2. Muon's orthogonalisation: Newton-Schulz drives every singular value of the normalised update towards 1.
M = rng.normal(size=(64, 32)) @ np.diag(np.logspace(0, -2, 32))      # an ill-conditioned momentum matrix
X = M / np.linalg.norm(M)                                             # Frobenius normalisation: all singular values <= 1
for k in range(1, 13):
    X = 1.5 * X - 0.5 * X @ X.T @ X                                    # cubic Newton-Schulz step
    if k in (1, 6, 12): s = np.linalg.svd(X, compute_uv=False); print(f"cubic, {k:2d} steps: singular values in [{s.min():.3f}, {s.max():.3f}]")
a, b, c = 3.4445, -4.7750, 2.0315                                     # the quintic used in Muon's reference implementation
X = M / np.linalg.norm(M)
for k in range(5):
    A = X @ X.T; X = a * X + (b * A + c * A @ A) @ X
s = np.linalg.svd(X, compute_uv=False); print(f"quintic, 5 steps: singular values in [{s.min():.3f}, {s.max():.3f}]")
# 3. Stability tricks: z-loss and logit soft-capping.
logits = np.array([12.0, 3.0, -1.0]); logZ = np.log(np.exp(logits).sum())
print(f"log Z = {logZ:.3f}; z-loss with coefficient 1e-4: {1e-4 * logZ ** 2:.4f}")
cap = lambda x, c=30.0: c * np.tanh(x / c)
print("soft-capped logits (c = 30):", np.round(cap(np.array([5.0, 30.0, 100.0])), 2))
# 4. FP8 (E4M3, largest finite value 448) with per-tensor scaling.
t = rng.normal(scale=0.8, size=1000); amax = np.abs(t).max(); scale = 448 / amax
print(f"amax {amax:.2f} -> scale {scale:.1f}; a value of 0.01 is stored as {0.01 * scale:.2f} before rounding to FP8")
```

**Practice.** (a) The noise scale is 4 million tokens and the batch 1 million. By how much would doubling the batch reduce the number of steps, and at what cost in tokens? (b) A WSD run planned for 100,000 steps is to be extended to 150,000. What do you do, and why is it harder with cosine? (c) Apply one cubic Newton–Schulz step to a matrix whose singular values are 0.2 and 1.

**Solutions.** (a) Steps go from $S_{\min}(1+4)=5S_{\min}$ to $S_{\min}(1+2)=3S_{\min}$, 40% fewer, while tokens go from $E_{\min}(1+0.25)$ to $E_{\min}(1+0.5)$, 20% more: well below the noise scale, a larger batch is a good deal. (b) Resume from a checkpoint taken before the decay phase began (still at the stable rate), continue at the stable rate to step 135,000, and decay over the last 15,000 steps. With cosine, the rate at step 90,000 already depends on the old end point and is low; extending requires re-warming the rate, which costs steps and can cause a loss bump. (c) $\sigma\mapsto1.5\sigma-0.5\sigma^3$: 0.2 becomes 0.296 and 1 stays 1. Small singular values grow by about a factor 1.5 per step, which is why the cubic needs many steps and a tuned quintic is used.

## The parallel layout

For a dense 100-billion-parameter model on 4,096 accelerators in servers of 8 with NVLink, a typical layout is tensor parallelism of 8 within each server, pipeline parallelism of 4 to 8 across servers, and data parallelism of 64 to 128 across pipeline replicas, with the optimizer state sharded over the data-parallel group (ZeRO stage 1) or a hybrid sharding scheme (Chapter 75). Recall the three kinds of parallelism. **Tensor parallelism** (TP) splits each weight matrix across devices, so every layer's matrix multiplication is computed jointly and the partial results are combined by collective communication inside every layer. **Pipeline parallelism** (PP) assigns consecutive groups of layers to different devices and passes activations from stage to stage. **Data parallelism** (DP) gives each replica of the model a different part of the batch and averages the gradients once per step.

The reasoning behind the layout: tensor parallelism communicates inside every layer, so fast intra-node links are preferred when the model and topology permit; cross-node TP requires measuring its extra communication and local-kernel trade-offs; pipeline parallelism needs only point-to-point activation transfers and tolerates the slower network, but its bubble requires many micro-batches per step; data parallelism communicates gradients once per step and overlaps them with the backward pass. Full parameter sharding (ZeRO-3) across all 4,096 accelerators would put per-layer all-gathers on the inter-server network for every micro-batch. **Context parallelism** is added for long-context training phases (for example, extending from 8,000 to 128,000 tokens), where activations of one sequence exceed a device's memory; at 8,000 tokens it is usually unnecessary.

### The layout in numbers

Take TP 8 × PP 8 × DP 64. The 64-way model split (TP times PP) leaves each device with $10^{11}/64=1.5625$ billion parameters: 3.1 GB of BF16 weights and 3.1 GB of BF16 gradients. The 12 bytes per parameter of FP32 master weights and moments would be 18.75 GB per device; sharded over the 64 data-parallel replicas with ZeRO-1, they become 0.29 GB. Model state is therefore about 6.5 GB per device, well inside an 80-GB accelerator, and the rest of the memory goes to activations, whose size depends on the micro-batch, the sequence length and how much is recomputed.

The **pipeline bubble** is the time at the start and end of each step when some stages have no micro-batch to work on. With $p$ stages and $m$ micro-batches per step under the standard one-forward-one-backward schedule, the idle time relative to the ideal compute time is $(p-1)/m$; an interleaved schedule that gives each device $v$ non-adjacent chunks of layers divides it by $v$. In the running example, 1,024 sequences per step over 64 replicas leave 16 sequences per pipeline replica; with a micro-batch of one sequence, $m=16$ and the overhead is $`7/16=44\%`$, far too much. Interleaving with $v=4$ brings it to 11%, and ramping the batch to 16 million tokens ($m=32$) halves it again. This calculation is why the worked design uses an interleaved schedule.

**Gradient traffic.** Each device holds 3.1 GB of BF16 gradients, and a ring all-reduce sends about twice the buffer, 6.25 GB. At 50 GB/s of network bandwidth per device that takes 0.125 s, against a step time of $6\times10^{11}\times8.39\times10^6/(4096\times3.96\times10^{14})=3.1$ s, so about 4% if it were not overlapped with the backward pass and nearly free if it is.

Before the run, the layout is **validated** in four ways. Per-device memory is measured at the chosen micro-batch and recomputation settings, with headroom left. The step time is decomposed at increasing scales, both in a **strong-scaling test** (fixed global batch, more devices: the step time should fall in proportion) and in a **weak-scaling test** (fixed per-device batch, more devices: the step time should stay constant). The parallel implementation is checked for numerical equivalence with a single-device reference on a small model. And MFU is measured at full scale. Placement is topology-aware: each pipeline stage's data-parallel group should sit under as few network switches as possible, so that its gradient all-reduce stays on fast links.

The next program reproduces the memory, bubble and traffic numbers of this section.

```python
# Memory, pipeline bubble and gradient traffic for the running example's layout: TP 8 x PP 8 x DP 64 = 4,096 GPUs.
P, tp, pp, dp = 1e11, 8, 8, 64
shard = P / (tp * pp)                                          # parameters held by one GPU
weights, grads, opt = 2 * shard, 2 * shard, 12 * shard / dp    # BF16 weights and gradients; FP32 master + 2 moments, ZeRO-1
print(f"params per GPU {shard / 1e9:.4f}B: weights {weights / 1e9:.3f} GB, grads {grads / 1e9:.3f} GB, "
      f"optimizer {opt / 1e9:.3f} GB (sharded over DP); unsharded Adam state would be {12 * shard / 1e9:.2f} GB")
print(f"whole model state at 16 bytes/parameter: {16 * P / 1e12:.1f} TB")
seq, batch_tokens = 8192, 1024 * 8192                          # 1,024 sequences of 8,192 tokens
seqs = batch_tokens / seq; per_replica = seqs / dp
for m, v in ((per_replica, 1), (per_replica, 4), (2 * per_replica, 1)):
    print(f"micro-batches m = {m:.0f}, interleave v = {v}: bubble overhead (p - 1)/(v m) = {(pp - 1) / (v * m):.1%}")
step_flops = 6 * P * batch_tokens; step_s = step_flops / (4096 * 989e12 * 0.40)
traffic = 2 * grads                                            # a ring all-reduce sends about twice the buffer
print(f"{seqs:.0f} sequences per step, {per_replica:.1f} per pipeline replica; step time {step_s:.2f} s; "
      f"gradient all-reduce {traffic / 1e9:.2f} GB at 50 GB/s = {traffic / 50e9:.3f} s ({traffic / 50e9 / step_s:.1%} of a step if not overlapped)")
print(f"global batch {batch_tokens:,} tokens; optimizer steps for 2T tokens: {2e12 / batch_tokens:,.0f}")
```

## Input pipeline and deterministic resumption

At a scale of trillions of tokens, the idea of an epoch over the whole corpus loses its meaning: some sources are seen less than once, others several times. The data stream is better thought of as one long, deterministic sequence of samples drawn from the mixture by a seeded procedure. Sample number 0, 1, 2, and so on is fixed in advance by the seed, whatever happens to the cluster.

Determinism matters for **resumption**. After a failure, the run must continue from exactly the next sample, without repeating or skipping data. Repeating data silently changes the mixture (some documents get an extra epoch); skipping data loses it. So the data loader's state, the position in each source and the random state of the mixture sampler, must be saved in every checkpoint, together with the model.

A practical design has three parts. It defines a **global sample index**. It maps each index deterministically to (source, shard, offset) through seeded permutations, so that within a source no document repeats before its permutation is exhausted. And it assigns sample indices to data-parallel ranks by a fixed rule, for example rank $r$ of $R$ takes the indices congruent to $r$ modulo $R$ within each step. For a constant global batch, resuming after completed step $s$ then starts at sample index $s\times\text{batch}$: in the running example, after step 1,000 with 1,024 sequences per step, at sample 1,024,000. The implementation laboratory checks this fixed-batch case. When the batch changes during training, multiplying the step by the current batch is wrong, and the run must persist the cumulative sample cursor instead; the section "Worked recovery" shows an example.

Changing the number of data-parallel ranks after a restart, say from 64 to 48, must not change the global order: only the assignment of the next indices to ranks changes. Preprocessing and tokenization happen offline, so that the online loader only reads pre-tokenized shards, which keeps its CPU needs modest. Data is staged from object storage to fast local or distributed file systems ahead of use, with checksums verified on read. The required bandwidth is small by modern standards: 2.7 million tokens per second at 4 bytes per token (a 32-bit token identifier) is about 11 MB/s for the whole cluster, but a stall of a few seconds on one rank stops all 4,096 devices, because the job is synchronous.

## Checkpointing and failures

A **checkpoint** is everything needed to continue the run as if nothing had happened: the model weights, the optimizer states, the position in the learning-rate schedule, the data-loader state and the random states. Leaving out any of them changes the training algorithm. Restoring the weights but not Adam's moments, for example, resets the effective step sizes and can cause a loss jump.

**Size.** For the running example, the BF16 weights take $2\times10^{11}=200$ GB, and the FP32 master weights and two Adam moments $12\times10^{11}=1.2$ TB, so a full checkpoint is about 1.4 TB (gradients are not saved, since they are recomputed). All ranks write their shards in parallel to a distributed file system or object storage. At an aggregate write speed of 200 GB/s, a synchronous checkpoint stops training for $1.4\text{ TB}/200\text{ GB/s}=7$ s; at a more modest 10 GB/s, for 140 s.

**Asynchronous checkpointing** copies the state to host memory (fast, over each device's own link) and writes it to storage in the background while training continues, so the training-visible cost is seconds rather than minutes. The interval between checkpoints follows from the failure rate, as derived in the next section. Checkpoints are **published atomically**: all shards are written to a temporary location, verified by checksum, and only then is a small manifest written that names them, so a crash during writing never leaves a corrupt "latest" checkpoint. Each new checkpoint is validated by loading it and computing the loss on a fixed batch. Retention keeps recent checkpoints for rewinding after a loss spike, and a sparse set of older ones for evaluation and analysis.

**Failures** at the scale of thousands of accelerators are routine, not exceptional. The Llama 3 report gives 419 unexpected interruptions in 54 days on 16,384 GPUs, one every 3.1 hours. The platform therefore detects failures quickly (collective-communication timeouts, health checks, per-rank heartbeats), identifies and excludes the faulty node, restarts from the latest checkpoint with **hot spares** replacing failed nodes, and resumes within minutes. Three subtler failure modes need their own detection. **Stragglers**, slow devices caused by degraded links or thermal throttling, slow every step of a synchronous job without stopping it; per-rank step-time telemetry finds and replaces them. **Silent data corruption**, devices that compute wrong results without failing, is found by watching for anomalous per-rank gradient statistics and by occasional redundant computation. And **storage or data-loader faults** stop the job as surely as a dead accelerator. **Goodput**, the fraction of wall-clock time spent on training steps whose results survive, is the summary metric of all of this.

## Goodput as the cluster grows

For a pretraining system the central reliability question is how the failure rate and the restart time scale with the number of accelerators, because they decide whether a design that works on 1,000 GPUs still works on 30,000. We derive the checkpoint interval and the goodput directly.

**The failure rate grows linearly with the cluster.** A synchronous job stops when any of its components fails. If each GPU is interrupted independently at a rate $r$ per GPU-hour, a job on $N$ GPUs is interrupted at rate

```math
\Lambda=Nr .
```

The Llama 3 numbers give $r=419/(54\times24\times16{,}384)=1.97\times10^{-5}$ per GPU-hour. At 16,384 GPUs, $\Lambda=0.32$ per hour, a mean time between interruptions of 3.1 hours; at 100,000 GPUs, about 30 minutes. Per-GPU rates differ between fleets and fall as faulty parts are weeded out, but the linear scaling holds for any fleet. The same fact in probability form: if one GPU fails with a tiny probability $p$ during some interval, the probability that at least one of $N$ fails is $1-(1-p)^N\approx Np$.

**Deriving goodput and the best checkpoint interval.** Let a checkpoint stop training for $\delta$ seconds and be taken after every $\tau$ seconds of work. Each failure costs a restart time $R$ (detecting the failure, rescheduling onto healthy nodes, re-establishing communication, loading the state) plus the work done since the last checkpoint, which is lost. Failures strike at random times, so the lost work is on average half an interval, $\tau/2$. Per unit of wall-clock time, three things happen: a fraction $\delta/\tau$ goes to checkpoints; failures occur at rate $\Lambda$, each costing $R+\tau/2$; and the rest is useful. To first order (when these losses are small),

```math
G(\tau)\approx1-\frac{\delta}{\tau}-\Lambda\Big(R+\frac{\tau}{2}\Big).
```

Frequent checkpoints waste time writing; rare checkpoints waste time redoing work. To find the balance, differentiate with respect to $\tau$ and set the result to zero: $\delta/\tau^2-\Lambda/2=0$, so

```math
\tau^\ast=\sqrt{2\delta/\Lambda}.
```

This is **Young's rule** (refined by Daly). At $\tau^\ast$ the two $\tau$-dependent losses are equal, $\delta/\tau^\ast=\Lambda\tau^\ast/2=\sqrt{\delta\Lambda/2}$, and their sum is $\sqrt{2\delta\Lambda}$, so

```math
G(\tau^\ast)\approx1-\sqrt{2\delta\Lambda}-\Lambda R .
```

**A worked example.** Take 16,384 GPUs with asynchronous checkpoints ($\delta=10$ s) and a 15-minute restart ($R=900$ s). In seconds, $\Lambda=0.32/3600=8.96\times10^{-5}$ per second. Then $\tau^\ast=\sqrt{20/8.96\times10^{-5}}=472$ s, about 8 minutes; the checkpoint loss is $`\sqrt{2\times10\times8.96\times10^{-5}}=4.2\%`$; the restart loss is $`8.96\times10^{-5}\times900=8.1\%`$; and the goodput is $`1-0.042-0.081=87.7\%`$.

**Restart time becomes the binding parameter.** The two losses scale differently with the cluster: the checkpoint term $\sqrt{2\delta\Lambda}$ grows like $\sqrt N$, the restart term $\Lambda R$ grows like $N$. Doubling the cluster raises the first by 41% and doubles the second. As clusters grow, restart time therefore dominates, which is why large-run infrastructure invests in hot spare nodes, fast failure detection, pre-flight health checks that lower $r$, and checkpoints held in host memory and replicated to peers (as in Gemini, SOSP 2023), so that recovery reads the state from a neighbour's memory rather than from remote storage. Asynchronous checkpointing lowers $\delta$ to the seconds needed to copy device memory to host memory; it does not lower $R$.

**The laboratory.** It compares three designs with assumed costs at the Llama 3 failure rate. Look at how the gap between them widens with the cluster.

| Design | Blocked per checkpoint $\delta$ | Restart $R$ | 1,024 GPUs | 16,384 GPUs | 100,000 GPUs |
| --- | --- | --- | --- | --- | --- |
| Synchronous, remote storage | 180 s | 15 min | 95.0% | 73.9% | 6.2% |
| Asynchronous, remote storage | 10 s | 15 min | 98.4% | 87.7% | 40.2% |
| In-memory peer copies, hot spares | 2 s | 3 min | 99.4% | 96.5% | 85.5% |

At 1,024 GPUs the designs differ by a few points; at 100,000 GPUs the synchronous design does almost nothing useful, and only fast restarts keep the run productive. The optimal interval shrinks with the cluster (for the asynchronous design, from 31 minutes at 1,024 GPUs to 3 minutes at 100,000). A renewal simulation of the asynchronous design at 16,384 GPUs gives 88.4% against the first-order 87.7%; the first-order formula double-counts slightly when failures are frequent. The Llama 3 report states an effective training time above 90% on 16,384 GPUs, consistent with a restart time well below the 15 minutes assumed here. The model ignores correlated failures (a switch or a power domain taking out many nodes at once), silent data corruption, which costs more than a crash because it is found late (ML Chapter 43), and stragglers, which lower throughput without interrupting it.

```python
# Lab 90.D: goodput of a synchronous run as the cluster grows, for three checkpoint designs.
R90D_RATE = 419/(54*24*16384)        # unexpected interruptions per GPU-hour (Llama 3: 419 in 54 days on 16,384 GPUs)
r90d_designs = {                     # (blocking seconds per checkpoint, restart seconds after a failure)
    'sync to remote storage': (180.0, 900.0),
    'async to remote storage': (10.0, 900.0),
    'in-memory peer copies + hot spares': (2.0, 180.0),
}

def r90d_goodput(n_gpus, delta, restart, tau=None):
    lam = n_gpus*R90D_RATE/3600.0                     # interruptions per second for the job
    if tau is None: tau = np.sqrt(2*delta/lam)        # Young's interval
    return 1 - delta/tau - lam*(restart + tau/2), tau

print(f"per-GPU rate {R90D_RATE:.3g}/h; job MTBF at 16,384 GPUs {1/(16384*R90D_RATE):.2f} h")
for r90d_name, (r90d_delta, r90d_r) in r90d_designs.items():
    r90d_row = []
    for r90d_n in (1024, 4096, 16384, 32768, 100_000):
        r90d_g, r90d_tau = r90d_goodput(r90d_n, r90d_delta, r90d_r)
        r90d_row.append(f"{r90d_n:6d}: {100*r90d_g:5.1f}% (every {r90d_tau/60:4.0f} min)")
    print(f"{r90d_name:35s} " + '; '.join(r90d_row))

# Check the first-order formula with a renewal simulation at 16,384 GPUs (async remote design).
r90d_rng = np.random.default_rng(9041)
r90d_delta, r90d_r = r90d_designs['async to remote storage']
r90d_g, r90d_tau = r90d_goodput(16384, r90d_delta, r90d_r)
r90d_lam = 16384*R90D_RATE/3600
r90d_useful, r90d_wall = 0.0, 0.0
while r90d_wall < 3.0e7:
    r90d_fail = r90d_rng.exponential(1/r90d_lam)       # time to next failure while running
    r90d_seg = 0.0
    while True:
        if r90d_seg + r90d_tau + r90d_delta > r90d_fail:     # failure before this interval is saved
            r90d_wall += r90d_fail + r90d_r
            break
        r90d_seg += r90d_tau + r90d_delta; r90d_useful += r90d_tau
print(f"simulated goodput {100*r90d_useful/r90d_wall:.1f}% vs first-order {100*r90d_g:.1f}%")
```

### Practice stating which clock measures checkpoint spacing

**Situation.** A blocking checkpoint stops training for five minutes. **Question.** What fraction of a day goes to checkpoints if they are taken "every 30 minutes"?

**Reasoning.** The answer depends on which clock measures the 30 minutes. If a checkpoint starts every 30 minutes of **wall time**, each cycle contains 5 minutes of checkpoint and 25 minutes of training, so the checkpoint fraction is $`5/30=16.7\%`$, four hours in 24. If instead the scheduler waits for 30 minutes of **productive training** between checkpoints, a cycle lasts $30+5=35$ minutes, and the fraction is $`5/35=14.3\%`$, about 3.43 hours in a 24-hour day. Both calculations assume blocking writes and a regular schedule and ignore partial cycles at the day's boundaries.

**Answer.** State the clock. Then size the trade-off with the failure rate and the work lost per restore, as in the derivation above: with $\delta=300$ s and one failure every 3 hours, Young's interval is $\sqrt{2\times300\times10{,}800}=2{,}546$ s, about 42 minutes, longer than 30. Finally, test the restore path itself: interrupt an upload and verify that the loader replays the expected next example identifiers, because a fast restart with a stale input cursor can quietly change which examples the model sees.

### Estimate finish time from committed progress

**Situation.** Two training layouts have the same model and token target. A 24-hour trial gives the measurements below. The rate is measured only while training is active; the last column counts tokens processed after the last recoverable checkpoint, which had to be replayed after failures.

| Layout | Tokens per active second | Active training time | Tokens replayed |
| --- | ---: | ---: | ---: |
| A | 100,000 | 20 hours | 360 million |
| B | 115,000 | 18 hours | 900 million |

**Question.** Which layout finishes first?

**Reasoning.** Count committed progress, not raw speed. Layout A processes $100{,}000\times20\times3{,}600=7.20$ billion tokens during the trial; subtracting the 0.36 billion replayed tokens leaves 6.84 billion tokens of progress. Layout B processes $115{,}000\times18\times3{,}600=7.452$ billion; subtracting 0.90 billion leaves 6.552 billion. A is 13% slower while training, but it trains two more hours and replays less, so it advances the run further in a day. At these rates, a remaining 68.4 billion tokens takes $68.4/6.84=10$ days on A and $68.4/6.552=10.44$ days on B.

**Answer.** Layout A. In practice, use committed progress from the job ledger when available, rather than estimating replay by summing restart durations. Count active seconds, downtime and replay with consistent boundaries: if the token counter already advances only after a committed update, subtracting replay a second time understates progress. And compare trials over several failure cycles with fixed validation schedules, because one day is too short to establish long-run failure and repair rates. The next program repeats the arithmetic.

```python
trial_a = 100_000 * 20 * 3600 - 360_000_000
trial_b = 115_000 * 18 * 3600 - 900_000_000
assert (trial_a, trial_b) == (6_840_000_000, 6_552_000_000)
assert 68_400_000_000 / trial_a == 10
```

## Monitoring and evaluation during training

Beyond the loss and the stability statistics of the training-configuration section, the run is evaluated continuously, because a 10-day run that goes wrong on day 2 should not be discovered on day 10.

**Validation loss per domain.** Validation loss is computed separately for each domain (web, code, mathematics, each language) on held-out data. The aggregate loss hides regressions in a domain whose mixture weight is small: if mathematics is 3% of the mixture, its loss could double while the aggregate moves by a few hundredths.

**Benchmark evaluations.** Checkpoints are evaluated at regular intervals through the evaluation platform (Chapter 95), with few-shot prompts suited to base models (a base model has not learned to follow instructions, so it is shown a few solved examples first). Capabilities emerge at different points in training, and tracking them shows whether the mixture is working.

**Scaling-curve tracking.** The loss trajectory is compared with the prediction from the pilots. Falling above the curve signals a problem with the data, the hyperparameters or the code. Falling well below it is also suspicious: it may signal contamination of the validation data or a change in how the loss is measured.

**Signatures that help diagnosis.** A loss that drops suddenly may indicate a data-ordering effect or a duplicated shard, the model having seen the same text before. A loss that rises while gradient norms stay normal may indicate a shift in data quality or difficulty in the current part of the stream, for example a batch heavy in code, which has a different typical loss. A slow upward drift of one domain's validation loss, while the aggregate falls, may indicate that the source is exhausted and being repeated more than intended.

## Long context and multimodal pretraining

**Long context.** Long-context capability is usually added in a late phase. Most training runs at a moderate context of 4,000 to 8,000 tokens, where attention adds little ($s/12d=0.067$ at 8,192 tokens for the running example). Then training continues on long documents at 32,000 to 128,000 tokens or more. Three things change in this phase. The positional encoding is adjusted, for example by raising the base frequency of RoPE so that positions far apart remain distinguishable (Chapter 17). Context parallelism splits each long sequence across devices, because the activations of one sequence no longer fit on one device. And the data mixture must contain genuinely long documents, such as books, code repositories and long reports, because padding short documents together does not teach long-range dependence. The attention term derived earlier makes this phase expensive: at 131,072 tokens each token costs about twice what $6P$ predicts.

**Multimodal pretraining** adds images, audio and video. An image is encoded by a vision encoder into a sequence of tokens (or its patches are fed directly), and these are interleaved with text in documents or paired with captions. Video adds a time dimension and enormous token counts: at 256 tokens per frame and one frame per second, a ten-minute video is $600\times256=153{,}600$ tokens, which is controlled by sampling frames sparsely and compressing visual tokens. The data pipeline must handle image–text pairs (filtered for how well the caption matches the image, with models such as CLIP), interleaved web documents, and video with transcripts, all with deduplication (perceptual hashing for images, Chapter 85), safety filtering and licensing records. The systems difficulty is heterogeneity: an image may be hundreds of tokens and a video thousands, so the compute per sample varies widely, which complicates batching and the balance of pipeline stages; visual data also needs far more storage and input bandwidth than text. Mixtures across modalities are tuned like text mixtures.

## Governance of the run

A large run is an organizational process as much as a technical one, because it costs millions of dollars and its decisions must be traceable.

**Before launch**, a review checks and records the data (provenance, filters, decontamination, mixture), the configuration (validated by pilots and scaling tests), the parallel layout, the checkpointing and recovery plan, and the evaluation plan.

**During the run**, an on-call rotation watches dashboards and alerts. Defined procedures govern interventions, such as skipping data, rewinding to a checkpoint or changing the learning rate, and each intervention is recorded in a run log with its reason, so that later analysis can tell which change caused which effect. **Go/no-go** decisions at milestones (for example after each 10% of the tokens) compare progress with the scaling prediction and the evaluation targets. Mid-run changes, such as a mixture adjustment, are tested on short branches from a checkpoint where possible, before being applied to the main run.

**At the end**, the final checkpoints are evaluated and documented (data, compute, evaluations, known limitations) and handed to post-training.

## Research state, 2023–2026

The engineering of large pretraining runs is documented mainly in technical reports, which we read at the level of their abstracts and summary sections. Four kinds of result matter for a planner.

**Infrastructure at scale.** The Llama 3 report (Grattafiori et al., 2024) describes training on 16,384 GPUs with four-dimensional parallelism (tensor, pipeline, context and data) and gives the interruption statistics used in the goodput section. MegaScale (Jiang et al., 2024) reports 55.2% MFU training a 175-billion-parameter model on 12,288 GPUs, together with tools for diagnosing stragglers and failures. DeepSeek-V3 (2024) reports FP8 mixed-precision training and a pipeline schedule (DualPipe) that overlaps the all-to-all communication of expert parallelism with computation, for a total of 2.788 million H800 GPU-hours. ByteCheckpoint and Universal Checkpointing (2024) address saving and reloading state when the parallel layout changes between save and load, the problem of the "resume with a different GPU count" case below.

**Open data pipelines.** FineWeb (Penedo et al., 2024) and DataComp-LM (Li et al., 2024) made web-filtering pipelines and their ablations public, so that the effect of each filter can be checked; OLMo 2 (2024) released a fully open recipe including mid-training annealing; and mixing laws, RegMix and DoReMi turned the choice of mixture into a prediction problem from small proxy runs.

**Scaling.** Three results should be known: the replication of Chinchilla (Besiroglu et al., 2024), which questions the parametric fit; inference-aware allocation (Sardana et al., 2023), which justifies training small models far past 20 tokens per parameter; and data-constrained scaling (Muennighoff et al., 2023), which gives the effective-data formula for repetition.

**Open questions.** How far mixture conclusions from small proxies transfer to full scale; how much synthetic data can substitute for unique human text; and how reliability engineering keeps goodput high as runs move past 100,000 accelerators spread over several data centres, where the restart term $\Lambda R$ derived above grows with every added device.

Several training-recipe results of 2024 and 2025 are now standard interview material, and we report them from the authors' abstracts and summaries. The warmup–stable–decay schedule (MiniCPM, Hu et al., 2024) decouples the learning rate from the planned length, so runs can be extended or branched into several decay phases. Muon (introduced by Keller Jordan in 2024) orthogonalizes the momentum of each weight matrix with Newton–Schulz iterations; Liu et al. (2025) reported about twice the compute efficiency of AdamW in their scaling experiments after adding weight decay and per-matrix scaling. DeepSeek-V3 (2024) reported FP8 mixed-precision training with fine-grained scaling at large scale, no irrecoverable loss spikes or rollbacks during its 14.8-trillion-token pretraining, and a multi-token-prediction objective, in which extra heads predict tokens further ahead, that the authors say improves benchmark results and can be reused for speculative decoding at inference. Each of these should be adopted only after it holds up on the organization's own pilot ladder.

## Worked design: pretraining a 100-billion-parameter model from raw web data

This section assembles the running example into one answer, the way it would be given in an interview, with each number traced to the section that derived it.

**Objective and budget.** A 100-billion-parameter dense base model with strong English, code, mathematics and multilingual capability, trained on 2 trillion tokens (20 per parameter, the compute-optimal ratio for $1.2\times10^{24}$ operations), on 4,096 accelerators of the H100 class, in about two weeks of wall-clock time.

**Data.** The target mixture is filtered web crawl (about 60% of tokens), code (15%), books and long-form text (8%), scientific and mathematical text (7%), multilingual web (8%), and curated reference and question-answering data (2%). The pipeline extracts text, identifies languages, applies heuristic and model-based quality filters with thresholds chosen by small-model ablations, removes personal data and unsafe content, deduplicates exactly and with MinHash LSH across the full corpus, removes documents that share 13-grams with evaluation sets, and tokenizes with a 128,000-token byte-level BPE trained on the mixture. Suppose about 2.5 trillion unique tokens survive. The mixture then samples the web about once and repeats code and mathematics up to twice; by the effective-data model, a second epoch is still worth about 94% of a fresh one. A final annealing phase over the last 5% of tokens (100 billion) upweights the highest-quality sources. Shards with checksums and an index are staged to the cluster's file system.

**Configuration.** 80 layers of width 10,240 ($12\times80\times10{,}240^2=1.007\times10^{11}$ parameters), grouped-query attention with 8 key–value heads, RMSNorm with pre-normalization and QK-normalization, and RoPE. Context 8,192 for most of training (attention adds 6.7%), with a long-context phase at 64,000 tokens at the end (attention adds about 52% per token there, so the phase is kept short). Global batch ramping from 4 to 16 million tokens, since the critical batch grows as the loss falls. AdamW with a warmup–stable–decay schedule and a peak learning rate transferred from pilots; BF16 with FP8 matrix multiplications once validated in pilots; gradient clipping at 1.0.

**Layout and throughput.** Tensor parallelism 8 within each server, pipeline parallelism 8 with an interleaved schedule (the bubble falls from 44% to 11% at 16 micro-batches, and halves again when the batch reaches 16 million tokens), data parallelism 64 with ZeRO-1 (model state about 6.5 GB per device), and selective activation recomputation. Target MFU 40%, measured in scale-up tests before launch. Compute $1.2\times10^{24}$ operations: 8.6 days at full availability, budgeted at 10 to 11 days.

**Reliability.** Asynchronous sharded checkpoints of 1.4 TB. At this cluster size the Llama 3 failure rate gives one interruption every $1/(4096\times1.97\times10^{-5})=12.4$ hours, and Young's rule with $\delta=10$ s gives an interval of $\sqrt{2\times10\times44{,}600}\approx940$ s, about 16 minutes; a policy of every 20–30 minutes costs little extra. Atomic manifests, hot spares, automated failure detection, restart within ten minutes, straggler detection, and deterministic data resumption complete the plan.

**Monitoring and evaluation.** Per-step loss, gradient norms, update ratios and activation statistics with spike alerts; per-domain validation loss; benchmark evaluations every few thousand steps on held-out, decontaminated sets; comparison with the scaling prediction; and a run log of every intervention.

## Implementation laboratory

The laboratory implements four pieces of the plan in a few dozen lines each. Look at four things in its output: the days for three model plans, the shares and epochs of each source under temperature sampling, whether the resumed data stream equals the uninterrupted one, and whether the spike detector finds both injected spikes.

The **planning block** computes $6PT$, accelerator-days at 40% MFU, and the compute-optimal split for $10^{24}$ operations.

| Plan | Tokens per parameter | Compute | Days, ideal | Days at 85% goodput |
| --- | --- | --- | --- | --- |
| 7B on 15T tokens | 2,143 | $6.3\times10^{23}$ | 4.5 | 5.3 |
| 100B on 2T tokens | 20 | $1.2\times10^{24}$ | 8.6 | 10.1 |
| 400B on 15T tokens | 38 | $3.6\times10^{25}$ | 257 | 302 |

The over-trained 7-billion model costs about half as much as the running example, and the 400-billion model on 15 trillion tokens thirty times as much: on 4,096 accelerators it would take most of a year, which is why such runs use far larger clusters.

The **mixture block** applies temperature sampling to six sources for 2 trillion tokens. Lowering the temperature exponent raises the share of small sources and their epochs at the expense of the web.

| $\alpha$ | Web | Code | Books | Math/science | Multilingual | Curated |
| --- | --- | --- | --- | --- | --- | --- |
| 1.0 | 70% (0.8 ep) | 12% (0.8) | 5% (0.8) | 3% (0.8) | 10% (0.8) | 1% (0.8) |
| 0.7 | 54% (0.6) | 15% (1.0) | 8% (1.4) | 6% (1.5) | 14% (1.1) | 2% (2.3) |
| 0.5 | 42% (0.5) | 17% (1.2) | 11% (1.8) | 9% (2.2) | 16% (1.3) | 4% (4.5) |

At $\alpha=0.5$ the small curated source is repeated 4.5 times, near the point where the effective-data model says repetitions lose much of their value.

The **resumption block** maps a global sample index to a source and a position through a seeded mixture sampler and per-source permutations. It interrupts a stream after 1,700 samples, resumes, and confirms that the result is identical to an uninterrupted stream, and that no sample repeats within a source before its permutation is exhausted.

The **spike detector** computes a robust z-score of the loss relative to a trailing median and the median absolute deviation, statistics that ignore the slow downward trend of the loss and are not distorted by the spikes themselves. It finds both injected spikes, at steps 6,000 and 13,500, at their onset.

```python
import numpy as np
rng = np.random.default_rng(22)

# 1. Planning: compute, accelerator-days, and the compute-optimal split.
def plan(P, T, gpus=4096, peak=989e12, mfu=0.40, goodput=0.85):
    C = 6 * P * T
    seconds = C / (gpus * peak * mfu)
    return C, seconds / 86400, seconds / 86400 / goodput
for P, T in [(7e9, 15e12), (100e9, 2e12), (400e9, 15e12)]:
    C, days, wall = plan(P, T)
    print(f"P={P/1e9:5.0f}B T={T/1e12:4.1f}T tokens ({T/P:5.0f} tokens/param): C={C:.2e} FLOPs, "
          f"{days:6.1f} days ideal, {wall:6.1f} days at 85% goodput on 4,096 GPUs")
C = 1e24
P_opt = np.sqrt(C / (6 * 20)); print(f"compute-optimal at C=1e24 with 20 tokens/param: P={P_opt:.2e}, T={20 * P_opt:.2e}")
```

```python
# 2. Mixture: sampling proportional to size^alpha; resulting epochs per source for 2T tokens.
sources = {"web": 1800e9, "code": 300e9, "books": 120e9, "math/science": 80e9, "multilingual": 250e9, "curated": 20e9}
sizes = np.array(list(sources.values()))
for alpha in [1.0, 0.7, 0.5]:
    w = sizes ** alpha; w /= w.sum()
    epochs = w * 2e12 / sizes
    print(f"alpha={alpha}: " + ", ".join(f"{k} {p:.0%} ({e:.1f} ep)" for k, p, e in zip(sources, w, epochs)))
```

```python
# 3. Deterministic, resumable data order: global sample index -> (source, position) via a seeded
# mixture sampler and per-source permutations; resuming at any step reproduces the same stream,
# and no sample is repeated within a source before its permutation is exhausted.
n_per_source = {"web": 5000, "code": 1000, "books": 400}
weights = np.array([0.7, 0.2, 0.1])
names = list(n_per_source)
def stream(start, count, seed=7):
    out = []
    for g in range(start, start + count):
        r = np.random.default_rng([seed, g])              # randomness keyed by the global index only
        s = names[r.choice(3, p=weights)]
        k = int(np.random.default_rng([seed, g, 1]).integers(1 << 30))  # independent draw for the sample
        out.append((s, k))
    return out
# Map each source's draws to a position without repetition: count how many times the source was
# drawn before index g (a prefix count), then index a seeded permutation of that source.
def resolved(start, count, seed=7):
    counts = {s: 0 for s in names}
    for g in range(0, start):                          # recompute counts deterministically (cheap here)
        counts[stream(g, 1, seed)[0][0]] += 1
    out = []
    for s, _ in stream(start, count, seed):
        epoch, pos = divmod(counts[s], n_per_source[s])
        perm = np.random.default_rng([seed, names.index(s), epoch]).permutation(n_per_source[s])
        out.append((s, int(perm[pos]))); counts[s] += 1
    return out
full = resolved(0, 3000)
resumed = resolved(0, 1700) + resolved(1700, 1300)        # crash after 1,700 samples, resume
print("resumed stream identical to uninterrupted stream:", full == resumed)
books = [p for s, p in full if s == "books"][:n_per_source["books"]]
print("no repeats within the first epoch of a source:", len(books) == len(set(books)))
```

```python
# 4. Loss-spike detection: robust z-score of the loss relative to a trailing median and MAD.
steps = np.arange(20_000)
loss = 2.0 + 3.0 / np.sqrt(1 + steps / 200) + rng.normal(0, 0.01, len(steps))
spikes = [6_000, 13_500]
for s in spikes: loss[s:s + 40] += np.linspace(0.6, 0.0, 40)
window = 200; flagged = []
for t in range(window, len(loss)):
    ref = loss[t - window:t]; med = np.median(ref); mad = np.median(np.abs(ref - med)) * 1.4826
    if (loss[t] - med) / mad > 8: flagged.append(t)
starts = [t for i, t in enumerate(flagged) if i == 0 or t - flagged[i - 1] > 100]
print("injected spikes at", spikes, "-> detected at", starts)
```

## Interview questions with model answers

**"How long does training a 100B model on 2T tokens take on 4,096 H100s?"** The compute is $6PT=6\times10^{11}\times2\times10^{12}=1.2\times10^{24}$ operations. At 40% MFU each GPU delivers about $0.4\times989\times10^{12}\approx4\times10^{14}$ useful operations per second, so the cluster delivers $1.6\times10^{18}$, and the run takes $1.2\times10^{24}/1.6\times10^{18}=7.4\times10^5$ s, about 8.6 days at perfect availability. With 85% goodput, about 10 days. Each assumption moves the answer: at 30% MFU it is 13 days.

**"How do you choose between a bigger model and more tokens?"** Compute-optimal scaling grows both together, about 20 tokens per parameter in the Chinchilla analysis, so with $C=6PT$ and $T=20P$ the best size is $P=\sqrt{C/120}$. But compute-optimal minimizes training cost only. A model that will serve a lot of traffic is cheaper over its life if it is smaller and trained on more tokens; with $10^{14}$ lifetime inference tokens the laboratory's optimum was at about 1,700 tokens per parameter and halved the total cost. Data availability caps how far this can go, since repeated tokens are worth less than fresh ones.

**"Why deduplicate pretraining data?"** Duplicates waste compute (a page copied 100 times is trained on 100 times), increase verbatim memorization of repeated text (a privacy and copyright risk), and distort the effective mixture toward boilerplate and templates. Exact duplicates are found with hashes; near-duplicates need MinHash with locality-sensitive hashing, whose candidate probability $1-(1-J^r)^b$ selects pairs above a chosen Jaccard similarity without comparing all pairs.

**"How do you prevent benchmark contamination?"** Remove or flag training documents that share long $n$-grams (for example 13 words) with any evaluation set, and keep the check running as new benchmarks are added. Because paraphrases and translations evade $n$-gram matching, also rely on private and newly created evaluation sets, and treat a validation loss that falls far below the scaling prediction as a warning sign.

**"What do you monitor during a pretraining run?"** The loss; gradient norms globally and per layer; update-to-weight ratios; activation and attention-logit statistics; the count of non-finite values; per-domain validation loss; periodic benchmark evaluations; the gap to the scaling prediction; and the infrastructure metrics MFU and goodput, with alerts on spikes and on step-time outliers per rank.

**"What must a pretraining checkpoint contain?"** The weights, the optimizer states (Adam's moments and the FP32 master weights), the position in the learning-rate schedule, the data-loader state (the cumulative sample cursor and sampler state) and the random states. It must be published atomically (a manifest written only after all shards are verified) and validated by loading it and recomputing the loss on a fixed batch. For a 100-billion model it is about 1.4 TB.

## Hard interview questions with worked answers

Each question names its topic. While preparing this edition we found no reliable public report of interview questions specific to pretraining systems, so the questions are ours; they follow the design question that guides name most often, how to pretrain a large model, through its parts.

**Q1 (spike). "At step 120,000 the loss spikes and does not fully recover. What do you do?"** First stop the damage: rewind to the last checkpoint before the spike, typically a few thousand steps earlier (with checkpoints every 20 minutes and 3-second steps, about 400 steps apart). Then investigate, cheapest checks first: the per-batch data trace for the batches before the spike (a corrupt shard, long repeated sequences, a new source entering the mixture); gradient norms per layer and attention-logit statistics, since the attention and output layers often blow up first; and recent configuration changes. Resume with the offending data skipped, possibly with a temporarily lower learning rate and tighter clipping. If spikes recur, add stabilizing changes such as QK-normalization, z-loss or logit capping, validated first in a smaller run. Resuming without finding the cause usually reproduces the spike.

**Q2 (data). "Per-domain validation shows code loss rising slowly over the last 30,000 steps while overall loss falls. Explain."** Three explanations are likely. The code source may be exhausted and repeating more than intended, because of a sampling error or because it is smaller than estimated; by the effective-data model, repetitions beyond a few epochs add little and many epochs encourage memorization, which shows as rising held-out loss. A recent set of code shards may be of lower quality. Or the mixture weights changed. Check the data-loader logs for epochs per source and the composition of recent batches. Then fix the mixture, add unique code data or reduce its repetition, and set an alert on per-domain loss trends.

**Q3 (efficiency). "MFU is 28% instead of the 40% planned. Where do you look?"** Decompose the step time per rank and fix the largest term first. Candidates: exposed data-parallel communication (overlap with the backward pass failing, poorly sized buckets); pipeline bubbles (too few micro-batches per step: with 8 stages and 16 micro-batches the bubble is 44% without interleaving); activation recomputation beyond what memory requires; stragglers; data-loader stalls; small kernels and launch overhead; and attention kernels not using fused implementations at the sequence length. Re-measure after each fix. Most of these should have been caught by the scale-up tests before the run.

**Q4 (planning). "You can afford 3x more compute. Train the same model longer, or a bigger one?"** It depends on the model's use and on the data. Compute-optimal scaling grows parameters and tokens together, each by $\sqrt3\approx1.7$, which gives the lowest loss per training operation. If the model will serve a large inference volume, keeping the size and training on three times the tokens gives a better model at the same serving cost. Either plan needs the tokens: 3 times the tokens means 6 trillion for the running example, which may require repetition. Fit both options on the scaling curve from pilots and compare the predicted loss and the lifetime cost.

**Q5 (inference-aware). "Why would you train a 15-billion-parameter model on 25 trillion tokens when the compute-optimal model for that budget is larger?"** Because the cost to minimize is training plus lifetime inference, $6ND+2NT_{\text{inf}}$. Holding the target loss fixed, a smaller model needs more training tokens but costs less per served token. With the Chinchilla law and $10^{14}$ lifetime inference tokens, the optimum moves to about 1,700 tokens per parameter and saves about half the total compute. The answer rests on fitted constants that are uncertain (the parametric Chinchilla fit disagrees with the paper's other two estimates), on the existence of 25 trillion good tokens, and on extrapolating the law far beyond where it was fitted; so re-fit it on pilots in the over-trained regime before committing.

**Q6 (repetition). "We have 300 billion tokens of good code and a 4-trillion-token budget. How many epochs of code?"** Use the effective-data model: the $(1+R)$-th epoch is worth about $e^{-R/R^\ast}$ of a fresh one, with $R^\ast\approx15$ fitted on web text. Four epochs are worth 3.7 fresh ones, and the fourth still about 82%; twelve epochs (3.6 trillion tokens, almost the whole budget) would be worth only about 8.9. The optimal allocation equalizes marginal values across sources, repeating a valuable small source until its next epoch is worth no more than a fresh token of a large source. Because values are not additive across sources (removing the web loses breadth) and code may tolerate repetition differently from web text, cap the epochs (four is a common choice), keep floors for coverage, and verify with proxy runs.

**Q7 (goodput). "Our run goes from 4,000 to 32,000 GPUs. What happens to goodput, and what do you change?"** The interruption rate grows eightfold. The checkpoint loss $\sqrt{2\delta\Lambda}$ grows by $\sqrt8\approx2.8$ and the restart loss $\Lambda R$ by 8, so restart time dominates. With 10-second asynchronous checkpoints, 15-minute restarts and the Llama 3 failure rate, goodput falls from about 96% to 78%. So cut $R$ (hot spares, fast detection, in-memory checkpoints replicated to peers, fast re-establishment of communication groups), cut $r$ (pre-flight health checks, draining suspect nodes), and keep the checkpoint interval at Young's $\sqrt{2\delta/\Lambda}$, which shortens by $\sqrt8$ as the cluster grows: from about 16 to about 6 minutes.

**Q8 (data). "Design near-duplicate removal for a 10-billion-document crawl."** Represent each document by its 5-word shingles and compute a MinHash signature of, say, 128 minima; the probability that one minimum agrees equals the Jaccard index, so signatures estimate similarity at a fixed cost per document. Split each signature into $b$ bands of $r$ rows and emit (band index, band hash) keys; documents that share any key are candidate pairs, with probability $1-(1-J^r)^b$, an S-curve whose threshold is near $(1/b)^{1/r}$, chosen to match the similarity at which we call pages duplicates (about 0.8 is common). The emit-and-group step is a distributed shuffle, one key per band per document. Verify candidates by estimated Jaccard, build a graph of verified pairs, compute connected components with a distributed union-find, and keep one document per component (the highest-quality or most recent). Measure the effect by training small models on the deduplicated and the original corpus, and check that boilerplate-heavy but distinct pages (product listings, forum templates) are not merged wrongly.

**Q9 (efficiency). "Your manager wants to double the batch to finish faster. What do you say?"** It helps only if the batch is below the critical batch. The gradient noise scale $\mathrm{tr}(\Sigma)/\Vert G\Vert^2$ tells where we are: steps scale as $1+B_{\mathrm{noise}}/B$ and tokens as $1+B/B_{\mathrm{noise}}$. Measure the noise scale on the current run (from gradient norms at two batch sizes). If our batch is well below it, doubling nearly halves the steps for little extra data, provided the learning rate is retuned (often by a square-root or linear rule, checked on pilots) and the parallel layout can absorb the larger batch, which also shrinks the pipeline bubble. If we are at or above it, doubling the batch mostly wastes tokens, and with a fixed token budget it yields a worse model. Since the noise scale grows during training, a ramp from a smaller to a larger batch is the usual compromise.

**Q10 (memory). "Will a 100-billion-parameter model train on 80-GB accelerators with TP 8 and PP 8? Show the arithmetic."** Mixed-precision Adam needs 16 bytes per parameter, 1.6 TB in total. Splitting the model 64 ways leaves 1.5625 billion parameters per device: 3.1 GB of BF16 weights and 3.1 GB of gradients; the 12 bytes of FP32 master weights and moments, sharded over 64 data-parallel replicas (ZeRO-1), add 0.29 GB. Model state is about 6.5 GB. Activations decide the rest: with sequence length 8,192, width 10,240 and 10 layers per stage, storing all intermediate tensors for several in-flight micro-batches can exceed the remaining memory, so selective activation recomputation (recompute attention scores, keep the cheap-to-store outputs) is used. The answer is yes, with the activation budget measured, not assumed.

**Q11 (schedule). "Cosine or warmup–stable–decay?"** Both reach similar final losses when the length is known in advance. WSD's advantage is operational: the rate during the long stable phase does not depend on the total length, so the run can be extended, or branched into several decay phases to produce checkpoints of different lengths for scaling studies, and the decay phase aligns with an annealing mixture of the best data. Cosine needs the end point fixed at the start, and extending it requires re-warming. I would use WSD for a frontier run whose length may change, decaying over the last 10 to 20% of steps, and validate the decay length on pilots.

**Q12 (optimizer). "What does Muon do differently from Adam, and would you use it for a 100-billion-parameter run?"** Adam scales each coordinate of the update by the inverse root of its second moment. Muon treats each weight matrix as a whole: it orthogonalizes the momentum matrix with a few Newton–Schulz iterations, so the update has all singular values near 1 and moves the weights evenly across the directions the momentum indicates. The cost is a few extra matrix products per weight matrix per step, which must be distributed when matrices are sharded. Reported results (Liu et al., 2025) show about twice the compute efficiency of AdamW in their scaling experiments after adding weight decay and per-matrix update scaling. For a 100-billion run I would adopt it only after a pilot ladder shows the gain holding up to the largest pilot with our data and parallel layout, keep AdamW for embeddings and normalization parameters, and keep the AdamW recipe as a fallback.

**Q13 (precision). "What can go wrong when switching matrix multiplications from BF16 to FP8?"** FP8 has very little range and precision: E4M3 stops at 448 with 3 mantissa bits. With per-tensor scaling, one outlier sets the scale and crushes the other values toward zero; activations with outlier channels are the usual victims. Scales taken from past steps lag behind sudden changes, causing overflow. Errors accumulate if partial sums are kept in low precision. Mitigations are block-wise scaling, accumulation in higher precision, keeping sensitive operations (normalization, softmax, the output layer, optimizer states) in higher precision, and monitoring the fraction of saturated values per tensor. Validate on pilots by comparing loss curves with a BF16 run at equal tokens before switching the full run.

**Q14 (tokenizer). "Your model will serve ten languages. How do you choose the tokenizer?"** Train it on a sample of the planned mixture, not on English alone, and measure fertility (tokens per word, or per character for scripts without spaces) per language on held-out text. High fertility costs compute and context in that language and usually hurts quality. A larger vocabulary lowers fertility but adds $V\times d$ embedding parameters and output-layer compute, so choose the size by measuring the trade-off on pilots. Check the handling of digits (splitting numbers into single digits helps arithmetic), whitespace and code indentation. The tokenizer is fixed before training, so this decision cannot be revisited cheaply.

## Exercises

**Exercise 90.1.** Estimate the parameter count of a transformer with 60 layers of width 8,192, ignoring embeddings.

*Solution.* Each layer has about $12d^2$ parameters: $4d^2$ in the four attention projections and $8d^2$ in a feed-forward block with expansion four. So $P\approx12\times60\times8{,}192^2=12\times60\times6.71\times10^7=4.8\times10^{10}$, about 48 billion.

**Exercise 90.2.** A run uses a global batch of 8 million tokens for 2.4 trillion tokens. How many optimizer steps, and how many with a batch that ramps from 4 to 16 million tokens linearly in tokens consumed?

*Solution.* At a constant batch, $2.4\times10^{12}/8\times10^6=3\times10^5$ steps. With the ramp, the batch after $\tau$ trillion tokens is $b(\tau)=4+12\tau/2.4=4+5\tau$ million tokens. A small stretch of $d\tau$ tokens takes $d\tau/b(\tau)$ steps, so the total is an integral:

```math
\int_0^{2.4}\frac{d\tau\times10^{12}}{(4+5\tau)\times10^6}=\frac{10^6}{5}\ln\frac{4+12}{4}=2\times10^5\times1.386=2.8\times10^5 .
```

The ramp saves only about 7% of the steps, because the early, small batches cover few tokens.

**Exercise 90.3.** A checkpoint is 1.4 TB and the storage system writes at 200 GB/s aggregate. What is the synchronous checkpoint time, and what is the Young–Daly interval with a mean time between interruptions of 3 hours?

*Solution.* The write takes $1{,}400/200=7$ s. The interruption rate is $\Lambda=1/(3\times3{,}600)$ per second, so Young's interval is $\sqrt{2\delta/\Lambda}=\sqrt{2\times7\times10{,}800}=389$ s, about 6.5 minutes. The checkpoint loss is then $`\sqrt{2\delta\Lambda}=\sqrt{14/10{,}800}=3.6\%`$; fast writes make frequent checkpoints affordable.

**Exercise 90.4.** A source has 50 billion tokens and receives 6% of a 2-trillion-token mixture. How many epochs, and is that a concern?

*Solution.* The run draws $0.06\times2\times10^{12}=120$ billion tokens from it, $120/50=2.4$ passes over its unique tokens if sampling is even. By the effective-data model, 2.4 epochs are worth about 2.3 fresh ones, so the repetition costs little. But the average can hide heavier repetition of part of the source, and the formula's constant was fitted on web text. Compare equal-compute runs that vary the replay of the source, with a fixed evaluation set, and check whether gains persist on independent data; the arithmetic alone gives no quality threshold.

**Exercise 90.5.** A 70-billion-parameter model has 80 layers of width 8,192. By what factor does a training token at 65,536 tokens of context cost more than at 4,096?

*Solution.* Per token the cost is $6P+6Lsd$. The dense part is $6\times7\times10^{10}=4.2\times10^{11}$. The attention part is $6\times80\times8{,}192\times s=3.93\times10^6s$: at $s=4{,}096$ it is $1.6\times10^{10}$ (total $4.36\times10^{11}$), and at $s=65{,}536$ it is $2.58\times10^{11}$ (total $6.78\times10^{11}$). The ratio is $6.78/4.36=1.55$.

**Exercise 90.6.** Using $D'=U+UR^\ast(1-e^{-R/R^\ast})$ with $R^\ast=15.4$, how many epochs of a source give 90% of its ceiling $U(1+R^\ast)$?

*Solution.* The ceiling is $16.4U$, and 90% of it is $14.76U$. Solve $1+15.4(1-e^{-R/15.4})=14.76$: $1-e^{-R/15.4}=0.894$, so $e^{-R/15.4}=0.106$ and $R=15.4\ln(1/0.106)=34.5$ repetitions, about 35.5 epochs. Long before that each epoch is worth little (the 35th about 11% of a fresh one); the ceiling is a bound, not a target.

**Exercise 90.7.** Interruptions arrive at $2\times10^{-5}$ per GPU-hour, checkpoints block for 10 s, and restarts take 5 minutes. Compute the optimal interval and goodput for 32,768 GPUs.

*Solution.* $\Lambda=32{,}768\times2\times10^{-5}=0.655$ per hour $=1.82\times10^{-4}$ per second. Young's interval is $\tau^\ast=\sqrt{2\times10/1.82\times10^{-4}}=331$ s. The checkpoint loss is $\sqrt{2\times10\times1.82\times10^{-4}}=0.060$ and the restart loss $1.82\times10^{-4}\times300=0.055$, so $G\approx1-0.060-0.055=0.885$. Halving the restart time to 150 s would raise it to 0.913.

### More practice, from easy to hard

All questions, numbers and solutions below are ours; figures for hardware and data are illustrative assumptions. The program at the end of the section checks every number.

**Exercise 90.8 (easy).** What is the training compute of a 7-billion-parameter dense model on 15 trillion tokens, and how many tokens per parameter is that?

*Solution.* $6\times7\times10^9\times1.5\times10^{13}=6.3\times10^{23}$ operations, about half the running example, at $15\times10^{12}/7\times10^9\approx2{,}143$ tokens per parameter, a hundred times the Chinchilla ratio.

**Exercise 90.9 (easy).** A cluster of 2,048 accelerators at 989 TFLOP/s peak processes 1.1 million tokens per second training a 100-billion-parameter model at short context. What is the MFU?

*Solution.* Useful operations per second: $6\times10^{11}\times1.1\times10^6=6.6\times10^{17}$. Peak: $2048\times9.89\times10^{14}=2.03\times10^{18}$. MFU $=0.325$, about 33%.

**Exercise 90.10 (easy).** How much memory does the full mixed-precision Adam state of a 70-billion-parameter model need?

*Solution.* $16\times7\times10^{10}=1.12\times10^{12}$ bytes, 1.12 TB.

**Exercise 90.11 (easy).** Temperature sampling with $\alpha=0.5$ is applied to three sources of 400, 100 and 25 billion tokens. What are the sampling shares?

*Solution.* The weights are $\sqrt{400}=20$, $\sqrt{100}=10$ and $\sqrt{25}=5$, so the shares are $`20/35=57\%`$, $`10/35=29\%`$ and $`5/35=14\%`$, against 76%, 19% and 5% when sampling by size.

**Exercise 90.12 (easy).** Two documents have shingle sets of sizes 100 and 100 sharing 80 shingles. What is the Jaccard index, and the probability of becoming a candidate pair with $r=5$, $b=20$?

*Solution.* $J=80/120=0.667$. $1-(1-0.667^5)^{20}=1-(1-0.132)^{20}=1-0.059=0.94$.

**Exercise 90.13 (medium).** A pipeline has 16 stages. How many micro-batches per step keep the bubble overhead below 10% without interleaving, and with $v=2$?

*Solution.* Need $(p-1)/(vm)\le0.1$, so $m\ge10\cdot15/v$: 150 micro-batches without interleaving and 75 with $v=2$. Deep pipelines need large batches.

**Exercise 90.14 (medium).** A run uses a batch of 4 million tokens, and the measured noise scale is 1 million tokens. Compared with the minimum, how many more steps and tokens does it use? What if the batch were 1 million?

*Solution.* At 4 million: steps $1+1/4=1.25$ times the minimum, tokens $1+4=5$ times. At 1 million: both twice the minimum. The 4-million run is fast in steps but spends 2.5 times as many tokens as the 1-million run for the same loss.

**Exercise 90.15 (medium).** With WSD, 200,000 steps and a decay over the last 15%, at which step does the decay begin, and what is the rate halfway through the decay if it falls linearly from $2\times10^{-4}$ to $2\times10^{-5}$?

*Solution.* The decay starts at step 170,000. Halfway, at step 185,000, the rate is $(2\times10^{-4}+2\times10^{-5})/2=1.1\times10^{-4}$.

**Exercise 90.16 (medium).** A tensor's largest absolute value is 0.05. With per-tensor E4M3 scaling, what is the scale, and what happens to a value of $10^{-5}$ if the smallest positive normal E4M3 value is $2^{-6}\approx0.0156$?

*Solution.* Scale $448/0.05=8{,}960$. The value becomes $0.0896$, which is above $0.0156$ and therefore representable as a normal number. Without scaling it would have been far below the normal range and lost to underflow or coarse subnormal rounding.

**Exercise 90.17 (medium).** With DP 64 and BF16 gradients for 1.5625 billion parameters per device, how long does a ring all-reduce take at 25 GB/s, and what fraction of a 3.1-second step is that?

*Solution.* Traffic is about $2\times3.125=6.25$ GB; at 25 GB/s that is 0.25 s, 8% of the step if not overlapped.

**Exercise 90.18 (medium).** The z-loss coefficient is $10^{-4}$ and the output logits of one token are $(20,0,0)$ (ignore the rest of the vocabulary). What is the z-loss, and what is its gradient with respect to the first logit?

*Solution.* $\log Z=\log(e^{20}+2)\approx20.000$, so the z-loss is $10^{-4}\times400=0.04$. Its gradient is $`2\times10^{-4}\log Z\cdot\mathrm{softmax}_1\approx2\times10^{-4}\times20\times1=0.004`$, a gentle push toward smaller logits.

**Exercise 90.19 (hard).** You have five pilot runs between $10^{19}$ and $10^{21}$ operations and must predict the loss at $10^{24}$. List three reasons the extrapolation can fail and what you would do about each.

*Solution.* The fitted exponent and the irreducible loss trade off, so the prediction is sensitive to noise: report a bootstrap band and add pilots at the high end. The recipe may change behaviour at scale (instabilities, a learning rate that does not transfer): use μP or retune at the largest pilot, and include one pilot at about 1% of the full compute. The data may run out or be repeated at full scale but not in the pilots: account for repetition with the effective-data model and test a pilot with the same repetition rate.

**Exercise 90.20 (hard).** A mixture-of-experts model has 400 billion parameters and 40 billion active per token. Compare its training compute on 10 trillion tokens and its Adam state with a dense 100-billion model on the same tokens.

*Solution.* Compute: $6\times4\times10^{10}\times10^{13}=2.4\times10^{24}$ against $6\times10^{24}$ for the dense model, 2.5 times less. Adam state: $16\times4\times10^{11}=6.4$ TB against 1.6 TB, four times more. The MoE buys compute with memory and with all-to-all communication for expert routing.

**Exercise 90.21 (hard).** Give the probability that two documents with $J=0.9$ are missed by LSH with $r=8$, $b=12$, and explain the cost of raising $b$.

*Solution.* Missed with probability $(1-0.9^8)^{12}=(1-0.430)^{12}=0.570^{12}=1.2\times10^{-3}$. Raising $b$ lowers the miss rate but adds one hash table entry per band per document (storage and shuffle grow linearly in $b$) and admits more false candidates with lower similarity that must be verified.

**Exercise 90.22 (hard).** Show why the cubic Newton–Schulz map $\sigma\mapsto\frac32\sigma-\frac12\sigma^3$ converges to 1 for $0< \sigma< \sqrt3$, and why convergence is slow for small $\sigma$.

*Solution.* Let $g(\sigma)=\frac32\sigma-\frac12\sigma^3$. Then $g(1)=1$ and $g'(1)=\frac32-\frac32=0$, so near 1 convergence is quadratic. For $0< \sigma<1$, $g(\sigma)/\sigma=\frac32-\frac12\sigma^2>1$, so $\sigma$ grows, and $g(\sigma)<1$ there (since $1-g(\sigma)=\frac12(1-\sigma)^2(2+\sigma)>0$), so the iterates increase monotonically to 1. For $1< \sigma< \sqrt3$ one step lands in $(0,1)$ and the same argument applies. For small $\sigma$ the growth factor is only about $1.5$ per step, so a singular value of 0.01 needs about $\log(100)/\log(1.5)\approx11$ steps to approach 1, which is why tuned higher-degree polynomials are used.

**Exercise 90.23 (hard).** An engineer proposes to skip deduplication because "the model will just learn the duplicated text better". Give a quantitative and a qualitative counterargument.

*Solution.* Quantitatively, a document duplicated 100 times consumes 100 times its share of compute and acts like 100 epochs of that text; by the effective-data model, repetitions far beyond $R^\ast\approx15$ add almost nothing while displacing fresh tokens. Qualitatively, heavily repeated text is memorized verbatim, which raises privacy and copyright risk and wastes capacity, and duplicated templates distort the effective mixture toward boilerplate. Deduplication is one of the most reliable data improvements in published ablations.

**Exercise 90.24 (hard).** The running example's run is scheduled on 4,096 accelerators for 11 days. Halfway, a quarter of the cluster is withdrawn. Without changing the model or the token target, what changes and how long does the run take?

*Solution.* The remaining 3,072 accelerators can keep TP 8 and PP 8 with DP 48, so the global batch must either shrink (1,024 sequences no longer divide evenly into micro-batches per replica in the same way; 768 or 1,008 sequences would) or each replica must accumulate more micro-batches to keep the batch, which keeps the optimization unchanged and is preferred. Throughput falls to three quarters, so the remaining half of the work takes $5.5/0.75=7.3$ days and the run about 12.8 days. The data cursor must continue from the committed global sample index, and the ZeRO shards of the optimizer state must be resharded from 64 to 48 replicas when the checkpoint is loaded.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
# The small hand calculations of this chapter.
import math
import numpy as np
near = lambda x, y, tol=6e-3: np.allclose(x, y, atol=0, rtol=tol)
C = 6e11 * 2e12; g = 989e12 * .4
assert near([C, C / g, C / g / 3600, C / g / 4096 / 86400, C / g / 4096 / 86400 / .85, 4096 * g / 6e11], [1.2e24, 3.03e9, 8.43e5, 8.57, 10.08, 2.70e6])
assert near([math.sqrt(C / 120), 12 * 80 * 10240 ** 2, 8.57 * 4 / 3, 8.57 * 4 / 3 / .85, 6 * 2e10 * 1e13], [1e11, 1.007e11, 11.43, 13.44, 1.2e24])
# MinHash / LSH and tokenizer arithmetic.
p = lambda J, r, b: 1 - (1 - J ** r) ** b
assert near([p(.8, 5, 20), p(.5, 5, 20), p(.3, 5, 20), (1 / 20) ** .2, math.sqrt(.5 * .5 / 100)], [.9996, .470, .0475, .549, .05], 1e-2)
assert near([60 / 140, (1 / 10) ** .1, p(.5, 10, 10), 3 / 1.3, 128000 * 10240], [.4286, .794, .00973, 2.31, 1.31e9], 1e-2)
assert near([30 / 40, 1e12 * .25 / 1e11], [.75, 2.5])
# Batch, schedules, Muon, precision, stability.
assert near([2e12 / (1024 * 8192), 2e12 / 8e6, 1 + 2 / 8, 1 + 8 / 2], [238419, 250000, 1.25, 5])
lr = lambda t: 3e-5 + .5 * (3e-4 - 3e-5) * (1 + math.cos(math.pi * (t - 2000) / 98000))
assert near([lr(50000), lr(95000), 3e-4 + (3e-5 - 3e-4) * .5], [1.69e-4, 3.17e-5, 1.65e-4])
assert near([math.log(math.exp(12) + math.exp(3) + math.exp(-1)) ** 2 * 1e-4, 30 * math.tanh(5 / 30), 30 * math.tanh(1), 30 * math.tanh(100 / 30)], [.0144, 4.95, 22.85, 29.92])
assert near([448 / 2.845, .01 * 448 / 2.845, 1.5 * .2 - .5 * .2 ** 3, 6e11 * 1e13], [157.5, 1.575, .296, 6e24], 2e-3)
# Layout.
sh = 1e11 / 64; step = 6e11 * 1024 * 8192 / (4096 * g)
assert near([sh, 2 * sh / 1e9, 12 * sh / 1e9, 12 * sh / 64 / 1e9, 7 / 16, 7 / 64, 7 / 32, 2 * 2 * sh / 50e9, step], [1.5625e9, 3.125, 18.75, .293, .4375, .109, .219, .125, 3.11])
# Exercises.
assert near([6 * 7e9 * 1.5e13, 1.5e13 / 7e9, 6e11 * 1.1e6 / (2048 * 989e12), 16 * 7e10], [6.3e23, 2143, .3254, 1.12e12])
assert near([20 / 35, 10 / 35, 5 / 35, 80 / 120, p(2 / 3, 5, 20), 10 * 15, 10 * 15 / 2], [.571, .286, .143, .667, .94, 150, 75], 1e-2)
assert near([448 / .05, 1e-5 * 448 / .05, 2 * 3.125 / 25, 2 * 3.125 / 25 / 3.1, 1e-4 * math.log(math.exp(20) + 2) ** 2], [8960, .0896, .25, .0806, .04], 1e-2)
assert near([6 * 4e10 * 1e13, 16 * 4e11, (1 - .9 ** 8) ** 12, math.log(100) / math.log(1.5), 5.5 / .75 + 5.5], [2.4e24, 6.4e12, 1.165e-3, 11.4, 12.83], 2e-2) and round((1 - .9 ** 8) ** 12, 4) == .0012
# Second pass: attention term, repetition, goodput, worked design, answers, recovery and supplementary cases.
assert near([8192 / 122880, 64000 / 122880, 1 + 15.4 * (1 - math.exp(-3 / 15.4)), math.exp(-3 / 15.4), 1 + 15.4 * math.log(2), math.exp(-1 / 15.4)], [.0667, .521, 3.73, .823, 11.67, .937])
assert near([1 + 15.4 * (1 - math.exp(-11 / 15.4)), 1 + 15.4 * (1 - math.exp(-1.4 / 15.4)), math.exp(-34 / 15.4), 15.4 * math.log(1 / .106)], [8.86, 2.34, .110, 34.5], 1e-2)
r = 419 / (54 * 24 * 16384); L16 = 16384 * r / 3600
assert near([r, 1 / (16384 * r), math.sqrt(20 / L16), math.sqrt(20 * L16), L16 * 900, 1 - math.sqrt(20 * L16) - L16 * 900], [1.97e-5, 3.10, 472, .0423, .0807, .877], 1e-2)
def G(n, d=10, R=900): lam = n * r / 3600; return 1 - math.sqrt(2 * d * lam) - lam * R, math.sqrt(2 * d / lam)
assert near([G(4000)[0], G(32000)[0], G(4000)[1] / 60, G(32000)[1] / 60, 1 / (4096 * r), math.sqrt(2 * 10 / (4096 * r / 3600))], [.959, .783, 15.9, 5.63, 12.39, 944], 1e-2)
assert near([2.7e6 * 4 / 1e6, math.sqrt(2 * 300 * 10800), 100000 * 20 * 3600 - 3.6e8, 115000 * 18 * 3600 - 9e8, 68.4 / 6.552], [10.8, 2546, 6.84e9, 6.552e9, 10.44], 1e-3)
assert near([2e5 * math.log(4), math.sqrt(14 / 10800), 1 - math.sqrt(20 * 1.82e-4) - 1.82e-4 * 150, 600 * 256], [2.77e5, .036, .913, 153600], 1e-2)
assert near([12 * 80 * 9216 ** 2, 128000 * 9216, 1.2e24 / 1.024e18 / 86400, 10 / .9, 8192 * 128000 * 2, .98 / .8], [8.15e10, 1.18e9, 13.56, 11.1, 2.1e9, 1.225], 1e-2)
assert near([1 - (1 - 1e-4) ** 4096, 8e-4, math.sqrt(2 * 300 * 86400), 10 * 60 * 4096 / 3600, 20 / 186, 128 / 4096, 15 / 186], [.336, 8e-4, 7200, 683, .1075, .03125, .0806], 1e-2)
assert near([2e12 / (2048 * 8192), 32 / 39, 7 / 128, 1.2e24 / (4096 * 300e12) / 86400, 1.2e24 / (4096 * 300e12) / 86400 / .9, 1.2e24 / (4096 * 989e12 * .09) / 86400], [119209, .821, .0547, 11.3, 12.56, 38.1], 1e-2)
print("second-pass numbers of Chapter 90 agree with the text")
print("all small calculations of Chapter 90 agree with the text")
```

## Worked recovery: changing batches and unavailable checkpoint storage

This section works through two incidents that the recovery design must survive: checkpoint storage that stops accepting writes, and a restart after the batch size has changed.

**Snapshot and durable checkpoint are different states.** An asynchronous checkpoint first copies the state into host memory (a **snapshot**) and later writes it to storage, verifies it and commits its manifest (a **durable checkpoint**). Only the second survives the loss of the node. Suppose each snapshot is 1.4 TB in decimal units, two staging slots are available in host memory, and the run allows at most thirty minutes of progress beyond its last verified durable checkpoint. The staging bound is $2\times1.4=2.8$ TB, before file-system, buffering and redundancy overhead.

**Situation.** Storage stops accepting writes. **Question.** What should the run do? **Reasoning.** Asynchronous checkpointing does not make the problem disappear: the two slots fill, and the gap between the current state and the last durable checkpoint grows by one minute every minute. If the run keeps going for an hour and then a node fails, the whole hour of 4,096 accelerators is lost, 4,096 accelerator-hours, twice the most that the thirty-minute rule allows, and the loss keeps growing for as long as storage is down. **Answer.** Define **backpressure** before the incident: pause training before exceeding either the staging bound or the thirty-minute progress gap; keep a coherent recoverable state; and resume publishing only after verifying the shard checksums and committing the manifest. Deleting the old durable checkpoint because a newer snapshot exists only in host memory breaks the recovery contract.

**Interviewer.** "Can we keep training for six hours while the object store recovers?" **Answer.** Only by explicitly changing the declared risk budget and accounting for the possible loss, not by calling the local snapshot durable. A local or replicated fallback store qualifies only if its independent failure and recovery properties satisfy the same contract. An unbounded queue of pending checkpoints would also eventually compete with data loading and training for host memory and bandwidth. Monitoring therefore needs the age of the last verified durable state, the bytes awaiting publication, and the results of restore tests, not merely the number of snapshot attempts.

**The data cursor across a batch change.** **Situation.** Three completed steps consumed batches of 2, 4 and 8 samples, and the run restarts with batch 8. **Question.** Which sample comes next? **Reasoning.** The samples consumed are $2+4+8=14$, so with zero-based numbering the next global sample index is 14. Multiplying the step count by the current batch, $3\times8=24$, would skip ten samples. **Answer.** Persist the committed cumulative sample cursor, the sampler state and the mixture manifest in the checkpoint. Persist valid-token counts separately when the learning-rate schedule is defined in tokens, because samples, packed sequences, padded tokens and supervised targets are not interchangeable. In this example, contexts of 128, 128 and 256 tokens give `2×128 + 4×128 + 8×256 = 2,816` tokens only under the explicit assumption that every sample fills its context; with packing and masks, count the actual eligible tokens instead.

Changing the data-parallel world size should repartition the next global work, not change what was already consumed. Prefetched or partly processed samples are not committed progress. A restart policy may replay an incomplete optimizer window, but then the model and optimizer state and the data state must rewind together. The program below compares exact streams across a changing-batch restart and checks the durability bounds. It does not implement remote storage or prove bitwise numerical equivalence across distributed kernels.

```python
from itertools import accumulate

batch_schedule = [2, 4, 8]
context_schedule = [128, 128, 256]
cursors = [0] + list(accumulate(batch_schedule))
assert cursors[-1] == 14 and 3*batch_schedule[-1] == 24

def samples_for_steps(first_step, last_step, cursor):
    emitted = []
    for step in range(first_step, last_step):
        count = batch_schedule[step]
        emitted.extend(range(cursor, cursor+count))
        cursor += count
    return emitted, cursor

whole, final_cursor = samples_for_steps(0, 3, 0)
prefix, saved_cursor = samples_for_steps(0, 2, 0)
suffix, restarted_cursor = samples_for_steps(2, 3, saved_cursor)
assert prefix+suffix == whole == list(range(14))
assert restarted_cursor == final_cursor
assert sum(b*c for b, c in zip(batch_schedule, context_schedule)) == 2816

snapshot_tb, slots, gap_limit = 1.4, 2, 30
assert abs(snapshot_tb*slots-2.8) < 1e-12
can_continue = lambda pending, gap_minutes: pending < slots and gap_minutes < gap_limit
assert can_continue(1, 29)
assert not can_continue(2, 20)
assert not can_continue(0, 30)
print("Variable-batch stream restoration and bounded durability policy passed")
```

**Exercise 90.R1.** A snapshot finished at minute 29, but its final manifest did not commit. At minute 30, may the run treat it as a new durable checkpoint? **Solution.** No. Finishing the snapshot and publishing it durably are different states, and only a committed manifest makes a checkpoint recoverable. Under the thirty-minute bound, the run must pause rather than resetting the clock from an uncommitted attempt, then reconcile the manifest and the stored objects before choosing which checkpoint to recover from.

**Exercise 90.R2.** A checkpoint saves optimizer step 100 and global sample cursor 640. The resumed batch is 16. What sample comes next? **Solution.** Sample 640, under the zero-based convention, independent of $100\times16=1{,}600$ (the earlier steps evidently used smaller batches). The next completed step advances the cursor to 656. A token-based schedule additionally needs the committed valid-token cursor and any stateful sampler information.

## Supplementary cases from the first-edition handbook

The first-edition handbook's chapter "LLM Pretraining System Design" contained 76 further points, follow-up questions and failure cases. They are kept here, each retold in the same form: the situation, the question an interviewer would ask, the reasoning with numbers, and the answer. Some restate ideas developed above from another angle, which is useful for practice. Figures are illustrative assumptions, as everywhere in Parts XII to XVI. The reference design used in several cases is the running example with its batch doubled to 16.8 million tokens, the end point of the batch ramp.

### Model shape and compute

**Do not begin by choosing 100B architecture dimensions arbitrarily.** *Situation.* The interviewer fixes $P\approx100\text{B}$. *Question.* How do you get a model shape from it? *Reasoning.* In a dense transformer almost all parameters sit in attention and feed-forward blocks. With hidden width $H$, the attention projections $W_Q,W_K,W_V,W_O$ hold about $4H^2$ parameters with ordinary multi-head attention, and a feed-forward block with expansion four holds $H\times4H+4H\times H=8H^2$. One block therefore has about $12H^2$ parameters, and $L$ blocks $P_{\text{blocks}}\approx12LH^2$. *Answer.* Choose $L$ and $H$ so that $12LH^2\approx10^{11}$, for example $L=80$, $H=10{,}240$. Gated feed-forward blocks such as SwiGLU change the coefficient slightly, but the formula remains the right first step.

**A more realistic architecture approximation.** *Situation.* A candidate proposes $L=80$ and $H=9{,}216$. *Question.* How many parameters is that? *Reasoning.* The blocks give

```math
12\times80\times9216^2 \approx81.5B,
```

and embeddings with a vocabulary of $V=128{,}000$ add $128{,}000\times9{,}216\approx1.18$ billion. The feed-forward ratio, gating, the attention layout (grouped-query attention has fewer key–value parameters) and whether input and output embeddings are tied move the total toward 90–100 billion. *Answer.* About 83 billion plus whatever the architecture details add. In an interview you need not reproduce a published architecture; you need to show that

```math
P \text{ constrains } L,H,H_{\mathrm{ff}},V,N_q,N_{\mathrm{kv}}
```

(layers, width, feed-forward width, vocabulary, numbers of query and key–value heads), and how.

**Why architecture shape matters operationally.** *Situation.* Two candidate shapes both have 100 billion parameters. *Question.* Do they train the same way? *Reasoning.* A deeper model has more sequential layers: more freedom to split it into pipeline stages, but more kernel launches per step. A wider model has larger matrix multiplications, which use the accelerator better, but wider activations and more tensor-parallel communication. More key–value heads matter much more for inference memory than for training. Longer context raises activation memory and attention cost. Vocabulary size sets the cost of the embedding and output layers. *Answer.* No: **parameter count alone does not define training cost or memory.**

**If sustained performance is lower.** *Situation.* Each GPU sustains only 250 TFLOP/s of useful work, $2.5\times10^{14}$ operations per second, instead of the planned $4\times10^{14}$. *Question.* How long does the $1.2\times10^{24}$-operation run take on 4,096 GPUs? *Reasoning.* The cluster delivers $4{,}096\times2.5\times10^{14}=1.024\times10^{18}$ operations per second, so

```math
\frac{1.2\times10^{24}} {1.024\times10^{18}} \approx1.172\times10^6\text{ s},
```

about 13.6 days instead of 8.6. *Answer.* Five days longer: small differences in sustained utilization cost days at this scale, which is why MFU is an economic quantity.

**Effective wall-clock efficiency.** *Situation.* The plan must include failures. *Question.* How do MFU and availability combine? *Reasoning.* Wall-clock time is

```math
T_{\text{wall}} = \frac{ F_{\text{required}} }{ N F_{\text{peak}} \times \mathrm{MFU} \times A },
```

where $N$ is the number of accelerators, $F_{\text{peak}}$ their peak rate and $A$ the operational availability. With $\mathrm{MFU}=0.4$ and $A=0.9$ the effective utilization is $0.36$, so a run that would take 10 days at availability 1 takes $10/0.9=11.1$ days. *Answer.* Multiply the two; at frontier scale, failures are part of the expected throughput, not edge cases.

**Sampling proportional to raw corpus is usually naive.** *Situation.* The corpus has 10 trillion tokens of generic web text and 50 billion of curated mathematics. *Question.* Sample in proportion to size? *Reasoning.* Mathematics would be $`50/10{,}050=0.5\%`$ of the stream and almost disappear. Upsampling it to, say, 5% of a 2-trillion-token run means 100 billion tokens, two epochs, which is fine; upsampling to 20% means eight epochs, where repetitions lose value and memorization grows. *Answer.* No. Upsample valuable small sources, trading coverage against quality and repetition, and cap the epochs.

### Memory, precision and kernels

**Why BF16 training does not imply 2 bytes per parameter total.** *Situation.* Someone says a 100-billion BF16 model "is only 200 GB". *Question.* Is that the training memory? *Reasoning.* 200 GB is the BF16 weights alone, which is what serving needs. Training also holds BF16 gradients (200 GB), FP32 master weights (400 GB) and two FP32 Adam moments (800 GB), 1.6 TB in total, plus activations. *Answer.* No; it is a serving-memory statement. Training state is about eight times larger before activations.

**FlashAttention training benefit.** *Situation.* Attention at long context is slow and memory-hungry. *Question.* What does FlashAttention change? *Reasoning.* The arithmetic of exact attention stays $O(S^2H)$ for sequence length $S$. But a naive implementation writes the $S\times S$ score matrix to high-bandwidth memory and reads it back; at $S=8{,}192$ that is 67 million scores per head and layer. FlashAttention computes the softmax block by block in fast on-chip memory and never stores the full matrix. *Answer.* Same results, far less memory traffic and temporary memory, which raises both speed and the longest sequence that fits.

**Why one kind of parallelism is insufficient.** *Situation.* A 100-billion model on 4,096 GPUs. *Question.* Why not use only one kind of parallelism? *Reasoning.* Pure data parallelism replicates the model on every GPU, and 1.6 TB of training state does not fit on an 80-GB device. Pure tensor parallelism across thousands of GPUs would communicate inside every layer over slow links. Pure pipeline parallelism over thousands of stages would make stages tiny and bubbles enormous. *Answer.* Compose moderate degrees, for example $\mathrm{TP}=8$, $\mathrm{PP}=8$, $\mathrm{DP}=64$, which multiply to $8\times8\times64=4{,}096$.

**Why model-state arithmetic alone can be misleading.** *Situation.* A memory budget adds up to 79.5 GB on an 80-GB accelerator. *Question.* Is the design safe? *Reasoning.* Real frameworks also need gradient buckets, flattened optimizer buffers, communication workspaces, temporarily gathered tensors and allocator fragmentation, none of which the simple arithmetic counts, and activation memory varies with the data. *Answer.* No. Leave several gigabytes of headroom and measure the peak in a real run.

**Why optimizer moments often remain FP32.** *Situation.* Someone proposes storing Adam's moments in BF16. *Question.* Why are they usually FP32? *Reasoning.* Adam updates

```math
m_t = \beta_1m_{t-1} + (1-\beta_1)g_t
```

```math
v_t = \beta_2v_{t-1} + (1-\beta_2)g_t^2
```

with $\beta_2$ typically 0.95 to 0.999, so each step changes $v$ by a small fraction. BF16 has 8 bits of precision (7 stored mantissa bits plus the implicit one), so a relative change smaller than about $`2^{-8}=0.4\%`$ is rounded away; a 0.1% update can vanish entirely. *Answer.* FP32 keeps these slow accumulations accurate. Low-precision optimizer states exist in research, but they are not a safe default.

**Numerical hotspots.** *Situation.* A mixed-precision run is being designed. *Question.* Which operations need extra care? *Reasoning.* Those that exponentiate, sum many terms or divide: the softmax and attention logits, normalization statistics, loss reductions, gradient norms, optimizer updates, and sometimes the embedding and output logits. A run can go thousands of steps before a rare outlier overflows one of them. *Answer.* Decide precision operation by operation, and build numerical monitoring (non-finite counts, logit maxima) into the run.

**Parallelism selection strategy.** *Situation.* An interviewer asks for a principled way to pick the layout. *Question.* In which order do you choose the degrees? *Reasoning.* First find the smallest $\mathrm{TP}\times\mathrm{PP}$ that fits the model and activations. Keep TP inside the fastest interconnect domain (a server of 8). Raise PP only as far as needed, keeping enough micro-batches to fill it. Give the remaining GPUs to DP, which scales throughput simply. Add context parallelism if long sequences make activations or attention too large. *Answer.* That order gives a defensible starting point, to be refined by measurement.

**Example global batch under that topology.** *Situation.* $\mathrm{DP}=64$, one sequence per micro-batch per pipeline replica, sequence length 8,192, and $G=32$ gradient-accumulation steps. *Question.* What is the batch? *Reasoning.* Global sequences: $64\times1\times32=2{,}048$; tokens per step: $2{,}048\times8{,}192=16.78$ million. With $G=32$ micro-batches per step, an 8-stage pipeline has a bubble overhead of $`(8-1)/32=22\%`$ without interleaving. *Answer.* 16.8 million tokens per step, a consistent design whose bubble should still be reduced by interleaving.

**Sequence packing and MFU.** *Situation.* 20% of the tokens in each batch are padding. *Question.* What does that cost? *Reasoning.* Padding tokens go through every matrix multiplication, so 20% of the model operations are wasted. Packing documents end to end raises useful-token utilization from 80% to about 98%, a $0.98/0.80=1.23$ speedup. *Answer.* Packing is worth as much as a major kernel optimization; data layout is part of performance.

**Sparse optimizer state alternatives.** *Situation.* Memory is tight and someone proposes an 8-bit or factored optimizer. *Question.* Should a frontier run adopt it? *Reasoning.* Factored second moments and 8-bit states can cut optimizer memory severalfold, but they can change convergence, and a failed 10-day run costs far more than the memory saved. *Answer.* Distinguish what is possible from what is a safe production default: adopt it only after experiments at scale support it.

**Why global batch may increase during training.** *Situation.* A recipe ramps the batch from 4 to 16 million tokens. *Question.* Why? *Reasoning.* The gradient noise scale, which sets the critical batch, grows as the loss falls, so a larger batch becomes efficient later in training and raises throughput. The ramp complicates the learning-rate schedule and reproducibility, and the data cursor must be tracked cumulatively. *Answer.* It is useful but not universal; mention it when discussing optimization at scale.

**Gradient clipping across distributed shards.** *Situation.* Parameters are sharded over ranks. *Question.* How is the global gradient norm computed? *Reasoning.* The squared norm is a sum over shards, $\Vert g\Vert_2^2=\sum_r\Vert g_r\Vert_2^2$, so each rank computes its local squared norm, a reduction adds them, and every shard is scaled by the same factor. If each rank clipped its own shard, a shard with norm 3 and another with norm 0.5 would be scaled differently, changing the direction of the update. *Answer.* Reduce first, then scale consistently; local clipping silently changes the optimization algorithm.

**Pipeline loss semantics.** *Situation.* The model is split into pipeline stages. *Question.* Does the pipeline change what is optimized? *Reasoning.* Only the last stage computes the loss; gradients flow backward through the stages; data-parallel replicas still average the gradients of corresponding shards. The schedule only reorders the same computations. *Answer.* No: a pipeline is a scheduling transformation, not a different objective, and a test should confirm that its gradients match an unpipelined reference.

**non_blocking=True relevance.** *Situation.* The input pipeline copies batches from host to device. *Question.* Does `non_blocking=True` make the copy overlap with compute? *Reasoning.* Only when the source is in pinned (page-locked) host memory and the copy runs on a stream that does not wait for the compute; otherwise it behaves like a blocking copy. *Answer.* Use pinned memory and prefetch the next batch while the current one computes; the flag alone is not enough.

**Why materializing full logits can be huge.** *Situation.* One micro-batch of one sequence, $S=8{,}192$, vocabulary $V=128{,}000$. *Question.* How large are the output logits? *Reasoning.* $8{,}192\times128{,}000=1.05\times10^9$ numbers, about 2.1 GB in BF16, and the softmax and its gradient need similar temporary space. *Answer.* Several gigabytes for one micro-batch; fused or chunked cross-entropy computes the loss without materializing all logits at once.

**GQA during pretraining.** *Situation.* Someone asks why grouped-query attention is chosen for pretraining if it hardly changes training cost. *Question.* What does it buy? *Reasoning.* With 64 query heads sharing 8 key–value heads, the key and value projections shrink by a factor of 8, a small fraction of the parameters, but the inference KV cache also shrinks by a factor of 8, which sets how many requests fit on a server. *Answer.* It is chosen mainly for serving economics, an example of designing pretraining with deployment in mind.

**Why accumulated gradients do not multiply memory by accumulation steps.** *Situation.* $G=32$ gradient-accumulation steps. *Question.* Is gradient memory 32 times larger? *Reasoning.* Each parameter has one gradient buffer, and each micro-step adds into it, $g\leftarrow g+g_{\text{micro}}$; the 32 contributions are never stored separately. *Answer.* No; accumulation adds computation between optimizer steps, not gradient memory.

**Activation memory during gradient accumulation.** *Situation.* The same 32 micro-steps. *Question.* Are 32 sets of activations held at once? *Reasoning.* In plain accumulation, each micro-step's activations are freed when its backward pass finishes, before the next micro-step starts. A pipeline schedule keeps several micro-batches in flight, up to about the number of stages, but not all 32. *Answer.* No; that is why accumulation reaches a large effective batch without large activation memory.

### Data, input pipeline and checkpoints

**Avoiding duplicated data after restart.** *Situation.* 4,096 workers each advance their own file cursors. *Question.* What happens after a restart? *Reasoning.* The cursors are saved at slightly different moments, so after a restart some workers repeat data and others skip it; over many restarts the effect adds up. *Answer.* Use a central manifest or a deterministic mapping from a global sample index to data, and save the data-pipeline state in every checkpoint, not just the model weights.

**Simple checkpoint-loss intuition.** *Situation.* Checkpoints every 30 minutes, failures once a day, and each checkpoint blocks for 5 minutes. *Question.* Where does the time go? *Reasoning.* A failure strikes on average halfway between checkpoints, so it loses 15 minutes of work: 15 minutes a day. But checkpointing takes 5 minutes in every 30, four hours a day. Young's rule gives $\sqrt{2\times300\times86{,}400}=7{,}200$ s, a checkpoint every 2 hours, which costs $5/120$ of the time (1 hour a day) plus an expected 60 minutes of lost work per failure. *Answer.* The 30-minute schedule is badly unbalanced; checkpoint less often, or make checkpoints asynchronous so that they cost seconds.

**Probability of failure grows with cluster size.** *Situation.* One GPU fails with probability $p=10^{-4}$ in some interval. *Question.* What is the chance that a job on $N$ GPUs is interrupted? *Reasoning.* The chance that at least one fails is $1-(1-p)^N\approx Np$ for small $p$: $`0.08\%`$ on 8 GPUs, 34% on 4,096 (the exact value, $1-(1-10^{-4})^{4096}$). *Answer.* A failure rate that is negligible on one server becomes routine on a cluster, so resilience is an architectural requirement.

**Atomic checkpoint publication.** *Situation.* A crash can happen while a checkpoint is being written. *Question.* How do you avoid loading a half-written checkpoint? *Reasoning.* Write all shards to a temporary path; wait until every rank has finished; verify the manifest and checksums; only then write a completion marker. On restart, load the newest checkpoint that has a marker. *Answer.* Two-phase publication: standard distributed-storage hygiene that makes "latest" always mean "complete".

**Faulty data workers.** *Situation.* One data-loading worker process dies on one rank. *Question.* What happens to the job? *Reasoning.* That rank stops receiving batches, the collective operations wait for it, and all 4,096 GPUs stall. *Answer.* Monitor worker health and restart workers automatically; the availability of a synchronous job includes its data loaders, not only its accelerators.

**Storage outage.** *Situation.* Training reads shards directly from remote object storage, and the network to it fails. *Question.* What is the cost, and how is it avoided? *Reasoning.* Every GPU waits; at 4,096 GPUs a ten-minute outage costs 683 GPU-hours. The required input bandwidth is small (about 11 MB/s of tokens for the whole cluster), so staging the next hours of shards on node-local NVMe disks is cheap. *Answer.* Cache upcoming data locally, which decouples training from transient storage problems.

**Variable context curriculum.** *Situation.* The plan trains most tokens at a moderate context and extends it at the end. *Question.* What is gained and what is risked? *Reasoning.* The attention term is $s/12d$ of the dense work: 6.7% at 8,192 tokens but 107% at 131,072 for the running example, so training mostly at short context saves a great deal of compute. But long-range dependence is learned only from long documents. *Answer.* The systems advantage is clear; how much long-context exposure the model needs is a modelling question to validate on evaluations.

**Why 6PT becomes less accurate at very long context.** *Situation.* A long-context model is budgeted with $6PT$. *Question.* Is that right? *Reasoning.* $6PT$ counts only parameter multiplications. Attention adds $O(LS^2H)$ operations per sequence, which per token is the $6Lsd$ derived earlier; at 131,072 tokens it exceeds the dense work. *Answer.* Add the attention term explicitly for long-context phases; a strong answer states this caveat.

**Training interruptions and optimizer moments.** *Situation.* A restore loads the weights but not Adam's moments. *Question.* Does training continue as before? *Reasoning.* Adam's step for each parameter is scaled by its moment estimates; resetting them to zero changes every step size, and the bias correction then acts as if training had just started. *Answer.* No; the dynamics reset, and transient loss jumps or instability can follow. A faithful continuation needs the full optimizer state.

**Checkpoint interval based on MTBF.** *Situation.* An interviewer asks how often to checkpoint. *Question.* What determines the interval? *Reasoning.* Balancing the time spent writing checkpoints against the work lost per failure gives Young's rule $\sqrt{2T_c\thinspace\mathrm{MTBF}}$, where $T_c$ is the blocking time of a checkpoint and MTBF the mean time between failures (the derivation is in the goodput section). With $T_c=10$ s and an MTBF of 3 hours, the interval is about 8 minutes. *Answer.* Longer checkpoint times mean checkpointing less often; a lower MTBF means checkpointing more often, as the square root says.

**Multi-node restart time.** *Situation.* A restart takes 20 minutes. *Question.* Why does it matter if checkpoints are fast? *Reasoning.* Recovery time is the sum

```math
\mathrm{scheduler}~\mathrm{allocation} + \mathrm{container}/\mathrm{env}~\mathrm{startup} + \mathrm{checkpoint}~\mathrm{read} + \mathrm{resharding} + \mathrm{CUDA}/\mathrm{NCCL}~\mathrm{init} + \mathrm{data}~\mathrm{resume},
```

and the restart term of goodput is $\Lambda R$: with an MTBF of 3.1 hours, a 20-minute restart alone costs $`20/186=11\%`$ of the time. *Answer.* The mean time to repair matters as much as the mean time between failures; shortening each term of the sum is direct goodput.

**Warm spare nodes.** *Situation.* Failed nodes must be replaced. *Question.* Is it worth keeping idle spares? *Reasoning.* Without spares, a replacement must be scheduled, which can take many minutes. Keeping, say, 16 spare nodes (128 GPUs) idle costs 3% of a 4,096-GPU allocation, but if it cuts each restart from 20 to 5 minutes at an MTBF of 3.1 hours, it recovers about 8% of the time. *Answer.* Often yes: availability engineering is an economic optimization.

### Scaling, layout and the reference design

**Scaling collapse after 64 GPUs.** *Situation.* Throughput scales almost linearly up to 64 GPUs and poorly beyond. *Question.* Where do you look? *Reasoning.* 64 GPUs is often 8 servers in one high-bandwidth island; beyond it, communication crosses a slower fabric. Check, in order,

```math
\mathrm{allreduce}~\mathrm{time}, \mathrm{TP}~\mathrm{placement}, \mathrm{network}~\mathrm{bandwidth}, \mathrm{pipeline}~\mathrm{mapping}.
```

Also check whether the global batch stopped growing with the GPU count, which shrinks each GPU's work while communication stays the same: doubling the GPUs at a fixed batch halves the compute per step but leaves the gradient all-reduce volume per GPU nearly unchanged. *Answer.* A topology boundary or a shrinking per-GPU batch; diagnose stage by stage rather than declaring "NCCL is slow".

**Why gradient accumulation may not solve low GPU utilization.** *Situation.* Utilization is low with a micro-batch of one sequence, and someone proposes $G=32$ accumulation steps. *Question.* Will that help? *Reasoning.* Accumulation raises the effective global batch, but every micro-step still runs the same small matrix multiplications; doing a small multiplication 32 times does not make it more efficient. *Answer.* No; to improve kernel efficiency, increase the local micro-batch (if memory allows) or change the partitioning. Accumulation mainly changes the optimization batch.

**Increasing TP can free HBM but hurt MFU.** *Situation.* Memory is tight, and TP could go from 8 to 16. *Question.* Is that a win? *Reasoning.* TP 16 halves each device's share of weights and activations, which may allow a larger micro-batch. But each matrix multiplication becomes half as wide, and TP 16 crosses the 8-GPU server boundary, so its per-layer communication runs over the slower network:

```math
\text{memory relief} \leftrightarrow \text{communication and GEMM efficiency}.
```

*Answer.* It can go either way; benchmark both before deciding.

**Increasing PP can free HBM.** *Situation.* The same memory problem, with PP as the lever. *Question.* What does raising PP from 8 to 16 cost? *Reasoning.* Each stage then holds 5 layers instead of 10, halving parameter and activation residency per device. But the bubble overhead $(p-1)/m$ rises from $`7/32=22\%`$ to $`15/32=47\%`$ at 32 micro-batches. *Answer.* PP trades memory for scheduling inefficiency; it is a good trade only with enough micro-batches, or with interleaving.

**Loss suddenly rises but gradient norm normal.** *Situation.* The loss jumps for a few hundred steps while gradient norms look normal. *Question.* Instability? *Reasoning.* An instability usually shows in the gradient norms first. A normal gradient norm points to the data: a stretch of the stream rich in code or mathematics has a higher typical loss than prose, so the loss rises without anything being wrong. *Answer.* Check the source composition of the recent batches and the per-source losses before intervening.

**Pretraining 100B: a coherent reference design.** *Situation.* The interviewer asks for a complete design for a 100-billion dense decoder on 2 trillion tokens with 8,192-token context, on 4,096 accelerators in servers of 8 with fast internal links. *Question.* What do you propose? *Reasoning.* TP 8 inside each server, PP 8 across servers, giving 64 GPUs per model replica, and DP 64 for the rest. BF16 for most forward and backward tensors and FP32 where numerically sensitive; AdamW with optimizer state sharded over the data-parallel group; FlashAttention; activation recomputation; sequence parallelism where it helps; packed fixed-length sequences. *Answer.* This configuration, the same as the running example's, is a sound starting point to be validated by scale-up tests.

**Global batch in the reference design.** *Situation.* One sequence per micro-batch per pipeline replica and $G=32$. *Question.* What batch and how many steps? *Reasoning.* The batch is

```math
B_{\mathrm{global}} = 64\times1\times32 = 2048
```

sequences, $2{,}048\times8{,}192=16.78$ million tokens per step, so 2 trillion tokens take $2\times10^{12}/1.678\times10^7\approx119{,}000$ steps. *Answer.* Internally consistent; whether 16.8 million tokens per step is efficient must be checked against the critical batch from pilots.

**Pipeline utilization concern.** *Situation.* PP 8 with $G=32$ micro-batches. *Question.* Is the pipeline full enough? *Reasoning.* The one-forward-one-backward schedule has bubble overhead $`(p-1)/m=7/32=22\%`$; equivalently its efficiency is about $`m/(m+p-1)=32/39=82\%`$. An interleaved schedule with 4 chunks per device cuts the overhead to about 5%. *Answer.* Benchmark the standard and interleaved schedules; if efficiency stays poor, reduce PP, repartition the stages, or rebalance TP and PP. Do not accept a topology just because it fits in memory.

**Compute estimate in the reference answer.** *Situation.* Each GPU sustains 300 TFLOP/s of useful model work. *Question.* How long does the run take? *Reasoning.* 4,096 GPUs give $1.2288\times10^{18}$ operations per second, so

```math
\frac{1.2\times10^{24}} {1.2288\times10^{18}} \approx976,563\text{ s},
```

about 11.3 days of useful compute, and with 90% availability about 12.6 days. *Answer.* A credible back-of-envelope estimate of about two weeks.

**But 300 TFLOP/s means something specific.** *Situation.* The same estimate. *Question.* What does the 300 mean? *Reasoning.* 300 TFLOP/s is 30% of the 989 TFLOP/s peak. If it is already the useful model rate, then multiplying the peak by an MFU again would count the inefficiency twice: $989\times0.3\times0.3=89$ TFLOP/s would give 38 days instead of 11. *Answer.* Define the term (useful model operations per GPU, or raw hardware throughput) and apply each efficiency factor once; double-counting is a common arithmetic mistake in interviews.

### Defending the design under attack

**Attack: "Why not FSDP only?".** *Situation.* The interviewer proposes fully sharded data parallelism over all 4,096 ranks. *Question.* Why the hybrid layout? *Reasoning.* Full sharding fits in memory, but every layer's parameters must be all-gathered for every micro-batch over the inter-server network, and topology control is lost. TP and PP keep large tensor partitions resident and use the fast links inside servers. *Answer.* Sharding is still used inside the design, for optimizer and gradient state across the data-parallel group; the strongest design is hybrid, not ideological.

**Attack: "Why not ZeRO-3 instead of pipeline parallelism?".** *Situation.* ZeRO-3 shards parameters, gradients and optimizer state. *Question.* Why not use it instead of PP? *Reasoning.* At smaller scales, if its communication can be hidden behind computation, it may work well. At 100 billion parameters on thousands of accelerators, the repeated parameter gathers grow large, and model-parallel partitioning maps better to the topology. *Answer.* It depends on measured bandwidth, memory and framework maturity; benchmark at representative scale before finalizing.

**Attack: "Why not use microbatch 8?".** *Situation.* The design uses one sequence per micro-batch. *Question.* Why not 8? *Reasoning.* A larger micro-batch makes matrix multiplications larger and more efficient and fills the pipeline better, but activation memory grows roughly linearly with it, so 8 sequences need about 8 times the activation memory. *Answer.* Maximize the micro-batch subject to memory and measured throughput; 1 is only a conservative starting value.

**Attack: "Why gradient accumulation 32?".** *Situation.* $G=32$ in the reference design. *Question.* Why that number? *Reasoning.* With DP 64 and one sequence per micro-batch, $G=32$ gives the desired 16.8-million-token batch and 32 micro-batches to fill the 8-stage pipeline. It also lengthens the time between optimizer steps. *Answer.* It serves both batch and pipeline, but the resulting batch must be checked against the critical batch; the training system must respect the optimization.

**Attack: "If memory is still too high, what do you do first?".** *Situation.* The design runs out of memory. *Question.* Which fix first? *Reasoning.* Profile the memory breakdown first. If activations dominate: activation recomputation, FlashAttention, sequence parallelism, a smaller micro-batch. If optimizer state dominates: shard it, possibly lower-precision states. If parameters dominate: raise TP, PP or sharding. *Answer.* Measure, then apply the fix that targets the largest term; random memory optimizations waste time.

**Attack: "Training scales poorly after 512 GPUs.".** *Situation.* Scaling efficiency drops beyond 512 GPUs. *Question.* How do you diagnose it? *Reasoning.* Check stage by stage: whether a topology boundary was crossed; the fraction of time in the data-parallel all-reduce; whether TP crossed servers; the pipeline bubble; whether the global batch or the local micro-batch changed; the network's bisection bandwidth; stragglers; and how data loading is distributed. *Answer.* A systematic list with measurements, not a single guess.

**Attack: "MFU is only 25%.".** *Situation.* Measured MFU is 25%. *Question.* What do you do? *Reasoning.* Find where the time goes. Small matrix multiplications that underuse the tensor cores call for a larger micro-batch or a different partition. Memory-bound kernels call for fusion or lower precision. Dominant communication calls for less communication or better placement. A large pipeline bubble calls for more micro-batches or interleaving. Data stalls call for fixing the input pipeline. *Answer.* A single utilization number does not identify the cause; a step-time breakdown does.

**Attack: "Loss becomes NaN at step 20k.".** *Situation.* The loss turns into NaN at step 20,000. *Question.* What do you do? *Reasoning.* Load a checkpoint shortly before, replay with extra instrumentation, and find the first tensor that becomes NaN or infinite. Check the learning-rate schedule, gradient norms, activation maxima, optimizer moments, the data batch, masking, custom kernels and hardware errors. If the NaN reproduces on the same data on different hardware, the cause is numerical, data or software; if it follows one rank's hardware, suspect the hardware or a nondeterministic kernel. *Answer.* Locate the first bad tensor and separate data, numerics and hardware; this is much stronger than simply lowering the learning rate.

**Attack: "One batch causes a huge loss spike.".** *Situation.* A single batch produces a large spike. *Question.* What do you do? *Reasoning.* Inspect the source, shard and sample identifiers of that batch. It may be legitimately difficult data or malformed, corrupt content. If the gradient norm stays reasonable and the loss recovers, no intervention may be needed. *Answer.* Quarantine and investigate only if it triggers lasting instability; dropping every hard batch automatically would bias the training data.

**Attack: "Would you skip bad batches?".** *Situation.* Someone proposes skipping all high-loss batches. *Question.* Agree? *Reasoning.* High loss is not the same as invalid data: skipping valid hard examples systematically removes valuable data, such as difficult mathematics. If numerical outliers cause instability, clipping, robust preprocessing or controlled filtering are better tools. *Answer.* Skip only batches shown to be invalid or corrupt.

**Attack: "Should we restart from before a loss spike?".** *Situation.* After a spike. *Question.* Rewind or continue? *Reasoning.* If the weights and optimizer recover by themselves, rewinding wastes work. If the spike causes lasting divergence, rewind, but only after fixing the cause, or the same data will reproduce it. If the cause was transient hardware corruption, replacing the hardware may be enough. *Answer.* Diagnose first; the decision follows from the cause.

**Attack: "Why not train everything in BF16?".** *Situation.* A proposal to drop FP32 entirely. *Question.* Why keep FP32 anywhere? *Reasoning.* BF16 has only 7 stored mantissa bits. Its exponent range avoids overflow better than FP16, but accumulating optimizer moments, reductions and some statistics in BF16 loses small updates to rounding, as computed in the case on optimizer moments. *Answer.* Mixed precision keeps FP32 where accumulation accuracy matters.

**Attack: "Why not FP32 everywhere?".** *Situation.* The opposite proposal. *Question.* Why not? *Reasoning.* FP32 doubles the memory of weights and activations compared with BF16, doubles the bytes communicated, and runs at a fraction of the tensor-core throughput, which shrinks the batch and lengthens the run. BF16 is precise enough for most matrix products and has FP32's exponent range. *Answer.* Mixed BF16/FP32 is far more efficient at no loss of quality.

**Attack: "Would FP8 always be better?".** *Situation.* FP8 hardware is available. *Question.* Always use it? *Reasoning.* FP8 raises throughput and lowers memory traffic, but its scaling factors add overhead and its tiny range and precision can hurt convergence; some operations must stay in higher precision. *Answer.* No; validate it against BF16 on smaller-scale replicas before committing a frontier run.

**Attack: "Why activation checkpoint if recomputation increases FLOPs?".** *Situation.* Recomputing activations costs roughly an extra forward pass, about a third more compute. *Question.* Why do it? *Reasoning.* Without it, memory may force a tiny micro-batch or not fit at all. If recomputation allows a micro-batch four times larger whose kernels are much more efficient, end-to-end throughput can rise despite the extra work. *Answer.* It converts cheap compute into scarce memory; judge it by tokens per second at fixed training semantics.

**Attack: "Why not checkpoint every layer and every tensor?".** *Situation.* Maximal activation recomputation. *Question.* Why not always? *Reasoning.* Recomputation overhead grows with the amount recomputed. Some tensors are expensive to recompute and cheap to store (the outputs of large matrix multiplications), others the reverse (attention scores). *Answer.* Selective recomputation, keeping the first kind and recomputing the second, beats blanket policies; measure the granularity.

**Attack: "Training loss looks fine but model quality is bad.".** *Situation.* The loss curve looks normal, but evaluations disappoint. *Question.* What could be wrong? *Reasoning.* A wrong data mixture, a mismatch between benchmarks and training data, tokenizer problems, too little high-quality data, contaminated validation data that made the loss look good, incorrect task formatting in the evaluations, an architecture deficiency, or optimization choices invisible in the aggregate loss. *Answer.* Language-modelling loss is necessary but not sufficient; use several validation suites and per-domain losses.

**Attack: "How do you change data mixture mid-run safely?".** *Situation.* The mixture must change during the run. *Question.* How? *Reasoning.* An abrupt change shifts the data distribution in one step and can cause a loss jump. Versioning the new mixture, ramping to it over some thousands of steps, monitoring per-source losses and gradient norms, and recording the exact token boundary keep the run reproducible and the effect attributable. *Answer.* Version, ramp, monitor and document.

**Attack: "Can we resume with different GPU count?".** *Situation.* After a failure, only 3,072 of 4,096 GPUs are available. *Question.* Can the run resume? *Reasoning.* It can if the checkpoint format can be resharded and the batch and parallelism are adjusted carefully: changing DP changes the mapping of samples and random states to ranks; changing TP or PP requires resharding tensors; changing the global batch may require learning-rate adjustments. Keeping TP 8 and PP 8 with DP 48, and more accumulation steps to preserve the batch, is the least disruptive option. *Answer.* Possible, but not a trivial restart; design the checkpoint format for it in advance.

**Attack: "One availability zone fails.".** *Situation.* The job spans several zones and one fails. *Question.* What happens? *Reasoning.* Hundreds or thousands of ranks disappear at once, and a tightly synchronous job stops. The scheduler must reallocate healthy nodes and restart from the checkpoint. Spanning zones in one synchronous job is questionable in the first place, because inter-zone latency and bandwidth slow every step. *Answer.* Restart from the checkpoint; treat fault domains as part of the cluster topology design.

**Attack: "Why not replicate training state for fault tolerance?".** *Situation.* A proposal to keep a live replica of all training state. *Question.* Why not? *Reasoning.* Replicating every model and optimizer shard nearly doubles memory and communication, a permanent cost to avoid a loss of a few minutes per failure. *Answer.* Checkpoint and restart is cheaper for training, with redundancy kept in storage (or, as in-memory peer checkpoints, in a neighbour's host memory). Serving is different: there, live replicas are needed for availability.

**Attack: "Should checkpoint interval be fixed?".** *Situation.* A fixed 20-minute interval. *Question.* Should it adapt? *Reasoning.* Young's rule says the interval should follow the failure rate, which changes: higher during unstable early training or infrastructure incidents, lower in stable periods. Before planned risky transitions, an extra checkpoint costs little and protects much. *Answer.* It can be adaptive; a regular schedule plus event-triggered checkpoints is a good compromise for operational simplicity.

**Attack: "How would you test 100B code before the real run?".** *Situation.* The code has never run at full scale. *Question.* How do you test it? *Reasoning.* Bottom-up: unit-test the layers; compare gradients with a reference implementation; test mixed precision; test TP on one server; test PP across servers; test DP synchronization; test checkpoint and resume, including data resumption; run a long soak test at smaller scale; run a scaling sweep; inject node failures. *Answer.* Only after all of these pass, allocate the full cluster; this is the correct engineering progression.

### Operations, monitoring and summary

**Slurm + torchrun architecture.** *Situation.* A managed cluster runs Slurm. *Question.* How do Slurm and torchrun divide the work? *Reasoning.* Slurm allocates nodes and GPUs and launches one entry process per node; torchrun (or a framework launcher) then spawns one process per GPU, and the processes initialize `torch.distributed` and NCCL. *Answer.* Slurm handles cluster resources; torchrun handles PyTorch's distributed process topology. They solve different layers of the problem.

**Topology-aware rank assignment.** *Situation.* Ranks are assigned to hardware arbitrarily. *Question.* Does it matter? *Reasoning.* Tensor-parallel ranks communicate inside every layer and should sit on the same NVLink or NVSwitch domain; pipeline neighbours exchange activations and need good links; data-parallel groups communicate once per step and can span the wider fabric. A TP group split across two servers sends its per-layer traffic over a link several times slower. *Answer.* Yes: the same code can run much faster or slower depending on the rank mapping.

**Continue with scientific monitoring.** *Situation.* The interviewer asks how the candidate would supervise the run. *Question.* What is the scientist's part? *Reasoning.* A good answer sounds like this: "I would compare training and per-domain validation loss against the scaling curves from smaller runs, monitor gradient and update norms, and run periodic downstream evaluations. If the loss diverges or departs from the scaling prediction, I would find out whether the cause is numerical, data-related, optimization-related or infrastructure-related, rather than simply restarting with a lower learning rate." *Answer.* Monitoring is hypothesis testing against the predicted curve.

**What a weak answer sounds like.** *Situation.* A candidate says: "I would use FSDP with mixed precision on 4096 GPUs and save checkpoints." *Question.* What is missing? *Reasoning.* It answers none of the questions that define the design: why 4,096 GPUs, what the training compute is, which parallel groups, what batch, what dominates memory, how the pipeline is filled, how the optimizer state is sharded, what the data rate is, how failures are survived, how long the run takes, and how correct convergence is checked. *Answer.* Framework names are not an architecture; numbers and reasons are.

**The most important pretraining equations.** *Situation.* A quick sanity check of a design. *Question.* Which equations? *Reasoning.* Training compute:

```math
F_{\text{train}} \approx6\mathrm{PT}
```

Global batch, from micro-batch $b$, data-parallel degree and accumulation steps $G$:

```math
B_{\text{global}} = b\times \mathrm{DP}\times G
```

Tokens per step, with sequence length $S$:

```math
T_{\text{step}} = B_{\text{global}}S
```

Number of steps:

```math
N_{\text{steps}} = \frac{T_{\text{total}}} {T_{\text{step}}}
```

Parallel world size, including context parallelism:

```math
N_{\text{GPU}} = \mathrm{DP}\times \mathrm{TP}\times \mathrm{PP}\times \mathrm{CP}
```

Pipeline efficiency with $m$ micro-batches and $p$ stages:

```math
\eta_{\text{pipe}} \approx \frac{m}{m+p-1}
```

For the reference design: $1.2\times10^{24}$ operations; $1\times64\times32=2{,}048$ sequences; 16.8 million tokens per step; 119,000 steps; $64\times8\times8\times1=4{,}096$ GPUs; pipeline efficiency $`32/39=82\%`$. *Answer.* These six equations check a surprising amount of a pretraining design.

**The core memory equations.** *Situation.* A memory budget. *Question.* What terms does it have? *Reasoning.* Weights take $P$ times the bytes per weight,

```math
M_W = P\times b_W
```

the training state adds gradients and optimizer moments,

```math
M_{\text{train state}} \approx P\times ( b_W+b_G+b_m+b_v+\ldots )
```

(2 + 2 + 4 + 4 + 4 = 16 bytes per parameter for mixed-precision Adam with FP32 master weights), and activations grow with the micro-batch, sequence length, width and depth,

```math
M_A \propto b_{\text{micro}} S H L
```

up to constants that depend on the architecture and on recomputation. *Answer.* After applying the chosen sharding, each device must hold

```math
M_{\text{local}} = M_{\text{parameters}} + M_{\text{gradients}} + M_{\text{optimizer}} + M_{\text{activations}} + M_{\text{buffers}},
```

with headroom to spare.

**The core scientific question.** *Situation.* Any optimization of the training system. *Question.* What must be asked every time? *Reasoning.* Performance changes are valid only if the computation stays the same: gradient accumulation must keep the correct normalization; sharding must keep the exact global gradient; mixed precision must not materially change convergence; packing must keep labels and masks correct; a restart must restore the optimizer and data state. *Answer.* At every optimization change, ask:

**Does this preserve the intended training algorithm?**

## Fundamentals and follow-up

### Pretraining data budgets

**Fundamentals.** A run needs one trillion token visits and has 250 billion unique tokens, all used equally often. What is the average reuse count?

**Follow-up.** Validation loss drops rapidly after a data mixture change. How do you check that the change generalizes and excludes contamination?

### Worked solutions

**Fundamentals.** It is $10^{12}/(250\cdot10^9)=4$ visits per token. This count assumes uniform reuse.

**Follow-up.** Use held-out benchmarks with provenance, time cutoffs and overlap checks against training corpora. Compare candidate and baseline at matched compute and tokenizer conventions. Report both the overall loss and per-domain values. Audit duplicates and near-duplicates and inspect whether the measured gain is concentrated in evaluation sets related to the new data.

## Further reading

Jared Kaplan et al., "Scaling laws for neural language models" (2020); Jordan Hoffmann et al., "Training compute-optimal large language models" (2022). Llama Team, "The Llama 3 herd of models" (2024), and the DeepSeek-V3 technical report (2024), describe frontier pretraining systems including data, parallelism and reliability. Guilherme Penedo et al., "The FineWeb datasets" (2024); Jack Rae et al., "Scaling language models: methods, analysis and insights from training Gopher" (2021), for data filters; Katherine Lee et al., "Deduplicating training data makes language models better" (ACL 2022). Sang Michael Xie et al., "DoReMi" (NeurIPS 2023). Greg Yang et al., "Tensor Programs V: tuning large neural networks via zero-shot hyperparameter transfer" (2022). Sam McCandlish et al., "An empirical model of large-batch training" (2018). Chapters 12, 40–43 and 75 provide the foundations used here.

*Added for the theory sections (November 2026):* Sardana et al., "Beyond Chinchilla-optimal: accounting for inference in language model scaling laws" (2023, arXiv:2401.00448); Besiroglu et al., "Chinchilla scaling: a replication attempt" (2024, arXiv:2404.10102); Muennighoff et al., "Scaling data-constrained language models" (NeurIPS 2023, arXiv:2305.16264); Xie et al., "DoReMi" (2023, arXiv:2305.10429); Ye et al., "Data mixing laws" (2024, arXiv:2403.16952); Liu et al., "RegMix" (2024, arXiv:2407.01492); Penedo et al., "The FineWeb datasets" (2024, arXiv:2406.17557); Li et al., "DataComp-LM" (2024, arXiv:2406.11794); Team OLMo, "2 OLMo 2 Furious" (2024, arXiv:2501.00656); Grattafiori et al., "The Llama 3 herd of models" (2024, arXiv:2407.21783); Jiang et al., "MegaScale" (NSDI 2024, arXiv:2402.15627); DeepSeek-AI, "DeepSeek-V3 technical report" (2024, arXiv:2412.19437); Wan et al., "ByteCheckpoint" (2024, arXiv:2407.20143); Lian et al., "Universal checkpointing" (2024, arXiv:2406.18820); Wang et al., "GEMINI: fast failure recovery in distributed training with in-memory checkpoints" (SOSP 2023); Kokolis et al., "Revisiting reliability in large-scale machine learning research clusters" (2024, arXiv:2410.21680).

**Primary course material (Appendix E).** [D02: Machine Learning Systems, Volume II: Scaling Machine Learning Systems (preview)](source:D02); [D04: CMU 10-414/714 Deep Learning Systems: Algorithms and Implementation, Fall 2026 slides](source:D04); [D05: MIT 6.5940 TinyML and Efficient Deep Learning Computing, Fall 2024 slides](source:D05); [D10: Large-model training systems](source:D10).

*Added in December 2026.* Read as abstracts and search extracts: Hu et al., [MiniCPM](https://arxiv.org/abs/2404.06395) (2024), for the warmup–stable–decay schedule; Liu et al., [Muon is scalable for LLM training](https://arxiv.org/abs/2502.16982) (2025); DeepSeek-AI, [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437) (2024). Named as standard references for the derivations: McCandlish et al., [An empirical model of large-batch training](https://arxiv.org/abs/1812.06162) (2018), for the gradient noise scale; Yang et al., [Tensor Programs V: tuning large neural networks via zero-shot hyperparameter transfer](https://arxiv.org/abs/2203.03466) (2022), for μP; Broder, "On the resemblance and containment of documents" (1997), for MinHash; Keller Jordan's 2024 description of Muon (blog post).
