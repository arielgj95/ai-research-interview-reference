# Pretraining system design

A training plan specifies a model, a dataset and a token target. Those numbers do not say how many days the run will take. The input pipeline may leave devices idle. Long batches may cost more than short ones. Checkpoints, evaluation and restarts can take time without advancing the training run.

Begin by separating the work the model needs from the progress the cluster can deliver. Then account for the hardware, data and recovery plan that make a measured token rate credible.

## Planning the run

Start from the objective and the budget, not from architecture dimensions. The objective is a base model with certain capabilities (general knowledge, code, reasoning, languages, long context) to be post-trained (Chapter 91) and served (Chapter 89). The budget is accelerator time. The training compute of a dense transformer is approximately

```math
C\approx6PT
```

floating-point operations for $P$ parameters and $T$ training tokens (Chapter 12), plus an attention term that matters at long contexts. For $P=10^{11}$ and $T=2\times10^{12}$, $C=1.2\times10^{24}$. An accelerator with $989\times10^{12}$ dense BF16 FLOP/s at 40% model FLOPs utilization delivers $4\times10^{14}$, so the run needs $3\times10^9$ accelerator-seconds, about 830,000 accelerator-hours: 8.5 days on 4,096 accelerators at perfect availability, and more like 10 days with realistic goodput (time lost to failures, restarts and checkpointing, Chapter 75).

**How to split compute between parameters and tokens.** Scaling laws (Kaplan et al., 2020; Hoffmann et al., 2022) describe the loss as a function of $P$ and $T$; the compute-optimal allocation of the Chinchilla analysis grows both in proportion, about 20 tokens per parameter, so $10^{24}$ FLOPs is compute-optimal at roughly $P\approx9\times10^{10}$ and $T\approx1.8\times10^{12}$. Compute-optimal is not cost-optimal for deployment: a model that will serve trillions of tokens is cheaper to run if smaller, so production models are often trained far beyond 20 tokens per parameter (smaller models on many more tokens), accepting more training compute for lower inference cost. Data availability is the other constraint: high-quality unique tokens are limited, and repeating data beyond a few epochs yields diminishing returns, which motivates better filtering, synthetic data, and multimodal and code sources.

**Model shape.** A standard transformer layer with model width $d$ and a feed-forward expansion of four has about $12d^2$ parameters (attention $4d^2$, feed-forward $8d^2$), so $P\approx12Ld^2$ plus embeddings; 80 layers of width 10,240 give about $10^{11}$. Shape choices have operational consequences: width should divide evenly by the tensor-parallel degree and match accelerator tile sizes; depth determines pipeline stage balance; the number of key–value heads (grouped-query attention) sets the inference KV-cache size (Chapter 89); vocabulary size affects embedding memory and tokenization efficiency. Architecture variants (mixture of experts, Chapter 20) change the compute-per-token and memory relationship and the parallel layout.

**Pilots and scaling curves.** Before committing the full budget, train a ladder of smaller models (for example from 100 million to 10 billion parameters) on the same data and recipe, fit scaling curves, and check that the full run's predicted loss is on the curve. Pilots also tune hyperparameters that transfer (with parameterizations such as μP designed so that learning rates transfer across width), validate the data mixture, and expose instabilities at smaller cost.

## Compute beyond $6PT$, and training for inference

### The attention term

The estimate $C\approx6PT$ counts the matrix multiplications whose weights are the parameters: each parameter takes part in one multiply–add per token in the forward pass and two in the backward pass. Attention adds work whose operands are activations, not parameters. In one layer, for one query token attending to $s$ keys of total width $d$ (heads times head dimension), the scores $QK^\top$ cost $2sd$ operations and the weighted sum of values another $2sd$. With causal masking a token attends on average to half the sequence, and kernels that skip masked tiles do only that work, so the forward cost is about $2sd$ per layer and the training cost, forward and backward, about $6sd$. Per training token, then,

```math
C_{\text{token}}\approx6P+6Lsd,\qquad \frac{6Lsd}{6P}\approx\frac{s}{12d}\ \ \text{when}\ P\approx12Ld^2 .
```

The ratio grows linearly with context and falls with width. For the 80-layer, 10,240-wide model of this chapter, attention adds 6.7% at 8,192 tokens, 27% at 32,768 and 107% at 131,072: a long-context phase at 128,000 tokens costs about twice per token what $6PT$ predicts. For an 8-billion-parameter model of width 4,096 the additions are 13%, 54% and 215%, which is why long-context extension of small models is so expensive per token and why it is done on a small fraction of the tokens. MFU computed with $6P$ alone understates the hardware's work in this phase, and a planned budget that ignores the term is wrong by up to a factor of three.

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

The compute-optimal allocation minimizes the loss for a training budget. A model that will be served for a long time is better chosen by minimizing the cost of reaching a target quality over its life. Let the loss follow the parametric law $L(N,D)=E+AN^{-\alpha}+BD^{-\beta}$ fitted in ML Chapter 12, let a deployed model of $N$ parameters spend about $2N$ FLOPs per generated or processed token, and let it handle $T_{\text{inf}}$ tokens in its lifetime. For a target loss $\ell^\ast$, every $N$ large enough has a unique token count that reaches it,

```math
D(N)=\Big(\frac{B}{\ell^\ast-E-AN^{-\alpha}}\Big)^{1/\beta},
```

and the inference-aware choice minimizes $6N\thinspace D(N)+2N\thinspace T_{\text{inf}}$ over $N$ (Sardana et al., 2023, make this argument with the Chinchilla law and conclude that models expecting large inference demand should be smaller and trained longer). The structure of the answer is visible without computation: $D(N)$ grows without bound as $N$ approaches the size at which $AN^{-\alpha}$ alone uses up the loss budget, so the optimum is interior; and the inference term pushes it toward smaller $N$ as $T_{\text{inf}}$ grows, buying the lost quality back with more training tokens.

The laboratory uses Hoffmann et al.'s published fit ($E=1.69$, $A=406.4$, $B=410.7$, $\alpha=0.34$, $\beta=0.28$). One caution comes first. With these coefficients the compute-optimal point for $1.2\times10^{24}$ FLOPs is $N=4.5\times10^{10}$ and $D=4.5\times10^{12}$, about 100 tokens per parameter, not the 20 quoted earlier in this chapter: the 20 comes from Hoffmann et al.'s other two estimation methods, and a replication (Besiroglu et al., 2024) reports that the parametric fit is inconsistent with them and fits the underlying data poorly. Fitted constants therefore move the answer by large factors; what transfers is the method, and the plan should re-fit the law on the organization's own ladder of pilot runs, with its uncertainty (ML Chapter 12).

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

Holding the loss fixed at the compute-optimal model's 1.9051, a lifetime of $10^{12}$ inference tokens barely moves the optimum (122.6 tokens per parameter, 0.4% saving). At $10^{13}$ tokens the best model has $2.7\times10^{10}$ parameters trained on $8.2\times10^{12}$ tokens (302.5 per parameter), and the total cost is 11.3% below that of the compute-optimal model; at $10^{14}$ tokens it has $1.5\times10^{10}$ parameters trained on $2.5\times10^{13}$ tokens (1,676 per parameter) and the saving is 49.8%. Two practical limits cap this argument. The extra tokens must exist: the optimum at $10^{14}$ inference tokens asks for 25 trillion training tokens, which brings in the repetition problem of the next section. And the law is extrapolated far from where it was fitted, at hundreds of tokens per parameter, so the plan needs pilot runs in that regime.

## The data pipeline

Data quality and composition are the largest determinants of model quality after scale, and the data pipeline is a large distributed system in its own right (Figure 90.1).

![Figure 90.1. A pretraining data pipeline. Each stage is versioned and auditable; deduplication and decontamination run at corpus scale; the mixture and tokenization produce deterministic, checksummed shards that the training input pipeline streams.](../diagrams/sd-pretraining-data.pdf)

**Sources.** Web crawls (Common Crawl and proprietary crawls, Chapter 71), books, scientific articles, code repositories, curated reference sources, conversational and question-answering data, multilingual sources, and increasingly synthetic data generated by earlier models. Each source has a provenance record: where it came from, when, under what terms, and whether opt-outs (robots.txt directives, removal requests) were honoured.

**Extraction.** HTML must be converted to text, removing navigation, boilerplate and advertising while keeping content structure; extraction quality strongly affects downstream quality. PDFs and scanned documents need layout-aware extraction and OCR. Code is extracted with repository structure and licences.

**Language identification and quality filtering.** Documents are tagged by language; heuristic filters remove pages with too little text, too many symbols, repeated lines, or excessive boilerplate (as in the Gopher and C4 rules); model-based quality classifiers score documents by similarity to high-quality references or by an educational-value rating produced by a strong model (as in FineWeb-Edu), and the threshold trades quality against quantity; perplexity filters using a small reference model remove gibberish. **Safety and privacy filters** remove content such as sexual material involving minors (with hash matching against known content), and redact or remove personal data such as email addresses and phone numbers. Every filter is evaluated by training small models with and without it, because intuitive filters sometimes remove useful data.

**Deduplication.** Web data contains massive duplication: mirrors, templates, syndicated content, boilerplate repeated across pages. Duplicates waste compute, raise memorization of repeated text (a privacy and copyright risk), and can harm quality. Exact deduplication uses hashes of documents or of normalized lines and paragraphs; near-duplicate deduplication uses MinHash with locality-sensitive hashing over shingles (Chapter 71), run across the whole corpus with distributed join and connected-components computations, keeping one representative per cluster. Deduplication at the substring level (suffix arrays) removes long repeated spans.

**Contamination control.** Evaluation benchmarks leak into web crawls, and a model trained on a benchmark's test set reports inflated scores. Decontamination searches the corpus for $n$-gram overlaps (for example 13-grams) with every evaluation set and removes or flags matching documents, maintained as new benchmarks appear. It cannot be perfect (paraphrases and translations evade $n$-gram matching), so evaluation also uses held-out, private and newly created test sets (Chapter 95).

**Mixtures.** The training stream mixes sources in chosen proportions, and sampling in proportion to raw size is rarely best: web text would dominate, while code, mathematics, books and low-resource languages would be underrepresented. Mixture weights are chosen by small-scale ablations or by optimization methods that learn weights from proxy models (DoReMi), with **temperature sampling** across languages (sampling proportional to $n_i^{\alpha}$ with $\alpha<1$) to upweight small languages. Mixtures affect the number of **epochs** over each source: upweighting a small high-quality source means repeating it, which is useful up to a few epochs and harmful beyond. Mixtures often change during training: an **annealing** phase near the end, at low learning rate, upweights the highest-quality data and domain data (mathematics, code, instruction-like text), which improves benchmarks substantially.

**Tokenization.** The tokenizer is part of the model: it determines sequence lengths (and therefore compute per document), the treatment of numbers, code and whitespace, and the efficiency across languages, since a tokenizer trained mostly on English splits other scripts into many more tokens. Byte-level BPE or unigram tokenizers with vocabularies of 100,000–250,000 tokens are typical. The tokenizer is trained on a sample of the mixture and fixed before training, because changing it requires retraining.

**Packing and sharding.** Tokenized documents are concatenated and cut into fixed-length training sequences (packing), with end-of-document tokens and, ideally, attention masks that prevent attending across document boundaries (Chapter 18), which avoids cross-document contamination of context. Sequences are written to shards in a compact binary format with checksums, together with an index, so that the input pipeline can stream them and resume deterministically. **Dataset versioning** records every stage's code, parameters and outputs, so that a model can be traced to its data and a problem found in data can be traced to the models it affected.

### Practice with causal attention and compute accounting

Let $S$ be the sequence length and $d$ the total query head width, summed over all heads. Count a multiply and add as two operations. With full attention, the $S^2$ query-key pairs each need about $2d$ operations for their dot products, and applying the attention weights to the values needs about another $2d$ per pair. This gives $4S^2d$ operations in the forward pass for those two products. In causal attention, only $S(S+1)/2$ pairs are visible, counting the diagonal. A kernel that skips all invisible pairs would use about $2S(S+1)d$ operations for the same products. A dense implementation can still perform masked work. Tiled kernels often execute some of it at block boundaries. State which count you are estimating and keep projection, softmax and backward costs separate.

As a check, for four tokens, full attention has 16 pairs and causal attention has $1+2+3+4=10$. The ideal causal count for these two products is $10/16$ of the full count. That arithmetic ratio is not a hardware speedup prediction. Time the actual kernel and include memory traffic when planning a training run.

## Repeated data and the mixture as an allocation problem

When the token budget exceeds the supply of good unique tokens, the mixture decides how often each source is repeated, and the value of a repeated token is less than that of a fresh one. Muennighoff et al. (2023) trained hundreds of models on repeated data and fitted a simple form for the **effective data** of $U$ unique tokens seen for $1+R$ epochs:

```math
D'=U+U\thinspace R^\ast\big(1-e^{-R/R^\ast}\big),
```

with a fitted constant $R^\ast\approx15.4$. The form follows from one assumption: the $k$-th repetition of the data is worth a fraction $(1-1/R^\ast)^k\approx e^{-k/R^\ast}$ of a fresh epoch, so that the value of $R$ repetitions is a geometric sum, $U\sum_{k=1}^R e^{-k/R^\ast}\approx U\int_0^R e^{-x/R^\ast}dx=UR^\ast(1-e^{-R/R^\ast})$. Three consequences follow. The first few repetitions are nearly free: four epochs are worth 3.73 fresh ones, and the fourth is worth 82% of a fresh epoch. Value saturates: forty epochs are worth 15.2, and the fortieth adds 8%. And there is a ceiling, $U(1+R^\ast)$, beyond which no amount of repetition helps. The constants are empirical and were fitted on models up to about 9 billion parameters with web text; the constant may differ by source and by model scale, so $R^\ast$ is a parameter to measure per source, not a law of nature.

**The mixture as concave allocation.** Give each source $i$ a value per effective token $q_i$ (a stand-in for what proxy runs measure: the effect of a source's tokens on the target evaluations) and $U_i$ unique tokens, and divide a budget of $T$ tokens as $T_i=p_iT$. Maximizing $`\sum_iq_iD'_i(T_i)`$ subject to $\sum_iT_i=T$ is a concave problem, because each $`D'_i`$ is concave. Its Karush–Kuhn–Tucker conditions equalize the marginal value of a token across the sources that are used: the first epoch of source $i$ is worth $q_i$ per token, and a token in its $(1+R)$-th epoch is worth $q_ie^{-R/R^\ast}$, so at the optimum every used source has $q_ie^{-R_i/R^\ast}=\lambda$, that is

```math
T_i=U_i\big(1+R^\ast\ln(q_i/\lambda)\big)\quad\text{for}\ q_i>\lambda,
```

and sources with $q_i\le\lambda$ get only as much as their first epoch is worth at the margin (none, if the multiplier exceeds their value). This is water-filling: $\lambda$ is lowered until the budget is spent. **Temperature sampling** ($p_i\propto U_i^{\alpha}$ with $\alpha<1$) is a heuristic that moves toward small sources without knowing their value; DoReMi (Xie et al., 2023), mixing laws (Ye et al., 2024) and RegMix (Liu et al., 2024) estimate the effect of the proportions from small proxy runs instead.

**Laboratory.** Five sources with assumed unique tokens and values, and a budget of 4 trillion tokens (twice the web supply). The point of the exercise is the shape of the answer, not the assumed $q_i$.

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

Sampling in proportion to size repeats every source 1.4 times and scores 4.296 (trillions of value-weighted effective tokens); temperature 0.5 scores 4.642 by repeating the small sources two to six times. The unconstrained optimum scores 5.359 and is degenerate: it drops the web and the multilingual data entirely and repeats code 8 times, books 7 and mathematics 11.4. Nothing in the model is wrong arithmetically; the model is wrong as a description of training, because it assumes that the value of a source does not depend on what else is in the mixture. A model trained without web text loses breadth that no number of mathematics epochs restores. Production mixtures therefore impose floors and epoch caps and verify the result with proxy runs: with at most four epochs per source, the optimum keeps half the budget on the web, repeats code, books and mathematics four times each, and scores 4.999. Multilingual data, valued below the web here, is dropped by both optima, which shows the other use of floors: coverage commitments (languages, domains) are constraints, not values to be traded at the margin.

## Training configuration

**Batch size** is specified in tokens: the global batch of, say, 4–16 million tokens per optimizer step is chosen near the **critical batch size**, beyond which larger batches give diminishing reductions in steps (McCandlish et al., 2018); since the critical batch grows as the loss falls, runs often **ramp** the batch size up during training. With 2 trillion tokens and a 8-million-token batch, the run takes 250,000 optimizer steps. The batch decomposes as global batch = micro-batch × sequence length × gradient-accumulation steps × data-parallel degree, which ties it to the parallel layout.

**Learning-rate schedule.** A warmup of a few thousand steps followed by cosine decay to a small fraction of the peak, or a **warmup–stable–decay** schedule (constant learning rate for most of training, then a short decay phase, which allows continuing training from the stable phase and coincides naturally with an annealing data mixture). Peak learning rates are transferred from pilots. **AdamW** with weight decay and gradient clipping at a global norm of about 1 is the standard optimizer; its state (two moments) plus FP32 master weights dominates memory (Chapter 40).

**Precision.** BF16 matrix multiplications with FP32 master weights, optimizer states and reductions; FP8 matrix multiplications with per-tensor or block scaling on hardware that supports them, which raises throughput substantially and requires careful scaling management and monitoring (Chapter 40).

**Stability.** Large runs experience loss spikes and divergences. Architectural choices reduce them (pre-normalization with RMSNorm, QK-normalization or logit soft-capping in attention, careful initialization, removing biases), and the training system monitors, every step, the loss, the gradient norm (global and per layer), the update-to-weight ratio, activation and attention-logit statistics, and the fraction of non-finite values. A spike is handled by automatic or human intervention: skip the offending batches, rewind to a checkpoint before the spike, lower the learning rate temporarily, or tighten clipping. Per-batch **data tracing**, recording which documents were in each batch, makes it possible to inspect the data responsible for a spike.

## The parallel layout

For a dense 100-billion-parameter model on 4,096 accelerators in servers of 8 with NVLink, a typical layout is tensor parallelism of 8 within each server, pipeline parallelism of 4 to 8 across servers, and data parallelism of 64 to 128 across pipeline replicas, with the optimizer state sharded over the data-parallel group (ZeRO stage 1) or a hybrid sharding scheme (Chapter 75). The reasoning: tensor parallelism communicates inside every layer, so fast intra-node links are preferred when the model and topology permit; cross-node TP requires measuring its extra communication and local-kernel trade-offs; pipeline parallelism needs only point-to-point activation transfers and tolerates the slower network, but its bubble requires many micro-batches per step; data parallelism communicates gradients once per step and overlaps them with the backward pass. Full parameter sharding (ZeRO-3) across all 4,096 accelerators would put per-layer all-gathers on the inter-server network for every micro-batch. **Context parallelism** is added for long-context training phases (for example, extending from 8,000 to 128,000 tokens), where activations of one sequence exceed a device's memory; at 8,000 tokens it is usually unnecessary.

The layout is **validated** before the run: per-device memory at the chosen micro-batch with activation checkpointing settings, step-time decomposition at increasing scales (a **strong-scaling test** at fixed global batch and a **weak-scaling test** at fixed per-device batch), numerical equivalence of the parallel implementation with a reference on a small model, and MFU at full scale. Topology-aware placement keeps each pipeline stage's data-parallel group under as few network switches as possible.

## Input pipeline and deterministic resumption

At trillion-token scale, the concept of an epoch loses meaning; the data stream is a deterministic sequence of samples drawn from the mixture by a seeded procedure. Determinism matters for resumption: after a failure, the run must continue from exactly the next sample, without repeating or skipping data, which requires the data loader's state (positions in each source, the random state of the mixture sampler) to be saved in every checkpoint. A practical design defines a global sample index, maps it deterministically to (source, shard, offset) through seeded permutations, and assigns sample indices to data-parallel ranks by a fixed rule, so that, for a constant global batch, resuming from completed step $s$ starts at sample index $s\times\text{batch}$. The original laboratory checks that fixed-batch special case; the changing-batch recovery example below persists the cumulative cursor instead. Changing the number of data-parallel ranks after a restart must preserve the global order. Preprocessing and tokenization happen offline so that the online loader only reads, which keeps CPU requirements modest; data is staged from object storage to fast local or distributed file systems ahead of use, with checksums verified on read.

## Checkpointing and failures

Checkpoints contain the model weights, optimizer states, learning-rate schedule position, data-loader state and random states. For a 100-billion-parameter model, weights in BF16 take 200 GB and the FP32 master weights and Adam moments 1.2 TB, so a full checkpoint is about 1.4 TB, written in parallel by all ranks as sharded files to a distributed file system or object storage. **Asynchronous checkpointing** copies state to host memory and writes in the background, making the training-visible cost seconds rather than minutes; the interval follows the Young–Daly rule $\sqrt{2\delta M}$ with the measured failure rate (Chapter 75). Checkpoints are **published atomically** (a manifest written last, after all shards are verified) so that a crash during writing never leaves a corrupt "latest" checkpoint, and validated by loading and computing the loss on a fixed batch. Retention keeps recent checkpoints for rewinding and a sparse set of older ones for evaluation and analysis.

**Failures** at the scale of thousands of accelerators occur several times a day (Chapter 75 cites about one interruption every three hours on 16,384 GPUs). The platform detects failures quickly (collective timeouts, health checks, per-rank heartbeats), identifies and excludes the faulty node, restarts from the latest checkpoint with **hot spares** replacing failed nodes, and resumes within minutes. **Stragglers** (slow devices, degraded links, thermal throttling) slow every step of a synchronous job and are detected by per-rank step-time telemetry and replaced. **Silent data corruption**, devices that compute wrong results without failing, is detected by monitoring for anomalous per-rank gradient statistics and occasional redundant computation. **Goodput**, the fraction of wall-clock time spent on useful training steps that survive, is the summary metric of the run's infrastructure.

## Goodput as the cluster grows

Chapter 75 and ML Chapter 43 derive the checkpoint interval for a given failure rate. For a pretraining system the more important question is how the failure rate and the restart time scale with the number of accelerators, because they decide whether a design that works on 1,000 GPUs works on 30,000.

**The failure rate grows linearly with the cluster.** A synchronous job stops when any of its components fails. If accelerator-hours are interrupted at a rate $r$ per GPU-hour, independently, a job on $N$ GPUs is interrupted at rate $\Lambda=Nr$. The Llama 3 report gives 419 unexpected interruptions in a 54-day period on 16,384 GPUs, so $r\approx2.0\times10^{-5}$ per GPU-hour and the job's mean time between interruptions is about 3.1 hours; at 100,000 GPUs it would be about 30 minutes. Per-GPU rates differ between fleets and fall as faulty parts are weeded out, but the linear scaling holds for any fleet.

**Goodput to first order.** Let a checkpoint block training for $\delta$ seconds every $\tau$ seconds of work, and let each interruption cost a restart time $R$ (detection, rescheduling onto healthy nodes, rendezvous, loading state) plus the work since the last checkpoint, $\tau/2$ on average. The fraction of wall-clock time doing work that survives is

```math
G(\tau)\approx1-\frac{\delta}{\tau}-\Lambda\Big(R+\frac{\tau}{2}\Big),\qquad \tau^\ast=\sqrt{2\delta/\Lambda},\qquad G(\tau^\ast)\approx1-\sqrt{2\delta\Lambda}-\Lambda R .
```

The two loss terms scale differently: the checkpoint term as $\sqrt{N}$ and the restart term linearly in $N$. As clusters grow, **restart time becomes the binding design parameter**, which is why large-run infrastructure invests in hot spare nodes, fast failure detection, pre-flight health checks that lower $r$, and checkpoints held in host memory and replicated to peers (as in Gemini, SOSP 2023), so that recovery reads state from a neighbour's memory rather than from remote storage. Asynchronous checkpointing lowers $\delta$ to the seconds needed to snapshot GPU memory to host memory; it does not lower $R$.

**Laboratory.** Three designs with assumed costs: synchronous checkpoints to remote storage (3 minutes blocked, 15 minutes to restart), asynchronous checkpoints to remote storage (10 s blocked, 15 minutes to restart) and in-memory peer copies with hot spares (2 s blocked, 3 minutes to restart), at the per-GPU interruption rate inferred from the Llama 3 report.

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

At 1,024 GPUs the three designs differ by a few points (95.0%, 98.4%, 99.4%). At 16,384 GPUs synchronous remote checkpointing keeps 73.9% of the time useful, asynchronous 87.7% and in-memory copies with fast restart 96.5%; at 100,000 GPUs the figures are 6.2%, 40.2% and 85.5%. A renewal simulation of the asynchronous design at 16,384 GPUs gives 88.4% against the first-order 87.7% (the first-order formula double-counts slightly when failures are frequent). The Llama 3 report states an effective training time above 90% on 16,384 GPUs, which is consistent with a restart time well below the 15 minutes assumed here. The model ignores correlated failures (a switch or a power domain taking out many nodes), silent data corruption, which costs more than a crash because it is found late (ML Chapter 43), and stragglers, which lower throughput without interrupting it.

### Practice stating which clock measures checkpoint spacing

A checkpoint stops training for five minutes. If scheduling starts a checkpoint every 30 minutes of wall time, each interval provides 25 minutes of training. Over 24 hours the checkpoint fraction is $5/30$, or four hours of downtime. If scheduling instead waits for 30 minutes of productive training between checkpoints, a cycle lasts 35 minutes. The checkpoint fraction is then $`5/35\approx14.3\%`$, or about 3.43 hours in a 24-hour steady-state day. These calculations assume blocking writes and a regular schedule, and ignore partial cycles at day boundaries.

To size the trade-off, also estimate how often failures occur and how much completed work you lose when restoring the latest durable checkpoint. Test an interrupted upload and verify that the loader replays the expected next example IDs. A fast restart with a stale input cursor can quietly change which examples the model sees.

### Estimate finish time from committed progress

Two training layouts have the same model and token target. A 24-hour trial gives these measurements. The rate in the first column is measured only while training is active. The last column counts tokens processed after the last recoverable checkpoint that had to be replayed.

| Layout | Tokens per active second | Active training time | Tokens replayed |
| --- | ---: | ---: | ---: |
| A | 100,000 | 20 hours | 360 million |
| B | 115,000 | 18 hours | 900 million |

Layout A processes $100{,}000\cdot20\cdot3600=7.20$ billion tokens during the trial. Subtract the 0.36 billion replayed tokens, leaving 6.84 billion tokens of progress. Layout B processes $115{,}000\cdot18\cdot3600=7.452$ billion. Subtract 0.90 billion, leaving 6.552 billion. A is slower while training but advances the run further in a day. At the observed rates, a remaining 68.4 billion tokens would take 10 days on A and about 10.44 on B.

Use committed progress from the job ledger when available, rather than estimating replay by summing restart durations. Count active seconds, downtime and replay with consistent boundaries. If the token counter already advances only after a committed update, subtracting replay a second time understates progress. Compare trials over multiple failure cycles and keep validation schedules fixed. A one-day trial is too short to establish long-run failure and repair rates.

```python
trial_a = 100_000 * 20 * 3600 - 360_000_000
trial_b = 115_000 * 18 * 3600 - 900_000_000
assert (trial_a, trial_b) == (6_840_000_000, 6_552_000_000)
assert 68_400_000_000 / trial_a == 10
```

## Monitoring and evaluation during training

Beyond loss and stability metrics, the run is evaluated continuously. **Validation loss** is computed per domain (web, code, mathematics, each language) on held-out data, since aggregate loss hides regressions in a domain whose mixture weight is small. **Benchmark evaluations** run on checkpoints at regular intervals through the evaluation platform (Chapter 95), using few-shot prompting suited to base models, tracking capabilities that emerge at different points. **Scaling-curve tracking** compares the loss trajectory with the prediction from pilots; falling above the curve signals a problem (data, hyperparameters, bugs), and falling well below it signals possible contamination or a measurement change. Specific signatures help diagnosis: a loss that drops suddenly may indicate a data-ordering effect or a duplicated shard; a loss that rises while gradient norms stay normal may indicate a data-quality shift in the current portion of the mixture; a gradual divergence of one domain's validation loss may indicate mixture exhaustion of that source.

## Long context and multimodal pretraining

**Long-context capability** is usually added in a later phase: after most training at a moderate context length (4,000–8,000 tokens), training continues on long documents at 32,000–128,000 tokens or more, with adjusted positional encodings (RoPE base frequency scaling, Chapter 17), context parallelism, and a data mixture that contains genuinely long documents (books, code repositories, long reports). Attention compute grows with the square of context length, so $6PT$ underestimates compute in this phase.

**Multimodal pretraining** adds images, audio and video. Images are encoded by a vision encoder into token sequences (or patches are fed directly), interleaved with text in documents or paired with captions; video adds a time dimension and enormous token counts, which is controlled by sampling frames and compressing visual tokens. The data pipeline must handle image–text pairs (filtered for alignment quality with models such as CLIP), interleaved web documents, and video with transcripts, all with deduplication (perceptual hashing for images, Chapter 85), safety filtering, and licensing records. The systems challenges are heterogeneous sequence lengths and compute per sample (an image may be hundreds of tokens, a video thousands), which complicates batching and pipeline balance, and the larger storage and input bandwidth of visual data. Mixtures across modalities are tuned like text mixtures.

## Governance of the run

A large run is an organizational process. Before launch, a review checks the data (provenance, filters, decontamination, mixture), the configuration (validated by pilots and scaling tests), the parallel layout, checkpointing and the evaluation plan, and records them. During the run, an on-call rotation watches dashboards and alerts; defined procedures govern interventions (skipping data, rewinding, changing the learning rate), each recorded in a run log with its reason. **Go/no-go** decisions at milestones compare progress with the scaling prediction and evaluation targets. Changes mid-run (mixture adjustments, learning-rate changes) are tested on branches where possible. At the end, the final checkpoints are evaluated, documented (data, compute, evaluations, known limitations), and handed to post-training.

## Research state, 2023–2026

The engineering of large pretraining runs is documented mainly in technical reports, read here at the level of their abstracts and summary sections. The Llama 3 report (Grattafiori et al., 2024) describes 16,384-GPU training with four-dimensional parallelism and gives the interruption statistics used above; MegaScale (Jiang et al., 2024) reports 55.2% MFU training a 175-billion-parameter model on 12,288 GPUs and a diagnosis toolchain for stragglers and failures; DeepSeek-V3 (2024) reports FP8 mixed-precision training and a pipeline schedule (DualPipe) that overlaps the all-to-all of expert parallelism with computation, for a total of 2.788 million H800 GPU-hours; ByteCheckpoint and Universal Checkpointing (2024) address saving and reloading state across changed parallel layouts. On data, FineWeb (Penedo et al., 2024) and DataComp-LM (Li et al., 2024) made web-filtering pipelines and their ablations public, OLMo 2 (2024) released a fully open recipe with mid-training annealing, and mixing laws, RegMix and DoReMi turned mixture choice into a prediction problem from proxy runs. On scaling, the replication of Chinchilla (Besiroglu et al., 2024), inference-aware allocation (Sardana et al., 2023) and data-constrained scaling (Muennighoff et al., 2023) are the three results a planner should know. Open questions include how far mixture conclusions from small proxies transfer to the full scale, how much synthetic data can substitute for unique human text, and how reliability engineering keeps goodput high as runs move past 100,000 accelerators across several data centres.

## Worked design: pretraining a 100-billion-parameter model from raw web data

*Objective and budget.* A 100-billion-parameter dense base model with strong English, code, mathematics and multilingual capability; 2 trillion training tokens (about 20 per parameter, compute-optimal for the budget); 4,096 accelerators of the H100 class; target about two weeks of wall-clock time.

*Data.* Sources: filtered web crawl (targeting about 60% of tokens), code (15%), books and long-form (8%), scientific and mathematical text (7%), multilingual web (8%), curated reference and question-answering data (2%). The pipeline extracts text, identifies language, applies heuristic and model-based quality filters (with thresholds chosen by small-model ablations), removes personal data and unsafe content, deduplicates exactly and with MinHash LSH across the full corpus, removes documents overlapping evaluation sets at the 13-gram level, and tokenizes with a 128,000-token byte-level BPE trained on the mixture. About 2.5 trillion unique tokens survive; the mixture repeats code and mathematics up to twice and samples the web once. A final annealing phase over the last 5% of tokens upweights the highest-quality sources. Shards with checksums and an index are staged to the cluster's file system.

*Configuration.* 80 layers, width 10,240, grouped-query attention with 8 KV heads, RMSNorm with pre-normalization and QK-normalization, RoPE; context 8,192 for most of training and a long-context phase at 64,000 tokens at the end; global batch ramping from 4 to 16 million tokens; AdamW with warmup–stable–decay schedule and peak learning rate transferred from pilots; BF16 with FP8 matrix multiplications after validation in pilots; gradient clipping at 1.0.

*Layout and throughput.* Tensor parallelism 8, pipeline parallelism 8 with interleaved schedule, data parallelism 64 with ZeRO-1, selective activation checkpointing. Target MFU 40%, measured in scale-up tests; compute $1.2\times10^{24}$ FLOPs, about 8.5 days at full availability, budgeted at 10–11 days.

*Reliability.* Asynchronous sharded checkpoints every 20–30 minutes (Young–Daly with the measured interruption rate), atomic manifests, hot spares, automated failure detection and restart within ten minutes, straggler detection, deterministic data resumption.

*Monitoring and evaluation.* Per-step loss, gradient norms, update ratios and activation statistics with spike alerts; per-domain validation loss; benchmark evaluations every few thousand steps on held-out and decontaminated sets; comparison with the scaling prediction; a run log of interventions.

## Implementation laboratory

The laboratory plans compute, computes mixture epochs under temperature sampling, implements a deterministic, resumable sample order, and detects loss spikes with a robust statistic.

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

The planning block reproduces the estimates: the 100-billion-parameter, 2-trillion-token run needs about 8.6 days ideal and about 10 days at 85% goodput on 4,096 accelerators, while an over-trained 7-billion-parameter model on 15 trillion tokens costs about half as much compute, and a 400-billion-parameter model on 15 trillion tokens about thirty times as much. The mixture block shows temperature sampling raising the share of small sources (and their epochs) at the expense of the web. The resumption check confirms that a stream interrupted after 1,700 samples and resumed is identical to an uninterrupted one, and that no sample repeats within a source's epoch. The spike detector finds both injected spikes at their onset using a robust statistic that is insensitive to the slow downward trend of the loss.

## Interview questions with model answers

**"How long does training a 100B model on 2T tokens take on 4,096 H100s?"** $6PT=1.2\times10^{24}$ FLOPs; at 40% MFU each GPU delivers about $4\times10^{14}$ FLOP/s, so about 8.5 days ideal and 10 days with realistic goodput.

**"How do you choose between a bigger model and more tokens?"** Compute-optimal scaling grows both (about 20 tokens per parameter in the Chinchilla analysis), but a model that will serve much traffic is cheaper to deploy if smaller and trained on more tokens; data availability caps the tokens.

**"Why deduplicate pretraining data?"** Duplicates waste compute, increase memorization of repeated text (privacy and copyright risk), and distort the effective mixture; near-duplicates require MinHash LSH at corpus scale.

**"How do you prevent benchmark contamination?"** Remove documents with long n-gram overlaps with evaluation sets, maintain the check as benchmarks are added, and rely also on private and newly created evaluation sets, since paraphrases evade n-gram matching.

**"What do you monitor during a pretraining run?"** Loss, gradient norms per layer, update-to-weight ratios, activation and logit statistics, non-finite counts, per-domain validation loss, benchmark evaluations, comparison with the scaling prediction, MFU and goodput.

**"What must a pretraining checkpoint contain?"** Weights, optimizer states, schedule position, data-loader state and random states, published atomically and validated by loading.

## Hard interview questions with worked answers

**Q1 (spike). "At step 120,000 the loss spikes and does not fully recover. What do you do?"** Stop the damage: rewind to the last checkpoint before the spike (a few thousand steps earlier). Investigate: the per-batch data trace for the batches before the spike (corrupt shards, long repeated sequences, a new source entering the mixture), gradient norms per layer and attention-logit statistics (attention or output layers often blow up first), and recent configuration changes. Resume with the offending data skipped, possibly a temporarily lower learning rate and tighter clipping; if spikes recur, add stabilizing changes (QK-normalization, logit capping) at the next opportunity, validated in a smaller run.

**Q2 (data). "Per-domain validation shows code loss rising slowly over the last 30,000 steps while overall loss falls. Explain."** The code portion of the mixture may be exhausted and repeating (more epochs than intended because of a sampling error or a source smaller than estimated), or a recent shard set of code is lower quality, or the mixture weights changed. Check the data-loader logs for epochs per source and the composition of recent batches; fix the mixture, add more unique code data, or reduce repetition, and monitor per-domain loss with alerts.

**Q3 (efficiency). "MFU is 28% instead of the 40% planned. Where do you look?"** Step-time decomposition per rank: exposed data-parallel communication (overlap failing, bucket sizes), pipeline bubbles (too few micro-batches per step), activation-recomputation overhead (checkpointing more than necessary), stragglers, data loader stalls, small kernels and launch overhead, and attention kernels not using fused implementations at the sequence length. Fix the largest term first and re-measure; scale-up tests should have caught most of these before the run.

**Q4 (planning). "You can afford 3x more compute. Train the same model longer, or a bigger one?"** It depends on the model's purpose and data. If inference volume will be large, training the same size on three times the tokens (if high-quality data exists) yields a better model at the same serving cost. If the goal is maximum capability per training compute and data is available, a compute-optimal larger model (about 1.7 times the parameters and tokens) is better. Check data availability for either plan and fit both options on the scaling curve from pilots.

**Q5 (inference-aware). "Why would you train a 15-billion-parameter model on 25 trillion tokens when the compute-optimal model for that budget is larger?"** Because the cost to minimize is training plus lifetime inference. Holding the target loss fixed, a smaller model needs more training tokens but costs less per served token; with the Chinchilla law and $10^{14}$ lifetime inference tokens the optimum moves to about 1,700 tokens per parameter and saves about half the total compute. The answer depends on fitted constants that are uncertain (the parametric Chinchilla fit disagrees with the paper's other two estimates), on the existence of enough good unique tokens, and on extrapolating the law; so re-fit it on pilots in the over-trained regime.

**Q6 (repetition). "We have 300 billion tokens of good code and a 4-trillion-token budget. How many epochs of code?"** Use the effective-data model: the $(1+R)$-th epoch is worth about $e^{-R/R^\ast}$ of a fresh one, with $R^\ast\approx15$ fitted on web text, so four epochs are worth about 3.7 and the fourth still about 80%. The optimal allocation equalizes marginal values across sources, which repeats valuable small sources until their next epoch is worth no more than a fresh token of the large source. Because value is not additive across sources (removing the web loses breadth) and code may tolerate repetition differently, cap epochs (four is a common choice), keep floors for coverage, and verify with proxy runs.

**Q7 (goodput). "Our run goes from 4,000 to 32,000 GPUs. What happens to goodput, and what do you change?"** The interruption rate grows eightfold. The checkpoint term $\sqrt{2\delta\Lambda}$ grows about threefold and the restart term $\Lambda R$ eightfold, so restart time dominates: with 15-minute restarts and the Llama 3 failure rate, goodput falls from about 96% to 78% even with asynchronous checkpoints. Cut $R$ (hot spares, fast detection, in-memory checkpoints replicated to peers, fast rendezvous), cut $r$ (pre-flight health checks, draining suspect nodes), and keep the checkpoint interval at Young's $\sqrt{2\delta/\Lambda}$, which shortens as the cluster grows.

## Exercises

**Exercise 90.1.** Estimate the parameter count of a transformer with 60 layers of width 8,192, ignoring embeddings.

*Solution.* $12\times60\times8{,}192^2\approx4.8\times10^{10}$, about 48 billion.

**Exercise 90.2.** A run uses a global batch of 8 million tokens for 2.4 trillion tokens. How many optimizer steps, and how many with a batch that ramps from 4 to 16 million tokens linearly in tokens consumed?

*Solution.* $3\times10^5$ steps at a constant 8 million. With a linear ramp in tokens consumed, the batch at token $\tau$ is $b(\tau)=4+12\tau/2.4$ million, and the number of steps is $\int d\tau/b(\tau)=(2.4/12)\ln(16/4)\times10^{6}\approx2.8\times10^5$.

**Exercise 90.3.** A checkpoint is 1.4 TB and the storage system writes at 200 GB/s aggregate. What is the synchronous checkpoint time, and what is the Young–Daly interval with a mean time between interruptions of 3 hours?

*Solution.* 7 s; $\sqrt{2\times7\times10{,}800}\approx389$ s, about 6.5 minutes, so frequent checkpoints are affordable when writes are fast.

**Exercise 90.4.** A source has 50 billion tokens and receives 6% of a 2-trillion-token mixture. How many epochs, and is that a concern?

*Solution.* The run consumes 120 billion token presentations. If it samples evenly from 50 billion tokens, this corresponds to 2.4 passes over the available token count. The same average can hide heavier repetition in one source. Compare equal-compute runs that vary replay of the small source while holding the evaluation set fixed, and check whether gains persist on independent data. The arithmetic alone gives no quality threshold for an acceptable number of repeats.

**Exercise 90.5.** A 70-billion-parameter model has 80 layers of width 8,192. By what factor does a training token at 65,536 tokens of context cost more than at 4,096?

*Solution.* Per token, $6P+6Lsd$: $6\times7\times10^{10}=4.2\times10^{11}$ plus $6\times80\times8192\times s$. At $s=4096$ the attention term is $1.6\times10^{10}$ (total $4.36\times10^{11}$); at $s=65{,}536$ it is $2.58\times10^{11}$ (total $6.78\times10^{11}$). The ratio is about 1.55.

**Exercise 90.6.** Using $D'=U+UR^\ast(1-e^{-R/R^\ast})$ with $R^\ast=15.4$, how many epochs of a source give 90% of its ceiling $U(1+R^\ast)$?

*Solution.* Solve $1+15.4(1-e^{-R/15.4})=0.9\times16.4=14.76$: $e^{-R/15.4}=1-13.76/15.4=0.106$, $R\approx34.5$ repetitions, about 35.5 epochs. Long before then each epoch is worth little; the ceiling is a bound, not a target.

**Exercise 90.7.** Interruptions arrive at $2\times10^{-5}$ per GPU-hour, checkpoints block for 10 s, and restarts take 5 minutes. Compute the optimal interval and goodput for 32,768 GPUs.

*Solution.* $\Lambda=0.655$ per hour $=1.82\times10^{-4}$ per second; $\tau^\ast=\sqrt{2\times10/1.82\times10^{-4}}\approx331$ s; $G\approx1-\sqrt{2\times10\times1.82\times10^{-4}}-1.82\times10^{-4}\times300\approx1-0.060-0.055=0.885$.

## Worked recovery: changing batches and unavailable checkpoint storage

A consistent snapshot in host memory and a durable recovery checkpoint are different states. Suppose each snapshot contains 1.4 TB in decimal units, two staging slots are available, and the run permits at most thirty minutes of progress beyond its last verified durable checkpoint. The staging bound is 2.8 TB before filesystem, buffering and redundancy overhead. If storage stops accepting writes, asynchronous checkpointing does not make the problem disappear: slots fill and the durability gap grows. Define backpressure before the incident. Pause before exceeding either the staging bound or the permitted progress gap; keep a coherent recoverable state and resume publication only after verifying the shard checksums and committing the manifest. Deleting the old durable checkpoint because a new snapshot exists only in RAM breaks the recovery contract.

**Interviewer.** “Can we keep training for six hours while the object store recovers?” **Answer.** Only by changing the declared risk budget and accounting for the possible loss, not by calling the local snapshot durable. A local or replicated fallback qualifies only if its independent failure and recovery properties satisfy the same contract. An unbounded queue of pending checkpoints eventually competes with data loading and the training process for host memory and bandwidth. Monitoring needs the age of the last verified durable state, bytes awaiting publication and restore-test results, not merely the number of snapshot attempts.

The data cursor must also survive a batch or context transition. If three completed steps consumed batches of 2, 4 and 8 samples, the next global sample index is 14. Multiplying step 3 by the current batch 8 gives 24 and skips ten samples. Persist the committed cumulative sample cursor, sampler state and mixture manifest. Persist valid-token counts separately for a token-based learning-rate schedule; samples, packed sequences, padded tokens and supervised targets are not interchangeable. In this example, contexts 128, 128 and 256 yield `2×128 + 4×128 + 8×256 = 2,816` tokens only under the explicit assumption that every sample fills its context. With packing and masks, count actual eligible tokens instead.

Changing the data-parallel world size should repartition the next global work, not change what was already consumed. Prefetched or partially processed work is not automatically committed progress. A restart policy may replay an incomplete optimizer window, but then model/optimizer and data state must rewind together. The example below compares exact streams across a changing-batch restart; it does not implement remote storage or prove bitwise numerical equivalence across distributed kernels.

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

**Exercise 90.R1.** A snapshot finished at minute 29, but its final manifest did not commit. At minute 30 may the run treat it as a new durable checkpoint? **Solution.** No. Snapshot completion and durable publication have different states. Under the stated thirty-minute bound, pause rather than resetting the clock from an uncommitted attempt. Reconcile the manifest and objects before selecting the recovery identity.

**Exercise 90.R2.** A checkpoint saves optimizer step 100 and global sample cursor 640. The resumed batch is 16. What sample comes next? **Solution.** Sample 640 under the zero-based stream convention, independent of `100×16`. The next completed step would advance to 656. A token schedule additionally needs the committed valid-token cursor and any stateful sampler information.

## Supplementary cases from the first-edition handbook

The first-edition handbook's chapter "LLM Pretraining System Design" contained 76 further points, follow-up questions and failure cases whose key terms do not occur together elsewhere in this book. They are kept here in the handbook's wording, converted from its source by `tools/build_handbook_supplements.py`, as compact notes and drills; some restate ideas developed above in other words. Figures are illustrative assumptions, as everywhere in Parts XII to XVI.

**Do not begin by choosing 100B architecture dimensions arbitrarily.** The question tells you: $P\approx100B$. You still need a model shape. For a dense Transformer, most parameters come from attention and MLP blocks. For a standard block with hidden width H, ignoring biases and normalization parameters, attention projections are approximately $W_Q,W_K,W_V,W_O$. With ordinary MHA this is approximately $4H^2$. A standard MLP with expansion ratio around 4H has approximately $H\times4H+4H\times H = 8H^2$. So one conventional Transformer block has roughly $12H^2$ parameters. Therefore: $P_{\text{blocks}} \approx 12\mathrm{LH}^2$. For gated MLPs such as SwiGLU, the exact coefficient changes. This rough formula is still extremely useful.

**A more realistic architecture approximation.** Suppose we use $L=80$ and $H=9216$. Then:

```math
12\times80\times9216^2 \approx81.5B
```

Vocabulary embeddings with $V=128K$ add approximately $128000\times9216 \approx1.18B$. Depending on MLP ratio, gated architecture, attention projections, tied embeddings, and GQA, total could be moved toward roughly 90–100B. In an interview, you do not need to invent the exact published architecture of a specific model unless asked. You need to demonstrate that:

```math
P \text{ constrains } L,H,H_{\mathrm{ff}},V,N_q,N_{\mathrm{kv}}.
```

**Why architecture shape matters operationally.** Two 100B models can train very differently. A deeper model means more sequential layers and therefore more pipeline opportunities but more per-step layer launches. A wider model creates larger GEMMs, which may utilize GPUs better, but increases activation width and tensor-parallel communication volume. More KV heads affect inference much more than training parameter count. Longer context increases activation and attention costs. Vocabulary size affects embedding and output projection. Thus:

**parameter count alone does not define training cost or memory.**

**If sustained performance is lower.** Suppose per GPU sustained useful compute is only $250\mathrm{TFLOP}/s = 2.5\times10^{14}$. With 4096 GPUs: $1.024\times10^{18}\mathrm{FLOP}/s$. Then:

```math
\frac{1.2\times10^{24}} {1.024\times10^{18}} \approx1.172\times10^6s
```

About 13.6 days. So small differences in sustained utilization translate into several days of training at this scale. This is why MFU is economically important.

**Effective wall-clock efficiency.** Real training time is closer to:

```math
T_{\text{wall}} = \frac{ F_{\text{required}} }{ N F_{\text{peak}} \times \mathrm{MFU} \times A }
```

where A is operational availability. If $\mathrm{MFU}=0.4$ and $A=0.9$, effective utilization becomes 0.36. A 10-day theoretical run becomes roughly 11.1 days. At frontier scale, failures are not edge cases. They are part of the expected throughput model.

**Sampling proportional to raw corpus is usually naive.** Suppose generic web data contains: 10T tokens and curated math: 50B. Sampling purely proportional to volume means math almost disappears. Instead high-value smaller datasets may be upsampled. But over-upsampling creates repeated exposure and memorization. Thus the mixture trades: coverage against: quality and duplication. 

**Why BF16 training does not imply 2 bytes per parameter total.** This is an important interview misconception. BF16 model weights may be 2B/parameter, but training needs optimizer moments, gradients, perhaps FP32 master weights, and activations. So “100B BF16 model is only 200 GB” is a serving-memory statement, not a full training-memory statement. Training state is several times larger.

**FlashAttention training benefit.** It preserves exact dense attention semantics while reducing HBM traffic and temporary memory. Attention arithmetic remains: $O(S^2H)$. But memory behavior becomes dramatically better. This often improves both: speed and maximum trainable sequence length. 

**Why one kind of parallelism is insufficient.** Pure data parallelism replicates the full model on every GPU. A 100B model cannot fit. Pure tensor parallelism across thousands of GPUs would introduce enormous communication. Pure pipeline parallelism would create bubbles and tiny stages. The correct architecture composes moderate parallelism degrees. Example $\mathrm{TP}=8, \mathrm{PP}=8, \mathrm{DP}=64$. Total $8\times8\times64 = 4096$ GPUs. This is a plausible starting topology.

**Why model-state arithmetic alone can be misleading.** The above rough numbers ignore that pipeline stages hold only specific layers while TP splits tensors. But actual framework layouts also need gradient buffers, optimizer flattened buffers, communication workspaces, activations, temporary gathered tensors, and allocator slack. Always leave HBM headroom. A design that totals: 79.5GB on an 80 GB accelerator is not robust.

**Why optimizer moments often remain FP32.** Adam updates:

```math
m_t = \beta_1m_{t-1} + (1-\beta_1)g_t
```

```math
v_t = \beta_2v_{t-1} + (1-\beta_2)g_t^2
```

These values accumulate across many steps. Limited mantissa precision can introduce significant update error. FP32 moments provide greater numerical stability. Lower-precision optimizer-state research exists, but you should not assume it is always safe.

**Numerical hotspots.** Operations requiring extra care include softmax, attention logits, normalization statistics, loss reduction, gradient norms, optimizer updates, and sometimes embedding/output logits. Mixed precision must be evaluated by operation. A training job can run for thousands of steps before a rare outlier causes overflow. Numerical monitoring should be built in.

**Parallelism selection strategy.** I would choose dimensions in this order conceptually: First determine minimum: $\mathrm{TP}\times \mathrm{PP}$ needed to fit model and activations. Keep TP within fastest interconnect domain. Choose PP only as high as needed while maintaining enough microbatches. Use remaining GPUs as DP because DP provides straightforward throughput scaling. Add context parallelism if sequence length makes attention/activation memory too large. That gives a principled starting configuration.

**Example global batch under that topology.** Let: $\mathrm{DP}=64$. Suppose microbatch: $b=1$ sequence per pipeline replica. Sequence length: 8192. Suppose gradient accumulation: $G=32$. Then global sequences: $64\times1\times32 = 2048$. Tokens/step: $2048\times8192 = 16.78M$. That matches the earlier example. Also: $G=32$ provides enough microbatches to keep an 8-stage pipeline reasonably full. This is a nice internally consistent design.

**Avoiding duplicated data after restart.** Suppose 4096 workers each independently advance file cursors. After restart, inconsistent cursors can repeat or skip large amounts of data. A central manifest or deterministic shard assignment helps. Data pipeline state is part of the checkpoint. Not just model weights.

**Simple checkpoint-loss intuition.** Suppose checkpoint every 30min. Failure occurs uniformly between checkpoints. Expected lost compute 15min. If failures happen once/day, expected lost compute 15min/day. If checkpoint takes: 5min and happens every 30 minutes, you spend: 4h/day checkpointing. Clearly terrible. Need asynchronous/efficient checkpointing or longer interval.

**Probability of failure grows with cluster size.** If one GPU has tiny failure probability p during an interval, probability at least one of N GPUs fails: $1-(1-p)^N$. For small p: $\approx \mathrm{Np}$. Thus a failure rate negligible on eight GPUs can become routine on 4096. This is why resilience is an architectural requirement.

**Sequence packing and MFU.** If 20% of tokens are padding: 20% of model FLOPs are wasted. Packing from $`80\%\rightarrow98\%`$ effective token utilization can yield enormous gains. Data-layout optimization can be as important as low-level kernels.

**Sparse optimizer state alternatives.** There are research directions for lower-memory optimizers, factored second moments, 8-bit states, etc. They can reduce memory substantially. But changing optimizer may alter convergence. At expensive frontier scale, a proven optimizer is often preferred unless experiments strongly support the alternative. A system design answer should distinguish: possible from safe production default. 

**Why global batch may increase during training.** As optimization progresses, gradient noise properties can change. Some training recipes grow batch size. This can improve throughput later. But it complicates LR schedules and reproducibility. Not a universal requirement. In an interview, mention only if discussing optimization scaling.

**Atomic checkpoint publication.** Write to temporary checkpoint path. All ranks finish. Verify manifest/checksums. Then publish completion marker. On restart, load newest completed checkpoint only. This avoids loading partially written state. This is standard distributed-storage hygiene.

**Gradient clipping across distributed shards.** Global norm requires sum of squared norms across parameter shards: $\Vert g\Vert_2^2 = \sum_r\Vert g_r\Vert_2^2$. Ranks perform reduction to obtain global norm. Then all shards scale consistently. Local clipping independently would change the optimization algorithm. This is a subtle distributed-correctness detail.

**Pipeline loss semantics.** Only final pipeline stage computes output loss. Backward gradients propagate upstream. DP replicas must still synchronize corresponding parameter shards. Pipeline schedule should not alter mathematical result relative to ordinary model execution. Pipeline is a scheduling transformation, not a different objective.

**non_blocking=True relevance.** Host-to-device copies can be asynchronous when source memory and execution conditions allow it. This permits overlap: copy next batch with compute current batch. non_blocking=True does not magically make every transfer asynchronous. Pinned host memory and stream behavior matter. In large pretraining, prefetch pipelines should keep data ready before GPU needs it.

**Faulty data workers.** A single dead data worker can stall its rank, which stalls the entire synchronous job. Input pipelines need worker-health monitoring and restart behavior. Distributed training availability includes the dataloader. Not only GPUs.

**Storage outage.** If training consumes only remote object storage and network fails, thousands of GPUs idle. Local caching of shards can provide resilience. You may stage upcoming data to node-local NVMe. This decouples training from transient remote-storage jitter.

**Scaling collapse after 64 GPUs.** This is one of your explicit interview scenarios. Suppose throughput scales well to 64 GPUs then poorly beyond. Investigate topology boundary first. Maybe 64 GPUs correspond to 8 nodes in one high-bandwidth island. Beyond that, communication crosses slower fabric. Check:

```math
\mathrm{allreduce}~\mathrm{time}, \mathrm{TP}~\mathrm{placement}, \mathrm{network}~\mathrm{bandwidth}, \mathrm{pipeline}~\mathrm{mapping}
```

Also check whether global batch stopped increasing, causing per-GPU compute to shrink. This is a systematic diagnosis, not “NCCL is slow.”

**Why gradient accumulation may not solve low GPU utilization.** Gradient accumulation increases effective global batch. But each microstep still uses same microbatch shape. If $b=1$ produces tiny inefficient GEMMs, doing it 32 times does not make each GEMM larger. Gradient accumulation does not inherently improve per-microstep GPU utilization. It mainly changes effective batch. To improve kernel efficiency you may need larger local microbatch.

**Increasing TP can free HBM but hurt MFU.** Higher TP splits weights/activations across more GPUs. This may allow larger microbatch. But each GEMM becomes smaller and communication increases. Net performance can improve or worsen. Again:

```math
\text{memory relief} \leftrightarrow \text{communication and GEMM efficiency}
```

Benchmark.

**Increasing PP can free HBM.** Each stage holds fewer layers. That reduces parameter and activation residency. But pipeline bubble grows unless enough microbatches. PP can therefore trade memory for scheduling inefficiency. At high enough global batch, it can be a good trade.

**Variable context curriculum.** One practical strategy trains most tokens at moderate sequence lengths and later extends context. This reduces total compute. But if you want model to learn long-range dependencies, sufficient long-context exposure is necessary. How much is a modeling question. The systems advantage is obvious; the statistical trade-off must be validated.

**Why 6PT becomes less accurate at very long context.** The approximation treats compute mostly proportional to parameter count × tokens. But attention adds: $O(\mathrm{LS}^2H)$. At extreme context, this term can materially increase total training FLOPs beyond: 6PT. So for long-context models, explicitly add attention interaction compute. A strong interview answer notes this caveat.

**Loss suddenly rises but gradient norm normal.** Could be harder data mixture rather than instability. Check batch source composition. If math/code-heavy batch has intrinsically higher loss, spike may be expected. This is why per-source loss monitoring is useful.

**Training interruptions and optimizer moments.** Suppose you restore weights but not Adam moments. Training does not resume from same state. Effective update dynamics reset. This can produce instability or transient loss changes. Therefore complete optimizer state is necessary for faithful continuation.

**Checkpoint interval based on MTBF.** Classic checkpoint theory roughly relates optimal interval to $\sqrt{2T_cMTBF}$ under simplifying assumptions. You do not need memorize exact formula, but understand the relationship: Longer checkpoint time: $\Rightarrow$ checkpoint less frequently. Lower system MTBF: $\Rightarrow$ checkpoint more frequently. This is a useful systems principle.

**Multi-node restart time.** Recovery time includes:

```math
\mathrm{scheduler}~\mathrm{allocation} + \mathrm{container}/\mathrm{env}~\mathrm{startup} + \mathrm{checkpoint}~\mathrm{read} + \mathrm{resharding} + \mathrm{CUDA}/\mathrm{NCCL}~\mathrm{init} + \mathrm{data}~\mathrm{resume}
```

If this takes 20 minutes, frequent failures can destroy effective utilization even if checkpointing itself is fast. MTTR matters alongside MTBF.

**Warm spare nodes.** Keep spare nodes in allocation so a failed node can be replaced quickly. This costs idle hardware but reduces recovery time. At expensive frontier scale, a few spares may increase effective throughput if failures are frequent. Availability engineering is economic optimization.

**GQA during pretraining.** GQA reduces K/V projection parameters slightly relative to MHA and dramatically reduces inference KV cache. Training compute difference may be modest compared with total. Thus GQA is often chosen primarily for serving economics. This is an example of designing pretraining architecture with deployment in mind.

**Why materializing full logits can be huge.** Suppose $B_{\text{micro}}=1, S=8192, V=128K$. Logit elements: $8192\times128000 \approx1.05B$. At BF16: $\approx2\mathrm{GB}$ for one microbatch output logits alone. Distributed/fused cross entropy can avoid large full materialization. This is a very practical memory issue.

**Pretraining 100B: a coherent reference design.** Let us now assemble a complete candidate answer. Assume 100B dense decoder Transformer, 2T tokens, 8K training context, 4096 accelerators, 8 GPUs/node with high-bandwidth intra-node links. I would start with $\mathrm{TP}=8$ inside each node, $\mathrm{PP}=8$, giving: 64 GPUs per model replica. Then $\mathrm{DP}=64$. Use BF16 for most forward/backward tensors, FP32 where numerically sensitive, AdamW with sharded optimizer state, FlashAttention, activation checkpointing, sequence parallelism where beneficial, and packed fixed-length sequences.

**Global batch in the reference design.** Use $b=1$ sequence/microbatch per pipeline replica, $G=32$. Then:

```math
B_{\mathrm{global}} = 64\times1\times32 = 2048
```

sequences. At 8192 tokens: $T_{\mathrm{batch}} = 16.78M$ tokens/optimizer step. Number of steps: $\approx119K$. This is at least internally consistent. Whether 16.8M tokens/step is optimization-optimal must be validated with scaling experiments.

**Pipeline utilization concern.** With $\mathrm{PP}=8, G=32$, pipeline bubble may still be noticeable. I would benchmark 1F1B and interleaved schedules. If pipeline efficiency is poor, options include reduce PP, increase virtual microbatches without increasing effective optimization batch if scheduler supports it, repartition stages, or modify TP/PP balance. Do not accept a topology purely because it fits memory.

**Compute estimate in the reference answer.** Training FLOPs: $1.2\times10^{24}$. Suppose each GPU sustains 300TFLOP/s of useful model FLOPs. 4096 GPUs: $1.2288\times10^{18}\mathrm{FLOP}/s$. Ideal useful-compute time:

```math
\frac{1.2\times10^{24}} {1.2288\times10^{18}} \approx976,563s
```

Approximately 11.3 days. If operational availability: 90%, wall time: ≈12.6 days. This is a credible back-of-envelope estimate.

**But 300 TFLOP/s means something specific.** You must be clear whether: 300TFLOP/s is actual useful model FLOPs/GPU or raw hardware matrix throughput. Do not multiply theoretical peak and then apply MFU twice. Define terms carefully. A common interview arithmetic mistake is double-counting efficiency.

**Attack: “Why not FSDP only?”.** Fully sharding 100B across all 4096 ranks can fit memory but require large repeated parameter all-gathers and reduce topology control. TP/PP keeps large tensor partitions resident and uses high-bandwidth local links. FSDP/distributed optimizer is still useful across DP groups for optimizer/gradient sharding. The strongest design is hybrid rather than ideological.

**Attack: “Why not ZeRO-3 instead of pipeline parallelism?”.** If ZeRO-3 communication can be hidden and layers fit temporarily, it may work well at smaller scales. At 100B and thousands of accelerators, model-parallel partitioning can reduce giant repeated gathers and map better to topology. The correct choice depends on measured bandwidth, memory, and framework maturity. I would benchmark representative scale before finalizing.

**Attack: “Why not use microbatch 8?”.** Maybe we should if memory permits. Larger local microbatch improves GEMM utilization and pipeline efficiency. But activation memory grows approximately linearly with microbatch. I would maximize microbatch subject to HBM and numerical/throughput measurements. The chosen value 1 is only a conservative initial assumption.

**Attack: “Why gradient accumulation 32?”.** It gives desired global token batch under DP=64 and creates enough pipeline microbatches to reduce bubbles. But it increases optimizer-step interval. I would validate whether the resulting 16.8M tokens/step is within the model's useful batch regime. The training-system choice must respect optimization.

**Attack: “If memory is still too high, what do you do first?”.** Profile memory breakdown. If activations dominate: activation checkpointing, FlashAttention, sequence parallelism, smaller microbatch. If optimizer state dominates: shard optimizer, possibly lower-precision states. If parameters dominate: increase TP/PP or sharding. Do not apply random memory optimizations without knowing what consumes HBM.

**Attack: “Training scales poorly after 512 GPUs.”.** Check whether communication topology boundary was crossed. Measure DP all-reduce fraction. Check whether TP crossed nodes. Check pipeline bubble. Check global batch/local microbatch changes. Check network bisection bandwidth. Check stragglers. Check dataloader distribution. The diagnosis should be stage-by-stage.

**Attack: “MFU is only 25%.”.** First establish where time goes. If Tensor Cores underutilized with small GEMMs, increase microbatch or adjust model partition. If HBM-bound, kernel fusion/precision may help. If NCCL dominates, reduce communication or improve topology. If PP bubble dominates, increase microbatches/interleave. If data stalls, fix input pipeline. A single utilization number does not identify the cause.

**Attack: “Loss becomes NaN at step 20k.”.** Load checkpoint shortly before failure. Replay with higher diagnostic instrumentation. Locate first NaN/Inf tensor. Check LR schedule, grad norm, activation maxima, optimizer moments, problematic data batch, masking, custom kernels, and hardware errors. If reproducible on same data, likely numerical/data/software. If moves with hardware rank, suspect hardware or nondeterministic kernel. This is much stronger than simply lowering LR.

**Attack: “One batch causes a huge loss spike.”.** Inspect source/shard/sample IDs. Could be legitimate difficult data or malformed/corrupt content. If gradient norm remains reasonable and loss recovers, perhaps no intervention. If it triggers persistent optimizer instability, filter/quarantine batch and investigate. Do not automatically drop every hard batch; that can bias training data.

**Attack: “Would you skip bad batches?”.** Only after determining they are genuinely invalid/corrupt. Skipping merely high-loss valid examples can systematically remove valuable hard data. If numerical outliers cause instability, clipping, robust preprocessing, or controlled filtering may be preferable. Data-quality logic should be principled.

**Attack: “Should we restart from before a loss spike?”.** If weights/optimizer recover naturally, maybe not. If spike causes lasting divergence, restore prior checkpoint after fixing root cause. Resuming without fixing cause simply reproduces failure. If cause was transient hardware corruption, replacing hardware may suffice. Diagnosis first.

**Attack: “Why not train everything in BF16?”.** Because BF16 still has only 7 explicit mantissa bits. Accumulating optimizer moments, reductions, and some statistics in BF16 can introduce excessive rounding error. Its exponent range solves overflow better than FP16, but not precision loss. Mixed precision uses FP32 where accumulation accuracy matters.

**Attack: “Why not FP32 everywhere?”.** Because model weights/activations double memory versus BF16 and Tensor Core throughput may be much lower. This reduces batch, increases communication bytes, and raises training time/cost. BF16 provides sufficient precision for most matrix operations while preserving FP32-like exponent range. So mixed BF16/FP32 is generally far more efficient.

**Attack: “Would FP8 always be better?”.** No. FP8 can improve throughput and memory bandwidth on supporting hardware. But scaling overhead and numerical sensitivity can degrade convergence. Some operations should remain higher precision. I would validate against BF16 on smaller-scale replicas before committing a frontier run.

**Attack: “Why activation checkpoint if recomputation increases FLOPs?”.** Because HBM capacity may otherwise force very small microbatch or impossible model fit. Checkpointing converts cheap extra compute into scarce memory. If it enables larger microbatch, overall GPU utilization can improve enough to offset recomputation. The correct metric is end-to-end tokens/s at fixed training semantics.

**Attack: “Why not checkpoint every layer and every tensor?”.** Because recomputation overhead increases. There is an optimal checkpoint granularity. Keep expensive-to-recompute or cheap-to-store tensors when beneficial. Selective checkpointing can outperform blanket policies. Again, measure.

**Attack: “Training loss looks fine but model quality is bad.”.** Possible wrong data mixture, benchmark mismatch, tokenizer issues, insufficient high-quality data, contamination in validation, incorrect task formatting, model architecture deficiency, or optimization choices not visible from aggregate LM loss. Language-model loss is necessary but not sufficient for downstream quality. Use multiple validation suites.

**Attack: “How do you change data mixture mid-run safely?”.** Version the new mixture. Prefer smooth transition rather than abrupt jump. Monitor per-source losses and gradient norms. Ensure scheduler/token accounting remains correct. Document exact token boundary where mixture changes. This maintains reproducibility.

**Attack: “Can we resume with different GPU count?”.** Potentially if checkpoint format is reshardable and global batch/parallelism semantics are adjusted carefully. Changing DP alters mapping of samples/RNG. Changing TP/PP requires tensor resharding. Changing global batch may require LR/scheduler considerations. Technically possible, but not a trivial restart.

**Attack: “One availability zone fails.”.** If job spans zones with sufficient network performance, hundreds/thousands of ranks disappear. Tightly synchronous job will likely terminate. Scheduler should reallocate healthy nodes and restart from checkpoint. Cross-zone synchronous training may itself be undesirable because inter-zone latency/bandwidth can hurt performance. Fault-domain design is part of cluster topology.

**Attack: “Why not replicate training state for fault tolerance?”.** Replicating every optimizer/model shard would almost double memory and communication. Checkpoint/restart is usually more economical for rare failures. Redundancy is kept in storage rather than hot duplicated training state. This differs from serving, where live replica redundancy is often required for availability.

**Attack: “Should checkpoint interval be fixed?”.** It can be adaptive. During unstable early training or infrastructure incidents, checkpoint more frequently. During stable long periods, less frequently. Before planned risky transitions, force checkpoint. But operational simplicity may favor a regular schedule plus event-triggered checkpoints.

**Attack: “How would you test 100B code before the real run?”.** Unit-test model layers. Compare gradients against reference. Test mixed precision. Test TP on one node. Test PP across nodes. Test DP synchronization. Test checkpoint/resume. Run long soak test at smaller scale. Run scaling sweep. Inject node failures. Validate data resumption. Only then allocate the full cluster. This is the correct engineering progression.

**Why accumulated gradients do not multiply memory by accumulation steps.** A parameter has one gradient buffer. Each microstep adds into it: $g \leftarrow g+g_{\text{micro}}$. You do not store $g_1,g_2,\dots,g_G$ separately. Therefore increasing gradient accumulation usually does not multiply gradient memory. It increases computation between optimizer steps.

**Activation memory during gradient accumulation.** Activations from one microstep are freed after its backward finishes. Then next microstep runs. So you also do not store activations from all G microsteps simultaneously in ordinary gradient accumulation. This is why it lets you reach a large effective batch without large activation memory. Pipeline scheduling can complicate the exact number of in-flight microbatches, but principle remains.

**Slurm + torchrun architecture.** On a managed cluster, Slurm allocates nodes/resources. torchrun or framework launcher creates distributed Python ranks inside that allocation. Conceptually: Slurm -> allocates nodes/GPUs -> launches one process group entrypoint per node -> torchrun/framework spawns ranks -> ranks initialize torch.distributed/NCCL Slurm handles cluster resource scheduling. torchrun handles PyTorch distributed process topology. They solve different layers of the problem.

**Topology-aware rank assignment.** Do not let logical ranks randomly span hardware. Tensor-parallel ranks should ideally be co-located on same NVLink/NVSwitch domain. Pipeline neighbors should have strong interconnect. DP groups can span wider fabric. Rank mapping can materially change performance with identical code.

**Continue with scientific monitoring.** “I would compare training and per-domain validation loss against smaller-scale scaling curves, monitor gradient and update norms, and run periodic downstream evaluations. If loss diverges or scaling departs from expectation, I would diagnose whether the cause is numerical, data-related, optimization-related, or infrastructure-related rather than simply restarting with a lower learning rate.” That is the frontier-scientist component.

**What a weak answer sounds like.** “I would use FSDP with mixed precision on 4096 GPUs and save checkpoints.” That does not answer: Why 4096? What is training compute? What parallelism groups? What batch? What memory dominates? How do you fill the pipeline? How do you shard optimizer state? What is the data rate? How do you survive failures? What is the training duration? How do you know convergence is correct? Framework names are not architecture.

**The most important pretraining equations.** Training compute:

```math
F_{\text{train}} \approx6\mathrm{PT}
```

Global batch:

```math
B_{\text{global}} = b\times \mathrm{DP}\times G
```

Tokens per step:

```math
T_{\text{step}} = B_{\text{global}}S
```

Number of steps:

```math
N_{\text{steps}} = \frac{T_{\text{total}}} {T_{\text{step}}}
```

Parallel world size:

```math
N_{\text{GPU}} = \mathrm{DP}\times \mathrm{TP}\times \mathrm{PP}\times \mathrm{CP}
```

Pipeline bubble intuition:

```math
\eta_{\text{pipe}} \approx \frac{m}{m+p-1}
```

These six equations let you sanity-check a surprising amount of a pretraining design.

**The core memory equations.** Weights:

```math
M_W = P\times b_W
```

Approximate optimizer-related state:

```math
M_{\text{train state}} \approx P\times ( b_W+b_G+b_m+b_v+\ldots )
```

Activations:

```math
M_A \propto b_{\text{micro}} S H L
```

up to architecture/checkpointing-dependent constants. The pretraining memory problem is:

```math
M_{\text{local}} = M_{\text{parameters}} + M_{\text{gradients}} + M_{\text{optimizer}} + M_{\text{activations}} + M_{\text{buffers}}
```

after applying the chosen sharding dimensions.

**The core scientific question.** At every optimization change, ask:

**Does this preserve the intended training algorithm?**

For example: Gradient accumulation must preserve correct normalization. Sharding must preserve exact global gradient semantics. Mixed precision must not materially alter convergence. Data packing must preserve labels/masks. Checkpoint restart must preserve optimizer state. Performance optimization is only valid if the scientific computation remains correct.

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
