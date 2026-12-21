# Mixture of experts and conditional computation

Suppose a layer has eight networks that could transform a token, but the available compute permits only two of them to run. The layer needs a way to choose the pair and combine its outputs. That is the job of the router. A layer built this way holds the weights for all eight networks. The work on one token uses the two selected networks plus the router.

Across a batch, there is another question. If many tokens choose the same pair, the machines running those two networks can be busy while the other machines wait. To compare this design with an ordinary feed-forward layer, we need to count the stored weights, the work done on one token, and the work that lands on each machine.

## From a dense FFN to experts

### The layer

Take a token with feature vector $x\in\mathbb R^D$. An ordinary feed-forward network (FFN) applies the same learned function to every token. A mixture-of-experts (MoE) layer has $E$ such functions, each with its own weights. A router scores them by multiplying $x$ by a learned matrix $W_r$ of shape $E\times D$. Call the score vector $s$. To turn the scores into probabilities, exponentiate each score and divide by the sum of all the exponentials. This is the softmax, and its denominator is common to all the scores, so ranking the probabilities also ranks the scores.

```math
s=W_rx\in\mathbb{R}^{E},\qquad p=\mathrm{softmax}(s),\qquad\mathcal{T}=\mathrm{TopK}(p,k),
```

```math
y=\sum_{e\in\mathcal{T}}g_e\thinspace \mathrm{FFN}_e(x),\qquad g_e=\frac{p_e}{\sum_{e'\in\mathcal{T}}p_{e'}}\ \ \text{(renormalized) or}\ \ g_e=p_e.
```

Here $k$ is the number of experts to run, $\mathcal T$ is the selected set, and $g_e$ is the weight used when combining expert $e$'s output. A common rule divides each selected probability by their sum. For example, take probabilities $(0.50,0.30,0.15,0.05)$ and keep two experts. Their combined probability is $0.80$, so their weights after renormalization are $0.50/0.80=0.625$ and $0.30/0.80=0.375$. If their outputs for a scalar example are 4 and 12, the layer returns $0.625\cdot4+0.375\cdot12=7$. Keeping the original probabilities would return $0.50\cdot4+0.30\cdot12=5.6$. The selected experts are the same in both calculations. Their contribution to the output, and their gradients, depend on the weight rule.

A dense layer already computes the FFN independently for each token. Replacing it with experts keeps that independence in the expert functions, while the router adds $ED$ parameters without a bias. On one device, the router decides which networks to call. When the experts live on different devices, those same choices determine where each token vector must be sent.

### Total versus active parameters

With $E$ experts of the same size as the dense FFN, the MoE layer has $E$ times the FFN parameters but each token's computation uses $k$ of them, costing about $k$ times the dense FFN's FLOPs (plus the router). A model's total parameters measure capacity (and memory to hold it), while its active parameters per token measure compute. Mixtral 8x7B, for instance, has about 47 billion total parameters (the "8x7B" name overcounts because attention and embeddings are shared) and about 13 billion active per token with top-2 routing over 8 experts. Shared parts, namely attention, embeddings, norms, and the router, are always active.

Why does this help? Empirically, at a fixed training compute budget, MoE models reach lower loss than dense models with the same active parameters, because extra parameters add capacity (more stored knowledge and specialized features) without adding FLOPs per token (Shazeer et al., 2017; Fedus, Zoph, and Shazeer, 2022). The gain is not free: memory, communication, load imbalance, and training instability all grow with the number of experts, and an MoE model generally does not match a dense model of the same total parameter count.

### Specialization

Experts specialize, but often not along human-interpretable lines such as topic or language. Analyses of trained MoE language models find routing correlated more with token identity, syntactic role, and position than with domain, and specialization varies by layer. Routing decisions are made from the contextualized hidden state at that layer, so the same token can go to different experts in different contexts.

## Routing

### Top-$`k`$ and its gradient

Consider a small change to the router scores. If there is a gap between the last selected score and the first rejected score, a sufficiently small change leaves the selected set $\mathcal T$ unchanged. We can differentiate the output using this fixed set. A tie at its boundary can make the output switch branches, so this derivative describes the portion of score space with the same selection.

Write $`v_e=\mathrm{FFN}_e(x)`$ for expert $e$'s output and $u=\nabla_y L$ for the column of derivatives of the task loss $L(y)$ with respect to the combined output. In differentiating the router scores, hold the expert outputs fixed. Since $y=\sum_{e\in\mathcal T}g_ev_e$, changing one gate value changes the loss at rate $u^\top v_e$. The derivative with respect to a router score must also account for how it changes the other gate values.

With renormalized gates, $g_e=e^{s_e}/\sum_{j\in\mathcal T}e^{s_j}$. The denominator of the original full softmax cancels, so rejected scores do not appear in this formula. For selected $e,j$, differentiating gives

```math
\frac{\partial g_e}{\partial s_j}=g_e\bigl(\mathbf{1}_{e=j}-g_j\bigr).
```

The indicator is one when the indices agree and zero otherwise. The score derivative is therefore

```math
\frac{\partial L}{\partial s_j}
=g_j\left[u^\top v_j-\sum_{e\in\mathcal T}g_eu^\top v_e\right].
```

The common term comes from normalization: increasing one gate's weight reduces the weights available to the others. If exactly one expert is selected, the gate is always one, and this derivative is zero for the task loss with selection fixed. Auxiliary losses can still train the router. Switch Transformer instead uses the selected expert's original full-softmax probability. Its denominator contains every score, so even rejected scores may receive a task gradient. A rejected expert's own weights still receive none from this token.

**Top-1 versus top-2.** At the same expert width, with every assignment executed and no padding, top-1 runs one expert per token and top-2 runs two. Top-1 then uses half the expert arithmetic and half the activation payload per assignment group if every assignment must travel. Actual network traffic depends on where the experts are placed and how tokens are dispatched. Top-2 lets each token combine two experts and gives the router a gradient signal comparing them. Larger $k$ with smaller experts (fine-grained experts, below) increases the number of combinations of experts a token can use.

### Router collapse and load balancing

Routing is self-reinforcing: an expert that receives more tokens trains faster, becomes better, receives higher scores, and attracts still more tokens. Without intervention, a few experts take most of the traffic while others never learn, which wastes parameters (statistically, the model behaves like a smaller one) and wastes hardware (devices holding popular experts become bottlenecks while others idle, Chapter 42).

The standard remedy is an auxiliary load-balancing loss. For a batch of $T$ tokens, let $f_e$ be the fraction of tokens whose top-1 choice is expert $e$, and $P_e$ the mean router probability for expert $e$. The Switch Transformer loss is

```math
\mathcal{L}_{\text{balance}}=\alpha\thinspace E\sum_{e=1}^Ef_e\thinspace P_e,
```

with $\alpha$ around $10^{-2}$. Uniform routing gives $\mathcal{L}=\alpha$. If one additionally assumes $f_e=P_e$, this is the minimum by the sum-of-squares inequality. Hard assignment fractions and mean probabilities need not be equal, so the actual surrogate can be below this value. The fractions $f_e$ are not differentiable, but $P_e$ is, so the loss pushes down the router probabilities of overloaded experts, weighted by how overloaded they are. Perfectly uniform routing is not the goal, since some imbalance reflects genuine differences in what tokens need, and too strong a balancing loss degrades quality; the coefficient trades statistical efficiency against balance.

**Auxiliary-loss-free balancing.** DeepSeek-V3 instead adds a per-expert bias $b_e$ to the router scores used only for selection (not for the gate values), and after each step nudges $b_e$ down for overloaded experts and up for underloaded ones. Balance is maintained without a loss term competing with the language-modelling objective. **Expert choice routing** (Zhou et al., 2022) inverts the selection: each expert picks its top tokens up to a fixed capacity, guaranteeing perfect balance, but some tokens may be chosen by no expert and others by many, and in causal language models an expert's choice over a batch can depend on future tokens, which complicates autoregressive inference.

Balance can be measured by the coefficient of variation of expert loads (standard deviation over mean) or by the entropy of the routing distribution, $H(\bar f)$ compared with its maximum $\log E$.

### Router stability

Router logits can grow during training, making routing brittle and causing loss spikes, especially in low precision. The router z-loss (Zoph et al., 2022) penalizes the squared log-normalizer, $`\mathcal{L}_z=\beta\frac1T\sum_i\big(\log\sum_ee^{s_{ie}}\big)^2`$, controlling the common log-normalizer. It does not impose a bound on all logit differences. Computing the router in float32 even in bf16 models avoids rounding errors in near-tied probabilities, which can flip expert choices. Router temperature, noise added to logits during training (noisy top-$`k`$), and expert dropout also regularize routing. Ties in TopK and nondeterministic reductions can make routing differ across runs or hardware, so MoE models are harder to reproduce bitwise.

## Capacity and token dropping

Hardware prefers fixed shapes. With $T$ tokens per batch, top-$`k`$ routing, and $E$ experts, the average load is $kT/E$ tokens per expert. A fixed-capacity implementation allocates each expert a buffer of

```math
C=\mathrm{capacity\ factor}\times\frac{kT}{E}
```

slots, with capacity factor typically 1.0 to 1.25 in training. A real buffer needs an integer number of slots, so the implementation must specify how this value is rounded. If an assigned expert is full, the assignment can be dropped or rerouted. With several experts per token, other assignments for that token can still contribute. If every assignment is dropped and the expert branch returns zero, only the residual path carries the token forward. A capacity factor above 1 reduces dropping at the cost of padding (wasted compute and memory, plus larger all-to-all buffers); below 1 saves compute but drops more. Dropped tokens are a quality loss, larger with poor balance or small batches, where random fluctuations in routing are relatively larger. Dropless implementations (MegaBlocks; Gale et al., 2023) avoid fixed capacity by treating the expert computation as block-sparse matrix multiplication or grouped GEMMs over variable-sized groups, at the cost of variable-shaped communication.

**Practice.** A layer routes a microbatch of 128 tokens to 8 equal experts with top-2 routing and an expert capacity of 32 assignments. All 128 tokens pick the same two experts in this microbatch. In the next microbatch they all pick two different experts. If you accumulate gradients from these two microbatches before updating the weights, how many assignments are still dropped?

**Solution.** Each microbatch has $128\cdot2=256$ assignments. Each of its two selected experts accepts 32 and drops $128-32=96$. That gives 192 drops per microbatch and 384 out of 512 assignments across the pair. Accumulating gradients combines the backward results after two separate dispatches. Spare capacity from a later dispatch cannot change which expert outputs were computed for the earlier microbatch. Changing dispatch groups or using variable-size expert buffers would change the forward computation and its resource requirements.

### Implementation sketch of dispatch and combine

Start from an array of shape $(T,k)$ containing the selected expert index of every assignment and another array of the same shape containing the output weights. Each row represents a token. Each column represents one of that token's selected slots. Flatten the two arrays together and carry the token's original index with every assignment. An expert can receive several assignments from different tokens, and a token can appear in more than one assignment.

To pack expert inputs, count the accepted assignments for each expert. The start of expert $e$'s slice is the number assigned to experts before $e$. For example, counts $(1,2,2,0)$ give slice starts $(0,1,3,5)$ and a total of 5 rows. This is an exclusive prefix sum. Place each assignment at its expert's start plus its position within that expert. The inputs for expert $e$ now form a contiguous matrix with one row per accepted assignment. A grouped matrix-multiplication kernel can execute several differently sized expert matrices in one launch.

When experts live on a different device from the original token, send only its remote assignments in a variable-sized **all-to-all** exchange. Each participant can send a different amount of data to each other participant. After computing the expert outputs, send the remote results back. Return the original token index and gate weight with each row, then add all weighted rows that share a token index. Padding may make the kernel shape easier to manage. Its output carries a validity flag and must contribute nothing to combine, even if an expert has a bias. [Fedus, Zoph, and Shazeer, Switch Transformers](https://www.jmlr.org/beta/papers/v23/21-0998.html)

## Architectural variants

**Fine-grained experts.** Instead of 8 experts of width $F$ with top-2 routing, use 64 experts of width $F/8$ with top-16 routing: both total expert parameters and active FFN multiply-adds are matched, while the number of possible subsets grows from $\binom82=28$ to $\binom{64}{16}$, allowing more flexible specialization (DeepSeekMoE; Dai et al., 2024). Smaller experts are less hardware-efficient individually, which grouped GEMMs mitigate.

**Shared experts.** One or a few experts process every token, capturing common knowledge, while routed experts specialize; this reduces redundancy among routed experts. DeepSeek-V3 combines one shared expert with 256 fine-grained routed experts and top-8 routing.

**Which layers.** Some models make every FFN an MoE layer; others alternate dense and MoE layers, or keep the first few layers dense, since early-layer routing is less useful and less stable.

**Upcycling.** A trained dense model can initialize an MoE by copying its FFN into every expert and adding a freshly initialized router, then continuing training (sparse upcycling; Komatsuzaki et al., 2023), which reuses the dense model's compute.

**Beyond FFN experts.** Mixture-of-depths routes tokens around whole blocks, letting the model skip computation for easy tokens. Early exit (Chapter 44) stops computation for confident tokens. Mixtures of attention heads and of adapters (for multitask fine-tuning) apply the same routing idea elsewhere.

## Training and inference costs

**Memory and optimizer state.** All experts must be stored with their gradients and optimizer states, so memory scales with total parameters even though compute scales with active parameters: an MoE with 8 times the parameters of its dense counterpart needs about 8 times the optimizer state. Sharding experts across devices (expert parallelism) gives each device ownership of a subset of experts and their optimizer states, which is why MoE training combines expert parallelism with data and tensor parallelism rather than replicating experts. Generic fully sharded data parallelism (ZeRO-3) alone is a poor fit, because every device would gather every expert's weights each step even though each uses few of them.

**Gradient noise.** Each expert sees only the tokens routed to it, so its effective batch size is roughly $kT/E$, smaller than the global batch. Rarely used experts receive noisy updates; larger batches help MoE models more than dense ones.

**Why MoE may underperform its FLOP advantage.** Communication (all-to-all twice per MoE layer), load imbalance (the slowest expert determines the step time), padding and dropped tokens, small-matrix inefficiency, and the router itself all consume time not counted in FLOPs. Model FLOPs utilization of MoE training is typically lower than that of dense training.

**Inference.** At decode time, each token activates $k$ experts, but a batch of tokens activates many different experts, so the weights of nearly all experts must be read from memory every step once the batch is large: memory bandwidth scales with total, not active, parameters, and MoE decode is efficient only with large batches that amortize those reads. The whole model must be resident (or offloaded with latency penalties), so serving needs memory for total parameters. Expert parallelism at inference spreads experts across devices; popular experts can be replicated to balance load. Unlike the KV cache, expert outputs are not cached across steps. For latency-critical single-stream serving, an MoE's active-parameter advantage shows up mainly in prefill, while decode remains bandwidth-bound on the experts it touches.

## A precise gradient model for routing

An MoE has two kinds of parameters: expert weights that compute candidate transformations and router weights that choose and combine them. There are also two distinct normalizations: a probability distribution over all experts and an optional renormalization over the selected subset. Many superficially contradictory explanations of router learning come from silently switching between these conventions.

### The full-softmax gate and the selected-set gate

Consider one token, scalar expert outputs $v_e$ and router logits $s_e$. Let $p_e=\exp(s_e)/\sum_j\exp(s_j)$, and hold the selected set $T$ fixed while differentiating away from a ranking tie. With unnormalized selected probabilities,

```math
y=\sum_{e\in T}p_ev_e,\qquad
\frac{\partial y}{\partial s_j}=p_j\big(\mathbf{1}\lbrace j\in T\rbrace v_j-y\big).
```

An unselected expert's weights receive no gradient because its output was not evaluated. However, its router logit has derivative $-p_jy$, which is generally nonzero. That path comes from the denominator of the full softmax. Saying "an unselected expert gets no gradient" must therefore specify expert weights versus router logits.

With selected-set renormalization, the gate is instead $g_e=\exp(s_e)/\sum_{j\in T}\exp(s_j)$ for $e\in T$. All unselected logits cancel out of the function locally, so their task derivatives are zero. The selected derivatives have the same softmax form restricted to $T$. For top-1, the only gate is one, and the task derivative through its value is zero. Auxiliary objectives, stochastic routing estimators or a different gate convention are needed to train the router through other paths.

At a tie where membership changes, this piecewise derivative does not describe the discrete change of the selected set. Autograd normally differentiates the selected computation, not a distribution over alternative subsets. Noise can cause exploration, but adding noise does not automatically turn the usual backward pass into an unbiased derivative of a hard discrete-routing expectation. State the training rule when making such a claim.

### A worked router derivative

Take logits $(2,0,-1)$, top-1 selection and selected output value 3. Under the full-softmax convention, the output is $3p_0$ and the derivative into logit 2 is $-3p_0p_2$, even though expert 2 was not run. Under selected-set renormalization, the output is exactly 3 and every local router derivative is zero. Both systems route the token to the same expert and have the same expert-weight gradient up to the gate scaling, but have very different router-learning signals.

The distinction becomes operational when porting a checkpoint or reproducing a paper. A layer can have the expected top-$`k`$ indices, parameter count and output shape yet train differently because its gate normalization changed. The reference check later compares finite differences for both conventions while keeping the selected set away from a tie.

## What load-balancing losses do and do not optimize

### Deriving the surrogate's gradient

For top-1 routing over $E$ experts and $T$ tokens, let $f_e$ be hard assignment fractions and $P_e=T^{-1}\sum_t p_{te}$. During the backward pass, $f_e$ is treated as fixed. The unweighted Switch-style objective is $E\sum_e f_eP_e$. For a particular token's logit $s_{tj}$,

```math
\frac{\partial L_{\text{bal}}}{\partial s_{tj}}
=\frac ET p_{tj}\left(f_j-\sum_e f_ep_{te}\right).
```

An overloaded expert with $f_j$ above that token's probability-weighted average receives positive derivative, so a gradient-descent step tends to lower its logit. This is a local balancing pressure. It is not direct differentiation through the hard token counts, and it does not promise a unique globally balanced solution for the actual discontinuous routing process.

If $f=P$, then $E\sum_eP_e^2\ge1$, with equality at a uniform distribution. But hard argmax counts need not equal soft mean probabilities. For two experts, use five tokens with first-expert probabilities $(0.51,0.51,0.51,0.01,0.01)$. Then $f=(0.6,0.4)$ and $P=(0.31,0.69)$, producing

```math
2 f^\top P=2(0.6\cdot0.31+0.4\cdot0.69)=0.924.
```

This is below the uniform reference value 1. It is a feasible router output, not an arbitrary independent choice of $f$ and $P$. The familiar sum-of-squares proof applies to an additional approximation, not to the hard-routing surrogate in full generality. The correction matters when interpreting auxiliary-loss curves: a lower scalar is not automatically evidence of more even realized load.

### Batch balance, sequence balance and device balance

Equal global expert counts do not imply equal load in every sequence, microbatch or device group. A model can route all tokens of one language to one expert and a different language to another, achieving global balance while creating local bottlenecks or severe specialization. Conversely, forcing every short sequence to use every expert equally can fight useful token-dependent routing.

The unit of balancing should match the systems constraint being controlled. A dispatch group with $T$ tokens and $E$ experts has a particular capacity distribution; balancing statistics from a much larger gradient-accumulation window do not remove a microbatch overflow that already occurred. With several experts per device, device load is the sum of its experts' work, and expert sizes can differ. Counting assignments without weighting their computational cost can miss the straggler.

A route share needs a denominator. For $T$ tokens each proposing $k$ experts, there are $Tk$ proposed assignments. Count each expert's proposed assignments and divide by $Tk$ to get shares that sum to one. To describe where actual expert work landed, divide accepted counts by the total number accepted. Report dropped assignments divided by $Tk$ as a separate number. Also report how many tokens lost *all* their assignments, since the two drop metrics answer different questions.

With four tokens and top-2 routing, one expert receiving three proposals has share $3/8$. Suppose it accepts two and the other experts accept all five of their proposals. It then accounts for $2/7$ of actual assignments, and the layer dropped $1/8$ of its proposals. Reporting only the accepted share would hide the overflow. The Switch auxiliary loss defined earlier uses **top-1** proposal frequencies over tokens and is a separate quantity. For serving, inspect per-device counts, expert costs and service time as well, since these determine waiting and can differ even at the same global load.

### The z-loss fixes a softmax gauge, not every stability issue

Adding a common constant $c$ to all logits leaves the softmax unchanged, while the log-normalizer changes by $c$. A penalty on $(\log\sum_e e^{s_e})^2$ therefore controls a degree of freedom that the task probabilities do not identify. For any probability vector with strictly positive entries, logits $s_e=\log p_e$ have log-normalizer zero, even if the probabilities are extremely unequal. A near-deterministic router can therefore have zero z-loss.

This does not make the penalty useless. Common-logit drift and the numerical path through exponentials can matter in low precision. It does mean that the z-loss should not be described as a proof that score gaps remain small or that routing cannot collapse. Query/key normalization analogies can be misleading here: normalizing the scale of a vector and fixing a common softmax offset control different invariances.

## Capacity, dropping and causal dependence

### Capacity is a scheduling policy with a statistical consequence

With top-$`k`$ routing and equal-size experts, the mean assignment count is $kT/E$. An integer capacity convention might be $C=\lceil c kT/E\rceil$, but implementations differ in rounding, padding and which assignments count toward the limit. Specify whether capacity is per device, per dispatch group or per expert. A formula without this ownership definition cannot predict actual drops.

For assignment counts $n_e$, the number of dropped assignments under independent fixed capacities is $`\sum_e(n_e-C)_+`$. Divide by $kT$ to get an assignment-drop fraction. The fraction of *tokens* affected can be different: a top-2 token might lose one expert or both. Renormalizing surviving gates, preserving their original weights, routing to a fallback expert and bypassing via a residual path define different forward functions.

As a concrete example, four tokens choose two of four experts each, for eight assignments. If expert counts are $(3,2,2,1)$ and capacity is two per expert, one assignment is dropped: one eighth of assignments. This does not mean one eighth of tokens disappear. Exactly one token may lose one of its two transformations, while all four retain residual-stream representations. Quality analysis must inspect the affected token's contribution rather than interpreting a scheduling counter as a whole-example deletion rate.

### Batch-dependent capacity can leak future information

Even a token-choice router can become batch-dependent after a global overflow policy. Suppose an expert has one slot, two tokens request it, and a priority rule keeps the token with the larger router score. An earlier token's output can then depend on whether a later token is present and has a larger score. This introduces a forward dependency beyond the ordinary causal attention mask.

There are different valid operating choices. Capacity can be enforced in a prefix-consistent order, routing can be dropless, or training can explicitly accept a batch-coupled approximation and evaluate its train/serve discrepancy. What is invalid is to claim that causal attention alone proves the entire MoE decoder is causally independent when token selection or dropping inspects future tokens. A future-token perturbation test should include routing decisions and accepted assignments, not just the attention sublayer.

Expert-choice routing makes this issue especially visible: an expert selects its best tokens from a set. Fixing capacity equalizes selected counts, but tokens can receive a variable number of experts and selection can depend on other tokens. "Perfect balance" concerns filled expert slots, not equal per-token compute, causal consistency or equal latency across a heterogeneous device topology.

## Dispatch and combine as linear operators

Once a routing choice is fixed, token permutation has simple algebra. Let $M$ be a binary dispatch matrix with one row per accepted token-expert assignment and one column per input token. A token routed to two experts appears in two rows. Dispatch forms $MX$. Expert functions operate on grouped rows. A weighted combine matrix, built from the transpose routing map and gate weights, adds the resulting assignment outputs back into token order.

The transpose operation in backward is not generally an inverse permutation. Repeated tokens require accumulation of contributions from multiple experts. A common bug writes one expert's gradient over another instead of summing. For a token dispatched twice, the input gradient is the sum of two expert-path gradients, plus router paths when present. Sorting tokens changes storage order, not the mathematical sum.

Padding slots must not contribute to combine or to the loss. If each expert buffer has capacity $C$ but only $n_e< C$ valid assignments, feeding zeros through a biased expert can produce nonzero padded outputs; they still must be removed by validity metadata. Treat dispatch indices, segment lengths and inverse mappings as part of the layer's correctness contract, rather than as an interchangeable optimization.

![Expert dispatch repeats some tokens and the combine step must sum their contributions.](../diagrams/llm-expert-dispatch.pdf)

### Follow tokens through two expert ranks

**Interview prompt.** Two ranks own four experts. Rank 0 owns experts 0 and 3. Rank 1 owns experts 1 and 2. Assume the ranks already know the admission decisions, so count only the transfer of accepted token rows and their results. Rank 0 starts with tokens $x_0=2$ and $x_1=3$. Rank 1 starts with $x_2=5$. The router proposes the following pairs. Capacity is two per expert. Keep earlier assignments in the displayed order and leave the weights of surviving assignments unchanged. Each expert returns a scalar.

| Token | First expert and weight | Second expert and weight |
| --- | --- | --- |
| 0 | 2 with $3/4$ | 0 with $1/4$ |
| 1 | 2 with $1/2$ | 1 with $1/2$ |
| 2 | 1 with $3/4$ | 2 with $1/4$ |

Let the expert functions be $E_0(x)=2x+1$, $E_1(x)=3x+1$, $E_2(x)=4-x$, and $E_3(x)=x+7$. Find the packed expert inputs, the number of transfers in each direction and the final output.

**Worked answer.** Expert 0 keeps token 0. Expert 1 keeps tokens 1 and 2. Expert 2 sees three proposals and keeps tokens 0 and 1, dropping token 2's second assignment. Expert 3 receives none. The packed inputs in expert order are $(x_0)$, $(x_1,x_2)$, $(x_0,x_1)$, and an empty slice. The offsets are $(0,1,3,5)$ from the accepted counts $(1,2,2,0)$. Rank 0 has three remote assignments, all going to rank 1, and rank 1 has no accepted remote assignments. The results travel in the opposite direction, with three rows returning to rank 0.

For token 0, the weighted result is $(3/4)(4-2)+(1/4)(2\cdot2+1)=11/4$. For token 1 it is $(1/2)(4-3)+(1/2)(3\cdot3+1)=11/2$. For token 2 only expert 1 remains, giving $(3/4)(3\cdot5+1)=12$. A policy that renormalizes after dropping would return 16 for this last token, so the capacity contract must specify the combine rule. If the implementation evaluates two padded rows for expert 3, both return 7. Those outputs have no token index and must be masked. Expert 0 also produces nonzero output on its padded slot.

```python
from fractions import Fraction as Q
from itertools import accumulate

tokens = [(0, 2), (0, 3), (1, 5)]
routes = [[(2, Q(3, 4)), (0, Q(1, 4))],
          [(2, Q(1, 2)), (1, Q(1, 2))],
          [(1, Q(3, 4)), (2, Q(1, 4))]]
owner = [0, 1, 1, 0]
capacity = 2
queues = [[] for _ in owner]
dropped_slots = []
outbound = [[0, 0], [0, 0]]
for token, ((source, value), assignments) in enumerate(zip(tokens, routes)):
    for expert, weight in assignments:
        if len(queues[expert]) == capacity:
            dropped_slots.append((token, expert))
            continue
        queues[expert].append((token, value, weight))
        if source != owner[expert]:
            outbound[source][owner[expert]] += 1

counts = [len(queue) for queue in queues]
assert list(accumulate([0, *counts[:-1]])) == [0, 1, 3, 5]
assert counts == [1, 2, 2, 0] and dropped_slots == [(2, 2)]
assert outbound == [[0, 3], [0, 0]]

weights = [(2, 1), (3, 1), (-1, 4), (1, 7)]
combined = [Q(0) for _ in tokens]
returned = [[0, 0], [0, 0]]
for expert, (accepted, (slope, bias)) in enumerate(zip(queues, weights)):
    padded = accepted + [(None, 0, Q(1))] * (capacity - len(accepted))
    for token, value, gate in padded:
        result = slope * value + bias
        if token is None:
            continue
        source = tokens[token][0]
        if source != owner[expert]:
            returned[owner[expert]][source] += 1
        combined[token] += gate * result
assert returned == [[0, 0], [3, 0]]
assert combined == [Q(11, 4), Q(11, 2), Q(12)]
```

**Follow-up for a training design round.** Four groups own disjoint sets of experts, and each group uses eight ranks to split its expert matrices. With one copy of the layer, you need $4\cdot8=32$ ranks. Route tokens to the group owning their expert. Within that group, the eight tensor-parallel ranks collaborate on the expert matrix products. For instance, if each rank computes a partial output from a distinct slice of the hidden dimension, sum those partial outputs before combining experts. The group-to-group token exchange and the within-group reduction have different traffic patterns. Place the eight-rank groups on the fastest links available, then measure whether the expert exchange becomes the bottleneck across those groups. Replicating a popular expert can reduce remote traffic in serving, while consuming additional memory that may otherwise hold more concurrent requests' cached state.

## Parameter savings, active compute and memory traffic

### Match two budgets before comparing fine-grained experts

An expert with a SwiGLU intermediate width $F$ has approximately $3DF$ weights. A routed layer has total expert weights $3DEF$ and active expert multiply-add work proportional to $kF$ per token. Splitting each expert into $m$ experts of width $F/m$ and increasing the selected count from $k$ to $mk$ preserves both $EF$ and $kF$. Increasing the number of experts while changing only one of these quantities does not preserve both budgets.

For example, eight width-$`F`$ experts with top-2 routing and 64 width-$`F/8`$ experts with top-16 routing match both products. The number of possible subsets increases greatly, but that combinatorial count is not a proof of statistically independent functions, useful specialization or improved quality. Very small experts may have inefficient GEMMs, and the larger selected count can increase per-assignment routing and communication overhead even when arithmetic is matched.

### The expected union of experts in a decode batch

Assume each of $B$ tokens independently chooses a uniform size-$`k`$ subset from $E$ experts. An expert is untouched by one token with probability $1-k/E$, and untouched by all tokens with probability $(1-k/E)^B$. Linearity of expectation gives

```math
\mathbb E[U]=E\left[1-(1-k/E)^B\right].
```

This argument does not require independence between experts within one token's subset. It does require the stated token independence and uniform inclusion probabilities. Real routing can be skewed and correlated, so production traces should replace this model when available.

For top-2 of eight experts, a batch of four tokens touches about 5.47 experts in expectation. Increasing batch size raises the union toward eight, while also reusing each touched expert's weights across more tokens. The total weight bytes per batch and the weight bytes per generated token therefore tell different stories. It is incorrect to infer that large batches are intrinsically worse because more experts are touched; the relevant metric includes amortization, expert-GEMM size, cache traffic and the latency target.

Total model residency still uses all experts unless explicit offloading or ownership sharding changes the memory layout. Active parameters are a useful arithmetic approximation, not a claim that the model fits in memory like a dense network of that size. Communication and small-matrix efficiency explain why equal theoretical active FLOPs can produce different wall-clock costs.

### A worked deployment discussion

A team proposes doubling the expert count at fixed active width to improve quality without increasing serving cost. Start by writing total parameter bytes and peak resident memory, including replicas and KV cache. Then estimate the expert union at the intended batch distribution, rather than using batch size one for a throughput service. Inspect the network topology: an additional selected expert on another node can cost more than one on the local device. Finally compare matched-quality models at measured p50 and p99 latency, including imbalance and admission limits.

If quality improves but p99 latency worsens, increasing capacity may reduce dropping while increasing padding, and replication may relieve a hot expert while consuming memory needed for concurrent requests. A good answer identifies which resource is exhausted and what data would distinguish these explanations. "More capacity for the same FLOPs" is the start of the trade-off analysis, not its conclusion.

### Executable routing counterexamples

```python
# LLM-core derivation checks: router paths, balance surrogate and decode union.
def routing_derivation_checks():
    import numpy as np
    def softmax(s):
        p = np.exp(s-s.max()); return p/p.sum()
    s = np.array([2., 0., -1.]); p = softmax(s)
    def y(a, renormalize):
        prob = softmax(a); chosen = np.argmax(prob)
        return 3. if renormalize else 3.*prob[chosen]
    h = 1e-6; direction = np.array([0.,0.,1.])
    unselected = (y(s+h*direction,False)-y(s-h*direction,False))/(2*h)
    assert np.isclose(unselected, -3*p[0]*p[2])
    assert (y(s+h*direction,True)-y(s-h*direction,True)) == 0
    # Top-2, with a strictly separated selection boundary and unequal outputs.
    expert_value = np.array([3., 1., -2.])
    selected = np.array([0, 1])

    def top_two_output(logits, normalize_selected):
        if normalize_selected:
            return softmax(logits[selected]) @ expert_value[selected]
        return softmax(logits)[selected] @ expert_value[selected]

    for normalize_selected in (False, True):
        output = top_two_output(s, normalize_selected)
        expected = np.zeros_like(s)
        if normalize_selected:
            expected[selected] = softmax(s[selected]) * (expert_value[selected] - output)
        else:
            expected = -p * output
            expected[selected] += p[selected] * expert_value[selected]
        for j, perturbation in enumerate(np.eye(len(s)) * h):
            plus = top_two_output(s + perturbation, normalize_selected)
            minus = top_two_output(s - perturbation, normalize_selected)
            np.testing.assert_allclose((plus - minus) / (2 * h), expected[j], atol=1e-8)

    prob0 = np.array([.51,.51,.51,.01,.01])
    fractions = np.array([(prob0>.5).mean(), (prob0<.5).mean()])
    means = np.array([prob0.mean(),1-prob0.mean()])
    balance = 2*fractions@means
    assert np.isclose(balance,.924) and balance < 1
    peaked = np.array([.999,.001]); logits = np.log(peaked)
    assert abs(np.log(np.exp(logits).sum())) < 1e-12  # zero z-loss, severe imbalance
    from itertools import product, combinations
    choices = list(combinations(range(4),2))
    exact = np.mean([len(set(a)|set(b)) for a,b in product(choices,repeat=2)])
    assert np.isclose(exact,4*(1-(1-2/4)**2))
    print('Routing: unselected-logit gradient',unselected,'balance',balance,
          'exact two-token expert union',exact)
routing_derivation_checks()
```

## Why routed capacity helps: theory and scaling laws

The sections above explain how an MoE layer works and what it costs. A researcher deciding *whether* and *how* to use one needs two further kinds of knowledge: a mechanism that says when experts can learn something a dense layer cannot, and empirical laws that say how loss depends on the number, size and sparsity of experts at a given compute budget.

### A clustering account of when experts help

Chen et al. (2022) gave the first analysis of why a trained MoE layer does not collapse into one model and when it beats a single expert. Their setting is a classification problem with intrinsic cluster structure: each input belongs to one of several clusters, identified by a cluster-centre feature, and within each cluster the label is determined by a different signal direction. A single two-layer nonlinear network has difficulty because the label rule changes between clusters; they prove that, for their data distribution, a single expert of the kind considered cannot reach high test accuracy. An MoE whose experts are two-layer nonlinear networks and whose router is linear can: gradient training makes the router learn the cluster-centre features, so it divides the problem into per-cluster subproblems, each of which is close to linear and is learned by one expert. Their experiments also suggest the two ingredients are necessary: without cluster structure there is nothing for the router to exploit, and with linear experts the mixture is again a linear model and cannot represent the piecewise rule.

The analysis is a stylised existence result, not a description of language-model training, but it gives the right questions for an empirical study. Does routing correlate with recognisable structure in the data? OLMoE (Muennighoff et al., 2024) measured exactly this in an open 7-billion-parameter model with 64 experts per layer and 8 active: routing *saturates* early in pretraining (measured by how many expert assignments at checkpoints from 1 to 40 percent of training already match those of the final model), experts are rarely co-activated, and experts show domain and vocabulary specialisation. The same study found that shared experts and sparse upcycling helped less than earlier reports suggested, which is a reminder that design choices validated in one regime need re-measurement in another.

### Scaling laws for routed language models

A dense-model scaling law expresses the loss after training as a function of parameters $N$ and training tokens $D$ (Chapter 12). For MoE layers there are more variables: the **expansion rate** $E=N_{\mathrm{MoE}}/N_{\mathrm{ff}}$, the ratio of the parameters in an MoE layer to those of the dense feed-forward layer it replaces (for experts of standard size this is the number of experts), and the **granularity** $G=d_{\mathrm{ff}}/d_{\mathrm{expert}}$, how many times smaller each expert is than the dense feed-forward width. A token is routed to $G$ fine-grained experts, so active parameters do not depend on $G$, and the number of experts is $GE$.

Clark et al. (2022) fitted the first unified law for routed models, at a fixed 130 billion training tokens:

```math
\mathcal{L}(N,E)=\Big(\frac{10^{d/a}}{N}\Big)^{a}\Big(\frac{1}{E}\Big)^{b+c\log N}.
```

The interaction term $c\log N$ was positive in their fit, so the benefit of more experts shrank as the dense size grew, and they concluded that routing helps less at large scale. Krajewski et al. (2024) argued that the conclusion came from holding $D$ fixed, which undertrains large models, and fitted a law that varies $N$, $D$ and $G$ at a fixed expansion rate $E=64$:

```math
\mathcal{L}(N,D,G)=c+\Big(\frac{g}{G^{\gamma}}+a\Big)\frac{1}{N^{\alpha}}+\frac{b}{D^{\beta}},
```

with fitted values $a=18.1$, $\alpha=0.115$, $b=30.8$, $\beta=0.147$, $g=2.1$, $\gamma=0.58$ and $c=0.47$ (for dense models $a=16.3$, $\alpha=0.126$, $b=26.7$, $\beta=0.127$). Granularity enters only through the coefficient of the parameter term, and the constant $a$ keeps infinite granularity from reaching the irreducible loss. Finer experts are not free: routing costs grow with the number of experts, which the authors model by counting training FLOPs as

```math
F=\big(12d_{\mathrm{model}}^2c_f+d_{\mathrm{model}}EGc_r\big)\cdot D\cdot n_{\mathrm{layers}},\qquad c_f=6,\ c_r=14,
```

where $12d_{\mathrm{model}}^2$ is the active parameter count of a block and the second term counts the router projection plus dispatch and combine. Minimising $\mathcal{L}$ subject to $F$ fixed, with their architectural constraints $d_{\mathrm{model}}=64n_{\mathrm{layers}}$ and $N=d_{\mathrm{model}}^2(8E+4)n_{\mathrm{layers}}$, gives their compute-optimal table, in which the best granularity rises from 8 to 64 as the budget grows from about $3\times10^{18}$ to $5\times10^{25}$ FLOPs and the MoE beats the dense model at every budget, by a margin that widens with scale.

The laboratory reproduces this calculation. With $N$ taken as the total non-embedding parameter count defined by their constraint (the paper writes such a model as 64 times 100M, the expansion rate times the active size), the FLOP formula reproduces their table to within 1 percent and the fitted law reproduces their losses to within 0.02; a grid search over depth and granularity then gives a best $G$ of 16 at $10^{20}$ FLOPs and 32 at $10^{22}$ and $10^{24}$, consistent with their table, and predicted losses of 2.56, 2.02 and 1.61 against 3.01, 2.37 and 1.89 for the dense law at the same budgets. Two caveats travel with these numbers. The fit holds the expansion rate at 64 and comes from models far smaller than the largest budgets in the table, so the large-budget rows are extrapolations. And it counts FLOPs: the same paper reports a wall-clock experiment in which $G=8$ trained faster than $G=16$ because routing overhead dominated, so the hardware and kernel implementation can move the optimum.

Later laws add the remaining constraints. Abnar et al. (2025) define sparsity as the fraction of inactive parameters and find that, under a fixed total-parameter or compute constraint, there is an optimal sparsity level that improves both training efficiency and downstream performance. Ludziejewski et al. (2025) fit joint laws for dense and MoE models in active parameters, data and number of experts, from over 280 runs with up to 2.7 billion active and 5 billion total parameters, and conclude that under a fixed memory budget as well as a compute budget an MoE can be *more* memory-efficient than a dense model, contrary to the common assumption. The Kimi K2 report (2025) fitted a sparsity law with 8 active experts and one shared expert while varying the total, defining sparsity as total over active experts; at a validation loss of 1.5, sparsity 48 needed 1.69, 1.39 and 1.15 times fewer FLOPs than sparsity 8, 16 and 32, and the team stopped at 48 (384 experts) because of infrastructure cost. The common lesson is that at fixed compute, more and smaller experts with higher sparsity lower the loss, with diminishing returns and with costs that a FLOP-based law does not see: memory capacity, all-to-all communication, small-matrix inefficiency and serving batch size.

## Gating functions beyond softmax top-$`k`$

The router's score function and gate normalisation are design choices with measurable consequences (the gradient section above showed two conventions with different learning signals). Three alternatives are now common enough to be asked about.

**Sigmoid affinities with normalised gates.** DeepSeek-V3 computes each token-to-expert affinity independently as $s_{i,t}=\sigma(u_t^\top e_i)$, where $e_i$ is a learned centroid for expert $i$, selects the top-$`K`$ experts by $s_{i,t}+b_i$ (the balancing bias, below), and normalises only the selected affinities to obtain gates, $`g_{i,t}=s_{i,t}/\sum_{j\in\mathcal{T}_t}s_{j,t}`$. With softmax over 256 experts, every probability is pushed toward $1/256$ and the scores of different experts compete through the shared denominator; independent sigmoids keep each affinity on a fixed scale regardless of the number of experts, and normalising over the selected set restores a convex combination. The selection bias is kept out of the gate, so the balancing mechanism changes *which* experts are used without changing the weights the language-modelling loss sees.

**ReLU routing.** ReMoE (Wang, Zhu and Chen, 2024) replaces top-$`k`$ with $g=\mathrm{ReLU}(W_rx)$. The gate of an expert reaches zero continuously, so the router is differentiable everywhere except at zero, there is no discontinuous change of the selected set, and the number of active experts varies by token and layer. Sparsity is controlled by an $L_1$ penalty on the gates whose coefficient is adapted during training to reach a target average number of active experts, with a load-balancing term folded into the regulariser. The authors report gains over top-$`k`$ routing across model sizes, expert counts and granularities, and better scaling in the number of experts; the price is that per-token compute is no longer fixed, which complicates capacity planning.

**Soft MoE.** Puigcerver et al. (2023) remove discrete assignment altogether. For $n$ tokens $X$ and $s$ expert slots with learned slot parameters $\Phi$, the dispatch weights are a softmax over *tokens* for each slot, $`D=\mathrm{softmax}_{\mathrm{col}}(X\Phi)`$, each slot receives the mixture $\tilde X=D^\top X$, each expert processes its slots, and the combine weights are a softmax over *slots* for each token, $`C=\mathrm{softmax}_{\mathrm{row}}(X\Phi)`$, giving $Y=C\thinspace\mathrm{Experts}(\tilde X)$. Nothing is dropped and everything is differentiable, which removed the balancing and stability problems in their vision experiments. Each slot, however, is a mixture over the whole sequence, so a slot's input depends on future tokens; Soft MoE does not apply directly to causal decoders, which is why it is used in encoders and vision models.

## Balancing: its scope, and the bias as a feedback controller

### How the balancing scope affects specialization

The Switch loss $E\sum_ef_eP_e$ is computed over some set of tokens, and the choice of set changes the optimum. In data- and pipeline-parallel training, the loss has usually been computed per micro-batch and averaged across ranks. Qiu et al. (2025) pointed out that a micro-batch for a large model holds only a few sequences, so micro-batch balancing is close to sequence-level balancing: it asks every sequence, including a sequence of pure code, to use all experts evenly. Expert specialisation by domain becomes a violation of the constraint.

The arithmetic is simple. Suppose each micro-batch holds one domain, and a specialised router sends every domain's tokens uniformly to its own $m$ of the $E$ experts. Within a micro-batch $f_e=P_e=1/m$ on those experts, so the micro-batch loss is $E\cdot m\cdot m^{-2}=E/m$; averaged over a global batch containing all domains equally, every expert has $f_e=P_e=1/E$ and the loss is 1, the uniform reference value. With two domains and eight experts, the specialized router gives a loss of 2 within either microbatch and 1 when the statistics are computed over the combined batch. The laboratory trains per-domain routing distributions against a task in which experts 0–3 suit one domain and 4–7 the other: with the balancing term computed per micro-batch the router keeps only 60 percent of each domain's mass on its own experts; computed globally it reaches 99.7 percent while the global balance loss stays near its uniform reference value of 1. Qiu et al. synchronise the expert frequencies across micro-batches before computing the loss, report better pretraining perplexity and downstream results in models up to 42.8 billion total parameters trained on 400 billion tokens, and observe much stronger domain specialisation; the Qwen3 MoE models adopted the global-batch loss.

### The auxiliary-loss-free bias is an integral controller

DeepSeek-V3's balancing rule adds a bias $b_i$ to each expert's affinity for selection only, and after each step lowers $b_i$ by $\gamma$ if expert $i$ was overloaded and raises it by $\gamma$ if underloaded. In control terms the load error is the measured signal and $b$ integrates its sign. Two properties follow. If an expert is preferred by a logit margin $\Delta$ over the rest, the bias needs on the order of $\Delta/\gamma$ steps to cancel it, so $\gamma$ sets the response time. A zero load error permits no update under a sign rule with zero at equality. With noisy loads or preferences that fall between two update levels, the bias can keep crossing the selection boundary. Larger steps can move more tokens at once and give larger load fluctuations, as in the example below. The laboratory runs the controller on 16 experts with built-in preferences of up to 1.5 logits and 4,096 tokens per step: the largest load relative to the mean starts near 2.4 and falls below 1.15 after 602 steps for $\gamma=10^{-3}$, 65 steps for $10^{-2}$ and 10 steps for $10^{-1}$, while the average over the last 500 steps is 1.077, 1.087 and 1.174. Small $\gamma$ is slow but precise; large $\gamma$ is fast but oscillates. DeepSeek-V3 used $\gamma=0.001$ for the first 14.3 trillion tokens and $\gamma=0$ for the last 500 billion, freezing routing during the final phase, together with a sequence-wise balance loss of weight $10^{-4}$ that only prevents extreme imbalance within single sequences.

## Routing during fine-tuning and reinforcement learning

Policy-gradient fine-tuning of language models (Chapters 29 and 36) weights each token by an importance ratio $w_t=\pi_\theta(y_t\mid\cdot)/\pi_{\mathrm{old}}(y_t\mid\cdot)$ between the policy being updated and the one that generated the sample, and clips it. The method assumes that a small parameter change makes a small change in $\log\pi$. Top-$`k`$ routing breaks that assumption locally. For a token whose $k$-th and $(k+1)$-th router scores differ by a margin $\Gamma$, any perturbation of the scores larger than about $\Gamma$ swaps an expert, and the token's output jumps by a gate-weighted difference of two expert outputs, an $O(1)$ change, whereas tokens far from a tie change by $O(\varepsilon)$. Because margins near zero occur with positive density, the fraction of tokens that flip grows in proportion to the perturbation size, and across many MoE layers a token is likely to flip somewhere.

The laboratory makes this concrete with one layer of 64 experts and top-8 routing on 4,000 tokens. A perturbation of the router logits of standard deviation $10^{-3}$ changes the selected set for 0.8 percent of tokens, and their log-probability ratio moves by 0.075 on average against $2.6\times10^{-4}$ for the other tokens, about 290 times more; at $10^{-2}$, 7.6 percent of tokens flip. If 0.8 percent flip per layer independently, a 48-layer model flips at least one layer for $1-0.992^{48}\approx32$ percent of tokens. Re-running the perturbed router with the *original* expert sets ("routing replay") brings every token back to the small, continuous change.

Two sources produce such perturbations in practice. One is the update itself: the GSPO report (Zheng et al., 2025) measured that after each gradient step of reinforcement learning on the 48-layer Qwen3-30B-A3B model, roughly 10 percent of the activated experts for the same rollout differ between the new and old policies, which made token-level ratios unstable; GRPO needed Routing Replay, caching the old policy's experts and reusing them when computing ratios, to converge, while GSPO's sequence-level ratio removed the need for it. The other is the system: rollouts are generated by an inference engine and gradients computed by a training engine with different kernels and precision. Ma et al. (2025) found routing differences between the two, and even across repeated forward passes under identical conditions, and proposed Rollout Routing Replay (R3), which records the inference engine's routing and replays it in training; they report a large reduction in training–inference KL divergence and the prevention of training collapse, outperforming GSPO and truncated importance sampling in their settings. Freezing or replaying routing trades a biased gradient for the router (it no longer sees the effect of changing its own choices on the ratio) for stability of everything else; which bias is acceptable is an empirical question that these papers answer only for their models.

## Communication: node-limited routing

With experts spread over many nodes, a token's top-$`k`$ experts usually live on several nodes, and inter-node bandwidth is the scarce resource. DeepSeek-V3 places its 256 routed experts on 64 GPUs in 8 nodes and limits each token to at most $M=4$ nodes, chosen by the sum of the highest $K_r/M$ affinities on each node, before choosing the top-8 experts among those nodes. The constraint binds often. If a token's 8 experts were uniform among 256, a given node holding 32 of them would be missed with probability $\binom{224}{8}/\binom{256}{8}$, so the expected number of nodes touched is $8\big(1-\binom{224}{8}/\binom{256}{8}\big)\approx5.30$; the laboratory confirms 5.30 by simulation and finds that 83 percent of tokens would touch more than four nodes. The report's bandwidth arithmetic explains the choice: NVLink within a node offers about 160 GB/s against 50 GB/s for InfiniBand between nodes, so each token is sent once over InfiniBand to each target node and forwarded over NVLink to the GPUs holding its experts; with an average of 3.2 experts per node reachable at no extra cost, the authors note that the expert count per token could rise to 13 at the same communication cost. Routing constraints of this kind are part of the architecture: they change which expert combinations a token can use, and a checkpoint trained with them should be served with compatible routing.

## MoE configurations of 2024–2026

The table lists configurations taken from the technical reports and model cards cited in this chapter. "Sparsity" is total routed experts divided by experts selected per token.

| Model | Routed experts | Selected | Shared | Sparsity | Total / active parameters |
|---|---:|---:|---:|---:|---|
| Mixtral 8x7B (2024) | 8 | 2 | 0 | 4 | 47B / 13B |
| OLMoE-1B-7B (2024) | 64 | 8 | 0 | 8 | 7B / 1B |
| DeepSeek-V3 (2024) | 256 | 8 | 1 | 32 | 671B / 37B |
| Qwen3-235B-A22B (2025) | 128 | 8 | 0 | 16 | 235B / 22B |
| gpt-oss-120b (2025) | 128 | 4 | 0 | 32 | 116.8B / 5.1B |
| Kimi K2 (2025) | 384 | 8 | 1 | 48 | 1.04T / 32.6B |
| Qwen3-Next-80B-A3B (2025) | 512 | 10 | 1 | 51.2 | 80B / 3B |

Three trends are visible. Experts became smaller and more numerous, as the fine-grained scaling law recommends. Sparsity rose from 4 to about 50, so the active fraction of parameters fell to a few percent (5.5 percent for DeepSeek-V3, 4.4 percent for gpt-oss-120b, under 4 percent for Qwen3-Next). And there is no consensus on shared experts: DeepSeek-V3, Kimi K2 and Qwen3-Next keep one, while Qwen3 and OLMoE found them unnecessary. Gating also varies: softmax over the selected experts in gpt-oss, sigmoid affinities with normalisation in DeepSeek-V3, and global-batch balancing in Qwen3.

## Implementation laboratory

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

class MoE(nn.Module):
    def __init__(self, D, F_hidden, E, k, capacity_factor=1.25):
        super().__init__()
        self.E, self.k, self.cf = E, k, capacity_factor
        self.router = nn.Linear(D, E, bias=False)
        self.w_in = nn.Parameter(torch.randn(E, D, 2 * F_hidden) * D ** -0.5)    # SwiGLU experts
        self.w_out = nn.Parameter(torch.randn(E, F_hidden, D) * F_hidden ** -0.5)
    def forward(self, x):                                   # x: (T, D) tokens
        T, D = x.shape
        if T == 0:
            raise ValueError("the reference router expects at least one token")
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = F.linear(x.float(), self.router.weight.float())
        probs = logits.softmax(-1)
        # Stable descending sort gives lower expert indices priority on ties.
        # This small reference sorts all logits. A production kernel can use selection.
        idx = torch.argsort(logits, dim=-1, descending=True, stable=True)[:, :self.k]
        gate = logits.gather(-1, idx).softmax(-1)           # (T, k), selected-set convention
        capacity = int(self.cf * self.k * T / self.E)
        # Flatten (token, slot) assignments and sort by expert.
        flat_e = idx.reshape(-1)
        flat_t = torch.arange(T, device=x.device).repeat_interleave(self.k)
        flat_g = gate.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        flat_e, flat_t, flat_g = flat_e[order], flat_t[order], flat_g[order]
        # Position of each assignment within its expert's queue; drop beyond capacity.
        pos_in_e = torch.arange(len(flat_e), device=x.device) - torch.searchsorted(flat_e, flat_e)
        keep = pos_in_e < capacity
        y = torch.zeros_like(x)
        for e in range(self.E):                             # a grouped GEMM in a real kernel
            m = keep & (flat_e == e)
            if m.any():
                t = flat_t[m]
                g_, u = (x[t] @ self.w_in[e]).chunk(2, -1)
                y.index_add_(0, t, flat_g[m, None].to(x.dtype) * ((F.silu(g_) * u) @ self.w_out[e]))
        # Switch-style load-balancing loss on top-1 fractions and mean probabilities.
        f = torch.bincount(idx[:, 0], minlength=self.E).float() / T
        P = probs.mean(0)
        aux = self.E * (f * P).sum()
        z_loss = torch.logsumexp(logits, -1).pow(2).mean()
        dropped = (~keep).float().mean()
        return y, aux, z_loss, dropped, torch.bincount(flat_e, minlength=self.E)

D, Fh, E, k, T = 64, 128, 8, 2, 1024
moe = MoE(D, Fh, E, k)
x = torch.randn(T, D)
y, aux, z, dropped, load = moe(x)
print("output", y.shape, " aux", round(aux.item(), 3), " z-loss", round(z.item(), 3), " dropped", round(dropped.item(), 3))
print("expert loads:", load.tolist())
with torch.no_grad():
    saved_router = moe.router.weight.clone()
    moe.router.weight.zero_()
    _, _, _, _, tied_load = moe(x[:3])
    torch.testing.assert_close(tied_load, torch.tensor([3, 3, 0, 0, 0, 0, 0, 0]))
    moe.router.weight.copy_(saved_router)

# Total versus active parameters for this layer.
per_expert = D * 2 * Fh + Fh * D
print("total expert params:", E * per_expert, " active per token:", k * per_expert, " router:", D * E)

# Gradients reach the router through the gate values, and only chosen experts get gradients.
moe.zero_grad(); y, aux, *_ = moe(x[:4]); (y.sum() + 0.01 * aux).backward()
print("router grad norm:", moe.router.weight.grad.norm().item())
used = set(moe.router(x[:4]).topk(k, -1).indices.flatten().tolist())
print("experts with nonzero grads:", sorted(e for e in range(E) if moe.w_in.grad[e].abs().sum() > 0), " routed:", sorted(used))

# With capacity one the first token wins a two-token collision.
collision = MoE(D=2, F_hidden=1, E=2, k=1, capacity_factor=1.0)
with torch.no_grad():
    collision.router.weight.copy_(torch.tensor([[2.0, 0.0], [-2.0, 0.0]]))
    collision.w_in.fill_(1)
    collision.w_out.fill_(1)
collision_x = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
collision_y, _, _, fraction, proposed = collision(collision_x)
torch.testing.assert_close(proposed, torch.tensor([2, 0]))
torch.testing.assert_close(fraction, torch.tensor(0.5))
torch.testing.assert_close(collision_y[0], F.silu(torch.ones(2)))
torch.testing.assert_close(collision_y[1], torch.zeros(2))

# Load imbalance with and without the auxiliary loss (a toy run; the size of the effect depends on the setup).
def train(alpha, steps=300):
    torch.manual_seed(1); m = MoE(D, Fh, E, k); opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    X = torch.randn(2048, D); Y = torch.randn(2048, D)
    with torch.no_grad(): m.router.weight[0] += 0.3 * X[:64].mean(0) * 50   # tilt the router toward expert 0 at the start
    for _ in range(steps):
        yb, aux, zl, *_ = m(X); loss = F.mse_loss(yb, Y) + alpha * aux + 1e-3 * zl
        opt.zero_grad(); loss.backward(); opt.step()
    load = m(X)[4].float(); return (load.std() / load.mean()).item()
print("coefficient of variation of loads: no balancing", round(train(0.0), 3), " alpha=0.5", round(train(0.5), 3))
```

### Laboratory: scaling laws, balancing, routing stability and communication

The block below reproduces the fine-grained scaling-law table of Krajewski et al. from their published coefficients and searches for the compute-optimal granularity; trains per-domain routing distributions under micro-batch and global-batch balancing; runs the auxiliary-loss-free bias controller at three update speeds; perturbs router logits to measure expert-set flips and their effect on log-probability ratios, with and without routing replay; and counts the nodes touched under uniform top-8 routing. Every number quoted in the theory sections above is printed here. Each check uses its own seeded generator, and the block takes about 15 seconds on a CPU.

```python
# MoE theory checks: the fine-grained scaling law, micro- vs global-batch balancing, the bias
# controller, routing flips under small perturbations, and node-limited routing.
import math
from math import comb
import numpy as np


def p20_lab_scaling_law():
    # Krajewski et al. (2024), Table 1 coefficients; N = total non-embedding parameters
    # d^2 (8E + 4) n_layers with d = 64 n_layers and E = 64; FLOPs include routing (c_f = 6, c_r = 14).
    a, al, b, be, g, ga, c = 18.1, 0.115, 30.8, 0.147, 2.1, 0.58, 0.47
    E = 64
    loss = lambda N, D, G: c + (g / G ** ga + a) / N ** al + b / D ** be
    def config(layers):
        d = 64 * layers
        return d, d * d * (8 * E + 4) * layers, 12 * d * d * layers
    table = [(100e6, 4.37e9, 8, 2.95e18, 3.133), (1e9, 28.94e9, 16, 1.93e20, 2.491),
             (7e9, 137.6e9, 32, 6.46e21, 2.076), (1e12, 7.94e12, 64, 4.97e25, 1.367)]
    for n_act, D, G, F_tab, L_tab in table:
        layers = (n_act / (12 * 64 ** 2)) ** (1 / 3); d, N, _ = config(layers)
        F = (12 * d * d * 6 + d * E * G * 14) * D * layers
        print(f"A table row N_act={n_act:.0e}: FLOPs {F:.3g} (paper {F_tab:.3g}), loss {loss(N, D, G):.3f} (paper {L_tab})")
        assert abs(F / F_tab - 1) < 0.01 and abs(loss(N, D, G) - L_tab) < 0.03
    for F in (1e20, 1e22, 1e24):                   # compute-optimal granularity by grid search
        best = None
        for layers in np.linspace(4, 400, 1200):
            for G in (1, 2, 4, 8, 16, 32, 64, 128):
                d, N, _ = config(layers)
                D = F / ((12 * d * d * 6 + d * E * G * 14) * layers)
                cand = (loss(N, D, G), G, 12 * d * d * layers, D)
                best = min(best, cand) if best else cand
        dense = min(c + 16.3 / (12 * (64 * L) ** 2 * L) ** 0.126 + 26.7 / (F / (6 * 12 * (64 * L) ** 2 * L)) ** 0.127
                    for L in np.linspace(4, 400, 4000))
        print(f"A budget {F:.0e}: best G = {best[1]}, active params {best[2]:.2g}, tokens {best[3]:.2g}, "
              f"MoE loss {best[0]:.3f}, dense loss {dense:.3f}")


def p20_lab_balance_scope():
    # Two domains, eight experts; experts 0-3 suit domain A and 4-7 suit domain B.
    # Each micro-batch holds one domain; compare the Switch loss computed per micro-batch and globally.
    rng = np.random.default_rng(2002)
    q = np.where(np.arange(8)[None, :] < 4, [[1.0], [0.6]], [[0.6], [1.0]])
    E = 8
    def run(scope, alpha=0.5, steps=3000, lr=0.5):
        z = 0.01 * rng.normal(size=(2, E))
        for _ in range(steps):
            p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
            grad_task = -q                                         # d(-sum p q)/dp
            if scope == "micro":                                  # E sum_e p_e^2 per domain
                grad_bal = 2 * E * p
            else:                                                  # E sum_e pbar_e^2 with pbar = mean over domains
                grad_bal = np.repeat((2 * E * p.mean(0) / 2)[None, :], 2, 0)
            gp = grad_task + alpha * grad_bal
            gz = p * (gp - (p * gp).sum(1, keepdims=True))         # softmax chain rule
            z -= lr * gz
        p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        spec = (p[0, :4].sum() + p[1, 4:].sum()) / 2
        micro = E * (p ** 2).sum(1).mean(); glob = E * (p.mean(0) ** 2).sum()
        return spec, micro, glob
    for scope in ("micro", "global"):
        spec, micro, glob = run(scope)
        print(f"B {scope:6s}-batch balancing: mass on the domain's own experts {spec:.3f}, "
              f"micro-batch loss {micro:.3f}, global loss {glob:.3f}")
    p_spec = np.vstack([np.r_[np.full(4, .25), np.zeros(4)], np.r_[np.zeros(4), np.full(4, .25)]])
    print(f"B fully specialised routing: micro-batch loss {E * (p_spec ** 2).sum(1).mean():.2f}, global loss {E * (p_spec.mean(0) ** 2).sum():.2f}")


def p20_lab_bias_controller():
    # Auxiliary-loss-free balancing: b_e <- b_e - gamma * sign(load_e - mean load); selection uses s + b.
    rng = np.random.default_rng(2003)
    E, k, T = 16, 2, 4096
    pop = np.linspace(0, 1.5, E)                                   # some experts are intrinsically preferred
    for gamma in (1e-3, 1e-2, 1e-1):
        bias = np.zeros(E); hist = []
        for step in range(3000):
            s = rng.normal(size=(T, E)) + pop
            chosen = np.argpartition(-(s + bias), k, axis=1)[:, :k]
            load = np.bincount(chosen.ravel(), minlength=E) / (k * T / E)
            bias -= gamma * np.sign(load - 1.0)
            hist.append(load.max())
        hist = np.array(hist)
        first = int(np.argmax(hist < 1.15)) if (hist < 1.15).any() else -1
        print(f"C gamma={gamma:g}: max load / mean at step 0 {hist[0]:.2f}, steps to < 1.15: {first}, "
              f"mean over last 500 steps {hist[-500:].mean():.3f}")


def p20_lab_routing_flips():
    # A small perturbation of router logits (training vs inference engines, or one RL update) flips
    # the selected set for tokens near a tie; flipped tokens change far more than the others.
    rng = np.random.default_rng(2004)
    E, k, D, T, V = 64, 8, 32, 4000, 100
    Wr = rng.normal(size=(D, E)) / math.sqrt(D)
    W1 = rng.normal(size=(E, D, D)) / math.sqrt(D)
    head = rng.normal(size=(D, V)) / math.sqrt(D)
    x = rng.normal(size=(T, D)); y = rng.integers(0, V, size=T)
    def forward(logits, sets=None):
        if sets is None:
            sets = np.argsort(-logits, axis=1)[:, :k]
        gates = np.take_along_axis(logits, sets, 1); gates = np.exp(gates - gates.max(1, keepdims=True))
        gates /= gates.sum(1, keepdims=True)
        out = np.zeros((T, D))
        for j in range(k):
            out += gates[:, j:j + 1] * np.einsum('td,tde->te', x, W1[sets[:, j]])
        z = (x + out) @ head; z -= z.max(1, keepdims=True)
        logp = z[np.arange(T), y] - np.log(np.exp(z).sum(1))
        return np.sort(sets, 1), logp
    base_logits = x @ Wr
    s0, lp0 = forward(base_logits)
    for sigma in (1e-3, 1e-2):
        pert = base_logits + sigma * rng.normal(size=base_logits.shape)
        s1, lp1 = forward(pert)
        flipped = (s0 != s1).any(1)
        _, lp_replay = forward(pert, sets=s0)
        r = np.abs(lp1 - lp0)
        print(f"D noise {sigma:g}: tokens with a changed expert set {flipped.mean():.3f}; |log-ratio| flipped "
              f"{r[flipped].mean():.2e} vs unflipped {r[~flipped].mean():.2e}; with routing replay {np.abs(lp_replay - lp0).mean():.2e}")


def p20_lab_node_limit():
    # 256 routed experts on 8 nodes (32 each), top-8 uniform: how many nodes does a token touch?
    E, nodes, k = 256, 8, 8
    per = E // nodes
    p_untouched = comb(E - per, k) / comb(E, k)
    expected = nodes * (1 - p_untouched)
    rng = np.random.default_rng(2005)
    picks = np.argsort(rng.random((200000, E)), axis=1)[:, :k] // per
    distinct = np.array([len(set(r)) for r in picks])
    print(f"E expected nodes touched {expected:.3f} (Monte Carlo {distinct.mean():.3f}); "
          f"P(more than 4 nodes) = {(distinct > 4).mean():.3f}")
    assert abs(expected - distinct.mean()) < 0.01


for p20_lab in (p20_lab_scaling_law, p20_lab_balance_scope, p20_lab_bias_controller, p20_lab_routing_flips, p20_lab_node_limit):
    p20_lab()
```

## Interview questions with model answers

**"How does an MoE get more parameters without more compute?"** A router sends each token to $k$ of $E$ expert FFNs, so the layer stores $E$ experts' parameters but each token uses only $k$; compute per token scales with active parameters, memory with total parameters.

**"How does the router learn if top-$`k`$ is not differentiable?"** Through the gate values that weight the selected experts' outputs: their gradients flow into the router logits, raising the probability of experts whose outputs help. Unselected experts get no gradient from that token. With top-1 and renormalization the gate would be constant, so the raw probability is used.

**"What is router collapse and how is it prevented?"** Popular experts train faster and attract more tokens until a few dominate. Load-balancing auxiliary losses (like $E\sum_ef_eP_e$), bias-based balancing, capacity limits, noise, and z-loss keep routing spread out.

**"What is expert capacity?"** The per-expert buffer size, a capacity factor times the average load $kT/E$. Tokens beyond it are dropped (passed through the residual) or rerouted; higher capacity drops fewer tokens but wastes compute and memory.

**"Why is MoE inference memory-hungry and batch-sensitive?"** All experts must be resident, and a large batch touches most experts each step, so bandwidth scales with total parameters; small batches leave experts underutilized and large-matrix efficiency low.

**"Fine-grained versus coarse experts?"** Many small experts with larger $k$ give combinatorially more expert combinations at the same active compute and tend to improve quality, at the cost of smaller, less efficient matrix multiplications and more routing overhead.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Most frontier models are reported to be, or are known to be, mixtures of experts, so interviewers ask for parameter arithmetic, the reasoning behind balancing losses, and the systems consequences of sparse routing.

**Q1 (math). "Mixtral 8x7B has 47 billion parameters but uses about 13 billion per token. Derive both numbers."** Mixtral has 32 layers with $D=4096$, grouped-query attention with 32 query heads and 8 KV heads of dimension 128, and in each layer 8 SwiGLU experts of hidden size $F=14{,}336$, of which the router selects 2 per token; vocabulary $32{,}000$, untied embeddings. Per layer, attention has $2D^2+2D\cdot8\cdot128=41.9$ million parameters, each expert $3DF=176.2$ million, and the router $8D$. Total: $32\times(41.9+8\times176.2)$ million plus $2\times32{,}000\times4096=262$ million for embeddings, about $46.7$ billion. Active per token: $32\times(41.9+2\times176.2)$ million plus the embeddings, about $12.9$ billion. So compute per token is that of a 13B dense model, while memory must hold 47B parameters, which is the fundamental trade of a mixture of experts. The name "8x7B" is misleading, since only the MLPs are replicated, not whole 7B models.

**Q2 (math). "Explain the Switch Transformer load-balancing loss. Why is it a product of two terms?"** With $N$ experts, let $f_i$ be the fraction of tokens in the batch dispatched to expert $i$ and $P_i$ the average router probability assigned to expert $i$. The auxiliary loss is $\alpha N\sum_if_iP_i$. The counts $f_i$ are not differentiable, since they come from an argmax, but $P_i$ is, so the gradient flows through $P_i$ with $f_i$ acting as a weight: experts that currently receive many tokens have their probabilities pushed down most. When routing is consistent with the probabilities, $f_i\approx P_i$, and $\sum_iP_i^2$ subject to $\sum_iP_i=1$ is minimized by the uniform distribution, where the loss equals $\alpha$ (the reason for the factor $N$, which makes the uniform reference value independent of the number of experts). The coefficient is small, around $10^{-2}$, because too strong a balancing pressure forces the router to ignore token content. The router z-loss of ST-MoE, $\frac1B\sum(\log\sum_je^{z_j})^2$, is a separate term controlling the log-normalizer; it does not by itself bound every logit difference.

**Q3 (math). "What is the capacity factor, and what fraction of tokens is dropped if routing is imbalanced?"** In implementations with static shapes, each expert processes at most $C=c\cdot T/N$ tokens per batch, where $T$ is the number of tokens (times $k$ for top-$`k`$), $N$ the number of experts, and $c$ the capacity factor, typically 1.0 to 1.25. Tokens routed to a full expert are dropped: they skip the MLP and pass through the residual connection unchanged. If expert loads are $f_iT$, the dropped fraction is $\sum_i\max(0,f_i-c/N)$. With 8 experts, $c=1.25$, and one expert receiving 25% of tokens while the others share the rest equally, the overloaded expert keeps $`15.6\%`$ of all tokens and drops $`9.4\%`$, while the others are under capacity. Higher capacity drops fewer tokens but wastes compute and memory on padding. Dropless implementations (MegaBlocks, using block-sparse matrix multiplication) avoid dropping altogether, which matters for fine-tuning and inference, where dropping makes outputs depend on other sequences in the batch.

**Q4 (depth). "How does expert parallelism communicate, and how large are the messages?"** With experts placed on different devices, each MoE layer needs two all-to-all exchanges: dispatch, in which each device sends each token's hidden vector to the devices holding its selected experts, and combine, in which the expert outputs are sent back. Per layer and per token, the volume is about $2kD$ values, sent and received, so for top-2 with $D=4096$ in bfloat16, about 32 KB per token per layer, of which a fraction $(E-1)/E$ crosses devices when tokens are spread over $E$ devices. All-to-all is latency-sensitive and uses bisection bandwidth, so expert parallelism is usually confined within a node with fast interconnect, and implementations overlap communication with computation of shared parts (attention, shared experts). Load imbalance is doubly costly here: the most loaded device sets the step time for everyone. DeepSeek-V3 limits each token to experts on at most a few nodes ("node-limited routing") to bound cross-node traffic.

**Q5 (breadth). "Compare token-choice and expert-choice routing."** In token choice, each token picks its top-$`k`$ experts; load is uneven and requires balancing losses and capacity limits. In expert choice (Zhou et al., 2022), each expert picks its top-$`C`$ tokens from the batch by router score; load is perfectly balanced by construction, and a token can be processed by a variable number of experts, possibly zero. The drawback is that a token's routing depends on the other tokens in the batch, including future tokens in the same sequence, which breaks causality for autoregressive decoding and makes inference outputs batch-dependent. It is therefore used mainly in encoders and in training settings where whole batches are available. Token choice with auxiliary or bias-based balancing remains the standard for decoder language models.

**Q6 (depth). "What are fine-grained and shared experts, and what is auxiliary-loss-free balancing?"** DeepSeekMoE splits each expert into $m$ smaller ones with hidden size $F/m$ and routes to $mk$ of them, which keeps compute fixed while greatly increasing the number of possible expert combinations, encouraging more specialized experts. It also adds one or more shared experts that every token uses, which capture common knowledge so that the routed experts do not all need to learn it. DeepSeek-V3 (2024) replaced the auxiliary loss with a per-expert bias added to the router scores only for the top-$`k`$ selection, not for the gating weights: after each step, the bias of overloaded experts is decreased and that of underloaded experts increased by a fixed amount. This balances load without a gradient term that conflicts with the language-modelling objective; a very small sequence-level auxiliary loss is kept to prevent extreme imbalance within individual sequences. These designs show the trend from a few large experts (8 in Mixtral) to many small ones (256 routed plus 1 shared in DeepSeek-V3).

**Q7 (depth). "Why is MoE inference with small batches inefficient?"** All experts must be resident in memory, but at batch size one each token activates only $k$ experts per layer, so memory bandwidth is spent reading the selected experts' weights while most of the model's memory is idle. For decoding, which is memory-bound (Chapter 18, Q8), the time per step is set by the bytes read: with batch size one, Mixtral reads about 13B parameters per token, like a 13B dense model, which is the good case. With a moderate batch, different tokens select different experts, so the union of experts read approaches all of them (with uniform top-2-of-8 routing, a batch of 4 tokens touches 5.4 experts per layer on average and a batch of 16 touches 7.9), and the step reads close to 47B parameters while computing only for 13B per token: the arithmetic intensity per expert is lower than for a dense model with the same batch. High throughput therefore requires large batches, so that each expert sees many tokens, and expert parallelism across devices. This is why MoE models are most attractive for large-scale serving with heavy traffic, and less so for single-user local inference.

**Q8 (depth). "What do experts specialize in?"** Less in topics than one might expect. The Mixtral paper's analysis of routing across domains such as arXiv papers, biology, and philosophy found no clear domain specialization in most layers; instead, routing correlated with syntax and token identity, for instance indentation tokens in code or particular words being routed consistently to the same experts, and consecutive tokens often going to the same expert in later layers. Earlier work on large sparse models similarly found specialization by token type. This affects practical ideas such as pruning experts for a domain or offloading rarely used experts, which work less well than a topic-specialization picture would suggest. Fine-grained experts (Q6) were introduced partly to obtain more meaningful specialization.

**Q9 (depth). "How do you create an MoE from a dense model, and what are the risks of fine-tuning an MoE?"** Sparse upcycling (Komatsuzaki et al., 2022) copies the dense MLP into each expert, initializes a router, and continues training; it reaches a better model than continuing to train the dense one for the same additional compute, though less than a sparse model trained from scratch with a large budget. Fine-tuning MoEs has been reported to overfit more than dense models of the same active size, especially on small datasets, because the total parameter count is large; higher dropout within experts, fine-tuning only some components, or freezing the router are common responses. Router instability during fine-tuning, with loads shifting abruptly, is another risk, and should be monitored with per-expert load statistics. Capacity-based token dropping should be disabled or set generously for fine-tuning and evaluation so that results do not depend on batch composition.

```python
# Checks for the interview answers of this section.
import numpy as np, torch
rng = np.random.default_rng(0)

# Q1: Mixtral 8x7B total and active parameters.
L, D, Hq, nkv, dh, F, E, k, V = 32, 4096, 32, 8, 128, 14336, 8, 2, 32000
attn = 2 * D * D + 2 * D * nkv * dh; expert = 3 * D * F; router = E * D; norms = 2 * D
total = L * (attn + E * expert + router + norms) + 2 * V * D + D
active = L * (attn + k * expert + router + norms) + 2 * V * D + D
print(f"Q1 attention {attn / 1e6:.1f}M, expert {expert / 1e6:.1f}M per layer; total {total / 1e9:.2f}B, active {active / 1e9:.2f}B")

# Q2: the Switch loss N * sum f_i P_i equals 1 at uniform routing and is larger when imbalanced; gradient pushes down loaded experts.
N = 8
def switch_loss(logits):
    P = torch.softmax(logits, -1); f = torch.nn.functional.one_hot(P.argmax(-1), N).float().mean(0)
    return N * (f * P.mean(0)).sum(), f
torch.manual_seed(0)
uniform = torch.randn(4096, N) * 0.01; skewed = torch.randn(4096, N); skewed[:, 0] += 2.0
for name, lg in (("near-uniform", uniform), ("skewed", skewed)):
    lg = lg.clone().requires_grad_(); loss, f = switch_loss(lg); loss.backward()
    print(f"Q2 {name}: loss {loss.item():.3f}, load of expert 0 {f[0].item():.3f}, mean grad on expert-0 logits {lg.grad[:, 0].mean().item():+.2e}")

# Q3: dropped fraction with capacity factor 1.25 when one expert receives 25%.
loads = np.array([0.25] + [0.75 / 7] * 7); c = 1.25
print("Q3 dropped fraction:", round(np.maximum(0, loads - c / 8).sum(), 4), " capacity per expert:", c / 8)

# Q4: all-to-all bytes per token per layer for top-2, D = 4096, bf16 (dispatch + combine).
print("Q4 bytes per token per layer:", 2 * 2 * 4096 * 2, "=", 2 * 2 * 4096 * 2 / 1024, "KiB")

# Q7: expected number of distinct experts read per layer for a batch of tokens choosing top-2 of 8 uniformly.
for B in (1, 4, 16, 64):
    distinct = np.mean([len(set(np.concatenate([rng.choice(8, 2, replace=False) for _ in range(B)]))) for _ in range(2000)])
    print(f"Q7 batch {B:>2}: experts touched per layer {distinct:.2f} of 8")
```


### Worked chains on MoE theory and practice

**Q10 (math). "Your team has a fixed training budget. Should experts be the size of the dense FFN?"** No, according to the fine-grained law of Krajewski et al. (2024): with $G=d_{\mathrm{ff}}/d_{\mathrm{expert}}$, loss is $c+(g/G^{\gamma}+a)N^{-\alpha}+bD^{-\beta}$, so finer experts reduce the coefficient of the parameter term with exponent $\gamma\approx0.58$, while routing FLOPs grow with $EG$. Optimising under $F=(72d^2+14dEG)Dn_{\mathrm{layers}}$ gives a best $G$ of 8 to 64 rising with budget (16 at $10^{20}$ FLOPs and 32 at $10^{22}$ in the laboratory's reproduction), not 1. The follow-up is what the law ignores: its fits hold $E=64$ and use small models, and FLOPs are not time. Before committing, measure step time at two or three granularities on the target cluster, because grouped-GEMM efficiency and all-to-all volume can move the optimum down, as the authors' own wall-clock run showed.

**Q11 (depth). "Global-batch or micro-batch load balancing: does it matter?"** Yes. The Switch loss is minimised by equal use within whatever token set it is computed on. A micro-batch of a large model holds few sequences, so micro-batch balancing asks each sequence to use all experts and penalises a router that sends code to code experts: with each micro-batch from one domain and each domain using $m$ of $E$ experts, the micro-batch loss is $E/m$ while the global loss is at its minimum of 1. In the laboratory, micro-batch balancing holds domain specialisation at 60 percent; global balancing allows 99.7 percent. The systems cost is one all-reduce of $E$ counts per MoE layer per step. The risk is that global balance permits local imbalance, so per-device load must still be watched (Chapter 42), and a small sequence-level term can remain to stop pathological sequences.

**Q12 (depth). "Explain DeepSeek-V3's auxiliary-loss-free balancing as a control system. How do you pick $\gamma$?"** The bias is added to scores for selection only and integrates the sign of each expert's load error, so it is an integral controller with a bang-bang actuator. Response time is about the preference margin divided by $\gamma$; the steady state is a limit cycle whose amplitude grows with $\gamma$. In the laboratory, $\gamma=10^{-3}$ takes 602 steps to bring the peak load below 1.15 times the mean but then holds it at 1.077, while $\gamma=10^{-1}$ takes 10 steps and holds 1.174. Pick $\gamma$ so that the expected drift of preferences per step is well below $\gamma$ (otherwise the controller lags) and the oscillation is below the capacity margin; freeze it at the end of training so routing is stationary during annealing, as DeepSeek-V3 did. Because the bias never enters the gate values, it does not distort the language-modelling gradient, unlike an auxiliary loss.

**Q13 (debugging). "RL fine-tuning of an MoE model collapses after a few hundred steps, while the same recipe works on a dense model. What do you check?"** First, routing consistency: compute log-probabilities of the same rollouts in the inference and training engines and measure the fraction of tokens whose expert sets differ; Ma et al. (2025) found such differences even between repeated passes. Second, routing drift per update: the GSPO report measured about 10 percent of activated experts changing after each gradient step on a 48-layer MoE. Flipped tokens have importance ratios far from 1 (in the laboratory 290 times the change of unflipped tokens), so token-level clipping removes or amplifies exactly those tokens. Remedies are routing replay during ratio computation (cache the old policy's experts; R3 for inference-engine routing), sequence-level ratios (GSPO), higher-precision router computation, and deterministic top-$`k`$ tie-breaking. Report the training–inference KL before and after the fix; it is the direct measure.

**Q14 (design). "Why would you use sigmoid affinities instead of a softmax router with 256 experts?"** A softmax over 256 logits couples all experts through one denominator and pushes typical probabilities toward $1/256$, so gate values are small and change when unrelated experts' logits change. Independent sigmoids give each expert a score on a fixed scale; normalising over the selected experts then produces convex gates. Separating the selection score (with a balancing bias) from the gate value lets balancing act without changing the function that the loss differentiates. The trade-off is that sigmoid scores do not express mutual exclusivity among experts, so specialisation must come from the top-$`k`$ selection itself.

**Q15 (math). "Each token picks 8 of 256 experts spread over 8 nodes. How many nodes does it touch, and what does limiting it to 4 cost?"** Under uniform routing, a node is missed with probability $\binom{224}{8}/\binom{256}{8}$, so the expected count is $8(1-\binom{224}{8}/\binom{256}{8})\approx5.3$ and most tokens (83 percent in simulation) touch more than four. Limiting to $M=4$ nodes caps inter-node traffic per token at four sends; the cost is a restriction on which expert combinations are reachable, which the router learns around during training, and a model trained that way should be served with the same restriction. DeepSeek-V3 chooses nodes by the sum of each node's top $K_r/M$ affinities and reports no token dropping in training or inference.

## Exercises

**Exercise 20.1.** An MoE Transformer has 32 layers, $D=4096$, attention with $4D^2$ parameters per layer, and in each layer 64 SwiGLU experts of hidden width 1,408 with top-6 routing plus 2 shared experts of the same size. Compute total and active FFN parameters per layer.

*Solution.* Each expert has $3\cdot4096\cdot1408\approx17.3$ million parameters. Total per layer: $66\cdot17.3\approx1.14$ billion. Active: $(6+2)\cdot17.3\approx138$ million, about 12% of total.

**Exercise 20.2.** With 4,096 tokens per batch, top-2 routing, 64 experts, and capacity factor 1.25, what is the capacity per expert, and how many token-slots are allocated in total?

*Solution.* There are $2\cdot4096=8{,}192$ assignments, or an average of $8{,}192/64=128$ per expert. The capacity is $1.25\cdot128=160$, so the allocation has $64\cdot160=10{,}240$ slots. With exactly balanced assignment counts, 2,048 slots are empty. This is 25 percent extra allocation relative to useful assignments and 20 percent padding relative to allocated slots.

**Exercise 20.3.** Show that the Switch load-balancing loss equals $\alpha$ at perfectly uniform routing and exceeds it when all tokens go to one expert whose probability is near 1.

*Solution.* Uniform: $E\sum_e\frac1E\cdot\frac1E=1$. Collapsed onto expert 1 with $P_1\approx1$: $E\cdot1\cdot1=E$.

**Exercise 20.4.** A team replaces a 7B dense model with an MoE having 7B active parameters and 50B total. Training throughput in tokens per second drops by 30%. Give plausible causes.

*Solution.* All-to-all communication for dispatch and combine, load imbalance making steps wait for the busiest expert, padding at capacity, smaller per-expert matrix multiplications with lower utilization, router overhead, and the memory traffic of optimizer state for 50B parameters.


**Exercise 20.5.** Under the fine-grained law with $g=2.1$, $\gamma=0.58$, $a=18.1$, by what factor does the coefficient of $N^{-\alpha}$ fall when granularity goes from 1 to 16, and what is the limit as $G\to\infty$?

*Solution.* The coefficient is $g/G^{\gamma}+a$: $20.2$ at $G=1$ and $2.1/16^{0.58}+18.1\approx18.5$ at $G=16$, a fall of about 8 percent; the limit is $a=18.1$, about 10 percent below $G=1$. Granularity improves the parameter term by a bounded factor, which is why routing overhead eventually wins.

**Exercise 20.6.** Each micro-batch contains one of four domains, and a router sends each domain uniformly to its own 16 of 64 experts. Compute the Switch loss per micro-batch and over the global batch.

*Solution.* Per micro-batch $E/m=64/16=4$. Globally every expert has frequency and mean probability $1/64$, so the loss is $64\cdot64\cdot64^{-2}=1$.

**Exercise 20.7.** A router's $k$-th and $(k+1)$-th scores have a gap whose density at zero is $\rho$ per unit score. Approximately what fraction of tokens changes expert set under independent Gaussian score noise of small standard deviation $\sigma$ applied to both scores?

*Solution.* Let $G\ge0$ be the original gap between the last selected expert and the first rejected one. A swap occurs only when the rejected score's noise exceeds the selected score's noise by more than $G$. Their difference $Z$ is centered Gaussian with variance $2\sigma^2$. If the noise is independent of the original gap and the gap has a continuous density $\rho$ near zero, then for small $\sigma$, $P(G< Z\mid Z)\approx \rho\max(Z,0)$. Integrate over $Z$. The density of $Z$ is $e^{-z^2/(4\sigma^2)}/(2\sigma\sqrt\pi)$. Integrate $z$ times this density from zero to infinity. With $u=z^2/(4\sigma^2)$, we have $z\thinspace dz=2\sigma^2\thinspace du$. This leaves $(\sigma/\sqrt\pi)\int_0^\infty e^{-u}\thinspace du=\sigma/\sqrt\pi$. Thus the leading pair-swap probability is $\rho\sigma/\sqrt\pi$. This counts only the nearest boundary pair, under an approximation where swaps involving farther experts are negligible. Exact ties with nonzero probability need separate handling.

**Exercise 20.8.** DeepSeek-V3 activates 37B of 671B parameters. With all weights in FP8, how many bytes must be read per decode step for one token, and for a batch large enough to touch every expert in every layer?

*Solution.* About 37 GB for one token's active parameters; once the batch touches all experts, about 671 GB per step, shared by the whole batch. The per-token cost falls with batch size only after the union of experts saturates (the expected-union formula of this chapter).

**Exercise 20.9.** Why can Soft MoE not be used directly in a causal decoder?

*Solution.* Each slot's input is a softmax-weighted mixture of all tokens in the sequence, including future ones, so the output at position $t$ depends on tokens after $t$. A causal variant would need per-prefix slot mixtures, which removes the efficiency gain.

## Fundamentals and follow-up

### Expert capacity

**Fundamentals.** A router sends each of 100 tokens to one of four experts. With exactly balanced assignment, how many tokens does each expert process?

**Follow-up.** Expert capacities are 30 each and the token counts are 45, 25, 20 and 10. If overflow is dropped, find the drop fraction. Explain why adding up total capacity is insufficient.

### Worked solutions

**Fundamentals.** Each expert processes $100/4=25$ tokens. This is the mean load even when the actual routing is uneven.

**Follow-up.** The first expert drops $45-30=15$ tokens, and the other experts drop none. The drop fraction is $`15/100=15\%`$. Total capacity is 120, but a token assigned to the full expert cannot use another expert's spare slots under the stated rule.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Primary sources: Jacobs et al. (1991) and Jordan and Jacobs (1994) for the original mixtures of experts; Shazeer et al., "Outrageously large neural networks: the sparsely-gated mixture-of-experts layer" (2017); Lepikhin et al., "GShard" (2021); Fedus, Zoph, and Shazeer, "Switch Transformers" (JMLR 2022); Zoph et al., "ST-MoE: designing stable and transferable sparse expert models" (2022) for the router z-loss; Zhou et al., "Mixture-of-experts with expert choice routing" (2022); Gale et al., "MegaBlocks" (2023); Jiang et al., "Mixtral of experts" (2024); Dai et al., "DeepSeekMoE" (2024); DeepSeek-AI, "DeepSeek-V3 technical report" (2024) for auxiliary-loss-free balancing; Komatsuzaki et al., "Sparse upcycling" (2023). *Foundations of Large Language Models* ([B09](source:B09)) discusses MoE in context. For the theory and 2024–2026 sections: Chen et al., "Towards understanding mixture of experts in deep learning" (2022); Clark et al., "Unified scaling laws for routed language models" (2022); Krajewski et al., "Scaling laws for fine-grained mixture of experts" (2024); Abnar et al., "Parameters vs FLOPs: scaling laws for optimal sparsity" (2025); Ludziejewski et al., "Joint MoE scaling laws" (2025); Muennighoff et al., "OLMoE" (2024); Puigcerver et al., "From sparse to soft mixtures of experts" (2023); Wang, Zhu and Chen, "ReMoE" (2024); Wang et al., "Auxiliary-loss-free load balancing" (2024); Qiu et al., "Demons in the detail" (2025) for global-batch balancing; Zheng et al., "Group sequence policy optimization" (2025); Ma et al., "Stabilizing MoE reinforcement learning by aligning training and inference routers" (2025); the Qwen3 (2025) and Kimi K2 (2025) technical reports, the Qwen3-Next model card and the gpt-oss model card (2025).
