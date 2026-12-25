# Mixture of experts and conditional computation

Suppose a layer has eight networks that could transform a token, but the available compute permits only two of them to run. The layer needs a way to choose the pair and to combine its two outputs. A layer built this way stores the weights of all eight networks, while the work on one token uses only two of them, plus the small network that makes the choice.

This separates two things that go together in an ordinary network: how much a model can *store*, and how much it must *calculate* for each token. Most of the large open models of 2024 to 2026 use this idea. DeepSeek-V3 has 671 billion weights and uses about 37 billion of them for a token. Kimi K3 has 2.8 trillion and uses 104 billion.

The separation creates new questions. How does the layer learn to choose, when a choice is a jump and not a smooth function? What happens if all tokens choose the same pair, so that two machines are busy and six wait? And what does the saving look like when we count bytes and network traffic, and not only multiplications?

We answer these questions with one tiny layer. It has three experts and three tokens, and every number in it can be checked on paper. We follow it through the choice, the output, the load, the balancing loss, the gradient and the costs. The chapter assumes the feed-forward layer of a transformer (Chapter 16), the softmax, and the chain rule (Chapter 2). It assumes nothing about experts.

| Part | The question that it answers |
|---|---|
| From a dense FFN to experts | What is the layer, and what does it cost? |
| Routing and its gradient | How is the choice made, and how is it learned? |
| Balance | Why do a few experts take everything, and what prevents it? |
| Capacity and dispatch | What happens on hardware with fixed places, and how is it programmed? |
| A small experiment | When does the sparse layer beat a dense one, and when not? |
| Costs | What do memory, reading weights and communication cost? |
| Designs and laws | How many experts, how small, and what do scaling laws say? |
| Changing a trained model | What happens in fine-tuning, reinforcement learning and compression? |
| Models and decisions | What do current models use, and when is a dense model better? |

## From a dense FFN to experts

### The feed-forward layer, and what it stores

A transformer block has two steps. Attention lets a token collect information from other tokens. The **feed-forward network** (FFN, also called MLP) then transforms each token by itself. It takes a vector $x$ with $D$ numbers, expands it to a larger width $F$, applies a nonlinear function and goes back to $D$ numbers. The gated version, SwiGLU (Chapter 18), uses three matrices with $D\times F$ weights each, so it has $3DF$ weights. Each weight is used in one multiplication and one addition for each token.

With $D=4096$ and $F=14336$, the sizes of Mistral 7B, this makes 176 million weights in one layer. In a dense model the FFNs hold most of the weights. They seem to act partly as a memory: many facts that a model knows depend on them.

Now look at one token, for example the word "return" in a program. The dense layer uses all 176 million weights for it. It uses the same 176 million for a word in a French poem. If we want the model to store more, we must make $F$ larger, and then *every* token becomes more expensive, also the tokens that do not need the new knowledge. The mixture of experts removes this coupling.

### The layer

Take several feed-forward networks instead of one. Each has its own weights. We call them **experts** and write $E$ for their number. For each token a small network, the **router**, gives a score to each expert. Only the $k$ experts with the best scores run. Their outputs are added with weights.

In formulas, the router multiplies $x$ by a learned matrix $W_r$ with $E$ rows and $D$ columns. This gives one score for each expert, the vector $s$. The softmax turns the scores into probabilities $p$: it takes the exponential of each score and divides by the sum of all exponentials. Then we keep the set $\mathcal T$ of the $k$ largest:

```math
s=W_rx\in\mathbb{R}^{E},\qquad p=\mathrm{softmax}(s),\qquad\mathcal{T}=\mathrm{TopK}(p,k).
```

The output is a weighted sum over the selected experts:

```math
y=\sum_{e\in\mathcal{T}}g_e\thinspace \mathrm{FFN}_e(x),\qquad g_e=\frac{p_e}{\sum_{e'\in\mathcal{T}}p_{e'}}\ \ \text{(renormalized) or}\ \ g_e=p_e.
```

The number $g_e$ is called the **gate** of expert $e$. There are two conventions for it. In the first, the selected probabilities are divided by their sum, so that the gates add up to 1. In the second, the probabilities are used as they are.

For example, take the probabilities 0.50, 0.30, 0.15 and 0.05, and keep two experts. Their sum is 0.80, so the renormalized gates are 0.50/0.80 = 0.625 and 0.30/0.80 = 0.375. If the two experts return the numbers 4 and 12, the layer returns $0.625\cdot4+0.375\cdot12=7$. With the original probabilities it would return $0.50\cdot4+0.30\cdot12=5.6$. The same experts run in both cases. But the output differs, and we will see that the gradients differ much more.

The selection depends only on the order of the scores. The softmax does not change the order, since the exponential is increasing and all scores share the same denominator. So a program can select with the raw scores and compute a softmax over the selected ones only.

A layer of this kind is a form of **conditional computation**: which part of the network runs depends on the input. A dense FFN already treats each token independently, and this stays true here, as long as nothing limits how many tokens an expert may take. The router adds $ED$ weights. On one device it decides which networks to call. When the experts live on different devices, the same decision also says where each token must be sent.

### Three tokens through a tiny layer

Our tiny layer has $D=2$, $E=3$ experts and $k=2$. To keep the numbers simple, we choose the router so that the exponentials of the scores are powers of two. The rows of $W_r$ are $\ln 2$ times $(2,0)$, $(1,1)$ and $(0,2)$. And each expert is only one matrix instead of a real FFN. Expert 1 doubles the vector. Expert 2 swaps its two numbers. Expert 3 changes the sign.

Take the token A with $x=(1,0)$. The scores are $\ln2$ times 2, 1 and 0. The exponentials are $2^2=4$, $2^1=2$ and $2^0=1$, with the sum 7. So the probabilities are 4/7, 2/7 and 1/7. The two best are experts 1 and 2. Their probabilities add up to 6/7, so the renormalized gates are $\frac{4/7}{6/7}=\frac23$ and $\frac13$. Expert 1 returns $(2,0)$ and expert 2 returns $(0,1)$. The output is

```math
y_A=\tfrac23(2,0)+\tfrac13(0,1)=\left(\tfrac43,\tfrac13\right).
```

Expert 3 never ran. The other two tokens go the same way:

| Token | $x$ | 7 times the probabilities | Experts | Gates | Output |
|---|---|---|---|---|---|
| A | (1, 0) | 4, 2, 1 | 1 and 2 | 2/3, 1/3 | (4/3, 1/3) |
| B | (0, 1) | 1, 2, 4 | 3 and 2 | 2/3, 1/3 | (1/3, −2/3) |
| C | (2, 1) | 4, 2, 1 | 1 and 2 | 2/3, 1/3 | (3, 2) |

For token C the scores are $\ln2$ times 4, 3 and 2, so the exponentials are 16, 8 and 4. This is 4 times the case of token A, and the common factor cancels in the softmax.

Now count how many tokens each expert received. This number is the **load** of the expert. Expert 1 received A and C, expert 2 received all three tokens, and expert 3 received only B. The loads are 2, 3 and 1. The mean load is $3\cdot2/3=2$, because three tokens made two assignments each and three experts share them. Expert 2 is **overloaded**, expert 3 is **underloaded**.

The program repeats this and also prints the balancing loss, which we will need later.

```python
import numpy as np

# Router: one row per expert. exp(score) is a power of two, so the
# probabilities come out as simple fractions.
router = np.log(2) * np.array([[2.0, 0.0], [1.0, 1.0], [0.0, 2.0]])
experts = np.array([
    [[2.0, 0.0], [0.0, 2.0]],    # expert 1 doubles the vector
    [[0.0, 1.0], [1.0, 0.0]],    # expert 2 swaps the two numbers
    [[-1.0, 0.0], [0.0, -1.0]],  # expert 3 flips the sign
])
tokens = {"A": [1.0, 0.0], "B": [0.0, 1.0], "C": [2.0, 1.0]}
k = 2

load = np.zeros(3, int)
first_choice = np.zeros(3)
mean_prob = np.zeros(3)
for name, x in tokens.items():
    x = np.array(x)
    score = router @ x
    prob = np.exp(score) / np.exp(score).sum()
    chosen = np.argsort(-score)[:k]
    gate = prob[chosen] / prob[chosen].sum()
    y = sum(g * experts[e] @ x for g, e in zip(gate, chosen))
    load[chosen] += 1
    first_choice[chosen[0]] += 1 / 3
    mean_prob += prob / 3
    print(name, "7*prob", (7 * prob).round(6), "experts", chosen + 1,
          "gates", gate.round(3), "output", y.round(3))
print("load", load, " Switch loss", round(3 * first_choice @ mean_prob, 4))
```

### Total versus active parameters

Our tiny layer stores three expert matrices with 4 numbers each and a router with 6 numbers, 18 in total. For one token it uses two matrices and the router, 14 numbers. The numbers that are stored are the **total parameters**. The numbers that are used for one token are the **active parameters**. In a tiny layer the difference is small. With 256 experts of which 8 run, it is large.

In general, an MoE layer with $E$ experts of the size of the dense FFN has $E$ times the FFN weights. The work for a token is $k$ times that of the dense FFN, plus the router. Total parameters set the memory. Active parameters set the arithmetic. The attention layers, the embeddings, the norms and the router are used by every token, so they count as active.

Let us do this for a real model. Mixtral 8x7B has 32 layers with $D=4096$. In each layer there are 8 experts with $F=14336$, and each token uses 2.

| Part of one layer | Calculation | Millions of weights |
|---|---|---|
| Attention, 32 query heads and 8 key-value heads of size 128 | 2 · 4096² + 2 · 4096 · 1024 | 41.9 |
| One expert | 3 · 4096 · 14336 | 176.2 |
| Router | 8 · 4096 | 0.03 |

The total for a layer is 41.9 + 8 · 176.2 = 1,451 million. With 32 layers and 262 million for the two embedding tables this gives 46.7 billion. For one token we count 41.9 + 2 · 176.2 = 394 million in each layer, and 12.9 billion together. The report says 47 and 13 billion. The name "8x7B" suggests 56 billion. That would be right if everything existed eight times, but only the FFNs do.

Published model configurations contain all numbers for this count. The next program does it for six models. For DeepSeek-V3 and Kimi K2 it uses the formula of latent attention from Chapter 18.

```python
def swiglu(width_in, hidden):
    """Weights of one gated expert: two matrices up, one down, no biases."""
    return 3 * width_in * hidden

def grouped_attention(D, heads, kv_heads, head_dim):
    query_and_output = 2 * D * heads * head_dim
    return query_and_output + 2 * D * kv_heads * head_dim

def latent_attention(D, heads, q_rank, kv_rank, rope, plain):
    """Multi-head latent attention of DeepSeek-V3 (Chapter 18)."""
    query = D * q_rank + q_rank * heads * (rope + plain)
    key_value = D * (kv_rank + rope) + kv_rank * heads * (plain + plain)
    return query + key_value + heads * plain * D

def count(D, layers, attention, expert, E, k, shared, vocabulary,
          dense_layers=0, dense=0):
    """Total and active weights, in billions. Norms are left out."""
    moe_layers = layers - dense_layers
    always = layers * attention + dense_layers * dense
    always += moe_layers * (shared * expert + E * D) + 2 * vocabulary * D
    total = always + moe_layers * E * expert
    active = always + moe_layers * k * expert
    return total / 1e9, active / 1e9

v3_attention = latent_attention(7168, 128, 1536, 512, 64, 128)
k2_attention = latent_attention(7168, 64, 1536, 512, 64, 128)
models = {
    "Mixtral 8x7B": count(4096, 32, grouped_attention(4096, 32, 8, 128),
                          swiglu(4096, 14336), 8, 2, 0, 32000),
    "OLMoE-1B-7B": count(2048, 16, grouped_attention(2048, 16, 16, 128),
                         swiglu(2048, 1024), 64, 8, 0, 50304),
    "Qwen3-235B-A22B": count(4096, 94, grouped_attention(4096, 64, 4, 128),
                             swiglu(4096, 1536), 128, 8, 0, 151936),
    "gpt-oss-120b": count(2880, 36, grouped_attention(2880, 64, 8, 64),
                          swiglu(2880, 2880), 128, 4, 0, 201088),
    "DeepSeek-V3": count(7168, 61, v3_attention, swiglu(7168, 2048), 256, 8, 1,
                         129280, 3, swiglu(7168, 18432)),
    "Kimi K2": count(7168, 61, k2_attention, swiglu(7168, 2048), 384, 8, 1,
                     163840, 1, swiglu(7168, 18432)),
}
for name, (total, active) in models.items():
    print("%-16s total %7.1f B   active %5.1f B   active share %4.1f%%"
          % (name, total, active, 100 * active / total))
routed_k3 = 92 * 896 * swiglu(3584, 3072)
print("Kimi K3, routed experts only: %.2f T weights" % (routed_k3 / 1e12))
```

| Model | Counted total | Published | Counted active | Published |
|---|---|---|---|---|
| Mixtral 8x7B | 46.7 B | 47 B | 12.9 B | 13 B |
| OLMoE-1B-7B | 6.9 B | 7 B | 1.3 B | 1 B |
| Qwen3-235B-A22B | 235.1 B | 235 B | 22.2 B | 22 B |
| gpt-oss-120b | 116.8 B | 116.8 B | 5.7 B | 5.1 B |
| DeepSeek-V3 | 671.0 B | 671 B | 37.6 B | 37 B |
| Kimi K2 | 1,026 B | 1 T | 32.9 B | 32 B |

The totals agree. For the active count, ask what an author includes. The report of gpt-oss counts the output table but not the input table, and without the input table's 0.58 billion our count becomes 5.1. In interviews, say what you count.

### Why this can help

Why should a model with the same work per token get better if it stores more? The observation is empirical. At a fixed budget of training computation, sparse models reach a lower loss than dense models with the same active parameters ([Shazeer et al., 2017](https://arxiv.org/abs/1701.06538); [Fedus, Zoph and Shazeer, 2022](https://arxiv.org/abs/2101.03961)). The Qwen3 report states that its sparse base models reach a performance similar to its dense ones with one fifth of the active parameters, on the same training data.

A useful picture is a library. A dense model is one book that everyone must read from the first to the last page. A sparse model is a shelf with an index: the shelf can grow while the reading time stays the same. But the picture also shows the limits. The shelf needs space. A wrong index entry leads to the wrong book. And a book that nobody opens does not get better.

The gain is not free. Memory, communication, uneven load and instability grow with the number of experts. And a sparse model usually does not match a dense model of the same *total* size. The abstract of DeepSeekMoE treats the dense model with equal total parameters as the upper bound for the sparse one, and reports that its 2-billion model comes close to it.

### The classical mixture of experts

The idea is older than transformers. [Jacobs, Jordan, Nowlan and Hinton (1991)](https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf) asked how several small networks can divide a task among themselves. Their answer is a probability model, and it explains what a router should learn.

Imagine that the target $y$ for an input $x$ is produced in two steps. First a gate picks one expert at random, expert $e$ with probability $\pi_e(x)$. Then this expert produces $y$: it predicts $\mu_e(x)$, and the target falls around this prediction with a normal distribution of width $\sigma$. We see $x$ and $y$, but not which expert was picked. The probability of $y$ is the sum over all possibilities:

```math
p(y\mid x)=\sum_{e=1}^{E}\pi_e(x)\thinspace\mathcal N\big(y;\mu_e(x),\sigma^2\big).
```

This is a mixture of Gaussians (Chapter 10) whose mixing weights and means depend on the input. After seeing $y$, we can ask which expert probably produced it. By Bayes' rule this is

```math
h_e=\frac{\pi_e(x)\thinspace\mathcal N(y;\mu_e,\sigma^2)}{\sum_j\pi_j(x)\thinspace\mathcal N(y;\mu_j,\sigma^2)}.
```

The number $h_e$ is called the **responsibility** of expert $e$. Take two experts with the gate 1/2 for each, the predictions 0 and 2, $\sigma=1$, and the target $y=1.5$. The two densities are proportional to $e^{-1.5^2/2}=0.325$ and $e^{-0.5^2/2}=0.882$. So $h_1=0.325/1.207=0.27$ and $h_2=0.73$. Before seeing the target, both experts were equally likely. After seeing it, the second one is, because its prediction was closer.

How does this model learn? Differentiate $\log p(y\mid x)$. For an expert's prediction we get $h_e(y-\mu_e)/\sigma^2$: each expert moves towards the target, but only in proportion to its responsibility. For the gate, whose probabilities are a softmax of scores $s_e$, we get

```math
\frac{\partial\log p(y\mid x)}{\partial s_e}=h_e-\pi_e(x).
```

To see this, differentiate the logarithm: $\frac1p\sum_j\frac{\partial\pi_j}{\partial s_e}\mathcal N_j$, with the softmax rule $\frac{\partial\pi_j}{\partial s_e}=\pi_j(\mathbf 1_{e=j}-\pi_e)$. The first part gives $\pi_e\mathcal N_e/p=h_e$. The second gives $\pi_e\sum_j\pi_j\mathcal N_j/p=\pi_e$. The gate thus learns to predict, from the input alone, which expert will turn out to be right. In the example the score of the second expert rises with the rate 0.73 − 0.5 = 0.23.

The same model can be trained with the **EM algorithm** (expectation maximization, Chapter 10; for experts, [Jordan and Jacobs, 1993](https://www.cs.toronto.edu/~hinton/absps/hme.pdf)). The E step computes all responsibilities. The M step fits each expert by least squares with the responsibilities as weights, and fits the gate by a logistic regression with the responsibilities as targets. Repeat. If each M step improves its objective, the likelihood never falls.

```python
import numpy as np

def fit_two_experts(x, y, steps=60, sigma=0.3, seed=0):
    """EM for p(y|x) = sum_e pi_e(x) Normal(y; a_e x + b_e, sigma^2)."""
    rng = np.random.default_rng(seed)
    design = np.stack([x, np.ones_like(x)], 1)
    line = rng.normal(size=(2, 2))
    gate = np.zeros(2)
    history = []
    for _ in range(steps):
        # E step: which expert explains which point?
        pi_1 = 1 / (1 + np.exp(-design @ gate))
        prior = np.stack([1 - pi_1, pi_1], 1)
        error = y[:, None] - design @ line.T
        density = np.exp(-error**2 / (2 * sigma**2)) / np.sqrt(2 * np.pi) / sigma
        joint = prior * density + 1e-300
        history.append(np.log(joint.sum(1)).sum())
        h = joint / joint.sum(1, keepdims=True)
        # M step for the experts: least squares, each point weighted by h.
        for e in range(2):
            weighted = design * h[:, [e]]
            line[e] = np.linalg.solve(weighted.T @ design + 1e-9 * np.eye(2),
                                      weighted.T @ y)
        # M step for the gate: logistic regression with the targets h.
        for _ in range(5):
            p = 1 / (1 + np.exp(-design @ gate))
            gradient = design.T @ (h[:, 1] - p) - 1e-2 * gate
            curvature = (design * (p * (1 - p))[:, None]).T @ design
            gate = gate + np.linalg.solve(curvature + 1e-2 * np.eye(2), gradient)
    return line, gate, np.array(history), prior

x = np.linspace(-2, 2, 81)
y = np.abs(x)
one_line = np.polyval(np.polyfit(x, y, 1), x)
line, gate, history, prior = fit_two_experts(x, y)
mixture = (prior * (np.stack([x, np.ones_like(x)], 1) @ line.T)).sum(1)
print("experts (slope, intercept):", line.round(2).tolist())
print("log-likelihood, first and last:", history[[0, -1]].round(1))
print("smallest change in one step: %.4f" % np.diff(history).min())
print("squared error: one line %.3f, two gated lines %.5f"
      % (np.mean((y - one_line)**2), np.mean((y - mixture)**2)))
```

The program must fit $y=|x|$ with straight lines. One line cannot do it: its mean squared error is 0.342. Two experts and a gate can. One expert learns the slope −0.99, the other the slope 0.99, and the gate learns to switch at zero. The error falls to about 0.0001. Each expert is simple. The division of the input space makes the whole function complex.

There is one more lesson in the paper of 1991. If we train the *sum* $\sum_e\pi_e\mu_e$ against the target with a squared error, each expert tries to repair what the others leave over. The experts cooperate, and many of them are needed for every input. If we train the *mixture* above, each expert must predict the whole target by itself. Then they compete, and each input ends up with few experts.

Modern layers use a sum. But they force the competition with the hard selection of the $k$ best. They also have no target inside the network, so no responsibility $h_e$ can be computed. The router receives only the gradient of the final loss through the gates. This is much weaker information, as we will see.

### Specialization

The word "expert" suggests one network for biology and one for law. Trained models look different. For Mixtral, the authors compared how papers in Latex, biology abstracts and philosophy texts use the experts. The distributions were very similar. Instead they found patterns of syntax. The word "self" in Python, or the spaces at the start of a line of code, went to the same experts, and neighbouring tokens often shared an expert.

OLMoE, a model with 64 smaller experts in each layer, showed clear specialization on domains and on words. For papers from arXiv, one expert in the first layer was used for nearly all tokens. The authors of OLMoE suspect that Mixtral began from a trained dense model, so that all its experts started as equal copies.

The router sees the hidden vector of the token in this layer, and this vector contains the context. So the same word can go to different experts in different sentences. How strongly this happens differs between models. The section on interpretability below describes the experiments that test what experts really do.

**Practice.** A layer has $D=1024$ and 16 SwiGLU experts with $F=2048$, of which 2 run. How many weights does it store, how many are active, and how large must a dense FFN be to need the same work?

**Solution.** One expert has 3 · 1024 · 2048 = 6.29 million weights. The layer stores 16 times this, 100.7 million, plus 16,384 for the router. A token uses two experts, 12.6 million weights, plus the router. A dense FFN with the same work has $F=4096$, plus about 5 for the router. It stores one eighth as much.

## Routing

### Top-$`k`$ and its gradient

How does the router learn? The selection is a jump: a score just below the limit gives nothing, a score just above it gives an expert. A jump has no useful derivative. But the gates do. As long as the selected set stays the same, the output changes smoothly with the scores of the selected experts. So we hold the set $\mathcal T$ fixed and differentiate the rest. This is what automatic differentiation does as well.

Write $`v_e=\mathrm{FFN}_e(x)`$ for the output of expert $e$. Let $L$ be the loss and $u=\nabla_yL$ the vector of its derivatives with respect to the layer's output. It tells for each coordinate of $y$ how fast the loss grows when this coordinate grows.

*Step 1.* The output is $y=\sum_{e\in\mathcal T}g_ev_e$. If gate $e$ grows by a small amount $\delta$, then $y$ grows by $\delta v_e$, and the loss by $\delta\thinspace u^\top v_e$. So $u^\top v_e$ is the price of giving more weight to expert $e$. A negative price is good.

*Step 2.* With renormalized gates, $g_e=e^{s_e}/\sum_{j\in\mathcal T}e^{s_j}$. The denominator of the full softmax has cancelled, so rejected scores do not appear. This is a softmax over the selected set, and its derivative is known (Chapter 2):

```math
\frac{\partial g_e}{\partial s_j}=g_e\bigl(\mathbf{1}_{e=j}-g_j\bigr).
```

The indicator $\mathbf 1_{e=j}$ is one when the indices agree and zero otherwise. If a score rises, its own gate rises, and all other selected gates fall.

*Step 3.* The chain rule adds the effects of all gates:

```math
\frac{\partial L}{\partial s_j}
=\sum_{e\in\mathcal T}\big(u^\top v_e\big)\thinspace g_e\bigl(\mathbf 1_{e=j}-g_j\bigr)
=g_j\left[u^\top v_j-\sum_{e\in\mathcal T}g_eu^\top v_e\right].
```

In words: compare the price of expert $j$ with the average price of the selected experts. If it is lower, gradient descent raises the score of $j$. The router learns a *comparison among the experts that ran*.

**Token A by hand.** The output was $(4/3,1/3)$, from $v_1=(2,0)$ with gate 2/3 and $v_2=(0,1)$ with gate 1/3. Suppose the target is $(2,0)$ and the loss is half the squared distance. Then $u=y-(2,0)=(-2/3,1/3)$. The prices are $u^\top v_1=-4/3$ and $u^\top v_2=1/3$. Their average is $\frac23\cdot(-\frac43)+\frac13\cdot\frac13=-\frac79$. The derivatives are

```math
\frac{\partial L}{\partial s_1}=\tfrac23\left(-\tfrac43+\tfrac79\right)=-\tfrac{10}{27},\qquad
\frac{\partial L}{\partial s_2}=\tfrac13\left(\tfrac13+\tfrac79\right)=+\tfrac{10}{27}.
```

Gradient descent raises $s_1$ and lowers $s_2$. This is right, since expert 1 alone would give exactly the target.

**What the gradient leaves out.** Now let the target be $(-1,0)$. This is exactly what expert 3 would return. The perfect expert exists, but it did not run. With the same steps, $u=(7/3,1/3)$, the prices are 14/3 and 1/3, and the derivatives are 26/27 for $s_1$, $-26/27$ for $s_2$, and zero for $s_3$. The router moves from the worst expert to the second worst. Nothing tells it that expert 3 would be perfect, because nobody computed $v_3$.

This is the central weakness of top-$`k`$ routing. The gradient compares only what was tried. It is related to a bandit problem (Chapter 31), where we see the reward of the chosen arm only.

The weights of the rejected experts get no gradient from this token either. For the selected experts, the gradient is the usual one, multiplied by the gate. An expert with gate 1/3 learns from this token with one third of the strength.

```python
import numpy as np

# Token A of the tiny layer. Its three possible expert outputs are the rows.
values = np.array([[2.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
scores = np.log([4.0, 2.0, 1.0])

def output(s, renormalize):
    prob = np.exp(s) / np.exp(s).sum()
    chosen = np.argsort(-s)[:2]
    gate = prob[chosen]
    if renormalize:
        gate = gate / gate.sum()
    return gate @ values[chosen]

def loss(s, target, renormalize):
    return 0.5 * np.sum((output(s, renormalize) - target)**2)

def slope(target, renormalize, h=1e-6):
    return np.array([(loss(scores + h * d, target, renormalize)
                      - loss(scores - h * d, target, renormalize)) / (2 * h)
                     for d in np.eye(3)])

for target in ([2.0, 0.0], [-1.0, 0.0]):
    target = np.array(target)
    print("target", target, "selected gates:", slope(target, True).round(4),
          " full softmax:", slope(target, False).round(4))

# Move the score of expert 3 through the score of expert 2.
for delta in (-0.01, 0.01):
    s = scores.copy()
    s[2] = s[1] + delta
    print("s3 - s2 = %+.2f" % delta, " output", output(s, True).round(3))
```

The first two lines confirm the calculation by finite differences. The last two lines show the jump. We move $s_3$ from a little below $s_2$ to a little above. The scores change by 0.02, but the output jumps from $(1.33,0.33)$ to $(0.99,0)$. The derivative knows nothing about this jump.

**Top-1 versus top-2.** With $k=1$ and renormalized gates, the only gate is always 1, whatever the scores are. Then the derivative of the task loss is zero, and the router learns nothing from the task. There are two ways out. Switch Transformer uses $k=1$ with the original probability $p_e$ as the gate, so the score matters. The other way is $k\ge2$, which lets the router compare. At the same width, top-2 needs twice the expert arithmetic, and up to twice the network traffic. With smaller experts and larger $k$ one can have the comparison without more work.

### Noisy top-k

The rejected experts will never be tried if the scores never change their order. One remedy is chance. [Shazeer et al. (2017)](https://arxiv.org/abs/1701.06538) add random noise to the scores before the selection during training. This is **noisy top-k gating**:

```math
\tilde s_e=s_e+\sigma_e\thinspace\varepsilon_e,\qquad \varepsilon_e\sim\mathcal N(0,1),\qquad \sigma_e=\mathrm{softplus}\big((W_{\text{noise}}x)_e\big),\qquad \mathrm{softplus}(z)=\ln(1+e^z).
```

The softplus function only makes the noise width positive. The width is learned with a second matrix. Both the selection and the gates use the noisy scores.

For token A the scores are 1.39, 0.69 and 0. Without noise expert 3 never runs. With noise of width 0.5, expert 3 beats expert 2 when the difference of the two noises exceeds 0.69. This difference has the width $0.5\sqrt2=0.71$, so it happens with probability $1-\Phi(0.98)=0.16$, where $\Phi$ is the distribution function of the standard normal distribution. So in at least about one of six cases the router now sees what expert 3 can do.

The noise has a second use. It makes the *probability* of being selected a smooth function of the scores. We return to this for the load loss.

Later models often use simpler noise or none. Switch Transformer multiplies the router's input by random numbers close to 1, called **input jitter**. The code for Mixtral in the library `transformers` offers this as `router_jitter_noise`. At inference the noise is switched off.

### Learning a hard choice: three estimators

An interviewer may ask it like this: the router calls exactly one expert, by the largest score. How can we make it learnable? *(Reported: Citadel, PracHub, 2025, in our wording. We did not verify the origin.)*

Suppose first that the choice is random, with the softmax probabilities $p_e$, and that expert $e$ leads to the loss $\ell_e$. The expected loss is $J=\sum_ep_e\ell_e$. This is a smooth function of the scores. With the softmax rule, its derivative is

```math
\frac{\partial J}{\partial s_j}=p_j\Big(\ell_j-\sum_ep_e\ell_e\Big).
```

If all losses were known, we could use this directly. But only one expert runs, so we must estimate.

**The score-function estimator**, also called REINFORCE (Chapter 29), uses the identity $\frac{\partial p_e}{\partial s_j}=p_e\frac{\partial\log p_e}{\partial s_j}$ and $\frac{\partial\log p_e}{\partial s_j}=\mathbf 1_{e=j}-p_j$. So $\ell_e(\mathbf 1_{e=j}-p_j)$, for the expert $e$ that was drawn, has the right mean. It needs one expert only. But it is noisy. Subtracting a **baseline**, for example a running mean of the loss, keeps the mean and lowers the noise.

**Gumbel-softmax** moves the randomness out of the way. If we add independent Gumbel noise to the scores and take the largest, the choice has exactly the softmax probabilities. Then we replace the maximum by a softmax with a **temperature** $\tau$: the scores are divided by $\tau$ first. For small $\tau$ the result is almost a hard choice. Now we can differentiate through it. But two things change. All experts must run, because all gates are positive. And we differentiate the loss of a *mixture* of experts, not the mean loss of single experts, so the gradient is biased.

**The straight-through estimator** uses the hard choice in the forward pass and the derivative of the soft one in the backward pass ([Bengio et al., 2013](https://arxiv.org/abs/1308.3432)). In code: `gate = hard + soft - soft.detach()`. The forward value is `hard`, since the other two cancel. The gradient flows through `soft`. This is biased as well.

The program compares them for three experts with the losses 1, 0.2 and 2 and the probabilities 4/7, 2/7 and 1/7.

```python
import torch

torch.manual_seed(20)
# One token, three experts, one of them is called. Loss if expert e is used:
cost = torch.tensor([1.0, 0.2, 2.0], dtype=torch.float64)
logits = torch.log(torch.tensor([4.0, 2.0, 1.0], dtype=torch.float64))
prob = logits.softmax(-1)
exact = prob * (cost - prob @ cost)
draws = 200_000
one_hot = torch.eye(3, dtype=torch.float64)

# Score-function estimator (REINFORCE), without and with a baseline.
chosen = torch.multinomial(prob, draws, replacement=True)
direction = one_hot[chosen] - prob
reinforce = cost[chosen, None] * direction
baseline = (cost[chosen] - prob @ cost)[:, None] * direction

# Gumbel-softmax: a soft choice from noisy logits, at two temperatures.
uniform = torch.rand(draws, 3, dtype=torch.float64).clamp_min(1e-12)
noise = -torch.log(-torch.log(uniform))

def soft_loss(gate):
    # A loss that is not linear in the gate: experts give 1, 0.2, 2 on a
    # scale where the square is what counts.
    return (gate @ cost.sqrt())**2

def gumbel(temperature, hard):
    z = logits.expand(draws, 3).clone().requires_grad_()
    gate = ((z + noise) / temperature).softmax(-1)
    if hard:
        # Straight-through: use the hard choice, differentiate the soft one.
        pick = one_hot[gate.argmax(-1)]
        gate = pick + gate - gate.detach()
    soft_loss(gate).sum().backward()
    return z.grad

rows = [("REINFORCE", reinforce), ("  with baseline", baseline),
        ("Gumbel, soft, T=1", gumbel(1.0, False)),
        ("Gumbel, soft, T=0.1", gumbel(0.1, False)),
        ("straight-through, T=1", gumbel(1.0, True))]
print("exact gradient        ", exact.numpy().round(3))
for name, g in rows:
    print("%-22s" % name, g.mean(0).numpy().round(3),
          " std of one draw %.2f" % g.std(0).norm())
```

| Estimator | Mean for the three scores | Spread of one draw | Experts that must run |
|---|---|---|---|
| Exact | 0.049, −0.204, 0.155 | 0 | all |
| REINFORCE | 0.048, −0.204, 0.156 | 0.87 | one |
| with baseline | 0.049, −0.205, 0.156 | 0.50 | one |
| Gumbel-softmax, temperature 1 | 0.042, −0.173, 0.131 | 0.17 | all |
| Gumbel-softmax, temperature 0.1 | 0.054, −0.207, 0.153 | 1.00 | all |
| straight-through, temperature 1 | 0.037, −0.168, 0.131 | 0.19 | all, for the backward pass |

REINFORCE is right on average, and one draw is several times larger than the signal. The relaxed estimators are calmer but systematically off. A low temperature removes most of the bias and brings the noise back. This is the usual trade between bias and variance.

Large language models use none of the three in their usual routers. They use top-$`k`$ with gates, which costs nothing extra: it has no variance, it runs only $k$ experts, and it ignores what the rejected experts would have done. A balancing term keeps the rejected experts alive. A good answer names this as the default and the other three as alternatives.

## A precise gradient model for routing

An MoE layer has two kinds of parameters. The expert weights compute the candidate outputs. The router weights choose and combine them. There are also two ways to normalize: over all experts, or over the selected ones. Many explanations that seem to contradict each other mix up these cases.

### The full-softmax gate and the selected-set gate

Take one token and let the experts return single numbers $v_e$. Let $p$ be the softmax over all scores, and hold the selected set $T$ fixed. If the gates are the probabilities themselves, the output is $y=\sum_{e\in T}p_ev_e$. The softmax rule gives, for *any* score $j$,

```math
\frac{\partial y}{\partial s_j}=\sum_{e\in T}v_e\thinspace p_e(\mathbf 1_{e=j}-p_j)=p_j\big(\mathbf{1}\lbrace j\in T\rbrace v_j-y\big).
```

Look at an expert $j$ that was not selected. The first term vanishes, and $-p_jy$ remains. This is usually not zero. If the score of a rejected expert rises, the common denominator grows, and all selected gates shrink. So its score receives a gradient, although its network never ran. The gradient contains only $y$ and no information about $v_j$. In our example with the target $(-1,0)$ it pushes $s_3$ up. That looks clever, but it happens only because a smaller output is better for this target. It would be the same if expert 3 were useless.

So the sentence "an unselected expert gets no gradient" is true for its weights. For its score it depends on the gate.

With selected-set gates, the rejected scores cancel, and their derivatives from the task are exactly zero. For top-1 the single gate is one, and *every* derivative is zero. Then an auxiliary loss, noise with an estimator, or another gate must train the router.

At a tie, where the set changes, neither formula holds. Noise explores other sets. But adding noise does not by itself turn the usual backward pass into an unbiased gradient of the expected loss with a hard choice. Whoever claims this must state the estimator, as in the previous section.

### A worked router derivative

Take the scores 2, 0 and −1, top-1 selection, and a selected expert that returns the value 3. The exponentials are 7.39, 1 and 0.37 with the sum 8.76, so $p=(0.844,0.114,0.042)$.

With the full softmax the output is $3p_0=2.53$. Its derivative for the last score is $-3p_0p_2=-0.106$, even though this expert did not run. With the selected-set gate the output is exactly 3, and every derivative of the router is zero. Both layers send the token to the same expert. The gradient of this expert's weights differs only by the factor 0.844. But one router learns from the task and the other does not.

This matters when a checkpoint is moved to another program or a paper is repeated. A layer can have the right top-$`k`$ indices, the right number of weights and the right output shape, and still train differently, because the gate was normalized differently. The configuration files of Qwen3 and DeepSeek-V3 therefore contain the switch `norm_topk_prob`. It is true for these models and false for OLMoE. The reference check later in this chapter compares both conventions with finite differences.

**Practice.** A colleague implements top-1 routing with renormalized gates and no auxiliary loss. The expert loads never change during training. Why, and what are two repairs?

**Solution.** The gate is the score divided by itself after the exponential, so it is 1 for every score. The derivative for all scores is zero, and the router keeps its random initial values. The hidden vectors still change, so the loads could drift a little, but no signal improves the choice. Repairs: multiply the output by the full-softmax probability, as in Switch Transformer, or use at least two smaller experts per token. An auxiliary balancing loss alone would move the router towards balance, but not towards good choices.

## Keeping the experts balanced

### Router collapse and load balancing

Leave a router alone, and it tends to use a few experts for everything. The reason is a loop. An expert that receives more tokens gets more training. So it becomes better than the others. So the router gives it higher scores, and it receives still more tokens. This is **router collapse**, also called routing collapse.

Shazeer et al. (2017) measured it. Without a balancing term, the busiest of 256 experts received 17.8 times the mean load, and the perplexity on the test set was 39.8. With any of their balancing losses it was between 35.6 and 35.7.

Collapse hurts twice. The rejected experts do not learn, so the model behaves like a smaller one. And on several machines the one with the popular expert works while the others wait. A step of the layer takes as long as its busiest device (Chapter 42).

The loads must therefore be measured and steered. For a batch of $T$ tokens let $n_e$ be the number of assignments of expert $e$. A common measure is the **coefficient of variation** (CV): the standard deviation of the loads divided by their mean. In the tiny layer the loads are 2, 3 and 1 with the mean 2. The variance is $(0+1+1)/3=2/3$, and $\mathrm{CV}^2=\frac{2/3}{4}=\frac16$. Another measure is the entropy of the load shares compared with its maximum $\ln E$. The simplest is the busiest load divided by the mean, here 3/2. This is the number that a waiting machine feels.

### The importance loss and the load loss

The first remedy is a second loss that grows when the experts are used unevenly. It is an **auxiliary loss**: it is added to the task loss with a small weight.

But the count $n_e$ has no derivative. A small change of the scores does not change it. Shazeer et al. therefore use two smooth substitutes.

The **importance** of an expert is the sum of its gates over the batch. In the tiny layer the importances are $\frac23+\frac23=\frac43$ for expert 1, then $\frac13\cdot3=1$, and $\frac23$ for expert 3. The importance loss is $\mathrm{CV}^2$ of these numbers. The mean is 1 and the variance is $(\frac19+0+\frac19)/3=\frac2{27}$, so the loss is 0.074.

Equal importance does not mean equal work. One expert can have ten tokens with the gate 0.1, another one token with the gate 1. Both have the importance 1. The second substitute is therefore the expected **load** under noisy top-$`k`$. Fix the noise of all other experts. Then expert $e$ is selected if its noisy score beats a bar $b_e$. The bar is the $k$-th best score among the *others*. Since the noise is normal with the width $\sigma_e$,

```math
P(\text{expert }e\text{ is selected})=P\big(s_e+\sigma_e\varepsilon_e>b_e\big)=\Phi\left(\frac{s_e-b_e}{\sigma_e}\right).
```

This is smooth in $s_e$. The sum over the tokens is the smooth load, and the load loss is its $\mathrm{CV}^2$. How does a program find the bar? If the expert is selected now, the $k$-th best of the others is the $(k+1)$-th best of all. If it is not selected, it is the $k$-th best of all.

```python
import torch

torch.manual_seed(5)
normal = torch.distributions.Normal(0.0, 1.0)

def cv2(v):
    """Squared coefficient of variation: variance divided by squared mean."""
    return v.var(unbiased=False) / v.mean()**2

def noisy_top_k(clean, noise_std, k):
    noisy = clean + noise_std * torch.randn_like(clean)
    top, index = noisy.topk(k + 1, -1)
    kept = torch.full_like(noisy, float("-inf"))
    kept = kept.scatter(-1, index[:, :k], top[:, :k])
    gates = kept.softmax(-1)
    # The score that expert e has to beat, if the others keep their noise:
    # the (k+1)-th score for a selected expert, the k-th for a rejected one.
    selected = gates > 0
    rival = torch.where(selected, top[:, [k]], top[:, [k - 1]])
    p_selected = normal.cdf((clean - rival) / noise_std)
    return gates, selected, p_selected

T, E, k = 4000, 6, 2
clean = 0.5 * torch.randn(T, E) + torch.linspace(0, 1, E)
gates, selected, p_selected = noisy_top_k(clean, 0.7, k)
print("real load     ", selected.sum(0).tolist())
print("smooth load   ", p_selected.sum(0).round().int().tolist())
print("importance    ", gates.sum(0).round().int().tolist())
print("load loss %.3f  importance loss %.3f"
      % (cv2(p_selected.sum(0)), cv2(gates.sum(0))))

# The load loss alone can train the router's offsets to balance.
offset = torch.zeros(E, requires_grad=True)
optimizer = torch.optim.Adam([offset], lr=0.05)
for step in range(200):
    _, selected, p_selected = noisy_top_k(clean + offset, 0.7, k)
    loss = cv2(p_selected.sum(0))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
print("after 200 steps", selected.sum(0).tolist(), "loss %.4f" % loss.item())
```

The smooth load is close to the real one for every expert: for example 573 against 576, and 2,227 against 2,237. The importance is a different quantity. In the second half the program trains only one offset for each expert, using the load loss. After 200 steps the loads lie between 1,289 and 1,393, and the mean is 1,333. This works only with noise. Without it, the function $\Phi$ becomes a step and its gradient vanishes.

### The Switch loss

Switch Transformer combines both ideas in one term, for top-1 routing. Let $f_e$ be the fraction of tokens whose first choice is expert $e$. Let $P_e$ be the mean of its softmax probability over all $T$ tokens. The loss is

```math
\mathcal{L}_{\text{balance}}=\alpha\thinspace E\sum_{e=1}^Ef_e\thinspace P_e,
```

with $\alpha=0.01$ in the paper. The first factor is the real load, without a derivative. The second is smooth, with a derivative.

In the tiny layer the first choices are 1, 3 and 1, so $f=(\frac23,0,\frac13)$. The mean probabilities are $P_1=(4+1+4)/21=\frac37$ and in the same way $P_2=P_3=\frac27$. The sum is $\frac23\cdot\frac37+0+\frac13\cdot\frac27=\frac8{21}$, and three times this is $\frac87=1.14$. This is the number that the first program printed.

If all routing is perfectly even, every $f_e$ and every $P_e$ is $1/E$, and the loss is $\alpha\cdot E\cdot E\cdot\frac1{E^2}=\alpha$. If all tokens go to one expert with a probability near 1, it is $\alpha E$. The factor $E$ makes the even value the same for every number of experts.

Is balance the minimum? *Assume* first that the counts follow the probabilities, $f_e=P_e$. Then we need the smallest value of $E\sum f_e^2$ under the condition $\sum f_e=1$. Expand a square:

```math
0\le\sum_e\Big(f_e-\frac1E\Big)^2=\sum_ef_e^2-\frac2E\sum_ef_e+\frac{E}{E^2}=\sum_ef_e^2-\frac1E.
```

So $E\sum_ef_e^2\ge1$, with equality only if all shares are $1/E$. Moreover, dividing the squared deviation by the squared mean shows that $E\sum f_e^2=1+\mathrm{CV}^2$. The Switch loss with $f=P$ is thus the squared coefficient of variation plus one. With the shares 1/3, 1/2 and 1/6 of the tiny layer, $3\cdot(\frac19+\frac14+\frac1{36})=\frac76=1+\frac16$, which agrees with the $\mathrm{CV}^2$ that we computed above.

Perfect balance is not the goal of training. Some imbalance reflects what the text needs. A strong loss makes the router ignore the content of the token. The weight $\alpha$ trades quality against even work.

## What load-balancing losses do and do not optimize

### Deriving the surrogate's gradient

What does the Switch loss do to the score of one token? Treat $f_e$ as a constant, as the program does. The mean probability is $P_e=\frac1T\sum_tp_{te}$, and only the term of token $t$ contains its scores. With the softmax rule,

```math
\frac{\partial L_{\text{bal}}}{\partial s_{tj}}
=E\sum_ef_e\cdot\frac1Tp_{te}\big(\mathbf 1_{e=j}-p_{tj}\big)
=\frac ET\thinspace p_{tj}\left(f_j-\sum_e f_ep_{te}\right).
```

The bracket compares the load of expert $j$ with the average load that this token expects under its own probabilities. If expert $j$ is busier, the derivative is positive, and gradient descent lowers its score. The push is proportional to $p_{tj}$, so an expert that the token does not consider is hardly touched.

For token A, $E/T=1$ and $p_A=(4,2,1)/7$. The average load is $(\frac23\cdot4+0+\frac13\cdot1)/7=\frac37$. The three derivatives are 0.136, −0.122 and −0.014. They add up to zero, as they must for a softmax.

Look at expert 2. Its derivative is negative, so its score will *rise*. But expert 2 has the highest load of all, three tokens! The loss does not see this, because it counts only first choices, and expert 2 was never first. For top-$`k`$ routing we should count all selected experts. With $f=(2,3,1)/6$, the derivatives become −0.014, 0.041 and −0.027. Now expert 2 is pushed down. So check which counts a program uses.

The loss works locally. It is not the derivative of the real token counts. Nor does it promise one balanced solution. In fact the value can fall *below* the "minimum" of 1, because real counts need not equal the mean probabilities. Take two experts and five tokens. Three tokens give expert 0 the probability 0.51, two give it 0.01. The first choices are $f=(0.6,0.4)$, and the mean probabilities are $P=(0.31,0.69)$. Then

```math
2 f^\top P=2(0.6\cdot0.31+0.4\cdot0.69)=0.924.
```

This is a real output of a router, and the loads are uneven. So a low auxiliary loss is not a proof of balance. Plot the loads themselves.

### Three details that change the number

Two programs can print different values for the "Switch loss" on the same router. The first cause we have seen: top-1 or top-$`k`$ counts. The second is the normalization. If $f_e$ counts selected experts per token, the shares add up to $k$, and the even value is $k$ instead of 1.

The third is easy to miss. A model has many MoE layers. One can compute the loss for each layer and take the mean. Or one can first pool the counts and the probabilities over all layers. The function `load_balancing_loss_func` for Mixtral in the library `transformers` pools (we read the source of December 2026), and it counts all top-$`k`$ choices. The next program shows what pooling can hide.

```python
import torch
import torch.nn.functional as F

def switch_loss(logits, k=1):
    """E * sum_e f_e P_e with top-k counts; logits have shape (tokens, experts)."""
    prob = logits.softmax(-1)
    chosen = prob.topk(k, -1).indices
    f = F.one_hot(chosen, logits.shape[-1]).sum(1).double().mean(0)
    return logits.shape[-1] * (f * prob.mean(0)).sum()

E, T = 4, 1000
# Four layers, and each one has collapsed: layer j sends every token to expert j.
layers = [8.0 * F.one_hot(torch.full((T,), j), E).double() for j in range(E)]
print("collapsed layers: one by one %.2f, pooled over the layers %.2f"
      % (sum(switch_loss(z) for z in layers) / E, switch_loss(torch.cat(layers))))

torch.manual_seed(0)
almost_uniform = 1e-3 * torch.randn(100_000, E, dtype=torch.float64)
for k in (1, 2, 3):
    print("balanced routing, top-%d counts: loss %.3f"
          % (k, switch_loss(almost_uniform, k)))
```

Four layers have collapsed, each on another expert. Layer by layer the loss is 4, the worst value for four experts. After pooling it is exactly 1, as if everything were balanced: each expert *number* is used equally often, but these are different networks in different layers. The last three lines show the even value $k$.

This does not mean that such training must fail. Pooling is a weaker condition, and in practice the layers often move alike. But the curve cannot show the problem. Log the loads for every layer.

### Batch balance, sequence balance and device balance

Over which tokens should we balance? Equal counts over a large batch do not imply equal counts in each sequence, in each micro-batch or on each device. A router can send all German text to one expert and all English text to another. Over the whole batch this is even, and in each document it is as uneven as possible. The reverse is also harmful. If every short sequence must use every expert equally, the router cannot follow the content.

Choose the set of tokens that matches the limit of the hardware. An expert with a fixed number of places is limited in each dispatch. Statistics over a larger window of accumulated gradients do not bring back a token that was dropped in one micro-batch. With several experts on one device, the load of the device is the *sum* over its experts. And if the experts differ in size, multiply the counts by the cost.

**Report shares with their denominator.** Four tokens with top-2 routing make eight proposals. Suppose that one expert receives three. Its share of the proposals is 3/8. Suppose it can accept only two, and the others accept their five. Then it does 2/7 of the real work, and 1/8 of the proposals were dropped. If we report only the share of the accepted work, the overflow is invisible. Report three things: the shares of the proposals, the fraction of dropped proposals, and the fraction of tokens that lost *all* their proposals. In serving, add the work and the time for each device.

### Router stability

The scores of the router can grow during training. Large scores make the softmax sharp. Then a tiny change of the input switches an expert, and the loss can jump. In low precision it gets worse, since bfloat16 has only 8 significant bits: near 64 its neighbouring numbers are 0.5 apart (Chapter 6), and two scores that differ by 0.2 may be stored as equal.

[Zoph et al. (2022)](https://arxiv.org/abs/2202.08906) add a penalty on the logarithm of the softmax denominator, the **router z-loss**:

```math
\mathcal{L}_z=\beta\thinspace\frac1T\sum_{t=1}^{T}\Big(\log\sum_ee^{s_{te}}\Big)^2.
```

They used $\beta=0.001$. For token A the denominator is 7, its logarithm is 1.95, and the square is 3.79. The derivative for one score is $2\beta\log Z\cdot p_e/T$, where $Z$ is the denominator. If $Z$ is larger than 1, all scores are pushed down, the likely ones most. If it is smaller than 1, all are pushed up.

In their tests, runs without a remedy became unstable, and the z-loss stabilized all three runs without loss of quality. They also explain why one should not simply clip the scores: clipping happens after the rounding error and adds a jump of its own.

Three more habits help. Compute the router in float32, even if the model uses bfloat16. Switch Transformer does this and calls it selective precision. It is cheap, because the router is small. Use a fixed rule for ties. And do not expect that two runs agree bit by bit. In a study with small models ([Xin, 2026](https://arxiv.org/abs/2611.15271)), another split of the same work over machines changed over 90 percent of the routing decisions in the end, though not the quality. The decisions that flipped first were those where two experts were nearly tied.

### The z-loss fixes a softmax gauge, not every stability issue

What can the z-loss *not* do? Add the same number $c$ to all scores of a token. Every exponential is multiplied by $e^c$, the factor cancels, and the probabilities stay the same. The logarithm of the denominator grows by $c$. So there is one direction in the space of scores that the task cannot see. Physicists call such a freedom a gauge. The z-loss fixes exactly this freedom.

It does not limit the *differences* of the scores. For any probabilities, the scores $s_e=\log p_e$ have the denominator $\sum p_e=1$ and the z-loss zero. Take $p=(0.999,0.001)$: the router is almost completely collapsed, and the penalty is zero.

So the z-loss prevents a common drift, which matters for the numerical path through the exponentials. It is no proof that the routing is balanced or that the margins are healthy. The balancing loss and the z-loss answer different questions, and models often use both.

## Balancing: its scope, and the bias as a feedback controller

### How the balancing scope affects specialization

In large training runs, each device holds a **micro-batch** with only a few long sequences. For a long time the balancing loss was computed on each micro-batch and then averaged. [Qiu et al. (2025)](https://arxiv.org/abs/2501.11873) pointed out what this means: with so few sequences, it asks almost every single document to use all experts evenly. A document of pure code must spread over all experts, also over those that are good at poetry. A specialized router is punished.

Let us calculate it. Each micro-batch holds one domain, and a specialized router sends each domain evenly to its own $m$ of the $E$ experts. In a micro-batch, $f_e=P_e=1/m$ for these $m$ experts, and the loss is $E\cdot m\cdot\frac1{m^2}=\frac Em$. Now pool the statistics of all domains first. Every expert has $f_e=P_e=1/E$, and the loss is 1. With 8 experts and 2 domains, the same router gets the loss 2 in one way and 1 in the other.

The laboratory below trains two routing distributions on a toy task in which experts 0 to 3 suit one domain and 4 to 7 the other. With the loss for each micro-batch, only 60 percent of the tokens go to the right half. With pooled statistics it is 99.7 percent, and the pooled loss is still 1.

Qiu et al. exchange the counts $f_e$ among the devices before they compute the loss. This is one small sum over $E$ numbers for each layer. They report better perplexity and stronger specialization by domain, with models up to 42.8 billion parameters. The Qwen3 models use it.

### The auxiliary-loss-free bias is an integral controller

An auxiliary loss changes the gradients of the model. Sometimes it pulls a token away from the expert that is best for it, and it also changes the hidden vectors. DeepSeek-V3 avoids this with a **bias** for each expert ([Wang et al., 2024](https://arxiv.org/abs/2408.15664)). The top-$`k`$ selection uses $s_e+b_e$. The gate uses $s_e$ without the bias. After every step, the bias of an overloaded expert is lowered by a fixed amount $\gamma$, and the bias of an underloaded one is raised by $\gamma$. No derivative is involved.

In the tiny layer, expert 2 is overloaded. Its bias falls step by step, until a token for which expert 2 was only just selected takes another expert. The gate of the tokens that remain does not change.

An engineer would recognize a **feedback controller**. The load error is measured, and the bias adds up its sign over time. A controller that adds up errors is called an integral controller. Two properties follow. If all tokens prefer an expert by the margin $\Delta$, the bias needs about $\Delta/\gamma$ steps to cancel it. So a small $\gamma$ is slow. And near balance the bias still moves by $\gamma$ in every step, up and down, so a large $\gamma$ makes the loads swing.

The laboratory runs this for 16 experts with built-in preferences:

| Step size $\gamma$ | Steps until the busiest load is below 1.15 times the mean | Busiest load at the end, relative to the mean |
|---|---|---|
| 0.001 | 602 | 1.077 |
| 0.01 | 65 | 1.087 |
| 0.1 | 10 | 1.174 |

DeepSeek-V3 used $\gamma=0.001$ for the first 14.3 trillion tokens and then 0 for the last 500 billion, so that the routing no longer moves at the end. It also kept a balance loss for single sequences, with the tiny weight 0.0001, only against extreme cases. The report states that no tokens were dropped.

### Quantile balancing: jump instead of steps

With 896 experts and scores between 0 and 1, a fixed step is hard to choose. The Kimi K3 report (2026) asks a better question: which bias would have given the right load in this batch?

Take 4 tokens, 2 experts and top-1. Expert 1 gives the scores 0.9, 0.8, 0.7 and 0.3, expert 2 always 0.6. Three tokens choose expert 1, one chooses expert 2. The target is 2 each. For expert 1, compute for each token the **margin**: its score minus the bar that it must beat. The bar is the $(k+1)$-th best score of the token, with the old bias included. The bars are 0.6, 0.6, 0.6 and 0.3, so the margins are 0.3, 0.2, 0.1 and 0. We want exactly two margins above the threshold. So we put the threshold between the second and the third, at 0.15, and set the bias to −0.15. For expert 2 the margins are 0, 0, 0 and 0.3, and the threshold is 0. Subtracting the mean gives the biases −0.075 and 0.075. The new comparison is 0.9 − 0.075 against 0.6 + 0.075, and so on: tokens 1 and 2 choose expert 1, tokens 3 and 4 choose expert 2.

The general rule is this. A token is sent to expert $e$ if its margin is larger than $-b_e$. The target load is $q=Tk/E$ of $T$ tokens. So $-b_e$ must be the value that a fraction $k/E$ of the margins exceeds, that is, the $(1-k/E)$ quantile of the margins. The rule keeps the bars fixed, but they move when all biases change together. So one jump is not exact, and it is repeated in every step. In a real run the quantile comes from histograms, which the devices can simply add. The new bias is used only from the next batch on, so that no batch is routed by its own statistics.

```python
import numpy as np

def top_k_mask(score, k):
    index = np.argsort(-score, axis=1, kind="stable")[:, :k]
    mask = np.zeros(score.shape, bool)
    np.put_along_axis(mask, index, True, axis=1)
    return mask

def fixed_step(score, bias, k, speed):
    load = top_k_mask(score + bias, k).sum(0)
    return bias - speed * np.sign(load - load.mean())

def quantile_step(score, bias, k):
    """The rule of the Kimi K3 report, with an exact quantile."""
    tokens, experts = score.shape
    target = tokens * k // experts
    # The bar that expert e must pass for a token: its (k+1)-th best score.
    bar = -np.sort(-(score + bias), axis=1)[:, k]
    margin = -np.sort(-(score - bar[:, None]), axis=0)
    # Let exactly `target` margins stay above zero (halfway to the next one).
    new = -(margin[target - 1] + margin[target]) / 2
    return new - new.mean()

def run(rule, steps, experts=32, k=4, tokens=4096, seed=10):
    rng = np.random.default_rng(seed)
    # Some experts are liked by all tokens.
    liked = rng.normal(size=experts)
    bias = np.zeros(experts)
    busiest = []
    for _ in range(steps):
        logits = 0.7 * rng.normal(size=(tokens, experts)) + liked
        score = 1 / (1 + np.exp(-logits))
        load = top_k_mask(score + bias, k).sum(0)
        busiest.append(load.max() / load.mean())
        bias = rule(score, bias, k)
    return np.array(busiest)

rules = {
    "fixed step 0.001": lambda s, b, k: fixed_step(s, b, k, 0.001),
    "fixed step 0.01": lambda s, b, k: fixed_step(s, b, k, 0.01),
    "fixed step 0.1": lambda s, b, k: fixed_step(s, b, k, 0.1),
    "quantile": quantile_step,
}
print("busiest expert / mean load, after 0, 1, 5, 20, 100, 400 steps")
for name, rule in rules.items():
    busiest = run(rule, 401)
    print("%-17s" % name, busiest[[0, 1, 5, 20, 100, 400]].round(2))
```

| Rule | Busiest load over mean after 1 step | after 20 steps | after 400 steps |
|---|---|---|---|
| fixed step 0.001 | 4.44 | 4.18 | 1.12 |
| fixed step 0.01 | 4.35 | 1.74 | 1.16 |
| fixed step 0.1 | 2.99 | 2.87 | 2.41 |
| quantile | 1.27 | 1.10 | 1.15 |

The quantile rule is nearly balanced after one step and needs no step size. The remaining 10 to 15 percent are mostly chance: the mean load is 512 tokens here, and the busiest of 32 experts lies above the mean even under perfect probabilities. The next section explains this. The toy has preferences that stay the same. In real training they move, and a jump that follows one batch also follows its noise.

**Practice.** After a change of the optimizer, one expert of the first MoE layer has six times the mean load, while all other layers are fine. The balancing bias uses the step 0.001. What do you check?

**Solution.** Look at the biases of this layer over time. If the bias of the popular expert falls in every step, the controller works but is too slow: a margin of 0.5 takes 500 steps. Then look at the inputs of the router. If they share a large common direction, every token gets the same preference. [Hernanz (2026)](https://arxiv.org/abs/2610.37914) reports this for the optimizer Muon in small models: the first MoE layer became harder to balance, and subtracting the mean of the batch from the router's inputs removed the overload in the first 3,000 steps. Compare with the counts for every layer and not with a pooled loss.

## Capacity and token dropping

### A fixed number of places

Hardware prefers arrays of a fixed shape. The number of tokens that an expert receives changes with every batch. A simple solution gives each expert a table with a fixed number of rows. This number is its **capacity** $C$.

With $T$ tokens, top-$`k`$ routing and $E$ experts, the mean load is $kT/E$. The capacity is this mean times a **capacity factor**:

```math
C=\mathrm{capacity\ factor}\times\frac{kT}{E}.
```

In the tiny layer the mean load is 2. With the factor 1, each expert has 2 places. Expert 2 is chosen by A, B and C, so one token must go. If the tokens are served in order, C loses its second expert. Expert 3 has an empty place, but this does not help C, because expert 3 has other weights.

What happens to C? The assignment is **dropped**. Token C keeps the contribution of expert 1. If a token loses all its experts, the layer returns zero for it, and only the residual connection carries it on. It skips this layer.

The program must round $C$ to a whole number and say how. Factors between 1.0 and 1.25 are common in training. A larger factor drops less and wastes more: with the factor 1.25 and perfect balance, one fifth of all places is empty. The empty places are still calculated and still sent over the network. This is **padding**.

### How many tokens are dropped by chance?

Suppose that the router is perfectly fair: every assignment goes to each expert with the probability $1/E$. Are the loads then equal? No, just as 60 throws of a die do not give each face ten times.

The load $n$ of one expert is a sum of many independent yes-or-no events. It has a binomial distribution with the mean $\mu=kT/E$ and, for many experts, a variance of nearly $\mu$. So its standard deviation is about $\sqrt\mu$. The *relative* fluctuation is $\sqrt\mu/\mu=1/\sqrt\mu$. With a mean of 16 it is 25 percent, with 256 it is 6 percent.

The expected number of dropped assignments of this expert is

```math
\mathbb E\big[(n-C)_+\big]=\sum_{n>C}(n-C)\thinspace P(n),
```

where $`(z)_+`$ is $z$ if it is positive and 0 otherwise. For the factor 1 there is a simple estimate. If $n$ is nearly normal with the standard deviation $\sqrt\mu$, then $`\mathbb E[(n-\mu)_+]=\sqrt{\mu/(2\pi)}\approx0.4\sqrt\mu`$. As a share of the mean this is $0.4/\sqrt\mu$. With $\mu=64$ it is 5 percent.

```python
import math
import numpy as np

def expected_drop(mean_load, factor, tokens_per_expert_chance):
    """E[(n - C)_+] / E[n] for a binomial load n with a given mean."""
    q = tokens_per_expert_chance
    n_tokens = round(mean_load / q)
    capacity = math.ceil(factor * mean_load)
    total = 0.0
    for n in range(capacity + 1, n_tokens + 1):
        log_p = (math.lgamma(n_tokens + 1) - math.lgamma(n + 1)
                 - math.lgamma(n_tokens - n + 1)
                 + n * math.log(q) + (n_tokens - n) * math.log(1 - q))
        total += (n - capacity) * math.exp(log_p)
    return total / mean_load

print("dropped share of assignments, 64 experts, balanced router")
print("mean load   c=1.0    c=1.25   c=1.5    c=2.0")
for mean_load in (4, 16, 64, 256, 1024):
    row = [expected_drop(mean_load, c, 1 / 64) for c in (1.0, 1.25, 1.5, 2.0)]
    print("%9d  " % mean_load + "  ".join("%7.3f%%" % (100 * r) for r in row))

# The same by simulation for one entry, and with a router that is not balanced.
rng = np.random.default_rng(7)

def simulate(share, mean_load, factor, repeats=400):
    tokens = mean_load * len(share)
    load = rng.multinomial(tokens, share, size=repeats)
    capacity = math.ceil(factor * mean_load)
    return np.maximum(load - capacity, 0).sum(1).mean() / tokens

even = np.full(64, 1 / 64)
skewed = 1 / np.arange(1, 65)**0.5
skewed /= skewed.sum()
print("simulated, mean load 64, c=1.25: even %.3f%%, skewed %.1f%%"
      % (100 * simulate(even, 64, 1.25), 100 * simulate(skewed, 64, 1.25)))
```

| Mean load | Factor 1.0 | Factor 1.25 | Factor 1.5 | Factor 2.0 |
|---|---|---|---|---|
| 4 | 19.4 % | 10.1 % | 4.8 % | 0.8 % |
| 16 | 9.8 % | 2.2 % | 0.3 % | 0.001 % |
| 64 | 4.9 % | 0.13 % | 0 | 0 |
| 256 | 2.5 % | 0 | 0 | 0 |

(A zero stands for less than 0.001 percent.) Three lessons follow. The capacity factor is needed even with a perfect router. A larger group of tokens needs a smaller factor. And chance is not the main problem: in the last line of the output, a router whose popularity falls like the square root of the rank drops 15 percent at the factor 1.25, where the fair one drops 0.13 percent.

**The usual interview case.** Eight experts, factor 1.25. One expert receives 25 percent of the tokens, the others share the rest evenly. Each expert can take $1.25/8=15.6$ percent of all tokens. The popular expert drops 25 − 15.6 = 9.4 percent. The others receive 10.7 percent each and drop nothing. In general the dropped share is $`\sum_e(f_e-c/E)_+`$, where $c$ is the capacity factor.

**Practice.** A layer routes a micro-batch of 128 tokens to 8 equal experts with top-2 routing and an expert capacity of 32 assignments. All 128 tokens pick the same two experts in this micro-batch. In the next micro-batch they all pick two different experts. If you accumulate gradients from these two micro-batches before updating the weights, how many assignments are still dropped?

**Solution.** Each micro-batch has $128\cdot2=256$ assignments. Each of its two selected experts accepts 32 and drops 96. That gives 192 drops for each micro-batch and 384 out of 512 together. Accumulating gradients adds the results of two separate forward passes. A free place in the second pass cannot change what was computed in the first. Only a different grouping of the tokens, or buffers of variable size, would help.

### Without dropping

Dropped tokens cost quality, and they make the output of a token depend on its neighbours. In fine-tuning and inference this is unwelcome. There are two ways out.

One can set the capacity to the largest load of the current batch. Nothing is dropped, but one popular expert makes the whole table large. Or one gives each expert exactly the rows it needs, and lets one GPU kernel multiply many matrices of different sizes. Such a kernel is called a grouped matrix multiplication, or grouped GEMM. [MegaBlocks](https://arxiv.org/abs/2211.15841) (Gale et al., 2022) wrote the layer as one large block-sparse matrix product. It never drops tokens, and the authors report up to 40 percent faster training than with the library Tutel, the state of the art at that time. Current training systems and serving engines are mostly **dropless** in this sense. The price is that the shapes change in every step, so the processor must ask the GPU for the sizes. The Kimi K3 report describes a scheme that copies popular experts to other devices in every step, such that every device receives exactly the same number of rows. Then all shapes are fixed again, without any drop.

## Capacity, dropping and causal dependence

### Capacity is a scheduling policy with a statistical consequence

A formula for $C$ alone does not predict the drops. Say what it applies to. Is the limit for each expert, for each device, or for each pair of a sending device and an expert? Is $T$ the micro-batch of one device or the whole batch? Is the product rounded up or down?

And count carefully. For the loads $n_e$, the number of dropped assignments is $`\sum_e(n_e-C)_+`$, and we divide by $kT$. The number of *affected tokens* is something else. Take four tokens with top-2 routing, so eight assignments, the loads 3, 2, 2 and 1, and the capacity 2. One assignment is dropped, one eighth. But no token disappears. One token loses one of its two contributions, and all four keep their residual vector.

There are several possible reactions to a drop: keep the old gates of the survivors, renormalize them, send the token to another expert, or use only the residual path. These are four different functions. A model trained with one of them should be served with the same one.

### Batch-dependent capacity can leak future information

A decoder must not look into the future. The attention mask guarantees this for attention (Chapter 16). Does it hold for the whole layer? Not automatically.

Suppose an expert has one free place, and two tokens want it. If the token with the *higher score* wins, an early token can lose its place because a later token has a higher score. The output of the early token now depends on the later one. During training the future leaks into the past through the capacity. During generation the later token does not exist yet, so the model computes something that it never saw in training.

Three choices are clean. Serve the tokens in the order of their positions. Or drop nothing. Or accept the effect in training, and measure how much training and serving differ. It is wrong to say that the causal mask alone makes an MoE decoder causal. A test changes the future tokens and compares the *routing and the accepted assignments* of the past, not only the attention.

### Expert choice routing

[Zhou et al. (2022)](https://arxiv.org/abs/2202.09368) turned the selection around. In **expert choice routing** each expert picks its $C$ best tokens. Now every expert has exactly the same load, by construction. No balancing loss is needed. A difficult token can be picked by many experts, an easy one by few or by none.

In the tiny layer with two places per expert: expert 1 gives the probabilities 4/7, 1/7 and 4/7 to A, B and C, so it takes A and C. Expert 2 gives 2/7 to all three, so a rule for ties decides. Expert 3 takes B and one of the others.

The price is the same leak as above, in a stronger form: whether an early token is chosen depends on all tokens of the batch. "Perfect balance" means full places. It does not mean equal work per token, nor causality.

```python
import torch

def admitted(score, capacity, rule):
    """Which tokens an expert with `capacity` places accepts, best k = 1."""
    choice = score.argmax(-1)
    keep = torch.zeros(len(score), dtype=torch.bool)
    for e in range(score.shape[1]):
        tokens = (choice == e).nonzero()[:, 0]
        if rule == "highest score first":
            tokens = tokens[score[tokens, e].argsort(descending=True)]
        keep[tokens[:capacity]] = True
    return keep

def expert_choice(score, capacity):
    """Each expert takes its best tokens; True where token t meets expert e."""
    chosen = score.topk(capacity, 0).indices
    return torch.zeros_like(score, dtype=torch.bool).scatter(0, chosen, True)

torch.manual_seed(11)
T, E, trials = 16, 4, 2000
changed = {"first come, first served": 0, "highest score first": 0,
           "expert choice": 0}
for _ in range(trials):
    score = torch.randn(T, E)
    other_future = score.clone()
    # Another second half of the sentence. The first half is the same.
    other_future[T // 2:] = torch.randn(T // 2, E)
    for rule in changed:
        if rule == "expert choice":
            a, b = (expert_choice(s, T // E) for s in (score, other_future))
        else:
            a, b = (admitted(s, T // E, rule) for s in (score, other_future))
        past_differs = (a[:T // 2] != b[:T // 2]).any()
        changed[rule] += int(past_differs)
for rule, count in changed.items():
    print("%-25s an earlier token changes in %5.1f%% of the sentences"
          % (rule, 100 * count / trials))
```

We change the second half of a sentence of 16 tokens and look whether the routing of the first half changes. With first come, first served it never does. With the highest score first it changes in 77 percent of the sentences. With expert choice, in 96 percent. This is why token choice is the standard for language decoders, while expert choice is used in encoders and other models that see the whole input anyway.

## Dispatch and combine as linear operators

### Implementation sketch of dispatch and combine

A loop over tokens is easy to write and very slow. A fast program sorts the *assignments* by expert, so that each expert sees one matrix.

Start with two arrays of the shape $(T,k)$: the index of each selected expert and its gate. Each row is a token, each column one of its $k$ choices. Flatten both arrays, and carry the number of the token along with every assignment. An expert can receive several tokens, and a token appears in $k$ assignments.

Now sort by expert and count. The slice of expert $e$ starts where the slices of the earlier experts end. For the counts 1, 2, 2 and 0 the slices start at 0, 1, 3 and 5. This running sum without the current element is an **exclusive prefix sum**. Within its slice, an assignment sits at the start plus its position in the queue of the expert. The inputs of expert $e$ are now one contiguous matrix.

For the tiny layer, the sorted assignments are: A and C for expert 1, then A, B and C for expert 2, then B for expert 3. The starts are 0, 2 and 5. Each expert computes its rows. Then every output row is multiplied by its gate and added to the row of its token. This last step is called **combine**, the first one **dispatch**.

If an expert lives on another device, its rows are sent there. Every device sends a different number of rows to every other device. This exchange is called an **all-to-all**. The results come back in a second all-to-all, with the token number and the gate, and are added at home. Padding rows may be needed for the shape. They carry a mark and must not contribute, even if an expert has a bias and returns something for a row of zeros ([Fedus, Zoph, and Shazeer, Switch Transformers](https://www.jmlr.org/beta/papers/v23/21-0998.html)).

### The batched layer, tested against the slow one

The next program contains both versions. The slow one follows the definition token by token. The fast one uses one batched matrix product. Read the four numbered steps in `forward`.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SparseMoE(nn.Module):
    """Top-k mixture of SwiGLU experts without dropping. Input: (tokens, D)."""

    def __init__(self, D, width, E, k):
        super().__init__()
        self.E, self.k = E, k
        self.router = nn.Linear(D, E, bias=False)
        self.up = nn.Parameter(torch.randn(E, D, 2 * width) / D**0.5)
        self.down = nn.Parameter(torch.randn(E, width, D) / width**0.5)
        self.register_buffer("select_bias", torch.zeros(E))

    def expert(self, x, up, down):
        gate, value = (x @ up).chunk(2, -1)
        return (F.silu(gate) * value) @ down

    def route(self, x):
        logits = self.router(x)
        # The balancing bias changes the choice, not the gate.
        index = (logits + self.select_bias).topk(self.k, -1).indices
        gate = logits.gather(-1, index).softmax(-1)
        return logits, index, gate

    def forward_slow(self, x):
        """The definition, one token at a time."""
        _, index, gate = self.route(x)
        rows = []
        for t in range(len(x)):
            y = torch.zeros_like(x[t])
            for g, e in zip(gate[t], index[t]):
                y = y + g * self.expert(x[t], self.up[e], self.down[e])
            rows.append(y)
        return torch.stack(rows)

    def forward(self, x):
        """The same function with one batched matrix product."""
        T, D = x.shape
        logits, index, gate = self.route(x)
        # 1. One row per assignment, sorted by expert.
        expert_id = index.reshape(-1)
        order = expert_id.argsort(stable=True)
        token_id = order // self.k
        expert_id = expert_id[order]
        # 2. Dispatch: put the rows into a table (experts, slots, D).
        load = torch.bincount(expert_id, minlength=self.E)
        start = load.cumsum(0) - load
        slot = torch.arange(T * self.k) - start[expert_id]
        table = x.new_zeros(self.E, int(load.max()), D)
        table = table.index_put((expert_id, slot), x[token_id])
        # 3. All experts at once, then keep only the filled slots.
        out = self.expert(table, self.up, self.down)[expert_id, slot]
        # 4. Combine: weight each row and add the rows of the same token.
        out = out * gate.reshape(-1)[order, None]
        y = torch.zeros_like(x).index_add(0, token_id, out)
        self.last = (logits, index, load)
        return y

torch.manual_seed(8)
layer = SparseMoE(D=6, width=5, E=4, k=2).double()
x = torch.randn(9, 6, dtype=torch.float64, requires_grad=True)
fast, slow = layer(x), layer.forward_slow(x)
print("load", layer.last[2].tolist(),
      " largest difference %.1e" % (fast - slow).detach().abs().max())
print("finite differences agree:", torch.autograd.gradcheck(layer, (x,)))
names = [n for n, _ in layer.named_parameters()]
g_fast = torch.autograd.grad((fast**2).sum(), list(layer.parameters()))
g_slow = torch.autograd.grad((slow**2).sum(), list(layer.parameters()))
for name, a, b in zip(names, g_fast, g_slow):
    print("gradient of %-14s largest difference %.1e" % (name, (a - b).abs().max()))
perm = torch.randperm(9)
print("reordering the tokens reorders the output:",
      torch.allclose(layer(x[perm]), fast[perm]))
```

| Test | Result |
|---|---|
| Output of the fast and the slow version | equal to $4\cdot10^{-16}$ |
| Derivative for the input against finite differences | agrees |
| Gradients of all weights, fast against slow | equal to about $10^{-14}$ |
| Another order of the tokens | the outputs change their order in the same way |

The last test fails as soon as a capacity limit exists, because then the neighbours matter. This makes it a good unit test for a layer that claims to be dropless.

The table has as many rows for each expert as the busiest expert needs. Here the loads are 4, 5, 6 and 3, so the table has 24 rows for 18 assignments, and a quarter of the work is padding. A production kernel avoids this. The reference code in `transformers` instead loops over the experts that received something.

### Dispatch and combine as matrices

The same steps in linear algebra are useful for the backward pass. Let $X$ be the matrix of the token vectors, one row per token. Build a matrix $M$ with one row for each accepted assignment and one column for each token. A row contains a single 1, in the column of its token. Then $MX$ is the dispatch: it copies rows. A token with two experts is copied twice.

Combine multiplies the expert outputs by $M^\top$, with the gates as factors: $Y=M^\top\mathrm{diag}(g)\thinspace O$, where $O$ holds the output rows. $M^\top$ *adds* the rows that belong to the same token.

In the backward pass the roles change. The gradient for $X$ is $M^\top$ times the gradients at the expert inputs. So the two copies of a token send back two gradients, and they must be added. A frequent bug writes one over the other: `grad[token_id] = g` instead of `index_add`. Then the loss still falls, only more slowly. $M^\top$ is not the inverse of $M$. For a token with two copies, $M^\top M$ has a 2 on the diagonal.

Padding rows must contribute nothing. An expert with a bias turns a row of zeros into something nonzero. So use the marks and not the hope that zeros stay zeros. Treat the indices, the slice starts and the way back as part of the definition of the layer, with tests, and not as a detail of the optimization.

![Expert dispatch repeats some tokens and the combine step must sum their contributions.](../diagrams/llm-expert-dispatch.svg)

### Follow tokens through two expert ranks

A **rank** is one of the processes that work together, usually one per GPU. In this example the experts live on two ranks.

**Interview prompt.** Two ranks own four experts. Rank 0 owns experts 0 and 3. Rank 1 owns experts 1 and 2. Assume the ranks already know which assignments are accepted, so count only the transfer of accepted token rows and their results. Rank 0 starts with tokens $x_0=2$ and $x_1=3$. Rank 1 starts with $x_2=5$. The router proposes the following pairs. Capacity is two per expert. Keep earlier assignments in the displayed order and leave the weights of surviving assignments unchanged. Each expert returns a single number.

| Token | First expert and weight | Second expert and weight |
| --- | --- | --- |
| 0 | 2 with 3/4 | 0 with 1/4 |
| 1 | 2 with 1/2 | 1 with 1/2 |
| 2 | 1 with 3/4 | 2 with 1/4 |

Let the expert functions be $E_0(x)=2x+1$, $E_1(x)=3x+1$, $E_2(x)=4-x$, and $E_3(x)=x+7$. Find the packed expert inputs, the number of transfers in each direction and the final output.

**Worked answer.** Go through the assignments in order. Expert 2 is proposed by tokens 0, 1 and 2. It has two places, so it keeps tokens 0 and 1 and drops the second assignment of token 2. Expert 0 keeps token 0. Expert 1 keeps tokens 1 and 2. Expert 3 receives nothing.

*Packing.* The accepted counts are 1, 2, 2 and 0, so the slices start at 0, 1, 3 and 5. In the order of the experts, the packed inputs are $x_0$; then $x_1,x_2$; then $x_0,x_1$; then nothing.

*Transfers.* Rank 0 owns tokens 0 and 1. Their assignments to experts 1 and 2 are remote: token 0 to expert 2, token 1 to expert 2, token 1 to expert 1. So three rows go from rank 0 to rank 1, and three results come back. Token 2 lives on rank 1, and its accepted expert 1 is there too. Nothing goes the other way.

*Outputs.* For token 0, $\frac34(4-2)+\frac14(2\cdot2+1)=\frac{11}4$. For token 1, $\frac12(4-3)+\frac12(3\cdot3+1)=\frac{11}2$. For token 2 only expert 1 remains, and $\frac34(3\cdot5+1)=12$. A rule that renormalizes after a drop would return 16 for this token. So the rule must be written down.

*Padding.* If the program evaluates two empty rows for expert 3, it gets 7 twice, because of the bias. Expert 0 also returns 1 for its empty place. These rows belong to no token and must be ignored.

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

**Follow-up for a training design round.** Four groups own different experts. The experts are so large that each group splits its matrices over eight ranks. How many ranks does one copy of the layer need, and which traffic goes where? It needs $4\cdot8=32$ ranks. Two patterns of traffic exist. Tokens travel between the groups to the owner of their expert, in an all-to-all. Within a group, the eight ranks work on the same matrix product. For example, each computes a partial output from its slice of the hidden width, and these are added *before* the experts are combined. The second pattern is the more frequent one, so the eight ranks of a group belong on the fastest links. Then measure whether the exchange between the groups has become the bottleneck. In serving, a second copy of a popular expert can save traffic. It also takes memory that could hold the cache of more requests.

## A small experiment: sparse against dense

### What is compared

Does a mixture of experts really do better at the same work? We can test it in a few minutes on a CPU. The rules must be fair, so we first fix what "the same" means. The input has 16 numbers. The sparse layer has 16 experts of width 8 and runs 2 of them.

| Layer | Stored weights | Multiplications for a token |
|---|---|---|
| Sparse, 16 experts of width 8, top-2 | 16 · 384 + 256 = 6,400 | 2 · 384 + 256 = 1,024 |
| Dense with the same work, width 21 | 1,008 | 1,008 |
| Dense with the same weights, width 133 | 6,384 | 6,384 |

Note the router. With such small vectors it needs a quarter of the work. We count it.

There are two tasks. In the first, the inputs come in 32 groups, and each group has its own random linear rule. This is the situation for which experts are made. In the second, the input is one Gaussian cloud, and the target is one smooth random function. There are no groups to discover. The sparse layer is trained three times: without balancing, with the Switch loss (top-2 counts, weight 0.01), and with the balancing bias (step 0.01). Every line is the mean over five seeds. The error is the mean squared error divided by the variance of the target, so 1 means that nothing was learned.

```python
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D, RULES = 16, 32
# 16 experts of width 8, two per token: 2 * 3 * 16 * 8 = 768 multiplications,
# and 16 * 16 = 256 for the router. A dense layer of width 21 needs 1,008.
EXPERTS, WIDTH = 16, 8
SAME_WORK, SAME_WEIGHTS = 21, 133

def make_task(many_rules, seed):
    g = torch.Generator().manual_seed(seed)
    centre = 2.5 * F.normalize(torch.randn(RULES, D, generator=g), dim=-1)
    rule = torch.randn(RULES, D, D, generator=g) / D**0.5
    mix = torch.randn(64, D, generator=g) / 8

    def sample(n):
        noise = torch.randn(n, D, generator=g)
        if many_rules:
            # 32 groups of inputs, each with its own linear rule.
            c = torch.randint(RULES, (n,), generator=g)
            return centre[c] + 0.5 * noise, torch.einsum(
                "nd,ndo->no", noise, rule[c])
        # No groups: one smooth function of a Gaussian input.
        return noise, torch.sin(noise @ rule[:4].reshape(D, 64)) @ mix
    return sample

class Dense(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(D, 2 * width, bias=False)
        self.down = nn.Linear(width, D, bias=False)

    def forward(self, x):
        gate, value = self.up(x).chunk(2, -1)
        return self.down(F.silu(gate) * value)

def train(kind, many_rules, seed, steps=3000, batch=512):
    sample = make_task(many_rules, seed)
    torch.manual_seed(100 + seed)
    if kind.startswith("dense"):
        model = Dense(SAME_WORK if "work" in kind else SAME_WEIGHTS)
    else:
        model = SparseMoE(D, WIDTH, EXPERTS, k=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = 3e-3 * min(1.0, 2 * (1 - step / steps))
        x, y = sample(batch)
        loss = F.mse_loss(model(x), y)
        if kind == "moe, loss":
            logits, index, _ = model.last
            f = F.one_hot(index, model.E).sum(1).float().mean(0) / model.k
            loss = loss + 0.01 * model.E * (f * logits.softmax(-1).mean(0)).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if kind == "moe, bias":
            load = model.last[2].float()
            model.select_bias -= 0.01 * torch.sign(load - load.mean())
    x, y = sample(20_000)
    with torch.no_grad():
        error = F.mse_loss(model(x), y).item() / y.var().item()
    busiest = float("nan")
    if kind.startswith("moe"):
        load = model.last[2].float()
        busiest = (load.max() / load.mean()).item()
    return error, busiest

kinds = ("dense, same work", "dense, same weights",
         "moe, no balancing", "moe, loss", "moe, bias")
threads = torch.get_num_threads()
torch.set_num_threads(1)
for many_rules in (True, False):
    print("32 rules, one per group" if many_rules else "one smooth function")
    for kind in kinds:
        begin = time.time()
        runs = np.array([train(kind, many_rules, seed) for seed in range(5)])
        mean, spread = runs.mean(0), runs.std(0, ddof=1)
        print("  %-20s error %.3f +- %.3f   busiest/mean %.2f   %.0f s"
              % (kind, mean[0], spread[0], mean[1], time.time() - begin))
torch.set_num_threads(threads)
```

| | 32 rules: error | busiest / mean | One smooth function: error | busiest / mean |
|---|---|---|---|---|
| Dense, same work | 0.873 ± 0.004 | | 0.358 ± 0.014 | |
| Dense, same weights | 0.534 ± 0.008 | | 0.123 ± 0.005 | |
| Sparse, no balancing | 0.514 ± 0.012 | 1.61 | 0.207 ± 0.011 | 2.02 |
| Sparse, Switch loss | 0.503 ± 0.006 | 1.49 | 0.203 ± 0.010 | 1.75 |
| Sparse, bias | 0.495 ± 0.010 | 1.06 | 0.208 ± 0.008 | 1.23 |

(± is the standard deviation over the seeds.)

### What the experiment shows, and what it does not

*At the same work the sparse layer wins, in both tasks.* It stores six times as many weights, and it can use them.

*At the same number of stored weights the answer depends on the task.* With 32 separate rules, the sparse layer is even slightly better than the dense one, with one sixth of the work. With one smooth function, the dense layer is clearly better, 0.123 against 0.207. If all weights are useful for every input, it is a loss to use only a part of them.

*Balancing makes the loads even at no measurable cost in error.* On the first task it seems to help a little: 0.514, 0.503 and 0.495. The differences are about as large as the spread over the seeds, so five runs do not prove it. The Switch loss with the weight 0.01 has only a weak effect here. The bias reaches nearly even loads. There was no collapse without balancing, only a factor of two. Collapse is a danger of long training with many experts, and this toy does not show it.

*The time is another story.* On our CPU, with one thread, the sparse layer took two to three times as long as the dense layer with the same *work*, and longer than the one with six times the work. Sorting, copying and small matrices cost time that no count of multiplications shows. This is the normal experience in the beginning of every MoE project.

The toy says nothing about language models. It shows the mechanism, and it shows how to set up the comparison: report both baselines, the equal work and the equal weights, and add the measured time.

**Practice.** A paper compares its MoE only with a dense model of equal active parameters and reports a win. Which question do you ask?

**Solution.** I ask for three more numbers. The first is the loss of a dense model with the same *total* parameters, or at least with the same memory during training. The second is the measured training time at equal hardware, since the router, the padding and the traffic are not in the active count. The third is the same comparison with a well tuned dense baseline: the same data, the same number of seeds, and its own learning rate.

## Training and inference costs

### Memory for training

In training, all experts must be stored, although each token uses only a few. And a weight does not come alone. With the optimizer Adam in mixed precision, each weight needs a 32-bit master copy, two 32-bit running averages, a gradient, and the copy for the calculation, about 16 bytes together (Chapter 40).

Take a model with 400 billion weights of which 40 billion are active. The arithmetic of training follows the active number: 6 FLOPs per active weight and token, so $2.4\times10^{11}$ FLOPs for one token. The memory follows the total number: $16\cdot4\times10^{11}=6.4$ TB. A dense model with 100 billion weights needs 2.5 times the arithmetic, but only 1.6 TB. A mixture of experts buys arithmetic with memory.

**Who holds which expert?** In data-parallel training every device holds the whole model. For experts this is hopeless. **Fully sharded data parallelism** (ZeRO-3, Chapter 41) stores only a slice on each device and collects the weights of a layer before it is used. Then every device collects *all* experts in every step, although its tokens need only some of them. **Expert parallelism** does the opposite: each device owns some experts with their optimizer state, and the *tokens* travel (Chapter 42). Token vectors are small compared with expert weights, as long as there are not too many tokens. A redesign of the open training code Olmo-core for MoE models gives this as its starting point: with the older sharded design, the throughput fell when the stored experts grew, although the useful work per token stayed almost the same ([Tao et al., 2026](https://arxiv.org/abs/2611.18956)).

**Noisy gradients.** An expert learns only from its tokens. In a batch of $T$ tokens these are about $kT/E$. With one million tokens, top-8 and 256 experts, each expert sees about 31,000 tokens. The shared parts see all one million. An expert that is used rarely gets a noisy gradient. So MoE models profit more from large batches than dense ones.

**More weights overfit faster.** With repeated data, the total number of weights counts, and not the active number. [Jha et al. (2026)](https://arxiv.org/abs/2609.11917) trained models with 80 million to 1 billion active weights. Dense models with 80 million weights could repeat their data more than 8 times with little harm. The sparse models began to suffer at 4 repetitions and fell behind the dense ones after 32. Dropout and similar methods helped.

### Why the clock disagrees with the FLOPs

On paper, a sparse layer with the active size of a dense one needs the same time. In practice it is slower. Token vectors travel twice in each layer. All devices wait for the busiest one. Padding is calculated and thrown away. Small matrices use a GPU less well than large ones. The router and the sorting take time.

One number collects these effects: **model FLOPs utilization** (MFU), the useful arithmetic per second divided by the peak of the hardware. For MoE training it is usually lower than for dense training. So a comparison should use time, or money, and not only FLOPs.

### Inference: which weights must be read?

When a model generates text, each step must read the weights that it uses from memory, and this often takes longer than the multiplications (Chapter 18). For one token, an MoE model reads only its active weights. This is the good case. DeepSeek-V3 with one byte per weight reads 37 GB for a token and leaves the other 634 GB alone.

But a server handles many conversations in one batch. Different tokens choose different experts. With enough tokens nearly every expert is needed in every step. Then the server reads all 671 GB, and shares this cost among the tokens. Expert outputs are not stored and reused like the keys and values of attention. They are computed new for each token.

So single users and large services see different models. For one user, the sparse model decodes with the speed of its active size, if the whole model fits into fast memory. For a service, the batch must be large, so that each expert that was read works for many tokens. The next section calculates this.

## Parameter savings, active compute and memory traffic

### Match two budgets before comparing fine-grained experts

Suppose we make the experts smaller and choose more of them. Is this fair? There are two budgets. The stored weights are $3DEF$ for $E$ experts of width $F$. The active work is proportional to $kF$. If we split each expert into $m$ experts of width $F/m$ and choose $mk$ of them, then $E\cdot F$ and $k\cdot F$ stay the same. If we change only one of these numbers, the comparison is not fair.

For example, 8 experts of width $F$ with top-2, and 64 experts of width $F/8$ with top-16, match in both. The number of possible sets grows from $\binom82=28$ to $\binom{64}{16}\approx4.9\times10^{14}$. This is often given as the reason for small experts. It is a plausibility argument and not a proof: a large number of sets does not guarantee that the experts learn different things. Whether it helps is measured, and the scaling law below does this.

Three costs are not matched. The router grows with the number of experts. Each token travels to more places. And the matrices get smaller.

### The expected union of experts in a decode batch

How many different experts does a batch of $B$ tokens touch? Assume that every token picks $k$ of $E$ experts, all sets equally likely, and that the tokens are independent. One token misses a given expert with the probability $1-k/E$. All $B$ tokens miss it with $(1-k/E)^B$. So the expert is touched with $1-(1-k/E)^B$. Adding this over all experts gives the expected number:

```math
\mathbb E[U]=E\left[1-(1-k/E)^B\right].
```

We may add the probabilities although the experts of one token are not independent. The mean of a sum is always the sum of the means.

For top-2 of 8 and four tokens, $8(1-0.75^4)=5.47$. With 16 tokens it is 7.92. For DeepSeek-V3, with 8 of 256, a batch of 32 tokens touches 163 experts in each layer, and one of 128 tokens touches 252.

What does this mean for the cost? With 32 tokens, each expert that is read works for $32\cdot8/163=1.6$ tokens. With 1,024 tokens it works for 32. The bytes per *step* grow with the batch until all experts are read. The bytes per *token* fall. So it would be wrong to conclude that large batches are bad because they touch more experts.

Real routing is not uniform. Popular experts and similar neighbours make the union smaller. Measure it with recorded requests. One can also use this on purpose: [Pina et al. (2026)](https://arxiv.org/abs/2611.11696) let the tokens of a batch prefer experts that were needed anyway. On Qwen3-30B-A3B this read 25 to 31 percent fewer expert weights with a small change of the output distribution.

### Experts on slow memory: offloading and an expert cache

A model with 235 billion weights at 4 bits needs 134 GB (the file measured in the study below). A home computer has a GPU with 8 to 24 GB. Can it still run the model? A dense model would have to load everything for each token. A sparse model needs few experts. **Offloading** keeps the attention and the router on the GPU, and the experts in the main memory or on the disk. When the router chooses an expert, it is copied to the GPU, or the processor computes it where it is.

The copy is the bottleneck. For Qwen3-30B-A3B, one expert has 3 · 2048 · 768 = 4.7 million weights, 2.4 MB at 4 bits. One token uses 8 experts in each of 48 layers, 384 in total, or 0.9 GB. Over a connection with 25 GB/s this takes 36 ms if every expert must be copied, so at most 28 tokens per second.

An **expert cache** keeps some experts on the GPU. When a new one is needed, an old one must go. A common rule removes the expert that was not used for the longest time (least recently used, LRU). The best possible rule removes the one whose next use lies farthest in the future. This needs the future, so it is a measuring stick and not a program one can ship. We can compare them on an invented sequence of requests with popular experts and some repetition from token to token.

```python
import numpy as np

def make_trace(tokens, layers=8, experts=64, k=4, repeat=0.4, seed=12):
    """Expert sets for a decode: popular experts, and some reuse over time."""
    rng = np.random.default_rng(seed)
    popularity = 1 / np.arange(1, experts + 1)**0.7
    order = [rng.permutation(experts) for _ in range(layers)]
    previous = [None] * layers
    trace = []
    for _ in range(tokens):
        for layer in range(layers):
            gumbel = rng.gumbel(size=experts)
            draw = np.argsort(-(np.log(popularity) + gumbel))[:k]
            picks = set(order[layer][draw].tolist())
            if previous[layer]:
                old = [e for e in previous[layer] if rng.random() < repeat]
                picks = set((old + [e for e in picks if e not in old])[:k])
            previous[layer] = sorted(picks)
            trace.extend((layer, e) for e in sorted(picks))
    return trace

def misses(trace, places, rule):
    """Count loads of an expert that is not in fast memory."""
    if rule == "most popular, fixed":
        name, count = np.unique([64 * a + b for a, b in trace], return_counts=True)
        kept = set(name[np.argsort(-count)][:places].tolist())
        return sum(64 * a + b not in kept for a, b in trace)
    next_use, seen = [0] * len(trace), {}
    for i in range(len(trace) - 1, -1, -1):
        next_use[i] = seen.get(trace[i], len(trace) + 1)
        seen[trace[i]] = i
    cache, loads = {}, 0
    for i, item in enumerate(trace):
        if item not in cache:
            loads += 1
            if len(cache) == places:
                if rule == "least recently used":
                    victim = min(cache, key=lambda c: cache[c][0])
                else:
                    victim = max(cache, key=lambda c: cache[c][1])
                del cache[victim]
        cache[item] = (i, next_use[i])
    return loads

trace = make_trace(tokens=300)
print("requests:", len(trace), " different experts:", len(set(trace)), "of 512")
print("share of requests that must load an expert from slow memory")
for places in (64, 128, 256):
    row = [misses(trace, places, rule) / len(trace) for rule in
           ("least recently used", "most popular, fixed", "future known")]
    print("%3d places:  LRU %.3f   fixed %.3f   future known %.3f" % (places, *row))
```

| Places on the GPU, of 512 experts | LRU | The most popular ones, fixed | Future known |
|---|---|---|---|
| 64 | 0.496 | 0.600 | 0.311 |
| 128 | 0.377 | 0.430 | 0.202 |
| 256 | 0.214 | 0.206 | 0.107 |

The numbers are the share of requests that need a copy. LRU uses the repetition between neighbouring tokens. The fixed set uses only the popularity. Knowing the future halves the copies or does nearly so. In real measurements with OLMoE, [Bacon et al. (2026)](https://arxiv.org/abs/2611.15842) found that the ideal rule copies 2.1 times fewer experts than LRU, and that knowing the demand of the next 16 tokens gives 96 percent of this gain.

So prediction would help. How far can it go? [Dong et al. (2026)](https://arxiv.org/abs/2612.13265) studied eighteen models. In principle about 90 percent of the experts of the next token are predictable, after 64 steps only about 17 percent. A trained predictor reached about half of what is possible for the next step.

Can one train the router to repeat its choices? A study that fixed its criteria in advance ([Suram, 2026](https://arxiv.org/abs/2608.18261)) tried this with models of 137 million weights. The misses fell by up to 60 percent. But no setting reached 30 percent fewer misses with at most 1 percent more perplexity. On this evidence, locality costs quality.

### Popular experts in a serving cluster

In a large service the experts are spread over many GPUs. The busiest GPU sets the time of the step. In serving there is no training step that could balance the routing, and the traffic changes: many programmers in the morning, many translations in the evening.

The usual remedy is to store popular experts twice. DeepSeek-V3 used 32 such **redundant experts** for reading prompts, so each of 32 GPUs held 8 ordinary experts and one copy. The choice of the copies followed the measured load and was renewed about every ten minutes. The serving engine vLLM has the same function under the name expert parallel load balancer. By default it uses the statistics of the last 1,000 steps and moves experts every 3,000 steps. Its documentation gives the price for DeepSeek-V3: about 2.4 GB for one more expert per GPU, which is then missing for the cache of the conversations.

Check this number. One expert has 3 · 7168 · 2048 = 44 million weights, and there are 58 MoE layers. With one byte per weight this is 2.55 GB, or 2.38 GiB. It agrees.

### A worked deployment discussion

A team wants to double the number of experts at the same active width. "The quality improves, and serving costs the same, because the FLOPs are the same." Is this right?

*Memory first.* Write down the bytes of all weights, of the copies of popular experts, and of the cache. Doubling the experts nearly doubles the first number. If the cache shrinks for this, fewer requests fit into a batch.

*Then the bytes per step.* Use the expected union at the real batch size, not at the batch size 1. If the old model already touched all experts, the new one reads up to twice as much per step.

*Then the network.* One more expert on another machine can cost more than one on the same card.

*Then measure.* Compare models of equal quality at the median and at the 99th percentile of the latency, with realistic traffic.

Suppose the quality improves, but the 99th percentile gets worse. More capacity lowers the drops and adds padding. A copy of a hot expert lowers the waiting and takes memory. A good answer names which resource is exhausted, and which measurement would show it. "More capacity for the same FLOPs" is where the discussion starts.

### Executable routing counterexamples

The next program checks statements of the last sections: the derivative of a rejected score, both gate conventions by finite differences, the balance loss below 1, the collapsed router without z-loss, and the expected union by counting all cases.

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

The printed gradient −0.106 is the one that we calculated by hand. The balance value is 0.924, and two tokens with top-2 of 4 experts touch exactly 3 experts on average.

## Communication: node-limited routing

### What one all-to-all costs

Take 4 GPUs with 4 experts each. Every GPU has 256 tokens and uses top-2, so it sends 512 rows. If the choice is even, one quarter of the rows stay at home, and 384 travel. With $D=4096$ and 2 bytes per number, one row has 8 KB, and 384 rows have 3.1 MB. A link with 50 GB/s needs 63 microseconds. The results travel back, so the layer needs this twice, and the backward pass twice again.

Now let two experts of the first GPU be popular, with 20 percent of the choices each.

```python
import numpy as np

ranks, experts, k, tokens = 4, 16, 2, 256
owner = np.arange(experts) // (experts // ranks)

def exchange(share, seed=14):
    """Rows sent between ranks when experts are chosen with these shares."""
    rng = np.random.default_rng(seed)
    sent = np.zeros((ranks, ranks), int)
    for source in range(ranks):
        for _ in range(tokens):
            chosen = rng.choice(experts, k, replace=False, p=share)
            np.add.at(sent[source], owner[chosen], 1)
    return sent

even = np.full(experts, 1 / experts)
popular = even.copy()
popular[:2] = 0.2
popular[2:] = 0.6 / (experts - 2)
row_length, bytes_per_number, bandwidth = 4096, 2, 50e9
for name, share in (("even", even), ("two popular experts", popular)):
    sent = exchange(share)
    remote = sent * (1 - np.eye(ranks, dtype=int))
    busiest = max(remote.sum(0).max(), remote.sum(1).max())
    seconds = busiest * row_length * bytes_per_number / bandwidth
    print(name)
    print("  rows from rank (line) to rank (column):", sent.tolist())
    print("  expert rows per rank", sent.sum(0),
          "  busiest link end %d rows, %.0f microseconds one way"
          % (busiest, 1e6 * seconds))
```

With even choices the rows per GPU lie between 495 and 523. With the popular experts the first GPU gets 944, and the others about 370. Its network link must receive 712 rows instead of about 390. The exchange takes nearly twice as long, although the *total* number of rows is almost the same. So for an all-to-all, look at the busiest link, and not at the sum.

Per token and layer, the volume is $2kD$ numbers for the way there and back. For top-2 with $D=4096$ in bfloat16 this is 32 KB. A share $(R-1)/R$ of it crosses between devices when the experts lie evenly on $R$ devices.

### When can the communication be hidden?

While some rows travel, the GPU can compute others. The communication costs nothing if it always finishes before the computation. Compare the two times for one token and one expert. The expert with $D$ inputs and width $F$ needs $6DF$ FLOPs. The row goes there with 1 byte per number (FP8) and comes back with 2 bytes (BF16), $3D$ bytes together. Let $C$ be the speed of computing in FLOP/s and $B$ the speed of the network in bytes per second. The transfer is hidden if

```math
\frac{3D}{B}\le\frac{6DF}{C}\qquad\Longleftrightarrow\qquad\frac CB\le2F.
```

The width $D$ cancels. Only the width of the expert counts. The DeepSeek-V4 report gives this rule: with $F=3072$, each GB/s of network supports 6.1 TFLOP/s of computing. Halve the experts and choose twice as many, and the network must be twice as fast. This is the hidden price of fine-grained experts. Chapter 42 treats the schedules that overlap the two.

### Why a token should visit few nodes

A **node** is one machine, here with 8 GPUs. Inside a node the GPUs are connected by fast links (NVLink). Between the nodes the network is slower. DeepSeek-V3 gives 160 GB/s and 50 GB/s for its cluster. It places the 256 routed experts of a layer on 64 GPUs in 8 nodes, 32 experts on each node. How many nodes does a token visit if its 8 experts are chosen evenly?

It misses a given node if all 8 experts come from the other 224. There are $\binom{224}8$ such sets among $\binom{256}8$ sets, a share of 0.338. So a node is visited with the probability 0.662, and the expected number of visited nodes is

```math
8\left(1-\binom{224}{8}\Big/\binom{256}{8}\right)=5.30.
```

In the simulation of the laboratory 83 percent of the tokens visit more than four nodes. DeepSeek-V3 allows at most four: **node-limited routing**. For each node it adds the best $8/4=2$ scores on this node. The four nodes with the largest sums are open, and the 8 experts are chosen among them.

A row is sent once to each node over the slow network, and inside the node it is passed on over the fast links. Since the fast links are 3.2 times as fast, 3.2 experts per node cost nothing extra. The report notes that 4 · 3.2, or up to 13 experts per token, would fit into the same slow traffic.

The limit is a part of the model. It changes which sets of experts are possible, so a model trained with it should be served with it. And it is a choice for one machine room. The DeepSeek-V4 report (2026) removes the limit and hides the communication by splitting the experts into waves: while one wave computes, the next one travels.

## Architectural variants

### Fine-grained experts

Early models used a few large experts, each as large as a dense FFN. [DeepSeekMoE](https://arxiv.org/abs/2401.06066) (Dai et al., 2024) split them: many small experts, and more of them per token. As we saw, both budgets stay equal if 8 experts with top-2 become 64 experts of one eighth of the width with top-16.

Why could this be better? Think of a sentence about the price of a medicine. With two large experts, each expert must handle whole packages of topics. With sixteen small ones, the token can combine a piece for medicine, a piece for numbers and a piece for grammar. The limits are the ones that we calculated: a larger router, more traffic and smaller matrices.

### Shared experts

Some knowledge is needed by every token, for example common grammar. If only routed experts exist, each of them must learn it again. A **shared expert** runs for every token without a choice. The routed experts can then use their weights for special things. DeepSeek-V3 has one shared expert next to 256 routed ones.

Is it worth its place? The answers differ. OLMoE compared 32 routed experts with top-4 against 31 routed ones with top-3 plus a shared one. The version with the shared expert was slightly worse. The authors point to the number of possible sets: $\binom{32}4=35{,}960$ against $\binom{31}3=4{,}495$. Qwen3 left the shared experts out, while Qwen3-Next and Qwen3.5 have one again, and Kimi K3 has two.

A shared expert is also cheap to serve. It needs no exchange between devices, and it can be calculated while the rows of the routed experts travel.

### A narrow path for the routed experts

Every selected expert receives the full vector of $D$ numbers. With $D=7168$ and more and more experts per token, traffic and reading grow. **LatentMoE** ([Elango et al., 2026](https://arxiv.org/abs/2601.18089)) first projects the token to a smaller vector of length $\ell$. The routed experts work there, their weighted sum is formed there, and one matrix brings it back to $D$:

```math
y=\sum_{j\in\text{shared}}E_j(x)+W_\uparrow\Big(\sum_{e\in\mathcal T}g_e\thinspace E_e(W_\downarrow x)\Big),\qquad W_\downarrow\in\mathbb R^{\ell\times D},\quad W_\uparrow\in\mathbb R^{D\times\ell}.
```

Traffic and expert weights shrink by the factor $D/\ell$. One can spend this on more experts. Kimi K3 uses $\ell=3584$ with $D=7168$ and runs 16 experts instead of the 8 of Kimi K2: 16 rows of 3,584 numbers are exactly as many bytes as 8 rows of 7,168. Its report adds a normalization before $W_\uparrow$, because the long chain of matrices produced exploding values without it.

There is a price. $W_\uparrow$ can only write into $\ell$ directions of the stream. The shared experts keep the full width.

### Which layers

Not every FFN has to be sparse. ST-MoE used experts in every fourth layer. DeepSeek-V3 keeps its first three layers dense, Kimi K2 and K3 only the first. OLMoE makes all layers sparse.

The first layer is special. There the vector contains little more than the identity of the token, and a few words such as "the" are very frequent, so the balance is difficult. OLMoE found that the routing of its first layer settled much more slowly than that of the others. DeepSeek-V4 uses sparse layers from the beginning, but in the first three the choice is not learned: a fixed **hash function** of the token's number picks the experts. This is balanced as far as the word frequencies allow, and it needs no router ([Roller et al., 2021](https://arxiv.org/abs/2106.04426)).

One can also put the experts into fewer layers and make them larger there. [Sun and coauthors (2026)](https://arxiv.org/abs/2608.28511) kept the total and the active weights equal and saved a third of the GPU hours at 31.5 billion weights, because fewer layers have to exchange tokens.

### Upcycling

Training from zero is expensive, and often a good dense model exists. **Sparse upcycling** ([Komatsuzaki et al., 2022](https://arxiv.org/abs/2212.05055)) copies its FFN into every expert, adds a new router and continues the training.

What happens in the first step? All experts are equal, $v_1=v_2=\dots=v$. With renormalized gates, the output is $\sum g_ev=v$. The new model computes exactly the same function as the old one. With full-softmax gates it is $v$ times the sum of the selected probabilities. With 8 experts and top-2 at the start this is about $0.25v$, and the layer is damaged. So the gate convention matters here again.

Now look at the router's gradient. Every price $u^\top v_e$ is the same, so each price equals the average, and the gradient is exactly zero. The router can learn only after the copies have become different. They do, because they receive different tokens.

```python
import torch

def upcycle(dense, E, k):
    """Copy a trained dense layer into every expert and add a new router."""
    D, width = dense.down.out_features, dense.down.in_features
    layer = SparseMoE(D, width, E, k)
    with torch.no_grad():
        layer.up.copy_(dense.up.weight.T.expand(E, -1, -1))
        layer.down.copy_(dense.down.weight.T.expand(E, -1, -1))
        layer.router.weight.mul_(0.01)
    return layer

torch.manual_seed(15)
dense = Dense(8)
sparse = upcycle(dense, E=8, k=2)
x = torch.randn(500, 16)
y = sparse(x)
print("same function after the surgery:", torch.allclose(dense(x), y, atol=1e-5))

# What the copy would return with full-softmax gates, which do not add up to 1.
logits, index, _ = sparse.last
kept = logits.softmax(-1).gather(-1, index).sum(-1)
print("sum of two full-softmax gates: %.2f" % kept.mean().item())

# The copies do not stay equal, because they see different tokens.
optimizer = torch.optim.SGD(sparse.parameters(), lr=0.1)
target = torch.sin(3 * x)
((sparse(x) - target)**2).mean().backward()
print("gradient of the router: %.1e" % sparse.router.weight.grad.abs().max())
optimizer.step()
gap = (sparse.up[0] - sparse.up[1]).detach().norm()
print("distance of experts 0 and 1 after one step: %.4f" % gap.item())
```

The function is the same, the sum of two full-softmax gates is 0.25, the gradient of the router is zero up to rounding, and after one step the copies differ.

Upcycling pays when the remaining budget is small. In the original paper, a model trained from zero needed about 120 percent of the dense model's training to catch up. OLMoE repeated the test with a decoder and token choice, and there 25 percent was enough. Two further limits: the design of the dense model stays fixed, and the experts may remain similar, since all began at the same point.

### Beyond FFN experts

The idea of choosing by a router works for other parts too. In **mixture-of-depths** (Raposo et al., 2024) a router decides which tokens pass through a block at all. The others take only the residual path. The number of tokens per block is fixed, so the cost is known in advance. **Early exit** (Chapter 44) stops the calculation when the model is already sure. A mixture of attention heads selects heads. And small adapters such as LoRA can be experts on top of a frozen model, which keeps the number of trained weights small ([Zadouri et al., 2023](https://arxiv.org/abs/2309.05444)).

## Gating functions beyond softmax top-$`k`$

### Sigmoid affinities with normalised gates

With 256 experts the probabilities of a softmax are small, near 1/256, and each depends on all other scores. DeepSeek-V3 scores each expert separately, with a sigmoid: $\hat s_e=\sigma(w_e^\top x)$, a number between 0 and 1. Then it selects by $\hat s_e+b_e$ and divides by the sum of the selected scores: $`g_e=\hat s_e/\sum_{j\in\mathcal{T}}\hat s_j`$.

Take the selected scores 0.8 and 0.4. The gates are 2/3 and 1/3. Now add 100 more experts that are not selected. The gates do not change, and neither does the size of the scores. The balancing bias of 0.001 per step also has a fixed meaning, since the scores always lie between 0 and 1.

The sigmoid says how well one expert fits. It does not say that experts exclude each other. The competition comes from the top-$`k`$ step alone. The authors of the balancing bias found the sigmoid better than the softmax in their experiments. DeepSeek-V4 replaced it by $\sqrt{\mathrm{softplus}(\cdot)}$, which has no upper limit. The report gives no reason.

### ReLU routing

Can we avoid the jump? **ReMoE** ([Wang, Zhu and Chen, 2024](https://arxiv.org/abs/2412.14711)) uses $g=\mathrm{ReLU}(W_rx)$: the gate of an expert is its score, or zero if the score is negative. An expert with the gate zero is not run. When a score crosses zero, the gate goes to zero *continuously*, so the output does not jump. For the scores 0.6, −0.1 and 0.2, the experts 1 and 3 run with these gates.

The number of active experts now differs from token to token. To reach a target on average, a penalty on the sum of the gates is added, and its weight is multiplied up or down during training until the share of zeros is right. The balance is a part of the same penalty. The authors report better results than top-$`k`$ for all tested sizes. The price is that the work per token is no longer known in advance.

There are also other functions that give exact zeros, such as sparsemax. A study with models up to 1 billion weights warns against simple expectations ([Brogueira et al., 2026](https://arxiv.org/abs/2610.06677)): the routers changed the spread of their scores until the function behaved almost as before, and no sparse function improved the validation loss.

### Soft MoE

**Soft MoE** ([Puigcerver et al., 2023](https://arxiv.org/abs/2308.00951)) makes no choice at all. Each expert has a few places, called **slots**. The input of a slot is a weighted mean of *all* tokens. Let $X$ hold $n$ tokens in rows and let $\Phi$ hold a learned vector for each of $s$ slots in columns. The number $`(X\Phi)_{ij}`$ says how well token $i$ fits slot $j$. Then

```math
D=\mathrm{softmax}_{\text{over tokens}}(X\Phi),\qquad \tilde X=D^\top X,\qquad
C=\mathrm{softmax}_{\text{over slots}}(X\Phi),\qquad Y=C\thinspace\mathrm{Experts}(\tilde X).
```

The first softmax makes the weights of the tokens in one slot add up to 1. The second does it for the slots of one token. Two tokens with the values 1 and 3 and the slot weights 0.25 and 0.75 give the slot the input 2.5.

The number of slots fixes the cost. Nothing is dropped, every expert has the same work, and everything is differentiable. The method worked well for images. But each slot contains all tokens, also the future ones. So it cannot be used directly in a decoder that writes from left to right.

## Why routed capacity helps: theory and scaling laws

### A clustering account of when experts help

Our small experiment suggested that experts help if the data have groups with different rules. [Chen et al. (2022)](https://arxiv.org/abs/2208.02813) proved a statement of this kind. In their classification problem, each input belongs to a cluster. A part of the input shows the cluster, and another part contains the signal for the label. What the signal means depends on the cluster.

Their first theorem is negative. In the stated setting, *no* single expert that adds up functions of the parts of the input can be right with a probability above 7/8 = 87.5 percent. Such a sum cannot connect "which cluster" with "which signal". The second theorem is positive. A mixture with enough nonlinear experts and a linear router, trained by gradient descent, reaches a test error close to zero. The router finds the clusters, and each expert solves an almost linear problem. Their experiments suggest that both parts are needed: with linear experts, or without clusters, the advantage disappears.

This is a statement about an invented distribution. It does not prove anything about text. But it asks the right question of a real model: does the routing follow a structure of the data? In OLMoE, after only 1 percent of the training, up to about 60 percent of the top-8 choices were already the final ones, and after 40 percent up to 80 percent. The structure that a router uses is found early. This also means that a bad early routing stays for long.

### Scaling laws for routed language models

A **scaling law** predicts the final loss from the size of a model and the amount of data (Chapter 12). For a sparse model we need two more numbers. The **expansion rate** $E$ says how many times more weights the MoE layer stores than the dense layer that it replaces. The **granularity** $G$ says how many times smaller one expert is than the dense layer. A token uses $G$ experts, so the active size does not depend on $G$. The layer has $GE$ experts. For example, $E=8$ and $G=4$ means 32 experts of one quarter of the width, and 4 run.

**The first law.** [Clark et al. (2022)](https://arxiv.org/abs/2202.01169) trained routed models of many sizes on 130 billion tokens and fitted, in logarithms,

```math
\log L=a\log N+b\log E+c\log N\log E+d.
```

Here $N$ is the active size. Collect the terms with $\log E$: the slope is $b+c\log N$. For their S-BASE models they give $b=-0.108$ and $c=0.009$, with logarithms to the base 10. At $N=10^8$ the slope is $-0.108+0.072=-0.036$. So 8 times more experts multiply the loss by $8^{-0.036}=0.93$. At $N=10^{12}$ the slope is zero, and experts would not help any more. They concluded that routing helps less and less for large models.

**The second law.** [Krajewski et al. (2024)](https://arxiv.org/abs/2402.07871) saw a weakness: the amount of data was fixed. A large model on 130 billion tokens is undertrained, so its extra experts have too little to learn from. They varied the model size $N$, the number of tokens $D$ and the granularity $G$, at $E=64$, and fitted

```math
\mathcal{L}(N,D,G)=c+\Big(\frac{g}{G^{\gamma}}+a\Big)\frac{1}{N^{\alpha}}+\frac{b}{D^{\beta}}.
```

The three terms are the loss that no model can avoid, the loss because the model is too small, and the loss because it saw too little data. The fitted values are $a=18.1$, $\alpha=0.115$, $b=30.8$, $\beta=0.147$, $g=2.1$, $\gamma=0.58$ and $c=0.47$. For dense models they give $a=16.3$, $\alpha=0.126$, $b=26.7$, $\beta=0.127$ and the same $c$.

Granularity appears only in the second term. With $G=1$ the bracket is 20.2, with $G=16$ it is 18.5, and it never falls below 18.1. So smaller experts improve the second term by at most 10 percent.

What do they cost? The router has $d_{\mathrm{model}}\cdot EG$ weights. The authors count the FLOPs of the training as

```math
F=\big(12d_{\mathrm{model}}^2c_f+d_{\mathrm{model}}EGc_r\big)\cdot D\cdot n_{\mathrm{layers}},\qquad c_f=6,\ c_r=14.
```

A block has $12d_{\mathrm{model}}^2$ active weights, with 6 FLOPs each. The router is charged 14 per weight, which includes the transport of the tokens. Now a trade-off exists: a larger $G$ lowers the loss at the same $N$ and $D$, but leaves fewer FLOPs for tokens.

The laboratory repeats this calculation. It takes $d_{\mathrm{model}}=64n_{\mathrm{layers}}$ from the paper and searches for the best depth and granularity at a given budget.

| Budget in FLOPs | Best $G$ | Predicted loss, sparse | Predicted loss, dense |
|---|---|---|---|
| $10^{20}$ | 16 | 2.56 | 3.01 |
| $10^{22}$ | 32 | 2.02 | 2.37 |
| $10^{24}$ | 32 | 1.61 | 1.89 |

It also reproduces four rows of the paper's table: the FLOPs to within 1 percent and the losses to within 0.03. In the paper the best $G$ grows from 8 to 64 when the budget grows from about $3\times10^{18}$ to $5\times10^{25}$ FLOPs, and the sparse model wins at every budget.

Two warnings belong to these numbers. The large budgets are extrapolated from much smaller models. And FLOPs are not time. In the authors' own test on a GPU, $G=8$ was faster to train to a given loss than $G=16$, because the routing took too long.

### What later laws added

[Abnar et al. (2025)](https://arxiv.org/abs/2501.12370) varied the **sparsity**, the share of inactive weights. Under a fixed number of weights or a fixed training budget they found a best sparsity. [Ludziejewski et al. (2025)](https://arxiv.org/abs/2502.05172) fitted dense and sparse models together, with over 280 runs. Their surprising result concerns memory. One expects that a sparse model always needs more. But for the same loss and the same training budget, the sparse model could need *less* memory than the dense one.

The Kimi K2 report defines sparsity differently, as all experts divided by the active ones. It fixes 8 active experts. To reach the validation loss 1.5, a sparsity of 48 needed 1.69, 1.39 and 1.15 times fewer FLOPs than the sparsities 8, 16 and 32. The team stopped at 48, that is 384 experts, because of the cost of the infrastructure.

[Sarkar et al. (2026)](https://arxiv.org/abs/2608.10605) bring both sides together, with models up to 79 billion weights. In their law, a pure FLOP budget has *no* best sparsity inside the tested range: sparser was always better. A best value appears only when the real costs of the cluster enter, such as memory, traffic and the speed that is actually reached.

This is the common lesson. At fixed computation, more and smaller experts lower the loss, with smaller and smaller gains. The place to stop is decided by memory, communication and serving, which a law of FLOPs does not contain.

## Fine-tuning, compression and pruning

### Fine-tuning a sparse model

A trained MoE model stores many weights, and a small dataset can be memorized easily. Zoph et al. (2022) saw this for ST-MoE: on a task with 250 examples the sparse model reached a lower training loss than the dense one and a worse result on new data. Moderate dropout helped a little. They also trained only parts of the model. Training everything *except* the MoE weights was about as good as training everything. Training *only* the MoE weights was much worse. This saves memory too, since most weights are in the experts.

With many varied instructions the picture is better. [Shen et al. (2023)](https://arxiv.org/abs/2305.14705) found that sparse models were worse than dense ones of the same work when tuned directly on single tasks, but profited *more* from instruction tuning.

What happens to the routing? A narrow dataset uses few experts. [Wang et al. (2024)](https://arxiv.org/abs/2407.01906) used this on purpose. They found that the routing for one task is concentrated on few experts, and that these differ between tasks. Training only the experts that matter for a task matched or beat full fine-tuning.

Four questions belong into every plan. Is the capacity large enough that nothing is dropped, in training and in evaluation? Is the balancing loss still on, and does it push a narrow dataset into experts that have nothing to do with it? Is the router frozen or not? And do the loads of each layer still look like those of the base model on ordinary text?

**LoRA** adds small matrices to frozen weights (Chapter 35). In a sparse model this needs a decision. One can adapt only attention and shared parts. Or each expert gets its own adapter. With 128 experts in 48 layers these are 6,144 sets of adapters, of which many see hardly any data.

### Quantization

**Quantization** stores each weight with fewer bits (Chapter 45). Sparse models need it most, because their problem is the memory, and suffer little from it in speed, because each expert is used rarely. The model gpt-oss-120b was post-trained with its expert weights in a 4-bit format with 4.25 bits per weight. Of the 116.8 billion weights, 114.7 billion are in the MoE layers. They need $114.7\cdot4.25/8=60.9$ GB, and the model fits on one GPU with 80 GB. DeepSeek-V4 also stores its routed experts in a 4-bit format and trained for it. QMoE went below one bit per weight for an old model with 1.6 trillion weights ([Frantar and Alistarh, 2023](https://arxiv.org/abs/2310.16795)).

One difficulty is special to experts. Good methods look at typical inputs of each matrix, taken from a few **calibration** texts, and choose the rounding so that the *outputs* change little. An expert that is rarely selected gets few inputs. Take 128 texts with 2,048 tokens, 262,144 tokens in total. With top-8 of 128 experts the mean is 16,384 inputs for each expert, which is plenty. An expert with one hundredth of the mean load gets 164. An FFN with $D=2048$ inputs cannot be judged from 164 examples, because they span at most 164 of 2,048 directions. [Wen et al. (2026)](https://arxiv.org/abs/2612.29854) name this **expert starvation**. They create artificial inputs from the rows of the router: the difference $w_i-w_j$ of two rows points from the region of expert $j$ into the region of expert $i$.

Keep the router itself in higher precision. It is tiny, and a rounded score can change the choice of the expert, which is a jump.

### Pruning and merging experts

If some experts are hardly needed for your purpose, remove them. The memory falls almost in proportion. The work per token does not change, since still $k$ experts run.

Which experts can go? The simplest score is how often an expert is chosen. The method REAP uses a score that also takes the size of the expert's contribution into account. Both judge every expert alone. [Tseng et al. (2026)](https://arxiv.org/abs/2609.18916) argue that experts work together, so that two experts can replace each other: each one alone looks useless, but both must not go. Their score contains terms for pairs.

Do not trust a small change of the perplexity. In [a study with OLMoE](https://arxiv.org/abs/2612.01722) (Raman et al., 2026), removing a quarter of the experts by their importance for one domain raised the perplexity there by only 7 to 15 percent. But the accuracy on tasks fell by 7 to 13 points. [Rasymas et al. (2026)](https://arxiv.org/abs/2611.12240) compared pruning with merging similar experts on five tasks of a company. Pruning was better in 16 of 20 comparisons. Most failures were broken formats, for example invalid JSON, and not wrong content. General benchmarks had not shown the difference.

## Routing during fine-tuning and reinforcement learning

### Why a small update can change a lot

Reinforcement learning for language models (Chapters 29 and 36) generates answers with one version of the model and improves another version with them. Each token gets the weight

```math
w_t=\frac{\pi_\theta(y_t\mid\cdot)}{\pi_{\mathrm{old}}(y_t\mid\cdot)},
```

the probability under the new model divided by the probability under the old one. This is the **importance ratio**. The method keeps it near 1 by clipping. It assumes that a small change of the weights makes a small change of the probabilities.

Top-$`k`$ routing breaks this assumption at some places. Let $\Gamma$ be the distance between the $k$-th and the $(k+1)$-th score of a token. If a change of the scores is larger than $\Gamma$, an expert is exchanged. Then the output jumps, as in our small example, where a change of 0.02 moved it from (1.33, 0.33) to (0.99, 0). For all other tokens the output changes only in proportion to the small change.

How many tokens are so close to a tie? The distances $\Gamma$ have some density, and it is not zero at zero. So the share of the tokens that flip grows in proportion to the size of the disturbance. An exercise below calculates the constant.

The laboratory shows this with one layer of 64 experts, top-8 and 4,000 tokens:

| Noise on the scores | Tokens with another set | Change of the log-probability, flipped | not flipped |
|---|---|---|---|
| 0.001 | 0.8 % | 0.075 | 0.00026 |
| 0.01 | 7.6 % | 0.076 | 0.0027 |

Ten times more noise flips about ten times as many tokens. But the *size* of the jump stays the same. It is about 290 times the change of the other tokens in the first line. And one layer is only the beginning: if 0.8 percent flip in each of 48 layers independently, then $1-0.992^{48}=32$ percent of the tokens flip somewhere.

### Where the disturbance comes from, and what helps

One source is the update itself. The GSPO report ([Zheng et al., 2025](https://arxiv.org/abs/2507.18071)) measured that after each update of a 48-layer Qwen3 model with 30 billion weights, about 10 percent of the activated experts for the same text were different. Training with GRPO needed a remedy to converge: **routing replay** stores the experts that the old model used, and uses the same ones for the new model when the ratio is calculated. GSPO works with one ratio for the whole sequence instead. The single jumps matter less there, and the replay was not needed.

The other source is the machinery. The answers are generated by a fast inference program, the gradients by a training program with other kernels and another precision. [Ma et al. (2025)](https://arxiv.org/abs/2510.11370) found different routing between the two, and even between repeated passes under the same conditions. Their method, rollout routing replay, records the routing during the generation and replays it in training. They report that this prevents the collapse of the training.

In the laboratory, the replay brings all tokens back to the small continuous change. It has a cost: the router no longer feels the consequence of changing its own choice. This is a bias, accepted for stability.

And replay does not remove every difference. In OLMoE trained with GRPO, [Zhang (2026)](https://arxiv.org/abs/2612.02954) looked at the token positions whose gradient was suppressed by clipping. For 30 percent of them, 4,741 of 15,911, both programs had chosen the same experts in every layer. The mismatch had other sources there. Fifteen runs left open whether this changes the final accuracy.

**Practice.** The reinforcement learning of a sparse model collapses after some hundred steps. The same recipe works for a dense model. Name the first two measurements.

**Solution.** First, take stored answers and calculate their log-probabilities with the inference program and with the training program. Count the tokens whose expert sets differ, layer by layer, and compare the ratios of these tokens with the others. Second, do the same before and after one update. The first measurement finds a mismatch of the systems, the second the drift of the routing. Then test one remedy at a time: replay, a ratio for the whole sequence, the router in float32.

## What experts know: reading the routing

### A map is not a proof

It is tempting to record which experts are active for which text, and to name them: "expert 17 is the medicine expert". The record is easy to make, since the router writes it for free. But it shows only a correlation. To show that an expert is *needed*, remove it and measure the damage. This is an **ablation** (Chapter 59), and it needs a control group: remove equally many random experts with a similar load.

The two answers can differ. In multimodal models, [Ge et al. (2026)](https://arxiv.org/abs/2611.31576) found experts that receive almost only image tokens. In Qwen3-VL these get a quarter of all routing of image tokens. Removing them cost less than one percentage point on average, no more than removing random experts. The map lit up, but the function was elsewhere.

On text, the study of Raman et al. from above found a causal effect. Removing the experts that a domain uses most raised its perplexity 2 to 15 times more than removing matched controls.

### Steering

One can also push a token to chosen experts, by adding a number to their scores, and look at the text. [Athmaram et al. (2026)](https://arxiv.org/abs/2611.22120) did this with Qwen3-30B-A3B. Paths of experts that belong to a *format* changed the text that the model wrote. Paths that belong to a *topic* changed the probabilities of the next words, but had little effect on the text.

### How to answer the question "what do experts specialize in?"

Say first that it depends on the model and on the layer. Mixtral, with 8 large experts, showed patterns of syntax and tokens and little of topics. OLMoE, with 64 smaller ones, showed specialization on domains and words. OpenMoE found that the routing depends mostly on the identity of the token and hardly on its context, and that it is fixed early in the training ([Xue et al., 2024](https://arxiv.org/abs/2402.01739)). Then add how you would test it: route paraphrases, remove experts with controls, and compare with the share of the tokens that would be expected by chance.

This has a practical side. If experts had clean topics, one could ship a small medical model by removing the rest. The accuracy losses above show that this works only to a limited degree.

## MoE configurations of 2024–2026

The table uses the published configuration files and reports, read in December 2026. "Sparsity" is the number of routed experts divided by the experts selected for a token.

| Model | Routed experts | Selected | Shared | Sparsity | Expert width | Total / active parameters |
|---|---:|---:|---:|---:|---:|---|
| Mixtral 8x7B (2024) | 8 | 2 | 0 | 4 | 14,336 | 47B / 13B |
| OLMoE-1B-7B (2024) | 64 | 8 | 0 | 8 | 1,024 | 7B / 1B |
| DeepSeek-V3 (2024) | 256 | 8 | 1 | 32 | 2,048 | 671B / 37B |
| Qwen3-235B-A22B (2025) | 128 | 8 | 0 | 16 | 1,536 | 235B / 22B |
| gpt-oss-120b (2025) | 128 | 4 | 0 | 32 | 2,880 | 116.8B / 5.1B |
| Kimi K2 (2025) | 384 | 8 | 1 | 48 | 2,048 | 1.04T / 32B |
| Qwen3-Next-80B-A3B (2025) | 512 | 10 | 1 | 51.2 | 512 | 80B / 3B |
| GLM-5 (2026) | 256 | 8 | 1 | 32 | 2,048 | 744B / 40B |
| Qwen3.5-397B-A17B (2026) | 512 | 10 | 1 | 51.2 | 1,024 | 397B / 17B |
| Gemma 4 26B-A4B (2026) | 128 | 8 | 1 | 16 | 704 | 25.2B / 3.8B |
| DeepSeek-V4-Flash (2026) | 256 | 6 | 1 | 42.7 | 2,048 | 284B / 13B |
| DeepSeek-V4-Pro (2026) | 384 | 6 | 1 | 64 | 3,072 | 1.6T / 49B |
| Kimi K3 (2026) | 896 | 16 | 2 | 56 | 3,072 | 2.8T / 104B |

Three trends are visible. *Experts became smaller and more numerous*, from 8 to several hundred. *The sparsity rose* from 4 to about 50, and the active share of the weights fell from 28 percent to between 3 and 6 percent in the largest models. *There is no agreement on shared experts*, although most models of 2026 have one.

The gates differ as well. Mixtral, Qwen3 and gpt-oss use a softmax over the selected experts, DeepSeek-V3 and Kimi K3 use a sigmoid with normalization, DeepSeek-V4 uses the root of a softplus. For the balance, Qwen3 uses a loss over the whole batch, the DeepSeek models a bias with fixed steps, and Kimi K3 a bias from quantiles.

A check with the last line: 92 sparse layers with 896 experts of $3\cdot3584\cdot3072$ weights are 2.72 trillion. So nearly the whole model consists of routed experts.

## When a dense model is better

A sparse model is not simply the better design. It moves cost from arithmetic to memory and communication. So a dense model is the better choice when memory or communication is the limit, or when all weights are useful for all inputs.

| Situation | Why dense may win |
|---|---|
| One user on a device with little fast memory | All experts must be stored somewhere. Copying them is slow. A dense model of the size of the memory uses every byte. |
| Few requests with a strict time limit | Each expert that is read works for one or two tokens. |
| Little training data, or data repeated many times | The total number of weights overfits, not the active one. |
| One narrow task | No groups to divide, as in our second toy task. |
| Slow network between the devices | Two exchanges in every layer. |
| Small team, first version | Balance, dispatch and capacity are more things that can break. |

And a sparse model is attractive when the training computation is the limit, the data are plentiful and varied, the memory of many devices is available, and the service has many simultaneous requests. This is the situation of a large provider. It explains why most of the largest open models are sparse, while many small ones are dense.

The first row has an exception. A computer with a large, slowish main memory, say 128 GB, can hold a big model. A dense one would be too slow there, since it reads everything for each token. A sparse one reads only the active part. So "local" is not the criterion. Compare two numbers: does the *total* fit, and how fast can the *active* part be read? A machine with 128 GB at 200 GB/s, and a model with 120 GB in total and 4 GB active, give up to 50 tokens per second. A dense model with 120 GB gives 1.7.

## Recent work, 2025 and 2026

The sections above contain the newer designs where they belong. A few further directions are active, and an interviewer may ask what you find convincing. Most of the works of 2026 are preprints, and for most of them we read the abstract only. None of their experiments was repeated for this book.

*Routing that is stable.* Hard top-$`k`$ jumps, and this hurts reinforcement learning and reproducibility. StaVER ([Liang et al., 2026](https://arxiv.org/abs/2612.31670)) treats the choice as a hidden random variable, as the classical mixture did, and draws the experts. A single bound then contains the language loss and the balance. DeepSeek-V4 observed that jumps of the loss were tied to extreme values in the MoE layers and that the routing seemed to make them worse. Its remedy **anticipatory routing** calculates the choice with slightly older weights than the rest. The report says that the reason why it helps is not understood.

*Experts that die in silence.* The loss curve can look healthy while whole lower layers of experts have lost their function. [Jin et al. (2026)](https://arxiv.org/abs/2612.17604) report this and repair it with a temporary extra prediction loss at the first sparse layer.

*A cheaper router.* With thousands of tiny experts, the router $W_rx$ itself becomes the largest part of the work. [Wong et al. (2026)](https://arxiv.org/abs/2609.36301) factor it into two thin matrices. The cost for $M$ experts falls from about $MD$ to $(M+D)r$ with a small rank $r$. For $M=4096$, $D=2048$ and $r=64$ this is 0.39 instead of 8.4 million multiplications.

*Specialization again.* [Kariyama et al. (2026)](https://arxiv.org/abs/2612.03136) train experts by competition without a router first, as in 1991. If one could always pick the best expert afterwards, the result would be far better than with ordinary training. This is a statement about hindsight. Nobody can pick like this yet, and finding such a router is the open problem.

*Loops and experts.* A looped transformer applies the same layers several times (Chapter 19). [Bai et al. (2026)](https://arxiv.org/abs/2611.34276) spend the saved weights on more experts and report gains at equal weights and equal work.

What is still open? There is no accepted theory of what a good division into experts is. The scaling laws disagree on whether a best sparsity exists without system costs. And nobody can tell from the loss curve alone whether a router has found a useful structure early or an accidental one.

## Implementation laboratory

The two programs of this section are the reference code of the chapter. They are longer than the small programs above, because each one checks many claims at once. This first program is one complete MoE layer written the way an interviewer asks you to write it: a router, a table of experts, top-$`k`$ selection, a capacity limit, the two balancing terms, and a count of the tokens that were dropped. It follows the sorted-assignment idea of the section on dispatch. The loop over experts at the end is the only slow part, and a real kernel replaces it by one grouped matrix product.

Read the class in five steps. First the router scores each token and the softmax turns the scores into probabilities. The scores are computed in float32 even if the layer runs in a lower precision, as the section on router stability advised. Second, a stable sort picks the $k$ best experts, so that two equal scores are always resolved in favour of the lower expert number. Third, the gates are a softmax over the selected scores only, which is the selected-set convention. Fourth, every pair of a token and a chosen expert is one assignment. The assignments are sorted by expert, each one gets its place in the queue of its expert, and an assignment whose place is not below the capacity is dropped. Fifth, each expert processes its accepted rows, and the results are added back to the rows of their tokens with `index_add_`, weighted by the gates. The function returns the output, the Switch loss `aux`, the z-loss, the fraction of dropped assignments and the load of each expert.

After the class come six small tests. The first prints the shapes and the loads on 1,024 random tokens. The second sets the router to zero, so that all scores are equal, and checks that the tie rule sends every token to experts 0 and 1. The third counts the stored and the active weights. The fourth runs a backward pass on four tokens and shows which experts received a gradient. The fifth builds a layer with two experts and capacity one, in which two tokens fight for one place, and checks the outcome by hand. The last test trains the layer for 300 steps on random data, once without the balancing loss and once with it.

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

What does the output mean? The first line shows that the layer keeps the shape of its input, $1024\times64$, which a residual connection requires. The Switch loss is 1.005. For perfectly even routing it would be exactly 1, so a random router is very nearly even. The z-loss is 4.999. If all eight scores were equal, the logarithm of the sum of the exponentials would be $\ln 8=2.08$ and its square 4.32. The scores of a random router differ a little, which brings the value to about 5. Nothing was dropped, because the capacity is $\lfloor1.25\cdot2\cdot1024/8\rfloor=320$ places and the busiest expert received 303. The eight loads are 242, 263, 276, 231, 211, 303, 261 and 261. Their mean is $2\cdot1024/8=256$. So even a random router makes the busiest expert 18 percent busier than the mean and the quietest one 18 percent below it. This is the chance effect of the section on capacity.

The count of weights is $8\cdot24{,}576=196{,}608$ stored in the experts and $2\cdot24{,}576=49{,}152$ used for one token, because one expert has $64\cdot256+128\cdot64=24{,}576$ weights. The router adds $64\cdot8=512$. This is the quarter of active weights that $k/E=2/8$ predicts.

The gradient test shows two facts. The router has a nonzero gradient, so the gates do carry a learning signal to it. And the experts with a nonzero gradient, 0, 1, 2, 3, 6 and 7, are exactly the experts that the four tokens chose. Experts 4 and 5 stayed idle in this step and received nothing. The size of the router gradient, 24.35, has no meaning by itself, because the loss `y.sum()` was chosen only to have something to differentiate.

In the collision test, the first token wins the single place of expert 0 and keeps its output. The second token is dropped completely: it finds no place, so the layer returns zero for it and only the residual connection would carry it on. The dropped fraction is 0.5 and the proposed loads are 2 and 0. These are the numbers that the assertions check.

The training run is a toy and uses one seed, so treat it as an illustration. The router is tilted towards expert 0 at the start. Without the balancing loss the coefficient of variation of the loads at the end is 0.358. With the weight 0.5 it is 0.194. The direction agrees with the theory of the section on balancing. How large the effect is depends on the setup, and one run does not measure it.

### Laboratory: scaling laws, balancing, routing stability and communication

The second program is not a layer but a set of numerical checks of the theory sections. It has five parts, and each part prints lines that begin with a letter. Part A takes the published coefficients of the fine-grained scaling law, rebuilds four rows of the paper's table, and searches for the best granularity at three budgets. Part B trains two routing distributions on a toy task with two domains and compares balancing on each micro-batch with balancing on the pooled batch. Part C runs the balancing bias at three step sizes. Part D adds a small disturbance to router scores and counts how many tokens change their expert set and how much their log-probability moves. Part E counts how many nodes a token visits under uniform routing. Each part has its own seeded random generator, so the parts do not disturb each other, and the whole program takes about 15 seconds on a CPU.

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

The lines of part A are the check against the paper. The four table rows give FLOPs within 1 percent of the paper and losses within 0.03:

| Active parameters | FLOPs (here) | FLOPs (paper) | Loss (here) | Loss (paper) |
|---|---|---|---|---|
| $10^8$ | $2.94\times10^{18}$ | $2.95\times10^{18}$ | 3.110 | 3.133 |
| $10^9$ | $1.93\times10^{20}$ | $1.93\times10^{20}$ | 2.471 | 2.491 |
| $7\times10^9$ | $6.47\times10^{21}$ | $6.46\times10^{21}$ | 2.060 | 2.076 |
| $10^{12}$ | $4.98\times10^{25}$ | $4.97\times10^{25}$ | 1.356 | 1.367 |

The losses are lower than the paper's by 0.011 to 0.023. We do not know the reason. The coefficients in the paper are rounded, and so are the model sizes, and small rounding differences in the exponents change a loss of this size. We only claim that the formula and the table agree to this accuracy. The grid search then gives the best granularity: $G=16$ at $10^{20}$ FLOPs and $G=32$ at $10^{22}$ and $10^{24}$. The sparse model beats the dense model in the same law at every budget, for example 2.015 against 2.365 at $10^{22}$. These laws are fits to small models that are extended far beyond them, so the large budgets are extrapolations.

Part B prints the share of probability that each domain gives to its own four experts, and the Switch loss computed in two ways. With the loss on each micro-batch the share is 0.600. Uniform routing would give 0.5, so the router is held close to uniform inside every domain. With the pooled loss the share is 0.997, and the pooled loss stays at 1.000. The last line is the reference: a perfectly specialised router has micro-batch loss 2.00, which is $E/m=8/4$, and pooled loss 1.00. The pooled run reaches the specialised solution (micro-batch loss 1.986), while the micro-batch run pays for being evenly spread within each domain. This is the argument of Qiu et al. in numbers.

Part C shows what the step size does to the bias controller:

| Step $\gamma$ | Busiest load at step 0 | Steps until below 1.15 | Mean of the last 500 steps |
|---|---|---|---|
| 0.001 | 2.49 | 602 | 1.077 |
| 0.01 | 2.29 | 65 | 1.087 |
| 0.1 | 2.40 | 10 | 1.174 |

All three start from the same kind of imbalance, a busiest expert with 2.3 to 2.5 times the mean load. The small step is slow, 602 steps, and settles close to the mean. The large step is fast, 10 steps, and keeps swinging, so that the busiest expert stays 17 percent above the mean. The middle step is a compromise. The response time scales like $1/\gamma$, and 602, 65 and 10 are roughly in this proportion, which is what an integral controller predicts.

Part D prints, for two noise sizes, the share of tokens whose expert set changed and the mean change of the log-probability. With noise 0.001, 0.8 percent of the tokens changed their set. Their log-probability moved by 0.0745 on average, the others by 0.00026, a ratio of about 290. With noise 0.01, 7.6 percent changed their set and the movement was 0.0759 against 0.0027, a ratio of 28. Two observations matter. The share of flipped tokens grows in proportion to the noise, as the exercise on the flip probability predicts. And the size of a jump does not depend on the noise, which is why a flipped token is so much more dangerous than the others. The last number of each line is the movement with routing replay, that is, with the old expert sets kept. It equals the movement of the unflipped tokens, 0.00026 and 0.0027, so replay removes the jumps.

Part E counts nodes. With 256 experts on 8 nodes and 8 chosen experts, a token visits 5.295 nodes on average, and the simulation gives 5.297. The share of tokens that visit more than four nodes is 0.826. This is the reason why DeepSeek-V3 needs an explicit limit.

## Interview questions with model answers

These answers are short enough to be spoken in one or two minutes. Say the idea first, then the formula or the number, then one limitation.

**"How does a mixture of experts get more parameters without more compute?"** The layer holds $E$ expert networks, but a small router sends each token to only $k$ of them. So the layer stores $E$ experts' weights, while one token uses $k$ of them plus the router. Compute per token follows the active weights, and memory follows the total weights. For example, Mixtral stores 46.7 billion weights and uses 12.9 billion for a token. The price is that all experts must sit in memory, and that tokens must be sent to where their experts live.

**"The router picks the top $k$, which is a jump. How does it learn?"** It learns through the gates, the weights that multiply the chosen experts' outputs. While the chosen set stays the same, the output is a smooth function of the scores of the chosen experts, so the loss has a gradient with respect to them. The gradient compares the chosen experts with each other: an expert that lowers the loss more than the gate-weighted average gets a higher score. It sees nothing about experts that did not run. With top-1 and renormalised gates the only gate is always 1, so the task gives the router no gradient. Switch Transformer therefore uses the raw probability as the gate.

**"What is router collapse and how is it prevented?"** An expert that gets more tokens is trained more, so it becomes better, so the router sends it still more tokens. A few experts end up doing all the work, and the rest never learn. Remedies: an auxiliary loss such as $E\sum_ef_eP_e$ with a small weight, a bias that is nudged against the load (DeepSeek-V3), noise on the scores, a capacity limit, and a z-loss for the numerical side. Always log the load of every expert in every layer, because a single average can hide a collapse.

**"What is expert capacity, and what happens to a token that does not fit?"** Hardware wants fixed shapes, so each expert gets a table of $C=c\cdot kT/E$ places, where $c$ is the capacity factor, usually 1.0 to 1.25. An assignment that finds the table full is dropped: that expert does not process the token, and if all its experts drop it, only the residual connection carries it on. A larger $c$ drops less and wastes more on padding. Dropless systems such as MegaBlocks avoid the choice with grouped matrix products. Dropping makes a token's output depend on its neighbours, so it is unwelcome in fine-tuning and serving.

**"Why is MoE inference memory-hungry and sensitive to the batch size?"** One user with one token reads only $k$ experts per layer, so a step is as fast as for a dense model of the active size, if everything fits into fast memory. But a batch of $B$ tokens touches about $E[1-(1-k/E)^B]$ experts. For 8 of 256 and $B=128$ this is 252 of 256, so the step reads nearly the whole model. Bytes per step rise with the batch, and bytes per token fall. A service therefore needs large batches, and a single user on a small device gets little from sparsity.

**"Fine-grained or coarse experts?"** Cut each expert into $m$ pieces of width $F/m$ and choose $mk$ pieces. The stored weights and the active compute stay the same, but the number of possible expert sets rises, for example from 28 to about $4.9\times10^{14}$ for 8 experts with top-2 against 64 with top-16. In scaling-law fits this lowers the loss, with diminishing gains. The costs are a larger router, more destinations for every token, and smaller matrices that use the GPU worse.

**"Walk me through a batch of tokens in an MoE layer with expert parallelism."** *(Reported: Mistral AI, PracHub, 2026, in our wording. The page also asks why total parameters can far exceed active ones, what a balancing loss encourages, and when communication can erase the compute saving.)* Say your assumptions first, for example 64 experts on 8 GPUs, top-2, capacity factor 1.25. Each GPU scores its tokens with the router and picks two experts per token. It sorts the assignments by expert and drops those beyond the capacity. An all-to-all sends each row to the GPU that owns its expert. The experts run on their rows. A second all-to-all sends the results back with the token number and the gate. Each GPU multiplies by the gates and adds the rows of the same token, then the residual connection follows. The balancing loss pushes the router towards equal use of experts. Communication erases the saving when the network is too slow to hide behind the compute. That happens if the compute-to-network ratio exceeds $2F$ for expert width $F$, which the question on hiding the communication derives.

**"What is the idea of a shared expert, and what is auxiliary-loss-free balancing?"** A shared expert runs for every token and holds what all tokens need, such as common grammar, so that the routed experts can specialise. Auxiliary-loss-free balancing adds a bias to each expert's score for the choice only, not for the gate. After every step the bias of an overloaded expert goes down by a small amount and that of an underloaded expert goes up. This balances the load without a loss term that fights with the language-modelling loss. It is an integral controller: the step size trades the speed of correction against swinging around the target.

**"When would you not use a mixture of experts?"** When memory or the network is the limit, or when all weights are useful for every input. Typical cases are one user on a small device, few requests with a strict time limit, a slow network between devices, a narrow task without groups of inputs, little data that is repeated many times, and a small team building a first version. In these cases a dense model of the size of the available memory is often better. A machine with large but slow memory is an exception, because a sparse model reads only its active part.

**"A paper shows that its MoE beats a dense model with the same number of active parameters. Is that enough?"** No. Ask for the dense model with the same total parameters, which is the upper reference, for the measured training time on the same hardware, because routing, padding and traffic are not in the active count, and for a tuned dense baseline with the same data and several seeds. The sparse model should win against the equal-work baseline, and the honest question is by how much it loses to the equal-weights baseline.

## Hard interview questions with worked answers

Most large models of 2024 to 2026 are mixtures of experts, so interviewers ask for parameter arithmetic, for the reasoning behind balancing losses, and for the systems consequences of sparse routing. Each answer below starts from the definition, calculates in small steps, and ends with what an expert would add. The tag in brackets names the kind of question.

**Q1 (math). "Mixtral 8x7B has 47 billion parameters but uses about 13 billion per token. Derive both numbers."** Take the published shape: 32 layers, width $D=4096$, attention with 32 query heads and 8 key-value heads of size 128, and in each layer 8 SwiGLU experts with hidden size $F=14{,}336$, of which the router selects 2. The vocabulary has 32,000 entries and the input and output tables are separate. Count one layer. Attention has four matrices. The query and output matrices have $D\cdot D$ weights each, and the key and value matrices have $D\cdot(8\cdot128)$ each, so attention has $2\cdot4096^2+2\cdot4096\cdot1024=41.9$ million weights. One expert has three matrices of $D\times F$ weights, so $3\cdot4096\cdot14336=176.2$ million. The router has $8\cdot4096=32{,}768$ weights. A layer stores $41.9+8\cdot176.2=1{,}451$ million weights, and 32 layers store 46.4 billion. The two embedding tables add $2\cdot32000\cdot4096=262$ million, which gives about 46.7 billion. A token uses attention and 2 experts, $41.9+2\cdot176.2=394$ million per layer, so 12.6 billion for 32 layers plus 0.26 billion for the tables: 12.9 billion. The name "8x7B" suggests 56 billion, but only the feed-forward parts are repeated eight times. Say what you count: the program below includes the small norm weights and matches 46.70 and 12.88 billion.

**Q2 (math). "Explain the Switch Transformer balancing loss. Why is it a product of two terms?"** Take $E$ experts and a batch of $T$ tokens. Let $f_e$ be the fraction of tokens whose first choice is expert $e$, and $P_e$ the mean router probability of expert $e$ over the batch. The loss is $\alpha E\sum_ef_eP_e$. The fractions $f_e$ come from an argmax and have no derivative, so they act as fixed weights. The probabilities $P_e$ are smooth. The gradient therefore pushes down the probability of an expert in proportion to how much load it has now. Why not use only $f_e$? It cannot be trained. Why not only $P_e$? Equal mean probabilities do not mean equal counts. The product links both. If the counts follow the probabilities, $f=P$, then $E\sum_ef_e^2=1+\mathrm{CV}^2$, which is at least 1 and equals 1 only for the uniform distribution. The factor $E$ makes this reference value 1 for every number of experts. In the tiny layer of this chapter the loss is $8/7=1.14$. The weight $\alpha$ is small, about 0.01, because a strong balancing pressure makes the router ignore the content of the token. A low value is no proof of balance: the chapter shows a router with loss 0.924 and uneven loads. The z-loss is a separate term. It controls the size of the logarithm of the softmax denominator and does not limit the differences between scores.

**Q3 (math). "What is the capacity factor, and what fraction of tokens is dropped when routing is uneven?"** With static shapes each expert accepts at most $C=c\cdot kT/E$ assignments, where $c$ is the capacity factor, usually 1.0 to 1.25. An assignment that arrives at a full expert is dropped. If expert $e$ receives the share $f_e$ of the assignments, it can keep $c/E$ of them, so the dropped share of all assignments is $\sum_e\max(0,f_e-c/E)$, where $\max(0,z)$ means $z$ if $z>0$ and 0 otherwise. Take 8 experts, $c=1.25$, and one expert with 25 percent of the assignments while the other seven share the other 75 percent equally. The capacity is $1.25/8=15.6$ percent. The popular expert drops $25-15.6=9.4$ percent. The others get $75/7=10.7$ percent each, below the capacity, and drop nothing. Padding is the other side of the coin: with factor 1.25 and perfect balance, one fifth of all places is empty and is still computed and sent. In fine-tuning and inference a dropped token makes the output depend on other sequences in the batch, so dropless implementations such as MegaBlocks are preferred there.

**Q4 (depth). "How does expert parallelism communicate, and how large are the messages?"** Put different experts on different GPUs. Every MoE layer then needs two all-to-all exchanges. In the dispatch, every GPU sends each token's vector to the GPUs that own the chosen experts. In the combine, the expert outputs return. A token needs $2kD$ numbers per layer for the way there and back. For top-2, $D=4096$ and 2 bytes per number (bfloat16), this is $2\cdot2\cdot4096\cdot2=32{,}768$ bytes, 32 KiB. If the experts are spread evenly over $R$ devices, the share $(R-1)/R$ of it crosses a link, which is 28 KiB for $R=8$. Look at the busiest link, and not at the total: in the chapter's example, two popular experts on one GPU make its receiving link carry 712 rows instead of 390, nearly doubling the time, although the total number of rows hardly changes. So imbalance costs twice, in compute and in communication. The traffic is why large systems keep expert parallelism inside a node when they can, overlap the exchange with other work, and, as DeepSeek-V3 does, limit every token to a few nodes.

**Q5 (breadth). "Compare token-choice and expert-choice routing."** In token choice each token picks its best $k$ experts. The load of the experts is uneven, so one needs a balancing loss and a capacity limit. In expert choice (Zhou et al., 2022) each expert picks its best $C$ tokens from the batch. Every expert has exactly $C$ tokens by construction, so no balancing loss is needed, and a token may be chosen by several experts, or by none. The price is a dependence between tokens. Whether an early token is chosen depends on the scores of all tokens in the batch, including later ones. The chapter's test changes the second half of a sentence of 16 tokens and looks at the first half. Under first come, first served the first half never changes. With highest score first it changes in 77 percent of the sentences, and with expert choice in 96 percent. Training then sees information from the future that generation will not have. So token choice is the standard for decoders. Expert choice suits encoders and cases in which the whole input is present. Note that perfect balance means full tables, and it does not mean equal work for every token.

**Q6 (depth). "What are fine-grained experts, shared experts and auxiliary-loss-free balancing?"** DeepSeekMoE cuts each expert into $m$ smaller ones of width $F/m$ and routes to $mk$ of them. Both the stored weights and the active work stay equal, and the number of possible expert sets grows a lot: from $\binom82=28$ to $\binom{64}{16}\approx4.9\times10^{14}$ for $m=8$. This is a plausibility argument and not a proof that the experts learn different things. Shared experts run for every token and carry what all tokens need, so the routed experts need not each learn it. The evidence is mixed: OLMoE found a version with one shared expert slightly worse than one without, and Qwen3 dropped shared experts, while Qwen3-Next and Kimi K3 use them. DeepSeek-V3 replaced the balancing loss by a bias for each expert that is added to the scores only for the choice. After every step the bias of an overloaded expert falls and that of an underloaded one rises by a fixed small step. No gradient is involved, so the language-modelling gradient is not disturbed. A very small loss on single sequences, with weight 0.0001, was kept against extreme cases. The trend is from 8 large experts (Mixtral) to 256 routed and one shared (DeepSeek-V3) and more.

**Q7 (depth). "Why is MoE inference with small batches inefficient?"** For one token, the step reads only the weights of the $k$ chosen experts and is as fast as a dense model of the active size. This is the good case: Mixtral reads about 13 billion weights. With a batch of $B$ tokens, each expert is untouched by one token with probability $1-k/E$, and by all tokens with $(1-k/E)^B$. So the expected number of touched experts is $E[1-(1-k/E)^B]$. For top-2 of 8 this is 2 for $B=1$, 5.47 for $B=4$ and 7.92 for $B=16$. The step then reads nearly all 47 billion weights while it computes for 13 billion per token. That is wasteful for one request but good for a service: the bytes per step grow until all experts are read, and the bytes per token fall, because each expert that is read works for many tokens. High throughput therefore needs large batches and expert parallelism. Real routing is not uniform. Popular experts make the union smaller, so measure it on recorded traffic.

**Q8 (depth). "What do experts specialise in?"** It depends on the model and on the layer. The Mixtral paper compared the routing for papers in LaTeX, biology and philosophy and found nearly the same distributions. What it found were patterns of syntax and tokens: the word "self" in Python, or the spaces at the start of a line of code, went to the same experts, and neighbouring tokens often shared one. OLMoE, with 64 small experts, showed clear specialisation on domains and words. OpenMoE found that routing depends mostly on the identity of the token and is fixed early. A map of which expert fires on which text is a correlation only. To claim that an expert is needed, remove it and measure the damage against removing equally many random experts of similar load. In Qwen3-VL, experts that received a quarter of the image tokens could be removed at no more cost than random ones. So the practical idea of shipping a small medical model by deleting the other experts works only to a limited degree.

**Q9 (depth). "How do you build an MoE from a dense model, and what are the risks of fine-tuning one?"** Sparse upcycling copies the trained dense FFN into every expert and adds a new router. With renormalised gates the first output is $\sum_eg_ev=v$, so the model computes exactly the old function. With full-softmax gates and 8 experts with top-2 the selected gates sum to about 0.25, and the layer is damaged. The router's first gradient is zero, because all experts return the same value and all prices equal the average. The copies drift apart because they receive different tokens. Upcycling pays when the remaining budget is small: in the original paper a model trained from zero needed about 120 percent of the dense training to catch up, and OLMoE found 25 percent with a decoder and token choice. Fine-tuning has its own risk. A small dataset is memorised easily by the many weights. Remedies are dropout inside the experts, training everything except the expert weights, and freezing the router. Check that the capacity is large enough that nothing is dropped, and that the per-layer loads still look like those on ordinary text.

The next program checks the numbers of Q1 to Q4 and Q7. Run it and compare the lines with the answers above.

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

The program prints the following. In Q1 the attention part is 41.9 million and an expert 176.2 million, and the totals are 46.70 and 12.88 billion. In Q2 the Switch loss of nearly uniform scores is 1.000, and for the skewed scores, where expert 0 gets 71.3 percent of the tokens, it is 2.655. The mean gradient on the expert-0 scores is $-1.9\times10^{-6}$ in the first case, which is zero up to noise, and $+2.6\times10^{-4}$ in the second. A positive gradient means that gradient descent lowers the scores of the overloaded expert, as the answer says. In Q3 the dropped share is 0.0938 with a capacity of 0.15625 of the tokens per expert. In Q4 the bytes per token and layer are 32,768. In Q7 the simulated numbers of touched experts are 2.00, 5.44, 7.92 and 8.00 for batches of 1, 4, 16 and 64, and the exact formula gives 2, 5.47, 7.92 and 8.00. The simulation uses 2,000 repetitions, so a difference of 0.03 is chance.

**Q10 (math). "Your team has a fixed training budget. Should the experts be as large as the dense FFN?"** No, according to the fine-grained law of Krajewski et al. (2024). With granularity $G=d_{\mathrm{ff}}/d_{\mathrm{expert}}$, the loss is $c+(g/G^{\gamma}+a)N^{-\alpha}+bD^{-\beta}$, where $N$ is the number of parameters and $D$ the number of tokens. A finer expert lowers the first bracket from $2.1/1+18.1=20.2$ at $G=1$ to $2.1/16^{0.58}+18.1=18.5$ at $G=16$. The limit is 18.1. This is a gain of at most 10 percent in one term. The cost is the router, whose FLOPs grow with $EG$, because the paper charges $d_{\mathrm{model}}EG\cdot14$ per token and layer. Optimising the loss under the FLOP budget $F=(72d^2+14dEG)Dn_{\mathrm{layers}}$ gives, in the laboratory, a best $G$ of 16 at $10^{20}$ FLOPs and 32 at $10^{22}$ and $10^{24}$, not 1. What would an expert add? The law is a fit at $E=64$ to small models, and FLOPs are not time. Before committing, measure the step time at two or three granularities on your cluster, since grouped matrix products and all-to-all volume can move the optimum down. The authors' own wall-clock test showed $G=8$ faster than $G=16$.

**Q11 (depth). "Does it matter whether the balancing loss is computed on the micro-batch or on the global batch?"** Yes. The loss is smallest when the experts are used equally on the token set over which it is computed. A micro-batch of a large model holds few sequences, so a micro-batch loss asks almost every document to use all experts equally, and it punishes a router that sends code to code experts. Let each micro-batch hold one domain and let a specialised router spread it evenly over its own $m$ of $E$ experts. Then $f_e=P_e=1/m$ on these experts, and the loss is $E\cdot m\cdot m^{-2}=E/m$. Pooled over all domains every expert has $f_e=P_e=1/E$, and the loss is 1. With $E=8$ and $m=4$ the same router has loss 2 or 1, depending only on the scope. In the laboratory the micro-batch loss keeps the share of probability on the domain's own experts at 60 percent, which is near the 50 percent of uniform routing, and the global loss allows 99.7 percent. The cost of the global loss is one all-reduce of $E$ counts per layer. The risk is that global balance allows local imbalance, so keep watching the load of every device and keep a small sequence-level term against pathological sequences.

**Q12 (depth). "Explain DeepSeek-V3's bias balancing as a control system. How do you choose the step $\gamma$?"** The bias adds the sign of the load error, step after step, so it is an integral controller whose actuator only knows the sign. If all tokens prefer an expert by the score margin $\Delta$, the bias needs about $\Delta/\gamma$ steps to cancel it, so a small step is slow. Near the target the bias still moves by $\gamma$ in every step, up or down, so a large step makes the loads swing around the target. The laboratory shows both effects. With $\gamma=0.001$ the busiest expert needs 602 steps to come below 1.15 times the mean and then stays at 1.077. With $\gamma=0.1$ it needs 10 steps and stays at 1.174. Choose $\gamma$ so that the drift of the preferences in one step is well below $\gamma$, otherwise the controller lags, and so that the swing is below the capacity margin. Freeze the bias at the end of training, as DeepSeek-V3 did (0.001 for 14.3 trillion tokens and then 0), so that the routing is stationary during the last phase. The bias never enters the gates, so it does not distort the language-modelling gradient.

**Q13 (debugging). "Reinforcement learning of an MoE model collapses after a few hundred steps. The same recipe works for a dense model. What do you check?"** First, the consistency between the inference engine that generates the answers and the training engine that computes the gradients. Take stored answers, compute their log-probabilities in both, and count the tokens whose expert sets differ, layer by layer. Ma et al. (2025) found differences even between repeated passes under the same conditions. Second, the drift of the routing per update: the GSPO report measured that about 10 percent of the activated experts changed after one gradient step on a 48-layer model. Why does this hurt? The importance ratio of a token is the new probability divided by the old one, and clipping assumes that it stays near 1. A token that changes its expert set jumps. In the laboratory, with noise 0.001, 0.8 percent of the tokens flip in one layer, and a flipped token moves its log-probability about 290 times as much as an unflipped one. If 0.8 percent flip in each of 48 layers independently, $1-0.992^{48}=32$ percent flip somewhere. So the clipping removes or amplifies exactly these tokens. Remedies are routing replay (store the old experts and reuse them when the ratio is computed, which fixes the jump and gives up the router's feedback on its own choice), a ratio for the whole sequence as in GSPO, a router in float32 and a fixed tie rule. Measure the divergence between training and inference before and after the fix, since it is the direct measure.

**Q14 (design). "Why would you use sigmoid affinities and not a softmax for 256 experts?"** A softmax over 256 scores couples all experts through one denominator, and typical probabilities are near $1/256$. The gate of an expert then changes when unrelated scores change. If the 8 chosen gates are used without renormalising, they sum to a number near $8/256=0.03$ for a nearly uniform router, so the whole layer shrinks. A sigmoid scores each expert alone on a fixed scale between 0 and 1. Dividing by the sum over the chosen experts gives convex gates: for the scores 0.8 and 0.4 the gates are 2/3 and 1/3, and adding 100 more unselected experts changes nothing. The selection score with the balancing bias can be kept apart from the gate value, so balancing does not change the function that the loss differentiates. The trade-off: a sigmoid does not say that experts exclude each other, so competition comes only from the top-$`k`$ step. The configuration switch `norm_topk_prob` records which convention a checkpoint uses, and a mismatch silently changes the trained function.

**Q15 (math). "Each token picks 8 of 256 experts on 8 nodes. How many nodes does it visit, and what does a limit of 4 cost?"** Under uniform routing, a given node (32 experts) is missed if all 8 choices come from the other 224 experts. This has probability $\binom{224}{8}/\binom{256}{8}=\prod_{i=0}^{7}\frac{224-i}{256-i}=0.338$. A node is visited with probability 0.662, and by linearity of the mean the expected number of visited nodes is $8\cdot0.662=5.30$. The simulation gives 5.297, and 82.6 percent of the tokens visit more than 4 nodes. A limit $M=4$ caps the slow inter-node traffic at 4 sends per token. DeepSeek-V3 scores each node by the sum of its best $8/4=2$ affinities and opens the 4 best nodes. The cost is that the model can no longer use every combination of experts, which the router learns to live with. A model trained with the limit should be served with it. DeepSeek-V4 later removed the limit and hid the communication by sending experts in waves.

**Q16 (math). "In the classical mixture of experts, what is the responsibility and how does the gate learn?"** The model says that a gate picks expert $e$ with probability $\pi_e(x)$ and then the target is normal around the prediction $\mu_e(x)$ with width $\sigma$. So $p(y\mid x)=\sum_e\pi_e\mathcal N(y;\mu_e,\sigma^2)$. After seeing $y$, Bayes' rule gives the responsibility $h_e=\pi_e\mathcal N_e/\sum_j\pi_j\mathcal N_j$, the probability that expert $e$ produced this target. With two experts that predict 0 and 2, equal gates and the target 1.5, the densities are proportional to $e^{-1.125}=0.325$ and $e^{-0.125}=0.882$, so $h=(0.27,0.73)$. Differentiating $\log p$ gives, for the prediction of expert $e$, $h_e(y-\mu_e)/\sigma^2$, and for the score $s_e$ of a softmax gate $h_e-\pi_e$. The gate learns to predict from $x$ alone which expert will turn out right, and in the example the second score rises at rate $0.73-0.5=0.23$. Modern layers differ in two ways. They add the outputs, so experts cooperate instead of competing, and they force sparsity with a hard top-$`k`$. They also have no target inside the network, so no responsibility exists, and the router receives only the weak gradient of the final loss through the gates.

**Q17 (math). "Derive the gradient of the loss with respect to the router scores for top-$`k`$ with renormalised gates, and show what it cannot see."** Fix the chosen set $\mathcal T$. Let $v_e$ be the output of expert $e$ and $u=\nabla_yL$ the derivative of the loss with respect to the layer output. The output is $y=\sum_{e\in\mathcal T}g_ev_e$. A small change of gate $e$ by $\delta$ changes the loss by $\delta\thinspace u^\top v_e$, so $u^\top v_e$ is the price of expert $e$. The gates are a softmax over the chosen scores, with $\partial g_e/\partial s_j=g_e(\mathbf 1_{e=j}-g_j)$. The chain rule gives $\partial L/\partial s_j=g_j\thinspace[u^\top v_j-\sum_{e\in\mathcal T}g_eu^\top v_e]$: an expert whose price is below the gate-weighted average gets a higher score. For token A of the tiny layer, with target $(2,0)$, the prices are $-4/3$ and $1/3$, the average is $-7/9$, and the derivatives are $-10/27$ and $+10/27$. With target $(-1,0)$, which expert 3 would produce exactly, but which did not run, the derivatives are $26/27$, $-26/27$ and $0$. The router moves from the worst expert to the second worst and never learns that expert 3 was perfect. For top-1 the only gate is 1 and every derivative is zero. With the full-softmax gate a rejected expert $j$ still gets $-p_jy$, which carries information about $y$ only and none about $v_j$.

**Q18 (coding). "Write the dispatch step of an MoE layer without a loop over tokens."** Start with the array `index` of shape $(T,k)$ with the chosen experts. Flatten it, so that every pair of a token and an expert is one assignment, and sort the assignments by expert with a stable sort. The token of a sorted assignment is its position divided by $k$. Count the assignments of each expert, and take the exclusive prefix sum of the counts: this is the position where the slice of each expert starts. The place of an assignment inside its expert's queue is its sorted position minus the start of its expert. Copy the token rows into a table of experts by places, run all experts at once, and combine with the gates by adding the rows of the same token, using `index_add` or `np.add.at`, and not an assignment, because a token with two experts has two rows to add. For the tiny layer, with A to experts 1 and 2, B to 3 and 2, C to 1 and 2, the loads are 2, 3 and 1, the starts are 0, 2 and 5, and the sorted tokens are A, C, A, B, C, B. A capacity limit is one extra line: keep the assignment only if its place is below $C$. The cost is one sort of $kT$ numbers. Test the code against a loop over tokens, and test that permuting the tokens permutes the output (this fails if capacity limits exist).

```python
import numpy as np


def dispatch_plan(index, num_experts):
    """index: (T, k) chosen experts. Returns the assignments sorted by expert."""
    flat = index.reshape(-1)
    # Stable sort: assignments of one expert keep the order of the tokens.
    order = np.argsort(flat, kind="stable")
    expert = flat[order]
    token = order // index.shape[1]
    load = np.bincount(expert, minlength=num_experts)
    # Exclusive prefix sum: where the slice of each expert starts.
    start = np.cumsum(load) - load
    slot = np.arange(len(flat)) - start[expert]
    return token, expert, slot, load, start


# Tiny layer, experts numbered from 0: A -> (0, 1), B -> (2, 1), C -> (0, 1).
index = np.array([[0, 1], [2, 1], [0, 1]])
token, expert, slot, load, start = dispatch_plan(index, 3)
print("sorted tokens", token.tolist(), " slots", slot.tolist())
print("loads", load.tolist(), " starts", start.tolist())
assert token.tolist() == [0, 2, 0, 1, 2, 1] and slot.tolist() == [0, 1, 0, 1, 2, 0]
assert load.tolist() == [2, 3, 1] and start.tolist() == [0, 2, 5]
```

**Q19 (debugging). "The balancing loss in the training log is 1.0 for the whole run, but the dashboards show that some experts never get tokens. What is wrong?"** Several things can produce a flat 1.0. The most likely is pooling. If the loss is computed from counts and probabilities that were added over all layers, then each expert number is used equally often over the layers, even if every layer has collapsed on another expert. In the chapter's example, four layers collapse on experts 0, 1, 2 and 3. Layer by layer the loss is 4.00, which is the worst value, and pooled it is 1.00. Second, check the counts: a loss that counts only the first choice cannot see an expert that is always second, and with top-$`k`$ counts the even value is $k$, not 1 (the chapter prints 1, 2 and 3 for $k=1,2,3$). Third, remember that the loss is a surrogate, and a router can have loss 0.924 with uneven loads. So log the load of every expert in every layer, the share of dropped assignments, and the share of tokens that lost all their experts. Plot the busiest expert divided by the mean for each layer. Also report each share with its denominator, proposals or accepted work, because they differ as soon as something is dropped.

**Q20 (design). "A colleague says: double the number of experts at the same active width. Quality rises, and serving costs the same, because the FLOPs are the same. Is that right?"** The FLOPs per token are the same, but serving cost is not made of FLOPs only. Memory first: the weights of the experts double, so the memory for copies of popular experts and for the cache of the conversations shrinks, and fewer requests fit in a batch. Then the bytes per step. Take 8 of 256 experts and a decode batch of 128 tokens: the expected number of touched experts is $256[1-(1-8/256)^{128}]=252$. With 512 experts and the same batch it is $512[1-(1-8/512)^{128}]=444$. So each step reads about 1.76 times as many expert weights. At a batch of 1,024 the old model already touches all experts, and the new one reads up to twice as much. Then the network: more experts are spread over more devices, and each extra destination costs a message. Then padding: with the same capacity factor, smaller loads per expert have a larger relative fluctuation ($1/\sqrt\mu$). Finally measure at realistic traffic, median and the 99th percentile of latency, and compare models of equal quality. A good answer names the resource that runs out first, and the measurement that would show it.

**Q21 (math). "When can the all-to-all communication of an MoE layer be hidden behind computation?"** Count for one token and one expert with input width $D$ and hidden width $F$. The expert has three matrices of $D\times F$, so $3DF$ multiply-adds, which is $6DF$ FLOPs. Suppose the row travels there with 1 byte per number (FP8) and back with 2 bytes (bfloat16), $3D$ bytes. Let $C$ be the compute speed in FLOP/s and $B$ the network speed in bytes per second. Compute takes $6DF/C$ and communication $3D/B$. Communication is hidden if $3D/B\le6DF/C$, that is $C/B\le2F$. The width $D$ cancels. For $F=3072$ the limit is $C/B=6144$ FLOP per byte, so every GB/s of network supports 6.1 TFLOP/s of compute. Suppose, as an assumption for illustration, a GPU with 400 TFLOP/s of usable math and a network of 50 GB/s per GPU. Then $C/B=8000$, which is above 6144, and the transfer is not fully hidden even though the experts are large. Halve the expert width and choose twice as many, and the limit halves to 3072: the network must be twice as fast. This is the hidden price of fine-grained experts. The rule is a first estimate. It ignores latency, imbalance and the overlap that the schedule really reaches.

**Q22 (research). "How would you test whether your MoE decoder leaks information from future tokens through the capacity?"** The causal mask makes attention causal, and it says nothing about the capacity. If a full expert prefers the token with the higher score, a later token can push an earlier one out, and the output of the early token depends on the future. Design: take many sentences, keep the first half and replace the second half by other text, run the layer on both, and compare the routing and the accepted assignments of the first half, not only the attention or the loss. The measured quantity is the share of sentences in which an earlier token changes. The chapter's version of this test gives 0 percent for first come first served, 77 percent for highest score first and 96 percent for expert choice. Also test a dropless setting, which must give 0, and compare the loss in training mode with the loss in a generation setting, because a gap shows a mismatch. What the test cannot show is how much the leak helps the training loss. For that, train once with and once without the leak and compare the generation quality, with several seeds.

**Q23 (research). "Expert 17 fires on medical text. How would you show that it is the medical expert?"** Firing is a correlation. The router writes it for free, so it proves little. The claim is causal: the expert is needed for this domain. Remove expert 17, and measure the loss on medical text and on other text. Compare with a control: remove the same number of random experts, with similar load, many times, and report how the damage of expert 17 compares with the spread of the controls. Also check that the other layers are not the real carriers, and use the same prompts with paraphrases, since a token-level pattern can mimic a topic. In Qwen3-VL the experts that received a quarter of the image tokens were no more important than random ones, and on OLMoE the experts that a domain used most raised its perplexity 2 to 15 times more than matched controls. So the answer of the study decides, and the map does not. Also say what the test cannot show: removing an expert changes the load of its neighbours, and the damage may come from the broken balance and not from missing knowledge. Steering, that is adding a number to scores to push tokens to chosen experts, is a second, independent test.

## Exercises

Try each exercise on paper before you read the solution. Exercises 20.1 to 20.9 belong to the central results of the chapter. The next groups are short warm-up calculations, longer calculations and derivations, questions about code and diagnosis, and harder questions that combine several parts. Every number is derived in the solution, and the section "Check the hand calculations" repeats most of them in a program.

### Core exercises

**Exercise 20.1.** An MoE transformer has 32 layers and width $D=4096$. In each layer it has 64 routed SwiGLU experts of hidden width 1,408 with top-6 routing, plus 2 shared experts of the same size. Compute the total and the active feed-forward weights per layer.

*Solution.* One SwiGLU expert has three matrices of $D\times F$ weights, so $3\cdot4096\cdot1408=17.3$ million. The layer stores $64+2=66$ experts, which is $66\cdot17.3=1{,}142$ million, about 1.14 billion. A token runs 6 routed and 2 shared experts, so 8 experts, $8\cdot17.3=138$ million. The active share is $8/66=12.1$ percent. The router adds $64\cdot4096=0.26$ million weights to both counts, which does not change the picture. The shared experts count as active because every token uses them.

**Exercise 20.2.** A batch has 4,096 tokens, top-2 routing, 64 experts and capacity factor 1.25. What is the capacity per expert, and how many places exist in total?

*Solution.* There are $2\cdot4096=8{,}192$ assignments. With perfect balance each expert gets $8192/64=128$. The capacity is $1.25\cdot128=160$ places per expert, so $64\cdot160=10{,}240$ places. With perfectly even loads, $10240-8192=2{,}048$ places are empty. That is 25 percent more places than assignments, and 20 percent of all places are padding, because $2048/10240=0.2$. Padding is computed and sent over the network although it carries nothing.

**Exercise 20.3.** Show that the Switch loss equals $\alpha$ for perfectly uniform routing, and equals $\alpha E$ if all tokens go to one expert whose probability is close to 1.

*Solution.* The loss is $\alpha E\sum_ef_eP_e$. For uniform routing $f_e=P_e=1/E$ for each of the $E$ experts, so the sum is $E\cdot E^{-2}=1/E$, and the loss is $\alpha E\cdot\frac1E=\alpha$. If all tokens go to expert 1 and its mean probability is close to 1, then $f_1=1$, $P_1\approx1$, and all other products are near 0. The sum is about 1 and the loss is $\alpha E$. So the loss grows from $\alpha$ to $\alpha E$ with the imbalance, and $E$ is the factor that makes the uniform value independent of the number of experts.

**Exercise 20.4.** A team replaces a dense 7-billion model by an MoE with 7 billion active and 50 billion total parameters. The training speed in tokens per second falls by 30 percent. Give plausible causes.

*Solution.* The arithmetic per token is the same, so the loss of speed must come from elsewhere. Every MoE layer sends the tokens twice over the network, in the dispatch and in the combine, and an expert cannot start before its rows have arrived. All devices wait for the busiest expert, so any imbalance costs time. With capacity factor 1.25 one fifth of the places can be padding that is computed and thrown away. The matrices of single experts are small, and small matrices use a GPU worse than large ones. The router, the sorting and the copying take time that no FLOP count shows. And memory: with about 16 bytes per weight in mixed-precision Adam training, 50 billion weights need about 0.8 TB for the model state, against 112 GB for 7 billion, so more devices and more communication are needed. So a comparison must use measured time or money, and not FLOPs.

**Exercise 20.5.** In the fine-grained law with $g=2.1$, $\gamma=0.58$ and $a=18.1$, by what factor does the coefficient of $N^{-\alpha}$ fall when the granularity goes from 1 to 16, and what is the limit for $G\to\infty$?

*Solution.* The coefficient is $g/G^\gamma+a$. At $G=1$ it is $2.1+18.1=20.2$. At $G=16$, $16^{0.58}=e^{0.58\ln16}=e^{1.608}=4.99$, so $2.1/4.99=0.42$ and the coefficient is $18.52$. The ratio is $18.52/20.2=0.917$, a fall of 8 percent. For $G\to\infty$ the first term vanishes and the coefficient tends to $18.1$, which is $18.1/20.2=0.896$ of the starting value, a fall of 10 percent. So granularity improves the parameter term by a bounded factor, and the cost of the router, which grows with $G$, eventually wins.

**Exercise 20.6.** Each micro-batch contains one of four domains, and a router sends every domain evenly to its own 16 of 64 experts. Compute the Switch loss (without the factor $\alpha$) per micro-batch and over the global batch.

*Solution.* In one micro-batch, 16 experts have $f_e=P_e=1/16$ and the other 48 have 0. The sum $\sum_ef_eP_e=16\cdot\frac1{256}=\frac1{16}$, and the loss is $64\cdot\frac1{16}=4$, which is $E/m$ with $m=16$. Over the global batch each domain contributes a quarter of the tokens, and the 4 domains use disjoint sets of 16 experts, so every expert has $f_e=P_e=\frac14\cdot\frac1{16}=\frac1{64}$. The sum is $64\cdot64^{-2}=\frac1{64}$ and the loss is 1. The same router is penalised by a factor 4 when the loss is computed on micro-batches.

**Exercise 20.7.** Let the distance between the $k$-th and the $(k+1)$-th router score of a token have a probability density that equals $\rho$ near zero. Add independent Gaussian noise with a small standard deviation $\sigma$ to every score. About what fraction of the tokens changes its expert set?

*Solution.* Let $G\ge0$ be the original gap between the last selected and the first rejected score. The set changes when the noise of the rejected score exceeds the noise of the selected score by more than $G$. The difference of the two noises, $Z$, is a centred Gaussian with variance $2\sigma^2$. Given $Z=z>0$, the probability that $G< z$ is about $\rho z$, because the density near zero is $\rho$ and $z$ is small. So the probability of a swap is $\int_0^\infty\rho z\thinspace\frac{e^{-z^2/(4\sigma^2)}}{2\sigma\sqrt\pi}dz$. Put $u=z^2/(4\sigma^2)$, so that $z\thinspace dz=2\sigma^2du$. The integral becomes $\rho\frac{2\sigma^2}{2\sigma\sqrt\pi}\int_0^\infty e^{-u}du=\rho\sigma/\sqrt\pi$. The fraction of changed tokens grows in proportion to $\sigma$. This counts only the nearest pair and neglects swaps with farther experts. The laboratory gives a check: with $\sigma=0.001$, 0.8 percent of the tokens flipped, so $\rho\approx0.008\sqrt\pi/0.001=14.2$ per unit score. The formula then predicts $14.2\cdot0.01/\sqrt\pi=8.0$ percent for $\sigma=0.01$, and the laboratory shows 7.6 percent.

**Exercise 20.8.** DeepSeek-V3 activates 37 billion of 671 billion weights. With one byte per weight, how many bytes must be read for one token, and for a batch that touches every expert in every layer? From which batch size on is nearly every expert touched?

*Solution.* One token needs its active weights, 37 GB. If the batch touches all experts, the step reads 671 GB, shared by all tokens of the batch. For a batch of 1,024 tokens this is $671/1024=0.66$ GB per token, far below 37 GB. Nearly every expert is touched when $(1-8/256)^B$ is small. For 1 percent untouched, $B\ge\ln0.01/\ln(31/32)=4.605/0.0317=145$ tokens. So the per-token cost falls with the batch size, and the advantage of a single token lies at the other end of the scale.

**Exercise 20.9.** Why can Soft MoE not be used directly in a causal decoder?

*Solution.* The input of every slot is a softmax-weighted mean of all tokens in the sequence. The softmax over tokens includes tokens that come after position $t$, so the output at position $t$ depends on the future. A decoder that writes from left to right does not have these tokens when it generates. One could mask the future in each slot, but then every slot needs its own mean for every prefix, and the saving of the method is gone.

### Warm-up

**Exercise 20.10.** A router gives the probabilities 0.4, 0.3, 0.2 and 0.1 to four experts, and top-2 selects the first two. The two experts return the numbers 10 and $-5$. What does the layer return with renormalised gates, and what with the raw probabilities?

*Solution.* The selected probabilities add up to $0.4+0.3=0.7$. The renormalised gates are $0.4/0.7=0.571$ and $0.3/0.7=0.429$, so the output is $0.571\cdot10-0.429\cdot5=5.714-2.143=3.571$. With the raw probabilities it is $0.4\cdot10-0.3\cdot5=4-1.5=2.5$. The same experts ran, but the outputs differ by 30 percent, and the gradients to the router differ even more, as the chapter showed.

**Exercise 20.11.** A layer has $D=2048$ and 128 SwiGLU experts of hidden width 768, with top-8 routing. How many weights does it store, how many does a token use, and what is the ratio?

*Solution.* One expert has $3\cdot2048\cdot768=4{,}718{,}592$ weights. The 128 experts store $603{,}979{,}776$, about 604 million. A token uses 8 experts, $37{,}748{,}736$, about 37.7 million. The router has $128\cdot2048=262{,}144$ weights and is used by every token. The ratio of the expert weights is $8/128=1/16$, 6.25 percent. The router makes the active share slightly larger.

**Exercise 20.12.** Four tokens with top-2 routing make 8 assignments. Four experts receive the loads 5, 1, 1 and 1. Compute the mean load, the squared coefficient of variation and the ratio of the busiest load to the mean.

*Solution.* The mean is $8/4=2$. The deviations are $+3,-1,-1,-1$, so the variance is $(9+1+1+1)/4=3$. The squared coefficient of variation is variance divided by squared mean, $3/4=0.75$. The busiest expert has $5/2=2.5$ times the mean load. The last number is the one that a waiting machine feels, since the step takes as long as the busiest device.

**Exercise 20.13.** Two experts, four tokens, top-1. Expert 0 has the probabilities 0.9, 0.8, 0.3 and 0.2 for the four tokens. Compute the Switch loss (without $\alpha$). Then change the third probability to 0.7 and compute again.

*Solution.* For the first set, tokens 1 and 2 choose expert 0 and tokens 3 and 4 choose expert 1, so $f=(0.5,0.5)$. The mean probability of expert 0 is $(0.9+0.8+0.3+0.2)/4=0.55$, so $P=(0.55,0.45)$. The loss is $2(0.5\cdot0.55+0.5\cdot0.45)=2\cdot0.5=1.0$. For the second set the probabilities of expert 0 are 0.9, 0.8, 0.7 and 0.2. Now three tokens choose expert 0, so $f=(0.75,0.25)$, and the mean is $0.65$, so $P=(0.65,0.35)$. The loss is $2(0.75\cdot0.65+0.25\cdot0.35)=2\cdot0.575=1.15$. The loss rises as the load becomes uneven.

**Exercise 20.14.** A layer with $E=8$ experts and $k=1$ receives $T=100$ tokens, with capacity factor 1.25. How many places does an expert have, and how many places exist in total, if the capacity is rounded down or up?

*Solution.* The mean load is $kT/E=100/8=12.5$, and the capacity is $1.25\cdot12.5=15.625$. Rounded down it is 15 places, in total $8\cdot15=120$. Rounded up it is 16, in total 128. The rounding rule must be stated, since it changes the number of dropped tokens. Rounding down is the trap for small batches: with $T=3$, $k=2$, $E=8$ the capacity would be $\lfloor1.25\cdot6/8\rfloor=\lfloor0.94\rfloor=0$.

**Exercise 20.15.** Each token picks 2 of 8 experts, all sets equally likely. How many experts does a batch of 8 tokens touch on average? And a batch of 1 and of 32?

*Solution.* An expert is missed by one token with probability $1-2/8=0.75$, and by 8 tokens with $0.75^8=0.100$. So it is touched with probability $0.900$, and the expected number of touched experts is $8\cdot0.900=7.20$. For one token it is $8(1-0.75)=2$, as it must be. For 32 tokens, $0.75^{32}=1.0\times10^{-4}$, so the number is 7.999, practically all 8.

### Calculations and derivations

**Exercise 20.16.** Compute the router derivatives $\partial L/\partial s_j$ for token B of the tiny layer, whose scores are such that the probabilities are $(1,2,4)/7$ and the chosen experts are 3 and 2. Expert 3 returns $(0,-1)$ and expert 2 returns $(1,0)$. Use the loss $\frac12\Vert y-t\Vert^2$ with target $t=(0,-1)$.

*Solution.* The chosen probabilities are $4/7$ and $2/7$, which add up to $6/7$, so the gates are $2/3$ for expert 3 and $1/3$ for expert 2. The output is $y=\frac23(0,-1)+\frac13(1,0)=(\frac13,-\frac23)$. The gradient with respect to the output is $u=y-t=(\frac13,\frac13)$. The prices are $u^\top v_3=-\frac13$ and $u^\top v_2=\frac13$. The gate-weighted average price is $\frac23(-\frac13)+\frac13\cdot\frac13=-\frac29+\frac19=-\frac19$. Then $`\partial L/\partial s_3=g_3(\text{price}_3-\text{average})=\frac23(-\frac13+\frac19)=\frac23\cdot(-\frac29)=-\frac4{27}`$, and $\partial L/\partial s_2=\frac13(\frac13+\frac19)=\frac13\cdot\frac49=\frac4{27}$. Expert 1 did not run and has derivative 0. The two numbers add up to zero, as they must for a softmax over the chosen set. Gradient descent raises the score of expert 3 and lowers that of expert 2, which is right because expert 3 alone would return exactly the target.

**Exercise 20.17.** A mixture has three experts with the predictions $\mu=(0,1,2)$, the gate probabilities $\pi=(0.2,0.5,0.3)$ and $\sigma=1$. The target is $y=1.8$. Compute the responsibilities, and the derivatives of $\log p(y\mid x)$ with respect to the three gate scores.

*Solution.* The densities are proportional to $e^{-(y-\mu_e)^2/2}$. The squared distances are $3.24$, $0.64$ and $0.04$, so the values are $e^{-1.62}=0.198$, $e^{-0.32}=0.726$ and $e^{-0.02}=0.980$. Multiply by the gates: $0.0396$, $0.363$ and $0.294$. Their sum is $0.697$. So the responsibilities are $h=(0.057,0.521,0.422)$. The derivative with respect to score $s_e$ is $h_e-\pi_e$, so $(-0.143,+0.021,+0.122)$. They add up to zero. The first expert predicted far from the target, so its gate score falls, and the third expert, which predicted closest, gains most.

**Exercise 20.18.** The load of one expert is nearly normal with mean $\mu$ and standard deviation $\sqrt\mu$. Show that the expected overflow above the mean, $\mathbb E[\max(0,n-\mu)]$, is $\sqrt{\mu/(2\pi)}$, and estimate the expected overflow for a capacity $C=1.25\mu$ with $\mu=64$.

*Solution.* Write $n=\mu+\sigma Z$ with $Z$ standard normal and $\sigma=\sqrt\mu$. Then $\mathbb E[\max(0,n-\mu)]=\sigma\int_0^\infty z\varphi(z)dz$, where $\varphi(z)=e^{-z^2/2}/\sqrt{2\pi}$. Since $z\varphi(z)=-\varphi'(z)$, the integral is $\varphi(0)=1/\sqrt{2\pi}$. So the overflow is $\sigma/\sqrt{2\pi}=0.4\sqrt\mu$, and as a share of the mean $0.4/\sqrt\mu$, which is 5 percent for $\mu=64$. For the capacity $C=\mu+a\sigma$ the same steps give $\mathbb E[\max(0,n-C)]=\sigma[\varphi(a)-a(1-\Phi(a))]$, where $\Phi$ is the distribution function. Here $a=0.25\cdot64/8=2$, $\varphi(2)=0.0540$, $1-\Phi(2)=0.0228$, so the bracket is $0.0540-0.0455=0.0085$. Multiply by $\sigma=8$: $0.068$ tokens, which is $0.068/64=0.11$ percent of the load. The exact binomial value in the table of the chapter is 0.13 percent. The normal approximation is slightly low, because the binomial has a longer right tail.

**Exercise 20.19.** For a token with scores $s_e$ the z-loss is $(\log Z)^2$ with $Z=\sum_ee^{s_e}$. Show that adding a constant $c$ to all scores changes the z-loss but not the routing, and give a router that is completely collapsed and has z-loss zero.

*Solution.* After adding $c$, every exponential is multiplied by $e^c$, so $Z$ becomes $e^cZ$ and $\log Z$ becomes $\log Z+c$. The probabilities $e^{s_e}/Z$ do not change, so neither do the selection and the gates. The z-loss becomes $(\log Z+c)^2$. It is smallest at $c=-\log Z$, where $\log Z$ becomes 0. So the z-loss fixes the free common level of the scores. It says nothing about differences. Take the scores $s=(\log0.999,\log0.001)$. Then $Z=0.999+0.001=1$, $\log Z=0$ and the z-loss is exactly zero, although the router sends nearly every token to expert 1. The derivative with respect to a score is $2\log Z\cdot p_e$, which is also zero here.

**Exercise 20.20.** In the tiny layer the loads are $n=(2,3,1)$ for three tokens with top-2 routing, and the mean probabilities are $P=(\frac37,\frac27,\frac27)$. Compute $E\sum_ef_eP_e$ with $f_e=n_e/T$. What value would perfectly even routing give, and what do you conclude?

*Solution.* The fractions are $f=(\frac23,1,\frac13)$, which add up to $k=2$. The sum is $\frac23\cdot\frac37+1\cdot\frac27+\frac13\cdot\frac27=\frac{6}{21}+\frac{6}{21}+\frac{2}{21}=\frac{14}{21}=\frac23$. Times $E=3$ the loss is 2. For perfectly even routing, $f_e=k/E$ and $P_e=1/E$ for all experts, so $E\sum_e\frac kE\cdot\frac1E=k=2$. So the layer sits exactly at the value of perfect balance, although the loads are 2, 3 and 1. The loss is a surrogate: it multiplies the loads by mean probabilities, and here the busiest expert has only a small mean probability. Never accept the value of this loss as proof of balance. Plot the loads themselves.

**Exercise 20.21.** Derive the expected number of different experts touched by a batch of $B$ tokens that each pick $k$ of $E$ experts with all sets equally likely. Check the formula for $E=4$, $k=2$, $B=2$ by listing all cases.

*Solution.* Let $I_e$ be 1 if expert $e$ is touched and 0 otherwise. One token misses expert $e$ with probability $1-k/E$, because it picks $k$ of the $E$ experts evenly. The $B$ tokens are independent, so all miss it with $(1-k/E)^B$, and $\mathbb E[I_e]=1-(1-k/E)^B$. The mean of a sum is the sum of the means, even if the $I_e$ are dependent, so $\mathbb E[U]=E[1-(1-k/E)^B]$. For $E=4$, $k=2$, $B=2$ it gives $4(1-0.25)=3$. Listing: there are $\binom42=6$ sets, so 36 pairs of sets. A pair touches 2 experts if both sets are equal (6 pairs), 3 experts if the sets share one expert (the number of such pairs is $6\cdot4=24$), and 4 experts if the sets are complementary (6 pairs). The mean is $(6\cdot2+24\cdot3+6\cdot4)/36=108/36=3$.

**Exercise 20.22.** Check the product form of the probability that a token misses a given node: 256 experts, 32 per node, 8 chosen without replacement. Compare with the rough value $(224/256)^8$.

*Solution.* The first chosen expert avoids the node with probability $224/256$. Given this, the second avoids it with $223/255$, and so on, down to $217/249$ for the eighth. The product is $\frac{224}{256}\cdot\frac{223}{255}\cdots\frac{217}{249}=0.3382$, which is $\binom{224}{8}/\binom{256}{8}$. If the choices were independent with replacement, we would get $(224/256)^8=0.3436$. This is slightly higher. Without replacement, each expert that was chosen outside the node leaves fewer experts outside it, so the next choice is a little more likely to fall into the node. The expected number of visited nodes is $8(1-0.3382)=5.29$.

**Exercise 20.23.** Experts have a preference margin $\Delta=0.3$ on a score scale between 0 and 1, and the bias controller changes the bias by $\gamma$ in each step. How many steps does it need to cancel the margin for $\gamma=0.001$ and $\gamma=0.01$, and how large is the swing around balance?

*Solution.* Each step moves the bias by $\gamma$ in the right direction until the preference is cancelled. The number of steps is about $\Delta/\gamma$: 300 for $\gamma=0.001$ and 30 for $\gamma=0.01$. At balance the sign of the load error flips from step to step, so the bias moves by $\pm\gamma$, and the score comparison of an expert swings by $\gamma$: 0.001 or 0.01 on a scale of width 1. The larger step is ten times faster and has ten times the swing. If the preferences themselves drift by more than $\gamma$ per step, the controller lags behind them. The laboratory gives the same picture, 602, 65 and 10 steps for $\gamma=0.001$, 0.01 and 0.1.

### Code and diagnosis

**Exercise 20.24.** In a backward pass for the dispatch, token $t$ was copied to two experts, and the gradients at its two rows are $(1,2)$ and $(3,-1)$. A programmer writes `grad_x[token_id] = grad_rows`. What does the token receive, what should it receive, and what is the symptom?

*Solution.* The dispatch copies a row twice, so the backward pass must add the two gradients: $(1,2)+(3,-1)=(4,1)$. In matrix form, the dispatch matrix $M$ has two rows with a 1 in the column of this token, and the backward pass multiplies by $M^\top$, which sums rows. The assignment `grad_x[token_id] = grad_rows` with repeated indices keeps one of the two values, here $(3,-1)$ (which one is not defined). The token gets a wrong gradient, and one of the two contributions is lost. The symptom is mild. The loss still falls, only more slowly, and there is no error message. The remedy is `index_add` or `np.add.at`, and a test that compares the fast layer with the slow one, including the gradients. Note also that $M^\top M$ is not the identity: for a token with two copies it has a 2 on the diagonal.

**Exercise 20.25.** In the two-rank example of the chapter, capacity is two per expert and the accepted counts are 1, 2, 2 and 0. A program runs every expert on a full table of two rows, with unused rows set to zero, and then adds all result rows into token 0 with the gate 1, because the index buffer was initialised with zeros and the gate buffer with ones. The experts are $E_0(x)=2x+1$, $E_3(x)=x+7$. How wrong is the output of token 0?

*Solution.* Expert 0 has one accepted row and one empty row. The empty row is zero and the expert returns $2\cdot0+1=1$. Expert 3 has no accepted row, so both rows are empty and each returns $0+7=7$, together 14. Experts 1 and 2 have two accepted rows each and no empty ones. So three empty rows are added to token 0, with a total of $1+14=15$. The correct output of token 0 is $11/4=2.75$, and the faulty one is $2.75+15=17.75$. The fault is invisible if the experts have no bias, since $0$ stays $0$. The remedy is an explicit mask for empty rows, and a test with experts that have a bias.

**Exercise 20.26.** *Diagnosis.* A log of a training run with 64 experts and capacity factor 1.25 shows, for layer 1 and layer 5, the busiest expert divided by the mean load: 1.3 and 4.8. The share of dropped assignments is 0.1 percent in layer 1. The pooled balancing loss is 1.02 for the whole run. (These numbers are assumed for the exercise.) What do you conclude, what is the dropped share in layer 5 from its busiest expert, and what do you check next?

*Solution.* A busiest-to-mean ratio of 4.8 in layer 5 means that this layer is far from balanced, and the pooled loss of 1.02 hides it, as in the chapter's example of collapsed layers. The busiest expert has the share $4.8/64=7.5$ percent of the assignments, but only $1.25/64=1.95$ percent fit. The difference, $(4.8-1.25)/64=5.5$ percent of all assignments in this layer, is dropped from this expert alone. Next, look at the time course of the load of layer 5. If it grew slowly, the balancing bias or loss may be too weak or too slow: a margin of 0.5 with a step 0.001 takes 500 steps. If it jumped after a change of the optimiser, look at the inputs of the router for a large common direction, as reported for the optimiser Muon. Also check the router's precision and the z-loss. Compare the counts of every layer with those of the base run. Do not trust the pooled value.

**Exercise 20.27.** You wrote a dropless MoE layer. Name four tests that you would run before trusting it, and the result that each should give.

*Solution.* First, equality with the slow reference that follows the definition token by token: the largest difference of the outputs should be at rounding level, about $10^{-15}$ in double precision (the chapter's program gives $4\cdot10^{-16}$). Second, the gradients of all weights and of the input should agree with the slow version and with finite differences (`gradcheck`). Third, permutation: reordering the tokens should reorder the outputs in the same way. This fails as soon as a capacity limit drops something, so a pass is evidence that nothing is dropped. Fourth, empty rows: add an expert bias and check that padding rows do not change any output. Add a fifth if experts live on several devices: the result on one device must equal the result on several. None of these tests proves that the router is good. They show that the layer computes the function that its definition says.

**Exercise 20.28.** In the reference class of the laboratory, the capacity is `int(cf * k * T / E)`. For $T=3$ tokens, $E=8$, $k=2$ and $cf=1.25$, what is the capacity, and what happens to the layer's output?

*Solution.* The value is $1.25\cdot2\cdot3/8=0.9375$, and `int` truncates it to 0. Every expert has zero places, so every assignment is dropped and the layer returns zero for every token. Only the residual connection carries the tokens. This is a rounding trap for short inputs, for example a prompt of three tokens in an evaluation. A real implementation takes at least one place, or switches to a dropless path for small batches, and tests the smallest batch sizes. The laboratory avoids the trap by checking the tie rule through the proposed loads, which do not depend on the capacity.

### Harder questions

**Exercise 20.29.** Show that the gradient of the Switch surrogate with respect to the scores of token $t$ is $\frac ET p_{tj}(f_j-\sum_ef_ep_{te})$, and show that it vanishes for every token when the counts are exactly uniform. Compute the three derivatives for token B of the tiny layer, whose first choice is expert 3, with $f=(\frac23,0,\frac13)$ and $E/T=1$.

*Solution.* The loss is $E\sum_ef_eP_e$ with $P_e=\frac1T\sum_tp_{te}$. Treat $f_e$ as a constant. Only the terms with $p_{te}$ depend on the scores of token $t$. The softmax rule is $\partial p_{te}/\partial s_{tj}=p_{te}(\mathbf 1_{e=j}-p_{tj})$. So the derivative is $\frac ET\sum_ef_ep_{te}(\mathbf 1_{e=j}-p_{tj})=\frac ET[f_jp_{tj}-p_{tj}\sum_ef_ep_{te}]$, which is the formula. If $f_e=1/E$ for all $e$, the bracket is $\frac1E-\frac1E\sum_ep_{te}=0$, because the probabilities add up to 1. So an exactly even count gives no push to any token, whatever the probabilities are. For token B, $p=(1,2,4)/7$. The average load that B expects is $\sum_ef_ep_e=(\frac23\cdot1+0+\frac13\cdot4)/7=\frac27$. The derivatives are $\frac17(\frac23-\frac27)=\frac{8}{147}=0.054$ for expert 1, $\frac27(0-\frac27)=-\frac4{49}=-0.082$ for expert 2, and $\frac47(\frac13-\frac27)=\frac4{147}=0.027$ for expert 3. They add up to zero. Expert 2 gets pushed up although it is the busiest, because the loss counted first choices only, and expert 2 was never a first choice. This is the lesson of the chapter on counting all top-$`k`$ choices.

**Exercise 20.30.** After sparse upcycling with 8 copies of one dense FFN and top-2 routing, show that the router gradient is zero in the first step, that the output is the old one with renormalised gates, and that the expert weights nevertheless become different after the first step.

*Solution.* All experts equal the dense FFN, so $v_1=\dots=v_8=v$. With renormalised gates, $y=\sum_eg_ev=v\sum_eg_e=v$. So the function is unchanged. The price of every expert is $u^\top v$, the same for all, so each price equals the gate-weighted average, and the bracket in the router gradient $g_j[u^\top v_j-\text{average}]$ is zero. The router gets no gradient. For an expert weight $W_e$, the gradient is the sum over the tokens that were sent to expert $e$ of the gate times the usual gradient of the FFN. Different experts receive different tokens, so the sums differ, and the copies move apart. With full-softmax gates and a router that is nearly uniform, each of the two chosen gates is about $1/8$, so the output is about $0.25\thinspace v$ and the layer is damaged at the start. This is why the initial router is made small and why the gate convention matters.

**Exercise 20.31.** Soft MoE with $n=256$ tokens, $s=256$ slots and width $D=1024$ forms the slot inputs and the outputs with matrix products. Count the multiply-add FLOPs of the three products with the $n\times s$ matrix, and compare with the router of a top-2 layer with 64 experts. What happens if the number of slots grows in proportion to the number of tokens?

*Solution.* The score matrix $X\Phi$ multiplies $n\times D$ by $D\times s$, which needs $2nsD=2\cdot256\cdot256\cdot1024=134$ million FLOPs. The slot inputs $\tilde X=D^\top X$ multiply $s\times n$ by $n\times D$, again $2nsD=134$ million. The combination $Y=C\thinspace\mathrm{Experts}(\tilde X)$ multiplies $n\times s$ by $s\times D$, again 134 million. Together this is 403 million FLOPs, and it comes in addition to the experts. The router of a top-2 layer with 64 experts needs $2nDE=2\cdot256\cdot1024\cdot64=33.6$ million. So the mixing of Soft MoE costs twelve times as much as a token-choice router here. If $s$ grows with $n$, the cost grows like $n^2D$, the same as the score computation of attention. This is the price of having no choice at all, and the reason why it is attractive for images with a few hundred tokens and less so for very long sequences.

**Exercise 20.32.** Two tokens A and B, with A earlier, both want the one free place of expert 1. A has the score 0.6, B has 0.9. Describe the outcome under first come first served and under highest score first. Then lower the score of B to 0.4. What does this show about causality?

*Solution.* With first come first served, A is first, takes the place, and B is dropped, whatever the scores are. The decision about A uses only A. With highest score first and the scores 0.6 and 0.9, B wins the place and A is dropped. Now lower B's score to 0.4. Then A wins. So whether A is dropped depends on the score of B, a token that comes later. The output of A depends on the future, which the attention mask was supposed to forbid. In training the model may use this leak, and in generation the later token does not exist yet, so the model meets a situation that it never saw. To test for it, change future tokens and compare the accepted assignments of the earlier tokens. The chapter's experiment gave 0 percent changes for first come first served and 77 percent for highest score first.

**Exercise 20.33.** A desktop computer has 128 GB of memory with a bandwidth of 200 GB/s. A model has 120 GB of weights in total, 4 GB active per token, 128 routed experts and top-4 routing. Assume that the non-expert part is shared by all tokens, and that routing is uniform. How many tokens per second can the computer decode at batch size 1, and at batch size 8? Compare with a dense model of 120 GB. State what the uniform assumption does to your answer.

*Solution.* At batch size 1 a step reads the 4 GB of active weights, which takes $4/200=0.02$ s, so 50 tokens per second. A dense model of 120 GB reads 120 GB per token, $0.6$ s, so $200/120=1.67$ tokens per second. For batch size 8, we need the size of the expert part $X$ and of the shared part $s$. The total is $s+X=120$ GB and the active size is $s+\frac4{128}X=4$ GB. Subtract: $X(1-\frac1{32})=116$, so $X=119.7$ GB and $s=0.26$ GB. Eight tokens touch $128[1-(1-4/128)^8]=28.7$ experts, so the step reads $0.26+119.7\cdot28.7/128=27.1$ GB, which takes $0.136$ s. It produces 8 tokens, so $8/0.136=59$ tokens per second for the batch, only 18 percent more than at batch size 1, and about 7.4 tokens per second for each user. Larger batches help the total only when many experts are shared by many tokens. Uniform routing is a pessimistic assumption: real tokens often choose the same popular experts, so the true union is smaller and the true step faster. Recorded traffic must replace the assumption.

## Check the hand calculations

This program repeats the small calculations of the text, the answers and the exercises: the parameter counts, the tiny layer with its gates, loads and gradients (checked against finite differences), the gate conventions, the Switch loss, the capacity and overflow numbers, the expected union of experts, the communication rule, the node count, the scaling-law coefficients, the flip probability and the bugs of the code exercises. If you change a number in one of the examples, change it here too and see which statements still hold. The program stops with an error at the first number that disagrees, and prints one line if everything agrees.

```python
from math import comb, erf, exp, lgamma, log, pi, sqrt, ceil
import numpy as np


def near(x, y, tol=0.006):
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.atleast_1d(np.asarray(y, dtype=float))
    assert x.shape == y.shape, (x, y)
    assert np.all(np.abs(x - y) <= tol * np.abs(y) + 1e-12), (x, y)


def union(E, k, B):
    return E * (1 - (1 - k / E) ** B)


def cv2(v):
    v = np.asarray(v, dtype=float)
    return v.var() / v.mean() ** 2


# Parameter counts of the text and of Q1, 20.1, 20.11.
near([3 * 4096 * 14336 / 1e6, 2 * 4096**2 / 1e6 + 2 * 4096 * 1024 / 1e6],
     [176.2, 41.9])
near([41.9 + 8 * 176.2, 32 * 1451.4 / 1e3, 41.9 + 2 * 176.2], [1451, 46.4, 394])
near([32 * 394.3 / 1e3 + 0.262, 2 * 32000 * 4096 / 1e6], [12.9, 262], 0.01)
x = 3 * 4096 * 1408
near([x / 1e6, 66 * x / 1e6, 8 * x / 1e6, 8 / 66], [17.3, 1142, 138, 0.121], 0.01)
x = 3 * 2048 * 768
near([x, 128 * x / 1e6, 8 * x / 1e6, 128 * 2048], [4718592, 604, 37.7, 262144], 0.01)
# Tiny layer: gates, loads, Switch loss, importance, the gradient of token A and B.
near([4 / 6, 2 / 6, 2 / 3 * 2 + 1 / 3 * 0], [2 / 3, 1 / 3, 4 / 3])
near([3 * (2 / 3 * 3 / 7 + 1 / 3 * 2 / 7), cv2([2, 3, 1]), cv2([4 / 3, 1, 2 / 3])],
     [8 / 7, 1 / 6, 0.074], 0.01)
f, P = np.array([2, 3, 1]) / 3, np.array([3, 2, 2]) / 7
near(3 * f @ P, 2.0)                                        # exercise 20.20
experts = np.array([[[2., 0], [0, 2]], [[0., 1], [1, 0]], [[-1., 0], [0, -1]]])
router = np.log(2) * np.array([[2., 0], [1, 1], [0, 2]])


def tiny_output(s, x, chosen, target):
    prob = np.exp(s) / np.exp(s).sum()
    gate = prob[chosen] / prob[chosen].sum()
    y = sum(g * experts[e] @ x for g, e in zip(gate, chosen))
    return 0.5 * np.sum((y - target) ** 2)


def slope(x, chosen, target, h=1e-6):
    s = router @ x
    out = []
    for d in np.eye(3):
        out.append((tiny_output(s + h * d, x, chosen, target)
                    - tiny_output(s - h * d, x, chosen, target)) / (2 * h))
    return np.array(out)


near(slope(np.array([1., 0]), [0, 1], np.array([2., 0])),
     [-10 / 27, 10 / 27, 0], 1e-5)
near(slope(np.array([1., 0]), [0, 1], np.array([-1., 0])),
     [26 / 27, -26 / 27, 0], 1e-5)
near(slope(np.array([0., 1]), [2, 1], np.array([0., -1])),
     [0, 4 / 27, -4 / 27], 1e-5)
pB = np.array([1, 2, 4]) / 7
fB = np.array([2 / 3, 0, 1 / 3])
near([pB @ fB, *(pB * (fB - pB @ fB))], [2 / 7, 8 / 147, -4 / 49, 4 / 147], 1e-9)
# Gate conventions (20.10) and the loss of nearly uniform routing (20.13, Q2).
near([0.4 / 0.7, 0.3 / 0.7, 10 * 0.4 / 0.7 - 5 * 0.3 / 0.7, 4 - 1.5],
     [0.571, 0.429, 3.571, 2.5], 0.002)
for p0, want in (([.9, .8, .3, .2], 1.0), ([.9, .8, .7, .2], 1.15)):
    p0 = np.array(p0)
    fr = np.array([(p0 > .5).mean(), (p0 < .5).mean()])
    near(2 * fr @ np.array([p0.mean(), 1 - p0.mean()]), want, 1e-9)
near([3 * (1 / 9 + 1 / 4 + 1 / 36), 2 * (0.6 * 0.31 + 0.4 * 0.69)],
     [7 / 6, 0.924], 1e-3)
# Capacity (Q3, 20.2, 20.14, 20.28) and the load measures (20.12).
loads = np.array([0.25] + [0.75 / 7] * 7)
near([np.maximum(0, loads - 1.25 / 8).sum(), 1.25 / 8, 0.75 / 7],
     [0.0938, 0.15625, 0.1071], 0.002)
near([2 * 4096 / 64, 1.25 * 128, 64 * 160, 64 * 160 - 8192, 2048 / 10240],
     [128, 160, 10240, 2048, 0.2])
near([1.25 * 100 / 8, 8 * 15, 8 * 16, 1.25 * 2 * 3 / 8], [15.625, 120, 128, 0.9375])
near([cv2([5, 1, 1, 1]), 5 / 2], [0.75, 2.5])
near([2 * (0.5 * 0.55 + 0.5 * 0.45), 64 / 16], [1.0, 4.0])
near([(4.8 - 1.25) / 64, 4.8 / 64, 1.25 / 64], [0.0555, 0.075, 0.0195], 0.01)
near([16 * 50e9 / 1e9, 16 * 7e9 / 1e9], [800, 112])
# Overflow of a nearly normal load (20.18) against the exact binomial.
phi = lambda z: exp(-z * z / 2) / sqrt(2 * pi)
Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
a = 2.0
near([1 / sqrt(2 * pi), 8 * (phi(a) - a * (1 - Phi(a))) / 64], [0.399, 0.00106], 0.01)


def binomial_drop(mean, factor, q=1 / 64):
    n_tokens, cap, total = round(mean / q), ceil(factor * mean), 0.0
    for n in range(cap + 1, n_tokens + 1):
        lp = (lgamma(n_tokens + 1) - lgamma(n + 1) - lgamma(n_tokens - n + 1)
              + n * log(q) + (n_tokens - n) * log(1 - q))
        total += (n - cap) * exp(lp)
    return total / mean


near(binomial_drop(64, 1.25), 0.00127, 0.02)
# Learning the gate in the classical mixture (Q16, 20.17).
d = np.exp(-(1.5 - np.array([0, 2.])) ** 2 / 2)
near([*d, *(d / d.sum()), d[1] / d.sum() - 0.5], [0.325, 0.882, 0.27, 0.73, 0.23], 0.01)
pi_, mu = np.array([.2, .5, .3]), np.array([0, 1, 2.])
dens = np.exp(-(1.8 - mu) ** 2 / 2)
h = pi_ * dens / (pi_ * dens).sum()
near([*h, *(h - pi_)], [0.057, 0.521, 0.422, -0.143, 0.021, 0.122], 0.02)
# Union of experts (Q7, Q20, 20.8, 20.15, 20.21, 20.33).
near([union(8, 2, 1), union(8, 2, 4), union(8, 2, 16), union(8, 2, 8)],
     [2, 5.47, 7.92, 7.20], 0.002)
near([union(256, 8, 32), union(256, 8, 128), union(512, 8, 128)], [163, 252, 444], 0.01)
near(union(512, 8, 128) / union(256, 8, 128), 1.76, 0.01)
near([log(0.01) / log(31 / 32), 671 / 1024, 0.75**8, union(8, 2, 32)],
     [145, 0.655, 0.100, 7.999], 0.01)
near(union(4, 2, 2), 3.0)
sets = [(a, b) for a in range(4) for b in range(a + 1, 4)]
near(np.mean([len(set(s) | set(t)) for s in sets for t in sets]), 3.0)
X = (120 - 4) / (1 - 4 / 128)
step = (120 - X) + X * union(128, 4, 8) / 128
near([X, 120 - X, union(128, 4, 8), step, 8 / (step / 200), 200 / 4, 200 / 120],
     [119.7, 0.258, 28.7, 27.1, 59.0, 50, 1.667], 0.01)
# Communication (Q4, Q21) and nodes (Q15, 20.22).
near([2 * 2 * 4096 * 2, 2 * 2 * 4096 * 2 / 1024 * 7 / 8, 6 * 4096 * 3072 / (3 * 4096)],
     [32768, 28, 6144])
near([2 * 3072 / 1000, 400e12 / 50e9, 2 * 1536], [6.144, 8000, 3072])
miss = np.prod([(224 - i) / (256 - i) for i in range(8)])
near([miss, comb(224, 8) / comb(256, 8), (224 / 256) ** 8, 8 * (1 - miss)],
     [0.3382, 0.3382, 0.3436, 5.295], 0.001)
# Scaling law and the scope of the balancing loss (Q10, Q11, 20.5, 20.6).
near([2.1 / 16**0.58 + 18.1, (2.1 / 16**0.58 + 18.1) / 20.2, 18.1 / 20.2],
     [18.52, 0.917, 0.896], 0.002)
near([comb(8, 2), comb(64, 16) / 1e14], [28, 4.9], 0.01)
near([8 / 4, 64 / 16, 64 * 64 * 64.0**-2], [2, 4, 1])
# Flips of the expert set (Q13, 20.7) and the z-loss (20.19).
rho = 0.008 * sqrt(pi) / 0.001
near([7.45e-2 / 2.6e-4, 1 - 0.992**48, rho, rho * 0.01 / sqrt(pi)],
     [286.5, 0.32, 14.2, 0.08], 0.01)
near([log(8) ** 2, log(8)], [4.324, 2.079], 0.001)
pz = np.array([0.999, 0.001])
near(np.log(np.exp(np.log(pz)).sum()), 0.0, 1e-9)
# Gradient of the dispatch (20.24) and padded rows (20.25).
rows = np.array([[1., 2], [3, -1]])
grad_x = np.zeros((1, 2))
np.add.at(grad_x, np.array([0, 0]), rows)
near(grad_x[0], [4, 1])
bad = np.zeros((1, 2))
bad[np.array([0, 0])] = rows
near(bad[0], [3, -1])
near([11 / 4 + 1 + 2 * 7, 11 / 4], [17.75, 2.75])
# Soft MoE (20.31) and the bias controller (20.23).
near([3 * 2 * 256 * 256 * 1024 / 1e6, 2 * 256 * 1024 * 64 / 1e6], [402.7, 33.55], 0.001)
near([0.3 / 0.001, 0.3 / 0.01], [300, 30])
print("all small examples of this chapter: passed")
```

The numbers of the text and of the answers that come from the programs of the chapter, such as 5.295 nodes or the 602 steps of the bias controller, are not repeated here, because the programs print them. The line above checks the numbers that were calculated by hand.

## Fundamentals and follow-up

### Expert capacity

**Fundamentals.** A router sends each of 100 tokens to one of four experts. With exactly balanced assignment, how many tokens does each expert process?

**Follow-up.** The capacity of each expert is 30, and the router sends 45, 25, 20 and 10 tokens to the four experts. Tokens above the capacity are dropped. Find the dropped fraction, and explain why the sum of the capacities is not enough to judge the layer.

### Gates

**Fundamentals.** A router gives the probabilities 0.6, 0.25, 0.1 and 0.05 to four experts. Top-2 selects the first two. What are the renormalised gates?

**Follow-up.** The two experts return the numbers 3 and $-1$. What does the layer return with renormalised gates and with the raw probabilities? Which of the two conventions gives the router a gradient if only one expert is selected?

### Worked solutions

**Capacity, fundamentals.** Each expert processes $100/4=25$ tokens. This is the mean load, and the actual routing may be uneven.

**Capacity, follow-up.** The first expert receives 45 tokens but has 30 places, so it drops $45-30=15$. The other experts receive 25, 20 and 10, which is below 30, so they drop nothing. The dropped fraction is $15/100=15$ percent. The total capacity is $4\cdot30=120$, which is more than the 100 tokens. Still a token that goes to the full expert cannot use the free places of another expert, because they have other weights, and the layer was trained with this choice. The capacity must be compared with the load of each expert, and not with the sum. The free places are padding: $120-85=35$ places are computed without a token.

**Gates, fundamentals.** The selected probabilities add up to $0.6+0.25=0.85$. The gates are $0.6/0.85=0.706$ and $0.25/0.85=0.294$. They add up to 1.

**Gates, follow-up.** With the renormalised gates the layer returns $0.706\cdot3-0.294\cdot1=2.118-0.294=1.824$. With the raw probabilities it returns $0.6\cdot3-0.25\cdot1=1.8-0.25=1.55$. With one selected expert, the renormalised gate is always 1, whatever the scores are, so the derivative of the task loss with respect to the scores is zero and the router learns nothing from the task. The raw probability depends on the scores, so it gives a gradient. This is why Switch Transformer, which uses top-1 routing, multiplies by the raw probability.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Primary sources: Jacobs et al. (1991) and Jordan and Jacobs (1994) for the original mixtures of experts; Shazeer et al., "Outrageously large neural networks: the sparsely-gated mixture-of-experts layer" (2017); Lepikhin et al., "GShard" (2021); Fedus, Zoph, and Shazeer, "Switch Transformers" (JMLR 2022); Zoph et al., "ST-MoE: designing stable and transferable sparse expert models" (2022) for the router z-loss; Zhou et al., "Mixture-of-experts with expert choice routing" (2022); Gale et al., "MegaBlocks" (2023); Jiang et al., "Mixtral of experts" (2024); Dai et al., "DeepSeekMoE" (2024); DeepSeek-AI, "DeepSeek-V3 technical report" (2024) for auxiliary-loss-free balancing; Komatsuzaki et al., "Sparse upcycling" (2023). *Foundations of Large Language Models* ([B09](source:B09)) discusses MoE in context. For the theory and 2024–2026 sections: Chen et al., "Towards understanding mixture of experts in deep learning" (2022); Clark et al., "Unified scaling laws for routed language models" (2022); Krajewski et al., "Scaling laws for fine-grained mixture of experts" (2024); Abnar et al., "Parameters vs FLOPs: scaling laws for optimal sparsity" (2025); Ludziejewski et al., "Joint MoE scaling laws" (2025); Muennighoff et al., "OLMoE" (2024); Puigcerver et al., "From sparse to soft mixtures of experts" (2023); Wang, Zhu and Chen, "ReMoE" (2024); Wang et al., "Auxiliary-loss-free load balancing" (2024); Qiu et al., "Demons in the detail" (2025) for global-batch balancing; Zheng et al., "Group sequence policy optimization" (2025); Ma et al., "Stabilizing MoE reinforcement learning by aligning training and inference routers" (2025); the Qwen3 (2025) and Kimi K2 (2025) technical reports, the Qwen3-Next model card and the gpt-oss model card (2025).

*Added in December 2026.* What was read for this edition, and how far. Links lead to the abstract page on arXiv. For every paper that is linked in the text of this chapter, the abstract was saved and compared with the sentences that use it, when the main text was rewritten. This list does not claim more than that for most of the works of 2026, which are preprints. None of their experiments was repeated, and all scores and fits quoted in the chapter are those of the authors.

**Full texts that were saved and used.** For the following works the whole paper was saved, and the numbers of the chapter were looked up in it: Shazeer et al., ["Outrageously large neural networks"](https://arxiv.org/abs/1701.06538) (2017); Fedus et al., ["Switch Transformers"](https://arxiv.org/abs/2101.03961) (2021); Zoph et al., ["ST-MoE"](https://arxiv.org/abs/2202.08906) (2022); Zhou et al., ["Mixture-of-experts with expert choice routing"](https://arxiv.org/abs/2202.09368) (2022); Clark et al., ["Unified scaling laws for routed language models"](https://arxiv.org/abs/2202.01169) (2022); Chen et al., ["Towards understanding the mixture-of-experts layer in deep learning"](https://arxiv.org/abs/2208.02813) (2022); Komatsuzaki et al., ["Sparse upcycling"](https://arxiv.org/abs/2212.05055) (2022); Puigcerver et al., ["From sparse to soft mixtures of experts"](https://arxiv.org/abs/2308.00951) (2023); Dai et al., ["DeepSeekMoE"](https://arxiv.org/abs/2401.06066) (2024); Krajewski et al., ["Scaling laws for fine-grained mixture of experts"](https://arxiv.org/abs/2402.07871) (2024); Wang et al., ["Auxiliary-loss-free load balancing"](https://arxiv.org/abs/2408.15664) (2024); Wang, Zhu and Chen, ["ReMoE"](https://arxiv.org/abs/2412.14711) (2024); Qiu et al., ["Demons in the detail"](https://arxiv.org/abs/2501.11873) (2025); Ludziejewski et al., ["Joint MoE scaling laws"](https://arxiv.org/abs/2502.05172) (2025); Zheng et al., ["Group sequence policy optimization"](https://arxiv.org/abs/2507.18071) (2025); Ma et al., ["Stabilizing MoE reinforcement learning by aligning training and inference routers"](https://arxiv.org/abs/2510.11370) (2025); Elango et al., ["LatentMoE"](https://arxiv.org/abs/2601.18089) (2026). The reports of Mixtral ([2401.04088](https://arxiv.org/abs/2401.04088)), OLMoE ([2409.02060](https://arxiv.org/abs/2409.02060)), DeepSeek-V3 ([2412.19437](https://arxiv.org/abs/2412.19437)), Qwen3 ([2505.09388](https://arxiv.org/abs/2505.09388)), Kimi K2 ([2507.20534](https://arxiv.org/abs/2507.20534)), gpt-oss ([2508.10925](https://arxiv.org/abs/2508.10925)), Nemotron 3 ([2512.20856](https://arxiv.org/abs/2512.20856)), DeepSeek-V4 ([2606.19348](https://arxiv.org/abs/2606.19348)) and Kimi K3 ([2607.24653](https://arxiv.org/abs/2607.24653)) were saved as full texts as well, together with the published configuration files of the models in the table. The scan of Jacobs, Jordan, Nowlan and Hinton (1991) could not be converted to text, so its statements were not checked against the page. The conference paper of Jordan and Jacobs (1993) was saved as text. For the practice part, the following numbers were looked up again in the saved texts and found there: 17.8 times the mean load and the perplexities 39.8 and 35.6 to 35.7 in Shazeer et al.; the coefficients $-0.108$ and $0.009$ in Clark et al.; $a=18.1$ and $\gamma=0.58$ in Krajewski et al.; 42.8 billion parameters in Qiu et al.; the sparsity result 1.69, 1.39 and 1.15 in the Kimi K2 report; that the paper of GSPO reports roughly 10 percent of the experts changed, and that Chen et al. state that a single model of the kind they study cannot exceed a test accuracy of 87.5 percent on their problem.

**Abstracts only.** For the following works only the abstract page was saved, and the sentences of the chapter go no further than it: Bengio et al., ["Estimating or propagating gradients through stochastic neurons"](https://arxiv.org/abs/1308.3432) (2013); Gale et al., ["MegaBlocks"](https://arxiv.org/abs/2211.15841) (2022); Roller et al., ["Hash layers for large sparse models"](https://arxiv.org/abs/2106.04426) (2021); Zadouri et al., ["Pushing mixture of experts to the limit"](https://arxiv.org/abs/2309.05444) (2023); Shen et al., ["Mixture-of-experts meets instruction tuning"](https://arxiv.org/abs/2305.14705) (2023); Frantar and Alistarh, ["QMoE"](https://arxiv.org/abs/2310.16795) (2023); Xue et al., ["OpenMoE"](https://arxiv.org/abs/2402.01739) (2024); Wang et al., ["Let the expert stick to his last"](https://arxiv.org/abs/2407.01906) (2024); Abnar et al., ["Parameters vs FLOPs"](https://arxiv.org/abs/2501.12370) (2025); and the preprints of 2026: Xin, ["MoE Pretraining:Parallelism Layout Changes the Model, Not Quality"](https://arxiv.org/abs/2611.15271); Hernanz, ["Muon Makes the First Mixture-of-Experts Layer Harder to Balance"](https://arxiv.org/abs/2610.37914); Tao et al., ["Supercharging Olmo-core for Efficient and Scalable MoE Training"](https://arxiv.org/abs/2611.18956); Jha et al., ["Data Scarcity and Model Sparsity: Mixtures-of-Experts Overfit More to Repeated Data"](https://arxiv.org/abs/2609.11917); Pina et al., ["Direct GPU Energy Measurements of Batch-Level Sharing in Mixture-of-Experts and Recurrent Models"](https://arxiv.org/abs/2611.11696); Bacon et al., ["Fewer Expert Transfers Without Changing Routing: Expert Eviction for MoE Offloading"](https://arxiv.org/abs/2611.15842); Dong et al., ["How Predictable Is Expert Routing in MoE Models?"](https://arxiv.org/abs/2612.13265); Suram, ["Cacheable by Design? Training Mixture-of-Experts Routers for Locality Against the Edge Memory-Bandwidth Wall: A Pre-Registered Negative Result with a Systems Measurement Study"](https://arxiv.org/abs/2608.18261); Sun et al., ["Training Communication-Efficient Mixture-of-Experts Language Models with Layer Re-Configuration"](https://arxiv.org/abs/2608.28511); Brogueira et al., ["How Sparse Probability Maps Shape Mixture-of-Experts Routing"](https://arxiv.org/abs/2610.06677); Sarkar et al., ["Compute-Optimal Is Not Cluster-Optimal: Systems-Aware Scaling for Sparse Mixture-of-Experts"](https://arxiv.org/abs/2608.10605); Wen et al., ["No Expert Left Behind: Calibrating MoE Quantization from the Router Itself"](https://arxiv.org/abs/2612.29854); Tseng et al., ["Higher-order pruning of experts in mixture-of-experts language models"](https://arxiv.org/abs/2609.18916); Raman et al., ["Laying Off Experts: Domain-Conditioned Pruning of Mixture-of-Experts Models"](https://arxiv.org/abs/2612.01722); Rasymas et al., ["Prune, Don't Merge: Expert Compression of Mixture-of-Experts LLMs on Multilingual Production Tasks"](https://arxiv.org/abs/2611.12240); Zhang, ["Beyond Routing Flips: How Numerical Mismatch Changes Learning Signals in Mixture-of-Experts Reinforcement Learning"](https://arxiv.org/abs/2612.02954); Ge et al., ["Lit Up but Not Needed: Scoped Lesions Show Where Multimodal Mixture-of-Experts Depend on Their Experts"](https://arxiv.org/abs/2611.31576); Athmaram et al., ["What MoE Routing Controls: Causal Interventions on Expert Trajectories"](https://arxiv.org/abs/2611.22120); Liang et al., ["StaVER: A Probabilistic Formulation for Stable Routing in Mixture-of-Experts"](https://arxiv.org/abs/2612.31670); Jin et al., ["Starved by Attention: Mitigating Silent Expert Death in Sparse MoEs via Transient Language-Modeling Auxiliary Loss"](https://arxiv.org/abs/2612.17604); Wong et al., ["MoRE: Scaling mixture of experts with hardware-aware low-rank routing"](https://arxiv.org/abs/2609.36301); Kariyama et al., ["Specialization Before Routing: Router-Free Competition Unlocks High Hindsight Performance in Mixture-of-Experts"](https://arxiv.org/abs/2612.03136) and Bai et al., ["Scaling Looped MoE Language Models under Matched Budgets: Information Flow and Parameter Allocation"](https://arxiv.org/abs/2611.34276). Not reopened for the practice part of this edition: all of the above, because the questions and exercises use only the numbers of the main text, and the program outputs of this chapter. Also not reopened: the documentation of vLLM for expert-parallel load balancing, and the source code of Mixtral in the library `transformers`, which the main text cites from an earlier reading.

**Questions that candidates report.** The question about walking through an MoE layer with expert parallelism comes from PracHub: [Explain Mixture of Experts and Expert Parallelism](https://prachub.com/interview-questions/explain-mixture-of-experts-and-expert-parallelism). The page names Mistral AI, a software engineer technical screen, and a posting date of 1 September 2026. We saw the question and its three follow-ups on the page, but no answer. A second question, on learning a hard choice of one expert, is attributed in the main text to Citadel on PracHub (2025). The wording and the answers are ours. Whether and where these questions were really asked was not verified.

**What was computed.** The results that the practice part quotes from programs come from the two programs of the laboratory, the check program after Q9, the dispatch program of Q18, and the programs of the main text. The hand calculations are repeated in the program "Check the hand calculations", apart from a few simple steps. The laboratory outputs were produced in this edition on a CPU. The questions and exercises keep the topics of the earlier edition, but the answers and solutions were written again for this edition, and new ones were added. The five original programs and the list of primary sources are kept as they were.
