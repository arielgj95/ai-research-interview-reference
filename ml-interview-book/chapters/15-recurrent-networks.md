# Recurrent networks

A recurrent neural network processes a sequence one element at a time while carrying a hidden state, a learned summary of everything seen so far. Recurrence was the dominant approach to language, speech, and time series until attention replaced it for most tasks, and it has returned in modern form in linear recurrences and state-space models (Chapter 19). Understanding why plain RNNs fail on long dependencies, how gating fixes part of the problem, and why Transformers train faster even though attention costs more per step is standard interview material. This chapter develops the recurrence and its parameter and compute costs, backpropagation through time and the vanishing and exploding gradient analysis, LSTMs and GRUs, training practice (masking, teacher forcing, truncation, packing, initialization, dropout), sequence-to-sequence models and the attention mechanism that grew out of them, and the comparison with Transformers. It then develops the theory behind modern recurrent models: real-time recurrent learning and its unbiased approximation, Lyapunov exponents and the edge of stability, the curse of memory that makes long memories hard to train even without exploding gradients, the linear recurrent unit, parallel solution of nonlinear recurrences (DEER) and minimal gated units, and what recurrent networks can compute.

## The recurrent model

### The recurrence

An Elman RNN maps an input sequence $x_1,\ldots,x_T$, with $x_t\in\mathbb{R}^{d}$, to hidden states $h_t\in\mathbb{R}^{n}$:

$$
h_t=\phi\big(W_hh_{t-1}+W_xx_t+b\big),\qquad y_t=W_yh_t+c,
$$

with $h_0$ usually zero (or learned) and $\phi$ typically tanh. The same weights are used at every time step, so the model has parameter sharing across time, the temporal analogue of convolution's sharing across space: a pattern learned at one position applies at every position, and the model handles sequences of any length. The hidden state is a learned state machine: $h_t$ must compress all information from $x_{1:t}$ that is needed later. Writing it as $h_t=f(h_{t-1},x_t)$ shows the Markov structure: given $h_{t-1}$, the future is independent of the earlier inputs, so everything relevant must pass through the fixed-size bottleneck $h_t$.

**Parameters.** $W_h\in\mathbb{R}^{n\times n}$, $W_x\in\mathbb{R}^{n\times d}$, and the bias contribute $n^2+nd+n$ parameters, independent of $T$. A 1,000-unit RNN on 300-dimensional embeddings has about 1.3 million recurrent parameters.

**Compute.** Each step costs about $2(n^2+nd)$ FLOPs per sequence, so a sequence costs $O(T(n^2+nd))$: linear in length. The steps must run in order, because $h_t$ depends on $h_{t-1}$. Within one step, the batch and the hidden dimension can be parallelized, but across time the computation is sequential, so an RNN cannot exploit a long sequence's parallelism during training. Precomputing $W_xx_t$ for all $t$ at once as one large matrix multiplication helps, leaving only the $W_hh_{t-1}$ products in the sequential loop.

### Architectures by input-output pattern

Many-to-one models read a sequence and classify it from the final hidden state (or a pooled state), as in sentiment classification. Many-to-many models with aligned outputs emit $y_t$ at each step, as in tagging or frame-level speech recognition. Sequence-to-sequence models map an input sequence to an output sequence of different length with an encoder and a decoder, as in translation (below). Stacked (deep) RNNs feed each layer's hidden sequence to the next, giving depth in both time and layers.

**Bidirectional RNNs** run one RNN forward and another backward over the sequence and concatenate their states, so each position sees both past and future context; outputs have dimension $2n$. They are right for tasks where the whole input is available, such as tagging or encoding, and wrong for causal generation, where the future must not be visible: a bidirectional state at position $t$ already contains information about $x_{t+1:T}$, so using it to predict $x_{t+1}$ leaks the answer.

## Backpropagation through time

### Unrolling

Training unrolls the recurrence into a feed-forward graph with $T$ copies of the cell, all sharing weights, and backpropagates through it: backpropagation through time (BPTT). Because the weights are shared, their gradient is the sum of the contributions from every time step,

$$
\frac{\partial L}{\partial W_h}=\sum_{t=1}^T\frac{\partial L}{\partial h_t}\Big|_{\text{local}}\frac{\partial h_t}{\partial W_h}\Big|_{\text{direct}},
$$

the "paths add" rule of Chapter 2. The memory cost is $O(T\thinspace Bn)$ for the stored hidden states, which limits the length of sequences that can be trained on.

### Why gradients vanish or explode

Let $a_t=W_hh_{t-1}+W_xx_t+b$ and $h_t=\phi(a_t)$. The Jacobian of one step is

$$
\frac{\partial h_t}{\partial h_{t-1}}=D_tW_h,\qquad D_t=\mathrm{diag}\big(\phi'(a_t)\big),
$$

and the gradient flowing from a loss at time $T$ back to time $k$ is a product of $T-k$ such factors:

$$
\frac{\partial L_T}{\partial h_k}=\Big(\prod_{t=k+1}^{T}D_tW_h\Big)^{\negthinspace \top}\frac{\partial L_T}{\partial h_T}.
$$

Its norm is bounded by $\prod_t\Vert D_t\Vert\Vert W_h\Vert\le(\gamma\thinspace \sigma_{\max}(W_h))^{T-k}$, with $\gamma$ a bound on $|\phi'|$ (1 for tanh). If $\gamma\sigma_{\max}(W_h)<1$, gradients from distant steps vanish exponentially. Conversely, for a linear recurrence ($D_t=I$) with $W_h$ diagonalizable and spectral radius $\rho(W_h)>1$, components along the eigenvectors of eigenvalues outside the unit circle grow like $|\lambda|^{T-k}$, and gradients explode (Pascanu, Mikolov, and Bengio, 2013). For nonlinear RNNs the relevant object is the product of Jacobians along the trajectory, whose growth rate is governed by the largest Lyapunov exponent; saturation of tanh (where $\phi'\approx0$) pushes toward vanishing, while large recurrent weights push toward explosion. A recurrence that is stable for forward signals tends to have vanishing gradients, and one that preserves gradients tends to be close to chaotic; a plain RNN struggles to be both stable and able to remember.

**Consequences.** Exploding gradients cause sudden loss spikes and NaNs; they are handled by gradient-norm clipping (Chapter 2), which made RNN training practical. Vanishing gradients are worse because they are silent: the model simply fails to learn dependencies longer than a few tens of steps. In "The keys that I left on the kitchen table yesterday are missing", agreement between "keys" and "are" spans many words; a plain RNN trained by BPTT receives almost no gradient linking them.

### Truncated BPTT

For very long streams, truncated BPTT processes the sequence in chunks of $k$ steps, carrying the hidden state forward across chunks (detached from the graph) but backpropagating only within each chunk. Memory and compute per update become $O(k)$, and the state still carries information across chunk boundaries, but gradients cannot teach dependencies longer than $k$. Stateful training carries the state across batches, which requires consecutive batches to contain consecutive chunks of the same sequences; stateless training resets the state for each sequence.

## Gated recurrent units

### LSTM

The long short-term memory (Hochreiter and Schmidhuber, 1997, with the forget gate added by Gers et al., 2000) adds a cell state $c_t$ with additive updates controlled by gates. With $z_t=[h_{t-1};x_t]$,

$$
f_t=\sigma(W_fz_t+b_f),\quad i_t=\sigma(W_iz_t+b_i),\quad o_t=\sigma(W_oz_t+b_o),\quad\tilde c_t=\tanh(W_cz_t+b_c),
$$

$$
c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t,\qquad h_t=o_t\odot\tanh(c_t).
$$

The forget gate $f_t$ decides how much of the old memory to keep, the input gate $i_t$ how much of the candidate $\tilde c_t$ to write, and the output gate $o_t$ how much of the memory to expose. Gates use sigmoids because their job is to produce multiplicative factors in $(0,1)$; the saturation that harms sigmoid hidden layers is here a feature, letting a gate stay firmly open or closed.

**Why the cell state carries gradients.** Treating the gates as given, the direct path through the cell state has Jacobian

$$
\frac{\partial c_t}{\partial c_{t-1}}=\mathrm{diag}(f_t),
$$

so the gradient over many steps along this path is multiplied by $\prod_tf_t$, elementwise, with no weight matrix and no squashing derivative. If the forget gates stay near 1, gradient flows back across many steps nearly undiminished: the "constant error carousel" of the original LSTM, an additive memory path analogous to a residual connection through time. Initializing the forget-gate bias to a positive value (1 or 2) makes the gates start open, which helps learning long dependencies early (Jozefowicz et al., 2015). The full Jacobian also contains paths through the gates and through $h_{t-1}$, which can still vanish or explode, so an LSTM mitigates, rather than solves, the long-range problem: in practice LSTMs use context effectively over a few hundred tokens and struggle beyond that.

**Parameters.** Four gate-sized blocks, each a matrix acting on the concatenation $[h_{t-1};x_t]$: $4(n(n+d)+n)$ parameters, four times an Elman RNN. Implementations fuse the four matrix multiplications into one of output size $4n$ and split the result, which is much faster than four separate products; cuDNN additionally fuses the whole recurrence loop.

### GRU

The gated recurrent unit (Cho et al., 2014) merges the cell and hidden state and uses two gates:

$$
z_t=\sigma(W_zx_t+U_zh_{t-1}),\quad r_t=\sigma(W_rx_t+U_rh_{t-1}),\quad\tilde h_t=\tanh\big(W_hx_t+U_h(r_t\odot h_{t-1})\big),
$$

$$
h_t=(1-z_t)\odot h_{t-1}+z_t\odot\tilde h_t.
$$

The update gate $z_t$ interpolates between keeping the old state and writing the candidate, coupling the forget and input decisions of the LSTM ($f=1-z$, $i=z$). The reset gate $r_t$ controls how much of the past enters the candidate. The direct path $h_{t-1}\to h_t$ has Jacobian containing $\mathrm{diag}(1-z_t)$, giving the same additive memory route. The GRU has three gate-sized blocks instead of four, so about 25% fewer parameters, and no separate output gate. Empirically LSTM and GRU perform similarly across most tasks (Chung et al., 2014; Greff et al., 2017), with the LSTM sometimes better on tasks needing precise counting or long memory.

## Training practice

### Variable lengths, padding, and masking

Batches contain sequences of different lengths, padded to a common length. Padding must not affect results. The loss must be masked so that padded positions contribute nothing, and averaged over real tokens rather than all positions, or the per-token weighting depends on how much padding a batch contains. For many-to-one models, the "final" hidden state must be taken at each sequence's true last position, not at the padded end; running an RNN over trailing padding changes the state. Packed sequences (`pack_padded_sequence` in PyTorch) store only real time steps, sorted by length, so the RNN skips padding entirely and returns correct final states, saving compute as well. Bidirectional RNNs need packing or careful masking, because the backward direction would otherwise start from padding. The same masking principles apply to Transformer losses and attention (Chapter 16).

### Teacher forcing and exposure bias

An autoregressive model trained by maximum likelihood conditions each prediction on the true previous outputs (teacher forcing): during training, $p(y_t\mid y_{<t}^{\text{true}},x)$. At inference, it conditions on its own previous predictions, which may contain errors it never saw during training; mistakes can compound, a train-test mismatch called exposure bias. It affects RNN and Transformer decoders alike. Scheduled sampling (Bengio et al., 2015) gradually replaces true previous tokens with model samples during training; it is not a consistent estimator of the likelihood objective and has seen limited use. Sequence-level training methods (minimum risk training, reinforcement learning on sequence rewards) and, for large language models, the sheer quality of the learned distribution have mattered more in practice. Teacher forcing is also what makes Transformer training parallel: with the true prefix known, all positions are predicted at once under a causal mask.

### Initialization, regularization, and clipping

Orthogonal initialization of $W_h$ makes it an isometry, $\Vert W_hv\Vert=\Vert v\Vert$, so the linear part of the recurrence neither amplifies nor shrinks signals at initialization; for ReLU RNNs, identity initialization of $W_h$ (IRNN; Le, Jaitly, and Hinton, 2015) gives a similar effect. Unitary and orthogonal RNNs constrain $W_h$ to stay norm-preserving throughout training, at some cost in expressivity. Gradient-norm clipping at a threshold of about 1 to 5 is standard. Standard dropout applied to the recurrent connection with a fresh mask at every step destroys the memory, because noise accumulates over time; dropout is applied to the non-recurrent connections (between layers), or, in variational dropout (Gal and Ghahramani, 2016), the same mask is reused at every time step. Zoneout randomly preserves previous hidden units instead of zeroing them. Layer normalization inside the cell stabilizes training of deep or long RNNs.

### Embeddings

Token inputs pass through an embedding matrix $E\in\mathbb{R}^{V\times d}$; only the rows of tokens present in a batch receive gradients, so embedding gradients are sparse, which motivated sparse optimizer updates for very large vocabularies. Word embeddings learned as a by-product of language-model training capture distributional similarity, the precursor of contextual representations (Chapter 33). The token embedding is the input representation of a single token; the hidden state is a contextual representation of the prefix.

## Sequence-to-sequence models and the origin of attention

An encoder-decoder RNN (Sutskever, Vinyals, and Le, 2014) reads the source sequence into a final encoder state and uses it to initialize a decoder RNN that generates the target autoregressively. Compressing an entire sentence into one fixed vector is a bottleneck: translation quality degrades for long sentences. Bahdanau, Cho, and Bengio (2015) let the decoder attend to all encoder states. At each decoder step $t$, compute scores $e_{t,s}=a(h^{\text{dec}}_{t-1},h^{\text{enc}}_s)$ for every source position $s$ (with a small MLP $a$), normalize them by softmax into weights $\alpha_{t,s}$, and feed the context vector $c_t=\sum_s\alpha_{t,s}h^{\text{enc}}_s$ into the decoder. Luong et al. (2015) simplified the score to a dot product or bilinear form. The alignment weights are soft, learned, and interpretable as which source words each target word attends to. This is the conceptual ancestor of the Transformer, which removed the recurrence and kept only attention (Chapter 16).

### Path length and parallelism

Attention shortens the path between distant positions. In an RNN, information from position $s$ reaches position $t$ through $|t-s|$ sequential steps, and so does its gradient; in self-attention, any two positions interact in one step, so the maximum path length is $O(1)$ per layer. Short paths make long-range dependencies easier to learn.

Attention also trains faster on modern hardware despite its $O(T^2d)$ cost per layer against the RNN's $O(Td^2)$. With teacher forcing, a Transformer computes all $T$ positions of all layers in parallel as large matrix multiplications that saturate GPU tensor cores, while an RNN must perform $T$ dependent steps of small matrix-vector products, which leave the hardware idle and cannot be parallelized across time. For $T$ up to several thousand and $d$ in the thousands, the Transformer's total FLOPs are comparable and its wall-clock time far lower. The trade reverses at inference: autoregressive generation is sequential for both, and a Transformer must keep a key-value cache that grows with the context, $O(Td)$ memory per layer per sequence, while an RNN keeps a fixed $O(d)$ state and constant cost per token. That inference advantage is the motivation for modern recurrent and state-space models, which recover training parallelism by making the recurrence linear (Chapter 19).

## RNNs versus Transformers in brief

| Property | RNN / LSTM | Transformer |
|---|---|---|
| Training parallelism over time | none (sequential) | full (teacher forcing, causal mask) |
| Cost per layer for length $T$ | $O(Td^2)$ | $O(Td^2+T^2d)$ |
| Path length between positions | $O(T)$ | $O(1)$ |
| Inference state per sequence | $O(d)$, constant | KV cache $O(Td)$ per layer |
| Inference cost per new token | $O(d^2)$ | $O(d^2+Td)$ |
| Long-range dependency learning | limited by gradient decay | direct, limited by context window |
| Positional information | implicit in recurrence | must be added (Chapter 17) |

Recurrence remains attractive for streaming applications with strict memory or latency limits, very long or unbounded streams, on-device inference, and online control, and in hybrid architectures that interleave recurrent layers with attention (Chapter 19).

## Mechanisms in depth: memory, gradients and parallel recurrences

The qualitative story of recurrent networks, vanishing gradients and gates that fix them, is familiar to most candidates. Interviewers distinguish answers by numbers: how many steps a gradient survives, how long an LSTM's memory lasts at initialization, what truncated BPTT discards, and how a recurrence can be computed in parallel. This section works through each.

### How fast a gradient decays or grows

For a scalar recurrence $h_t=\tanh(wh_{t-1}+x_t)$, each backward step multiplies the gradient by $w(1-h_t^2)$. With $w=0.9$ and hidden values around $|h|=0.5$, the factor is $0.9\times0.75=0.675$, and after 20 steps the gradient has shrunk by $0.675^{20}\approx4\times10^{-4}$; after 50 steps, by about $3\times10^{-9}$. Saturation makes this worse, because $1-h^2$ approaches zero when $|h|$ approaches one. In the linear case with $w=1.1$, the factor after 50 steps is $1.1^{50}\approx117$. The asymmetry matters: a factor slightly below one silently erases long-range credit, while one slightly above one produces occasional huge gradients that are visible as loss spikes.

Gradient-norm clipping rescales the whole gradient vector $g$ to $\tau g/\Vert g\Vert$ when $\Vert g\Vert>\tau$. It preserves the direction and caps the step length, which is the right response to an exploding gradient whose direction is still informative, as when the loss surface has a steep cliff (Pascanu et al., 2013). It does nothing for vanishing gradients, and clipping each coordinate separately would change the direction. A clipping threshold far below the typical gradient norm turns training into normalized gradient descent with step size $\eta\tau$, which is a different optimizer; monitoring the fraction of clipped steps tells which regime training is in.

### Forget-gate half-lives and why initialization matters

Along the LSTM cell path, information written at one step is multiplied by the forget gate at each later step. With a constant gate value $f$, the fraction remaining after $k$ steps is $f^k$, so the half-life is $\ln2/(-\ln f)$ steps. The forget gate is $\sigma(b_f+\cdots)$, and at initialization the input-dependent part is small, so $f\approx\sigma(b_f)$:

| Forget bias $b_f$ | $f=\sigma(b_f)$ | Half-life in steps |
|---:|---:|---:|
| 0 | 0.50 | 1.0 |
| 1 | 0.73 | 2.2 |
| 3 | 0.95 | 14.3 |
| 5 | 0.993 | 103 |

The common recommendation of a forget bias of 1 helps relative to 0 but still gives a memory of about two steps at initialization. For tasks with dependencies over hundreds of steps, the network must first learn to raise its forget gates, using gradient signal that is itself attenuated over those same distances. Chrono initialization (Tallec and Ollivier, 2018) sets $b_f=\log(u)$ with $u$ drawn uniformly between 1 and the expected dependency length, which gives each unit a half-life of order $u$ and spreads the units over a range of time scales. The same idea, initializing decay rates over a geometric range of time constants, underlies the parameterization of modern state-space models (Chapter 19).

### The cell path is not the only path

The statement that $\partial c_t/\partial c_{t-1}=\mathrm{diag}(f_t)$ treats the gates as fixed. In reality $c_{t-1}$ also influences $h_{t-1}=o_{t-1}\odot\tanh(c_{t-1})$, which enters every gate at step $t$. The full Jacobian is

$$
\frac{\partial c_t}{\partial c_{t-1}}=\mathrm{diag}(f_t)+\Big(\mathrm{diag}(c_{t-1})\frac{\partial f_t}{\partial h_{t-1}}+\mathrm{diag}(\tilde c_t)\frac{\partial i_t}{\partial h_{t-1}}+\mathrm{diag}(i_t)\frac{\partial\tilde c_t}{\partial h_{t-1}}\Big)\frac{\partial h_{t-1}}{\partial c_{t-1}}.
$$

The second group of terms passes through weight matrices and saturating derivatives, like an Elman RNN, and can vanish or explode. The additive term $\mathrm{diag}(f_t)$ guarantees one well-conditioned path when the forget gates are open; it does not make the whole Jacobian well behaved. This is why LSTMs still benefit from gradient clipping, and why the original LSTM truncated the gradient through the gates to keep only the constant-error path.

### What truncated BPTT discards

With truncation length $k$, the gradient of a loss at time $t$ with respect to parameters includes only the terms from steps $t-k+1$ to $t$. For the linear scalar recurrence $h_t=wh_{t-1}+x_t$ and loss $L=h_T$, differentiating $h_T=wh_{T-1}+x_T$ recursively gives the full derivative $\partial h_T/\partial w=\sum_{j\ge1}w^{j-1}h_{T-j}$, whereas truncation keeps only the terms with $j<k$. When the dependency that defines the task is longer than $k$, the discarded terms carry exactly the signal needed to learn it, so truncated BPTT is a biased gradient estimator whose bias is concentrated on long dependencies. The hidden state still *carries* information across chunk boundaries, so a model can use long-range information that it learned for other reasons, but it receives no gradient to learn to store it. Choosing $k$ is therefore a statement about the longest dependency to be learned, not only a memory budget.

Full BPTT stores $T$ hidden states. Checkpointing every $\sqrt T$ steps stores $\sqrt T$ states and recomputes each segment once during the backward pass, reducing memory from $O(T)$ to $O(\sqrt T)$ at the cost of about one extra forward pass. Recursive checkpointing reduces memory to $O(\log T)$ with $O(T\log T)$ computation. For $T=10{,}000$ steps, $\sqrt T$ checkpointing stores 100 states instead of 10,000.

### Linear recurrences can be computed in parallel

A nonlinear RNN must be evaluated step by step. A *linear* recurrence with input-dependent coefficients, $h_t=a_th_{t-1}+b_t$ (elementwise), can be computed in $O(\log T)$ parallel steps. Represent step $t$ by the pair $(a_t,b_t)$, the affine map $h\mapsto a_th+b_t$. Composing the map of step $s$ followed by the map of step $t$ gives

$$
(a_s,b_s)\bullet(a_t,b_t)=(a_ta_s,\ a_tb_s+b_t),
$$

because $a_t(a_sh+b_s)+b_t=a_ta_sh+(a_tb_s+b_t)$. Function composition is associative, so a parallel prefix scan (Blelloch's algorithm) computes all prefix compositions, and hence all $h_t$, in logarithmic depth with linear total work. This is the computational basis of linear recurrent units, S4/S5, Mamba's selective scan and similar models (Chapter 19): they keep a recurrent state for constant-memory inference while training in parallel like a Transformer. The cost is that the recurrence must be linear in $h$; nonlinearities are placed between layers rather than inside the recurrence. A nonlinear RNN cannot be parallelized this way, although Newton-type fixed-point methods can parallelize some nonlinear recurrences at extra cost.

### Finite memory and what an RNN can count

A recurrent state of $n$ floating-point numbers holds a bounded amount of information, so an RNN with finite precision is formally a finite-state machine. In practice, LSTMs learn counter-like behaviour for languages such as $a^nb^n$ within the lengths seen in training, using the cell state as an approximate counter, but they fail to generalize to much longer strings once the count exceeds what they learned to represent precisely (Weiss, Goldberg, and Yahav, 2018). Transformers face a different limit, a fixed context window, and have their own failures on tasks such as parity over long strings. Neither architecture's formal expressivity settles which generalizes better on natural data; length-generalization tests on held-out lengths are the experiment that does.

### A worked investigation: an LSTM fails a copy task

A candidate trains an LSTM to reproduce a random sequence of ten symbols after a delay of 100 blank steps. Training loss plateaus at the level of guessing the symbol frequencies. The interviewer asks how to diagnose it.

The plateau at the unconditional entropy means no information crosses the delay. With the default forget bias of 1, the memory half-life at initialization is about two steps, so the gradient signal across 100 steps is negligible; raising $b_f$ or using chrono initialization is the first intervention. Second, check the truncation length: with truncated BPTT shorter than 110 steps, the dependency is invisible to the gradient however the gates are initialized. Third, check gradient norms by time offset, by computing $\Vert\partial L_T/\partial h_k\Vert$ for several $k$, which directly shows where the signal dies. Fourth, a curriculum that starts with short delays and lengthens them lets the network learn to hold information before it must hold it for long. If all of these fail, the task may require more capacity in the state, or an architecture with direct access to the input, such as attention or an external memory, which turns a 100-step path into a one-step lookup.

### Executable recurrence checks

```python
# Recurrence derivation checks: decay factors, half-lives, truncation bias, associative scan.
def recurrence_derivation_checks():
    import numpy as np
    assert np.isclose(.675**20, 3.9e-4, rtol=.05) and 116 < 1.1**50 < 118
    sig = lambda z: 1 / (1 + np.exp(-z))
    half = lambda b: np.log(2) / -np.log(sig(b))
    assert np.allclose([half(0), half(1), half(3)], [1, 2.2, 14.3], atol=.1) and 100 < half(5) < 106
    rng = np.random.default_rng(0)
    T, w, k = 30, .9, 5
    x = rng.normal(size=T)
    def run(w):
        h = 0.; hs = [0.]
        for t in range(T): h = w * h + x[t]; hs.append(h)
        return np.array(hs)
    hs = run(w)
    full = sum(w**(j - 1) * hs[T - j] for j in range(1, T + 1))
    numeric = (run(w + 1e-6)[-1] - run(w - 1e-6)[-1]) / 2e-6
    trunc = sum(w**(j - 1) * hs[T - j] for j in range(1, k))
    assert np.isclose(full, numeric, rtol=1e-6) and not np.isclose(trunc, full)
    a, b = rng.uniform(.5, 1, size=16), rng.normal(size=16)
    seq = []; h = 0.
    for t in range(16): h = a[t] * h + b[t]; seq.append(h)
    def combine(left, right): return (right[0] * left[0], right[0] * left[1] + right[1])
    pairs = list(zip(a, b))
    step = 1
    while step < 16:                                 # Hillis-Steele inclusive scan
        pairs = [pairs[i] if i < step else combine(pairs[i - step], pairs[i]) for i in range(16)]
        step *= 2
    assert np.allclose([p[1] for p in pairs], seq)
    print('Recurrences: half-lives', [round(half(v), 1) for v in (0, 1, 3, 5)],
          'truncated vs full gradient', trunc, full, 'scan matches sequential loop')
recurrence_derivation_checks()
```

The scan check uses the Hillis-Steele form, which has more total work than Blelloch's but the same associative operator; both rely only on associativity, which the composition argument proves.

## Learning online: real-time recurrent learning and its approximations

Backpropagation through time needs the whole trajectory before it can compute a gradient, which rules it out for agents and devices that must learn while they run, and truncating it biases the gradient against long dependencies. The alternative computes the gradient forward in time.

### Real-time recurrent learning

For $h_t=\phi(a_t)$ with $a_t=W_hh_{t-1}+W_xx_t+b$ and parameters $\theta$, define the **sensitivity** $S_t=\partial h_t/\partial\theta$, an $n\times P$ matrix. Differentiating the recurrence gives

$$
S_t=D_t\Big(W_hS_{t-1}+\frac{\partial a_t}{\partial\theta}\Big|_{h_{t-1}\ \mathrm{fixed}}\Big),\qquad D_t=\mathrm{diag}(\phi'(a_t)),
$$

and the gradient of a loss incurred at time $t$ is $(\partial L_t/\partial h_t)\thinspace S_t$, available immediately (Williams and Zipser, 1989). Real-time recurrent learning (RTRL) is exact for a fixed parameter vector and needs no stored history, but its cost is prohibitive: with $P\approx n^2$ recurrent parameters, $S_t$ has $n^3$ entries and the product $W_hS_{t-1}$ costs $O(n^4)$ per step, against $O(n^2)$ for the forward pass. When the parameters are updated online at every step, the sensitivities mix contributions computed under different parameters and the gradient becomes an approximation, usually a good one for small learning rates. The laboratory checks that RTRL's gradient equals BPTT's on a 30-step trajectory to $2\times10^{-16}$.

### Unbiased rank-one approximation

UORO (Tallec and Ollivier, 2017) keeps a rank-one estimate $\tilde S_t=u_tv_t^\top$ whose expectation is the true sensitivity. At each step, draw a vector $\nu$ of independent random signs, so $\mathbb{E}[\nu\nu^\top]=I$, and set

$$
u_t=\rho_0D_tW_hu_{t-1}+\rho_1\nu,\qquad v_t=\frac{v_{t-1}}{\rho_0}+\frac{1}{\rho_1}\nu^\top\frac{\partial h_t}{\partial\theta}\Big|_{\mathrm{direct}}.
$$

The cross terms between $\nu$ and the previous estimate vanish in expectation and $\mathbb{E}[\nu\nu^\top]=I$ reproduces the direct term, so by induction $\mathbb{E}[u_tv_t^\top]=S_t$; the positive constants $\rho_0,\rho_1$ are free and are chosen to minimise variance (the laboratory uses the norm-balancing choice of the paper). The cost is that of a forward pass. The price is variance: in the laboratory the average of 4,000 UORO estimates agrees with the exact gradient within about two standard errors in every coordinate, as unbiasedness requires, but a single estimate has a relative error of 3.5, which is why UORO trains much more slowly than BPTT on hard tasks. Truncated BPTT and UORO therefore make opposite errors: the first is biased with low variance, the second unbiased with high variance.

### When RTRL is cheap: element-wise recurrences

If the recurrence is diagonal, $h_t=\lambda\odot h_{t-1}+Bx_t$, the sensitivity of $h_{t,i}$ to $\lambda_i$ obeys a scalar recursion, $\partial h_{t,i}/\partial\lambda_i=\lambda_i\thinspace\partial h_{t-1,i}/\partial\lambda_i+h_{t-1,i}$, and is independent of the other units, so exact RTRL costs about as much as the forward pass. Zucchet et al. (2023) used this in multi-layer networks of independent recurrent units (of the LRU kind below), propagating sensitivities exactly within each layer and approximating only across layers, and reported an online algorithm that merely doubles the memory and compute of inference while performing competitively on synthetic memory tasks and the Long Range Arena. Element-wise recurrence, which Chapter 19 motivates by parallel training, also makes online learning tractable.

## Chaos, Lyapunov exponents and the edge of stability

The products of Jacobians that govern gradients are the objects studied by the theory of dynamical systems. For a trajectory $h_t$ and a perturbation $v$, the **largest Lyapunov exponent**

$$
\lambda_{\max}=\lim_{T\to\infty}\frac1T\log\frac{\Vert J_TJ_{T-1}\cdots J_1v\Vert}{\Vert v\Vert}
$$

is the asymptotic growth rate per step of almost every perturbation. If $\lambda_{\max}<0$ the dynamics contract, perturbations and gradients decay like $e^{\lambda_{\max}T}$, and the network forgets its initial state; if $\lambda_{\max}>0$ the dynamics are chaotic and gradients grow exponentially. For an autonomous random network $h_t=\tanh(Wh_{t-1})$ with weights of variance $g^2/n$, the large-$n$ theory (Sompolinsky, Crisanti and Sommers, 1988) predicts a transition from a stable fixed point to chaos at $g=1$. The laboratory estimates $\lambda_{\max}$ at width 200 by renormalising a tangent vector along 3,000 steps: $-0.67$ at $g=0.5$, $-0.026$ at 0.9, about 0 at 1.0 and 1.2, $+0.055$ at 1.5 and $+0.14$ at 2.0. Inputs shift the transition, because driving signals push units toward saturation and reduce the derivatives.

Two consequences matter in practice. The gradient analysis of Pascanu et al. earlier in this chapter is the linear, worst-case version of this picture; the Lyapunov exponent is its typical-case version along the trajectory actually visited. And a recurrent network can only both remember and train well near $\lambda_{\max}\approx0$, the recurrent analogue of the edge of chaos in deep feed-forward networks (Chapter 13). **Echo-state networks** exploit the stable side: a large random recurrent network with spectral radius set below about one, so that its state depends on the recent input history but forgets its initial condition (the "echo-state property"), with only a linear readout trained by least squares. They train in seconds and remain useful for small time-series problems; their memory is limited by the contraction that makes them stable.

## The curse of memory: sensitivity without exploding gradients

Even a perfectly stable recurrence becomes hard to train as its memory lengthens, a point made precisely by Zucchet and Orvieto (2024). Take the scalar recurrence $h_t=\lambda h_{t-1}+x_t$ with $|\lambda|<1$ and white input of unit variance. Its stationary variance is $\mathbb{E}[h^2]=1/(1-\lambda^2)$. The derivative with respect to the parameter obeys $\mathrm{d}_\lambda h_{t}=\lambda\thinspace\mathrm{d}_\lambda h_{t-1}+h_{t-1}$, a low-pass filter of a low-pass filter, so that

$$
\mathrm{d}_\lambda h_t=\sum_{k\ge1}k\lambda^{k-1}x_{t-k},\qquad\mathbb{E}\big[(\mathrm{d}_\lambda h_t)^2\big]=\sum_{k\ge1}k^2\lambda^{2(k-1)}=\frac{1+\lambda^2}{(1-\lambda^2)^3}.
$$

As $\lambda\to1$ the output's sensitivity to $\lambda$ grows like $(1-\lambda)^{-3/2}$ in magnitude, faster than the state itself ($(1-\lambda)^{-1/2}$). Nothing explodes in the Jacobian product, which is $\lambda^k<1$; the difficulty is that the loss becomes extremely sharp in the parameters that set long memories, so a learning rate that suits short-memory units destabilises long-memory ones. The remedies follow from the formula. **Input normalisation**, $h_t=\lambda h_{t-1}+\sqrt{1-\lambda^2}\thinspace x_t$, keeps the state's variance at one and removes most of the growth; **reparameterising** the eigenvalue so that its scale shrinks as it approaches one, for example $\lambda=\exp(-\exp(\nu))$, for which $\mathrm{d}\lambda/\mathrm{d}\nu=\lambda\ln\lambda\approx-(1-\lambda)$, removes the rest. The laboratory measures the three regimes for $\lambda=0.9$, 0.99 and 0.999: without normalisation the sensitivity's second moment is $2.7\times10^{2}$, $2.6\times10^{5}$ and $2.4\times10^{8}$ (the formula gives 264, $2.5\times10^5$ and $2.5\times10^8$); with normalisation it is 28, 2,400 and $2.6\times10^5$, still growing like $(1-\lambda)^{-2}$; and with the exponential parameterisation the second moment of the derivative with respect to $\nu$ stays between 0.24 and 0.26. Zucchet and Orvieto show that diagonal (element-wise) recurrences make these corrections possible, because each eigenvalue can be normalised and reparameterised separately, and that adaptive optimisers such as Adam help further; dense recurrences mix eigen-directions and cannot be corrected this way. This is a second, independent reason for the element-wise recurrences of state-space models, alongside parallelism.

## The linear recurrent unit: from an RNN to a state-space layer

Orvieto et al. (2023) asked which of the differences between deep state-space models and RNNs explain the former's success on long-range benchmarks, and rebuilt a competitive layer from an Elman RNN in steps grounded in the arguments above. First, **remove the nonlinearity from the recurrence**, keeping nonlinear MLPs between layers: a linear recurrence can be trained in parallel by a scan and its memory is controlled by eigenvalues rather than by saturating derivatives. Second, **diagonalise**: a real matrix $W=P\Lambda P^{-1}$ with complex eigenvalues can be absorbed into the input and output projections, leaving a complex diagonal recurrence $h_t=\Lambda h_{t-1}+Bx_t$, $y_t=\mathrm{Re}(Ch_t)$. Third, **parameterise stably**: $\lambda_j=\exp(-\exp(\nu_j)+i\theta_j)$ keeps every $|\lambda_j|<1$ for any real parameters and refines resolution near the unit circle, the reparameterisation that tames the curse of memory. Fourth, **initialise on a ring** with $|\lambda_j|$ drawn close to one (for example between 0.9 and 0.999) and phases spread over a small range, so that the layer starts with long and varied memories. Fifth, **normalise** the input by $\gamma_j=\sqrt{1-|\lambda_j|^2}$, so that the state's variance does not grow with memory length. The resulting linear recurrent unit matched S4-type models on the Long Range Arena with the same training speed, and the ablations attribute the gains to linearity, the stable parameterisation, ring initialisation and normalisation. Griffin's RG-LRU and Mamba (Chapter 19) add input-dependent gating to this skeleton.

## Parallelising nonlinear recurrences

A linear recurrence parallelises by an associative scan; a nonlinear one, $h_t=f(h_{t-1},x_t)$, seems inherently sequential. DEER (Lim et al., 2024) treats the whole trajectory $h_{1:T}$ as the unknown of a fixed-point problem, $F_t(h)=h_t-f(h_{t-1},x_t)=0$ for all $t$, and solves it by Newton's method. Linearising $f$ around the current guess $h^{(i)}$ gives, at every step,

$$
h_t^{(i+1)}=J_t\thinspace h_{t-1}^{(i+1)}+\big(f(h_{t-1}^{(i)},x_t)-J_th_{t-1}^{(i)}\big),\qquad J_t=\frac{\partial f}{\partial h}\Big|_{h_{t-1}^{(i)}},
$$

a *linear* recurrence in the new iterate, solvable by a parallel scan over affine maps in $O(\log T)$ depth. Two facts make the method reliable. Newton's method converges quadratically once close to the solution. And the iteration is exact after at most $T$ iterations whatever the starting point, because the first step of each iterate depends only on the known $h_0$, so step $t$ is exact after $t$ iterations by induction. The laboratory runs DEER on a tanh RNN of width 8 over 256 steps from an all-zero guess: the maximum error is 1.0, 0.24, 0.011, $2.4\times10^{-5}$, $10^{-10}$ and $5\times10^{-16}$ after one to six iterations. The cost is the scan over $n\times n$ Jacobians, cubic in the state size per combination, and the iteration can diverge when the dynamics are chaotic. Gonzalez et al. (2024, ELK) address both: quasi-Newton approximations (for example diagonal Jacobians) reduce the cost, and a Levenberg–Marquardt damping, which they show is equivalent to a Kalman smoother and therefore also parallelisable, stabilises the iteration.

The opposite route simplifies the recurrence until it is linear. Feng et al. (2024) derived **minGRU** by removing the hidden state from the GRU's gates and the tanh from its candidate, $z_t=\sigma(\mathrm{Linear}(x_t))$, $\tilde h_t=\mathrm{Linear}(x_t)$, $h_t=(1-z_t)\odot h_{t-1}+z_t\odot\tilde h_t$, and **minLSTM** similarly, with forget and input gates normalised to sum to one. Because the gates depend only on the input, the recurrence is linear in $h$ with input-dependent coefficients, trains by a scan (the laboratory computes 1,000 steps in 10 scan rounds and matches the sequential loop to $10^{-15}$), and uses fewer parameters than the original cells; the authors report competitive results on a range of tasks. What is given up is exactly what Chapter 19's expressivity section identifies: with gates in $(0,1)$ the transition has nonnegative eigenvalues, so a single layer cannot track parity or other state that requires sign flips, which the original GRU, whose gates and candidate depend on $h_{t-1}$ through nonlinearities, can.

## What recurrent networks can compute

The expressivity of recurrent networks depends entirely on precision and on where the nonlinearity sits. Siegelmann and Sontag (1995) proved that a recurrent network with rational weights, a saturated-linear activation and unbounded precision can simulate any Turing machine in real time, so with infinite precision RNNs are Turing complete; the construction stores an unbounded stack in the binary expansion of a state. With finite precision, any RNN has finitely many states and is a finite automaton; within that limit, nonlinear RNNs can implement *any* finite automaton with one layer, including parity and the composition of permutations of five elements, problems that fixed-depth Transformers (Chapter 16) and diagonal linear recurrences with nonnegative eigenvalues (Chapter 19) cannot solve under standard complexity conjectures. Weiss, Goldberg and Yahav (2018) gave the practical refinement for finite precision: LSTMs (and ReLU RNNs) can implement counters in their unbounded cell or state values and learn to recognise languages such as $a^nb^n$, whereas GRUs and RNNs with squashing activations, whose states are bounded by interpolation or saturation, cannot implement such counting.

This is the parallelism trade-off in its sharpest form (Merrill and Sabharwal, 2023): the nonlinear state dependence that gives RNNs their state-tracking power is what makes them sequential. Architectures from 2023 to 2026 sit at different points on it: Transformers and diagonal linear recurrences are parallel and limited; nonlinear RNNs are expressive and sequential unless solved by DEER-type iterations; and delta-rule and Householder-product recurrences (DeltaNet, DeltaProduct, Chapter 19), which allow negative eigenvalues while staying linear in the state, recover part of the state-tracking ability within a parallel scan.

## Implementation laboratory

```python
import torch, torch.nn as nn
torch.manual_seed(0)

# An Elman RNN and an LSTM cell from scratch, checked against torch.nn.
class MyLSTMCell(nn.Module):
    def __init__(self, d, n):
        super().__init__()
        self.lin = nn.Linear(d + n, 4 * n)          # fused gates: input, forget, candidate, output
        self.n = n
    def forward(self, x, state):
        h, c = state
        i, f, g, o = self.lin(torch.cat([x, h], -1)).chunk(4, -1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c

d, n, B, T = 8, 16, 4, 10
ref = nn.LSTMCell(d, n)
mine = MyLSTMCell(d, n)
with torch.no_grad():                               # copy PyTorch's (W_ih, W_hh) layout into the fused layer
    mine.lin.weight.copy_(torch.cat([ref.weight_ih, ref.weight_hh], 1))
    mine.lin.bias.copy_(ref.bias_ih + ref.bias_hh)
x = torch.randn(T, B, d); h = c = torch.zeros(B, n); h2 = c2 = torch.zeros(B, n)
for t in range(T):
    h, c = mine(x[t], (h, c)); h2, c2 = ref(x[t], (h2, c2))
print("LSTM matches nn.LSTMCell:", torch.allclose(h, h2, atol=1e-6))

# Vanishing gradients: dL/dh_0 for a tanh RNN versus an LSTM over 100 steps.
def grad_to_start(cell_type, T=100, n=64, scale=1.0):
    torch.manual_seed(1)
    xs = torch.randn(T, 1, n)
    if cell_type == "rnn":
        W = torch.randn(n, n) * scale / n ** 0.5
        h0 = torch.zeros(1, n, requires_grad=True); h = h0
        for t in range(T): h = torch.tanh(h @ W.T + xs[t])
    else:
        cell = nn.LSTMCell(n, n)
        with torch.no_grad(): cell.bias_ih[n:2 * n].fill_(2.0)   # forget-gate bias
        h0 = torch.zeros(1, n, requires_grad=True); h, c = h0, torch.zeros(1, n)
        for t in range(T): h, c = cell(xs[t], (h, c))
    h.sum().backward()
    return h0.grad.norm().item()
print("||dL/dh0|| tanh RNN:", grad_to_start("rnn"), " LSTM:", grad_to_start("lstm"))

# Packed sequences give the correct final state for each sequence despite padding.
rnn = nn.GRU(d, n, batch_first=True)
lengths = torch.tensor([10, 6, 3, 8])
xb = torch.randn(4, 10, d)
for b, L in enumerate(lengths): xb[b, L:] = 0.0      # padding
packed = nn.utils.rnn.pack_padded_sequence(xb, lengths, batch_first=True, enforce_sorted=False)
_, h_packed = rnn(packed)
out_padded, _ = rnn(xb)
h_naive = out_padded[:, -1]                        # wrong: state after running over padding
h_true = torch.stack([rnn(xb[b:b + 1, :L])[1][0, 0] for b, L in enumerate(lengths)])
print("packed correct:", torch.allclose(h_packed[0], h_true, atol=1e-6),
      " naive last step correct:", torch.allclose(h_naive, h_true, atol=1e-6))

# Gradient check of a tiny RNN unrolled over time.
cell = nn.RNNCell(3, 4).double()
xs = torch.randn(5, 2, 3, dtype=torch.float64, requires_grad=True)
def unroll(xs):
    h = torch.zeros(2, 4, dtype=torch.float64)
    for t in range(xs.shape[0]): h = cell(xs[t], h)
    return h.sum()
print("BPTT gradcheck:", torch.autograd.gradcheck(unroll, (xs,)))
```

### Laboratory: online learning, chaos, the curse of memory and parallel recurrences

The block below checks RTRL against BPTT and the unbiasedness and variance of UORO; estimates the largest Lyapunov exponent of random tanh networks across gains; measures the sensitivity of linear recurrences to their eigenvalue with and without normalisation and reparameterisation; solves a nonlinear RNN by DEER's parallel Newton iterations; and computes a minGRU layer by a parallel scan. Every number quoted in the sections above is printed here. Each check uses its own seed; the block takes about 6 seconds on a CPU.

```python
# Recurrent-learning theory checks: RTRL equals BPTT, UORO is unbiased, Lyapunov exponents of random
# RNNs, the curse of memory and its remedies, DEER's Newton iterations, and minGRU as a scan.
import math
import numpy as np


def p15_lab_rtrl_uoro():
    rng = np.random.default_rng(1501)
    n, d, T = 4, 3, 30
    W = rng.normal(size=(n, n)) * 0.9 / math.sqrt(n); U = rng.normal(size=(n, d)) / math.sqrt(d)
    X = rng.normal(size=(T, d)); target = rng.normal(size=n)
    def run(W):
        h = np.zeros(n); hs = [h]
        for t in range(T):
            h = np.tanh(W @ h + U @ X[t]); hs.append(h)
        return hs
    hs = run(W)
    # BPTT for L = 0.5 ||h_T - target||^2 with respect to W
    g = hs[-1] - target; gW = np.zeros_like(W)
    for t in range(T, 0, -1):
        da = g * (1 - hs[t] ** 2); gW += np.outer(da, hs[t - 1]); g = W.T @ da
    # RTRL: sensitivity S_t = dh_t/dvec(W), shape (n, n*n), carried forward
    S = np.zeros((n, n * n))
    for t in range(1, T + 1):
        D = 1 - hs[t] ** 2
        direct = np.kron(np.eye(n), hs[t - 1][None, :])          # d(W h)/dvec(W), row-major vec
        S = D[:, None] * (W @ S + direct)
    g_rtrl = ((hs[-1] - target) @ S).reshape(n, n)
    print(f"A RTRL vs BPTT: max difference {np.abs(g_rtrl - gW).max():.1e}; RTRL carries an {n} x {n * n} sensitivity "
          f"(n^3 numbers) updated at O(n^4) cost per step")
    assert np.allclose(g_rtrl, gW, atol=1e-12)
    # UORO: rank-one estimate u v^T of S with random signs; average many runs
    def uoro_once(rng):
        u = np.zeros(n); v = np.zeros(n * n)
        for t in range(1, T + 1):
            D = 1 - hs[t] ** 2; nu = rng.choice([-1.0, 1.0], size=n)
            Ju = D * (W @ u)                                       # forward-propagated u
            Fth = D[:, None] * np.kron(np.eye(n), hs[t - 1][None, :])  # instantaneous dh_t/dvec(W)
            vt = nu @ Fth
            r0 = math.sqrt((np.linalg.norm(v) + 1e-12) / (np.linalg.norm(Ju) + 1e-12))
            r1 = math.sqrt((np.linalg.norm(vt) + 1e-12) / (np.linalg.norm(nu) + 1e-12))
            u = r0 * Ju + r1 * nu; v = v / r0 + vt / r1
        return ((hs[-1] - target) @ u) * v
    est = np.array([uoro_once(rng) for _ in range(4000)])
    mean = est.mean(0).reshape(n, n); se = est.std(0).reshape(n, n) / math.sqrt(len(est))
    rel = np.linalg.norm(est - gW.ravel(), axis=1).mean() / np.linalg.norm(gW)
    print(f"A UORO: mean of 4,000 estimates vs exact gradient, max |difference| / standard error "
          f"{np.max(np.abs(mean - gW) / se):.2f}; single-estimate relative error {rel:.2f}")


def p15_lab_lyapunov():
    rng = np.random.default_rng(1502)
    n, T = 200, 3000
    for g in (0.5, 0.9, 1.0, 1.2, 1.5, 2.0):
        W = rng.normal(size=(n, n)) * g / math.sqrt(n)
        h = rng.normal(size=n) * 0.5; v = rng.normal(size=n); v /= np.linalg.norm(v); total = 0.0
        for t in range(T):
            h = np.tanh(W @ h)
            v = (1 - h ** 2) * (W @ v); nv = np.linalg.norm(v); total += math.log(nv + 1e-300); v /= nv
        print(f"B gain {g:.1f}: largest Lyapunov exponent {total / T:+.3f} per step")


def p15_lab_curse_of_memory():
    rng = np.random.default_rng(1503)
    B = 2000
    for lam in (0.9, 0.99, 0.999):
        T = int(30 / (1 - lam))
        res = {}
        for mode in ("plain", "normalised"):
            gam = 1.0 if mode == "plain" else math.sqrt(1 - lam ** 2)
            dgam = 0.0 if mode == "plain" else -lam / math.sqrt(1 - lam ** 2)
            h = np.zeros(B); s = np.zeros(B)
            for _ in range(T):
                x = rng.normal(size=B)
                s = lam * s + h + dgam * x                      # d h_t / d lambda
                h = lam * h + gam * x
            dnu = lam * math.log(lam)                           # lambda = exp(-exp(nu))
            res[mode] = (np.mean(h ** 2), np.mean(s ** 2), np.mean((s * dnu) ** 2))
        pred = (1 + lam ** 2) / (1 - lam ** 2) ** 3
        print(f"C lambda {lam}: plain E[h^2] {res['plain'][0]:9.1f}, E[(dh/dlambda)^2] {res['plain'][1]:.3e} "
              f"(formula {pred:.3e}); normalised E[h^2] {res['normalised'][0]:.2f}, E[(dh/dlambda)^2] "
              f"{res['normalised'][1]:.3e}, E[(dh/dnu)^2] {res['normalised'][2]:.3f}")


def p15_lab_deer():
    rng = np.random.default_rng(1504)
    n, T = 8, 256
    W = rng.normal(size=(n, n)) * 0.8 / math.sqrt(n); U = rng.normal(size=(n, n)) / math.sqrt(n)
    X = rng.normal(size=(T, n))
    f = lambda h, x: np.tanh(W @ h + U @ x)
    exact = np.zeros((T + 1, n))
    for t in range(T):
        exact[t + 1] = f(exact[t], X[t])
    H = np.zeros((T + 1, n)); errs = []
    for it in range(12):
        # Linearise at the current guess: h_t ~ J_t h_{t-1} + c_t, then solve the linear recurrence.
        A = np.zeros((T, n, n)); c = np.zeros((T, n))
        for t in range(T):
            z = np.tanh(W @ H[t] + U @ X[t]); J = (1 - z ** 2)[:, None] * W
            A[t] = J; c[t] = z - J @ H[t]
        # The linear recurrence is associative: compose affine maps (A, c) by a prefix scan.
        PA, Pc = A.copy(), c.copy()
        step = 1
        while step < T:                                         # Hillis-Steele scan, log2(T) rounds
            PA_new, Pc_new = PA.copy(), Pc.copy()
            PA_new[step:] = np.einsum('tij,tjk->tik', PA[step:], PA[:-step])
            Pc_new[step:] = np.einsum('tij,tj->ti', PA[step:], Pc[:-step]) + Pc[step:]
            PA, Pc = PA_new, Pc_new; step *= 2
        H = np.vstack([np.zeros(n), Pc])                        # h_0 = 0, so h_t = prefix offset
        errs.append(np.abs(H - exact).max())
    print("D DEER max error after Newton iterations 1-8:", " ".join(f"{e:.1e}" for e in errs[:8]))
    assert errs[-1] < 1e-12


def p15_lab_mingru_scan():
    rng = np.random.default_rng(1505)
    T, n = 1000, 16
    X = rng.normal(size=(T, n)); Wz = rng.normal(size=(n, n)) / 4; Wh = rng.normal(size=(n, n)) / 4
    z = 1 / (1 + np.exp(-(X @ Wz.T))); htil = X @ Wh.T              # gates depend on inputs only
    h = np.zeros(n); seq = []
    for t in range(T):
        h = (1 - z[t]) * h + z[t] * htil[t]; seq.append(h)
    A, Bc = 1 - z, z * htil                                        # h_t = a_t h_{t-1} + b_t, elementwise
    step, rounds = 1, 0
    while step < T:                                                # Hillis-Steele scan over affine maps
        A_new, B_new = A.copy(), Bc.copy()
        A_new[step:] = A[step:] * A[:-step]; B_new[step:] = A[step:] * Bc[:-step] + Bc[step:]
        A, Bc = A_new, B_new; step *= 2; rounds += 1
    print(f"E minGRU: parallel scan ({rounds} rounds) vs sequential loop ({T} steps), "
          f"max difference {np.abs(Bc - np.array(seq)).max():.1e}")


for p15_lab in (p15_lab_rtrl_uoro, p15_lab_lyapunov, p15_lab_curse_of_memory, p15_lab_deer, p15_lab_mingru_scan):
    p15_lab()
```

## Interview questions with model answers

**"Why do vanilla RNNs struggle with long-range dependencies?"** The gradient from step $T$ to step $k$ is a product of $T-k$ Jacobians $D_tW_h$. If their norms are below one it vanishes exponentially; if the recurrent matrix has eigenvalues outside the unit circle it can explode. Clipping fixes explosion; vanishing needs architectural changes.

**"How does an LSTM help?"** Its cell state is updated additively, $c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t$, so the direct path has Jacobian $\mathrm{diag}(f_t)$ with no weight matrix or squashing derivative; with forget gates near one, gradients flow across many steps. It mitigates but does not eliminate decay, because gates and other paths still multiply.

**"LSTM versus GRU?"** The GRU couples forget and input gates into one update gate and has no separate cell state or output gate, giving about 25% fewer parameters; performance is usually similar.

**"Why do Transformers train faster than RNNs although attention is quadratic?"** With teacher forcing, all positions are computed in parallel as large matrix multiplications, while RNNs must run $T$ dependent small steps; for typical lengths the Transformer's wall-clock time is far lower.

**"Can you use a bidirectional RNN for text generation?"** Not directly: its states at position $t$ contain information about future tokens, which would leak the targets. Use it as an encoder, not as a causal decoder.

**"What is exposure bias?"** Training conditions on true prefixes while generation conditions on the model's own, possibly erroneous, prefixes, so errors can compound at test time.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Recurrent networks are less used than before, but their gradient analysis is still a favourite interview topic, and recurrent state-space models (Chapter 19) have made the questions current again.

**Q1 (math). "Derive the condition under which gradients explode or vanish in a vanilla RNN."** With $h_t=\phi(Wh_{t-1}+Ux_t)$, the gradient of a loss at time $T$ with respect to $h_t$ is multiplied by the Jacobian product $\prod_{s=t+1}^{T}\mathrm{diag}(\phi'(a_s))W$. For a linear RNN ($\phi$ the identity) the product is $W^{T-t}$, whose norm behaves like $\rho(W)^{T-t}$ asymptotically, where $\rho$ is the spectral radius: gradients vanish exponentially if $\rho<1$ and explode if $\rho>1$. With tanh, $\vert\phi'\vert\le1$, so a sufficient condition for vanishing is $\Vert W\Vert_2<1$ (Pascanu, Mikolov, and Bengio, 2013), and a necessary condition for exploding is $\Vert W\Vert_2>1$. Over 100 steps, a spectral radius of $0.9$ shrinks gradients by $0.9^{100}\approx2.7\times10^{-5}$ and $1.1$ amplifies them by about $1.4\times10^4$. Exploding gradients are handled by clipping; vanishing gradients require architectural changes, such as gating (Q2) or recurrences whose eigenvalues are kept near the unit circle (Chapter 19).

**Q2 (depth). "Why does the LSTM help with vanishing gradients, and why is the forget-gate bias initialized to one?"** The LSTM's cell state is updated additively: $c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t$. The Jacobian $\partial c_t/\partial c_{t-1}$ along this path is $\mathrm{diag}(f_t)$ (plus indirect terms through the gates), so gradients along the cell state are multiplied by the forget gate values, which the network can keep near one to carry information over long intervals: the "constant error carousel." There is no repeated multiplication by a weight matrix along this path. With the bias initialized at zero, $f_t=\sigma(\cdot)\approx0.5$ at the start of training, so the gradient through $k$ steps is scaled by about $0.5^k$, and long dependencies are hard to learn early. Initializing the forget bias to $1$ (Gers et al.; Jozefowicz et al., 2015, found it consistently helpful) gives $f\approx0.73$ at initialization and correspondingly slower decay, and larger values are used for tasks with very long dependencies. In the laboratory's randomly initialized LSTM, the gradient carried along the cell state over 50 steps has norm $4.5\times10^{-12}$ with forget bias $0$ and $1.6\times10^{-5}$ with bias $1$, seven orders of magnitude larger. The GRU's update gate plays the same role with interpolation $h_t=(1-z_t)h_{t-1}+z_t\tilde h_t$.

**Q3 (math). "How many parameters does an LSTM layer with input size $x$ and hidden size $h$ have? And a GRU?"** An LSTM has four gates (input, forget, output, candidate), each with an input matrix $h\times x$, a recurrent matrix $h\times h$, and a bias $h$, so $4(hx+h^2+h)$ parameters. For $x=h=512$, this is $4(262{,}144+262{,}144+512)=2{,}099{,}200$. A GRU has three blocks (update, reset, candidate), so $3(hx+h^2+h)$, three quarters of the LSTM. PyTorch's implementation stores two bias vectors per gate ($b_{ih}$ and $b_{hh}$), so its reported count is $4(hx+h^2+2h)$ for an LSTM, $2{,}101{,}248$ in this example; this is a common source of off-by-a-little answers. The compute per time step is about two FLOPs per weight, and because the recurrent matrix multiplication cannot be batched across time, an RNN's throughput is limited by the sequential dependence, not by its FLOP count.

**Q4 (depth). "What is truncated backpropagation through time, and what does it bias?"** Full BPTT stores activations for the whole sequence and backpropagates through all of it, which costs memory linear in the sequence length. Truncated BPTT splits a long sequence into chunks of $k$ steps, carries the hidden state forward across chunks (detached from the graph), and backpropagates only within each chunk. The forward computation still sees the entire history through the carried state, but the gradient ignores dependencies longer than $k$ steps, so the model is not trained to store information for longer than the truncation length, even though it could represent it. The gradient estimator is biased towards short-term dependencies. Choosing $k$ is a trade-off between memory and the dependency length one wants to learn; the same issue arises in streaming state-space models and in reinforcement learning with recurrent policies.

**Q5 (depth). "Why did attention first appear in sequence-to-sequence RNNs?"** In the original encoder–decoder model (Sutskever et al., 2014), the encoder compressed the whole source sentence into its final hidden state, a fixed-size vector, from which the decoder generated the translation. Translation quality degraded with sentence length because of this bottleneck. Bahdanau, Cho, and Bengio (2015) let the decoder compute, at each step, a weighted average of all encoder states, with weights from a learned compatibility function between the decoder state and each encoder state. This removed the bottleneck, gave soft alignments between source and target words, and made long sentences tractable. The Transformer then dropped the recurrence and used attention for both encoding and decoding. The historical point is useful in interviews because it explains attention as a solution to a specific information bottleneck, not as an arbitrary design.

**Q6 (debugging). "You batch variable-length sequences with padding, and the model's predictions change when you add more padding. Why?"** If the RNN runs over the padding steps, its final hidden state is the state after processing padding tokens, which differs from the state at the true end of the sequence; for a bidirectional RNN, the backward direction starts on padding. Pooling over time that includes padded positions also changes the result. The fixes are packed sequences (`pack_padded_sequence` in PyTorch), which stop each sequence's recurrence at its length; gathering the hidden state at the last real position; and masking padded positions in pooling and in the loss. The same class of bug exists in Transformers when the attention mask does not exclude padding keys, and in batched generation when left padding is not handled consistently with position indices.

**Q7 (depth). "Compare the inference cost of an RNN and a Transformer for generating a long sequence."** An RNN keeps a fixed-size state, so each new token costs $O(h^2)$ compute and $O(h)$ memory regardless of how many tokens came before. A Transformer decoder attends to all previous tokens, so the $t$-th token costs $O(td)$ compute for attention and requires a KV cache of size $O(Ltd)$ that grows linearly with the sequence (Chapter 44); generating $n$ tokens costs $O(n^2d)$ attention compute in total. In return, a Transformer trains in parallel over positions and has direct access to every past token, while the RNN must compress the past into its state, which limits exact recall of long sequences. This trade-off is the motivation for linear-attention and state-space models, which train in parallel like Transformers and generate with constant state like RNNs, and for hybrids that interleave a few attention layers with recurrent ones (Chapter 19).

**Q8 (depth). "How do you apply dropout to an RNN without destroying its memory?"** Sampling a new dropout mask on the recurrent connections at every time step injects noise that accumulates over the sequence and erases the information the recurrence is meant to carry. Two approaches work. Variational dropout (Gal and Ghahramani, 2016) samples one mask per sequence and reuses it at every time step, for inputs, outputs, and recurrent connections. Weight dropout, used in AWD-LSTM (Merity et al., 2018), applies DropConnect to the recurrent weight matrix once per forward pass, so the same perturbed weights are used across time and the optimized cuDNN kernels can still be used. Dropout on the non-recurrent connections between layers is safe with standard per-step masks (Zaremba et al., 2014). These details mattered for the state of the art in LSTM language modelling around 2017 to 2018.

**Q9 (depth). "Why initialize recurrent weights orthogonally?"** An orthogonal matrix has all singular values equal to one, so in a linear recurrence it preserves norms exactly: gradients neither explode nor vanish through the matrix itself. With tanh, $\vert\phi'\vert\le1$ still shrinks the signal, but the orthogonal start avoids the exponential behaviour of Q1 at initialization. Identity initialization with ReLU recurrences (the "IRNN," Le et al., 2015) is a related trick. Unitary and orthogonal RNNs constrain the recurrent matrix to stay orthogonal throughout training, through parametrizations such as products of Householder reflections or the exponential of a skew-symmetric matrix, guaranteeing stable gradients at the cost of expressiveness (they cannot forget). Modern state-space models choose eigenvalues near, but inside, the unit circle, combining long memory with the ability to decay.

```python
# Checks for the interview answers of this section.
import numpy as np, torch
torch.manual_seed(0)

# Q1: gradient norm through a linear recurrence over 100 steps scales like rho^100.
rng = np.random.default_rng(0); Q, _ = np.linalg.qr(rng.standard_normal((32, 32)))
for rho in (0.9, 1.0, 1.1):
    W = torch.tensor(rho * Q, dtype=torch.float64); h0 = torch.randn(32, dtype=torch.float64, requires_grad=True); h = h0
    for _ in range(100): h = W @ h
    g = torch.autograd.grad(h.sum(), h0)[0]
    print(f"Q1 rho={rho}: |dL/dh0| / |dL/dh100| = {g.norm().item() / np.sqrt(32):.3e}   rho^100 = {rho ** 100:.3e}")

# Q2: gradient carried along the LSTM cell state over 50 steps, forget bias 0 vs 1.
def cell_grad(bias, T=50):
    torch.manual_seed(0); lstm = torch.nn.LSTM(16, 16)
    with torch.no_grad():
        lstm.bias_ih_l0.zero_(); lstm.bias_hh_l0.zero_(); lstm.bias_ih_l0[16:32] = bias   # gate order: i, f, g, o
    x = torch.randn(T, 1, 16); c0 = torch.zeros(1, 1, 16, requires_grad=True); h0 = torch.zeros(1, 1, 16)
    _, (_, cT) = lstm(x, (h0, c0)); return torch.autograd.grad(cT.sum(), c0)[0].norm().item()
print("Q2 |dc_T/dc_0| over 50 steps, forget bias 0 vs 1:", f"{cell_grad(0.0):.2e}", f"{cell_grad(1.0):.2e}")
print("Q2 sigmoid(0), sigmoid(1):", 0.5, round(1 / (1 + np.exp(-1)), 3))

# Q3: parameter counts.
lstm = torch.nn.LSTM(512, 512); gru = torch.nn.GRU(512, 512)
print("Q3 LSTM params (PyTorch):", sum(p.numel() for p in lstm.parameters()), " formula 4(hx+h^2+2h):", 4 * (512 * 512 * 2 + 2 * 512), " single-bias formula:", 4 * (512 * 512 * 2 + 512))
print("Q3 GRU params (PyTorch):", sum(p.numel() for p in gru.parameters()), " formula 3(hx+h^2+2h):", 3 * (512 * 512 * 2 + 2 * 512))

# Q6: padding changes the final hidden state unless sequences are packed.
rnn = torch.nn.GRU(4, 8, batch_first=True); seq = torch.randn(1, 5, 4); padded = torch.cat([seq, torch.zeros(1, 3, 4)], 1)
_, h_true = rnn(seq); _, h_pad = rnn(padded)
packed = torch.nn.utils.rnn.pack_padded_sequence(padded, torch.tensor([5]), batch_first=True); _, h_pack = rnn(packed)
print("Q6 change from padding:", round((h_true - h_pad).abs().max().item(), 4), " with packing:", (h_true - h_pack).abs().max().item())

# Q9: orthogonal matrices preserve norms in a linear recurrence.
v = torch.randn(32, dtype=torch.float64); Wq = torch.tensor(Q); w = v.clone()
for _ in range(1000): w = Wq @ w
print("Q9 norm ratio after 1000 orthogonal steps:", (w.norm() / v.norm()).item())
```


### Worked chains on recurrent learning theory

**Q10 (math). "How would you train an RNN online, without storing the sequence?"** RTRL carries the sensitivity $S_t=\partial h_t/\partial\theta$ forward, $S_t=D_t(W_hS_{t-1}+\partial a_t/\partial\theta)$, and gives exact gradients immediately (equal to BPTT's to $2\times10^{-16}$ in the laboratory) but costs $O(n^4)$ per step for a dense $n$-unit network. UORO replaces $S_t$ by an unbiased rank-one estimate built with random signs, at forward-pass cost but with large variance (single-estimate relative error 3.5 in the laboratory). For element-wise recurrences, exact RTRL is cheap because each unit's sensitivity is a scalar recursion, which is why recent online-learning work uses LRU-style layers. Truncated BPTT is the biased, low-variance alternative; the choice depends on whether long dependencies must be learned online.

**Q11 (depth). "Your RNN's gradients neither vanish nor explode, yet training of long memories is unstable. Explain."** The curse of memory: for $h_t=\lambda h_{t-1}+x_t$, the output's sensitivity to $\lambda$ has second moment $(1+\lambda^2)/(1-\lambda^2)^3$, which explodes as $\lambda\to1$ although every Jacobian product is below one. Long-memory units therefore sit in very sharp regions of the loss, and one learning rate cannot suit both short and long memories. Normalise inputs by $\sqrt{1-\lambda^2}$ and reparameterise $\lambda=\exp(-\exp(\nu))$; in the laboratory the sensitivity falls from $2.4\times10^8$ to 0.26 at $\lambda=0.999$. These fixes need element-wise recurrences, and adaptive optimisers help further.

**Q12 (depth). "What is a Lyapunov exponent, and what does it say about RNN training?"** It is the asymptotic growth rate per step of a perturbation along the trajectory. Negative means contracting dynamics, forgetting and vanishing gradients; positive means chaos and exploding gradients. Random tanh networks cross from one to the other near gain $g=1$ (the laboratory measures $-0.026$ at 0.9 and $+0.055$ at 1.5). Trainable memory lives near zero, which is why orthogonal or identity-like initialisation and gates that start near one help. Echo-state networks deliberately sit on the stable side and train only a readout.

**Q13 (math). "Can a nonlinear RNN be trained in parallel over the sequence?"** Yes, by treating the trajectory as the solution of $h_t-f(h_{t-1},x_t)=0$ and applying Newton's method (DEER): each iteration is a linear recurrence with Jacobian coefficients, solvable by an associative scan in logarithmic depth. It converges quadratically near the solution and is exact after at most $T$ iterations, because step $t$ is exact after $t$ iterations; in the laboratory six iterations reach machine precision for 256 steps. The costs are cubic scans over dense Jacobians and possible divergence for chaotic dynamics, which ELK addresses with quasi-Newton approximations and Kalman-smoother damping.

**Q14 (depth). "minGRU trains like a Transformer and runs like an RNN. What did it give up?"** State dependence in the gates and candidate. With gates computed from $x_t$ only, $h_t=(1-z_t)\odot h_{t-1}+z_t\odot\tilde h_t$ is a linear recurrence with input-dependent coefficients in $(0,1)$, so it parallelises by a scan, but its transitions have nonnegative eigenvalues, so a layer cannot track parity or compose permutations, which a GRU with state-dependent gates can. The trade-off is the parallelism trade-off: expressive state tracking needs nonlinearity in the state, which makes computation sequential, unless the recurrence admits negative eigenvalues while staying linear (delta-rule and Householder-product layers).

**Q15 (breadth). "Are RNNs more or less expressive than Transformers?"** It depends on precision and depth. With unbounded precision, RNNs are Turing complete (Siegelmann and Sontag); with finite precision they are finite automata, but a single nonlinear layer can implement any finite automaton, including state tracking that fixed-depth log-precision Transformers cannot do under $\mathsf{TC}^0\ne\mathsf{NC}^1$. Transformers, on the other hand, can retrieve any earlier token exactly with a cache that grows with the input, which a fixed-size RNN state cannot (the copying lower bound in Chapter 19). Neither dominates: RNNs win state tracking, Transformers win recall, and hybrid architectures combine them.

## Exercises

**Exercise 15.1.** Count the parameters of a single-layer LSTM with input size 256 and hidden size 512, and of a GRU of the same sizes (PyTorch layout with two bias vectors per gate).

*Solution.* LSTM: $4\cdot(512\cdot256+512\cdot512+2\cdot512)=4\cdot(131{,}072+262{,}144+1{,}024)=1{,}576{,}960$. GRU: three blocks, $1{,}182{,}720$.

**Exercise 15.2.** A linear RNN $h_t=Wh_{t-1}$ has $W=\mathrm{diag}(0.9,1.1)$. By what factor does the gradient of each component shrink or grow over 50 steps?

*Solution.* $0.9^{50}\approx0.0052$ and $1.1^{50}\approx117$: one direction vanishes, the other explodes.

**Exercise 15.3.** Show that with the forget gate fixed at 1 and the input gate at 0, the LSTM cell state is constant and its gradient passes through unchanged.

*Solution.* $c_t=c_{t-1}$, so $\partial c_t/\partial c_{t-1}=I$ along the direct path.

**Exercise 15.4.** You train a sentiment classifier on padded batches and use `output[:, -1]` as the sequence representation. Accuracy is much worse on short reviews. Why?

*Solution.* For short sequences the last position is padding, so the representation is the state after processing many padding steps, which washes out the review's content. Use the state at each sequence's true length, or pack the sequences.

**Exercise 15.5.** Compare per-token inference memory for an LSTM with hidden size 4,096 and a Transformer layer with width 4,096 at context length 32,768, both in 16-bit precision.

*Solution.* The LSTM keeps $h$ and $c$: $2\cdot4096\cdot2$ bytes $=16$ KiB per layer. The Transformer layer's KV cache stores keys and values for all positions: $2\cdot32768\cdot4096\cdot2$ bytes $=512$ MiB per layer per sequence (less with grouped-query attention, Chapter 18).


**Exercise 15.6.** Show that $\mathbb{E}[(\mathrm{d}_\lambda h_t)^2]=(1+\lambda^2)/(1-\lambda^2)^3$ for $h_t=\lambda h_{t-1}+x_t$ with white unit-variance input.

*Solution.* $\mathrm{d}_\lambda h_t=\sum_{k\ge1}k\lambda^{k-1}x_{t-k}$, so the second moment is $\sum_kk^2\rho^{k-1}$ with $\rho=\lambda^2$. Since $\sum_kk^2\rho^{k-1}=(1+\rho)/(1-\rho)^3$, the result follows.

**Exercise 15.7.** RTRL for a dense RNN with 256 units: how many sensitivity entries are stored and how many multiply-adds does one update take, roughly?

*Solution.* With $P\approx n^2=65{,}536$ recurrent weights, $S_t$ has $nP\approx1.7\times10^7$ entries, and $W_hS_{t-1}$ costs $n\cdot nP\approx4.3\times10^9$ multiply-adds per step, against $n^2\approx6.6\times10^4$ for the forward step.

**Exercise 15.8.** Prove that DEER's $i$-th iterate is exact at steps $1,\ldots,i$.

*Solution.* Step 1 depends only on $h_0$, which is known, so the linearisation of $f(h_0,x_1)$ at any point evaluated at $h_0$ returns $f(h_0,x_1)$ exactly after one iteration. If steps $1,\ldots,i-1$ are exact after iteration $i-1$, the linearisation for step $i$ at iteration $i$ is taken at the exact $h_{i-1}$ and evaluated there, so it returns $f(h_{i-1},x_i)$ exactly.

**Exercise 15.9.** A diagonal unit has $\lambda=\exp(-\exp(\nu))$. Find $\mathrm{d}\lambda/\mathrm{d}\nu$ and its behaviour as $\lambda\to1$.

*Solution.* $\mathrm{d}\lambda/\mathrm{d}\nu=-\exp(\nu)\lambda=\lambda\ln\lambda$, which tends to zero like $-(1-\lambda)$: equal steps in $\nu$ move $\lambda$ less and less near the unit circle, compensating the growing sensitivity.

## Fundamentals and follow-up

### Recurrent state and sensitivity

**Fundamentals.** Let $h_0=0$ and $h_t=0.5h_{t-1}+x_t$. Compute $h_2$ for $x_1=2$ and $x_2=1$.

**Follow-up.** For the same recurrence, find how $h_T$ changes when $x_1$ increases by $\delta$, with later inputs held fixed.

### Worked solutions

**Fundamentals.** The first state is 2. The second is $0.5\cdot2+1=2$. Half of the first input's contribution remains at the second step.

**Follow-up.** At time one the state difference is $\delta$. Each later update multiplies that difference by $0.5$ because the equal new inputs cancel under subtraction. After $T-1$ such multiplications, the difference is $0.5^{T-1}\delta$. The derivative with respect to the first input is therefore $0.5^{T-1}$.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Deep Learning (Fall 2026)](source:C02). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

*Dive into Deep Learning*, chapters on recurrent networks and modern RNNs ([B02](source:B02)), implements everything here; *Understanding Deep Learning* ([B01](source:B01)) and the MIT 6.7960 lectures ([B03](source:B03)) discuss sequence modelling in the context of Transformers. Primary sources: Elman (1990); Hochreiter and Schmidhuber (1997); Gers, Schmidhuber, and Cummins (2000); Cho et al. (2014); Bengio, Simard, and Frasconi (1994) and Pascanu, Mikolov, and Bengio (2013) on vanishing and exploding gradients; Sutskever, Vinyals, and Le (2014); Bahdanau, Cho, and Bengio (2015); Greff et al., "LSTM: a search space odyssey" (2017); Jozefowicz, Zaremba, and Sutskever (2015). For the theory sections: Williams and Zipser, "A learning algorithm for continually running fully recurrent neural networks" (1989); Tallec and Ollivier, "Unbiased online recurrent optimization" (2017); Zucchet et al., "Online learning of long-range dependencies" (2023); Sompolinsky, Crisanti and Sommers, "Chaos in random neural networks" (1988); Jaeger (2001) on echo-state networks; Zucchet and Orvieto, "Recurrent neural networks: vanishing and exploding gradients are not the end of the story" (2024); Orvieto et al., "Resurrecting recurrent neural networks for long sequences" (2023); Lim et al., "Parallelizing non-linear sequential models over the sequence length" (2024); Gonzalez et al., "Towards scalable and stable parallelization of nonlinear RNNs" (2024); Feng et al., "Were RNNs all we needed?" (2024); Siegelmann and Sontag, "On the computational power of neural nets" (1995); Weiss, Goldberg and Yahav (2018); Merrill and Sabharwal, "The parallelism tradeoff" (2023).
