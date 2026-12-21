# State-space models, linear recurrence, and continuous-time networks

Imagine a sensor whose reading is noisy. You can keep a running summary that gives a new reading some weight and carries forward part of the old summary. To remember both quick and slow changes, keep several such summaries whose old values fade at different rates. At any moment the device only needs to store those summaries. The full sequence matters because it shaped them.

A linear state-space model makes this idea precise. It tells us how the stored state evolves, how inputs enter it, and how to read an output from it. Its linear structure gives two ways to compute the same output. You can update the state as each input arrives. If the entire input sequence is already available, you can calculate how much each past input contributes at each delay.

## Linear state-space models

### Continuous time

A linear time-invariant state-space model maps an input signal $u(t)\in\mathbb{R}$ to an output $y(t)$ through a state $h(t)\in\mathbb{R}^N$:

```math
\dot h(t)=Ah(t)+Bu(t),\qquad y(t)=Ch(t)+Du(t),
```

with $A\in\mathbb{R}^{N\times N}$, $B\in\mathbb{R}^{N\times1}$, $C\in\mathbb{R}^{1\times N}$, and a scalar skip term $D$. The dot over $h$ denotes its time derivative. For a constant matrix $A$, $e^{At}$ is the matrix exponential. It is defined by the power series $I+At+(At)^2/2!+\cdots$, so its derivative is $Ae^{At}$. It also commutes with $A$, since each term is a power of $A$.

To solve the state equation, multiply the state by $e^{-At}$ and differentiate using the product rule:

```math
\frac{d}{dt}\bigl(e^{-At}h(t)\bigr)
=-Ae^{-At}h(t)+e^{-At}(Ah(t)+Bu(t))=e^{-At}Bu(t).
```

The two terms involving $h(t)$ cancel because $A$ commutes with the exponential. Assume the input is continuous or piecewise continuous so the right-hand side can be integrated. Integrating between 0 and $t$ gives $e^{-At}h(t)-h(0)=\int_0^t e^{-A\tau}Bu(\tau)\thinspace d\tau$. Multiplying by $e^{At}$ gives

```math
h(t)=e^{At}h(0)+\int_0^t e^{A(t-\tau)}Bu(\tau)\,d\tau.
```

The first term carries the initial state forward. Each input contribution at time $\tau$ gets carried forward by the exponential for the remaining time $t-\tau$.

To study what the system remembers from its initial state, set $u(t)=0$. If all eigenvalues of $A$ have negative real part, then $e^{At}h(0)$ tends to zero for every initial state. For a mode with eigenvalue $-\alpha+i\omega$, the exponential is $e^{-\alpha t}e^{i\omega t}$. The first factor gives the decaying amplitude. The second rotates through $\omega t$ radians, so a real oscillation with nonzero $\omega$ takes $2\pi/|\omega|$ time units per period. The amplitude drops by a factor $e$ in $1/\alpha$ time units.

**Stable modes can still produce a growing state for a while.** Take $`A=\begin{pmatrix}-1&8\cr 0&-1\end{pmatrix}`$ and $h(0)=(0,1)^\top$. Both eigenvalues are $-1$. The second coordinate solves $\dot h_2=-h_2$ and is $e^{-t}$. The first solves $\dot h_1+h_1=8e^{-t}$. Multiplying by $e^t$ makes its left side the derivative of $e^t h_1$, which therefore has constant derivative 8. Its initial value is zero, so $h_1=8te^{-t}$. At $t=1$, the state norm has grown from 1 to $\sqrt{65}/e\approx2.97$, although both coordinates eventually vanish. This is transient growth. The matrix is *nonnormal*, meaning $AA^\top\ne A^\top A$ in this real example. Its modes need not occupy perpendicular directions. A diagonal transition with negative real entries does not have this amplification under the Euclidean norm.

### Discretization

Sequences are discrete, so the system is sampled with step $\Delta$. Assuming the input is constant over each step (zero-order hold), integrating the solution from $t_{k-1}$ to $t_k=t_{k-1}+\Delta$ gives

```math
h_k=e^{A\Delta}h_{k-1}+\Big(\int_0^\Delta e^{A s}\thinspace ds\Big)Bu_k=\bar Ah_{k-1}+\bar Bu_k,
```

with

```math
\bar A=e^{A\Delta},\qquad\bar B=A^{-1}\big(e^{A\Delta}-I\big)B
```

when $A$ is invertible (the integral $\int_0^\Delta e^{As}ds=A^{-1}(e^{A\Delta}-I)$ follows by differentiating $A^{-1}e^{As}$). The integral formula works even when $A$ is singular. For a diagonal $A$, each state direction can be integrated separately. Its transition is $\bar a=e^{\lambda\Delta}$. Its input coefficient is $\bar b=b(e^{\lambda\Delta}-1)/\lambda$ for $\lambda\ne0$, and $\bar b=b\Delta$ for $\lambda=0$ because the integrand is then constant. For a very small nonzero $\lambda$, evaluate the numerator with an exponential-minus-one routine to avoid cancellation.

**Practice.** Let $A=-2$, $B=1$, and let the input be held at $3$ for a step of length $\Delta=1/2$. Find the next state from $h_0=1$, then give the result if $A=0$.

**Solution.** The decay factor is $e^{-1}$. The input coefficient is $(1-e^{-1})/2$, so $h_1=e^{-1}+3(1-e^{-1})/2=(3-e^{-1})/2$. For $A=0$ there is no decay. The derivative is the constant 3, so $h_1=1+3/2=5/2$.

**The bilinear, or Tustin, update.** Hold the input at $u$ over the step and approximate the state integral using the average of its initial and final derivatives. The equation is

```math
h_{\mathrm{next}}-h=\frac{\Delta}{2}
\left[(Ah+Bu)+(Ah_{\mathrm{next}}+Bu)\right].
```

Move the unknown state to the left. The two constant input terms add to $\Delta Bu$, giving

```math
(I-\tfrac{\Delta}{2}A)h_{\mathrm{next}}
=(I+\tfrac{\Delta}{2}A)h+\Delta Bu .
```

Solving this linear system gives the transition $\bar A=(I-\Delta A/2)^{-1}(I+\Delta A/2)$ and the input coefficient $\bar B=(I-\Delta A/2)^{-1}\Delta B$. For $A=-2$, $B=1$ and $\Delta=1/4$, the denominator is $1+1/4=1.25$. The transition is $0.75/1.25=0.6$ and the input coefficient is $0.25/1.25=0.2$. Under zero-order hold the corresponding values are $e^{-1/2}\approx0.60653$ and $(1-e^{-1/2})/2\approx0.19673$. Forward Euler instead uses $0.5$ and $0.25$ in this step. With a negative real scalar eigenvalue, both the exponential and Tustin transitions have magnitude less than one for every positive step.

For an exponential transition with a real decay rate $a<0$, the old value is multiplied by $e^{\Delta a}$. A small step leaves this factor close to one, while a large step brings it closer to zero. A selective model can therefore adjust how much old state it retains. Tustin behaves differently at very large steps. Its factor tends to $-1$ as $\Delta|a|$ increases, so the computed values can alternate and decay slowly even though the exact solution decays quickly.

### The recurrence-convolution duality

Unrolling the discrete recurrence from $h_0=0$:

```math
h_1=\bar Bu_1,\qquad h_2=\bar A\bar Bu_1+\bar Bu_2,\qquad\ldots,\qquad h_t=\sum_{k=0}^{t-1}\bar A^k\bar Bu_{t-k},
```

so

```math
y_t=Du_t+\sum_{k=0}^{t-1}\underbrace{C\bar A^k\bar B}_{K_k}u_{t-k}.
```

The output is a causal convolution of the input with the kernel $K=(C\bar B,\ C\bar A\bar B,\ C\bar A^2\bar B,\ldots)$. The same linear time-invariant system therefore has two computational forms. As a recurrence, it processes one input at a time with constant state and $O(N)$ (diagonal) work per step: ideal for autoregressive inference. As a convolution, it processes a whole training sequence of length $L$ at once by computing the kernel and convolving, in $O(L\log L)$ with the FFT: ideal for parallel training. This duality is the core idea of S4.

### Memory and HiPPO

The HiPPO framework (Gu et al., 2020) uses the state to store the coefficients of a polynomial fitted to a signal's history. A constant polynomial stores its running average. Higher-degree terms can describe a trend or curvature. For the scaled Legendre measure, each interval of history of the same length has the same weight. As time increases, the entire history is rescaled to fit in the same interval for the polynomial fit. This produces a linear differential equation whose coefficients depend on time. The derivation below shows how that rescaling produces a factor of $1/t$ and a lower-triangular matrix. S4 uses that matrix as the starting point for a time-invariant model.

### S4 and diagonal state spaces

A dense $N\times N$ transition is expensive: computing the kernel needs powers $\bar A^k$ for $k< L$, which costs $O(N^2L)$ or more. S4 (Gu, Goel, and Ré, 2022) parameterizes $A$ as normal plus low rank, which can be diagonalized stably, and computes the kernel through its generating function in $O((N+L)\log)$-type complexity via Cauchy kernels. Subsequent work (S4D, DSS) showed that a purely diagonal $A$ with complex eigenvalues, initialized from the HiPPO spectrum, performs nearly as well and is far simpler. With $A=\mathrm{diag}(\lambda_1,\ldots,\lambda_N)$, each state evolves independently, $h_{t,n}=\bar a_nh_{t-1,n}+\bar b_nu_t$, and the kernel is

```math
K_k=\sum_{n=1}^NC_n\bar a_n^k\bar b_n,
```

a sum of damped complex exponentials, computable as a Vandermonde product in $O(NL)$. An S4 layer applies $D$ independent such single-input single-output systems, one per channel, followed by a channel-mixing linear layer and nonlinearity, analogous to a depthwise convolution followed by a pointwise one.

### Numerical points

Eigenvalues must keep negative real parts, which is why they are parameterized through an exponential. Powers $\bar a^k$ for long sequences underflow harmlessly for fast modes but must be computed in a stable way for slow ones. Non-normal transition matrices can have transient growth even when stable (Chapter 1), one reason diagonal (normal) parameterizations are attractive. Long FFT convolutions should use float32 to avoid accumulated error.

## Linear recurrences and the parallel scan

### The affine scan

Many modern layers reduce to an elementwise linear recurrence with input-dependent coefficients,

```math
h_t=a_t\odot h_{t-1}+b_t,
```

where $a_t$ and $b_t$ are computed from the input at time $t$. This is no longer time-invariant, so the convolution form is lost, but it can still be computed in parallel. Represent step $t$ as the affine map $T_t(h)=a_th+b_t$. Composition of two such maps is again affine:

```math
T_2(T_1(h))=a_2(a_1h+b_1)+b_2=(a_2a_1)h+(a_2b_1+b_2).
```

Define the binary operator on pairs $(a_1,b_1)\bullet(a_2,b_2)=(a_2a_1,\ a_2b_1+b_2)$, meaning "apply step 1, then step 2". It is associative, since function composition is associative, which can also be checked directly: both groupings of three pairs give $(a_3a_2a_1,\ a_3a_2b_1+a_3b_2+b_3)$. For a particular prefix, let $(A_t,B_t)$ be its composed pair. It represents the map that sends $h_0$ to $A_th_0+B_t$. When $h_0=0$, the second entry alone is the state. With a nonzero initial state, keeping both matters. In ordinary prefix sums, the initial identity is 0. For the affine scan, the identity is $(1,0)$ because that pair returns the state unchanged. Any associative prefix computation can be performed by a parallel scan (Blelloch, 1990) in $O(L)$ total work and $O(\log L)$ sequential depth: combine adjacent pairs in a tree, then propagate prefixes back down. The laboratory uses a simpler algorithm. It doubles the prefix length in each round and updates all positions, costing $O(L\log L)$ work. Both methods have logarithmic depth. On GPUs, a work-efficient implementation can compute partial prefixes within blocks and combine them across blocks.

**Gradients through the recurrence.** For the scalar case, $\partial h_T/\partial h_t=\prod_{s=t+1}^Ta_s$. Gradients therefore vanish or explode according to products of the gates, just as in RNNs (Chapter 15), but with no weight matrix and no squashing nonlinearity inside the recurrence; with $a_s\in(0,1)$ close to 1, information and gradients persist over long ranges. The backward pass is itself a linear recurrence running backward in time, so it is also computed by a scan.

### Selective state-space models: Mamba

A time-invariant SSM applies the same dynamics to every input, so it cannot decide, based on content, what to remember or forget: it cannot ignore filler tokens, or reset at a document boundary, or copy a specific earlier token on request. Mamba (Gu and Dao, 2023) makes the discretization step and the input and output projections functions of the current input:

```math
\Delta_t=\mathrm{softplus}(W_\Delta x_t+b_\Delta),\qquad B_t=W_Bx_t,\qquad C_t=W_Cx_t,
```

```math
\bar A_t=\exp(\Delta_tA),\qquad\bar B_t=\Delta_tB_t\ \ \text{(a simplified Euler-style discretization)},\qquad h_t=\bar A_t\odot h_{t-1}+\bar B_tx_t,\qquad y_t=C_th_t.
```

For a real diagonal entry $a<0$, the old value is multiplied by $e^{a\Delta_t}$. As $\Delta_t$ grows, that factor shrinks toward zero. For small $\Delta_t$, it stays near one and the simplified input multiplier $\Delta_t B_t$ shrinks toward zero when $B_t$ is held fixed. This is how the step size can act as a forget gate. The coefficient on the input is a separate choice. Exact zero-order hold would inject $(e^{a\Delta_t}-1)B_tx_t/a$. The released reference scan uses the exponential transition and the simplified injection $\Delta_t B_tx_t$. For $a=-2$ and $\Delta_t=1$, the respective input multipliers are $(1-e^{-2})B_t/2\approx0.432B_t$ and $B_t$. Their leading terms agree for small $\Delta_t$. [Mamba paper](https://arxiv.org/abs/2312.00752) and [reference selective scan](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/selective_scan_interface.py#L1304).

Once the token-dependent coefficients are computed, each state update is still an affine map of the previous state. Its parameters vary with time, so one fixed convolution kernel cannot represent the whole layer. The hardware-aware scan computes state updates in tiles to avoid writing every expanded state to off-chip memory. For width $D$ and $N$ state coordinates per channel, that full intermediate would have $DN$ values per token. The backward pass can recompute intermediate states instead of saving them all.

A Mamba block contains an input projection that expands the width, a short causal depthwise convolution (giving local context), the selective SSM, a multiplicative gate from a parallel branch (SiLU), and an output projection; the blocks are stacked with residual connections and normalization like Transformer blocks, with no separate MLP.

**State-space duality.** Mamba-2 (Dao and Gu, 2024) showed that when $\bar A_t$ is a scalar times the identity, the selective SSM's input-output map is multiplication by a lower-triangular semiseparable matrix,

```math
y=Mx,\qquad M_{ij}=C_i^\top\Big(\prod_{k=j+1}^{i}a_k\Big)B_j\quad(j\le i),
```

which is the same as masked linear attention with queries $C$, keys $B$, and a decaying causal mask. The model can then be computed either as a recurrence or, in chunks, with matrix multiplications that use tensor cores, combining intra-chunk "attention-like" computation with inter-chunk recurrence. This duality connects SSMs and attention precisely.

### Linear attention

Softmax attention computes $y_i=\sum_{j\le i}\frac{\exp(q_i^\top k_j)}{\sum_{j'\le i}\exp(q_i^\top k_{j'})}v_j$. Replacing the exponential with a product of feature maps, $\mathrm{sim}(q,k)=\phi(q)^\top\phi(k)$, gives

```math
y_i=\frac{\phi(q_i)^\top\sum_{j\le i}\phi(k_j)v_j^\top}{\phi(q_i)^\top\sum_{j\le i}\phi(k_j)}=\frac{\phi(q_i)^\top S_i}{\phi(q_i)^\top z_i},\qquad S_i=S_{i-1}+\phi(k_i)v_i^\top,\quad z_i=z_{i-1}+\phi(k_i).
```

For causal attention, each query uses the prefix sums for its own position. With $d_\phi$ features per key and value width $d_v$, the numerator state $S_i$ has shape $d_\phi\times d_v$, while the denominator state $z_i$ has $d_\phi$ elements. Each grows by an update of fixed size. This gives linear total work in sequence length for fixed feature and value dimensions and constant-size persistent state for decoding. The normalized form assumes a nonzero denominator. A feature map with positive dot products gives positive mass on every nonempty prefix. An implementation with padding needs a convention for an empty prefix.

As a simple test, let the feature map be the identity, the query be $(1,1)^\top$, the two keys be $(1,0)^\top$ and $(1,1)^\top$, and the scalar values be $3$ and $6$. The query-key weights before normalization are 1 and 2, so the result is $(3+12)/(1+2)=5$. The states are $S=(9,6)^\top$ and $z=(2,1)^\top$, giving the same ratio $15/3$. When different keys have overlapping feature directions, they can interfere in that fixed state. Decay, such as $S_i=\gamma S_{i-1}+\phi(k_i)v_i^\top$, lets newer writes receive more weight. If you normalize the decayed weighted sum, apply the same decay to $z_i$.

A delta-rule write uses the error in the value already returned by the state. In the $d_\phi\times d_v$ layout above it adds $\beta_i\phi(k_i)\big(v_i-S_{i-1}^\top\phi(k_i)\big)^\top$. The outer product has the same shape as $S_i$. The regression section below uses the transposed storage layout and derives the same update.

### Griffin and gated linear recurrent units

Griffin (De et al., 2024) combines a gated linear recurrence with local (sliding-window) attention. Its real-gated linear recurrent unit (RG-LRU) is, per channel,

```math
r_t=\sigma(W_rx_t),\qquad i_t=\sigma(W_ix_t),\qquad a_t=a^{c\thinspace r_t},\qquad h_t=a_t\odot h_{t-1}+\sqrt{1-a_t^2}\odot(i_t\odot x_t),
```

with a learned $a\in(0,1)$ parameterized through a sigmoid and a constant $c=8$. The recurrence gate $r_t$ controls how much the state decays, and the factor $\sqrt{1-a_t^2}$ normalizes the input so that, for unit-variance inputs, the state's variance stays bounded whatever $a_t$ is: if $h_{t-1}$ has variance 1 and the input term has variance 1, the new variance is $a_t^2+(1-a_t^2)=1$. Hawk uses only recurrent blocks; Griffin interleaves them with local attention layers that provide exact access to recent tokens. Recurrent layers keep a fixed state; local attention keeps a cache bounded by the window size, so total inference memory is constant in sequence length.

### What fixed state cannot do

A fixed-size state must compress the history, so purely recurrent models struggle with tasks requiring exact recall of arbitrary earlier content: copying a long string, retrieving the value associated with a key seen thousands of tokens ago (associative recall), or answering questions about a long document. Jelassi et al. (2024) proved that copying a string of length $L$ requires state size growing with $L$, which Transformers satisfy through their cache and fixed-state models cannot; empirically, SSMs lag Transformers on in-context retrieval and few-shot tasks at equal size. Hybrids that interleave a few attention layers with many recurrent layers recover most of the retrieval ability while keeping most of the efficiency (Jamba, Zamba, Griffin, and others). Extrapolation beyond the training length is not automatic either: a recurrence can run on any length, but its learned dynamics may not generalize to state statistics never seen in training.

## Sequence layers as test-time regression: the delta rule, TTT, Titans and xLSTM

The recurrent layers of this chapter and the attention of Chapter 16 can be described in one framework: a layer *memorizes* the key-value pairs it has seen by fitting a regression from keys to values, and *retrieves* by evaluating that regression at a query (Wang, Shi and Fox, 2025). The framework makes the differences between linear attention, the delta rule, gated variants, test-time-training layers and softmax attention a matter of three choices: which regression loss and weights, which function class, and which optimizer runs at test time. It is also the cleanest way to answer the interview question "why does DeltaNet recall better than linear attention?".

### Memorization as regression

Given keys $k_1,\ldots,k_t\in\mathbb{R}^{d_k}$ and values $v_1,\ldots,v_t\in\mathbb{R}^{d_v}$, an ideal linear memory is the matrix $S_t\in\mathbb{R}^{d_v\times d_k}$ that solves

```math
S_t=\arg\min_S\sum_{i\le t}\gamma_{t,i}\thinspace\tfrac12\Vert Sk_i-v_i\Vert^2,
```

for weights $\gamma_{t,i}\ge0$ that may favour recent pairs, and the layer outputs $y_t=S_tq_t$. Different layers are different approximations to this problem.

**The role of key covariance.** The derivative of the weighted loss is $\sum_i\gamma_{t,i}(Sk_i-v_i)k_i^\top$. Setting it to zero gives the normal equation $SG=C$ with

```math
G=\sum_i\gamma_{t,i}k_i k_i^\top,\qquad C=\sum_i\gamma_{t,i}v_i k_i^\top.
```

Here $G$ is a $d_k\times d_k$ matrix of uncentered key products and $C$ is $d_v\times d_k$. When the positively weighted keys span the key space, $G$ is invertible and $S=CG^{-1}$. If there are fewer independent keys than dimensions, $G$ is singular. The minimum-Frobenius-norm solution is $CG^+$, where $G^+$ takes the inverse on directions that have positive eigenvalues and sends zero-eigenvalue directions to zero. To see the freedom, work in an eigenbasis of $G$. On each positive-eigenvalue direction the normal equation fixes the corresponding column of $S$. On the null directions $C$ is zero because every positively weighted key is orthogonal to them. Setting the unconstrained columns to zero minimizes the squared norm.

The unnormalized linear-attention memory stores $C$. With equally weighted orthonormal keys, $G$ acts as the identity on the span of those keys, so $C$ is already the minimum-norm fit. With correlated keys, querying $k_j$ returns $\sum_i\gamma_{t,i}v_i(k_i^\top k_j)$. Nonzero dot products with other keys introduce other values into that result. Decay changes the weights in the sum but still does not apply the covariance inverse.

**The delta rule is online gradient descent on the regression.** One gradient step of size $\beta_t$ on the current pair's loss $\frac12\Vert Sk_t-v_t\Vert^2$ gives

```math
S_t=S_{t-1}-\beta_t(S_{t-1}k_t-v_t)k_t^\top=S_{t-1}\big(I-\beta_tk_tk_t^\top\big)+\beta_tv_tk_t^\top.
```

Querying the updated memory at $k_t$ gives $S_t k_t=(1-\beta_t\Vert k_t\Vert_2^2)S_{t-1}k_t+\beta_t\Vert k_t\Vert_2^2v_t$. The write interpolates toward the new value when the product $\beta_t\Vert k_t\Vert_2^2$ lies between zero and one, and is exact when that product is one. This is DeltaNet (Schlag, Irie and Schmidhuber, 2021, who observed that linear Transformers are fast-weight programmers; Yang et al., 2024, who made it trainable in parallel). With unit-norm keys and $\beta_t=1$, the transition $I-k_tk_t^\top$ projects out the key direction and the memory returns exactly $v_t$ for $k_t$ immediately after the write.

**Gating and the delta rule are complementary.** The gated delta rule (Yang, Kautz and Hatamizadeh, 2025) adds a scalar decay $\alpha_t\in(0,1)$,

```math
S_t=\alpha_tS_{t-1}\big(I-\beta_tk_tk_t^\top\big)+\beta_tv_tk_t^\top,
```

so the model can clear its memory quickly when the context changes (gating) and overwrite individual associations precisely (delta rule). The authors report that Gated DeltaNet outperforms both Mamba-2 and DeltaNet and that hybrids with sliding-window attention improve further.

**Measured in the laboratory.** With 32-dimensional keys whose pairwise correlation is 0.5, storing 8 pairs gives a relative recall error of 1.23 for linear attention (the crosstalk exceeds the signal), 0.37 for one pass of the delta rule, 0.07 for three passes, and 0 for least squares. With 24 pairs the errors are 8.1, 0.85, 0.45 and 0. With 64 pairs in 32 dimensions, even least squares leaves an error of 0.53: no linear memory of this size can store more than $d_k$ arbitrary associations exactly, which is the formal version of "fixed state limits recall" above.

### Richer memories: TTT layers, Titans and xLSTM

**TTT layers** (Sun et al., 2024) take the framework literally: the hidden state is the weight $W$ of a model $f(\cdot\thinspace;W)$, and each token performs a gradient step on a self-supervised reconstruction loss $\ell(W;x_t)=\Vert f(\theta_Kx_t;W)-\theta_Vx_t\Vert^2$ with learned projections $\theta_K,\theta_V$, after which the output is $f(\theta_Qx_t;W_t)$. With a linear $f$ and one token per step, TTT-Linear is exactly the delta rule with $\beta=\eta$ (the laboratory verifies the identity). TTT-MLP uses a two-layer network as the memory, a nonlinear regression with more capacity per state parameter. Mini-batch TTT takes one gradient step per block of tokens so that the computation inside a block is parallel.

**Titans** (Behrouz, Zhong and Mirrokni, 2025) uses an MLP memory $\mathcal{M}$ updated with momentum and forgetting:

```math
S_t=\eta_tS_{t-1}-\theta_t\nabla\ell(\mathcal{M}_{t-1};x_t),\qquad \mathcal{M}_t=(1-\alpha_t)\mathcal{M}_{t-1}+S_t,\qquad \ell(\mathcal{M};x_t)=\Vert\mathcal{M}(k_t)-v_t\Vert^2.
```

The gradient is the "surprise" of the current token, momentum carries surprise forward to the tokens that follow a surprising one, and $\alpha_t$ is a data-dependent weight decay that forgets. The neural memory is combined with attention over a window in three ways (memory as context, as a gate, or as a layer). The authors report better language modelling than Transformers and linear recurrent models at matched size and needle-in-a-haystack retrieval at contexts above 2 million tokens; these are the authors' measurements.

**xLSTM** (Beck et al., 2024) revisits the LSTM with exponential input gates, a normalizer state for stability, and in its mLSTM variant a matrix memory $C_t=f_tC_{t-1}+i_tv_tk_t^\top$ read out as $h_t=C_tq_t/\max(\vert n_t^\top q_t\vert,1)$ with $n_t=f_tn_{t-1}+i_tk_t$: gated linear attention with a normalizer, in the framework's terms. **RWKV-7** (Peng et al., 2025) uses a generalized delta rule with vector-valued decay and per-channel learning rates.

**Softmax attention is nonparametric regression.** With weights $\gamma_{t,i}\propto\exp(q^\top k_i)$ that depend on the query, the best constant prediction at $q$ is the weighted mean of the values, which is exactly attention's output: the Nadaraya-Watson kernel regression estimator with an exponential kernel. It stores every pair (the KV cache) and solves a fresh local regression per query, which is why it recalls exactly and why its memory grows with length.

### Expressivity: why the sign of the eigenvalues matters

State-space models and linear recurrences of fixed depth cannot solve state-tracking problems such as composing permutations of five elements, a task complete for a circuit class believed to be larger than the one these layers compute (Merrill, Petty and Sabharwal, 2024). A sharper limitation applies to the common case of diagonal transitions with nonnegative eigenvalues, which includes Mamba's selective scan and gated linear attention: at finite precision such recurrences cannot even compute the parity of a bit string (Grazzi et al., 2025). The reason is visible in one dimension: a recurrence $h_t=a_th_{t-1}$ with $a_t\in[0,1]$ can only shrink a positive state, while parity requires flipping a sign at every 1. For a unit-norm key $k_t$, the delta-rule transition $I-\beta_tk_tk_t^\top$ leaves perpendicular directions unchanged and multiplies the key direction by $1-\beta_t$. The latter factor lies in $[0,1]$ when $\beta_t\in[0,1]$. At $\beta_t=2$ the factor is $-1$, giving a Householder reflection, and products of reflections can represent sign changes and permutations. Grazzi et al. (2025) showed that extending the eigenvalue range to include negative values lets linear RNNs such as DeltaNet and Mamba solve parity and improves state-tracking tasks. The laboratory tracks the parity of 200 bits with a scalar recurrence whose transition is $-1$ for a 1 and $+1$ for a 0.

### Training in parallel: the chunkwise form

A recurrence evaluated token by token is slow on accelerators. For linear attention with decay $\gamma$, write the state as $S=\sum_s\gamma^{t-s}k_sv_s^\top$ (the transpose of the memory above, so that $y_t=S^\top q_t$), split the sequence into chunks of length $C$, and carry the state between chunks. For the chunk with queries $Q_c$, keys $K_c$ and values $V_c$ (rows indexed by $r=0,\ldots,C-1$), row $r$ of the output is an inter-chunk term from the carried state plus an intra-chunk term computed like masked attention,

```math
y_r=\gamma^{r+1}\thinspace S^\top q_r+\sum_{s\le r}\gamma^{r-s}\big(q_r^\top k_s\big)v_s,\qquad\text{that is}\qquad Y_c=\Gamma Q_cS+\big((Q_cK_c^\top)\odot D\big)V_c,
```

with $\Gamma=\mathrm{diag}(\gamma^{r+1})$ and $D_{rs}=\gamma^{r-s}$ for $s\le r$ and 0 otherwise, after which the state advances by $S\leftarrow\gamma^CS+\sum_s\gamma^{C-1-s}k_sv_s^\top$. The intra-chunk work is dense matrix multiplication on tensor cores, the inter-chunk recurrence has only $L/C$ steps, and the result equals the token-by-token recurrence (verified to $6\times10^{-6}$ in the laboratory). The delta rule needs more care because its transitions are matrices: products of the form $\prod_s(I-\beta_sk_sk_s^\top)$ are represented compactly with the WY representation of products of Householder-like matrices, which is how DeltaNet and Gated DeltaNet are trained at speed (Yang et al., 2024).

### Executable test-time regression checks

```python
# Test-time regression checks: the delta rule is one SGD step on a recall loss, linear attention
# suffers crosstalk with correlated keys, the delta rule approaches least squares, a TTT-Linear step
# equals a delta-rule step, negative eigenvalues let a linear recurrence track parity, and a
# chunkwise-parallel linear attention equals the recurrence.
import numpy as np, torch
torch.manual_seed(0); rng = np.random.default_rng(0)

# 1. Delta rule = gradient step on 1/2 ||S k - v||^2 with step size beta (S maps keys to values).
d_k, d_v = 16, 8
S = torch.randn(d_v, d_k, requires_grad=True); k = torch.randn(d_k); k = k / k.norm(); v = torch.randn(d_v); beta = 0.7
loss = 0.5 * ((S @ k - v) ** 2).sum(); (g,) = torch.autograd.grad(loss, S)
delta = S.detach() @ (torch.eye(d_k) - beta * torch.outer(k, k)) + beta * torch.outer(v, k)
assert torch.allclose(S.detach() - beta * g, delta, atol=1e-6); print("delta rule = one SGD step: ok")

# 2. Associative recall with n pairs and correlated keys: linear attention vs delta rule vs least squares.
def keys(n, d, corr):
    base = rng.normal(size=d); K = np.sqrt(corr) * base + np.sqrt(1 - corr) * rng.normal(size=(n, d))
    return K / np.linalg.norm(K, axis=1, keepdims=True)
def recall_error(n, d=32, corr=0.5, passes=1, beta=1.0):
    K = keys(n, d, corr); V = rng.normal(size=(n, d))
    S_lin = V.T @ K                                             # sum of v k^T
    S_del = np.zeros((d, d))
    for _ in range(passes):
        for kk, vv in zip(K, V): S_del = S_del + beta * np.outer(vv - S_del @ kk, kk)
    S_ls = np.linalg.lstsq(K, V, rcond=None)[0].T               # minimizes sum ||S k_i - v_i||^2
    err = lambda S: np.mean(np.sum((K @ S.T - V) ** 2, 1)) / np.mean(np.sum(V ** 2, 1))
    return err(S_lin), err(S_del), err(S_ls)
for n in (8, 24):
    lin, de, ls = recall_error(n); de3 = recall_error(n, passes=3)[1]
    print(f"n={n:2d} pairs, d=32, key correlation 0.5: relative recall error linear attention {lin:.3f}, "
          f"delta rule {de:.3f} (3 passes {de3:.3f}), least squares {ls:.3f}")
    assert de < lin
lin, de, ls = recall_error(64)
print(f"n=64 > d: linear {lin:.3f}, delta {de:.3f}, least squares {ls:.3f} (capacity exceeded)"); assert ls > 0.1

# 3. TTT-Linear with batch size 1, loss 1/2||W k - v||^2 and learning rate eta is the delta rule.
W = torch.randn(d_v, d_k, requires_grad=True); eta = 0.3
(gW,) = torch.autograd.grad(0.5 * ((W @ k - v) ** 2).sum(), W)
assert torch.allclose(W.detach() - eta * gW, W.detach() + eta * torch.outer(v - W.detach() @ k, k), atol=1e-6)
print("TTT-Linear step = delta-rule step: ok")

# 4. Parity: transitions with eigenvalues in [0, 1] cannot flip sign; a reflection (beta = 2) can.
x = rng.integers(0, 2, 200)
h = 1.0
for xi in x: h = (1 - 2 * xi) * h                           # eigenvalue -1 when the bit is 1
assert (h < 0) == (x.sum() % 2 == 1); print("parity of 200 bits tracked by a sign-flipping linear recurrence:", int(h < 0))
kk = np.array([1.0, 0.0]); H = np.eye(2) - 2 * np.outer(kk, kk)  # Householder: delta-rule transition with beta = 2
print("eigenvalues of I - beta k k^T for beta = 1, 2:", np.linalg.eigvalsh(np.eye(2) - np.outer(kk, kk)), np.linalg.eigvalsh(H))

# 5. Chunkwise-parallel causal linear attention (with a scalar decay gamma) equals the recurrence.
L, d, C, gamma = 64, 8, 16, 0.95
Q, Kt, V = (torch.randn(L, d) for _ in range(3))
S = torch.zeros(d, d); y_rec = []
for t in range(L): S = gamma * S + torch.outer(Kt[t], V[t]); y_rec.append(Q[t] @ S)
y_rec = torch.stack(y_rec)
y_chunk, S = [], torch.zeros(d, d)
idx = torch.arange(C).float(); D = torch.tril(gamma ** (idx[:, None] - idx[None, :]))   # intra-chunk decay mask
for c in range(0, L, C):
    q, kc, vc = Q[c:c + C], Kt[c:c + C], V[c:c + C]
    inter = (gamma ** (idx + 1))[:, None] * (q @ S)          # contribution of earlier chunks through the state
    intra = ((q @ kc.T) * D) @ vc                            # attention-like product inside the chunk
    y_chunk.append(inter + intra)
    S = gamma ** C * S + (kc * (gamma ** (C - 1 - idx))[:, None]).T @ vc
y_chunk = torch.cat(y_chunk)
assert torch.allclose(y_rec, y_chunk, atol=1e-4); print("chunkwise parallel form equals the recurrence: max error",
                                                         (y_rec - y_chunk).abs().max().item())

# 6. Titans-style memory: a gradient step with momentum and forgetting, on an MLP memory.
mem = torch.nn.Sequential(torch.nn.Linear(d_k, 32), torch.nn.SiLU(), torch.nn.Linear(32, d_v))
mom = [torch.zeros_like(p) for p in mem.parameters()]
Ks, Vs = torch.randn(40, d_k), torch.randn(40, d_v)
Ks = Ks / Ks.norm(dim=1, keepdim=True)
before = ((mem(Ks) - Vs) ** 2).sum(1).mean().item()
for epoch in range(40):
    for kt, vt in zip(Ks, Vs):
        grads = torch.autograd.grad(((mem(kt) - vt) ** 2).sum(), list(mem.parameters()))   # "surprise"
        with torch.no_grad():
            for p, m, g in zip(mem.parameters(), mom, grads):
                m.mul_(0.9).add_(g, alpha=-0.01)             # S_t = eta S_{t-1} - theta grad
                p.mul_(1 - 1e-3).add_(m)                     # M_t = (1 - alpha) M_{t-1} + S_t
after = ((mem(Ks) - Vs) ** 2).sum(1).mean().item()
print(f"MLP memory recall loss on 40 pairs: before {before:.3f}, after streaming updates {after:.3f}"); assert after < 0.5 * before
```

## HiPPO, derived

The HiPPO section above stated that the optimal online polynomial summary of a signal's history obeys a linear ODE with a specific matrix. The derivation for the scaled Legendre measure (LegS), which weights the whole history $[0,t]$ uniformly, takes a few lines and explains where the matrix comes from.

Let $g_n(u)=\sqrt{2n+1}\thinspace P_n(2u-1)$ be the Legendre polynomials shifted to $[0,1]$ and normalised so that $\int_0^1g_mg_n\thinspace du=\delta_{mn}$. The best degree-$`(N-1)`$ approximation of the history $f(s)$, $0\le s\le t$, in the uniform-weight least-squares sense has coefficients

```math
c_n(t)=\frac1t\int_0^tf(s)\thinspace g_n(s/t)\thinspace ds,\qquad f(s)\approx\sum_{n< N}c_n(t)\thinspace g_n(s/t).
```

Differentiating with respect to $t$ by the Leibniz rule gives three terms: $-c_n/t$ from the factor $1/t$, $f(t)g_n(1)/t$ from the upper limit, and $-t^{-2}\int_0^tf(s)\thinspace s\thinspace g_n'(s/t)\thinspace ds$ from the argument $s/t$. The Legendre identity $(1+x)P_n'(x)=nP_n(x)+\sum_{k< n}(2k+1)P_k(x)$, rewritten for the shifted, normalised polynomials, reads

```math
u\thinspace g_n'(u)=n\thinspace g_n(u)+\sum_{k< n}\sqrt{(2n+1)(2k+1)}\thinspace g_k(u),
```

so the third term equals $-\frac1t\big(nc_n+\sum_{k< n}\sqrt{(2n+1)(2k+1)}\thinspace c_k\big)$. With $g_n(1)=\sqrt{2n+1}$, collecting terms yields

```math
\frac{dc}{dt}=-\frac1tAc+\frac1tBf(t),\qquad A_{nk}=\begin{cases}\sqrt{(2n+1)(2k+1)},&n>k,\\ n+1,&n=k,\\ 0,&n< k,\end{cases}\qquad B_n=\sqrt{2n+1},
```

the HiPPO-LegS system. The matrix is lower triangular because a polynomial of degree $n$ differentiated and multiplied by $u$ involves only degrees up to $n$, and the $1/t$ factor makes the system time-varying: the summary rescales itself so that the whole history is always compressed into the same $N$ coefficients, which is why HiPPO memory has no fixed horizon. S4 drops the $1/t$ and uses $A$ as a time-invariant transition with a learned step; Gu et al. later showed ("How to train your HiPPO", 2023) that this time-invariant system also performs an online projection, onto an exponentially warped family of Legendre polynomials, so the structure keeps its memory interpretation. The laboratory checks the Legendre identity to $10^{-13}$, integrates the LegS ODE with the bilinear method for $N=32$ on a test signal, and finds coefficients within $4\times10^{-5}$ of the direct projection of the history, which reconstructs the signal with RMS error $3\times10^{-6}$.

## Discretisation revisited: from zero-order hold to exponential-trapezoidal

Mamba writes $\bar A_t=\exp(\Delta_tA)$ and $\bar B_t=\Delta_tB_t$. The second formula is not zero-order hold, whose input matrix for a diagonal entry $a$ is $(e^{\Delta a}-1)/a$ (equivalently $\Delta\thinspace(1-e^{-\Delta|a|})/(\Delta|a|)$ for $a<0$, which equals $\Delta$ only when $\Delta|a|$ is small). Lahoti et al. (2026, Mamba-3) placed both in one framework: solve the linear ODE exactly for the homogeneous part, which produces the factor $e^{\Delta A}$, and approximate only the input integral $\int_{t-1}^{t}e^{(t-s)A}B(s)x(s)\thinspace ds$. Approximating the integrand by its value at the right endpoint gives **exponential-Euler**, $h_t=e^{\Delta_tA_t}h_{t-1}+\Delta_tB_tx_t$, which is exactly Mamba-1 and Mamba-2's heuristic, now with a justification; its local error is $O(\Delta^2)$ and its global error $O(\Delta)$. Approximating it by a data-dependent convex combination of both endpoints gives **exponential-trapezoidal**,

```math
h_t=e^{\Delta_tA_t}h_{t-1}+(1-\lambda_t)\Delta_te^{\Delta_tA_t}B_{t-1}x_{t-1}+\lambda_t\Delta_tB_tx_t,
```

which is second-order accurate for $\lambda_t=\frac12$ and makes the update depend on two consecutive inputs, an implicit width-2 convolution on the SSM input. Mamba-3 uses it, with bias terms on $B$ and $C$, and reports that it can replace the short causal convolution that Mamba blocks previously needed. The laboratory integrates $\dot h=-2h+\sin3t$ to $t=2$: halving the step from 0.1 to 0.05 to 0.025 halves the error of zero-order hold and exponential-Euler (from about $1.3\times10^{-2}$ to $3\times10^{-3}$) but quarters that of exponential-trapezoidal ($1.9\times10^{-3}$, $4.7\times10^{-4}$, $1.2\times10^{-4}$). In a learned model the step $\Delta_t$ is a gate as much as a time step, so the accuracy argument is a motivation, not a guarantee of better language modelling; the paper's ablations are the evidence for that.

## State tracking beyond nonnegative eigenvalues

The expressivity section above showed that diagonal transitions with eigenvalues in $[0,1]$ cannot compute parity, and that the delta rule with $\beta\in(0,2]$ can, because its transition $I-\beta kk^\top$ has eigenvalue $1-\beta$, negative when $\beta>1$. Two further constructions extend this within parallel training.

**Products of Householder transitions.** DeltaProduct (Siems et al., 2025) takes $n_h$ delta-rule steps per token instead of one, which makes the per-token transition a product of $n_h$ generalised Householder matrices $\prod_j(I-\beta_jk_jk_j^\top)$: diagonal plus rank $n_h$. A product of reflections can represent rotations and permutations that a single rank-one update cannot, so the number of steps per token trades compute for state-tracking ability; the authors characterise the state-tracking ability in finite precision as a function of $n_h$ and report that DeltaProduct outperforms DeltaNet in state tracking and language modelling, with better length extrapolation.

**Complex states as data-dependent rotary embeddings.** Mamba-3 makes the state complex-valued: $h_t=a_te^{i\theta_t}h_{t-1}+B_tx_t$ with $a_t\in(0,1)$ and an input-dependent angle $\theta_t$. Unrolling, the contribution of input $s$ to the state at $t$ carries the phase $e^{i(\Theta_t-\Theta_s)}$ with cumulative angle $\Theta_t=\sum_{r\le t}\theta_r$, so the same outputs are produced by a *real-decay* recurrence whose $B_s$ and $C_t$ are multiplied by $e^{-i\Theta_s}$ and $e^{-i\Theta_t}$: a rotary position embedding whose angles are computed from the data. This "RoPE trick" lets the complex layer run on the same kernels as Mamba-2. Rotation is exactly what parity needs: with $\theta_t=\pi x_t$ for bits $x_t$, the state is $e^{i\pi\sum x}$, whose real part is $\pm1$ according to parity. The laboratory checks the equivalence of the complex recurrence and the rotated real recurrence to $3\times10^{-15}$ and computes the parity of 200 bits by rotation. Mamba-3 also replaces the outer-product state update by a multi-input, multi-output (MIMO) update that does more arithmetic per byte of state during the memory-bound decode, without enlarging the state. The authors report that, at 1.5 billion parameters, Mamba-3 improves average downstream accuracy by 0.6 points over Gated DeltaNet and its MIMO variant by a further 1.2 points, and that it matches Mamba-2's perplexity with half the state size.

## Hybrid architectures: why a few attention layers suffice

### Recall capacity per layer type

A linear-attention or SSM layer stores associations in a fixed state: a $d_k\times d_v$ matrix holds about $d_k$ well-separated key–value pairs before crosstalk dominates (the test-time regression section above). A full-attention layer keeps every key and value in its cache. This lets a query address an individual past token directly, though recovering its value accurately still depends on the scores and whether other keys contribute appreciable weight. In the language-model setting this difference shows up as *associative recall*, the ability to complete "Hakuna Matata means no worries … Hakuna Matata it means" from context: Arora et al. (2023) found that 82 percent of the perplexity gap between attention models and gated-convolution models of the time was explained by such recall, and that a 70-million-parameter attention model beat a 1.4-billion-parameter gated-convolution model on it. The laboratory stores $N$ random pairs in 64 dimensions: a linear-attention state ($64\times64=4{,}096$ numbers) recalls all 16 and 64 pairs, 69 percent of 256 and 7 percent of 1,024, while softmax attention over the cache recalls all of them at a memory cost that grows to 131,072 numbers.

A single attention layer gives the network a pathway with linear memory in context length and exact recall; the recurrent layers supply cheap sequence mixing, local structure and (with the constructions above) state tracking. This division of labour is why hybrids need only a small fraction of attention layers, and why that fraction sets the long-context memory: with a fraction $f$ of attention layers, the growing key–value cache is $f$ times that of an all-attention model of the same depth, while the recurrent states are constant in length.

### What 2024–2026 models chose

Jamba (2024) interleaves one attention layer per seven Mamba layers, with mixture-of-experts layers every other layer; its released configuration fits on a single 80 GB GPU, and it reports strong results up to 256K tokens. Samba (2024) alternates Mamba with sliding-window attention, so no layer has a growing cache, and reports good extrapolation from 4K training sequences to 256K with perfect passkey recall after fine-tuning. Waleffe et al. (2024) ran the cleanest controlled comparison: at 8 billion parameters and up to 3.5 trillion tokens, pure Mamba and Mamba-2 matched or exceeded a Transformer on many tasks but lagged on copying and in-context learning (5-shot MMLU, phonebook lookup), while a hybrid of 43 percent Mamba-2, 7 percent attention and 50 percent MLP layers beat the Transformer on all 12 standard tasks they evaluated (by 2.65 points on average) and was projected to generate tokens up to 8 times faster. Nemotron-H (2025) followed that recipe, with about 8 percent of layers self-attention evenly spread among Mamba-2 and feed-forward layers, and reports accuracy on par with or better than similarly sized Transformers at up to 3 times faster inference. MiniMax-01 (2025) places one softmax-attention block after every seven linear-attention ("lightning attention") blocks in an 80-layer, 456-billion-parameter MoE model, trained to 1 million tokens of context. Qwen3-Next (2025) repeats three Gated DeltaNet layers and one gated-attention layer, twelve times; Kimi Linear (2025) uses three Kimi Delta Attention layers (a gated delta rule with finer-grained gates) per MLA layer and reports outperforming full MLA attention with an identical training recipe while reducing KV cache by up to 75 percent and raising decoding throughput up to 6 times at 1 million tokens. The ratios therefore cluster around one attention layer in four to one in twelve. Bae et al. (2025) compared inter-layer (sequential) and intra-layer (parallel) hybridisation systematically and derived design recipes for each; the field has not settled which is better at frontier scale.

Hybrids can also be obtained from trained Transformers. Wang et al. (2024) distilled large Transformers into hybrids by reusing the attention layers' projection weights to initialise linear-RNN layers; keeping a quarter of the attention layers, the distilled model matched the original on chat benchmarks and outperformed open hybrid Mamba models trained from scratch on trillions of tokens.

## Between constant and linear memory: log-linear attention

A fixed-size state is the root of the recall limit; a full cache is the root of attention's cost. Log-linear attention (Guo et al., 2025) interpolates: during decoding it partitions the prefix into power-of-two segments following a Fenwick-tree scheme (the segment sizes follow the binary representation of the current position, sizes 512, 256, 128, 64, 32 and 8 for a prefix of 1,000 tokens) and keeps one linear-attention state per segment, so memory grows like $\log T$ and the query can weight recent and distant segments differently. The authors show that, with this growth function, the layer has a matrix-multiplication-rich parallel form with compute $O(T\log T)$, and they apply it to Mamba-2 and Gated DeltaNet. The laboratory checks that every prefix length below 65,536 is covered exactly by at most 16 such segments. Whether logarithmic memory closes enough of the recall gap to replace the attention layers of a hybrid is an open empirical question.

## Comparing sequence mixers

A sequence layer moves information between positions in one of several ways: recurrence (a state updated step by step), convolution (fixed local or global kernels), attention (content-dependent all-pairs mixing), state-space duality (structured implicit long kernels or selective scans), and continuous dynamics (ODE flows, below). The relevant costs are multidimensional.

| Mixer | Training compute, length $L$ | Training parallelism | Inference memory per sequence | Inference cost per token | Exact long-range recall |
|---|---|---|---|---|---|
| Softmax attention | $O(L^2d)$ | full | KV cache $O(Ld)$ | $O(Ld)$ | yes, within context |
| Sliding-window attention | $O(Lwd)$ | full | $O(wd)$ | $O(wd)$ | within window |
| Nonlinear RNN (LSTM) | $O(Ld^2)$ | none over time | $O(d)$ | $O(d^2)$ | weak |
| LTI SSM (S4) | $O(L\log L\cdot d)$ via FFT | full | $O(Nd)$ | $O(Nd)$ | weak |
| Selective SSM / linear attention | $O(LNd)$ via scan or chunks | logarithmic depth / chunked | $O(Nd)$ | $O(Nd)$ | limited by state size |

**Work out persistent state for a serving batch.** Four requests each have 32,768 cached tokens. An attention layer stores a key and a value for every token on each of eight KV heads. Each vector has 128 coordinates and each coordinate takes two bytes. Multiply the two tensors, four requests, 32,768 tokens, eight heads, 128 coordinates and two bytes to get 536,870,912 bytes, or 512 MiB for one layer. With a sliding window of 4,096 tokens, the same calculation gives 64 MiB if the cache holds only that window.

A recurrent layer with 1,024 channels, 16 state values per channel and four bytes per state value stores $4\cdot1{,}024\cdot16\cdot4=262{,}144$ bytes, or 0.25 MiB. Appending another token leaves that state size unchanged. These are persistent state budgets. They exclude model weights, any short convolution history, masking metadata and temporary buffers. During training, saving the expanded recurrent state for every position would multiply its size by the sequence length. A tiled scan can recompute some states during backward and reduce how much data it writes to memory. Optimized attention also uses tiling. It can reduce writes of the score matrix during training while keeping the KV storage required for a later cached decode.

Asymptotic counts are not the whole story on GPUs: attention's quadratic work runs on tensor cores at high utilization, while scans are memory-bound and harder to make fast, so for contexts of a few thousand tokens optimized attention is often faster in wall-clock time; SSMs win at long contexts and in inference memory. A decision framework for a design question: a streaming sensor with millisecond latency and unbounded duration favours a recurrent or SSM model with constant state; document question answering over 100,000 tokens with exact citations favours attention (or a hybrid with retrieval); a long audio or genomics sequence with mostly local structure and some long-range dependencies suits SSMs or hybrids.

## Neural ordinary differential equations

### From residual networks to ODEs

A residual block computes $h_{k+1}=h_k+f_\theta(h_k,t_k)$, which is one forward Euler step of size 1 for the ordinary differential equation

```math
\frac{dh}{dt}=f_\theta(h(t),t).
```

A neural ODE (Chen et al., 2018) takes this literally: it defines the hidden state as the solution of the ODE from $t_0$ to $t_1$, computed by a numerical solver, with a network $f_\theta$ as the vector field. Depth becomes continuous time, and the number of function evaluations is chosen by the solver to meet an error tolerance rather than fixed in advance.

**Existence and uniqueness.** If $f$ is continuous in $t$ and Lipschitz in $h$, with $\Vert f(h,t)-f(h',t)\Vert\le K\Vert h-h'\Vert$, the Picard-Lindelöf theorem guarantees a unique solution on an interval, and trajectories cannot cross. A consequence is that the flow map of an ODE is a homeomorphism: it can deform space but not tear or fold it, so a neural ODE in the input dimension cannot represent some simple functions, for example mapping $1\mapsto-1$ and $-1\mapsto1$ in one dimension, since the two trajectories would have to cross. Augmented neural ODEs append extra zero-initialized dimensions to escape this restriction (Dupont et al., 2019). Networks built from ReLU are Lipschitz; their vector fields satisfy the theorem's conditions.

### Numerical solvers

Forward Euler, $h_{n+1}=h_n+\Delta t\thinspace f(h_n,t_n)$, has local error $O(\Delta t^2)$ per step and global error $O(\Delta t)$ over a fixed interval, because $1/\Delta t$ steps each contribute $O(\Delta t^2)$. The explicit midpoint method first computes the slope $k_1=f(h_n,t_n)$. It estimates the halfway state as $h_n+\Delta t\thinspace k_1/2$. Evaluating the slope there gives $k_2=f(h_n+\Delta t\thinspace k_1/2,t_n+\Delta t/2)$. Use that slope across the whole step to get $h_{n+1}=h_n+\Delta t\thinspace k_2$. Under the usual smoothness and stability assumptions its global error is $O(\Delta t^2)$. Classical fourth-order Runge–Kutta uses four evaluations per step and has global error $O(\Delta t^4)$.

```math
k_1=f(h_n,t_n),\ k_2=f\big(h_n+\tfrac{\Delta t}{2}k_1,t_n+\tfrac{\Delta t}{2}\big),\ k_3=f\big(h_n+\tfrac{\Delta t}{2}k_2,t_n+\tfrac{\Delta t}{2}\big),\ k_4=f(h_n+\Delta t\thinspace k_3,t_n+\Delta t),
```

```math
h_{n+1}=h_n+\tfrac{\Delta t}{6}(k_1+2k_2+2k_3+k_4).
```

Adaptive solvers (Dormand-Prince, the default in many libraries) compute two estimates of different orders from shared evaluations, use their difference as an error estimate, and shrink or grow the step to keep it below a tolerance. The cost of a neural ODE is the number of function evaluations (NFE), which can grow during training as the learned dynamics become more complex. A useful experiment plots accuracy against NFE across tolerances.

**Stiffness.** Suppose a system contains both a fast decaying component and a slow one. Once the fast component has decayed, the slow component may be smooth enough to track with large steps. A large explicit step can still amplify errors in the fast component. For the scalar equation $\dot h=\lambda h$ with a real negative $\lambda$, forward Euler multiplies the current state by $1+\lambda\Delta t$. To make its magnitude shrink on each step, require $-1<1+\lambda\Delta t<1$, or $0< \Delta t<2/|\lambda|$. Backward Euler instead solves $h_{n+1}=h_n+\Delta t\thinspace\lambda h_{n+1}$, so it multiplies the state by $1/(1-\lambda\Delta t)$. This factor lies between zero and one for any positive step on this scalar problem. Stability still leaves the question of accuracy, and for nonlinear dynamics the backward step generally requires solving a nonlinear equation.

### Backpropagating through a solver: the adjoint method

There are two ways to differentiate. Discretize-then-optimize backpropagates through every operation of the solver: exact gradients of the computed solution, with memory proportional to the number of steps. Optimize-then-discretize derives a continuous-time equation for the gradient and solves it numerically: the adjoint method.

**Derive the adjoint with column gradients.** Let $h(t)$ have $d$ coordinates, let the parameter vector $\theta$ have $p$ coordinates, and let the loss depend only on the final state $h(t_1)$. Write $a(t)=\nabla_{h(t)}L$ as a column of length $d$. Define $J_h=\partial f/\partial h$, a $d$ by $d$ matrix whose rows give output derivatives, and $J_\theta=\partial f/\partial\theta$, a $d$ by $p$ matrix. Evaluate both along the solved trajectory.

A short forward step changes the state by $\Delta t\thinspace f$ to first order, so its state Jacobian is $I+\Delta t\thinspace J_h$ to first order. The chain rule sends a column gradient back through the transpose. Thus

```math
a(t)=a(t+\Delta t)+\Delta t\,J_h^\top a(t+\Delta t)+O(\Delta t^2).
```

Move the first term to the left, divide by the step length, and take the limit. This gives $\dot a(t)=-J_h^\top a(t)$ with terminal value $a(t_1)=\nabla_{h(t_1)} L$. On that same short step, changing the parameters changes the next state by $\Delta t\thinspace J_\theta\thinspace d\theta$ to first order. Its contribution to the parameter gradient is $\Delta t\thinspace J_\theta^\top a(t+\Delta t)$. Summing those contributions and taking the limit gives

```math
\nabla_\theta L=\int_{t_0}^{t_1}J_\theta^\top a(t)\,dt.
```

This formula assumes the initial state and terminal loss have no explicit parameter dependence. An explicitly parameterized initial state adds its Jacobian transposed times $a(t_0)$, and an explicitly parameterized terminal loss adds its direct gradient. In a backward-time solve, initialize the accumulated parameter gradient to zero at $t_1$ and integrate its derivative $-J_\theta^\top a$. The negative sign accounts for traversing the interval in reverse. Each transposed Jacobian times a vector is a reverse-mode derivative evaluation at one point on the trajectory. [Chen et al., Neural Ordinary Differential Equations, Section 2](https://proceedings.neurips.cc/paper_files/paper/2018/file/69386f6bb1dfed68692a24c8686939b9-Paper.pdf#page=2)

**Caveats.** "Constant memory" holds only if $h(t)$ can be reconstructed accurately by integrating backward, which fails for dissipative or stiff dynamics, where backward integration amplifies errors; the adjoint gradient is then the gradient of a different trajectory and can be inaccurate. Checkpointing the forward trajectory at a few points, or interpolated adjoints, restore accuracy at modest memory cost. The adjoint gradient approximates the gradient of the true ODE solution, while discretize-then-optimize gives the exact gradient of the computed numerical solution; with loose tolerances they can differ substantially. The adjoint method is the continuous analogue of backpropagation, and the same equations underlie sensitivity analysis in scientific computing and differentiable simulation (Chapter 56).

### Continuous normalizing flows

A continuous normalizing flow moves a random vector through an ODE and tracks how its density changes. Let $z(t)$ denote one trajectory in $d$ dimensions and $f(z,t)$ its velocity. Over a short step $\Delta t$, the position map is $z\mapsto z+\Delta t\thinspace f(z,t)$ to first order. Its derivative with respect to the starting position is $I+\Delta t\thinspace J+O(\Delta t^2)$, where $J=\partial f/\partial z$. The determinant in the volume change is $1+\Delta t\thinspace\mathrm{tr}(J)+O(\Delta t^2)$. In the determinant expansion, the diagonal contributes the sum of its first-order changes, and terms using off-diagonal entries need at least two such entries, so they contribute at order $\Delta t^2$ or higher.

Probability mass is conserved as a small volume moves. If the determinant is greater than one, the same mass occupies a larger volume and its density decreases. The log-density change is the negative log of the volume factor. Use $\log(1+x)=x+O(x^2)$, divide by $\Delta t$, and let the step shrink:

```math
\frac{d\log p(z(t))}{dt}=-\mathrm{tr}(J).
```

For example, the scalar ODE $\dot z=2z$ sends $z(0)$ to $e^{2t}z(0)$. A short segment stretches by that same factor, so its ending log-density is its initial log-density minus $2t$, just as the differential equation predicts. For a numerical solution the log-density is only as accurate as the solver and trace calculation.

Computing the trace by summing exact diagonal entries generally takes $d$ vector-Jacobian products. With independent random signs $\epsilon_i\in\lbrace-1,1\rbrace$, expand $\epsilon^\top J\epsilon$ into terms $\epsilon_iJ_{ij}\epsilon_j$. Cross terms average to zero, while each diagonal term averages to $J_{ii}$ because $\epsilon_i^2=1$. This gives the unbiased trace estimate used in FFJORD. A sample requires one vector-Jacobian product. More samples can reduce variance. Flow matching trains the velocity field by regression, without integrating trajectories during the training loss calculation.

### Neural CDEs, latent ODEs, and neural SDEs

An irregular time series contains observations at uneven times. A **latent ODE** first encodes those observations into a distribution over an unobserved starting state. Given a sampled start, it evolves the state with an ODE and decodes predictions at the requested times. The observation model and the initial-state distribution together make a generative model.

A **controlled differential equation**, or CDE, changes its state in response to an input path. Form a continuous path $X(t)$ by joining observations with line segments, for instance. If $X$ has $m$ coordinates and the state has $d$, the model returns a $d$ by $m$ matrix $F_\theta(h(t))$. Between observations, where $\dot X$ exists, the ordinary derivative is $\dot h(t)=F_\theta(h(t))\dot X(t)$. The shorthand $dh=F_\theta(h)\thinspace dX$ means that the rates of change of the input coordinates drive the state.

Suppose a sensor reads 3 at time 0, 7 at time 2 and 6 at time 5. Take $X(t)$ to contain time and the interpolated reading, and start with $h(0)=0$. With a constant matrix $F=(1/2,2)$, the hidden state changes by half the time increment plus twice the reading increment. On the first interval, $\Delta h=(1/2)\cdot2+2\cdot4=9$. On the second, $\Delta h=(1/2)\cdot3+2\cdot(-1)=-1/2$, so $h(5)=17/2$. This gives time a way to affect the state even when the reading stays flat. For a prediction at an intermediate time, straight-line interpolation between observations is available only if both endpoints have arrived.

A **stochastic differential equation**, or SDE, also drives the state with noise. In $dh=f(h,t)\thinspace dt+g(h,t)\thinspace dW_t$, $f$ gives the drift and $g$ scales the noise. Here $W_t$ is Brownian motion. Its increment across an interval of length $\Delta t$ is a centered Gaussian of variance $\Delta t$ in each independent coordinate. Different noise draws can therefore produce different trajectories from the same start.

### Regularizing the dynamics

The solver pays for each evaluation of $f$. Penalizing the kinetic energy $\int\Vert f(h(t),t)\Vert^2\thinspace dt$ discourages unnecessarily fast motion. With endpoints and time fixed, a straight path at constant speed minimizes this energy. Penalizing the squared Frobenius norm of the state Jacobian discourages very large state derivatives, which can make the field easier to integrate. These penalties carry their own computational cost. Compare prediction error and solver evaluations at the tolerance you intend to use in deployment.

## Implementation laboratory

```python
import torch, math
torch.manual_seed(0)

# Zero-order-hold discretization and the recurrence-convolution duality (diagonal complex SSM).
N, L = 8, 64
lam = torch.complex(-torch.rand(N) * 0.5 - 0.01, torch.randn(N))     # stable continuous eigenvalues
B = torch.randn(N, dtype=torch.cfloat); C = torch.randn(N, dtype=torch.cfloat); dt = 0.1
a_bar = torch.exp(lam * dt); b_bar = (a_bar - 1) / lam * B
u = torch.randn(L)
h = torch.zeros(N, dtype=torch.cfloat); y_rec = []
for t in range(L):
    h = a_bar * h + b_bar * u[t]; y_rec.append((C * h).sum().real)
y_rec = torch.stack(y_rec)
K = torch.stack([(C * a_bar ** k * b_bar).sum().real for k in range(L)])   # kernel K_k = C A^k B
y_conv = torch.stack([(K[:t + 1].flip(0) * u[:t + 1]).sum() for t in range(L)])
n_fft = 2 * L
y_fft = torch.fft.irfft(torch.fft.rfft(K, n_fft) * torch.fft.rfft(u, n_fft), n_fft)[:L]
print("recurrence = convolution = FFT:", torch.allclose(y_rec, y_conv, atol=1e-4), torch.allclose(y_rec, y_fft, atol=1e-4))

# Associative scan for h_t = a_t h_{t-1} + b_t (Hillis-Steele, log2(L) rounds).
def scan(a, b, initial=0.0):
    a, b = a.clone(), b.clone()
    step = 1
    while step < len(a):
        earlier_a = torch.cat([a.new_ones(a[:step].shape), a[:-step]])
        earlier_b = torch.cat([b.new_zeros(b[:step].shape), b[:-step]])
        a, b = a * earlier_a, a * earlier_b + b
        step *= 2
    return a * initial + b


def sequential_states(a, b, initial):
    state = initial
    states = []
    for transition, update in zip(a, b):
        state = transition * state + update
        states.append(state)
    return torch.stack(states)


a = (torch.rand(1001, dtype=torch.float64) * 0.2 + 0.8).requires_grad_()
b = torch.randn(1001, dtype=torch.float64, requires_grad=True)
initial = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
reference = sequential_states(a, b, initial)
scanned = scan(a, b, initial)
torch.testing.assert_close(scanned, reference)
actual_grad = torch.autograd.grad(scanned.square().mean(), (a, b, initial))
expected_grad = torch.autograd.grad(reference.square().mean(), (a, b, initial))
for actual, expected in zip(actual_grad, expected_grad):
    torch.testing.assert_close(actual, expected)

# Hold input quantization fixed while changing accumulation precision.
low_a, low_b, low_initial = (value.detach().bfloat16() for value in (a, b, initial))
quantized_reference = sequential_states(low_a.double(), low_b.double(), low_initial.double())
fp32_scan = scan(low_a.float(), low_b.float(), low_initial.float()).double()
bf16_scan = scan(low_a, low_b, low_initial).double()
torch.testing.assert_close(fp32_scan, quantized_reference, atol=4e-6, rtol=2e-6)
assert (fp32_scan - quantized_reference).abs().max() < (bf16_scan - quantized_reference).abs().max()

# Keep the recurrence test's RNG independent of subsequent examples.
torch.manual_seed(0)

# Causal linear attention: the recurrent form equals the masked parallel form.
Lq, d = 16, 8
phi = lambda x: torch.nn.functional.elu(x) + 1
q, k, v = torch.randn(Lq, d), torch.randn(Lq, d), torch.randn(Lq, d)
A = (phi(q) @ phi(k).T).tril()
y_par = (A @ v) / A.sum(-1, keepdim=True)
S = torch.zeros(d, d); z = torch.zeros(d); y_rec = []
for i in range(Lq):
    S = S + torch.outer(phi(k[i]), v[i]); z = z + phi(k[i])
    y_rec.append(phi(q[i]) @ S / (phi(q[i]) @ z))
print("linear attention recurrent = parallel:", torch.allclose(torch.stack(y_rec), y_par, atol=1e-5))

# Neural ODE with RK4: adjoint gradients versus backpropagation through the solver.
f = torch.nn.Sequential(torch.nn.Linear(2, 32), torch.nn.Tanh(), torch.nn.Linear(32, 2)).double()
def rk4(h, steps=40, T=1.0):
    dt = T / steps
    for _ in range(steps):
        k1 = f(h); k2 = f(h + dt / 2 * k1); k3 = f(h + dt / 2 * k2); k4 = f(h + dt * k3)
        h = h + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return h
h0 = torch.randn(4, 2, dtype=torch.float64)
loss = rk4(h0).pow(2).sum()
grads_bp = torch.autograd.grad(loss, list(f.parameters()))

def adjoint_grads(h0, steps=400, T=1.0):
    with torch.no_grad(): hT = rk4(h0, steps, T)
    a = 2 * hT                                            # dL/dh(T)
    h = hT.clone(); gtheta = [torch.zeros_like(p) for p in f.parameters()]; dt = T / steps
    def aug(h, a):                                        # returns dh/dt and da/dt, and the parameter integrand
        with torch.enable_grad():
            h_ = h.detach().requires_grad_(); fh = f(h_)
            vjp = torch.autograd.grad(fh, [h_] + list(f.parameters()), grad_outputs=a)
        return fh.detach(), -vjp[0], [g for g in vjp[1:]]
    for _ in range(steps):                                # RK4 backward in time for the augmented state
        f1, a1, g1 = aug(h, a)
        f2, a2, g2 = aug(h - dt / 2 * f1, a - dt / 2 * a1)
        f3, a3, g3 = aug(h - dt / 2 * f2, a - dt / 2 * a2)
        f4, a4, g4 = aug(h - dt * f3, a - dt * a3)
        h = h - dt / 6 * (f1 + 2 * f2 + 2 * f3 + f4); a = a - dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        gtheta = [G + dt / 6 * (x1 + 2 * x2 + 2 * x3 + x4) for G, x1, x2, x3, x4 in zip(gtheta, g1, g2, g3, g4)]
    return gtheta
grads_adj = adjoint_grads(h0)
print("adjoint vs backprop max rel. error:",
      max(((ga - gb).abs().max() / gb.abs().max()).item() for ga, gb in zip(grads_adj, grads_bp)))

# Hutchinson trace estimator with Rademacher versus Gaussian noise.
J = torch.randn(50, 50)
est = lambda eps: ((eps @ J) * eps).sum(-1)
rad = torch.randint(0, 2, (20000, 50)).float() * 2 - 1; gau = torch.randn(20000, 50)
print("trace", J.trace().item(), " Rademacher mean/var", est(rad).mean().item(), est(rad).var().item(),
      " Gaussian mean/var", est(gau).mean().item(), est(gau).var().item())
```

### Laboratory: HiPPO, discretisation order, complex states and hybrids

The block below verifies the Legendre identity behind HiPPO-LegS and integrates the LegS system against a direct projection of the history; compares the convergence order of zero-order hold, exponential-Euler and exponential-trapezoidal discretisations; checks that a complex state with data-dependent phases equals a real recurrence with rotated $B$ and $C$ and computes parity by rotation; compares the recall of a linear-attention state with softmax attention as the number of stored pairs grows, with the KV fractions of hybrid layouts; and checks Fenwick partitions. Every number quoted in the sections above is printed here. Each check uses its own seed; the block takes about 2 seconds on a CPU.

```python
# State-space theory checks: HiPPO-LegS derived and integrated, discretisation order (ZOH,
# exponential-Euler, exponential-trapezoidal), complex states as data-dependent RoPE and parity,
# recall capacity behind hybrids, KV arithmetic of hybrid layouts, and Fenwick partitions.
import math
import numpy as np
from numpy.polynomial import legendre as npleg


def p19_lab_hippo():
    N = 32
    def g(n, u):                                               # orthonormal shifted Legendre on [0, 1]
        c = np.zeros(n + 1); c[n] = 1.0
        return math.sqrt(2 * n + 1) * npleg.legval(2 * u - 1, c)
    def dg(n, u):
        c = np.zeros(n + 1); c[n] = 1.0
        return math.sqrt(2 * n + 1) * 2 * npleg.legval(2 * u - 1, npleg.legder(c))
    u = np.linspace(0.01, 0.99, 7)
    err_id = max(np.abs(u * dg(n, u) - (n * g(n, u) + sum(math.sqrt((2 * n + 1) * (2 * k + 1)) * g(k, u) for k in range(n)))).max()
                 for n in range(8))
    A = np.zeros((N, N)); Bv = np.sqrt(2 * np.arange(N) + 1.0)
    for n in range(N):
        for k in range(n):
            A[n, k] = math.sqrt((2 * n + 1) * (2 * k + 1))
        A[n, n] = n + 1
    f = lambda t: np.sin(6 * t) + 0.5 * np.cos(17 * t) + t
    T, steps = 1.0, 20000
    dt = T / steps; c = np.zeros(N); I = np.eye(N)
    for j in range(1, steps + 1):                              # bilinear step of dc/dt = -(A c - B f)/t
        t_mid = (j - 0.5) * dt
        M = dt / t_mid * A
        c = np.linalg.solve(I + M / 2, (I - M / 2) @ c + dt / t_mid * Bv * f(t_mid))
    s = np.linspace(0, T, 4001)
    direct = np.array([np.trapz(f(s) * g(n, s / T), s) / T for n in range(N)])
    recon = sum(c[n] * g(n, s / T) for n in range(N))
    print(f"A LegS identity u g_n' = n g_n + sum_k sqrt((2n+1)(2k+1)) g_k: max error {err_id:.1e}")
    print(f"A LegS ODE (N = {N}) vs direct projection of the history: max coefficient difference "
          f"{np.abs(c - direct).max():.1e}; reconstruction RMS error {np.sqrt(np.mean((recon - f(s)) ** 2)):.1e}")


def p19_lab_discretisation():
    a = -2.0
    x = lambda t: np.sin(3 * t)
    def exact(T):                                              # h' = a h + x, h(0) = 0, closed form
        w = 3.0
        return (w * math.exp(a * T) - w * math.cos(w * T) - a * math.sin(w * T)) / (a * a + w * w)
    T = 2.0
    for dt in (0.1, 0.05, 0.025):
        n = int(round(T / dt)); hz = he = htr = 0.0
        for k in range(1, n + 1):
            t0, t1 = (k - 1) * dt, k * dt; alpha = math.exp(a * dt)
            hz = alpha * hz + (alpha - 1) / a * x(t1)                       # ZOH with x held at the right end
            he = alpha * he + dt * x(t1)                                    # exponential-Euler (Mamba-1/2)
            htr = alpha * htr + 0.5 * dt * alpha * x(t0) + 0.5 * dt * x(t1)  # exponential-trapezoidal, lambda = 1/2
        e = exact(T)
        print(f"B dt {dt:5.3f}: error ZOH {abs(hz - e):.2e}, exponential-Euler {abs(he - e):.2e}, "
              f"exponential-trapezoidal {abs(htr - e):.2e}")


def p19_lab_complex_state():
    rng = np.random.default_rng(1903)
    T = 64
    theta = rng.uniform(-1, 1, size=T); a = rng.uniform(0.8, 1.0, size=T)
    Bc = rng.normal(size=T) + 1j * rng.normal(size=T); Cc = rng.normal(size=T) + 1j * rng.normal(size=T)
    xs = rng.normal(size=T)
    h = 0j; y_direct = []
    for t in range(T):                                          # complex state, data-dependent rotation
        h = a[t] * np.exp(1j * theta[t]) * h + Bc[t] * xs[t]; y_direct.append((np.conj(Cc[t]) * h).real)
    Theta = np.cumsum(theta)                                    # equivalent: real decay, rotated B and C (RoPE trick)
    Br, Cr = Bc * np.exp(-1j * Theta), Cc * np.exp(-1j * Theta)
    g = 0j; y_rope = []
    for t in range(T):
        g = a[t] * g + Br[t] * xs[t]; y_rope.append((np.conj(Cr[t]) * g).real)
    bits = rng.integers(0, 2, size=200)
    hp = 1.0 + 0j
    for b in bits:
        hp = np.exp(1j * math.pi * b) * hp
    print(f"C complex recurrence vs real recurrence with cumulatively rotated B, C: max difference "
          f"{np.abs(np.array(y_direct) - np.array(y_rope)).max():.1e}; parity of 200 bits by rotation "
          f"{int(round((1 - hp.real) / 2))} (true {bits.sum() % 2})")


def p19_lab_hybrid_recall():
    rng = np.random.default_rng(1904)
    d = 64
    for n_pairs in (16, 64, 256, 1024):
        K = rng.normal(size=(n_pairs, d)) / math.sqrt(d); V = rng.normal(size=(n_pairs, d)) / math.sqrt(d)
        S = V.T @ K                                             # linear-attention memory, d x d state
        q_idx = rng.integers(n_pairs, size=200)
        out_lin = (S @ K[q_idx].T).T
        lin_acc = np.mean(np.argmax(out_lin @ V.T, 1) == q_idx)
        scores = (K[q_idx] @ K.T) * 8.0
        P = np.exp(scores - scores.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        att_acc = np.mean(np.argmax((P @ V) @ V.T, 1) == q_idx)
        print(f"D {n_pairs:5d} stored pairs, d = {d}: recall linear-attention state {lin_acc:.2f} "
              f"({d * d} numbers), softmax attention over the cache {att_acc:.2f} ({2 * n_pairs * d} numbers)")
    for name, frac in (("Jamba (1 attention : 7 Mamba)", 1 / 8), ("MiniMax-01 (1 softmax : 7 lightning)", 1 / 8),
                       ("Nemotron-H (about 8% attention)", 0.08), ("Qwen3-Next / Kimi Linear (1 : 3)", 1 / 4)):
        print(f"D {name:38s}: growing KV cache relative to an all-attention model with the same layers: {frac:.3f}")


def p19_lab_fenwick():
    def partition(t):                                           # Fenwick (binary) partition of the prefix [0, t)
        segs, start = [], 0
        for bit in reversed(range(t.bit_length())):
            if t >> bit & 1:
                segs.append((start, start + (1 << bit))); start += 1 << bit
        return segs
    worst = 0
    for t in range(1, 1 << 16):
        segs = partition(t)
        assert segs[0][0] == 0 and segs[-1][1] == t and all(segs[i][1] == segs[i + 1][0] for i in range(len(segs) - 1))
        worst = max(worst, len(segs))
    print(f"E Fenwick partitions of every prefix length below 65,536: at most {worst} segments "
          f"(= log2 65,536), e.g. t = 1000 -> {[b - a for a, b in partition(1000)]}")


for p19_lab in (p19_lab_hippo, p19_lab_discretisation, p19_lab_complex_state, p19_lab_hybrid_recall, p19_lab_fenwick):
    p19_lab()
```

### Verify solver order before comparing gradients

**Interview prompt.** Integrate $\dot h=-2h$ from $h(0)=1$ to time 1 using Euler, midpoint and fourth-order Runge–Kutta. How would you tell whether your solver has the expected convergence rate? Then change the equation to $\dot h=\theta h$ and check the gradient with respect to $\theta$. Finally, explain why a stable two-dimensional system with rates $-1$ and $-1000$ can still make an explicit solver fail.

**Worked answer.** The exact first solution is $h(1)=e^{-2}$. Compare each numerical final state with this value. When a method's leading error has the form $c(\Delta t)^q$, halving the step should reduce the error by a factor near $2^q$. Euler, midpoint, and RK4 should approach factors 2, 4 and 16, respectively. Test several step sizes because a coarse grid may not show the asymptotic ratio, while a very fine one may be dominated by rounding. For the parameterized equation the exact solution at time 1 is $e^\theta$. Its derivative is also $e^\theta$. Autodiff through the numerical solver differentiates its discrete update. Compare that derivative as the step shrinks.

With the two rates and a step of $0.01$, Euler multiplies the slow coordinate by $1-0.01=0.99$ and the fast coordinate by $1-10=-9$. The second coordinate grows in magnitude even though the exact solution decays. Reducing the step below $2/1000=0.002$ puts both factors inside the unit circle. Backward Euler at $0.01$ has fast factor $1/(1+10)=1/11$, which is stable. A stable update can still be inaccurate, so stability and error need separate checks.

```python
def scalar_step(h, scaled_rate, order):
    factor = 1 + scaled_rate
    if order >= 2:
        factor = factor + scaled_rate**2 / 2
    if order == 4:
        factor = factor + scaled_rate**3 / 6 + scaled_rate**4 / 24
    return h * factor


def scalar_integrate(rate, count, order):
    state = 1.0
    for _ in range(count):
        state = scalar_step(state, rate / count, order)
    return state


exact = math.exp(-2)
for order in (1, 2, 4):
    errors = [abs(scalar_integrate(-2, count, order) - exact) for count in (32, 64, 128)]
    ratio = errors[1] / errors[2]
    assert abs(ratio / 2**order - 1) < 0.08

rate = torch.tensor(-2.0, dtype=torch.float64, requires_grad=True)
terminal = scalar_integrate(rate, 128, 4)
derivative, = torch.autograd.grad(terminal, rate)
assert abs(derivative.item() - exact) < 1e-8
assert scalar_step(1.0, -1000 * 0.01, 1) == -9.0
assert abs(scalar_step(1.0, -1000 * 0.001, 1)) < 1
```

## Interview questions with model answers

**"How can an SSM be both a recurrence and a convolution?"** A linear time-invariant recurrence $h_t=\bar Ah_{t-1}+\bar Bu_t$, $y_t=Ch_t$, unrolls to $y_t=\sum_kC\bar A^k\bar Bu_{t-k}$, a causal convolution with kernel $C\bar A^k\bar B$; train with the FFT convolution in parallel, infer with the recurrence in constant memory.

**"What does selectivity in Mamba add, and what does it cost?"** Input-dependent $\Delta$, $B$, and $C$ let the model decide what to remember or forget based on content, like gating; it loses time invariance and hence the convolution form, so training uses a parallel scan with a fused hardware-aware kernel.

**"Why can a linear recurrence be parallelized?"** Each step is an affine map, and composing affine maps is associative, so prefix states are prefix compositions computed by a parallel scan in $O(\log L)$ depth.

**"Mamba or Transformer for a long-context assistant?"** Attention gives exact retrieval within its window at the cost of a growing KV cache; a fixed-state model is cheap per token but provably cannot copy or recall arbitrary long content. Hybrids with a few attention layers capture most of both.

**“Derive the adjoint method.”** Let $a(t)=\nabla_{h(t)}L$ be a column, and let $J_h=\partial f/\partial h$ and $J_\theta=\partial f/\partial\theta$ be Jacobians with output coordinates in rows. A short forward step has derivative $I+dt\thinspace J_h$, so backpropagation maps $a(t+dt)$ to $(I+dt\thinspace J_h)^\top a(t+dt)$ to first order. Subtract $a(t)$, divide by $dt$, and take the limit to get $\dot a=-J_h^\top a$. A change in the fixed parameter vector contributes $J_\theta^\top a\thinspace dt$ on that step. Integrate from the initial to final time to get the parameter gradient when the initial state and terminal loss have no explicit parameter dependence. The backward trajectory can be reconstructed or read from checkpoints, with different memory and numerical costs.

**"Why can't a neural ODE represent $x\mapsto-x$ in one dimension?"** ODE flows are homeomorphisms whose trajectories cannot cross; mapping $1$ to $-1$ and $-1$ to $1$ requires crossing. Augmenting the state with extra dimensions removes the restriction.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Sequence models with linear recurrences are a research topic at several labs, and interviewers use them to test whether a candidate understands discretization, parallel algorithms, and the limits of fixed-size memory.

**Q1 (math). "Discretize the continuous system $\dot h=Ah+Bx$ with zero-order hold, and compare with Euler's method."** If $x$ is held constant at $x_k$ over a step of length $\Delta$, the exact solution of the linear ODE over the step is $h_{k+1}=e^{\Delta A}h_k+\int_0^\Delta e^{(\Delta-\tau)A}d\tau\thinspace Bx_k$. For invertible $A$ the integral is $A^{-1}(e^{\Delta A}-I)$, so $\bar A=e^{\Delta A}$ and $\bar B=A^{-1}(e^{\Delta A}-I)B$. For diagonal $A$ with entries $a_i$, these are scalar formulas, $\bar a_i=e^{\Delta a_i}$ and $\bar b_i=(e^{\Delta a_i}-1)b_i/a_i$. Euler's method gives $\bar A=I+\Delta A$, $\bar B=\Delta B$, which agrees to first order in $\Delta$ but is unstable for stiff systems: with $a=-100$ and $\Delta=0.05$, Euler's factor is $1-5=-4$, which diverges, while ZOH gives $e^{-5}\approx0.0067$, stable for every step size whenever $\mathrm{Re}(a)<0$. An exponential transition keeps the homogeneous scalar mode stable for every positive $\Delta$ when $a<0$. Mamba uses that transition with a simplified input injection. Stability of the homogeneous mode does not bound the response to an arbitrarily large input injection.

**Q2 (math). "How do you compute $h_t=a_th_{t-1}+b_t$ for all $t$ in parallel?"** Represent each step as the affine map $h\mapsto a_th+b_t$, written as the pair $(a_t,b_t)$. Composition of two such maps, first $(a,b)$ then $(a',b')$, gives $h\mapsto a'(ah+b)+b'$, the pair $(a'a,a'b+b')$. This composition is associative, so the prefix compositions can be computed by a parallel scan in $O(\log n)$ sequential steps with $O(n)$ total work (Blelloch's algorithm) or $O(n\log n)$ work (Hillis–Steele). Each $h_t$ is the second component of the prefix composition applied to $h_0=0$. The same idea applies to matrix-valued $a_t$ but costs a matrix product per combination, which is why practical models use diagonal transitions, making every combination an elementwise operation. Mamba implements the scan in a fused kernel that keeps the state in on-chip memory and never writes the expanded state of size $B\times L\times D\times N$ to high-bandwidth memory, which is what makes the selective scan fast in practice.

**Q3 (depth). "Why do state-space models parametrize the transition as diagonal, and how do they keep it stable?"** A dense $N\times N$ transition costs $O(N^2)$ per step and its powers are expensive; the original S4 used a structured (HiPPO-derived, normal plus low-rank) matrix with a complex algorithm to compute its convolution kernel. S4D and later work showed that diagonal transitions, initialized from the eigenvalues of the HiPPO matrix, perform about as well, with every operation elementwise. Stability requires $\vert\bar a_i\vert<1$, which with ZOH means $\mathrm{Re}(a_i)<0$. It is enforced by construction, parametrizing $a_i=-\exp(\alpha_i)$ (or the real part only) so that any value of the free parameter gives a decaying mode. The initial distribution of decay rates sets the range of memory timescales; spreading them geometrically, like RoPE frequencies, gives the model memory at many scales from the start. Complex eigenvalues add oscillatory modes, helpful for some signals such as audio, while Mamba uses real ones.

**Q4 (depth). "What can attention do that a fixed-size recurrent state cannot?"** Exact recall of arbitrary earlier content. A recurrent model with a state of $s$ bits cannot reproduce an arbitrary input string longer than $s$ bits after reading it, by a counting argument: there are more possible strings than states. Jelassi et al. (2024) proved that a two-layer Transformer can copy strings of length exponential in its size while state-space models need a state that grows linearly with the length, and showed empirically that Transformers learn copying and phone-book lookup much faster and generalize better. Associative recall tasks ("the value for key $k$ was ... ") show the same gap at fixed state size. Attention avoids the bottleneck by keeping all keys and values, at a memory cost linear in the context. Hybrids that interleave a few attention layers with many recurrent layers (Jamba, Zamba, and others) recover most of the recall ability while keeping most of the efficiency.

**Q5 (depth). "What does 'selective' mean in Mamba, and what does it cost?"** In S4 the parameters $\Delta$, $B$, and $C$ are fixed, so the model is linear time-invariant and can be computed as a long convolution with an FFT. Mamba makes $\Delta_t$, $B_t$, and $C_t$ functions of the current input, so the recurrence becomes $h_t=e^{\Delta_tA}h_{t-1}+\Delta_tB_tx_t$ (with a simplified $\bar B$) and $y_t=C_th_t$. A large $\Delta_t$ resets the state towards the current input, a small one ignores the input and keeps the memory, which lets the model select what to store, as the gates of an LSTM do. The cost is that the system is no longer time-invariant, so the convolution view is lost and training must use the parallel scan of Q2 with a hardware-aware implementation. Mamba-2 restricts $A$ to a scalar times the identity per head, which turns the model into a form of linear attention with input-dependent decay and allows matrix-multiplication-based chunked algorithms on tensor cores (the "state-space duality").

**Q6 (math). "Show that causal linear attention is a linear recurrence with a matrix-valued state."** With a feature map $\phi$, causal linear attention computes $y_t=\sum_{j\le t}(\phi(q_t)^\top\phi(k_j))v_j=\phi(q_t)^\top S_t$, where $S_t=\sum_{j\le t}\phi(k_j)v_j^\top$. The state obeys $S_t=S_{t-1}+\phi(k_t)v_t^\top$, a recurrence with an identity transition and a rank-one input, of size $d_k\times d_v$ independent of sequence length. Adding a decay, $S_t=\gamma S_{t-1}+\phi(k_t)v_t^\top$ (RetNet), or an input-dependent decay (gated linear attention, Mamba-2), gives forgetting. Adding an error-correcting update, $S_t=S_{t-1}+\beta_t(v_t-S_{t-1}^\top k_t)k_t^\top$ (DeltaNet), makes the state an online least-squares memory that can overwrite old associations. Training can use the parallel form within chunks and the recurrence across chunks, combining matrix-multiplication efficiency with constant-memory inference (Chapter 1, Q10).

**Q7 (math). "Derive the instantaneous change of variables formula for a continuous normalizing flow."** For $\dot z=f(z,t)$, the density of $z(t)$ evolves by the continuity equation $\partial_tp+\nabla\cdot(pf)=0$. Along a trajectory, the total derivative of $\log p(z(t),t)$ is $\partial_t\log p+\nabla\log p\cdot f$, and substituting the continuity equation, $\partial_tp=-\nabla p\cdot f-p\thinspace\nabla\cdot f$, gives $\frac{d}{dt}\log p(z(t),t)=-\nabla\cdot f=-\mathrm{tr}(\partial f/\partial z)$. So the log-density changes by the integral of minus the trace of the Jacobian, which can be integrated alongside $z$ with an ODE solver. Computing the exact trace needs $d$ backward passes, so FFJORD estimates it with Hutchinson's estimator, $\epsilon^\top(\partial f/\partial z)\epsilon$, using one vector–Jacobian product (Chapter 1, Q3). For a linear field $f=Az$, the trace is constant and $\log p$ changes by $-t\thinspace\mathrm{tr}(A)$, which matches the change-of-variables formula for $z(t)=e^{tA}z(0)$, since $\log\det e^{tA}=t\thinspace\mathrm{tr}(A)$.

**Q8 (depth). "The adjoint method gives $O(1)$ memory for neural ODEs. What is the catch?"** The adjoint method computes gradients by solving a second ODE backward in time for the adjoint $a(t)=\partial L/\partial z(t)$, with $\dot a=-J_z^\top a$, where $J_z=\partial f/\partial z$ and $a$ is a column, and reconstructs $z(t)$ backward by solving the original ODE in reverse, so no forward trajectory is stored. The catches are numerical. Reconstructing $z$ backward is ill-conditioned when the forward dynamics are contracting: errors in the reverse solve grow at the rate the forward solve shrank them, so the reconstructed trajectory and hence the gradient can be inaccurate. The backward solve also has its own adaptive step sizes and costs, often more than the forward one. Gholami et al. (2019) documented gradient errors from this reconstruction; the remedies are checkpointing the forward trajectory at some times (trading memory back for accuracy), or differentiating through the solver's operations directly ("discretize-then-optimize"), which gives exact gradients of the discretized computation at the cost of memory.

**Q9 (debugging). "Training a neural ODE becomes slower and slower. What is happening?"** With an adaptive solver, the number of function evaluations (NFE) per forward pass is chosen to meet an error tolerance, and it grows as training makes the learned dynamics stiffer or more complex. Nothing in the loss penalizes complexity of the dynamics, so a model that fits the data with tangled trajectories pays in compute. Remedies are regularizing the dynamics, for instance by penalizing the kinetic energy $\Vert f\Vert^2$ and the Frobenius norm of the Jacobian along trajectories (Finlay et al., 2020), which yields straighter paths and fewer evaluations; relaxing the solver tolerance during training; using a fixed-step solver; and monitoring NFE as a training metric. Flow matching (Chapter 24) sidesteps the problem for generative modelling by training the vector field to follow straight paths directly, without simulating the ODE during training.

```python
# Checks for the interview answers of this section.
import numpy as np, torch, math
from scipy.linalg import expm
rng = np.random.default_rng(0)

# Q1: ZOH is exact for piecewise-constant input; Euler is unstable for stiff modes.
A = np.diag([-1.0, -100.0]); Bv = np.array([1.0, 1.0]); dt = 0.05
Abar = expm(dt * A); Bbar = np.linalg.solve(A, (Abar - np.eye(2))) @ Bv
h_zoh = np.zeros(2); h_eu = np.zeros(2)
for _ in range(40): h_zoh = Abar @ h_zoh + Bbar * 1.0; h_eu = (np.eye(2) + dt * A) @ h_eu + dt * Bv * 1.0
print("Q1 ZOH state after 40 steps:", np.round(h_zoh, 5), " exact steady state for constant input:", np.round(-np.linalg.solve(A, Bv), 5), " Euler:", np.round(h_eu, 1))
print("Q1 Euler and ZOH factors for a=-100, dt=0.05:", 1 - 5, round(math.exp(-5), 4))

# Q2: parallel (Hillis-Steele) scan of affine maps equals the sequential recurrence.
n = 1000; a = rng.uniform(0.8, 1.0, n); b = rng.standard_normal(n)
h, seq = 0.0, []
for t in range(n): h = a[t] * h + b[t]; seq.append(h)
A_, B_ = a.copy(), b.copy(); step = 1; rounds = 0
while step < n:
    A_new, B_new = A_.copy(), B_.copy()
    A_new[step:] = A_[step:] * A_[:-step]; B_new[step:] = A_[step:] * B_[:-step] + B_[step:]
    A_, B_ = A_new, B_new; step *= 2; rounds += 1
print("Q2 scan vs sequential max error:", np.abs(B_ - np.array(seq)).max(), " sequential rounds:", rounds, "= ceil(log2 n) =", math.ceil(math.log2(n)))

# Q6: causal linear attention computed in parallel equals the matrix-state recurrence.
T, dk, dv = 20, 4, 3; q = torch.rand(T, dk); k = torch.rand(T, dk); v = torch.randn(T, dv)
par = torch.tril(q @ k.T) @ v
S = torch.zeros(dk, dv); rec = []
for t in range(T): S = S + torch.outer(k[t], v[t]); rec.append(q[t] @ S)
print("Q6 parallel vs recurrent linear attention:", (par - torch.stack(rec)).abs().max().item())

# Q7: CNF log-density change for a linear field equals -t tr(A); Hutchinson estimator of the trace.
Am = rng.standard_normal((3, 3)); t1 = 0.7
print("Q7 log det expm(tA) vs t tr(A):", np.linalg.slogdet(expm(t1 * Am))[1], t1 * np.trace(Am))
eps = rng.choice([-1, 1], size=(200_000, 3)); print("Q7 Hutchinson estimate of tr(A):", np.mean(np.einsum('ni,ij,nj->n', eps, Am, eps)), " exact:", np.trace(Am))

# Q8: reconstructing a trajectory backward amplifies errors in contracting directions.
# Modes a = (-5, 0): the first contracts by e^-15 over T = 3, the second is neutral. A solver error of size
# 1e-8 relative to the state norm, added at time T, is amplified by e^15 in the contracting mode.
lam = np.array([-5.0, 0.0]); z0 = np.array([1.0, 1.0]); T8 = 3.0
zT = z0 * np.exp(lam * T8); zT_err = zT + 1e-8 * np.linalg.norm(zT) * np.array([1.0, 1.0])
z0_rec = zT_err * np.exp(-lam * T8)
print("Q8 reconstructed z0:", np.round(z0_rec, 4), " error amplification in the contracting mode:", f"{math.exp(15):.2e}")
```

**Q10 (math). "Why does DeltaNet recall associations better than linear attention? Answer with the regression view."** Both layers approximate the matrix $S$ that minimizes $\sum_i\frac12\Vert Sk_i-v_i\Vert^2$. The least-squares solution is $\big(\sum_iv_ik_i^\top\big)\big(\sum_ik_ik_i^\top\big)^{-1}$; linear attention keeps the first factor only, which is correct for orthonormal keys and suffers crosstalk proportional to $k_i^\top k_j$ otherwise. The delta rule takes an online gradient step on the current pair's loss, $S\leftarrow S(I-\beta kk^\top)+\beta vk^\top$, which erases the current prediction for $k$ before writing $v$, so it approaches the least-squares solution and can overwrite stale associations. Neither can store more than $d_k$ arbitrary pairs exactly. In the check below, with keys correlated at 0.5, linear attention's relative error is several times the delta rule's.

**Q11 (depth). "Mamba cannot compute parity, but DeltaNet with $\beta\in[0,2]$ can. Explain."** A finite-precision linear recurrence whose transitions are diagonal with eigenvalues in $[0,1]$ cannot represent the sign flip that each 1 in the input requires; a scalar state can only be shrunk. The delta-rule transition $I-\beta kk^\top$ has eigenvalue $1-\beta$ along $k$, so $\beta=2$ makes it a reflection with eigenvalue $-1$, and products of reflections can represent sign changes and permutations. The design choice costs nothing at inference and is a one-line change of the range of $\beta$ (or of a gate) in training.

**Q12 (math). "Show that a TTT-Linear layer with one token per step is a delta-rule layer, and say what TTT-MLP changes."** The TTT loss for the current token is $\frac12\Vert Wk_t-v_t\Vert^2$ with $k_t=\theta_Kx_t$, $v_t=\theta_Vx_t$. Its gradient with respect to $W$ is $(Wk_t-v_t)k_t^\top$, so a step of size $\eta$ gives $W\leftarrow W(I-\eta k_tk_t^\top)+\eta v_tk_t^\top$, the delta rule with $\beta=\eta$. TTT-MLP replaces the linear map by a two-layer network, a nonlinear regression whose state is its weights; it increases the capacity per state parameter but loses the closed-form chunkwise algorithm, so it relies on mini-batch updates and custom kernels.

```python
# Checks for Q10-Q12.
import numpy as np, torch
rng = np.random.default_rng(3)
d, n = 32, 16
base = rng.normal(size=d); K = np.sqrt(.5) * base + np.sqrt(.5) * rng.normal(size=(n, d)); K /= np.linalg.norm(K, axis=1, keepdims=True)
V = rng.normal(size=(n, d))
S_lin = V.T @ K; S_del = np.zeros((d, d))
for k, v in zip(K, V): S_del += np.outer(v - S_del @ k, k)
err = lambda S: np.mean(np.sum((K @ S.T - V) ** 2, 1)) / np.mean(np.sum(V ** 2, 1))
print(f"Q10 relative recall error with 16 correlated keys: linear attention {err(S_lin):.2f}, delta rule {err(S_del):.2f}")
# Q11: eigenvalues of the delta-rule transition for beta in {0.5, 1, 2}.
k = np.ones(4) / 2
for beta in (0.5, 1., 2.): print(f"Q11 beta={beta}: eigenvalues {np.round(np.linalg.eigvalsh(np.eye(4) - beta * np.outer(k, k)), 3)}")
# Q12: gradient of the TTT loss.
W = torch.randn(5, 6, requires_grad=True); kt, vt = torch.randn(6), torch.randn(5)
(g,) = torch.autograd.grad(0.5 * ((W @ kt - vt) ** 2).sum(), W)
print("Q12 gradient equals (W k - v) k^T:", torch.allclose(g, torch.outer(W.detach() @ kt - vt, kt)))
```


### Worked chains on SSM theory and hybrid design

**Q13 (math). "Where does the HiPPO matrix come from?"** From projecting the history $f$ on $[0,t]$ onto orthonormal shifted Legendre polynomials, $c_n(t)=\frac1t\int_0^tf(s)g_n(s/t)ds$, and differentiating: the upper limit contributes $\sqrt{2n+1}f(t)/t$, the $1/t$ factor $-c_n/t$, and the argument $s/t$ contributes, through the identity $ug_n'=ng_n+\sum_{k< n}\sqrt{(2n+1)(2k+1)}g_k$, the lower-triangular coupling. The result is $\dot c=-\frac1tAc+\frac1tBf$ with $A_{nk}=\sqrt{(2n+1)(2k+1)}$ below the diagonal, $n+1$ on it, and $B_n=\sqrt{2n+1}$. The laboratory integrates it and recovers the direct projection to $4\times10^{-5}$.

**Q14 (depth). "Mamba uses $\bar B=\Delta B$, not zero-order hold. Is that a bug?"** No: it is exponential-Euler, exact for the homogeneous part and first-order for the input integral, which Mamba-3 formalised. Zero-order hold differs by the factor $(1-e^{-\Delta|a|})/(\Delta|a|)$, which matters only when $\Delta|a|$ is large, that is when the unit resets anyway. Mamba-3's exponential-trapezoidal rule averages the two endpoints of the input integral, is second order (errors fall fourfold per halving of the step in the laboratory, against twofold for the other two), and introduces an implicit width-2 input convolution that can replace Mamba's explicit short convolution.

**Q15 (design). "How many attention layers does a hybrid need, and where?"** Enough to provide exact recall paths for the workload. A fixed state of size $d_k\times d_v$ stores about $d_k$ associations (in the laboratory a $64\times64$ state recalls all of 64 pairs, 69 percent of 256 and 7 percent of 1,024), while an attention layer recalls from its cache exactly. Controlled studies and released models use about 7 to 25 percent attention: Waleffe et al.'s 8B hybrid with 7 percent attention beat its Transformer on all 12 tasks; Nemotron-H uses about 8 percent, Jamba and MiniMax-01 one in eight, Qwen3-Next and Kimi Linear one in four. The KV cache scales with that fraction. Spread attention layers through the depth rather than clustering them, measure recall-heavy tasks (phonebook, multi-key retrieval, 5-shot MMLU) separately from perplexity, and consider sliding-window attention (Samba) when exact recall is needed only locally.

**Q16 (depth). "How can a linear recurrence track parity or permutations?"** Its transitions must leave the cone of nonnegative diagonal matrices. Three routes keep the recurrence linear and parallelisable: negative eigenvalues via the delta rule with $\beta>1$; products of several Householder-type updates per token (DeltaProduct), which represent rotations and permutations; and complex diagonal states with data-dependent phases (Mamba-3), where the state rotates by $\pi$ for every 1 bit, so its real part is the parity. Mamba-3 implements the complex update as a data-dependent rotary embedding on $B$ and $C$, so it runs on real-valued kernels; the laboratory checks that equivalence to $10^{-15}$.

**Q17 (breadth). "If you had a trained Transformer and needed cheaper long-context inference, would you retrain a hybrid from scratch?"** Not first. Distillation into a hybrid that keeps some attention layers and initialises linear-RNN layers from the attention projections (Wang et al., 2024) matched the teacher on chat benchmarks with a quarter of the attention layers and modest compute. Alternatives with less risk are GQA-to-MLA conversion (Chapter 18), sliding-window layers, or trained sparse attention (Chapter 21). Evaluate the converted model on long-context recall and multi-hop tasks, where hybrids and sparse methods fail differently from the original.

## Exercises

**Exercise 19.1.** Discretize $\dot h=-2h+u$ with zero-order hold and $\Delta=0.1$. What are $\bar a$ and $\bar b$, and what is the effective memory in steps?

*Solution.* $\bar a=e^{-0.2}\approx0.819$, $\bar b=(e^{-0.2}-1)/(-2)\approx0.0906$. The memory decays by a factor $e$ every $1/(2\cdot0.1)=5$ steps.

**Exercise 19.2.** Verify associativity of $(a_1,b_1)\bullet(a_2,b_2)=(a_2a_1,a_2b_1+b_2)$.

*Solution.* $((a_1,b_1)\bullet(a_2,b_2))\bullet(a_3,b_3)=(a_3a_2a_1,\ a_3(a_2b_1+b_2)+b_3)$, and $(a_1,b_1)\bullet((a_2,b_2)\bullet(a_3,b_3))=(a_3a_2a_1,\ a_3a_2b_1+a_3b_2+b_3)$. Equal.

**Exercise 19.3.** Compare inference memory per sequence at 100,000 tokens for a Transformer with 32 layers, 8 KV heads of dimension 128 (bf16), and a Mamba model with 64 layers, expanded width 4,096, and state size 16 (fp32 state).

*Solution.* Transformer KV cache: $2\cdot32\cdot100000\cdot8\cdot128\cdot2$ bytes $\approx13.1$ GB. Mamba state: $64\cdot4096\cdot16\cdot4$ bytes $\approx16.8$ MB (plus small convolution buffers), independent of length.

**Exercise 19.4.** Show that forward Euler on $\dot h=\lambda h$ with $\lambda<0$ is unstable for $\Delta t>2/|\lambda|$, and relate this to gradient descent.

*Solution.* $h_{n+1}=(1+\lambda\Delta t)h_n$ diverges when $|1+\lambda\Delta t|>1$, i.e. $\Delta t>2/|\lambda|$. Gradient descent on $\frac12|\lambda|h^2$ is exactly this iteration with learning rate $\Delta t$, giving the same bound $\eta<2/\lambda_{\max}$.

**Exercise 19.5.** Why does the RG-LRU multiply its input by $\sqrt{1-a_t^2}$?

*Solution.* If $h_{t-1}$ and the input term are independent with unit variance, $\mathrm{Var}(h_t)=a_t^2+(1-a_t^2)=1$, so the state's scale stays bounded regardless of how close $a_t$ is to 1; without it, slow-decaying channels would accumulate variance $\approx1/(1-a_t^2)$.

**Exercise 19.6.** With unit-norm keys and $\beta=1$, show that immediately after the delta-rule write of $(k,v)$, the memory returns exactly $v$ for the query $k$, and that the value stored for any key orthogonal to $k$ is unchanged.

*Solution.* $S'k=S(I-kk^\top)k+vk^\top k=S(k-k)+v=v$. For $u\perp k$, $S'u=S(I-kk^\top)u+v(k^\top u)=Su$.

**Exercise 19.7.** A gated delta-rule layer has $\alpha_t=0.99$ for all $t$. After how many tokens does an association written at time 0 retain half its strength if nothing overwrites it?

*Solution.* The stored component decays as $0.99^t$, so $t=\ln0.5/\ln0.99\approx69$ tokens. A layer that must remember for thousands of tokens needs $\alpha_t$ close to 1 except when it chooses to forget, which is why the gate is data-dependent.

**Exercise 19.8.** Count the floating-point work of the chunkwise form of decayed linear attention for sequence length $L$, chunk length $C$ and head dimension $d$, and find the chunk length that balances the intra-chunk and inter-chunk terms.

*Solution.* Per chunk, the scores $Q_cK_c^\top$ cost $2C^2d$ multiply-add operations counted as two each, and their product with $V_c$ another $2C^2d$; reading the state ($Q_cS$) and updating it ($K_c^\top V_c$) cost $2Cd^2$ each. Over $L/C$ chunks the total is about $4LCd+4Ld^2$. The terms balance at $C\approx d$: smaller chunks waste tensor-core efficiency on many small state updates, larger ones make the quadratic intra-chunk term dominate. In practice $C$ is a multiple of the tile size near $d$, for example 64 for $d=64$.


**Exercise 19.9.** Verify the shifted Legendre identity $ug_n'(u)=ng_n(u)+\sum_{k< n}\sqrt{(2n+1)(2k+1)}g_k(u)$ for $n=1$.

*Solution.* $g_0=1$ and $g_1=\sqrt3(2u-1)$, so $ug_1'=2\sqrt3u$. The right side is $\sqrt3(2u-1)+\sqrt3\cdot1=2\sqrt3u$.

**Exercise 19.10.** For a diagonal unit with $a=-4$ and $\Delta=0.5$, compute the zero-order-hold input coefficient and compare it with Mamba's $\Delta$.

*Solution.* $(e^{a\Delta}-1)/a=(1-e^{-2})/4\approx0.216$, against $\Delta=0.5$; the two differ by the factor $(1-e^{-2})/2\approx0.43$ because $\Delta|a|=2$ is not small.

**Exercise 19.11.** A 48-layer hybrid has one attention layer in four, each with 2 KV heads of dimension 256. What is its bf16 cache per token, and what would an all-attention model with the same attention layers cost?

*Solution.* $12\cdot2\cdot2\cdot256\cdot2=24{,}576$ bytes (24 KiB) per token, against 96 KiB for 48 attention layers; the recurrent layers add a constant state independent of length.

**Exercise 19.12.** How many Fenwick segments, and of which sizes, cover a prefix of 1,000 tokens in log-linear attention?

*Solution.* $1000=512+256+128+64+32+8$, so six segments of those sizes; in general the count is the number of ones in the binary representation, at most $\lfloor\log_2T\rfloor+1$.

## Fundamentals and follow-up

### Linear state updates

**Fundamentals.** A scalar state follows $s_t=2s_{t-1}+u_t$, starts at zero, and receives inputs 1 and 3. Find the final state.

**Follow-up.** Each block of a sequence is summarized by an affine map. The first map is $s\mapsto as+b$ and the second is $s\mapsto cs+d$. Derive a summary for the two blocks in that order.

### Worked solutions

**Fundamentals.** The first state is 1 and the second is $2\cdot1+3=5$. The first input has been multiplied by two once.

**Follow-up.** Apply the second map to the first output to get $c(as+b)+d=(ca)s+(cb+d)$. An ordered pair storing the multiplier and offset is therefore enough. Composition is associative because both groupings apply the same three maps in the same order to the same input.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

The survey and papers collected in the appendix on state-space sequence models ([B11](source:B11)), including Mamba and the state-space duality paper, are the primary references for the first half of this chapter. Other primary sources: Gu et al., "HiPPO" (2020); Gu, Goel, and Ré, "Efficiently modeling long sequences with structured state spaces" (S4, 2022); Gupta et al. and Gu et al. (2022) on diagonal state spaces; Katharopoulos et al., "Transformers are RNNs" (2020); Sun et al., "Retentive network" (2023); De et al., "Griffin" (2024); Jelassi et al., "Repeat after me: Transformers are better than state space models at copying" (2024); Blelloch, "Prefix sums and their applications" (1990). For neural ODEs: Chen et al., "Neural ordinary differential equations" (2018); Dupont, Doucet, and Teh, "Augmented neural ODEs" (2019); Grathwohl et al., "FFJORD" (2019); Kidger et al., "Neural controlled differential equations" (2020); Rubanova, Chen, and Duvenaud, "Latent ODEs" (2019); Kidger, *On Neural Differential Equations* (PhD thesis, 2022, freely available). Test-time regression and fast-weight memories: Wang, Shi, and Fox, "Test-time regression: a unifying framework for designing sequence models with associative memory" (2025, JMLR 2026); Schlag, Irie, and Schmidhuber, "Linear Transformers are secretly fast weight programmers" (ICML 2021); Yang et al., "Parallelizing linear Transformers with the delta rule over sequence length" (NeurIPS 2024); Yang, Kautz, and Hatamizadeh, "Gated delta networks" (ICLR 2025); Sun et al., "Learning to (learn at test time): RNNs with expressive hidden states" (2024); Behrouz, Zhong, and Mirrokni, "Titans: learning to memorize at test time" (2025); Beck et al., "xLSTM" (NeurIPS 2024); Peng et al., "RWKV-7 Goose" (2025); Merrill, Petty, and Sabharwal, "The illusion of state in state-space models" (ICML 2024); Grazzi et al., "Unlocking state-tracking in linear RNNs through negative eigenvalues" (ICLR 2025). For the later sections: Gu et al., "How to train your HiPPO" (2023); Lahoti et al., "Mamba-3" (2026); Siems et al., "DeltaProduct" (2025); Arora et al., "Zoology" (2023); Lieber et al., "Jamba" (2024); Ren et al., "Samba" (2024); Waleffe et al., "An empirical study of Mamba-based language models" (2024); NVIDIA, "Nemotron-H" (2025); MiniMax, "MiniMax-01" (2025); Kimi Team, "Kimi Linear" (2025); the Qwen3-Next model card (2025); Bae et al., "Hybrid architectures for language models" (2025); Wang et al., "The Mamba in the Llama" (2024); Guo et al., "Log-linear attention" (2025).
