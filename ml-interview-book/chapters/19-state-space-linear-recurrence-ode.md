# State-space models, linear recurrence, looped transformers and continuous-time networks

Imagine a sensor whose reading is noisy. You can keep a running summary: a new reading gets some weight, and part of the old summary is carried forward. To remember both quick and slow changes, keep several such summaries whose old values fade at different rates. At any moment the device stores only these few numbers, not the whole history.

This idea is the centre of the chapter. A model that keeps a small *state* and updates it with every input is called *recurrent*. Attention (Chapter 16) does the opposite: it stores every past token and looks at all of them again. The first is cheap and forgets details. The second remembers details and becomes expensive.

We go through the subject in this order. First come *linear state-space models*, the exact version of the sensor example. Then we see how to compute recurrences in parallel, which leads to Mamba, linear attention and their relatives. We look at what a small state can and cannot do, and why many recent models mix recurrent layers with a few attention layers. Then we repeat something else: not the update over *time*, but the *layers* themselves. This gives looped transformers, equilibrium models and reasoning in hidden states. Finally we let the layers become infinitely thin, which gives neural differential equations.

You need matrices and eigenvalues (Chapter 1), the chain rule (Chapter 2) and attention (Chapter 16). Everything else is explained here.

## Linear state-space models

### Continuous time

Let $u(t)$ be the input at time $t$, one number. The model keeps a state $h(t)$, a column of $N$ numbers, and gives an output $y(t)$, one number:

```math
\dot h(t)=Ah(t)+Bu(t),\qquad y(t)=Ch(t)+Du(t).
```

The dot means the derivative with respect to time, so $\dot h$ says how fast the state changes. The matrix $A$ has size $N\times N$ and says how the state changes by itself. $B$ has size $N\times1$ and says how the input enters. $C$ has size $1\times N$ and reads the output from the state. The number $D$ passes the input directly to the output. *Linear* means that the state and the input are only multiplied by constants and added. *Time-invariant* means that the four matrices are the same at every time.

**The simplest case.** Take one state, $A=-2$, no input, and $h(0)=1$. The equation $\dot h=-2h$ says: the change is always $-2$ times the present value. The solution is $h(t)=e^{-2t}$. After half a time unit $e^{-1}=0.37$ of the start is left.

**The general case** needs the exponential of a matrix. It is defined by the same series as for numbers, $e^{At}=I+At+(At)^2/2!+\cdots$. Two facts follow from the series. Its derivative is $Ae^{At}$. And it can be exchanged with $A$, that is $Ae^{At}=e^{At}A$, because every term is a power of $A$.

*Step 1.* We look for a product whose derivative contains no $h$. Multiply the state by $e^{-At}$ and use the product rule:

```math
\frac{d}{dt}\bigl(e^{-At}h(t)\bigr)
=-Ae^{-At}h(t)+e^{-At}\bigl(Ah(t)+Bu(t)\bigr)=e^{-At}Bu(t).
```

The two terms with $h$ cancel.

*Step 2.* Integrate from 0 to $t$. At time 0 the matrix $e^{-A\cdot0}$ is $I$. So $e^{-At}h(t)-h(0)=\int_0^te^{-A\tau}Bu(\tau)\thinspace d\tau$. (For the integral, $u$ should be continuous, possibly with some jumps.)

*Step 3.* Multiply by $e^{At}$:

```math
h(t)=e^{At}h(0)+\int_0^t e^{A(t-\tau)}Bu(\tau)\thinspace d\tau.
```

*In words:* the state is what is left of the start, plus what is left of every past input. An input that arrived at time $\tau$ has faded for the time $t-\tau$.

**What the eigenvalues say.** An eigenvalue of $A$ describes one pattern of the state, called a *mode*. Write it as $-\alpha+i\omega$. Its exponential is $e^{-\alpha t}e^{i\omega t}$. The first factor is the size: it fades, and after $1/\alpha$ time units it has fallen by the factor $e\approx2.72$. The second factor only rotates. One full turn takes $2\pi/|\omega|$ time units, and in a real signal we see it as an oscillation. If every eigenvalue has a negative real part, every start is forgotten in the end. We call the system *stable*.

**Stable does not mean that the state shrinks at every moment.** Take $`A=\begin{pmatrix}-1&8\cr 0&-1\end{pmatrix}`$ and the start $h(0)=(0,1)^\top$. Both eigenvalues are $-1$. The second number solves $\dot h_2=-h_2$, so it is $e^{-t}$. The first solves $\dot h_1=-h_1+8e^{-t}$. Try $h_1=8te^{-t}$: its derivative is $8e^{-t}-8te^{-t}$, which is exactly the right side. At $t=1$ the state is $(8,1)/e$, with length $\sqrt{65}/e\approx2.97$. It started with length 1. Later it goes to zero. This is *transient growth*. It happens because the modes are not perpendicular to each other. Such a matrix is called *nonnormal*, which for real matrices means $AA^\top\ne A^\top A$. A diagonal matrix with negative entries cannot do this: each number shrinks by itself.

### Discretization

Tokens and samples come in steps. Let $\Delta$ be the length of one step. We assume that the input stays constant during a step. This is called *zero-order hold* (ZOH). Then we can use the exact solution for one step. The input $u_k$ comes out of the integral:

```math
h_k=e^{A\Delta}h_{k-1}+\Big(\int_0^\Delta e^{As}\thinspace ds\Big)Bu_k=\bar Ah_{k-1}+\bar Bu_k .
```

The bar marks the matrices of the step version. The transition is $\bar A=e^{A\Delta}$. For the input we need the integral. The derivative of $A^{-1}e^{As}$ is $e^{As}$, so

```math
\bar B=A^{-1}\bigl(e^{A\Delta}-I\bigr)B
```

when $A$ has an inverse. The form with the integral is always valid. For a diagonal $A$ every state is treated alone. With the entry $\lambda$ and the input weight $b$, we get $\bar a=e^{\lambda\Delta}$ and $\bar b=b(e^{\lambda\Delta}-1)/\lambda$. For $\lambda=0$ nothing fades, and $\bar b=b\Delta$.

A practical warning: for a tiny $\lambda\Delta$ the exponential is almost 1, and subtracting 1 loses nearly all correct digits. Programs have a special function for $e^x-1$ (`expm1`).

**Practice.** Let $A=-2$, $B=1$, step $\Delta=1/2$, start $h_0=1$, and input 3 during the step. Find the next state. Then do the same with $A=0$.

**Solution.** The old state keeps the share $e^{-1}=0.368$. The input factor is $(e^{-1}-1)/(-2)=(1-e^{-1})/2=0.316$. So $h_1=0.368+3\cdot0.316=1.316$, exactly $(3-e^{-1})/2$. With $A=0$ the state grows by 3 per time unit for half a unit: $h_1=1+1.5=2.5$.

**A second method: bilinear, or Tustin.** Instead of the exact solution, take the average of the slope at the start and the slope at the end of the step:

```math
h_{\mathrm{next}}-h=\frac{\Delta}{2}
\left[(Ah+Bu)+(Ah_{\mathrm{next}}+Bu)\right].
```

The unknown $h_{\mathrm{next}}$ is on both sides. Bring it to the left:

```math
\Bigl(I-\tfrac{\Delta}{2}A\Bigr)h_{\mathrm{next}}
=\Bigl(I+\tfrac{\Delta}{2}A\Bigr)h+\Delta Bu .
```

Now solve this linear system. The transition is $\bar A=(I-\Delta A/2)^{-1}(I+\Delta A/2)$, and the input factor is $\bar B=(I-\Delta A/2)^{-1}\Delta B$.

*Compare three methods by hand* for $A=-2$, $B=1$, $\Delta=1/4$. Here $\Delta A=-0.5$.

| Method | Transition $\bar a$ | Input factor $\bar b$ |
|---|---|---|
| Zero-order hold (exact for constant input) | $e^{-0.5}=0.6065$ | $(1-e^{-0.5})/2=0.1967$ |
| Tustin | $0.75/1.25=0.6$ | $0.25/1.25=0.2$ |
| Forward Euler | $1-0.5=0.5$ | $0.25$ |

Forward Euler takes only the slope at the start, and it is the least accurate here.

**Large steps.** For $a< 0$ the exact factor $e^{a\Delta}$ goes to 0 when the step grows: a long time has passed, so the old state is gone. A model that can *choose* the step can therefore choose how much it forgets. We will need this for Mamba. Tustin behaves differently. Its factor goes to $-1$. The size stays below 1, so nothing explodes, but the values jump between plus and minus and fade slowly, although the true solution fades fast.

### The recurrence-convolution duality

Start with $h_0=0$ and write out the steps:

```math
h_1=\bar Bu_1,\qquad h_2=\bar A\bar Bu_1+\bar Bu_2,\qquad h_3=\bar A^2\bar Bu_1+\bar A\bar Bu_2+\bar Bu_3 .
```

The pattern is clear. An input that is $k$ steps old has been multiplied $k$ times by $\bar A$. The output is

```math
y_t=Du_t+\sum_{k=0}^{t-1}K_k\thinspace u_{t-k},\qquad K_k=C\bar A^k\bar B .
```

This sum is a *causal convolution*: the same list of weights $K_0,K_1,K_2,\ldots$, the *kernel*, slides over the input, and only the past is used.

*By hand.* Let $\bar a=0.5$, $\bar b=1$, $C=2$, $D=0$ and the inputs $1,0,3$. As a recurrence, the states are $1$, $0.5$, $0.25+3=3.25$, and the outputs are $2$, $1$, $6.5$. As a convolution, the kernel is $2,1,0.5$. The third output is $2\cdot3+1\cdot0+0.5\cdot1=6.5$. The same.

**Why two forms are useful.** The recurrence needs one small update per new input and stores only the state. It is ideal for generating token by token. But the steps depend on each other. The convolution knows the whole input, as in training, and can be computed for all positions together. With the fast Fourier transform (FFT) a length $L$ costs about $L\log L$ operations. One detail: the FFT works on a circle, so the end of the sequence would flow into the beginning. We add $L$ zeros first. Train as a convolution, generate as a recurrence: this is the main idea of the S4 model.

### How long does a state remember?

A question that comes up quickly in interviews is: your transition is 0.999, how long is the memory? After $m$ steps the factor $\bar a^m$ is left. Half is left when $\bar a^m=\frac12$. Take logarithms:

```math
m_{1/2}=\frac{\ln2}{-\ln\bar a}=\frac{\ln 2}{|a|\Delta}\approx\frac{0.693}{1-\bar a}\quad\text{for }\bar a\text{ close to }1 .
```

This is the *half-life* in steps. For $\bar a=0.9$ it is $6.6$ steps, for $0.999$ it is $693$, and for $0.9999$ it is $6{,}931$. After $10{,}000$ steps with $0.9999$ the factor is $0.368$. So a layer that should connect tokens over many thousand steps needs values extremely close to 1. And it should also have fast states for local details. This is why the starting values are spread over many time scales.

### Memory and HiPPO

A single fading average is a poor memory. It knows roughly how large the signal was, but not whether it was rising. We could keep more numbers: the average, the trend, the curvature. *HiPPO* (Gu et al., 2020) makes this precise. The state holds the coefficients of a polynomial that is fitted to the *whole* past of the signal. A polynomial of degree 0 stores the average. Degree 1 adds the slope, and so on.

When time goes on, the past becomes longer, and the fit has to be updated. The good news: the best coefficients obey a linear differential equation, with a fixed matrix. We derive it later in this chapter. S4 took this matrix as the starting value for its $A$. That gave state-space layers a long memory from the beginning of training.

### S4 and diagonal state spaces

With a full $N\times N$ matrix, every step costs $N^2$ multiplications, and the kernel needs all powers of the matrix. The first S4 model (Gu, Goel and Ré, 2022) wrote $A$ as a matrix that is easy to diagonalise plus a correction of low rank, and computed the kernel with a clever but complicated algorithm.

Later work (DSS, S4D) found that a purely *diagonal* $A$ with complex entries works almost as well, if its starting values come from the HiPPO matrix. Then every state is alone: $h_{t,n}=\bar a_nh_{t-1,n}+\bar b_nu_t$. The kernel is a sum of simple fading patterns:

```math
K_k=\sum_{n=1}^NC_n\bar a_n^k\bar b_n .
```

*By hand, two real modes.* Let $\bar a=(0.5,0.9)$ and $C_n\bar b_n=(1,2)$. Then $K_0=1+2=3$, $K_1=0.5+1.8=2.3$ and $K_2=0.25+1.62=1.87$. One part fades fast, the other slowly.

*Why complex numbers?* Take $\bar a=0.9i$. Its powers are $1$, $0.9i$, $-0.81$, $-0.729i$, $0.656$. The real parts are $1,0,-0.81,0,0.656$. This is a fading oscillation with a period of four steps. Real positive entries can only fade. Complex entries can also oscillate, which helps with sound and other waves. To get a real output, the complex entries are used in pairs with opposite imaginary part, or one takes the real part at the end.

All $L$ kernel values cost about $N\cdot L$ operations. One S4 *layer* has $d$ channels and uses one such system for each. The channels do not talk to each other inside the system. A linear layer and a nonlinearity after it mix them.

### The same equations in the Kalman filter

"State-space model" is an old name. In statistics and control it means a hidden state that we cannot see, plus noisy measurements. The *Kalman filter* computes the best estimate of the state. Interviewers for robotics and time-series positions like to ask for the connection.

Return to the sensor. Let the true value drift by random steps with variance $q$, and let each reading have noise of variance $r$. Suppose that before a reading our estimate $\hat h$ has the uncertainty (variance) $P$. The reading is $y$. The best mix is

```math
\hat h_{\mathrm{new}}=(1-K)\hat h+Ky,\qquad K=\frac{P}{P+r}.
```

*In words:* $K$ is the trust in the new reading. If our estimate is uncertain ($P$ large), $K$ is near 1. If the sensor is noisy ($r$ large), $K$ is near 0. After the reading, the uncertainty is $(1-K)P$, and the next drift adds $q$.

*By hand.* Let $q=1$ and $r=2$. Is there a $P$ that stays the same from step to step? We need $P=\frac{2P}{P+2}+1$, because $(1-K)P=\frac{rP}{P+r}$. Multiply by $P+2$: $P^2+2P=2P+P+2$, so $P^2-P-2=0$ and $P=2$. Then $K=2/4=0.5$. The best filter for this sensor is a running average with weight 0.5 on the new reading.

So the running summary from the beginning is not only a trick. For linear systems with Gaussian noise it is the best possible estimate. The difference to this chapter: a Kalman filter *computes* $K$ from known noise levels. A neural layer *learns* its transition and input weights, and there is no promise that its state has a physical meaning.

### Numerical points

**Keep the transition below 1.** We do not train $a$ directly, because one bad update could make it positive, and then the state explodes. We train a free number $\alpha$ and set $a=-e^{\alpha}$. This is negative for every $\alpha$. In the same way the step comes from an exponential or a softplus, $\log(1+e^x)$, and is always positive.

**Use enough precision for the state.** The number format bf16 has only 8 significant binary digits. Just below 1 its values are 0.0039 apart. So the transition $0.999$ is rounded to exactly $1$. The layer never forgets. And $0.998$ is rounded to $0.9961$, which halves its half-life from 346 to 177 steps. Compute transitions, states and long FFTs in 32 bits, also when the rest of the model uses bf16.

**Prefer diagonal transitions.** A nonnormal matrix can enlarge the state for a while although it is stable, as we saw above. Diagonal ones cannot.

## Linear recurrences and the parallel scan

### The affine scan

Most layers in this part have the same core. For every channel they compute

```math
h_t=a_th_{t-1}+b_t ,
```

where the numbers $a_t$ and $b_t$ come from the token at position $t$. In S4 the factor was the same at all positions, and we had a convolution. Now it changes with the token, so there is no fixed kernel. It looks as if we must go step by step. But we need not.

**The idea.** One step is a function: it takes $h$ and returns $a_th+b_t$. Such a function (multiply, then add) is called *affine*. We can write it as the pair $(a_t,b_t)$. Do step 1 and then step 2:

```math
a_2(a_1h+b_1)+b_2=(a_2a_1)h+(a_2b_1+b_2).
```

This is again an affine function. So we can join two steps into one *before* we know $h$. We write $(a_1,b_1)\bullet(a_2,b_2)=(a_2a_1,\ a_2b_1+b_2)$ for "first step 1, then step 2".

**The grouping does not matter.** For three steps, both ways of grouping give $(a_3a_2a_1,\ a_3a_2b_1+a_3b_2+b_3)$. The operation is *associative*, like addition. The order does matter: step 1 stays before step 2. The neutral pair is $(1,0)$, which changes nothing.

*By hand.* Four steps with $a_t=0.5$ and $b=(1,2,3,4)$, start 0. Step by step: $1$, $2.5$, $4.25$, $6.125$. Now in a tree. In the first round two processors join neighbours at the same time: steps 1 and 2 give $(0.25,\ 0.5\cdot1+2)=(0.25,2.5)$, steps 3 and 4 give $(0.25,\ 0.5\cdot3+4)=(0.25,5.5)$. In the second round: $(0.0625,\ 0.25\cdot2.5+5.5)=(0.0625,6.125)$. The last state after two rounds instead of four. If the start is 2 instead of 0, add $0.0625\cdot2$ and get $6.25$. This is why we keep both numbers of the pair.

**All positions, not only the last.** An algorithm that returns every prefix result is called a *scan*. For $L$ positions it needs about $\log_2L$ rounds. For a million tokens this is 20 rounds instead of a million. The simple version (Hillis-Steele, used in the laboratory) updates all positions in every round, so the total work is $L\log L$. Blelloch's version (1990) goes up a tree and down again, and needs only work proportional to $L$. On a GPU one computes short blocks first and then joins the blocks.

**Gradients.** How strongly does an early state influence a late one? $\partial h_T/\partial h_t=a_{t+1}a_{t+2}\cdots a_T$. With factors $0.9$ over 100 steps this is $0.000027$. With $0.999$ it is $0.905$. As in every recurrent network (Chapter 15), gradients vanish when the factors are small. But here no nonlinear function and no full matrix sits inside the recurrence. We see directly from the factors how far the gradient reaches. The backward pass is also an affine recurrence, from right to left, so it can use a scan too.

### Selective state-space models: Mamba

S4 treats every input in the same way. It cannot say: this is a filler word, ignore it. Or: here a new document begins, forget everything. *Mamba* (Gu and Dao, 2023) lets the token decide. Three quantities are now computed from the token $x_t$:

```math
\Delta_t=\mathrm{softplus}(W_\Delta x_t+b_\Delta),\qquad B_t=W_Bx_t,\qquad C_t=W_Cx_t .
```

Then, for each channel,

```math
\bar A_t=\exp(\Delta_tA),\qquad\bar B_t=\Delta_tB_t,\qquad h_t=\bar A_t\odot h_{t-1}+\bar B_tx_t,\qquad y_t=C_th_t .
```

The sign $\odot$ means: multiply entry by entry. $A$ is learned but does not depend on the token. Its entries are real and negative. *Selective* means exactly this: the step, the input weights and the output weights depend on the content.

**The step is a gate.** Take $a=-1$, $B_t=1$ and the old state 5. A filler token should not matter, and the network gives it $\Delta=0.01$. The old state keeps $e^{-0.01}=0.990$, and an input of 2 adds only $0.02$. The new state is $4.97$. For an important token the network gives $\Delta=3$. Now only $e^{-3}=0.0498$ of the old state is kept, and the input adds $3\cdot2=6$. The new state is $6.25$. It is almost only the new token. LSTM gates have the same purpose.

**A detail that interviewers ask about.** Exact zero-order hold would use the input factor $(e^{a\Delta_t}-1)/a$. Mamba uses simply $\Delta_t$. For $a=-2$ and $\Delta_t=1$ the exact factor is $(1-e^{-2})/2=0.432$, and Mamba's is 1. For small steps they agree. The weights $B_t$ are learned anyway and can adapt their size. See the [Mamba paper](https://arxiv.org/abs/2312.00752) and the [reference code](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/selective_scan_interface.py#L1304). Later we see that this choice has a name of its own.

**What does it cost?** The factors change with the token, so the convolution form and the FFT are gone. Training uses a scan. With $D$ channels and $N$ states per channel, the states of all positions would need $D\cdot N$ numbers per token, which is $N$ times more than the usual activations. Writing them all to the large but slow GPU memory would take longer than the arithmetic. The *hardware-aware* implementation works on small tiles that stay in the fast memory on the chip, writes only the outputs, and computes states again in the backward pass.

**One Mamba block.** The input is first projected to a larger width. A short causal convolution looks at a few neighbouring tokens. Then comes the selective state-space layer. A second branch, a projection with a smooth nonlinearity, multiplies the result entry by entry, as a gate. A last projection returns to the model width. Around the block there are a normalization and a residual connection, as in a Transformer. There is no separate MLP.

**State-space duality.** Mamba-2 (Dao and Gu, 2024) uses only *one* fading factor $a_t$ for all states of a head. What does the layer compute then? The input $x_j$ enters with $B_j$, fades by all factors between $j$ and $i$, and is read with $C_i$. So the output is $y=Mx$ with

```math
M_{ij}=C_i^\top B_j\prod_{k=j+1}^{i}a_k\quad\text{for }j\le i,\qquad M_{ij}=0\quad\text{for }j>i .
```

*By hand.* One state, $a=0.5$ always, $B=(1,2,1)$ and $C=(1,1,3)$. The rows of $M$ are $(1,0,0)$, $(0.5,2,0)$ and $(0.75,3,3)$. For the entry in row 3 and column 1: $3\cdot1\cdot0.5^2=0.75$. With the inputs $(1,1,1)$ the outputs are $1$, $2.5$ and $6.75$. The recurrence gives the states $1$, $2.5$, $2.25$ and, after multiplying by $C$, the same outputs.

Now look at the formula again. $C_i^\top B_j$ is a query times a key. The product of the $a_k$ is a mask that fades with distance. So Mamba-2 *is* linear attention with a fading mask. This is the *state-space duality*. Its use is practical: inside a chunk of tokens we compute the matrix form, which uses the fast matrix units of a GPU, and between chunks we pass on the state.

### Linear attention

Softmax attention gives each past token $j$ the weight $\exp(q_i^\top k_j)$, divided by the sum of all weights. The exponential ties the query and the key together. So for every new query we must visit all keys again.

*Linear attention* replaces the exponential by a product of two separate parts, $\phi(q)^\top\phi(k)$. Here $\phi$ is a function with positive values, for instance $\mathrm{elu}(x)+1$. Now the query can be taken out of the sum:

```math
y_i^\top=\frac{\sum_{j\le i}\phi(q_i)^\top\phi(k_j)\thinspace v_j^\top}{\sum_{j\le i}\phi(q_i)^\top\phi(k_j)}=\frac{\phi(q_i)^\top S_i}{\phi(q_i)^\top z_i},\qquad S_i=S_{i-1}+\phi(k_i)v_i^\top,\quad z_i=z_{i-1}+\phi(k_i).
```

The two sums do not depend on the query. We keep them as a state and add one term per token. With $d_\phi$ features and values of width $d_v$, the state $S$ is a table of size $d_\phi\times d_v$, however long the text is.

*By hand.* Let $\phi$ do nothing. The query is $(1,1)$, the keys are $(1,0)$ and $(1,1)$, the values are 3 and 6. The weights are 1 and 2, so the answer is $(3+12)/3=5$. With the state: $S=3\cdot(1,0)+6\cdot(1,1)=(9,6)$ and $z=(2,1)$. The query gives $15/3=5$.

**The price.** Every value is written into the same small table. If two keys are similar, their values mix. A *decay*, $S_i=\gamma S_{i-1}+\phi(k_i)v_i^\top$ with $\gamma< 1$, lets old writes fade. (If you divide by $z$, let $z$ fade in the same way.) A better cure is to *correct* instead of only to add. This is the *delta rule*, which adds $\beta_i\phi(k_i)\bigl(v_i-S_{i-1}^\top\phi(k_i)\bigr)^\top$. In the bracket is the difference between the wanted value and what the table already returns. The next part of the chapter explains it.

### Griffin and gated linear recurrent units

*Griffin* (De et al., 2024) combines two cheap things: a gated linear recurrence for the long past, and attention over a short window for the exact recent past. The recurrent layer computes, per channel,

```math
r_t=\sigma(W_rx_t),\qquad i_t=\sigma(W_ix_t),\qquad a_t=a^{8r_t},\qquad h_t=a_th_{t-1}+\sqrt{1-a_t^2}\thinspace(i_t\odot x_t).
```

Here $\sigma$ is the sigmoid function, with values between 0 and 1, and $a$ is a learned number between 0 and 1. If the gate $r_t$ is 0, then $a_t=1$: keep everything, add nothing. If $r_t=1$ and $a=0.9$, then $a_t=0.9^8=0.43$: forget more than half, and add the input with the factor $\sqrt{1-0.185}=0.90$.

Why the square root? It keeps the size of the state steady. If the old state has variance 1 and the input has variance 1, and both are independent, then the new variance is $a_t^2+(1-a_t^2)=1$. For any gate.

The memory is the state plus the keys and values of the window. It does not grow with the text.

### What a fixed state cannot do

A state with $s$ bits can be in at most $2^s$ different conditions. There are $2^n$ different texts of $n$ bits. If $n>s$, two different texts lead to the same state. After that, no program can tell them apart, and it cannot copy both correctly. This simple counting argument limits *every* model with a fixed state.

In practice the problem comes earlier. Recurrent models are weaker when a detail from far back must be repeated exactly: copy a long number, find the phone number of a certain name, use an example from the prompt. Jelassi et al. (2024) showed in theory and in experiments that Transformers are better at such copying. Their cache grows with the text, so the counting argument does not hit them in the same way.

A second limit: a recurrence can *run* on any length, but it was trained on some length. On much longer texts its state may take values that never occurred in training. Being able to run is not the same as being correct.

## Sequence layers as test-time regression: the delta rule, TTT, Titans and xLSTM

Why does one recurrent layer remember better than another? There is a simple way to compare them (Wang, Shi and Fox, 2025). Each layer sees pairs of a key and a value. It should *store* them, and later *return* the right value for a key. That is a regression problem: find a function that maps keys to values. The layers differ in how well they solve it. The fitting happens while the text is read, also when the model is only used and not trained. So we speak of regression *at test time*.

### Memorization as regression

Let the keys $k_i$ have $d_k$ numbers and the values $v_i$ have $d_v$ numbers. The memory is a matrix $S$ of size $d_v\times d_k$. Asked with a query $q$, it answers $Sq$. The best matrix makes the weighted squared error small:

```math
S_t=\arg\min_S\sum_{i\le t}\gamma_{t,i}\thinspace\tfrac12\Vert Sk_i-v_i\Vert^2 .
```

The weights $\gamma_{t,i}\ge0$ say how much each pair counts, for example less for old pairs.

**The best solution.** The derivative of the loss with respect to $S$ is $\sum_i\gamma_{t,i}(Sk_i-v_i)k_i^\top$. Set it to zero. This gives

```math
SG=C,\qquad G=\sum_i\gamma_{t,i}k_ik_i^\top,\qquad C=\sum_i\gamma_{t,i}v_ik_i^\top .
```

$C$ is the sum of all stored pairs. $G$ says how much the keys overlap. If the keys point in enough different directions, $G$ has an inverse and $S=CG^{-1}$. If there are fewer independent keys than dimensions, many matrices fit equally well. One then takes the smallest, with the pseudoinverse $G^+$ in place of $G^{-1}$. It uses the inverse in the directions where there are keys, and zero in all other directions.

**Linear attention stores only $C$.** (In this part we store the table transposed compared with the last section. The content is the same.) It leaves out $G^{-1}$. That is correct when the keys have length 1 and are perpendicular. Otherwise values leak into each other.

*By hand.* Two keys, $k_1=(1,0)$ with value 3 and $k_2=(0.6,0.8)$ with value 5. Both have length 1, and their product is 0.6. Linear attention stores $C=3\cdot(1,0)+5\cdot(0.6,0.8)=(6,4)$. Ask for $k_1$: the answer is 6 instead of 3. The surplus is $0.6\cdot5=3$, the part of the second value that leaked in.

Now with the correction. Here

```math
G=\begin{pmatrix}1.36&0.48\\0.48&0.64\end{pmatrix},\qquad G^{-1}=\begin{pmatrix}1&-0.75\\-0.75&2.125\end{pmatrix},\qquad S=(6,4)\thinspace G^{-1}=(3,4).
```

Ask for $k_1$: 3. Ask for $k_2$: $1.8+3.2=5$. Both are exact.

**The delta rule: correct a little with each pair.** We do not want to invert a matrix for every token. Instead we take one gradient step on the error of the present pair, with step size $\beta_t$:

```math
S_t=S_{t-1}-\beta_t(S_{t-1}k_t-v_t)k_t^\top=S_{t-1}\bigl(I-\beta_tk_tk_t^\top\bigr)+\beta_tv_tk_t^\top .
```

*In words:* look up what the memory says now, take the difference to the correct value, and repair that difference. The second form shows the same thing as "first erase, then write". For a key of length 1 and $\beta_t=1$, the matrix $I-k_tk_t^\top$ removes everything that was stored in the direction of this key. After the write the memory returns exactly $v_t$ for $k_t$.

*By hand, the same two pairs* with $\beta=1$. After the first pair $S=(3,0)$. For $k_2$ it says $1.8$, and 5 is wanted. The error is $3.2$. We add $3.2\cdot(0.6,0.8)=(1.92,2.56)$ and get $S=(4.92,2.56)$. Now $k_2$ gives exactly 5, and $k_1$ gives $4.92$ instead of 3. This is better than 6, but not perfect: the repair for the second key has disturbed the first. If we go through both pairs once more, $k_1$ gives $3.69$. With more passes it approaches 3.

This layer is *DeltaNet*. Schlag, Irie and Schmidhuber (2021) saw that a linear Transformer is a network whose weights are written by another network. Yang et al. (2024) found how to train it in parallel.

**Forgetting and correcting are two different tools.** *Gated DeltaNet* (Yang, Kautz and Hatamizadeh, 2025) uses both:

```math
S_t=\alpha_tS_{t-1}\bigl(I-\beta_tk_tk_t^\top\bigr)+\beta_tv_tk_t^\top,\qquad0<\alpha_t<1 .
```

The gate $\alpha_t$ lets the *whole* memory fade, for example at a new topic. The delta rule replaces *one* entry. The authors report better results than Mamba-2 and DeltaNet.

**Measured in our laboratory.** The keys have 32 dimensions, and any two of them have a product of about 0.5. The table shows the squared error of the recalled values, divided by the size of the values. Zero is perfect, and 1 is as bad as always answering zero.

| Stored pairs | Linear attention | Delta rule, 1 pass | Delta rule, 3 passes | Best matrix |
|---|---|---|---|---|
| 8 | 1.23 | 0.37 | 0.07 | 0 |
| 24 | 8.1 | 0.85 | 0.45 | 0 |

With 64 pairs even the best matrix has an error of 0.53. A matrix with 32 columns cannot store more than 32 arbitrary pairs exactly. This is the limit of the fixed state again, now with a number: about $d_k$ pairs.

### Richer memories: TTT layers, Titans and xLSTM

**TTT layers** (*test-time training*, Sun et al., 2024) take the idea literally. The state of the layer is the set of weights $W$ of a small model. Each token gives this model one training step on the loss $\Vert f(\theta_Kx_t;W)-\theta_Vx_t\Vert^2$. The matrices $\theta_K$ and $\theta_V$ make a key and a value from the token. They are learned in normal training. The output is the small model asked with a query, $f(\theta_Qx_t;W_t)$.

If the small model is a matrix, one step per token is exactly the delta rule (we prove it in question Q12). This is TTT-Linear. TTT-MLP uses a small network with one hidden layer, which can store more complicated relations. To save time one makes a step only once per block of tokens.

**Titans** (Behrouz, Zhong and Mirrokni, 2025) also uses a small network $\mathcal M$ as memory, with momentum and forgetting:

```math
M^{\mathrm{mom}}_t=\eta_tM^{\mathrm{mom}}_{t-1}-\theta_t\nabla\ell(\mathcal M_{t-1};x_t),\qquad\mathcal M_t=(1-\alpha_t)\mathcal M_{t-1}+M^{\mathrm{mom}}_t .
```

The loss $\ell$ is the squared error $\Vert\mathcal M(k_t)-v_t\Vert^2$. A large gradient means that the memory did not expect this token. The authors call it *surprise*. The momentum lets the surprise last for some tokens, because the text after a surprising word is often important too. The factor $1-\alpha_t$ forgets. The memory works together with normal attention over a window. The authors report better language modelling than Transformers of the same size and good search in contexts above 2 million tokens. These are their own measurements.

**xLSTM** (Beck et al., 2024) renews the LSTM. Its matrix version stores $C_t=f_tC_{t-1}+i_tv_tk_t^\top$, with a forget gate $f_t$ and an input gate $i_t$. The second gate is an exponential, so the state is divided by a normalizer to keep it in range. In our language this is linear attention with gates. **RWKV-7** (Peng et al., 2025) uses a general form of the delta rule, where every channel has its own decay and its own learning rate.

**Softmax attention fits here too.** For each query, take only a *constant* as the model, and give the pair $i$ the weight $\exp(q^\top k_i)$. The best constant is the weighted average of the values. That is exactly the output of attention. In statistics it is called Nadaraya-Watson regression. Attention stores all pairs and makes a new small regression for each query. That is why it recalls so well and why its memory grows.

### Expressivity: why the sign of the eigenvalues matters

Take a simple task: read bits, and say at the end whether the number of ones is odd. This is *parity*. One stored number is enough. Start with 1 and change its sign at every one.

A recurrence whose factors lie between 0 and 1 cannot do this. It can only make a number smaller, never change its sign. Mamba and gated linear attention have such factors. Grazzi et al. (2025) proved that with finite precision such recurrences cannot compute parity for all lengths.

The delta rule can. Look at its transition $I-\beta kk^\top$ with a key of length 1. Directions perpendicular to $k$ are unchanged. The direction $k$ itself is multiplied by $1-\beta$. For $\beta$ between 0 and 1 this is not negative. But for $\beta=2$ it is $-1$. The vector is reflected as in a mirror.

*By hand.* Take $k=(1,-1)/\sqrt2$ and $\beta=2$. Then

```math
I-2kk^\top=\begin{pmatrix}1&0\\0&1\end{pmatrix}-\begin{pmatrix}1&-1\\-1&1\end{pmatrix}=\begin{pmatrix}0&1\\1&0\end{pmatrix}.
```

This matrix *swaps* the two numbers of the state. So one reflection is a swap, and with several swaps we can reach every order. The whole change is to allow $\beta$ up to 2 instead of 1.

A harder task is to follow how five objects are rearranged many times. Merrill, Petty and Sabharwal (2024) showed that state-space layers with a fixed number of layers cannot do this for all lengths, under a common assumption of complexity theory.

### Training in parallel: the chunkwise form

Going token by token is slow on a GPU. We cut the sequence into chunks of $C$ tokens. For linear attention with decay $\gamma$, the past can be divided into two parts. Everything *before* the chunk is in the state $S$. Everything *inside* the chunk is computed directly, as in attention. For the row $r=0,\ldots,C-1$ of a chunk:

```math
y_r=\gamma^{r+1}S^\top q_r+\sum_{s\le r}\gamma^{r-s}\bigl(q_r^\top k_s\bigr)v_s .
```

*Why this power?* The factor is $\gamma^{r+1}$. The state was stored at the end of the last chunk. Until row 0 it fades one step, until row $r$ it fades $r+1$ steps. All rows together are matrix products:

```math
Y=\Gamma QS+\bigl((QK^\top)\odot D\bigr)V .
```

$\Gamma$ is a diagonal matrix with the entries $\gamma^{r+1}$. $D$ has the entries $\gamma^{r-s}$ for $s\le r$ and 0 above the diagonal. After the chunk, the state is $\gamma^CS+\sum_s\gamma^{C-1-s}k_sv_s^\top$.

*By hand.* One dimension, $\gamma=0.5$, all keys and queries are 1, and the values are $1,2,3,4$ in chunks of 2. After the first chunk the state is $0.5\cdot1+2=2.5$. Second chunk, row 0: $0.5\cdot2.5+3=4.25$. Row 1: $0.25\cdot2.5+0.5\cdot3+4=6.125$. These are the numbers from the scan example. The laboratory finds a difference of about $6\cdot10^{-6}$ between both forms, which is rounding.

The delta rule is harder, because its transitions are matrices. A product of many factors $I-\beta kk^\top$ can be written in a short form (the *WY representation*, known from numerical linear algebra). With it, DeltaNet and Gated DeltaNet are also trained in chunks.

### Executable test-time regression checks

The program compares the delta rule with a gradient step, measures the recall table above, tracks parity, compares the chunk form with the recurrence, and trains a small memory network in the style of Titans.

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

We said that the best polynomial summary of the past obeys a linear differential equation. Now we derive it. The version is called *LegS*. It gives every moment of the past the same weight.

**The simplest summary: the average.** Let $c_0(t)=\frac1t\int_0^tf(s)\thinspace ds$. The product rule gives

```math
\frac{dc_0}{dt}=-\frac{1}{t^2}\int_0^tf(s)\thinspace ds+\frac1tf(t)=\frac{f(t)-c_0(t)}{t}.
```

*In words:* the average moves towards the new value. The longer the past, the smaller the move. The factor $1/t$ is the reason why this memory has no fixed length.

**More numbers.** For the trend and the curvature we need more polynomials. The *Legendre polynomials* $P_n$ live on $[-1,1]$. We move them to $[0,1]$ and scale them: $g_n(u)=\sqrt{2n+1}\thinspace P_n(2u-1)$. The first two are $g_0=1$ and $g_1=\sqrt3(2u-1)$. They are *orthonormal*: the integral of $g_mg_n$ over $[0,1]$ is 1 for $m=n$ and 0 otherwise. For such functions the best fit has simple coefficients, just the average of the signal times the polynomial:

```math
c_n(t)=\frac1t\int_0^tf(s)\thinspace g_n(s/t)\thinspace ds,\qquad f(s)\approx\sum_{n< N}c_n(t)\thinspace g_n(s/t).
```

The argument $s/t$ squeezes the whole past into $[0,1]$.

**Differentiate.** The time $t$ stands in three places. *First*, in the factor $1/t$: this gives $-c_n/t$. *Second*, in the upper limit of the integral: this gives $f(t)g_n(1)/t$, and $g_n(1)=\sqrt{2n+1}$ because $P_n(1)=1$. *Third*, inside $g_n(s/t)$: the derivative of $s/t$ is $-s/t^2$, which gives $-\frac{1}{t}\cdot\frac1t\int_0^tf(s)\thinspace u\thinspace g_n'(u)\thinspace ds$ with $u=s/t$.

In the third term a new function appears, $u\thinspace g_n'(u)$. But it is a polynomial of degree $n$. So it is a mix of $g_0,\ldots,g_n$. A known identity of the Legendre polynomials gives the mix:

```math
u\thinspace g_n'(u)=n\thinspace g_n(u)+\sum_{k< n}\sqrt{(2n+1)(2k+1)}\thinspace g_k(u).
```

*Check* for $n=1$: the left side is $u\cdot2\sqrt3$. The right side is $\sqrt3(2u-1)+\sqrt3\cdot1=2\sqrt3u$. Correct.

**Collect.** The diagonal gets 1 from the first term and $n$ from the third:

```math
\frac{dc}{dt}=-\frac1tAc+\frac1tBf(t),\qquad A_{nk}=\begin{cases}\sqrt{(2n+1)(2k+1)},&n>k,\\ n+1,&n=k,\\ 0,&n< k,\end{cases}\qquad B_n=\sqrt{2n+1}.
```

This is the HiPPO matrix. The entries above the diagonal are zero, because degree $n$ needs only degrees up to $n$.

*By hand.* Take $N=2$. Let the signal be $f(s)=s$, a straight line. The direct formulas give $c_0=t/2$ and $c_1=\sqrt3\thinspace t/6$. So $c_1$ should grow with the speed $\sqrt3/6=0.289$. The equation says $\frac{dc_1}{dt}=-\frac1t\bigl(\sqrt3\cdot\frac t2+2\cdot\frac{\sqrt3t}{6}\bigr)+\frac{\sqrt3\thinspace t}{t}=\sqrt3\bigl(1-\frac12-\frac13\bigr)=\frac{\sqrt3}{6}$. The same.

**What S4 did with it.** It dropped the factor $1/t$ and used the constant matrix $-A$ with a learned step. That is a different memory: it is no longer uniform over the whole past. Gu et al. (2023) showed that it still is a polynomial fit, but with a weight that fades exponentially into the past.

In the laboratory we integrate the equation for $N=32$ and compare with the direct fit. The coefficients agree to $4\cdot10^{-5}$, and the 32 numbers restore the test signal with an error of $3\cdot10^{-6}$.

## Discretisation revisited: from zero-order hold to exponential-trapezoidal

We saw that Mamba uses $\Delta_t$ as input factor and not the zero-order-hold value. Is that a mistake? Mamba-3 (Lahoti et al., 2026) gives the clean answer. Write the exact solution over one step, and separate two parts:

```math
h_t=e^{\Delta_tA}h_{t-1}+\int_{t-\Delta_t}^{t}e^{(t-s)A}Bx(s)\thinspace ds .
```

The first part, the fading of the old state, is always computed exactly. Only the integral needs an approximation, because we do not know the input between two tokens. An integral is an area. We can estimate it in different ways.

*Exponential-Euler:* take the height at the right end, where $s=t$ and the exponential is 1, times the width. This gives $\Delta_tBx_t$. It is exactly Mamba's formula. So it is a proper method, not a bug.

*Exponential-trapezoidal:* use both ends. At the left end the exponential is $e^{\Delta_tA}$. With a weight $\lambda_t$ for the right end:

```math
h_t=e^{\Delta_tA}h_{t-1}+(1-\lambda_t)\Delta_te^{\Delta_tA}B_{t-1}x_{t-1}+\lambda_t\Delta_tB_tx_t .
```

For $\lambda_t=\frac12$ this is the usual trapezoid. Mamba-3 lets the token choose $\lambda_t$.

*By hand.* $\dot h=-h+x$ with the rising input $x(t)=t$, start 0, one step of length 1. The exact result is $e^{-1}=0.368$ (check: $h=t-1+e^{-t}$ solves the equation). Zero-order hold with the input at the right end gives $(1-e^{-1})\cdot1=0.632$. Exponential-Euler gives $1$. The trapezoid gives $\frac12\cdot0.368\cdot0+\frac12\cdot1=0.5$, the best of the three.

**How fast does the error fall?** In the laboratory we solve $\dot h=-2h+\sin3t$ up to $t=2$ with the steps 0.1, 0.05 and 0.025. For zero-order hold and exponential-Euler the error halves each time, from about $1.3\cdot10^{-2}$ to $3\cdot10^{-3}$. These are *first-order* methods. For the trapezoid it is divided by four: $1.9\cdot10^{-3}$, $4.7\cdot10^{-4}$, $1.2\cdot10^{-4}$. This is *second order*.

One more consequence: the update now uses the last two inputs. That is a small convolution of width 2. The authors report that it can replace the separate short convolution of the Mamba block. But be careful with the argument. In a language model the step $\Delta_t$ is a gate, not a real time. Smaller integration error does not prove a better language model. Only the experiments can show that.

## State tracking beyond nonnegative eigenvalues

We saw that recurrences need a sign change for parity. Two newer designs go further and stay parallel.

**Several reflections per token.** *DeltaProduct* (Siems et al., 2025) makes $n_h$ delta steps for each token. The transition is a product of $n_h$ matrices $I-\beta_jk_jk_j^\top$. One reflection can swap two numbers. Two reflections can already do a cyclic change of three numbers: $(x,y,z)$, swap the first two to get $(y,x,z)$, swap the last two to get $(y,z,x)$. More steps cost more, and they can follow more complicated changes. The authors report better state tracking and better results on longer inputs than with DeltaNet.

**Rotation with complex numbers.** Mamba-3 uses a complex state: $h_t=a_te^{i\theta_t}h_{t-1}+B_tx_t$. The factor $a_t$ between 0 and 1 fades, and the angle $\theta_t$, computed from the token, rotates. Rotation by half a turn, $\theta=\pi$, is multiplication by $-1$. For parity, turn by $\pi$ at every one. The bits $1,0,1$ give $-1$, $-1$, $+1$: an even number of ones.

*Must the GPU now compute with complex states?* No. Add up all angles, $\Theta_t=\theta_1+\cdots+\theta_t$, and look at the state from a frame that rotates with it: $g_t=e^{-i\Theta_t}h_t$. Insert the recurrence. Because $e^{-i\Theta_t}e^{i\theta_t}=e^{-i\Theta_{t-1}}$, we get

```math
g_t=a_tg_{t-1}+e^{-i\Theta_t}B_tx_t .
```

The fading is real again. Only the input weights $B_t$, and in the same way the output weights $C_t$, are rotated. This is what rotary position embeddings do (Chapter 17), but with angles that depend on the content. So the fast code for the real recurrence can be used. The laboratory confirms the equality to $3\cdot10^{-15}$.

**More work per byte.** When a model generates text, moving the state from memory takes longer than computing with it. Mamba-3 therefore makes the update of the same state use several inputs and outputs at once (*MIMO*: multiple input, multiple output). At 1.5 billion parameters the authors report 0.6 points more average accuracy than Gated DeltaNet, and 1.2 more with MIMO. They also report the perplexity of Mamba-2 with half the state size ([Mamba-3](https://arxiv.org/abs/2603.15569)).

## Hybrid architectures: why a few attention layers suffice

### Recall capacity per layer type

A recurrent layer stores many pairs in one small table. An attention layer stores every key and value separately in its cache. When a query comes, attention can pick out a single token from far back.

The skill that shows the difference is called *associative recall*. The text says "Hakuna Matata means no worries", and a thousand words later "Hakuna Matata means". The model should continue with "no worries". It must find the earlier place and copy what followed. Arora et al. (2023) compared attention with the recurrent and convolutional models of that time. They found that 82 percent of the difference in perplexity came from tokens that need such recall. On a recall test, an attention model with 70 million parameters was better than a convolutional model with 1.4 billion.

*Measured in our laboratory.* We store random pairs with keys of 64 dimensions and count how often the right value comes back.

| Stored pairs | Linear attention, 4,096 numbers | Softmax attention | Numbers in the attention cache |
|---|---|---|---|
| 16 | 100% | 100% | 2,048 |
| 64 | 100% | 100% | 8,192 |
| 256 | 69% | 100% | 32,768 |
| 1,024 | 7% | 100% | 131,072 |

**The idea of a hybrid.** Use recurrent layers for most of the work: they are cheap and handle local structure and slowly changing information. Add a few attention layers for exact recall. One attention layer is a road through which any old token can be reached, and the layers after it can use what it found.

**What does the hybrid save?** Only attention layers have a growing cache. If a share $f$ of the layers uses attention, the growing cache is $f$ times the cache of a pure attention model. Take 48 layers and one attention layer in every four. Then 12 layers have a cache, and it has one quarter of the size. The states of the other 36 layers do not grow.

### What 2024–2026 models chose

The table gives the number of recurrent layers for each full attention layer. We do *not* count MLP layers here. Some papers count them, and then the percentages look much smaller. This is a frequent source of confusion.

| Model | Recurrent layer | Recurrent layers for each attention layer | Reported by the authors |
|---|---|---|---|
| Jamba (2024) | Mamba | 7 | strong results up to 256K tokens |
| Hybrid of Waleffe et al. (2024) | Mamba-2 | about 6 | see below |
| MiniMax-01 (2025) | linear attention | 7 | 456 billion parameters, 1 million tokens of context |
| Nemotron-H (2025) | Mamba-2 | 5 to 6 | up to 3 times faster at similar accuracy |
| Qwen3-Next (2025) | Gated DeltaNet | 3 | the group is repeated 12 times |
| Kimi Linear (2025) | gated delta rule with finer gates | 3 | up to 75% less cache, decoding up to 6 times faster at 1 million tokens |

Samba (2024) goes another way. It alternates Mamba with attention over a sliding window, so no layer has a growing cache.

The most careful comparison is by Waleffe et al. They trained models of the same size (8 billion parameters) on the same data. Pure Mamba models were as good as the Transformer on many tasks, but weaker when something had to be copied from the prompt: finding an entry in a telephone book, or using five examples. Their hybrid has 43 percent Mamba-2, 7 percent attention and 50 percent MLP layers. It beat the Transformer on all 12 standard tasks, by 2.65 points on average. (Among the layers that mix tokens this is $7/(7+43)=14$ percent attention, about one in seven.)

In 2026 the pattern has continued. Qwen3.5 is described as keeping three Gated DeltaNet layers for one attention layer, and Nemotron 3 as a hybrid of Mamba-2 and attention with a mixture of experts ([overview by Raschka](https://magazine.sebastianraschka.com/p/visual-attention-variants)). There is no agreement about the best ratio, or about whether the two kinds should follow each other or run side by side in one layer. Bae et al. (2025) compared both.

**From a Transformer to a hybrid.** One need not start from zero. Wang et al. (2024) replaced most attention layers of a trained model by recurrent layers, took over the projection weights as starting values, and trained the new model to imitate the old one. They kept one quarter of the attention layers. The result matched the original on chat tests. The idea works because the matrices for queries, keys and values have nearly the same meaning in both layer types.

## Between constant and linear memory: log-linear attention

A fixed state is small and forgets. A full cache is exact and grows with every token. Is there something between them?

*Log-linear attention* (Guo et al., 2025) keeps several linear-attention states, each for one segment of the past. The segments have sizes that are powers of two. They follow from writing the length as a binary number. For 1,000 tokens: $1000=512+256+128+64+32+8$. So there are six states. The oldest 512 tokens share one state, the last 8 have one for themselves. Recent text is stored finely and old text coarsely.

*What happens with the next tokens?* It works like counting in binary, where $7+1=8$ turns $111$ into $1000$. When small segments are complete, they are merged into one bigger segment. This data structure is called a *Fenwick tree*. A length $T$ needs at most about $\log_2T$ states. Below 65,536 tokens these are at most 16, as the laboratory checks for every length.

The model can ask each segment separately and weight the answers. During training, all positions together cost about $T\log T$ operations. The authors apply the idea to Mamba-2 and Gated DeltaNet. Whether logarithmic memory is good enough to replace the attention layers of a hybrid is still open.

## Comparing sequence mixers

We now have many ways to move information between positions. The table compares the costs. $L$ is the length, $d$ the width, $w$ the size of the window and $N$ the number of states per channel. $O(\cdot)$ means "grows like".

| Mixer | Training work | Parallel in training? | Memory per sequence when generating | Work per new token | Exact recall from far back |
|---|---|---|---|---|---|
| Softmax attention | $O(L^2d)$ | yes | cache, $O(Ld)$ | $O(Ld)$ | yes, within the context |
| Attention over a window | $O(Lwd)$ | yes | $O(wd)$ | $O(wd)$ | only within the window |
| Classic RNN, LSTM | $O(Ld^2)$ | no, step by step | $O(d)$ | $O(d^2)$ | weak |
| S4, the same at every step | $O(L\log L\cdot d)$ with FFT | yes | $O(Nd)$ | $O(Nd)$ | weak |
| Mamba, linear attention | $O(LNd)$ | yes, scan or chunks | $O(Nd)$ | $O(Nd)$ | limited by the state |

**Memory for a batch, by hand.** Four requests have 32,768 stored tokens each. A layer has eight key-value heads with 128 numbers per vector, and each number takes 2 bytes. A key and a value give the factor 2:

```math
2\cdot4\cdot32{,}768\cdot8\cdot128\cdot2=536{,}870{,}912\text{ bytes}=512\text{ MiB for one layer}.
```

With a window of 4,096 tokens it is one eighth, 64 MiB. A recurrent layer with 1,024 channels, 16 states per channel and 4 bytes per number needs $4\cdot1{,}024\cdot16\cdot4=262{,}144$ bytes, or 0.25 MiB. And this number stays the same for the next million tokens.

This counts only the memory that stays between tokens. Weights and temporary memory come on top. In *training* the picture is different: storing the state at every position would multiply 0.25 MiB by the length.

**Growth is not speed.** Attention does more arithmetic, but with big matrix products, which GPUs do extremely well. Scans spend much time moving data. So for contexts of a few thousand tokens attention is often faster in practice. Recurrent layers win for long contexts and in memory. Always measure on the hardware and the length that you need.

**How to choose in a design interview.** *A sensor that never stops, with an answer needed within milliseconds:* a recurrent model, because its state never grows. *Questions about a document of 100,000 tokens with exact quotations:* attention, or a hybrid, perhaps with retrieval. *Long audio or DNA, mostly local patterns with some far connections:* a state-space model or a hybrid. Then name the test that could prove you wrong, for instance exact copying at the full length.

## Repeating layers: looped transformers

So far a small rule was repeated along *time*, once per token. Now we repeat something else: the *layers*. A normal Transformer with 32 layers has 32 different sets of weights. A *looped transformer* has fewer sets and passes the data through them several times. It is also called a *recurrent-depth* or *recursive* transformer.

Why would one do that? Think of following directions: "from the station go to the church, from the church to the bridge, from the bridge to the school". Each step is the same small action: look up where the present place leads. It seems wasteful to learn this action again in every layer.

### Three numbers that must be kept apart

Let a block have $k$ layers, and let it run $r$ times. Then

```math
\text{stored layers}=k,\qquad\text{effective depth}=k\cdot r,\qquad\text{work per token}\propto k\cdot r .
```

*By hand.* A layer of width $d=4{,}096$ has about $12d^2=201$ million weights (Chapter 16). A normal model with 32 layers has 6.4 billion. A looped model with 8 layers and 4 loops has 1.6 billion. With 2 bytes per weight this is 3.2 GB instead of 12.9 GB. But both execute 32 layers for every token. So the looped model is *smaller*, not *faster*.

**What about the KV cache?** In loop 2 a token must look at what the earlier tokens looked like *in loop 2*. Their states are different in every loop, so the keys and values are too. The cache needs an entry for each layer *and each loop*: again 32 layers, as in the normal model. This surprises many candidates. One can save memory by keeping only the keys and values of the last loop, or of the first. But that changes the computation, and one has to test how much accuracy it costs.

### How a looped model is built

Most designs have three parts. A few layers at the beginning, the *prelude*, turn the tokens into a useful form. The *core* is repeated. A few layers at the end, the *coda*, prepare the prediction. Let $e$ be the output of the prelude and $h_0$ the start of the loop:

```math
h_{i}=\mathrm{core}(h_{i-1},\ e),\qquad i=1,\ldots,r,\qquad\text{prediction}=\mathrm{coda}(h_r).
```

The input $e$ enters again in every loop. This is *input injection*. Without it, the question must survive inside $h$ through all loops, and small errors can wash it away. With it, the model can always read the question again.

Four decisions matter in training.

**How many loops?** If we always train with 4 loops, the model may work only with 4. So some models draw the number at random for each batch. The model *Huginn* (Geiping et al., 2025) draws it with a mean of 32. It has 3.5 billion parameters. With 2 layers of prelude, a core of 4 layers and 2 of coda, 32 loops give $2+4\cdot32+2=132$ executed layers from 8 stored ones.

**Where does the gradient go?** The backward pass needs the stored activations of all loops. This costs as much memory as a really deep network. Huginn sends the gradient only through the last 8 loops. This is *truncated* backpropagation, known from recurrent networks (Chapter 15). It saves memory, but the gradient is no longer exact.

**Which loops get a loss?** We can ask for a prediction only at the end, or after every loop. A loss after every loop makes each loop useful and allows stopping early.

**When to stop?** An easy token may need 1 loop and a hard one 4. A small *halting head* gives after loop $t$ a probability $\lambda_t$ of stopping, if we have not stopped before. The probability of stopping exactly at $t$ is

```math
q_t=\lambda_t\prod_{s< t}(1-\lambda_s).
```

*By hand.* Let $\lambda=(0.2,\ 0.5,\ 1)$. Then $q_1=0.2$, $q_2=0.8\cdot0.5=0.4$ and $q_3=0.8\cdot0.5\cdot1=0.4$. The sum is 1. If the losses after the three loops are $3$, $1$ and $0.5$, the expected loss is $0.2\cdot3+0.4\cdot1+0.4\cdot0.5=1.2$.

If we only minimize this expected loss, the model may soon put all probability on one loop, and the others are no longer trained. So one adds a reward for spreading, the entropy $H(q)=-\sum_tq_t\ln q_t$, with a small weight. The *Ouro* models (Zhu et al., 2025) do this. At run time they stop when the sum $q_1+\cdots+q_t$ passes a threshold. In our example the sums are $0.2$, $0.6$, $1$, and the threshold $0.5$ stops after loop 2.

The idea of halting is old. It appears in adaptive computation time (Graves, 2016) and in the *Universal Transformer* (Dehghani et al., 2018), which shared one layer over the whole depth. One practical problem remains: in a batch, a GPU works on many tokens together. A token that stops early saves time only if the program can really take it out of the batch.

### What looping can do: an experiment

The next program makes the directions example exact. There are 8 places, and each place points to a random place. The model sees the whole table and a starting place, and must answer: where am I after 4 steps? We compare one block used once, four different blocks, and one block used four times.

```python
# One shared block, applied several times, follows a chain of pointers.
import torch, torch.nn as nn, torch.nn.functional as F

class Looped(nn.Module):
    """blocks=1, loops=4: one block used four times. blocks=4, loops=1: four different blocks."""
    def __init__(self, n=8, d=64, blocks=1, loops=4):
        super().__init__()
        self.n, self.loops = n, loops
        self.place, self.target = nn.Embedding(n, d), nn.Embedding(n, d)
        self.query = nn.Parameter(torch.zeros(d))
        layer = lambda: nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.blocks = nn.ModuleList(layer() for _ in range(blocks))
        self.read = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n))
    def forward(self, f, start, loops=None):               # f: [B, n], f[b, i] is where i points to
        table = self.place(torch.arange(self.n)) + self.target(f)
        question = self.place(start)[:, None] + self.query
        e = torch.cat([table, question], 1)                # the input, also added again in every loop
        h, answers = torch.zeros_like(e), []
        for _ in range(loops or self.loops):
            h = h + e
            for block in self.blocks: h = block(h)
            answers.append(self.read(h[:, -1]))
        return answers                                     # one answer after every loop

def batch(size, hops, n=8, gen=None):
    f = torch.randint(0, n, (size, n), generator=gen); start = torch.randint(0, n, (size,), generator=gen)
    x, path = start, []
    for _ in range(hops): x = f.gather(1, x[:, None])[:, 0]; path.append(x)
    return f, start, path

def train(blocks, loops, every_loop, steps=1500, hops=4):
    torch.manual_seed(0); net = Looped(blocks=blocks, loops=loops)
    opt = torch.optim.AdamW(net.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for _ in range(steps):
        f, s, path = batch(256, hops); out = net(f, s)
        loss = (sum(F.cross_entropy(o, p) for o, p in zip(out, path)) / hops if every_loop
                else F.cross_entropy(out[-1], path[-1]))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    return net

def accuracy(net, loops, hops):
    f, s, path = batch(4000, hops, gen=torch.Generator().manual_seed(9))
    with torch.no_grad(): return (net(f, s, loops)[-1].argmax(-1) == path[-1]).float().mean().item()

size = lambda net: sum(p.numel() for p in net.blocks.parameters())
for name, blocks, loops, every in (("one block, once", 1, 1, False), ("four blocks", 4, 1, False),
                                   ("one block, 4 loops", 1, 4, False), ("one block, 4 loops, loss after every loop", 1, 4, True)):
    net = train(blocks, loops, every)
    print(f"{name:42s} block parameters {size(net):6d}  accuracy after 4 hops {accuracy(net, loops, 4):.3f}")
    if every: print("the last model with r loops, asked for r hops:",
                    {r: round(accuracy(net, r, r), 3) for r in (1, 2, 4, 6, 8, 12)})
```

One run gave this result:

| Model | Block parameters | Accuracy after 4 steps |
|---|---|---|
| One block, once | 33,472 | 0.53 |
| Four different blocks | 133,888 | 1.00 |
| One block, four loops | 33,472 | 1.00 |

With one quarter of the parameters the looped model is as good as the deep one. One layer without a loop is not enough. So the *depth of the computation* was needed, not the number of weights.

What if we ask for more steps than it was trained for? The version with a loss after every loop has learned that one loop means one step. We ran it for $r$ loops and asked for $r$ steps. The accuracy was 1.00 up to 4 steps, still 0.98 at 8, but only 0.76 at 12. So it continues beyond its training, and slowly gets worse. Small errors add up, because the state meets values that it never saw in training.

This is one run on a toy task that was made for looping. It shows what is possible. It says nothing about language.

### What theory says, and what large models show

**Theory.** If a problem consists of the same step repeated, a looped model needs weights for only one step. Giannou et al. (2023) constructed a looped transformer with 13 layers that acts like a small programmable computer. Saunshi et al. (2025) showed that a looped model with $T$ loops can imitate $T$ steps of a chain of thought. Such results say that suitable weights *exist*. They do not say that training finds them.

**Experiments with reasoning tasks.** In the same paper by Saunshi et al., adding 32 numbers gave 39 percent accuracy with 2 layers, 99.5 percent with the same 2 layers looped 6 times, and 100 percent with 12 different layers. In a language model with 1 billion parameters, 12 layers looped twice solved 34.3 percent of the mathematical word problems, against 29.3 for 24 different layers. But the looped models were worse in perplexity and in questions about facts.

**Why reasoning but not facts?** Facts have to be stored in weights. Zhu et al. estimate about 2 bits of knowledge per parameter, for looped and normal models alike. Looping adds no parameters, so it adds no room for facts. It adds computation, which helps to *combine* facts. This is the most useful sentence to remember for an interview.

**Large models.** The accuracy of Huginn grows with the number of loops and then stays the same: on the science questions of ARC-Easy it is 49.1, 65.1, 69.5 and 69.9 percent for 4, 8, 16 and 32 loops. Ouro (1.4 and 2.6 billion parameters, 4 loops) reports results like those of normal models about three times as large. That compares models with the same number of *weights*, not the same *work*. With 4 loops, a 1.4-billion model does about as many operations per token as a normal model with 5.6 billion.

**More loops are not always better.** Several studies find that accuracy is best near the number of loops used in training and then falls ([study of released models, 2026](https://arxiv.org/abs/2610.31943)). This is sometimes called *overthinking*. And Lu et al. (2025) looked inside Huginn. They found only small gains from more loops on mathematics, far below those of written reasoning steps, and little sign of a readable chain of thought inside.

**The state of the evidence in 2026.** A [survey](https://arxiv.org/abs/2611.35712) concludes that the benefit depends on which resource is scarce: parameters, training work, or time per token. Many reported differences are small and come without a test of significance. A [small controlled study](https://arxiv.org/abs/2611.29704) (46 to 110 million parameters) found that looping recovers about one third of the gain that really different layers would bring. On the other side, [Loopie](https://arxiv.org/abs/2607.16051), a mixture-of-experts model with 20 billion parameters, stores half as many layers and runs each one twice in a row. It uses the saved memory for other parts of the model, and its authors report results competitive with normal models of its class, though weaker on code.

So the fair question is never "looped or not?". It is: at the same memory, or at the same work, or at the same time per token, which one is better?

## Loops without end: deep equilibrium models

### The fixed point

Repeat one layer with the same input again and again. Often the state changes less and less, and finally it does not change any more. Such a state is a *fixed point*:

```math
z^\star=f(z^\star,x).
```

*By hand.* Let $f(z,x)=0.5z+x$ with $x=1$, and start with 0. The states are $1$, $1.5$, $1.75$, $1.875,\ldots$ They approach 2, and really $0.5\cdot2+1=2$.

A *deep equilibrium model* (DEQ; Bai, Kolter and Koltun, 2019) defines its output as this fixed point. It is like a looped network with infinitely many loops. We may find the point by looping or by a faster equation solver, such as Newton's method.

**When does a fixed point exist?** A safe condition: $f$ is a *contraction*. This means that it brings any two states closer together, by a factor $\kappa< 1$ at least. Then there is exactly one fixed point, and looping finds it from every start. The error after $r$ loops is at most $\kappa^r$ times the error at the start. In the example $\kappa=0.5$: the errors are $2,1,0.5,0.25,\ldots$ With the factor 2 instead of 0.5 the states would explode. Trained networks do not satisfy the condition by themselves, so one adds a penalty or limits the weights.

### The gradient without storing the loops

For training we need to know how $z^\star$ changes when a weight changes. We could backpropagate through all loops, but then we must store all of them. There is a better way.

*Step 1.* The equation $z^\star=f(z^\star,\theta)$ stays true when $\theta$ changes a little. So both sides change by the same amount. The right side changes in two ways, directly through $\theta$ and through $z^\star$:

```math
dz^\star=J\thinspace dz^\star+\frac{\partial f}{\partial\theta}\thinspace d\theta,\qquad J=\frac{\partial f}{\partial z}\Big|_{z^\star}.
```

*Step 2.* Bring $dz^\star$ to one side: $(I-J)\thinspace dz^\star=\frac{\partial f}{\partial\theta}\thinspace d\theta$. So

```math
\frac{dz^\star}{d\theta}=(I-J)^{-1}\frac{\partial f}{\partial\theta}.
```

*Step 3.* We need only the gradient of the loss, not this whole matrix. Let $g=\nabla_zL$ be the gradient at the fixed point. First solve

```math
(I-J^\top)\lambda=g,\qquad\text{then}\qquad\nabla_\theta L=\Bigl(\frac{\partial f}{\partial\theta}\Bigr)^\top\lambda .
```

The first equation can also be solved by looping: $\lambda\leftarrow J^\top\lambda+g$. The second is one normal backward step. This is called *implicit differentiation*. Nothing from the forward loops is stored. The memory is the same for 10 or 1,000 loops.

*Check by hand.* Let $f=wz+x$ with $w=0.5$ and $x=1$. The fixed point is $z^\star=x/(1-w)=2$. Its derivative is $x/(1-w)^2=4$. With the formula: $J=w=0.5$ and $\partial f/\partial w=z^\star=2$, so $2/(1-0.5)=4$. The same.

**The one-step shortcut.** Many models leave out the inverse and use $\lambda=g$. In the example this gives 2 instead of 4: the right direction, but too small. When $J$ is close to 0 the shortcut is good. When it is close to 1 it is poor.

The next program checks both gradients on a small nonlinear layer.

```python
# A deep equilibrium layer: solve for the fixed point, then differentiate the solution, not the loops.
import torch
torch.manual_seed(0); torch.set_default_dtype(torch.float64)
d, W0 = 20, torch.randn(20, 20)
W = (0.8 * W0 / torch.linalg.matrix_norm(W0, 2)).requires_grad_()        # largest stretch 0.8: a contraction
U, x, y = torch.randn(d, 5), torch.randn(5), torch.randn(d)
step = lambda z, W: torch.tanh(W @ z + U @ x)

def solve(W, tol=1e-12):
    z, loops = torch.zeros(d), 0
    with torch.no_grad():                                               # no graph: nothing is stored
        while True:
            new, loops = step(z, W), loops + 1
            if (new - z).norm() < tol: return new, loops
            z = new

z_star, loops = solve(W)
z = z_star.clone().requires_grad_(); out = step(z, W)                   # one step with a graph
dL = z_star - y                                                         # derivative of 1/2 ||z - y||^2
J = torch.autograd.functional.jacobian(lambda v: step(v, W), z_star)
lam = torch.linalg.solve(torch.eye(d) - J.T, dL)                        # (I - J^T) lam = dL
implicit, = torch.autograd.grad(out, W, grad_outputs=lam, retain_graph=True)
one_step, = torch.autograd.grad(out, W, grad_outputs=dL)                # the shortcut: replace the inverse by I

z = torch.zeros(d)
for _ in range(loops): z = step(z, W)                                   # reference: backpropagate through every loop
unrolled, = torch.autograd.grad(0.5 * ((z - y) ** 2).sum(), W)
cos = torch.nn.functional.cosine_similarity
print("loops to the fixed point:", loops, " largest singular value of J:", round(torch.linalg.matrix_norm(J, 2).item(), 2))
print("implicit against unrolled gradient, relative error: %.1e" % ((implicit - unrolled).norm() / unrolled.norm()))
print("one-step gradient: cosine with the exact one %.2f, length ratio %.2f" %
      (cos(one_step.flatten(), unrolled.flatten(), 0), one_step.norm() / unrolled.norm()))
torch.set_default_dtype(torch.float32)
```

The fixed point was reached after 16 loops. The implicit gradient agreed with backpropagation through all loops up to $2.5\cdot10^{-12}$. The one-step gradient pointed in almost the same direction (cosine 0.98), with 94 percent of the length. That good result has a reason: the largest stretch of $J$ was only 0.27 here.

**What are they used for?** The original paper reports up to 88 percent less training memory at an accuracy similar to that of normal deep networks. The price is time. The solver may need many loops, and their number often grows during training. In 2026 the idea has come back for language models: [Attractor Models](https://arxiv.org/abs/2605.12466) use a fixed point and an implicit gradient in place of a fixed number of loops. The results so far are the authors' own.

## Reasoning in hidden states

### From written steps to hidden steps

A reasoning model writes its steps as text (Chapter 36). Each step passes through a narrow gate: one token out of, say, 50,000. That is at most $\log_250{,}000=15.6$ bits. The hidden state behind it has thousands of numbers. Why not pass on the hidden state itself?

This is the idea of *Coconut*, "chain of continuous thought" (Hao et al., 2024). In the reasoning phase the model does not choose a token. Its last hidden state is used directly as the *input embedding* of the next position. After a fixed number of such hidden thoughts, the model returns to normal text and gives the answer.

**How is it trained?** Nobody can write down the correct hidden thoughts. The authors start with normal written reasoning. Then they replace the first written step by hidden thoughts, later the first two, and so on, until no written step is left. The loss counts only the remaining text. The model must learn hidden thoughts that make the remaining text likely. For $n$ hidden thoughts one needs $n+1$ forward passes one after the other, because each thought is the input of the next.

**What came out?** The table shows the accuracy in percent and, in brackets, the number of generated tokens.

| Task | Written steps | No steps | Hidden thoughts |
|---|---|---|---|
| GSM8K, school mathematics | 42.9 (25.0) | 16.5 | 34.1 (8.2) |
| ProsQA, logic with planning | 77.5 (49.4) | not compared here | 97.0 (14.2) |

On school mathematics hidden thoughts need fewer tokens but are clearly less accurate than written steps. On the planning task they look much better. But read the control experiment too. The same training schedule with a meaningless "pause" token in place of the thoughts reached 96.6 percent on this task. So most of that gain comes from the training schedule, not from the hidden thoughts. This is a good example of why a control matters.

### Small recursive reasoners

A second line of work trains very small networks for one kind of puzzle. The *Hierarchical Reasoning Model* (HRM; Wang et al., 2025) has 27 million parameters and learned from about 1,000 examples per task. The *Tiny Recursive Model* (TRM; Jolicoeur-Martineau, 2025) simplified it to one network with 2 layers and 7 million parameters.

TRM keeps two things: a present answer $y$ and a scratch pad $z$. It repeats: improve the scratch pad 6 times by looking at the question, the answer and the pad. Then improve the answer once. The whole procedure runs up to 16 times, with a loss after each round, so the network learns to *repair* an answer. A halting head says when to stop.

The author reports for very hard Sudoku puzzles 87.4 percent, against 55.0 for HRM. On the ARC-AGI-1 test of abstract patterns it was 45 against 40 percent, and on ARC-AGI-2 it was 8 against 5. One change was especially important. With the one-step gradient from the last section the Sudoku accuracy was 56.5 percent. With backpropagation through a full round of recursion it was 87.4.

**What should we conclude?** Be careful. A [later analysis](https://arxiv.org/abs/2512.11847) took the ARC results apart. The model gets a learned code for each puzzle, and it votes over 1,000 changed copies of the puzzle. Without voting the accuracy fell from 40.0 to 29.3 percent. With a wrong puzzle code it fell to 0. And after the *first* recursion step it already had 94 percent of its final accuracy. So a large part of the success comes from the data preparation, the voting and the puzzle code. These models are strong solvers for one family of puzzles. They are not small replacements for language models.

### Which kind of extra thinking?

| Method | What is repeated | Can we read the steps? | Main cost | Solid evidence for |
|---|---|---|---|---|
| Written reasoning (Chapter 36) | the whole model, once per token | yes, but the text need not be faithful | many tokens, long cache | broad gains in mathematics and code |
| Looped transformer | some layers, inside one token | no | work and cache per loop | the same quality with fewer parameters on some tasks |
| Deep equilibrium model | one block until nothing changes | no | time of the solver | less training memory |
| Hidden thoughts | the whole model, with states in place of tokens | no | training in sequence | fewer tokens on some tasks |
| Small recursive reasoner | a tiny network on a whole answer | partly, the answers between the steps | training for one task family | puzzles with fixed form |

There is also a question of safety. Written steps can be checked by a person or by a program, even if they are not always an honest report. Hidden steps cannot. If you propose hidden reasoning in an interview, say how you would monitor it.

## Neural ordinary differential equations

### From residual networks to ODEs

A residual layer adds something to its input: $h_{k+1}=h_k+f_\theta(h_k,t_k)$. Here $t_k$ is the number of the layer. Write the step size 1 in front of $f_\theta$. Then it looks exactly like one step of forward Euler for the equation

```math
\frac{dh}{dt}=f_\theta(h(t),t).
```

An *ordinary differential equation* (ODE) says how fast a quantity changes at each moment. A *neural ODE* (Chen et al., 2018) takes the comparison seriously. A network $f_\theta$ gives the *velocity* of the hidden state. The state starts at $h(t_0)$, the input, and flows until $t_1$. A numerical solver computes where it arrives. There are no separate layers any more. "Depth" has become time, and the solver decides how many steps it needs for the wanted accuracy.

This is also the last step of our series: many different layers, then one layer in a loop, now a loop with infinitely small steps. The difference is that the weights may still depend on the time $t$.

**Is the answer unique?** Yes, if the velocity changes smoothly enough. The exact condition: $f$ is continuous in $t$, and two nearby states have nearby velocities, $\Vert f(h,t)-f(h',t)\Vert\le K\Vert h-h'\Vert$ with a fixed number $K$. This is called *Lipschitz continuous*. The theorem of Picard and Lindelöf then says that there is exactly one solution through each point. Networks with ReLU, tanh and finite weights satisfy the condition in $h$.

**Consequence: paths cannot cross.** Suppose that two paths met at one point at the same time. From there on both would have to follow the one unique solution, forward and backward. So they were the same path all along. For this reason a neural ODE cannot learn every function. In one dimension it cannot send $1$ to $-1$ and $-1$ to $1$, because the two paths would have to pass through each other. The way out is an *augmented* neural ODE (Dupont et al., 2019): add extra dimensions that start with 0. In a plane, the two points can walk around each other, as in a half turn.

### Numerical solvers

A solver goes in steps of length $\Delta t$. The methods differ in how they estimate the average velocity during one step. We use $\dot h=-2h$ with $h=1$ and $\Delta t=0.5$ as an example. The exact value after the step is $e^{-1}=0.3679$.

**Forward Euler** uses the velocity at the start: $h_{n+1}=h_n+\Delta t\thinspace f(h_n,t_n)$. *By hand:* $1+0.5\cdot(-2)=0$. Very rough.

**The midpoint method** first makes a trial step to the middle, and uses the velocity *there* for the whole step. With $k_1=f(h_n,t_n)$:

```math
k_2=f\Bigl(h_n+\tfrac{\Delta t}{2}k_1,\ t_n+\tfrac{\Delta t}{2}\Bigr),\qquad h_{n+1}=h_n+\Delta t\thinspace k_2 .
```

*By hand:* $k_1=-2$. The middle state is $1+0.25\cdot(-2)=0.5$. There $k_2=-1$. The result is $1-0.5=0.5$. Better.

**Classical Runge-Kutta (RK4)** looks at four velocities: one at the start, two in the middle, one at the end. The middle ones count double.

```math
k_3=f\Bigl(h_n+\tfrac{\Delta t}{2}k_2,\ t_n+\tfrac{\Delta t}{2}\Bigr),\qquad k_4=f(h_n+\Delta t\thinspace k_3,\ t_n+\Delta t),
```

```math
h_{n+1}=h_n+\tfrac{\Delta t}{6}(k_1+2k_2+2k_3+k_4).
```

*By hand:* $k_1=-2$ and $k_2=-1$ as before. $k_3=-2(1-0.25)=-1.5$. $k_4=-2(1-0.75)=-0.5$. The result is $1+\frac{0.5}{6}(-2-2-3-0.5)=0.375$. Close to $0.3679$.

**The order of a method.** For Euler, one step has an error like $\Delta t^2$. A fixed interval needs a number of steps like $1/\Delta t$. Together the final error is like $\Delta t$: *order 1*. Half the step gives half the error. Midpoint has order 2: half the step, a quarter of the error. RK4 has order 4: one sixteenth. This holds for smooth functions and steps that are small enough.

**Adaptive steps.** How large should the step be? A common solver (Dormand-Prince) computes two answers of different order from the same velocities. Their difference estimates the error. If it is too large, repeat with a smaller step. If it is very small, take a larger step next. The cost of a neural ODE is counted in calls of the network, the *number of function evaluations* (NFE). It often grows during training, because the learned flow becomes more complicated. So always report accuracy *together with* NFE.

**Stiffness.** Some systems have a very fast part and a slow part. The fast part dies out at once, and after that we would like large steps. But an explicit method cannot take them. Look at $\dot h=\lambda h$ with negative $\lambda$. Euler multiplies by $1+\lambda\Delta t$ in each step. To shrink, this factor must lie between $-1$ and $1$, so $\Delta t< 2/|\lambda|$. For $\lambda=-1000$ the step must be below $0.002$, for ever, although nothing interesting happens any more.

*Backward Euler* uses the velocity at the *end* of the step: $h_{n+1}=h_n+\Delta t\thinspace\lambda h_{n+1}$. Solve for the new value: the factor is $1/(1-\lambda\Delta t)$. It lies between 0 and 1 for every step size. The method is always *stable* here. It is not always *accurate*, and for a network as velocity one must solve an equation in each step.

### Backpropagating through a solver: the adjoint method

How do we get the gradient for training? There are two ways.

*First compute, then differentiate.* Backpropagate through all operations of the solver. (The literature says *discretize-then-optimize*.) The gradient is exact for the numbers that were really computed. But all steps must be stored.

*First differentiate, then compute.* Find an equation for the gradient itself and solve it with a solver. (*Optimize-then-discretize*.) This is the *adjoint method*.

**Derivation.** Let $h$ have $d$ numbers and $\theta$ have $p$ numbers. The loss $L$ depends only on the final state $h(t_1)$. We ask: how does the loss change if we push the state at time $t$? Call this gradient $a(t)=\nabla_{h(t)}L$, a column of $d$ numbers. It is called the *adjoint*. We need two tables of derivatives: $J_h=\partial f/\partial h$ of size $d\times d$ and $J_\theta=\partial f/\partial\theta$ of size $d\times p$.

*Step 1: one short step.* From $t$ to $t+\Delta t$ the state becomes $h+\Delta t\thinspace f(h)$. Its derivative with respect to $h$ is $I+\Delta t\thinspace J_h$. The chain rule sends a gradient back with the transpose (Chapter 2):

```math
a(t)=a(t+\Delta t)+\Delta t\thinspace J_h^\top a(t+\Delta t)+\text{terms like }\Delta t^2 .
```

*Step 2: make the step small.* Bring $a(t+\Delta t)$ to the left, divide by $\Delta t$, and let $\Delta t$ go to 0. The left side becomes $-\dot a$. So

```math
\dot a(t)=-J_h^\top a(t),\qquad a(t_1)=\nabla_{h(t_1)}L .
```

We know $a$ at the *end* and solve backward in time, just as in normal backpropagation.

*Step 3: the parameters.* They act in every short step. In one step, a change $d\theta$ moves the state by $\Delta t\thinspace J_\theta\thinspace d\theta$. This contributes $\Delta t\thinspace J_\theta^\top a$ to the gradient. Add all steps:

```math
\nabla_\theta L=\int_{t_0}^{t_1}J_\theta^\top a(t)\thinspace dt .
```

(If the start $h(t_0)$ or the loss also contains $\theta$, their usual gradients are added.) We never build the tables $J_h$ and $J_\theta$. We need only products of their transposes with $a$. One backward call of the network gives both.

*Check by hand.* Take $\dot h=\theta h$ from 0 to 1 and $L=h(1)$. The solution is $h(t)=h_0e^{\theta t}$, so the true gradient is $\partial L/\partial\theta=h_0e^\theta$. With the adjoint: $J_h=\theta$ and $a(1)=1$, so $a(t)=e^{\theta(1-t)}$. And $J_\theta=h(t)$. The integral is $\int_0^1h_0e^{\theta t}e^{\theta(1-t)}\thinspace dt=\int_0^1h_0e^\theta\thinspace dt=h_0e^\theta$. The same. ([Chen et al., Section 2](https://proceedings.neurips.cc/paper_files/paper/2018/file/69386f6bb1dfed68692a24c8686939b9-Paper.pdf#page=2))

**Where is the catch?** The tables depend on $h(t)$, so the backward solver needs the states. The original idea is to compute them again by running the ODE backward. Then nothing is stored. But a system that forgets its start when it runs forward *enlarges* errors when it runs backward. With $\dot h=-10h$ over one time unit, an error grows by $e^{10}=22{,}026$. The gradient then belongs to a wrong path. The remedy is to store the state at some points on the way, called *checkpoints*, and to compute only the short pieces between them again.

Remember also that the two ways give two slightly different gradients. The first belongs to the *computed* solution, the second approximates the gradient of the *true* solution. With a loose tolerance they can differ clearly. The same equations are used in simulation and scientific computing (Chapter 56).

### Continuous normalizing flows

Start with random points from a simple distribution, and let every point flow with a velocity $f(z,t)$. The cloud of points changes its shape. A *continuous normalizing flow* uses this to build complicated distributions, and it can compute the density of each point. (Chapter 24 uses the same formula for diffusion models.)

*Step 1.* In a short step the map is $z\mapsto z+\Delta t\thinspace f$, with derivative $I+\Delta t\thinspace J$, where $J=\partial f/\partial z$. The determinant of this matrix says by what factor a small volume grows. For a $2\times2$ matrix it is

```math
(1+\Delta t\thinspace J_{11})(1+\Delta t\thinspace J_{22})-\Delta t^2J_{12}J_{21}=1+\Delta t\thinspace(J_{11}+J_{22})+\text{terms like }\Delta t^2 .
```

Only the sum of the diagonal matters, the *trace*. In more dimensions it is the same, because every other product contains at least two factors $\Delta t$.

*Step 2.* The same probability now fills a different volume. If the volume grows, the density falls by the same factor. In logarithms, with $\log(1+x)\approx x$:

```math
\frac{d\log p(z(t))}{dt}=-\mathrm{tr}(J).
```

*Check.* The flow $\dot z=2z$ in one dimension stretches everything by $e^{2t}$. The density must fall by this factor, so its logarithm falls by $2t$. The formula says the same: the trace is 2.

**The trace in high dimensions.** To get every diagonal entry we would need $d$ backward calls. *Hutchinson's estimator* needs one. Draw random signs $\epsilon_i=\pm1$ and compute $\epsilon^\top J\epsilon=\sum_{ij}\epsilon_iJ_{ij}\epsilon_j$. For $i=j$ we have $\epsilon_i^2=1$, so the diagonal stays. For $i\ne j$ the signs are independent, and the average is 0. So the average is the trace.

*By hand.* Let $J$ have the rows $(1,2)$ and $(4,3)$. The trace is 4. Equal signs give $1+2+4+3=10$. Different signs give $1-2-4+3=-2$. The average of $10$ and $-2$ is 4. Correct on average, but one sample can be far away.

Training such a flow by likelihood needs a solver in each training step. *Flow matching* (Chapter 24) learns the velocity by simple regression instead and needs the solver only for sampling.

### Neural CDEs, latent ODEs, and neural SDEs

Medical measurements come at irregular times. A normal recurrent network does not know whether an hour or a week has passed. Three models handle this.

A **latent ODE** reads all observations with an encoder and guesses a distribution for a hidden starting state. From a sample of it, an ODE runs forward, and a decoder predicts the measurement at any wanted time. After the start, new data cannot change the path.

A **neural controlled differential equation** (CDE) lets the data steer the state all the time. Connect the observations to a continuous path $X(t)$, for example by straight lines. If $X$ has $m$ numbers and the state has $d$, the network returns a matrix $F_\theta(h)$ of size $d\times m$, and

```math
\dot h(t)=F_\theta(h(t))\thinspace\dot X(t).
```

The state moves when the input moves.

*By hand.* A sensor reads 3 at time 0, 7 at time 2 and 6 at time 5. Let $X$ contain the time and the reading, let $F=(0.5,\ 2)$ be constant, and let $h(0)=0$. From 0 to 2 the time changes by 2 and the reading by 4: $h$ changes by $0.5\cdot2+2\cdot4=9$. From 2 to 5 the time changes by 3 and the reading by $-1$: $h$ changes by $1.5-2=-0.5$. So $h(5)=8.5$. Because the time is part of $X$, the state also changes when the reading stays the same.

A warning for real-time use: a straight line between two observations uses the *later* one. In live operation it has not arrived yet. One then needs an interpolation that uses only the past.

A **neural stochastic differential equation** (SDE) adds noise: $dh=f(h,t)\thinspace dt+g(h,t)\thinspace dW_t$. The function $f$ gives the direction and $g$ the strength of the noise. $W_t$ is Brownian motion: during a time $\Delta t$ it changes by a normal random number with variance $\Delta t$. The same start can lead to different paths, so the model can express uncertainty about the future.

### Regularizing the dynamics

Each call of $f$ costs time. We want flows that are easy to solve. One penalty is the *kinetic energy* $\int\Vert f(h(t),t)\Vert^2\thinspace dt$. *Why does it help?* Go from 0 to 2 in one time unit. With constant velocity 2 the energy is 4. If you stand still for half the time and then move with velocity 4, it is $16\cdot0.5=8$. So the penalty prefers straight and steady paths, and these need few steps. A second penalty makes the entries of the Jacobian small, so that the velocity changes slowly in space. Penalties cost time in training. Judge them by accuracy and NFE at the tolerance that you will really use.

## Implementation laboratory

The first program tests the main claims of the chapter. It checks that recurrence, convolution and FFT give the same output, that the parallel scan agrees with the loop, that rounding to bf16 changes a long sum, that linear attention can be computed with a state, that the adjoint gradient agrees with automatic differentiation, and that Hutchinson's estimator finds the trace.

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

The second program prints the numbers that the text quotes from "the laboratory". It checks the Legendre identity and the HiPPO equation, the order of the three discretisations, the equality of the complex state and the real recurrence with rotated weights, the recall table for linear and softmax attention, and the segments of log-linear attention.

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

**Interview prompt.** Integrate $\dot h=-2h$ from $h(0)=1$ to time 1 with Euler, midpoint and RK4. How do you find out whether your solver has the expected order? Then change the equation to $\dot h=\theta h$ and check the gradient with respect to $\theta$. Finally: why can an explicit solver fail on a stable system with the rates $-1$ and $-1000$?

**Worked answer.** *The order.* The exact result is $e^{-2}$. Compute the error, halve the step, compute it again. For a method of order $q$ the error falls by about $2^q$: by 2, 4 and 16 here. Try several step sizes. With large steps the rule does not hold yet, and with tiny steps rounding errors dominate.

*The gradient.* The exact result at time 1 is $e^\theta$, and its derivative is also $e^\theta$. Automatic differentiation gives the derivative of the *numerical* solution. So it must approach $e^\theta$ when the step shrinks, with the same order.

*The failure.* With the step $0.01$ Euler multiplies the slow part by $0.99$ and the fast part by $1-10=-9$. The fast part explodes, although the true solution fades. The step must be below $2/1000=0.002$. Backward Euler at $0.01$ multiplies the fast part by $1/11$ and is stable. Stable does not mean accurate, so check the error separately.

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

These are short answers for a first round. The hard questions after them go deeper.

**"How can a state-space model be both a recurrence and a convolution?"** The state is updated by $h_t=\bar Ah_{t-1}+\bar Bu_t$, and the output is $y_t=Ch_t$. An input that is $k$ steps old has been multiplied by $\bar A$ exactly $k$ times. So $y_t=\sum_kC\bar A^k\bar Bu_{t-k}$. That is a convolution with the fixed weights $C\bar A^k\bar B$. For training we compute it in parallel with the FFT. For generation we use the recurrence, which needs only the state.

**"What does selectivity add in Mamba, and what does it cost?"** The step and the input and output weights depend on the token. So the model can ignore a filler word or erase its memory at a new topic. The price: the weights are no longer the same at every position, so there is no convolution and no FFT. Training needs a parallel scan and a special GPU program.

**"Why can a linear recurrence be computed in parallel?"** Each step multiplies and adds. Two such steps together are again one step of this kind. We can therefore join steps in a tree, before we know the state. For $L$ steps the tree has about $\log_2L$ levels.

**"Mamba or Transformer for an assistant with a long context?"** First ask what the user needs. Exact quotations from far back need attention, whose cache grows with the text. A fixed state is cheap, but it cannot store any text of any length. A hybrid with a few attention layers is often the best start. I would test exact recall at the full length and measure time and memory.

**"Derive the adjoint method."** Let $a(t)$ be the gradient of the loss with respect to the state $h(t)$. A short step has the derivative $I+\Delta t\thinspace J_h$. The chain rule gives $a(t)=(I+\Delta t\thinspace J_h)^\top a(t+\Delta t)$. For small steps this becomes $\dot a=-J_h^\top a$, solved backward from the end. The parameters act in every step, so their gradient is the integral of $J_\theta^\top a$. The states on the way are computed again or read from checkpoints.

**"Why can't a neural ODE represent $x\mapsto-x$ in one dimension?"** The path from 1 to $-1$ and the path from $-1$ to 1 would have to cross. At the crossing one point would have two futures, but the solution is unique. With one extra dimension the paths can go around each other.

**"What is a looped transformer, and what does it save?"** It uses the same layers several times. It saves parameters. It does not save computation, because every loop is executed, and it does not save cache, because every loop has its own keys and values. The hope is that repeated steps of reasoning can share the same weights.

## Hard interview questions with worked answers

Some research groups work directly on these models. Their interviewers want to see three things: can you derive the step formulas, do you understand parallel algorithms, and do you know the limits of a fixed memory?

**Q1 (math). "Discretize $\dot h=Ah+Bx$ with zero-order hold and compare with Euler's method."** *Step 1.* Hold $x$ constant during the step of length $\Delta$. The exact solution is $h_{k+1}=e^{\Delta A}h_k+\bigl(\int_0^\Delta e^{sA}\thinspace ds\bigr)Bx_k$.

*Step 2.* If $A$ has an inverse, the integral is $A^{-1}(e^{\Delta A}-I)$. For a diagonal entry $a$ we get the factors $e^{\Delta a}$ and $(e^{\Delta a}-1)/a$.

*Step 3.* Euler has the factors $1+\Delta a$ and $\Delta$. For small $\Delta a$ both methods agree, since $e^{\Delta a}\approx1+\Delta a$.

*Step 4: the difference.* Take $a=-100$ and $\Delta=0.05$. Euler multiplies by $1-5=-4$ and explodes. The exact factor is $e^{-5}=0.0067$. For negative $a$ the exact factor is between 0 and 1 for every step. Add one honest remark: this says that an old state fades. A very large input can still make the state large.

**Q2 (math). "How do you compute $h_t=a_th_{t-1}+b_t$ for all $t$ in parallel?"** Write step $t$ as the pair $(a_t,b_t)$. First $(a,b)$, then $(a',b')$: this gives $a'(ah+b)+b'$, so the pair $(a'a,\ a'b+b')$. The operation is associative, so a parallel scan gives all prefixes. With the start 0, $h_t$ is the second number of prefix $t$.

There are two well-known scans. Hillis-Steele needs $\log_2n$ rounds and updates all positions each time, so its work is $n\log n$. Blelloch's needs about twice as many rounds, but its total work is only proportional to $n$.

*A good follow-up is: why diagonal transitions?* With full matrices, each joining would need a matrix product, $N^3$ operations instead of $N$. With diagonal ones everything is done entry by entry. *And why is memory the real problem?* For a batch $B$, length $L$, $D$ channels and $N$ states, the table of all states has $B\cdot L\cdot D\cdot N$ numbers. Mamba's GPU program never writes it to the slow memory.

**Q3 (depth). "Why is the transition diagonal, and how do you keep it stable?"** *Cost.* A full matrix costs $N^2$ per step, a diagonal one $N$. The first S4 used a structured matrix and a complicated algorithm. Later work showed that a diagonal matrix with good starting values is about as accurate.

*Stability.* We need $|\bar a|< 1$. With $\bar a=e^{a\Delta}$ this means that the real part of $a$ is negative. Train a free number $\alpha$ and use $a=-e^\alpha$. Then no update can make it unstable.

*Starting values.* The size of $a\Delta$ fixes the half-life. Spread the values geometrically, for example half-lives of 1, 10, 100 and 1,000 steps. Then the layer has fast and slow memories from the beginning. Complex values add oscillations, useful for sound. Mamba uses real ones.

**Q4 (depth). "What can attention do that a fixed state cannot?"** Return any earlier detail exactly. The argument is counting. A state of $s$ bits has $2^s$ possible values. There are more texts than this once the text has more than $s$ bits. So two texts share a state, and the model cannot repeat both.

Attention keeps all keys and values. Its memory grows with the text, so the argument does not stop it. Jelassi et al. (2024) show for one construction that a Transformer with two layers can copy very long strings, while state-space models are limited by the size of the state. They also find in experiments that Transformers learn copying and telephone-book tasks faster.

The practical answer is a hybrid: many recurrent layers and a few attention layers. Say also what the counting argument does *not* say. It does not say that a fixed state is bad for summaries, style or slowly changing facts.

**Q5 (depth). "What does 'selective' mean in Mamba, and what does it cost?"** In S4 the numbers $\Delta$, $B$ and $C$ are the same for all tokens. In Mamba they are computed from the token: $h_t=e^{\Delta_tA}h_{t-1}+\Delta_tB_tx_t$ and $y_t=C_th_t$. A large $\Delta_t$ erases the old state and writes the new token. A small one ignores the token. This is what the gates of an LSTM do.

The cost is the convolution form. It needs equal weights at all positions. Training now uses a scan. Mamba-2 goes a step back: all states of a head share one fading factor. Then the layer can be written as linear attention with a fading mask and computed in chunks with matrix products.

**Q6 (math). "Show that causal linear attention is a recurrence with a matrix as state."** Without the normalizer, the output is $y_t=\sum_{j\le t}\bigl(\phi(q_t)^\top\phi(k_j)\bigr)v_j$. The query does not depend on $j$, so we take it out of the sum: $y_t^\top=\phi(q_t)^\top S_t$ with $S_t=\sum_{j\le t}\phi(k_j)v_j^\top$. The sum up to $t$ is the sum up to $t-1$ plus one term: $S_t=S_{t-1}+\phi(k_t)v_t^\top$. The size of $S$ does not depend on the length.

Then show the family. Multiply the old state by $\gamma$: RetNet. Make $\gamma$ depend on the token: gated linear attention and Mamba-2. Write the *error* instead of the value: DeltaNet. For training, use the matrix form inside chunks and the state between chunks.

**Q7 (math). "Derive the change of the log-density in a continuous normalizing flow."** *Step 1.* Probability is not created or lost. This is the *continuity equation*: $\partial_tp+\nabla\cdot(pf)=0$. The divergence $\nabla\cdot(pf)$ measures how much flows out of a point.

*Step 2.* Use the product rule: $\nabla\cdot(pf)=\nabla p\cdot f+p\thinspace\nabla\cdot f$. Divide the equation by $p$: $\partial_t\log p=-\nabla\log p\cdot f-\nabla\cdot f$.

*Step 3.* Now move with the point. Its log-density changes because time passes and because the point moves: $\frac{d}{dt}\log p(z(t),t)=\partial_t\log p+\nabla\log p\cdot f$. Insert step 2. The terms with $\nabla\log p$ cancel, and $-\nabla\cdot f=-\mathrm{tr}(\partial f/\partial z)$ remains.

*Check.* For $f=Az$ the log-density changes by $-t\thinspace\mathrm{tr}(A)$. The map is $e^{tA}$, whose determinant is $e^{t\thinspace\mathrm{tr}(A)}$. Both agree. In high dimensions estimate the trace with Hutchinson's method.

**Q8 (depth). "The adjoint method needs constant memory for neural ODEs. What is the catch?"** The backward equation needs the states $h(t)$. The method computes them again by running the ODE backward. If the forward system pulls paths together, the backward system pushes them apart. An error grows as fast as it shrank before. With $a=-15$ over one time unit the factor is $e^{15}=3.27$ million. The gradient then belongs to a wrong path. Gholami et al. (2019) showed such errors.

There are two remedies. Store some states as checkpoints, and compute only short pieces again. Or backpropagate through the operations of the solver. This is exact for the computed solution, and costs memory. Name also the second cost: the backward solver chooses its own steps and is often slower than the forward one.

**Q9 (debugging). "Training a neural ODE becomes slower and slower. What is happening?"** Look at the number of function evaluations (NFE). An adaptive solver takes smaller steps when the flow becomes more curved or stiff. The loss rewards accuracy, but nothing punishes complicated paths. So NFE grows.

First plot NFE during training to confirm this. Then try: a penalty on the kinetic energy and on the Jacobian (Finlay et al., 2020), a looser tolerance during training, or a solver with fixed steps. After each change check the accuracy again with a *tight* tolerance. Otherwise you do not know whether the model or the solver is responsible. For generative models, flow matching avoids the solver in training.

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

**Q10 (math). "Why does DeltaNet recall better than linear attention? Use the regression view."** Both store pairs in a matrix $S$ that should satisfy $Sk_i\approx v_i$. The best matrix is $\bigl(\sum_iv_ik_i^\top\bigr)\bigl(\sum_ik_ik_i^\top\bigr)^{-1}$. Linear attention has only the first factor. That is correct for perpendicular keys of length 1. Otherwise the answer for $k_i$ contains the other values, each multiplied by $k_j^\top k_i$.

The delta rule makes a gradient step on the present pair: $S\leftarrow S(I-\beta kk^\top)+\beta vk^\top$. It removes what the memory said before for this key, and then writes the new value. So leaks become smaller and old values can be replaced. The limit is the same for both: about $d_k$ arbitrary pairs.

**Q11 (depth). "Mamba cannot compute parity, but DeltaNet with $\beta$ up to 2 can. Explain."** Parity needs one bit of memory that changes with every one in the input. With a sign as memory, we need a multiplication by $-1$. Mamba's factors $e^{\Delta a}$ are always between 0 and 1, so the sign never changes. The delta rule multiplies the direction of the key by $1-\beta$. For $\beta=2$ this is $-1$.

Be exact about the claim. The theorem speaks about linear recurrences with finite precision and all lengths. A complete Mamba network contains other layers and may solve short lengths. To use the wider range, one only changes the output range of the network that computes $\beta$, from 0 to 1 into 0 to 2.

**Q12 (math). "Show that TTT-Linear with one token per step is the delta rule. What does TTT-MLP change?"** The loss for token $t$ is $\frac12\Vert Wk_t-v_t\Vert^2$, with $k_t=\theta_Kx_t$ and $v_t=\theta_Vx_t$. Its gradient is the error times the input: $(Wk_t-v_t)k_t^\top$. One step of size $\eta$ gives

```math
W-\eta(Wk_t-v_t)k_t^\top=W(I-\eta k_tk_t^\top)+\eta v_tk_t^\top .
```

This is the delta rule with $\beta=\eta$. (If the loss is written without $\frac12$, then $\beta=2\eta$.)

TTT-MLP uses a small nonlinear network as memory. It can store relations that no matrix can. But the simple formula for many steps at once is lost, because the gradient now depends on the present weights in a nonlinear way. So it updates once per block of tokens.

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

**Q13 (math). "Where does the HiPPO matrix come from?"** Describe the whole past by a polynomial. The coefficients are averages: $c_n(t)=\frac1t\int_0^tf(s)\thinspace g_n(s/t)\thinspace ds$ with orthonormal Legendre polynomials $g_n$. Now differentiate. The time stands in three places.

*The factor* $1/t$ gives $-c_n/t$. *The upper limit* gives $\sqrt{2n+1}\thinspace f(t)/t$, because $g_n(1)=\sqrt{2n+1}$. *The argument* $s/t$ gives the average of $-u\thinspace g_n'(u)$. This function is again a polynomial of degree $n$: $u\thinspace g_n'=n\thinspace g_n+\sum_{k< n}\sqrt{(2n+1)(2k+1)}\thinspace g_k$.

Together: $\dot c=-\frac1tAc+\frac1tBf$. The diagonal of $A$ is $n+1$, below it stand the numbers $\sqrt{(2n+1)(2k+1)}$, and above it zeros. The simplest case $n=0$ is easy to remember: $\dot c_0=(f-c_0)/t$, the running average.

**Q14 (depth). "Mamba uses $\Delta B$ as input factor, not zero-order hold. Is that a bug?"** No. It is a different approximation of the same integral, called exponential-Euler: take the value at the right end times the width. The fading of the old state is still exact.

*How large is the difference?* Zero-order hold is smaller by the factor $(1-e^{-\Delta|a|})/(\Delta|a|)$. For $\Delta|a|=0.1$ this is 0.95, for 2 it is 0.43. The input weight $B_t$ is learned and can take over a part of this factor. Both methods are of order 1.

*Is there something better?* The trapezoid uses both ends of the step and has order 2. Mamba-3 uses it with a learned weight. The update then sees the last two tokens. Whether this helps a language model must be measured, because its steps are gates and not real time.

**Q15 (design). "How many attention layers does a hybrid need, and where?"** Start with the workload. How often must the model repeat something exactly, and from how far back? A state with 64 key dimensions holds about 64 pairs. In our test it recalled 69 percent of 256 and 7 percent of 1,024. An attention layer recalls all of them.

Released models use one attention layer for every 3 to 7 recurrent ones. (Do not mix this with percentages that also count the MLP layers.) The growing cache shrinks by the same share: one in four means one quarter.

Spread the attention layers over the depth, so that layers after them can use what was found. Then measure two things separately: perplexity, and tests of exact recall such as a telephone book or many keys. Perplexity alone hides the weakness. If exact recall is needed only for recent text, a sliding window may be enough.

**Q16 (depth). "How can a linear recurrence track parity or permutations?"** Its transitions must do more than shrink. There are three ways. *Negative factors:* the delta rule with $\beta$ above 1. *Several reflections per token:* DeltaProduct. One reflection swaps two objects, and products of swaps give every permutation. *Rotations:* a complex state that turns by an angle chosen by the token. Turning by $\pi$ for every one gives parity.

All three remain linear in the state, so they can be trained in parallel. For the complex state one can move the rotation into $B$ and $C$, and the recurrence itself stays real.

**Q17 (breadth). "You have a trained Transformer and need cheaper inference on long texts. Would you train a hybrid from scratch?"** Not first. I would find out what is expensive: the cache, the reading of the prompt, or the generation. Then I would try the smallest change.

For the cache: fewer key-value heads or a compressed cache (Chapter 18), quantization, or a sliding window in some layers. For the reading of long prompts: trained sparse attention (Chapter 21). A bigger change is to turn the model into a hybrid: keep a quarter of the attention layers, start the recurrent layers with the old projections, and train with the old model as teacher (Wang et al., 2024). This is far cheaper than training from the beginning.

In all cases test long-range recall and questions that need several facts from different places. Average benchmark scores may stay the same while these get worse.

### Questions on looped and equilibrium models

**Q18 (depth). "A looped model with 8 layers and 4 loops matches a normal model with 24 layers. Is it better?"** Ask first: matches at what cost? The looped model stores 8 layers and executes 32. The normal one stores and executes 24. So the looped model needs one third of the weight memory, but one third *more* work per token and a larger cache, 32 layer entries against 24.

If the model must fit on a phone or in one GPU, this may be a good deal. If the time per token matters, it is a bad one. A fair comparison needs three normal models as baselines: one with the same number of weights, one with the same work, and one with the same measured time. And several training runs, because the differences are often small.

**Q19 (math). "Derive the gradient of a deep equilibrium model."** The output satisfies $z=f(z,\theta)$. Change $\theta$ a little: $dz=J\thinspace dz+\frac{\partial f}{\partial\theta}d\theta$. So $dz=(I-J)^{-1}\frac{\partial f}{\partial\theta}d\theta$. Let $g$ be the gradient of the loss with respect to $z$. Then

```math
\nabla_\theta L=\Bigl(\frac{\partial f}{\partial\theta}\Bigr)^\top\lambda,\qquad(I-J^\top)\lambda=g .
```

Solve for $\lambda$ by looping $\lambda\leftarrow J^\top\lambda+g$. It converges if repeated multiplication by $J$ makes vectors go to 0. Then do one normal backward step with $\lambda$.

*Follow-up: what if we skip the solve* and use $\lambda=g$? The inverse is $I+J+J^2+\cdots$. The shortcut keeps only the first term. It is good when $J$ is small. *Second follow-up: when is the formula wrong?* When the solver has not really reached the fixed point, or when $I-J$ has no inverse. So watch the remaining error $\Vert f(z)-z\Vert$ in training.

**Q20 (debugging). "Your looped model was trained with 4 loops. With 16 loops it gets worse. Why, and what do you do?"** *Why.* After loop 4 the state was never controlled by the loss. The coda has seen only states after loop 4. If one loop enlarges small errors, 12 more loops enlarge them a lot. Even a correct answer can be changed again.

*What to measure.* Plot the accuracy and the size of the change $\Vert h_{i+1}-h_i\Vert$ for each loop. If the change goes to 0, the state has settled and the coda is the problem. If it grows, the loop is unstable.

*What to do.* Train with a random number of loops that includes large ones. Put the input into every loop. Add a loss after several loops. Use a stopping rule. Then test at loop counts that were *not* used in training, and report the whole curve, not only the best point.

**Q21 (depth). "Can hidden reasoning replace written chain of thought?"** Today I would not claim this. *For it:* a state can carry more than one token, it saves generated tokens, and on some planning tasks it works well. *Against it:* on school mathematics Coconut had 34 percent against 43 for written steps. On its best planning task, a control with meaningless pause tokens and the same training schedule was almost equal (96.6 against 97.0). And studies of the large looped model Huginn found only small gains from more loops in mathematics.

There is also a practical difference. Written steps can be checked, used as training data, and graded by a reward model. Hidden steps cannot. I would use hidden steps where the number of tokens is the main cost, and keep a written answer that can be verified.

**Q22 (research). "A paper says that a tiny recursive network beats large language models on an abstract puzzle test. How do you read this?"** Compare the conditions first. The small network was trained on this puzzle family, often with the example pairs of the test puzzles and with many changed copies. The language model solved the puzzles from the prompt. These are different tasks.

Then ask for the ablations. *Without voting over many copies?* In one analysis of such a model the accuracy fell from 40 to 29 percent. *With a wrong puzzle code?* It fell to 0. *With one recursion step?* It already had 94 percent of the final accuracy. So the name of the method, recursion, explains only a small part there.

A balanced conclusion: the result is real and interesting for problems with a fixed form and few examples. It is no evidence that small networks can replace language models in general.

## Exercises

**Exercise 19.1.** Discretize $\dot h=-2h+u$ with zero-order hold and $\Delta=0.1$. What are $\bar a$ and $\bar b$, and what is the effective memory in steps?

*Solution.* *Transition.* $\bar a=e^{-2\cdot0.1}=e^{-0.2}=0.819$. In one step 18 percent of the old state fades.

*Input factor.* $\bar b=(e^{-0.2}-1)/(-2)=(1-0.819)/2=0.0906$. For comparison: Euler would use $\Delta=0.1$, a little too much, because the part of the input that arrives early in the step has already faded by the end.

*Memory.* The size falls by the factor $e$ when $2\Delta m=1$, so after $m=1/0.2=5$ steps. The half-life is shorter, $0.693/0.2=3.5$ steps. Say which of the two you mean.

*Check:* for a constant input 1 the state should settle where $\dot h=0$, at $h=0.5$. The step version settles at $\bar b/(1-\bar a)=0.0906/0.181=0.5$. The same.

**Exercise 19.2.** Verify associativity of $(a_1,b_1)\bullet(a_2,b_2)=(a_2a_1,a_2b_1+b_2)$.

*Solution.* *Group the first two.* $(a_1,b_1)\bullet(a_2,b_2)=(a_2a_1,\ a_2b_1+b_2)$. Then join the third: multiply both numbers by $a_3$ and add $b_3$ to the second. This gives $(a_3a_2a_1,\ a_3a_2b_1+a_3b_2+b_3)$.

*Group the last two.* $(a_2,b_2)\bullet(a_3,b_3)=(a_3a_2,\ a_3b_2+b_3)$. Now put step 1 before it. The factor is $a_3a_2\cdot a_1$, and the second number is $a_3a_2\cdot b_1+(a_3b_2+b_3)$. The same pair.

*Without calculation:* each pair is a function, and both groupings apply the same three functions in the same order. This is why a parallel scan may group the steps as it likes. In floating-point numbers the two results can differ in the last digits, because rounding depends on the grouping.

**Exercise 19.3.** Compare inference memory per sequence at 100,000 tokens for a Transformer with 32 layers, 8 KV heads of dimension 128 (bf16), and a Mamba model with 64 layers, expanded width 4,096, and state size 16 (fp32 state).

*Solution.* *Transformer.* For each token, layer and head we store a key and a value. Multiply: 2 (key and value) times 32 layers times 100,000 tokens times 8 heads times 128 numbers times 2 bytes. This is $1.31\cdot10^{10}$ bytes, or $13.1$ GB.

*Mamba.* The state has 64 layers times 4,096 channels times 16 states times 4 bytes. This is $1.68\cdot10^7$ bytes, or $16.8$ MB. Each layer also keeps the last few inputs of its short convolution, which is small.

*Compare.* The ratio is about 780. But the more important difference is the length: for 200,000 tokens the cache doubles, and the state stays the same. The cache is smaller than the state up to about 128 tokens, since one token costs $131$ KB. And a small state must forget something, so equal memory is not equal ability.

**Exercise 19.4.** Show that forward Euler on $\dot h=\lambda h$ with $\lambda<0$ is unstable for $\Delta t>2/|\lambda|$, and relate this to gradient descent.

*Solution.* *Euler.* One step is $h_{n+1}=h_n+\Delta t\thinspace\lambda h_n=(1+\lambda\Delta t)h_n$. After $n$ steps the start is multiplied by $(1+\lambda\Delta t)^n$. This grows without limit when $|1+\lambda\Delta t|>1$.

*Which steps are too long?* $\lambda$ is negative, so $1+\lambda\Delta t$ is below 1. It can only fail on the other side, below $-1$. The condition $1-|\lambda|\Delta t< -1$ means $\Delta t>2/|\lambda|$.

*By hand:* $\lambda=-2$. The limit is 1. With $\Delta t=1.5$ the factor is $-2$, and from 1 we get $-2,4,-8,\ldots$ The true solution goes quietly to zero.

*Gradient descent.* Take the loss $\frac12|\lambda|h^2$. Its gradient is $|\lambda|h$. A step with learning rate $\eta$ gives $h-\eta|\lambda|h=(1+\lambda\eta)h$, the same rule with $\eta=\Delta t$. With several directions the largest curvature decides, so $\eta< 2/\lambda_{\max}$. Gradient descent is Euler's method for the equation "move along the negative gradient".

**Exercise 19.5.** Why does the RG-LRU multiply its input by $\sqrt{1-a_t^2}$?

*Solution.* Suppose the old state and the new input are independent, both with mean 0 and variance 1. A factor $c$ multiplies a variance by $c^2$, and variances of independent parts add. So

```math
\mathrm{Var}(h_t)=a_t^2\cdot1+(1-a_t^2)\cdot1=1 .
```

The size stays the same in every step, for every $a_t$.

*Without the factor* the variance settles where $V=a^2V+1$, so $V=1/(1-a^2)$. For $a=0.9$ this is $5.3$, for $a=0.999$ it is $500$. Channels with a long memory would have values more than 20 times as large as others (the root of 500 is 22). The next layer could hardly treat them alike.

*A limit of the argument:* real inputs of neighbouring tokens are not independent. The rule keeps the size reasonable. It does not guarantee variance 1.

**Exercise 19.6.** With unit-norm keys and $\beta=1$, show that immediately after the delta-rule write of $(k,v)$, the memory returns exactly $v$ for the query $k$, and that the value stored for any key orthogonal to $k$ is unchanged.

*Solution.* The write is $S'=S(I-kk^\top)+vk^\top$. It removes what is stored under $k$ and adds the new value.

*Read with the same key.* A key of length 1 has $k^\top k=1$. So $(I-kk^\top)k=k-k=0$, and the old part vanishes. The new part gives $v(k^\top k)=v$. We read exactly $v$.

*Read with a perpendicular key.* Call it $u$, so $k^\top u=0$. Now $(I-kk^\top)u=u$ and $vk^\top u=0$. So $S'u=Su$, unchanged.

*What about keys in between?* A key that is similar to $k$ is changed in part. With a key dimension of $d$ there are at most $d$ directions that are all perpendicular. So more than $d$ exact, independent entries are impossible.

**Exercise 19.7.** A gated delta-rule layer has $\alpha_t=0.99$ for all $t$. After how many tokens does an association written at time 0 retain half its strength if nothing overwrites it?

*Solution.* In each token the memory is multiplied by $0.99$. After $t$ tokens $0.99^t$ is left. We need $0.99^t=0.5$, so $t=\ln0.5/\ln0.99=0.693/0.01005=69$ tokens.

*How close to 1 must the gate be for 5,000 tokens?* The quick formula gives $1-\alpha\approx0.693/5000=0.00014$. A fixed value like this would then never forget quickly. This is why the gate depends on the token: it stays almost at 1 during normal text and falls when a new document begins. Remember the precision too: in bf16 this gate would be rounded to 1.

**Exercise 19.8.** Count the floating-point work of the chunkwise form of decayed linear attention for sequence length $L$, chunk length $C$ and head dimension $d$, and find the chunk length that balances the intra-chunk and inter-chunk terms.

*Solution.* We count a multiplication and an addition as two operations. Multiplying a matrix of size $m\times n$ by one of size $n\times p$ then costs $2mnp$.

*One chunk has four products.* The scores $Q_cK_c^\top$ cost $2C^2d$. The scores times $V_c$ cost $2C^2d$. (The scores are triangular, and with a normal matrix program we compute the zeros too.) Reading the old state, $Q_cS$, costs $2Cd^2$. The update $K_c^\top V_c$ costs $2Cd^2$. Together $4C^2d+4Cd^2$.

*The whole sequence* has $L/C$ chunks. Multiply: $4LCd+4Ld^2$.

*Balance.* The first term is the attention inside the chunks and grows with $C$. The second does not depend on $C$. They are equal for $C=d$.

*What this means.* With $C$ much larger than $d$, the work grows almost like in full attention. With $C$ much smaller than $d$, the number of operations is a little lower, at most by half. But there are more chunks, which must run one after another, and small products use a GPU badly. So one takes $C$ near $d$, for example 64 for $d=64$.

**Exercise 19.9.** Verify the shifted Legendre identity $ug_n'(u)=ng_n(u)+\sum_{k< n}\sqrt{(2n+1)(2k+1)}g_k(u)$ for $n=1$.

*Solution.* The two functions are $g_0(u)=1$ and $g_1(u)=\sqrt3(2u-1)$.

*Left side.* The derivative of $g_1$ is $2\sqrt3$, so $ug_1'(u)=2\sqrt3u$.

*Right side.* The first term is $1\cdot g_1=\sqrt3(2u-1)$. The sum has only $k=0$, with the factor $\sqrt{3\cdot1}=\sqrt3$. Together $2\sqrt3u-\sqrt3+\sqrt3=2\sqrt3u$. The same.

*Why we need it:* when the past becomes longer, the window is stretched. Stretching a polynomial produces $ug_n'$, and the identity writes it with polynomials of the same or a lower degree. So the row $n$ of the HiPPO matrix has entries only for $k\le n$.

**Exercise 19.10.** For a diagonal unit with $a=-4$ and $\Delta=0.5$, compute the zero-order-hold input coefficient and compare it with Mamba's $\Delta$.

*Solution.* *Exact factor:* $(e^{a\Delta}-1)/a=(e^{-2}-1)/(-4)=0.8647/4=0.216$. Mamba uses $\Delta=0.5$. The ratio is $0.216/0.5=0.43$.

*Why so different?* The ratio is $(1-e^{-z})/z$ with $z=|a|\Delta$. For a small $z$ it is near $1-z/2$, for $z=0.1$ about $0.95$. Here $z=2$. During this long step most of the early input has already faded in the exact solution.

*Is it a mistake in Mamba?* No. The input weight $B_t$ is learned and can become smaller. But the formula should not be called exact zero-order hold.

**Exercise 19.11.** A 48-layer hybrid has one attention layer in four, each with 2 KV heads of dimension 256. What is its bf16 cache per token, and what would an all-attention model with the same attention layers cost?

*Solution.* One layer in four means 12 attention layers. Each stores a key and a value for 2 heads with 256 numbers, 2 bytes each: $2\cdot2\cdot256\cdot2=2{,}048$ bytes per token. Twelve layers need $24{,}576$ bytes, or 24 KiB.

With attention in all 48 layers it is four times as much, 96 KiB. For 100,000 tokens this is $2.5$ GB against $9.8$ GB.

The 36 recurrent layers add a state that does not depend on the length. Note what the hybrid does *not* change: its cache still grows linearly with the text. Only the slope is four times smaller.

**Exercise 19.12.** How many Fenwick segments, and of which sizes, cover a prefix of 1,000 tokens in log-linear attention?

*Solution.* Write the number as a sum of powers of two: $1000=512+256+128+64+32+8$. In binary it is 1111101000, with six ones. So there are six segments, the longest first.

*In general* a number $T$ has $\lfloor\log_2T\rfloor+1$ binary digits (the brackets mean: round down). The number of segments is the number of ones among them, so at most this many. For $T=1000$ at most 10.

*Two extreme cases:* 1,024 tokens need one segment, and 1,023 tokens need ten. The memory is therefore not a smooth function of the length, but it always stays below the logarithmic limit.

### More practice, from easy to hard

I looked for questions about this subject that candidates have reported, and found none that could be traced to a real interview. I found a [preparation page on Mamba and attention](https://datarekha.com/interview/deep-learning/mamba-ssm-vs-attention/), whose main question is when a fixed state is enough and when attention is needed. Exercises 19.26 and 19.30 and question Q4 train this topic. Two teaching texts treat the recurrence, the convolution and the step size: [Mamba explained](https://thegradient.pub/mamba-explained/) and a [CMU lecture](https://www.cs.cmu.edu/~mgormley/courses/10423//slides/lecture21-ssm-ink.pdf). Exercises 19.13 to 19.15 train these. All questions, numbers and solutions below are ours. Tables of measurements inside an exercise are invented for the exercise.

**Exercise 19.13 (easy).** A state is multiplied by $0.98$ in each step. After how many steps is half left? Which factor would give a half-life of 5,000 steps? What happens to this second factor in bf16?

*Solution.* *First part.* We need $0.98^m=0.5$. Take logarithms: $m=\ln0.5/\ln0.98=0.693/0.0202=34.3$ steps.

*Second part.* Now $m=5{,}000$ is known. $\bar a=0.5^{1/5000}=0.99986$.

*Third part.* Just below 1 the values of bf16 are $0.0039$ apart. The nearest one to $0.99986$ is 1. So the state would never forget. Compute it in 32 bits.

**Exercise 19.14 (easy).** Let $\bar a=0.5$, $\bar b=2$, $C=3$, $D=0$ and start with 0. The inputs are $1,2,0$. Compute the three outputs with the recurrence. Then compute the third output with the convolution.

*Solution.* *Recurrence.* The states are $2\cdot1=2$, then $0.5\cdot2+2\cdot2=5$, then $0.5\cdot5+0=2.5$. Multiply by 3: the outputs are $6$, $15$ and $7.5$.

*Convolution.* The kernel is $K_k=3\cdot0.5^k\cdot2$, so $6$, $3$, $1.5$. The newest input gets $K_0$. The third output is $6\cdot0+3\cdot2+1.5\cdot1=7.5$. The same.

**Exercise 19.15 (easy).** Four steps of $h_t=a_th_{t-1}+b_t$ have the pairs $(0.5,4)$, $(2,1)$, $(0,3)$, $(0.5,2)$. Compute the last state for the start 0 step by step, and then in a tree with two rounds. What changes if the start is 100?

*Solution.* *Step by step:* $4$, then $2\cdot4+1=9$, then $0\cdot9+3=3$, then $0.5\cdot3+2=3.5$.

*Tree, round 1.* Steps 1 and 2 give $(2\cdot0.5,\ 2\cdot4+1)=(1,9)$. Steps 3 and 4 give $(0.5\cdot0,\ 0.5\cdot3+2)=(0,3.5)$. *Round 2:* $(0\cdot1,\ 0\cdot9+3.5)=(0,3.5)$. The last state is again $3.5$.

*The start 100* changes nothing, because the first number of the final pair is 0. Step 3 has erased the memory. In a selective model this is how the token "a new document begins" can work.

**Exercise 19.16 (easy).** Linear attention with $\phi$ doing nothing has seen the keys $(1,0)$, $(0,1)$, $(1,1)$ with the values $1$, $4$, $2$. The query is $(2,1)$. Find the answer from the weights, and then from the state.

*Solution.* *Weights.* The products of the query with the keys are $2$, $1$ and $3$, with the sum 6. The answer is $(2\cdot1+1\cdot4+3\cdot2)/6=12/6=2$.

*State.* $S=1\cdot(1,0)+4\cdot(0,1)+2\cdot(1,1)=(3,6)$, and $z$ is the sum of the keys, $(2,2)$. The query gives $2\cdot3+1\cdot6=12$ and $2\cdot2+1\cdot2=6$. Again $12/6=2$. For the next token we only need $S$ and $z$, not the three keys.

**Exercise 19.17 (easy).** A looped model of width 2,048 has 2 prelude layers, a core of 4 layers that runs 6 times, and 2 coda layers. A layer has $12d^2$ weights. Each layer has 8 key-value heads of 128 numbers, and a number takes 2 bytes. How many layers are stored and how many are executed? How large is the cache for one token? Compare with a normal model that does the same work.

*Solution.* *Stored:* $2+4+2=8$ layers. *Executed:* $2+4\cdot6+2=28$ layers.

*Weights.* One layer has $12\cdot2048^2=50.3$ million. The looped model has $8\cdot50.3=403$ million, the normal one with 28 layers has 1,409 million.

*Cache.* One executed layer needs $2\cdot8\cdot128\cdot2=4{,}096$ bytes per token, for a key and a value in each head. All 28 executed layers have their own entries, so it is 112 KiB per token. The normal model needs the same.

*Can we save?* If the core keeps only the entries of its last loop, 8 layers have a cache, 32 KiB. But then the earlier loops look at states from another loop. The accuracy must be measured again.

**Exercise 19.18 (easy).** A halting head gives $\lambda=(0.5,\ 0.5,\ 1)$. The losses after the three loops are $2$, $1$ and $0.4$. Find the probabilities of stopping, the expected loss, the expected number of loops and the entropy.

*Solution.* *Stopping:* $q_1=0.5$, $q_2=0.5\cdot0.5=0.25$, $q_3=0.5\cdot0.5\cdot1=0.25$. The sum is 1.

*Expected loss:* $0.5\cdot2+0.25\cdot1+0.25\cdot0.4=1.35$. *Expected loops:* $0.5\cdot1+0.25\cdot2+0.25\cdot3=1.75$.

*Entropy:* $-(0.5\ln0.5+2\cdot0.25\ln0.25)=0.347+0.693=1.04$. The largest possible value for three choices is $\ln3=1.10$. So the head still spreads its probability well.

**Exercise 19.19 (easy).** Solve $\dot h=t-h$ with $h(0)=0$ for one step of length 1 with Euler, midpoint and RK4. The exact value is $e^{-1}=0.3679$. Do not forget that the velocity depends on the time.

*Solution.* *Euler.* The velocity at the start is $0-0=0$. The result is 0.

*Midpoint.* The trial step to the middle stays at $h=0$. But the time there is $0.5$. So $k_2=0.5-0=0.5$, and the result is $0.5$.

*RK4.* $k_1=0$ and $k_2=0.5$. The next middle state is $0.5\cdot0.5=0.25$, so $k_3=0.5-0.25=0.25$. The end state is $0.25$ at time 1, so $k_4=1-0.25=0.75$. The result is $\frac16(0+2\cdot0.5+2\cdot0.25+0.75)=0.375$. A common mistake is to use the time 0 in all four calls.

**Exercise 19.20 (medium).** The matrix $J$ has the rows $(2,1)$ and $(3,-1)$. Compute all possible values of Hutchinson's estimator with signs. What are the mean and the variance? How many samples do you need for a standard deviation of $0.4$?

*Solution.* The estimate is $J_{11}+J_{22}+\epsilon_1\epsilon_2(J_{12}+J_{21})=1+4\epsilon_1\epsilon_2$. Equal signs give 5, different signs give $-3$. Each case has probability one half.

*Mean:* $(5-3)/2=1$, which is the trace $2-1$. *Variance:* both values are 4 away from the mean, so it is 16.

*Several samples.* The mean of $m$ independent estimates has the variance $16/m$. The standard deviation is $4/\sqrt m$. For $0.4$ we need $\sqrt m=10$, so $m=100$. For this small matrix two exact products would be cheaper. The estimator pays when the dimension is large.

**Exercise 19.21 (medium).** A Kalman filter measures a constant value. There is no drift, $q=0$. The noise variance is $r=2$. The first estimate is 1 with uncertainty $P=2$. The readings are 4 and then 1. Find both gains and both estimates. What well-known average is this?

*Solution.* *First reading.* $K=P/(P+r)=2/4=\frac12$. The estimate is $1+\frac12(4-1)=2.5$. The new uncertainty is $(1-\frac12)\cdot2=1$.

*Second reading.* $K=1/(1+2)=\frac13$. The estimate is $2.5+\frac13(1-2.5)=2$. The uncertainty is $\frac23$.

*The average.* $(1+4+1)/3=2$. The filter computes the normal mean, because our first estimate was as certain as one reading. The gains are $\frac12,\frac13,\frac14,\ldots$ This is the same rule as $\dot c_0=(f-c_0)/t$ in HiPPO: a longer past gives a smaller move. With drift ($q>0$) the gain does not go to zero, because old readings lose their value.

**Exercise 19.22 (medium).** The keys are perpendicular: $k_1=(1,0)$ and $k_2=(0,1)$. We write $(k_1,2)$, then $(k_2,5)$, and then a correction, $(k_1,7)$. What do linear attention and the delta rule return for $k_1$? Do the delta rule with $\beta=1$ and with $\beta=0.5$.

*Solution.* *Linear attention* adds: $S=(2+7,\ 5)=(9,5)$. For $k_1$ it returns 9, which was never a correct value.

*Delta rule* with $\beta=1$. After two writes $S=(2,5)$. The third write sees the error $7-2=5$ and adds it: $S=(7,5)$. The old value is replaced, and $k_2$ still gives 5.

*Delta rule* with $\beta=0.5$. The first write moves half the way from 0 to 2: $(1,0)$. The second gives $(1,2.5)$. The third sees the error $7-1=6$ and moves by 3: $(4,2.5)$. A small step is more cautious with noisy values, but one write is no longer enough.

This shows that perpendicular keys do not solve everything. They prevent leaks, but only the delta rule can *replace* a value.

**Exercise 19.23 (medium).** One loop of an equilibrium model brings two states closer by the factor $0.8$. The start is at most 5 away from the fixed point. How many loops are enough for an error of $0.01$? You only see the change between two loops, $\Vert z_{r+1}-z_r\Vert=0.004$. What can you say about the error?

*Solution.* *Loops.* We need $0.8^r\cdot5\le0.01$, so $0.8^r\le0.002$. Then $r\ge\ln500/\ln1.25=6.215/0.2231=27.9$. So 28 loops.

*From the change to the error.* Let $e_r$ be the distance of $z_r$ from the fixed point. The path from $z_r$ to the fixed point goes first to $z_{r+1}$, then the rest: $e_r\le0.004+e_{r+1}$. And $e_{r+1}\le0.8e_r$. So $e_r\le0.004+0.8e_r$, which gives $e_r\le0.004/0.2=0.02$. The error can be five times the visible change! For the next state it is at most $0.8\cdot0.02=0.016$. A small change is a proof of a small error only if we know the factor.

**Exercise 19.24 (medium).** Let $f(z)=wz+b$ with $w=0.8$ and $b=1$, and let the loss be $\frac12(z^\star-4)^2$. Find the fixed point and the exact gradients for $w$ and $b$. Then find them with the one-step shortcut. How far is the loop for $\lambda$ after three steps?

*Solution.* *Fixed point:* $z^\star=1/(1-0.8)=5$. The gradient of the loss there is $g=5-4=1$.

*Exact:* solve $(1-0.8)\lambda=1$, so $\lambda=5$. The direct derivatives are $\partial f/\partial w=z^\star=5$ and $\partial f/\partial b=1$. The gradients are $25$ and $5$. (*Check:* $z^\star=b/(1-w)$ has the derivatives $b/(1-w)^2=25$ and $1/(1-w)=5$.)

*Shortcut:* $\lambda=1$ gives $5$ and $1$. The direction is right here, but the size is five times too small.

*The loop* $\lambda\leftarrow0.8\lambda+1$, starting with $\lambda=1$ from $g$, gives $1.8$, $2.44$ and $2.952$. It approaches 5 slowly, because $0.8$ is close to 1.

**Exercise 19.25 (medium).** A recurrence $h_t=e^{i\theta_t}h_{t-1}$ starts with 1. Choose angles to compute parity. Then choose angles to count the ones modulo 3. The learned angle is wrong by $0.01$ radians. After how many ones can the count be wrong?

*Solution.* *Parity.* Turn by $\pi$ for a one and by 0 for a zero. The bits $1,1,0,1$ give $-1$, $1$, $1$, $-1$. The last value is $-1$: an odd number of ones.

*Modulo 3.* Turn by $2\pi/3$, a third of a full turn. After three ones the state is back at 1. The three possible places are $120$ degrees apart. After four ones the state stands at the first place, and $4=3+1$ leaves the remainder 1.

*The error.* We choose the nearest of the three places. This is correct as long as the state is less than 60 degrees away, which is $\pi/3=1.047$ radians. Each one adds $0.01$. After 104 ones the error is $1.04$, still correct. After 105 it is $1.05$, and the answer is wrong. So the state *can* count in theory, and a learned model still fails on long inputs. This is a reason to test longer lengths than in training.

**Exercise 19.26 (medium, interview topic).** You must detect faults in a machine from a sensor that sends 100 readings per second. The model has 4 layers and runs on a small device all day. Compare the memory of attention and of a selective state-space model. For attention, one layer stores a key and a value of 64 numbers each, 2 bytes per number. The state-space layer has 128 channels with 16 states, 4 bytes each. Which one do you choose, and when would you change your mind?

*Solution.* *Attention.* One day has $100\cdot86{,}400=8.64$ million readings. Each reading needs $4\cdot2\cdot64\cdot2=1{,}024$ bytes. After one day this is $8.8$ GB, and it continues to grow.

*State-space model.* $4\cdot128\cdot16\cdot4=32{,}768$ bytes, 32 KiB, at every time.

*Choice.* The state-space model. Its work per reading is constant, so the answer always comes in time. Attention with a window is a fair second candidate. A window of 60 seconds needs $6{,}000\cdot1{,}024=6.1$ MB.

*When would I change my mind?* If the task needs an exact comparison with one earlier event, for example "is this the same vibration as at 9:14?". Then I would store such events outside the model or add an attention layer over stored events. *What must be tested?* Faults that develop over hours, a full day of continuous running, a restart in the middle, and missing readings. A test on short clips would not show whether the state drifts.

**Exercise 19.27 (hard, debugging).** A state-space language model works well in 32 bits. After converting everything to bf16, short prompts are still fine. After 5,000 tokens the output becomes nonsense. The slowest states have the factor $0.9995$ and an average input of $0.01$ per step. Explain with numbers, and describe how you would prove your explanation.

*Solution.* *In 32 bits* the state goes to a balance: what fades equals what comes in. $h=0.9995h+0.01$ gives $h=0.01/0.0005=20$.

*In bf16* the nearest number to $0.9995$ is 1. Now $h=h+0.01$: nothing fades. After 5,000 steps this would be 50 instead of about $20(1-0.9995^{5000})=18.4$. The later layers have never seen such values.

*A second effect.* bf16 keeps 8 binary digits. Between 2 and 4 its values are $1/64=0.0156$ apart. An input of $0.01$ is rounded up to a full step there. Between 4 and 8 the distance is $0.031$. Half of it is more than $0.01$, so the input is lost completely, and the state stops at 4. So depending on the program the state drifts, or it gets stuck. Both are wrong.

*Proof.* Change one thing at a time. Run the same prompt twice, and compare the states of each layer at positions 100, 1,000 and 5,000. Then put only the transitions and states back to 32 bits. If the error disappears, we have the cause. Last, add a test to the release checks: 32-bit and converted states must agree up to a limit at the *longest* supported length.

**Exercise 19.28 (hard, debugging).** A looped model was always trained with 4 loops. The table shows a validation test.

| Loops | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| Accuracy | 0.10 | 0.30 | 0.62 | 0.81 | 0.74 | 0.55 |
| Average change of the state in this loop | 1.0 | 0.7 | 0.5 | 0.4 | 0.5 | 0.9 |

A colleague says: "The model overthinks. We choose 4 loops and are done." Do you agree? What do you do if hard questions need more loops?

*Solution.* *What we see.* The best value is at the number used in training. The change of the state falls up to loop 4 and then grows. So the state does not settle. Later loops push it into regions that were not trained.

*The word "overthinks" describes this but explains nothing.* Two causes are possible. The loop itself becomes unstable, or the coda cannot read later states. The growing change speaks for the first. To separate them, train only a new coda on the states after 8 loops, with the core fixed. If the accuracy stays low, the information is lost, and the core is the problem.

*Is 4 a good choice for now?* Yes, for a release today, if it was chosen on validation data and is reported on a separate test set.

*If hard questions need more loops:* train with a random number of loops, for example 1 to 8, with the input entering in each loop and a loss after several of them. Then test at 4, 8 and also 12 loops. Report the accuracy by difficulty, because an average may hide that easy questions get worse. A stopping rule helps only if its decisions are good. So compare it with a simple baseline: the same average number of loops for every question.

**Exercise 19.29 (hard, research).** You compare a looped model (8 layers, 3 loops) with a normal model of 8 layers and a normal model of 24 layers, all of the same width. Three training runs with paired seeds give these differences in accuracy, in points. Looped minus 8 layers: $2.1$, $1.7$, $2.2$. Looped minus 24 layers: $-0.6$, $0.3$, $-0.9$. What does each comparison answer? Compute 95 percent intervals and write the conclusion. (For three runs the factor of the t-distribution is $4.303$.)

*Solution.* *The questions.* The model with 8 layers has the same weights in number: does it help to run them more often? The model with 24 layers does the same work: what do we lose by sharing?

*First comparison.* The mean is $2.0$. The deviations are $0.1,-0.3,0.2$, with the squares $0.01,0.09,0.04$. The sum $0.14$ divided by 2 is $0.07$, so the standard deviation is $0.265$. The interval is $2.0\pm4.303\cdot0.265/\sqrt3=2.0\pm0.66$, from $1.3$ to $2.7$.

*Second comparison.* The mean is $-0.4$, the standard deviation is $0.624$. The interval is $-0.4\pm1.55$, from $-1.95$ to $1.15$.

*Conclusion.* At equal memory looping helped in this setting. At equal work we cannot say which is better. This is *not* a proof that both are equal: a loss of almost 2 points is still possible. The interval also assumes differences that are roughly normal, which three runs cannot check.

*What is missing?* A third normal model that is narrower and has 24 layers, with as many weights as the looped one. Perhaps depth without sharing is just as good at the same memory. And the measured time per token, the cache, and tests of facts and of reasoning separately.

**Exercise 19.30 (hard, interview topic).** Take the Mamba model of exercise 19.3, with a state of $64\cdot4096\cdot16$ numbers of 32 bits. A text has 100,000 tokens from a vocabulary of 50,000. A colleague says: "By the counting argument this model cannot copy the text." Is that correct?

*Solution.* *Count the text.* One token has at most $\log_250{,}000=15.6$ bits. The text has at most $1.56$ million bits.

*Count the state.* $64\cdot4096\cdot16\cdot32=134$ million bits. That is 86 times as much.

So the counting argument does *not* forbid copying here. The colleague used a correct theorem outside its conditions. It starts to bite at $134{,}000{,}000/15.6=8.6$ million tokens.

*Why do such models still copy badly?* Because having room is not the same as using it. The state is written by simple rules, with fading and with overlapping keys. A table with key dimension 64 separates about 64 pairs, not thousands. Rounding makes low digits useless. And training must find a way to write and read each token. So say: "Counting gives a limit that no model can pass. Experiments show that real models fail much earlier." To measure it, plot the exact copying accuracy against the length.

**Exercise 19.31 (hard, coding).** Write a small selective state-space layer. It must process a whole sequence with a parallel scan, and also token by token with a state. Which tests would you show an interviewer?

*Solution.* The transition is $\exp(-\Delta_t e^{\alpha})$, so it always lies between 0 and 1. The parallel version first computes all pairs $(a_t,b_t)$. Then it joins each pair with the result 1, 2, 4, … positions earlier. Before the beginning we use the neutral pair $(1,0)$.

```python
# A small selective state-space layer: whole sequence at once, and token by token.
import torch, torch.nn as nn, torch.nn.functional as F

class TinySelectiveSSM(nn.Module):
    def __init__(self, d, n=8):
        super().__init__()
        rates = torch.arange(1, n + 1).float().repeat(d, 1)            # d channels, n states: slow and fast
        self.log_rate = nn.Parameter(rates.log())                      # A = -exp(log_rate) is always negative
        self.to_step = nn.Linear(d, d); self.to_B = nn.Linear(d, n); self.to_C = nn.Linear(d, n)
        self.skip = nn.Parameter(torch.ones(d))
    def step(self, x, h):                                              # x: [batch, d], h: [batch, d, n]
        delta = F.softplus(self.to_step(x))[..., None]                 # [batch, d, 1], always positive
        keep = torch.exp(-delta * self.log_rate.exp())                 # between 0 and 1
        h = keep * h + delta * self.to_B(x)[:, None] * x[..., None]
        return (h * self.to_C(x)[:, None]).sum(-1) + self.skip * x, h
    def start(self, x): return x.new_zeros(x.shape[0], *self.log_rate.shape)
    def forward(self, x):                                              # x: [batch, length, d]
        delta = F.softplus(self.to_step(x))[..., None]
        a = torch.exp(-delta * self.log_rate.exp())                    # all pairs (a_t, b_t) first ...
        b = delta * self.to_B(x)[:, :, None] * x[..., None]
        reach = 1                                                      # ... then a scan: 1, 2, 4, ... steps back
        while reach < x.shape[1]:
            old_a = F.pad(a[:, :-reach], (0, 0, 0, 0, reach, 0), value=1.0)   # neutral pair (1, 0)
            old_b = F.pad(b[:, :-reach], (0, 0, 0, 0, reach, 0), value=0.0)
            a, b, reach = a * old_a, a * old_b + b, 2 * reach
        return (b * self.to_C(x)[:, :, None]).sum(-1) + self.skip * x

torch.manual_seed(0)
layer = TinySelectiveSSM(d=6).double(); x = torch.randn(2, 37, 6, dtype=torch.float64)
full, h, outputs = layer(x), layer.start(x), []
for t in range(x.shape[1]):
    y, h = layer.step(x[:, t], h); outputs.append(y)
assert torch.allclose(full, torch.stack(outputs, 1), atol=1e-12)       # streaming equals the parallel form
changed = x.clone(); changed[:, 20:] += 1.0
assert torch.allclose(layer(changed)[:, :20], full[:, :20])            # the past does not see the future
assert torch.autograd.gradcheck(layer, (x[:1, :5].clone().requires_grad_(),))
print("selective layer: streaming, causality and gradient checks passed; state per sequence:", h[0].numel(), "numbers")
```

*The tests.* First, both ways must give the same output. We use a length of 37, which is not a power of two, because such lengths often reveal mistakes. Second, a change at position 20 must not change earlier outputs. Third, the gradient must agree with small numerical differences.

*What to say about the cost.* This scan stores all states, so it is a teaching version. For length $L$ it does about $L\log_2L$ joins. A production version would work in tiles and write only the outputs to the slow memory.

**Exercise 19.32 (hard, research).** A model solves a task with 40 written reasoning tokens and 3 answer tokens and is correct in 43 percent of the cases. A version with 6 hidden thoughts and 3 answer tokens is correct in 34 percent. How many forward passes does each need when generating? Which one would you use? Which experiments show whether the hidden thoughts really do something?

*Solution.* *Passes.* Each written token and each hidden thought needs one pass through the model. So it is $40+3=43$ against $6+3=9$, a factor of $4.8$. Hidden thoughts are not free: they save passes only because there are fewer of them.

*Choice.* That depends on the price of a mistake. Compare also at equal work: with 43 passes the hidden version could answer four times. If a wrong answer can be recognised, several tries may win. If not, voting may help or not, and one must measure it. A third candidate is short written reasoning with 6 tokens.

*Experiments.* First, replace the thoughts by a fixed, meaningless vector, with the same training schedule. If the accuracy stays, the thoughts carry nothing. Second, exchange the thoughts of two questions. If the answers do not change, the model does not use them. Third, train with 0, 3, 6 and 12 thoughts. Fourth, use harder questions than in training. Use several seeds, and choose the settings on validation data. The control in the first experiment is the one that weakened the result on ProsQA.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
# The small hand calculations of this chapter.
import numpy as np, torch
near = lambda x, y, tol=6e-4: np.allclose(x, y, atol=tol, rtol=0)
bf = lambda x: float(torch.tensor(x, dtype=torch.float64).to(torch.bfloat16))
exp, log, sqrt = np.exp, np.log, np.sqrt

# Linear systems, three discretizations, kernels and half-lives.
assert near([sqrt(65) / exp(1), exp(-1) + 3 * (1 - exp(-1)) / 2], [2.966, 1.316])
assert near([exp(-.5), (1 - exp(-.5)) / 2, .75 / 1.25, .25 / 1.25], [.6065, .1967, .6, .2])
def run(a, b, c, u, h=0.0):
    out = []
    for x in u: h = a * h + b * x; out.append(c * h)
    return out
assert near(run(.5, 1, 2, [1, 0, 3]), [2, 1, 6.5]) and near(run(.5, 1, 1, [1, 2, 3, 4]), [1, 2.5, 4.25, 6.125])
assert near([-log(2) / log(a) for a in (.9, .999, .9999)], [6.58, 692.8, 6931.1], .06) and near(.9999 ** 10000, .368)
assert near([1 * .5 ** k + 2 * .9 ** k for k in range(3)], [3, 2.3, 1.87])
assert near([((.9j) ** k).real for k in range(5)], [1, 0, -.81, 0, .656])
P = 5.0
for _ in range(60): P = P * 2 / (P + 2) + 1
assert near([P, P / (P + 2)], [2, .5])
assert bf(.999) == 1 and near(bf(.998), .9961, 1e-4) and near([-log(2) / log(.998), -log(2) / log(bf(.998))], [346, 177], .5)

# Scan, selective gate, state-space duality, linear attention, Griffin.
join = lambda p, q: (q[0] * p[0], q[0] * p[1] + q[1])
l, r = join((.5, 1), (.5, 2)), join((.5, 3), (.5, 4))
assert near([*l, *r, *join(l, r)], [.25, 2.5, .25, 5.5, .0625, 6.125])
assert near([.9 ** 100, .999 ** 100], [2.7e-5, .905], 5e-4) and near([5 * exp(-.01) + .02, 5 * exp(-3) + 6], [4.97, 6.249], 1e-3)
M = np.array([[c * b * .5 ** (i - j) if j <= i else 0 for j, b in enumerate((1, 2, 1))] for i, c in enumerate((1, 1, 3))])
assert near(M, [[1, 0, 0], [.5, 2, 0], [.75, 3, 3]]) and near(M.sum(1), [1, 2.5, 6.75])
assert near([.9 ** 8, sqrt(1 - .9 ** 16)], [.43, .90], 5e-3) and near((1 - exp(-2)) / 2, .432)

# Test-time regression with two keys; the reflection that swaps two numbers.
K, v = np.array([[1, 0], [.6, .8]]), np.array([3, 5.]); G = K.T @ K
assert near(v @ K, [6, 4]) and near(np.linalg.inv(G), [[1, -.75], [-.75, 2.125]]) and near(v @ K @ np.linalg.inv(G), [3, 4])
def delta(S, pairs, beta=1.0):
    for k, val in pairs: S = S + beta * (val - S @ k) * k
    return S
pairs = [(K[0], 3), (K[1], 5)]; S = delta(np.zeros(2), pairs)
assert near(S, [4.92, 2.56]) and near(delta(S, pairs)[0], 3.69, 2e-3)
k = np.array([1, -1]) / sqrt(2); assert near(np.eye(2) - 2 * np.outer(k, k), [[0, 1], [1, 0]])
assert near([.5 * 2.5 + 3, .25 * 2.5 + 1.5 + 4], [4.25, 6.125])

# HiPPO speed, one step of h' = -h + t, memory, looped models.
assert near([sqrt(3) / 6, exp(-1), 1 - exp(-1)], [.289, .368, .632])
assert 2 * 4 * 32768 * 8 * 128 * 2 == 512 * 2 ** 20 and 4 * 1024 * 16 * 4 == 2 ** 18 and near(7 / 50, .14)
w = 12 * 4096 ** 2; assert near([w / 1e6, 32 * w / 1e9, 8 * w / 1e9, 64 * w / 1e9, 16 * w / 1e9], [201, 6.4, 1.6, 12.9, 3.2], .4)
def halt(lam):
    q, left = [], 1.0
    for x in lam: q.append(left * x); left *= 1 - x
    return np.array(q)
assert near(halt((.2, .5, 1)), [.2, .4, .4]) and near(halt((.2, .5, 1)) @ [3, 1, .5], 1.2) and near(np.log2(50000), 15.6, .02)

# Solvers, energy, trace estimator, controlled equation.
def solve(f, h, dt):
    k1 = f(h, 0); k2 = f(h + dt / 2 * k1, dt / 2); k3 = f(h + dt / 2 * k2, dt / 2); k4 = f(h + dt * k3, dt)
    return [h + dt * k1, h + dt * k2, h + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)]
assert near(solve(lambda h, t: -2 * h, 1, .5), [0, .5, .375]) and near([exp(10) / 1e4, exp(15) / 1e6], [2.2026, 3.269])
assert near([1 + 2 + 4 + 3, 1 - 2 - 4 + 3, .5 * 2 + 2 * 4 + .5 * 3 - 2], [10, -2, 8.5])

# Exercises 19.1 to 19.12.
assert near([exp(-.2), (1 - exp(-.2)) / 2], [.819, .0906]) and near(-log(2) / log(.99), 69, .05)
assert near([2 * 32 * 1e5 * 8 * 128 * 2 / 1e9, 64 * 4096 * 16 * 4 / 1e6], [13.1, 16.8], .03)
assert near([(1 - exp(-2)) / 4, (1 - exp(-2)) / 2], [.216, .432]) and 12 * 2 * 2 * 256 * 2 == 24576

# Exercises 19.13 to 19.32.
assert near([-log(2) / log(.98), .5 ** (1 / 5000)], [34.3, .99986], .02) and bf(.5 ** (1 / 5000)) == 1
assert near(run(.5, 2, 3, [1, 2, 0]), [6, 15, 7.5]) and join(join((.5, 4), (2, 1)), join((0, 3), (.5, 2))) == (0, 3.5)
assert near(np.array([2, 1]) @ [3, 6] / (np.array([2, 1]) @ [2, 2]), 2)
assert near([8 * 12 * 2048 ** 2 / 1e6, 28 * 12 * 2048 ** 2 / 1e6], [403, 1409], .5) and (28 * 4, 8 * 4) == (112, 32)
q = halt((.5, .5, 1)); assert near([q @ [2, 1, .4], q @ [1, 2, 3], -(q * log(q)).sum(), log(3)], [1.35, 1.75, 1.04, 1.0986])
assert near(solve(lambda h, t: t - h, 0, 1.0), [0, .5, .375])
assert near([1 + (4 - 1) / 2, 2.5 + (1 - 2.5) / 3], [2.5, 2])
e = np.eye(2); w3 = [(e[0], 2), (e[1], 5), (e[0], 7)]
assert near(delta(np.zeros(2), w3), [7, 5]) and near(delta(np.zeros(2), w3, .5), [4, 2.5])
assert near(log(500) / log(1.25), 27.9, .06) and near(run(.8, 1, 1, [1, 1, 1], 1.0), [1.8, 2.44, 2.952])
assert 104 * .01 < np.pi / 3 < 105 * .01
assert near([8.64e6 * 1024 / 1e9, 6000 * 1024 / 1e6], [8.8, 6.1], .05) and 4 * 128 * 16 * 4 == 32768
assert bf(.9995) == 1 and near(20 * (1 - .9995 ** 5000), 18.4, .05)
h = torch.tensor(0., dtype=torch.bfloat16)
for _ in range(5000): h = h + torch.tensor(.01, dtype=torch.bfloat16)
assert float(h) == 4                                                   # rounding stops the state
for x, m, half in (([2.1, 1.7, 2.2], 2.0, .66), ([-.6, .3, -.9], -.4, 1.55)):
    assert near([np.mean(x), 4.303 * np.std(x, ddof=1) / sqrt(3)], [m, half], 5e-3)
bits = 64 * 4096 * 16 * 32; assert near([bits / 1e6, bits / (1e5 * np.log2(5e4)), bits / np.log2(5e4) / 1e6], [134, 86, 8.6], .3)
assert near(43 / 9, 4.8, .03)
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### Linear state updates

**Fundamentals.** A scalar state follows $s_t=2s_{t-1}+u_t$, starts at zero, and receives inputs 1 and 3. Find the final state.

**Follow-up.** Each block of a sequence is summarized by an affine map. The first map is $s\mapsto as+b$ and the second is $s\mapsto cs+d$. Derive a summary for the two blocks in that order.

### Worked solutions

**Fundamentals.** The first state is $2\cdot0+1=1$. The second is $2\cdot1+3=5$. As a sum: the first input was doubled once, $2\cdot1$, and the second was not, $3$.

**Follow-up.** The first block turns $s$ into $as+b$. The second block takes this result as its input: $c(as+b)+d=(ca)s+(cb+d)$. So the summary is the pair of the multiplier $ca$ and the offset $cb+d$.

*Test it on the first question.* Both blocks are single steps, $(2,1)$ and $(2,3)$. The pair is $(4,\ 2\cdot1+3)=(4,5)$. For the start 0 we get 5, as before. For the start 10 we get $45$ at once, without repeating the steps.

The grouping of the blocks does not matter, but the order does. In the other order the offset would be $ad+b=2\cdot3+1=7$.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

The survey and papers collected in the appendix on state-space sequence models ([B11](source:B11)), including Mamba and the state-space duality paper, are the primary references for the first half of this chapter. Other primary sources: Gu et al., "HiPPO" (2020); Gu, Goel, and Ré, "Efficiently modeling long sequences with structured state spaces" (S4, 2022); Gupta et al. and Gu et al. (2022) on diagonal state spaces; Katharopoulos et al., "Transformers are RNNs" (2020); Sun et al., "Retentive network" (2023); De et al., "Griffin" (2024); Jelassi et al., "Repeat after me: Transformers are better than state space models at copying" (2024); Blelloch, "Prefix sums and their applications" (1990). For neural ODEs: Chen et al., "Neural ordinary differential equations" (2018); Dupont, Doucet, and Teh, "Augmented neural ODEs" (2019); Grathwohl et al., "FFJORD" (2019); Kidger et al., "Neural controlled differential equations" (2020); Rubanova, Chen, and Duvenaud, "Latent ODEs" (2019); Kidger, *On Neural Differential Equations* (PhD thesis, 2022, freely available). Test-time regression and fast-weight memories: Wang, Shi, and Fox, "Test-time regression: a unifying framework for designing sequence models with associative memory" (2025, JMLR 2026); Schlag, Irie, and Schmidhuber, "Linear Transformers are secretly fast weight programmers" (ICML 2021); Yang et al., "Parallelizing linear Transformers with the delta rule over sequence length" (NeurIPS 2024); Yang, Kautz, and Hatamizadeh, "Gated delta networks" (ICLR 2025); Sun et al., "Learning to (learn at test time): RNNs with expressive hidden states" (2024); Behrouz, Zhong, and Mirrokni, "Titans: learning to memorize at test time" (2025); Beck et al., "xLSTM" (NeurIPS 2024); Peng et al., "RWKV-7 Goose" (2025); Merrill, Petty, and Sabharwal, "The illusion of state in state-space models" (ICML 2024); Grazzi et al., "Unlocking state-tracking in linear RNNs through negative eigenvalues" (ICLR 2025). For the later sections: Gu et al., "How to train your HiPPO" (2023); Lahoti et al., "Mamba-3" (2026); Siems et al., "DeltaProduct" (2025); Arora et al., "Zoology" (2023); Lieber et al., "Jamba" (2024); Ren et al., "Samba" (2024); Waleffe et al., "An empirical study of Mamba-based language models" (2024); NVIDIA, "Nemotron-H" (2025); MiniMax, "MiniMax-01" (2025); Kimi Team, "Kimi Linear" (2025); the Qwen3-Next model card (2025); Bae et al., "Hybrid architectures for language models" (2025); Wang et al., "The Mamba in the Llama" (2024); Guo et al., "Log-linear attention" (2025).

On looped and equilibrium models: Dehghani et al., [Universal Transformers](https://arxiv.org/abs/1807.03819) (2018); Bai, Kolter and Koltun, [deep equilibrium models](https://arxiv.org/abs/1909.01377) (2019); Giannou et al., [looped transformers as programmable computers](https://arxiv.org/abs/2301.13196) (2023); Geiping et al., [a recurrent-depth approach to latent reasoning](https://arxiv.org/abs/2502.05171) (2025, the Huginn model); Saunshi et al., [reasoning with latent thoughts: on the power of looped transformers](https://arxiv.org/abs/2502.17416) (2025); Lu et al., [a study of hidden reasoning in a looped model](https://arxiv.org/abs/2507.02199) (2025); [Ouro](https://arxiv.org/abs/2510.25741) (2025), a family of looped language models. On hidden reasoning: Hao et al., [Coconut](https://arxiv.org/abs/2412.06769) (2024). On small recursive models for puzzles: [the hierarchical reasoning model](https://arxiv.org/abs/2506.21734) (2025), [the tiny recursive model](https://arxiv.org/abs/2510.04871) (2025) and [a critical analysis](https://arxiv.org/abs/2512.11847) (2025). A [survey of looped models](https://arxiv.org/abs/2611.35712) (2026) is a good way into the newest work. Many papers of 2026 in this area are preprints, and few of their results have been repeated by others. For the newer recurrent layers see [Mamba-3](https://arxiv.org/abs/2603.15569) (2026) and the [illustrated overview of attention variants](https://magazine.sebastianraschka.com/p/visual-attention-variants) by Sebastian Raschka.
