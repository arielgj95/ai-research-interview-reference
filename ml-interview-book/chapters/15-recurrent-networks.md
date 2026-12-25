# Recurrent networks

A small robot enters a building. At the entrance hangs a sign with an arrow to the left or to the right. Behind it lies a long corridor in which every step looks the same. At the end the corridor splits, and the robot must turn the way the arrow pointed. The picture at the end does not show the arrow. A network that sees only the present picture can do no better than guess. The robot needs a *memory*: something that is written at the sign, carried through the corridor, and read at the end.

A **recurrent network** is a network with such a memory. It reads a sequence one element at a time. After each element it updates a short list of numbers, the **state**, and the next step receives this state together with the next element. The state is all that the network keeps of the past.

The simplest memory needs no learning at all. Suppose you receive one measurement every hour. To smooth short spikes, you keep a running value $h_t=0.8h_{t-1}+0.2x_t$. Here $x_t$ is the newest measurement and $h_t$ is the stored value after reading it. With $h_0=0$ and the measurements $5,0,0$, the stored values are $1$, $0.8$ and $0.64$. The first measurement still affects the third output, but its effect becomes smaller with every step.

In a recurrent network the numbers $0.8$ and $0.2$ are not chosen by hand. They are learned, and the state may hold hundreds of numbers instead of one. Two questions then lead through the whole chapter. Which parts of the past survive the updates? And how much does an error at the end of the corridor tell us about what should have been stored at its beginning?

The order is this. We first build the network and calculate its gradient by hand for three steps. This shows why the gradient usually shrinks or grows with the distance. Then we build cells with gates, the LSTM and the GRU, and look carefully at what gates do and do not repair. An experiment with the corridor tests the claims, with some results that contradict the usual story. After that come practical training, sequence-to-sequence models and the birth of attention, the comparison with Transformers, and memory in reinforcement learning. The later sections contain the theory that is asked in research interviews: online learning, chaos, the difficulty of long memories, parallel evaluation of recurrent networks, and what they can compute in principle.

You need matrices and singular values (Chapter 1), the chain rule and backpropagation (Chapter 2), and the idea of an activation function (Chapter 13). Chapter 19 continues the story with *linear* recurrences and state-space models.

## The recurrent model

### The recurrence

Start with one number as state. The cell multiplies the old state by a weight $w$, the input by a weight $u$, adds both, and sends the sum through the function tanh:

```math
h_t=\tanh(w\thinspace h_{t-1}+u\thinspace x_t),\qquad h_0=0 .
```

The function $\tanh(a)=(e^a-e^{-a})/(e^a+e^{-a})$ turns every number into one between $-1$ and $1$. It keeps the state in a fixed range, however long the sequence is, and it makes the network nonlinear.

Now walk through a corridor of three steps. The sign is the first input, $x_1=1$ for "right" and $x_1=-1$ for "left". The two corridor pictures carry no information, $x_2=x_3=0$. Take $w=0.9$ and $u=1$.

```math
h_1=\tanh(0+1)=0.7616,\qquad h_2=\tanh(0.9\cdot0.7616)=\tanh(0.6854)=0.5950,\qquad h_3=\tanh(0.5355)=0.4896 .
```

For the sign "left" all three values have the opposite sign. So the last state still tells the two cases apart, and an output layer could turn it into the right action. But the memory fades: from $0.76$ to $0.49$ in only two steps.

This example, the sign at the start and a corridor without information, will accompany us through the chapter.

Here is the general form, called the **Elman network** after Elman (1990). It maps an input sequence $x_1,\ldots,x_T$, where each $x_t$ is a list of $d$ numbers, to hidden states $h_t$ with $n$ numbers:

```math
h_t=\phi\big(W_hh_{t-1}+W_xx_t+b\big),\qquad y_t=W_yh_t+c .
```

Each symbol has a job. $W_x$ is an $n\times d$ matrix that reads the input. $W_h$ is an $n\times n$ matrix that reads the old state, so every unit can use every unit's old value. The vector $b$ holds one bias per unit. The function $\phi$, usually tanh, is applied to each entry separately. $W_y$ and $c$ form an ordinary linear layer that turns the state into an output $y_t$, for example into scores for the actions. The start $h_0$ is usually zero. It can also be a learned vector.

**The same weights at every step.** The index $t$ appears on $h$, $x$ and $y$, but not on the matrices. This is parameter sharing across time, as a convolution shares its weights across space (Chapter 14). A pattern that was learned at position 3 is recognized at position 300, and the network handles sequences of any length with a fixed number of weights.

**The state is a bottleneck.** The update at time $t$ reads only $h_{t-1}$ and $x_t$. If two different beginnings lead to the same hidden state and are followed by the same continuation, then every later state agrees as well, because the same function receives the same inputs step after step. Whatever distinguished the two beginnings is lost for good. Note what this says and what it does not say. It describes the *computation* of the network. The data themselves may well contain dependencies that the network failed to keep in its state.

The first program runs this cell. Look at three things: the fading states, the line that continues from $h_2$ without knowing the earlier inputs, and the last three lines with longer corridors.

```python
import numpy as np

def cell(h, x, w, u, b=0.0):
    """One step of a recurrent network with a single number as memory."""
    return np.tanh(w * h + u * x + b)

def run(xs, w=0.9, u=1.0, b=0.0, h=0.0):
    states = []
    for x in xs:
        h = cell(h, x, w, u, b)
        states.append(float(h))
    return states

# The running average of the introduction: the same loop without tanh.
h = 0.0
average = []
for x in [5, 0, 0]:
    h = 0.8 * h + 0.2 * x
    average.append(round(h, 3))
print("running average:", average)

print("sign right (+1):", np.round(run([1, 0, 0]), 4))
print("sign left  (-1):", np.round(run([-1, 0, 0]), 4))
print("no sign       0:", np.round(run([0, 0, 0]), 4))

# The state is all that is kept. Continue from h_2 without looking at x_1 and x_2.
whole = run([1, 0, 0.5, -0.3])
h2 = run([1, 0])[-1]
rest = run([0.5, -0.3], h=h2)
print("whole run:", np.round(whole[2:], 4), " continued from h_2:", np.round(rest, 4))

# A longer corridor: how much is left of the sign?
for w in (0.9, 1.0, 1.5):
    print(f"w = {w}: state after 3, 10, 50 steps",
          [round(run([1] + [0] * (n - 1), w=w)[-1], 4) for n in (3, 10, 50)])
```

| Weight $w$ | State after 3 steps | after 10 steps | after 50 steps |
| ---: | ---: | ---: | ---: |
| 0.9 | 0.4896 | 0.1892 | 0.0027 |
| 1.0 | 0.5663 | 0.3563 | 0.1698 |
| 1.5 | 0.8405 | 0.8585 | 0.8586 |

With $w=0.9$ the sign is almost gone after 50 steps. The last row is a surprise: with $w=1.5$ the state does not fade at all. It settles at $0.8586$, the number that solves $h=\tanh(1.5h)$. After the sign "left" it settles at $-0.8586$. Such a cell works like a light switch with two stable positions. So even the plain network *can* remember one bit forever. The difficulty, as we shall see, is to *learn* it.

**Parameters.** $W_h$ has $n^2$ entries, $W_x$ has $nd$, and the bias has $n$. Together this is $n^2+nd+n$, whatever the length $T$. An output layer from the state to $m$ outputs adds $mn+m$ parameters, including its bias. For $n=1000$ units and word vectors with $d=300$ numbers, the recurrent part has $1{,}000{,}000+300{,}000+1{,}000=1.301$ million parameters.

**Compute.** Multiplying by a matrix with $n^2$ entries takes $n^2$ multiplications and about as many additions. One step therefore costs about $2(n^2+nd)$ floating-point operations (FLOPs) per sequence, and a whole sequence costs $T$ times as much. The cost grows only linearly with the length.

The amount of work is not the problem, but its *order* is. The state $h_t$ needs $h_{t-1}$, so the steps must run one after the other. Within one step, the sequences of a batch and the units of the state can be calculated in parallel. Across time they cannot. A small help is to calculate $W_xx_t$ for all $t$ at once, as one large matrix product. Then only the products $W_hh_{t-1}$ remain in the loop.

### Architectures by input-output pattern

The same cell is used in several arrangements. They differ in which steps receive a loss.

In a **many-to-one** model the network reads a whole sequence and gives one answer at the end. The corridor is of this kind, and so is judging whether a film review is positive. The answer comes from the last state, or from an average of all states.

In a **many-to-many** model with aligned outputs, every step gives an output $y_t$. Examples are finding the word class of every word in a sentence, or the sound of every short piece of speech.

In a **sequence-to-sequence** model the output has a different length than the input, as in translation. Two networks share the work: an *encoder* reads the input and a *decoder* writes the output. We treat it in its own section below.

A **deep** or *stacked* recurrent network has several layers. The states $`h^{(1)}_1,h^{(1)}_2,\ldots`$ of the first layer are the input sequence of the second, and so on. The network is then deep in two directions, in time and in layers. An error at the top reaches an early input of the bottom layer through both.

**Bidirectional RNNs** run one recurrent network from left to right and a second one, with its own weights, from right to left. At each position the two states are written one after the other into a vector of $2n$ numbers. So every position knows its past and its future. In "the bank of the river", the word after "bank" decides its meaning, and the backward network has already read it.

This is right when the complete input is available, as in tagging or encoding. It is wrong when the model must *predict* the future. The bidirectional state at position $t$ already contains information about $x_{t+1},\ldots,x_T$. A model that uses it to predict $x_{t+1}$ has seen the answer. Its training loss will be wonderful and its generated text useless, because during generation the future does not exist yet.

### Attach losses to sequences or tokens

Suppose a batch holds two sequences with lengths 3 and 1. They are stored in one array with axes for sequence, time and input features, and the shorter sequence is filled up with meaningless values, the *padding*.

A classifier of whole sequences reads the hidden state at time 3 for the first sequence and at time 1 for the second. It has two losses, one per sequence, and averages them. A classifier of tokens (single elements) reads all four real positions and has four losses.

Now there are two ways to average. Let the token losses be $(1,1,1)$ for the first sequence and $(3)$ for the second. The mean over tokens is $(1+1+1+3)/4=1.5$. If we instead average inside each sequence first and then over the sequences, we get $(1+3)/2=2$. In the second version the single token of the short sequence counts three times as much as a token of the long one. Neither is wrong in itself. Choose the denominator that matches the unit in which you predict and report, and leave the padding out of both.

The same shapes can hide a violation of causality. Let a sequence have four tokens, and let the model predict token 3. The state after token 2 may contain tokens 1 and 2. A backward network that was run over the whole sequence has read tokens 4 and 3 before it arrives at position 2. The combined state at position 2 then contains the very token that is to be predicted. No error message appears, because all shapes are correct. For a classifier of the whole sentence, on the other hand, the complete sentence is known when the answer is given, and the backward state is welcome.

**Practice.** (a) A robot reads 20 camera frames and decides at the end whether to stop. Which arrangement is this? (b) Can you use a bidirectional network to fill a gap in the middle of a sentence? (c) How many parameters has an Elman network with $n=4$ units and $d=3$ inputs, without the output layer?

**Solutions.** (a) Many-to-one. (b) Yes, if the state at the gap is built from the forward network up to the word before the gap and from the backward network down to the word after it. The gap itself must be hidden from both. (c) $16+12+4=32$.

## Backpropagation through time

### A three-step calculation by hand

How do we train $w$ and $u$? We need the derivative of the loss with respect to both. The cell is used three times, but it is easy to see what to do if we draw all three uses next to each other. This drawing is called the **unrolled** network:

```math
h_0\ \xrightarrow{\ w,\ x_1\ }\ h_1\ \xrightarrow{\ w,\ x_2\ }\ h_2\ \xrightarrow{\ w,\ x_3\ }\ h_3\ \longrightarrow\ L .
```

It is an ordinary feedforward network with three layers. Its only peculiarity is that all layers share the same weights. Backpropagation through this unrolled network is called **backpropagation through time**, or BPTT. Nothing new is needed beyond the chain rule of Chapter 2.

Take the corridor with the sign "right", $x=(1,0,0)$, the weights $w=0.9$, $u=1$, and the wish that the last state should be 1. The loss is $L=\frac12(h_3-1)^2$. From the forward pass we know $h_1=0.7616$, $h_2=0.5950$, $h_3=0.4896$, so $L=\frac12\cdot0.5104^2=0.1303$.

Write $a_t=wh_{t-1}+ux_t$ for the number inside the tanh. We need one fact about tanh: its derivative at $a$ is $1-\tanh^2(a)$. Expressed by the output, the slope at step $t$ is $1-h_t^2$. Now walk backward. Let $g_t$ be the derivative of the loss with respect to $h_t$, and $\delta_t$ the derivative with respect to $a_t$.

*Step 3.* The derivative of $L$ with respect to $h_3$ is $g_3=h_3-1=-0.5104$. The slope is $1-0.4896^2=0.7603$, so $\delta_3=-0.5104\cdot0.7603=-0.3881$. In $a_3=wh_2+ux_3$ the weight $w$ is multiplied by $h_2$. The third use of $w$ therefore contributes $\delta_3h_2=-0.3881\cdot0.5950=-0.2309$. The third use of $u$ contributes $\delta_3x_3=0$.

*Step 2.* The state $h_2$ influences the loss only through $a_3$, where it is multiplied by $w$. So $g_2=w\delta_3=-0.3492$. With the slope $0.6459$ we get $\delta_2=-0.2256$. The second use of $w$ contributes $\delta_2h_1=-0.1718$, the second use of $u$ contributes 0.

*Step 1.* $g_1=w\delta_2=-0.2030$, the slope is $0.4200$, and $\delta_1=-0.0853$. The first use of $w$ is multiplied by $h_0=0$ and contributes nothing. The first use of $u$ contributes $\delta_1x_1=-0.0853$.

Now add the uses, because a change of the one number $w$ changes all three steps at once:

```math
\frac{dL}{dw}=-0.2309-0.1718-0=-0.4027,\qquad \frac{dL}{du}=0+0-0.0853=-0.0853 .
```

Both are negative, so gradient descent increases both weights. This makes sense: a larger $w$ keeps more of the memory, and a larger $u$ writes the sign more strongly.

Look once more at the numbers $\delta_3=-0.388$, $\delta_2=-0.226$, $\delta_1=-0.085$. The error signal becomes smaller with every step that it travels back. The sign was at step 1, and its weight $u$ receives the weakest signal of all. This is the vanishing gradient in miniature.

```python
import numpy as np
import torch

w, u, target = 0.9, 1.0, 1.0
xs = [1.0, 0.0, 0.0]

# Forward pass: keep every state, because the backward pass needs them.
hs = [0.0]
for x in xs:
    hs.append(np.tanh(w * hs[-1] + u * x))
loss = 0.5 * (hs[3] - target) ** 2
print("states", np.round(hs[1:], 4), " loss", round(loss, 4))

# Backward pass: g is dL/dh_t, d is dL/da_t with a_t = w h_{t-1} + u x_t.
g = hs[3] - target
dw = du = 0.0
for t in (3, 2, 1):
    d = g * (1 - hs[t] ** 2)
    dw += d * hs[t - 1]
    du += d * xs[t - 1]
    print(f"t={t}: g={g:+.4f}  slope={1 - hs[t] ** 2:.4f}  d={d:+.4f}"
          f"  share of dL/dw={d * hs[t - 1]:+.4f}")
    g = d * w
print(f"dL/dw = {dw:.4f}, dL/du = {du:.4f}")

# Check 1: change w a little and look at the loss again.
def loss_of(w, u):
    h = 0.0
    for x in xs:
        h = np.tanh(w * h + u * x)
    return 0.5 * (h - target) ** 2

e = 1e-6
print("finite differences:",
      round((loss_of(w + e, u) - loss_of(w - e, u)) / (2 * e), 4),
      round((loss_of(w, u + e) - loss_of(w, u - e)) / (2 * e), 4))

# Check 2: PyTorch.
W = torch.tensor(w, dtype=torch.float64, requires_grad=True)
U = torch.tensor(u, dtype=torch.float64, requires_grad=True)
h = torch.tensor(0.0, dtype=torch.float64)
for x in xs:
    h = torch.tanh(W * h + U * x)
(0.5 * (h - target) ** 2).backward()
print("PyTorch:", round(W.grad.item(), 4), round(U.grad.item(), 4))
assert abs(W.grad.item() - dw) < 1e-12 and abs(U.grad.item() - du) < 1e-12
```

The finite differences change each weight by $10^{-6}$ and observe the loss. They give $-0.4027$ and $-0.0853$, as does PyTorch.

### Unrolling

The general case only replaces numbers by vectors. Write $a_t=W_hh_{t-1}+W_xx_t+b$ and $h_t=\phi(a_t)$. Suppose that every step may have its own loss, and that the total is $L=\sum_{t=1}^T\ell_t(h_t)$. Here $\ell_t$ is the loss at time $t$ after any output layer. Treat the start $h_0$ as a constant.

Let $g_t$ be the column of derivatives of the *total* loss with respect to the entries of $h_t$. The state $h_t$ influences the total loss in two ways: directly through its own loss $\ell_t$, and indirectly through the next state $h_{t+1}$. The chain rule adds the two. For $t< T$,

```math
g_t=\nabla_{h_t}\ell_t + W_h^\top\bigl(g_{t+1}\odot\phi'(a_{t+1})\bigr).
```

The sign $\odot$ means multiplication entry by entry. Read the second term from the inside to the outside. The gradient $g_{t+1}$ arrives at the next state. It passes the activation function, so each entry is multiplied by the slope of its own unit. Then it passes the matrix, and going backward through a multiplication by $W_h$ means multiplying by the transposed matrix $W_h^\top$. Compare this with the scalar example: there it was $g_2=w\cdot(g_3\cdot(1-h_3^2))$, the same three factors.

At the end of the sequence there is no next state, so $g_T=\nabla_{h_T}\ell_T$. From there the recursion runs back to the first step.

Now the weights. Hold $h_{t-1}$ fixed and look at one single use of the matrix, at time $t$. The entry in row $i$ and column $j$ of $W_h$ multiplies $h_{t-1,j}$ and adds the result to $a_{t,i}$. So this use contributes $`(g_t\odot\phi'(a_t))_i\thinspace h_{t-1,j}`$ to the derivative. All pairs $(i,j)$ together form a column times a row, and the uses at all steps are added:

```math
\nabla_{W_h} L=\sum_{t=1}^{T}(g_t\odot\phi'(a_t))\thinspace h_{t-1}^\top .
```

Each summand has the shape $n\times n$ of $W_h$. The formula for $W_x$ is the same with $x_t$ in place of $h_{t-1}$, and for $b$ the last factor is missing.

Two mistakes are common here. The first is to use only the derivative of $\ell_t$ in place of $g_t$. This forgets that $h_t$ also influences all later losses. The second is to overwrite the gradient of $W_h$ at each step instead of adding to it.

**What must be stored?** The backward pass needs every $h_t$. For $B$ sequences of length $T$ and state width $n$ these are $T\cdot B\cdot n$ numbers. The memory for training grows linearly with the length, although the memory for *running* the network does not.

The program writes the general case as two short loops. In the code each state is a row, so transposes appear on the other side than in the formulas. Compare the line for `g` with the recursion, and note the `+=` for the weights.

```python
import numpy as np
import torch

class RNN:
    """Elman network. x has shape (T, B, d), the states have shape (T, B, n)."""

    def __init__(self, d, n, rng):
        self.Wx = rng.normal(0, 1 / np.sqrt(d), (n, d))
        self.Wh = rng.normal(0, 1 / np.sqrt(n), (n, n))
        self.b = np.zeros(n)

    def forward(self, x, h0):
        self.x = x
        self.h = [h0]
        for t in range(len(x)):
            a = self.h[-1] @ self.Wh.T + x[t] @ self.Wx.T + self.b
            self.h.append(np.tanh(a))
        return np.stack(self.h[1:])

    def backward(self, dh):
        """dh[t] is the derivative of loss number t with respect to the state h_t."""
        gWx = np.zeros_like(self.Wx)
        gWh = np.zeros_like(self.Wh)
        gb = np.zeros_like(self.b)
        dx = np.zeros_like(self.x)
        # The last state has no successor, so nothing arrives from the future.
        g_next = np.zeros_like(self.h[0])
        for t in reversed(range(len(self.x))):
            g = dh[t] + g_next
            da = g * (1 - self.h[t + 1] ** 2)
            gWh += da.T @ self.h[t]
            gWx += da.T @ self.x[t]
            gb += da.sum(0)
            dx[t] = da @ self.Wx
            g_next = da @ self.Wh
        return gWx, gWh, gb, dx, g_next

rng = np.random.default_rng(15)
T, B, d, n = 7, 3, 2, 4
net = RNN(d, n, rng)
x = rng.normal(size=(T, B, d))
h0 = rng.normal(size=(B, n))
# A made-up loss sum(R * h): its derivative with respect to the states is R.
R = rng.normal(size=(T, B, n))
out = net.forward(x, h0)
grads = net.backward(R)

ref = torch.nn.RNN(d, n).double()
with torch.no_grad():
    ref.weight_ih_l0.copy_(torch.tensor(net.Wx))
    ref.weight_hh_l0.copy_(torch.tensor(net.Wh))
    ref.bias_ih_l0.copy_(torch.tensor(net.b))
    ref.bias_hh_l0.zero_()
xt = torch.tensor(x, requires_grad=True)
ht = torch.tensor(h0[None], requires_grad=True)
out_ref, _ = ref(xt, ht)
(out_ref * torch.tensor(R)).sum().backward()
reference = [ref.weight_ih_l0.grad, ref.weight_hh_l0.grad, ref.bias_ih_l0.grad,
             xt.grad, ht.grad[0]]
print("largest difference in the states:",
      f"{np.abs(out - out_ref.detach().numpy()).max():.0e}")
for name, mine, theirs in zip(["Wx", "Wh", "b", "x", "h0"], grads, reference):
    gap = np.abs(mine - theirs.numpy()).max()
    print(f"  gradient of {name:2}: largest difference {gap:.0e}")
    assert gap < 1e-12
```

All gradients agree with those of PyTorch up to rounding errors of about $10^{-15}$.

**Practice.** Take a scalar recurrence without tanh, $h_t=wh_{t-1}+x_t$, with $h_0=0$, $x_1=2$, $x_2=3$. The only loss is $L=h_2^2/2$. Find $dL/dw$ at $w=1/2$.

**Solution.** The states are $h_1=2$ and $h_2=2w+3=4$. The derivative of the loss with respect to $h_2$ is 4. The last use of $w$ contributes $4h_1=8$. The first use contributes zero because it multiplies $h_0=0$. As a check, differentiate $L=(2w+3)^2/2$ directly: $2(2w+3)=8$ at the chosen weight.

### Why gradients vanish or explode

We saw the signal shrink over three steps. What happens over a hundred?

Collect in one matrix how a small change of $h_{t-1}$ changes $h_t$. This matrix of derivatives is the **Jacobian** of one step (Chapter 2). A change of $h_{t-1}$ first passes $W_h$, and then each entry is multiplied by its slope:

```math
J_t=\frac{\partial h_t}{\partial h_{t-1}}=D_tW_h,\qquad D_t=\mathrm{diag}\big(\phi'(a_t)\big).
```

$D_t$ is a diagonal matrix, because the activation acts on each entry separately. For several steps the matrices are multiplied, with the earliest step on the right because it acts first:

```math
\frac{\partial h_T}{\partial h_k}=J_TJ_{T-1}\cdots J_{k+1},\qquad
\nabla_{h_k} L_T=(J_TJ_{T-1}\cdots J_{k+1})^\top\nabla_{h_T} L_T .
```

The second formula carries the gradient of a loss $L_T$ at the end back to step $k$. It is a product of $T-k$ matrices, and such a product behaves like a power. It tends to shrink or to grow exponentially.

**One unit, no tanh.** Here $J_t=w$, and the gradient is multiplied by $w^{T-k}$. For $w=0.9$ and 100 steps this is $0.9^{100}=2.7\cdot10^{-5}$. For $w=1.1$ it is $1.1^{100}=1.4\cdot10^4$. Only $|w|=1$ keeps the size.

**An upper bound for the general case.** Write $\Vert A\Vert_2$ for the largest factor by which a matrix $A$ can stretch a vector. This is the largest singular value of $A$, and it is the same for $A^\top$ (Chapter 1). By definition $\Vert Av\Vert_2\le\Vert A\Vert_2\Vert v\Vert_2$. Let $\gamma$ be a number that the slopes never exceed, $|\phi'|\le\gamma$. For tanh and ReLU $\gamma=1$, for the sigmoid function $\gamma=1/4$. A diagonal matrix stretches at most by its largest entry, so $\Vert D_t\Vert_2\le\gamma$. Apply this at each of the $T-k$ steps:

```math
\Vert\nabla_{h_k} L_T\Vert_2
\le (\gamma\Vert W_h\Vert_2)^{T-k}\thinspace\Vert\nabla_{h_T} L_T\Vert_2 .
```

What follows from this bound, and what does not? Interviewers like to test exactly this.

*Small norm.* If $`\gamma\Vert W_h\Vert_2`$ is below 1, the gradient must vanish. The bound itself goes to zero exponentially. The condition is **sufficient** for vanishing.

*It is not necessary.* A gradient can vanish although the norm is large, because the slopes $D_t$ may be far below $\gamma$.

*Explosion.* If the gradient explodes, then $`\gamma\Vert W_h\Vert_2`$ must be above 1. This is the same statement read backwards. A norm above 1 is **necessary** for an explosion.

*It is not sufficient.* An upper bound that grows does not say that the thing below it grows.

### Eigenvalues or singular values?

Many answers use the largest eigenvalue instead of the largest singular value. For a *linear* recurrence with a fixed matrix, this is right in the long run. The product is then the power $`W_h^{T-k}`$. Its size behaves like $\rho^{T-k}$, where the **spectral radius** $\rho$ is the largest absolute value of an eigenvalue. A gradient that points along an eigenvector of $`W_h^\top`$ is multiplied by the eigenvalue at every step. Take $`W_h=\mathrm{diag}(1.1,0.9)`$. After ten steps the gradient $(1,0)$ has become $(1.1^{10},0)=(2.59,0)$, and $(0,1)$ has become $(0,0.35)$. One direction explodes while the other vanishes, in the same network at the same time.

But two warnings belong to it.

*"In the long run" can be long.* Take

```math
W_h=\begin{pmatrix}0.5&4\cr 0&0.5\end{pmatrix}.
```

Both eigenvalues are $0.5$, so in the end everything vanishes. But one step back turns the gradient $(1,0)$ into $W_h^\top(1,0)^\top=(0.5,4)^\top$, four times as long. The program below shows the length after more steps: $4.03$, $4.01$, $3.00$, and only then a decrease, to $0.08$ after ten steps. The largest singular value, $4.06$, announces this growth. The eigenvalues do not. This is the transient growth of matrices whose eigenvectors are not perpendicular (Chapters 1 and 19).

*With an activation function, the eigenvalues of the weight matrix do not decide at all.* Look at

```math
W_h=\begin{pmatrix}2&-2\cr 2&-2\end{pmatrix},\qquad W_hW_h=\begin{pmatrix}0&0\cr 0&0\end{pmatrix}.
```

Both eigenvalues are zero. In a linear recurrence every gradient is gone after two steps. Now let the second unit be saturated, so that its slope is nearly 0, while the first unit has slope 1. The Jacobian becomes

```math
D_tW_h=\begin{pmatrix}1&0\cr 0&0\end{pmatrix}\begin{pmatrix}2&-2\cr 2&-2\end{pmatrix}=\begin{pmatrix}2&-2\cr 0&0\end{pmatrix},
```

and this matrix has the eigenvalue 2. If the second unit stays saturated, the gradient doubles at every step. So the condition "spectral radius of $`W_h`$ below 1" does not protect a nonlinear network from explosion. The condition with the singular value does. The well-known paper of Pascanu, Mikolov and Bengio (2013) speaks of the largest eigenvalue in its main text (the arXiv version that we read). The step of its proof that bounds a product of norms needs the largest singular value.

| Statement | Linear, $h_t=W_hh_{t-1}+\ldots$ | With tanh |
| --- | --- | --- |
| $\rho(W_h)$ below 1 | vanishes in the end, may grow first | decides nothing |
| $\Vert W_h\Vert_2$ below 1 | vanishes from the first step on | vanishes from the first step on |
| $\Vert W_h\Vert_2$ above 1 | may grow for some steps | may grow, or may still vanish |
| $\rho(W_h)$ above 1 | grows in at least one direction | saturation may still stop it |

The program first follows the non-normal matrix. Then it runs a tanh network with 32 units over 60 steps. Its matrix is a multiple of an orthogonal matrix, so *all* singular values are equal, and only the slopes can make a difference. Compare the last two columns.

```python
import numpy as np
np.set_printoptions(precision=4, suppress=True)

# 1. The eigenvalues promise decay, but the gradient grows first.
W = np.array([[0.5, 4.0], [0.0, 0.5]])
print("eigenvalues", np.linalg.eigvals(W), " largest singular value",
      round(np.linalg.norm(W, 2), 3))
g = np.array([1.0, 0.0])
lengths = []
for k in range(1, 21):
    g = W.T @ g
    lengths.append(np.linalg.norm(g))
print("length of the gradient after 1, 2, 3, 5, 10, 20 steps back:",
      np.array(lengths)[[0, 1, 2, 4, 9, 19]])

# 2. A large matrix is not enough for an explosion: tanh can win.
rng = np.random.default_rng(1)
n, T = 32, 60
Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
def gradient_norms(gain, input_size):
    W = gain * Q
    h = np.zeros(n)
    slopes = []
    for t in range(T):
        h = np.tanh(W @ h + input_size * rng.normal(size=n))
        slopes.append(1 - h ** 2)
    g = np.ones(n) / np.sqrt(n)
    for s in reversed(slopes):
        g = W.T @ (s * g)
    return np.linalg.norm(g), np.mean(slopes)
for gain, size in [(0.9, 0.1), (1.0, 0.1), (1.5, 0.1), (1.5, 3.0), (3.0, 0.1)]:
    norm, slope = gradient_norms(gain, size)
    print(f"all singular values {gain}, input size {size}: mean slope {slope:.2f}, "
          f"gradient after {T} steps {norm:.1e}, bound {gain ** T:.1e}")
```

| All singular values | Input size | Mean slope | Gradient after 60 steps | Upper bound |
| ---: | ---: | ---: | ---: | ---: |
| 0.9 | 0.1 | 0.97 | $2.8\cdot10^{-4}$ | $1.8\cdot10^{-3}$ |
| 1.0 | 0.1 | 0.94 | $2.9\cdot10^{-2}$ | 1 |
| 1.5 | 0.1 | 0.66 | 93 | $3.7\cdot10^{10}$ |
| 1.5 | 3.0 | 0.23 | $9.5\cdot10^{-16}$ | $3.7\cdot10^{10}$ |
| 3.0 | 0.1 | 0.31 | $5.2\cdot10^{5}$ | $4.2\cdot10^{28}$ |

Rows three and four have the *same* weights. With small inputs the gradient grows. With large inputs the units saturate, and it vanishes completely. The product along the path that the states actually take decides, not the matrix alone.

**A memory that is stable has a vanishing gradient.** Return to the cell with $w=1.5$, which stored the sign forever at $\pm0.8586$. Its factor per step is $w(1-h^2)=1.5\cdot(1-0.7372)=0.394$. After 50 steps this gives $6\cdot10^{-21}$. This is no accident. A stored value is stable if small disturbances die out, that is, if the factor per step is below 1 in absolute value. But the gradient is multiplied by the same factor. So a memory of this kind that resists noise cannot receive a learning signal from far away. Bengio, Simard and Frasconi (1994) discovered this conflict between keeping information safely and learning it by gradient descent. Gated cells soften it by making the factor a quantity that the network can switch.

**Consequences.** The two problems look different in practice. Exploding gradients are loud. The loss suddenly jumps, or the weights become `NaN` ("not a number", the result of an overflow). Clipping, which comes next, handles them.

Vanishing gradients are silent. The loss goes down, because the network learns the short dependencies well. It simply never learns the long ones. Take the sentence "The keys that I left on the kitchen table yesterday are missing". The verb "are" depends on "keys", with eight words in between, and not on "table". A plain network receives only a weak signal that connects the two, mixed with strong signals from the neighbours.

One more point is often said wrongly. The *total* gradient of $W_h$ usually does not vanish, because it is a sum over all distances, and the short distances contribute normally. What vanishes is the *share* of the long distances. You will therefore not find the problem by looking at the norm of the weight gradient. You must measure the gradient by distance, as we do later.

### Gradient clipping

Why does a single large gradient do so much harm? Take the simplest network again, $h_t=wh_{t-1}$ with $h_0=1$, and demand $h_{20}=0.5$. Then $h_{20}=w^{20}$, the loss is $L(w)=\frac12(w^{20}-0.5)^2$, and

```math
\frac{dL}{dw}=(w^{20}-0.5)\cdot20\thinspace w^{19}.
```

At $w=1.0$ this is $0.5\cdot20=10$. At $w=1.2$ we have $1.2^{20}=38.3$, and the gradient is about $24{,}200$. The loss is almost flat below $w=0.9$ and rises like a wall above 1. With the learning rate $0.01$, a step from $w=1.2$ moves the weight by $-242$, to $w=-240.6$. The next value overflows any reasonable range. The direction of the step was correct. Only its length was absurd.

**Clipping by norm** therefore keeps the direction and limits the length. Let $g$ be the gradient of all parameters, written as one long vector, and let $\tau$ be the threshold:

```math
g\ \leftarrow\ \begin{cases} g & \text{if }\Vert g\Vert\le\tau,\cr \tau\thinspace g/\Vert g\Vert & \text{if }\Vert g\Vert>\tau.\end{cases}
```

```python
import numpy as np

# h_t = w h_{t-1}, h_0 = 1, target 0.5 after 20 steps: L(w) = (w^20 - 0.5)^2 / 2.
T, target = 20, 0.5
loss = lambda w: 0.5 * (w ** T - target) ** 2
grad = lambda w: (w ** T - target) * T * w ** (T - 1)
for w in (0.5, 0.9, 1.0, 1.1, 1.2):
    print(f"w={w}: h_T={w ** T:9.4f}  loss={loss(w):10.4f}  dL/dw={grad(w):12.4g}")
print("best w:", round(target ** (1 / T), 4))

def clip(g, threshold):
    size = abs(g)
    return g if size <= threshold else g * threshold / size

for threshold in (None, 1.0):
    w = 1.2
    path = [w]
    clipped = 0
    for step in range(200):
        g = grad(w)
        if threshold is not None:
            clipped += abs(g) > threshold
            g = clip(g, threshold)
        w = w - 0.01 * g
        path.append(w)
        if abs(w) > 1e3:
            break
    print(f"threshold {threshold}: first weights {[round(p, 3) for p in path[:4]]}, "
          f"after {len(path) - 1} steps w={w:.4g}, clipped steps {clipped}")

# In several dimensions, norm clipping keeps the direction. Clipping entries does not.
g = np.array([30.0, 0.4])
by_norm = g * min(1, 1 / np.linalg.norm(g))
by_value = np.clip(g, -1, 1)
print("gradient", g, " by norm", by_norm.round(4), " by value", by_value)
```

Without clipping, the second step lands at $w=1.5\cdot10^{92}$. With $\tau=1$ the weight walks down in steps of $0.01$. After 23 clipped steps it reaches the harmless region, and it ends at the best value $0.9659=0.5^{1/20}$.

The last line of the output shows why one clips the norm and not the single entries. The gradient $(30,0.4)$ becomes $(0.9999,0.0133)$ by norm, the same direction. Clipping each entry to $[-1,1]$ gives $(1,0.4)$, which points somewhere else.

Three remarks for practice. Clip *after* the backward pass and *before* the optimizer step, and with mixed precision only after undoing the loss scaling. Common thresholds lie between about 0.5 and 5. More important than the number is to log how often clipping happens. If nearly every step is clipped, the length of the gradient no longer matters, and you run a different method: normalized gradient descent with a fixed step length. And clipping does nothing for vanishing gradients. It can only shorten.

### Truncated BPTT

What if the sequence never ends, as with a sensor or a long text? We cannot store all states. **Truncated BPTT** cuts the stream into chunks of $k$ steps. The last state of one chunk is the first state of the next, but it is passed on as a mere number, cut off from the computation that produced it. In PyTorch this is `h = h.detach()`. The backward pass then stops at the beginning of the chunk.

So the *forward* information flows across the border and the *gradient* does not. Memory and work per update are proportional to $k$, not to the length of the stream. The price is that no gradient connects an error with a cause that lies in an earlier chunk.

What does this mean for learning? The usual sentence is "the network cannot learn dependencies longer than $k$". That is almost right, and the exception is instructive. We train the corridor with 20 steps, but let the gradient go back only 5, 10 or all 20 steps. The sign is at step 1, and so it lies outside the reach of the two short versions. The program uses the training code from the experiment later in this chapter, so its output is shown here and the code follows there.

| Cell | Gradient reaches 5 steps | 10 steps | all 20 steps |
| --- | --- | --- | --- |
| GRU | 0.25, 0.25, 0.25 | 0.25, 0.26, 0.25 | 1.00, 1.00, 1.00 |
| LSTM that starts with long memories | 0.88, 0.94, 0.86 | 1.00, 1.00, 1.00 | 1.00, 1.00, 1.00 |

The numbers are accuracies of three runs, and guessing gives 0.25 because there are four possible signs. The GRU behaves as the usual sentence says. The LSTM in the second row starts with forget gates spread up to $0.95$, so it *already happens* to keep some trace of the sign, without having learned to do so. The output layer, which lies within the reach of the gradient, learns to read this trace. So truncation removes the signal that would *teach* the network to store something. If the information is in the state anyway, the network can still learn to use it.

**Stateful and stateless training.** If the state is carried from batch to batch, row $r$ of the next batch must contain the continuation of row $r$ of the present batch. This is called stateful training. If you shuffle the chunks, you must reset the state to zero for each chunk, which is stateless training. Carrying a state over shuffled data gives each sequence the memory of a stranger. This is a frequent bug.

**Practice.** (a) A tanh network has $\Vert W_h\Vert_2=0.8$. Bound the gradient after 30 steps. (b) The same with $\Vert W_h\Vert_2=1.3$. What can you say? (c) The gradient norm is 12 and the threshold is 3. By what factor is the gradient $(12,0)$ multiplied, and what is the result?

**Solutions.** (a) At most $0.8^{30}=0.0012$ of its original length. (b) Only that it is at most $1.3^{30}=2620$ times as long. It may grow or vanish. (c) By $3/12=1/4$, giving $(3,0)$.

## Gated recurrent units

The plain cell rewrites its whole state at every step, whether or not something important happened. The corridor needs the opposite: write at the sign, then leave the memory alone. A **gate** is a number between 0 and 1 that multiplies a signal. Zero means closed, one means open. If the network calculates its gates from the input and the state, it can decide at each step what to keep, what to write and what to show.

### LSTM

The **long short-term memory** (LSTM; Hochreiter and Schmidhuber, 1997) keeps two states. The *cell state* $c_t$ is the memory itself. The *hidden state* $h_t$ is the part of it that is shown to the outside. The original cell could only add to its memory. Gers, Schmidhuber and Cummins (2000) added the forget gate, because in a long stream without marked ends the memory must be able to reset itself.

Write $z_t=[h_{t-1};x_t]$ for the old hidden state and the input, one below the other, a vector of $n+d$ numbers. Four linear layers read it:

```math
f_t=\sigma(W_fz_t+b_f),\quad i_t=\sigma(W_iz_t+b_i),\quad o_t=\sigma(W_oz_t+b_o),\quad\tilde c_t=\tanh(W_cz_t+b_c),
```

and the states are updated by

```math
c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t,\qquad h_t=o_t\odot\tanh(c_t).
```

All of $f_t,i_t,o_t,\tilde c_t,c_t,h_t$ are vectors with $n$ entries. The function $\sigma(a)=1/(1+e^{-a})$ is the sigmoid, whose values lie between 0 and 1. In words:

The **forget gate** $f_t$ says how much of each old memory entry is kept. The name is unlucky: $f=1$ means "forget nothing". The **candidate** $\tilde c_t$ is what could be written. The **input gate** $i_t$ says how much of it is written. The **output gate** $o_t$ says how much of the memory is shown in $h_t$, and with it to the output layer and to the gates of the next step.

Why sigmoid for the gates? Their task is to be a factor between 0 and 1. In an ordinary hidden layer we dislike the sigmoid, because its slope is almost zero for large inputs (Chapter 13). Here this *saturation* is useful in one respect: a gate can stay firmly open or closed although its input wobbles. It has a cost as well. A gate that is firmly closed has almost no slope, and so it is hard to teach it to open.

**The corridor with one memory cell.** Let the input have two numbers, the sign $s_t$ ($+1$ or $-1$, and 0 in the corridor) and a marker $m_t$ that is 1 when a sign is visible. We choose the weights by hand:

```math
f_t=\sigma(4),\qquad i_t=\sigma(8m_t-4),\qquad \tilde c_t=\tanh(2s_t),\qquad o_t=\sigma(4).
```

We have $\sigma(4)=0.982$ and $\sigma(-4)=0.018$. At the sign "right" the input gate is $\sigma(8-4)=0.982$ and the candidate is $\tanh(2)=0.964$. The memory was empty, so $c_1=0.982\cdot0+0.982\cdot0.964=0.947$. In the corridor the input gate falls to $0.018$, and there is nothing to write, $\tilde c=0$. So $c_2=0.982\cdot0.947=0.930$ and $c_3=0.913$. The shown state is $h_3=0.982\cdot\tanh(0.913)=0.710$. Compare it with the plain cell, which had $0.490$ after three steps.

```python
import numpy as np
sigmoid = lambda z: 1 / (1 + np.exp(-z))

# One memory cell for the corridor.
# Input: the sign s (+1 or -1) and a marker m (1 = a sign is visible).
def corridor_cell(s, m, h, c, forget_bias=4.0):
    f = sigmoid(forget_bias)          # keep the memory
    i = sigmoid(8 * m - 4)            # write only when the marker is on
    g = np.tanh(2 * s)                # what to write
    o = sigmoid(4.0)                  # show the memory
    c = f * c + i * g
    h = o * np.tanh(c)
    return h, c, (f, i, g, o)

for sign in (1, -1):
    h = c = 0.0
    for t, (s, m) in enumerate([(sign, 1), (0, 0), (0, 0)], start=1):
        h, c, gates = corridor_cell(s, m, h, c)
        names = "  ".join(f"{k}={v:+.3f}" for k, v in zip("figo", gates))
        print(f"sign {sign:+d}, step {t}: {names}  c={c:+.4f}  h={h:+.4f}")

for bias in (0, 1, 4, 6):
    h, c, _ = corridor_cell(1, 1, 0.0, 0.0, bias)
    for _ in range(49):
        h, c, _ = corridor_cell(0, 0, h, c, bias)
    print(f"forget bias {bias}: f={sigmoid(bias):.4f}, after 50 steps "
          f"c={c:.2e}, h={h:.2e}")
```

| Forget bias | $f$ | Memory $c$ after 50 steps |
| ---: | ---: | ---: |
| 0 | 0.5000 | $1.7\cdot10^{-15}$ |
| 1 | 0.7311 | $2.0\cdot10^{-7}$ |
| 4 | 0.9820 | 0.389 |
| 6 | 0.9975 | 0.839 |

The table shows how sensitive the memory is. A forget gate of $0.73$ sounds almost open, and yet after 50 steps nothing is left. For long memories the gate must be *very* close to 1.

**Why the cell state carries gradients.** Treat the gates as given numbers for a moment. How does a small change of $c_{t-1}$ change $c_t$? In $c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t$ the old memory is multiplied by the forget gate and nothing else happens to it. So the Jacobian of this direct path is

```math
\frac{\partial c_t}{\partial c_{t-1}}\Big|_{\text{gates fixed}}=\mathrm{diag}(f_t),
```

and over many steps the gradient of each memory entry is multiplied by the product of its own forget gates. Compare this with the plain cell, where every step multiplies by a full matrix and by the slope of tanh. Here there is no matrix and no slope. If the forget gates stay near 1, the gradient travels back almost unchanged. Hochreiter and Schmidhuber called this path, then with the factor exactly 1, the **constant error carousel**. It resembles the skip connection of a residual network, but through time instead of through layers (Chapter 13).

**What the usual story leaves out.** "The LSTM has a gradient highway, so it solves the vanishing gradient." Three things are missing in this sentence.

First, the highway is only as good as the forget gates. With $f=0.73$ the direct path fades faster than that of a plain cell with $w=0.9$ and small states.

Second, the gates are not given numbers. They depend on $h_{t-1}$, and so on $c_{t-1}$. The complete Jacobian has more terms, which pass through weight matrices and slopes as in a plain cell. They can vanish or explode. We write them out later and measure them there.

Third, and this is the most interesting point, the gates themselves must be *learned*. To learn that the forget gate should stay open in the corridor, the network needs a gradient that connects the end of the corridor with the sign. But before the gate is open, this gradient has vanished. So the highway exists only after it has been built, and it is hard to build. Fan, Manolache and van Gemert (2026) study this circle under the name "RNN homunculus". Our experiment below shows it clearly.

So an honest sentence is: an LSTM *mitigates* the problem. For language, Khandelwal et al. (2018) measured how much context a trained LSTM language model really uses. It was about 200 words on average, and beyond about 50 words the order of the words no longer mattered.

**The forget-gate bias.** A simple help is to start with open gates. The input-dependent part of a gate is small at the beginning, so $f\approx\sigma(b_f)$. Setting $b_f$ to 1 or 2 gives $f=0.73$ or $0.88$ instead of $0.5$. Jozefowicz, Zaremba and Sutskever (2015) searched through more than ten thousand cell variants and reported that a forget bias of 1 closes the gap between the LSTM and the GRU. How large the bias should be depends on the length of the memory, and we calculate this below. In PyTorch the bias starts near 0. You must set it yourself.

**Parameters.** Each of the four blocks is a matrix from $n+d$ to $n$ numbers with a bias, so the LSTM has $4\bigl(n(n+d)+n\bigr)$ parameters, four times as many as the Elman network. Programs calculate all four blocks in one matrix product with $4n$ outputs and then cut the result into four pieces. One large product is faster than four small ones. The library cuDNN of Nvidia goes further and runs the whole loop over time in one optimized routine.

### GRU

The **gated recurrent unit** (GRU; Cho et al., 2014) has the same idea with fewer parts. There is only one state $h_t$, and two gates:

```math
z_t=\sigma(W_zx_t+U_zh_{t-1}+b_z),\qquad r_t=\sigma(W_rx_t+U_rh_{t-1}+b_r),
```

```math
\tilde h_t=\tanh\big(W_hx_t+U_h(r_t\odot h_{t-1})+b_h\big),\qquad
h_t=(1-z_t)\odot h_{t-1}+z_t\odot\tilde h_t.
```

The matrices $W$ read the input, the matrices $U$ read the old state. The **update gate** $z_t$ mixes the old state and the candidate $\tilde h_t$. With $z=0$ the old state is copied, with $z=1$ it is replaced. One gate does the work of two: in the language of the LSTM, $f=1-z$ and $i=z$. Whatever is forgotten makes exactly as much room for something new. The **reset gate** $r_t$ decides how much of the past is used in forming the candidate. With $r=0$ the candidate depends on the input alone, as if a new sequence began.

*By hand.* One unit has the old state $0.6$ and the candidate $-0.2$. With $z=0.1$ the new state is $0.9\cdot0.6+0.1\cdot(-0.2)=0.52$. The memory is nearly kept. With $z=0.8$ it is $0.2\cdot0.6+0.8\cdot(-0.2)=-0.04$. The memory is nearly replaced.

The direct path from $h_{t-1}$ to $h_t$ has the Jacobian $\mathrm{diag}(1-z_t)$. If the update gates stay near 0, the gradient passes almost unchanged. All that was said about the highway of the LSTM, including the three warnings, holds here too.

With three blocks instead of four, the GRU has 25% fewer parameters at the same width. Which one is better? Chung et al. (2014) found the two comparable, and both better than plain tanh units, on music and speech data. Greff et al. (2017) compared eight LSTM variants in 5,400 runs and found none that improves significantly on the standard LSTM. The forget gate and the output activation were its most important parts. There is one difference in principle. An LSTM memory can grow without limit and so can count. A GRU state is a mixture of values between $-1$ and $1$ and cannot leave this range. We return to this in the section on what recurrent networks can compute.

### Count the parameters by hand

This is one of the most frequent small tasks in interviews, and there is a trap in it. For one *block* with $d$ inputs and $n$ units count the input matrix $nd$, the state matrix $n^2$ and the bias $n$. The plain cell has one block, the GRU three, the LSTM four.

Take $d=64$ and $n=128$. One block has $128\cdot64+128\cdot128+128=8{,}192+16{,}384+128=24{,}704$ parameters. So the GRU has $74{,}112$ and the LSTM $98{,}816$.

Now the trap. PyTorch keeps *two* bias vectors per block, one with the input matrix and one with the state matrix. They are always added, so the second one adds no ability. But they are counted. Each block then has $n$ parameters more: $24{,}832$, and $74{,}496$ for the GRU and $99{,}328$ for the LSTM. Say in the interview which convention you use.

For several layers, the second layer receives $n$ inputs instead of $d$, or $2n$ if the first is bidirectional. A bidirectional layer has everything twice. For two bidirectional LSTM layers with $d=64$, $n=128$ in PyTorch, the first layer has $2\cdot99{,}328=198{,}656$. The second has $d=256$, thus $2\cdot4\cdot(128\cdot256+128^2+2\cdot128)=395{,}264$. Together these are $593{,}920$.

```python
import torch

def counts(d, n):
    block = n * d + n * n                 # one matrix for the input, one for the state
    return {"RNN": block + n, "GRU": 3 * (block + n), "LSTM": 4 * (block + n)}

for d, n in ((64, 128), (300, 1000), (512, 512)):
    print(f"input {d}, state {n}")
    for name, one_bias in counts(d, n).items():
        layer = getattr(torch.nn, name)(d, n)
        in_torch = sum(p.numel() for p in layer.parameters())
        blocks = {"RNN": 1, "GRU": 3, "LSTM": 4}[name]
        assert in_torch == one_bias + blocks * n
        print(f"  {name:4}: {one_bias:>9,} with one bias, {in_torch:>9,} in PyTorch")
conv = torch.nn.Conv1d(64, 128, 3)
print("convolution, 64 to 128 channels, kernel 3:",
      sum(p.numel() for p in conv.parameters()))
two = torch.nn.LSTM(64, 128, num_layers=2, bidirectional=True)
print("two bidirectional LSTM layers:", f"{sum(p.numel() for p in two.parameters()):,}")
```

| Layer, $d=64$, $n=128$ | One bias per block | PyTorch |
| --- | ---: | ---: |
| Elman RNN | 24,704 | 24,832 |
| GRU | 74,112 | 74,496 |
| LSTM | 98,816 | 99,328 |
| Convolution, 128 filters of width 3 | 24,704 | 24,704 |

The last row is there because a reported interview task asks for this comparison (Question R1 below). By coincidence the convolution has exactly as many parameters as the plain cell with one bias: $64\cdot3\cdot128=24{,}576$ weights, and $8{,}192+16{,}384=24{,}576$ as well.

### LSTM and GRU from scratch

In a coding interview you may be asked to write these cells without `nn.LSTM`. Before writing, look up the convention you want to match. The [PyTorch documentation of the LSTM](https://docs.pytorch.org/docs/2.16/generated/torch.nn.LSTM.html) gives

```math
\begin{aligned}
i_t&=\sigma(W_{ii}x_t+b_{ii}+W_{hi}h_{t-1}+b_{hi}),&
f_t&=\sigma(W_{if}x_t+b_{if}+W_{hf}h_{t-1}+b_{hf}),\cr
g_t&=\tanh(W_{ig}x_t+b_{ig}+W_{hg}h_{t-1}+b_{hg}),&
o_t&=\sigma(W_{io}x_t+b_{io}+W_{ho}h_{t-1}+b_{ho}),
\end{aligned}
```

with $c_t=f_t\odot c_{t-1}+i_t\odot g_t$ and $h_t=o_t\odot\tanh(c_t)$. It calls the candidate $g_t$, and the four blocks lie in the weight matrix in the order $i,f,g,o$. The forget gate is therefore the *second* quarter. Whoever sets the forget bias must write to the entries from $n$ to $2n$.

The program contains both cells. Look at three places: the input product is calculated for all steps at once, the four pieces are cut with `chunk`, and the GRU can apply its reset gate in two ways, which the next section explains.

```python
import torch
from torch import nn
torch.manual_seed(15)

class LSTM(nn.Module):
    """One layer, input (T, B, d). Gate order as in PyTorch: i, f, g, o."""

    def __init__(self, d, n):
        super().__init__()
        self.n = n
        self.x2h = nn.Linear(d, 4 * n)
        self.h2h = nn.Linear(n, 4 * n)

    def forward(self, x, state=None):
        if state is None:
            zeros = x.new_zeros(x.shape[1], self.n)
            state = (zeros, zeros)
        h, c = state
        from_x = self.x2h(x)                  # all time steps in one product
        outputs = []
        for t in range(len(x)):
            i, f, g, o = (from_x[t] + self.h2h(h)).chunk(4, dim=-1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            h = torch.sigmoid(o) * torch.tanh(c)
            outputs.append(h)
        return torch.stack(outputs), (h, c)

class GRU(nn.Module):
    """Gate order r, z, n. reset_after=False gives the paper's cell."""

    def __init__(self, d, n, reset_after=True):
        super().__init__()
        self.n = n
        self.reset_after = reset_after
        self.x2h = nn.Linear(d, 3 * n)
        self.h2h = nn.Linear(n, 3 * n)

    def forward(self, x, h=None):
        h = x.new_zeros(x.shape[1], self.n) if h is None else h
        from_x = self.x2h(x)
        outputs = []
        for t in range(len(x)):
            xr, xz, xn = from_x[t].chunk(3, dim=-1)
            hr, hz, hn = self.h2h(h).chunk(3, dim=-1)
            r = torch.sigmoid(xr + hr)
            z = torch.sigmoid(xz + hz)
            if self.reset_after:
                past = r * hn
            else:
                W, b = self.h2h.weight[2 * self.n:], self.h2h.bias[2 * self.n:]
                past = (r * h) @ W.T + b
            new = torch.tanh(xn + past)
            h = z * h + (1 - z) * new         # here z = 1 means: keep the old state
            outputs.append(h)
        return torch.stack(outputs), h

def copy_weights(mine, ref):
    with torch.no_grad():
        mine.x2h.weight.copy_(ref.weight_ih_l0)
        mine.h2h.weight.copy_(ref.weight_hh_l0)
        mine.x2h.bias.copy_(ref.bias_ih_l0)
        mine.h2h.bias.copy_(ref.bias_hh_l0)

d, n, T, B = 5, 6, 12, 3
x = torch.randn(T, B, d, dtype=torch.float64)
R = torch.randn(T, B, n, dtype=torch.float64)
for Mine, Ref in ((LSTM, nn.LSTM), (GRU, nn.GRU)):
    mine, ref = Mine(d, n).double(), Ref(d, n).double()
    copy_weights(mine, ref)
    out, out_ref = mine(x)[0], ref(x)[0]
    (out * R).sum().backward()
    (out_ref * R).sum().backward()
    gap = (out - out_ref).abs().max().item()
    pairs = [(mine.x2h.weight, ref.weight_ih_l0), (mine.h2h.weight, ref.weight_hh_l0),
             (mine.x2h.bias, ref.bias_ih_l0), (mine.h2h.bias, ref.bias_hh_l0)]
    ggap = max((a.grad - b.grad).abs().max().item() for a, b in pairs)
    count = sum(p.numel() for p in mine.parameters())
    assert count == sum(p.numel() for p in ref.parameters())
    small = torch.randn(4, 2, d, dtype=torch.float64, requires_grad=True)
    ok = torch.autograd.gradcheck(lambda v: mine(v)[0], (small,))
    print(f"{Mine.__name__:4}: outputs differ by {gap:.0e}, gradients by {ggap:.0e}, "
          f"{count} parameters, gradient check {ok}")

paper = GRU(d, n, reset_after=False).double()
pytorch = nn.GRU(d, n).double()
copy_weights(paper, pytorch)
difference = (paper(x)[0] - pytorch(x)[0]).abs().max().item()
print(f"paper's reset gate with PyTorch's weights: outputs differ by {difference:.3f}")
```

The outputs and all gradients agree with PyTorch to rounding error, and so do the parameter counts, 312 and 234. The gradient check compares the backward pass with finite differences. The last line shows what happens if the reset gate is applied as in the paper while the weights come from PyTorch: the outputs differ by $0.218$, although no error is reported.

### Check where a GRU applies the reset gate

The GRU equations above first multiply the old state entry by entry with the reset gate, and then mix the entries with the matrix $U_h$. Another convention mixes first and applies the gate to the result. The two differ as soon as the matrix mixes entries.

For example, take $h=(2,4)$, the reset gate $r=(1/2,1/4)$, and let $U_h$ swap the two entries. Gate first: $r\odot h=(1,1)$, and swapping gives $(1,1)$. Matrix first: $U_hh=(4,2)$, and then $r\odot(4,2)=(2,1/2)$. After the tanh the candidates are different.

The [PyTorch GRU equations](https://docs.pytorch.org/docs/2.16/generated/torch.nn.GRU.html) use the second convention, called *reset after*. Its reset gate also multiplies the recurrent bias of the candidate: $n_t=\tanh(W_{in}x_t+b_{in}+r_t\odot(W_{hn}h_{t-1}+b_{hn}))$. The documentation says that this differs from the original paper on purpose, for efficiency. The reason is easy to see in our code. With the gate at the end, one product with one fused matrix yields all three blocks. With the gate first, the candidate needs a second product after $r_t$ is known.

Check the update gate too. In the equations of this book, $z_t=1$ writes the candidate and $z_t=0$ keeps the old state. PyTorch has it the other way round: $h_t=(1-z_t)\odot n_t+z_t\odot h_{t-1}$. The same gate value $0.8$ then means different mixtures. For the old state $0.6$ and the candidate $-0.2$ we get $0.2\cdot0.6+0.8\cdot(-0.2)=-0.04$ in the first convention and $0.8\cdot0.6+0.2\cdot(-0.2)=0.44$ in the second. Match the equations and the order of the blocks before you compare weights or bias settings from different programs. A GRU that should start with long memories needs a *negative* update bias in one convention and a *positive* one in the other.

### Track both gradients in an LSTM step

Now the backward pass of the LSTM. It looks long, but each line is one application of the product rule. Write a bar over a variable for the derivative of the total loss with respect to it: $\bar c_t$ means $\partial L/\partial c_t$.

*What arrives.* The hidden state $h_t$ receives derivatives from its own prediction and from the next step, whose gates have read it. Their sum is $\bar h_t$. The cell state $c_t$ also receives a derivative directly from the next cell update. Call it $\bar c_t^{\mathrm{later}}$.

*Through the output.* In $h_t=o_t\odot\tanh(c_t)$ there are two factors. The derivative for one factor is $\bar h_t$ times the other factor. So the output gate receives $\bar o_t=\bar h_t\odot\tanh(c_t)$. The cell receives $\bar h_t\odot o_t$, times the slope of tanh, in addition to what came from later:

```math
\bar c_t=\bar c_t^{\mathrm{later}}+\bar h_t\odot o_t\odot(1-\tanh^2(c_t)).
```

*Through the cell update.* In $c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t$ each product again gives the derivative of one factor by multiplying with the other:

```math
\bar f_t=\bar c_t\odot c_{t-1},\quad
\bar c_{t-1}^{\mathrm{later}}=\bar c_t\odot f_t,\quad
\bar i_t=\bar c_t\odot\tilde c_t,\quad
\bar{\tilde c}_t=\bar c_t\odot i_t .
```

The second formula is the highway: the derivative of the memory goes back multiplied by the forget gate and by nothing else.

*Through the gates.* Each gate derivative passes the slope of its activation. For a sigmoid gate the slope is $f_t\odot(1-f_t)$, for the candidate it is $1-\tilde c_t^2$. Then all four go through the matrix product, in the same order of blocks as in the forward pass. This yields the derivatives for the weights, for $x_t$, and for $h_{t-1}$. The weights are shared, so their contributions are added over all steps.

*By hand.* Take the last step of the corridor example and let $\bar h_3=1$. We have $c_3=0.9129$, so $\tanh(c_3)=0.7225$, and $o=0.9820$. Then $\bar c_3=1\cdot0.9820\cdot(1-0.7225^2)=0.4694$. One step back it is $0.4694\cdot0.9820=0.4610$, and two steps back, at the sign, $0.4527$. From the sign to the end the signal has lost only 4%. In the plain cell it lost more than half.

*Padding.* If a step is padding and both states are frozen there, the forward pass is a copy. The backward pass is then a copy as well. Both incoming derivatives go to the previous step, and the gates and inputs of the padded step receive zero. The laboratory at the end of the chapter checks this case.

**Practice.** (a) An LSTM cell has $f=0.9$, $i=0.5$, $\tilde c=0.4$, $c_{t-1}=2$. Find $c_t$. (b) With $\bar c_t=3$, find $\bar f_t$, $\bar i_t$ and the derivative for $c_{t-1}$ along the direct path. (c) Which gate would you fix, and at which value, to turn the LSTM into a cell that sums its candidates?

**Solutions.** (a) $0.9\cdot2+0.5\cdot0.4=2.0$. (b) $\bar f_t=3\cdot2=6$, $\bar i_t=3\cdot0.4=1.2$, and $3\cdot0.9=2.7$. (c) The forget gate at 1. This is the original cell of 1997. If the input gate is 1 as well, the cell is a pure adder.

## An experiment: who remembers the sign?

Claims about memory are easy to test. We let the networks learn the corridor. The first input shows one of four signs. Then follow steps of pure noise, two random numbers each. After the last step the network must name the sign. Guessing gives 25% accuracy.

Every network has 32 units and learns for 1000 updates with 64 sequences each, with the optimizer Adam and clipping at norm 1. We compare seven beginnings. *RNN* is PyTorch's plain tanh cell with its standard random weights. *RNN orthogonal* starts with an orthogonal $W_h$. *RNN identity* uses ReLU and starts with $W_h=I$, so that it copies its state. The *GRU* has PyTorch's standard weights. The *LSTM* starts with forget bias 0, with forget bias 1, or with **chrono** initialization, which spreads the forget biases so that the units start with memories of many lengths up to the length of the corridor. We derive its formula later.

```python
import math
import time
import torch
from torch import nn
# The matrices are small: one thread is faster than many.
torch.set_num_threads(1)

def corridor_batch(T, B, generator):
    """A sign (one of four symbols) at step 1, then T-1 steps of noise."""
    sign = torch.randint(0, 4, (B,), generator=generator)
    x = torch.zeros(T, B, 6)
    x[0, torch.arange(B), sign] = 1.0
    x[1:, :, 4:] = torch.randn(T - 1, B, 2, generator=generator)
    return x, sign

class Memory(nn.Module):
    def __init__(self, kind, T, n=32):
        super().__init__()
        self.lstm = kind.startswith("LSTM")
        if kind.startswith("RNN"):
            relu = "relu" if "identity" in kind else "tanh"
            self.rnn = nn.RNN(6, n, nonlinearity=relu)
        else:
            self.rnn = (nn.LSTM if self.lstm else nn.GRU)(6, n)
        self.out = nn.Linear(n, 4)
        with torch.no_grad():
            if kind == "RNN orthogonal":
                nn.init.orthogonal_(self.rnn.weight_hh_l0)
            if kind == "RNN identity":
                self.rnn.weight_hh_l0.copy_(torch.eye(n))
                self.rnn.weight_ih_l0.mul_(0.1)
                self.rnn.bias_ih_l0.zero_()
                self.rnn.bias_hh_l0.zero_()
            if self.lstm:
                b = self.rnn.bias_ih_l0
                self.rnn.bias_hh_l0[:2 * n] = 0.0
                b[:2 * n] = 0.0
                if kind == "LSTM bias 1":
                    b[n:2 * n] = 1.0
                if kind == "LSTM chrono":
                    b[n:2 * n] = torch.log(1 + (T - 2) * torch.rand(n))
                    b[:n] = -b[n:2 * n]

    def forward(self, x):
        return self.out(self.rnn(x)[0][-1])

def train(kind, T, seed, lr, steps, lengths=None):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(1000 + seed)
    model = Memory(kind, T)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for step in range(steps):
        length = T if lengths is None else lengths[step % len(lengths)]
        x, y = corridor_batch(length, 64, generator)
        loss = nn.functional.cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    with torch.no_grad():
        x, y = corridor_batch(T, 1000, torch.Generator().manual_seed(7))
        return (model(x).argmax(-1) == y).float().mean().item()
```

Before training, one measurement already tells much. How strongly does the loss at the end react to the input at each earlier step? The program divides by the reaction to the last input.

```python
def gradient_by_distance(kind, T=50, seed=0):
    """How strongly does the loss at the end react to the input at each step?"""
    torch.manual_seed(seed)
    model = Memory(kind, T)
    x, y = corridor_batch(T, 64, torch.Generator().manual_seed(seed))
    x.requires_grad_(True)
    nn.functional.cross_entropy(model(x), y).backward()
    size = x.grad.pow(2).sum((1, 2)).sqrt()
    return [size[T - 1 - k].item() / size[T - 1].item() for k in (0, 5, 10, 20, 49)]

print("gradient with respect to the input, relative to the last step")
print("steps back:        0        5       10       20       49")
for kind in ("RNN", "RNN orthogonal", "RNN identity", "GRU", "LSTM bias 0",
             "LSTM bias 1", "LSTM chrono"):
    print(f"{kind:14}", " ".join(f"{v:8.1e}" for v in gradient_by_distance(kind)))
```

| At the start of training | 10 steps back | 20 steps back | 49 steps back (the sign) |
| --- | ---: | ---: | ---: |
| RNN | $2.7\cdot10^{-3}$ | $8.4\cdot10^{-6}$ | $4.2\cdot10^{-13}$ |
| RNN orthogonal | 0.25 | $9.3\cdot10^{-2}$ | $3.6\cdot10^{-3}$ |
| RNN identity | 0.84 | 0.76 | 0.20 |
| GRU | $4.1\cdot10^{-3}$ | $7.3\cdot10^{-5}$ | $2.6\cdot10^{-10}$ |
| LSTM, forget bias 0 | $5.4\cdot10^{-3}$ | $4.1\cdot10^{-5}$ | $4.3\cdot10^{-11}$ |
| LSTM, forget bias 1 | 0.10 | $2.1\cdot10^{-2}$ | $1.6\cdot10^{-4}$ |
| LSTM, chrono | 0.24 | 0.14 | $6.0\cdot10^{-2}$ |

The untrained GRU and the LSTM with forget bias 0 are hardly better than the plain cell. Their gates *could* protect the signal, but at the beginning they do not.

Now the training. The table counts, out of nine runs (three learning rates, $0.001$, $0.003$ and $0.01$, with three random seeds each), how many ended with an accuracy above 95%. In the first four columns, all training corridors have the length in the heading. In the last two, the heading gives the length of the *test* corridors. The training corridors there have the lengths 10, 20, 50, 100 and the test length, in turn.

| Successful runs of nine | $T=20$ | $T=50$ | $T=100$ | $T=200$ | mixed, 100 | mixed, 200 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RNN | 4 | 1 | 0 | 0 | 3 | 4 |
| RNN orthogonal | 8 | 4 | 2 | 0 | 8 | 8 |
| RNN identity | 9 | 7 | 4 | 2 | 6 | 5 |
| GRU | 9 | 0 | 0 | 0 | 9 | 9 |
| LSTM, forget bias 0 | 0 | 0 | 0 | 0 | 4 | 2 |
| LSTM, forget bias 1 | 6 | 0 | 0 | 0 | 8 | 8 |
| LSTM, chrono | 9 | 9 | 9 | 8 | 9 | 9 |

These 378 runs took about eight minutes with ten processes in parallel. They call the function `train` above with each combination. The next program repeats a small part of them, with one seed and one learning rate.

```python
print("accuracy after 1000 updates, sign 100 steps before the question (chance: 0.25)")
for kind in ("RNN", "GRU", "LSTM bias 1", "LSTM chrono"):
    start = time.perf_counter()
    only_long = train(kind, T=100, seed=0, lr=1e-3, steps=1000)
    mixed = train(kind, T=100, seed=0, lr=1e-3, steps=1000,
                  lengths=(10, 20, 50, 100, 100))
    seconds = time.perf_counter() - start
    print(f"{kind:12} only long corridors {only_long:.2f}   short and long {mixed:.2f}"
          f"   ({seconds:.0f} s)")
```

What do we learn? Four observations.

*Gates alone do not solve the task.* With 50 noisy steps, the standard GRU and the LSTM with forget bias 0 or 1 never learned it within 1000 updates. The plain cells with an orthogonal or identity matrix did better. The usual ranking "plain, then GRU, then LSTM" is not visible here.

*The beginning decides.* The same LSTM with another bias goes from zero successes to nine. Nothing about the architecture changed. Only the gradient reached the sign from the first update on.

*Easy examples open the gates.* When short corridors are mixed in, the GRU goes from zero to nine as well. On a short corridor the gradient arrives, the gate learns to stay open, and an open gate works for long corridors too. This agrees with the main finding of the "homunculus" paper mentioned above, on a different task.

*The plain cell with mixed lengths remains unreliable.* It has no gate that could learn "do nothing now".

And what do we *not* learn? The task is artificial. It asks for two bits of memory, with noise that is clearly different from the sign. All runs had 1000 updates. With more updates, some of the failing cells might succeed. The learning rates were the same for all. So the table shows how these beginnings behave under this budget. It is not a ranking of architectures for language or speech.

The table of the section on truncated BPTT comes from the following program. It cuts the backward pass after $k$ steps. The first $T-k$ steps run without a graph and only deliver a state.

```python
def train_truncated(kind, k, T=20, steps=1000, seed=0, lr=3e-3):
    """The loss comes at step T. The backward pass goes back k steps only."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(1000 + seed)
    model = Memory(kind, T)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for step in range(steps):
        x, y = corridor_batch(T, 64, generator)
        state = None
        if k < T:
            # Forward through the past, keep only the state.
            with torch.no_grad():
                _, state = model.rnn(x[:T - k])
        states, _ = model.rnn(x[T - k:], state)
        loss = nn.functional.cross_entropy(model.out(states[-1]), y)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    with torch.no_grad():
        x, y = corridor_batch(T, 1000, torch.Generator().manual_seed(7))
        return (model(x).argmax(-1) == y).float().mean().item()

for kind in ("GRU", "LSTM chrono"):
    for k in (5, 10, 20):
        scores = [train_truncated(kind, k, seed=s) for s in range(3)]
        print(f"{kind:12} truncated after {k:2} of 20 steps: accuracy",
              [round(s, 2) for s in scores])
```

**Practice.** Your GRU does not learn dependencies over 80 steps. Name three cheap things to try before you change the architecture.

**Solution.** Start the update gates near "keep" (in PyTorch a *positive* bias of the second block). Add shorter examples of the same task, or train with a curriculum of growing lengths. Measure the gradient by distance, and check that the truncation length is above 80. Only if the signal arrives and the task still fails is more state or another architecture the next question.

## Training practice

### Variable lengths, padding, and masking

The sequences of a batch have different lengths and are filled up to a common length. Four things can go wrong.

*The loss.* For a mean over tokens, remove the padded positions from the sum *and* from its denominator. If you multiply the padded losses by zero but divide by all positions, then batches with much padding get a small gradient.

*The last state.* A network that keeps running over the padding changes its state. After ten steps of zeros, the state of a short review is mostly the result of these ten steps. Either take the state at the true last position, or **freeze** the state after the end: on a padded step, copy the old state. For an LSTM both states must be copied. Freezing only the visible $h_t$ lets the cell $c_t$ run on, and the summary is wrong.

*The backward direction.* A bidirectional network starts its second half at the end of the array, which is padding. It must start at the last real element of each sequence instead.

*The lengths.* If the lengths are given in the wrong order after shuffling, everything runs and nothing is right. A good test is this: change the padded values to large random numbers. No output may change.

In PyTorch, `pack_padded_sequence` solves these problems for recurrent layers. A **packed** sequence stores only the real elements. Take the lengths 3, 2 and 1. Then step 1 has three active sequences, step 2 two, and step 3 one. The packed form stores the six real elements step by step, together with the numbers $3,2,1$, and the layer simply calculates with a smaller batch as sequences end. This saves work, and the returned final states belong to the true ends. The sequences must be sorted by length. With `enforce_sorted=False` PyTorch sorts them and restores the order afterwards.

The same rules for masks apply to the loss and to attention in Transformers (Chapter 16).

### Teacher forcing and exposure bias

An **autoregressive** model writes a sequence piece by piece, and each piece depends on the ones before it. During training the true sequence is known. So we feed the *true* previous element at each step, whatever the model would have written itself: it learns $p(y_t\mid y_1,\ldots,y_{t-1},x)$ with the true $y$. This is called **teacher forcing**. It is exactly maximum likelihood, and it is simple and stable.

During generation there is no teacher. The model reads its own previous outputs, and these may contain mistakes of a kind that it never saw in training. One mistake can lead to the next. This difference between training and use is called **exposure bias**. It concerns every autoregressive model that is trained in this way, recurrent or Transformer.

A rough calculation shows the size of the problem. Suppose that a step is right with probability $0.99$ after a correct beginning. If one mistake spoils everything that follows, an output of 100 steps is correct with probability $0.99^{100}=0.37$. If the model can recover, mistakes stay local. How bad it is therefore depends on the ability to recover. He et al. (2019) tested language models directly. They found that the distortion by the model's own beginnings was limited and did not grow along the text, and they observed a certain ability of self-recovery. So exposure bias is a real difference between training and use. It is not a proof that every long output must go wrong.

**Scheduled sampling** (Bengio et al., 2015) moves gradually from the teacher to the model. At each step it feeds the true previous element with a probability that falls during training, and the model's own element otherwise. The idea is appealing, but it aims at the wrong target. Huszár (2015) showed that the method is inconsistent. A tiny example of our own makes this visible. Let the data contain only two sequences, AB and BA, each half of the time. The right rule for the second letter is: B after A, and A after B. Now replace the first letter, at random, by the model's own sample. The sample is A or B with probability $\frac12$ and has nothing to do with the second letter of the present example. Whenever the model's own letter is used, the target is therefore a coin toss. If the own letter is used with probability $\epsilon$, the best prediction for "B after A" is

```math
(1-\epsilon)\cdot1+\epsilon\cdot\tfrac12=1-\tfrac{\epsilon}{2} .
```

With $\epsilon=0.5$ the model learns $0.75$ instead of 1, and with $\epsilon=1$ it learns nothing about the connection of the two letters. More data does not repair this. That is the meaning of *not consistent*: the method converges to a wrong answer even with unlimited data. It can still help in practice with limited data and models, as the original paper reported for image captions.

The other family of methods trains on the finished sequence. **Sequence-level training** lets the model write a whole output, scores it, for example with a translation metric, and makes well-scored outputs more likely (Ranzato et al., 2015). This is reinforcement learning, the ancestor of today's training with rewards (Chapter 35).

Teacher forcing has one more consequence. It is what makes the training of Transformers parallel. The true beginning is known at every position, so all positions can be predicted at the same time, with a mask that hides the future.

### Initialization, regularization, and clipping

**Orthogonal initialization.** A square matrix $Q$ is orthogonal if $Q^\top Q=I$. It only rotates or reflects, so it changes no length: $\Vert Qv\Vert^2=v^\top Q^\top Qv=\Vert v\Vert^2$. All its singular values are 1. If $W_h$ starts orthogonal, the matrix neither amplifies nor shrinks signals and gradients, and only the slopes of the activation act. For ReLU cells one can start with the identity, $W_h=I$ and $b=0$. The state is then simply copied, plus the new input (Le, Jaitly and Hinton, 2015, "IRNN"). Both worked better in our experiment than standard random weights.

One can also force $W_h$ to stay orthogonal during the whole training, or *unitary*, which is the same with complex numbers (Arjovsky, Shah and Bengio, 2016). There is a price. A matrix that never shrinks anything cannot forget. Vorontsov et al. (2017) found that hard orthogonality can slow down the learning and hurt the result, and studied softer limits.

**Clipping.** Clip the gradient norm, as explained above. For recurrent networks this is standard, not an emergency measure.

**Dropout.** Ordinary dropout sets random units to zero and draws new random units each time (Chapter 13). On the recurrent connection this is destructive. With 10% dropout and a new mask at each step, a stored value survives 100 steps with probability $0.9^{100}=2.7\cdot10^{-5}$. The usual rescaling by $1/0.9$ does not help. It keeps the *average* right, but the few survivors are multiplied by $0.9^{-100}\approx37{,}600$.

Four ways avoid this. Use dropout only *between* the layers and at the input, not through time (Zaremba, Sutskever and Vinyals, 2014). This is what the argument `dropout` of PyTorch's `nn.LSTM` does, on the outputs of every layer but the last. Or draw one mask per sequence and use it at every step, so that a unit is either absent or present all the time: **variational dropout** (Gal and Ghahramani, 2016). Or drop entries of the *matrix* $W_h$ once per sequence instead of entries of the state: **weight dropout** or DropConnect, used in the language model AWD-LSTM (Merity, Keskar and Socher, 2018). Or do not set the unit to zero, but let it keep its old value: **zoneout** (Krueger et al., 2017). Then the noise causes a missed update instead of a lost memory.

**Layer normalization.** Batch normalization uses the mean and variance over the batch. In a recurrent network one would need separate statistics for every time step, and the test sequences may be longer than all training sequences. Layer normalization (Ba, Kiros and Hinton, 2016) uses only the units of one sequence at one step, so it does not have this problem. Applied to the sums $a_t$ before the activation, it brings them to mean 0 and variance 1 at every step, followed by a learned scale and shift. The sums can then not drift into the saturated region, however large the weights become.

The program measures the effect of dropout masks and of layer normalization.

```python
import numpy as np
rng = np.random.default_rng(13)

# A memory c = 1 that should be kept for 100 steps, with 10% noise on the recurrence.
T, units, drop = 100, 100_000, 0.1
fresh = np.ones(units)
zone = np.ones(units)
for t in range(T):
    keep = rng.random(units) > drop
    fresh = fresh * keep                       # a new dropout mask at every step
    candidate = 0.0                            # zoneout: update with 10%, else copy
    zone = np.where(keep, zone, candidate)
one_mask = np.ones(units) * (rng.random(units) > drop)
print("share of units that still hold the value after 100 steps:")
print(f"  new mask at every step {fresh.mean():.1e} (0.9^100 = {0.9 ** 100:.1e})")
print(f"  one mask for the whole sequence {one_mask.mean():.3f}")
print(f"  rescaling by 1/0.9 at each of 100 steps: factor {0.9 ** -100:.0f}")

# Layer normalization inside the recurrence.
def layer_norm(a):
    a = a - a.mean(-1, keepdims=True)
    return a / np.sqrt((a ** 2).mean(-1, keepdims=True) + 1e-5)

n = 128
W = rng.normal(size=(n, n)) / np.sqrt(n)
U = rng.normal(size=(n, n)) / np.sqrt(n)
print("weights x   share of saturated units (|h| > 0.95), plain and with layer norm")
for scale in (0.5, 1, 5, 25):
    plain = normed = np.zeros((8, n))
    for t in range(50):
        x = rng.normal(size=(8, n))
        plain = np.tanh(scale * (plain @ W.T + x @ U.T))
        normed = np.tanh(layer_norm(scale * (normed @ W.T + x @ U.T)))
    print(f"{scale:9}   {np.mean(np.abs(plain) > 0.95):.2f}   "
          f"{np.mean(np.abs(normed) > 0.95):.2f}")
```

| | Result |
| --- | --- |
| New mask at each of 100 steps | $10^{-5}$ of the units still hold their value |
| One mask for the whole sequence | 90% hold it |
| Weights 5 times too large: saturated units | 80% without, 7% with layer normalization |
| Weights 25 times too large | 95% without, 6% with layer normalization |

### Embeddings

Words are not numbers. The input layer for tokens is a table $E$ with one row of $d$ learned numbers for each of the $V$ entries of the vocabulary, the **embedding matrix**, $E\in\mathbb{R}^{V\times d}$. Reading token number 17 means taking row 17. This is the same as multiplying the one-hot vector of the token with $E$, but without the multiplication.

Only the rows of tokens that occur in a batch receive a gradient. With $V=50{,}000$ and 2,000 different tokens in the batch, 96% of the rows have gradient zero. For very large tables, special *sparse* optimizer updates touch only the used rows. Note the side effect with Adam: an ordinary update also moves unused rows, because their old momentum is still active.

The vectors that a language model learns in this table place words with similar neighbours close to each other. They were the forerunners of today's contextual representations (Chapter 33). Keep the two apart. The embedding of "bank" is the same in every sentence. The hidden state after reading "bank" depends on all words before it.

**Practice.** (a) A batch has the lengths 5, 3 and 2. How many positions does the padded array have, how many the packed form, and how many sequences are active at step 3? (b) The token losses are summed over real tokens, 20 in total, and then divided by all 30 positions. What is wrong with the gradient? (c) With $\epsilon=0.2$, what does scheduled sampling teach for "B after A" in the example?

**Solutions.** (a) 15, 10, and 2. (b) It is too small by the factor $2/3$, and the factor changes from batch to batch with the amount of padding. (c) $1-0.1=0.9$ instead of 1.

## Sequence-to-sequence models and the origin of attention

### An encoder and a decoder

In translation the output has another length than the input, and there is no one-to-one match between the positions. The **encoder-decoder** model solves this with two recurrent networks (Cho et al., 2014; Sutskever, Vinyals and Le, 2014). The encoder reads the source sentence. Its final state is a list of, say, 1000 numbers that should represent the whole sentence. The decoder starts from this state and writes the translation word by word. It begins with a special start symbol, reads its own last word at each step, and stops when it writes a special end symbol. In training, teacher forcing replaces the own last word by the true one.

As a formula, with the source $x_1,\ldots,x_S$ and the target $y_1,\ldots,y_T$, the model learns

```math
p(y_1,\ldots,y_T\mid x)=\prod_{t=1}^T p\bigl(y_t\mid y_1,\ldots,y_{t-1},v\bigr),
```

where $v$ is the final state of the encoder. This is the chain rule of probability, with one assumption: everything about the source must pass through the vector $v$.

A useful trick of Sutskever et al. was to feed the source sentence in *reverse* order. Then the first source words, which are needed for the first target words, lie close to the beginning of the decoder. The average distance stays the same, but several distances become short. They report that this improved the result markedly.

### The bottleneck

The vector $v$ has a fixed size, whether the sentence has five words or fifty. This is a **bottleneck**. Cho et al. (2014) studied the encoder-decoder in a second paper and found that the quality falls rapidly with the length of the sentence. The historical record is less uniform than it is often told. Sutskever et al., with a large four-layer LSTM and reversed sources, reported no difficulty with long sentences. Bahdanau, Cho and Bengio wrote that they *conjecture* the fixed-length vector to be a bottleneck, and showed that removing it helps.

We can test it on a small task: read a list of digits and write it in reverse order. A state of 48 numbers has to hold the whole list.

### Additive attention

Why should the decoder be satisfied with the last encoder state? All the others have been calculated as well. Bahdanau, Cho and Bengio (2015) let the decoder look back at all of them, and decide at each step which ones matter now.

Let $`h^{\mathrm{enc}}_s`$ be the encoder state at source position $s$, and $`h^{\mathrm{dec}}_{t-1}`$ the decoder state before it writes word $t$. A small network gives each source position a **score**, which says how useful this position is now:

```math
e_{t,s}=v_a^\top\tanh\bigl(W_ah^{\mathrm{dec}}_{t-1}+U_ah^{\mathrm{enc}}_s\bigr).
```

The matrices $W_a$, $U_a$ and the vector $v_a$ are learned. The name *additive* comes from the sum inside. The softmax turns the scores into weights $\alpha_{t,s}$ that are positive and add up to 1. The **context vector** is the weighted average of the encoder states:

```math
\alpha_{t,s}=\frac{e^{e_{t,s}}}{\sum_{s'}e^{e_{t,s'}}},\qquad
\mathrm{ctx}_t=\sum_s\alpha_{t,s}\thinspace h^{\mathrm{enc}}_s .
```

The decoder receives $`\mathrm{ctx}_t`$ as an additional input. The encoder was bidirectional in this paper, so that each state describes a word with both its neighbourhoods.

*By hand.* Let all states be single numbers. The encoder states are $1$, $2$ and $0$, the decoder state is $0.5$, and $W_a=U_a=1$, $v_a=4$. The scores are $4\tanh(1.5)=3.62$, $4\tanh(2.5)=3.95$ and $4\tanh(0.5)=1.85$. The softmax gives the weights $0.391$, $0.542$ and $0.067$. The context is $0.391\cdot1+0.542\cdot2+0.067\cdot0=1.476$ (calculated with unrounded weights).

Everything here can be differentiated. So the network learns where to look from the translation loss alone, without anyone marking which words belong together. Luong, Pham and Manning (2015) simplified the score to a scalar product $`h^{\mathrm{dec}\top}h^{\mathrm{enc}}`$ or to one with a matrix in between. This needs fewer operations and can be written as one matrix product. The Transformer took the scalar product, divided it by the square root of the width, and dropped the recurrence completely (Chapter 16).

**Two benefits.** The information no longer has to pass through one vector. And the gradient gets a short path: from the loss at target word $t$ directly to every encoder state, instead of through all the steps between.

The program trains three small models to reverse lists of 2 to 12 digits, and tests them also on 16 digits. *Teacher forced* means that the decoder sees the true previous digits in the test. *Free running* means that it sees its own.

```python
import torch
from torch import nn
# The matrices are small: one thread is faster than many.
torch.set_num_threads(1)
START, DIGITS = 10, 10

class Translator(nn.Module):
    """Reads digits with a GRU and writes them in reverse order with a second GRU."""

    def __init__(self, attention, n=48, e=16):
        super().__init__()
        self.attention = attention
        self.embed = nn.Embedding(DIGITS + 1, e)
        self.encoder = nn.GRU(e, n)
        self.decoder = nn.GRUCell(e + (n if attention else 0), n)
        self.query = nn.Linear(n, n)
        self.key = nn.Linear(n, n, bias=False)
        self.score = nn.Linear(n, 1, bias=False)
        self.out = nn.Linear(n, DIGITS)

    def forward(self, source, target, own_token=0.0):
        """own_token: probability of feeding the model's own last token."""
        memory, last = self.encoder(self.embed(source))
        h = last[0]
        keys = self.key(memory)
        token = torch.full_like(source[0], START)
        logits, weights = [], []
        for t in range(len(target)):
            step = self.embed(token)
            if self.attention:
                score = self.score(torch.tanh(self.query(h)[None] + keys))
                alpha = score.softmax(0)              # over the source positions
                step = torch.cat([step, (alpha * memory).sum(0)], -1)
                weights.append(alpha[:, 0, 0])
            h = self.decoder(step, h)
            logits.append(self.out(h))
            own = logits[-1].argmax(-1)
            use_own = torch.rand(own.shape) < own_token
            token = torch.where(use_own, own, target[t])
        return torch.stack(logits), weights

def make(length, B, generator):
    source = torch.randint(0, DIGITS, (length, B), generator=generator)
    return source, source.flip(0)

def fit(attention, sampling=0.0, steps=1500, seed=0):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = Translator(attention)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for step in range(steps):
        length = int(torch.randint(2, 13, (1,), generator=generator))
        source, target = make(length, 64, generator)
        rate = sampling * step / steps                # from teacher forcing to sampling
        logits, _ = model(source, target, rate)
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), target.flatten())
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return model

def evaluate(model, length):
    source, target = make(length, 1000, torch.Generator().manual_seed(99))
    with torch.no_grad():
        forced = model(source, target)[0].argmax(-1) == target
        free = model(source, target, 1.0)[0].argmax(-1) == target
    return forced.float().mean(), free.float().mean(), free.all(0).float().mean()

print("model                 length  teacher forced  free running  whole output right")
for name, attention, sampling in (("fixed vector", False, 0.0),
                                  ("fixed, own tokens", False, 0.5),
                                  ("attention", True, 0.0)):
    model = fit(attention, sampling)
    for length in (4, 8, 12, 16):
        a, b, c = evaluate(model, length)
        print(f"{name:20} {length:7} {a:15.2f} {b:13.2f} {c:19.2f}")
source, target = make(6, 1, torch.Generator().manual_seed(5))
_, weights = model(source, target)
print("source", source[:, 0].tolist(), 
      " position with the largest weight at each step:",
      [int(w.argmax()) + 1 for w in weights])
```

| Model | Length | Teacher forced | Free running | Whole output right |
| --- | ---: | ---: | ---: | ---: |
| Fixed vector | 4 | 1.00 | 0.99 | 0.99 |
| Fixed vector | 8 | 0.84 | 0.71 | 0.20 |
| Fixed vector | 12 | 0.63 | 0.49 | 0.00 |
| Fixed vector, own tokens in training | 12 | 0.58 | 0.43 | 0.00 |
| Attention | 8 | 0.99 | 0.97 | 0.93 |
| Attention | 12 | 0.97 | 0.92 | 0.80 |
| Attention, longer than in training | 16 | 0.93 | 0.85 | 0.62 |

The fixed vector works for four digits and fails for twelve. With attention, a model of the same width gets four of five lists of twelve digits completely right. (It has some more weights, for the scores and the context.) The columns "teacher forced" and "free running" show exposure bias as a number: with the fixed vector and twelve digits the accuracy falls from $0.63$ to $0.49$ when the model must live with its own mistakes. Feeding own tokens during the training, with a probability rising to one half, did not help here. It made the result somewhat worse. This is one run per model on a small task, so take the direction seriously and not the second decimal.

The last line of the output shows the position with the largest weight at each step for a list of six digits. A perfect reversal would look at $6,5,4,3,2,1$. The network looks at $6,6,5,4,3,2$. It is often one position "late". A likely reason is that the encoder state at position 5 still contains the digit from position 4. We did not test this. Attention weights show where the model reads. They are not a proof of which input caused the output.

Tasks where the output follows the input in order, such as speech recognition, have another classical solution, the CTC loss. It lets a recurrent or other encoder give one distribution per time step and adds up all alignments. Chapter 52 derives it.

### Path length and parallelism

In a recurrent network, information from position $s$ reaches position $t$ through $|t-s|$ steps, one after the other, and so does the gradient on its way back. In self-attention any two positions touch in one step. The longest path per layer is $O(1)$ instead of $O(T)$. The notation $O(\cdot)$ means "grows at most in proportion to". Short paths make long dependencies easier to learn.

Now the cost, counted for one layer of width $d$ and $T$ positions, with two operations per multiplication and addition. A plain recurrent layer has two $d\times d$ matrices, so it needs $4Td^2$ FLOPs. Self-attention has four such matrices, for queries, keys, values and outputs, which gives $8Td^2$. In addition it calculates $T^2$ scores of vectors with $d$ numbers and $T^2$ weighted additions, together $4T^2d$. (With a causal mask only half of these pairs are needed.) The quadratic part equals the other when $4T^2d=8Td^2$, that is, at $T=2d$. For width 1024 this is a length of 2048. Below it attention costs only a few times more than recurrence, above it the quadratic part takes over.

So a Transformer performs *more* arithmetic, and yet it trains faster. The reason is the order. With teacher forcing it calculates all positions at once in large matrix products, for which GPUs are built. The recurrent network must do $T$ small products one after the other, and most of the processor waits. The program shows the effect even on a single processor core, with exactly the same number of multiplications in both versions.

```python
import time
import torch
from torch import nn
# The matrices are small: one thread is faster than many.
torch.set_num_threads(1)

# 1. The same arithmetic, once as T dependent steps and once as one product.
torch.manual_seed(0)
T, n = 1024, 512
W = torch.randn(n, n) / n ** 0.5
x = torch.randn(T, 1, n)
start = time.perf_counter()
for _ in range(20):
    together = x[:, 0] @ W.T                  # all steps at once
one_product = (time.perf_counter() - start) / 20
start = time.perf_counter()
h = torch.zeros(1, n)
for t in range(T):
    h = torch.tanh(h @ W.T + x[t])            # step t needs step t-1
chain = time.perf_counter() - start
print(f"{T} products of a {n}x{n} matrix: together {one_product * 1e3:.1f} ms, "
      f"as a chain {chain * 1e3:.1f} ms")

# 2. Work and memory by formula, for one layer of width d and length T.
def costs(T, d):
    rnn = 2 * T * 2 * d * d                   # state matrix and input matrix
    attention = 2 * T * 4 * d * d             # query, key, value and output matrices
    attention += 2 * 2 * T * T * d            # scores and weighted sums
    return rnn, attention
for T, d in ((512, 1024), (4096, 1024), (32768, 1024)):
    r, a = costs(T, d)
    print(f"T={T:6}, d={d}: recurrent {r / 1e9:7.1f} GFLOP, "
          f"attention {a / 1e9:8.1f} GFLOP, "
          f"state {2 * d:,} numbers (LSTM), cache {2 * T * d:,} numbers")
```

On our machine the chain took between three and five times as long as the single product, depending on the load of the machine. On a GPU, which has thousands of arithmetic units, the difference is far larger.

At generation time the picture turns around. Both models write one token after the other. But the Transformer must keep the keys and values of all earlier tokens, a **cache** of $2Td$ numbers per layer, and compare each new token with all of them. The LSTM keeps $2d$ numbers, always. For $d=1024$ and $T=32{,}768$ these are 67 million numbers against 2,048. This is why recurrence came back. Modern recurrent and state-space models make the recurrence linear, so that it can be trained in parallel, and still generate with a fixed state (Chapter 19).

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

**When is a recurrent network still the right choice?** When data arrive as an endless stream and each step must be answered at once with little memory: a keyword detector in a headphone, the control loop of a robot, a sensor in a machine. When the device is small. When there are few data and short sequences, a small GRU is a serious baseline that trains in minutes. And in hybrid language models, where most layers are recurrent and a few attention layers provide exact recall (Chapter 19). A one-dimensional convolution with dilation (Chapter 14) is the third candidate. It trains in parallel and has a fixed small delay, but it forgets everything outside its window.

**Practice.** (a) An LSTM and a Transformer layer both have $d=512$. At which length does the cache of the Transformer hold 100 times as many numbers as the LSTM state? (b) Why does the reversal of the source help translation from English to French but should not help our digit task? (c) Attention gives the weights $0.5$, $0.5$ and $0$ to encoder states $2$, $4$ and $10$. What is the context?

**Solutions.** (a) $2T\cdot512=100\cdot2\cdot512$ gives $T=100$. (b) The word order of the two languages is similar, so with a reversed source the first words that are needed lie close to the decoder. Our task writes the digits in reverse, so the last digit is needed first and is already the closest. Reversing the source would turn it into a copying task, whose first needed digit is far away. (c) $3$.

## Recurrent networks as belief states

The robot in the corridor is an example of a general situation in reinforcement learning. An agent acts in a world whose true **state** $s_t$ it cannot see. It receives only an **observation** $o_t$, which may be incomplete or noisy. Such a problem is called a *partially observable Markov decision process*, or POMDP. The best action depends on the whole history of observations and actions, and this history grows without end.

Theory offers a compact summary. The **belief** $b_t(s)$ is the probability that the world is in state $s$, given everything seen so far. It is sufficient: two histories with the same belief allow the same best behaviour. And it can be updated step by step. This is a recurrence!

Take the tiger problem, which Chapter 32 uses as well. A tiger is behind the left or the right door. Listening gives the right side with probability $0.85$. Let $b$ be the belief in "left", with $b=0.5$ at the start. After hearing "left", Bayes' rule gives

```math
b_{\text{new}}=\frac{0.85\thinspace b}{0.85\thinspace b+0.15\thinspace(1-b)} .
```

After one report this is $0.85$. It becomes simpler if we use the *log-odds* $\ell=\log\frac{b}{1-b}$. Divide the belief in "left" by the belief in "right": the denominator cancels, and the odds are multiplied by $0.85/0.15$. With $x_t=+1$ for hearing "left" and $-1$ for "right",

```math
\ell_t=\ell_{t-1}+\log\tfrac{0.85}{0.15}\cdot x_t=\ell_{t-1}+1.735\thinspace x_t,\qquad b_t=\sigma(\ell_t).
```

This *is* a recurrent network with one linear unit, recurrent weight 1, input weight $1.735$ and a sigmoid output. After two reports "left", $\ell=3.469$ and $b=0.970$.

If the tiger may change the door between two reports, with probability $0.05$, then before each report the belief becomes $0.95\thinspace b+0.05\thinspace(1-b)$. Old reports lose value, and the update is no longer linear in $\ell$. After hearing "left", "left", "right" the belief is $0.656$, and not $0.85$ as in the version with a fixed tiger.

In real problems nobody knows these probabilities, and the state may be a whole room. Then one lets a recurrent network read the observations (and the own last actions, which also carry information) and trains it to act well. Its state $h_t$ becomes a **learned belief state**. It is not a list of probabilities, but it can contain what is needed to calculate them, as far as the training demanded it.

Does a network really learn this? The program trains a GRU to say where the moving tiger is, from the reports alone. It never sees the numbers $0.85$ and $0.05$. Then its answer is compared with the exact belief.

```python
import numpy as np
import torch
from torch import nn
# The matrices are small: one thread is faster than many.
torch.set_num_threads(1)

hear, move = 0.85, 0.05      # reports are right with 85%, the tiger moves with 5%

def episodes(T, B, rng):
    """State 1 means: the tiger is on the left. Report 1 means: heard on the left."""
    state = np.zeros((T, B), dtype=int)
    state[0] = rng.random(B) < 0.5
    for t in range(1, T):
        state[t] = np.where(rng.random(B) < move, 1 - state[t - 1], state[t - 1])
    report = np.where(rng.random((T, B)) < hear, state, 1 - state)
    return state, report

def exact_belief(report):
    b = np.full(report.shape[1], 0.5)
    out = []
    for t, r in enumerate(report):
        if t > 0:
            b = b * (1 - move) + (1 - b) * move          # the tiger may have moved
        left = b * np.where(r == 1, hear, 1 - hear)
        right = (1 - b) * np.where(r == 1, 1 - hear, hear)
        b = left / (left + right)                        # Bayes' rule
        out.append(b)
    return np.array(out)

print("reports left, left, right:",
      exact_belief(np.array([[1], [1], [0]]))[:, 0].round(3))

rng = np.random.default_rng(17)
torch.manual_seed(17)
rnn, head = nn.GRU(1, 16), nn.Linear(16, 1)
parameters = [*rnn.parameters(), *head.parameters()]
optimizer = torch.optim.Adam(parameters, lr=1e-2)
as_input = lambda report: torch.tensor(2.0 * report[..., None] - 1, dtype=torch.float32)
bce = nn.functional.binary_cross_entropy_with_logits
for step in range(600):
    state, report = episodes(40, 64, rng)
    logit = head(rnn(as_input(report))[0])[..., 0]
    loss = bce(logit, torch.tensor(state, dtype=torch.float32))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

state, report = episodes(100, 2000, rng)                 # longer than in training
bayes = exact_belief(report)
with torch.no_grad():
    states = rnn(as_input(report))[0]
    learned = torch.sigmoid(head(states))[..., 0].numpy()
last_only = np.where(report == 1, hear, 1 - hear)
def score(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    ce = -np.mean(np.where(state == 1, np.log(p), np.log(1 - p)))
    return f"cross-entropy {ce:.4f}, right side in {np.mean((p > 0.5) == state):.3f}"
print("last report only: ", score(last_only))
print("recurrent network:", score(learned))
print("exact belief:     ", score(bayes))
print("mean distance between network and exact belief:",
      round(float(np.abs(learned - bayes).mean()), 4))
```

| Method | Cross-entropy | Names the right side |
| --- | ---: | ---: |
| Only the last report | 0.4216 | 85.1% |
| GRU | 0.2330 | 90.7% |
| Exact belief | 0.2318 | 90.7% |

The GRU comes within $0.0012$ of the best possible cross-entropy, on sequences more than twice as long as those of the training. On average its probability differs from the exact one by $0.013$. Two conditions made this possible. The target needed the full belief, and there were unlimited training data. If the reward depends only on part of the state, the network has no reason to keep the rest.

**In reinforcement learning practice.** Hausknecht and Stone (2015) replaced a layer of the deep Q-network by an LSTM. The agent then saw only one picture at a time and still integrated information over time. Their conclusion is balanced: stacking the last few pictures works equally well for the standard games, but the recurrent agent copes better when the quality of the observations changes. Stacking four pictures cannot help in a corridor of 100 steps. Ni, Eysenbach and Salakhutdinov (2022) showed that carefully tuned recurrent versions of standard algorithms are a strong baseline for many POMDPs. In meta-learning, RL² (Duan et al., 2016) goes one step further. The state is kept over several episodes of the same task, so that it holds a belief about *which task* this is, and the recurrent update itself acts as a fast learning algorithm.

**Replay makes a difficulty.** Many algorithms learn from stored pieces of old episodes. Which state should the network have at the beginning of a piece? Zero is wrong, because the robot was already in the corridor. The state that was stored at that time was calculated with old weights. The usual compromise is **burn-in**: run the network over the first steps of the piece without learning, only to obtain a plausible state, and train on the remaining steps (Kapturowski et al., 2019). This is truncated BPTT again, with the same bias. A cause before the piece receives no gradient.

**Memory is not credit assignment.** To remember the sign is one task. To find out that turning left 100 steps later was good *because of* the sign is another. Ni et al. (2023) separated the two. Transformers improved the memory of their agents, up to 1,500 steps, but not the assignment of credit over long delays.

**Practice.** (a) With reports "left, right, left, left" and a tiger that never moves, what is the belief? (b) A robot measures only its position. Why is a stack of two observations almost enough here, and why not in the corridor?

**Solutions.** (a) The log-odds are $(3-1)\cdot1.735=3.469$, so $b=0.970$, as after two reports "left". Only the difference of the counts matters. (b) The hidden quantity is the velocity, and the difference of two positions shows it. The sign was seen many steps ago, so no short stack contains it.

## Mechanisms in depth: memory, gradients and parallel recurrences

Most candidates can say that gradients vanish and that gates help. Interviewers distinguish answers by numbers. How many steps does a gradient survive? How long is the memory of an LSTM at the start of training? What exactly does truncated BPTT throw away? How can a recurrence be calculated in parallel? This part works through each question.

### How fast a gradient decays or grows

For the scalar cell $h_t=\tanh(wh_{t-1}+x_t)$, each step back multiplies the gradient by $w(1-h_t^2)$. Let $w=0.9$ and let the states have a typical size $|h|=0.5$. The factor is $0.9\cdot(1-0.25)=0.675$. After 20 steps the gradient has shrunk to $0.675^{20}=3.9\cdot10^{-4}$ of its size, after 50 steps to about $3\cdot10^{-9}$. Two things act together here, the weight and the slope. Without the slope, $0.9^{20}=0.12$ would remain. If the states are close to $\pm1$, the slope $1-h^2$ goes to zero and everything becomes worse.

In the linear case with $w=1.1$, the factor after 50 steps is $1.1^{50}=117$. The two failures are not symmetric for us as observers. A factor slightly below one erases the long-range signal without any visible sign. A factor slightly above one produces occasional huge gradients, which are visible as jumps of the loss.

A useful number is the distance after which a factor $\lambda$ below 1 has reduced a signal to one percent: $\ln(0.01)/\ln\lambda$. For $\lambda=0.675$ this is 12 steps, for $0.9$ it is 44, and for $0.99$ it is 458.

Recall what clipping does for the growing case. It replaces $g$ by $\tau g/\Vert g\Vert$ when $\Vert g\Vert>\tau$ and so keeps the direction. This is a good answer when the direction is still informative, as at a steep wall of the loss surface (Pascanu et al., 2013). With the learning rate $\eta$, a plain gradient step then has length at most $\eta\tau$. If the threshold lies far below the typical gradient norm, *every* step has this length, and training has become normalized gradient descent. The logged share of clipped steps tells you which case you have.

### Forget-gate half-lives and why initialization matters

Along the cell path of an LSTM, information is multiplied by the forget gate at every later step. With a constant value $f$, the fraction $f^k$ is left after $k$ steps. Half is left when $f^k=\frac12$. Take logarithms: $k\ln f=-\ln2$, so the **half-life** is

```math
k_{1/2}=\frac{\ln2}{-\ln f}.
```

At the start of training the input-dependent part of the gate is small, so $f\approx\sigma(b_f)$:

| Forget bias $b_f$ | $f=\sigma(b_f)$ | Half-life in steps |
|---:|---:|---:|
| 0 | 0.50 | 1.0 |
| 1 | 0.73 | 2.2 |
| 3 | 0.95 | 14.3 |
| 5 | 0.993 | 103 |

The common advice of a forget bias of 1 is better than 0, but it gives a memory of only about two steps. For a dependency over hundreds of steps, the network must first learn to raise its forget gates. The signal for this learning fades over the same distance. This is the circle that we saw in the experiment.

**Chrono initialization** (Tallec and Ollivier, 2018) starts with the right memory instead. Suppose we want a unit whose memory has the time scale $u$, in the sense that a fraction $1/(1+u)$ is lost per step. Then $f=1-\frac{1}{1+u}=\frac{u}{1+u}$. Which bias gives this gate? The inverse of the sigmoid is $\ln\frac{f}{1-f}$, and here $\frac{f}{1-f}=u$. So

```math
b_f=\ln u,\qquad b_i=-\ln u .
```

The second formula sets the input gate to $\sigma(-\ln u)=\frac{1}{1+u}$. What is lost and what is written then balance, and the memory stays in a reasonable range. The half-life follows from the first formula: $\ln2/\ln(1+\frac1u)$, which for large $u$ is about $0.69u$. For $u=100$ we get $b_f=4.6$, $f=0.990$ and a half-life of 69.7 steps.

We do not know which time scale a task needs. So each unit draws its own $u$ uniformly between 1 and $T_{\max}-1$, where $T_{\max}$ is the longest expected dependency. The units then cover many scales. The same idea, decay rates spread over many scales, stands behind the initialization of state-space models (Chapter 19). In our experiment this change of two bias vectors was worth more than any change of architecture.

### The cell path is not the only path

The statement $\partial c_t/\partial c_{t-1}=\mathrm{diag}(f_t)$ treats the gates as fixed. But $c_{t-1}$ also determines the shown state $h_{t-1}=o_{t-1}\odot\tanh(c_{t-1})$, and all gates at step $t$ read $h_{t-1}$. Let us count the ways from $c_{t-1}$ to $c_t$. In $c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t$, the old memory appears directly, and it is hidden in $f_t$, in $i_t$ and in $\tilde c_t$. The product rule gives one term for each:

```math
\begin{aligned}
\frac{\partial c_t}{\partial c_{t-1}}={}&\mathrm{diag}(f_t)\cr
&+\Big(\mathrm{diag}(c_{t-1})\frac{\partial f_t}{\partial h_{t-1}}+\mathrm{diag}(\tilde c_t)\frac{\partial i_t}{\partial h_{t-1}}+\mathrm{diag}(i_t)\frac{\partial\tilde c_t}{\partial h_{t-1}}\Big)\frac{\partial h_{t-1}}{\partial c_{t-1}} .
\end{aligned}
```

(For the gradient over many steps, $`h_{t-1}`$ also carries influence from older cells through the output gate. A complete account follows the pair of both states.) The second line passes through weight matrices and slopes, as in an Elman network. It can vanish or explode. The first line is one well-behaved path, if the gates are open. It does not make the whole derivative well-behaved.

How large is the second line in practice? The program calculates the complete derivative $\partial c_T/\partial c_0$ over 30 steps for a random LSTM with 16 units, and compares it with the product of the forget gates.

```python
import torch
from torch import nn

def cell_jacobian(weight_scale, forget_bias, T=30, n=16, seed=0):
    """Compare the whole derivative dc_T/dc_0 with the product of the forget gates."""
    torch.manual_seed(seed)
    cell = nn.LSTMCell(n, n).double()
    with torch.no_grad():
        for p in cell.parameters():
            p.mul_(weight_scale)
        cell.bias_ih[n:2 * n] = forget_bias
        cell.bias_hh[n:2 * n] = 0.0
    xs = torch.randn(T, 1, n, dtype=torch.float64)
    gates = []

    def last_cell(c0):
        h, c = torch.zeros(1, n, dtype=torch.float64), c0[None]
        for x in xs:
            a = x @ cell.weight_ih.T + cell.bias_ih
            a = a + h @ cell.weight_hh.T + cell.bias_hh
            gates.append(torch.sigmoid(a[0, n:2 * n]).detach())
            h, c = cell(x, (h, c))
        return c[0]

    whole = torch.autograd.functional.jacobian(last_cell,
                                               torch.zeros(n, dtype=torch.float64))
    direct = torch.diag(torch.stack(gates[:T]).prod(0))
    size = lambda A: torch.linalg.matrix_norm(A, 2).item()
    return size(direct), size(whole), size(whole - direct)

print("weights x  bias   direct path   whole derivative   the rest")
for scale in (0.1, 1.0, 5.0, 15.0):
    for bias in (1.0, 5.0):
        d, w, r = cell_jacobian(scale, bias)
        print(f"{scale:9} {bias:5}   {d:11.1e} {w:18.1e} {r:10.1e}")
```

| Weights multiplied by | Forget bias | Direct path | Whole derivative | The rest |
| ---: | ---: | ---: | ---: | ---: |
| 0.1 | 5 | 0.82 | 1.3 | 0.60 |
| 1 | 1 | $1.2\cdot10^{-4}$ | $2.7\cdot10^{-3}$ | $2.7\cdot10^{-3}$ |
| 1 | 5 | 0.84 | 4.8 | 4.6 |
| 5 | 1 | $9.5\cdot10^{-9}$ | $1.9\cdot10^{-3}$ | $1.9\cdot10^{-3}$ |
| 15 | 5 | $3.5\cdot10^{-8}$ | 3.7 | 3.7 |

All entries are the largest singular values of the matrices. Already with PyTorch's standard weights (second and third row) the rest is larger than the direct path. With large weights the direct path is practically zero, because some gates close, and the whole derivative is not small at all. So "the gradient of an LSTM is the product of its forget gates" is a statement about one path and not about the network. This is why LSTMs still need gradient clipping. The original LSTM of 1997 cut the gradient off at the gates on purpose and kept only the constant path. Today's programs calculate the full gradient.

### What truncated BPTT discards

Let us calculate the missing part. Take the scalar recurrence $h_t=wh_{t-1}+x_t$ with the loss $L=h_T$ at the end, and let $h_0$ be fixed. The truncated version treats the state $h_{T-k}$ at the border of the last chunk as a constant with the value from the forward pass.

Write $d_t=\partial h_t/\partial w$. In $wh_{t-1}$ both factors depend on $w$, so the product rule gives

```math
d_t=h_{t-1}+w\thinspace d_{t-1} .
```

The first term is the direct influence of the present use of $w$. The second carries the influence of all earlier uses. Start at the border with $d_{T-k}=0$ and insert repeatedly: $d_{T-k+1}=h_{T-k}$, then $d_{T-k+2}=h_{T-k+1}+wh_{T-k}$, and so on, until

```math
d_T=\sum_{j=1}^{k}w^{j-1}h_{T-j}.
```

The term $j=k$ comes from the first use of $w$ in the chunk. The border state still multiplies this weight, so the border is not simply ignored. Full backpropagation gives the same formula with $T$ in place of $k$. The **bias** of the truncated gradient is therefore exactly the missing sum $\sum_{j=k+1}^{T}w^{j-1}h_{T-j}$. If $|w|< 1$ and the states stay below $H$ in size, it is at most $H|w|^k/(1-|w|)$. For short memories the bias is tiny. For $w$ close to 1, the very case of long memories, it is large.

*By hand.* Let $x_1=2$, $x_2=3$, $h_0=1$ and $w=1/2$. Then $h_1=2.5$ and $h_2=4.25$. With $k=1$ the state $h_1$ is a constant, and the derivative is $h_1=2.5$. The full derivative adds $wh_0=0.5$ and gives $3$. Both calculations have the same value $h_2$. Their derivatives differ, because only the full one takes into account that $h_1$ moves as well when $w$ moves.

This is a **bias** and not noise: averaging over more data does not remove it. Tallec and Ollivier (2017) showed tasks on which truncated BPTT even diverges, for example when a parameter has a good effect in the short run and a bad one in the long run. They proposed random truncation lengths with correction factors, which make the estimate right on average.

There are two ways to cut. With fixed, non-overlapping chunks, a loss reaches back only to the beginning of its chunk. Averaged over all positions, this is about $k/2$ steps. With *rolling* truncation, each loss gets a full window of $k$ steps, at a higher cost. In both cases the forward state crosses the borders and the learning signal does not.

**Checkpointing** saves memory without any bias. Full BPTT stores $T$ states. Store only every $\sqrt T$-th state instead. In the backward pass, calculate each segment again from its stored beginning, use it, and throw it away. The memory falls from $T$ states to about $2\sqrt T$: the checkpoints and one segment. The price is about one additional forward pass. For $T=10{,}000$ these are 100 checkpoints plus a segment of 100 states. If the idea is applied recursively, the memory becomes $O(\log T)$ with $O(T\log T)$ computation.

### Linear recurrences can be computed in parallel

A nonlinear cell must be evaluated step by step. A *linear* recurrence, even with factors that change with the input, need not be. Let $h_t=a_th_{t-1}+b_t$, separately for each unit. One step is a function $h\mapsto a_th+b_t$, described by the pair $(a_t,b_t)$. Do step $s$ and then step $t$:

```math
a_t(a_sh+b_s)+b_t=(a_ta_s)h+(a_tb_s+b_t).
```

The result is again such a function. So two steps can be joined into one *before* the state is known:

```math
(a_s,b_s)\bullet(a_t,b_t)=(a_ta_s,\ a_tb_s+b_t).
```

*By hand.* With $a=0.5$ at all steps and $b=(1,2,3,4)$, join steps 1 and 2 to $(0.25,2.5)$ and at the same time steps 3 and 4 to $(0.25,5.5)$. Then join the two results: $(0.0625,\ 0.25\cdot2.5+5.5)=(0.0625,6.125)$. Starting from $h_0=0$ the last state is $6.125$. The loop gives $1,2.5,4.25,6.125$, the same, but it needs four steps after each other instead of two.

Joining functions is associative: the grouping does not matter, only the order. Therefore a **parallel prefix scan** can calculate *all* states in about $\log_2T$ rounds, and Blelloch's version does so with total work proportional to $T$. Chapter 19 explains the scan and the models built on it: linear recurrent units, S4 and S5, and Mamba. They keep a small state for generation and train in parallel like a Transformer. The price is that the recurrence must be linear in $h$. The nonlinear functions move between the layers. A nonlinear RNN cannot be joined in this way, because the composition of two tanh steps is not a tanh step. Another method for it follows below.

### Finite memory and what an RNN can count

A state of $n$ floating-point numbers with 32 bits holds at most $32n$ bits. So a real recurrent network is formally a machine with finitely many states, although an astronomically large number of them.

What can it do with them? A standard test is the language $a^nb^n$: some number of letters a, followed by the same number of letters b. To recognize it, one must *count*. An LSTM can do this with one cell. Open the input and forget gates completely, write $+1$ for each a and $-1$ for each b, and check whether the memory is zero at the end. A GRU cannot use this method, because its state is a mixture of old state and candidate and stays between $-1$ and $1$.

Do trained networks find this solution? Weiss, Goldberg and Yahav (2018) trained on strings up to $n=100$. The LSTM continued to work up to $n=256$ and then failed slowly, because its gates were not perfectly saturated: it counted, for instance, $0.99$ up and $0.98$ down. The GRU already accepted wrong strings within the training range, for $n$ above 38. So the LSTM had learned to count, but imprecisely.

Transformers have other limits, for example a fixed context length, and their own difficulties with tasks such as the parity of a long string. Which architecture generalizes better on natural data does not follow from such theorems. An experiment with test lengths beyond the training lengths can show it.

### A worked investigation: an LSTM fails a copy task

*The interviewer says:* "A candidate trains an LSTM to reproduce a random sequence of ten symbols after a delay of 100 blank steps. The training loss stops at the level of guessing the symbols. How do you find the reason?"

*First, understand the number.* With eight equally likely symbols, guessing costs $\ln8=2.08$ per symbol. A loss that stays at this level says that the final predictions make little use of the input. It does *not* say that the information is missing in the cell. Perhaps the output layer cannot read it.

*Second, check the reach of the gradient.* If the program uses truncated BPTT, is the window longer than the way from the first symbol to its copy, about 110 steps? If not, no gradient can teach the cell to store the symbols. At best the network can use what the cell keeps by chance, as we saw above.

*Third, estimate the memory.* If the forget gate is dominated by a bias of 1, it is $\sigma(1)=0.731$, with a half-life of 2.2 steps. Along the direct path, $0.731^{100}\approx2.5\cdot10^{-14}$ remains. This is a calculation for constant gates. So record the real gate values before you change anything.

*Fourth, measure the gradient by distance.* Compute $\Vert\partial L_T/\partial h_k\Vert$ for several $k$ and draw it on a logarithmic scale. A straight line downwards shows exponential decay, and its slope is the average factor per step.

*Fifth, repair the cheapest cause.* Chrono initialization sets the memory to the scale of the task. Short delays mixed into the training, or a curriculum that begins with them, let the gates learn to hold something before they must hold it for long. Our corridor experiment supports both.

*Sixth, if all this fails,* ask whether the state is large enough: ten symbols of three bits each are 30 bits, which must be held reliably. Or change the architecture. Attention turns the way over 100 steps into a single lookup.

What makes this a good answer is the order. Each step separates two explanations, and each costs minutes, not days.

### Executable recurrence checks

The program recalculates the numbers of this part: the decay factors, the half-lives, the formula for the truncated gradient against a finite difference, and the scan against the loop.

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
    trunc = sum(w**(j - 1) * hs[T - j] for j in range(1, k + 1))

    def run_last_chunk(weight):
        h = hs[T - k]
        for value in x[T - k:]:
            h = weight * h + value
        return h

    numerical_trunc = (run_last_chunk(w + 1e-6) - run_last_chunk(w - 1e-6)) / 2e-6
    assert np.isclose(full, numeric, rtol=1e-6)
    assert np.isclose(trunc, numerical_trunc, rtol=1e-6)
    assert not np.isclose(trunc, full)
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

The scan check uses the form of Hillis and Steele. It does more total work than Blelloch's, but it uses the same operation. Both need nothing but associativity, which we proved by composing the functions.

**Practice.** (a) Which constant forget gate gives a half-life of 50 steps, and which bias belongs to it? (b) In the scalar recurrence with $w=0.9$, all states are about 1. How large is the full derivative $d_T$ for a very long sequence, and which share does truncation at $k=10$ capture?

**Solutions.** (a) $f=2^{-1/50}=0.9862$. The bias is $\ln\frac{0.9862}{0.0138}=4.27$. (b) $\sum_{j\ge1}0.9^{j-1}=10$. The first ten terms give $10(1-0.9^{10})=6.51$, so 65%.

## Learning online: real-time recurrent learning and its approximations

Backpropagation through time looks back. It needs the complete recording before it can calculate a gradient. A robot that should learn *while* it walks has no end of the recording, and cutting the way back biases the gradient against long dependencies. There is an alternative that calculates the gradient forward in time.

### Real-time recurrent learning

Return to the hand calculation of the corridor, with $h_t=\tanh(wh_{t-1}+ux_t)$, $w=0.9$, $u=1$. Define the **sensitivity** $s_t=\partial h_t/\partial w$: how much does the present state change if $w$ is changed in *all* steps so far? The product rule and the chain rule give

```math
s_t=(1-h_t^2)\bigl(w\thinspace s_{t-1}+h_{t-1}\bigr),\qquad s_0=0.
```

The term $h_{t-1}$ is the direct effect of $w$ in this step. The term $ws_{t-1}$ is the effect of $w$ on the past, passed on by the state. With $h_1=0.7616$, $h_2=0.5950$, $h_3=0.4896$ we find $s_1=0$, $s_2=0.6459\cdot0.7616=0.4919$ and $s_3=0.7603\cdot(0.9\cdot0.4919+0.5950)=0.7890$. The derivative of the loss is $(h_3-1)s_3=-0.5104\cdot0.7890=-0.4027$. This is the same number as with BPTT, but we never went back. At every moment the gradient is ready.

In general let $\theta$ hold all $P$ parameters. The sensitivity $S_t=\partial h_t/\partial\theta$ is then a matrix with one row per unit and one column per parameter, and with $a_t=W_hh_{t-1}+W_xx_t+b$

```math
S_t=D_t\Big(W_hS_{t-1}+\frac{\partial a_t}{\partial\theta}\Big|_{h_{t-1}\ \mathrm{fixed}}\Big),\qquad D_t=\mathrm{diag}(\phi'(a_t)).
```

The gradient of a loss at time $t$ is $(\partial L_t/\partial h_t)\thinspace S_t$. This is **real-time recurrent learning**, RTRL (Williams and Zipser, 1989). It is exact and stores no history.

Why does hardly anyone use it? Count. The recurrent matrix alone has $P\approx n^2$ entries, so $S_t$ has $n\cdot n^2=n^3$ numbers. The product $W_hS_{t-1}$ multiplies an $n\times n$ with an $n\times n^2$ matrix, which takes $n^4$ multiplications per time step. The forward step takes $n^2$. For 100 units these are $10^8$ against $10^4$.

One more point is often forgotten. If the parameters are updated at every step, then $S_t$ mixes effects that were calculated with different parameters. The gradient is then an approximation, usually a good one for small learning rates. The laboratory confirms that RTRL equals BPTT on a sequence of 30 steps, with fixed parameters, up to $2\cdot10^{-16}$.

### Unbiased rank-one approximation

Can we replace the huge matrix $S_t$ by something small that is right *on average*? The key is a small fact about random signs. Let $\nu$ be a vector of independent signs, each $+1$ or $-1$ with probability one half. The matrix $\nu\nu^\top$ has ones on the diagonal, because $\nu_i^2=1$. Off the diagonal it has products $\nu_i\nu_j$ with mean 0. So $\mathbb E[\nu\nu^\top]=I$, and for every matrix $M$

```math
\mathbb E\bigl[\nu\thinspace(\nu^\top M)\bigr]=M .
```

The left side is a column times a row, a matrix of rank one that needs only $n+P$ numbers. *By hand:* let $M=(3,5)^\top$. For $\nu=(1,1)$ we get $\nu\cdot8=(8,8)$, for $\nu=(1,-1)$ we get $\nu\cdot(-2)=(-2,2)$. The other two choices of signs repeat these results. The average is $(3,5)$. Each single estimate is far off, but the mean is exact.

**UORO** (Tallec and Ollivier, 2017) uses this at each time step. It keeps a column $u_t$ and a row $v_t^\top$ with $\mathbb E[u_tv_t^\top]=S_t$. Let $G_t=\partial h_t/\partial\theta$ be the direct effect with $h_{t-1}$ fixed. Then

```math
u_t=\rho_0D_tW_hu_{t-1}+\rho_1\nu,\qquad v_t^\top=\frac{v_{t-1}^\top}{\rho_0}+\frac{\nu^\top G_t}{\rho_1}.
```

*Why is it unbiased?* Multiply out. Four products appear:

```math
u_tv_t^\top=D_tW_hu_{t-1}v_{t-1}^\top+\nu\nu^\top G_t+\frac{\rho_0}{\rho_1}D_tW_hu_{t-1}\nu^\top G_t+\frac{\rho_1}{\rho_0}\nu v_{t-1}^\top .
```

The new signs $\nu$ are independent of the old $u_{t-1},v_{t-1}$ and have mean 0. So the last two terms are 0 on average, for fixed $\rho_0$ and $\rho_1$. The second term has the mean $G_t$. If the old estimate was right on average, the first has the mean $D_tW_hS_{t-1}$. Together this is exactly $S_t$. The positive numbers $\rho_0,\rho_1$ cancel in the mean and are chosen to make the scatter small.

The cost is similar to that of a forward pass. The price is noise. In the laboratory the mean of 4,000 estimates agrees with the exact gradient within about two standard errors. But a single estimate has a relative error of $3.5$: its error is several times as large as the gradient itself. So truncated BPTT and UORO fail in opposite ways. The first is biased with little noise, the second is unbiased with much noise.

### When RTRL is cheap: element-wise recurrences

The cost of RTRL comes from the full matrix, through which every parameter influences every unit. Suppose instead that each unit has its own recurrence, $`h_{t,i}=\lambda_ih_{t-1,i}+(Bx_t)_i`$. Then $\lambda_i$ influences only unit $i$, and its sensitivity is a single number:

```math
\frac{\partial h_{t,i}}{\partial\lambda_i}=\lambda_i\frac{\partial h_{t-1,i}}{\partial\lambda_i}+h_{t-1,i}.
```

Exact RTRL now costs about as much as the forward pass. Zucchet et al. (2023) used this in networks of several layers with such independent units. They report an online algorithm that only doubles the memory and the computation of running the network, and that performs competitively on synthetic memory tasks and on the Long Range Arena, a collection of tasks with long sequences. Within a layer the sensitivities are exact. Only the influence through several layers is approximated. Chapter 19 motivates element-wise recurrences by parallel training. We see here that they also make online learning possible.

## Chaos, Lyapunov exponents and the edge of stability

Gradients are products of Jacobians. The same products describe how a small disturbance of the state develops. This is the subject of the theory of dynamical systems, which has a good name for the average growth per step.

Start the network twice, from $h_0$ and from $h_0+\varepsilon v$ with a tiny $\varepsilon$ and a direction $v$ of length 1. After $T$ steps the distance is about $\varepsilon\Vert J_TJ_{T-1}\cdots J_1v\Vert$. If each step multiplied it by the factor $e^{\lambda}$, it would be $\varepsilon e^{\lambda T}$. Solve for $\lambda$, and let $T$ grow. The result is the **largest Lyapunov exponent**

```math
\lambda_{\max}=\lim_{T\to\infty}\frac1T\ln\Vert J_TJ_{T-1}\cdots J_1v\Vert .
```

For almost every direction $v$ the limit is the same, because after a while the direction of strongest growth dominates.

If $\lambda_{\max}$ is negative, disturbances die out, and the network forgets where it started. Gradients vanish like $e^{\lambda_{\max}T}$. If it is positive, the distance of two almost equal starts grows exponentially until it is as large as the states allow. This is **chaos**, and gradients explode. *By hand:* the cell with $w=1.5$ rests at $h=0.8586$ with the factor $0.394$ per step. Its exponent is $\ln0.394=-0.93$. It is a very stable memory with a rapidly vanishing gradient, as we found before.

For a large random network $h_t=\tanh(Wh_{t-1})$ without input, whose weights have variance $g^2/n$, Sompolinsky, Crisanti and Sommers (1988) derived for infinite width that the behaviour changes at the gain $g=1$. Below it, every start ends in the state zero. Above it, the network is chaotic. The laboratory measures the exponent for 200 units. It follows a vector $v$ through 3,000 steps, records how much its length changes at each step, and resets the length to 1 so that no overflow occurs.

| Gain $g$ | 0.5 | 0.9 | 1.0 | 1.2 | 1.5 | 2.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| $\lambda_{\max}$ per step | $-0.67$ | $-0.026$ | 0.000 | 0.000 | $+0.055$ | $+0.14$ |

With 200 units the change is not perfectly sharp: at $g=1.2$ the exponent is still near 0, which points to a regular, repeating movement instead of chaos. Inputs move the boundary as well. Strong inputs push the units into saturation, the slopes fall, and the exponent becomes smaller. We saw this in the table of the gradient after 60 steps.

Two consequences matter. First, the bound with $\Vert W_h\Vert_2$ describes the worst case over all paths, while the Lyapunov exponent describes the typical behaviour along the path that is really visited. Second, a network can carry a signal and a gradient over many steps only if the exponent is near 0. This is the recurrent version of the "edge of chaos" in deep feedforward networks (Chapter 13). An additive memory with a gate near 1 is one way to have directions with an exponent near 0, without tuning the whole matrix.

**Echo-state networks** (Jaeger, 2001) use the stable side on purpose. A large random recurrent network is *not trained at all*. Its weights are scaled, usually so that the spectral radius is somewhat below 1, such that the state depends on the recent inputs and forgets its start, the *echo-state property*. (As we saw, the spectral radius alone does not guarantee this for tanh networks.) Only a linear output layer is trained, by least squares. This takes seconds and works well for small time-series problems. The contraction that makes the network reliable also limits its memory.

## The curse of memory: sensitivity without exploding gradients

Suppose we succeed: the factor per step is just below 1, and gradients neither vanish nor explode. Is training easy now? Zucchet and Orvieto (2024) showed that a third difficulty remains.

Take the scalar recurrence $h_t=\lambda h_{t-1}+x_t$ with $|\lambda|< 1$. Let the inputs be independent with mean 0 and variance 1, and let the recurrence run for so long that the start is forgotten. Then the state is a weighted sum of all past inputs, $h_t=\sum_{k\ge0}\lambda^kx_{t-k}$.

*Size of the state.* In the square of this sum, products of different inputs have the mean 0. Only the squares remain, so $\mathbb E[h_t^2]=\sum_{k\ge0}\lambda^{2k}=1/(1-\lambda^2)$.

*Sensitivity to the eigenvalue.* Differentiate each term, with $\frac{d}{d\lambda}\lambda^k=k\lambda^{k-1}$:

```math
\frac{\partial h_t}{\partial\lambda}
=\sum_{k\ge1} k\lambda^{k-1}x_{t-k}.
```

Its mean square is $\sum_{k\ge1}k^2q^{k-1}$ with $q=\lambda^2$. We need the value of this series. Begin with the geometric series $\sum_{k\ge0}q^k=(1-q)^{-1}$. Its derivative is $\sum_{k\ge1}kq^{k-1}=(1-q)^{-2}$. Multiply by $q$, which gives $\sum_{k\ge1}kq^k=q(1-q)^{-2}$, and differentiate once more:

```math
\sum_{k\ge1} k^2q^{k-1}
=\frac{d}{dq}\frac{q}{(1-q)^2}
=\frac{(1-q)+2q}{(1-q)^3}
=\frac{1+q}{(1-q)^3}
=\frac{1+\lambda^2}{(1-\lambda^2)^3}.
```

(A power series may be differentiated term by term inside its interval of convergence, here $|q|< 1$.) For $\lambda=0.9$ the value is 264, for $\lambda=0.99$ it is $2.5\cdot10^5$, for $\lambda=0.999$ it is $2.5\cdot10^8$.

Look at what grows. The influence of one state on a later one is $\lambda^k$, always below 1. Nothing explodes there. But $\lambda$ is used at *every* step, and with a long memory all these uses add up. A tiny change of $\lambda$ then changes the output enormously. The loss is extremely steep in exactly those parameters that produce long memories. A learning rate that suits a unit with $\lambda=0.9$ throws a unit with $\lambda=0.999$ out of its range.

**First remedy: input normalisation.** Use $h_t=\lambda h_{t-1}+\sqrt{1-\lambda^2}\thinspace x_t$. The state then has variance 1 for every $\lambda$. This also reduces the sensitivity. Write $\gamma=\sqrt{1-\lambda^2}$, let $h$ be the old state, and let $s$ be its sensitivity. The new state is $\gamma h$, with the derivative $\gamma s+\gamma'h$ and $\gamma'=-\lambda/\gamma$. We know $\mathbb E[s^2]$ and $\mathbb E[h^2]$. In the same way, $\mathbb E[hs]=\sum_kk\lambda^{2k-1}=\lambda/(1-q)^2$. Put everything together:

```math
\mathbb E\bigl[(\gamma s+\gamma'h)^2\bigr]
=\frac{1+q}{(1-q)^2}-\frac{2q}{(1-q)^2}+\frac{q}{(1-q)^2}=\frac{1}{(1-\lambda^2)^2}.
```

One power of $1-\lambda^2$ is gone. For $\lambda=0.999$ the value is $2.5\cdot10^5$ instead of $2.5\cdot10^8$. It still grows.

**Second remedy: reparameterising the eigenvalue.** Do not train $\lambda$ but $\nu$, with $\lambda=\exp(-\exp(\nu))$. For every real $\nu$ this lies between 0 and 1. The chain rule gives $\mathrm d\lambda/\mathrm d\nu=-e^{\nu}\lambda=\lambda\ln\lambda$, because $-e^\nu=\ln\lambda$. For $\lambda$ near 1 this is about $-(1-\lambda)$. A step in $\nu$ moves $\lambda$ less and less as it approaches 1. The mean square sensitivity to $\nu$ is $(\lambda\ln\lambda)^2/(1-\lambda^2)^2$. With $1-\lambda^2\approx2(1-\lambda)$ this tends to $\frac14$. The growth has disappeared.

The laboratory simulates 2,000 sequences for each case:

| $\lambda$ | Plain: simulated | formula | Normalized: simulated | formula | With respect to $\nu$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.9 | $2.7\cdot10^{2}$ | 264 | 28 | 27.7 | 0.26 |
| 0.99 | $2.6\cdot10^{5}$ | $2.5\cdot10^5$ | 2,400 | 2,525 | 0.24 |
| 0.999 | $2.4\cdot10^{8}$ | $2.5\cdot10^8$ | $2.6\cdot10^5$ | $2.5\cdot10^5$ | 0.26 |

Both remedies need units with separate recurrences. Then each $\lambda_i$ can be normalized and rewritten for itself. In a full matrix $W_h$ the long and the short memories are mixed in all entries, and no such correction per memory is available. Zucchet and Orvieto conclude that element-wise recurrence together with careful parametrization is what mitigates the effect, and that this is present in state-space models and also in LSTMs. This is a second reason for element-wise recurrences, next to parallel training.

## The linear recurrent unit: from an RNN to a state-space layer

Around 2022 deep state-space models such as S4 solved tasks with very long sequences on which recurrent networks had failed. Both are recurrences. So what is the difference that matters? Orvieto et al. (2023) answered by construction. They started from an Elman network and changed one thing at a time until it reached the performance and the training speed of the state-space models. The result is the **linear recurrent unit**, LRU. Each change follows from something we have derived.

**Remove the nonlinearity from the recurrence.** Then the recurrence is linear, can be calculated with a scan, and its memory is governed by eigenvalues instead of by slopes that saturate. The network as a whole stays nonlinear, because small feedforward networks stand between the recurrent layers.

**Diagonalise.** Almost every real matrix can be written as $W_h=P\Lambda P^{-1}$ with a diagonal matrix $\Lambda$ of eigenvalues, which may be complex. Define a new state $\bar h_t=P^{-1}h_t$. From $h_t=W_hh_{t-1}+W_xx_t$ follows $\bar h_t=\Lambda\bar h_{t-1}+P^{-1}W_xx_t$. The matrix $P^{-1}$ can be absorbed into the input matrix, and $P$ into the output matrix. So nothing is lost by using $h_t=\Lambda h_{t-1}+Bx_t$ with outputs $y_t=\mathrm{Re}(Ch_t)$, where $\mathrm{Re}$ means the real part. Every unit now has its own recurrence.

**Parameterise stably.** Write $\lambda_j=\exp(-e^{\nu_j}+i\theta_j)$. The absolute value is $\exp(-e^{\nu_j})$, always below 1, so the state cannot explode whatever the optimizer does. This is the parametrization that tames the curse of memory. The angle $\theta_j$ makes the state rotate, which allows oscillating memories.

**Initialise on a ring.** Draw the absolute values close to 1, for example between $0.9$ and $0.999$, and the angles from a small range. The layer then starts with long and varied memories, the same thought as chrono initialization.

**Normalise.** Multiply the input of unit $j$ by $\sqrt{1-|\lambda_j|^2}$.

The authors report that this layer matches deep state-space models on the Long Range Arena at the same training speed. Griffin and Mamba (Chapter 19) add gates that depend on the input to this skeleton.

## Parallelising nonlinear recurrences

A linear recurrence can be calculated by a scan. A nonlinear one, $h_t=f(h_{t-1},x_t)$, seems to force us to go step by step. Since 2023 there have been two ways around this.

### Guess everything, then correct

The first way, **DEER** (Lim et al., 2024), treats the whole path $h_1,\ldots,h_T$ as one unknown. Guess it, for example as all zeros. Then improve all steps *at the same time*.

How can we improve a guess? Near the guessed value $`h_{t-1}^{(i)}`$, where $i$ counts the rounds, the function $f$ is almost a straight line:

```math
f(h,x_t)\approx f(h_{t-1}^{(i)},x_t)+J_t\bigl(h-h_{t-1}^{(i)}\bigr),\qquad J_t=\frac{\partial f}{\partial h}\Big|_{h_{t-1}^{(i)}} .
```

Demand that the *new* path satisfies the recurrence with these straight lines:

```math
h_t^{(i+1)}=J_t\thinspace h_{t-1}^{(i+1)}+\big(f(h_{t-1}^{(i)},x_t)-J_th_{t-1}^{(i)}\big).
```

This is a *linear* recurrence for the new path, and all its factors are known from the old one. So a scan solves it in about $\log_2T$ rounds. Then repeat. This is Newton's method for the system of equations $h_t-f(h_{t-1},x_t)=0$ for all $t$.

*By hand,* with the corridor cell $f(h,x)=\tanh(0.9h+x)$, inputs $(1,0,0)$, and the guess that all states are 0. In the first round step 1 gives $\tanh(1)=0.7616$, which is exact, because $h_0=0$ is known. At steps 2 and 3 the straight line at 0 is $0.9h$, so the guesses are $0.6854$ and $0.6169$. The true values are $0.5950$ and $0.4896$. In the second round step 2 is linearized at the exact $h_1$ and becomes exact. Step 3 becomes $0.4921$. In the third round it is exact as well.

**It always ends.** Round 1 makes step 1 exact, whatever the guess was. If the steps $1,\ldots,i$ are exact after round $i$, then in round $i+1$ step $i+1$ is linearized at the true $h_i$ and evaluated there. A straight line that touches $f$ at a point has the exact value at this point. So step $i+1$ is exact too. After at most $T$ rounds everything is exact. If it really took $T$ rounds, nothing would be gained. But Newton's method converges *quadratically* near the solution: the number of correct digits roughly doubles in each round. The laboratory uses a tanh network of width 8 over 256 steps, starting from zeros. The largest error after rounds 1 to 6 is $1.0$, $0.24$, $0.011$, $2.4\cdot10^{-5}$, $10^{-10}$ and $5\cdot10^{-16}$. Six rounds instead of 256 steps.

**The costs.** The scan multiplies full $n\times n$ matrices $J_t$, which takes $n^3$ operations for each pair. And if the dynamics are chaotic, a small error in an early guess grows along the sequence, so the rounds may converge slowly or run out of range. Gonzalez et al. (2024) treat both. Approximate Jacobians, for instance only their diagonals, are cheaper. A damped version of the method can be written as Kalman smoothing (a standard estimate of a hidden path, for which parallel algorithms exist) and is more stable. In later work, Gonzalez et al. (2025) connect the number of rounds with the largest Lyapunov exponent. Predictable systems, with a negative exponent, can be evaluated in at worst $O((\log T)^2)$ parallel time, while chaotic ones converge too slowly to be useful. So the exponent of the last section decides about gradients and about parallel evaluation alike.

This is no longer a curiosity. Danieli et al. (2025) trained versions of LSTM and GRU with 7 billion parameters in this way (**ParaRNN**). They report speedups of up to 665 times over the plain step-by-step calculation and a perplexity comparable to Transformers and Mamba-2 of similar size.

### Simplify until it is linear

The second way changes the cell. In the GRU, the gates and the candidate read $h_{t-1}$. Feng et al. (2024) removed exactly this, and the tanh of the candidate:

```math
z_t=\sigma(W_zx_t+b_z),\qquad \tilde h_t=W_hx_t+b_h,\qquad h_t=(1-z_t)\odot h_{t-1}+z_t\odot\tilde h_t .
```

This is the **minGRU**. Since $z_t$ and $\tilde h_t$ depend on the input alone, the recurrence has the form $h_t=a_t\odot h_{t-1}+b_t$ with $a_t=1-z_t$. A scan can calculate it. The laboratory needs 10 rounds for 1,000 steps and agrees with the loop to $10^{-15}$. The **minLSTM** is built in the same way. Its forget and input gates are divided by their sum, so that they add up to 1. The authors report results that compete with recent models on a range of tasks, with fewer parameters.

What was given up? The gates no longer know what is in the memory. "Overwrite the old maximum only if the new value is larger" needs a comparison of input and memory, which such a layer cannot make inside its recurrence. And the factors $1-z_t$ lie between 0 and 1. A state can fade but never change its sign. So a single layer cannot track the parity of a bit string, as Chapter 19 shows. The original GRU can.

## Recurrent cells from 2024 to 2026

The old cells have returned in new forms. Chapter 19 explains the linear family in detail. Here is what a reader of this chapter should be able to place.

**xLSTM** (Beck et al., 2024) asks how far an LSTM gets with today's methods. It changes two things. The first cell type, *sLSTM*, uses an exponential instead of the sigmoid in the input gate, $i_t=e^{\tilde i_t}$. A new input can then outweigh all old content, because the gate has no upper limit. Without a correction the memory would grow without bound. So a second recurrence sums the weights, and the output divides by it:

```math
c_t=f_tc_{t-1}+i_t\thinspace z_t,\qquad n_t=f_tn_{t-1}+i_t,\qquad h_t=o_t\thinspace\frac{c_t}{n_t} .
```

Here $z_t$ is the candidate. With $f_t=1$ and the inputs $z=(0.2,0.8)$ with gates $i=(1,e^2)$, the memory shows $(0.2+7.39\cdot0.8)/(1+7.39)=0.728$. It is a weighted average that is dominated by the important second value. The second cell type, *mLSTM*, has a matrix as memory and no dependence of the gates on $h_{t-1}$, so it can be trained in parallel (Chapter 19). A model with 7 billion parameters followed (Beck et al., 2025), and its authors emphasize fast generation.

**RWKV** (Peng et al., 2023) is a recurrent model that can also be written in a form like attention for training. It was scaled to 14 billion parameters. Its version 7 (Peng et al., 2025) uses a generalized delta rule, and the authors show that it can recognize all regular languages while its training stays parallel.

**Larger states for nonlinear cells.** Mishra et al. (2026) report that the performance of nonlinear recurrent networks in language modelling is limited by the size of their *state*, and they use a matrix as state (**M²RNN**). In their experiments, replacing a single recurrent layer of a hybrid model already improved the results.

**Training without going back.** Kumar and Isola (2026) avoid backpropagation through time altogether. A Transformer is trained first and provides for each step a target for the memory. The recurrent network then learns only the single step from one memory to the next, as ordinary supervised learning. All steps can be trained in parallel, and no gradient travels through time. They report better results than BPTT on language and pixel sequences.

**Theory.** Merrill et al. (2026) ask why linear recurrences parallelize and nonlinear ones do not. Linear ones correspond to circuits of logarithmic depth, similar to those of Transformers. Nonlinear ones can solve problems for which such shallow circuits are believed impossible. The next section explains this trade.

These are results of the authors on their own benchmarks, and most of the works of 2026 are preprints. Treat rankings with care. The common line is safer: the question is no longer "recurrence or attention" but which kind of state, how large, and how it can be trained in parallel.

## What recurrent networks can compute

Two questions are often mixed: what a network *can* represent with suitable weights, and what it *learns* from data. This section is about the first.

**With unlimited precision: everything.** Siegelmann and Sontag (1995) proved that a recurrent network with rational weights and the activation $\min(\max(a,0),1)$ can simulate any Turing machine, the standard model of a computer with unlimited memory. The idea is that one number can hold a whole stack of bits. Store the bits as the digits of a number: the stack $1,0,1$ becomes $0.101$ in binary, that is $\frac12+\frac18$. To push a new bit $b$ on top, calculate $\frac s2+\frac b2$, which moves all digits by one place. To pop, multiply by 2 and subtract the first digit. (The proof uses digits with gaps, base 4 instead of 2, so that the first digit can be read by a continuous function.) A 32-bit number holds only about 24 such bits, so this is a statement about mathematics and not about your GPU.

**With finite precision: exactly the finite automata.** A **finite automaton** has a finite list of states and a table that gives, for each state and each symbol, the next state. A network with finitely many possible values is of this kind. The converse is more interesting: one nonlinear recurrent layer can implement *any* finite automaton. The construction is short.

Take one ReLU unit for each pair $(q,a)$ of a state and a symbol. The unit $(q,a)$ should be 1 exactly if the automaton was in state $q$ and has just read $a$. All others are 0. Suppose this holds now. The present state of the automaton is then $\delta(p,b)$, where $(p,b)$ is the active unit and $\delta$ is the table. After the next symbol $a$, unit $(q,a)$ must check two conditions: the present state is $q$, *and* the symbol is $a$. Let it add the values of all units $(p,b)$ with $\delta(p,b)=q$, which is 1 if the first condition holds and 0 otherwise. Add the input $x_a$, which is 1 for the symbol $a$, and subtract 1:

```math
h'_{(q,a)}=\mathrm{ReLU}\Bigl(\sum_{(p,b):\thinspace\delta(p,b)=q}h_{(p,b)}+x_a-1\Bigr).
```

The bracket is $1$ if both conditions hold, $0$ if one holds, and $-1$ if none holds. After the ReLU exactly the right unit is 1. No rounding error accumulates, because all values are whole numbers. An automaton with $|Q|$ states and $|\Sigma|$ symbols needs $|Q||\Sigma|$ units.

For **parity**, two units are enough. Let $s$ be 0 or 1, the parity so far. The new parity is $s+x$, unless both are 1, when it is 0 instead of 2. The units $u=\mathrm{ReLU}(s+x)$ and $v=\mathrm{ReLU}(s+x-1)$ give $u-2v=0,1,1,0$ for the four cases, as required.

The program tests three constructions: the counting LSTM, the parity network on 10,000 bits, and an automaton with 120 states that follows the order of five objects under swaps and rotations.

```python
import itertools
import numpy as np

# 1. An LSTM cell can count: +1 for "a", -1 for "b", with open gates.
def accepts(word, dtype=np.float64):
    c = dtype(0)
    seen_b = False
    for letter in word:
        if letter == "a" and seen_b:
            return False
        seen_b = seen_b or letter == "b"
        g = dtype(np.tanh(20.0 if letter == "a" else -20.0))      # exactly +1 or -1
        c = dtype(1.0) * c + dtype(1.0) * g                       # f = i = 1
        if c < 0:
            return False
    return bool(c == 0)
tests = ["ab", "aabb", "aab", "abb", "ba",
         "a" * 5000 + "b" * 5000, "a" * 5000 + "b" * 4999]
print("accepted:", [accepts(w) for w in tests])
print("half precision: 2048 + 1 =", np.float16(2048) + np.float16(1),
      " so a^3000 b^2048 is accepted:", accepts("a" * 3000 + "b" * 2048, np.float16))

# 2. Parity with two ReLU units: s = u - 2v is the parity of the ones read so far.
relu = lambda a: np.maximum(a, 0)
W = np.array([[1.0, -2.0], [1.0, -2.0]])
rng = np.random.default_rng(16)
bits = rng.integers(0, 2, 10_000)
h = np.zeros(2)
for x in bits:
    h = relu(W @ h + np.array([1.0, 1.0]) * x + np.array([0.0, -1.0]))
print("parity by the network:", int(h[0] - 2 * h[1]), " by counting:", bits.sum() % 2)

# 3. Any finite automaton: one ReLU unit for each pair (new state, symbol just read).
def automaton_rnn(states, symbols, step):
    pairs = list(itertools.product(range(states), range(symbols)))
    n = len(pairs)
    W = np.zeros((n, n))
    U = np.zeros((n, symbols))
    for i, (q, a) in enumerate(pairs):        # unit (q, a): "I was in q and now read a"
        U[i, a] = 1
        for j, (p, b) in enumerate(pairs):
            W[i, j] = step(p, b) == q
    return pairs, W, U
orders = list(itertools.permutations(range(5)))
index = {p: k for k, p in enumerate(orders)}
moves = [(1, 0, 2, 3, 4), (1, 2, 3, 4, 0)]    # swap two objects, rotate all five
step = lambda q, a: index[tuple(orders[q][i] for i in moves[a])]
pairs, W, U = automaton_rnn(120, 2, step)
word = rng.integers(0, 2, 1000)
start = index[(0, 1, 2, 3, 4)]
h = np.array([float(q == start and a == word[0]) for q, a in pairs])
q = step(start, word[0])
for a in word[1:]:
    h = relu(W @ h + U[:, a] - 1)
    q = step(q, a)
p, b = pairs[int(h.argmax())]
print(f"five objects, 1000 moves: {len(h)} units, active units {int(h.sum())}, "
      f"order {orders[step(p, b)]}, correct {step(p, b) == q}")
```

The last case is a famous one. Following the order of five objects belongs to the complexity class $\mathsf{NC}^1$, and its hardest problems at that. Transformers with fixed depth and numbers of $O(\log T)$ bits lie in the class $\mathsf{TC}^0$ (Merrill and Sabharwal, 2023). It is believed, but not proven, that $\mathsf{TC}^0$ is smaller. If so, a Transformer that answers directly, without writing intermediate steps, cannot solve this task for all lengths. A diagonal linear recurrence with factors between 0 and 1 cannot even do parity with finite precision (Chapter 19). Our small ReLU network does both.

**Counting** separates the gated cells. The program shows the LSTM solution: with the gates at 1 and the candidate at $\pm1$, the memory counts up and down and accepts exactly the strings $a^nb^n$. Weiss, Goldberg and Yahav (2018) showed that LSTMs and ReLU cells can count in this way and are strictly stronger than GRUs and tanh cells, when precision is finite and the time is linear in the length. A GRU state stays in $[-1,1]$, so it would have to count in steps that become too small.

Even the LSTM counts only over a finite range. In half precision, $2048+1=2048$, because the format has 11 significant binary digits. The program accepts the wrong string $a^{3000}b^{2048}$: the counter had stopped at 2048. With 32 bits the same happens at $2^{24}\approx16.8$ million.

**The parallelism trade-off.** The nonlinear dependence on the state gives recurrent networks the power to follow such processes, and the same dependence forces them to go step by step. Merrill and Sabharwal suggest that this is a general trade: every architecture that is as parallel as the Transformer will share its limits. The models of recent years stand at different points. Transformers and diagonal linear recurrences are parallel and limited. Nonlinear cells are expressive and sequential, unless Newton iterations help. Layers such as DeltaNet and DeltaProduct (Chapter 19) stay linear in the state but allow negative factors, and so recover part of the ability inside a parallel scan.

**The other side: recall.** A Transformer keeps every token and can copy any of them exactly. A recurrent state of fixed size cannot. To repeat a random string of $m$ symbols from an alphabet of 8, a memory needs $3m$ bits, so for a long enough string every fixed state fails. Following a state is the strength of recurrent networks, exact recall that of attention. This is the main argument for hybrids.

**Practice.** (a) How many units does the construction need for the automaton that checks whether the number of ones is divisible by 3? (b) Why can a trained LSTM fail on $a^nb^n$ for large $n$ although the solution exists? (c) Pop the top bit from the stack number $0.625$.

**Solutions.** (a) 3 states and 2 symbols, so 6 units. (b) Its gates are $0.99$ instead of 1, so the count is slightly wrong in each step and the errors add up. (c) $0.625=0.101$ in binary. Multiply by 2: $1.25$. The digit before the point is the top bit 1, and the rest is $0.25=0.01$, the stack $0,1$.

## Implementation laboratory

The first program collects the basic checks: an LSTM cell with one fused matrix against `nn.LSTMCell`, the gradient that reaches the start in a tanh network and in an LSTM with forget bias 2, packed against padded sequences, and a gradient check through five steps. In the third part, notice the word `False`: taking the last position of a padded array gives a wrong state for every sequence that is shorter than the longest.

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

In our run the gradient at the start after 100 steps had the norm $8\cdot10^{-21}$ for the tanh network and $0.003$ for the LSTM. The LSTM is better by many orders of magnitude. The forget gates do not explain this alone. A bias of 2 means $f\approx0.88$, and $0.88^{100}\approx3\cdot10^{-6}$ is much less than $0.003$. So here, too, the paths through the gates carry a good part of the gradient.

### Check a masked LSTM backward pass

This laboratory uses three sequences of lengths 3, 1 and 0, with arbitrary values in the padded positions. The backward pass is written by hand, with the formulas of the section on both gradients. It uses row vectors, one fused matrix for input and old state, and the block order input, forget, candidate, output. The reference is PyTorch's cell, run on each sequence only as long as necessary.

The loss is made up so that every path is tested. Derivatives enter at the hidden *and* cell states of several real steps, and at the final states even for the empty sequence. In the code, look at the two lines near the end of the backward loop: `(~active)*dh + ...` copies the derivative through a padded step.

```python
import numpy as np
import torch

rng = np.random.default_rng(1515)
steps, batch, d, n = 3, 3, 2, 2
data = rng.normal(size=(steps, batch, d))
initial_h = rng.normal(size=(batch, n))
initial_c = rng.normal(size=(batch, n))
weights = rng.normal(size=(4*n, d+n))
bias = rng.normal(size=4*n)
lengths = np.array([3, 1, 0])
local_h = rng.normal(size=(steps, batch, n))
local_c = rng.normal(size=(steps, batch, n))
final_h = rng.normal(size=(batch, n))
final_c = rng.normal(size=(batch, n))

h, c = initial_h, initial_c
records = []
sigmoid = lambda z: 1 / (1 + np.exp(-z))
for t in range(steps):
    active = (t < lengths)[:, None]
    joined = np.concatenate((data[t], h), axis=1)
    zi, zf, zg, zo = np.split(joined @ weights.T + bias, 4, axis=1)
    i, f, g, o = sigmoid(zi), sigmoid(zf), np.tanh(zg), sigmoid(zo)
    c_new = f*c + i*g
    t_c = np.tanh(c_new)
    records.append((active, joined, c, i, f, g, o, t_c))
    h, c = np.where(active, o*t_c, h), np.where(active, c_new, c)

dx = np.zeros_like(data)
dw, db = np.zeros_like(weights), np.zeros_like(bias)
dh, dc = final_h.copy(), final_c.copy()
for t in reversed(range(steps)):
    active, joined, c_prev, i, f, g, o, t_c = records[t]
    hidden_signal = active * (dh + local_h[t])
    cell_signal = active * (dc + local_c[t]) + hidden_signal*o*(1-t_c*t_c)
    gates = np.concatenate((cell_signal*g*i*(1-i),
                            cell_signal*c_prev*f*(1-f),
                            cell_signal*i*(1-g*g),
                            hidden_signal*t_c*o*(1-o)), axis=1)
    dw += gates.T @ joined
    db += gates.sum(axis=0)
    joined_grad = gates @ weights
    dx[t] = joined_grad[:, :d]
    dh = (~active)*dh + joined_grad[:, d:]
    dc = (~active)*dc + cell_signal*f

tx, th, tc = [torch.tensor(z, requires_grad=True) for z in (data, initial_h, initial_c)]
cell = torch.nn.LSTMCell(d, n).double()
with torch.no_grad():
    cell.weight_ih.copy_(torch.tensor(weights[:, :d]))
    cell.weight_hh.copy_(torch.tensor(weights[:, d:]))
    cell.bias_ih.copy_(torch.tensor(bias))
    cell.bias_hh.zero_()
loss = torch.zeros((), dtype=torch.float64)
ref_h, ref_c = [], []
for b, length in enumerate(lengths):
    hr, cr = th[b:b+1], tc[b:b+1]
    for t in range(length):
        hr, cr = cell(tx[t, b:b+1], (hr, cr))
        loss = loss + hr @ torch.tensor(local_h[t, b]) + cr @ torch.tensor(local_c[t, b])
    loss = loss + hr @ torch.tensor(final_h[b]) + cr @ torch.tensor(final_c[b])
    ref_h.append(hr)
    ref_c.append(cr)
loss.backward()
torch.testing.assert_close(torch.tensor(h), torch.cat(ref_h))
torch.testing.assert_close(torch.tensor(c), torch.cat(ref_c))
expected_dw = torch.cat((cell.weight_ih.grad, cell.weight_hh.grad), dim=1)
for manual, reference in ((dx, tx.grad), (dh, th.grad), (dc, tc.grad),
                          (dw, expected_dw), (db, cell.bias_ih.grad)):
    torch.testing.assert_close(torch.tensor(manual), reference)
torch.testing.assert_close(cell.bias_ih.grad, cell.bias_hh.grad)
assert np.all(dx[1:, 1] == 0) and np.all(dx[:, 2] == 0)
print("Masked LSTM: forward states, input, initial-state and shared-parameter derivatives agree.")
```

The last assertion before the output is worth a thought. The gradients with respect to padded *inputs* must be exactly zero. A small number there would mean that padding leaks into the training.

### Laboratory: online learning, chaos, the curse of memory and parallel recurrences

The next program produces the numbers that were quoted in the theory sections. Part A compares RTRL with BPTT and averages 4,000 UORO estimates. Part B estimates the largest Lyapunov exponent of random tanh networks for six gains. Part C measures the sensitivity of linear recurrences to their eigenvalue, without and with the two remedies. Part D solves a nonlinear network by the Newton rounds of DEER. Part E calculates a minGRU layer by a scan. Each part uses its own random seed.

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

### Check the small calculations of this chapter

The last program of the laboratory recalculates the numbers that were worked out by hand in the text, in the answers and in the exercises.

```python
# The small hand calculations of this chapter.
from math import exp, log, sqrt, tanh
import numpy as np

def near(x, y, tol=0.006):
    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
    return x.shape == y.shape and bool(np.all(np.abs(x - y) <= tol * np.abs(y) + 1e-12))

sig = lambda a: 1 / (1 + exp(-a))
slope = lambda h: 1 - h * h
# The plain cell and its gradient.
h1 = tanh(1)
h2 = tanh(.9 * h1)
h3 = tanh(.9 * h2)
assert near([h1, h2, h3, (h3 - 1) ** 2 / 2], [.7616, .5950, .4896, .1303])
s2 = slope(h2) * h1
s3 = slope(h3) * (.9 * s2 + h2)
assert near([s2, s3, (h3 - 1) * s3], [.4919, .7890, -.4027])
rest = .8586
assert near([tanh(1.5 * rest), 1.5 * slope(rest)], [rest, .394])
assert near([(1.5 * slope(rest)) ** 50, log(.394)], [6.1e-21, -.93], .05)
assert near([.9 ** 100, 1.1 ** 100, 1.1 ** 10, .9 ** 10],
            [2.7e-5, 1.4e4, 2.59, .35], .02)
assert near([(1.2 ** 20 - .5) * 20 * 1.2 ** 19, .5 ** .05], [24_200, .9659])
assert near([.8 ** 30, 1.3 ** 30], [.0012, 2620], .04)
# Parameters.
block = lambda d, n, b=1: n * (d + n) + b * n
assert [block(64, 128), 4 * block(64, 128), 3 * block(64, 128, 2)] \
    == [24704, 98816, 74496]
assert 2 * 4 * block(64, 128, 2) + 2 * 4 * block(256, 128, 2) \
    == 198656 + 395264 == 593920
assert [block(300, 1000), 4 * block(256, 512, 2)] == [1_301_000, 1_576_960]
assert 128 * (64 * 3 + 1) == 24704 and block(3, 4) == 32
# The LSTM cell of the corridor, forward and backward.
f, g = sig(4), tanh(2)
c = [f * g]
for _ in range(2):
    c.append(f * c[-1])
assert near([f, g, *c, f * tanh(c[2])], [.982, .964, .947, .930, .913, .710])
b3 = f * slope(tanh(c[2]))
assert near([tanh(c[2]), b3, b3 * f, b3 * f * f], [.7225, .4694, .4610, .4527], .002)
assert near([.9 * .6 - .02, .2 * .6 - .16, .8 * .6 - .04], [.52, -.04, .44])
# Memory lengths.
half = lambda f: log(2) / -log(f)
assert near([half(sig(b)) for b in (0, 1, 3, 5)], [1, 2.2, 14.3, 103], .02)
assert near([half(100 / 101), log(100), half(.99), 1 / (1 + 1 / 289)],
            [69.7, 4.6, 69, .99654])
assert near([log(.01) / log(x) for x in (.675, .9, .99)], [12, 44, 458], .03)
assert near([.675 ** 20, .675 ** 50, .9 ** 20, 1.1 ** 50],
            [3.9e-4, 3e-9, .12, 117], .05)
f50, f200 = 2 ** (-1 / 50), 2 ** (-1 / 200)
assert near([f50, log(f50 / (1 - f50)), log(f200 / (1 - f200))], [.9862, 4.27, 5.66])
assert near([sig(1) ** 100, .88 ** 100, 10 * (1 - .9 ** 10)],
            [2.5e-14, 3e-6, 6.51], .08)
assert near([.9 ** -100, .99 ** 100, 1 - 2000 / 50_000], [37_600, .37, .96], .02)
# Attention and costs.
soft = lambda s: np.exp(s) / np.exp(s).sum()
w = soft(np.array([4 * tanh(1.5), 4 * tanh(2.5), 4 * tanh(.5)]))
assert near([*w, w @ [1, 2, 0]], [.391, .542, .067, 1.476], .01)
w = soft(np.array([2., 0., 0.]))
assert near(w @ np.array([[1, 0], [0, 1], [1, 1]]), [.893, .213])
assert near([2 * 32768 * 1024, 2 * 32768 * 4096 * 2 / 2 ** 20], [67e6, 512])
# Beliefs.
gain = log(.85 / .15)
assert near([gain, 2 * gain, sig(2 * gain), log(99) / log(7 / 3)],
            [1.735, 3.469, .970, 5.42])
# Sensitivity to the eigenvalue: plain, normalized, and with respect to nu.
for lam, plain, normal in ((.9, 264, 27.7), (.99, 2.5e5, 2525), (.999, 2.5e8, 2.5e5)):
    k = np.arange(1, int(60 / (1 - lam)))
    series = np.sum(k ** 2 * lam ** (2 * (k - 1.0)))
    formula = (1 + lam ** 2) / (1 - lam ** 2) ** 3
    assert near([series, formula], [formula, plain], .012)
    assert near(1 / (1 - lam ** 2) ** 2, normal)
    assert near((lam * log(lam)) ** 2 / (1 - lam ** 2) ** 2, .25, .01)
# DEER by hand, exponential gating.
first = [h1, .9 * h1, .81 * h1]
line = tanh(.9 * first[1])
second = line + .9 * slope(line) * (h2 - first[1])
assert near([*first, second], [.7616, .6854, .6169, .4921], .001)
assert near((.2 + exp(2) * .8) / (1 + exp(2)), .728)
# Exercises and questions.
a = tanh(.5 * h1 - 1)
assert near([a, .5 * slope(a), slope(h1), .5 * slope(a) * slope(h1)],
            [-.551, .348, .42, .146])
assert near([40_000 * 16 * 1024 * 4 / 1e9, 400 * 16 * 1024 * 4 / 1e6], [2.62, 26.2])
d = [tanh(.45), .9 * tanh(.45), .81 * tanh(.45)]
assert near(d + [tanh(d[1]), tanh(.9 * tanh(d[1]))], [.422, .380, .342, .362, .315])
assert near([20 * 768, 1 + 2 * 63, 1e6 * 128 * 4 / 1e6, .5 ** 9],
            [15_360, 127, 512, .002], .03)
assert np.float32(2 ** 24) + np.float32(1) == np.float32(2 ** 24)
print("all small calculations of this chapter: passed")
```

## Interview questions with model answers

**"What is a recurrent network, in two sentences?"** It reads a sequence one element at a time and keeps a state of fixed size, $h_t=\phi(W_hh_{t-1}+W_xx_t+b)$, with the same weights at every step. The state is all that it knows about the past, so training means learning what to store.

**"Why do vanilla RNNs struggle with long-range dependencies?"** The gradient from step $T$ to step $k$ is a product of $T-k$ Jacobians $D_tW_h$. If their norms are below one, it vanishes exponentially. If the product grows along the visited path, it explodes. Clipping handles the explosion. Vanishing needs another structure or a better start, such as gates that begin open.

**"How does an LSTM help?"** Its cell state is updated by addition, $c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t$. So the direct path has the Jacobian $\mathrm{diag}(f_t)$, without a weight matrix and without the slope of a squashing function. With forget gates near one the gradient passes many steps. It mitigates the problem and does not remove it: the gates must first be learned, and the other paths still multiply.

**"LSTM versus GRU?"** The GRU couples forgetting and writing in one update gate and has neither a separate cell state nor an output gate. It has 25% fewer parameters at the same width. The quality is usually similar. An LSTM can count in its cell, up to the limits of the number format. A GRU state stays between $-1$ and $1$.

**"Why do Transformers train faster than RNNs although attention is quadratic?"** With teacher forcing all positions are calculated at once in large matrix products. A recurrent network must do $T$ dependent small steps, which leave a GPU mostly idle. More arithmetic in a better order wins.

**"Can you use a bidirectional RNN for text generation?"** Not directly. Its state at position $t$ contains information about later tokens, which are the targets. Use it as an encoder, not as a causal decoder.

**"What is exposure bias?"** Training conditions on true beginnings, generation on the model's own ones, which may contain mistakes. Errors can then pile up. How much they do depends on how well the model recovers, and this can be measured by comparing teacher-forced and free-running accuracy.

**"What does truncated BPTT lose?"** Nothing in the forward pass, because the state is carried on. The gradient loses all influence from before the border of the chunk. It is biased towards short dependencies, and more data does not remove a bias.

**"Which one line would you add to PyTorch's LSTM first?"** Set the forget bias, the second quarter of `bias_ih_l0`, to 1 or more, or use chrono initialization if the dependency length is known. PyTorch starts it near 0, which gives a half-life of one step.

**"When would you still choose a recurrent network in 2026?"** For endless streams with a fixed budget of memory and time per step, on small devices, for small data with short sequences as a baseline, as the memory of a reinforcement-learning agent, and as layers inside a hybrid model.

### Verify a bidirectional summary on padded sequences

*"Show me how you would test that your bidirectional encoder handles padding correctly."* Take two right-padded sequences with lengths three and two. The forward network ends each sequence at its last real position. The backward network starts there and ends at position one. So the complete summary consists of two halves from *different* places: the forward half at the last real position, the backward half at the first.

The test has two parts. With the same weights and without dropout, these halves must agree with the two final states that the packed run returns, and with a run on each sequence alone. Then change only the values at the padded positions. The packed result must stay exactly the same.

```python
import torch
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

bi_lengths = torch.tensor([3, 2])
bi_inputs = torch.tensor([[[1.], [2.], [3.]], [[4.], [5.], [99.]]])
bi_rnn = torch.nn.GRU(1, 2, batch_first=True, bidirectional=True)
packed = pack_padded_sequence(bi_inputs, bi_lengths, batch_first=True, enforce_sorted=False)
bi_output_packed, bi_terminal = bi_rnn(packed)
bi_output, _ = pad_packed_sequence(bi_output_packed, batch_first=True)
assert torch.allclose(bi_output[torch.arange(2), bi_lengths - 1, :2], bi_terminal[0])
assert torch.allclose(bi_output[:, 0, 2:], bi_terminal[1])
for row, length in enumerate(bi_lengths):
    _, alone = bi_rnn(bi_inputs[row:row+1, :length])
    assert torch.allclose(alone[:, 0], bi_terminal[:, row])
altered = bi_inputs.clone()
altered[1, 2, 0] = -1000
_, altered_terminal = bi_rnn(pack_padded_sequence(
    altered, bi_lengths, batch_first=True, enforce_sorted=False
))
assert torch.equal(bi_terminal, altered_terminal)
```

The PyTorch documentation points to the same trap: for a bidirectional LSTM, `h_n` is not the last element of `output`, because that element contains the final forward state and the *initial* backward state.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Recurrent networks are used less than before, but their gradient analysis is still a favourite topic, and the state-space models of Chapter 19 have made the questions current again.

**Q1 (math). "Derive the condition under which gradients explode or vanish in a vanilla RNN."** Write $h_t=\phi(a_t)$ with $a_t=Wh_{t-1}+Ux_t$. A gradient at step $T$ is carried back to step $t$ by the transposed product of the Jacobians $\mathrm{diag}(\phi'(a_s))W$ for $s=t+1,\ldots,T$.

For a *linear* network the product is $W^{T-t}$. Its size behaves in the long run like $\rho(W)^{T-t}$, with the spectral radius $\rho$. All gradients vanish in the end if and only if $\rho< 1$. If $\rho>1$, there are directions in which they grow.

With *tanh* the slopes are at most 1. The norm of the product is at most $\Vert W\Vert_2^{T-t}$. So $\Vert W\Vert_2< 1$ is sufficient for vanishing, and $\Vert W\Vert_2>1$ is necessary for exploding. Neither is the other way round: large weights can saturate the units and still give vanishing gradients. The spectral radius decides nothing here, as the matrix with rows $(2,-2)$ and $(2,-2)$ shows. Its eigenvalues are 0, and with the second unit saturated the Jacobian has the eigenvalue 2.

Numbers: over 100 steps a factor of $0.9$ gives $2.7\cdot10^{-5}$ and $1.1$ gives $1.4\cdot10^4$. Clipping handles explosion. Vanishing needs gates (Q2), or recurrences whose eigenvalues are held near the unit circle (Chapter 19).

*Follow-up: "Does the gradient of the weight matrix itself vanish?"* Usually not. It is a sum over all distances, and the short ones contribute normally. Only the share of the long distances is lost, so the norm of the weight gradient looks healthy.

**Q2 (depth). "Why does the LSTM help with vanishing gradients, and why is the forget-gate bias initialized to one?"** Along the cell path $c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t$, the gradient is multiplied by the forget gate and by nothing else. The network can hold this gate near one and carry information over long intervals, the constant error carousel. In addition there are indirect terms through the gates, which behave as in a plain network.

At the start with bias 0 the gate is $\sigma(0)=0.5$, and $k$ steps leave $0.5^k$. With bias 1 it is $0.73$. Jozefowicz et al. (2015) reported that this bias closes the gap between LSTM and GRU. In the program below, the gradient along 50 steps of a random LSTM has the norm $4.5\cdot10^{-12}$ with bias 0 and $1.6\cdot10^{-5}$ with bias 1, a factor of several million.

But be honest about the size: $0.73$ still means a half-life of 2.2 steps. For a dependency of length $u$ one needs $f\approx1-1/u$, so $b_f\approx\ln u$. In our corridor experiment with 50 steps the bias 1 never succeeded and the bias spread up to $\ln49$ always did. In a GRU the update gate plays the same role.

**Q3 (math). "How many parameters does an LSTM layer with input size $`x`$ and hidden size $`h`$ have? And a GRU?"** An LSTM has four blocks (input gate, forget gate, output gate, candidate). Each has an input matrix with $hx$ entries, a state matrix with $h^2$ and a bias with $h$. Together these are $4(hx+h^2+h)$. For $x=h=512$: $4(262{,}144+262{,}144+512)=2{,}099{,}200$. A GRU has three blocks, so three quarters of this, $1{,}574{,}400$.

PyTorch stores two bias vectors per block, so its counts are $4(hx+h^2+2h)=2{,}101{,}248$ and $3(hx+h^2+2h)=1{,}575{,}936$. The work per time step is about two FLOPs per weight. The throughput is limited by the sequential dependence and not by this number.

**Q4 (depth). "What is truncated backpropagation through time, and what does it bias?"** Full BPTT stores the activations of the whole sequence and goes back through all of it, so its memory grows linearly with the length. Truncated BPTT cuts a long sequence into chunks of $k$ steps. It carries the hidden state forward across the borders, detached from the graph, and goes backward only within each chunk. Memory and compute per update stay bounded, whatever the length of the stream.

The forward computation still sees the entire history through the carried state. The gradient ignores every dependency that crosses a border, so the network is not *taught* to store something for longer than $k$ steps, although it could represent it. The estimate is biased towards short dependencies. In the scalar case $h_t=wh_{t-1}+x_t$ the missing part is $\sum_{j>k}w^{j-1}h_{T-j}$, large exactly when the memory is long.

The choice of $k$ balances memory against the dependency length one wants to learn. The same question arises for streaming state-space models, for the cached segments of Transformer-XL (Chapter 21), and in reinforcement learning with recurrent policies.

*Follow-up: "Can such a network ever use information from before the window?"* Yes, if the state carries it by luck of the initialization. The output layer can learn to read it. We measured this: an LSTM that starts with long memories reached an accuracy of about 0.9 with a sign 20 steps back and $k=5$, a GRU stayed at chance.

**Q5 (depth). "Why did attention first appear in sequence-to-sequence RNNs?"** The first encoder-decoder models compressed the whole source into the final state of the encoder. Its size is fixed, so long sentences must lose something. Cho et al. (2014) found that the quality falls rapidly with the length. (Sutskever et al. reported no such difficulty with a large, deep LSTM and reversed sources, so the size of the effect depends on the model.) Bahdanau, Cho and Bengio (2015) let the decoder form at each step a weighted average of all encoder states, with weights from a small learned network that compares the decoder state with each encoder state.

This removed the bottleneck, shortened the path of the gradient, and gave soft alignments between source and target words. The Transformer then dropped the recurrence and kept attention. The point for the interview: attention was the answer to a specific problem, not a design from nowhere.

**Q6 (debugging). "You batch variable-length sequences with padding, and the model's predictions change when you add more padding. Why?"** The network runs through the padding, and the last position of the array holds a state after several meaningless steps. Take the state at each sequence's last real position, or use packed sequences.

If the network is bidirectional, this repair is not enough. The output at the last real position contains the forward state after the whole sequence, but the backward state after only *one* element. The complete backward summary is at the first position. Use the final states of both directions from the packed run, or combine these two positions. Then check the other places where padding can enter: pooling over time, the loss and its denominator, attention masks, and batch statistics.

**Q7 (depth). "Compare the inference cost of an RNN and a Transformer for generating a long sequence."** A recurrent layer of width $h$ keeps a state of fixed size. Each new token costs $O(h^2)$ operations and $O(h)$ memory, however long the text is. A Transformer layer of width $d$ compares the $t$-th token with all earlier ones, which costs $O(td)$ on top of its matrices. It keeps a cache of $O(td)$ numbers per layer (Chapter 44). For $n$ tokens the attention costs $O(n^2d)$ in total.

In return the Transformer trains in parallel and can look up every past token exactly. The recurrent network must compress the past, which limits exact recall. Linear attention and state-space models try to have parallel training and a constant state together, and hybrids add a few attention layers for recall (Chapter 19).

**Q8 (depth). "How do you apply dropout to an RNN without destroying its memory?"** A new mask on the recurrent connection at each step erases stored values: with 10% dropout, $0.9^{100}=2.7\cdot10^{-5}$ of them survive 100 steps. There are four ways out. Use dropout only on the connections between layers (Zaremba et al., 2014). Draw one mask per sequence and reuse it at every step (Gal and Ghahramani, 2016). Apply DropConnect once per sequence to the recurrent weight matrix (Merity et al., 2018, AWD-LSTM). Then the masked matrix is constant over time, and the fast cuDNN routine can still be used. Or let units keep their old value instead of setting them to zero (zoneout).

**Q9 (depth). "Why initialize recurrent weights orthogonally?"** All singular values of an orthogonal matrix are 1. In a linear recurrence it preserves lengths exactly, so the matrix causes neither vanishing nor explosion. With tanh the slopes still shrink the signal, but more slowly: in our measurement at the start of training, $3.6\cdot10^{-3}$ of the gradient was left after 49 steps, against $4.2\cdot10^{-13}$ with standard weights. The identity matrix with ReLU units (Le et al., 2015) is a related trick.

Unitary and orthogonal networks keep this property during training, for example by writing the matrix as a product of reflections or as the exponential of a skew-symmetric matrix. The price is that they cannot forget. State-space models choose eigenvalues close to the unit circle but inside it, which allows long memory *and* decay.

The next program checks the numbers of these answers. The first lines show the powers $\rho^{100}$, the last line that 1,000 orthogonal steps change a length only by rounding errors.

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

**Q10 (math). "How would you train an RNN online, without storing the sequence?"** Carry the sensitivity forward: $S_t=D_t(W_hS_{t-1}+\partial a_t/\partial\theta)$. Then $(\partial L_t/\partial h_t)S_t$ is the exact gradient at every moment. This is RTRL. For a dense network with $n$ units it costs $O(n^4)$ per step and $n^3$ numbers of memory.

Three ways to make it affordable. UORO keeps an unbiased estimate of rank one, at the cost of a forward pass but with large noise (a single estimate had a relative error of 3.5 in the laboratory). With element-wise recurrences the exact sensitivity is one number per parameter. Truncated BPTT is biased with little noise. The choice depends on whether long dependencies must be learned online.

**Q11 (depth). "Your RNN's gradients neither vanish nor explode, yet training of long memories is unstable. Explain."** This is the curse of memory. For $h_t=\lambda h_{t-1}+x_t$ with white inputs, the mean square of $\partial h_t/\partial\lambda$ is $(1+\lambda^2)/(1-\lambda^2)^3$. It explodes as $\lambda\to1$, although every product $\lambda^k$ is below one. The reason is that $\lambda$ is used at every step, and a long memory adds up all these uses. Units with long memories therefore sit in very steep regions of the loss, and one learning rate cannot suit all.

Normalize the inputs with $\sqrt{1-\lambda^2}$, which leaves $1/(1-\lambda^2)^2$, and train $\nu$ in $\lambda=\exp(-\exp(\nu))$, which leaves about $\frac14$. In the laboratory the value at $\lambda=0.999$ falls from $2.4\cdot10^8$ to $0.26$. These corrections need one recurrence per unit.

**Q12 (depth). "What is a Lyapunov exponent, and what does it say about RNN training?"** It is the average growth per step, on a logarithmic scale, of a small disturbance along the path of the states. Negative means that the network forgets its start and gradients vanish. Positive means chaos, and gradients explode. Random tanh networks cross from one to the other near gain $g=1$: the laboratory measures $-0.026$ at $0.9$ and $+0.055$ at $1.5$.

Long memory that can be trained needs directions with an exponent near zero. Orthogonal or identity starts and open gates provide them. A recent result adds a second use: networks with a negative exponent can be evaluated in parallel by Newton rounds, chaotic ones hardly (Gonzalez et al., 2025).

**Q13 (math). "Can a nonlinear RNN be trained in parallel over the sequence?"** Yes. Treat the whole path as the unknown of the equations $h_t-f(h_{t-1},x_t)=0$ and apply Newton's method. Each round linearizes $f$ around the present guess and solves a linear recurrence with a scan, in logarithmic depth. Round $i$ makes the first $i$ steps exact, so it ends after at most $T$ rounds. In practice the convergence is quadratic. Six rounds reached machine precision for 256 steps in the laboratory.

The costs are scans over full Jacobians, cubic in the width, which diagonal approximations avoid, and slow or unstable convergence for chaotic dynamics, which damping helps. ParaRNN used this route for models with 7 billion parameters.

**Q14 (depth). "minGRU trains like a Transformer and runs like an RNN. What did it give up?"** The dependence of the gates and the candidate on the state. With both calculated from $x_t$ alone, $h_t=(1-z_t)\odot h_{t-1}+z_t\odot\tilde h_t$ is linear in $h$, and a scan applies. But its factors lie in $(0,1)$, so a stored value can fade and never change its sign. One layer cannot track parity or the order of objects. A GRU with gates that see the state can. This is the parallelism trade-off. Layers that stay linear but allow negative factors, such as DeltaProduct, recover part of the ability.

**Q15 (breadth). "Are RNNs more or less expressive than Transformers?"** It depends on precision, depth and task. With unlimited precision recurrent networks are Turing complete (Siegelmann and Sontag, 1995). With finite precision they are finite automata, but a single nonlinear layer can implement *any* finite automaton, with one ReLU unit per pair of state and symbol. This includes following the order of five objects, which Transformers of fixed depth and logarithmic precision cannot do for all lengths if $\mathsf{TC}^0\ne\mathsf{NC}^1$, when they answer directly.

On the other hand a Transformer can retrieve any earlier token, because its cache grows with the input. A state of fixed size cannot copy arbitrarily long random strings. Neither wins everywhere: recurrent networks follow states, Transformers recall, and hybrids combine both.

**Q16 (design). "A policy must act on noisy partial observations at 100 Hz on a small robot. Stacked frames, GRU or Transformer?"** Begin with the length of the memory that the task needs. If the hidden quantity is a velocity, a stack of a few frames is enough and is the easiest to train. If something was seen seconds ago, that is hundreds of steps, and a stack is too short.

A GRU has a fixed cost per step and a state of some hundred numbers, which suits the time limit of 10 ms. A Transformer with a window of 500 steps can look up each past step directly and often trains more stably, but its cache and its cost per step are larger. I would measure both against a policy that is given the hidden state in simulation, as an upper bound. For training the GRU: feed the last actions as well, use sequences longer than the needed memory, burn-in or stored states when learning from replay, and start with gates that keep. Then test the memory directly: change the early observation and see whether the late action changes.

**Q17 (debugging). "The loss of your LSTM language model falls nicely in training, but the generated text is much worse than expected from the loss. The states are carried from batch to batch. Where do you look?"** Four places. *One:* does row $r$ of a batch really continue row $r$ of the last one? With shuffled chunks the carried state belongs to another text. *Two:* is the state reset or carried in the same way in evaluation and generation? *Three:* is the target shifted by exactly one position, and is there no backward direction that shows the target? A loss that is too good points here. *Four:* exposure bias. Compare the accuracy with true beginnings and with own ones, and look at the sampling temperature. The first three are bugs with quick tests. Overfit one short text and let the model recite it: with a correct program it can.

### Questions that candidates report

These come from PracHub, in our own words. We saw summaries of the pages, not the interviews.

**R1. "Compare a 1D convolution, a GRU and an LSTM for inputs of shape (32, 100, 64) with 128 units: parameters, parallelism, latency. Write the recurrence of a plain RNN and of the LSTM and explain the gradients. When would a dilated convolution win, when an LSTM? Then plan the experiments for 50,000 labelled sequences and a limit of 5 ms."** *(Reported: Microsoft, PracHub, 2025, in our wording.)*

The parameters first, with one bias per block. The convolution with kernel size 3 has $128\cdot(64\cdot3+1)=24{,}704$. A GRU block has $128\cdot(64+128)+128=24{,}704$, so the GRU has $74{,}112$ and the LSTM $98{,}816$. The batch size 32 and the length 100 do not appear. PyTorch would report $74{,}496$ and $99{,}328$ because of its second bias.

The gradients: as in Q1 and Q2.

Parallelism: the convolution calculates all 100 positions at once. The recurrent layers need 100 dependent steps. With *streaming* data it is different. The recurrent layer needs one cheap step per new sample, and the convolution a small buffer of past inputs.

A dilated convolution is a good choice when the needed context is known and bounded. With kernel 3 and dilations $1,2,4,\ldots,32$, six layers see $1+2\cdot63=127$ steps, more than the 100 here. An LSTM is preferable to a plain recurrent network whenever something must be held over more than some ten steps, and preferable to the convolution when the length of the memory depends on the content.

The experiment: fix a split by person or device, not by window, so that parts of one recording do not appear on both sides. Baselines: averaged features with a linear model, then the convolution. Give each model the same number of tuning runs and about the same number of parameters, with three to five seeds. Regularize with dropout between layers and weight decay. Augment with small shifts and noise only if the labels allow it. Stop early on the validation metric. Measure the latency at the 99th percentile on the target machine with batch size 1, and discard whatever exceeds 5 ms before comparing the quality. Report the main metric with intervals, and open the test set once.

**R2. "How does an LSTM differ from a vanilla RNN, and why might an LSTM beat a Transformer on some task?"** *(Reported: Amazon, PracHub, 2025, in our wording.)*

The LSTM has a second state that is changed by adding, and three gates that decide what is kept, written and shown. So memory and output are separated, and the direct gradient path is a product of forget gates.

Reasons why it can beat a Transformer: few data, because the recurrence already contains the assumption that order and recency matter, while a Transformer must learn this. Streaming with a small fixed state. Tasks that follow a state step by step or count. Very long inputs with a small memory budget. But this is a hypothesis to be tested on the task, with equal tuning for both. On large text data Transformers, and hybrids with linear recurrences, are the standard.

**R3. "When would you pick a convolutional network over a recurrent one for sequence data?"** *(Reported as a typical question: Samsung Electronics guide, PracHub, 2026, in our wording.)*

When the useful patterns are local, the context is bounded, and training speed matters. A convolution trains in parallel, has a short gradient path (the number of layers, not of time steps), and treats every position alike. I would choose the recurrent network when the memory must be longer than any window I can afford, or when the device receives one sample at a time and has little memory. The cost of the two possible errors and the simplest baseline come before this choice.

**R4. "A stream of network events: argue for and against a Transformer, a CNN and an RNN."** *(Reported as a practice prompt: A10 Networks guide, PracHub, 2026, in our wording.)*

Begin with the constraints. How many events per second and per connection, how fast must the answer come, and how long may an attack be spread out? A recurrent state per connection is small and is updated by one event at a time. With a million open connections and 128 numbers of 4 bytes each, this is 512 MB. A Transformer that keeps the last 200 events for each connection needs hundreds of times more. A convolution finds short patterns, such as a burst, quickly and cheaply. It misses an attack that sends one packet per minute. The Transformer is best at finding a connection between two distant events and can be used in a second stage, for the few connections that the first stage finds suspicious. Say what would change your mind: measured recall for slow attacks at a fixed number of false alarms per day.

## Exercises

The exercises begin with small calculations, continue with derivations and debugging, and end with design questions. Each has a complete solution.

**Exercise 15.1.** Count the parameters of a single-layer LSTM with input size 256 and hidden size 512, and of a GRU of the same sizes (PyTorch layout with two bias vectors per gate).

*Solution.* One block has $512\cdot256+512\cdot512+2\cdot512=131{,}072+262{,}144+1{,}024=394{,}240$ parameters. The LSTM has four blocks, $1{,}576{,}960$. The GRU has three, $1{,}182{,}720$.

**Exercise 15.2.** A linear RNN $h_t=Wh_{t-1}$ has $W=\mathrm{diag}(0.9,1.1)$. By what factor does the gradient of each component shrink or grow over 50 steps?

*Solution.* $0.9^{50}\approx0.0052$ and $1.1^{50}\approx117$. One direction vanishes, the other explodes.

**Exercise 15.3.** Show that with the forget gate fixed at 1 and the input gate at 0, the LSTM cell state is constant and its gradient passes through unchanged.

*Solution.* $c_t=1\odot c_{t-1}+0\odot\tilde c_t=c_{t-1}$. The Jacobian along the direct path is $\mathrm{diag}(1,\ldots,1)=I$. Because the gates are *fixed* here, there is no other path from $c_{t-1}$ to $c_t$, so this is the whole derivative.

**Exercise 15.4.** You train a sentiment classifier on padded batches and use `output[:, -1]` as the sequence representation. Accuracy is much worse on short reviews. Why?

*Solution.* For short sequences the last position is padding. The representation is the state after many padding steps, which wash out the content of the review. Use the state at each sequence's true end, or pack the sequences.

**Exercise 15.5.** Compare per-token inference memory for an LSTM with hidden size 4,096 and a Transformer layer with width 4,096 at context length 32,768, both in 16-bit precision.

*Solution.* The LSTM keeps $h$ and $c$: $2\cdot4096$ numbers of 2 bytes, which is 16 KiB per layer. The Transformer layer stores keys and values for all positions: $2\cdot32768\cdot4096\cdot2$ bytes $=512$ MiB per layer and sequence. (Grouped-query attention needs less, Chapter 18.)

**Exercise 15.6.** Show that $`\mathbb{E}[(\mathrm{d}_\lambda h_t)^2]=(1+\lambda^2)/(1-\lambda^2)^3`$ for $h_t=\lambda h_{t-1}+x_t$ with white unit-variance input. Here $`\mathrm{d}_\lambda h_t`$ is the derivative of $h_t$ with respect to $\lambda$.

*Solution.* $`\mathrm{d}_\lambda h_t=\sum_{k\ge1}k\lambda^{k-1}x_{t-k}`$. The inputs are independent with mean 0 and variance 1, so only squares survive, and the second moment is $\sum_{k\ge1}k^2\rho^{k-1}$ with $\rho=\lambda^2$. From $\sum_{k\ge1}k\rho^{k}=\rho/(1-\rho)^2$, one more derivative gives $\sum_{k\ge1}k^2\rho^{k-1}=(1+\rho)/(1-\rho)^3$. Insert $\rho=\lambda^2$.

**Exercise 15.7.** RTRL for a dense RNN with 256 units: how many sensitivity entries are stored and how many multiply-adds does one update take, roughly?

*Solution.* With $P\approx n^2=65{,}536$ recurrent weights, $S_t$ has $nP\approx1.7\times10^7$ entries. The product $W_hS_{t-1}$ costs $n\cdot nP\approx4.3\times10^9$ multiply-adds per step, against $n^2\approx6.6\times10^4$ for the forward step.

**Exercise 15.8.** Prove that DEER's $i$-th iterate is exact at steps $1,\ldots,i$.

*Solution.* By induction. Step 1 depends only on $h_0$, which is known. The straight line that touches $f(\cdot,x_1)$ at $h_0$ is evaluated at $h_0$ itself, where it is exact. So step 1 is right after one round. Now let the steps $1,\ldots,i-1$ be exact after round $i-1$. In round $i$ they stay exact, by the same argument. For step $i$, the straight line is taken at the exact $h_{i-1}$ and evaluated at the exact $h_{i-1}$, so it returns $f(h_{i-1},x_i)$ exactly.

**Exercise 15.9.** A diagonal unit has $\lambda=\exp(-\exp(\nu))$. Find $\mathrm{d}\lambda/\mathrm{d}\nu$ and its behaviour as $\lambda\to1$.

*Solution.* $\mathrm{d}\lambda/\mathrm{d}\nu=-\exp(\nu)\lambda=\lambda\ln\lambda$. For $\lambda=1-\epsilon$ this is about $-\epsilon$, so it tends to zero like $-(1-\lambda)$. Equal steps in $\nu$ move $\lambda$ less and less near 1, which compensates the growing sensitivity.

**Exercise 15.10.** Run the cell $h_t=\tanh(0.5h_{t-1}+x_t)$ with $h_0=0$ on the inputs $1$ and $-1$.

*Solution.* $h_1=\tanh(1)=0.762$. $h_2=\tanh(0.381-1)=\tanh(-0.619)=-0.551$.

**Exercise 15.11.** For the cell of the last exercise and the loss $L=h_2$, find $\partial L/\partial x_1$.

*Solution.* $\partial h_2/\partial h_1=0.5\cdot(1-0.551^2)=0.5\cdot0.697=0.348$ and $\partial h_1/\partial x_1=1-0.762^2=0.420$. The product is $0.146$.

**Exercise 15.12.** A forget gate is constant at $0.99$. After how many steps is less than 1% of a stored value left? What is the half-life?

*Solution.* $0.99^k< 0.01$ needs $k>\ln0.01/\ln0.99=458.2$, so 459 steps. The half-life is $\ln2/(-\ln0.99)=69$ steps.

**Exercise 15.13.** Which forget bias gives a half-life of 200 steps?

*Solution.* $f=2^{-1/200}=0.99654$. The bias is $\ln\frac{f}{1-f}=\ln288=5.66$. The rule "half-life about $0.69u$ with $b_f=\ln u$" gives $u=289$ and $\ln289=5.67$, nearly the same.

**Exercise 15.14.** A GRU unit in the convention of this book has the update-gate values $0.1$, $0.1$, $0.9$ at three steps. Which share of the state before these steps is left along the direct path? What would the same numbers mean in PyTorch's convention?

*Solution.* The factors are $1-z$, so $0.9\cdot0.9\cdot0.1=0.081$. In PyTorch's convention $z$ itself is the kept share: $0.1\cdot0.1\cdot0.9=0.009$.

**Exercise 15.15.** The sequences of a batch have the lengths 4, 4, 2 and 1. Write down the number of active sequences at each step in the packed form. How much of the padded array is wasted?

*Solution.* Step 1: 4, step 2: 3, step 3: 2, step 4: 2. Together 11 real elements. The padded array has $4\cdot4=16$ positions, so 5 of 16, or 31%, are padding.

**Exercise 15.16.** Give a matrix with $\rho(W)=0$ and $\Vert W\Vert_2=10$. What happens to gradients in the linear network $h_t=Wh_{t-1}$?

*Solution.* Take the matrix with the single nonzero entry 10 in row 1, column 2. Its square is zero, so both eigenvalues are 0, and it maps the vector $(0,1)$ to $(10,0)$. Going back, a gradient $(1,0)$ becomes $(0,10)$ after one step, ten times as long, and 0 after two steps.

**Exercise 15.17.** Prove that in an Elman network with tanh and $\Vert W_h\Vert_2< 1$, two different starting states lead to the same state in the end if the inputs are equal.

*Solution.* Let $h$ and $h'$ be two states before the same input. The function tanh never increases distances, because its slope is at most 1: $|\tanh a-\tanh a'|\le|a-a'|$. So $`\Vert h_{\text{new}}-h'_{\text{new}}\Vert\le\Vert W_h(h-h')\Vert\le\Vert W_h\Vert_2\Vert h-h'\Vert`$. After $k$ steps the distance is at most $\Vert W_h\Vert_2^k$ times the first one, which goes to 0. The network forgets its start. This proves the echo-state property under this condition, and the same factor bounds the gradient.

**Exercise 15.18.** For which $w>0$ can the cell $h_t=\tanh(wh_{t-1})$ store one bit forever?

*Solution.* We need a resting value $h\ne0$ with $h=\tanh(wh)$. The curve $\tanh(wh)$ starts at 0 with slope $w$ and bends downwards for positive $h$. If $w\le1$, it lies below the line $h$ for all $h>0$, so 0 is the only resting value. If $w>1$, it starts above the line and must cross it, because it stays below 1. So there is a resting value $h^\ast>0$ and, by symmetry, $-h^\ast$. The cell stores the sign of its start for every $w>1$.

**Exercise 15.19.** Show that at the resting value $h^\ast>0$ of the last exercise the gradient factor per step is below 1.

*Solution.* The curve $\tanh(wh)$ crosses the line $h$ from above to below at $h^\ast$, so its slope there, $w(1-h^{\ast2})$, is at most 1. It cannot be equal to 1: the curve is strictly concave for $h>0$ and passes through 0. A strictly concave function lies strictly below its tangent. If the tangent at $h^\ast$ were the line $h$ itself, the curve would be below 0 at $h=0$, but it is equal to 0. So the factor is below 1, and the gradient through a stored bit vanishes.

**Exercise 15.20.** The gradient of all parameters has the norm 8, the threshold is 2 and the learning rate $0.1$. How long is the step of gradient descent? How long would it be with norm 80? What does this say?

*Solution.* Clipped to norm 2, the step has length $0.2$ in both cases. When clipping is active, the length of the gradient carries no information any more, only its direction.

**Exercise 15.21.** Take $h_t=wh_{t-1}+x_t$ with $w=0.5$, $h_0=0$ and $x=(4,0,0)$. Compute $dh_3/dw$ with full BPTT and with truncation at $k=1$ and $k=2$.

*Solution.* The states are $h_1=4$, $h_2=2$, $h_3=1$. The formula $\sum_jw^{j-1}h_{3-j}$ has the terms $h_2=2$, $0.5h_1=2$ and $0.25h_0=0$. So $k=1$ gives 2, $k=2$ gives 4, and full BPTT gives 4. Check: $h_3=4w^2$ has the derivative $8w=4$. The truncation $k=2$ loses nothing here only because $h_0=0$.

**Exercise 15.22.** Storing all states of a sequence with 40,000 steps, a batch of 16 and 1,024 units in 32 bits takes how much memory? How much with checkpoints every 200 steps?

*Solution.* All: $40{,}000\cdot16\cdot1024\cdot4$ bytes $=2.62$ GB. With checkpoints: 200 stored states plus one segment of 200 states, 400 instead of 40,000, so $26.2$ MB, for about one additional forward pass. (Only the states of a plain RNN are counted. An LSTM stores its gates as well.)

**Exercise 15.23.** Someone reports: "Our bidirectional LSTM language model reaches a perplexity of 1.3 for the next word." What do you suspect, and how do you test it?

*Solution.* The backward direction has read the next word. The number is a leak and not a quality. Test: change the word at position $t+1$ and look at the prediction for it, made at position $t$. In a causal model it cannot change.

**Exercise 15.24.** Data contain the sequences AB and BA with probability $\frac12$ each. A model is trained with scheduled sampling, and its own first letter is used with probability $0.4$. Which probability does it give to B after A? How often does it generate the impossible sequence AA?

*Solution.* $1-0.4/2=0.8$. It begins with A half of the time and then writes A with probability $0.2$. So AA appears with probability $0.1$, and by symmetry BB as well: 20% of all outputs are impossible.

**Exercise 15.25.** Additive attention has the scores $2$, $0$ and $0$ for encoder states $(1,0)$, $(0,1)$ and $(1,1)$. Compute the context.

*Solution.* $e^2=7.389$, and the sum is $9.389$. The weights are $0.787$, $0.107$ and $0.107$. The context is $0.787(1,0)+0.107(0,1)+0.107(1,1)=(0.893,0.213)$.

**Exercise 15.26.** At which sequence length does the quadratic part of self-attention cost ten times as much as its matrices, for width 768? Use $8Td^2$ and $4T^2d$.

*Solution.* $4T^2d=10\cdot8Td^2$ gives $T=20d=15{,}360$.

**Exercise 15.27.** A tiger never moves, and each report is right with probability $0.7$. How many more reports "left" than "right" are needed until the belief in "left" exceeds $0.99$?

*Solution.* Each report changes the log-odds by $\ln(0.7/0.3)=0.847$. The belief $0.99$ has the log-odds $\ln99=4.595$. So $4.595/0.847=5.42$, and 6 reports more are needed.

**Exercise 15.28.** Write the recurrent update of the last exercise as a linear RNN, and say which part must become nonlinear if the tiger can move.

*Solution.* $h_t=1\cdot h_{t-1}+0.847\thinspace x_t$ with $x_t=\pm1$ and the output $\sigma(h_t)$. If the tiger moves with probability $m$, the belief $b=\sigma(h)$ becomes $b(1-m)+(1-b)m$ before each report. In log-odds this is $h\mapsto\ln\frac{\sigma(h)(1-m)+(1-\sigma(h))m}{\sigma(h)m+(1-\sigma(h))(1-m)}$, which flattens for large $|h|$: the belief can never exceed $1-m$ before the report. The recurrence itself is now nonlinear.

**Exercise 15.29.** Construct a ReLU network that remembers whether the symbol $a$ has *ever* occurred.

*Solution.* Let $s$ be 1 if $a$ has occurred and 0 otherwise. The update is $s\leftarrow\min(1,s+x_t)$ with $x_t=1$ for $a$ and 0 for every other symbol. The minimum is made of two ReLU units: $u=\mathrm{ReLU}(s+x)$ and $v=\mathrm{ReLU}(s+x-1)$ with $s=u-v$ from the step before. For $s+x=0,1,2$ the difference $u-v$ is $0,1,1$.

**Exercise 15.30.** One round of DEER on $f(h,x)=\tanh(0.9h+x)$ starts from zeros, with the inputs $(0,0,0)$ and $h_0=0.5$. Compute the first iterate and compare it with the true path.

*Solution.* Step 1 is linearized at the known $h_0$, so it is exact: $\tanh(0.45)=0.422$. Steps 2 and 3 use the line $0.9h$: $0.380$ and $0.342$. The true values are $\tanh(0.380)=0.362$ and $\tanh(0.326)=0.315$. The straight line overestimates, because tanh bends downwards for positive values.

**Exercise 15.31.** Show that UORO's estimate is unbiased for the first step, $S_0=0$, with two units and one parameter whose direct effect is $G=(2,-1)^\top$. List all cases.

*Solution.* With $u_0=0$, $v_0=0$ we have $u_1v_1^\top=\nu(\nu^\top G)$. For $\nu=(1,1)$ and $(-1,-1)$: $\nu^\top G=\pm1$, and the product is $(1,1)$. For $\nu=(1,-1)$ and $(-1,1)$: $\nu^\top G=\pm3$, and the product is $(3,-3)$. The mean is $(2,-1)=G$.

**Exercise 15.32.** In a sLSTM the forget gate is 1 and the input gate is $e^{\tilde i}$. Show that the shown value $c_t/n_t$ is a weighted average of all candidates, and name the function that gives the weights.

*Solution.* With $f=1$ and zero start, $c_t=\sum_je^{\tilde i_j}z_j$ and $n_t=\sum_je^{\tilde i_j}$. The quotient is $\sum_j\alpha_jz_j$ with $\alpha_j=e^{\tilde i_j}/\sum_le^{\tilde i_l}$, a softmax over the past. The weights are positive and add up to 1. It is attention with a score that depends on the input at $j$ and the state before it, but not on the present query.

**Exercise 15.33.** A colleague says: "I measured the total gradient norm of the recurrent matrix over the training. It is stable around 0.5, so we have no vanishing gradient." Reply.

*Solution.* The gradient of $W_h$ is a sum over all distances. The short distances dominate it and keep the norm healthy, whatever happens to the long ones. Measure by distance: take a loss at one step $T$ only, compute its gradient with respect to $h_{T-k}$ or $x_{T-k}$ for several $k$, and plot the norms on a logarithmic scale.

**Exercise 15.34.** Design an experiment that shows whether a trained LSTM policy uses its memory of the first observation, or a clue that it leaves in the world, for example the side of the corridor on which the robot walks.

*Solution.* Break the two routes separately. *Memory:* in the middle of the corridor replace the state by the state from an episode with the other sign, and leave the robot where it is. If the turn follows the replaced state, the memory is used. *World:* leave the state, and move the robot to the other side of the corridor. If the turn follows the side, the policy has stored the sign in the world. Use many episodes, and as a control replace the state by one from an episode with the *same* sign, which should change nothing. The two effects can both be present.

**Exercise 15.35.** You have 1000 updates and a dependency of 200 steps. A GRU does not learn it. Plan the next hour.

*Solution.* First ten minutes: check that the window of BPTT covers 200 steps, that a task with 10 steps is learned (so the program is right), and measure the gradient by distance. Then change one thing at a time, with three seeds each: update-gate bias towards keeping, spread over the scales up to 200; training lengths mixed from 10 to 200; both. In our experiment the spread bias alone was enough for the LSTM, and mixed lengths alone were enough for the GRU, in nearly all runs. If neither works here, look at the size of the state and the learning rate next. Write down the failures too, because a method that works in one of three seeds is not a solution.

## Fundamentals and follow-up

### Recurrent state and sensitivity

**Fundamentals.** Let $h_0=0$ and $h_t=0.5h_{t-1}+x_t$. Compute $h_2$ for $x_1=2$ and $x_2=1$.

**Follow-up.** For the same recurrence, find how $h_T$ changes when $x_1$ increases by $\delta$, with later inputs held fixed.

### Worked solutions

**Fundamentals.** The first state is $0.5\cdot0+2=2$. The second is $0.5\cdot2+1=2$. Of the first input, half is left at the second step, and the new input adds 1.

**Follow-up.** Run the recurrence twice, once with $x_1$ and once with $x_1+\delta$, and look at the difference of the two states. After step one it is $\delta$. At every later step the new inputs are equal and cancel in the difference, so the difference is only multiplied by $0.5$. After $T-1$ such steps it is $0.5^{T-1}\delta$. The derivative with respect to the first input is therefore $0.5^{T-1}$. For $T=10$ this is $0.002$.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Deep Learning (Fall 2026)](source:C02). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

*Dive into Deep Learning*, chapters on recurrent networks and modern RNNs ([B02](source:B02)), implements the basic models with code. *Understanding Deep Learning* ([B01](source:B01)) and the MIT 6.7960 lectures ([B03](source:B03)) discuss sequence modelling in the context of Transformers.

**What was read for this edition.** Links to arXiv lead to the abstract. Each abstract was compared in December 2026 with the sentences of this chapter that use it, unless stated otherwise. The experiments of the papers were not repeated, and their numbers come from the authors.

**Gradients and cells.** Razvan Pascanu, Tomas Mikolov and Yoshua Bengio, ["On the difficulty of training recurrent neural networks"](https://arxiv.org/abs/1211.5063) (2013): abstract and the part on the conditions. Kyunghyun Cho et al., ["Learning phrase representations using RNN encoder-decoder"](https://arxiv.org/abs/1406.1078) (2014), the source of the GRU. Junyoung Chung et al., ["Empirical evaluation of gated recurrent neural networks"](https://arxiv.org/abs/1412.3555) (2014). Klaus Greff et al., ["LSTM: a search space odyssey"](https://arxiv.org/abs/1503.04069) (2017). Rafal Jozefowicz, Wojciech Zaremba and Ilya Sutskever, ["An empirical exploration of recurrent network architectures"](https://proceedings.mlr.press/v37/jozefowicz15.html) (2015): abstract, through a tool that summarizes pages. Corentin Tallec and Yann Ollivier, ["Can recurrent neural networks warp time?"](https://arxiv.org/abs/1804.11188) (2018): abstract and the formulas of the chrono initialization. Zeyu Fan, Alexandru-Dragos Manolache and Jan van Gemert, ["The RNN homunculus"](https://arxiv.org/abs/2610.14279) (October 2026): abstract and introduction. Urvashi Khandelwal et al., ["Sharp nearby, fuzzy far away"](https://arxiv.org/abs/1805.04623) (2018). Known only from search extracts: Sepp Hochreiter and Jürgen Schmidhuber, "Long short-term memory" (1997); Felix Gers, Jürgen Schmidhuber and Fred Cummins, "Learning to forget" (2000); Yoshua Bengio, Patrice Simard and Paolo Frasconi, "Learning long-term dependencies with gradient descent is difficult" (1994). Named as the standard reference and not opened: Jeffrey Elman, "Finding structure in time" (1990). The equations and the order of the blocks were taken from the PyTorch 2.16 documentation of [LSTM](https://docs.pytorch.org/docs/2.16/generated/torch.nn.LSTM.html) and [GRU](https://docs.pytorch.org/docs/2.16/generated/torch.nn.GRU.html). The programs were run with PyTorch 2.8.

**Starting values, dropout, normalization.** Quoc Le, Navdeep Jaitly and Geoffrey Hinton, ["A simple way to initialize recurrent networks of rectified linear units"](https://arxiv.org/abs/1504.00941) (2015). Martin Arjovsky, Amar Shah and Yoshua Bengio, ["Unitary evolution recurrent neural networks"](https://arxiv.org/abs/1511.06464) (2016). Eugene Vorontsov et al., ["On orthogonality and learning recurrent networks with long term dependencies"](https://arxiv.org/abs/1702.00071) (2017). Wojciech Zaremba, Ilya Sutskever and Oriol Vinyals, ["Recurrent neural network regularization"](https://arxiv.org/abs/1409.2329) (2014). Yarin Gal and Zoubin Ghahramani, ["A theoretically grounded application of dropout in recurrent neural networks"](https://arxiv.org/abs/1512.05287) (2016). Stephen Merity, Nitish Shirish Keskar and Richard Socher, ["Regularizing and optimizing LSTM language models"](https://arxiv.org/abs/1708.02182) (2018). David Krueger et al., ["Zoneout"](https://arxiv.org/abs/1606.01305) (2017). Jimmy Lei Ba, Jamie Ryan Kiros and Geoffrey Hinton, ["Layer normalization"](https://arxiv.org/abs/1607.06450) (2016).

**Sequence to sequence.** Ilya Sutskever, Oriol Vinyals and Quoc Le, ["Sequence to sequence learning with neural networks"](https://arxiv.org/abs/1409.3215) (2014). Kyunghyun Cho et al., ["On the properties of neural machine translation"](https://arxiv.org/abs/1409.1259) (2014), on the loss of quality with length. Dzmitry Bahdanau, Kyunghyun Cho and Yoshua Bengio, ["Neural machine translation by jointly learning to align and translate"](https://arxiv.org/abs/1409.0473) (2015). Minh-Thang Luong, Hieu Pham and Christopher Manning, ["Effective approaches to attention-based neural machine translation"](https://arxiv.org/abs/1508.04025) (2015). The abstracts do not contain the formulas of the scores. On generation: Samy Bengio et al., ["Scheduled sampling"](https://arxiv.org/abs/1506.03099) (2015); Ferenc Huszár, ["How (not) to train your generative model"](https://arxiv.org/abs/1511.05101) (2015); Marc'Aurelio Ranzato et al., ["Sequence level training with recurrent neural networks"](https://arxiv.org/abs/1511.06732) (2015); Tianxing He et al., ["Exposure bias versus self-recovery"](https://arxiv.org/abs/1905.10617) (first version 2019).

**Memory in reinforcement learning.** Matthew Hausknecht and Peter Stone, ["Deep recurrent Q-learning for partially observable MDPs"](https://arxiv.org/abs/1507.06527) (2015). Tianwei Ni, Benjamin Eysenbach and Ruslan Salakhutdinov, ["Recurrent model-free RL can be a strong baseline for many POMDPs"](https://arxiv.org/abs/2110.05038) (2022). Tianwei Ni et al., ["When do Transformers shine in RL?"](https://arxiv.org/abs/2307.03864) (2023). Yan Duan et al., ["RL²"](https://arxiv.org/abs/1611.02779) (2016). Steven Kapturowski et al., ["Recurrent experience replay in distributed reinforcement learning"](https://iclr.cc/virtual/2019/poster/648) (2019): abstract through a summarizing tool. The description of burn-in comes from a search extract.

**Learning without the whole past, and chaos.** Corentin Tallec and Yann Ollivier, ["Unbiased online recurrent optimization"](https://arxiv.org/abs/1702.05043) and ["Unbiasing truncated backpropagation through time"](https://arxiv.org/abs/1705.08209) (both 2017). Nicolas Zucchet et al., ["Online learning of long-range dependencies"](https://arxiv.org/abs/2305.15947) (2023). Nicolas Zucchet and Antonio Orvieto, ["Recurrent neural networks: vanishing and exploding gradients are not the end of the story"](https://arxiv.org/abs/2405.21064) (2024). Not opened for this edition: Ronald Williams and David Zipser, "A learning algorithm for continually running fully recurrent neural networks" (1989); Haim Sompolinsky, Andrea Crisanti and Hans-Jürgen Sommers, "Chaos in random neural networks" (1988); Herbert Jaeger on echo-state networks (2001).

**New recurrences and parallel evaluation.** Antonio Orvieto et al., ["Resurrecting recurrent neural networks for long sequences"](https://arxiv.org/abs/2303.06349) (2023). Yi Heng Lim et al., ["Parallelizing non-linear sequential models over the sequence length"](https://arxiv.org/abs/2309.12252) (2024). Xavier Gonzalez et al., ["Towards scalable and stable parallelization of nonlinear RNNs"](https://arxiv.org/abs/2407.19115) (2024) and ["Predictability enables parallelization of nonlinear state space models"](https://arxiv.org/abs/2508.16817) (2025). Federico Danieli et al., ["ParaRNN"](https://arxiv.org/abs/2510.21450) (2025). Leo Feng et al., ["Were RNNs all we needed?"](https://arxiv.org/abs/2410.01201) (2024): abstract and the equations. Maximilian Beck et al., ["xLSTM"](https://arxiv.org/abs/2405.04517) (2024): abstract and the equations of the sLSTM; and ["xLSTM 7B"](https://arxiv.org/abs/2503.13427) (2025). Bo Peng et al., ["RWKV"](https://arxiv.org/abs/2305.13048) (2023) and ["RWKV-7 Goose"](https://arxiv.org/abs/2503.14456) (2025). Mayank Mishra et al., ["M²RNN"](https://arxiv.org/abs/2603.14360) (2026). Akarsh Kumar and Phillip Isola, ["Pretraining recurrent networks without recurrence"](https://arxiv.org/abs/2606.06479) (2026).

**What can be computed.** Gail Weiss, Yoav Goldberg and Eran Yahav, ["On the practical computational power of finite precision RNNs for language recognition"](https://arxiv.org/abs/1805.04908) (2018): abstract and the experiments on counting. William Merrill and Ashish Sabharwal, ["The parallelism tradeoff"](https://arxiv.org/abs/2207.00729) (2023). William Merrill et al., ["Why are linear RNNs more parallelizable?"](https://arxiv.org/abs/2603.03612) (2026). Not opened: Hava Siegelmann and Eduardo Sontag, "On the computational power of neural nets" (1995).

The questions marked as reported come from PracHub: [comparison of CNN, RNN and LSTM](https://prachub.com/interview-questions/compare-cnn-rnn-and-lstm-rigorously) (Microsoft, 2025), [deep learning and Transformer concepts](https://prachub.com/interview-questions/explain-deep-learning-and-transformer-concepts) (Amazon, 2025), and two preparation guides, [Samsung Electronics](https://prachub.com/interview-guide/samsung-electronics-machine-learning-engineer-interview-questions-guide-2026) and [A10 Networks](https://prachub.com/interview-guide/a10-networks-machine-learning-engineer-interview-questions-guide-2026) (2026). We saw them as summaries of the pages. The wording and the answers are ours. Whether these questions were really asked at these companies was not verified.
