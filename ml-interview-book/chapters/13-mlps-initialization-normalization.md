# MLPs, initialization, normalization, and invariance

A multilayer perceptron (MLP) alternates linear combinations with nonlinear functions. The nonlinear functions are what let it represent more than a single linear layer. You’ll find small MLPs inside Transformer blocks, image classifiers and graph networks. In each case, the same practical questions come up. How should the layers begin training? What happens to a signal as it passes through many layers? Which quantities should a layer normalize? We’ll work from a small network to those questions, then use the same calculations to reason about deep and wide models.

## The multilayer perceptron

### Definition

A fully connected layer maps $h\in\mathbb{R}^{d_{\text{in}}}$ to $\phi(Wh+b)\in\mathbb{R}^{d_{\text{out}}}$, with weights $W\in\mathbb{R}^{d_{\text{out}}\times d_{\text{in}}}$, bias $b$, and an elementwise nonlinearity $\phi$. An MLP of depth $L$ composes such layers:

```math
h_0=x,\qquad h_l=\phi(W_lh_{l-1}+b_l)\ \ (l=1,\ldots,L-1),\qquad f(x)=W_Lh_{L-1}+b_L.
```

The final layer is usually affine, followed by an output transformation chosen to match the target's likelihood (Chapter 7): identity for regression, sigmoid for binary or multi-label classification, softmax for single-label multiclass classification. Without nonlinearities, the composition collapses to one affine map. For two layers, $W_2(W_1x+b_1)+b_2=(W_2W_1)x+(W_2b_1+b_2)$, which is a single layer with weight matrix $W_2W_1$ and bias $W_2b_1+b_2$. Repeating the argument covers any depth. Stacking linear layers adds parameters but no new functions.

### A forward and backward pass by hand

Training needs the derivative of the loss with respect to every weight. The smallest network that shows every step has two inputs, two ReLU hidden units, one linear output and the squared loss $L=\frac12(f-y)^2$. Take

```math
x=\begin{pmatrix}1\\2\end{pmatrix},\quad W_1=\begin{pmatrix}1&-1\\0.5&0.5\end{pmatrix},\quad b_1=\begin{pmatrix}0\\-1\end{pmatrix},\quad w_2=\begin{pmatrix}2&-1\end{pmatrix},\quad b_2=0,\quad y=1.
```

**Forward.** The pre-activations are $z=W_1x+b_1=(1-2+0, 0.5+1-1)=(-1,0.5)$. ReLU keeps the positive one, so $h=(0,0.5)$. The output is $f=w_2h+b_2=2\cdot0-1\cdot0.5=-0.5$, and the loss is $\frac12(-0.5-1)^2=1.125$.

**Backward.** Work from the loss toward the input, multiplying by one local derivative at each step; this is the chain rule. The loss derivative at the output is $\partial L/\partial f=f-y=-1.5$. The output layer computes $f=w_2h+b_2$, so $\partial L/\partial w_2=(f-y)h^\top=(0,-0.75)$ and $\partial L/\partial b_2=-1.5$. The derivative sent back to the hidden layer is $\partial L/\partial h=(f-y)w_2^\top=(-3,1.5)$. ReLU passes a derivative only where its input was positive, so $\partial L/\partial z=(\partial L/\partial h)\odot\mathbf 1[z>0]=(0,1.5)$. The first layer computes $z=W_1x+b_1$, so the derivative of each weight is the derivative at its output times its input: $\partial L/\partial W_1=(\partial L/\partial z)\thinspace x^\top$ has rows $(0,0)$ and $(1.5,3)$, and $\partial L/\partial b_1=(0,1.5)$.

The first hidden unit was inactive, so none of its incoming weights receives a gradient from this example. A unit that is inactive on every example never receives one; this is the dead ReLU described in the next section.

The same steps hold for any depth. Write $z_l=W_lh_{l-1}+b_l$ for the pre-activations of layer $l$, so that $h_l=\phi(z_l)$, and write $\delta_l=\partial L/\partial z_l$. For one example,

```math
\delta_L=\frac{\partial L}{\partial f},\qquad \delta_l=\big(W_{l+1}^\top\delta_{l+1}\big)\odot\phi'(z_l),\qquad \frac{\partial L}{\partial W_l}=\delta_l\thinspace h_{l-1}^\top,\qquad \frac{\partial L}{\partial b_l}=\delta_l .
```

For a batch, the weight and bias derivatives are summed over the examples, or averaged if the loss is a mean. Each layer's backward step needs two matrix products, one to pass $\delta$ down and one to form the weight derivative, against one product in the forward pass. That is why a backward pass costs roughly twice as much as a forward pass. The check compares the hand computation with PyTorch's automatic differentiation.

```python
import numpy as np
import torch

p13n_x = torch.tensor([1., 2.], dtype=torch.float64)
p13n_W1 = torch.tensor([[1., -1.], [.5, .5]], dtype=torch.float64, requires_grad=True)
p13n_b1 = torch.tensor([0., -1.], dtype=torch.float64, requires_grad=True)
p13n_w2 = torch.tensor([2., -1.], dtype=torch.float64, requires_grad=True)
p13n_b2 = torch.tensor(0., dtype=torch.float64, requires_grad=True)
p13n_z = p13n_W1 @ p13n_x + p13n_b1
p13n_f = p13n_w2 @ torch.relu(p13n_z) + p13n_b2
p13n_loss = 0.5 * (p13n_f - 1.)**2
p13n_loss.backward()
assert torch.allclose(p13n_z, torch.tensor([-1., .5], dtype=torch.float64))
assert abs(p13n_f.item() + 0.5) < 1e-12 and abs(p13n_loss.item() - 1.125) < 1e-12
assert torch.allclose(p13n_w2.grad, torch.tensor([0., -.75], dtype=torch.float64))
assert abs(p13n_b2.grad.item() + 1.5) < 1e-12
assert torch.allclose(p13n_W1.grad, torch.tensor([[0., 0.], [1.5, 3.]], dtype=torch.float64))
assert torch.allclose(p13n_b1.grad, torch.tensor([0., 1.5], dtype=torch.float64))
print('Hand forward and backward pass matches autograd: loss 1.125')
```

### Multi-class versus multi-label outputs

For a single-label problem, each example belongs to one of $K$ classes. The model produces one real score $z_k$, called a logit, per class. Softmax gives the probability $p_k=e^{z_k}/\sum_{j=1}^K e^{z_j}$. The denominator makes the probabilities sum to one. If the correct class is $y$, categorical cross-entropy charges $-\log p_y$.

Training needs the derivative of this loss with respect to the logits, and it has a simple form. Write the loss as $\ell=-z_y+\log\sum_j e^{z_j}$. The derivative of the first term with respect to $z_k$ is $-1$ if $k=y$ and 0 otherwise. The derivative of the second term is $e^{z_k}/\sum_je^{z_j}=p_k$. Therefore

```math
\frac{\partial \ell}{\partial z_k}=p_k-\mathbf 1[k=y],
```

the predicted probability minus the target probability. For logits $z=(2,1,0)$ with the first class correct, the probabilities are $(0.665,0.245,0.090)$, the loss is $-\log0.665=0.408$, and the gradient is $(-0.335,0.245,0.090)$. The entries sum to zero because adding the same constant to every logit leaves the probabilities unchanged. A gradient step raises the correct logit and lowers each wrong one in proportion to the probability it received. The binary case has the same form: the derivative of binary cross-entropy with respect to its logit is $\sigma(z)-t$, where the target $t$ is 0 or 1.

```python
p13n_logits = np.array([2., 1., 0.])
p13n_p = np.exp(p13n_logits) / np.exp(p13n_logits).sum()
p13n_zt = torch.tensor(p13n_logits, requires_grad=True)
p13n_ce = torch.nn.functional.cross_entropy(p13n_zt[None], torch.tensor([0]))
p13n_ce.backward()
assert np.allclose(p13n_p.round(3), [.665, .245, .090]) and round(p13n_ce.item(), 3) == .408
assert np.allclose(p13n_zt.grad.numpy(), p13n_p - [1, 0, 0]) and abs(p13n_zt.grad.sum().item()) < 1e-12
p13n_s = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
torch.nn.functional.binary_cross_entropy_with_logits(p13n_s, torch.tensor(1., dtype=torch.float64)).backward()
assert abs(p13n_s.grad.item() - (torch.sigmoid(torch.tensor(0.7)).item() - 1)) < 1e-7
print('Softmax cross-entropy gradient p - onehot:', (p13n_p - [1, 0, 0]).round(3))
```

In a multi-label problem, several tags can apply to one example. Use a sigmoid $\sigma(z)=1/(1+e^{-z})$ on each logit. For label $k$, $\sigma(z_k)$ estimates the probability that the tag is present, and binary cross-entropy charges $-\log \sigma(z_k)$ when it is present or $-\log(1-\sigma(z_k))$ when it is absent. Add these losses over the tags. For example, an image can have a probability of 0.8 of containing a cat and 0.9 of containing a sofa. Those estimates add to 1.7 because the two events can occur together. The network can learn correlations through its shared features. A conditional independence assumption enters only if you multiply the marginal probabilities to obtain the probability of a whole label vector. In code, use PyTorch's `BCEWithLogitsLoss` on the raw logits so it can evaluate the sigmoid and logarithm together in a numerically stable expression.

### What an MLP can represent

**Why the nonlinearity is needed: XOR.** The exclusive-or function outputs 1 when exactly one of two binary inputs is 1. No linear classifier computes it. Suppose a rule predicts 1 when $w_1x_1+w_2x_2+b>0$ and 0 otherwise. The four inputs require $b\le0$ for $(0,0)$, $w_1+b>0$ for $(1,0)$, $w_2+b>0$ for $(0,1)$ and $w_1+w_2+b\le0$ for $(1,1)$. Adding the two middle conditions gives $w_1+w_2+2b>0$, so $w_1+w_2+b>-b\ge0$, which contradicts the last condition. Two ReLU units are enough. Write $`(u)_+=\max(0,u)`$ and let $`h_1=(x_1+x_2)_+`$ and $`h_2=(x_1+x_2-1)_+`$. The output $f=h_1-2h_2$ equals 0, 1, 1 and 0 on the four inputs, because $h_2$ is nonzero only at $(1,1)$, where it removes twice the excess. The hidden layer bends the input space so that a linear readout can separate classes that were not linearly separable.

```python
p13n_X = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float)
p13n_xor = np.array([0, 1, 1, 0])
p13n_s1 = np.maximum(p13n_X.sum(1), 0); p13n_s2 = np.maximum(p13n_X.sum(1) - 1, 0)
assert np.array_equal(p13n_s1 - 2 * p13n_s2, p13n_xor)
# A random search is not a proof; it only illustrates the algebraic argument above.
p13n_rng = np.random.default_rng(13)
p13n_cand = p13n_rng.normal(size=(200_000, 3)) * 5
p13n_pred = (p13n_X @ p13n_cand[:, :2].T + p13n_cand[:, 2]) > 0
assert not np.any(np.all(p13n_pred == p13n_xor[:, None].astype(bool), axis=0))
print('XOR: two ReLUs compute it; no linear rule among 200,000 random candidates does')
```

**Universal approximation.** A network with a single hidden layer and a non-polynomial continuous activation can approximate a continuous function uniformly on a compact domain, given enough hidden units (Cybenko, 1989, for sigmoids; Hornik, 1991; Leshno et al., 1993, for general non-polynomial activations). Uniform approximation means that the largest absolute error anywhere on the domain can be made arbitrarily small. A closed bounded interval is one example of a compact domain.

On an interval, one way to approximate a continuous function is to sample it at a fine grid and connect consecutive samples with line segments. Continuity on a compact interval gives uniform continuity, so within a sufficiently short grid interval both endpoint values differ from the true value by arbitrarily little. Their linear interpolation stays between those endpoint values. Now take any such piecewise-linear approximation. Let $t_1< \cdots< t_k$ be its breakpoints, let $s_0$ be its slope before $t_1$, and let $s_i$ be its slope just after $t_i$. Writing $`(u)_+=\max(0,u)`$ for ReLU, we can represent it as

```math
f(x)=c+s_0x+\sum_{i=1}^{k}(s_i-s_{i-1})(x-t_i)_+.
```

Before the first breakpoint, every ReLU term is zero and the slope is $s_0$. After $t_j$, the active terms add slope changes $(s_1-s_0)+\cdots+(s_j-s_{j-1})=s_j-s_0$, so the total slope is $s_j$. The constant $c$ sets the height of the first segment. For example, $`2-x+3(x-1)_+`$ has slope $-1$ below 1 and slope $2$ above it, and both formulas give value 1 at the breakpoint. If the architecture only permits ReLU outputs into the final linear combination, use $`x=(x)_+-(-x)_+`$ for the initial slope term.

The theorem is an existence statement. It says nothing about how many units are required (possibly exponentially many in the input dimension), whether gradient descent finds the approximating weights, or whether the result generalizes from finite data. It explains why MLPs are flexible, not why they work.

**Depth versus width.** Depth can be exponentially more efficient than width for some functions. Composing a "tent" map $g(x)=2\min(x,1-x)$ on $[0,1]$, which a two-unit ReLU layer computes, with itself $k$ times yields a sawtooth with $2^{k-1}$ teeth using $O(k)$ units in $O(k)$ layers. A one-hidden-layer ReLU network with $m$ units produces at most $m+1$ linear pieces in one dimension, so it needs about $2^k$ units to match (Telgarsky, 2016). More generally, the number of linear regions of a deep ReLU network can grow exponentially with depth. Depth also composes features hierarchically, matching data that is itself compositional (edges into parts into objects; characters into words into phrases). Depth is harder to optimize, which initialization, normalization, and residual connections address.

### Parameters and compute

A layer from $d_{\text{in}}$ to $d_{\text{out}}$ has $d_{\text{in}}d_{\text{out}}+d_{\text{out}}$ parameters and costs about $2d_{\text{in}}d_{\text{out}}$ FLOPs per example in the forward pass. The standard Transformer feed-forward block expands the width $d$ by a factor 4 and projects back: $d\to4d\to d$, with $2\cdot4d^2=8d^2$ weights. For $d=4096$ that is about 134 million parameters per layer, and for a batch of $B$ sequences of length $S$, about $2\cdot8d^2BS=16d^2BS$ forward FLOPs. A gated variant (SwiGLU, Chapter 18) uses three matrices with hidden width about $\frac83d$, keeping the parameter count near $8d^2$. In a Transformer the MLPs hold roughly two-thirds of the non-embedding parameters.

## Activation functions

Each coordinate of $Wh+b$ entering an activation is called its pre-activation, denoted by $z$ below. In the backward pass, each coordinate’s incoming gradient is multiplied by the local slope $\phi'(z)$. A shallow slope therefore matters even when the activation is easy to compute.

**Sigmoid and tanh.** The sigmoid derivative is $e^{-z}/(1+e^{-z})^2=\sigma(z)(1-\sigma(z))$. The product is at most $1/4$, its value at $\sigma(z)=1/2$. For $\tanh z=(e^z-e^{-z})/(e^z+e^{-z})$, the quotient rule gives

```math
\frac{d}{dz}\tanh z=\frac{(e^z+e^{-z})^2-(e^z-e^{-z})^2}{(e^z+e^{-z})^2}=1-\tanh^2 z.
```

Both slopes approach zero as $|z|$ grows. Even at its best the sigmoid slope is 1/4, so through the activations alone a chain of 10 sigmoid layers multiplies a gradient by at most $0.25^{10}\approx9.5\times10^{-7}$, and a chain of 20 by at most $9.1\times10^{-13}$. Repeated multiplication by small activation derivatives can attenuate gradients through a stack, although the weight matrices also affect the result. Sigmoid remains useful for per-label probabilities and gates, and tanh can keep a recurrent state bounded.

**ReLU**, $\max(0,z)$, has derivative 1 on the positive side, does not saturate there, is cheap, and produces sparse activations. Units whose pre-activation is negative for all inputs are "dead": they output zero and receive zero gradient. Dying is promoted by large learning rates, large negative biases, and poor initialization. Leaky ReLU ($\max(\alpha z,z)$, $\alpha\approx0.01$) and parametric ReLU keep a small negative slope. The exponential linear unit (ELU) equals $z$ for $z>0$ and $\alpha(e^z-1)$ for $z\le0$. Its negative side levels off at $-\alpha$, so outputs can average near zero, and with $\alpha=1$ the slope is continuous at the origin. SELU multiplies ELU by a constant: $1.0507\cdot\mathrm{ELU}(z)$ with $\alpha=1.6733$. The two constants are chosen so that, if $z$ is standard normal, the output again has mean 0 and variance 1. With weights initialized at variance $1/n_{\text{in}}$, a deep fully connected network then tends to keep its activations normalized without a normalization layer.

**GELU and SiLU.** $\mathrm{GELU}(z)=z\thinspace \Phi(z)$ weights the input by the probability that a standard normal variable is below it, and $\mathrm{SiLU}(z)=z\thinspace \sigma(z)$ (Swish) is similar; GELU is often computed with the tanh approximation $0.5z\big(1+\tanh(\sqrt{2/\pi}(z+0.044715z^3))\big)$. The product rule gives slopes $\Phi(z)+z\varphi(z)$ for GELU and $\sigma(z)+z\sigma(z)(1-\sigma(z))$ for SiLU, where $\varphi(z)=e^{-z^2/2}/\sqrt{2\pi}$ is the standard normal density and the derivative of $\Phi$. Both pass some signal through negative inputs and have no entire negative half-line with zero derivative, although their slopes can be very small. GELU became the default in BERT and GPT-2; SiLU is used in gated form (SwiGLU) in most current language models.

**Gated linear units.** A GLU computes $(W_1x)\odot\phi(W_2x)$: one projection, passed through an activation, gates another elementwise. Multiplicative interactions let the network modulate features by context. Variants are named by the gate's activation: ReGLU, GEGLU, SwiGLU. Shazeer (2020) found they improve Transformer language-modelling quality at equal parameters.

**Softplus**, $\log(1+e^z)$, is a smooth ReLU whose output is positive; it is used to parameterize standard deviations and rates, where positivity is required.

**Maxout** (Goodfellow et al., 2013) learns the shape of the activation. A maxout unit computes $k$ linear functions of its input and returns the largest, $\max_j(w_j^\top x+b_j)$. ReLU is the case $k=2$ with one of the two functions fixed at zero, and $|z|=\max(z,-z)$ is another. A maximum of linear functions is always convex and piecewise linear, and enough pieces approximate any convex function on a bounded interval. The active piece passes its gradient unchanged, so the unit cannot die as a ReLU can. The cost is $k$ times the parameters, which is why gated units became more common.

## Initialization

Initialization sets the scale of activations and gradients before the first update. In a deep stack, a small change in scale repeated at each layer can leave signals too small or too large. Initialization also determines whether hidden units begin with distinct roles.

### Symmetry breaking

Two hidden units with identical input weights and biases compute the same output. Whether their updates also match depends on the rest of the model. For instance, take two scalar hidden units with shared activation function $\phi$ and outputs $h_1=\phi(w_1x+b_1)$ and $h_2=\phi(w_2x+b_2)$. Suppose the next calculation is $u=a_1h_1+a_2h_2$. If the loss is $L(u)$, the derivative of $L$ with respect to $w_j$ is

```math
\frac{dL}{du}\,a_j\,\phi'(w_jx+b_j)\,x.
```

Even when $w_1=w_2$ and $b_1=b_2$, different outgoing weights $a_1,a_2$ can give different derivatives. The symmetry that traps training requires the incoming parameters, outgoing parameters, and update rule to treat both units identically. If those conditions hold, their gradients agree and an identical update preserves equality. The next step faces the same situation.

For a ReLU network whose weights and biases all start at zero, all hidden outputs are zero. The gradient of an output weight is multiplied by its hidden input, so it vanishes. The gradient sent back to a hidden layer is multiplied by the outgoing weights, so it also vanishes. A final output bias can still change if the loss derivative there is nonzero. Randomizing weights gives units different computations and normally avoids this exact symmetry. Biases can start at zero when the weights already distinguish the units.

### Variance propagation and Xavier initialization

Consider a linear layer $z_i=\sum_{j=1}^{n}W_{ij}h_j$ with $n=d_{\text{in}}$, where the weights are independent with mean 0 and variance $\sigma_W^2$, and independent of the inputs $h_j$. Then

```math
\mathrm{Var}(z_i)=\sum_{j=1}^n\mathrm{Var}(W_{ij}h_j)=n\thinspace \sigma_W^2\thinspace \mathbb{E}[h_j^2],
```

because $\mathrm{Var}(Wh)=\mathbb{E}[W^2]\mathbb{E}[h^2]-(\mathbb{E}[W]\mathbb{E}[h])^2=\sigma_W^2\mathbb{E}[h^2]$ when $\mathbb{E}[W]=0$. If the activation is approximately the identity near zero and inputs have zero mean (as for tanh at small values), $\mathbb{E}[h^2]=\mathrm{Var}(h)$, and keeping the variance constant from layer to layer in the forward pass requires $n_{\text{in}}\sigma_W^2=1$. The backward pass gives a different condition. The derivative reaching input $j$ is $\partial L/\partial h_j=\sum_{i=1}^{n_{\text{out}}}W_{ij}\thinspace\partial L/\partial z_i$, a sum over the $n_{\text{out}}$ outputs that $h_j$ feeds. Treating the weights as independent of the incoming derivatives, an approximation that is accurate for wide layers, the same calculation gives $\mathrm{Var}(\partial L/\partial h_j)=n_{\text{out}}\sigma_W^2\thinspace\mathbb{E}[(\partial L/\partial z_i)^2]$. Preserving gradient variance therefore requires $n_{\text{out}}\sigma_W^2=1$. The forward and backward conditions agree only when $n_{\text{in}}=n_{\text{out}}$. Glorot and Bengio (2010) compromised with

```math
\sigma_W^2=\frac{2}{n_{\text{in}}+n_{\text{out}}},
```

implemented as a uniform distribution on $[-a,a]$ with $a=\sqrt{6/(n_{\text{in}}+n_{\text{out}})}$ (since a uniform variable on $[-a,a]$ has variance $a^2/3$).

### He initialization for ReLU

ReLU zeroes the negative half of a symmetric pre-activation. If $z$ is symmetric about zero, $h=\max(0,z)$ satisfies

```math
\mathbb{E}[h^2]=\mathbb{E}[z^2\mathbf 1[z>0]]=\tfrac12\mathbb{E}[z^2]=\tfrac12\mathrm{Var}(z),
```

because by symmetry exactly half of the second moment comes from the positive side. Substituting into the propagation formula, $\mathrm{Var}(z^{(l+1)})=n\sigma_W^2\cdot\frac12\mathrm{Var}(z^{(l)})$. Preserving the variance requires

```math
\sigma_W^2=\frac{2}{n_{\text{in}}},
```

He et al. (2015). The factor 2 compensates for the half of the signal that ReLU discards. With Xavier scaling in a deep ReLU network, the factor at a layer with equal fan-in and fan-out is $1/2$. In general, combining the Xavier weight variance $2/(n_{\rm in}+n_{\rm out})$ with the ReLU second-moment factor $1/2$ gives $n_{\rm in}/(n_{\rm in}+n_{\rm out})$. In a stack of equal-width layers the second moment halves at every layer, so after 30 layers it shrinks by $2^{-30}\approx10^{-9}$. With He scaling it is preserved, which allowed training very deep plain ReLU networks. For example, in a layer with three inputs and nine outputs, Xavier uses weight variance $2/(3+9)=1/6$. For an incoming activation second moment $m$ and a symmetric pre-activation, the next second moment is $3(1/6)m/2=m/4$. He fan-in uses variance $2/3$, giving $3(2/3)m/2=m$. The alternative He fan-out mode uses $2/n_{\text{out}}$ to target backward gradient scale under the corresponding independence and symmetry approximation. Fan-in and fan-out coincide for equal widths.

### Beyond variance

A layer can preserve average variance while shrinking some directions and stretching others. A linear map $W$ with orthonormal columns preserves every input norm because $\Vert Wx\Vert_2^2=x^\top W^\top W x=\Vert x\Vert_2^2$. The map needs at least as many outputs as inputs to have that property. For example, $W=[1\mskip5mu 0]$ has an orthonormal row and sends the nonzero input $(0,1)$ to zero. A nonlinear activation can change norms even after a square orthogonal map. Dynamical isometry concerns the singular values of the full network Jacobian, including those activation derivatives. Data-dependent schemes such as LSUV rescale each layer so its outputs have unit variance on a real batch.

### Initialization with residual connections

In a residual network $x_{l+1}=x_l+F_l(x_l)$, consider one coordinate of the stream and call the corresponding branch output $b_l$. Its next variance is $\mathop{\mathrm{Var}}\nolimits (x_l)+\mathop{\mathrm{Var}}\nolimits (b_l)+2\mathop{\mathrm{Cov}}\nolimits (x_l,b_l)$. If the branch and its input are uncorrelated at initialization, and each branch contributes variance $v$, then after $L$ blocks the variance is $\mathop{\mathrm{Var}}\nolimits (x_0)+Lv$. For $v=1$ and negligible initial variance, the standard deviation is about ten times larger at block 100 than at block 1. Remedies scale the branches down at initialization: GPT-2 scales the output projection of each residual branch by $1/\sqrt{2L}$ for $L$ layers (two branches per layer); Fixup and ReZero initialize each branch's last layer or a learnable scalar gate to zero, so every block starts as the identity and depth is "switched on" gradually; T-Fixup and DeepNorm derive depth-dependent scalings that allow training post-norm Transformers with hundreds or a thousand layers.

## Normalization

### Batch normalization

Batch normalization (Ioffe and Szegedy, 2015) normalizes each feature over the batch. For a feature with values $z_1,\ldots,z_B$ in a minibatch,

```math
\mu_B=\frac1B\sum_iz_i,\qquad\sigma_B^2=\frac1B\sum_i(z_i-\mu_B)^2,\qquad\hat z_i=\frac{z_i-\mu_B}{\sqrt{\sigma_B^2+\epsilon}},\qquad y_i=\gamma\hat z_i+\beta.
```

The learnable scale $\gamma$ and shift $\beta$ let the next layer receive activations on a useful scale. With fixed statistics $\mu$ and $v$, setting $\gamma=\sqrt{v+\epsilon}$ and $\beta=\mu$ exactly recovers the input. During training, the same learned pair generally cannot undo normalization for every batch because the statistics change. For convolutional layers, the statistics are computed per channel over the batch and both spatial dimensions.

**Training versus inference.** During training, the statistics come from the current batch. With tracking enabled, PyTorch also updates a running mean by $\mu_{\rm run}\leftarrow(1-m)\mu_{\rm run}+m\mu_B$, where $m$ is the weight of the new estimate, usually $0.1$. The variance update has the same form but uses the sample variance with divisor $B-1$ for $B>1$. The training forward pass still uses divisor $B$ as in the formula above. For spatial input, use the number of batch and spatial values per channel in place of $B$. In evaluation, running statistics make a prediction independent of the other examples in its batch. With tracking disabled, evaluation uses current-batch statistics. [PyTorch BatchNorm documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html?highlight=batchnorm1d).

Calling a dense BatchNorm layer in training mode with one value per channel would give zero centered values and an output of $\beta$ by the formula. PyTorch rejects that training input. A single image can still provide multiple values per channel through its spatial positions.

**A worked example.** Take one feature whose values in a batch of four are $z=(2,4,6,8)$, with $\gamma=2$, $\beta=1$ and a negligible $\epsilon$. The batch mean is $\mu_B=5$, and the batch variance with divisor 4 is $\sigma_B^2=(9+1+1+9)/4=5$. The normalized values are $(z-5)/\sqrt5=(-1.342,-0.447,0.447,1.342)$, which have mean 0 and variance 1. The outputs are $2\hat z+1=(-1.683,0.106,1.894,3.683)$.

Now follow the running statistics, which start at PyTorch's defaults of mean 0 and variance 1, with $m=0.1$. After this one batch the running mean is $0.9\cdot0+0.1\cdot5=0.5$. The running variance is $0.9\cdot1+0.1\cdot(20/3)=1.567$, where $20/3$ is the sample variance with divisor 3. In evaluation mode the input 6 now maps to $2(6-0.5)/\sqrt{1.567}+1=9.79$, whereas in training mode it produced 1.894. Running statistics approach the data's statistics only after many batches. A model evaluated after very few updates, or with statistics that were never updated, feeds the next layer values on a different scale from the ones it saw in training. The check reproduces these numbers with `torch.nn.BatchNorm1d`.

```python
p13n_bn = torch.nn.BatchNorm1d(1, momentum=0.1)
with torch.no_grad():
    p13n_bn.weight.fill_(2.); p13n_bn.bias.fill_(1.)
p13n_batch = torch.tensor([[2.], [4.], [6.], [8.]])
p13n_train_out = p13n_bn(p13n_batch).detach().squeeze()
assert torch.allclose(p13n_train_out, torch.tensor([-1.683, .106, 1.894, 3.683]), atol=1e-3)
assert abs(p13n_bn.running_mean.item() - 0.5) < 1e-6 and abs(p13n_bn.running_var.item() - 1.5667) < 1e-4
p13n_bn.eval()
p13n_eval6 = p13n_bn(torch.tensor([[6.]])).item()
assert abs(p13n_eval6 - 9.79) < 5e-3
print('BatchNorm example: train output for 6 is 1.894, eval output after one batch is', round(p13n_eval6, 2))
```

**Weaknesses.** BatchNorm couples examples within a batch, which leaks information across examples (a problem for contrastive learning, where batch statistics can reveal which examples are positives) and makes behaviour depend on batch size. With small batches, per-device statistics are noisy, which is why detection and segmentation models with few images per GPU use synchronized BatchNorm (all-reducing statistics across devices), GroupNorm, or frozen statistics. The mismatch between batch statistics in training and running statistics at inference can hurt under distribution shift. For sequences of varying length and for autoregressive models, batch statistics are awkward or would leak information from future positions, which is why Transformers use LayerNorm.

**Why it helps.** The original motivation, reducing "internal covariate shift" (changes in each layer's input distribution during training), is not well supported: Santurkar et al. (2018) showed that injecting distribution shift after BatchNorm layers does not hurt training, and that BatchNorm's benefit correlates instead with a smoother loss landscape (smaller gradient Lipschitz constants), which permits larger learning rates. Multiplying every activation in a channel by $a>0$ changes its normalized output from $(z-\mu)/\sqrt{v+\epsilon}$ to $(z-\mu)/\sqrt{v+\epsilon/a^2}$. This is approximately invariant when both epsilon terms are small relative to $v$. Scaling the weights that feed a channel scales every activation in it, so the output barely depends on the norm of those weights. That norm then changes only the effective step size of their updates, which the section on scale invariance and the effective learning rate derives below. Separately, the noise in batch statistics acts as a regularizer.

### BatchNorm backward couples the normalization population

For one feature, let $M$ be the number of activations used to estimate its training mean and variance. In a dense batch this is usually the batch dimension; for spatial BatchNorm it also includes the spatial positions. Write $\mu=M^{-1}\sum_i x_i$, $v=M^{-1}\sum_i(x_i-\mu)^2$, $r=(v+\epsilon)^{-1/2}$, $\widehat x_i=r(x_i-\mu)$ and $y_i=\gamma\widehat x_i+\beta$. The forward variance here uses divisor $M$. Do not silently substitute an unbiased sample-variance estimator; running-variance update conventions are a separate implementation detail.

Let $L$ be the loss, and let $u_i=\partial L/\partial y_i$ be the derivative arriving at output $i$. Because $y_i=\gamma\widehat x_i+\beta$, the derivative arriving at $\widehat x_i$ is $g_i=\gamma u_i$. Write $c_i=x_i-\mu$ for the centered input and use an overbar for the mean over the $M$ inputs.

To work out which derivatives are shared across the population, perturb the inputs by small amounts $dx_i$. The mean changes by $d\mu=\overline{dx}$, so $dc_i=dx_i-\overline{dx}$. The variance is the mean of $c_i^2$, hence $dv=2\overline{c\thinspace dc}$. Substituting the expression for $dc_i$ gives $dv=2\overline{c\thinspace dx}$ because $\overline c=0$. Differentiating $r=(v+\epsilon)^{-1/2}$ now gives $dr=-r^3\overline{c\thinspace dx}$. Combine those results in $\widehat x_i=rc_i$:

```math
d\widehat x_i=r(dx_i-\overline{dx})-r^3c_i\overline{c\,dx}.
```

Multiply by $g_i$ and sum to get the change in loss. The first term contributes $rg_j$ as the coefficient of $dx_j$. The mean term contributes $-r\overline g$ to each coefficient. The last term contributes $-r^3c_j\overline{gc}=-r\widehat x_j\overline{g\widehat x}$, using $c_i=\widehat x_i/r$. This gives

```math
\frac{\partial L}{\partial x_j}
=r\left(g_j-\overline g-\widehat x_j\overline{g\widehat x}\right).
```

For the two affine parameters, change them while holding the normalized inputs fixed. Each $y_i$ changes by $\widehat x_i\thinspace d\gamma+d\beta$, so

```math
\frac{\partial L}{\partial\gamma}=\sum_i u_i\widehat x_i,\qquad
\frac{\partial L}{\partial\beta}=\sum_i u_i.
```

The two averages in the input derivative explain why the computation couples positions or examples. A change to one activation changes the mean and variance used by all the other activations in its normalization population.

For each feature, $\sum_i\partial L/\partial x_i=0$. The normalized-input direction is not removed *exactly* when $\epsilon>0$: since $\overline{\widehat x^2}=v/(v+\epsilon)$,

```math
\sum_i\widehat x_i\frac{\partial L}{\partial x_i}
=r\frac{\epsilon}{v+\epsilon}\sum_i g_i\widehat x_i.
```

The right side vanishes in the idealized zero-epsilon case, but not in general. This detail distinguishes a projection heuristic from the actual stabilized derivative and matters for constant or nearly constant features.

In evaluation mode the stored statistics are fixed, so the input derivative is simply $\gamma r$ times the incoming derivative. The layer no longer couples this batch through newly computed statistics. Switching to eval mode and freezing affine parameters are separate choices: eval does not automatically set `requires_grad=False`, and freezing parameters does not itself stop training-mode running-statistic updates.

A preceding linear or convolutional layer can absorb **evaluation-mode** BatchNorm when no intervening operation changes the composition. With $z=Wx+b$, define $a=\gamma/\sqrt{v_{\mathrm{run}}+\epsilon}$ featurewise. Then

```math
W'=\mathrm{diag}(a)W,\qquad b'=a\odot(b-\mu_{\mathrm{run}})+\beta.
```

The resulting affine map is identical using the same stored statistics. This does not eliminate training-mode batch dependence and cannot be moved arbitrarily across a nonlinearity. Quantized fusion also needs its rounding and scale conventions checked; real-valued equality is not automatically integer-kernel equality.

```python
import numpy as np
import torch
import torch.nn.functional as F

p13_bn_rng = np.random.default_rng(1317)
p13_bn_x_np = p13_bn_rng.normal(size=(7, 3))
p13_bn_gamma_np = p13_bn_rng.normal(size=3)
p13_bn_beta_np = p13_bn_rng.normal(size=3)
p13_bn_up_np = p13_bn_rng.normal(size=(7, 3))
p13_bn_eps = 1e-5
p13_bn_centered = p13_bn_x_np-p13_bn_x_np.mean(axis=0)
p13_bn_var = np.mean(p13_bn_centered**2, axis=0)
p13_bn_r = 1/np.sqrt(p13_bn_var+p13_bn_eps)
p13_bn_hat = p13_bn_centered*p13_bn_r
p13_bn_g = p13_bn_up_np*p13_bn_gamma_np
p13_bn_dx = p13_bn_r*(p13_bn_g-p13_bn_g.mean(axis=0)-
                         p13_bn_hat*np.mean(p13_bn_g*p13_bn_hat, axis=0))
p13_bn_x = torch.tensor(p13_bn_x_np, requires_grad=True)
p13_bn_gamma = torch.tensor(p13_bn_gamma_np, requires_grad=True)
p13_bn_beta = torch.tensor(p13_bn_beta_np, requires_grad=True)
p13_bn_y = F.batch_norm(p13_bn_x, None, None, p13_bn_gamma, p13_bn_beta,
                         training=True, eps=p13_bn_eps)
p13_bn_y.backward(torch.tensor(p13_bn_up_np))
assert np.allclose(p13_bn_x.grad.numpy(), p13_bn_dx, atol=1e-11)
assert np.allclose(p13_bn_gamma.grad.numpy(), np.sum(p13_bn_up_np*p13_bn_hat, axis=0))
assert np.allclose(p13_bn_beta.grad.numpy(), p13_bn_up_np.sum(axis=0))
assert np.allclose(p13_bn_dx.sum(axis=0), 0., atol=1e-12)
assert np.allclose(np.sum(p13_bn_hat*p13_bn_dx, axis=0),
                   p13_bn_r*p13_bn_eps/(p13_bn_var+p13_bn_eps)*
                   np.sum(p13_bn_g*p13_bn_hat, axis=0), atol=1e-12)

p13_bn_w = p13_bn_rng.normal(size=(3, 4))
p13_bn_b = p13_bn_rng.normal(size=3)
p13_bn_input = p13_bn_rng.normal(size=(5, 4))
p13_bn_running_mean = p13_bn_rng.normal(size=3)
p13_bn_running_var = np.array([.4, 1., 2.])
p13_bn_scale = p13_bn_gamma_np/np.sqrt(p13_bn_running_var+p13_bn_eps)
p13_bn_fold_w = p13_bn_scale[:, None]*p13_bn_w
p13_bn_fold_b = p13_bn_scale*(p13_bn_b-p13_bn_running_mean)+p13_bn_beta_np
p13_bn_eval = ((p13_bn_input@p13_bn_w.T+p13_bn_b-p13_bn_running_mean)*
               p13_bn_scale+p13_bn_beta_np)
assert np.allclose(p13_bn_eval, p13_bn_input@p13_bn_fold_w.T+p13_bn_fold_b)
print('Training BatchNorm gradients, stabilized-direction identity and eval folding: pass')
```

**Exercise 13.BN1.** Two equal-size microbatches each have zero variance, but means zero and ten. What is the variance of their combined population? **Solution.** Twenty-five, because the combined mean is five and every observation is five from it. Averaging the two local variances gives zero and loses the between-mean term. SyncBatchNorm must combine counts, means and second-moment information correctly; accumulating gradients from locally normalized microbatches does not reproduce that forward operation.

**Exercise 13.BN2.** A feature is constant in a training batch. Must its input gradient be zero? **Solution.** No. With positive epsilon, $\widehat x=0$ and the derivative is $\gamma( u_i-\overline u)/\sqrt\epsilon$. The sum is zero, but individual derivatives can be nonzero. The affine scale derivative is zero for that batch. Distinguish a zero centered forward value from a constant function of each independently perturbed input.


### Layer normalization and RMSNorm

Layer normalization (Ba, Kiros, and Hinton, 2016) normalizes each example over its features:

```math
\mu=\frac1d\sum_jx_j,\qquad\sigma^2=\frac1d\sum_j(x_j-\mu)^2,\qquad y_j=\gamma_j\frac{x_j-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta_j.
```

Each example and each token is normalized independently, so behaviour is identical in training and inference and independent of batch size and sequence length, which suits Transformers and recurrent networks. Its backward pass uses the same reduction formula as BatchNorm above, with the feature axis as the normalization population and $g_j=\gamma_j\thinspace\partial L/\partial y_j$ because each feature has its own affine scale. A common shift of all inputs has zero derivative. With positive $\epsilon$, some gradient can remain along the normalized input.

RMSNorm (Zhang and Sennrich, 2019) drops the mean subtraction and the bias:

```math
y_j=\gamma_j\frac{x_j}{\sqrt{\frac1d\sum_kx_k^2+\epsilon}}.
```

For a concrete comparison take one token with $d=4$ features, $x=(1,2,3,6)$, unit scales and no shifts. LayerNorm subtracts the mean 3, giving $(-2,-1,0,3)$, and divides by the standard deviation $\sqrt{(4+1+0+9)/4}=\sqrt{3.5}=1.871$. Its output is $(-1.069,-0.535,0,1.604)$. RMSNorm skips the subtraction and divides by the root mean square $\sqrt{(1+4+9+36)/4}=\sqrt{12.5}=3.536$. Its output is $(0.283,0.566,0.849,1.697)$. Both outputs have mean square 1, up to $\epsilon$, but only the LayerNorm output has mean zero. Adding 10 to every feature leaves the LayerNorm output unchanged and changes the RMSNorm output.

```python
p13n_tok = torch.tensor([[1., 2., 3., 6.]])
p13n_ln = torch.nn.functional.layer_norm(p13n_tok, (4,), eps=0.)
p13n_rms = p13n_tok / p13n_tok.pow(2).mean(-1, keepdim=True).sqrt()
assert torch.allclose(p13n_ln, torch.tensor([[-1.069, -.535, 0., 1.604]]), atol=1e-3)
assert torch.allclose(p13n_rms, torch.tensor([[.283, .566, .849, 1.697]]), atol=1e-3)
assert torch.allclose(p13n_ln.pow(2).mean(), torch.tensor(1.)) and torch.allclose(p13n_rms.pow(2).mean(), torch.tensor(1.))
assert torch.allclose(torch.nn.functional.layer_norm(p13n_tok + 10, (4,), eps=0.), p13n_ln, atol=1e-5)
print('LayerNorm', p13n_ln.numpy().round(3), 'RMSNorm', p13n_rms.numpy().round(3))
```

The sum of squares needs just one scalar statistic per token. In a low-precision implementation, promote the inputs before squaring and averaging. For example, 300 is representable in FP16, but its square, 90,000, exceeds FP16’s largest finite value of 65,504. Casting the squared result to FP32 is too late. In the example below, the token $(300,400)$ has mean square $(90{,}000+160{,}000)/2=125{,}000$. Its two normalized coordinates are about $0.8485$ and $1.1314$ before applying the learned scales.

```python
import torch

def rms_norm_fp32(x, scale, eps=1e-6):
    work = x.to(dtype=torch.float32)
    mean_square = work.square().mean(dim=-1, keepdim=True)
    normalized = work * torch.rsqrt(mean_square + eps)
    return (normalized * scale.float()).to(dtype=x.dtype)

token = torch.tensor([[300.0, 400.0]], dtype=torch.float16)
scale = torch.ones(2, dtype=torch.float16)
assert torch.isinf(token.square()).all()
actual = rms_norm_fp32(token, scale)
expected = (token.double() / (125000.0 + 1e-6)**0.5).half()
torch.testing.assert_close(actual, expected, rtol=0, atol=0)
print("FP32 RMSNorm intermediate avoids FP16 square overflow")
```

### Other normalizations

Group normalization divides channels into groups and normalizes each example over each group's channels and spatial positions, independent of batch size; instance normalization uses one channel per group, so the statistics span only that channel’s spatial positions. One-group GroupNorm and LayerNorm over all channel and spatial axes compute the same normalization if they use the same $\epsilon$. Their affine parameters may differ. Standard GroupNorm shares its scale and shift across spatial positions in a channel. LayerNorm over $(C,H,W)$ can learn a different pair for every position and channel. Transformer LayerNorm typically normalizes only the features of one token, so its reduction axes are different. Weight normalization reparameterizes $w=g\thinspace v/\Vert v\Vert$, decoupling direction from scale. Spectral normalization divides a weight matrix by its largest singular value (estimated by power iteration), bounding the layer's Lipschitz constant, which stabilizes GAN discriminators (Chapter 23). QK-normalization applies LayerNorm or RMSNorm to queries and keys before attention, preventing attention-logit growth in large models.

## Dropout

During training, dropout sets each activation to zero independently with probability $p$ and scales the survivors by $1/(1-p)$ (inverted dropout), so that the expected activation is unchanged: $\mathbb{E}[\tilde h]=(1-p)\cdot\frac{h}{1-p}=h$. At inference, dropout is disabled, and no rescaling is needed. Dropout prevents units from relying on specific other units being present (co-adaptation) and can be read as training an exponential ensemble of thinned subnetworks that share weights, with inference approximating their average. For linear regression, the extra squared-error penalty depends on each feature’s second moment. To see it, fix one training example with features $x$ and target $y$. Let $B_j$ be independent masks taking value one with probability $1-p$, and define $z=\sum_j w_j x_j B_j/(1-p)$ for $0\le p<1$. Then $\mathbb E[z]=w^\top x$. Since the masks are independent, their covariance terms vanish and $\mathop{\mathrm{Var}}\nolimits (z)=\frac{p}{1-p}\sum_j w_j^2x_j^2$. Expanding the square around $\mathbb E[z]$ gives

```math
\mathbb E[(y-z)^2]=(y-w^\top x)^2+\frac{p}{1-p}\sum_j w_j^2x_j^2.
```

Averaging over the training examples weights each $w_j^2$ by the empirical mean of $x_j^2$. That equals the empirical variance with divisor equal to the sample size if the feature is centered. For example, values 1 and 3 yield a second moment of 5 and a variance of 1. With $p=1/2$, the penalty for this feature is $5w_j^2$. Keeping dropout active at test time and averaging several stochastic passes (Monte Carlo dropout) gives an approximate predictive distribution (Chapter 55).

Dropout interacts badly with BatchNorm: the variance of an activation differs between training (with dropout) and inference (without), so BatchNorm's running statistics are mismatched; placing dropout after the last BatchNorm layer avoids most of the problem. Large-scale language-model pretraining usually uses no dropout, since a single pass over huge data leaves little room to overfit; fine-tuning on small data often reintroduces it. Weight decay and dropout regularize differently: weight decay shrinks parameters toward zero, dropout injects multiplicative noise into activations.

## Residual connections

A residual block computes $y=x+F(x)$, with Jacobian $I+J_F$, so the gradient $\bar x=\bar y+J_F^\top\bar y$ always contains the upstream gradient unchanged (Chapter 2). Residual connections made networks with hundreds of layers trainable (He et al., 2016). They also change what each block learns: a block need only learn a correction to the identity, and an unnecessary block can learn $F\approx0$. In Transformers, the residual stream view treats the stream as a shared communication channel into which each attention and MLP sublayer reads and writes additively.

Residual connections do not by themselves prevent explosion. For example, if every branch is $F_l(x)=ax$ with $a>0$, the full derivative multiplies by $(1+a)^L$ after $L$ blocks. More general branches can stretch different directions, so an eigenvalue from one block does not identify a direction that keeps expanding through all the blocks. An identity path can even be canceled by the branch derivative. If $F(x)=-x$ near the evaluation point, the block derivative is zero.

**Highway networks** (Srivastava et al., 2015) came just before residual networks and used a learned gate on the skip path:

```math
y=T(x)\odot H(x)+(1-T(x))\odot x,\qquad T(x)=\sigma(W_Tx+b_T).
```

Here $H$ is an ordinary layer and $T$ lies between 0 and 1. The gate bias starts negative. With $b_T=-2$ and small weights, $T\approx\sigma(-2)\approx0.12$, so each layer begins by copying 88% of its input. A residual block removes the gate: the skip path always has weight 1. This saves parameters, and a gate can no longer close the path that carries the gradient. The gate survives in LSTMs (Chapter 15), where the same argument protects gradients through time.

**Stochastic depth** (Huang et al., 2016), also called DropPath, is dropout applied to whole residual branches. During training, each block keeps its branch with probability $p$ and otherwise passes $x$ through unchanged. Dividing a kept branch by $p$ makes the average correct:

```math
y=x+\frac{B}{p}F(x),\qquad P(B=1)=p,\qquad \mathbb{E}[y]=x+F(x).
```

At inference the block computes $x+F(x)$. For example, let $x=10$, $F(x)=5$ and $p=0.8$. In training the output is $10+5/0.8=16.25$ with probability 0.8 and 10 with probability 0.2. The average is $0.8(16.25)+0.2(10)=15$, which matches inference.

This works only because of the skip path: dropping a layer from a plain network would cut the signal completely. Deeper blocks are usually dropped more often. If the keep probability falls linearly from 1 at the input to $p_L$ at block $L$, block $l$ has $p_l=1-\frac lL(1-p_L)$. With $L=54$ and $p_L=0.5$, the expected number of active blocks is $54-0.5(55/2)=40.25$, so a training step is also cheaper when dropped branches are skipped. In practice the decision is drawn separately for each example, which regularizes more smoothly but saves no computation unless the batch is regrouped. Vision Transformers and ConvNeXt use it as a main regularizer (Chapter 50).

```python
import numpy as np, torch
r13_rng = np.random.default_rng(131)
r13_z = np.linspace(-12, 12, 200001); r13_w = np.exp(-r13_z**2 / 2) / np.sqrt(2 * np.pi) * (r13_z[1] - r13_z[0])
r13_selu = 1.0507 * np.where(r13_z > 0, r13_z, 1.6733 * np.expm1(r13_z))
r13_mean = (r13_w * r13_selu).sum(); r13_var = (r13_w * r13_selu**2).sum() - r13_mean**2
assert abs(r13_mean) < 1e-3 and abs(r13_var - 1) < 1e-3                          # SELU keeps mean 0, variance 1
assert np.allclose(np.maximum(r13_z, -r13_z), np.abs(r13_z))                     # maxout with two pieces
r13_L, r13_pL = 54, 0.5; r13_keep = 1 - np.arange(1, r13_L + 1) / r13_L * (1 - r13_pL)
assert np.isclose(r13_keep.sum(), 40.25)
def drop_path(branch, p, training):                                              # one decision per example
    if not training or p == 1: return branch
    keep = (torch.rand(branch.shape[0], *[1] * (branch.dim() - 1)) < p).to(branch.dtype)
    return branch * keep / p
torch.manual_seed(13); r13_F = torch.full((200000, 1), 5.)
r13_y = 10 + drop_path(r13_F, 0.8, True)
print("outputs", sorted(set(r13_y.flatten().tolist())), f"mean {r13_y.mean():.3f}, variance {r13_y.var():.3f} (theory 15 and {25 * 0.2 / 0.8})")
assert torch.equal(10 + drop_path(r13_F, 0.8, False), torch.full((200000, 1), 15.))
```

## Invariance, equivariance, and weight sharing

A function is invariant to a group of transformations $T_g$ if $f(T_gx)=f(x)$ for all $g$, and equivariant if $`f(T_gx)=T'_gf(x)`$, transforming the output correspondingly. For a token-wise MLP, every token passes through the same function. Change the order of the input tokens and the same output vectors appear in the new order. Summing those vectors erases the order, so the resulting single vector is invariant.

**Deep Sets.** For finite sets of bounded size, under the theorem's domain and representation hypotheses, continuous permutation-invariant functions can be represented in the form

```math
f(X)=\rho\Big(\sum_i\phi(x_i)\Big),
```

with an encoder $\phi$ applied to each element and a decoder $\rho$ applied to the pooled sum (Zaheer et al., 2017). If the encoder always emits 1 in one coordinate, the sum in that coordinate counts elements. A mean or max coordinate has the same value when every record is repeated the same number of times, so either can lose multiplicity. A max can also be determined entirely by one unusually large record. The analogous equivariant layer is $h_i\mapsto\phi(h_i,\sum_jh_j)$, which mixes each element with a symmetric summary of all elements.

**Weight sharing creates equivariance.** A layer is equivariant to a group when its weights are tied according to the group's action. Sharing the same filter at every spatial position makes convolution equivariant to translations: shifting the input shifts the output (Chapter 14). Sharing the same MLP across tokens, or the same message function across graph edges (Chapter 49), gives permutation equivariance. In general, a linear layer commutes with a group action exactly when its weight matrix is invariant under the group's simultaneous action on rows and columns, which forces parameter sharing; this is the starting point of geometric deep learning. Equivariance reduces the number of free parameters and builds in correct generalization across transformations, so the network need not learn separately that a cat in the corner is still a cat.

**Inductive bias versus data.** An MLP on flattened pixels has no notion of locality or translation: it must learn from data that nearby pixels are related and that patterns can move, which requires far more data than a convolutional network. Architectural symmetries are useful only when the task actually has them: a digit classifier should not be invariant to 180° rotations, which turn a 6 into a 9. Data augmentation is an alternative way to approach invariance, learning it approximately from transformed examples instead of building it in exactly. MLP-Mixer (Tolstikhin et al., 2021) showed that MLPs alternating between mixing across patches and across channels can be competitive on images given large data, illustrating the trade-off between built-in bias and data.

## Diagnostics and efficiency

**Activation statistics.** Monitor per-layer means, standard deviations, and fractions of saturated or zero units. Sigmoid or tanh units with pre-activations beyond about $\pm3$ are saturated; ReLU units that are zero on every example of a large batch are dead. A rising dead fraction or exploding pre-activation scale signals a learning rate that is too high or an initialization problem. Logging gradient norms per layer reveals vanishing or exploding gradients.

**Memory.** Parameter memory is fixed by the architecture; activation memory scales with batch size and is the dominant cost during training, since each layer's input must be saved for the weight gradient (Chapter 2). An MLP layer with input $X\in\mathbb{R}^{B\times d_{\text{in}}}$ saves $Bd_{\text{in}}$ values for its weight gradient, plus the pre-activation or a mask for the activation's backward.

**Arithmetic intensity.** A matrix multiplication of $B\times d$ by $d\times d$ performs $2Bd^2$ FLOPs on about $2(2Bd+d^2)$ bytes of 16-bit data, so its arithmetic intensity (FLOPs per byte) grows with $B$ and $d$. Dividing gives $2Bd^2/(4Bd+2d^2)=Bd/(2B+d)$. For $d=4096$ this is about 1 FLOP per byte at $B=1$, 32 at $B=32$ and 1,365 at $B=4096$. Current GPUs need roughly 150 to 300 FLOPs per byte of memory traffic at 16-bit precision to be compute-bound, so a matrix multiplication on one example spends most of its time waiting for the weights to arrive. Large matrix multiplications are compute-bound and run near peak throughput; elementwise operations (activations, bias adds, dropout, normalization) perform a few FLOPs per element and are memory-bound. Fusing elementwise operations into the matrix multiplication's epilogue or into one kernel avoids round trips to memory (Chapters 38 and 39). The two-matrix structure of the MLP also leads to the column-parallel then row-parallel partitioning of tensor parallelism, which needs only one all-reduce per MLP (Chapter 42).

## Training deep networks without normalization layers

BatchNorm couples the examples in a batch, behaves differently in training and inference, and complicates small-batch and distributed training. Several lines of work show that its main benefits can be obtained in other ways, which interviewers use to test whether a candidate knows *why* normalization helps.

The first benefit is control of the residual stream's scale at initialization. In a residual network $x_{l+1}=x_l+\alpha F_l(x_l)$ without normalization, suppose each branch output is uncorrelated with its input and has the same variance. Then the stream's variance multiplies by $1+\alpha^2$ per block: with $\alpha=1$ it doubles every block, a factor $2^L$ after $L$ blocks, while with $\alpha=1/\sqrt L$ it grows by at most $(1+1/L)^L< e$ over the whole network. (With normalized branch inputs, as in pre-norm Transformers, each branch instead adds a fixed amount and the variance grows linearly.) Multiplying each branch by a scalar initialized at zero (SkipInit, ReZero), or scaling the last layer of each branch by $1/\sqrt L$ or initializing it to zero (Fixup), makes every block start as the identity, so the network at initialization is shallow in effect and its signal and gradient scales do not depend on depth. A batch-normalized residual block achieves a similar effect implicitly, because normalization inside the branch downweights the branch relative to the growing skip path.

The second benefit is a smoother optimization landscape and tolerance of large learning rates. Normalizer-free ResNets (NFNets; Brock et al., 2021) replace this with *weight standardization*, which normalizes each output unit's weights to zero mean and unit variance across their fan-in, combined with scaled activations that preserve variance, and *adaptive gradient clipping*, which clips each unit's gradient when its norm exceeds a fixed fraction of the corresponding weight norm. The ratio $\Vert g\Vert/\Vert w\Vert$ is the relative size of an update, so clipping it bounds how much one step can change a unit, independently of the overall loss scale. With these changes, NFNets matched batch-normalized networks on ImageNet with large batches.

Transformers use LayerNorm or RMSNorm, which normalize within a token rather than across a batch and so avoid batch coupling. The same scale-control ideas recur there: pre-norm placement keeps an unnormalized residual stream with normalized branch inputs (Chapter 18), depth-scaled initialization of output projections controls the stream's growth, and QK-normalization controls attention-logit growth. A good interview answer separates the three roles normalization plays: controlling scale at initialization, conditioning the optimization during training, and the batch-noise regularization specific to BatchNorm. Different replacements address different roles.

```python
# Residual-stream variance for zero-mean linear branches with branch scale alpha.
def residual_scale_check():
    import numpy as np
    rng = np.random.default_rng(0)
    d, L = 256, 64
    x0 = rng.normal(size=(512, d))
    def run(alpha):
        x = x0.copy()
        for _ in range(L):
            W = rng.normal(scale=1 / np.sqrt(d), size=(d, d))
            x = x + alpha * x @ W
        return x.var() / x0.var()
    big, small = run(1.), run(1 / np.sqrt(L))
    assert run(0.) == 1. and big > 1e17 and 1.5 < small < 4.
    print('Variance growth after 64 blocks: alpha=1', big, 'alpha=1/sqrt(L)', small, 'bound e =', np.e)
residual_scale_check()
```

The simulation uses random linear branches at initialization, for which the factor $1+\alpha^2$ holds in expectation; ReLU branches add a nonzero mean that accumulates and makes growth faster still; it illustrates the scale argument and says nothing about trained networks.

## Beyond convolution and attention: MLP-Mixer and Kolmogorov–Arnold networks

**MLP-Mixer** (Tolstikhin et al., 2021) splits an image into patches, as a Vision Transformer does, and alternates two multilayer perceptrons: a **token-mixing** MLP applied across patches (the same MLP for every channel, mixing spatial information) and a **channel-mixing** MLP applied across features (the same MLP for every patch). With $P$ patches and $C$ channels, token mixing costs $O(P^2C)$ per layer like attention, but its mixing weights are fixed after training rather than computed from the input. Trained on very large datasets, Mixer reaches accuracy close to convolutional networks and Vision Transformers, which supports the view that the essential ingredients are patching, alternating spatial and channel mixing, residual connections and normalisation, with the specific mixing operator mattering less at scale. Its weaknesses follow from its fixed token mixing: it needs a fixed number of patches (no variable resolution without interpolation), it lacks the input-dependent routing that attention provides, and it is less data-efficient than convolutions, whose locality and translation equivariance are useful priors when data are limited (Chapter 14).

**Kolmogorov–Arnold networks** (KANs, Liu et al., 2024) are motivated by the Kolmogorov–Arnold representation theorem, which states that every continuous function of $n$ variables on a bounded domain can be written as $f(x)=\sum_{q=0}^{2n}\Phi_q\big(\sum_{p=1}^n\phi_{q,p}(x_p)\big)$ with continuous univariate functions. A KAN layer places a learnable univariate function (a B-spline with learnable coefficients) on every edge and sums at the nodes, instead of fixed activations on nodes and linear weights on edges as in an MLP. KANs can fit some smooth low-dimensional scientific functions with fewer parameters and their learned univariate functions can be inspected and sometimes replaced by symbolic formulas; they are slower to train per parameter (spline evaluations do not map onto dense matrix multiplication), and controlled comparisons have not shown advantages over MLPs on standard machine-learning tasks with matched compute. In an interview, the useful point is the trade-off: where to put the non-linearity (nodes or edges) changes parameter efficiency and interpretability, not expressive power in principle, since MLPs are also universal approximators.

## Signal propagation: the mean-field theory of deep networks

The variance arguments behind Xavier and He initialisation track one number per layer, the second moment of the activations. They say nothing about whether a deep network keeps different inputs distinguishable, or whether its gradients have a well-conditioned Jacobian. Mean-field signal propagation answers both questions for wide random networks and turns "good initialisation" into a precise condition (Poole et al., 2016; Schoenholz et al., 2017; Pennington, Schoenholz and Ganguli, 2017; Roberts, Yaida and Hanin, 2022, develop it at book length).

### The length map and the correlation map

Consider a fully connected network of width $n$ with pre-activations $z^{l}=W^{l}\phi(z^{l-1})+b^{l}$, weights drawn independently from $\mathcal N(0,\sigma_w^2/n)$ and biases from $\mathcal N(0,\sigma_b^2)$. As $n\to\infty$, each coordinate of $z^l$ is a sum of many independent terms and is Gaussian by the central limit theorem, so the whole layer is described by its second moments. For one input, the **length** $q^l=\frac1n\Vert z^l\Vert^2$ obeys

```math
q^{l}=\sigma_w^2\thinspace\mathbb{E}_{u\sim\mathcal N(0,1)}\big[\phi(\sqrt{q^{l-1}}\thinspace u)^2\big]+\sigma_b^2,
```

which typically converges to a fixed point $`q^*`$ within a few layers. For two inputs, the **correlation** $c^l=\langle z^l_a,z^l_b\rangle/(nq^l)$ obeys, once the lengths have converged,

```math
c^{l}=\frac{\sigma_w^2\thinspace\mathbb{E}\big[\phi(u_a)\phi(u_b)\big]+\sigma_b^2}{q^*},\qquad u_a=\sqrt{q^*}\thinspace z_1,\quad u_b=\sqrt{q^*}\big(c^{l-1}z_1+\sqrt{1-(c^{l-1})^2}\thinspace z_2\big),
```

with $z_1,z_2$ independent standard normals. Since identical inputs stay identical, $c=1$ is always a fixed point. Its stability is decided by the slope of the correlation map there, obtained by differentiating under the expectation:

```math
\chi_1=\frac{\partial c^{l}}{\partial c^{l-1}}\Big|_{c=1}=\sigma_w^2\thinspace\mathbb{E}\big[\phi'(\sqrt{q^*}\thinspace u)^2\big].
```

The same number controls gradients. The Jacobian of one layer is $D^lW^l$ with $D^l=\mathrm{diag}(\phi'(z^l))$, and for a random vector $v$, $\mathbb{E}\Vert D^lW^lv\Vert^2=\sigma_w^2\thinspace\mathbb{E}[\phi'(z)^2]\Vert v\Vert^2=\chi_1\Vert v\Vert^2$. Back-propagated gradient norms therefore scale like $\chi_1^{L}$ over $L$ layers.

### Order, chaos and the edge between them

If $\chi_1<1$ the network is in the **ordered phase**: $c=1$ is attracting, every pair of inputs becomes perfectly correlated with depth, the output forgets which input it saw, and gradients vanish geometrically. If $\chi_1>1$ the network is **chaotic**: $c=1$ is repelling, nearby inputs decorrelate to a fixed point $`c^*<1`$, the output is an erratic function of the input, and gradients explode. At $\chi_1=1$, the **edge of chaos** or criticality, both signals and gradients propagate over many layers. Near a fixed point the deviation decays like $e^{-l/\xi_c}$ with depth scale $\xi_c=-1/\ln\chi_c$, where $\chi_c$ is the map's slope at the relevant fixed point; Schoenholz et al. showed that networks are trainable only to depths of a few multiples of $\xi_c$, and that $\xi_c$ diverges at criticality. Dropout destroys exact criticality and caps the trainable depth.

For tanh networks, $\chi_1$ depends on both $\sigma_w$ and $\sigma_b$ through $`q^*`$, and the critical line passes through $(\sigma_w,\sigma_b)=(1,0)$. For ReLU, $\mathbb{E}[\mathrm{ReLU}(\sqrt q\thinspace u)^2]=q/2$ and $\mathbb{E}[\mathbf 1(u>0)]=\frac12$, so with $\sigma_b=0$ the length map is $q^l=\frac{\sigma_w^2}{2}q^{l-1}$ and $\chi_1=\sigma_w^2/2$: criticality is exactly He initialisation, $\sigma_w^2=2$, now justified as a condition on the whole Jacobian rather than on one variance. The correlation map of ReLU at criticality is the arc-cosine kernel, $c\mapsto\big(\sqrt{1-c^2}+(\pi-\arccos c)\thinspace c\big)/\pi$, whose slope at $c=1$ equals one, so correlations still converge to one, but only polynomially in depth rather than exponentially. Deep ReLU networks at He initialisation therefore lose the ability to distinguish inputs slowly, one reason that residual connections (which add an identity to every map) remain necessary even at critical initialisation.

The laboratory iterates both maps by Gauss–Hermite quadrature and compares them with simulated networks of width 1,000 and depth 30, starting from two inputs with correlation 0.5. For tanh with $(\sigma_w,\sigma_b)=(0.8,0.3)$ it finds $\chi_1=0.50$ and both prediction and simulation reach correlation 1.000 (ordered); at $(1,0)$, $\chi_1=0.97$ and the correlation stays near its start (predicted 0.44, simulated 0.46); at $(2.5,0.3)$, $\chi_1=1.58$ and the correlation falls to the chaotic fixed point (0.12 predicted, 0.10 simulated). For ReLU at He initialisation the prediction is 0.979 after 30 layers (simulated 0.961), and the map shows $1-c$ falling only to 0.124, 0.009 and 0.002 after 10, 50 and 200 layers from initially orthogonal inputs, a polynomial decay.

### Dynamical isometry

Criticality fixes the *mean* squared singular value of the input–output Jacobian at one; it does not fix their spread. A product of $L$ random matrices can have mean squared singular value one while most singular values are tiny and a few are large, in which case gradients are well scaled on average but badly conditioned. Pennington, Schoenholz and Ganguli (2017) computed the full singular-value spectrum with free probability and found that the spread grows with depth for Gaussian weights with any nonlinearity, that ReLU networks cannot avoid it even with orthogonal weights (each ReLU derivative is a 0–1 mask that discards half the directions), and that tanh networks with *orthogonal* weights at criticality and small $`q^*`$ keep every singular value near one, a property called **dynamical isometry**, which they showed speeds up training of very deep networks. The laboratory reproduces this at width 256 and depth 32. For ReLU, with Gaussian or orthogonal weights, the median singular value is below $10^{-15}$ (the Jacobian has lost about half its rank) while the largest is 7 to 9; for critical tanh with Gaussian weights the median is $10^{-5}$ and the largest 7.5; for critical tanh with orthogonal weights the 10th, 50th and 90th percentiles are 0.74, 0.81 and 0.86.

The theory describes networks at initialisation and in the infinite-width limit. It does not describe what training does to the spectrum, it treats normalisation layers and residual connections only through extensions, and finite width adds fluctuations of relative size about $L/n$. Its lasting results are the criticality condition, the depth scales, and the distinction between average gradient scale and gradient conditioning.

## Width and the parameterisation of hyperparameters

### Why the best learning rate drifts with width

Under the standard parameterisation (SP), every weight matrix is initialised with variance $`1/\mathrm{fan\_in}`$ and all layers share one learning rate. Consider a hidden layer with fan-in $n$ and one step of Adam. Adam's update has entries of size about the learning rate $\eta$ regardless of the gradient's scale, and the update to $W$ is built from the layer's own input $h$ (the gradient is $\delta h^\top$ summed over the batch). The change in the layer's output is therefore

```math
\Delta(Wh)_i=\sum_{j=1}^{n}\Delta W_{ij}h_j=\Theta(\eta\thinspace n),
```

because the $n$ terms are *aligned* with $h$ and add coherently, whereas the initial output $\sum_jW_{ij}h_j$ is $\Theta(1)$ because its terms have random signs and add like $\sqrt n$ terms of size $1/\sqrt n$. A fixed learning rate thus changes features more and more as width grows, until training diverges; the learning rate that works best shrinks roughly like $1/n$. Every architecture search that tunes at small width and trains at large width runs into this drift.

### The maximal-update parameterisation

**One update at two widths.** Take one hidden unit that receives $n$ inputs, all equal to 1. Let its starting weights be $+1/\sqrt n$ or $-1/\sqrt n$ with random signs, so its starting output has a typical size of 1 at every width. Suppose the gradient has the same sign for every weight. Adam's first step then moves each weight by the learning rate $\eta$, all in the same direction, so the output moves by $\eta n$. With $\eta=0.01$:

| Width $n$ | Typical starting output | Output change, same $\eta$ | Output change, $\eta$ divided by $n/4$ |
|---|---|---|---|
| 4 | 1 | $4\times0.01=0.04$ | $4\times0.01=0.04$ |
| 16 | 1 | $16\times0.01=0.16$ | $16\times0.0025=0.04$ |

The random starting terms partly cancel and the update's terms do not. With the same learning rate, a layer four times wider changes four times as much. Dividing the learning rate by the width makes the change equal. Inputs of mixed sign give the same conclusion, because each weight's step takes the sign of its own input and every term again pushes the output the same way.

The output layer needs one more correction. Suppose each of the $n$ hidden units moves by 0.04, in the direction that lowers the loss, which is set by the sign of its output weight. With output weights of size $1/\sqrt n$, these moves change the logit by $n\times0.04/\sqrt n$. That is 0.08 at width 4 and 0.16 at width 16, so it still grows. With output weights of size $2/n$, chosen to agree at width 4, the change is $n\times0.04\times2/n=0.08$ at both widths. This is why the output weights start smaller, by an extra factor of $\sqrt n$. The rules below state the same corrections for every layer.

The maximal-update parameterisation (μP; Yang and Hu's Tensor Programs IV and V) chooses per-layer initialisation scales and learning rates so that, as width grows, every layer's features change by $\Theta(1)$ per step: not more (which would diverge) and not less (which would freeze them, as in the lazy, kernel regime of Chapter 12). For Adam the rules are: input-layer weights with variance $`1/\mathrm{fan\_in}`$ and a width-independent learning rate; hidden weights with variance $`1/\mathrm{fan\_in}`$ and learning rate proportional to $`1/\mathrm{fan\_in}`$, which cancels the $\Theta(\eta n)$ coherence above; and an output layer scaled down by an extra factor of the width (variance $`1/\mathrm{fan\_in}^2`$ or a $`1/\mathrm{fan\_in}`$ multiplier) with learning rate proportional to $`1/\mathrm{fan\_in}`$, so that the logits do not grow with width. Under these rules the optimal learning rate, initialisation scale and several other hyperparameters become approximately independent of width, so they can be tuned on a narrow proxy and transferred. Yang et al. (2022) report transferring hyperparameters tuned on a 40-million-parameter proxy to a 6.7-billion-parameter GPT-3-style model and outperforming the published model, at a tuning cost of 7 percent of pretraining; Wortsman et al. (2023) found that μP reduces the sensitivity of the final loss to the learning rate, one of the instabilities they studied at small scale. Transfer across depth needs additional rules (residual branches scaled with depth), and transfer across training length is not covered by the width argument.

The laboratory measures the root of the argument. A three-layer network with input width 16 and hidden width $n$ takes one Adam step at learning rate $10^{-3}$; under SP the relative change of the second hidden layer's features is 0.038, 0.10, 0.24 and 1.23 for $n=64$, 256, 1,024 and 4,096, growing roughly in proportion to $n$, while under μP's learning-rate and output scaling it is 0.017 at every width.

## Normalisation and the optimiser

### Scale invariance and the effective learning rate

A normalizer can make a loss insensitive to the scale of a weight vector. For example, write $R_\epsilon(x)=x/\sqrt{m_2(x)+\epsilon}$ for RMSNorm before the learned feature scales, with $m_2(x)$ the mean of the squared coordinates. For $c>0$, $m_2(cx)=c^2m_2(x)$, so

```math
R_\epsilon(cx)=\frac{cx}{\sqrt{c^2m_2(x)+\epsilon}}
=\frac{x}{\sqrt{m_2(x)+\epsilon/c^2}}.
```

At $\epsilon=0$ the two outputs coincide for nonzero $x$. With positive $\epsilon$ they can differ. For $x=(3,4)$, $\epsilon=1$ and $c=2$, the first coordinate is $3/\sqrt{13.5}$ before scaling and $3/\sqrt{12.75}$ after scaling. The difference is small when the mean square dominates $\epsilon$. For the weight analysis below, suppose positively scaling $w$ scales the entire input into the normalizer and the resulting unregularized loss has the exact symmetry $L(\alpha w)=L(w)$ for all $\alpha>0$. An unscaled additive bias or a second use of $w$ can break this premise.

Differentiating $L(\alpha w)$ in $\alpha$ at 1 gives $w^\top\nabla L(w)=0$. Differentiating the same identity in $w$ gives $\alpha\nabla L(\alpha w)=\nabla L(w)$ by the chain rule. If $w=r\hat w$ with $r=\Vert w\Vert>0$ and $\Vert\hat w\Vert=1$, then $g=\nabla L(w)=\nabla L(\hat w)/r$. A gradient descent step $w-\eta g$ has unchanged component $w$ along the old direction and a perpendicular component $-\eta g$. Its squared norm is $r^2+\eta^2\Vert g\Vert^2$, which grows when the step is nonzero. Its angle from the old direction is

```math
\arctan\frac{\eta\|g\|}{r}
=\arctan\frac{\eta\|\nabla L(\hat w)\|}{r^2}.
```

For small angles, $\arctan u\approx u$, so $\eta/r^2$ is the effective learning-rate factor for movement along the unit sphere. As the norm grows under plain gradient descent, that factor falls (van Laarhoven, 2017; Arora et al., 2019).

### Weight decay sets an equilibrium, not a regulariser

Weight decay cannot regularise the function of a scale-invariant weight, because shrinking $w$ changes nothing the loss can see. What it does is control the norm, and through it the effective learning rate. With SGD and decoupled decay, $w_{t+1}=(1-\eta\lambda)w_t-\eta g_t$ with $g_t\perp w_t$, so

```math
\Vert w_{t+1}\Vert^2=(1-\eta\lambda)^2\Vert w_t\Vert^2+\eta^2\frac{\Vert\hat g_t\Vert^2}{\Vert w_t\Vert^2},
```

where $\hat g_t$ is the gradient at unit norm. To estimate equilibrium, assume the norm stays close to a fixed radius $r_\star$ and average over the gradient noise. Write $G^2=\mathbb E\Vert\hat g_t\Vert^2$. The shrinkage of the first term is approximately $2\eta\lambda r_\star^2$ when $\eta\lambda$ is small. The second term adds $\eta^2G^2/r_\star^2$ in expectation. Equating the two gives

```math
r_\star^4\approx\frac{\eta G^2}{2\lambda},\qquad
\text{root-mean-square angular step}\approx\frac{\eta G}{r_\star^2}
\approx\sqrt{2\eta\lambda}.
```

The angular estimate uses small rotations and drops the small factor $1-\eta\lambda$ in the along-weight component. Under those approximations, the typical rotation depends on the product $\eta\lambda$. For AdamW the update has a fixed per-coordinate size, so the norm equilibrium is set by the update's magnitude: with $C$ coordinates and momentum $\beta_1$, Kosson, Messmer and Jaggi (2023) derive $\Vert w\Vert_\star=\sqrt{\eta C/(2\lambda)}$ and an expected rotation $\sqrt{2\eta\lambda(1-\beta_1)/(1+\beta_1)}$; the momentum factor appears because momentum makes consecutive updates correlated, so they add coherently in the norm but each one is smaller. The laboratory simulates a scale-invariant weight of dimension 400 driven by gradient noise with $\eta=0.05$ and $\lambda=0.01$: SGD settles at norm 5.623 against the predicted 5.620 and rotates 0.0316 per step against $\sqrt{2\eta\lambda}=0.0316$; AdamW settles at 31.59 against 31.62 and rotates 0.0073 against 0.0073.

The equilibrium view explains several practical facts at once. Learning-rate warmup matters less for normalised layers after the norm has equilibrated; reducing weight decay late in training raises the norm and lowers the effective learning rate, acting like an annealing schedule; and different layers equilibrate at different speeds, which Kosson et al. propose to balance directly by constraining each layer's rotation. It also connects to attention-logit growth (Chapter 18): query and key projections feed a bilinear score, not a normalisation, so they are *not* scale-invariant, their norms set the attention temperature, and weight decay there acts as a genuine bound on that temperature.

## Normalisation in deep Transformers: placement, depth and outliers

### Post-norm, pre-norm and the gradient at initialisation

Xiong et al. (2020) used mean-field arguments to compare the two classical placements at initialisation. In post-norm, $x_{l+1}=\mathrm{LN}(x_l+F(x_l))$, the expected gradients of the parameters near the output are large, so a large learning rate is unstable until the model leaves its initial state; this is the theoretical reason post-norm Transformers need learning-rate warmup. In pre-norm, $x_{l+1}=x_l+F(\mathrm{LN}(x_l))$, the gradients are well behaved at initialisation and decrease with depth, and pre-norm models can train without warmup. DeepNet (Wang et al., 2022) kept post-norm but up-weighted the residual and down-scaled the branch initialisation, $x_{l+1}=\mathrm{LN}(\alpha x_l+F(x_l))$ with branch weights initialised with gain $\beta$; for an $M$-layer decoder-only model they derive $\alpha=(2M)^{1/4}$ and $\beta=(8M)^{-1/4}$ from the requirement that one optimiser step changes the model's output by a bounded amount independent of depth, and trained 1,000-layer Transformers this way.

### The pre-norm residual stream grows, and deep layers fade

In pre-norm, each branch receives a normalised input and so adds an update of roughly fixed size to an unnormalised stream. If the updates are uncorrelated with the stream and each other, the stream's variance grows linearly with depth, $v_l\approx v_0+l\thinspace u$, and the relative size of block $l$'s update, $\sqrt{u/v_l}$, falls like $1/\sqrt l$. This calculation bounds the typical update size relative to the stream under the stated assumptions. Measuring a block Jacobian is a separate check. For example, the scalar branch $F(x)=\delta\sin(x/\delta)$ is bounded in size by $\delta$, yet $F'(0)=1$ and the residual block has derivative 2 there. Several 2024–2025 studies measured skip and removal effects in trained pre-norm language models and found that some deep layers could be removed with little loss. Sun et al. (2025) call this the curse of depth, attribute it to pre-norm's output-variance growth, and propose LayerNorm scaling, which multiplies the normalised input of block $l$ by $1/\sqrt l$, reporting consistent pretraining gains from 130 million to 7 billion parameters. Li, Yin and Liu (2024, Mix-LN) apply post-norm to early layers and pre-norm to deeper ones to equalise gradient norms across depth, with gains from 70 million to 7 billion parameters. Kim et al. (2025, Peri-LN) analyse the placement that normalises both the input and the *output* of each sublayer, $`x_{l+1}=x_l+\mathrm{LN}_{\mathrm{out}}(F(\mathrm{LN}_{\mathrm{in}}(x_l)))`$, used without much discussion in several open models (Gemma 2 and 3 apply such "sandwich" norms; OLMo 2 normalises sublayer outputs instead of inputs), and report more balanced variance growth and steadier gradients up to 3.2 billion parameters. Output normalisation also prevents one sublayer from writing an arbitrarily large update into the stream, which bears on the next topic.

The laboratory initialises 48 random feed-forward blocks of width 256 with weights of standard deviation 0.02 and compares three placements. With pre-norm, the stream's RMS goes from 0.99 to 1.25 and the branch-to-stream ratio falls from 0.11 at layer 1 to 0.089 at layer 48; with peri-norm, each block adds a unit-RMS update, the stream grows from 1.41 to 7.0 and the ratio falls from 1.02 to 0.14, the clean $1/\sqrt l$ law; with LayerNorm scaling the ratio falls fastest, to 0.015, because the method multiplies every branch input by $1/\sqrt l$ by design. The comparison is at initialisation with small weights; LayerNorm scaling targets the variance that builds up during training, which this toy does not reproduce.

### Massive activations, and normalisers that are not normalisers

Sun et al. (2024) found that trained language models contain a handful of activations up to about 100,000 times larger than the rest, in fixed residual-stream coordinates and on a few tokens such as the first one, nearly constant across inputs. They act as fixed biases and concentrate attention on their tokens, which links them to attention sinks (Chapter 16). For a normaliser they are decisive: the root mean square of such a token is dominated by one coordinate, so dividing by it squashes every other coordinate of that token. Zhu et al. (2025) observed that LayerNorm in trained Transformers therefore implements, channel by channel, an S-shaped map: nearly linear for typical tokens and saturating for extreme ones. They replaced every normalisation layer by Dynamic Tanh, $\mathrm{DyT}(x)=\gamma\odot\tanh(\alpha x)+\beta$ with a learned scalar $\alpha$, an elementwise operation with no reduction across features, and report matching or exceeding normalised models across vision, speech, diffusion and language, mostly without retuning; for language models the initial value of $\alpha$ had to be tuned and depended mainly on width. At the opposite extreme, nGPT (Loshchilov et al., 2024) normalises *everything*: embeddings, the hidden state and the rows of every weight matrix lie on the unit hypersphere, and each sublayer moves the hidden state by a learned, normalised interpolation toward its output; the authors report reaching a given accuracy in 4 to 20 times fewer training steps, depending on sequence length. Both are recent, single-group results whose generality at frontier scale is not yet established; they are useful in an interview as evidence about what normalisation does (bounding extreme values; fixing scale so the optimiser acts on directions) rather than as settled recipes.

## Equivariant linear layers: the parameter-tying theorem

The statement above that weight sharing creates equivariance has an exact form for permutations. A linear map $L:\mathbb{R}^n\to\mathbb{R}^n$ is permutation-equivariant if $LP=PL$ for every permutation matrix $P$. Writing this entrywise, $L_{\pi(i)\pi(j)}=L_{ij}$ for every permutation $\pi$. Any diagonal position can be moved to any other by some permutation, and any off-diagonal position to any other, so all diagonal entries are equal and all off-diagonal entries are equal:

```math
L=a\thinspace I+b\thinspace\mathbf 1\mathbf 1^\top .
```

The matrix $I$ commutes with every $P$, and $P\mathbf 1=\mathbf 1$, so $\mathbf 1\mathbf 1^\top$ does too. For $n\ge2$ they give two distinct directions in the space of equivariant maps. When $n=1$, both matrices are $[1]$, so the space is one-dimensional.

With $c_{\mathrm{in}}$ input and $c_{\mathrm{out}}$ output channels at each element, let $A,B$ be $c_{\mathrm{out}}\times c_{\mathrm{in}}$ matrices. There is one common diagonal block $A+B$ and one common off-diagonal block $B$. The output at element $i$ is $Ax_i+B\sum_j x_j$. Equivalently, the matrix is $I\otimes A+\mathbf 1\mathbf 1^\top\otimes B$, where the Kronecker product $\otimes$ replaces each scalar entry of its first argument by that scalar times its second argument. For one element only $A+B$ matters. The laboratory solves the matrix commutation equations for five elements and finds two degrees of freedom in the scalar case and $2\cdot2\cdot3=12$ with two input and three output channels.

### Check an equivariant layer with a broken control

Let $x=(1,3,7)$ and swap the first and last entries with permutation $P$. The tied rule $Lx=2x+(\sum_i x_i)\mathbf 1$ gives $(13,17,25)$. Applying the swap after the rule gives $(25,17,13)$. Swapping first keeps the sum at 11, and applying the rule to $(7,3,1)$ gives $(25,17,13)$ again. Now give the three positions fixed multipliers $(1,2,3)$. Applying these multipliers after the swap gives $(7,6,3)$. Applying them before the swap gives $(1,6,21)$, which becomes $(21,6,1)$ after the swap. One such failure disproves equivariance. The tied rule works for every permutation because each position uses the same local multiplier and the same shared sum.

Two qualifications complete the Deep Sets theorem quoted earlier. Wagstaff et al. (2019) showed that a continuous sum representation that can express every invariant function in their scalar-element setting needs a latent dimension at least as large as the maximum set size. Smaller dimensions can suffice for particular targets, such as a sum of scalar values. And the same parameter-counting method applies to any finite group acting on the indices: the equivariant linear maps are the matrices invariant under the group's simultaneous action on rows and columns, and their number is the number of orbits of that action on index pairs, which is the starting point for group-equivariant convolutions (Chapter 14) and for graph networks (Chapter 49).

## Implementation laboratory

```python
import torch, math
torch.manual_seed(0)

# Variance propagation through 50 ReLU layers: Xavier shrinks, He preserves.
def forward_std(init, depth=50, width=512):
    h = torch.randn(1024, width)
    for _ in range(depth):
        std = math.sqrt(2.0 / (width + width)) if init == "xavier" else math.sqrt(2.0 / width)
        h = torch.relu(h @ (torch.randn(width, width) * std))
    return h.pow(2).mean().sqrt().item()
print("RMS activation after 50 layers: xavier", forward_std("xavier"), " he", forward_std("he"))

# A two-layer MLP with a manual backward pass, checked against autograd.
B, D, H, K = 64, 20, 32, 5
X = torch.randn(B, D, dtype=torch.float64); y = torch.randint(0, K, (B,))
W1 = (torch.randn(D, H, dtype=torch.float64) * math.sqrt(2 / D)).requires_grad_()
b1 = torch.zeros(H, dtype=torch.float64, requires_grad=True)
W2 = (torch.randn(H, K, dtype=torch.float64) * math.sqrt(1 / H)).requires_grad_()
b2 = torch.zeros(K, dtype=torch.float64, requires_grad=True)
Z1 = X @ W1 + b1; A1 = torch.nn.functional.gelu(Z1); logits = A1 @ W2 + b2
loss = torch.nn.functional.cross_entropy(logits, y); loss.backward()
with torch.no_grad():
    P = torch.softmax(logits, 1); G = P.clone(); G[torch.arange(B), y] -= 1; G /= B   # dL/dlogits
    gW2 = A1.T @ G; gb2 = G.sum(0); gA1 = G @ W2.T
    Phi = 0.5 * (1 + torch.erf(Z1 / math.sqrt(2))); phi = torch.exp(-Z1**2 / 2) / math.sqrt(2 * math.pi)
    gZ1 = gA1 * (Phi + Z1 * phi)                         # d GELU/dz = Phi(z) + z phi(z)
    gW1 = X.T @ gZ1; gb1 = gZ1.sum(0)
print(all(torch.allclose(a, b) for a, b in [(gW1, W1.grad), (gb1, b1.grad), (gW2, W2.grad), (gb2, b2.grad)]))

# BatchNorm forward in training and evaluation modes, matching torch.nn.BatchNorm1d.
bn = torch.nn.BatchNorm1d(8, momentum=0.1)
x = torch.randn(32, 8) * 3 + 2
out = bn(x)
manual = (x - x.mean(0)) / torch.sqrt(x.var(0, unbiased=False) + bn.eps)
print(torch.allclose(out, manual, atol=1e-5))
print(torch.allclose(bn.running_mean, 0.1 * x.mean(0)), torch.allclose(bn.running_var, 0.9 + 0.1 * x.var(0, unbiased=True)))
bn.eval(); single = bn(x[:1])                            # uses running statistics, not batch statistics
print(single.shape, torch.isfinite(single).all().item())

# Inverted dropout preserves the expectation.
p = 0.3; h = torch.ones(1_000_000)
mask = (torch.rand_like(h) > p).float()
print("mean after inverted dropout:", (h * mask / (1 - p)).mean().item())

# Deep Sets: sum pooling makes the model permutation invariant.
phi = torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.ReLU(), torch.nn.Linear(16, 16))
rho = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
S = torch.randn(10, 3); perm = torch.randperm(10)
print(torch.allclose(rho(phi(S).sum(0)), rho(phi(S[perm]).sum(0)), atol=1e-6))
```

### Laboratory: signal propagation, width scaling and normalisation theory

The block below iterates the mean-field length and correlation maps and compares them with simulated wide networks in the ordered, critical and chaotic phases and for ReLU at He initialisation; computes the singular values of input–output Jacobians for four initialisations; simulates scale-invariant weights under SGD and AdamW with weight decay and compares the equilibrium norm and rotation with the formulas; measures the feature change of one Adam step across widths under SP and μP; compares residual-stream growth under pre-norm, peri-norm and LayerNorm scaling; and solves for the permutation-equivariant linear maps. Every number quoted in the sections above is printed here. Each check uses its own seed; the block takes about 6 seconds on a CPU.

```python
# Signal-propagation and normalisation theory checks: mean-field length and correlation maps,
# Jacobian spectra, weight-decay equilibrium for scale-invariant weights, the muP update scaling,
# residual-stream growth under three normalisation placements, and equivariant linear layers.
import math
import numpy as np
import torch

p13_gh_x, p13_gh_w = np.polynomial.hermite_e.hermegauss(80)
p13_gh_w = p13_gh_w / p13_gh_w.sum()                        # E[f(z)], z ~ N(0, 1)


def p13_mean_field(phi, sw, sb, q0=1.0, c0=0.5, layers=30):
    """Iterate the length map and the correlation map of a wide random network."""
    q, c, qs, cs = q0, c0, [], []
    for _ in range(layers):
        z1 = p13_gh_x[:, None]; z2 = p13_gh_x[None, :]
        u1 = math.sqrt(q) * z1; u2 = math.sqrt(q) * (c * z1 + math.sqrt(max(1 - c * c, 0)) * z2)
        q_new = sw ** 2 * (p13_gh_w * phi(math.sqrt(q) * p13_gh_x) ** 2).sum() + sb ** 2
        cov = sw ** 2 * (p13_gh_w[:, None] * p13_gh_w[None, :] * phi(u1) * phi(u2)).sum() + sb ** 2
        q, c = q_new, cov / q_new
        qs.append(q); cs.append(c)
    return np.array(qs), np.array(cs)


def p13_lab_mean_field():
    rng = np.random.default_rng(1301)
    n, L = 1000, 30
    cases = [("tanh ordered", np.tanh, 0.8, 0.3), ("tanh critical", np.tanh, 1.0, 0.0),
             ("tanh chaotic", np.tanh, 2.5, 0.3), ("relu He", lambda x: np.maximum(x, 0), math.sqrt(2), 0.0)]
    for name, phi, sw, sb in cases:
        qs, cs = p13_mean_field(phi, sw, sb, layers=L)
        x = rng.normal(size=(2, n)); x[1] = 0.5 * x[0] + math.sqrt(0.75) * x[1]
        h = x.copy()                                         # pre-activations with q0 = 1, c0 = 0.5
        for _ in range(L):
            W = rng.normal(size=(n, n)) * sw / math.sqrt(n); b = rng.normal(size=n) * sb
            h = phi(h) @ W.T + b
        c_sim = (h[0] @ h[1]) / math.sqrt((h[0] @ h[0]) * (h[1] @ h[1]))
        dphi = (lambda z: 1 - np.tanh(z) ** 2) if phi is np.tanh else (lambda z: (z > 0).astype(float))
        chi1 = sw ** 2 * (p13_gh_w * dphi(math.sqrt(qs[-1]) * p13_gh_x) ** 2).sum()
        print(f"A {name:14s}: q* {qs[-1]:.3f}, chi_1 {chi1:.3f}, correlation after {L} layers "
              f"predicted {cs[-1]:.3f}, simulated {c_sim:.3f}")
    _, cr = p13_mean_field(lambda x: np.maximum(x, 0), math.sqrt(2), 0.0, c0=0.0, layers=200)
    print("A relu He: 1 - c after 10, 50, 200 layers:", [f"{1 - cr[k - 1]:.4f}" for k in (10, 50, 200)])


def p13_lab_jacobian_spectrum():
    rng = np.random.default_rng(1302)
    n, L = 256, 32
    def run(phi, dphi, sw, orthogonal, q0):
        h = rng.normal(size=n) * math.sqrt(q0); J = np.eye(n)
        for _ in range(L):
            if orthogonal:
                Q, R = np.linalg.qr(rng.normal(size=(n, n))); W = sw * Q * np.sign(np.diag(R))
            else:
                W = rng.normal(size=(n, n)) * sw / math.sqrt(n)
            z = W @ h
            J = (dphi(z)[:, None] * W) @ J; h = phi(z)
        s = np.linalg.svd(J, compute_uv=False)
        return np.mean(s ** 2), np.percentile(s, [10, 50, 90]), s.max()
    relu, drelu = (lambda z: np.maximum(z, 0)), (lambda z: (z > 0).astype(float))
    tanh, dtanh = np.tanh, (lambda z: 1 - np.tanh(z) ** 2)
    for name, args in [("relu, Gaussian, He", (relu, drelu, math.sqrt(2), False, 1.0)),
                       ("relu, orthogonal, He", (relu, drelu, math.sqrt(2), True, 1.0)),
                       ("tanh, Gaussian, critical", (tanh, dtanh, 1.0, False, 0.01)),
                       ("tanh, orthogonal, critical", (tanh, dtanh, 1.0, True, 0.01))]:
        m2, pct, smax = run(*args)
        print(f"B {name:27s}: mean squared singular value {m2:5.3f}; singular values 10/50/90th percentile "
              f"{pct[0]:.2e}/{pct[1]:.2e}/{pct[2]:.2e}, largest {smax:.2e}")


def p13_lab_weight_decay_equilibrium():
    # Scale-invariant loss: gradients are orthogonal to w and scale like 1/||w||. Pure-noise gradients.
    rng = np.random.default_rng(1303)
    C, eta, lam, sigma, steps = 400, 0.05, 0.01, 1.0, 20000
    for opt in ("sgd", "adamw"):
        w = rng.normal(size=C) * 0.1; m = np.zeros(C); v = np.zeros(C); angles = []
        for t in range(1, steps + 1):
            wh = w / np.linalg.norm(w); xi = sigma * rng.normal(size=C)
            g = (xi - wh * (wh @ xi)) / np.linalg.norm(w)
            if opt == "sgd":
                u = g
            else:
                m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
                u = (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-12)
            w_new = (1 - eta * lam) * w - eta * u
            if t > steps // 2:
                angles.append(math.acos(np.clip(w @ w_new / (np.linalg.norm(w) * np.linalg.norm(w_new)), -1, 1)))
            w = w_new
        if opt == "sgd":
            pred = (eta * (C - 1) * sigma ** 2 / (2 * lam)) ** 0.25
        else:
            pred = math.sqrt(eta * C / (2 * lam))
        rot = math.sqrt(2 * eta * lam) * (1.0 if opt == "sgd" else math.sqrt(0.1 / 1.9))
        print(f"C {opt:5s}: equilibrium ||w|| {np.linalg.norm(w):6.3f} (predicted {pred:6.3f}); "
              f"angular update per step {np.mean(angles):.4f} (predicted {rot:.4f})")


def p13_mup_by_hand(eta=0.01, base=4):
    # One unit with n inputs equal to 1 and one Adam step on a loss whose gradient is the same for every weight.
    for n in (4, 16):
        for name, lr in (("same rate", eta), ("rate / width", eta * base / n)):
            w = torch.zeros(n, dtype=torch.float64, requires_grad=True); opt = torch.optim.Adam([w], lr=lr)
            (-w.sum()).backward(); opt.step(); moved = w.sum().item()
            assert abs(moved - lr * n) < 1e-6
            print(f"by hand, width {n}, {name}: output change {moved:.3f}")
        print(f"   logit change with output weights 1/sqrt(n): {n * 0.04 / math.sqrt(n):.2f}, with 2/n: {n * 0.04 * 2 / n:.2f}")


def p13_lab_mup():
    # One Adam step: how much do second-hidden-layer features move, as a function of width?
    torch.manual_seed(1304)
    gen = torch.Generator().manual_seed(1304)
    d_in, base, eta = 16, 64, 1e-3
    x = torch.randn(256, d_in, generator=gen); y = torch.randn(256, 1, generator=gen)
    for param in ("SP", "muP"):
        out = []
        for n in (64, 256, 1024, 4096):
            W1 = (torch.randn(n, d_in, generator=gen) / math.sqrt(d_in)).requires_grad_()
            W2 = (torch.randn(n, n, generator=gen) / math.sqrt(n)).requires_grad_()
            std3 = 1 / math.sqrt(n) if param == "SP" else 1 / n     # muP: output layer scaled by 1/width
            W3 = (torch.randn(1, n, generator=gen) * std3).requires_grad_()
            lr_hidden = eta if param == "SP" else eta * base / n   # muP (Adam): hidden LR ~ 1/fan_in
            opt = torch.optim.Adam([{"params": [W1], "lr": eta}, {"params": [W2, W3], "lr": lr_hidden}])
            def feats():
                return torch.relu(torch.relu(x @ W1.T) @ W2.T)
            h0 = feats().detach()
            loss = ((feats() @ W3.T - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
            dh = (feats().detach() - h0).pow(2).mean().sqrt() / h0.pow(2).mean().sqrt()
            out.append(f"{dh.item():.4f}")
        print(f"D {param:3s}: relative change of hidden features after one Adam step, widths 64/256/1024/4096: {out}")


def p13_lab_depth_growth():
    torch.manual_seed(1305)
    gen = torch.Generator().manual_seed(1305)
    d, L, B = 256, 48, 64
    Ws = [(torch.randn(4 * d, d, generator=gen) * 0.02, torch.randn(d, 4 * d, generator=gen) * 0.02) for _ in range(L)]
    rms = lambda z: z / z.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
    def mlp(z, W):
        return torch.nn.functional.gelu(z @ W[0].T) @ W[1].T
    x0 = torch.randn(B, d, generator=gen)
    for name in ("pre-LN", "peri-LN", "LN-scaling"):
        x = x0.clone(); ratios = []; norms = []
        for l, W in enumerate(Ws, start=1):
            if name == "pre-LN":
                f = mlp(rms(x), W)
            elif name == "peri-LN":
                f = rms(mlp(rms(x), W))
            else:
                f = mlp(rms(x) / math.sqrt(l), W)
            ratios.append((f.norm(dim=-1) / x.norm(dim=-1)).mean().item()); x = x + f
            norms.append(x.pow(2).mean().sqrt().item())
        print(f"E {name:10s}: stream RMS after layers 1/12/48: {norms[0]:.3f}/{norms[11]:.3f}/{norms[47]:.3f}; "
              f"branch-to-stream ratio at layers 1/12/48: {ratios[0]:.4f}/{ratios[11]:.4f}/{ratios[47]:.4f}")


def p13_lab_equivariant_layers():
    x = np.array([1, 3, 7])
    order = np.array([2, 1, 0])
    tied = 2 * np.eye(3, dtype=int) + np.ones((3, 3), dtype=int)
    position_weighted = np.diag([1, 2, 3])
    np.testing.assert_array_equal(tied @ x[order], (tied @ x)[order])
    np.testing.assert_array_equal(position_weighted @ x[order], [7, 6, 3])
    np.testing.assert_array_equal((position_weighted @ x)[order], [21, 6, 1])

    # Solve P L = L P for all transpositions: the solution space of permutation-equivariant maps.
    n = 5
    def null_dim(c_in, c_out):
        dim = n * c_in * n * c_out; rows = []
        for i in range(n - 1):
            P = np.eye(n); P[[i, i + 1]] = P[[i + 1, i]]
            Pi, Po = np.kron(P, np.eye(c_in)), np.kron(P, np.eye(c_out))
            # vec(Po L - L Pi) = (I kron Po - Pi^T kron I) vec(L), column-major vec
            rows.append(np.kron(np.eye(n * c_in), Po) - np.kron(Pi.T, np.eye(n * c_out)))
        A = np.vstack(rows)
        return dim - np.linalg.matrix_rank(A)
    print(f"F permutation-equivariant linear maps on R^5: dimension {null_dim(1, 1)} (aI + b11^T); "
          f"with 2 input and 3 output channels: {null_dim(2, 3)} (= 2 x 2 x 3)")
    assert null_dim(1, 1) == 2 and null_dim(2, 3) == 12


for p13_lab in (p13_lab_mean_field, p13_lab_jacobian_spectrum, p13_lab_weight_decay_equilibrium,
                p13_mup_by_hand, p13_lab_mup, p13_lab_depth_growth, p13_lab_equivariant_layers):
    p13_lab()
```

## Interview questions with model answers

**"Why can't we initialize all weights to zero?"** All units in a layer would compute the same output and receive the same gradient, so they would stay identical forever; with ReLU, most gradients would be exactly zero. Random initialization breaks the symmetry.

**"Derive He initialization."** For $z=\sum_jW_jh_j$ with independent zero-mean weights, $\mathrm{Var}(z)=n\sigma_W^2\mathbb{E}[h^2]$. ReLU of a symmetric pre-activation keeps half the second moment, $\mathbb{E}[h^2]=\frac12\mathrm{Var}(z_{\text{prev}})$, so preserving variance needs $\sigma_W^2=2/n$.

**"BatchNorm versus LayerNorm?"** BatchNorm normalizes each feature across the batch, behaves differently in training and inference, and depends on batch size; it suits CNNs with large batches. LayerNorm normalizes each example across its features, behaves identically in training and inference, and suits Transformers and variable-length sequences.

**"Why does BatchNorm help, if not by reducing internal covariate shift?"** Evidence points to a smoother loss landscape allowing larger learning rates, scale invariance of the preceding weights interacting with weight decay, and regularization from batch noise.

**"Multi-class or multi-label: which output layer?"** Softmax with categorical cross-entropy when exactly one class applies; one sigmoid and a binary cross-entropy term per label when several can apply.

**"Is an MLP permutation invariant?"** It depends on which axis is permuted and on pooling: a token-wise MLP is equivariant along the token axis, becomes invariant after symmetric pooling, and an MLP on a flattened input is neither.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Questions about initialization, normalization, and regularization layers are common in research-engineer and research-scientist interviews because they connect theory (signal propagation) with practice (debugging a run).

**Q1 (debugging). "What should the loss of a $K$-class classifier be at initialization, and what does it mean if it is much higher?"** With a sensible initialization the logits are small and roughly equal, so the predicted distribution is near uniform and the cross-entropy is $\ln K$: $2.30$ for 10 classes, $6.91$ for 1,000, and about $10.8$ for a 50,000-token vocabulary. A much larger initial loss means the logits have a large scale at initialization, so the network is confidently wrong on many examples. The usual causes are output-layer weights that are too large, a missing $1/\sqrt{d}$ scaling, or inputs that were not normalized. It wastes the first part of training on shrinking logits and can destabilize it. Common fixes are to zero-initialize or down-scale the final layer, and to initialize the output bias to the log class frequencies when classes are imbalanced, so that the initial predictions match the base rates. Checking the initial loss against $\ln K$ is one of the cheapest sanity checks in deep learning, and an interviewer who asks this wants to hear the number.

**Q2 (math). "Derive Xavier (Glorot) initialization."** For a linear layer $y=Wx$ with $n_{\text{in}}$ inputs, independent zero-mean weights of variance $v$, and inputs of variance $\sigma_x^2$, each output has variance $n_{\text{in}}v\sigma_x^2$. Keeping the forward variance constant requires $v=1/n_{\text{in}}$. In the backward pass, $\partial L/\partial x=W^\top\partial L/\partial y$, and the same argument requires $v=1/n_{\text{out}}$ to keep gradient variance constant. Glorot and Bengio compromised with $v=2/(n_{\text{in}}+n_{\text{out}})$, which for a uniform distribution means bounds $\pm\sqrt{6/(n_{\text{in}}+n_{\text{out}})}$. The derivation assumes activations that are linear near zero, as tanh is; because tanh also contracts larger inputs, the signal still shrinks slowly at the Xavier scale (in the laboratory the activation standard deviation falls to $0.13$ after 30 tanh layers of width 512, collapses to zero at half the scale, and saturates near $0.73$ at twice the scale). For ReLU, half the inputs are zeroed, which halves the second moment, so He initialization uses $v=2/n_{\text{in}}$ (the derivation in this chapter's main text). Transformers typically use a small fixed standard deviation such as $0.02$ together with a scaling of residual-output projections by $1/\sqrt{2L}$ (Q6).

**Q3 (depth). "How does dropout behave at training and test time, and why does it interact badly with batch normalization?"** During training, each unit is zeroed with probability $p$ and the survivors are multiplied by $1/(1-p)$ ("inverted dropout"), so the expected activation is unchanged and nothing needs to be rescaled at test time, when dropout is switched off. Dropout can be read as training an exponential ensemble of subnetworks with shared weights and averaging them approximately at test time, or as adaptive regularization that discourages co-adaptation. Its interaction with batch normalization is a variance shift: dropout changes the variance of activations, not only their mean, by a factor of $1/(1-p)$ for the kept units' contribution, so BatchNorm's running variance, accumulated with dropout active, does not match the test-time variance without dropout (Li et al., 2019). The usual remedies are to place dropout only after the last BatchNorm layer or to use smaller rates. Modern large language models usually train with no dropout at all, because with a single pass over enormous data, overfitting is not the problem dropout solves.

**Q4 (debugging). "A model with BatchNorm performs well in training but badly in evaluation. What do you check?"** In training mode BatchNorm normalizes with the current batch's statistics; in evaluation mode it uses running averages accumulated during training. Discrepancies come from forgetting to call `model.eval()` (or calling it during training), from very small batches whose statistics are noisy, from non-i.i.d. batches (for example, batches containing a single class or a single domain), from running statistics that were never updated because the model was trained with frozen BN layers or in evaluation mode, and from a distribution shift between training and evaluation data. Fine-tuning a pretrained model on a small dataset with small batches is the classic case; freezing BN statistics or replacing BatchNorm by GroupNorm or LayerNorm avoids it. A useful diagnostic is to evaluate the model in training mode on large evaluation batches: if that recovers performance, the running statistics are the problem, and recalibrating them by a forward pass over training data in training mode without gradient updates fixes it.

**Q5 (depth). "What does RMSNorm drop compared with LayerNorm, and why is that acceptable?"** LayerNorm computes $\gamma\odot(x-\mu)/\sqrt{\sigma^2+\epsilon}+\beta$ over the feature dimension. RMSNorm computes $\gamma\odot x/\sqrt{\frac1d\sum_ix_i^2+\epsilon}$: no mean subtraction and no bias. It is cheaper, one reduction instead of two, which matters because normalization is memory-bound, and in practice it trains as well as LayerNorm in Transformers (Zhang and Sennrich, 2019). The re-centering seems to contribute little, since the following linear layer can absorb a mean, while the re-scaling is what stabilizes training. Both are invariant to positive rescaling in the idealized case $\epsilon=0$ when their denominators are nonzero. With finite $\epsilon$, the invariance is approximate when the variance or mean square is large relative to $\epsilon$. LayerNorm's centering removes a shift that adds the same constant to every feature. A frequent follow-up asks why normalization is computed in float32 even in bfloat16 training: the sum of squares over thousands of features loses precision in bfloat16 (Chapter 6).

**Q6 (depth). "Pre-norm or post-norm Transformer blocks: what is the difference, and why do large models use pre-norm?"** Post-norm, as in the original Transformer, computes $x_{\ell+1}=\mathrm{LN}(x_\ell+F(x_\ell))$; pre-norm computes $x_{\ell+1}=x_\ell+F(\mathrm{LN}(x_\ell))$. In pre-norm the residual stream is an unnormalized sum of the block outputs, so there is an identity path from the loss to every layer and gradients at initialization are well behaved for any depth. Post-norm passes every gradient through a chain of normalizations, and its gradients near the output are larger, so it needs learning-rate warmup and becomes unstable at depth (Xiong et al., 2020, derive this for full Transformer layers; the laboratory's toy stack of 48 linear residual sublayers shows only that gradients reach the first layer under both arrangements and does not reproduce the output-layer effect). Pre-norm has its own drawback: the residual stream grows with depth, so later layers contribute relatively less ("representation collapse" of late layers is debated), which is why GPT-2 scales residual-output projections by $1/\sqrt{2L}$ at initialization and why some recent models add a normalization after each sublayer as well (sandwich or "peri-norm" variants). Post-norm models, when they can be trained, sometimes reach slightly better final quality.

**Q7 (depth). "Why do some ReLU units die, and how do you detect and prevent it?"** A ReLU unit whose pre-activation is negative for every input outputs zero and receives zero gradient, so it never recovers. Units die when a large update, typically from a high learning rate or a large negative bias update, pushes their weights into a region where they are inactive on the whole data distribution. Detect it by logging the fraction of units that are never active over a large batch, per layer. Prevention: smaller learning rates or warmup, careful initialization, normalization layers before the activation, and activations that do not have a zero-gradient region, such as leaky ReLU, ELU, GELU, or SiLU. GELU and SiLU, $x\Phi(x)$ and $x\sigma(x)$, are smooth, non-monotonic near zero, and standard in Transformers, where the gated variants (SwiGLU) perform best (Q8).

**Q8 (math). "SwiGLU uses three weight matrices instead of two. How do you keep the parameter count equal to a standard MLP with hidden size $4d$?"** A standard MLP has two matrices of size $d\times4d$, so $8d^2$ parameters. SwiGLU computes $W_2(\mathrm{SiLU}(W_1x)\odot W_3x)$ with $W_1,W_3\in\mathbb{R}^{h\times d}$ and $W_2\in\mathbb{R}^{d\times h}$, so $3dh$ parameters. Setting $3dh=8d^2$ gives $h=8d/3$, about $2.67d$, which is then rounded to a multiple of 64 or 256 for efficient matrix multiplication; LLaMA-style models use this rule. The gating multiplies two linear projections elementwise, which lets the block compute products of features and has been found empirically to improve quality per parameter (Shazeer, 2020). Compute per token scales with the parameter count, so the matched configuration is also matched in FLOPs.

**Q9 (math). "What does label smoothing do to the optimal logits?"** With smoothing $\epsilon$ and $K$ classes, the target is $q=(1-\epsilon)y+\epsilon/K$. The cross-entropy $-\sum_kq_k\log p_k$ is minimized over $p$ at $p=q$, so the optimal predicted probability of the correct class is $1-\epsilon+\epsilon/K$ and every other class gets $\epsilon/K$. The optimal logit gap between the correct class and any other is therefore $\log((1-\epsilon+\epsilon/K)/(\epsilon/K))$, finite, whereas without smoothing it is infinite. For $\epsilon=0.1$ and $K=1000$ the gap is about $9.1$. Label smoothing thus prevents logits from growing without bound, improves calibration in many cases, and was used in the original Transformer. Its known side effect is that it pulls representations of examples of the same class into tighter clusters and erases information about similarities between classes, which can hurt knowledge distillation from the smoothed model (Müller et al., 2019).

**Q10 (math). "Why can depth be exponentially more efficient than width?"** Composition multiplies the number of linear pieces. The "tent" map $t(x)=2\min(x,1-x)$ on $[0,1]$ can be written with two ReLUs, and composing it $k$ times gives a sawtooth with $2^k$ linear pieces from $O(k)$ units in $k$ layers. A one-hidden-layer ReLU network with $m$ units on the real line is piecewise linear with at most $m+1$ pieces, so representing the same sawtooth needs about $2^k$ units. Telgarsky (2016) turned this into a separation theorem: there are functions computable by networks of depth $O(k^3)$ and polynomial size that require exponential width to approximate with depth $O(k)$. Universal approximation theorems guarantee that one hidden layer suffices in principle, but say nothing about how many units are needed; the separation results are the formal reason depth helps for compositional functions.

**Q11 (breadth). "Why tie the input embedding and output projection weights in a language model?"** The input embedding maps a token to a $d$-dimensional vector and the output layer maps a $d$-dimensional state to vocabulary logits; both are $V\times d$ matrices, so tying uses one matrix for both (Press and Wolf, 2017). For a model with $V=50{,}000$ and $d=768$, each matrix has 38 million parameters, a large fraction of a small model, so tying saves memory and acts as a regularizer, and it often improves perplexity for small models. Large models often untie them, because the cost is a small fraction of their parameters and separate matrices give more flexibility: the input embedding should represent what a token means, while the output layer should score which token comes next, and these need not coincide. With tying, the scale of initialization and the output logit scale must be handled carefully, since the same matrix serves inputs that are normalized and outputs that are not.

**Q12 (breadth). "What is mixup, and why does it work?"** Mixup trains on convex combinations of pairs of examples and their labels: $\tilde x=\lambda x_i+(1-\lambda)x_j$, $\tilde y=\lambda y_i+(1-\lambda)y_j$, with $\lambda\sim\mathrm{Beta}(\alpha,\alpha)$. It encourages the model to behave linearly between training examples, which acts as a data-dependent regularizer, smooths decision boundaries, and improves calibration and robustness to label noise. CutMix pastes a patch of one image into another and mixes labels by area, which preserves local image statistics better. Mixup makes the training loss harder to minimize, so training accuracy measured on mixed examples is lower and should not be compared with the unmixed case. It is less useful for tasks in which interpolations of inputs are meaningless, such as many discrete sequence tasks, although embedding-level mixing exists.

```python
# Checks for the interview answers of this section.
import numpy as np, torch
torch.manual_seed(0)

# Q1: initial loss of a K-class classifier with small logits is ln K; large init inflates it.
for K in (10, 1000, 50_000):
    print(f"Q1 ln K for K={K}: {np.log(K):.3f}")
x = torch.randn(4096, 256); y = torch.randint(0, 10, (4096,))
for std in (0.01, 1.0):
    head = torch.nn.Linear(256, 10); torch.nn.init.normal_(head.weight, std=std); torch.nn.init.zeros_(head.bias)
    print(f"Q1 head std {std}: initial loss {torch.nn.functional.cross_entropy(head(x), y).item():.3f}")

# Q2: activation variance through 30 tanh layers, Xavier vs too small vs too large.
for scale in (0.5, 1.0, 2.0):
    h = torch.randn(2000, 512)
    for _ in range(30):
        W = torch.randn(512, 512) * scale * np.sqrt(2 / (512 + 512)); h = torch.tanh(h @ W)
    print(f"Q2 Xavier x {scale}: activation std after 30 tanh layers {h.std().item():.3f}")

# Q3: inverted dropout preserves the mean; it changes the variance.
a = torch.randn(1_000_000) + 1.0; drop = torch.nn.Dropout(0.3).train()
d = drop(a); print("Q3 mean before/after dropout:", round(a.mean().item(), 3), round(d.mean().item(), 3), " var before/after:", round(a.var().item(), 3), round(d.var().item(), 3))

# Q4: BatchNorm running stats never updated -> eval output differs from train output.
bn = torch.nn.BatchNorm1d(4); data = torch.randn(512, 4) * 5 + 3
bn.eval(); out_eval_untrained = bn(data)
bn.train(); out_train = bn(data); bn.eval()
for _ in range(200): bn.train(); bn(data); bn.eval()
out_eval = bn(data)
print("Q4 mean |out| eval before stats update, train mode, eval after:", round(out_eval_untrained.abs().mean().item(), 3), round(out_train.abs().mean().item(), 3), round(out_eval.abs().mean().item(), 3))

# Q5: RMSNorm equals LayerNorm on zero-mean inputs; LayerNorm is shift-invariant, RMSNorm is not.
v = torch.randn(8, 64); vz = v - v.mean(-1, keepdim=True)
ln = lambda t: torch.nn.functional.layer_norm(t, (64,), eps=1e-6); rms = lambda t: t / torch.sqrt((t ** 2).mean(-1, keepdim=True) + 1e-6)
print("Q5 RMSNorm vs LayerNorm on centred input:", (rms(vz) - ln(vz)).abs().max().item(), " LN shift change:", (ln(v + 3) - ln(v)).abs().max().item(), " RMS shift change:", round((rms(v + 3) - rms(v)).abs().max().item(), 3))

# Q6: gradient norm reaching the first layer at init, pre-norm vs post-norm, depth 48.
def first_layer_grad(pre, L=48, d=128):
    torch.manual_seed(1); layers = [torch.nn.Linear(d, d) for _ in range(L)]; norms = [torch.nn.LayerNorm(d) for _ in range(L)]
    x = torch.randn(64, d); h = x
    for lin, nrm in zip(layers, norms):
        h = h + lin(nrm(h)) if pre else nrm(h + lin(h))
    target = torch.randn(64, d, generator=torch.Generator().manual_seed(2)); ((h - target) ** 2).mean().backward(); return layers[0].weight.grad.norm().item(), layers[-1].weight.grad.norm().item()
print("Q6 (first, last) layer grad norms, pre-norm:", [round(g, 4) for g in first_layer_grad(True)], " post-norm:", [round(g, 4) for g in first_layer_grad(False)])

# Q8: SwiGLU hidden size for equal parameters.
dm = 4096; h8 = 8 * dm / 3; print("Q8 h = 8d/3 =", round(h8, 1), " params MLP vs SwiGLU:", 8 * dm * dm, 3 * dm * round(h8))

# Q9: label-smoothing optimum gives a finite logit gap.
eps, K = 0.1, 1000; print("Q9 optimal logit gap:", round(np.log((1 - eps + eps / K) / (eps / K)), 3))
z = torch.zeros(K, requires_grad=True); opt = torch.optim.Adam([z], lr=0.05); target = torch.tensor([0])
for _ in range(6000): opt.zero_grad(); torch.nn.functional.cross_entropy(z[None], target, label_smoothing=eps).backward(); opt.step()
print("Q9 learned gap:", round((z[0] - z[1]).item(), 3))

# Q10: k-fold composition of the tent map has 2^k linear pieces.
xs = np.linspace(0, 1, 200_001); t = xs.copy()
for k in range(1, 7):
    t = 2 * np.minimum(t, 1 - t); slopes = np.sign(np.diff(t)); pieces = 1 + np.sum(slopes[1:] != slopes[:-1])
    print(f"Q10 k={k}: {pieces} linear pieces")
```


### Worked chains on signal propagation and normalisation

**Q13 (math). "What does 'edge of chaos' mean for initialisation, and how does it relate to He initialisation?"** In a wide random network the correlation between two inputs' pre-activations evolves by a deterministic map with fixed point $c=1$; its slope there, $`\chi_1=\sigma_w^2\mathbb{E}[\phi'(\sqrt{q^*}u)^2]`$, is also the per-layer growth factor of squared gradient norms. $\chi_1<1$ makes all inputs collapse together and gradients vanish (order); $\chi_1>1$ decorrelates nearby inputs and makes gradients explode (chaos); $\chi_1=1$ propagates both over a depth scale that diverges. For ReLU with no bias, $\chi_1=\sigma_w^2/2$, so criticality is He initialisation. The follow-up is "so is He initialisation enough for a 200-layer plain ReLU net?": no, because ReLU correlations still drift to one polynomially (in the laboratory $1-c$ is 0.002 after 200 layers) and the Jacobian loses about half its rank; residual connections or normalisation are still needed.

**Q14 (depth). "Two initialisations give the same gradient norm at layer 1. Why might one still train much faster?"** Equal norms mean equal mean squared singular values of the input–output Jacobian, not equal conditioning. A product of random Gaussian layers spreads its singular values over many orders of magnitude even at criticality (median $10^{-5}$ against a maximum of 7.5 for critical tanh at depth 32 in the laboratory), so most input directions receive almost no gradient. Orthogonal weights with tanh at criticality keep every singular value near one (0.74 to 0.86), which is dynamical isometry and trains very deep plain networks faster (Pennington et al., 2017). ReLU cannot reach it, because each layer's 0–1 derivative mask removes half the directions.

**Q15 (math). "Why does the best learning rate shrink as you widen a model, and what does μP change?"** Adam's update has per-entry size $\eta$ and is aligned with the layer's input, so a hidden layer of fan-in $n$ changes its output by $\Theta(\eta n)$, while its initial output is $\Theta(1)$: a fixed $\eta$ changes features more as width grows. μP scales hidden-layer Adam learning rates by $`1/\mathrm{fan\_in}`$ and shrinks the output layer by an extra $1/\mathrm{width}$, so features move by $\Theta(1)$ at every width and the optimum learning rate transfers. In the laboratory one SP step moves hidden features by 0.04 at width 64 and 1.23 at width 4,096; under μP by 0.017 at both. The limits worth naming: width transfer does not cover depth or training-duration transfer without further rules, and it is a statement about the infinite-width limit checked empirically at finite width.

**Q16 (depth). "Does weight decay regularise a layer that is followed by LayerNorm?"** Under exact positive scale invariance, the decay step on its own preserves the immediate prediction. Finite $\epsilon$, an unscaled bias or another use of those weights can break the symmetry. It controls their norm, and the gradient of a scale-invariant weight shrinks like $1/\Vert w\Vert$, so it controls the effective learning rate $\eta/\Vert w\Vert^2$. At equilibrium the rotation per step is $\sqrt{2\eta\lambda}$ for SGD and $\sqrt{2\eta\lambda(1-\beta_1)/(1+\beta_1)}$ for AdamW (Kosson et al., 2023), both checked to three digits in the laboratory. The practical consequences: tune $\eta$ and $\lambda$ together through their product; expect a late reduction of $\lambda$ to act like a learning-rate decay; and remember that weights feeding a bilinear form (queries and keys) are *not* scale-invariant, so decay there is a real constraint on attention temperature.

**Q17 (depth). "Pre-norm trains stably, so why have 2024–2025 papers proposed alternatives?"** Pre-norm adds normalised-size updates to an unnormalised stream, so the stream grows with depth and block $l$'s relative contribution falls like $1/\sqrt l$; measured deep layers of pre-norm language models contribute little and can often be pruned. Proposed fixes: scale each block's normalised input by $1/\sqrt l$ (LayerNorm scaling, Sun et al., 2025), use post-norm in early and pre-norm in later layers (Mix-LN), or normalise sublayer outputs as well as inputs (peri-norm, as in Gemma 2 and 3; OLMo 2 normalises outputs only), which bounds every update and keeps one sublayer from injecting a massive activation. Each is reported to help at up to a few billion parameters; none is established at frontier scale, and a good answer proposes the ablation that would show it (equal-compute runs at two depths, with per-layer contribution measured by removal).

**Q18 (math). "Characterise all permutation-equivariant linear maps on sets of $n$ vectors."** Entrywise, $LP=PL$ for all permutations forces $L_{\pi(i)\pi(j)}=L_{ij}$, so all diagonal blocks equal $A+B$ and all off-diagonal blocks equal $B$. This gives $L=I\otimes A+\mathbf 1\mathbf 1^\top\otimes B$. There are two free blocks for $n\ge2$ and only the single block $A+B$ for $n=1$. This is the Deep Sets layer; stacking it with pointwise nonlinearities and ending with sum pooling gives invariant networks, with the caveat (Wagstaff et al., 2019) that continuous sum decompositions need a latent dimension at least the set size.

## Exercises

**Exercise 13.1.** A network has layers $1024\to4096\to1024$ with biases. How many parameters does it have, and how many forward FLOPs for a batch of 32?

*Solution.* $1024\cdot4096+4096+4096\cdot1024+1024=8{,}393{,}728$ parameters. Forward FLOPs about $2\cdot32\cdot(1024\cdot4096\cdot2)\approx5.4\times10^8$.

**Exercise 13.2.** Derive the variance-preserving initialization for tanh networks near zero and explain why it is the Xavier forward condition.

*Solution.* Near zero, $\tanh z\approx z$, so $\mathbb{E}[h^2]\approx\mathrm{Var}(z)$ and preserving variance requires $n_{\text{in}}\sigma_W^2=1$, the forward half of the Xavier compromise.

**Exercise 13.3.** Show that a ReLU network with one hidden layer of $m$ units has at most $m+1$ linear pieces on the real line.

*Solution.* Each unit $\max(0,w_ix+b_i)$ changes slope only at $x=-b_i/w_i$; a sum of $m$ such units plus an affine term changes slope at most at $m$ points, giving at most $m+1$ pieces.

**Exercise 13.4.** What happens if a model with BatchNorm is evaluated in training mode with batch size 1?

*Solution.* Each feature's batch mean equals its value, so the normalized value is $0/\sqrt{0+\epsilon}=0$ and the output is the constant $\beta$ for every input. In training mode PyTorch raises an error for batch size 1 in `BatchNorm1d` on 2D inputs for this reason.

**Exercise 13.5.** A residual network has 96 blocks, each adding unit-variance output to the stream at initialization. By what factor has the stream's standard deviation grown at the end, and what branch scaling restores order-one variance?

*Solution.* Variance grows from 1 to about 97, standard deviation by about 9.8. Scaling each branch by $1/\sqrt{96}$ (or zero-initializing branch outputs) keeps it near 1.


**Exercise 13.6.** For a ReLU network with $\sigma_b=0$, write the length map and find $\chi_1$. For which $\sigma_w$ is the network critical, and what happens to activations otherwise?

*Solution.* $q^l=\frac{\sigma_w^2}{2}q^{l-1}$ and $\chi_1=\sigma_w^2/2$. Criticality is $\sigma_w^2=2$; for $\sigma_w^2<2$ activations and gradients shrink by $\sigma_w^2/2$ per layer, for $\sigma_w^2>2$ they grow by that factor.

**Exercise 13.7.** Show that a scale-invariant loss has gradient orthogonal to the weights and that $\nabla L(\alpha w)=\nabla L(w)/\alpha$.

*Solution.* Differentiate $L(\alpha w)=L(w)$ with respect to $\alpha$ at $\alpha=1$: $w^\top\nabla L(w)=0$. Differentiate with respect to $w$: $\alpha\nabla L(\alpha w)=\nabla L(w)$.

**Exercise 13.8.** A LayerNorm-preceded weight matrix with $C=4096\cdot4096$ entries is trained with AdamW at $\eta=3\times10^{-4}$, $\lambda=0.1$, $\beta_1=0.9$. Estimate its equilibrium Frobenius norm and its rotation per step.

*Solution.* $\Vert w\Vert_\star=\sqrt{\eta C/(2\lambda)}=\sqrt{3\times10^{-4}\cdot1.68\times10^{7}/0.2}\approx159$; rotation $\sqrt{2\eta\lambda\cdot0.1/1.9}=\sqrt{6\times10^{-5}\cdot0.0526}\approx1.8\times10^{-3}$ radians per step.

**Exercise 13.9.** Under SP with Adam, a model trains well at width 512 with $\eta=10^{-3}$. Using the coherence argument, what hidden-layer learning rate would you try at width 4,096?

*Solution.* Feature updates scale like $\eta n$, so keep $\eta n$ fixed: $10^{-3}\cdot512/4096\approx1.25\times10^{-4}$ for hidden layers, with the output layer scaled as in μP; then confirm with a short sweep around that value.

**Exercise 13.10.** DeepNet sets $\alpha=(2M)^{1/4}$ for an $M$-layer decoder. What is $\alpha$ for 1,000 layers, and what does it do?

*Solution.* $(2000)^{1/4}\approx6.7$. The residual is up-weighted relative to the branch inside each post-norm, so each layer's normalised output is dominated by its input and one optimisation step changes the model's output by an amount bounded independently of depth.

### Graded practice

The problems below begin with hand calculations and end with questions of the kind asked in research-engineer and research-scientist interviews. Every number in the solutions is computed in the checks that follow them.

**Exercise 13.11 (warm-up).** A network has input $x=(2,-1)$, a ReLU layer with weight rows $(1,1)$ and $(-1,2)$ and zero bias, and a linear output with $w_2=(3,1)$ and $b_2=0.5$. The target is $y=3$ and the loss is $\frac12(f-y)^2$. Compute $f$, the loss and $\partial L/\partial W_1$. Which first-layer weights receive no gradient, and why?

*Solution.* The pre-activations are $z=(2-1, -2-2)=(1,-4)$, so $h=(1,0)$ and $f=3\cdot1+1\cdot0+0.5=3.5$. The loss is $\frac12(0.5)^2=0.125$. Going backward, $\partial L/\partial f=0.5$, $\partial L/\partial w_2=0.5h=(0.5,0)$, $\partial L/\partial b_2=0.5$, and $\partial L/\partial h=0.5w_2=(1.5,0.5)$. The ReLU mask $(1,0)$ gives $\partial L/\partial z=(1.5,0)$. The weight gradient is $(\partial L/\partial z)x^\top$, with rows $(3,-1.5)$ and $(0,0)$. The second unit's incoming weights get no gradient because its pre-activation $-4$ is negative, so ReLU blocks the derivative.

**Exercise 13.12 (warm-up).** How many parameters does an MLP with layers $784\to256\to128\to10$ and biases have? Which layer dominates?

*Solution.* The layers have $784\cdot256+256=200{,}960$, $256\cdot128+128=32{,}896$ and $128\cdot10+10=1{,}290$ parameters, a total of 235,146. The first layer holds 85 percent of them, because it connects the large input to the widest hidden layer.

**Exercise 13.13 (warm-up).** At initialization a 10-class classifier outputs equal logits for every input. What is the loss, and what is the gradient with respect to the logits for an example of class 3?

*Solution.* Equal logits give $p_k=0.1$ for every class, so the loss is $\ln10=2.303$. The gradient $p_k-\mathbf 1[k=3]$ is $-0.9$ for class 3 and 0.1 for each of the other nine classes.

**Exercise 13.14 (warm-up).** Inverted dropout uses $p=0.2$. What factor multiplies the surviving activations in training, and what happens at test time? If an older implementation drops units without rescaling during training, what must it do at test time? What does inverted dropout do to the second moment of an activation with fixed value $h$?

*Solution.* Survivors are multiplied by $1/(1-p)=1.25$ and nothing changes at test time. Without training-time rescaling, the expected training activation is $0.8h$, so test-time activations must be multiplied by 0.8 to match. The second moment after inverted dropout is $(1-p)\cdot h^2/(1-p)^2=h^2/(1-p)=1.25h^2$. The mean is preserved but the second moment is not, which is the variance shift that misleads BatchNorm's running statistics (Q3).

**Exercise 13.15 (warm-up).** Apply BatchNorm with $\gamma=1$, $\beta=0$ and negligible $\epsilon$ to a feature whose batch values are $(0,2,4)$.

*Solution.* The mean is 2 and the variance with divisor 3 is $(4+0+4)/3=8/3$, so the standard deviation is 1.633. The outputs are $(-2,0,2)/1.633=(-1.225,0,1.225)$.

**Exercise 13.16 (medium, coding).** Implement a two-layer MLP with softmax cross-entropy in NumPy, write its backward pass by hand and verify it with finite differences.

*Solution.* The code below uses tanh hidden units and the gradient $(p-\text{onehot})/n$ for a mean loss over $n$ examples. The softmax subtracts each row's maximum logit before exponentiating, which leaves the probabilities unchanged and prevents overflow. The check perturbs each parameter by $\pm h$ and uses the centered difference $(L(\theta+h)-L(\theta-h))/(2h)$, whose error shrinks like $h^2$ rather than $h$. Three details make such a check trustworthy. First, it runs in float64, because in float32 the rounding error of the loss, divided by $2h$, would swamp the comparison. Second, it reports a relative error, so the threshold does not depend on the gradient's scale. Third, it avoids kinks: with ReLU, a perturbation that crosses zero gives a difference quotient that matches neither one-sided derivative, so either use a smooth activation for the check or ignore the few coordinates whose pre-activations lie within $h$ of zero. The worst relative error here is about $10^{-10}$, while a wrong transpose or a missing $1/n$ gives errors of order one.

```python
# Exercise 13.16: a two-layer tanh MLP with softmax cross-entropy, backward pass by hand,
# checked by centred finite differences in float64.
p13g_rng = np.random.default_rng(1316)
p13g_N, p13g_D, p13g_H, p13g_K = 8, 5, 7, 3
p13g_X = p13g_rng.normal(size=(p13g_N, p13g_D)); p13g_y = p13g_rng.integers(0, p13g_K, p13g_N)
p13g_params = {'W1': p13g_rng.normal(size=(p13g_D, p13g_H)) / np.sqrt(p13g_D), 'b1': np.zeros(p13g_H),
               'W2': p13g_rng.normal(size=(p13g_H, p13g_K)) / np.sqrt(p13g_H), 'b2': np.zeros(p13g_K)}

def p13g_loss_and_grads(prm, X, y):
    Z1 = X @ prm['W1'] + prm['b1']; A1 = np.tanh(Z1); S = A1 @ prm['W2'] + prm['b2']
    S = S - S.max(axis=1, keepdims=True)                 # stable softmax
    P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
    n = len(y); loss = -np.log(P[np.arange(n), y]).mean()
    G = P.copy(); G[np.arange(n), y] -= 1; G /= n        # dL/dlogits = (p - onehot) / n
    grads = {'W2': A1.T @ G, 'b2': G.sum(0)}
    G1 = (G @ prm['W2'].T) * (1 - A1**2)                 # tanh' = 1 - tanh^2
    grads.update(W1=X.T @ G1, b1=G1.sum(0))
    return loss, grads

p13g_loss, p13g_grads = p13g_loss_and_grads(p13g_params, p13g_X, p13g_y)
p13g_worst = 0.
for p13g_name, p13g_value in p13g_params.items():
    p13g_numeric = np.zeros_like(p13g_value)
    for p13g_idx in np.ndindex(p13g_value.shape):
        p13g_old = p13g_value[p13g_idx]; p13g_h = 1e-5
        p13g_value[p13g_idx] = p13g_old + p13g_h; p13g_up = p13g_loss_and_grads(p13g_params, p13g_X, p13g_y)[0]
        p13g_value[p13g_idx] = p13g_old - p13g_h; p13g_down = p13g_loss_and_grads(p13g_params, p13g_X, p13g_y)[0]
        p13g_value[p13g_idx] = p13g_old; p13g_numeric[p13g_idx] = (p13g_up - p13g_down) / (2 * p13g_h)
    p13g_rel = np.abs(p13g_numeric - p13g_grads[p13g_name]).max() / max(np.abs(p13g_numeric).max(), 1e-12)
    p13g_worst = max(p13g_worst, p13g_rel)
assert p13g_worst < 1e-7
p13g_bad = dict(p13g_grads, W2=p13g_grads['W2'] * p13g_N)  # a forgotten 1/n
assert np.abs(p13g_bad['W2'] - p13g_grads['W2']).max() / np.abs(p13g_grads['W2']).max() > 1
print('Exercise 13.16: worst relative error of the hand gradient', f'{p13g_worst:.1e}')
```

**Exercise 13.17 (medium).** A 20-layer MLP with sigmoid activations trains its last layers, but its first layers barely move. Explain with a number and name three fixes.

*Solution.* The derivative reaching the first layer is a product of 20 weight matrices and 20 diagonal matrices of sigmoid slopes. Each slope is at most 1/4, so the activations alone can shrink the gradient by up to $0.25^{20}\approx9.1\times10^{-13}$. The weights could compensate only by being large, which pushes pre-activations into the flat tails and makes the slopes smaller still. The fixes are ReLU-family activations with He initialization, residual connections that give the gradient an identity path, and normalization layers that keep pre-activations in the region of useful slope.

**Exercise 13.18 (medium).** A binary classifier is trained on data with 90 percent negatives. What is the initial loss if the output bias starts at zero, and what is it if the bias starts at $\ln(0.1/0.9)$, assuming the rest of the network initially outputs about zero?

*Solution.* With bias zero every prediction is 0.5 and the loss is $\ln2=0.693$. With bias $\ln(1/9)=-2.197$ every prediction is $\sigma(-2.197)=0.1$, the base rate, and the expected loss is the entropy of the labels, $-(0.9\ln0.9+0.1\ln0.1)=0.325$. The difference is loss the network would otherwise spend its first steps removing, mostly by pushing the bias toward this value.

**Exercise 13.19 (medium).** Derive the variance-preserving initialization for leaky ReLU with negative slope $\alpha$.

*Solution.* For a symmetric pre-activation $z$, the positive half contributes $\frac12\mathbb{E}[z^2]$ to $\mathbb{E}[h^2]$ and the negative half, multiplied by $\alpha$, contributes $\frac12\alpha^2\mathbb{E}[z^2]$. So $\mathbb{E}[h^2]=\frac12(1+\alpha^2)\mathrm{Var}(z)$ and preserving variance requires $\sigma_W^2=2/\big((1+\alpha^2)n_{\text{in}}\big)$. For $\alpha=0.01$ the factor $2/(1+\alpha^2)=1.9998$ is indistinguishable from He's 2; for $\alpha=1$ the layer is linear and the factor is 1, the Xavier forward condition. PyTorch's `calculate_gain('leaky_relu', a)` returns the square root of this factor.

**Exercise 13.20 (hard).** Show that before its affine parameters, LayerNorm's output for a $d$-dimensional token has mean zero and mean square $\sigma^2/(\sigma^2+\epsilon)$. What is its Euclidean norm, and what does that imply for the next layer?

*Solution.* The output is $u_j=(x_j-\mu)/\sqrt{\sigma^2+\epsilon}$. Its mean is $(\overline{x}-\mu)/\sqrt{\sigma^2+\epsilon}=0$. Its mean square is $\frac1d\sum_j(x_j-\mu)^2/(\sigma^2+\epsilon)=\sigma^2/(\sigma^2+\epsilon)$. The squared norm is $d$ times the mean square, so the norm is $\sqrt d\thinspace\sqrt{\sigma^2/(\sigma^2+\epsilon)}\approx\sqrt d$ whenever $\sigma^2\gg\epsilon$: about 64 for $d=4096$. Every normalized token lies near a sphere of radius $\sqrt d$ in the subspace orthogonal to the all-ones vector. The next layer therefore sees inputs of fixed size whatever the scale of the residual stream, the information is carried by the direction, and the learned scales $\gamma$ decide how large each feature becomes.

**Exercise 13.21 (hard).** What does training-mode BatchNorm output for a feature when the batch holds only two examples with values $a$ and $b$?

*Solution.* The mean is $(a+b)/2$, the deviations are $\pm(a-b)/2$ and the variance is $((a-b)/2)^2$. The normalized values are

```math
\pm\frac{|a-b|/2}{\sqrt{(a-b)^2/4+\epsilon}}\approx\pm1,
```

with the positive sign for the larger value. The approximation fails only when $|a-b|$ is comparable to $\sqrt\epsilon$: with $\epsilon=10^{-5}$, the batch $(1,3)$ gives $(-1.000,1.000)$, while $(0,0.002)$ gives $(-0.302,0.302)$. So with two examples the feature reduces to a comparison of the two inputs, and every other aspect of their values is discarded. This is the extreme form of the small-batch problem and the reason detection models with one or two images per device use synchronized BatchNorm, GroupNorm or frozen statistics.

**Exercise 13.22 (hard, design).** You must train a 100-layer MLP without normalization layers. Describe the architecture and initialization, and say what you would measure in the first hundred steps.

*Solution.* Use residual blocks $x_{l+1}=x_l+\alpha F_l(x_l)$ with He initialization inside each branch. Either scale branches by $\alpha=1/\sqrt{L}=0.1$, so the stream's variance grows by at most $(1+1/L)^L=1.01^{100}=2.705$, below $e$, over the whole network, or initialize each branch's last layer or a scalar gate to zero (Fixup, ReZero), so the network starts as the identity. Zero-initialize or down-scale the output layer so that the initial loss is close to $\ln K$. In the first hundred steps, check the initial loss against $\ln K$, log the RMS of the residual stream at several depths, the gradient norm per layer and the ratio of update norm to weight norm per layer, which is typically around $10^{-3}$ per step for a healthy run. Growth of the stream's RMS with depth, or ratios that differ by orders of magnitude between layers, show what to adjust before spending compute on a long run.

**Exercise 13.23 (hard, debugging).** A mixed-precision run reports a NaN loss after a few thousand steps. How do you find the cause?

*Solution.* First locate the first non-finite value: register forward hooks that assert finiteness per module, or rerun from the last checkpoint with anomaly detection, and inspect the batch that triggered it, since corrupted inputs are a common cause. Then test the usual suspects. FP16's largest finite value is 65,504, so $e^z$ overflows once $z>\ln65{,}504=11.09$ (for example, $e^{11.1}$ is infinite in FP16), and squares overflow once a value exceeds 256. Softmax without max subtraction, a hand-written $\log$ of a probability that underflowed to zero, a normalization statistic accumulated in 16 bits, or a division by a small $\epsilon$ can each produce infinities that become NaNs. A loss spike just before the NaN instead points to optimization: a learning rate that is too high, missing warmup, or growing attention logits. The remedies follow the cause: bfloat16 or dynamic loss scaling, FP32 reductions, fused and stabilized loss functions, gradient clipping, a lower learning rate or QK-normalization.

```python
# Checks for Exercises 13.11-13.23 (13.16 is checked in its own block above).
p13g_x = torch.tensor([2., -1.], dtype=torch.float64)
p13g_W1 = torch.tensor([[1., 1.], [-1., 2.]], dtype=torch.float64, requires_grad=True)
p13g_w2 = torch.tensor([3., 1.], dtype=torch.float64, requires_grad=True)
p13g_f = p13g_w2 @ torch.relu(p13g_W1 @ p13g_x) + 0.5
(0.5 * (p13g_f - 3.)**2).backward()
assert abs(p13g_f.item() - 3.5) < 1e-12
assert torch.allclose(p13g_W1.grad, torch.tensor([[3., -1.5], [0., 0.]], dtype=torch.float64))
assert torch.allclose(p13g_w2.grad, torch.tensor([.5, 0.], dtype=torch.float64))
p13g_layers = [784 * 256 + 256, 256 * 128 + 128, 128 * 10 + 10]
assert p13g_layers == [200960, 32896, 1290] and sum(p13g_layers) == 235146 and round(p13g_layers[0] / sum(p13g_layers), 2) == .85
p13g_z10 = torch.zeros(10, requires_grad=True)
p13g_l10 = torch.nn.functional.cross_entropy(p13g_z10[None], torch.tensor([3])); p13g_l10.backward()
assert round(p13g_l10.item(), 3) == 2.303 and abs(p13g_z10.grad[3].item() + .9) < 1e-6 and abs(p13g_z10.grad[0].item() - .1) < 1e-6
p13g_p = 0.2
assert abs((1 - p13g_p) * (1 / (1 - p13g_p))**2 - 1.25) < 1e-12
p13g_b = np.array([0., 2., 4.])
assert np.allclose(((p13g_b - p13g_b.mean()) / p13g_b.std()).round(3), [-1.225, 0., 1.225])
assert abs(np.log(2) - .693) < 5e-4 and abs(np.log(1 / 9) + 2.197) < 5e-4
assert abs(-(.9 * np.log(.9) + .1 * np.log(.1)) - .325) < 5e-4
assert abs(torch.nn.init.calculate_gain('leaky_relu', 0.01)**2 - 2 / (1 + 1e-4)) < 1e-9 and round(2 / (1 + 1e-4), 4) == 1.9998
p13g_tok = torch.randn(3, 4096, dtype=torch.float64) * 7 + 2
p13g_u = torch.nn.functional.layer_norm(p13g_tok, (4096,), eps=1e-5)
assert torch.allclose(p13g_u.mean(-1), torch.zeros(3, dtype=torch.float64), atol=1e-10)
assert torch.allclose(p13g_u.norm(dim=-1), torch.full((3,), 64., dtype=torch.float64), atol=1e-3)
def p13g_bn2(a, b, eps=1e-5):
    d = (a - b) / 2
    return d / np.sqrt(d * d + eps)
assert round(p13g_bn2(1., 3.), 3) == -1.0 and round(p13g_bn2(0., .002), 3) == -.302
p13g_two = torch.nn.functional.batch_norm(torch.tensor([[0.], [.002]]), None, None, training=True, eps=1e-5)
assert torch.allclose(p13g_two.squeeze(), torch.tensor([-.3015, .3015]), atol=1e-4)
assert round(1.01**100, 3) == 2.705 and 1.01**100 < np.e
assert round(np.log(65504), 2) == 11.09
assert torch.isinf(torch.exp(torch.tensor(11.1, dtype=torch.float16))) and torch.isinf(torch.tensor(257., dtype=torch.float16)**2)
assert not torch.isinf(torch.tensor(255., dtype=torch.float16)**2)
print('Graded practice 13.11-13.23 checks: pass')
```

**Exercise 13.24 (coding).** Implement stochastic depth for a residual branch of shape `(batch, tokens, width)`. State what must be true of the output in training and in evaluation, and name two bugs you would test for.

*Solution.* Draw one Bernoulli value per example, with shape `(batch, 1, 1)`, multiply the branch by it and divide by the keep probability, as `drop_path` does above. In evaluation the function returns the branch unchanged. In training its mean over many draws equals the branch, and its variance per entry is $F^2(1-p)/p$. The first bug is a mask with one value per entry, which is ordinary dropout. Test that each example's branch is either entirely zero or entirely scaled. The second is passing the drop probability where the keep probability is expected; with a rate of 0.1 this keeps 10% of branches and multiplies them by 10. The mean is still correct, so test the fraction kept as well.

**Exercise 13.25 (hard).** A residual network of $L$ blocks is trained with keep probability $p$ in every block. How many different sub-networks can a training step use, and how many blocks are active on average? Why can one block be deleted from a trained residual network with little loss, when the same deletion ruins a plain network?

*Solution.* Each block is present or absent, so there are $2^L$ sub-networks, and the number of active blocks has mean $pL$ and variance $Lp(1-p)$. For $L=50$ and $p=0.8$ that is 40 with a standard deviation of 2.8. In a residual network, deleting block $l$ changes its output from $x+F_l(x)$ to $x$. Later blocks still receive an input close to what they expect if $F_l(x)$ is small compared with $x$, which is common in the later blocks of a stage. In a plain network the block's output is its only signal, and the next layer receives features in a representation it was never trained on. Stochastic depth strengthens this tolerance by training for it. It is a tendency and not a guarantee: blocks that change resolution or width have no identity path and cannot be removed this way.

## Fundamentals and follow-up

### Residual blocks and gradient flow

**Fundamentals.** A scalar residual block computes $y=x+f(x)$ with $f(x)=2x$. Find $dy/dx$.

**Follow-up.** Two scalar residual blocks are composed. At the evaluated inputs, their branch derivatives are $-1$ and $0.2$. Compute the full derivative and interpret the result.

### Worked solutions

**Fundamentals.** The direct copy contributes 1 and the learned branch contributes 2, so the derivative is 3. Equivalently, $y=3x$.

**Follow-up.** Each block derivative is one plus its branch derivative. The chain rule gives $(1+0.2)(1-1)=0$. The direct path furnishes an identity term inside each block. A branch derivative can still cancel that term at a particular input.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Deep Learning (Fall 2026)](source:C02). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

*Understanding Deep Learning*, chapters 3 to 7 and 11 ([B01](source:B01)), covers shallow and deep networks, initialization, and residual networks with clear figures; *Dive into Deep Learning* ([B02](source:B02)) implements MLPs, dropout, and normalization; the MIT 6.7960 lectures on approximation theory and training ([B03](source:B03)) give a modern perspective. The CS229 neural-network notes and MIT 6.867 lecture 11 ([M11](source:M11)) provide classical context. Primary sources: Glorot and Bengio (2010); He et al., "Delving deep into rectifiers" (2015) and "Deep residual learning" (2016); Ioffe and Szegedy (2015); Santurkar et al. (2018); Ba, Kiros, and Hinton (2016); Zhang and Sennrich (2019); Srivastava et al. (2014) for dropout; Telgarsky (2016) for depth separation; Zaheer et al. (2017) for Deep Sets; Shazeer, "GLU variants improve Transformer" (2020). For the theory sections: Poole et al., "Exponential expressivity in deep neural networks through transient chaos" (2016); Schoenholz et al., "Deep information propagation" (2017); Pennington, Schoenholz and Ganguli, "Resurrecting the sigmoid in deep learning through dynamical isometry" (2017); Roberts, Yaida and Hanin, *The Principles of Deep Learning Theory* (2022); Yang et al., "Tensor Programs V" (2022) for μP; van Laarhoven, "L2 regularization versus batch and weight normalization" (2017); Arora, Li and Lyu, "Theoretical analysis of auto rate-tuning by batch normalization" (2019); Kosson, Messmer and Jaggi, "Rotational equilibrium" (2023); Xiong et al., "On layer normalization in the Transformer architecture" (2020); Wang et al., "DeepNet" (2022); Sun et al., "The curse of depth in large language models" (2025); Li, Yin and Liu, "Mix-LN" (2024); Kim et al., "Peri-LN" (2025); Sun et al., "Massive activations in large language models" (2024); Zhu et al., "Transformers without normalization" (2025); Loshchilov et al., "nGPT" (2024); Wagstaff et al., "On the limitations of representing functions on sets" (2019).
