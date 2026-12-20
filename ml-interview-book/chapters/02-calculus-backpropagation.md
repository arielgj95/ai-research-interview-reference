# Calculus, Jacobians, and backpropagation

A model with one adjustable weight $w$ predicts $2w$ for a particular input. The correct answer is 6. Suppose we measure the error by squaring the difference between prediction and target, so the loss is $L(w)=(2w-6)^2$. At $w=1$ the loss is 16. At $w=1.01$ it is $(-3.98)^2=15.8404$. A small increase in $w$ reduced the loss. Dividing the loss change by the weight change gives $(15.8404-16)/0.01=-15.96$. The derivative is the limit of such ratios as the weight change approaches zero.

A network may have many weights and several intermediate calculations between a weight and the loss. The chain rule lets us work through those calculations one at a time. For the example above, first compute the error $e=2w-6$, then square it. A change in $w$ changes $e$ at rate 2. A change in $e$ changes the squared error at rate $2e$. Multiply these rates to get $4e$, which is $-16$ at $w=1$, close to the finite-step estimate above. Backpropagation uses this idea to pass loss derivatives through an entire computation.

![A scalar computational graph shows both the forward values and each local chain-rule contribution.](../diagrams/foundation-backprop.pdf)

## Derivatives and gradients

> **Before using the gradient.** The negative gradient is the steepest direction under a Euclidean unit-step constraint; a different norm changes that optimization problem. Contributions along multiple computational paths add. In the MLP loss, `error.numel()` counts every averaged output element, not only examples. The sigmoid derivative is $s(1-s)$ with maximum $1/4$, so repeatedly multiplying those local factors can attenuate gradients. Each point is derived below with the intermediate steps requested by the handwritten notes.

### The derivative

For $f:\mathbb{R}\to\mathbb{R}$, the derivative at $x$ is

$$
f'(x)=\lim_{h\to0}\frac{f(x+h)-f(x)}{h},
$$

the slope of the tangent line, or equivalently the best linear approximation: $f(x+h)=f(x)+f'(x)h+o(h)$, where $o(h)$ denotes a term that vanishes faster than $h$. For $f(x)=x^2$,

$$
\frac{f(x+h)-f(x)}{h}=\frac{(x+h)^2-x^2}{h}=\frac{x^2+2xh+h^2-x^2}{h}=\frac{2xh+h^2}{h}=2x+h,
$$

and letting $h\to0$ gives $f'(x)=2x$. The sign of the derivative says in which direction $f$ increases locally; its magnitude says how fast. A small step against the derivative, $x\leftarrow x-\eta f'(x)$ with small $\eta>0$, decreases $f$ whenever $f'(x)\neq0$, because $f(x-\eta f'(x))=f(x)-\eta f'(x)^2+o(\eta)$.

### Partial derivatives and the gradient

For $f:\mathbb{R}^n\to\mathbb{R}$, the partial derivative $\partial f/\partial x_i$ differentiates with respect to $x_i$ with the other coordinates held fixed. The gradient collects them in a vector with the same shape as $x$:

$$
\nabla f(x)=\begin{bmatrix}\partial f/\partial x_1\\ \vdots\\ \partial f/\partial x_n\end{bmatrix}.
$$

For $f(x_1,x_2)=x_1^2+4x_2^2$, $\nabla f=(2x_1,\thinspace 8x_2)^\top$. At the point $(1,1)$, $\nabla f=(2,8)^\top$: the function rises four times faster along $x_2$ than along $x_1$. This anisotropy is the simplest picture of why optimization can be hard: one coordinate wants a small step, the other a large one.

### Directional derivatives and steepest descent

The rate of change of $f$ along a unit vector $u$ is the directional derivative

$$
D_uf(x)=\lim_{\epsilon\to0}\frac{f(x+\epsilon u)-f(x)}{\epsilon}=\nabla f(x)^\top u,
$$

provided $f$ is differentiable at $x$. Differentiability means that for a small vector change $v$, the change in $f$ is $\nabla f(x)^\top v$ plus an error whose ratio to the length of $v$ tends to zero. Set $v=\epsilon u$, where $\epsilon$ is the signed step length and $u$ has Euclidean length one. Dividing by $\epsilon$ gives $\nabla f(x)^\top u$ plus an error that tends to zero. The existence of the individual partial derivatives alone does not give this linear approximation.

Write $g=\nabla f(x)$. If $g\ne0$, let $q=g/\lVert g\rVert_2$ be the unit vector in its direction. Because both $q$ and $u$ have length one,

$$
0\le \lVert u-q\rVert_2^2=2-2q^\top u.
$$

So $q^\top u\le1$, with equality only if $u=q$. Multiplying by $\lVert g\rVert_2$ shows that $g^\top u$ is largest in the direction $q$. Applying the same argument to $-g$ gives the steepest direction of decrease. If $g=0$, all directions have zero first-order change and this calculation selects no direction.

**Worked example.** Let $\nabla f=(3,4)^\top$. Along $u=(1,0)^\top$, $D_uf=3$. Along the normalized gradient, $u=\tfrac15(3,4)^\top$, because $\Vert(3,4)\Vert_2=\sqrt{3^2+4^2}=\sqrt{9+16}=\sqrt{25}=5$, and then $D_uf=\tfrac15(3\cdot3+4\cdot4)=\tfrac{25}{5}=5$. No unit direction gives more than $5=\Vert\nabla f\Vert_2$.

**The steepest direction depends on how distance is measured.** The statement "the negative gradient is the steepest-descent direction" holds for the Euclidean norm. Steepest descent is defined as the direction minimizing $\nabla f^\top u$ over $\Vert u\Vert\le1$ in some chosen norm, and the answer changes with the norm. Under the $\ell_\infty$ norm, the minimizer is $u=-\mathrm{sign}(\nabla f)$, the direction used by sign-based methods and by the fast gradient sign attack of Chapter 57. Under the $\ell_1$ norm, it is a single coordinate direction, that of the largest $|\partial f/\partial x_i|$, which is coordinate descent. Under a quadratic norm $\Vert u\Vert_M=\sqrt{u^\top Mu}$ with $M\succ0$, it is $u\propto-M^{-1}\nabla f$, a preconditioned gradient. Newton's method takes $M$ to be the Hessian, and natural gradient takes $M$ to be the Fisher information; Chapter 5 develops both. Adaptive optimizers can be read as choosing a diagonal $M$ from gradient statistics.

## Jacobians and the chain rule

### The Jacobian

A layer usually maps vectors to vectors. For $f:\mathbb{R}^n\to\mathbb{R}^m$, the derivative is the Jacobian matrix

$$
J_f(x)=\begin{bmatrix}\partial f_1/\partial x_1&\cdots&\partial f_1/\partial x_n\\ \vdots&\ddots&\vdots\\ \partial f_m/\partial x_1&\cdots&\partial f_m/\partial x_n\end{bmatrix}\in\mathbb{R}^{m\times n},
$$

with one row per output and one column per input. It gives the best linear approximation $f(x+\delta)\approx f(x)+J_f(x)\delta$. For $f(x,y)=(x^2+y,\ xy)^\top$,

$$
J_f=\begin{bmatrix}2x&1\\ y&x\end{bmatrix}.
$$

Entry $(i,j)$ says how output $i$ responds to input $j$.

**Gradient versus Jacobian.** For a scalar function $f:\mathbb{R}^n\to\mathbb{R}$ the Jacobian is a $1\times n$ row, and the gradient is its transpose, an $n\times1$ column with the shape of $x$. Neural-network layers have Jacobians; the loss has a gradient. Backpropagation never forms a layer Jacobian explicitly. It multiplies the incoming gradient by the Jacobian's transpose, an operation that is usually far cheaper than building the matrix.

### The multivariate chain rule

Suppose a vector of inputs $x$ has $n$ entries, an intermediate vector $y=g(x)$ has $m$ entries, and the final vector $z=f(y)$ has $p$ entries. Write $J_g$ for the $m$-by-$n$ Jacobian of $g$ at $x$, and $J_f$ for the $p$-by-$m$ Jacobian of $f$ at $y$. Assume both functions are differentiable at those points. For a small perturbation $v$ to $x$, the first-order change in $y$ is $J_gv$. The first-order change in $z$ is therefore $J_f(J_gv)$. To justify the substitution, differentiability gives an error in the first step that is small relative to $\lVert v\rVert_2$. Multiplying that error by the fixed matrix $J_f$ preserves that property. The error in the second step is small relative to the change in $y$, whose length is bounded by a constant times $\lVert v\rVert_2$ for sufficiently small $v$. Both errors disappear from the first-order derivative.

Entry $(i,j)$ of $J_fJ_g$ is $\sum_{k=1}^m (\partial z_i/\partial y_k)(\partial y_k/\partial x_j)$. Each term follows the effect of input $j$ through intermediate coordinate $k$ to output $i$. The sum collects all those contributions.

For a scalar loss $L$ after $y$, let $u$ be its column of derivatives with respect to the entries of $y$. A change $J_gv$ in $y$ changes the loss to first order by $u^\top J_gv=(J_g^\top u)^\top v$. Since this holds for every direction $v$, the column of derivatives with respect to $x$ is $J_g^\top u$. In row notation the same operation is $u^\top J_g$, called a **vector–Jacobian product**. This way of computing the derivative is useful because each layer can implement the product directly, without storing the full Jacobian.

**Example.** Let $y_1=x_1+x_2$, $y_2=x_1x_2$, and $L=y_1+2y_2$. At $(x_1,x_2)=(3,4)$, the loss derivatives with respect to $y_1$ and $y_2$ are 1 and 2. The derivatives of $y_1$ with respect to $x_1,x_2$ are both 1. Those of $y_2$ are 4 and 3. Thus the loss derivatives are $1\cdot1+2\cdot4=9$ and $1\cdot1+2\cdot3=7$. Expanding the loss to $x_1+x_2+2x_1x_2$ gives the same answer when differentiated directly.

For a longer chain, write $x_0,\ldots,x_K$ for the successive vectors and $J_k$ for the Jacobian of the step from $x_{k-1}$ to $x_k$. Start with the loss gradient $g_K$ at $x_K$. The rule just derived gives $g_{k-1}=J_k^\top g_k$ at every step. Substituting from the end back to the beginning gives $g_0=J_1^\top J_2^\top\cdots J_K^\top g_K$. The product acts from right to left, so the first Jacobian used is the one nearest the loss.

### What happens when two paths meet

Let $a=xy$, $b=a+x$, and $z=b^2$. At $x=3,y=2$, the three intermediate values are $6,9,81$. A change to $y$ reaches $b$ through $a$ only: $a$ changes at rate $x=3$, and $b$ changes at rate one with respect to $a$. The change to $z$ is therefore $2b\cdot1\cdot3=54$ per unit change in $y$. For $x$, there are two contributions to $b$. The direct addition of $x$ gives rate one. The product $xy$ gives rate $y=2$. Adding the two rates gives $\partial b/\partial x=3$, and multiplying by $2b=18$ again gives $\partial z/\partial x=54$.

You can check both derivatives from $z=x^2(y+1)^2$. Differentiating with $y$ held fixed gives $2x(y+1)^2=54$. Holding $x$ fixed gives $2x^2(y+1)=54$. The sum of paths is why a reverse-mode implementation adds a new contribution to an existing derivative instead of assigning over it. A weight reused in two places receives contributions from both uses.

## Computational graphs and the two modes of automatic differentiation

A computational graph is a directed acyclic graph whose nodes are intermediate values and whose edges record which values each operation consumed. Automatic differentiation (autodiff) applies the chain rule on this graph using exact local derivative rules for each primitive operation. It is neither symbolic differentiation (which manipulates expressions and can blow up in size) nor numerical differentiation (which uses finite differences and suffers truncation and rounding error).

### Forward mode

Forward mode propagates a tangent vector alongside the values. Seed the input with a direction $v$, and each operation maps its input tangent $\dot x$ to its output tangent $\dot y=J\dot x$. At the end, one obtains the Jacobian-vector product (JVP) $J_fv$. One forward pass yields one column of the Jacobian (or one directional derivative). Obtaining the full gradient of a scalar function of $n$ inputs requires $n$ passes. Forward mode is efficient when there are few inputs and many outputs, and it needs no stored intermediate values, because tangents are computed alongside the values.

### Reverse mode

Reverse mode runs the forward pass, records the graph, and then propagates an adjoint (cotangent) backward from the output. Seed the output with $\bar L=\partial L/\partial L=1$, and each operation maps its output adjoint $\bar y$ to input adjoints $\bar x=J^\top\bar y$, adding contributions when a value is used more than once. One backward pass yields the vector-Jacobian product $v^\top J_f$, a full row of the Jacobian. For a scalar loss that row is the entire gradient with respect to every input.

**Cost.** For a scalar loss of $P$ parameters, reverse mode computes all $P$ partial derivatives at a cost that is a small constant multiple (typically 2 to 4) of the forward cost, independent of $P$. This result, sometimes called the cheap-gradient principle, is why backpropagation scales to billions of parameters. Forward mode would need $P$ passes. The price of reverse mode is memory: the backward pass needs values computed during the forward pass, so they must be stored or recomputed.

**Mixed uses.** JVPs and VJPs compose. A Hessian-vector product $Hv$ for a scalar loss can be computed as a JVP of the gradient function (forward-over-reverse) or as the gradient of $\nabla L^\top v$ (reverse-over-reverse) without ever forming $H$; both cost a small multiple of a gradient evaluation. `torch.func.jvp`, `torch.func.vjp`, `jax.jvp`, and `jax.vjp` expose the primitives.

## Backward rules for the layers used in practice

To find a backward rule, write the first-order change $dL=\bar y^\top dy$ for the upstream gradient $\bar y=\partial L/\partial y$, express $dy$ in terms of the differentials of the inputs, and read off each input's gradient.

### A single neuron

Let $x$ be the input column and $w$ a weight column of the same length. The neuron computes the dot product plus a scalar bias, $z=w^\top x+b$, then applies the logistic sigmoid $a=\sigma(z)=1/(1+e^{-z})$. Let $L(a)$ be a scalar loss. Changing $w_i$ changes $z$ at rate $x_i$, changing $x_i$ changes $z$ at rate $w_i$, and changing $b$ changes $z$ at rate one. Each of those rates is multiplied by $\sigma'(z)$ to obtain the change in $a$, then by $\partial L/\partial a$ to obtain the change in the loss. Collecting the derivatives into columns gives

$$
\frac{\partial L}{\partial w}=\frac{\partial L}{\partial a}\thinspace \sigma'(z)\thinspace x,\qquad \frac{\partial L}{\partial b}=\frac{\partial L}{\partial a}\thinspace \sigma'(z),\qquad \frac{\partial L}{\partial x}=\frac{\partial L}{\partial a}\thinspace \sigma'(z)\thinspace w.
$$

The quantity $\delta=\frac{\partial L}{\partial a}\sigma'(z)=\partial L/\partial z$ is the "error" at the pre-activation. The weight gradient is $\delta$ times the input, and the input gradient is $\delta$ times the weight. That symmetry is all of backpropagation in one neuron.

### Linear regression by hand

For predictions $\hat y_i=wx_i+b$ and mean squared error $L=\frac1N\sum_{i=1}^N(\hat y_i-y_i)^2$, let $e_i=\hat y_i-y_i$. Then

$$
\frac{\partial L}{\partial w}=\frac1N\sum_i2e_i\frac{\partial\hat y_i}{\partial w}=\frac2N\sum_ie_ix_i,\qquad \frac{\partial L}{\partial b}=\frac2N\sum_ie_i.
$$

The update moves $w$ by the average of prediction error times input: an example with a large error and a large input pulls hardest.

```python
import torch
torch.manual_seed(0)
N = 100
x = torch.randn(N, 1)
true_w, true_b = 3.0, 2.0
y = true_w * x + true_b + 0.1 * torch.randn_like(x)

w = torch.randn(1)          # no requires_grad: we differentiate by hand
b = torch.zeros(1)
lr = 0.05
for step in range(1000):
    y_hat = x * w + b
    error = y_hat - y                       # shape (N, 1)
    loss = (error ** 2).mean()              # mean over N elements
    grad_w = (2 * error * x).mean()         # (2/N) * sum_i e_i x_i
    grad_b = (2 * error).mean()             # (2/N) * sum_i e_i
    w -= lr * grad_w
    b -= lr * grad_b
print(w.item(), b.item())                   # close to 3 and 2
```

**Sum versus mean.** If the loss is the sum $\sum_i e_i^2$ rather than the mean, every gradient is $N$ times larger. The direction is unchanged. For plain SGD this multiplies the data-gradient step by $N$, which can destabilize a learning rate tuned for a mean loss. Adaptive optimizers need a separate analysis: consistently scaled Adam moments largely cancel a constant positive factor, while epsilon, clipping and regularization can change the result. The same factor appears when microbatch losses are accumulated without dividing by the number of microbatches.

### The linear layer

For a batch $X\in\mathbb{R}^{B\times D}$, weights $W\in\mathbb{R}^{D\times H}$, bias $b\in\mathbb{R}^{H}$, and output $Y=XW+\mathbf1b^\top\in\mathbb{R}^{B\times H}$, let $G=\partial L/\partial Y\in\mathbb{R}^{B\times H}$. Then $dL=\mathrm{tr}(G^\top dY)$ and $dY=dX\thinspace W+X\thinspace dW+\mathbf1\thinspace db^\top$, so

$$
\frac{\partial L}{\partial X}=GW^\top,\qquad \frac{\partial L}{\partial W}=X^\top G,\qquad \frac{\partial L}{\partial b}=G^\top\mathbf1=\sum_{i}G_{i,:}.
$$

The derivation of the first term: $\mathrm{tr}(G^\top dX\thinspace W)=\mathrm{tr}(WG^\top dX)=\mathrm{tr}\big((GW^\top)^\top dX\big)$ by cyclicity of the trace. The second: $\mathrm{tr}(G^\top X\thinspace dW)=\mathrm{tr}\big((X^\top G)^\top dW\big)$. The third: $\mathrm{tr}(G^\top\mathbf1\thinspace db^\top)=\mathbf1^\top G\thinspace db$.

Check the shapes, which is the fastest way to catch a mistake: $GW^\top$ is $(B,H)(H,D)=(B,D)$, the shape of $X$; $X^\top G$ is $(D,B)(B,H)=(D,H)$, the shape of $W$; the bias gradient sums $G$ over the batch axis, giving shape $(H)$. The weight gradient $X^\top G=\sum_ix_ig_i^\top$ is a sum of per-example outer products of the input and the output error. The bias gradient sums over the batch because the same bias was broadcast to every row: broadcasting in the forward pass becomes summation in the backward pass.

**Why the transpose appears.** For a single example $y=Wx$, a perturbation gives $dy=W\thinspace dx$, so $dL=\bar y^\top dy=\bar y^\top W\thinspace dx=(W^\top\bar y)^\top dx$, and therefore $\bar x=W^\top\bar y$. The transpose is the adjoint of the forward map: it routes each output's error back to the inputs in proportion to the weights that connected them.

### The two rules to memorize

For a layer $z=Wa_{\text{prev}}+b$ followed by $a=\phi(z)$, with $\delta=\partial L/\partial z$, the whole of backpropagation through a multilayer perceptron consists of two rules:

$$
\nabla_WL=\delta\thinspace a_{\text{prev}}^\top,\qquad \delta_{\text{prev}}=\big(W^\top\delta\big)\odot\phi'(z_{\text{prev}}).
$$

The first gives the weight gradient as an outer product of the error and the layer's input. The second carries the error one layer back: multiply by the transposed weights, then multiply elementwise by the derivative of the previous activation. Applying the second rule repeatedly from the output layer to the first is backpropagation.

### A two-layer network by hand

Consider

$$
Z_1=XW_1+b_1,\qquad H=\mathrm{ReLU}(Z_1),\qquad \hat Y=HW_2+b_2,\qquad L=\frac{1}{N}\Vert\hat Y-Y\Vert_F^2,
$$

where $N$ is the number of entries of $\hat Y$ (with one output, $N=B$). Working backward:

$$
G_{\hat Y}=\frac{\partial L}{\partial\hat Y}=\frac2N(\hat Y-Y),\qquad \nabla_{W_2}L=H^\top G_{\hat Y},\qquad \nabla_{b_2}L=\sum_iG_{\hat Y,i},\qquad G_H=G_{\hat Y}W_2^\top.
$$

The derivative of $\mathrm{ReLU}(z)=\max(0,z)$ is $1$ for $z>0$ and $0$ for $z<0$; at $z=0$ it is undefined, and frameworks use $0$. Hence

$$
G_{Z_1}=G_H\odot\mathbf 1[Z_1>0],\qquad \nabla_{W_1}L=X^\top G_{Z_1},\qquad \nabla_{b_1}L=\sum_iG_{Z_1,i},\qquad G_X=G_{Z_1}W_1^\top.
$$

```python
import torch
torch.manual_seed(0)
B, D_in, D_hidden, D_out = 32, 10, 20, 1
X = torch.randn(B, D_in); Y = torch.randn(B, D_out)
W1 = torch.randn(D_in, D_hidden) * 0.1; b1 = torch.zeros(D_hidden)
W2 = torch.randn(D_hidden, D_out) * 0.1; b2 = torch.zeros(D_out)
lr = 1e-2
for step in range(100):
    Z1 = X @ W1 + b1; H = torch.relu(Z1); Y_hat = H @ W2 + b2   # forward
    error = Y_hat - Y
    loss = (error ** 2).mean()
    # error.numel() counts the entries of error, B * D_out = N, matching the mean.
    G_y = 2 * error / error.numel()
    grad_W2 = H.T @ G_y;  grad_b2 = G_y.sum(dim=0)
    G_H = G_y @ W2.T
    G_Z1 = G_H * (Z1 > 0)
    grad_W1 = X.T @ G_Z1; grad_b1 = G_Z1.sum(dim=0)
    W1 -= lr * grad_W1; b1 -= lr * grad_b1
    W2 -= lr * grad_W2; b2 -= lr * grad_b2

# Verify the manual gradients against autograd on the final parameters.
params = [t.clone().requires_grad_() for t in (W1, b1, W2, b2)]
X_ref = X.detach().clone().requires_grad_()
loss = ((torch.relu(X_ref @ params[0] + params[1]) @ params[2] + params[3] - Y) ** 2).mean()
loss.backward()
Z1 = X @ W1 + b1; H = torch.relu(Z1); G_y = 2 * (H @ W2 + b2 - Y) / Y.numel()
G_Z1 = (G_y @ W2.T) * (Z1 > 0)
torch.testing.assert_close(params[0].grad, X.T @ G_Z1, atol=1e-6, rtol=1e-5)
torch.testing.assert_close(params[1].grad, G_Z1.sum(dim=0), atol=1e-6, rtol=1e-5)
torch.testing.assert_close(params[2].grad, H.T @ G_y, atol=1e-6, rtol=1e-5)
torch.testing.assert_close(params[3].grad, G_y.sum(dim=0), atol=1e-6, rtol=1e-5)
torch.testing.assert_close(X_ref.grad, G_Z1 @ W1.T, atol=1e-6, rtol=1e-5)
```

`error.numel()` returns the number of elements of `error`, here $B\cdot D_{\text{out}}=32$. Dividing by it matches the `.mean()` in the loss, which also divides by the number of elements.

### Activation functions and their derivatives

**Sigmoid.** $\sigma(x)=1/(1+e^{-x})$. Write $\sigma=(1+e^{-x})^{-1}$ and apply the chain rule, using $\frac{d}{dx}(1+e^{-x})=-e^{-x}$:

$$
\sigma'(x)=-(1+e^{-x})^{-2}\cdot(-e^{-x})=\frac{e^{-x}}{(1+e^{-x})^2}=\frac{1}{1+e^{-x}}\cdot\frac{e^{-x}}{1+e^{-x}}.
$$

The second factor is $1-\sigma(x)$, because $1-\frac{1}{1+e^{-x}}=\frac{1+e^{-x}-1}{1+e^{-x}}=\frac{e^{-x}}{1+e^{-x}}$. Therefore

$$
\sigma'(x)=\sigma(x)\big(1-\sigma(x)\big).
$$

Since $0<\sigma(x)<1$, the product $s(1-s)$ of a number $s\in(0,1)$ and its complement is maximized at $s=\tfrac12$ (it is a downward parabola in $s$ with vertex at $\tfrac12$), which occurs at $x=0$. The maximum is $\tfrac12\cdot\tfrac12=\tfrac14$, so

$$
0<\sigma'(x)\le\tfrac14.
$$

When sigmoid is applied independently to each coordinate of a vector, its backward pass multiplies each coordinate of the incoming gradient by a number between zero and $1/4$. For a chain of 20 such activation steps, the activation factors alone contribute at most $(1/4)^{20}=2^{-40}\approx9.1\times10^{-13}$ to the bound on the gradient norm. The linear maps between activations contribute their own factors, so the activation bound is only part of the full calculation. At $x=10$ the sigmoid derivative is already about $4.5\times10^{-5}$. A sigmoid is useful when the output needs to be a probability or a gate, but in deep hidden layers this small derivative can make learning slow.

**Tanh.** The hyperbolic tangent maps the real line to $(-1,1)$. Write $s=\sigma(2x)$. Then $\tanh x=2s-1$, which you can verify by putting $2/(1+e^{-2x})-1$ over one denominator. Differentiating gives $2\cdot2s(1-s)=4s(1-s)$. Expanding $1-(2s-1)^2$ gives the same expression. Therefore $d\tanh(x)/dx=1-\tanh^2(x)$. The derivative is one at zero. It tends to zero when $x$ is very positive or very negative, because the output tends to one of the endpoints.

**ReLU.** The function $\operatorname{ReLU}(x)=\max(0,x)$ is constant on the negative half-line and is the identity on the positive half-line. The derivative is therefore zero for $x<0$ and one for $x>0$. At zero the two slopes disagree. Backpropagation implementations choose a convention for that point, commonly zero. A unit that stays negative receives no direct gradient through that activation on those examples. It can start responding again if updates elsewhere change its inputs. Leaky ReLU keeps a gradient on the negative side by returning $\alpha x$ there, for a small $\alpha>0$.

**GELU and SiLU.** Let $\Phi(x)=\int_{-\infty}^x\varphi(t)\,dt$ be the standard normal cumulative distribution function, where $\varphi(t)=e^{-t^2/2}/\sqrt{2\pi}$ is the density. A GELU output is $x\Phi(x)$ and a SiLU output is $x\sigma(x)$. Both multiply the input by a smooth weight between zero and one. For GELU, the product rule and $\Phi'(x)=\varphi(x)$ give $\Phi(x)+x\varphi(x)$. For SiLU, the same product rule with the sigmoid derivative gives $\sigma(x)+x\sigma(x)(1-\sigma(x))$. At $x=0$ both derivatives are $1/2$ because $\Phi(0)=\sigma(0)=1/2$ and the remaining term contains $x$.

**Quick exercise.** A layer applies ReLU separately to the three entries of $z=(-2,0,3)$. The incoming gradient with respect to the output is $(7,5,-4)$. Using the zero derivative convention at the origin, find the gradient with respect to $z$.

**Solution.** The three local derivatives are $(0,0,1)$, so multiplying coordinate by coordinate gives $(0,0,-4)$. The positive entry passes the incoming gradient with its sign intact.

### Two branches of a gated activation

A common approximation to GELU replaces the Gaussian CDF by a function involving $\tanh$. Define $a=\sqrt{2/\pi}$, $b=0.044715$, and $w(x)=a(x+bx^3)$. The approximation is $g(x)=x(1+\tanh w(x))/2$. Differentiating the first factor gives $(1+\tanh w)/2$. For the second factor, the derivative of $w$ is $a(1+3bx^2)$ and the derivative of $\tanh w$ with respect to $w$ is $1-\tanh^2 w$. Combining both paths,

$$
g'(x)=\frac{1+\tanh w(x)}2
       +\frac{x}{2}\bigl(1-\tanh^2 w(x)\bigr)a(1+3bx^2).
$$

A test should compare this derivative against the approximate forward function. The exact Gaussian-CDF derivative belongs to the exact GELU forward function.

SwiGLU uses two equal-shaped arrays of preactivations, a gate $G$ and a value array $A$. It computes $H=A\odot\mathrm{SiLU}(G)$, using element-by-element multiplication. Usually two linear projections of the same input produce $A$ and $G$. In one coordinate, changing $A$ with $G$ fixed changes $H$ at rate $\mathrm{SiLU}(G)$. Changing $G$ with $A$ fixed changes $H$ at rate $A\,\mathrm{SiLU}'(G)$. If $D=\nabla_H L$ is the incoming gradient of a scalar loss $L$, the two array gradients are

$$
\nabla_A L=D\odot\mathrm{SiLU}(G),
\qquad
\nabla_G L=D\odot A\odot\mathrm{SiLU}'(G).
$$

Suppose both projections take the same row-major input $X$, with $A=XW_A$ and $G=XW_G$. The backward pass through a right matrix multiplication sends an incoming gradient $D_A$ back as $D_AW_A^\top$, and likewise for $G$. The chain rule adds those contributions because both paths start at $X$. Even if the value branch is zero at one coordinate, its gradient can be nonzero. Its branch derivative depends on the gate value, while the gate derivative depends on the value branch.

**Quick exercise.** In one coordinate, $A=3$, $G=0$, and the incoming gradient is $D=5$. What are the two branch gradients?

**Solution.** $\mathrm{SiLU}(0)=0$ and $\mathrm{SiLU}'(0)=1/2$. The value branch gets $5\cdot0=0$. The gate branch gets $5\cdot3\cdot(1/2)=7.5$. A zero forward output does not imply that every parameter affecting it has zero gradient.

### Softmax and its Jacobian

For logits $z\in\mathbb{R}^K$, $p_i=e^{z_i}/\sum_je^{z_j}$. Differentiate the quotient. For $i=j$,

$$
\frac{\partial p_i}{\partial z_i}=\frac{e^{z_i}\sum_k e^{z_k}-e^{z_i}e^{z_i}}{(\sum_ke^{z_k})^2}=p_i-p_i^2=p_i(1-p_i);
$$

for $i\neq j$, only the denominator depends on $z_j$:

$$
\frac{\partial p_i}{\partial z_j}=-\frac{e^{z_i}e^{z_j}}{(\sum_ke^{z_k})^2}=-p_ip_j.
$$

Together, $\partial p_i/\partial z_j=p_i(\delta_{ij}-p_j)$, or in matrix form

$$
J_{\mathrm{softmax}}=\mathrm{diag}(p)-pp^\top.
$$

The Jacobian is symmetric, and $J\mathbf1=p-p(p^\top\mathbf1)=p-p=0$: adding a constant to all logits does not change the output. The VJP never needs the $K\times K$ matrix:

$$
\bar z=J^\top\bar p=p\odot\bar p-p\thinspace (p^\top\bar p)=p\odot\big(\bar p-(p^\top\bar p)\mathbf1\big),
$$

which costs $O(K)$. This formula is what the backward pass of attention uses for each row of scores (Chapter 39).

### Softmax with cross-entropy

For a target distribution $y$ (one-hot or soft, with $\sum_iy_i=1$) and $L=-\sum_iy_i\log p_i$, substitute $\log p_i=z_i-\log\sum_je^{z_j}$:

$$
L=-\sum_iy_iz_i+\Big(\sum_iy_i\Big)\log\sum_je^{z_j}=-\sum_iy_iz_i+\log\sum_je^{z_j}.
$$

Differentiating with respect to $z_k$, the first term gives $-y_k$ and the second gives $e^{z_k}/\sum_je^{z_j}=p_k$. Therefore

$$
\nabla_zL=p-y.
$$

The gradient is the predicted distribution minus the target, bounded in $[-1,1]$ per entry, and it does not saturate the way sigmoid followed by squared error does. With a batch of size $B$ and a mean-reduced loss, each row's gradient is divided by $B$. For a binary target $y\in\{0,1\}$ we can instead use one logit $z$ and the sigmoid $p=1/(1+e^{-z})$. The probability assigned to the observed label is $p$ when $y=1$ and $1-p$ when $y=0$. Its negative log is $L=-y\log p-(1-y)\log(1-p)$. Differentiation first gives $dL/dp=-y/p+(1-y)/(1-p)$. The sigmoid derivative $dp/dz=p(1-p)$ cancels the denominators:
$$
\frac{dL}{dz}=-y(1-p)+(1-y)p=p-y.
$$
This cancellation explains why a confident wrong prediction retains a substantial gradient: if $y=1$ and $p$ approaches zero, the derivative approaches $-1$. In code, use a loss defined on logits so that the probability can be extremely small without taking the logarithm of a rounded zero.

**Practice.** Two examples go through the same binary classifier. They have logit zero and labels 1 and 0, respectively. What is the gradient of the mean logistic loss with respect to the two logits? What is the gradient with respect to a bias that adds the same number to both logits? Repeat if the batch contains one positive and three negatives, all with logit zero.

**Solution.** Each logit gives probability $1/2$. For the two-example batch, the unreduced derivatives are $1/2-1=-1/2$ and $1/2-0=1/2$. Divide by two for the mean loss, giving $(-1/4,1/4)$. Each logit changes at rate one with respect to the bias, so those two entries add to zero. In the four-example batch the logit derivatives are $(-1/8,1/8,1/8,1/8)$, and the bias derivative is $1/4$. An implementation that sums but forgets to divide by four would return 1 for the bias.

A useful check is to duplicate the full batch. A mean loss and its bias gradient should stay the same. A sum loss should double. This check can find a reduction bug even before you know what the trained model ought to predict.

### Numerically stable softmax and log-sum-exp

$e^{z}$ overflows float32 for $z>88.7$ and float16 for $z>11.1$. Since softmax is unchanged by subtracting a constant $c$ from every logit,

$$
\frac{e^{z_i-c}}{\sum_je^{z_j-c}}=\frac{e^{-c}e^{z_i}}{e^{-c}\sum_je^{z_j}}=\frac{e^{z_i}}{\sum_je^{z_j}},
$$

choose $c=m=\max_jz_j$. The largest exponential becomes $e^0=1$, nothing overflows, and the denominator is at least 1. The same idea gives the log-sum-exp trick:

$$
\log\sum_ie^{x_i}=m+\log\sum_ie^{x_i-m}.
$$

Compute cross-entropy from logits as $\mathrm{logsumexp}(z)-z_{\text{target}}$, never as `log(softmax(z))`, which turns an underflowed probability into $\log0=-\infty$. `torch.nn.functional.cross_entropy` takes logits for this reason. Log-sum-exp appears in likelihoods, HMM forward recursions, CRFs, energy-based models, and the online softmax of FlashAttention.

### Check the loss and its gradient on a batched example

For a target class index $y$, subtract the row maximum from every logit and call the shifted vector $s$. Evaluate the negative log-probability as $\log\sum_j\exp(s_j)-s_y$. Although the expression with unshifted logits is algebraically identical, a program that adds a very large maximum back into the normalizer and then subtracts the target logit may lose the entire difference to rounding. With two logits of $10^{20}$, the correct loss for either class is $\log2$. A mean over $B$ rows divides each row's gradient by $B$. The following check verifies the loss and the batch gradient together.

```python
import math
import torch

scores = torch.tensor([[1e20, 1e20], [3.0, -2.0]], dtype=torch.float64, requires_grad=True)
labels = torch.tensor([1, 0])
shifted = scores.detach() - scores.detach().amax(dim=1, keepdim=True)
manual_rows = torch.logsumexp(shifted, dim=1) - shifted[torch.arange(2), labels]
manual_gradient = torch.softmax(shifted, dim=1)
manual_gradient[torch.arange(2), labels] -= 1
manual_gradient /= len(labels)

library_rows = torch.nn.functional.cross_entropy(scores, labels, reduction="none")
library_rows.mean().backward()
assert math.isclose(manual_rows[0].item(), math.log(2))
assert torch.allclose(library_rows, manual_rows)
assert torch.allclose(scores.grad, manual_gradient)
```

### Layer normalization

Layer normalization of a vector $x\in\mathbb{R}^D$ computes

$$
\mu=\frac1D\sum_ix_i,\qquad \sigma^2=\frac1D\sum_i(x_i-\mu)^2,\qquad \hat x_i=\frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}},\qquad y_i=\gamma_i\hat x_i+\beta_i.
$$

Let $g=\partial L/\partial y$ and $r=1/\sqrt{\sigma^2+\epsilon}$. The parameter gradients are $\partial L/\partial\gamma_i=g_i\hat x_i$ and $\partial L/\partial\beta_i=g_i$, summed over every token in the batch because $\gamma$ and $\beta$ are shared. For the input gradient, let $\bar{\hat x}=g\odot\gamma$. Differentiating $\hat x_i=(x_i-\mu)r$ requires $\partial\mu/\partial x_j=1/D$ and

$$
\frac{\partial r}{\partial x_j}=-\tfrac12(\sigma^2+\epsilon)^{-3/2}\frac{\partial\sigma^2}{\partial x_j}=-\tfrac12r^3\cdot\frac{2}{D}(x_j-\mu)=-\frac{r^3}{D}(x_j-\mu),
$$

where $\partial\sigma^2/\partial x_j=\frac2D(x_j-\mu)$ because the term $-\frac2D\sum_i(x_i-\mu)\partial\mu/\partial x_j$ vanishes ($\sum_i(x_i-\mu)=0$). Then $\partial\hat x_i/\partial x_j=r(\delta_{ij}-\tfrac1D)-\tfrac1Dr\thinspace \hat x_i\hat x_j$, and contracting with $\bar{\hat x}$ gives

$$
\frac{\partial L}{\partial x_j}=\frac{r}{D}\Big(D\thinspace \bar{\hat x}_j-\sum_i\bar{\hat x}_i-\hat x_j\sum_i\bar{\hat x}_i\hat x_i\Big).
$$

Write $u_i=x_i-\mu$ for the centered inputs and $v=\frac1D\sum_i u_i^2$ for their variance. Adding a common constant to $x$ adds that constant to $\mu$, so $u$, $v$, and the normalization Jacobian stay the same. In the backward formula this appears as a zero sum of the input derivatives: the first two terms cancel when summed over $j$, and the last sum is zero because $\sum_j\hat x_j=0$.

The subtraction in the direction of $\hat x$ needs a qualification. Its multiplier would be the coefficient of an exact orthogonal projection if $\lVert\hat x\rVert_2^2=D$. With the usual stability constant $\epsilon>0$, the squared length is actually $Dv/(v+\epsilon)$. So the backward pass attenuates this direction rather than removing it completely. Likewise, multiplying $x$ by a positive number $c$ changes the normalized input from $u/\sqrt{v+\epsilon}$ to $u/\sqrt{v+\epsilon/c^2}$. These agree exactly when $\epsilon=0$ and $v>0$. Even then, the Jacobian with respect to the rescaled input is divided by $c$, so the gradient itself is scale-covariant. For a constant vector, $v=0$ and positive $\epsilon$ keeps the normalization defined. RMS normalization omits mean subtraction, so it has no corresponding mean-subtraction term in the derivative. The code below compares the formula to automatic differentiation.

```python
import torch
torch.manual_seed(0)
D, eps = 8, 1e-5
x = torch.randn(D, dtype=torch.float64, requires_grad=True)
gamma = torch.randn(D, dtype=torch.float64, requires_grad=True)
beta = torch.randn(D, dtype=torch.float64, requires_grad=True)
g = torch.randn(D, dtype=torch.float64)          # upstream gradient dL/dy
mu = x.mean(); var = x.var(unbiased=False); r = 1 / torch.sqrt(var + eps)
xhat = (x - mu) * r
(gamma * xhat + beta).backward(g)
gh = (g * gamma).detach(); xh = xhat.detach()
manual = r.detach() / D * (D * gh - gh.sum() - xh * (gh * xh).sum())
torch.testing.assert_close(x.grad, manual)
torch.testing.assert_close(gamma.grad, g * xh)
torch.testing.assert_close(beta.grad, g)
```

### RMS normalization and dropout

Take one input row $x\in\mathbb R^d$, with $d$ features, and a learned scale vector $\gamma\in\mathbb R^d$. RMS normalization divides by the root mean square with a positive stabilizer $\epsilon$, then scales each coordinate. Let

$$
r=\sqrt{\frac1d\sum_{j=1}^d x_j^2+\epsilon},
\qquad y_i=\gamma_i x_i/r.
$$

Unlike the centered normalization just derived, there is no subtraction of a row mean. To differentiate, write $v_i=\partial L/\partial y_i$ and $u_i=v_i\gamma_i$. The derivative of $r$ with respect to $x_j$ is $x_j/(dr)$ by the square-root rule. Thus $\partial(x_i/r)/\partial x_j=\mathbf1[i=j]/r-x_i x_j/(dr^3)$. Multiply by $u_i$ and sum over affected outputs $i$ to obtain

$$
\frac{\partial L}{\partial x_j}
 =\frac{u_j}{r}-\frac{x_j}{dr^3}\sum_i u_i x_i,
\qquad
\frac{\partial L}{\partial\gamma_i}=v_i x_i/r.
$$

The first term in the input gradient comes from the numerator of the corresponding output. The second comes from the common denominator, which couples every feature in the row. When all rows share the same $\gamma$, sum its gradient over rows.

Dropout has a simpler backward pass. For keep probability $q\in(0,1]$, draw a binary mask $m_i$ that is one with probability $q$ and compute $y_i=m_i x_i/q$ during training. The factor $1/q$ preserves the expected value of a fixed input because $\mathbb E[m_i]=q$. Given the mask drawn in that forward pass, the derivative is $m_i/q$. Backpropagation therefore uses the same mask. For example, with $q=1/2$, mask $(1,0,1)$, and incoming gradient $(4,5,6)$, the input gradient is $(8,0,12)$. Drawing a new mask for the backward pass would differentiate a different sampled computation.

The following check uses small, fixed inputs. A centered finite difference changes one coordinate by a small positive and negative amount and estimates the derivative from the difference in the two scalar losses.

```python
import numpy as np

def verify_gates_and_norm():
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    def silu(x):
        return x * sigmoid(x)

    def approximate_gelu(x):
        w = np.sqrt(2 / np.pi) * (x + .044715 * x**3)
        return .5 * x * (1 + np.tanh(w))

    def finite_difference(function, value, step=1e-5):
        derivatives = np.empty_like(value)
        for i in range(len(value)):
            shift = np.zeros_like(value)
            shift[i] = step
            derivatives[i] = (function(value + shift) - function(value - shift)) / (2 * step)
        return derivatives

    gate = np.array([-.7, .4, 1.3])
    value = np.array([.2, -.8, 1.1])
    upstream = np.array([1.2, -.5, .6])
    sig = sigmoid(gate)
    derivative_silu = sig + gate * sig * (1 - sig)
    np.testing.assert_allclose(
        finite_difference(lambda a: upstream @ (a * silu(gate)), value),
        upstream * silu(gate), atol=1e-9)
    np.testing.assert_allclose(
        finite_difference(lambda g: upstream @ (value * silu(g)), gate),
        upstream * value * derivative_silu, atol=1e-9)

    c = np.sqrt(2 / np.pi)
    tanh_w = np.tanh(c * (gate + .044715 * gate**3))
    derivative_gelu = .5 * (1 + tanh_w) + .5 * gate * (1 - tanh_w**2) * c * (1 + 3 * .044715 * gate**2)
    np.testing.assert_allclose(
        finite_difference(lambda x: upstream @ approximate_gelu(x), gate),
        upstream * derivative_gelu, atol=1e-9)

    scale = np.array([1.1, .9, 1.2])
    eps = 1e-4
    def normalization_loss(x, gamma):
        r = np.sqrt(np.mean(x**2) + eps)
        return upstream @ (gamma * x / r)

    r = np.sqrt(np.mean(value**2) + eps)
    u = upstream * scale
    input_grad = u / r - value * (u @ value) / (len(value) * r**3)
    scale_grad = upstream * value / r
    np.testing.assert_allclose(
        finite_difference(lambda x: normalization_loss(x, scale), value),
        input_grad, atol=1e-9)
    np.testing.assert_allclose(
        finite_difference(lambda gamma: normalization_loss(value, gamma), scale),
        scale_grad, atol=1e-9)

    mask = np.array([1., 0., 1.])
    np.testing.assert_allclose(
        finite_difference(lambda x: upstream @ (mask * x / .5), value),
        upstream * mask / .5, atol=1e-9)

verify_gates_and_norm()
```

### Residual connections

For $y=x+F(x)$, the Jacobian is $I+J_F$, so $\bar x=\bar y+J_F^\top\bar y$. The identity path delivers the upstream gradient unchanged, whatever happens inside $F$. Across $L$ residual blocks,

$$
\frac{\partial x_L}{\partial x_0}=\prod_{l=1}^{L}\big(I+J_{F_l}\big)=I+\sum_lJ_{F_l}+\sum_{l<m}J_{F_m}J_{F_l}+\cdots,
$$

an expansion that always contains the identity term. Without skips, the product $\prod_lJ_{F_l}$ can shrink or grow exponentially in $L$. "Residual connections help gradient flow" is only a slogan; the displayed expansion is the argument behind it.

**Pre-norm versus post-norm.** A post-norm block computes $x_{l+1}=\mathrm{LN}(x_l+F(x_l))$, with Jacobian $J_{\mathrm{LN}}(I+J_F)$, so even the identity path passes through every normalization's Jacobian. A pre-norm block computes $x_{l+1}=x_l+F(\mathrm{LN}(x_l))$, with Jacobian $I+J_FJ_{\mathrm{LN}}$, keeping an explicit identity. This is why pre-norm Transformers tolerate depth and higher learning rates more easily, and why post-norm models typically need learning-rate warmup. Post-norm is not wrong: with careful initialization and warmup it trains well and can give better final quality. Chapter 18 returns to this choice.

### Fit one feature without automatic differentiation

Use a model $\hat y_i=w x_i+b$ and mean squared loss. The residual for row $i$ is $e_i=w x_i+b-y_i$. Its squared error has derivative $2e_i x_i$ with respect to the slope and $2e_i$ with respect to the intercept. Average those terms over the rows, then update both parameters from that same pair of derivatives. The training sample contains 100 noisy points generated from a slope of 3 and an intercept of 2. Compare the result against a least-squares fit to the actual observations, since the finite sample with noise need not have exactly the generating parameters.

```python
import torch

fit_generator = torch.Generator().manual_seed(0)
fit_x = torch.randn(100, 1, generator=fit_generator, dtype=torch.float64)
fit_y = 3.0 * fit_x + 2.0 + 0.1 * torch.randn(
    fit_x.shape, generator=fit_generator, dtype=torch.float64
)
fit_w, fit_b = torch.zeros((), dtype=torch.float64), torch.zeros((), dtype=torch.float64)
for _ in range(1000):
    residual = fit_w * fit_x + fit_b - fit_y
    slope_gradient = 2 * (residual * fit_x).mean()
    intercept_gradient = 2 * residual.mean()
    fit_w -= 0.05 * slope_gradient
    fit_b -= 0.05 * intercept_gradient
design_fit = torch.cat((fit_x, torch.ones_like(fit_x)), dim=1)
reference_fit = torch.linalg.lstsq(design_fit, fit_y).solution[:, 0]
assert torch.allclose(torch.stack((fit_w, fit_b)), reference_fit, atol=1e-9, rtol=0.0)
```

## Vanishing and exploding gradients

For a deep feed-forward network $h_l=\phi(W_lh_{l-1})$, the gradient with respect to an early activation is

$$
\frac{\partial L}{\partial h_1}=W_2^\top D_2W_3^\top D_3\cdots W_L^\top D_L\thinspace \frac{\partial L}{\partial h_L},
$$

where $D_l=\mathrm{diag}(\phi'(z_l))$ holds the activation derivatives. The norm of a product of $L$ matrices behaves roughly like the product of typical gains. If each factor shrinks vectors by about $\gamma<1$, the gradient decays like $\gamma^L$; if each amplifies by $\gamma>1$, it grows like $\gamma^L$. Sigmoids give $\Vert D_l\Vert\le\tfrac14$, which strongly favours vanishing. Weight matrices with spectral norms above 1 favour explosion. Recurrent networks are the extreme case because the same $W$ is applied at every time step (Chapter 15).

The remedies attack each factor. Initialization schemes (Xavier, He; Chapter 13) choose weight scales so that the variance of activations and gradients is preserved layer to layer. ReLU-family activations avoid the $\tfrac14$ ceiling. Normalization layers keep pre-activations in a well-scaled range. Residual connections add the identity path. Gated recurrent units add an additive memory path. Gradient clipping limits the damage when explosion happens anyway.

### Gradient clipping

Global-norm clipping computes the norm of the entire gradient vector, $\Vert g\Vert=(\sum_{\text{all params}}g_i^2)^{1/2}$, and rescales:

$$
g\leftarrow g\cdot\min\Big(1,\ \frac{c}{\Vert g\Vert}\Big).
$$

If $\Vert g\Vert\le c$ nothing changes; otherwise the gradient is scaled so its norm is exactly $c$. The direction is preserved, so the update is still a descent direction for small enough steps. Elementwise clipping, $g_i\leftarrow\max(-c,\min(c,g_i))$, changes the direction. It is a different algorithm with different behaviour, not a variant of the same safeguard. In distributed training, the global norm must be computed over all shards (an all-reduce of the squared norms) before clipping, or each worker clips with a different scale. A clip threshold of 1.0 is common for Transformer pretraining. Frequent clipping is a symptom of instability (Chapter 43) worth logging, not a fix.

## Taylor expansions, the Hessian, and stationary points

For a function with continuous second derivatives near $x$, the second-order Taylor expansion of $f:\mathbb{R}^n\to\mathbb{R}$ around $x$ is

$$
f(x+\delta)=f(x)+\nabla f(x)^\top\delta+\tfrac12\delta^\top H(x)\delta+o(\Vert\delta\Vert^2),\qquad H_{ij}=\frac{\partial^2f}{\partial x_i\partial x_j}.
$$

To see where the quadratic term comes from, set $g(t)=f(x+t\delta)$ for $0\le t\le1$. Then $g'(0)=\nabla f(x)^\top\delta$ by the chain rule, and $g''(t)=\delta^\top H(x+t\delta)\delta$. Integrating $g''$ twice gives
$$
g(1)=g(0)+g'(0)+\int_0^1(1-t)g''(t)\,dt.
$$
Replace $H(x+t\delta)$ by $H(x)$ inside the integral. The factor $\int_0^1(1-t)\,dt=1/2$ gives the quadratic term. Continuity of the Hessian means the difference between the two matrices tends to zero uniformly on this short line segment as $\delta\to0$. Multiplying that difference on each side by $\delta$ leaves an error whose ratio to $\|\delta\|^2$ tends to zero. This is the meaning of the remainder $o(\|\delta\|^2)$. The Hessian is symmetric when the second partial derivatives are continuous. At a stationary point, $\nabla f=0$, the Hessian classifies the point. If $H\succ0$ (all eigenvalues positive), it is a strict local minimum. If $H\prec0$, a strict local maximum. If $H$ has eigenvalues of both signs, it is a saddle point. If the Hessian is positive or negative semidefinite and has a zero eigenvalue, higher-order terms along the zero-curvature directions can decide the outcome. A singular Hessian with eigenvalues of both signs still certifies a saddle.

**A saddle.** $f(x,y)=x^2-y^2$ has $\nabla f=(2x,-2y)^\top$, zero at the origin, and Hessian $\mathrm{diag}(2,-2)$. Along the $x$-axis the origin is a minimum ($f(x,0)=x^2\ge0$); along the $y$-axis it is a maximum ($f(0,y)=-y^2\le0$). A zero gradient does not imply a minimum. The example shows why testing the gradient alone cannot certify a minimum. A negative Hessian eigenvalue identifies a direction of decrease to second order.

To obtain a step-size bound, consider a quadratic loss near a strict minimum $x_\ast$. Write $e=x-x_\ast$ for the current error and assume the quadratic has positive definite Hessian $H$, so its gradient is $He$. A gradient step of size $\eta$ changes the error to $e-\eta He$. If $u$ is a unit eigenvector with $Hu=\lambda u$, the coefficient of $e$ along $u$ is multiplied by $1-\eta\lambda$. For that coefficient to contract in magnitude, $-1<1-\eta\lambda<1$, or $0<\eta<2/\lambda$. The step must work for every direction, so the upper bound uses the largest eigenvalue. For a smooth nonquadratic loss near a stationary point, the same calculation describes the linearized update. It gives a local test when all the eigenvalues are positive. Negative curvature makes $1-\eta\lambda>1$ for any positive step, and zero curvature requires an analysis beyond the linear term.

### Practice when the Hessian is zero

The functions $x^4$, $-x^4$ and $x^3$ all have first and second derivatives zero at $x=0$. The first is positive for every nearby nonzero $x$, giving a strict local minimum. The second is negative there, giving a strict local maximum. The third is negative to the left of zero and positive to the right, so it has neither. The same gradient and Hessian can describe all three behaviors at the point. Look beyond the quadratic term when the curvature test is inconclusive.

## Gradient checking

When implementing a custom backward pass, compare it with finite differences. The central difference

$$
\frac{\partial L}{\partial\theta_i}\approx\frac{L(\theta+\epsilon e_i)-L(\theta-\epsilon e_i)}{2\epsilon}
$$

has truncation error $O(\epsilon^2)$. To see this, expand both evaluations: $L(\theta\pm\epsilon e_i)=L\pm\epsilon\partial_iL+\tfrac12\epsilon^2\partial_i^2L\pm\tfrac16\epsilon^3\partial_i^3L+O(\epsilon^4)$; in the difference the even-order terms cancel, leaving $2\epsilon\partial_iL+\tfrac13\epsilon^3\partial_i^3L$, and dividing by $2\epsilon$ leaves an error of order $\epsilon^2$. The one-sided difference $(L(\theta+\epsilon e_i)-L(\theta))/\epsilon$ has error $O(\epsilon)$.

Do not make $\epsilon$ arbitrarily small. Each evaluation of $L$ carries a rounding error of about $u|L|$, where $u$ is the unit roundoff, so the difference quotient has a rounding error of order $u|L|/\epsilon$. Total error is roughly $c_1\epsilon^2+c_2u/\epsilon$, minimized near $\epsilon\sim u^{1/3}$: about $5\times10^{-6}$ in float64 ($u\approx1.1\times10^{-16}$), and about $5\times10^{-3}$ in float32, where gradient checks are unreliable. Always gradient-check in float64. Compare with a relative error,

$$
\frac{|g_{\text{analytic}}-g_{\text{numeric}}|}{\max(|g_{\text{analytic}}|,|g_{\text{numeric}}|,\tau)},
$$

with a small floor $\tau$ to avoid dividing by zero. Values around $10^{-7}$ or smaller indicate agreement in float64. Check away from kinks: at a ReLU's zero, or for a max that changes its argmax within $\pm\epsilon$, finite differences straddle the nondifferentiable point and disagree for legitimate reasons. Random inputs avoid such points with high probability. `torch.autograd.gradcheck` automates this.

```python
import torch
def f(x): return x ** 3 + 2 * x
x = 3.0; eps = 1e-5
numerical = (f(x + eps) - f(x - eps)) / (2 * eps)
analytical = 3 * x ** 2 + 2
print(numerical, analytical)    # 29.0000000000... and 29.0

from torch.autograd import gradcheck
lin = torch.nn.Linear(4, 3).double()
inp = torch.randn(5, 4, dtype=torch.float64, requires_grad=True)
print(gradcheck(lambda t: torch.tanh(lin(t)).sum(), (inp,)))   # True
```

## Autograd in PyTorch: semantics that matter

### Building and running the graph

Any operation on a tensor with `requires_grad=True` records a node in the graph, holding a reference to its backward function and to whatever tensors that function needs. Calling `.backward()` on a scalar seeds the output gradient with 1 and traverses the graph in reverse topological order, accumulating into the `.grad` field of each leaf tensor that requires gradients.

```python
import torch
x = torch.tensor(2.0, requires_grad=True)
y = x ** 3 + 2 * x
y.backward()
print(x.grad)      # tensor(14.): dy/dx = 3x^2 + 2 = 3*4 + 2
```

### Gradients accumulate

`.backward()` adds into `.grad`; it does not overwrite.

```python
x = torch.tensor(2.0, requires_grad=True)
(x ** 2).backward(); print(x.grad)   # 4
(x ** 2).backward(); print(x.grad)   # 8, not 4
```

This is deliberate. It implements the "paths add" rule across separate backward calls and makes gradient accumulation over microbatches free. The cost is that every training loop must clear gradients:

```python
# fragment: a usage pattern, not a standalone script
optimizer.zero_grad(set_to_none=True)
loss.backward()
optimizer.step()
```

`set_to_none=True` (the default in recent PyTorch) releases the gradient tensors instead of writing zeros into them. That saves a memory-bandwidth pass, and the next backward allocates and writes the gradient directly instead of adding to zeros. Code that reads `.grad` must then handle `None`.

### Gradient accumulation

To emulate a batch of $B=Kb$ with microbatches of size $b$, run $K$ forward-backward passes before one optimizer step, dividing each microbatch loss by $K$ so that the accumulated gradient is the mean:

```python
# fragment: a usage pattern, not a standalone script
optimizer.zero_grad(set_to_none=True)
for k in range(K):
    loss = compute_loss(model, microbatch[k]) / K
    loss.backward()            # adds into .grad
optimizer.step()
```

The accumulated gradient is $\frac1K\sum_kg_k$, which equals the full-batch mean gradient when microbatches have equal size and the per-microbatch loss is a mean. With unequal sizes (for example, a variable number of non-padding tokens per microbatch in language modelling), divide the summed loss by the total token count across all microbatches, or the effective weighting of examples changes. Forgetting the division multiplies the gradient by $K$. That scales an unmodified SGD step by $K$; it is not a general learning-rate equivalence for Adam/AdamW, clipping or mixed-precision state. Memory does not grow with $K$: there is one gradient buffer per parameter, to which each microbatch adds, and each microbatch's activations are freed after its backward. Batch normalization statistics, however, are computed per microbatch, so accumulation is not exactly equivalent for models that use it.

### Stopping gradients: `detach`, `no_grad`, `inference_mode`

`y = x.detach()` returns a tensor sharing storage with `x` but cut from the graph; gradients will not flow through `y` into `x`. It is the stop-gradient operator used for target networks in Q-learning, the targets of BYOL and DINO, straight-through estimators, and EMA teachers. Detaching by accident silently stops a branch from learning, so test that every parameter you expect to train receives a nonzero gradient. Inside `with torch.no_grad():` no graph is recorded, which is right for evaluation and for manual parameter updates. `torch.inference_mode()` additionally skips autograd's version-counter bookkeeping and is faster still; tensors created under it cannot later be used in autograd.

### In-place operations

`x += 1`, `relu_()`, and slice assignment modify a tensor's storage. If autograd saved that tensor for a backward computation, the saved value is now wrong. PyTorch tracks a version counter on each tensor and raises an error at backward time ("one of the variables needed for gradient computation has been modified by an inplace operation") when it detects this. In-place operations save memory but should be used only where the overwritten value is not needed for backward. A ReLU can be computed in place, because its backward needs only the sign of its output.

### What autograd stores, and why training needs more memory than inference

Autograd stores, for each operation, only what that operation's backward formula needs. For $z=xy$ the backward needs both $x$ and $y$, because $\partial z/\partial x=y$ and $\partial z/\partial y=x$. For $z=x+y$ it needs nothing. For ReLU it needs the output (or a 1-bit mask). For a linear layer $Y=XW$, the weight gradient $X^\top G$ needs the input $X$, and the input gradient $GW^\top$ needs $W$ (which is stored anyway). For softmax, the backward formula $p\odot(\bar p-(p^\top\bar p)\mathbf 1)$ needs the output $p$. Memory therefore depends on the operations' backward formulas, not just on the number of operations. Inference can free each intermediate as soon as its consumers have run; training must keep saved tensors alive until the backward pass reaches them. For a Transformer, these saved activations scale with batch size times sequence length times width times depth and often dominate memory. Chapter 40 counts them exactly.

### Activation checkpointing

Checkpointing stores only selected activations (checkpoints) during the forward pass and recomputes the others from the nearest checkpoint during the backward pass. For a chain of $n$ equal layers, storing every $k$-th activation needs about $n/k$ stored activations plus the $k$ recomputed within the segment being processed, a total of about $n/k+k$, minimized at $k=\sqrt n$ with memory $O(\sqrt n)$ and one extra forward pass of compute (Chen et al., 2016). In Transformers one typically checkpoints at block boundaries, trading roughly 30% more compute (one extra forward of each block, against a forward-plus-backward cost of about three forwards) for most of the activation memory. Selective checkpointing recomputes only cheap but memory-heavy operations such as attention softmax and elementwise activations.

Checkpointing and gradient accumulation solve different problems. Accumulation addresses "my desired batch does not fit", by processing it sequentially. Checkpointing addresses "the activations of even one microbatch do not fit", by recomputing them. They are often combined. Recomputation must reproduce the original forward exactly, including dropout masks, which is why checkpoint implementations save and restore the random-number generator state.

### `retain_graph` and `create_graph`

After `.backward()`, PyTorch frees the saved tensors of the graph. Calling backward twice through the same graph raises an error unless the first call used `retain_graph=True`, which keeps the saved tensors alive. Use it only when you genuinely need two backward passes through one forward; leaving it on is a common memory leak. `create_graph=True` is different: it records the backward computation itself as a graph, so the gradient can be differentiated again. It is needed for higher-order derivatives: Hessian-vector products, gradient penalties (WGAN-GP, Chapter 23), MAML (Chapter 58), and physics-informed losses involving derivatives of the network (Chapter 56).

```python
import torch
w = torch.randn(3, requires_grad=True)
loss = (w ** 4).sum()
(g,) = torch.autograd.grad(loss, w, create_graph=True)   # g = 4 w^3, differentiable
v = torch.tensor([1.0, 0.0, 0.0])
(hv,) = torch.autograd.grad(g @ v, w)                     # H v = 12 w^2 * v
print(torch.allclose(hv, 12 * w.detach() ** 2 * v))      # True
```

### Custom backward functions

When a forward computation is numerically unstable to differentiate automatically, or when a cheaper backward exists, define both passes:

```python
import torch
class StableSoftplus(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.nn.functional.softplus(x)      # log(1 + e^x), computed stably
    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        return grad_out * torch.sigmoid(x)          # d/dx log(1+e^x) = sigmoid(x)

x = torch.randn(5, dtype=torch.float64, requires_grad=True)
print(torch.autograd.gradcheck(StableSoftplus.apply, (x,)))   # True
```

### Loss scaling for float16

Float16's smallest positive normal number is $2^{-14}\approx6.1\times10^{-5}$, and its smallest subnormal is $2^{-24}\approx6.0\times10^{-8}$; gradients below that flush to zero. Loss scaling backpropagates $sL$ instead of $L$, which multiplies every gradient by $s$ and lifts small gradients into range. Before the optimizer step, the gradients are divided by $s$ (in float32), recovering the original values when nothing overflowed. Dynamic loss scaling starts with a large $s$ (for example $2^{16}$), halves it and skips the step whenever an infinity or NaN appears in the gradients, and doubles it after a run of clean steps. bfloat16 has the exponent range of float32 (smallest normal about $1.2\times10^{-38}$), so it rarely needs loss scaling. Chapter 6 develops floating-point formats; Chapter 40 covers mixed-precision training.

### Where NaNs come from

A NaN is a symptom whose cause usually occurred earlier. The common sequences are an overflow to $\infty$ followed by $\infty-\infty$ or $0\cdot\infty$; division $0/0$ (normalizing a zero vector, a variance of zero without $\epsilon$); $\log0=-\infty$ that later meets a zero multiplier; $\log$ or $\sqrt{}$ of a negative number produced by rounding; and the gradient of $\sqrt{x}$ at $x=0$, which is infinite. A subtle case is `torch.where(mask, safe, unsafe)`: the backward pass computes gradients of both branches, and an infinite gradient in the unselected branch multiplied by a zero mask still produces NaN. Clamp the input of the unsafe branch instead. The procedure for isolating the first nonfinite value (forward hooks, `torch.autograd.detect_anomaly`, bisection over steps) is in Chapter 43.

## A scalar autograd engine from scratch

The following engine implements reverse mode on scalars. Every value records its parents and a closure computing its local backward rule. `backward()` sorts the graph topologically and applies the closures in reverse order.

```python
import math

class Value:
    def __init__(self, data, children=(), op=""):
        self.data = float(data)
        self.grad = 0.0
        self._prev = set(children)
        self._backward = lambda: None
        self._op = op

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        def _backward():
            self.grad += out.grad            # d(a+b)/da = 1
            other.grad += out.grad           # d(a+b)/db = 1
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad += other.data * out.grad   # d(ab)/da = b
            other.grad += self.data * out.grad   # d(ab)/db = a
        out._backward = _backward
        return out

    def __pow__(self, k):
        out = Value(self.data ** k, (self,), f"**{k}")
        def _backward():
            self.grad += k * self.data ** (k - 1) * out.grad
        out._backward = _backward
        return out

    def __neg__(self): return self * -1
    def __sub__(self, other): return self + (-other)
    def __radd__(self, other): return self + other
    def __rmul__(self, other): return self * other

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")
        def _backward():
            self.grad += (1 - t * t) * out.grad   # d tanh/dx = 1 - tanh^2
        out._backward = _backward
        return out

    def exp(self):
        e = math.exp(self.data)
        out = Value(e, (self,), "exp")
        def _backward():
            self.grad += e * out.grad
        out._backward = _backward
        return out

    def backward(self):
        topo, visited = [], set()
        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)          # appended after all of its inputs
        build(self)
        self.grad = 1.0                 # dL/dL = 1 seeds reverse mode
        for node in reversed(topo):
            node._backward()

x, w, b = Value(2.0), Value(-3.0), Value(1.0)
z = x * w + b                           # z = -5
y = z.tanh()
y.backward()
print(x.grad, w.grad, b.grad)
# dy/dz = 1 - tanh(-5)^2 ~ 1.8158e-4; dy/dx = w * dy/dz, dy/dw = x * dy/dz, dy/db = dy/dz
```

Three design points matter. The seed is 1 because $\partial L/\partial L=1$. The traversal must be reverse topological: a node that feeds two later branches must receive both contributions before it propagates further back, which is guaranteed because `build` appends a node only after all of its inputs, so in the reversed order every consumer precedes its inputs. And every local rule uses `+=`, implementing "paths add". A tensor library replaces each scalar rule with the matrix rules derived above; PyTorch's engine additionally schedules independent branches on different devices and frees saved tensors as soon as their backward has run.

## From one graph to many devices

Suppose several workers each hold a copy of the same model. Each worker evaluates it on its own shard of the current batch. Let $n_r$ be the number of contributing examples on worker $r$, and let $G_r$ be the sum of their individual loss gradients. The loss over the whole batch is the sum of the individual losses divided by $n=\sum_r n_r$. Since differentiation is linear, its gradient is
$$
g=\frac{\sum_r G_r}{\sum_r n_r}.
$$
If the local gradients are means $g_r=G_r/n_r$, this is a weighted average $\sum_r(n_r/n)g_r$. Averaging the local means with equal weights is correct only when the shard sizes are equal. With sequence padding, replace the example counts by the numbers of real tokens if the intended loss averages over tokens.

**Example.** One worker processes one example with gradient 6. Another processes three with gradients 0, 0, and 2. The local means are 6 and $2/3$, whose unweighted mean is $10/3$. The full batch mean is $(6+0+0+2)/4=2$. An all-reduce is a communication operation that combines worker values and returns the result to all workers. Here we can use it to sum gradients and counts separately, then divide. Gradient accumulation follows the same calculation when shards are processed in sequence on one worker. This equivalence presumes that the loss and its evaluation decompose across shards. A layer that computes statistics from its own shard can make the local forward calculation differ from a full-batch calculation.

### Gradient scaling and optimizer scaling are different operations

For plain SGD without other terms, replacing $g_t$ by a fixed $c g_t$ multiplies its data-gradient step by $c$. Adam and AdamW normalize first and second moments. When the *entire history* is scaled consistently by a positive constant, $m_t$ becomes $c m_t$ and $v_t$ becomes $c^2v_t$. Ignoring epsilon, their normalized ratio is unchanged. With epsilon outside the square root, scaling is equivalent to changing epsilon to $\epsilon/c$, not to multiplying the learning rate by $c$. Changing scale midway without rescaling stored moments does not satisfy this argument.

Clipping changes the history differently on different steps. A fixed threshold applied after scaling is crossed at original norm $\tau/c$, so small and large batches need not receive the same relative factors. Coupled L2 regularization adds an unscaled parameter term to the gradient, while decoupled AdamW decay is a separate shrinkage. Mixed-precision loss scaling is intended to be undone before clipping and stepping; leaving it in place changes those operations. Chapter 5 derives the optimizer recurrences and Chapter 47 traces the full update state.

The fixture uses prescribed linear-loss gradient vectors so that both runs see exactly the same mathematical gradient history up to a factor of 64. This isolates optimizer semantics from different parameter trajectories in a nonlinear training problem. Without clipping, AdamW's final parameters nearly match at small epsilon. With clipping, the variable gradient norms change the moment history and the parameters differ. This is not a performance benchmark.

```python
import numpy as np
import torch

p2_scale_gradients = [np.array([.01, .02]), np.array([1., -.2]), np.array([.02, .01])]
p2_scale_initial = np.array([.3, -.7])
def p2_scaled_adamw(scale, threshold=None):
    parameter = torch.tensor(p2_scale_initial, requires_grad=True)
    optimizer = torch.optim.AdamW([parameter], lr=.01, weight_decay=.01, eps=1e-8)
    clipped = 0
    for gradient in p2_scale_gradients:
        optimizer.zero_grad(set_to_none=True)
        parameter.grad = torch.tensor(scale*gradient)
        if threshold is not None:
            clipped += np.linalg.norm(scale*gradient) > threshold
            torch.nn.utils.clip_grad_norm_([parameter], threshold)
        optimizer.step()
    return parameter.detach().numpy(), clipped

p2_mean_adam, _ = p2_scaled_adamw(1.)
p2_sum_adam, _ = p2_scaled_adamw(64.)
assert np.allclose(p2_mean_adam, p2_sum_adam, atol=1e-6)
p2_mean_clipped, p2_mean_clips = p2_scaled_adamw(1., .1)
p2_sum_clipped, p2_sum_clips = p2_scaled_adamw(64., .1)
assert not np.allclose(p2_mean_clipped, p2_sum_clipped, atol=1e-5)
p2_sgd_mean_delta = -.01*np.sum(p2_scale_gradients, axis=0)
p2_sgd_sum_delta = -.01*np.sum(np.array(p2_scale_gradients)*64, axis=0)
assert np.allclose(p2_sgd_sum_delta, 64*p2_sgd_mean_delta)
print('AdamW no-clip parameter discrepancy', np.linalg.norm(p2_sum_adam-p2_mean_adam),
      'with clipping', np.linalg.norm(p2_sum_clipped-p2_mean_clipped),
      'clipped steps', p2_mean_clips, p2_sum_clips)
```

**Exercise 2.SC1.** AdamW's mean-loss gradients have coordinate scale $10^{-6}$ and global norm .5. A sum over 64 equal-size examples replaces the mean, with clipping threshold one and epsilon $10^{-8}$. What changes? **Solution.** Without clipping or inconsistent history, epsilon's relative size falls from about .01 to .000156, so the normalized update changes by roughly one percent rather than by 64. The summed norm is about 32, however, so clipping applies. Its factors depend on each batch's norm, changing moment history. Preserve the intended loss normalization or change the clipping convention coherently; “the learning rate multiplied by 64” is an SGD-only shortcut.


## The theory behind automatic differentiation

The sections above derive the backward rules and the semantics of PyTorch's autograd. Expert interviews for research engineers ask the next layer of questions. What exactly must hold for the chain rule to apply? Why is a gradient never more than a few times the cost of the function, and what is the precise statement? How little memory can a backward pass use, and at what recomputation cost? What does backpropagation return at a ReLU kink, and is it a valid generalised derivative? How are fixed points, solvers and eigendecompositions differentiated, and when do those derivatives fail? This section answers each with a statement, its assumptions and a proof or a labelled proof sketch, followed by a laboratory.

### What differentiable means, and what the chain rule needs

A function $f:\mathbb R^n\to\mathbb R^m$ is (Fréchet) differentiable at $x$ if there is a linear map $J$ with

$$
\lim_{h\to0}\frac{\Vert f(x+h)-f(x)-Jh\Vert}{\Vert h\Vert}=0,
$$

the limit taken over all $h\to0$, not only along lines. It is Gateaux differentiable if every directional derivative $\lim_{t\to0}(f(x+tu)-f(x))/t$ exists and is linear in $u$. The two notions differ. For $f(x,y)=x^3y/(x^6+y^2)$ with $f(0,0)=0$, every directional derivative at the origin is zero (along $y=ax$ the ratio behaves like $t^2$), so the Gateaux derivative is the zero map; but along the curve $y=x^3$ the function equals $\tfrac12$, so $f$ is not even continuous at the origin. The chain rule, and hence backpropagation, is a theorem about Fréchet derivatives: if $g$ is differentiable at $x$ and $f$ at $g(x)$, then $f\circ g$ is differentiable at $x$ with Jacobian $J_f(g(x))J_g(x)$. With only directional derivatives the composition rule can fail. A sufficient condition that is easy to check is that all partial derivatives exist and are continuous near $x$; every smooth layer satisfies it, and the interesting failures are the points where a layer is not differentiable at all, treated below.

### The cost of reverse mode

**Theorem (cheap gradient principle; Baur and Strassen 1983, Griewank and Walther 2008).** Let $f:\mathbb R^n\to\mathbb R$ be evaluated by a straight-line program of elementary operations, each with at most two arguments and each with known local partial derivatives. Then reverse mode computes all $n$ partial derivatives with a number of operations at most a constant $\omega$ times that of evaluating $f$, where $\omega$ does not depend on $n$; it needs memory proportional to the number of operations recorded.

*Proof sketch.* Index the program's values $v_1,\ldots,v_N$, with $v_{n+k}=\phi_k(v_{i_k},v_{j_k})$. The adjoint $\bar v_i=\partial f/\partial v_i$ satisfies $\bar v_i=\sum_{k:\thinspace i\in\{i_k,j_k\}}\bar v_{n+k}\thinspace\partial\phi_k/\partial v_i$, the paths-add rule. Process $k=N-n,\ldots,1$ in reverse order. At step $k$ the adjoint $\bar v_{n+k}$ is final, because every use of $v_{n+k}$ comes later in the program and has already been processed, so step $k$ adds at most two products into $\bar v_{i_k}$ and $\bar v_{j_k}$. If evaluating the local partials of $\phi_k$ costs at most $c$ times evaluating $\phi_k$ itself, which holds with a small $c$ for $+$, $\times$, $\sin$, $\exp$, $\tanh$ and the other elementary functions (often the partial reuses the forward value, as for $\exp$ and $\tanh$), then the reverse sweep costs at most $(c+4)$ times the forward cost per operation, and the bound follows by summing. Every intermediate value read in a local partial must be available during the reverse sweep, which is the memory requirement. $\square$

The constant depends on the cost model; Baur and Strassen proved a factor of 3 for the non-scalar multiplications of arithmetic circuits, and Griewank and Walther's temporal-complexity model, which counts memory traffic, gives a factor between 3 and 4. The statement is about operation counts, not wall-clock time: on accelerators the backward pass of a matrix multiplication performs two matrix multiplications of the same size (Chapter 1's $\bar W=\bar y x^\top$ and $\bar x=W^\top\bar y$), which is where the familiar "backward is about twice the forward" comes from. Forward mode, by contrast, computes one directional derivative per sweep, so a full gradient costs $n$ sweeps, and a full Jacobian of $f:\mathbb R^n\to\mathbb R^m$ costs $\min(n,m)$ sweeps in the cheaper mode. Two consequences are worth stating in an interview. A Hessian–vector product is a directional derivative of the gradient and costs a constant times a gradient, but the full Hessian costs $n$ such products, and there is no analogous cheap-Hessian principle for a general program. And the memory cost is the real limitation of reverse mode; checkpointing trades it back for recomputation.

```python
import math, numpy as np

# Cost of reverse mode on a recorded tape: count forward and adjoint operations.
def ad_tape_costs(seed=201, n_inputs=50, n_ops=2000):
    g = np.random.default_rng(seed)
    vals = list(g.standard_normal(n_inputs)); tape = []
    fwd = 0
    for k in range(n_ops):
        op = g.choice(['add', 'mul', 'sin', 'tanh'])
        i = int(g.integers(len(vals))); j = int(g.integers(len(vals)))
        if op == 'add': v = vals[i] + vals[j]
        elif op == 'mul': v = vals[i] * vals[j]
        elif op == 'sin': v = math.sin(vals[i])
        else: v = math.tanh(vals[i])
        fwd += 1; tape.append((op, i, j)); vals.append(v)
    # scalar output: the sum of every computed value, so it depends on every input
    adj = [0.0] * n_inputs + [1.0] * n_ops; bwd = 0
    for k in range(n_ops - 1, -1, -1):
        op, i, j = tape[k]; node = n_inputs + k; a = adj[node]
        if op == 'add': adj[i] += a; adj[j] += a; bwd += 2
        elif op == 'mul': adj[i] += a * vals[j]; adj[j] += a * vals[i]; bwd += 4
        elif op == 'sin': adj[i] += a * math.cos(vals[i]); bwd += 3
        else: adj[i] += a * (1 - vals[node] ** 2); bwd += 3
    def run(x):
        v = list(x)
        for op, i, j in tape:
            v.append(v[i] + v[j] if op == 'add' else v[i] * v[j] if op == 'mul'
                     else math.sin(v[i]) if op == 'sin' else math.tanh(v[i]))
        return sum(v[n_inputs:])
    x0 = vals[:n_inputs]; h = 1e-6; e = [0.0] * n_inputs; e[3] = h
    fd = (run([a + b for a, b in zip(x0, e)]) - run([a - b for a, b in zip(x0, e)])) / (2 * h)
    print(f'tape: {fwd} forward ops, {bwd} adjoint ops (ratio {bwd/fwd:.2f}); stored values {len(vals)}; '
          f'forward mode would need {n_inputs} sweeps; d out/d x3 reverse {adj[3]:.6e} vs FD {fd:.6e}')
ad_tape_costs()
```

On a random program of 2,000 operations on 50 inputs the reverse sweep performs 6,013 elementary operations, 3.01 times the forward count, stores all 2,050 values, and reproduces a central-difference partial derivative ($2.536742\times10^{1}$) to the printed seven digits; forward mode would have needed 50 sweeps for the same gradient.

### Optimal checkpointing: the binomial bound

The $\sqrt n$ scheme of the activation-checkpointing section stores every $k$-th state. It is not optimal, and the optimal schedule has a closed form. Model a chain $x_0\to x_1\to\cdots\to x_L$ in which the adjoint of step $i$ needs the state $x_{i-1}$, there are $s$ memory slots for states (one of them holding $x_0$ initially), and the cost is the number of forward steps executed before their adjoints.

**Theorem (Griewank 1992; verified by the laboratory below).** With $s$ slots and the constraint that no step is advanced more than $r$ times, the longest chain that can be reversed has length $\binom{s+r}{s}$. The minimal number of forward steps to reverse a chain of length $L$ with $s$ slots is

$$
T(L,s)=rL-\binom{s+r}{s+1},\qquad\text{where }\binom{s+r-1}{s}<L\le\binom{s+r}{s}.
$$

*Derivation of the length bound.* Let $\ell(s,r)$ be the longest reversible chain. An optimal schedule first advances from $x_0$ to some $x_m$ and stores it. The tail $x_m\to x_L$ has not yet been advanced and must be reversed with the $s-1$ remaining slots, so its length is at most $\ell(s-1,r)$. Afterwards the head $x_0\to x_m$ is reversed with all $s$ slots again free, but each of its steps has already been advanced once, so its length is at most $\ell(s,r-1)$. Hence $\ell(s,r)=\ell(s-1,r)+\ell(s,r-1)$, with $\ell(1,r)=r+1$ (with only the base slot, step 1 of a chain of length $L$ is advanced $L-1$ times) and $\ell(s,0)=1$. Pascal's rule shows that $\binom{s+r}{s}$ satisfies the same recursion and boundary conditions. The cost formula follows from the same recursion applied to the cost, which is how the laboratory checks it. $\square$

The binomial grows so fast that memory and recomputation can both be logarithmic: with $s=r$, $\binom{2r}{r}\approx4^r/\sqrt{\pi r}$, so a chain of a million steps is reversed with 12 slots, each step advanced at most 12 times ($\binom{24}{12}=2{,}704{,}156$). For the sizes of real networks the useful regime is a few recomputations: a 1,000-step chain with 16 slots needs only 2.86 forward steps per step, against the $\sqrt n$ scheme's $2\sqrt{1000}\approx63$ slots for one recomputation. Practical schedulers for networks (Chen et al. 2016; the `revolve` algorithm of Griewank and Walther 2000; Chapter 40 for Transformer practice) adapt this to layers of unequal cost and memory, which turns the closed form into a dynamic programme.

```python
# Optimal (binomial) checkpointing: dynamic programme versus the closed form.
from functools import lru_cache
from math import comb
@lru_cache(None)
def ad_reverse_cost(L, s):
    """Minimal forward steps to reverse a chain of L steps with s state slots, one holding x_0."""
    if L == 1: return 0
    if s == 1: return L * (L - 1) // 2
    return min(m + ad_reverse_cost(L - m, s - 1) + ad_reverse_cost(m, s) for m in range(1, L))
def ad_binomial_cost(L, s):
    r = 0
    while comb(s + r, s) < L: r += 1
    return r * L - comb(s + r, s + 1)
mismatch = sum(ad_reverse_cost(L, s) != ad_binomial_cost(L, s) for s in range(1, 6) for L in range(1, 81))
print('binomial checkpointing: DP and closed form disagree on', mismatch, 'of 400 (L, s) pairs')
for s in (2, 4, 8, 16):
    r = 0
    while comb(s + r, s) < 1000: r += 1
    print(f'  L=1000, s={s}: cost {ad_binomial_cost(1000, s)} forward steps '
          f'({ad_binomial_cost(1000, s)/1000:.2f} per step, repetition number {r})')
```

The dynamic programme over all split points agrees with the closed form on all 400 pairs with $L\le80$ and $s\le5$. For $L=1000$, two slots cost 28,820 forward steps (28.82 per step, each step advanced up to 44 times), four slots 7,998 (8.00 per step), eight slots 4,285 (4.29) and sixteen slots 2,860 (2.86).

### Non-differentiable points: what backpropagation actually computes

ReLU, max-pooling, absolute values, top-$k$ routing, sorting and clipping are not differentiable everywhere, and autograd returns some number at their kinks: PyTorch uses $\mathrm{ReLU}'(0)=0$. The question is what that number means. For a locally Lipschitz $f$, Rademacher's theorem says $f$ is differentiable almost everywhere, and the **Clarke subdifferential** at $x$ is the convex hull of the limits of gradients taken at nearby points of differentiability,

$$
\partial^Cf(x)=\mathrm{conv}\big\lbrace\lim_k\nabla f(x_k):x_k\to x,\ f\text{ differentiable at }x_k\big\rbrace.
$$

For $\mathrm{ReLU}$ at 0 it is $[0,1]$, so the choice 0 is a Clarke subgradient. Backpropagation, however, is not a Clarke-subgradient oracle for compositions, because the chain rule does not hold for Clarke subdifferentials. The function $f(x)=\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)$ is the identity, so $\partial^Cf(0)=\lbrace1\rbrace$, yet backpropagation with $\mathrm{ReLU}'(0)=0$ returns $f'(0)=0$. Any choice $d\in[0,1]$ at the kink returns $2d$, which equals 1 only for $d=\tfrac12$, and a different program for the same function could need a different $d$.

Bolte and Pauwels (2021, [arXiv:1909.10300](https://arxiv.org/abs/1909.10300)) resolve this by a weaker object. A **conservative field** for $f$ is a set-valued map $D$ with closed graph such that $f$ satisfies the chain rule along every absolutely continuous curve $\gamma$, $\tfrac{d}{dt}f(\gamma(t))=\langle v,\dot\gamma(t)\rangle$ for all $v\in D(\gamma(t))$ and almost every $t$. They prove, for functions built from definable (tame) Lipschitz pieces, which covers essentially every network in use, that backpropagation outputs belong to a conservative field, that conservative fields equal the gradient almost everywhere, and that stochastic gradient methods driven by backpropagation with mini-batches converge, under step-size and boundedness assumptions, to points where $0\in D(x)$. The practical reading is twofold. Spurious outputs such as the $0$ above occur only on a set of measure zero, so for real-valued inputs drawn from a continuous distribution they occur with probability zero. But such points can be critical for the oracle without being Clarke-critical, and floating point makes measure-zero sets reachable.

The last point is measurable. Exact zeros of pre-activations arise for structural reasons (padding rows with a zero bias, as in the laboratory) and through cancellation in low precision. Bertoin, Bolte, Gerchinovitz and Pauwels (NeurIPS 2021, [arXiv:2106.12915](https://arxiv.org/abs/2106.12915)) report that the backpropagated gradient depends on the value of $\mathrm{ReLU}'(0)$ in a large fraction of training steps at 32-bit precision, systematically at 16-bit, and not at 64-bit; that with plain SGD the choice $\mathrm{ReLU}'(0)=0$ worked best; and that batch normalisation and Adam damp the effect. Those are their measurements (two runs for the ImageNet comparison), not results reproduced here.

```python
import torch

# Autodiff at a kink: backprop is not a subgradient oracle, and the value chosen at 0 can matter.
def ad_kinks():
    x = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    y = torch.relu(x) - torch.relu(-x)          # equals x everywhere
    y.backward()
    print(f'relu(x)-relu(-x) at 0: autograd derivative {x.grad.item()} (true derivative 1)')
    class ReluAt0(torch.autograd.Function):
        @staticmethod
        def forward(ctx, z, d0):
            ctx.save_for_backward(z); ctx.d0 = d0; return z.clamp_min(0)
        @staticmethod
        def backward(ctx, g):
            z, = ctx.saved_tensors
            slope = torch.where(z > 0, torch.ones_like(z),
                                torch.where(z == 0, torch.full_like(z, ctx.d0), torch.zeros_like(z)))
            return g * slope, None
    gen = torch.Generator().manual_seed(202)
    W = torch.randn(256, 784, generator=gen, dtype=torch.float64) / 28
    X = (torch.rand(512, 784, generator=gen, dtype=torch.float64) < 0.05).double()
    X[384:] = 0                                            # a quarter of the rows are padding
    gb = []
    for d0 in (0.0, 1.0):
        b = torch.zeros(256, dtype=torch.float64, requires_grad=True)
        ReluAt0.apply(X @ W.T + b, d0).sum().backward(); gb.append(b.grad.clone())
    print(f'padding rows with zero bias: bias gradient changes by {(gb[1]-gb[0]).norm().item()/gb[0].norm().item():.3f} '
          f"(relative) when relu'(0) goes from 0 to 1")
    for dt in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
        Wd = torch.randn(512, 784, generator=gen) / 28
        Xd = (torch.rand(1024, 784, generator=gen) < 0.01).float()
        z = Xd.to(dt) @ Wd.to(dt).T
        act = (Xd.sum(1, keepdim=True) >= 2).expand_as(z)      # entries where a zero needs cancellation
        print(f'  {str(dt):15s} exact zeros by cancellation: {int(((z == 0) & act).sum())} of {int(act.sum())}')
ad_kinks()
```

The identity written as $\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)$ receives derivative 0 at the origin. When a quarter of a batch is padding and the bias starts at zero, switching $\mathrm{ReLU}'(0)$ from 0 to 1 changes the bias gradient by 0.658 in relative norm: a measure-zero choice decides a large part of a real gradient. Among about 522,000 pre-activations that are sums of two or more random weights, exact zeros by cancellation occur 0 times in float64 and float32, 9 times in float16 and 70 times in bfloat16, whose 8-bit significand makes cancellation far more likely.

### Implicit differentiation of fixed points and solutions

Many layers are defined by what they solve rather than by an explicit formula: a deep equilibrium layer returns a fixed point $z^\ast=F(z^\ast,\theta)$ (Bai, Kolter and Koltun 2019), an optimisation layer returns an argmin, a physics model returns the solution of an equation. Backpropagating through the solver's iterations works but costs memory proportional to their number and differentiates the approximation rather than the solution. The implicit function theorem differentiates the solution directly.

**Theorem (implicit function theorem).** Let $G:\mathbb R^n\times\mathbb R^p\to\mathbb R^n$ be continuously differentiable, $G(z^\ast,\theta_0)=0$, and $\partial_zG(z^\ast,\theta_0)$ invertible. Then there is a neighbourhood of $\theta_0$ on which a unique continuously differentiable $z^\ast(\theta)$ near $z^\ast$ solves $G(z^\ast(\theta),\theta)=0$, and

$$
\frac{\partial z^\ast}{\partial\theta}=-\big(\partial_zG\big)^{-1}\partial_\theta G.
$$

The formula follows by differentiating the identity $G(z^\ast(\theta),\theta)=0$; the theorem's content is existence and differentiability, proved by a contraction argument. For a fixed point, $G(z,\theta)=z-F(z,\theta)$, so $\partial_zG=I-J$ with $J=\partial_zF$, and the condition is that 1 is not an eigenvalue of $J$. For a scalar loss $\mathcal L(z^\ast)$, the backward pass never forms the inverse: solve the adjoint equation

$$
(I-J)^\top u=\nabla_z\mathcal L,\qquad\text{then}\qquad\nabla_\theta\mathcal L=(\partial_\theta F)^\top u.
$$

When the forward iteration contracts, the adjoint can be solved by the analogous iteration $u\leftarrow J^\top u+\nabla_z\mathcal L$, which converges at the same rate. Unrolled backpropagation through $K$ forward iterations computes a truncation of the Neumann series $\sum_{k<K}(J^\top)^k\nabla_z\mathcal L$ (exactly so when the iterates have converged), so its error decays like $\rho(J)^K$, where $\rho$ is the spectral radius. Three failure modes matter. Near a bifurcation $I-J$ is nearly singular and the gradient is large and unreliable, whatever method computes it. If the forward solve is inaccurate, the implicit gradient is the gradient of a solution the solver did not reach. And for non-unique solutions (an argmin with a flat direction) the theorem's invertibility condition fails. Chapter 6 applies the same adjoint idea to linear solves and optimisers, and Chapters 19 and 56 to ODE solutions, whose continuous-time adjoint is the limit of this construction.

```python
# Implicit differentiation of a fixed point z = tanh(W z + U x), against finite differences and unrolling.
def ad_fixed_point(seed=203):
    gen = torch.Generator().manual_seed(seed)
    n, m = 20, 5
    W = torch.randn(n, n, generator=gen, dtype=torch.float64)
    W = 0.7 * W / torch.linalg.matrix_norm(W, 2)          # contraction: ||W||_2 = 0.7
    U = torch.randn(n, m, generator=gen, dtype=torch.float64)
    x = torch.randn(m, generator=gen, dtype=torch.float64); c = torch.randn(n, generator=gen, dtype=torch.float64)
    def solve(Uv, iters=200):
        z = torch.zeros(n, dtype=torch.float64)
        for _ in range(iters): z = torch.tanh(W @ z + Uv @ x)
        return z
    with torch.no_grad(): zs = solve(U)
    a = W @ zs + U @ x; D = 1 - torch.tanh(a) ** 2
    J = D[:, None] * W                                   # dF/dz at the fixed point
    u = torch.linalg.solve((torch.eye(n, dtype=torch.float64) - J).T, c)   # (I - J)^T u = dL/dz
    gU_impl = torch.outer(D * u, x)
    h = 1e-6; E = torch.zeros(n, m, dtype=torch.float64); E[2, 3] = h
    with torch.no_grad(): fd = (c @ solve(U + E) - c @ solve(U - E)) / (2 * h)
    print(f'fixed point: implicit dL/dU[2,3] {gU_impl[2,3].item():.10f}, finite difference {fd.item():.10f}')
    for K in (5, 10, 20, 40):
        Uv = U.clone().requires_grad_(True)
        z = torch.zeros(n, dtype=torch.float64)
        for _ in range(K): z = torch.tanh(W @ z + Uv @ x)
        (c @ z).backward()
        print(f'  unrolled K={K:2d}: gradient error {(Uv.grad - gU_impl).norm().item():.2e}')
    rho = torch.linalg.eigvals(J).abs().max().item()
    print(f'  spectral radius of J at the fixed point {rho:.3f}; ||J||_2 {torch.linalg.matrix_norm(J, 2).item():.3f}')
ad_fixed_point()
```

The implicit gradient of one entry, 0.1353699390, agrees with a central difference through the converged solver, 0.1353699384, to the finite-difference error. Backpropagating through $K$ unrolled iterations has gradient error $3.07\times10^{-3}$ at $K=5$, $2.96\times10^{-6}$ at $K=10$, $1.14\times10^{-12}$ at $K=20$ and rounding level at $K=40$: about three decades per five iterations, consistent with the Jacobian's spectral radius of 0.219 at the fixed point ($0.219^5\approx5\times10^{-4}$), and much faster than its norm bound $\Vert J\Vert_2=0.477$ alone would suggest.

### Differentiating an eigendecomposition

PCA layers, whitening, spectral normalisation, orthogonality constraints and losses on graph Laplacians differentiate through `eigh` or `svd`. Let $A=Q\Lambda Q^\top$ be symmetric with eigenvalues $\lambda_i$ and orthonormal eigenvectors $q_i$, and perturb it by a symmetric $dA$. Differentiating $Aq_i=\lambda_iq_i$ gives $dA\thinspace q_i+A\thinspace dq_i=d\lambda_i\thinspace q_i+\lambda_i\thinspace dq_i$. Taking the inner product with $q_i$ and using $q_i^\top A=\lambda_iq_i^\top$ and $q_i^\top dq_i=0$ (from $\Vert q_i\Vert=1$) gives the eigenvalue derivative; taking it with $q_j$, $j\ne i$, gives the coefficient of $dq_i$ along $q_j$:

$$
d\lambda_i=q_i^\top dA\thinspace q_i,\qquad dq_i=\sum_{j\ne i}\frac{q_j^\top dA\thinspace q_i}{\lambda_i-\lambda_j}q_j.
$$

The eigenvalue derivative is always bounded by $\Vert dA\Vert_2$, in line with Weyl's inequality (Chapter 1). The eigenvector derivative has the gap $\lambda_i-\lambda_j$ in its denominator, so a loss that depends on an individual eigenvector has a gradient of order $1/\mathrm{gap}$, infinite at a repeated eigenvalue, where the eigenvector is not even defined. This is the differential form of the Davis–Kahan bound. The reverse-mode rule built from it is $\bar A=Q\big(\mathrm{diag}(\bar\lambda)+F\circ(Q^\top\bar Q)\big)Q^\top$, symmetrised, with $F_{ij}=1/(\lambda_j-\lambda_i)$ for $i\ne j$ and $F_{ii}=0$; frameworks implement exactly this and therefore return huge or non-finite gradients near degeneracy. A loss that depends only on the invariant subspace of a cluster of eigenvalues, for instance through the projector $P=\sum_{i\in\mathcal C}q_iq_i^\top$, has the internal gaps cancel: its derivative involves only gaps between the cluster and the rest of the spectrum. The remedies used in practice follow: formulate the loss on projectors or subspaces when eigenvectors inside a cluster are not identifiable; regularise the gaps (Ionescu, Vantzos and Sminchisescu 2015 and later work truncate or Taylor-expand $F$); or avoid explicit eigendecomposition, as Newton–Schulz orthogonalisation does (Chapter 1).

```python
# Derivatives of a symmetric eigendecomposition, and the 1/gap failure.
def ad_eigh(seed=204):
    gen = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(6, 6, generator=gen, dtype=torch.float64))
    E = torch.randn(6, 6, generator=gen, dtype=torch.float64); E = (E + E.T) / 2
    c = torch.randn(6, generator=gen, dtype=torch.float64)
    for gap in (1.0, 1e-3, 1e-6):
        lam = torch.tensor([5.0, 3.0 + gap, 3.0, 2.0, 1.0, 0.5], dtype=torch.float64)
        A = (Q * lam) @ Q.T
        def vec_loss(M):
            w, V = torch.linalg.eigh(M); return (c @ V[:, -2]) ** 2          # one eigenvector, sign-invariant
        def proj_loss(M):
            w, V = torch.linalg.eigh(M); P = V[:, -3:-1] @ V[:, -3:-1].T     # projector onto the close pair
            return c @ P @ c
        out = []
        for f in (vec_loss, proj_loss):
            Av = A.clone().requires_grad_(True); f(Av).backward()
            h = 1e-7 * gap if f is vec_loss else 1e-6
            fd = (f(A + h * E) - f(A - h * E)) / (2 * h)
            out.append((Av.grad.norm().item(), (Av.grad * E).sum().item(), fd.item()))
        print(f'gap {gap:g}: eigenvector loss |grad| {out[0][0]:.3e} (dir. deriv {out[0][1]:.4e} vs FD {out[0][2]:.4e}); '
              f'projector loss |grad| {out[1][0]:.3e} (dir. deriv {out[1][1]:.4e} vs FD {out[1][2]:.4e})')
ad_eigh()
```

As the gap between the second and third eigenvalues shrinks from 1 to $10^{-3}$ to $10^{-6}$, the gradient of a loss on the second eigenvector grows from $3.895\times10^{-2}$ to $3.703\times10^{1}$ to $3.703\times10^{4}$, exactly the $1/\mathrm{gap}$ law once the gap is small, and autograd's directional derivative still matches central differences (within 0.3 percent at the smallest gap, where the difference step must shrink with the gap). The gradient of a loss on the projector onto the two close eigenvectors stays at 2.309 throughout.

**Exercise 2.AD1.** A colleague computes a full $10^4\times10^4$ Hessian of a loss by calling reverse mode once per row and is surprised that it costs about $10^4$ gradients. Is there a cheaper exact method in general? **Solution.** No general one: the cheap-gradient principle bounds the cost of one gradient (equivalently one Hessian–vector product), not of a Hessian, and the full Hessian of a generic program needs on the order of $n$ such products. Savings come from structure: sparsity patterns allow graph-colouring compression of the products, and low-rank or Kronecker structure allows approximations (Chapter 5), but none is free for an arbitrary program.

**Exercise 2.AD2.** A training run with 64 identical layers fits in memory if at most 8 layer inputs are stored. What is the minimal recomputation, and how does it compare with storing every eighth input? **Solution.** With $s=8$ slots the smallest repetition number with $\binom{8+r}{8}\ge64$ is $r=3$, since $\binom{10}{8}=45<64\le\binom{11}{8}=165$, and $T=3\cdot64-\binom{11}{9}=192-55=137$ forward layer evaluations, about 2.14 per layer. Storing every eighth input plus recomputing each segment once costs one extra forward (about 2 per layer counting the original) but needs 8 checkpoints plus 8 states of the segment being reversed, 16 in all; the binomial schedule fits the stated 8.

**Exercise 2.AD3.** A deep equilibrium layer is trained with the implicit gradient, and training diverges after some steps while the forward solver reports convergence. What should be checked? **Solution.** The conditioning of $I-J$ at the fixed point: as $\rho(J)$ approaches 1 the adjoint solve amplifies errors and the gradient becomes large and inaccurate, while the forward residual can still be small. Monitor $\rho(J)$ (by power iteration with Jacobian–vector products) or the adjoint solver's iteration count, and regularise the Jacobian's norm or spectral radius during training.

## Hard interview questions with worked answers

These questions follow the conventions explained at the start of Chapter 1's question section: they are of the kind asked in research and applied interviews, not quotations, and the code at the end checks every numerical claim.

**Q1 (math). "Derive the gradient of softmax cross-entropy with respect to the logits."** Let $p=\mathrm{softmax}(z)$, $p_i=e^{z_i}/\sum_je^{z_j}$, and let $y$ be a one-hot (or any probability) target. The loss is $L=-\sum_iy_i\log p_i=-\sum_iy_iz_i+\log\sum_je^{z_j}$, using $\sum_iy_i=1$. Differentiating, $\partial L/\partial z_k=-y_k+e^{z_k}/\sum_je^{z_j}=p_k-y_k$. So the gradient is $p-y$. Three remarks earn credit. First, going through the softmax Jacobian, $\partial p_i/\partial z_k=p_i(\delta_{ik}-p_k)$, that is $J=\mathrm{diag}(p)-pp^\top$, gives the same result but is longer; $J$ is singular, with null vector $\mathbf{1}$, because adding a constant to every logit does not change $p$. Second, the gradient is bounded, $\Vert p-y\Vert_1\le2$, and does not vanish when the prediction is confidently wrong, unlike squared error on probabilities. Third, frameworks fuse the two operations (`cross_entropy` takes logits) because $\log p_i=z_i-\mathrm{logsumexp}(z)$ is stable while $\log(\mathrm{softmax}(z))$ computed in two steps underflows to $\log0$ (Chapter 6).

**Q2 (math). "What is the gradient of log-sum-exp, and why is it convex?"** With $f(z)=\log\sum_je^{z_j}$, the gradient is $\nabla f=\mathrm{softmax}(z)=p$ and the Hessian is $\nabla^2f=\mathrm{diag}(p)-pp^\top$. For any vector $v$, $v^\top(\mathrm{diag}(p)-pp^\top)v=\sum_ip_iv_i^2-(\sum_ip_iv_i)^2$, which is the variance of $v$ under the distribution $p$ and therefore non-negative. So log-sum-exp is convex, and so is multinomial logistic regression's loss, which is log-sum-exp of linear functions minus a linear function. The variance interpretation also explains the curvature: it depends on the direction $v$ as well as on $p$. For $v=(0,0,1)$, the variance is $p_3(1-p_3)$, which is $2/9$ at uniform probabilities and $1/4$ at $p_3=1/2$. As the probabilities concentrate on one outcome, the variance tends to zero for every fixed $v$. Log-sum-exp with temperature, $\tau\log\sum_je^{z_j/\tau}$, tends to $\max_jz_j$ as $\tau\to0^+$, which is how soft value functions in maximum-entropy RL approximate the max (Chapter 30).

**Q3 (math). "For $Y=XW$, derive the gradients with respect to $X$ and $W$."** Write $G=\partial L/\partial Y$, of the same shape as $Y\in\mathbb{R}^{n\times m}$, with $X\in\mathbb{R}^{n\times k}$ and $W\in\mathbb{R}^{k\times m}$. The differential is $dL=\mathrm{tr}(G^\top dY)=\mathrm{tr}(G^\top(dX\thinspace W+X\thinspace dW))$. Cycling the trace, $\mathrm{tr}(G^\top dX\thinspace W)=\mathrm{tr}((GW^\top)^\top dX)$ and $\mathrm{tr}(G^\top X\thinspace dW)=\mathrm{tr}((X^\top G)^\top dW)$, so $\partial L/\partial X=GW^\top$ and $\partial L/\partial W=X^\top G$. A quick check is that these are the only products of $G$, $W$ and $X$ with the right shapes. Each backward matmul costs as much as the forward one, so a linear layer's backward pass costs about twice its forward pass, which is the origin of the "training costs about $6N$ FLOPs per token" rule (two for forward, four for backward, with $N$ parameters; Chapter 12). The follow-up "what if $W$ is shared across time steps?" has the answer that the gradients from each use are summed.

**Q4 (depth). "Why is backpropagation reverse-mode differentiation, and when would you use forward mode?"** For $f:\mathbb{R}^n\to\mathbb{R}^m$, forward mode propagates a tangent vector and computes one Jacobian–vector product $Jv$ per pass; reverse mode propagates a cotangent and computes one vector–Jacobian product $u^\top J$ per pass. The full Jacobian needs $n$ forward passes or $m$ reverse passes. A training loss has $m=1$ and $n$ in the billions, so one reverse pass, at a cost of a small constant times the forward pass, gives the whole gradient. The price is memory: reverse mode must keep (or recompute) the intermediate values of the forward pass. Forward mode is preferable when outputs outnumber inputs, for example a Jacobian of a network output with respect to a few input coordinates, or when memory forbids storing activations. The two are combined to get Hessian–vector products in $O(\text{one gradient})$ time, forward-over-reverse: $Hv$ is the directional derivative of the gradient along $v$, which is how Newton–CG, influence functions, and sharpness measures avoid forming the Hessian.

**Q5 (math). "Why do deep sigmoid networks suffer from vanishing gradients, and how do residual connections help?"** The sigmoid's derivative $\sigma'(z)=\sigma(z)(1-\sigma(z))$ is at most $1/4$, reached at $z=0$. Backpropagating through $L$ layers multiplies $L$ Jacobians of the form $\mathrm{diag}(\sigma'(z_\ell))W_\ell$, so with weights of order one the gradient norm can shrink like $(1/4)^L$, about $10^{-6}$ after ten layers. ReLU has derivative $1$ on its active half and avoids this particular factor, but products of random matrices still grow or shrink exponentially unless initialization keeps their scale near one (Chapter 13). A residual block $x_{\ell+1}=x_\ell+F(x_\ell)$ has Jacobian $I+\partial F/\partial x$, so the product over layers contains the identity term: the gradient reaching early layers includes the unattenuated gradient from the loss plus corrections. With $F$ initialized small (zero-initialized last layer of each block, or the $1/\sqrt{L}$ scaling of output projections), the network starts near the identity map and the gradient flows through the skip connections from the first step.

**Q6 (debugging). "Your numerical gradient check fails. List the usual causes before you suspect the backward code."** The check compares $(f(x+h e_i)-f(x-he_i))/(2h)$ with the analytic gradient, measured by relative error $\vert a-b\vert/\max(\vert a\vert,\vert b\vert,\epsilon)$. Common causes of false alarms: running in float32, where the rounding error of the difference quotient is about $\epsilon_{\text{mach}}\vert f\vert/h$ and the truncation error about $h^2\vert f'''\vert$, so the best achievable relative error is around $\epsilon_{\text{mach}}^{2/3}$, roughly $10^{-5}$ in float32 and $10^{-11}$ in float64, at a step near $\epsilon_{\text{mach}}^{1/3}$; a step that is too small makes things worse, not better. Stochastic layers such as dropout, which must be disabled or seeded identically for every evaluation. Batch normalization in training mode, whose output for one example depends on the rest of the batch, so the check must perturb inputs with the whole batch present. Kinks, such as ReLU at zero, max-pooling ties, or absolute values, where a perturbation crosses a nondifferentiable point. And losses with a regularizer computed in a separate code path. Only after excluding these should one suspect the backward rule; `torch.autograd.gradcheck` in float64 automates the check.

**Q7 (math). "Derive the Hessian of logistic regression and explain why Newton's method becomes iteratively reweighted least squares."** The negative log-likelihood is $L(w)=\sum_i[\log(1+e^{x_i^\top w})-y_ix_i^\top w]$ with $y_i\in\lbrace0,1\rbrace$. Its gradient is $\sum_i(p_i-y_i)x_i=X^\top(p-y)$ with $p_i=\sigma(x_i^\top w)$, and since $d p_i/d w=p_i(1-p_i)x_i$, the Hessian is $X^\top SX$ with $S=\mathrm{diag}(p_i(1-p_i))$. It is positive semidefinite, so the loss is convex. A Newton step $w^+=w-(X^\top SX)^{-1}X^\top(p-y)$ can be rewritten as $w^+=(X^\top SX)^{-1}X^\top Sz$ with the working response $z=Xw-S^{-1}(p-y)$, which is the solution of a weighted least-squares problem with weights $S$. The weights are largest for points near the decision boundary. Two follow-ups: on linearly separable data the maximum-likelihood estimate does not exist (the weights diverge, and $S\to0$), so regularization is required; and with $d$ features each Newton step costs $O(nd^2+d^3)$, which is why large problems use L-BFGS or SGD instead.

**Q8 (depth). "What does autograd return for the derivative of ReLU at zero, and does it matter?"** PyTorch returns $0$ for $\mathrm{relu}'(0)$ (any value in $[0,1]$ is a valid subgradient). For continuous inputs the event that a pre-activation is exactly zero has probability zero, so the choice almost never matters. It does matter in edge cases: inputs that are exactly zero by construction, such as zero-padded positions; quantized networks, where exact zeros are common; and composite functions where autograd's rule gives a wrong answer at a point. A known example is $\mathrm{relu}(x)-\mathrm{relu}(-x)$, which equals $x$ and has derivative one everywhere, but autograd returns $0+0=0$ at $x=0$. Another is $\sqrt{x}$ at $0$, whose infinite derivative turns into NaN when multiplied by a zero upstream gradient; the standard fix for a norm $\sqrt{\sum x_i^2}$ is to add a small $\epsilon$ inside the square root or to use a function with a safe gradient.

**Q9 (math). "Derive the backward pass of a softmax over attention scores, in the form FlashAttention uses."** For one row, $P=\mathrm{softmax}(S)$ and the upstream gradient is $dP$. Using the Jacobian from Q1, $dS_k=\sum_idP_i\thinspace P_i(\delta_{ik}-P_k)=P_k(dP_k-\sum_iP_idP_i)$, so $dS=P\odot(dP-\langle P,dP\rangle\mathbf{1})$. In attention, $O=PV$, so $dP=dO\thinspace V^\top$ and the row scalar is $\langle P,dP\rangle=\sum_jP_j(dO\cdot v_j)=dO\cdot\sum_jP_jv_j=dO\cdot o$, where $o$ is that row of the output. FlashAttention therefore precomputes $D_i=\langle dO_i,O_i\rangle$ once per row and never needs the full matrix $P$ in memory during the backward pass: it recomputes blocks of $P$ from $Q$, $K$ and the saved log-sum-exp statistics, then applies $dS=P\odot(dP-D)$ block by block (Chapter 39).

**Q10 (depth). "How much memory does backpropagation need, and what does gradient checkpointing buy?"** Reverse mode needs the forward intermediates that each backward rule uses: the input of each linear layer, the mask or input of each nonlinearity, normalization statistics, and so on. For a network of $L$ similar layers this memory is proportional to $L$ times the activation size per layer, and for Transformers at long sequence length it usually exceeds the memory for parameters and optimizer state (Chapter 40). Checkpointing stores only the inputs of some segments and recomputes the inside of each segment during the backward pass. With segments of length $\sqrt{L}$, memory falls to $O(\sqrt{L})$ segment inputs plus one segment's internals, also $O(\sqrt{L})$, at the cost of one extra forward pass, about a third more compute in total since backward costs roughly twice forward. Selective checkpointing recomputes only cheap but memory-heavy operations, such as attention softmax outputs or activation functions, and keeps the matmul outputs, which recovers most of the memory for a few percent of compute.

**Q11 (depth). "Your model samples a discrete token, or takes an argmax, in the middle of the forward pass. How do you get gradients through it?"** There is no derivative: the output is piecewise constant in the logits. Three standard approaches exist. The score-function (REINFORCE) estimator uses $\nabla_\theta\mathbb{E}_{x\sim p_\theta}[f(x)]=\mathbb{E}[f(x)\nabla_\theta\log p_\theta(x)]$, which is unbiased for any $f$ but has high variance and needs a baseline (Chapter 29). Continuous relaxation replaces the sample by a Gumbel-softmax, $\mathrm{softmax}((z+g)/\tau)$ with Gumbel noise $g$, which is differentiable and becomes one-hot as $\tau\to0^+$, trading bias for variance. The straight-through estimator uses the hard sample in the forward pass and the gradient of a soft surrogate (or the identity) in the backward pass, implemented as `y_hard + y_soft - y_soft.detach()`. It is biased but works well in practice, for example in vector-quantized autoencoders (Chapter 22) and quantization-aware training (Chapter 45). For continuous distributions the reparameterization trick, $x=\mu+\sigma\epsilon$, is the low-variance option.

**Q12 (debugging). "In PyTorch you call `loss.backward()` in a loop without `optimizer.zero_grad()`, and separately you get the error 'one of the variables needed for gradient computation has been modified by an inplace operation'. Explain both."** Gradients accumulate: `.backward()` adds into `.grad`, so without zeroing, each step uses the sum of all past gradients, and the effective learning rate grows over time. Accumulation is deliberate when one wants a larger effective batch, in which case the loss of each micro-batch is divided by the number of micro-batches before calling backward. The in-place error comes from autograd's version counters: an operation saved a tensor for its backward rule (for example `sigmoid` saves its output), and a later in-place operation such as `x.mul_(2)` or `relu_` changed that tensor, so the saved value no longer matches the forward computation. The fix is to use the out-of-place operation or to clone before modifying. Calling backward twice on the same graph fails for a different reason, because saved tensors are freed after the first backward pass unless `retain_graph=True`.

```python
# Checks for the interview answers of this section.
import torch, numpy as np
torch.manual_seed(0)

# Q1: d CE / d logits = softmax - y; softmax Jacobian has null vector 1.
z = torch.randn(5, dtype=torch.float64, requires_grad=True); y = torch.zeros(5, dtype=torch.float64); y[2] = 1
torch.nn.functional.cross_entropy(z[None], torch.tensor([2])).backward()
print("Q1 grad - (p - y):", (z.grad - (torch.softmax(z, 0) - y)).abs().max().item())
p = torch.softmax(z.detach(), 0); J = torch.diag(p) - torch.outer(p, p)
print("Q1 J @ 1 =", (J @ torch.ones(5, dtype=torch.float64)).abs().max().item())

# Q2: Hessian of logsumexp = diag(p) - p p^T, PSD; temperature limit -> max.
H = torch.autograd.functional.hessian(lambda u: torch.logsumexp(u, 0), z.detach())
print("Q2 Hessian error:", (H - J).abs().max().item(), " min eigenvalue:", torch.linalg.eigvalsh(H).min().item())
zz = torch.tensor([1.0, 3.0, 2.5], dtype=torch.float64)
print("Q2 tau*logsumexp(z/tau) for tau=1, 0.1, 0.01:", [round((t * torch.logsumexp(zz / t, 0)).item(), 4) for t in (1, 0.1, 0.01)])

# Q3: gradients of Y = X W.
X = torch.randn(4, 3, dtype=torch.float64, requires_grad=True); W = torch.randn(3, 2, dtype=torch.float64, requires_grad=True)
G = torch.randn(4, 2, dtype=torch.float64); (X @ W).backward(G)
print("Q3 dX error:", (X.grad - G @ W.T).abs().max().item(), " dW error:", (W.grad - X.T @ G).abs().max().item())

# Q4: Hessian-vector product by forward-over-reverse equals H v.
f = lambda w: (torch.sin(w) * w ** 2).sum() + (w[0] * w[1]) ** 2
w0 = torch.randn(4, dtype=torch.float64); v = torch.randn(4, dtype=torch.float64)
hvp = torch.func.jvp(torch.func.grad(f), (w0,), (v,))[1]
print("Q4 HVP error:", (hvp - torch.autograd.functional.hessian(f, w0) @ v).abs().max().item())

# Q5: gradient norm through 10 sigmoid layers vs 10 residual sigmoid layers.
def depth_grad(residual, L=10, d=64):
    g = torch.Generator().manual_seed(1); x = torch.randn(d, generator=g, requires_grad=True); h = x
    for _ in range(L):
        Wl = torch.randn(d, d, generator=g) / d ** 0.5
        h = h + 0.1 * torch.sigmoid(Wl @ h) if residual else torch.sigmoid(Wl @ h)
    h.sum().backward(); return x.grad.norm().item()
print("Q5 input-gradient norm, plain vs residual:", depth_grad(False), depth_grad(True))

# Q6: central-difference error vs step size in float32 and float64.
for dt in (np.float32, np.float64):
    x0 = dt(0.7); errs = {}
    for h in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8):
        h = dt(h); fd = (np.exp(x0 + h) - np.exp(x0 - h)) / (dt(2) * h)
        errs[float(h)] = abs(float(fd) - np.exp(0.7)) / np.exp(0.7)
    best = min(errs, key=errs.get)
    print(f"Q6 {dt.__name__}: best step {best:g}, relative error {errs[best]:.1e}, eps^(1/3) = {np.finfo(dt).eps ** (1/3):.1e}")

# Q7: Newton step for logistic regression equals the IRLS weighted least-squares solution.
rng = np.random.default_rng(0); Xl = rng.standard_normal((100, 3)); yl = (rng.random(100) < 1 / (1 + np.exp(-Xl @ [1, -2, 0.5]))).astype(float)
wl = np.zeros(3) + 0.1; pl = 1 / (1 + np.exp(-Xl @ wl)); S = pl * (1 - pl)
newton = wl - np.linalg.solve(Xl.T @ (S[:, None] * Xl), Xl.T @ (pl - yl))
zw = Xl @ wl - (pl - yl) / S
irls = np.linalg.solve(Xl.T @ (S[:, None] * Xl), Xl.T @ (S * zw))
print("Q7 Newton vs IRLS:", np.abs(newton - irls).max())

# Q8: autograd at kinks.
x8 = torch.tensor(0.0, requires_grad=True); (torch.relu(x8) - torch.relu(-x8)).backward()
print("Q8 d/dx [relu(x) - relu(-x)] at 0 from autograd:", x8.grad.item(), "(true derivative is 1)")
x9 = torch.zeros(3, requires_grad=True); torch.sqrt((x9 ** 2).sum()).backward()
print("Q8 gradient of ||x|| at 0:", x9.grad.tolist())

# Q9: dS = P * (dP - rowsum(dO * O)).
Sc = torch.randn(3, 6, dtype=torch.float64, requires_grad=True); V = torch.randn(6, 4, dtype=torch.float64)
P = torch.softmax(Sc, -1); O = P @ V; dO = torch.randn(3, 4, dtype=torch.float64); O.backward(dO)
D = (dO * O.detach()).sum(-1, keepdim=True); dS = P.detach() * (dO @ V.T - D)
print("Q9 FlashAttention-form dS error:", (Sc.grad - dS).abs().max().item())

# Q11: straight-through estimator passes the soft gradient.
logits = torch.randn(4, requires_grad=True); soft = torch.softmax(logits, 0)
hard = torch.nn.functional.one_hot(soft.argmax(), 4).double()
st = hard + soft - soft.detach(); (st * torch.arange(4.0)).sum().backward()
print("Q11 forward value is one-hot:", st.detach().tolist(), " gradient nonzero:", bool(logits.grad.abs().sum() > 0))

# Q12: gradients accumulate without zero_grad.
w12 = torch.tensor(1.0, requires_grad=True)
for _ in range(3): (2 * w12).backward()
print("Q12 accumulated grad after 3 backward calls:", w12.grad.item())
```

## Exercises

**Exercise 2.1.** Derive $\partial L/\partial z$ for $L=-y\log\sigma(z)-(1-y)\log(1-\sigma(z))$.

*Solution.* Using $\sigma'=\sigma(1-\sigma)$: $\partial L/\partial z=-y\frac{\sigma(1-\sigma)}{\sigma}+(1-y)\frac{\sigma(1-\sigma)}{1-\sigma}=-y(1-\sigma)+(1-y)\sigma=\sigma-y$.

**Exercise 2.2.** Why does `mse(sigmoid(z), y)` train more slowly than binary cross-entropy when predictions are confidently wrong?

*Solution.* For $L=\tfrac12(\sigma(z)-y)^2$, $\partial L/\partial z=(\sigma-y)\sigma(1-\sigma)$. When $z$ is large and $y=0$, $\sigma\approx1$, so $\sigma(1-\sigma)\approx0$ and the gradient vanishes even though the error is maximal. Cross-entropy cancels the $\sigma(1-\sigma)$ factor, giving $\sigma-y\approx1$.

**Exercise 2.3.** For $y=\mathrm{softmax}(z)$ and an upstream gradient $\bar y$, show that $\bar z$ sums to zero, and interpret this.

*Solution.* $\mathbf1^\top\bar z=\mathbf1^\top(p\odot\bar y)-(\mathbf1^\top p)(p^\top\bar y)=p^\top\bar y-p^\top\bar y=0$. Gradients never change the sum of the logits, consistent with softmax's invariance to adding a constant.

**Exercise 2.4.** For $f(W)=\mathbf1^\top\mathrm{ReLU}(Wx)$, write $\nabla_Wf$.

*Solution.* With $z=Wx$, $\partial f/\partial z=\mathbf 1[z>0]$, and by the outer-product rule $\nabla_Wf=\mathbf 1[Wx>0]\thinspace x^\top$.

**Exercise 2.5.** A model has 48 layers. Activation memory without checkpointing is 60 GB. Estimate the memory and compute cost of checkpointing every layer boundary and recomputing within layers.

*Solution.* Storing only each layer's input keeps roughly the residual-stream tensor per layer, a small fraction of the per-layer activations (which include attention scores and MLP intermediates). If the layer input is, say, 1/10 of a layer's saved activations, stored memory drops to about 6 GB plus the activations of the one layer being recomputed (about 1.25 GB). Compute increases by about one extra forward per step, roughly 33% over the usual forward-plus-backward cost of about three forwards. The exact ratio depends on the layer's internals; Chapter 40 gives the per-tensor count.

**Exercise 2.6.** You accumulate gradients over 8 microbatches of sequences padded to different lengths, dividing each microbatch's token-mean loss by 8. Is the result the gradient of the token-mean loss over the full batch?

*Solution.* No. Each microbatch's mean weights its tokens by $1/n_k$, where $n_k$ is that microbatch's count of non-padding tokens, so tokens in short microbatches get more weight. To obtain the global token mean, sum the per-token losses in each microbatch and divide by the total token count $\sum_kn_k$, computed before the backward passes (in distributed training, all-reduce the count).

**Exercise 2.7.** Show that forward mode computes a full Jacobian of $f:\mathbb{R}^n\to\mathbb{R}^m$ in $n$ passes and reverse mode in $m$ passes. Which would you use for the Jacobian of a 3-input, 1000-output simulation?

*Solution.* Each forward pass with seed $e_j$ gives column $j$; each reverse pass with seed $e_i$ gives row $i$. With $n=3$ and $m=1000$, forward mode needs 3 passes, reverse mode 1000.

**Exercise 2.8.** Implement global-norm clipping for a list of gradient tensors and show that it preserves direction.

*Solution.*

```python
import torch
def clip_global(grads, c):
    norm = torch.sqrt(sum((g.double() ** 2).sum() for g in grads))
    scale = min(1.0, c / (norm.item() + 1e-12))
    return [g * scale for g in grads], norm.item()

gs = [torch.randn(3, 4), torch.randn(5)]
clipped, n = clip_global(gs, 1.0)
flat = torch.cat([g.flatten() for g in gs]); flat_c = torch.cat([g.flatten() for g in clipped])
print(n, flat_c.norm().item(), torch.nn.functional.cosine_similarity(flat, flat_c, dim=0).item())
# norm reduced to 1.0, cosine similarity 1.0
```

Every component is multiplied by the same scalar, so the direction is unchanged.

## Fundamentals and follow-up

### Backpropagation through an affine map and a square

**Fundamentals.** Let $x=3$, $w=2$, and $b=-1$. If $z=wx+b$ and the scalar output is $z^2$, find the output and its derivative with respect to $z$.

**Follow-up.** For the same graph, use the loss $L=\tfrac12(z-y)^2$ with target $y=1$. Find both parameter derivatives and check the sign by perturbing $w$.

### Worked solutions

**Fundamentals.** The affine map gives $z=5$, so the output is 25. The derivative of the square is $2z=10$. This is the change in output per unit perturbation of $z$ to first order.

**Follow-up.** The loss increases locally with $z$ at rate $z-y=4$. A unit increase in $w$ changes $z$ by $x=3$, so $\partial L/\partial w=12$. A unit increase in $b$ changes $z$ by 1, so $\partial L/\partial b=4$. Replacing $w$ by $w+h$ makes the loss $\tfrac12(4+3h)^2=8+12h+\tfrac92h^2$. The linear term confirms the first derivative and its sign.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

The MIT 18.S096 lecture notes on matrix calculus ([B15](source:B15)) develop derivatives as linear maps, the view used throughout this chapter, and treat forward and reverse mode carefully. *Understanding Deep Learning* ([B01](source:B01)), chapter 7, presents backpropagation with clear figures, and *Dive into Deep Learning* ([B02](source:B02)) implements it alongside autograd. The MIT 6.7960 slides on training neural networks ([B03](source:B03)) give a fast visual review. For the theory of automatic differentiation, see Griewank and Walther, *Evaluating Derivatives* (SIAM, 2008), and Baydin et al., "Automatic differentiation in machine learning: a survey" (JMLR, 2018). Chen et al., "Training deep nets with sublinear memory cost" (2016), introduced the square-root checkpointing schedule. Karpathy's micrograd is the model for the scalar engine above.
