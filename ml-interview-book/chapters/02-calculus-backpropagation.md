# Calculus, Jacobians, and backpropagation

A model with one adjustable weight $w$ predicts $2w$ for a particular input. The correct answer is 6. Suppose we measure the error by squaring the difference between prediction and target, so the loss is $L(w)=(2w-6)^2$. At $w=1$ the loss is 16. At $w=1.01$ it is $(-3.98)^2=15.8404$. A small increase in $w$ reduced the loss. Dividing the loss change by the weight change gives $(15.8404-16)/0.01=-15.96$. The derivative is the limit of such ratios as the weight change approaches zero.

A network may have many weights and several intermediate calculations between a weight and the loss. The chain rule lets us work through those calculations one at a time. For the example above, first compute the error $e=2w-6$, then square it. A change in $w$ changes $e$ at rate 2. A change in $e$ changes the squared error at rate $2e$. Multiply these rates to get $4e$, which is $-16$ at $w=1$, close to the finite-step estimate above. Backpropagation uses this idea to pass loss derivatives through an entire computation.

![A scalar computational graph shows both the forward values and each local chain-rule contribution.](../diagrams/foundation-backprop.pdf)

## Derivatives and gradients

The one-weight example is a function of one number. With several weights, you can ask for the slope along one coordinate or along a direction that changes several coordinates at once. The gradient collects enough information to answer both questions when the loss has a linear approximation near the current weights.

### The derivative

For $f:\mathbb{R}\to\mathbb{R}$, the derivative at $x$ is

```math
f'(x)=\lim_{h\to0}\frac{f(x+h)-f(x)}{h},
```

the slope of the tangent line, or equivalently the best linear approximation: $f(x+h)=f(x)+f'(x)h+o(h)$, where $o(h)$ denotes a term that vanishes faster than $h$. For $f(x)=x^2$,

```math
\frac{f(x+h)-f(x)}{h}=\frac{(x+h)^2-x^2}{h}=\frac{x^2+2xh+h^2-x^2}{h}=\frac{2xh+h^2}{h}=2x+h,
```

and letting $h\to0$ gives $f'(x)=2x$. The sign of the derivative says in which direction $f$ increases locally; its magnitude says how fast. A small step against the derivative, $x\leftarrow x-\eta f'(x)$ with small $\eta>0$, decreases $f$ whenever $f'(x)\neq0$, because $f(x-\eta f'(x))=f(x)-\eta f'(x)^2+o(\eta)$.

### Partial derivatives and the gradient

For $f:\mathbb{R}^n\to\mathbb{R}$, the partial derivative $\partial f/\partial x_i$ differentiates with respect to $x_i$ with the other coordinates held fixed. The gradient collects them in a vector with the same shape as $x$:

```math
\nabla f(x)=\begin{bmatrix}\partial f/\partial x_1\\ \vdots\\ \partial f/\partial x_n\end{bmatrix}.
```

For $f(x_1,x_2)=x_1^2+4x_2^2$, $\nabla f=(2x_1,\thinspace 8x_2)^\top$. At the point $(1,1)$, $\nabla f=(2,8)^\top$: the function rises four times faster along $x_2$ than along $x_1$. This anisotropy is the simplest picture of why optimization can be hard: one coordinate wants a small step, the other a large one.

### Directional derivatives and steepest descent

The rate of change of $f$ along a unit vector $u$ is the directional derivative

```math
D_uf(x)=\lim_{\epsilon\to0}\frac{f(x+\epsilon u)-f(x)}{\epsilon}=\nabla f(x)^\top u,
```

provided $f$ is differentiable at $x$. Differentiability means that for a small vector change $v$, the change in $f$ is $\nabla f(x)^\top v$ plus an error whose ratio to the length of $v$ tends to zero. Set $v=\epsilon u$, where $\epsilon$ is the signed step length and $u$ has Euclidean length one. Dividing by $\epsilon$ gives $\nabla f(x)^\top u$ plus an error that tends to zero. The existence of the individual partial derivatives alone does not give this linear approximation.

Write $g=\nabla f(x)$. If $g\ne0$, let $q=g/\lVert g\rVert_2$ be the unit vector in its direction. Because both $q$ and $u$ have length one,

```math
0\le \lVert u-q\rVert_2^2=2-2q^\top u.
```

So $q^\top u\le1$, with equality only if $u=q$. Multiplying by $\lVert g\rVert_2$ shows that $g^\top u$ is largest in the direction $q$. Applying the same argument to $-g$ gives the steepest direction of decrease. If $g=0$, all directions have zero first-order change and this calculation selects no direction.

**Worked example.** Let $\nabla f=(3,4)^\top$. Along $u=(1,0)^\top$, $D_uf=3$. Along the normalized gradient, $u=\tfrac15(3,4)^\top$, because $\Vert(3,4)\Vert_2=\sqrt{3^2+4^2}=\sqrt{9+16}=\sqrt{25}=5$, and then $D_uf=\tfrac15(3\cdot3+4\cdot4)=\tfrac{25}{5}=5$. No unit direction gives more than $5=\Vert\nabla f\Vert_2$.

**The steepest direction depends on the step budget.** An alternative to Euclidean length is to limit every coordinate to $|u_i|\le1$. This constraint is written $\lVert u\rVert_\infty\le1$. Each term $g_i u_i$ can be minimized independently. Take $u_i=-1$ if $g_i>0$, $u_i=1$ if $g_i<0$, and any allowed value if $g_i=0$. The best first-order decrease is then $-\sum_i|g_i|$.

Another budget limits the sum $\sum_i|u_i|$ to one. This is $\lVert u\rVert_1\le1$. Every product satisfies $g_i u_i\ge-|g_i||u_i|$, so the total is at least $-(\max_i|g_i|)\sum_i|u_i|\ge-\max_i|g_i|$. Choose an index with largest $|g_i|$ and put the whole unit of movement there, with the opposite sign. That attains the bound. For $g=(3,4)^\top$, the three budgets give the minimizing steps $(-3/5,-4/5)$, $(-1,-1)$, and $(0,-1)$, with first-order changes $-5$, $-7$, and $-4$, respectively. The budgets describe different sets of permissible steps, so those numbers answer different questions.

You can also use a positive-definite matrix $M$ to assign a quadratic cost $u^\top Mu$ to a step. In this case substitute $v=M^{1/2}u$, where $M^{1/2}$ is the symmetric matrix square root. The constraint becomes $\lVert v\rVert_2\le1$ and the objective becomes $(M^{-1/2}g)^\top v$. The Euclidean argument applies to $v$. Transforming back gives a direction proportional to $-M^{-1}g$. A positive-definite Hessian gives the Newton direction this way. Using the Fisher matrix instead, when it is positive definite, gives the natural-gradient direction. Both use a matrix to set the relative cost of moving in different directions.

## Jacobians and the chain rule

### The Jacobian

A layer usually maps vectors to vectors. For $f:\mathbb{R}^n\to\mathbb{R}^m$, the derivative is the Jacobian matrix

```math
J_f(x)=\begin{bmatrix}\partial f_1/\partial x_1&\cdots&\partial f_1/\partial x_n\\ \vdots&\ddots&\vdots\\ \partial f_m/\partial x_1&\cdots&\partial f_m/\partial x_n\end{bmatrix}\in\mathbb{R}^{m\times n},
```

with one row per output and one column per input. It gives the best linear approximation $f(x+\delta)\approx f(x)+J_f(x)\delta$. For $f(x,y)=(x^2+y,\ xy)^\top$,

```math
J_f=\begin{bmatrix}2x&1\\ y&x\end{bmatrix}.
```

Entry $(i,j)$ says how output $i$ responds to input $j$.

**Gradient versus Jacobian.** A scalar output has one Jacobian row. Its transpose is the gradient column. A layer with $m$ outputs and $n$ inputs has an $m$ by $n$ Jacobian, but backpropagation usually needs only the result of multiplying its transpose by a vector. The next calculation shows why the vector appears and why it has one entry for each layer output.

### The multivariate chain rule

Suppose a vector of inputs $x$ has $n$ entries, an intermediate vector $y=g(x)$ has $m$ entries, and the final vector $z=f(y)$ has $p$ entries. Write $J_g$ for the $m$-by-$`n`$ Jacobian of $g$ at $x$, and $J_f$ for the $p$-by-$`m`$ Jacobian of $f$ at $y$. Assume both functions are differentiable at those points. For a small perturbation $v$ to $x$, the first-order change in $y$ is $J_gv$. The first-order change in $z$ is therefore $J_f(J_gv)$. To justify the substitution, differentiability gives an error in the first step that is small relative to $\lVert v\rVert_2$. Multiplying that error by the fixed matrix $J_f$ preserves that property. The error in the second step is small relative to the change in $y$, whose length is bounded by a constant times $\lVert v\rVert_2$ for sufficiently small $v$. Both errors disappear from the first-order derivative.

Entry $(i,j)$ of $J_fJ_g$ is $\sum_{k=1}^m (\partial z_i/\partial y_k)(\partial y_k/\partial x_j)$. Each term follows the effect of input $j$ through intermediate coordinate $k$ to output $i$. The sum collects all those contributions.

For a scalar loss $L$ after $y$, let $u$ be its column of derivatives with respect to the entries of $y$. A change $J_gv$ in $y$ changes the loss to first order by $u^\top J_gv=(J_g^\top u)^\top v$. Since this holds for every direction $v$, the column of derivatives with respect to $x$ is $J_g^\top u$. In row notation the same operation is $u^\top J_g$, called a **vector–Jacobian product**. This way of computing the derivative is useful because each layer can implement the product directly, without storing the full Jacobian.

**Example.** Let $y_1=x_1+x_2$, $y_2=x_1x_2$, and $L=y_1+2y_2$. At $(x_1,x_2)=(3,4)$, the loss derivatives with respect to $y_1$ and $y_2$ are 1 and 2. The derivatives of $y_1$ with respect to $x_1,x_2$ are both 1. Those of $y_2$ are 4 and 3. Thus the loss derivatives are $1\cdot1+2\cdot4=9$ and $1\cdot1+2\cdot3=7$. Expanding the loss to $x_1+x_2+2x_1x_2$ gives the same answer when differentiated directly.

For a longer chain, write $x_0,\ldots,x_K$ for the successive vectors and $J_k$ for the Jacobian of the step from $x_{k-1}$ to $x_k$. Start with the loss gradient $g_K$ at $x_K$. The rule just derived gives $g_{k-1}=J_k^\top g_k$ at every step. Substituting from the end back to the beginning gives $g_0=J_1^\top J_2^\top\cdots J_K^\top g_K$. The product acts from right to left, so the first Jacobian used is the one nearest the loss.

### What happens when two paths meet

Let $a=xy$, $b=a+x$, and $z=b^2$. At $x=3,y=2$, the three intermediate values are $6,9,81$. A change to $y$ reaches $b$ through $a$ only: $a$ changes at rate $x=3$, and $b$ changes at rate one with respect to $a$. The change to $z$ is therefore $2b\cdot1\cdot3=54$ per unit change in $y$. For $x$, there are two contributions to $b$. The direct addition of $x$ gives rate one. The product $xy$ gives rate $y=2$. Adding the two rates gives $\partial b/\partial x=3$, and multiplying by $2b=18$ again gives $\partial z/\partial x=54$.

You can check both derivatives from $z=x^2(y+1)^2$. Differentiating with $y$ held fixed gives $2x(y+1)^2=54$. Holding $x$ fixed gives $2x^2(y+1)=54$. The sum of paths is why a reverse-mode implementation adds a new contribution to an existing derivative instead of assigning over it. A weight reused in two places receives contributions from both uses.

## Computational graphs and the two modes of automatic differentiation

A computational graph records which values each operation reads. For $z=(x+y)^2$, one operation computes $a=x+y$ and a second operation reads $a$ to compute $z$. The graph has an arrow from every input of an operation to its output. For a finite forward computation those arrows run in evaluation order. Automatic differentiation applies the derivative rules for those operations to the graph. The resulting derivatives are evaluated at the forward inputs and have the usual floating-point rounding error.

### Forward mode

Choose a direction $v$ for changing the inputs $x$. To see what the algorithm carries, imagine evaluating the graph at $x+tv$. For a quantity $a$ inside the graph, write $\dot a$ for its rate of change with respect to the scalar $t$, at $t=0$. The input has $\dot x=v$. If an operation calculates $b=h(a)$, the chain rule gives $\dot b=J_h(a)\dot a$. The program calculates each forward value and its directional derivative in the same visit.

For example, set $(x,y)=(3,2)$ and choose $v=(1,-1)^\top$ for $z=x^2+xy$. The $x^2$ branch contributes $2x(1)=6$. The product contributes $y(1)+x(-1)=2-3=-1$. Adding the directional changes gives $\dot z=5$. The full gradient is $(2x+y,x)^\top=(8,3)^\top$, and its dot product with $v$ is $8-3=5$.

For a vector output $f$, the result is the **Jacobian–vector product**, $J_fv$. To get column $j$ of $J_f$, choose $v=e_j$, the vector with a one in position $j$ and zeros elsewhere. A general $v$ combines columns according to its entries. A function of $n$ inputs therefore needs $n$ such sweeps to recover the full Jacobian this way. Forward mode needs its intermediate values while their consumers are running. It has no separate backward sweep that needs those values later.

### Reverse mode

For a scalar loss $L$, write $\bar a=\nabla_aL$ for the column of derivatives with respect to a value $a$ in the graph. The algorithm starts at the loss with $\bar L=1$. If $b=h(a)$, a perturbation $da$ in $a$ contributes $\bar b^\top J_h\thinspace da$ to the first-order change in the loss. Bringing $da$ to the right of a gradient column gives the contribution $J_h^\top\bar b$ to $\bar a$. When several operations read $a$, add the contributions from all of them. The program can propagate the complete $\bar a$ back through the operation that produced $a$ once all those contributions have arrived.

For the example $z=x^2+xy$, set $\bar z=1$. Both summands receive one because the derivative of their sum with respect to either summand is one. The square sends $2x=6$ to $x$. The product sends $y=2$ to $x$ and $x=3$ to $y$. Summing gives $\bar x=8$ and $\bar y=3$. The sweep recovers both derivatives in the same pass.

With a vector output $f(x)$ we can start with output weights $u$ and differentiate the scalar $u^\top f(x)$, holding $u$ constant. Written as a row, the result is the **vector–Jacobian product** $u^\top J_f$. To recover row $i$, use the coordinate vector $u=e_i$. For a scalar loss there is only one output row, so one reverse sweep gives the whole input gradient. For elementary operations with bounded input counts and inexpensive derivative rules, the reverse sweep takes a constant multiple of the forward operation count. The backward pass needs the relevant forward values, which must be kept or reconstructed.

**Products with second derivatives.** Let $g(\theta)=\nabla_\theta L$ for a twice continuously differentiable loss. The Jacobian of $g$ is the Hessian $H$, the matrix of second partial derivatives. A forward-mode sweep through $g$ with direction $v$ gives $Hv$. Alternatively, $\nabla_\theta\big(\sum_i g_i v_i\big)$ has entry $\sum_i H_{ij}v_i$ in coordinate $j$. This is $H^\top v$, which equals $Hv$ because continuous second partial derivatives make $H$ symmetric. In either case you can get the product without forming the matrix.

## Backward rules for the layers used in practice

A layer receives the derivatives of the loss with respect to its outputs. To find what it sends to an input coordinate, find the rate at which that coordinate changes each output, multiply by that output's loss derivative, and add. We will first write those sums using individual coordinates. Then we can recognize the matrix operations that compute all coordinates together.

### A single neuron

Let $x$ be the input column and $w$ a weight column of the same length. The neuron computes the dot product plus a scalar bias, $z=w^\top x+b$, then applies the logistic sigmoid $a=\sigma(z)=1/(1+e^{-z})$. Let $L(a)$ be a scalar loss. Changing $w_i$ changes $z$ at rate $x_i$, changing $x_i$ changes $z$ at rate $w_i$, and changing $b$ changes $z$ at rate one. Each of those rates is multiplied by $\sigma'(z)$ to obtain the change in $a$, then by $\partial L/\partial a$ to obtain the change in the loss. Collecting the derivatives into columns gives

```math
\frac{\partial L}{\partial w}=\frac{\partial L}{\partial a}\thinspace \sigma'(z)\thinspace x,\qquad \frac{\partial L}{\partial b}=\frac{\partial L}{\partial a}\thinspace \sigma'(z),\qquad \frac{\partial L}{\partial x}=\frac{\partial L}{\partial a}\thinspace \sigma'(z)\thinspace w.
```

The quantity $\delta=\frac{\partial L}{\partial a}\sigma'(z)=\partial L/\partial z$ is the "error" at the pre-activation. The weight gradient is $\delta$ times the input, and the input gradient is $\delta$ times the weight. That symmetry is all of backpropagation in one neuron.

### Linear regression by hand

For predictions $\hat y_i=wx_i+b$ and mean squared error $L=\frac1N\sum_{i=1}^N(\hat y_i-y_i)^2$, let $e_i=\hat y_i-y_i$. Then

```math
\frac{\partial L}{\partial w}=\frac1N\sum_i2e_i\frac{\partial\hat y_i}{\partial w}=\frac2N\sum_ie_ix_i,\qquad \frac{\partial L}{\partial b}=\frac2N\sum_ie_i.
```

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

Keep one example per row of the input matrix $X$. There are $B$ examples, $D$ input features and $H$ output features. The weight $W_{kj}$ connects input feature $k$ to output feature $j$, and $b_j$ is a bias shared across the examples. The output entry for example $i$ and feature $j$ is

```math
Y_{ij}=\sum_{k=1}^D X_{ik}W_{kj}+b_j.
```

Let $G_{ij}=\partial L/\partial Y_{ij}$ be the loss derivative arriving at this output. Weight $W_{kj}$ is used once for each example, and its coefficient in output $Y_{ij}$ is $X_{ik}$. The gradient therefore sums $G_{ij}X_{ik}$ over examples. Input $X_{ik}$ is used for all outputs of example $i$, and its coefficient in output $Y_{ij}$ is $W_{kj}$. Sum $G_{ij}W_{kj}$ over output features. The bias $b_j$ has coefficient one for every $Y_{ij}$. These three sums are

```math
\frac{\partial L}{\partial W_{kj}}=\sum_i X_{ik}G_{ij},
\qquad
\frac{\partial L}{\partial X_{ik}}=\sum_j G_{ij}W_{kj},
\qquad
\frac{\partial L}{\partial b_j}=\sum_iG_{ij}.
```

In array notation they are $X^\top G$, $GW^\top$, and the sum of the rows of $G$. For the weight gradient the matrix product has shape $(D,B)(B,H)=(D,H)$, which matches $W$. The input gradient has shape $(B,H)(H,D)=(B,D)$, which matches $X$. The bias has one entry per output feature. The sum over examples comes from reusing that same bias in each row.

**A calculation with one example.** Suppose $X=(2,-1)$ and $`W=\begin{bmatrix}3&1\cr 0&4\end{bmatrix}`$, with zero bias. The two outputs are 6 and $-2$. Let the upstream row be $G=(1,3)$. Increasing the first input feature changes those outputs at rates 3 and 1, so that input's loss derivative is $1(3)+3(1)=6$. Increasing the second changes the outputs at rates 0 and 4 and gives $1(0)+3(4)=12$. The weight gradient is $`\begin{bmatrix}2\cr-1\end{bmatrix}(1,3)=\begin{bmatrix}2&6\cr-1&-3\end{bmatrix}`$ and the bias gradient is the row $(1,3)$.

### Backward through a linear layer and an activation

For a single example, it is also common to store the features as a column. Write $a_{\mathrm{prev}}$ for the input activation column, $z=Wa_{\mathrm{prev}}+b$ for the preactivation column, and $a=\phi(z)$ for the output column after applying a scalar function $\phi$ to each entry. Here $W$ has one row per output and one column per input. The row-batch convention used above stores the transpose of this single-example weight matrix.

If $g_j=\partial L/\partial a_j$ arrives from the next layer, changing $z_j$ changes $a_j$ at rate $\phi'(z_j)$. Define $\delta_j=g_j\phi'(z_j)$, the loss derivative with respect to $z_j$. Each $\delta_j$ contributes $\delta_j a_{\mathrm{prev},k}$ to the derivative for $W_{jk}$, and $\delta_j W_{jk}$ to the derivative for the input entry $a_{\mathrm{prev},k}$. In columns and matrices these are $\nabla_WL=\delta a_{\mathrm{prev}}^\top$ and $\nabla_{a_{\mathrm{prev}}}L=W^\top\delta$. If the previous activation was itself computed by applying $\phi$ coordinate by coordinate to a vector $z_{\mathrm{prev}}$, multiply its incoming gradient by $\phi'(z_{\mathrm{prev}})$ element by element. That yields the loss gradient at the previous preactivation. Repeating those two steps moves from the loss back to the earliest layer.

### A two-layer network by hand

Consider

```math
Z_1=XW_1+b_1,\qquad H=\mathrm{ReLU}(Z_1),\qquad \hat Y=HW_2+b_2,\qquad L=\frac{1}{N}\Vert\hat Y-Y\Vert_F^2,
```

where $N$ is the number of entries of $\hat Y$ (with one output, $N=B$). Working backward:

```math
G_{\hat Y}=\frac{\partial L}{\partial\hat Y}=\frac2N(\hat Y-Y),\qquad \nabla_{W_2}L=H^\top G_{\hat Y},\qquad \nabla_{b_2}L=\sum_iG_{\hat Y,i},\qquad G_H=G_{\hat Y}W_2^\top.
```

The derivative of $\mathrm{ReLU}(z)=\max(0,z)$ is $1$ for $z>0$ and $0$ for $z<0$; at $z=0$ it is undefined, and frameworks use $0$. Hence

```math
G_{Z_1}=G_H\odot\mathbf 1[Z_1>0],\qquad \nabla_{W_1}L=X^\top G_{Z_1},\qquad \nabla_{b_1}L=\sum_iG_{Z_1,i},\qquad G_X=G_{Z_1}W_1^\top.
```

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

```math
\sigma'(x)=-(1+e^{-x})^{-2}\cdot(-e^{-x})=\frac{e^{-x}}{(1+e^{-x})^2}=\frac{1}{1+e^{-x}}\cdot\frac{e^{-x}}{1+e^{-x}}.
```

The second factor is $1-\sigma(x)$, because $1-\frac{1}{1+e^{-x}}=\frac{1+e^{-x}-1}{1+e^{-x}}=\frac{e^{-x}}{1+e^{-x}}$. Therefore

```math
\sigma'(x)=\sigma(x)\big(1-\sigma(x)\big).
```

Since $0< \sigma(x)<1$, the product $s(1-s)$ of a number $s\in(0,1)$ and its complement is maximized at $s=\tfrac12$ (it is a downward parabola in $s$ with vertex at $\tfrac12$), which occurs at $x=0$. The maximum is $\tfrac12\cdot\tfrac12=\tfrac14$, so

```math
0< \sigma'(x)\le\tfrac14.
```

When sigmoid is applied independently to each coordinate of a vector, its backward pass multiplies each coordinate of the incoming gradient by a number between zero and $1/4$. For a chain of 20 such activation steps, the activation factors alone contribute at most $(1/4)^{20}=2^{-40}\approx9.1\times10^{-13}$ to the bound on the gradient norm. The linear maps between activations contribute their own factors, so the activation bound is only part of the full calculation. At $x=10$ the sigmoid derivative is already about $4.5\times10^{-5}$. A sigmoid is useful when the output needs to be a probability or a gate, but in deep hidden layers this small derivative can make learning slow.

**Tanh.** The hyperbolic tangent maps the real line to $(-1,1)$. Write $s=\sigma(2x)$. Then $\tanh x=2s-1$, which you can verify by putting $2/(1+e^{-2x})-1$ over one denominator. Differentiating gives $2\cdot2s(1-s)=4s(1-s)$. Expanding $1-(2s-1)^2$ gives the same expression. Therefore $d\tanh(x)/dx=1-\tanh^2(x)$. The derivative is one at zero. It tends to zero when $x$ is very positive or very negative, because the output tends to one of the endpoints.

**ReLU.** The function $\mathrm{ReLU}(x)=\max(0,x)$ is constant on the negative half-line and is the identity on the positive half-line. The derivative is therefore zero for $x<0$ and one for $x>0$. At zero the two slopes disagree. Backpropagation implementations choose a convention for that point, commonly zero. A unit that stays negative receives no direct gradient through that activation on those examples. It can start responding again if updates elsewhere change its inputs. Leaky ReLU keeps a gradient on the negative side by returning $\alpha x$ there, for a small $\alpha>0$.

**GELU and SiLU.** Let $\Phi(x)=\int_{-\infty}^x\varphi(t)\thinspace dt$ be the standard normal cumulative distribution function, where $\varphi(t)=e^{-t^2/2}/\sqrt{2\pi}$ is the density. A GELU output is $x\Phi(x)$ and a SiLU output is $x\sigma(x)$. Both multiply the input by a smooth weight between zero and one. For GELU, the product rule and $\Phi'(x)=\varphi(x)$ give $\Phi(x)+x\varphi(x)$. For SiLU, the same product rule with the sigmoid derivative gives $\sigma(x)+x\sigma(x)(1-\sigma(x))$. At $x=0$ both derivatives are $1/2$ because $\Phi(0)=\sigma(0)=1/2$ and the remaining term contains $x$.

**Quick exercise.** A layer applies ReLU separately to the three entries of $z=(-2,0,3)$. The incoming gradient with respect to the output is $(7,5,-4)$. Using the zero derivative convention at the origin, find the gradient with respect to $z$.

**Solution.** The three local derivatives are $(0,0,1)$, so multiplying coordinate by coordinate gives $(0,0,-4)$. The positive entry passes the incoming gradient with its sign intact.

### Two branches of a gated activation

A common approximation to GELU replaces the Gaussian CDF by a function involving $\tanh$. Define $a=\sqrt{2/\pi}$, $b=0.044715$, and $w(x)=a(x+bx^3)$. The approximation is $g(x)=x(1+\tanh w(x))/2$. Differentiating the first factor gives $(1+\tanh w)/2$. For the second factor, the derivative of $w$ is $a(1+3bx^2)$ and the derivative of $\tanh w$ with respect to $w$ is $1-\tanh^2 w$. Combining both paths,

```math
g'(x)=\frac{1+\tanh w(x)}2
       +\frac{x}{2}\bigl(1-\tanh^2 w(x)\bigr)a(1+3bx^2).
```

A test should compare this derivative against the approximate forward function. The exact Gaussian-CDF derivative belongs to the exact GELU forward function.

SwiGLU uses two equal-shaped arrays of preactivations, a gate $G$ and a value array $A$. It computes $H=A\odot\mathrm{SiLU}(G)$, using element-by-element multiplication. Usually two linear projections of the same input produce $A$ and $G$. In one coordinate, changing $A$ with $G$ fixed changes $H$ at rate $\mathrm{SiLU}(G)$. Changing $G$ with $A$ fixed changes $H$ at rate $A\thinspace\mathrm{SiLU}'(G)$. If $D=\nabla_H L$ is the incoming gradient of a scalar loss $L$, the two array gradients are

```math
\nabla_A L=D\odot\mathrm{SiLU}(G),
\qquad
\nabla_G L=D\odot A\odot\mathrm{SiLU}'(G).
```

Suppose both projections take the same row-major input $X$, with $A=XW_A$ and $G=XW_G$. The backward pass through a right matrix multiplication sends an incoming gradient $D_A$ back as $D_AW_A^\top$, and likewise for $G$. The chain rule adds those contributions because both paths start at $X$. Even if the value branch is zero at one coordinate, its gradient can be nonzero. Its branch derivative depends on the gate value, while the gate derivative depends on the value branch.

**Quick exercise.** In one coordinate, $A=3$, $G=0$, and the incoming gradient is $D=5$. What are the two branch gradients?

**Solution.** $\mathrm{SiLU}(0)=0$ and $\mathrm{SiLU}'(0)=1/2$. The value branch gets $5\cdot0=0$. The gate branch gets $5\cdot3\cdot(1/2)=7.5$. A zero forward output does not imply that every parameter affecting it has zero gradient.

### Softmax and its Jacobian

A classifier often produces $K$ scores $z_1,\ldots,z_K$, one per class. These scores are called **logits**. Softmax converts them to probabilities by dividing each exponential by their total. Write $S=\sum_{k=1}^K e^{z_k}$ and $p_i=e^{z_i}/S$.

Increasing $z_i$ changes both the numerator of $p_i$ and its denominator. The quotient rule gives

```math
\frac{\partial p_i}{\partial z_i}
=\frac{e^{z_i}S-e^{z_i}e^{z_i}}{S^2}
=p_i(1-p_i).
```

For $j\ne i$, the numerator stays fixed and the denominator changes at rate $e^{z_j}$. Thus $\partial p_i/\partial z_j=-e^{z_i}e^{z_j}/S^2=-p_ip_j$. This explains why one score can change probabilities for every class, including classes whose own scores did not change. Written as a matrix, the diagonal rule and the off-diagonal rule together give

```math
J_{\mathrm{softmax}}=\mathrm{diag}(p)-pp^\top,
```

where $\mathrm{diag}(p)$ places the entries of $p$ on the main diagonal and zeros elsewhere. Multiplying this matrix by the column $\mathbf 1$ of ones gives $p-p(p^\top\mathbf1)=0$, since the probabilities sum to one. Adding the same amount to all logits leaves their probabilities unchanged. The zero product is the differential version of that fact.

Let $\bar p$ be the column of loss derivatives arriving at these probabilities. The matrix is symmetric, so the loss gradient for the logits is $J_{\mathrm{softmax}}\bar p$. Compute $a=p^\top\bar p$ first, the probability-weighted average of the incoming entries. The derivative for logit $i$ is then $p_i(\bar p_i-a)$. For $p=(1/2,1/4,1/4)^\top$ and $\bar p=(3,1,-1)^\top$, the average is $3/2$, and the derivatives are $(3/4,-1/8,-5/8)^\top$. They sum to zero. One dot product and one elementwise computation suffice, so both the work and array size are proportional to $K$.

### Softmax with cross-entropy

For a labeled example, the **target distribution** $y$ specifies how much weight to give each class. A one-hot target puts weight one on the observed class and zero on every other class. A soft target spreads weight across classes, for example when several annotators disagree. Here $y_i\ge0$ and $\sum_i y_i=1$. The cross-entropy loss $L=-\sum_i y_i\log p_i$ averages the negative log-probabilities of the model's predictions under those target weights. For a one-hot target it is simply the negative log-probability assigned to the observed class. Use $\log p_i=z_i-\log\sum_j e^{z_j}$ to write the loss directly in terms of logits.

```math
L=-\sum_iy_iz_i+\Big(\sum_iy_i\Big)\log\sum_je^{z_j}=-\sum_iy_iz_i+\log\sum_je^{z_j}.
```

Differentiating with respect to $z_k$, the first term gives $-y_k$ and the second gives $e^{z_k}/\sum_je^{z_j}=p_k$. Therefore

```math
\nabla_zL=p-y.
```

The gradient is the predicted distribution minus the target, bounded in $[-1,1]$ per entry, and it does not saturate the way sigmoid followed by squared error does. With a batch of size $B$ and a mean-reduced loss, each row's gradient is divided by $B$. For a binary target $y\in\lbrace0,1\rbrace$ we can instead use one logit $z$ and the sigmoid $p=1/(1+e^{-z})$. The probability assigned to the observed label is $p$ when $y=1$ and $1-p$ when $y=0$. Its negative log is $L=-y\log p-(1-y)\log(1-p)$. Differentiation first gives $dL/dp=-y/p+(1-y)/(1-p)$. The sigmoid derivative $dp/dz=p(1-p)$ cancels the denominators:

```math
\frac{dL}{dz}=-y(1-p)+(1-y)p=p-y.
```

This cancellation explains why a confident wrong prediction retains a substantial gradient: if $y=1$ and $p$ approaches zero, the derivative approaches $-1$. In code, use a loss defined on logits so that the probability can be extremely small without taking the logarithm of a rounded zero.

**Practice.** Two examples go through the same binary classifier. They have logit zero and labels 1 and 0, respectively. What is the gradient of the mean logistic loss with respect to the two logits? What is the gradient with respect to a bias that adds the same number to both logits? Repeat if the batch contains one positive and three negatives, all with logit zero.

**Solution.** Each logit gives probability $1/2$. For the two-example batch, the unreduced derivatives are $1/2-1=-1/2$ and $1/2-0=1/2$. Divide by two for the mean loss, giving $(-1/4,1/4)$. Each logit changes at rate one with respect to the bias, so those two entries add to zero. In the four-example batch the logit derivatives are $(-1/8,1/8,1/8,1/8)$, and the bias derivative is $1/4$. An implementation that sums but forgets to divide by four would return 1 for the bias.

A useful check is to duplicate the full batch. A mean loss and its bias gradient should stay the same. A sum loss should double. This check can find a reduction bug even before you know what the trained model ought to predict.

### Numerically stable softmax and log-sum-exp

One row of logits might be $(1000,1001)$. Their exponentials are too large to represent in float32 even though the normalized probabilities are ordinary numbers. Take out a common factor $e^m$, with $m$ the largest logit. This rewrites the probability calculation as

```math
p_i=\frac{e^{z_i}}{\sum_j e^{z_j}}
   =\frac{e^m e^{z_i-m}}{e^m\sum_j e^{z_j-m}}
   =\frac{e^{z_i-m}}{\sum_j e^{z_j-m}}.
```

Cancel $e^m$ on paper, before evaluating any exponentials. With finite logits every shifted logit is nonpositive, and at least one is zero. Its exponential is one, so the denominator cannot vanish through underflow. In the example the shifted scores are $(-1,0)$. Their probabilities are approximately $(0.269,0.731)$.

The **log-sum-exp** is the logarithm of the sum of exponentials. The same factorization gives

```math
\log\sum_i e^{z_i} = \log\left(e^m\sum_i e^{z_i-m}\right)
                 = m+\log\sum_i e^{z_i-m}.
```

With target class $k$, the negative log-probability is $\log\sum_i e^{z_i}-z_k$. In code, form $s_i=z_i-m$ and evaluate $\log\sum_i e^{s_i}-s_k$. The $m$ terms cancel algebraically, and evaluating the shifted version avoids rounding away the remaining loss when both $m$ and $z_k$ are large. It also avoids computing a tiny $p_k$ that might round to zero before the logarithm. This assumes a row with at least one finite score. If masking leaves every entry at $-\infty$, the probability distribution needs a convention from the application.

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

```math
\mu=\frac1D\sum_ix_i,\qquad \sigma^2=\frac1D\sum_i(x_i-\mu)^2,\qquad \hat x_i=\frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}},\qquad y_i=\gamma_i\hat x_i+\beta_i.
```

Let $g=\partial L/\partial y$ and $r=1/\sqrt{\sigma^2+\epsilon}$. The parameter gradients are $\partial L/\partial\gamma_i=g_i\hat x_i$ and $\partial L/\partial\beta_i=g_i$, summed over every token in the batch because $\gamma$ and $\beta$ are shared. For the input gradient, let $\bar{\hat x}=g\odot\gamma$. Differentiating $\hat x_i=(x_i-\mu)r$ requires $\partial\mu/\partial x_j=1/D$ and

```math
\frac{\partial r}{\partial x_j}=-\tfrac12(\sigma^2+\epsilon)^{-3/2}\frac{\partial\sigma^2}{\partial x_j}=-\tfrac12r^3\cdot\frac{2}{D}(x_j-\mu)=-\frac{r^3}{D}(x_j-\mu),
```

where $\partial\sigma^2/\partial x_j=\frac2D(x_j-\mu)$ because the term $-\frac2D\sum_i(x_i-\mu)\partial\mu/\partial x_j$ vanishes ($\sum_i(x_i-\mu)=0$). Then $\partial\hat x_i/\partial x_j=r(\delta_{ij}-\tfrac1D)-\tfrac1Dr\thinspace \hat x_i\hat x_j$, and contracting with $\bar{\hat x}$ gives

```math
\frac{\partial L}{\partial x_j}=\frac{r}{D}\Big(D\thinspace \bar{\hat x}_j-\sum_i\bar{\hat x}_i-\hat x_j\sum_i\bar{\hat x}_i\hat x_i\Big).
```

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

```math
r=\sqrt{\frac1d\sum_{j=1}^d x_j^2+\epsilon},
\qquad y_i=\gamma_i x_i/r.
```

Unlike the centered normalization just derived, there is no subtraction of a row mean. To differentiate, write $v_i=\partial L/\partial y_i$ and $u_i=v_i\gamma_i$. The derivative of $r$ with respect to $x_j$ is $x_j/(dr)$ by the square-root rule. Thus $\partial(x_i/r)/\partial x_j=\mathbf1[i=j]/r-x_i x_j/(dr^3)$. Multiply by $u_i$ and sum over affected outputs $i$ to obtain

```math
\frac{\partial L}{\partial x_j}
 =\frac{u_j}{r}-\frac{x_j}{dr^3}\sum_i u_i x_i,
\qquad
\frac{\partial L}{\partial\gamma_i}=v_i x_i/r.
```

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

Let a residual block produce $y=x+F(x)$, where $F$ maps its input to a vector with the same shape. A change $v$ in $x$ reaches the output through two paths. The direct addition contributes $v$. The branch through $F$ contributes $J_F(x)v$. The total is $(I+J_F)v$, with $I$ the identity matrix. An incoming gradient $\bar y$ therefore sends $\bar y+J_F^\top\bar y$ back to $x$.

For two blocks, write $J_1=J_{F_1}(x_0)$ and $J_2=J_{F_2}(x_1)$, where $x_1$ is the output of the first block. The forward derivative with respect to the input is

```math
(I+J_2)(I+J_1)=I+J_1+J_2+J_2J_1.
```

The four terms correspond to taking the direct path at both blocks, taking just the first branch, taking just the second branch, and taking both. The order $J_2J_1$ follows the forward computation. In the backward calculation the order is reversed and the factors are transposed. More blocks add more terms. Every expansion includes the direct path, though its contribution may cancel against branch contributions. In a scalar block with $F(x)=-x$, for example, the total derivative is $1-1=0$.

**Where normalization sits.** If normalization is applied to the sum, $y=\mathrm{LN}(x+F(x))$, every path passes through its derivative and the local Jacobian is $J_{\mathrm{LN}}(I+J_F)$. If normalization is applied only inside the branch, $y=x+F(\mathrm{LN}(x))$, the branch derivative is $J_FJ_{\mathrm{LN}}$ and the total is $I+J_FJ_{\mathrm{LN}}$. These are post-norm and pre-norm blocks, respectively. If the branch is locally flat, a pre-norm block sends the incoming gradient straight back. A post-norm block still transforms it through the normalization. This explains the different paths through deep stacks. The size of an actual training update also depends on the branch derivatives, initialization, and optimizer.

### Broadcasting, lookup and max

These three rules are easy to forget, and they are where a hand-written autograd engine usually breaks. All follow from one fact already used above: if a value is used in several places, its gradient is the sum of the gradients from those places.

**Broadcasting.** Let `X` have shape `(2, 3)` and let `b` have shape `(3,)`. In `Y = X + b`, the same `b` is added to both rows. Suppose the gradient arriving at `Y` is

```text
G = [[1, 2, 3],
     [4, 5, 6]]
```

The entry `b[0]` was used in `Y[0,0]` and in `Y[1,0]`, so its gradient is 1 + 4 = 5. The full gradient of `b` is `[5, 7, 9]`: the sum of `G` over the rows, which is the axis that was broadcast. The gradient of `X` is `G` itself, since each entry of `X` is used once.

For a product, first multiply by the other factor and then sum. If `s` has shape `(2, 1)` and `Y = s * X`, the gradient of `s` is the sum of `G * X` along each row, kept in shape `(2, 1)`.

The general rule has two steps. Compute the gradient as if no broadcasting had happened. Then sum it back to the original shape: add over any leading axes that were created, and add over any axis that had length 1, keeping that axis. A gradient must always have the shape of its variable, so checking the shape catches this bug at once.

**Lookup.** An embedding layer returns rows of a table: `Y = E[ids]`. With `ids = [2, 0, 2]`, row 2 is used twice. Its gradient is the sum of the gradients of output rows 0 and 2. Row 0 receives the gradient of output row 1, and row 1 of the table, which was never used, receives zero. In NumPy, `grad_E[ids] += G` is wrong here: with a repeated index it keeps only one of the contributions. `np.add.at(grad_E, ids, G)` adds them all. This operation is called *scatter-add*.

**Max.** The maximum copies one input to the output, so that input receives the whole gradient and the others receive zero. For `[2, 5, 1]` the gradient is `[0, 1, 0]`. When two inputs tie, the maximum has no unique derivative, and libraries choose a convention. In PyTorch, `torch.max(x, dim=0)` sends the gradient to one of the tied positions, and `torch.amax` divides it equally among them.

```python
import numpy as np, torch
def unbroadcast(grad, shape):
    grad = grad.sum(axis=tuple(range(grad.ndim - len(shape))))              # leading axes that were created
    ones = tuple(i for i, n in enumerate(shape) if n == 1 and grad.shape[i] != 1)
    return grad.sum(axis=ones, keepdims=True)                               # axes of length 1 that were stretched

g2_rng = np.random.default_rng(210)
g2_G = np.array([[1., 2, 3], [4, 5, 6]]); g2_X = g2_rng.normal(size=(2, 3))
print("gradient of b:", unbroadcast(g2_G, (3,)))
for g2_shape in ((3,), (2, 1), (1, 3), (1,), ()):                          # compare the product rule with autograd
    g2_s = torch.tensor(g2_rng.normal(size=g2_shape), requires_grad=True)
    (torch.tensor(g2_G) * (g2_s * torch.tensor(g2_X))).sum().backward()
    assert np.allclose(unbroadcast(g2_G * g2_X, g2_shape), g2_s.grad.numpy()) and unbroadcast(g2_G * g2_X, g2_shape).shape == g2_shape

g2_ids = np.array([2, 0, 2]); g2_R = np.array([[1., 1], [2, 2], [10, 10]])
g2_wrong, g2_right = np.zeros((3, 2)), np.zeros((3, 2))
g2_wrong[g2_ids] += g2_R; np.add.at(g2_right, g2_ids, g2_R)
g2_E = torch.zeros(3, 2, dtype=torch.float64, requires_grad=True)
(torch.nn.functional.embedding(torch.tensor(g2_ids), g2_E) * torch.tensor(g2_R)).sum().backward()
assert np.allclose(g2_right, g2_E.grad.numpy())
print("row 2 of the table: fancy-index += gives", g2_wrong[2], ", scatter-add gives", g2_right[2])

for g2_name, g2_f in (("max over a dimension", lambda v: torch.max(v, 0).values), ("amax", lambda v: torch.amax(v, 0))):
    g2_v = torch.tensor([2., 5., 5.], requires_grad=True); g2_f(g2_v).backward()
    print("tie,", g2_name, "->", g2_v.grad.tolist())
```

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

A deep layer calculation repeats a linear transformation and an activation. Write $z_l=W_l h_{l-1}$ for the preactivation of layer $l$ and $h_l=\phi(z_l)$ for its output. Here $\phi$ acts independently on each coordinate. Let $D_l$ be the diagonal matrix of those coordinate derivatives. If $g_l$ is the loss gradient at $h_l$, first multiply each coordinate by its activation derivative, giving $D_lg_l$. The linear layer then sends $W_l^\top D_lg_l$ to the previous output. This gives one complete backward step.

Let $\lVert A\rVert_2$ denote the largest Euclidean length to which a matrix $A$ can map any unit vector. Since $\lVert Av\rVert_2\le\lVert A\rVert_2\lVert v\rVert_2$, repeatedly applying this inequality bounds the accumulated gradient. For example, through three layers with local backward matrices $A_l=W_l^\top D_l$, the gradient at the start has length at most $\lVert A_1\rVert_2\lVert A_2\rVert_2\lVert A_3\rVert_2\lVert g_3\rVert_2$. If every factor is at most $1/2$, then after 20 layers the bound is $2^{-20}$ times the final gradient norm. This is a sufficient condition for the gradient to vanish with depth. A factor larger than one supplies room for amplification. To conclude that a particular gradient grows, we need to know how the factors act on the directions actually propagated.

For sigmoid, every diagonal entry of $D_l$ is at most $1/4$. For ReLU, active coordinates have derivative one and inactive coordinates have derivative zero. Weight scales, activation regimes, normalization and residual paths all affect the product. Initialization aims to keep signals at comparable scale as they pass through layers. Clipping serves a different purpose. It caps the update's gradient when a large norm has already occurred.

### Gradient clipping

Global-norm clipping computes the norm of the entire gradient vector, $\Vert g\Vert=(\sum_{\text{all params}}g_i^2)^{1/2}$, and rescales:

```math
g\leftarrow g\cdot\min\Big(1,\ \frac{c}{\Vert g\Vert}\Big).
```

If $\Vert g\Vert\le c$ nothing changes; otherwise the gradient is scaled so its norm is exactly $c$. The direction is preserved, so the update is still a descent direction for small enough steps. Elementwise clipping, $g_i\leftarrow\max(-c,\min(c,g_i))$, changes the direction. It is a different algorithm with different behaviour, not a variant of the same safeguard. In distributed training, the global norm must be computed over all shards (an all-reduce of the squared norms) before clipping, or each worker clips with a different scale. A clip threshold of 1.0 is common for Transformer pretraining. Frequent clipping is a symptom of instability (Chapter 43) worth logging, not a fix.

## Taylor expansions, the Hessian, and stationary points

For a function with continuous second derivatives near $x$, the second-order Taylor expansion of $f:\mathbb{R}^n\to\mathbb{R}$ around $x$ is

```math
f(x+\delta)=f(x)+\nabla f(x)^\top\delta+\tfrac12\delta^\top H(x)\delta+o(\Vert\delta\Vert^2),\qquad H_{ij}=\frac{\partial^2f}{\partial x_i\partial x_j}.
```

To see where the quadratic term comes from, set $g(t)=f(x+t\delta)$ for $0\le t\le1$. Then $g'(0)=\nabla f(x)^\top\delta$ by the chain rule, and $g''(t)=\delta^\top H(x+t\delta)\delta$. Integrating $g''$ twice gives

```math
g(1)=g(0)+g'(0)+\int_0^1(1-t)g''(t)\thinspace dt.
```

Replace $H(x+t\delta)$ by $H(x)$ inside the integral. The factor $\int_0^1(1-t)\thinspace dt=1/2$ gives the quadratic term. Continuity of the Hessian means the difference between the two matrices tends to zero uniformly on this short line segment as $\delta\to0$. Multiplying that difference on each side by $\delta$ leaves an error whose ratio to $\Vert\delta\Vert^2$ tends to zero. This is the meaning of the remainder $o(\Vert\delta\Vert^2)$. The Hessian is symmetric when the second partial derivatives are continuous. At a stationary point, $\nabla f=0$, the Hessian classifies the point. If $H\succ0$ (all eigenvalues positive), it is a strict local minimum. If $H\prec0$, a strict local maximum. If $H$ has eigenvalues of both signs, it is a saddle point. If the Hessian is positive or negative semidefinite and has a zero eigenvalue, higher-order terms along the zero-curvature directions can decide the outcome. A singular Hessian with eigenvalues of both signs still certifies a saddle.

**A saddle.** $f(x,y)=x^2-y^2$ has $\nabla f=(2x,-2y)^\top$, zero at the origin, and Hessian $\mathrm{diag}(2,-2)$. Along the $x$-axis the origin is a minimum ($f(x,0)=x^2\ge0$); along the $y$-axis it is a maximum ($f(0,y)=-y^2\le0$). A zero gradient does not imply a minimum. The example shows why testing the gradient alone cannot certify a minimum. A negative Hessian eigenvalue identifies a direction of decrease to second order.

To obtain a step-size bound, consider a quadratic loss near a strict minimum $x_\ast$. Write $e=x-x_\ast$ for the current error and assume the quadratic has positive definite Hessian $H$, so its gradient is $He$. A gradient step of size $\eta$ changes the error to $e-\eta He$. If $u$ is a unit eigenvector with $Hu=\lambda u$, the coefficient of $e$ along $u$ is multiplied by $1-\eta\lambda$. For that coefficient to contract in magnitude, $-1<1-\eta\lambda<1$, or $0< \eta<2/\lambda$. The step must work for every direction, so the upper bound uses the largest eigenvalue. For a smooth nonquadratic loss near a stationary point, the same calculation describes the linearized update. It gives a local test when all the eigenvalues are positive. Negative curvature makes $1-\eta\lambda>1$ for any positive step, and zero curvature requires an analysis beyond the linear term.

### Practice when the Hessian is zero

The functions $x^4$, $-x^4$ and $x^3$ all have first and second derivatives zero at $x=0$. The first is positive for every nearby nonzero $x$, giving a strict local minimum. The second is negative there, giving a strict local maximum. The third is negative to the left of zero and positive to the right, so it has neither. The same gradient and Hessian can describe all three behaviors at the point. Look beyond the quadratic term when the curvature test is inconclusive.

## Gradient checking

When implementing a custom backward pass, compare it with finite differences. The central difference

```math
\frac{\partial L}{\partial\theta_i}\approx\frac{L(\theta+\epsilon e_i)-L(\theta-\epsilon e_i)}{2\epsilon}
```

has truncation error $O(\epsilon^2)$. To see this, expand both evaluations: $L(\theta\pm\epsilon e_i)=L\pm\epsilon\partial_iL+\tfrac12\epsilon^2\partial_i^2L\pm\tfrac16\epsilon^3\partial_i^3L+O(\epsilon^4)$; in the difference the even-order terms cancel, leaving $2\epsilon\partial_iL+\tfrac13\epsilon^3\partial_i^3L$, and dividing by $2\epsilon$ leaves an error of order $\epsilon^2$. The one-sided difference $(L(\theta+\epsilon e_i)-L(\theta))/\epsilon$ has error $O(\epsilon)$.

Do not make $\epsilon$ arbitrarily small. Each evaluation of $L$ carries a rounding error of about $u|L|$, where $u$ is the unit roundoff, so the difference quotient has a rounding error of order $u|L|/\epsilon$. Total error is roughly $c_1\epsilon^2+c_2u/\epsilon$, minimized near $\epsilon\sim u^{1/3}$: about $5\times10^{-6}$ in float64 ($u\approx1.1\times10^{-16}$), and about $5\times10^{-3}$ in float32, where gradient checks are unreliable. Always gradient-check in float64. Compare with a relative error,

```math
\frac{|g_{\text{analytic}}-g_{\text{numeric}}|}{\max(|g_{\text{analytic}}|,|g_{\text{numeric}}|,\tau)},
```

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

If each forward pass produces the same per-example loss it would have produced in the full batch, the mean gradient is $\frac1K\sum_k g_k$, where $g_k$ is the gradient of microbatch $k$'s mean loss. With unequal numbers of contributing examples or tokens, a microbatch containing $n_k$ terms contributes weight $n_k/\sum_j n_j$. One implementation backpropagates each microbatch's summed loss divided by the total contributing count. Step the optimizer once after all gradients are in the buffers. With equal sizes, omitting division by $K$ multiplies the gradient by $K$. A plain gradient-only SGD update scales by the same factor. Clipping, adaptive optimizer state and scaling checks can respond differently. Each backward can release its microbatch's activations, so the activation memory need not grow with $K$.

**Check whether the model mixes examples.** Batch normalization subtracts the mean of the examples in the current forward pass and divides by their standard deviation, with a small constant added to the variance. In a one-feature batch $(0,2)$ the mean is 1, so the centered values are $(-1,1)$. Two singleton microbatches have means equal to their own inputs, so both centered values are zero. Adding their gradients cannot recover the forward computation with the full-batch mean. The same issue arises for a contrastive loss whose candidates come from the current batch. If a stochastic layer samples a different mask for each forward, exact comparison also needs the same per-example draws in both routes.

### Stopping gradients with `detach`, `no_grad`, and `inference_mode`

Use `y = x.detach()` when one consumer should treat `x` as a fixed value. The detached tensor shares the underlying storage, so changing one tensor in place can also change the other. The new path carries no gradient back to `x`. For the scalar expressions $a=x^2$ and $L=a+x\thinspace\mathrm{detach}(x)$, the ordinary square contributes $2x$ to the derivative. The second term contributes only $x$, because its detached factor is held fixed during differentiation. At $x=2$, the recorded derivative is $6$. If the detach is accidental, check which gradients are absent. An ordinary derivative can also be zero at a valid point.

A `torch.no_grad()` context applies to the operations run within it. Those operations normally create no reverse-mode graph, and you can use their resulting values later in a recorded calculation. It is useful for updating parameters outside the gradient graph or evaluating a model without saving backward state. `torch.inference_mode()` skips additional tracking for workloads that will not need autograd. Its tensors have stricter restrictions on reuse in recorded operations. Separately, `model.eval()` changes the behavior of modules such as dropout and batch normalization. A typical prediction call uses evaluation mode for module behavior and no-grad or inference mode for gradient tracking. [PyTorch autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd)

### In-place operations

`x += 1`, `relu_()`, and slice assignment modify a tensor's storage. If autograd saved that tensor for a backward computation, the saved value is now wrong. PyTorch tracks a version counter on each tensor and raises an error at backward time ("one of the variables needed for gradient computation has been modified by an inplace operation") when it detects this. In-place operations save memory but should be used only where the overwritten value is not needed for backward. A ReLU can be computed in place, because its backward needs only the sign of its output.

### What autograd stores, and why training needs more memory than inference

Autograd stores, for each operation, only what that operation's backward formula needs. For $z=xy$ the backward needs both $x$ and $y$, because $\partial z/\partial x=y$ and $\partial z/\partial y=x$. For $z=x+y$ it needs nothing. For ReLU it needs the output (or a 1-bit mask). For a linear layer $Y=XW$, the weight gradient $X^\top G$ needs the input $X$, and the input gradient $GW^\top$ needs $W$ (which is stored anyway). For softmax, the backward formula $p\odot(\bar p-(p^\top\bar p)\mathbf 1)$ needs the output $p$. Memory therefore depends on the operations' backward formulas, not just on the number of operations. Inference can free each intermediate as soon as its consumers have run; training must keep saved tensors alive until the backward pass reaches them. For a Transformer, these saved activations scale with batch size times sequence length times width times depth and often dominate memory. Chapter 40 counts them exactly.

### Activation checkpointing

A saved activation is useful because a backward formula needs a forward value. An **activation checkpoint** keeps selected values and recreates the others later. Suppose four consecutive layers produce $x_1,\ldots,x_4$ from input $x_0$. During the original forward pass, keep $x_0$ and $x_2$ as checkpoints. After the loss produces a gradient at $x_4$, start from the saved $x_2$ and rerun layers 3 and 4, keeping the values their backward rules need. Then work backward through those layers and free their temporary values. Apply the same procedure to layers 1 and 2, starting from $x_0$. During recomputation only the values for one segment need to be held at once.

For $n$ equal-cost layers with equal activation sizes, let $k$ be the number of layers in one segment. There are roughly $n/k$ boundaries to save, plus roughly $k$ temporary saved values for the active segment. The total is approximately $n/k+k$. This sum is at least $2\sqrt n$ because $(k-\sqrt n)^2/k\ge0$, with equality at $k=\sqrt n$. Choose a nearby integer for a real network. For 100 layers, segments of length 10 give roughly 10 checkpoints and 10 temporary activation units. Saving the full chain instead uses roughly 100 units. Real layers also need parameters, gradients, work buffers, and activations of unequal sizes. Count those separately when estimating whether a run fits.

Recomputing each layer once adds one extra forward pass. If the original step cost one forward plus a backward costing two forwards, the cost grows from three to four forward-equivalents. That is one third more work in this simplified model. For dropout and other random operations, the recomputation must replay the choices from the original forward to compute the same gradient. Replaying a different mask can give you the backward pass of a different computation.

Gradient accumulation changes how many examples are processed before their gradients are combined. For example, four microbatches of eight examples can emulate a batch of 32 for a loss that separates across examples. Because each microbatch finishes its backward pass before the next, its saved activations can be freed. If even one eight-example forward pass saves too much, checkpointing lets you recompute some of its values. Both methods can be used in the same step. [Chen et al., *Training Deep Nets with Sublinear Memory Cost*](https://arxiv.org/abs/1604.06174)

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

The following engine implements reverse mode on scalars. Every result records its input nodes and a local rule for passing derivatives back to them. To compute the derivative of an output, first list its inputs before the nodes that consume them. This is a *topological order*. The backward pass processes the list from output to inputs, adding derivatives that arrive along different paths.

Here each call computes a fresh derivative on the graph reachable from its output. It clears gradients on that graph before seeding the output derivative. This makes a second backward call through the same intermediate produce the same result. PyTorch accumulates gradients in its leaf buffers across separate calls. To implement that behavior in this small engine, first compute a fresh derivative sweep and then add its leaf results to separate persistent buffers.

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
        for node in topo:
            node.grad = 0.0
        self.grad = 1.0                 # dL/dL = 1 seeds reverse mode
        for node in reversed(topo):
            node._backward()

x, w, b = Value(2.0), Value(-3.0), Value(1.0)
z = x * w + b                           # z = -5
y = z.tanh()
y.backward()
print(x.grad, w.grad, b.grad)
# dy/dz = 1 - tanh(-5)^2 ~ 1.8158e-4; dy/dx = w * dy/dz, dy/dw = x * dy/dz, dy/db = dy/dz

# A shared intermediate must receive both contributions on every fresh call.
shared_x = Value(2.0)
square = shared_x * shared_x
fourth_power = square * square
fourth_power.backward()
assert square.grad == 8.0 and shared_x.grad == 32.0
fourth_power.backward()
assert square.grad == 8.0 and shared_x.grad == 32.0
```

Three design points matter. The seed is 1 because $\partial L/\partial L=1$. The traversal must be reverse topological: a node that feeds two later branches must receive both contributions before it propagates further back, which is guaranteed because `build` appends a node only after all of its inputs, so in the reversed order every consumer precedes its inputs. And every local rule uses `+=`, implementing "paths add". A tensor library replaces each scalar rule with the matrix rules derived above; PyTorch's engine additionally schedules independent branches on different devices and frees saved tensors as soon as their backward has run.

## From one graph to many devices

Suppose several workers each hold a copy of the same model. Each worker evaluates it on its own shard of the current batch. Let $n_r$ be the number of contributing examples on worker $r$, and let $G_r$ be the sum of their individual loss gradients. The loss over the whole batch is the sum of the individual losses divided by $n=\sum_r n_r$. Since differentiation is linear, its gradient is

```math
g=\frac{\sum_r G_r}{\sum_r n_r}.
```

If the local gradients are means $g_r=G_r/n_r$, this is a weighted average $\sum_r(n_r/n)g_r$. Averaging the local means with equal weights is correct only when the shard sizes are equal. With sequence padding, replace the example counts by the numbers of real tokens if the intended loss averages over tokens.

**Example.** One worker processes one example with gradient 6. Another processes three with gradients 0, 0, and 2. The local means are 6 and $2/3$, whose unweighted mean is $10/3$. The full batch mean is $(6+0+0+2)/4=2$. An all-reduce is a communication operation that combines worker values and returns the result to all workers. Here we can use it to sum gradients and counts separately, then divide. Gradient accumulation follows the same calculation when shards are processed in sequence on one worker. This equivalence presumes that the loss and its evaluation decompose across shards. A layer that computes statistics from its own shard can make the local forward calculation differ from a full-batch calculation.

### Gradient scaling and optimizer scaling are different operations

For plain SGD without other terms, replacing $g_t$ by a fixed $c g_t$ multiplies its data-gradient step by $c$. Adam and AdamW behave differently because they normalize the gradient. They keep two running averages for each parameter. The first moment is $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$, an average of recent gradients. The second moment is $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$, an average of recent squared gradients. The step is proportional to $m_t/(\sqrt{v_t}+\epsilon)$, where the small constant $\epsilon$ is added *outside* the square root to avoid division by zero. The bias corrections of the first steps divide $m_t$ and $v_t$ by fixed constants and do not affect the argument.

Now suppose every gradient in the *entire history* is multiplied by the same positive constant $c$. Then $m_t$ becomes $cm_t$ and $v_t$ becomes $c^2v_t$, so the step becomes

```math
\frac{cm_t}{\sqrt{c^2v_t}+\epsilon}=\frac{cm_t}{c\sqrt{v_t}+\epsilon}=\frac{m_t}{\sqrt{v_t}+\epsilon/c}.
```

The scale cancels except through $\epsilon$. Scaling the gradients by $c$ is equivalent to changing $\epsilon$ to $\epsilon/c$, not to multiplying the learning rate by $c$. For example, with $m_t=0.2$, $v_t=0.09$ and $\epsilon=10^{-8}$, the ratio is $0.2/0.3\approx0.6667$ for $c=1$ and for $c=3$ alike, because $\epsilon$ is negligible. Changing scale midway without rescaling stored moments does not satisfy this argument.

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

```math
\lim_{h\to0}\frac{\Vert f(x+h)-f(x)-Jh\Vert}{\Vert h\Vert}=0,
```

the limit taken over all $h\to0$, not only along lines. It is Gateaux differentiable if every directional derivative $\lim_{t\to0}(f(x+tu)-f(x))/t$ exists and is linear in $u$. The two notions differ. For $f(x,y)=x^3y/(x^6+y^2)$ with $f(0,0)=0$, every directional derivative at the origin is zero (along $y=ax$ the ratio behaves like $t^2$), so the Gateaux derivative is the zero map; but along the curve $y=x^3$ the function equals $\tfrac12$, so $f$ is not even continuous at the origin. The chain rule, and hence backpropagation, is a theorem about Fréchet derivatives: if $g$ is differentiable at $x$ and $f$ at $g(x)$, then $f\circ g$ is differentiable at $x$ with Jacobian $J_f(g(x))J_g(x)$. With only directional derivatives the composition rule can fail. A sufficient condition that is easy to check is that all partial derivatives exist and are continuous near $x$; every smooth layer satisfies it, and the interesting failures are the points where a layer is not differentiable at all, treated below.

### The cost of reverse mode

**Theorem (cheap gradient principle; Baur and Strassen 1983, Griewank and Walther 2008).** Let $f:\mathbb R^n\to\mathbb R$ be evaluated by a straight-line program of elementary operations, each with at most two arguments and each with known local partial derivatives. Then reverse mode computes all $n$ partial derivatives with a number of operations at most a constant $\omega$ times that of evaluating $f$, where $\omega$ does not depend on $n$; it needs memory proportional to the number of operations recorded.

*Proof sketch.* Index the program's values $v_1,\ldots,v_N$, with $v_{n+k}=\phi_k(v_{i_k},v_{j_k})$. The adjoint $\bar v_i=\partial f/\partial v_i$ satisfies $\bar v_i=\sum_{k:\thinspace i\in\lbrace i_k,j_k\rbrace}\bar v_{n+k}\thinspace\partial\phi_k/\partial v_i$, the paths-add rule. Process $k=N-n,\ldots,1$ in reverse order. At step $k$ the adjoint $\bar v_{n+k}$ is final, because every use of $v_{n+k}$ comes later in the program and has already been processed, so step $k$ adds at most two products into $\bar v_{i_k}$ and $\bar v_{j_k}$. If evaluating the local partials of $\phi_k$ costs at most $c$ times evaluating $\phi_k$ itself, which holds with a small $c$ for $+$, $\times$, $\sin$, $\exp$, $\tanh$ and the other elementary functions (often the partial reuses the forward value, as for $\exp$ and $\tanh$), then the reverse sweep costs at most $(c+4)$ times the forward cost per operation, and the bound follows by summing. Every intermediate value read in a local partial must be available during the reverse sweep, which is the memory requirement. $\square$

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

Two operations are allowed. To **advance** is to evaluate one forward step from one state to the next without yet computing its adjoint. Advances are what the cost counts, including those of the first forward sweep. Besides the $s$ slots, the computation always holds one working state, the one currently being advanced. To **reverse** step $i$ is to run its forward computation and its adjoint together, which needs $x_{i-1}$ in a slot. The forward evaluation inside a reverse is not counted, because every schedule must perform it exactly once. Reversal must go from the last step to the first, because each step's adjoint needs the adjoint flowing back from the step after it.

**A four-step example.** Take $L=4$. If memory is unlimited, the first forward sweep advances through $x_1,x_2,x_3$ and stores every state. That is 3 advances. Steps 4, 3, 2 and 1 are then reversed using the stored $x_3,x_2,x_1,x_0$. The cost is 3, the minimum for any schedule.

With a single slot, holding $x_0$, every reversal has to start again from $x_0$. Reversing step 4 needs the third state, which takes 3 advances. Step 3 needs the second, which takes 2 more, and step 2 needs the first, which takes 1. Step 1 uses the stored initial state directly. The cost is $3+2+1=6$, and in general $L(L-1)/2$ with one slot.

With two slots, the best schedule costs 4. The table lists its operations in order.

| Operation | States in the slots | Advances so far |
| --- | --- | ---: |
| Advance to $x_2$ and store it in the second slot | $x_0,x_2$ | 2 |
| Advance to $x_3$, held only while step 4 is reversed | $x_0,x_2$ | 3 |
| Reverse steps 4 and 3 using $x_3$ and the stored $x_2$; free the second slot | $x_0$ | 3 |
| Advance to $x_1$ and store it | $x_0,x_1$ | 4 |
| Reverse steps 2 and 1 using the stored $x_1,x_0$ | $x_0$ | 4 |

The schedule has a recursive shape. It first chooses a split point $m$ (here 2), advances to state $m$ and stores it. It then reverses the *tail*, the steps after the split, with one slot fewer, because the stored state occupies a slot. Finally it reverses the *head*, the steps up to the split, with all slots free again. So the minimal cost $T(L,s)$ satisfies

```math
T(L,s)=\min_{1\le m< L}\left[m+T(L-m,s-1)+T(m,s)\right],\qquad T(1,s)=0,\quad T(L,1)=\tfrac{L(L-1)}{2}.
```

For $L=4$ and $s=2$, the three split points give $1+T(3,1)+T(1,2)=1+3+0=4$, $2+T(2,1)+T(2,2)=2+1+1=4$ and $3+T(1,1)+T(3,2)=3+0+2=5$. The minimum is 4, as in the table. With three or more slots, the cost is 3, the same as unlimited memory. The theorem below solves this recursion in closed form.

**Theorem (Griewank 1992; verified by the laboratory below).** With $s$ slots and the constraint that no step is advanced more than $r$ times, the longest chain that can be reversed has length $\binom{s+r}{s}$. The minimal number of forward steps to reverse a chain of length $L$ with $s$ slots is

```math
T(L,s)=rL-\binom{s+r}{s+1},\qquad\text{where }\binom{s+r-1}{s}< L\le\binom{s+r}{s}.
```

*Derivation of the length bound.* Let $\ell(s,r)$ be the longest reversible chain. An optimal schedule first advances from $x_0$ to some $x_m$ and stores it. The tail $x_m\to x_L$ has not yet been advanced and must be reversed with the $s-1$ remaining slots, so its length is at most $\ell(s-1,r)$. Afterwards the head $x_0\to x_m$ is reversed with all $s$ slots again free, but each of its steps has already been advanced once, so its length is at most $\ell(s,r-1)$. Hence $\ell(s,r)=\ell(s-1,r)+\ell(s,r-1)$, with $\ell(1,r)=r+1$ (with only the base slot, step 1 of a chain of length $L$ is advanced $L-1$ times) and $\ell(s,0)=1$. Pascal's rule shows that $\binom{s+r}{s}$ satisfies the same recursion and boundary conditions. The cost formula solves the cost recursion $T(L,s)=\min_m[m+T(L-m,s-1)+T(m,s)]$ given in the four-step example. The laboratory checks this by computing the recursion directly. For $L=4$ and $s=2$: the smallest $r$ with $\binom{2+r}{2}\ge4$ is $r=2$, and $T=2\cdot4-\binom{4}{3}=4$, matching the table. $\square$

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
print('four-step chain, minimal advances for s = 1, 2, 3, 4:', [ad_reverse_cost(4, s) for s in (1, 2, 3, 4)])
for s in (2, 4, 8, 16):
    r = 0
    while comb(s + r, s) < 1000: r += 1
    print(f'  L=1000, s={s}: cost {ad_binomial_cost(1000, s)} forward steps '
          f'({ad_binomial_cost(1000, s)/1000:.2f} per step, repetition number {r})')
```

The dynamic programme over all split points agrees with the closed form on all 400 pairs with $L\le80$ and $s\le5$, and it reproduces the four-step example: 6, 4, 3 and 3 advances for one to four slots. For $L=1000$, two slots cost 28,820 forward steps (28.82 per step, each step advanced up to 44 times), four slots 7,998 (8.00 per step), eight slots 4,285 (4.29) and sixteen slots 2,860 (2.86).

### Non-differentiable points: what backpropagation actually computes

ReLU, max-pooling, absolute values, top-$`k`$ routing, sorting and clipping are not differentiable everywhere, and autograd returns some number at their kinks: PyTorch uses $\mathrm{ReLU}'(0)=0$. The question is what that number means.

Start with ReLU itself. Just to the left of zero its slope is 0, and just to the right its slope is 1. At zero the two sides disagree, so there is no single derivative. A natural repair is to keep both answers, together with every number between them. The generalized derivative at the kink is then a set, the interval from 0 to 1. At any smooth point both sides agree and the set shrinks to one number, the ordinary derivative. For the absolute value the slopes on the two sides are −1 and 1, so the set at zero runs from −1 to 1. The set contains 0, which signals that zero may be a minimum, and for the absolute value it is one.

The general definition does the same thing in many dimensions: collect the gradients found at nearby smooth points, take their limits, and fill in everything between them. "Everything between" means all weighted averages, which is the convex hull. For a locally Lipschitz $f$, Rademacher's theorem says $f$ is differentiable almost everywhere, and the **Clarke subdifferential** at $x$ is the convex hull of the limits of gradients taken at nearby points of differentiability,

```math
\partial^Cf(x)=\mathrm{conv}\big\lbrace\lim_k\nabla f(x_k):x_k\to x,\ f\text{ differentiable at }x_k\big\rbrace.
```

For $\mathrm{ReLU}$ at 0 it is $[0,1]$, so the choice 0 is a Clarke subgradient. Backpropagation, however, is not a Clarke-subgradient oracle for compositions, because the chain rule does not hold for Clarke subdifferentials. In plain terms, each step of the chain may use a valid slope and the product can still be invalid for the whole. The function $f(x)=\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)$ is the identity, so $\partial^Cf(0)=\lbrace1\rbrace$, yet backpropagation with $\mathrm{ReLU}'(0)=0$ returns $f'(0)=0$. Any choice $d\in[0,1]$ at the kink returns $2d$, which equals 1 only for $d=\tfrac12$, and a different program for the same function could need a different $d$.

Bolte and Pauwels (2021, [arXiv:1909.10300](https://arxiv.org/abs/1909.10300)) resolve this by a weaker object. The idea is to stop asking whether the value at one isolated point is right, and to ask whether the values add up correctly along a path. If you walk through the kink, the wrong slope is used for a single instant, which does not change the total change in the function. A **conservative field** for $f$ is a set-valued map $D$ with closed graph such that $f$ satisfies the chain rule along every absolutely continuous curve $\gamma$, $\tfrac{d}{dt}f(\gamma(t))=\langle v,\dot\gamma(t)\rangle$ for all $v\in D(\gamma(t))$ and almost every $t$. They prove, for functions built from definable (tame) Lipschitz pieces, which covers essentially every network in use, that backpropagation outputs belong to a conservative field, that conservative fields equal the gradient almost everywhere, and that stochastic gradient methods driven by backpropagation with mini-batches converge, under step-size and boundedness assumptions, to points where $0\in D(x)$. The practical reading is twofold. Spurious outputs such as the $0$ above occur only on a set of measure zero, so for real-valued inputs drawn from a continuous distribution they occur with probability zero. But such points can be critical for the oracle without being Clarke-critical, and floating point makes measure-zero sets reachable.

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

A solver-based layer returns a value satisfying an equation. A **fixed point** is a value $z^\ast$ for which applying a map $F$ changes nothing, so $z^\ast=F(z^\ast,\theta)$ with parameters $\theta$. You may find that value by trying $z_1=F(z_0,\theta)$, $z_2=F(z_1,\theta)$, and so on. Differentiating those recorded iterations gives the derivative of the finite calculation that the solver performed. Implicit differentiation asks how the exact solution changes when the parameters change. [Bai, Kolter and Koltun, *Deep Equilibrium Models*](https://proceedings.neurips.cc/paper/2019/hash/01386bd6d8e091c2ab4c7c7de644d37b-Abstract.html)

**The local existence condition.** Write $G(z,\theta)=0$ for the equation to solve, with $z\in\mathbb R^n$ and $\theta\in\mathbb R^p$. Suppose $G$ is continuously differentiable near a solution at $\theta_0$, and its $n$ by $n$ Jacobian with respect to $z$, denoted by $G_z$, is invertible there. The implicit function theorem then gives a unique differentiable branch $z^\ast(\theta)$ near that solution. The branch is local, so other solutions may exist farther away.

Change the parameters by a small vector $d\theta$, and let $dz^\ast$ be the first-order change in the solution. Since $G$ stays zero along this branch, its first-order change satisfies

```math
0=G_z\thinspace dz^\ast+G_\theta\thinspace d\theta.
```

Thus $dz^\ast=-G_z^{-1}G_\theta\thinspace d\theta$. For a fixed point take $G(z,\theta)=z-F(z,\theta)$. If $J$ is the Jacobian of $F$ with respect to $z$, and $B$ is its Jacobian with respect to $\theta$, the equation becomes $(I-J)dz^\ast=B\thinspace d\theta$. Its invertibility condition is that $J$ has no eigenvalue equal to one.

For a scalar loss $\mathcal L$ depending only on the solution, let $g=\nabla_z\mathcal L$. Its first-order change is $g^\top dz^\ast=g^\top(I-J)^{-1} B\thinspace d\theta$. Solve $(I-J)^\top u=g$ for the column $u$. This gives $u^\top=g^\top(I-J)^{-1}$ and hence $\nabla_\theta\mathcal L=B^\top u$. The backward pass needs only this linear solve and the product by $B^\top$. If the loss also depends directly on $\theta$, add its partial gradient with respect to $\theta$ with $z^\ast$ held fixed.

**A one-dimensional calculation.** If $F(z,\theta)=z/2+\theta$, moving the $z/2$ term to the left gives $z^\ast=2\theta$, so $dz^\ast/d\theta=2$. Take $\mathcal L=(z^\ast)^2/2$ at $\theta=3$. The solution is 6, the incoming derivative is $g=6$, and the adjoint solves $(1-1/2)u=6$, giving $u=12$. Since $B=1$, the parameter derivative is 12. Differentiating the explicit loss $2\theta^2$ gives the same answer.

In this example, starting the forward iteration from zero gives $dz_K/d\theta=\sum_{j=0}^{K-1}(1/2)^j$. Each step adds one contribution and multiplies the preceding contributions by $1/2$. For a nonlinear iteration, the analogous recurrence uses the Jacobian at each visited point, so those factors can differ between steps. Replacing them by the fixed-point Jacobian gives a local model. If $\lVert J\rVert_2<1$, the adjoint iteration $u_{k+1}=g+J^\top u_k$ converges because its error satisfies $u_{k+1}-u=J^\top(u_k-u)$. Invertibility alone does not ensure this particular iteration converges. Finally, a small forward residual and a small backward residual both matter. If $I-J$ is nearly singular, a small residual can still correspond to a substantial error in the solution or its gradient.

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

PCA layers, whitening, spectral normalisation, orthogonality constraints and losses on graph Laplacians differentiate through `eigh` or `svd`. Let $A=Q\Lambda Q^\top$ be symmetric with eigenvalues $\lambda_i$ and orthonormal eigenvectors $q_i$, and perturb it by a small symmetric matrix $dA$. Assume for now that the eigenvalues are distinct. Each eigenpair then changes smoothly, and differentiating $Aq_i=\lambda_iq_i$ with the product rule gives

```math
dA\thinspace q_i+A\thinspace dq_i=d\lambda_i\thinspace q_i+\lambda_i\thinspace dq_i.
```

Two facts about the eigenvectors simplify this. First, because $A$ is symmetric, $q_j^\top A=(Aq_j)^\top=\lambda_jq_j^\top$ for every $j$. Second, the eigenvectors keep unit length, so differentiating $q_i^\top q_i=1$ gives $2q_i^\top dq_i=0$. A unit vector can only rotate, so its change is perpendicular to it.

*The eigenvalue.* Multiply the differentiated equation on the left by $q_i^\top$. The terms are $q_i^\top dA\thinspace q_i$, then $q_i^\top A\thinspace dq_i=\lambda_iq_i^\top dq_i=0$, then $d\lambda_i\thinspace q_i^\top q_i=d\lambda_i$, then $\lambda_iq_i^\top dq_i=0$. What remains is $d\lambda_i=q_i^\top dA\thinspace q_i$.

*The eigenvector.* Multiply instead by $q_j^\top$ with $j\ne i$. The terms are $q_j^\top dA\thinspace q_i$, then $q_j^\top A\thinspace dq_i=\lambda_jq_j^\top dq_i$, then $d\lambda_i\thinspace q_j^\top q_i=0$ by orthogonality, then $\lambda_iq_j^\top dq_i$. So $q_j^\top dA\thinspace q_i+\lambda_jq_j^\top dq_i=\lambda_iq_j^\top dq_i$, that is,

```math
q_j^\top dq_i=\frac{q_j^\top dA\thinspace q_i}{\lambda_i-\lambda_j}.
```

This is the component of $dq_i$ along $q_j$. Its component along $q_i$ is zero, and the $q_j$ form a basis, so summing the components gives $dq_i$:

```math
d\lambda_i=q_i^\top dA\thinspace q_i,\qquad dq_i=\sum_{j\ne i}\frac{q_j^\top dA\thinspace q_i}{\lambda_i-\lambda_j}q_j.
```

**A $2\times2$ example.** Take $A=\mathrm{diag}(1+g,1)$, with eigenvalues $1+g$ and $1$, eigenvectors $e_1,e_2$ and gap $g>0$. Perturb it by $`dA=\varepsilon\begin{bmatrix}0&1\cr 1&0\end{bmatrix}`$. The formulas give $d\lambda_1=e_1^\top dA\thinspace e_1=0$ and $dq_1=\frac{e_2^\top dA\thinspace e_1}{(1+g)-1}e_2=\frac{\varepsilon}{g}e_2$. To first order, the top eigenvector rotates toward $e_2$ by the angle $\varepsilon/g$. The exact answer can be computed for comparison. The perturbed matrix $`\begin{bmatrix}1+g&\varepsilon\cr \varepsilon&1\end{bmatrix}`$ has eigenvectors rotated by the angle $\theta$ with $\tan2\theta=2\varepsilon/g$, and its eigenvalues are $1+\frac g2\pm\sqrt{(g/2)^2+\varepsilon^2}$. With a perturbation size of 0.01:

| Gap | Exact rotation | First-order prediction |
| ---: | ---: | ---: |
| 1 | 0.0100 | 0.0100 |
| 0.1 | 0.0987 | 0.1000 |
| 0.01 | 0.5536 | 1.0000 |

The table shows where the gap enters. A perturbation of fixed size rotates the eigenvector by an amount proportional to $1/g$. When the gap is large, the rotation is tiny and the derivative is an excellent guide. When the gap is no larger than the perturbation, the eigenvectors are nearly interchangeable. The exact rotation approaches $45^\circ$, about $0.785$ radians, and the first-order prediction overshoots it. At $g=0$ the two eigenvalues are equal, every unit vector in the plane is an eigenvector, and $q_1$ is not defined at all. The eigenvalues behave much better. Their first-order change is zero here, and the exact change, $\sqrt{(g/2)^2+\varepsilon^2}-g/2$, never exceeds $\varepsilon$ however small the gap.

```python
# The 2x2 example: exact rotation of the top eigenvector against the first-order prediction eps / gap.
import numpy as np
eps = 0.01
for gap in (1.0, 0.1, 0.01):
    w, V = np.linalg.eigh(np.array([[1 + gap, eps], [eps, 1.0]]))
    top = V[:, -1] * np.sign(V[0, -1])
    print(f"gap {gap:5}: exact rotation {np.arctan2(top[1], top[0]):.4f}, first order {eps / gap:.4f}, "
          f"top-eigenvalue change {w[-1] - (1 + gap):.2e}")
```

The eigenvalue derivative is always bounded by $\Vert dA\Vert_2$, in line with Weyl's inequality, which states $\lvert\lambda_i(A+E)-\lambda_i(A)\rvert\le\Vert E\Vert_2$ for symmetric matrices. The eigenvector derivative has the gap $\lambda_i-\lambda_j$ in its denominator, so a loss that depends on an individual eigenvector has a gradient of order $1/\mathrm{gap}$, infinite at a repeated eigenvalue, where the eigenvector is not even defined. This is the differential form of the Davis–Kahan bound. The reverse-mode rule built from it is $\bar A=Q\big(\mathrm{diag}(\bar\lambda)+F\circ(Q^\top\bar Q)\big)Q^\top$, symmetrised, with $F_{ij}=1/(\lambda_j-\lambda_i)$ for $i\ne j$ and $F_{ii}=0$; frameworks implement exactly this and therefore return huge or non-finite gradients near degeneracy. A loss that depends only on the invariant subspace of a cluster of eigenvalues, for instance through the projector $P=\sum_{i\in\mathcal C}q_iq_i^\top$, has the internal gaps cancel: its derivative involves only gaps between the cluster and the rest of the spectrum. The remedies used in practice follow: formulate the loss on projectors or subspaces when eigenvectors inside a cluster are not identifiable; regularise the gaps (Ionescu, Vantzos and Sminchisescu 2015 and later work truncate or Taylor-expand $F$); or avoid explicit eigendecomposition, as Newton–Schulz orthogonalisation does (Chapter 1).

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

**Q11 (depth). "Your model samples a discrete token, or takes an argmax, in the middle of the forward pass. How do you get gradients through it?"** There is no derivative: the output is piecewise constant in the logits. Three standard approaches exist. The score-function (REINFORCE) estimator uses $`\nabla_\theta\mathbb{E}_{x\sim p_\theta}[f(x)]=\mathbb{E}[f(x)\nabla_\theta\log p_\theta(x)]`$, which is unbiased for any $f$ but has high variance and needs a baseline (Chapter 29). Continuous relaxation replaces the sample by a Gumbel-softmax, $\mathrm{softmax}((z+g)/\tau)$ with Gumbel noise $g$, which is differentiable and becomes one-hot as $\tau\to0^+$, trading bias for variance. The straight-through estimator uses the hard sample in the forward pass and the gradient of a soft surrogate (or the identity) in the backward pass, implemented as `y_hard + y_soft - y_soft.detach()`. It is biased but works well in practice, for example in vector-quantized autoencoders (Chapter 22) and quantization-aware training (Chapter 45). For continuous distributions the reparameterization trick, $x=\mu+\sigma\epsilon$, is the low-variance option.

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

**Exercise 2.9 (a timed coding round, about 40 minutes).** A token classifier computes, for each token position $i$ (all sequences in the batch together), a hidden vector $h=\tanh(xW_1)$, logits $z=hW_2$ and a softmax over the classes. Sequences are padded to a common length, and a mask $m_i$ is 1 for real tokens and 0 for padding. The loss is the mean cross-entropy over real tokens, $L=\sum_im_i\ell_i/M$, where $M=\sum_im_i$. (a) Derive and implement the backward pass for both weight matrices with NumPy. (b) A colleague's implementation fails a gradient check with relative error 0.33. Every analytic gradient entry is exactly $2/3$ of the numerical one. What is the bug? (c) The team proposes averaging the loss over sequences instead: average the real-token losses within each sequence, then average those sequence means. How does that change the gradient?

*Solution.* (a) Work backwards one step at a time. For one token, the derivative of the cross-entropy with respect to its logits is the predicted probabilities minus the one-hot label. The loss weights token $i$ by $m_i/M$, so $\partial L/\partial z_i=m_i(p_i-e_y)/M$, where $y$ is that token's label. Padded tokens get zero gradient. Since $z=hW_2$, the gradient for $W_2$ sums $h_i^\top\thinspace\partial L/\partial z_i$ over all positions, and the gradient flowing to $h$ is $(\partial L/\partial z)W_2^\top$. The derivative of $\tanh$ is $1-h^2$, so the gradient at the pre-activation is that quantity times $1-h^2$, elementwise. The gradient for $W_1$ sums $x_i^\top$ times it. The code implements these four lines and checks them against central differences in float64.

(b) A constant ratio across *every* parameter points to a global scale error, not a local mistake in one layer. A wrong local derivative would make the ratio vary from entry to entry. The test batch has 2 sequences of length 3, so 6 positions, of which 4 are real tokens. $4/6=2/3$. The colleague divided by the number of positions instead of the number of real tokens. The forward pass used the correct denominator, so the gradient check caught the mismatch. A related bug, forgetting the mask in the numerator, would instead make the ratio vary, because the padded positions contribute arbitrary terms.

(c) Token averaging gives every real token the weight $1/M=1/4$. Sequence averaging gives each of the 2 sequences total weight 1/2, shared among its tokens. The first sequence has 3 real tokens, each weighted $1/6$. The second has 1, weighted $1/2$. The backward pass is identical except that a token's weight $1/M$ becomes $1/(B\thinspace n_b)$, where $n_b$ is the number of real tokens in its sequence. Neither choice is wrong, but they optimize different objectives. Sequence averaging up-weights tokens from short sequences. The choice must be stated, and kept consistent when comparing runs or accumulating gradients over micro-batches.

```python
import numpy as np
rng = np.random.default_rng(29)
B, T, D, H, V = 2, 3, 4, 5, 3                       # sequences, positions, input, hidden, classes
X = rng.normal(size=(B, T, D)); y = rng.integers(0, V, size=(B, T))
mask = np.array([[1, 1, 1], [1, 0, 0]], dtype=float)  # the second sequence has two padding positions
W1 = rng.normal(size=(D, H)) * 0.5; W2 = rng.normal(size=(H, V)) * 0.5

def forward(W1, W2):
    h = np.tanh(X @ W1); z = h @ W2
    z = z - z.max(-1, keepdims=True); p = np.exp(z) / np.exp(z).sum(-1, keepdims=True)
    nll = -np.log(np.take_along_axis(p, y[..., None], -1))[..., 0]
    return (mask * nll).sum() / mask.sum(), (h, p)

def backward(W1, W2, denominator):
    _, (h, p) = forward(W1, W2)
    dz = p.copy(); np.put_along_axis(dz, y[..., None], np.take_along_axis(p, y[..., None], -1) - 1, -1)
    dz *= mask[..., None] / denominator              # d loss / d logits
    dW2 = np.einsum('bth,btv->hv', h, dz)
    dh = dz @ W2.T; da = dh * (1 - h ** 2)
    dW1 = np.einsum('btd,bth->dh', X, da)
    return dW1, dW2

def numeric(W1, W2, eps=1e-6):
    g1, g2 = np.zeros_like(W1), np.zeros_like(W2)
    for W, g, which in ((W1, g1, 0), (W2, g2, 1)):
        for idx in np.ndindex(W.shape):
            Wp, Wm = W.copy(), W.copy(); Wp[idx] += eps; Wm[idx] -= eps
            args_p = (Wp, W2) if which == 0 else (W1, Wp); args_m = (Wm, W2) if which == 0 else (W1, Wm)
            g[idx] = (forward(*args_p)[0] - forward(*args_m)[0]) / (2 * eps)
    return g1, g2

n1, n2 = numeric(W1, W2)
for name, den in (("buggy: divide by all B*T positions", B * T), ("fixed: divide by the number of real tokens", mask.sum())):
    a1, a2 = backward(W1, W2, den)
    rel = max(np.abs(a1 - n1).max() / np.abs(n1).max(), np.abs(a2 - n2).max() / np.abs(n2).max())
    ratio = np.concatenate([(a1 / n1).ravel(), (a2 / n2).ravel()])
    print(f"{name}: max relative error {rel:.2e}; analytic / numeric ratio in [{ratio.min():.4f}, {ratio.max():.4f}]")
# Token mean versus sequence mean: how much weight does the lone real token of sequence 2 get?
print("weight of each real token: token mean", 1 / mask.sum(), "| sequence mean, seq 1:", 1 / (2 * 3), "seq 2:", 1 / (2 * 1))
```

**Exercise 2.10 (coding, common).** Extend the scalar engine idea to arrays: write the backward rule of the elementwise product `A * B` when the two shapes broadcast. What single test would you write first?

*Solution.* With incoming gradient `G`, return `unbroadcast(G * B, A.shape)` and `unbroadcast(G * A, B.shape)`. The first test is that each gradient has the same shape as its variable, for shape pairs such as `(4, 3)` with `(3,)`, `(4, 1)` and `()`. The second is a finite-difference check on the same pairs. If `A` and `B` are the same object, as in `x * x`, the two results must be *added* to the same gradient buffer, not assigned; otherwise the derivative comes out as `x` where it should be `2x`.

**Exercise 2.11 (debugging).** A NumPy language model trains, but slowly, and its embedding gradients fail a finite-difference check only on some batches. The output layer passes. What do you suspect?

*Solution.* A batch with a repeated token. If the code uses `grad_E[ids] += G`, only one occurrence of each repeated token contributes, so frequent tokens get gradients that are too small. The check passes on batches where all tokens are distinct, which explains why the failure is intermittent. Replace it with `np.add.at`, and add a test with a repeated token. If input embeddings and output weights are tied, both contributions must also be summed.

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
