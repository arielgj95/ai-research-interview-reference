# Optimization for machine learning

Suppose the loss for a model with one weight $w$ is $L(w)=w^2$. Starting at $w=1$, the derivative is 2. Gradient descent subtracts a positive multiple of that derivative. With step size $1/4$, the next weight is $1-2(1/4)=1/2$, and the loss drops from 1 to $1/4$. With step size $3/2$, the next weight is $1-2(3/2)=-2$, and the loss rises to 4. The derivative was correct in both cases. The second step went too far.

For a model with several weights, write $\theta$ for their column vector. Let $\ell_i(\theta)$ be the loss on training example $i$, and let $L(\theta)=\frac1N\sum_{i=1}^{N}\ell_i(\theta)$ be the average over $N$ examples. The gradient $g=\nabla L(\theta)$ lists the first derivatives, one per weight. The Hessian $H=\nabla^2 L(\theta)$ records how these first derivatives change when each weight changes. The step size is $\eta>0$. We first examine how curvature sets a workable step size and then consider what changes when the gradient is estimated from only part of the data.

## The local quadratic model

Let $\delta$ be a small change to the weights $\theta$. Start with the one-variable function $h(t)=L(\theta+t\delta)$, which measures loss as you travel in the direction $\delta$. Its first derivative at zero is $g^\top\delta$. Differentiate once more, holding $\delta$ fixed, to get $h''(0)=\delta^\top H\delta$. The second-order Taylor approximation of $h(1)$ gives

```math
L(\theta+\delta)\approx L(\theta)+g^\top\delta+\tfrac12\delta^\top H\delta .
```

At a **stationary point**, $g=0$. Take a unit eigenvector $v$ of the symmetric Hessian, so $Hv=\lambda v$. Along $\delta=t v$, the leading change is $\tfrac12 t^2 v^\top Hv=\tfrac12 t^2\lambda$. A positive $\lambda$ makes the loss rise in that direction, and a negative $\lambda$ makes it fall. If every eigenvalue is positive, the loss has a strict local minimum. If all are negative, it has a strict local maximum. If there are both signs, the point is a saddle because we can find both a rising and a falling direction nearby. A zero eigenvalue requires looking beyond the quadratic term in that direction. For instance, both $x^4$ and $-x^4$ have zero first and second derivatives at zero, yet one has a local minimum and the other a local maximum. These conclusions assume a twice continuously differentiable loss near the point. In large networks, small negative curvature also helps explain why an optimizer can move away from a saddle slowly even when that saddle is locally unstable.

### Gradient descent on a quadratic

Take $L(\theta)=\frac12(\theta-\theta^\ast)^\top H(\theta-\theta^\ast)$ with $H\succ0$. The update $\theta_{t+1}=\theta_t-\eta H(\theta_t-\theta^\ast)$ gives the error recursion $e_{t+1}=(I-\eta H)e_t$ for the error $e_t=\theta_t-\theta^\ast$. Because $H$ is symmetric, it has orthonormal eigenvectors $v_1,\ldots,v_d$ with $Hv_i=\lambda_iv_i$, and any error can be written as $e_t=\sum_ie_{t,i}v_i$, where $e_{t,i}=v_i^\top e_t$ is its coordinate along $v_i$. Applying $I-\eta H$ to $v_i$ returns $(1-\eta\lambda_i)v_i$, a multiple of the same vector. The coordinates therefore never mix, and each one evolves independently:

```math
e_{t+1,i}=(1-\eta\lambda_i)\thinspace e_{t,i},\qquad e_{t,i}=(1-\eta\lambda_i)^te_{0,i}.
```

Three regimes follow. If $0< \eta\lambda_i<1$, the coordinate decays monotonically. If $1< \eta\lambda_i<2$, it decays while flipping sign each step, the familiar oscillation across a valley. If $\eta\lambda_i>2$, $|1-\eta\lambda_i|>1$ and it diverges. Contraction in every direction therefore requires

```math
0< \eta< \frac{2}{\lambda_{\max}}.
```

A single sharp direction limits the step size for all directions.

**A two-weight example.** Let $L(x,y)=\tfrac12(x^2+10y^2)$. The gradient is $(x,10y)$, the Hessian is diagonal with eigenvalues 1 and 10, and the stability limit is $2/10=0.2$. Each step multiplies $x$ by $1-\eta$ and $y$ by $1-10\eta$. Start at $(1,1)$, where the loss is 5.5, and compare four step sizes.

| $\eta$ | Multiplier of $x$ | Multiplier of $y$ | $(x,y)$ after 10 steps | Loss after 10 steps |
|---|---|---|---|---|
| 0.05 | 0.95 | 0.5 | (0.599, 0.001) | 0.179 |
| 0.10 | 0.90 | 0 | (0.349, 0) | 0.061 |
| 0.19 | 0.81 | −0.9 | (0.122, 0.349) | 0.615 |
| 0.21 | 0.79 | −1.1 | (0.095, 2.594) | 33.6 |

The first row is too cautious: $y$ is solved but $x$ still has 60% of its error. In the second row the step $1/10$ removes $y$ in a single update. In the third row $x$ improves fastest, but $y$ changes sign at every step and shrinks slowly. In the last row $y$ grows by 10% per step, and it dominates the loss even though $x$ is still converging. Raising $\eta$ always helps the flat direction here, and the steep direction decides how far you may raise it.

### Conditioning determines the speed

Let $m=\lambda_{\min}>0$ and $M=\lambda_{\max}$ be the smallest and largest eigenvalues of $H$. For a fixed $\eta$, the worst per-step contraction factor over unit starting errors is
$\rho(\eta)=\max\lbrace|1-\eta m|,|1-\eta M|\rbrace$. The endpoints suffice because the absolute value of a linear function on $[m,M]$ reaches its maximum at an endpoint, and both endpoints are actual eigenvalues. For $0< \eta\le1/M$, both quantities inside the absolute values are nonnegative and their maximum is $1-\eta m$, which decreases with $\eta$. For $\eta\ge1/m$, both are nonpositive and their maximum magnitude is $\eta M-1$, which increases. In between, the maximum is the larger of the decreasing $1-\eta m$ and increasing $\eta M-1$. It is smallest where they meet. This gives

```math
\eta^\ast=\frac{2}{M+m},\qquad
\rho(\eta^\ast)=\frac{M-m}{M+m}=\frac{\kappa-1}{\kappa+1},\qquad \kappa=\frac Mm.
```

If $M=m$, the two bounds coincide and the resulting step reaches the minimizer in one update.

For $M>m$, the error norm after $t$ steps is at most $\rho^t$ times its starting value, by applying the contraction at each step. For a reduction by a factor $\epsilon\in(0,1)$, solve $\rho^t\le\epsilon$ to get $t\ge\log(1/\epsilon)/\log(1/\rho)$. For $L(x,y)=x^2+100y^2$, the eigenvalues are 2 and 200, so $\rho=99/101$ and reducing the worst-case error by a factor of ten takes 116 steps when rounded up. This is the cost of using one step size for directions with very different curvature.

In the two-weight example above, $m=1$, $M=10$ and $\kappa=10$, so the best fixed step is $2/11\approx0.182$ and the worst contraction factor is $9/11\approx0.818$. At that step the multipliers are $+9/11$ for $x$ and $-9/11$ for $y$: both directions shrink at the same speed.

```python
import numpy as np
p5n_h = np.array([1., 10.])
for p5n_eta, p5n_loss in [(.05, .179), (.10, .061), (.19, .615), (.21, 33.6)]:
    p5n_w = np.ones(2)
    for _ in range(10): p5n_w = p5n_w - p5n_eta * p5n_h * p5n_w
    p5n_val = .5 * p5n_h @ p5n_w**2
    assert abs(p5n_val / p5n_loss - 1) < .01
    print(f'eta {p5n_eta}: (x, y) after 10 steps {np.round(p5n_w, 3)}, loss {p5n_val:.3f}')
assert np.allclose(1 - 2/11 * p5n_h, [9/11, -9/11])
```

### Curvature changes during training

The Hessian is not constant. A learning rate stable early can become unstable later if training moves into a sharper region, and vice versa. For deep networks the top Hessian eigenvalue, the sharpness, typically rises early in training (progressive sharpening) until it reaches about $2/\eta$, and then hovers there while the loss continues to decrease non-monotonically over short horizons. Cohen et al. (2021) called this regime the edge of stability. The classical analysis would predict divergence once the sharpness exceeds $2/\eta$; instead the dynamics self-stabilize, apparently by moving toward flatter regions whenever the sharpness overshoots. The quadratic model is therefore a local guide, not a global description of deep-network training. Large learning rates can be useful partly because they prevent the iterate from settling in sharp regions.

## Convergence theory for convex and smooth problems

### Smoothness, convexity, and strong convexity

A differentiable function is **$\beta$-smooth** when its gradient changes at most $\beta$ times as fast as its input, measured by Euclidean length:
$\lVert\nabla L(y)-\nabla L(x)\rVert_2\le\beta\lVert y-x\rVert_2$.
If the function is twice continuously differentiable on the whole space, this means the Hessian has operator norm at most $\beta$, or every Hessian eigenvalue lies between $-\beta$ and $\beta$. One direction follows by applying the gradient bound to an arbitrarily short step along a unit vector. The reverse follows by integrating the Hessian times the displacement along the line segment. The upper eigenvalue bound by itself is sufficient for a quadratic upper bound on the loss, but without convexity it does not bound how sharply the gradient can change in negative-curvature directions.

Here is the upper bound directly from the gradient condition. Write $d=y-x$ and follow the segment $x+td$ for $0\le t\le1$. The derivative of the loss along this segment is $\nabla L(x+td)^\top d$. Integrate it and subtract the first-order prediction $\nabla L(x)^\top d$:

```math
L(y)-L(x)-\nabla L(x)^\top d
=\int_0^1\bigl(\nabla L(x+td)-\nabla L(x)\bigr)^\top d\,dt.
```

The dot product is at most the product of the lengths. The length of the gradient difference is at most $\beta t\lVert d\rVert_2$. Integrating that bound times $\lVert d\rVert_2$ gives $\tfrac12\beta\lVert d\rVert_2^2$. Therefore

```math
L(y)\le L(x)+\nabla L(x)^\top(y-x)+\frac\beta2\lVert y-x\rVert_2^2.
```

This inequality is called the descent lemma.

A function is **convex** when its value at any fraction $t$ of the way along a segment is at most the same weighted average of the endpoint values, for $0\le t\le1$. For a differentiable convex function, the graph stays above the tangent approximation at every point: $L(y)\ge L(x)+\nabla L(x)^\top(y-x)$. This follows by applying the segment inequality to $x+t(y-x)$, dividing by $t>0$, then letting $t$ decrease to zero. Conversely, if the tangent bound holds everywhere, apply it at the interior point to both endpoints and average with the two weights. The two linear terms cancel, giving the segment inequality. At a stationary point the tangent has zero slope, so the bound shows the point is a global minimizer.

A twice continuously differentiable function on the whole space is convex precisely when the Hessian is positive semidefinite everywhere, meaning $v^\top Hv\ge0$ for every direction $v$. Restriction to a line turns that quadratic form into a scalar second derivative. Nonnegative second derivatives make the slope nondecreasing along each line, which is exactly the one-dimensional convexity condition. **Strong convexity** with parameter $\mu>0$ means that $L(x)-\frac\mu2\lVert x\rVert_2^2$ is convex. Applying the tangent inequality to that function gives the stronger lower bound $L(y)\ge L(x)+\nabla L(x)^\top(y-x)+\tfrac\mu2\lVert y-x\rVert_2^2$. For a twice continuously differentiable function this is equivalent to all Hessian eigenvalues being at least $\mu$.

**One step of gradient descent decreases the loss.** Apply the descent lemma with $y=x-\eta\nabla L(x)$:

```math
L(x-\eta\nabla L)\le L(x)-\eta\Vert\nabla L\Vert^2+\frac{\beta\eta^2}{2}\Vert\nabla L\Vert^2=L(x)-\eta\Big(1-\frac{\beta\eta}{2}\Big)\Vert\nabla L\Vert^2.
```

With $\eta=1/\beta$ the decrease is at least $\frac{1}{2\beta}\Vert\nabla L\Vert^2$. Summing over $T$ steps for a function bounded below by $L^\ast$ gives

```math
\min_{t< T}\Vert\nabla L(x_t)\Vert^2\le\frac{2\beta\thinspace (L(x_0)-L^\ast)}{T},
```

so the gradient norm reaches $\epsilon$ within $O(1/\epsilon^2)$ iterations. This holds without convexity. It is the basic guarantee for nonconvex smooth optimization, a guarantee of approximate stationarity, not of a minimum.

**Rates.** With $\eta=1/\beta$, gradient descent achieves $L(x_T)-L^\ast\le\frac{\beta\Vert x_0-x^\ast\Vert^2}{2T}$ for convex smooth functions, and $L(x_T)-L^\ast\le(1-\mu/\beta)^T(L(x_0)-L^\ast)$ for strongly convex smooth ones, a linear (geometric) rate governed by $\kappa=\beta/\mu$. The section "Proofs behind the rates" below proves the first rate. The second takes three lines. Strong convexity says $L(y)\ge L(x)+\nabla L(x)^\top(y-x)+\frac\mu2\Vert y-x\Vert^2$ for every $y$. Minimize both sides over $y$: the left side becomes $L^\ast$, and the right side is smallest at $y=x-\nabla L(x)/\mu$, where it equals $L(x)-\frac1{2\mu}\Vert\nabla L(x)\Vert^2$. Rearranging gives the **Polyak-Łojasiewicz (PL) condition** $\frac12\Vert\nabla L\Vert^2\ge\mu(L-L^\ast)$: far above the minimum value, the gradient cannot be small. Insert it into the one-step decrease $\frac1{2\beta}\Vert\nabla L\Vert^2$ to get

```math
L(x_{t+1})-L^\ast\le L(x_t)-L^\ast-\frac{\mu}{\beta}\big(L(x_t)-L^\ast\big)=\Big(1-\frac\mu\beta\Big)\big(L(x_t)-L^\ast\big).
```

The argument used convexity only to obtain the PL condition, so any smooth function that satisfies PL has the same linear rate, convex or not. Wide overparameterized networks satisfy versions of it locally, one explanation for why their training loss goes to zero.

**Acceleration.** Nesterov's accelerated gradient attains $O(1/T^2)$ for convex smooth functions and a contraction of about $1-1/\sqrt\kappa$ per step for strongly convex ones, replacing $\kappa$ by $\sqrt\kappa$ in the iteration count. For $\kappa=10^4$, that is roughly 100 times fewer iterations. These rates are optimal among first-order methods for those function classes.

### Line search and step-size selection

Classical optimization chooses step sizes adaptively. Backtracking line search starts with a large $\eta$ and shrinks it until the Armijo condition $L(x-\eta g)\le L(x)-c\thinspace \eta\Vert g\Vert^2$ holds, which guarantees sufficient decrease without knowing $\beta$. For $L(w)=w^2$ at $w=1$ the gradient is 2. With $c=1/2$ the condition reads $L(1-2\eta)\le1-2\eta$. Trying $\eta=1$ lands at $w=-1$ with loss 1, which is not below $-1$, so the step is rejected. Halving to $\eta=1/2$ lands at $w=0$ with loss 0, which meets the bound 0, so the step is accepted. Deep learning rarely uses line searches, because each trial costs a forward pass on the minibatch and the noise of minibatch losses makes the test unreliable. Instead the step size follows a schedule, and adaptive methods rescale it per coordinate.

## Stochastic gradient descent

### The estimator and its noise

Full-batch gradient descent computes $\nabla L=\frac1N\sum_i\nabla\ell_i$ at each step, which is too expensive for large $N$. Stochastic gradient descent uses a minibatch $B_t$ of size $B$:

```math
g_t=\frac1B\sum_{i\in B_t}\nabla\ell_i(\theta_t),\qquad\theta_{t+1}=\theta_t-\eta g_t.
```

Fix the parameter value $\theta$ for the calculation. Write $a_i=\nabla\ell_i(\theta)$ for the gradient of example $i$, and $\bar a=N^{-1}\sum_i a_i$ for the full gradient. Define the population covariance using normalization by $N$,

```math
\Sigma=\frac1N\sum_{i=1}^N(a_i-\bar a)(a_i-\bar a)^\top.
```

If the minibatch draws are independent and uniform with replacement, each gradient has mean $\bar a$ and covariance $\Sigma$. In the mean of $B$ draws, covariances between different draws vanish, so the covariance of the batch mean is $B\Sigma/B^2=\Sigma/B$.

For a uniform batch without replacement, individual draw positions are still marginally uniform. The batch mean is therefore still unbiased at this fixed $\theta$. The draws are dependent now. Put $z_i=a_i-\bar a$, so $\sum_i z_i=0$. For two distinct positions, their ordered example indices $(I,J)$ are uniform over $N(N-1)$ ordered pairs with $I\ne J$. Hence, for $N>1$,

```math
\mathbb E[z_Iz_J^\top]
=\frac{\sum_{i\ne j}z_iz_j^\top}{N(N-1)}
=\frac{-\sum_i z_i z_i^\top}{N(N-1)}
=-\frac{\Sigma}{N-1}.
```

The middle step subtracts the diagonal terms from $(\sum_i z_i)(\sum_j z_j)^\top=0$. In the covariance of the batch mean, there are $B$ individual covariances and $B(B-1)$ ordered cross-covariances. This gives

```math
\mathop{\mathrm{Cov}}\nolimits (g)=\frac1{B^2}
\left(B\Sigma-B(B-1)\frac{\Sigma}{N-1}\right)
=\frac{\Sigma}{B}\frac{N-B}{N-1}.
```

With $B=1$ the result is $\Sigma$. With $B=N$ the gradient is exactly the full gradient, so the covariance is zero. If $N=1$ the full gradient is deterministic and the separate formula is unnecessary. The fixed-parameter calculation describes a fresh uniform batch. When an epoch uses one random permutation, conditional on the earlier batches, the next batch represents the remaining examples. Since the parameters also depend on those earlier batches, the fixed-parameter proof does not establish conditional unbiasedness of every reshuffled update.

If $\xi_t=g_t-\nabla L(\theta_t)$, the actual update is $\theta_{t+1}=\theta_t-\eta\nabla L(\theta_t)-\eta\xi_t$. For independent uniform sampling with replacement, the noise contribution has covariance $\eta^2\Sigma/B$ at fixed parameters. Larger step sizes amplify this term, and larger batches reduce it. Continuous-time approximations describe the noise differently because they also rescale the amount of time represented by one update.

### Stochastic gradients by hand

Fit $\hat y=wx$ to three examples $(x,y)$: $(1,1)$, $(1,3)$ and $(2,4)$. The loss on one example is $\ell_i(w)=\tfrac12(wx_i-y_i)^2$, with derivative $(wx_i-y_i)x_i$. At $w=0$ the three derivatives are $-1$, $-3$ and $-8$. Their mean, the full gradient, is $-4$.

A minibatch of two, drawn without replacement, is one of three equally likely pairs. The pair means are $-2$, $-4.5$ and $-5.5$. None of them equals $-4$, but their average does, which is what unbiased means. Their variance is $(2^2+0.5^2+1.5^2)/3=13/6\approx2.17$. The formula above gives the same number: $\Sigma=(3^2+1^2+4^2)/3=26/3$, and $\frac{26/3}{2}\cdot\frac{3-2}{3-1}=13/6$.

With $\eta=0.25$ the full-gradient step goes from $w=0$ to $w=1$, and the average loss falls from $13/3\approx4.33$ to $4/3\approx1.33$. A minibatch step would go to 0.5, 1.125 or 1.375 instead. Every one of these steps goes the right way, because the signal is large compared with the noise.

Now stand at the minimizer. The full gradient is zero where $w\sum x_i^2=\sum x_iy_i$, that is $6w=12$, so $w=2$. The three derivatives there are $1$, $-1$ and $0$. Their mean is zero but they are not zero individually, because no single $w$ fits both $(1,1)$ and $(1,3)$. A minibatch step from the exact minimizer therefore usually moves away from it. This is why SGD with a constant step does not settle, and why it would settle if every example could be fitted exactly.

```python
import numpy as np
from itertools import combinations
p5n_x, p5n_y = np.array([1., 1., 2.]), np.array([1., 3., 4.])
p5n_grads = lambda w: (w * p5n_x - p5n_y) * p5n_x
p5n_mean_loss = lambda w: .5 * np.mean((w * p5n_x - p5n_y)**2)
p5n_a = p5n_grads(0.)
p5n_pairs = np.array([p5n_a[list(c)].mean() for c in combinations(range(3), 2)])
assert np.allclose(p5n_a, [-1, -3, -8]) and np.allclose(p5n_pairs, [-2, -4.5, -5.5])
assert np.isclose(p5n_pairs.mean(), -4) and np.isclose(p5n_pairs.var(), 13/6)
assert np.isclose(p5n_a.var() / 2 * (3 - 2) / (3 - 1), 13/6)
assert np.allclose([p5n_mean_loss(0.), p5n_mean_loss(1.)], [13/3, 4/3])
assert np.allclose(p5n_grads(2.), [1, -1, 0])
print('SGD by hand: batch means', p5n_pairs, 'variance', p5n_pairs.var(), 'gradients at the minimizer', p5n_grads(2.))
```

Three words describe the bookkeeping. A **step** (or iteration) is one parameter update, a **minibatch** is the set of examples used for it, and an **epoch** is one pass over the training set. With $N$ examples and batch size $B$, an epoch has $\lceil N/B\rceil$ steps, or $\lfloor N/B\rfloor$ if the last incomplete batch is dropped.

### Convergence with noise

A constant step size can leave a noisy iterate fluctuating around the optimum. The scale of the fluctuation depends on what you measure. For example, take $L(w)=\lambda(w-w_\ast)^2/2$ with $\lambda>0$. Suppose each batch reports gradient $\lambda(w_t-w_\ast)+\xi_t$, with independent mean-zero noise $\xi_t$ of variance $\sigma^2/B$. The error $e_t=w_t-w_\ast$ then follows $e_{t+1}=(1-\eta\lambda)e_t-\eta\xi_t$. Squaring and taking expectations removes the cross term because the new noise is independent of the current error:

```math
\mathbb E[e_{t+1}^2]=(1-\eta\lambda)^2\mathbb E[e_t^2]+\eta^2\sigma^2/B.
```

If $0< \eta\lambda<2$, the coefficient of $\mathbb E[e_t^2]$ lies below one. Set the two expectations equal at the limiting value and solve. The limiting **mean squared** error is $\eta\sigma^2/[B\lambda(2-\eta\lambda)]$. For a small step, the root-mean-square error is therefore proportional to $\sqrt{\eta/B}$ at fixed curvature and noise variance. This calculation describes the long-run fluctuation of this quadratic example, and does not bound every individual iterate. Under persistent, nonvanishing gradient noise, convergence to the exact minimizer requires a decreasing step size, a growing batch, iterate averaging, or variance reduction. The Robbins-Monro conditions $\sum_t\eta_t=\infty$ (steps large enough to reach the optimum from anywhere) and $\sum_t\eta_t^2< \infty$ (noise eventually averaged out), together with suitable unbiasedness, bounded-variance, and regularity assumptions, give convergence; $\eta_t\propto1/t$ satisfies them, and the rate is $O(1/T)$ for strongly convex problems, compared with linear for full-batch gradient descent. In the interpolation regime, where a single parameter vector fits every training example exactly, the gradient noise vanishes at the optimum, and SGD with a constant step converges linearly. Variance-reduced methods (SVRG, SAGA) recover linear rates for finite sums by correcting each stochastic gradient with a stored full-gradient snapshot; they are rarely used for deep networks, where generalization rather than optimization error usually limits performance.

### Batch size, critical batch size, and scaling rules

Small batches give noisy gradients and many updates per epoch; their noise can help escape sharp regions, and they need little memory. Large batches give accurate gradients, better hardware utilization, and fewer synchronizations, but fewer updates per epoch and diminishing returns. If doubling the batch halves the gradient variance, it helps only while noise dominates the update; once the update is limited by curvature, a more accurate gradient does not allow a larger step. The critical batch size is roughly where this transition occurs. McCandlish et al. (2018) estimate it with the gradient noise scale

```math
B_{\text{noise}}\approx\frac{\mathrm{tr}(\Sigma)}{\Vert\nabla L\Vert^2},
```

the ratio of total gradient variance to squared gradient norm. Below it, doubling the batch nearly halves the number of steps; far above it, steps barely decrease and compute is wasted. The noise scale grows during training as the gradient signal shrinks, so larger batches become useful later, which motivates batch-size warmup in large language-model training.

**Where the formula comes from.** Write $G=\nabla L$ and suppose the loss is $\beta$-smooth. The squared length of a minibatch gradient has expectation $\mathbb E\Vert g\Vert^2=\Vert G\Vert^2+\mathrm{tr}(\Sigma)/B$: the signal plus the total variance. Put this into the descent lemma for the step $-\eta g$:

```math
\mathbb E[\text{decrease}]\ge\eta\Vert G\Vert^2-\frac{\beta\eta^2}2\Big(\Vert G\Vert^2+\frac{\mathrm{tr}(\Sigma)}B\Big)
=\Vert G\Vert^2\Big(\eta-\frac{\beta\eta^2}2\Big(1+\frac{B_{\text{noise}}}B\Big)\Big).
```

The right side is a parabola in $\eta$. It is largest at

```math
\eta^\ast=\frac1\beta\cdot\frac1{1+B_{\text{noise}}/B},\qquad
\text{guaranteed decrease}=\frac{\Vert G\Vert^2}{2\beta}\cdot\frac1{1+B_{\text{noise}}/B}.
```

In this model the number of steps for a given progress is proportional to $1+B_{\text{noise}}/B$, and the number of examples processed, steps times $B$, is proportional to $B+B_{\text{noise}}$. The table counts steps relative to the full-batch limit and examples relative to the small-batch limit.

| $B/B_{\text{noise}}$ | Relative steps | Relative examples |
|---|---|---|
| 1/4 | 5 | 1.25 |
| 1/2 | 3 | 1.5 |
| 1 | 2 | 2 |
| 2 | 1.5 | 3 |
| 4 | 1.25 | 5 |

Going from $1/4$ to $1/2$ cuts the steps by 40% for 20% more examples. Going from 2 to 4 cuts the steps by only 17% and uses 67% more examples. The best step also follows a familiar rule: when $B\ll B_{\text{noise}}$, $\eta^\ast\approx B/(\beta B_{\text{noise}})$, which is proportional to $B$, and when $B\gg B_{\text{noise}}$ it saturates at $1/\beta$. This is a one-step argument with a fixed gradient and curvature, so it explains the shape of the trade-off and does not predict exact step counts.

In the three-example fit, $\mathrm{tr}(\Sigma)/\Vert G\Vert^2=(26/3)/16\approx0.54$ at $w=0$, so even one example per step is a reasonable batch. At the minimizer $G=0$ while $\Sigma=2/3$, and the ratio is infinite: only larger batches or smaller steps give further progress.

Two heuristics relate the learning rate to the batch size. The linear scaling rule multiplies $\eta$ by $k$ when the batch is multiplied by $k$, keeping the expected update per example roughly constant (Goyal et al., 2017, trained ResNet-50 with batch 8,192 this way, using warmup). It fails beyond the critical batch size, and when $k\eta$ exceeds the curvature limit $2/\lambda_{\max}$. Square-root scaling, $\eta\propto\sqrt B$, keeps the noise amplitude per step constant and is often closer to optimal for adaptive optimizers.

The reason for the square root is Adam's normalization. When noise dominates, the root-mean-square of a gradient coordinate is about $\sigma/\sqrt B$, where $\sigma$ is the per-example standard deviation. Adam divides by it, so the useful part of a step is about $\eta G/(\sigma/\sqrt B)=\eta\sqrt B\thinspace G/\sigma$. A batch $k$ times larger should make the progress of $k$ old steps, which requires $\eta'\sqrt{kB}=k\eta\sqrt B$ and gives $\eta'=\sqrt k\thinspace\eta$. SGD has no such division, so the same requirement gives $\eta'=k\eta$, the linear rule. For a batch four times larger, start from $2\eta$ with Adam and $4\eta$ with SGD. Neither is a law; measure.

### Gradient accumulation

A **microbatch** is a piece of a larger batch processed separately to save memory. Keep the weights fixed while collecting all the microbatch gradients. For microbatch $k$, let $n_k$ be its number of contributing examples or tokens and let $g_k$ be the gradient of its **mean** loss. Its loss sum has gradient $n_k g_k$. Add these gradients and divide by the total count to recover the full-batch mean gradient:

```math
g=\frac{\sum_{k=1}^{K} n_k g_k}{\sum_{k=1}^{K}n_k}.
```

With equal counts this reduces to the average of the $g_k$. If one group contains 2 tokens and another contains 6, their mean gradients get weights $1/4$ and $3/4$, even if the two forward passes look the same size because of padding. Exact equivalence also requires the same per-item computation and draws of randomness. Batch normalization can change the computation when the batch is split, because it recomputes statistics on each group.

**Clip after forming the batch gradient.** Global norm clipping shortens a nonzero vector $g$ to length $c$ when its Euclidean length exceeds the threshold $c$. The multiplier is $\min(1,c/\lVert g\rVert_2)$, with the zero vector unchanged. As a scalar example, two equally weighted microbatches produce $+4$ and $-2$. Their average is $+1$, which already meets the threshold $c=2$. Clipping each microbatch first gives $+2$ and $-2$, for an average of zero. That changes the update.

The same definition settles clipping across parameter shards. A shard is a disjoint group of coordinates of the same gradient vector. If the two shard gradients are $(3)$ and $(4)$, the global squared norm is $3^2+4^2=25$. With $c=2$, both coordinates get the multiplier $2/5$, yielding $(1.2,1.6)$ of length 2. Clipping each shard independently would give $(2,2)$, which changes the direction and has length $2\sqrt2$. Sum squared norms across **disjoint** shards, take one square root, then apply one multiplier. If multiple workers hold the same coordinates, count each coordinate only once.

### Read a gradient history before changing the optimizer

Two workers compute the exact same average objective for $L(w)=w^2$. Both start at $w=1$. The first uses step size $\eta=0.25$ and gets $w=1-\eta(2)=0.5$. The next two values are $0.25$ and $0.125$. The second uses $\eta=0.75$ and gets $-0.5$, then $0.25$, then $-0.125$. Both shrink the absolute error at the same rate. The second crosses the optimum each time because its update multiplies $w$ by $1-2\eta=-0.5$. Replacing that step size with $1.1$ gives multiplier $-1.2$, so now the oscillation grows.

If only the minibatch losses are noisy, check the same candidate steps against a small fixed batch before blaming their fluctuations on overshoot. Keep the objective reduction fixed in that check. Switching from an average loss to a sum multiplies the gradient by the number of examples and can turn a stable step into an unstable one even though the optimizer settings have not changed.

## Momentum

### Heavy-ball momentum

Polyak's heavy-ball method keeps a velocity:

```math
v_{t}=\beta v_{t-1}+g_t,\qquad\theta_{t+1}=\theta_t-\eta v_t.
```

Some libraries use the variant $v_t=\beta v_{t-1}+(1-\beta)g_t$; the two differ by a factor $1/(1-\beta)$ in the effective learning rate, so hyperparameters do not transfer between conventions. PyTorch's `SGD(momentum=0.9)` uses the first form.

**Why it helps.** Expanding the recursion, $v_t=\sum_{k\ge0}\beta^kg_{t-k}$, an exponentially weighted sum of past gradients. Components that keep their sign accumulate: for a constant gradient $g$, $v_t\to g/(1-\beta)$, so the effective step is $\eta/(1-\beta)$, ten times larger for $\beta=0.9$. Components that alternate in sign, such as the oscillation across a narrow valley, partially cancel. Momentum is therefore a low-pass filter on the gradient sequence: it accelerates along consistent directions and damps oscillations. Numbers make the asymmetry visible. With $\beta=0.9$ and gradients $1,1,1,\ldots$, the velocity is $1$, $1.9$, $2.71$ and tends to $10$. With gradients $1,-1,1,\ldots$ it tends to an alternation between $+1/1.9$ and $-1/1.9$, about $0.53$ in magnitude. The same rule amplifies the consistent direction by 10 and halves the oscillating one, a ratio of 19. On a quadratic with optimally tuned $\eta$ and $\beta=\big(\frac{\sqrt\kappa-1}{\sqrt\kappa+1}\big)^2$, heavy ball contracts at rate $\frac{\sqrt\kappa-1}{\sqrt\kappa+1}$ per step, the accelerated rate. For general convex functions, heavy ball lacks that guarantee, and Nesterov's method provides it.

**Where the square root comes from.** On a quadratic, take one eigendirection with curvature $\lambda$ and error $e_t$. Since $\theta_t-\theta_{t-1}=-\eta v_{t-1}$, the two update lines combine into $e_{t+1}=e_t-\eta\lambda e_t+\beta(e_t-e_{t-1})$. Try a solution of the form $e_t=z^t$ and divide by $z^{t-1}$:

```math
z^2-(1+\beta-\eta\lambda)z+\beta=0.
```

The two roots multiply to $\beta$. If they are complex, they are conjugates of equal modulus, so each has modulus $\sqrt\beta$, whatever $\lambda$ is. That is the key fact: inside the complex regime every direction shrinks at the same rate $\sqrt\beta$, steep or flat. The roots are complex or equal when $(1+\beta-\eta\lambda)^2\le4\beta$, which rearranges to

```math
(1-\sqrt\beta)^2\le\eta\lambda\le(1+\sqrt\beta)^2.
```

All curvatures from $m$ to $M$ must fit in this window, and we want the smallest $\beta$ for which they do. Then $\eta m=(1-\sqrt\beta)^2$ and $\eta M=(1+\sqrt\beta)^2$. Divide the second by the first and take square roots to get $\sqrt\kappa=(1+\sqrt\beta)/(1-\sqrt\beta)$, so

```math
\sqrt\beta=\frac{\sqrt\kappa-1}{\sqrt\kappa+1},\qquad\eta=\frac4{(\sqrt M+\sqrt m)^2}.
```

For $\kappa=100$ this gives $\sqrt\beta=9/11$ and $\beta\approx0.669$. The error shrinks by $0.818$ per step, compared with $99/101\approx0.980$ for plain gradient descent. At the two ends of the window the roots coincide, which adds a factor growing linearly in $t$ but does not change the exponential rate.

```python
import numpy as np, cmath
p5n_v = p5n_u = 0.
for t in range(400): p5n_v, p5n_u = .9 * p5n_v + 1, .9 * p5n_u + (-1)**t
assert np.isclose(p5n_v, 10) and np.isclose(abs(p5n_u), 1/1.9)
p5n_m, p5n_M = 1., 100.
p5n_sb = (np.sqrt(p5n_M/p5n_m) - 1) / (np.sqrt(p5n_M/p5n_m) + 1)
p5n_step = 4 / (np.sqrt(p5n_M) + np.sqrt(p5n_m))**2
for lam in [1., 3., 10., 40., 100.]:                       # the same modulus for every curvature
    roots = np.roots([1, -(1 + p5n_sb**2 - p5n_step * lam), p5n_sb**2])
    assert np.allclose(np.abs(roots), 9/11, atol=1e-6)
print('Momentum: steady velocities', p5n_v, round(abs(p5n_u), 3), 'root modulus', round(p5n_sb, 4), 'beta', round(p5n_sb**2, 3))
```

**Nesterov momentum** evaluates the gradient at a look-ahead point:

```math
v_t=\beta v_{t-1}+\nabla L(\theta_t-\eta\beta v_{t-1}),\qquad\theta_{t+1}=\theta_t-\eta v_t.
```

The look-ahead gradient corrects the velocity before overshooting, which yields the optimal accelerated rate for smooth convex functions. In deep learning the practical difference from heavy ball is usually small.

**Exponential moving averages.** The recursion $m_t=\beta m_{t-1}+(1-\beta)x_t$ weights the observation from $k$ steps ago by $(1-\beta)\beta^k$; the weights sum to one, and their mean age is $\beta/(1-\beta)$, so the effective window is about $1/(1-\beta)$ steps: 10 for $\beta=0.9$, 100 for $0.99$, 1,000 for $0.999$.

## Adaptive methods

### AdaGrad and RMSProp

AdaGrad divides each coordinate's step by the root of its accumulated squared gradients, $\theta_{t+1,i}=\theta_{t,i}-\eta g_{t,i}/(\sqrt{\sum_{s\le t}g_{s,i}^2}+\epsilon)$. Rarely updated coordinates, such as embeddings of rare words, keep large steps, which suits sparse convex problems. The accumulator never forgets, so the step size shrinks monotonically and can stall training of nonconvex models. RMSProp replaces the sum with an exponential moving average,

```math
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\qquad\theta_{t+1}=\theta_t-\eta\frac{g_t}{\sqrt{v_t}+\epsilon},
```

with all operations elementwise. A coordinate with consistently large gradients receives a smaller effective step; one with small gradients receives a larger one.

### Adam

Adam combines a momentum-like first moment with an RMSProp second moment:

```math
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,
```

```math
\hat m_t=\frac{m_t}{1-\beta_1^t},\qquad\hat v_t=\frac{v_t}{1-\beta_2^t},\qquad\theta_{t+1}=\theta_t-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
```

Defaults are $\beta_1=0.9$, $\beta_2=0.999$ (often $0.95$ for large Transformers), and $\epsilon=10^{-8}$.

**Bias correction.** Both moments start at zero. With a constant gradient $g$, $m_1=(1-\beta_1)g$, too small by the factor $1-\beta_1$. In general $m_t=(1-\beta_1)\sum_{s=1}^t\beta_1^{t-s}g_s$, and if the $g_s$ have a common mean $\bar g$, $\mathbb{E}[m_t]=(1-\beta_1^t)\bar g$, because $(1-\beta_1)\sum_{s=1}^t\beta_1^{t-s}=1-\beta_1^t$. Dividing by $1-\beta_1^t$ removes the bias. The correction matters most for $v_t$: with $\beta_2=0.999$, $1-\beta_2^t$ is only about $0.1$ after 100 steps, so without correction $\sqrt{v_t}$ would be about three times too small and early steps about three times too large.

**Two steps by hand.** One weight receives the gradients $g_1=2$ and $g_2=1$. Use $\beta_1=0.9$, $\beta_2=0.999$ and ignore $\epsilon$.

At step 1, $m_1=0.1\cdot2=0.2$ and $v_1=0.001\cdot4=0.004$. The corrections divide by $0.1$ and $0.001$, giving $\hat m_1=2$ and $\hat v_1=4$. The step is $\eta\cdot2/\sqrt4=\eta$. The size of the gradient has cancelled: with corrections, Adam's first step is $\eta$ in every coordinate with a nonzero gradient, whether that gradient is 2 or 0.0002.

At step 2, $m_2=0.9\cdot0.2+0.1\cdot1=0.28$ and $v_2=0.999\cdot0.004+0.001\cdot1=0.004996$. The corrections divide by $1-0.81=0.19$ and $1-0.998001=0.001999$, giving $\hat m_2=1.474$ and $\hat v_2=2.499$. The step is $1.474/1.581\approx0.932$ times $\eta$.

Without any correction the first step would be $0.2/\sqrt{0.004}\approx3.16$ times $\eta$ and the second $0.28/\sqrt{0.004996}\approx3.96$ times $\eta$. The uncorrected $v$ is too small by a larger factor than $m$, so the early steps are too large.

```python
import numpy as np
p5n_m1 = p5n_v1 = 0.; p5n_out = []
for t, g in enumerate([2., 1.], 1):
    p5n_m1 = .9 * p5n_m1 + .1 * g; p5n_v1 = .999 * p5n_v1 + .001 * g * g
    p5n_out.append((p5n_m1/(1-.9**t) / np.sqrt(p5n_v1/(1-.999**t)), p5n_m1/np.sqrt(p5n_v1)))
assert np.allclose(p5n_out, [(1, 3.162), (.932, 3.961)], atol=1e-3)
print('Adam by hand, steps in units of eta (corrected, uncorrected):', np.round(p5n_out, 3).tolist())
```

**Adam as diagonal preconditioning.** The update is $-\eta D_t^{-1}\hat m_t$ with $D_t=\mathrm{diag}(\sqrt{\hat v_t}+\epsilon)$, a diagonal preconditioner. It is not an approximation of the inverse Hessian: $\hat v$ is the second moment of the gradient, which near a minimum is dominated by noise and relates to the empirical Fisher (Chapter 3), not to curvature; and it enters through a square root. The update has a characteristic size: when the gradient is consistent, $|\hat m_i/\sqrt{\hat v_i}|\approx1$, so each coordinate moves by about $\eta$ regardless of its gradient scale, close to sign descent. When the gradient is pure noise with mean zero, $|\hat m_i|\ll\sqrt{\hat v_i}$ and the step is small. Ignoring $\epsilon$, fixed positive rescaling of a coordinate's entire gradient history cancels between Adam's first moment and square-root second moment when states are initialized consistently. Time-varying scaling, negative scaling and parameter reparameterization are different statements.

**The role of $\epsilon$.** It prevents division by zero, and it also sets a floor below which the method behaves like SGD with step $\eta/\epsilon$: for coordinates with $\sqrt{\hat v_i}\ll\epsilon$, the update is $\eta\hat m_i/\epsilon$. Its value matters when gradients are small, as in large models trained in reduced precision, where values of $10^{-6}$ to $10^{-15}$ have been used.

**Why Adam suits Transformers.** Transformer gradients are heterogeneous: embeddings, layer norms, attention projections, and output layers have gradient scales differing by orders of magnitude, and attention logits can create sharp, poorly conditioned directions. Per-coordinate normalization equalizes progress across these blocks. Empirically, SGD with momentum trains Transformers poorly at comparable tuning effort, while it remains competitive, and sometimes better in generalization, for convolutional vision models.

**Convergence caveats.** The original Adam paper analysed convergence through regret bounds in online convex optimization; that analysis contained an error, and Reddi et al. (2018) constructed simple convex problems on which Adam fails to converge, because the effective learning rate $\eta/\sqrt{\hat v_t}$ can increase when large gradients become rare. AMSGrad fixes this by using the running maximum of $\hat v_t$. Later analyses give convergence to stationary points under various assumptions on $\beta_1$, $\beta_2$, and the step size. None of this is a guarantee for deep networks, where Adam's success is empirical.

**Memory.** Adam stores two state tensors per parameter. In mixed precision with fp32 states and an fp32 master copy, that is 12 bytes per parameter beyond the bf16 weights and gradients (Chapter 40), which is why optimizer state dominates the memory of large-model training and motivates ZeRO sharding (Chapter 41) and memory-light optimizers below.

### Weight decay versus L2 regularization: AdamW

Adding $\frac\lambda2\Vert\theta\Vert^2$ to the loss adds $\lambda\theta$ to the gradient. With plain SGD,

```math
\theta_{t+1}=\theta_t-\eta(\nabla L+\lambda\theta_t)=(1-\eta\lambda)\theta_t-\eta\nabla L,
```

so the L2 penalty is exactly multiplicative weight decay. With Adam, the penalty gradient $\lambda\theta$ passes through the adaptive normalization: it is added to $g_t$, enters both $m_t$ and $v_t$, and is divided by $\sqrt{\hat v_t}$. The shrinkage applied to each coordinate then depends on its gradient history, rather than being the uniform proportional decay the regularizer was meant to provide. AdamW (Loshchilov and Hutter, 2019) decouples the decay from the gradient-based update:

```math
\theta_{t+1}=\theta_t-\eta\Big(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}+\lambda\theta_t\Big),
```

where $\hat m$ and $\hat v$ are computed from the loss gradient alone. Every weight then decays at the same relative rate $\eta\lambda$ per step. For example, let two weights both equal 1 with $\lambda=0.1$, so that the penalty gradient is $0.1$ for each. Suppose the gradients are mostly noise, with root-mean-square 10 for the first weight and 0.5 for the second. Adam with L2 shrinks them by about $0.1/10=0.01$ and $0.1/0.5=0.2$ times $\eta$, a twentyfold difference that has nothing to do with the weights. AdamW shrinks both by $0.1\eta$. AdamW generalizes better than Adam with L2 in practice and is the default for Transformers, with $\lambda$ around 0.1 for pretraining. In PyTorch's `AdamW` the decay is multiplied by the current learning rate, so it follows the schedule.

**What to decay.** Biases, normalization gains, and often embeddings are usually excluded. Decaying a LayerNorm gain toward zero shrinks the normalized activations and fights the purpose of the layer. To see one effect of weight decay on normalized weights, suppose ideally that $L(c\theta)=L(\theta)$ for every $c>0$ and every $\theta\ne0$. Differentiate with respect to $c$ and set $c=1$. The right side is constant in $c$, so $\nabla L(\theta)^\top\theta=0$. The gradient points perpendicular to the weight vector. Next hold $c$ fixed and differentiate with respect to $\theta$. The chain rule gives $c\nabla L(c\theta)=\nabla L(\theta)$, so doubling the weight length halves the gradient at the same direction. If $\theta=r u$ with $r=\lVert\theta\rVert_2$ and $u$ unit length, an SGD step changes the direction by approximately $-\eta\nabla L(u)/r^2$ for a small step. One factor of $1/r$ comes from the smaller gradient, and the other divides the displacement by the original weight length. Under this model, decay can change how fast the direction learns even if rescaling the weights leaves the predictions fixed. A numerical constant inside a normalization denominator can break exact invariance, and adaptive optimizers need a separate update calculation (van Laarhoven, 2017; Li and Arora, 2020).

### Large-scale variants

LARS and LAMB rescale each layer's update by a trust ratio $\Vert\theta_l\Vert/\Vert u_l\Vert$, where $u_l$ is the raw SGD or Adam update, so that every layer changes by a similar fraction of its norm. This allowed BERT pretraining with batch sizes around 32,000 (You et al., 2020). Adafactor (Shazeer and Stern, 2018) stores the second moment of a matrix parameter as the outer product of row and column statistics, reducing that state from $mn$ to $m+n$ numbers, and often drops the first moment. Lion (Chen et al., 2023) updates with the sign of an interpolated momentum, storing a single state tensor; its updates have uniform magnitude, so it needs a smaller learning rate and larger weight decay than AdamW. Shampoo and SOAP precondition each matrix parameter with Kronecker factors (below). Muon (2024) orthogonalizes the momentum matrix of each 2D weight using a few Newton-Schulz iterations, producing updates whose singular values are all about one; it has been reported to train language models faster than AdamW at moderate scale. Optimizer comparisons are notoriously sensitive to tuning effort, so claims of superiority need matched tuning budgets (Chapter 4).

## Second-order and preconditioned methods

### Newton's method

Minimizing the quadratic model $g^\top\delta+\frac12\delta^\top H\delta$ by setting its gradient $g+H\delta$ to zero gives the Newton step

```math
\delta=-H^{-1}g.
```

In one dimension, $x_{t+1}=x_t-f'(x_t)/f''(x_t)$. Newton's method rescales each eigendirection by its curvature, so on a quadratic it converges in one step whatever $\kappa$ is, and near a nondegenerate minimum it converges quadratically (the number of correct digits roughly doubles per step). For $L(x,y)=x^2+100y^2$ at $(1,1)$, the gradient is $(2,200)$ and the Hessian is diagonal with entries 2 and 200, so the Newton step is $-(2/2,200/200)=(-1,-1)$ and lands on the minimum. Gradient descent needed 116 steps to reduce the error tenfold on this function. Its problems for deep learning are cost and nonconvexity. A model with $P=10^9$ parameters has a Hessian with $10^{18}$ entries, impossible to store, let alone invert at $O(P^3)$ cost. Where $H$ has negative eigenvalues, $-H^{-1}g$ moves uphill along those directions, toward saddles and maxima. For $L(x,y)=\tfrac12(x^2-y^2)$, the Newton step from $(1,1)$ is $-(1/1,-1/{-1})=(-1,-1)$: it lands exactly on the saddle at the origin, although the loss decreases without bound along $y$. Several modifications address this: damped Newton ($H+\lambda I$), trust regions, and saddle-free Newton (using $|H|$).

### Why Newton convergence is local and quadratic

For one-dimensional minimization, apply Newton's method to the root of $g(x)=f'(x)$. Let $`x_*`$ satisfy $`g(x_*)=0`$, suppose $g'(x)=f''(x)\ge m>0$ in the neighborhood of interest, and bound $|g''(x)|=|f'''(x)|\le L$ there. Taylor expansion between $x$ and $`x_*`$ gives

```math
0=g(x)-g'(x)e+\frac12g''(\xi)e^2,\qquad e=x-x_*.
```

Substitution into $x_{\mathrm{next}}=x-g(x)/g'(x)$ yields $|e_{\mathrm{next}}|\le L|e|^2/(2m)$. The constant multiplies the *squared current error*. This explains rapid convergence once iterates stay in a suitable neighborhood; it is not a global guarantee from arbitrary initialization. A singular Hessian, indefinite curvature, a step leaving the neighborhood, noisy gradients or an inaccurate inner solve can invalidate this argument. Damping and trust-region rules address different parts of that problem.

For a particularly transparent root problem, Newton applied to $1/x-a=0$ gives $x_{\mathrm{next}}=x(2-ax)$. The scaled inverse error obeys the exact identity $1-ax_{\mathrm{next}}=(1-ax)^2$. If its initial magnitude is below one, it contracts quadratically until rounding matters. Starting from zero remains zero, and a scaled error above one need not converge. This inverse iteration illustrates the need for scaling and a basin condition; the polar-factor iteration used by an optimizer such as Muon has a different target and must be analyzed separately.

```python
import math
p5_root_error = .2
for p5_root_iteration in range(3):
    p5_g = p5_root_error + .3*p5_root_error**2 + .2*p5_root_error**3
    p5_h = 1 + .6*p5_root_error + .6*p5_root_error**2
    p5_next_error = p5_root_error-p5_g/p5_h
    assert abs(p5_next_error) <= .42*p5_root_error**2 + 1e-16
    print('Local Newton error', p5_root_error, 'next error', p5_next_error)
    p5_root_error = p5_next_error
p5_inverse_a, p5_inverse_x = 7., .1
for p5_inverse_iteration in range(4):
    p5_before = 1-p5_inverse_a*p5_inverse_x
    p5_inverse_x *= 2-p5_inverse_a*p5_inverse_x
    assert math.isclose(1-p5_inverse_a*p5_inverse_x, p5_before**2, abs_tol=1e-14)
print('Newton local quadratic bound and inverse-error squaring: pass')
```


**Hessian-vector products** are cheap even when $H$ is not. $Hv=\nabla_\theta(\nabla_\theta L^\top v)$ costs about two gradient evaluations by autodiff (Chapter 2). Conjugate gradient uses only Hessian-vector products to solve $H\delta=-g$ approximately (Hessian-free optimization), and power iteration with Hessian-vector products estimates the sharpness $\lambda_{\max}$ for diagnostics: repeat $v\leftarrow Hv/\Vert Hv\Vert$, and $v^\top Hv$ converges to the top eigenvalue (for a PSD $H$, or to the eigenvalue of largest magnitude in general).

**Quasi-Newton methods** build a curvature model from gradient differences. Write $B_t$ for a Hessian approximation and $H_t$ for an inverse-Hessian approximation. Their secant conditions are different: $B_{t+1}s_t=y_t$ and $H_{t+1}y_t=s_t$, where $s_t=\theta_{t+1}-\theta_t$ and $y_t=g_{t+1}-g_t$. BFGS can update either representation. Its inverse update is

```math
H_{t+1}=(I-\rho_t s_ty_t^\top)H_t(I-\rho_t y_ts_t^\top)+\rho_t s_ts_t^\top,
\qquad \rho_t=(y_t^\top s_t)^{-1}.
```

Multiplying the expression by $y_t$ verifies $H_{t+1}y_t=s_t$: the right factor of the first term annihilates $y_t$, and the last term becomes $s_t$. With $H_t$ positive definite and $y_t^\top s_t>0$, the update remains positive definite. A suitable Wolfe line search supplies this curvature condition for a descent direction; noisy gradients can violate it, requiring a skipped or damped update. The step direction is $-H_tg_t$, not $-B_tg_t$. L-BFGS applies the inverse model through a two-loop recursion using only the last $m$ pairs $(s,y)$, costing $O(mP)$ memory instead of storing a dense $P\times P$ matrix. It is useful for deterministic, smooth, moderately sized problems such as logistic regression or fitting a small physics-informed network. Minibatch noise corrupts the gradient differences, which is why L-BFGS is rarely used for stochastic deep-network training.

### Gauss-Newton and the Fisher

For a loss $\ell(f_\theta(x),y)$ composed with a network output $f$, the Hessian splits as

```math
\nabla^2_\theta\ell=J^\top\nabla_f^2\ell\thinspace J+\sum_k\frac{\partial\ell}{\partial f_k}\nabla^2_\theta f_k,
```

where $J=\partial f/\partial\theta$. The first term, the generalized Gauss-Newton (GGN) matrix, is positive semidefinite whenever the loss is convex in the outputs, and it ignores the network's own curvature. For squared error and cross-entropy with softmax, the GGN equals the Fisher information of the model's predictive distribution. Because it is PSD, it gives well-behaved preconditioners.

### Natural gradient

The Euclidean gradient depends on how the model is parameterized: rescaling a parameter changes the steepest-descent direction although the model family is unchanged. Natural gradient measures step size by the change in the model's output distribution instead, choosing the direction that most decreases the loss among steps with fixed KL divergence. Let $p_\theta$ be the model's output distribution at parameters $\theta$, and let $\delta$ be a candidate parameter step. The KL divergence here is the expected log ratio $\mathbb E_{Y\sim p_\theta}[\log p_\theta(Y)-\log p_{\theta+\delta}(Y)]$, with the averaging distribution held fixed. Assume the distribution has fixed support, is twice differentiable in the parameters, and permits differentiation under the expectation. Expanding the second log term at $\delta=0$, the constant cancels and the linear term averages to zero. Indeed, the expected score $\nabla_\theta\log p_\theta(Y)$ is the derivative of the total mass one. The second derivative of that same total mass gives the identity $-\mathbb E[\nabla^2_\theta\log p_\theta(Y)]=\mathbb E[ss^\top]$, where $s=\nabla_\theta\log p_\theta(Y)$. The right side is the Fisher information matrix $F$. Thus the leading quadratic cost in distribution change is $\tfrac12\delta^\top F\delta$.

Let $g$ be the gradient of the loss and $\epsilon>0$ the allowed quadratic KL cost. When $F$ is positive definite and $g\ne0$, minimize the first-order loss change $g^\top\delta$ subject to $\tfrac12\delta^\top F\delta\le\epsilon$. The optimum is on the boundary because a small move along $-g$ improves any interior point. With positive multiplier $\lambda$, stationarity of $g^\top\delta+\lambda(\tfrac12\delta^\top F\delta-\epsilon)$ gives $g+\lambda F\delta=0$. Hence

```math
\delta=-\frac{F^{-1}g}{\lambda},\qquad
\lambda=\sqrt{\frac{g^\top F^{-1}g}{2\epsilon}}.
```

The multiplier follows by substituting the step into the active constraint. A singular Fisher needs a separate treatment, for example restricting the calculation to identified directions or using damping.

The result is invariant to smooth reparameterizations, to first order. TRPO and, approximately, PPO (Chapter 29) use this trust-region idea for policies. Adam's diagonal second moment resembles a diagonal empirical Fisher, but with a square root and a moving average; it is not natural gradient.

### K-FAC and Shampoo

For a linear layer $s=Wa$ with input activations $a$ and output gradients $\bar s$, the per-example gradient is $\bar s\thinspace a^\top$. K-FAC (Martens and Grosse, 2015) approximates the layer's Fisher block as a Kronecker product of two small covariance matrices,

```math
F_W\approx\mathbb{E}[aa^\top]\otimes\mathbb{E}[\bar s\bar s^\top]=A\otimes G,
```

so the preconditioned update is $G^{-1}\nabla_WL\thinspace A^{-1}$, by the Kronecker identities of Chapter 1, requiring inverses of $d_{\text{in}}\times d_{\text{in}}$ and $d_{\text{out}}\times d_{\text{out}}$ matrices instead of a $d_{\text{in}}d_{\text{out}}$-square one. Shampoo (Gupta et al., 2018) maintains $L_t=\sum_sG_sG_s^\top$ and $R_t=\sum_sG_s^\top G_s$ from the gradient matrices $G_s$ and updates with $L_t^{-1/4}G_tR_t^{-1/4}$. These methods reduce the number of steps but cost more per step and need careful numerics for the matrix roots; distributed implementations of Shampoo have won optimizer benchmarks (AlgoPerf, 2024).

## Constrained optimization and duality

Many ML problems carry constraints: SVM margins, probability simplices, norm balls, fairness constraints, and the KL trust regions above.

### Lagrangians and KKT conditions

For $\min_xf(x)$ subject to $g_i(x)\le0$ and $h_j(x)=0$, the Lagrangian is

```math
\mathcal{L}(x,\lambda,\nu)=f(x)+\sum_i\lambda_ig_i(x)+\sum_j\nu_jh_j(x),\qquad\lambda_i\ge0.
```

The dual function $d(\lambda,\nu)=\min_x\mathcal{L}(x,\lambda,\nu)$ is concave, and $d(\lambda,\nu)\le f(x)$ for every feasible $x$ (weak duality), because on feasible points the penalty terms are nonpositive. For convex problems satisfying a constraint qualification such as Slater's condition (a strictly feasible point exists), strong duality holds: the dual maximum equals the primal minimum. At an optimum of such a problem the Karush-Kuhn-Tucker conditions hold:

```math
\nabla f(x^\ast)+\sum_i\lambda_i^\ast\nabla g_i(x^\ast)+\sum_j\nu_j^\ast\nabla h_j(x^\ast)=0,\quad g_i(x^\ast)\le0,\quad h_j(x^\ast)=0,\quad\lambda_i^\ast\ge0,\quad\lambda_i^\ast g_i(x^\ast)=0.
```

The last condition, complementary slackness, says that a multiplier is zero unless its constraint is active. In an SVM it identifies the support vectors: only training points on or inside the margin have nonzero multipliers (Chapter 8).

**Example: one constraint, worked fully.** Minimize $f(x)=(x-3)^2$ subject to $x\le1$, that is $g(x)=x-1\le0$. The Lagrangian is $(x-3)^2+\lambda(x-1)$, and stationarity gives $2(x-3)+\lambda=0$. Complementary slackness leaves two cases. If $\lambda=0$, then $x=3$, which violates the constraint. So the constraint must be active: $x=1$ and $\lambda=4\ge0$. All conditions hold, and the minimum is $f(1)=4$.

The dual tells the same story. For fixed $\lambda$ the Lagrangian is smallest at $x=3-\lambda/2$, which gives $d(\lambda)=2\lambda-\lambda^2/4$. This is at most 4 for every $\lambda$ (weak duality), and equals 4 at $\lambda=4$ (strong duality). The multiplier also has a meaning: relax the constraint to $x\le1+s$ and the minimum becomes $(s-2)^2\approx4-4s$, so $\lambda$ is the rate at which the optimal value improves when the constraint is loosened. If the constraint were $x\le5$ instead, the unconstrained solution $x=3$ would be feasible and $\lambda=0$: loosening a constraint that does not bind is worth nothing.

**Example: maximum entropy.** Maximize $-\sum_ip_i\log p_i$ subject to $\sum_ip_i=1$ and $\sum_ip_if_i=c$. Setting the derivative of the Lagrangian with respect to $p_i$ to zero gives $-\log p_i-1+\nu+\mu f_i=0$, so $p_i\propto e^{\mu f_i}$: the maximum-entropy distribution under a moment constraint is a softmax (an exponential family), with the multiplier $\mu$ acting as an inverse temperature.

**Example: entropy-regularized policy improvement.** Maximizing $`\mathbb{E}_\pi[r]-\beta D_{\mathrm{KL}}(\pi\Vert\pi_{\text{ref}})`$ over distributions $\pi$ gives $\pi^\ast\propto\pi_{\text{ref}}e^{r/\beta}$ by the same computation; this closed form underlies DPO (Chapter 36).

### Projected and proximal gradient methods

For a constraint $x\in C$ with an easy projection $\Pi_C$, projected gradient descent iterates $x\leftarrow\Pi_C(x-\eta\nabla f(x))$. Projection onto a Euclidean ball rescales, onto a box clips, and onto the probability simplex sorts and thresholds.

For an objective $f(x)+h(x)$ with $f$ smooth and $h$ convex but nonsmooth, such as the lasso penalty $h=\lambda\Vert x\Vert_1$, the proximal gradient method iterates

```math
x\leftarrow\mathrm{prox}_{\eta h}\big(x-\eta\nabla f(x)\big),\qquad\mathrm{prox}_{\eta h}(z)=\arg\min_x\Big(h(x)+\frac{1}{2\eta}\Vert x-z\Vert^2\Big).
```

For $h=\lambda\Vert\cdot\Vert_1$, the proximal operator is soft thresholding, $\mathrm{sign}(z_i)\max(|z_i|-\eta\lambda,0)$, which sets small coordinates exactly to zero. This is ISTA, and with Nesterov acceleration FISTA; Chapter 7 derives soft thresholding for the lasso. Coordinate descent, which minimizes over one coordinate at a time exactly, is the method of choice for the lasso and elastic net in practice (glmnet).

### Splitting a problem: ADMM

Some objectives are a sum of two parts that are each easy to minimize alone but hard together. The **alternating direction method of multipliers** (ADMM) gives each part its own copy of the variable and forces the copies to agree. Write the problem as minimizing $f(x)+h(z)$ subject to $x=z$. With a penalty weight $\rho>0$ and a running correction $u$ that starts at zero, repeat three steps:

```math
x\leftarrow\arg\min_xf(x)+\tfrac\rho2\Vert x-z+u\Vert^2,\qquad z\leftarrow\arg\min_zh(z)+\tfrac\rho2\Vert x+u-z\Vert^2,\qquad u\leftarrow u+x-z.
```

The first step uses only $f$ and the second only $h$; the second is the proximal operator defined above. The third adds up the disagreement. When the method converges, $\rho u$ settles at a Lagrange multiplier of the constraint. The conditions for that come after the example. Without $u$ this would be a plain quadratic penalty, and the copies would agree exactly only as $\rho\to\infty$.

**One number by hand.** Minimize $\frac12(x-3)^2+|z|$ with $x=z$ and $\rho=1$. The first step is $x=(3+z-u)/2$, and the second is soft thresholding of $x+u$ by 1. From $z=u=0$, the first round gives $x=1.5$, $z=0.5$, $u=1$. The second gives $x=1.25$, $z=1.25$, $u=1$. After that the two copies stay equal, and their distance to 2 halves each round: 1.625, 1.8125, and so on. The answer agrees with soft thresholding 3 by 1. The correction $u=1$ is the slope of the absolute value at the solution.

A standard guarantee needs two conditions (Boyd et al., 2011, section 3.2). First, both functions are convex, closed and proper, which means that they have no missing boundary values, are finite somewhere and never equal minus infinity. Second, the problem has a solution together with a multiplier for which strong duality holds. Then, for every fixed $\rho>0$, the disagreement goes to zero, the objective approaches its optimum and $\rho u$ converges to an optimal multiplier. In the example both functions are convex and finite everywhere, so the conditions hold. If the constraint can never be met, no multiplier exists and $u$ keeps growing. A badly chosen $\rho$ makes convergence slow. It is useful when data sit on several machines: each machine solves its own $x$ step, and the $z$ step averages the results. For the lasso it factorizes one matrix once and reuses it. For neural networks there is no such guarantee, and stochastic gradients are the default.

## Learning-rate schedules

### Warmup

A typical Transformer schedule increases the learning rate linearly from near zero over the first few hundred to few thousand steps. Several mechanisms make warmup useful. At initialization, curvature and gradient scales are poorly matched to a large step; early updates can push the model into sharp regions or cause attention-logit growth and loss spikes. Adam's second-moment estimate is based on few samples early on, even after bias correction, so its normalization is unreliable (RAdam was designed to rectify this variance). Post-norm Transformers in particular have large gradients near the output at initialization. Warmup lets the sharpness adapt to the learning rate. Too short a warmup causes early instability; too long wastes compute at small steps. When training resumes from a checkpoint without its optimizer state, a short re-warmup is needed because $v_t$ restarts at zero.

### Decay

Near an optimum, the noise in a constant-learning-rate update prevents settling. Decaying the learning rate reduces the noise level and lets the iterate descend into the basin, which is why loss curves drop sharply during the decay phase. Cosine decay, $\eta_t=\eta_{\min}+\frac12(\eta_{\max}-\eta_{\min})(1+\cos(\pi t/T))$, and linear decay to a small value are the common choices and perform similarly when tuned. The inverse-square-root schedule of the original Transformer, $\eta_t\propto\min(t^{-1/2},t\cdot t_w^{-3/2})$, decays forever and never fully anneals. Step decay (dividing by 10 at fixed epochs) is traditional for ResNets.

A cosine schedule is tied to its horizon $T$: stopping early leaves the model under-annealed, and extending training requires a new schedule. Warmup-stable-decay (WSD, or trapezoidal) schedules hold a constant learning rate after warmup and decay only at the end, over roughly 10 to 20% of training. Intermediate checkpoints from the stable phase can be annealed quickly to produce evaluable models at any compute budget, which is convenient for scaling-law studies and continued pretraining. Continued pretraining from an annealed checkpoint needs a re-warmup to a moderate learning rate; jumping back to the peak can erase much of what was learned.

### Warm restarts, the range test and weight averaging

**Warm restarts** (SGDR; Loshchilov and Hutter, 2017) run several cosine decays in a row and jump back to the peak rate at the start of each. With a first cycle of 10 epochs and each cycle twice as long as the last, restarts fall at epochs 10, 30 and 70. The model is well annealed at the end of every cycle, so there is a usable checkpoint at each of those points, and averaging the predictions of these checkpoints gives a cheap ensemble. The loss rises after each restart, so never compare a model just after a restart with one at the end of a cycle.

**The learning-rate range test** (Smith, 2017) finds a sensible scale for the peak rate in one short run. Start from a tiny rate, multiply it by a constant after every step, and plot the loss against the rate. The loss is flat at first, then falls, then rises sharply when the rate becomes unstable. Choose a rate several times below that rise. Going from $10^{-6}$ to 1 in 300 steps means multiplying by $10^{6/300}\approx1.047$ each step. On a quadratic with curvature 10, gradient descent is unstable above $2/10=0.2$, and the loss in the test starts to rise just past that rate. The test sees only the first few hundred steps and depends on batch size and optimizer, so it narrows a search and does not replace one. Chapter 55 covers random and Bayesian search.

**An exponential moving average of the weights** (EMA) keeps a second copy, updated after each step by $\bar\theta\leftarrow\beta\bar\theta+(1-\beta)\theta$. Training uses $\theta$; evaluation uses $\bar\theta$. The reason is noise. Near a minimum the weights bounce around it, and averaging cancels part of the bounce. If the deviations were independent from step to step, the average would have $(1-\beta)/(1+\beta)$ of their variance: about 5% for $\beta=0.9$ and 0.05% for $\beta=0.999$. Real deviations are correlated, so the gain is smaller. The average also lags, by roughly $1/(1-\beta)$ steps, so a large $\beta$ is harmful while the weights are still moving quickly.

The common bug is a large $\beta$ in a short run. After 1,000 steps with $\beta=0.9999$, the initial random weights still have weight $0.9999^{1000}\approx0.90$, and the averaged model looks broken. A remedy is to start with a small $\beta$ and raise it over time. BatchNorm statistics must be averaged too, or recomputed for the averaged weights. Diffusion models (Chapter 24) and self-supervised teachers (Chapter 58) rely on weight averaging.

```python
import numpy as np
s5_z = s5_u = 0.; s5_xs = []
for _ in range(40):                                                 # scalar ADMM with rho = 1
    s5_x = (3 + s5_z - s5_u) / 2
    s5_z = np.sign(s5_x + s5_u) * max(abs(s5_x + s5_u) - 1, 0); s5_u += s5_x - s5_z; s5_xs.append(s5_x)
assert np.allclose(s5_xs[:4], [1.5, 1.25, 1.625, 1.8125]) and np.isclose(s5_z, 2) and np.isclose(s5_u, 1)
s5_w, s5_lr, s5_loss = 1., 1e-6, []                                 # range test on 5 w^2, curvature 10
for _ in range(300):
    s5_loss.append((s5_lr, 5 * s5_w**2)); s5_w -= s5_lr * 10 * s5_w; s5_lr *= 10 ** (6 / 300)
s5_low = min(range(300), key=lambda i: s5_loss[i][1]); print(f"range test: loss is lowest at rate {s5_loss[s5_low][0]:.3f}; stability limit 0.2")
s5_rng = np.random.default_rng(5)
for s5_b in (0.9, 0.99):                                            # EMA of independent noise
    s5_avg = np.zeros(20000)
    for _ in range(int(12 / (1 - s5_b))): s5_avg = s5_b * s5_avg + (1 - s5_b) * s5_rng.normal(size=20000)
    print(f"beta {s5_b}: variance of the average {s5_avg.var():.5f}, theory {(1 - s5_b) / (1 + s5_b):.5f}")
print(f"weight of the initial value after 1,000 steps at beta 0.9999: {0.9999**1000:.3f}")
```

### Hyperparameter transfer across scale

The optimal learning rate generally changes with model width. Under standard parameterization the optimal Adam learning rate shrinks as width grows, so tuning on small models does not transfer. The maximal update parameterization ($\mu\mathrm{P}$; Yang et al., 2021) rescales initializations and per-layer learning rates with width so that the update of every layer's output stays of order one; under $\mu\mathrm{P}$ the optimal learning rate is approximately width-independent, and hyperparameters tuned on a small proxy model transfer to a large one. Depth requires additional residual-branch scaling. In practice, large training runs tune key hyperparameters on small proxies with such parameterizations, or fit power laws of the optimum against scale.

## Deep-network geometry and implicit regularization

**Flat and sharp directions.** Empirical Hessians of trained networks have a few large outlier eigenvalues, often about as many as there are classes, and a bulk of near-zero eigenvalues. Flat directions arise from overparameterization (many parameter vectors implement the same function), symmetries (permuting hidden units; rescaling consecutive ReLU layers by $c$ and $1/c$; scale invariance of weights followed by normalization), and saturated or dead units.

**Sharpness and generalization.** Small-batch SGD tends to find flatter minima than large-batch training, and flatter minima often generalize better (Keskar et al., 2017). The relation is not invariant: rescaling symmetries can make a minimum arbitrarily sharp in parameter space without changing the function (Dinh et al., 2017), so "flatness" is meaningful only within a fixed parameterization or after normalizing for such symmetries. Sharpness-aware minimization (SAM) minimizes the worst-case loss in a small neighbourhood, $\min_\theta\max_{\Vert\epsilon\Vert\le\rho}L(\theta+\epsilon)$, approximated by one gradient-ascent step followed by a descent step; it often improves generalization at twice the cost per step.

**Implicit bias.** When many zero-loss solutions exist, the optimizer chooses among them. Gradient descent on underdetermined least squares from zero converges to the minimum-norm solution (Chapter 1). On separable logistic regression, gradient descent converges in direction to the maximum-margin separator, slowly, at a rate logarithmic in the number of steps (Soudry et al., 2018). For deep networks the implicit bias is less completely understood; noise, learning rate, architecture, and normalization all contribute. Chapter 12 develops implicit bias, double descent, and scaling laws.

**Why nonconvexity is not fatal.** Overparameterized networks have many global minima connected by low-loss paths (mode connectivity), most critical points with high loss are saddles, and wide networks behave near initialization like linear models in their parameters (the neural tangent kernel regime), where gradient descent provably reaches zero training loss. None of these results fully explains feature learning in practical networks, but together they make the empirical success of first-order methods less mysterious.

## Precision and optimization

Bfloat16 stores seven fraction bits and uses an implicit leading one for normal numbers. For positive weights between $2^k$ and $2^{k+1}$, the spacing between successive values is $2^{k-7}$. In the interior of that interval, an update with magnitude less than half that spacing rounds back to the old value when using round-to-nearest. At the endpoints the spacing can differ depending on the direction of the update.

Take a stored weight $w=0.03125=2^{-5}$. The next larger bfloat16 value is one span of $2^{-12}$ away, about $0.000244$. An upward update of $0.0001$ is less than half that span and disappears. Just below this same endpoint the spacing is $2^{-13}$, so a downward update of the same magnitude can move the stored weight. A rule based only on approximate relative precision cannot predict both outcomes.

Keeping a higher-precision copy of the weights allows small changes to accumulate there. A low-precision forward pass can then use a rounded copy that changes when the accumulated difference becomes large enough. This is separate from loss scaling, which moves the intermediate gradients away from widths where they would round to zero. Stochastic rounding offers another approach. For an exact result $x$ between two representable values $a\le x\le b$, choose $b$ with probability $(x-a)/(b-a)$ and choose $a$ otherwise. The expected rounded result is $a+(b-a)(x-a)/(b-a)=x$. Individual updates remain noisy even though their mean is preserved.

## Diagnosing unstable training

Separate three classes of problem: optimization instability (the update is too large for the local curvature), numerical failure (overflow, underflow, NaN), and data or implementation bugs. Then check the most likely causes in order.

**The loss oscillates violently.** The learning rate is too high for the current sharpness, warmup is too short, or the batch is too small. Lower the peak learning rate, lengthen warmup, or increase the batch.

**The loss decreases and then explodes.** Look for gradient-norm spikes preceding the explosion, attention-logit growth (the maximum of $QK^\top/\sqrt{d}$ rising steadily), output-logit growth, a corrupted data batch, or an fp16 overflow. Remedies include gradient clipping, QK-layernorm or logit soft-capping, z-loss on the output log-normalizer (adding $10^{-4}\log^2Z$ to the loss), lowering $\beta_2$ so the second moment adapts faster, skipping bad batches, and restarting from an earlier checkpoint with the offending data skipped.

**Gradient-norm spikes without NaN.** An early warning. A spike also inflates Adam's $v_t$ for that coordinate, damping its updates for roughly $1/(1-\beta_2)$ steps afterward; conversely, when gradients suddenly grow after a quiet period, a stale small $v_t$ produces a much larger step than usual: with $\beta_1=0.9$ and $\beta_2=0.999$, one isolated gradient after a long quiet period moves the weight by about 3 times $\eta$ at once and about 32 times $\eta$ in total, because the momentum it leaves behind keeps acting (Exercise 5.13). Log the gradient norm, the update-to-weight ratio $\Vert\Delta W_l\Vert/\Vert W_l\Vert$ per layer (typically around $10^{-3}$ per step), activation and logit statistics, and the loss per data source.

**Adam state matters.** Resetting or not loading optimizer state on resume changes the trajectory materially; checkpoint and restore $m$, $v$, the step count used for bias correction, the scheduler, and the data-loader position. Fine-tuning normally starts with fresh optimizer state and a small learning rate with short warmup; a large learning rate can quickly erase pretrained features (catastrophic forgetting), which is why linear probing followed by fine-tuning, discriminative per-layer learning rates, or low-rank adapters are used.

**Mixed data.** Gradients from different domains or tasks can conflict, $\nabla L_A^\top\nabla L_B<0$, so a step improving one hurts the other. Per-domain loss and gradient-norm tracking reveal whether one source dominates; data mixture weights, gradient projection methods (PCGrad), and per-task normalization address it. Batches with different numbers of valid tokens must be normalized by the global token count (Chapter 2).

Chapter 43 extends this into a full procedure for large distributed runs, including NaN isolation and data-dependent spikes.

## Optimizers beyond Adam, and optimization without gradients

Interviews at labs that train large models increasingly ask about optimizers other than Adam, why they save memory or tokens, and what geometry they assume. Black-box settings, such as tuning a simulator or optimizing a non-differentiable reward, raise the opposite question: what to do when no gradient is available. This section derives the key properties of zeroth-order estimators, Lion, Adafactor and Muon, and of constrained first-order methods.

### Zeroth-order gradient estimates and their factor of $d$

When only function values are available, a two-point estimator samples a direction $u\sim\mathcal N(0,I_d)$ and sets

```math
\hat g=\frac{f(x+\mu u)-f(x-\mu u)}{2\mu}\thinspace u.
```

For small $\mu$ its expectation is the gradient of the Gaussian-smoothed function $f_\mu(x)=\mathbb E[f(x+\mu u)]$, which approaches $\nabla f$. Its variance is the problem. For a linear function $f(x)=a^\top x$, the estimator is $(a^\top u)u$, whose mean is $a$ and whose second moment is

```math
\mathbb E\Vert\hat g\Vert^2=\mathbb E\big[(a^\top u)^2\Vert u\Vert^2\big]=(d+2)\Vert a\Vert^2.
```

The estimate is about $d$ times noisier than the true gradient, so zeroth-order methods need roughly $d$ times more iterations than gradient descent to reach the same accuracy (Nesterov and Spokoiny, 2017). For a model with a million parameters this is prohibitive, which is why backpropagation dominates. Zeroth-order methods remain the right tool when $d$ is small, when the objective is non-differentiable or noisy (a simulator, a hardware measurement, a game score), or when memory forbids storing activations. Averaging over many directions, using antithetic pairs as above, and restricting the search to a low-dimensional subspace all reduce variance.

Evolution strategies (Salimans et al., 2017) are the same Gaussian-smoothing estimator applied to policy parameters, with many directions evaluated in parallel and only scalar returns communicated between workers. SPSA uses random sign vectors instead of Gaussians, with similar variance. CMA-ES additionally adapts the covariance of the sampling distribution, learning the problem's curvature, and is strong for tens to hundreds of parameters. Bayesian optimization (Chapter 55) is preferred when each evaluation is very expensive and the dimension is small, because it spends computation on choosing where to evaluate.

### Lion: a sign of an interpolated momentum

Lion (Chen et al., 2023) keeps one momentum buffer and updates

```math
\theta\leftarrow\theta-\eta\Big(\mathrm{sign}\big(\beta_1m+(1-\beta_1)g\big)+\lambda\theta\Big),\qquad m\leftarrow\beta_2m+(1-\beta_2)g.
```

Every coordinate moves by exactly $\pm\eta$ before weight decay, so the update has the largest possible norm for its $\ell_\infty$ size: sign descent is steepest descent with respect to the $\ell_\infty$ norm. Two practical consequences follow. Because the per-coordinate step does not shrink when gradients are small, Lion needs a learning rate several times smaller than AdamW and a correspondingly larger weight decay to keep the effective regularization similar. And it stores one state per parameter instead of Adam's two, which reduces the per-parameter training state from about 16 to 12 bytes with BF16 weights and gradients and FP32 master weights and moments. Sign-based updates also compress well for communication, since one bit per coordinate conveys the direction. Its gains over well-tuned AdamW are reported mainly at large batch sizes and depend on tuning; it is not uniformly better.

### Adafactor: factoring the second moment

For a weight matrix of shape $n\times m$, Adam stores an $n\times m$ matrix of second-moment estimates. Adafactor (Shazeer and Stern, 2018) stores only row sums $R\in\mathbb R^n$ and column sums $C\in\mathbb R^m$ of the squared-gradient average and reconstructs

```math
\hat V=\frac{RC^\top}{\mathbf 1^\top R},
```

which uses $n+m$ numbers instead of $nm$. The reconstruction is exact when the second-moment matrix has rank one, and it is the minimizer of a generalized KL divergence to $V$ among rank-one nonnegative matrices. For a $4096\times16384$ projection, the second-moment storage falls from 67 million to about 20 thousand numbers. Adafactor also removes or reduces first-moment momentum and uses update clipping and relative step sizes for stability; without momentum, its behaviour differs from Adam beyond the factorization. It was used to train T5 and PaLM, where optimizer memory was a binding constraint.

### Muon: steepest descent in the spectral norm

Muon (Jordan et al., 2024) treats each weight matrix as an operator rather than a list of coordinates. It applies momentum to the gradient matrix $G$ and then replaces the update by its orthogonal polar factor: if $G=U\Sigma V^\top$, the update direction is $UV^\top$, which has all singular values equal to one. This is the steepest-descent direction under the spectral norm: maximizing $\langle G,D\rangle$ subject to $\Vert D\Vert_2\le1$ gives $D=UV^\top$, because the dual of the spectral norm is the nuclear norm, $\max_{\Vert D\Vert_2\le1}\langle G,D\rangle=\sum_i\sigma_i(G)$. The update equalizes the step along all singular directions, amplifying rarely updated directions that Adam's per-coordinate scaling does not identify.

Computing an SVD every step would be too slow, so Muon uses a few Newton-Schulz iterations, which use only matrix multiplications. After normalizing $X_0=G/\Vert G\Vert_F$ so that all singular values lie in $(0,1]$, the cubic iteration $X_{k+1}=\frac32X_k-\frac12X_kX_k^\top X_k$ maps each singular value $s$ to $\frac32s-\frac12s^3$, which pushes every value in $(0,\sqrt3)$ toward 1 while preserving the singular vectors. Muon uses a tuned quintic polynomial that converges faster in the range that matters, accepting approximate rather than exact orthogonalization. It is applied to hidden weight matrices; embeddings, the output head and gains are usually left to AdamW, since the spectral-norm geometry is not appropriate for them. Reported results show faster training per token than AdamW in several settings, but the comparisons are recent, and the learning-rate scaling across matrix shapes must be set carefully.

### Constraints: projection or a linear oracle

For a convex feasible set $K$, projected gradient descent takes a gradient step and projects back, $x\leftarrow\Pi_K(x-\eta\nabla f(x))$. It inherits gradient descent's rates when the projection is cheap, as for boxes (clip each coordinate), Euclidean balls (rescale) and the probability simplex (a sort followed by a threshold). The Frank-Wolfe method avoids projections altogether: it solves the linear problem $s=\arg\min_{s\in K}\langle\nabla f(x),s\rangle$ and moves toward it, $x\leftarrow x+\gamma(s-x)$ with $\gamma_k=2/(k+2)$. For smooth convex $f$ it converges at rate $O(1/k)$. Each iterate is a convex combination of the vertices found so far, so on the $\ell_1$ ball or the simplex the iterates are sparse, and on the nuclear-norm ball they are low rank, which makes Frank-Wolfe attractive for problems where projection is expensive but linear minimization is easy, such as matrix completion. The trade-off is slower convergence near the optimum than projected or accelerated methods.

### Schedule-free optimization: averaging instead of decay

Learning-rate decay improves the final iterate, but a decay schedule needs the training horizon $T$ in advance, and a run stopped early with a schedule planned for a later stop is worse than it needs to be. Iterate averaging achieves the same variance reduction without a schedule, but plain Polyak averaging is slow in practice. Schedule-free methods (Defazio et al., 2024) interpolate between the two. With a base sequence $z_t$, an average $x_t$ and a momentum-like parameter $\beta$,

```math
y_t=(1-\beta)z_t+\beta x_t,\qquad z_{t+1}=z_t-\gamma\nabla f(y_t;\xi_t),\qquad x_{t+1}=(1-c_{t+1})x_t+c_{t+1}z_{t+1},\quad c_{t+1}=\frac{1}{t+1}.
```

Gradients are evaluated at $y_t$, between the fast sequence and its average; $x_t$, the uniform average of the $z$ sequence, is the point reported and evaluated. $\beta=0$ gives Polyak averaging of SGD, and $\beta=1$ gives primal averaging, in which gradients are taken at the average itself. For convex Lipschitz problems the authors prove worst-case optimal convergence rates for the average at every $t$, with no horizon. With $\beta=0.9$ and Adam-style preconditioning, Schedule-Free AdamW was the core of the winning entry in the self-tuning track of the 2024 AlgoPerf algorithmic-efficiency competition. Two practical details matter: batch-normalization statistics must be recomputed at the averaged weights $x$ before evaluation, because training ran at $y$, and warmup is still used.

The laboratory runs SGD on a noisy, ill-conditioned 20-dimensional quadratic for 4,000 steps, averaged over 5 seeds. The constant step size ends at loss 0.673. Linear decay planned for 4,000 steps ends at 0.033 but is at 0.393 after a quarter of the run. Schedule-free SGD is at 0.137 after a quarter and 0.047 at the end: close to the scheduled run at its planned end and much better at any earlier stopping point.

```python
# Schedule-free SGD on a noisy ill-conditioned quadratic, against constant and linearly decayed step sizes.
import numpy as np
rng = np.random.default_rng(0)
d = 20; H = np.diag(np.logspace(-2, 0, d)); x_star = rng.normal(size=d)
f = lambda x: 0.5 * (x - x_star) @ H @ (x - x_star)
grad = lambda x, r: H @ (x - x_star) + 0.5 * r.normal(size=d)          # stochastic gradient
T, lr = 4000, 0.5
def run(method, seed):
    r = np.random.default_rng(seed); x = np.zeros(d); z = x.copy(); out = {}
    for t in range(T):
        if method == 'constant': x = x - lr * grad(x, r)
        elif method == 'linear-decay': x = x - lr * (1 - t / T) * grad(x, r)
        else:                                                       # schedule-free SGD, beta = 0.9
            y = 0.1 * z + 0.9 * x                                   # gradient point between z and the average x
            z = z - lr * grad(y, r)
            x = (1 - 1 / (t + 2)) * x + z / (t + 2)                 # running uniform average of the z sequence
        if t + 1 in (T // 4, T): out[t + 1] = f(x)
    return out
res = {m: np.mean([[run(m, s)[k] for k in (T // 4, T)] for s in range(5)], 0) for m in ('constant', 'linear-decay', 'schedule-free')}
for m, (q, e) in res.items(): print(f"{m:14s} loss at T/4 {q:.4f}, at T {e:.4f}")
assert res['schedule-free'][1] < 0.6 * res['constant'][1]           # beats the constant step size at the end
assert res['schedule-free'][0] < res['linear-decay'][0]             # and needs no horizon: better mid-run than decay planned for T
```

### A worked question: choosing an optimizer under a memory limit

An interviewer asks how to fine-tune a 13-billion-parameter model on GPUs that cannot hold full AdamW states. AdamW in mixed precision stores FP32 master weights plus two FP32 moments, 12 bytes per parameter beyond the BF16 weights, about 156 GB of optimizer-related state. Options in order of how much they change the optimization: shard optimizer states across devices (Chapter 41), which keeps AdamW unchanged; use 8-bit optimizer states, which keeps the algorithm with small quantization error; use Adafactor or Lion, which change the algorithm and need retuning; or train only low-rank adapters (Chapter 35), which changes what is optimized. A good answer states the memory of each option, the expected effect on quality, and the experiment that would confirm the choice: a short run comparing loss curves at matched tokens against AdamW on a smaller model.

### Executable optimizer checks

```python
# Optimizer checks: zeroth-order variance, Adafactor reconstruction, Newton-Schulz polar factor, FW.
def optimizer_checks():
    import numpy as np
    rng = np.random.default_rng(0)
    d = 50; a = rng.normal(size=d)
    U = rng.normal(size=(200000, d))
    G = (U @ a)[:, None] * U
    assert np.allclose(G.mean(0), a, atol=.15)
    assert abs((G**2).sum(1).mean() / ((d + 2) * a @ a) - 1) < .02
    r, c = rng.uniform(.5, 2, 6), rng.uniform(.5, 2, 4)
    V = np.outer(r, c)                                           # rank-one second moment
    R, C = V.sum(1), V.sum(0)
    assert np.allclose(np.outer(R, C) / R.sum(), V)
    assert 4096 * 16384 > 3000 * (4096 + 16384)
    Gm = rng.normal(size=(8, 5))
    X = Gm / np.linalg.norm(Gm)
    for _ in range(30): X = 1.5 * X - 0.5 * X @ X.T @ X
    Uu, s, Vt = np.linalg.svd(Gm, full_matrices=False)
    assert np.allclose(X, Uu @ Vt, atol=1e-6)
    assert np.isclose(np.sum(Gm * (Uu @ Vt)), s.sum())          # spectral-norm steepest ascent value
    Q = np.diag([3., 1., .5]); b = np.array([1., -2., .5])
    f = lambda x: .5 * x @ Q @ x - b @ x
    x = np.ones(3) / 3
    for k in range(2000):
        g = Q @ x - b; s_vertex = np.eye(3)[np.argmin(g)]
        x = x + 2 / (k + 2) * (s_vertex - x)
    from scipy.optimize import minimize
    ref = minimize(f, np.ones(3) / 3, constraints=[{'type': 'eq', 'fun': lambda z: z.sum() - 1}],
                   bounds=[(0, 1)] * 3).fun
    assert f(x) - ref < 1e-3
    print('Optimizers: ZO second-moment ratio', (G**2).sum(1).mean() / ((d + 2) * a @ a),
          'Newton-Schulz error', np.abs(X - Uu @ Vt).max(), 'Frank-Wolfe gap', f(x) - ref)
optimizer_checks()
```

The zeroth-order moments are seeded Monte Carlo estimates; the Adafactor, Newton-Schulz and Frank-Wolfe checks are deterministic.

## Proofs behind the rates, and the limits of first-order methods

The convergence section states the rates of gradient descent and acceleration and says they are optimal; the SGD section says constant-step SGD stalls in a neighbourhood whose size scales with $\eta\sigma^2$; the Adam section mentions a counterexample. This section supplies the arguments, because they are what an interviewer probes: the proof of the convex rate, the construction that makes $O(1/T^2)$ a lower bound, the Lyapunov argument for acceleration and the example on which heavy-ball momentum fails, the nonconvex SGD rate and the exact noise floor, the online problem on which Adam converges to the worst point, mirror descent as the right geometry for the simplex, and the stability condition behind the edge of stability. Each is followed by a laboratory.

### The convex rate, proved

Let $L$ be convex and $\beta$-smooth with minimiser $x^\ast$, and run $x_{t+1}=x_t-\frac1\beta\nabla L(x_t)$. The descent lemma gives $L(x_{t+1})\le L(x_t)-\frac1{2\beta}\Vert\nabla L(x_t)\Vert^2$. Convexity gives $L(x_t)-L^\ast\le\nabla L(x_t)^\top(x_t-x^\ast)$. Combining them and completing the square,

```math
L(x_{t+1})-L^\ast\le\nabla L(x_t)^\top(x_t-x^\ast)-\frac1{2\beta}\Vert\nabla L(x_t)\Vert^2=\frac\beta2\Big(\Vert x_t-x^\ast\Vert^2-\Vert x_{t+1}-x^\ast\Vert^2\Big),
```

because $x_{t+1}-x^\ast=x_t-x^\ast-\frac1\beta\nabla L(x_t)$. The right-hand side telescopes: summing over $t< T$ and using that $L(x_t)$ is non-increasing, $T(L(x_T)-L^\ast)\le\frac\beta2\Vert x_0-x^\ast\Vert^2$, which is the stated $O(1/T)$ rate. $\square$ For $\mu$-strong convexity the inequality $\Vert x_{t+1}-x^\ast\Vert^2\le(1-\mu/\beta)\Vert x_t-x^\ast\Vert^2$ follows from the same expansion with the strong-convexity lower bound in place of convexity. The proof uses one fact about the iterates, the distance to the optimum, and is the template for most first-order analyses: find a quantity that the step decreases, and telescope.

### Lower bounds for first-order methods

Call a method first-order if each iterate lies in $x_0+\mathrm{span}\lbrace\nabla L(x_0),\ldots,\nabla L(x_{k-1})\rbrace$; gradient descent, heavy ball, Nesterov's method and conjugate gradients all qualify. **Theorem (Nesterov 2018, Theorem 2.1.7).** For every $k\le(n-1)/2$ there is a convex $\beta$-smooth quadratic on $\mathbb R^n$ on which every first-order method started at $x_0=0$ has

```math
L(x_k)-L^\ast\ge\frac{3\beta\Vert x_0-x^\ast\Vert^2}{32(k+1)^2}.
```

*Construction and mechanism.* Take $L(x)=\frac\beta4\big(\tfrac12x^\top A_px-x_1\big)$, where $A_p$ is the $p\times p$ tridiagonal matrix with 2 on the diagonal and $-1$ beside it, embedded in the first $p=2k+1$ coordinates. Its gradient at a vector supported on the first $j$ coordinates is supported on the first $j+1$, because $A_p$ couples only neighbours. By induction, $x_k$ is supported on the first $k$ coordinates whatever the method does with its gradients. The minimiser of $L$, however, has all $p$ coordinates nonzero (it is linear in the index, $`x^\ast_i\propto1-i/(p+1)`$), and the best value attainable on the first $k$ coordinates is the minimum of the same function restricted to that subspace, which is computed in closed form and compared with $\Vert x^\ast\Vert^2$ to give the bound. $\square$ The information-theoretic reading is that a gradient query reveals one new coordinate of a chain, so at least $k$ queries are needed to "see" $k$ steps along it. The analogous construction for $\mu$-strongly convex functions gives a lower bound of $\big((\sqrt\kappa-1)/(\sqrt\kappa+1)\big)^{2k}$ on the squared distance, matching Nesterov's method up to constants; acceleration is therefore optimal, and nothing that uses only gradients can beat $\sqrt\kappa$ dependence. Lower bounds of this kind hold for dimension-free worst cases; they do not prevent faster convergence on specific problems, such as quadratics with clustered spectra (Chapter 1's CG section).

```python
import numpy as np, math

# Nesterov's worst-case quadratic: a first-order method reaches one new coordinate per gradient.
def op_methods(A, b, K, L):
    """K steps of GD, Nesterov and CG on f(x) = x^T A x / 2 - b^T x from 0; returns final iterates."""
    n = len(b); grad = lambda x: A @ x - b
    x = np.zeros(n)
    for k in range(K): x = x - grad(x) / L
    gd = x
    x = y = np.zeros(n); t = 1.0
    for k in range(K):
        xn = y - grad(y) / L; tn = (1 + math.sqrt(1 + 4 * t * t)) / 2
        y = xn + (t - 1) / tn * (xn - x); x, t = xn, tn
    nes = x
    x = np.zeros(n); r = b.copy(); p = r.copy()
    for k in range(K):
        a = r @ r / (p @ A @ p); x = x + a * p; rn = r - a * A @ p
        p = rn + (rn @ rn) / (r @ r) * p; r = rn
    return gd, nes, x
def op_lower_bound(n=201, L=1.0):
    for k in (5, 10, 20, 40):
        p = 2 * k + 1                                       # the hard function for k steps lives on 2k+1 coordinates
        A = np.zeros((n, n)); T = 2 * np.eye(p) - np.eye(p, k=1) - np.eye(p, k=-1)
        A[:p, :p] = L / 4 * T; b = np.zeros(n); b[0] = L / 4
        xs = np.zeros(n); xs[:p] = np.linalg.solve(T, np.eye(p)[0])
        f = lambda x: 0.5 * x @ A @ x - b @ x; fs = f(xs)
        gd, nes, cg = op_methods(A, b, k, L)
        lb = 3 * L * (xs @ xs) / (32 * (k + 1) ** 2)
        print(f'k={k:2d}: f-f* GD {f(gd)-fs:.4e}, Nesterov {f(nes)-fs:.4e}, CG {f(cg)-fs:.4e}; lower bound {lb:.4e}; '
              f'CG iterate support {np.max(np.nonzero(np.abs(cg) > 1e-14)[0]) + 1} coordinates')
op_lower_bound()
```

For each $k$ the hard function is built on $2k+1$ coordinates. After $k=5$, 10, 20 and 40 steps the gaps of gradient descent are $3.16\times10^{-2}$, $2.49\times10^{-2}$, $1.90\times10^{-2}$ and $1.41\times10^{-2}$, those of Nesterov's method $2.59\times10^{-2}$, $1.57\times10^{-2}$, $8.77\times10^{-3}$ and $4.70\times10^{-3}$, and those of conjugate gradients, the best Krylov method for a quadratic, $1.04\times10^{-2}$, $5.68\times10^{-3}$, $2.98\times10^{-3}$ and $1.52\times10^{-3}$, against lower bounds of $9.15\times10^{-3}$, $5.30\times10^{-3}$, $2.87\times10^{-3}$ and $1.50\times10^{-3}$. Conjugate gradients sits within 2 percent of the bound at $k=40$, and its iterate after $k$ steps is supported on exactly $k$ coordinates.

### Acceleration: why Nesterov works and heavy ball does not

For $\mu$-strongly convex, $\beta$-smooth $L$ with $\kappa=\beta/\mu$, Nesterov's constant-momentum scheme is

```math
y_k=x_k+\frac{\sqrt\kappa-1}{\sqrt\kappa+1}(x_k-x_{k-1}),\qquad x_{k+1}=y_k-\frac1\beta\nabla L(y_k).
```

*Proof sketch (Lyapunov argument).* Define an auxiliary sequence $z_k$, a weighted extrapolation of $x_k$ and $x_{k-1}$, and the potential $\Phi_k=L(x_k)-L^\ast+\frac\mu2\Vert z_k-x^\ast\Vert^2$. One step of the method, the descent lemma at $y_k$ and the strong-convexity lower bound at $y_k$ combine, after an algebraic identity that the momentum coefficient is chosen to satisfy, into $\Phi_{k+1}\le(1-1/\sqrt\kappa)\Phi_k$ (Nesterov 2018, Section 2.2; Bansal and Gupta 2019 give a short potential-function presentation). $\square$ Iterating gives a contraction of $1-1/\sqrt\kappa$ per step, against $1-1/\kappa$ for gradient descent. The essential point is that the gradient is evaluated at the extrapolated point $y_k$, and the descent lemma is applied there.

Polyak's heavy ball uses the gradient at $x_k$ instead. On a quadratic, its linear iteration matrix can be analysed exactly, and with $\alpha=4/(\sqrt\beta+\sqrt\mu)^2$ and $\beta_{\mathrm{hb}}=\big((\sqrt\kappa-1)/(\sqrt\kappa+1)\big)^2$ it converges at the optimal rate $(\sqrt\kappa-1)/(\sqrt\kappa+1)$, slightly faster than Nesterov. That analysis does not extend beyond quadratics. Lessard, Recht and Packard (2016) give a one-dimensional strongly convex function with $\mu=1$, $\beta=25$, whose gradient is $25x$ for $x<1$, $x+24$ for $1\le x<2$ and $25x-24$ for $x\ge2$, on which heavy ball with the quadratic-optimal parameters enters a stable three-cycle and never converges. Their framework, which certifies rates by small semidefinite programmes built from the inequalities a function class satisfies (integral quadratic constraints), is also how optimal methods for new function classes are now designed (the performance-estimation approach of Drori and Teboulle).

```python
# Heavy ball tuned for quadratics cycles on a strongly convex non-quadratic; Nesterov converges.
def op_heavy_ball(T=400):
    mu, L = 1.0, 25.0
    g = lambda x: 25 * x if x < 1 else (x + 24 if x < 2 else 25 * x - 24)
    k = L / mu
    a_hb = 4 / (math.sqrt(L) + math.sqrt(mu)) ** 2; b_hb = ((math.sqrt(k) - 1) / (math.sqrt(k) + 1)) ** 2
    x = xp = 3.3; traj = []
    for t in range(T):
        x, xp = x - a_hb * g(x) + b_hb * (x - xp), x; traj.append(x)
    b_n = (math.sqrt(k) - 1) / (math.sqrt(k) + 1); x = xp = 3.3
    for t in range(T):
        y = x + b_n * (x - xp); x, xp = y - g(y) / L, x
    print(f'heavy ball (quadratic-optimal parameters): last iterates {np.round(traj[-3:], 4)}; '
          f'Nesterov after {T} steps: {x:.2e} (minimiser 0)')
op_heavy_ball()
```

From $x_0=3.3$, heavy ball with the quadratic-optimal parameters ends in the cycle $2.1159\to0.6465\to-1.8024$, while Nesterov's method reaches the minimiser exactly; it lands on 0 as soon as an extrapolated point falls in the region $x<1$, where the curvature equals $\beta$ and the step $1/\beta$ is exact.

### SGD: the nonconvex rate and the exact noise floor

**Nonconvex rate.** Let $L$ be $\beta$-smooth and bounded below, and let the stochastic gradient be unbiased with variance at most $\sigma^2$. Taking the expectation of the descent lemma at $x_{t+1}=x_t-\eta g_t$ gives

```math
\mathbb EL(x_{t+1})\le\mathbb EL(x_t)-\eta\Big(1-\frac{\beta\eta}2\Big)\mathbb E\Vert\nabla L(x_t)\Vert^2+\frac{\beta\eta^2\sigma^2}2.
```

With $\eta\le1/\beta$ the bracket is at least $\tfrac12$; summing over $T$ steps,

```math
\min_{t< T}\mathbb E\Vert\nabla L(x_t)\Vert^2\le\frac{2(L(x_0)-L^\ast)}{\eta T}+\beta\eta\sigma^2,
```

and choosing $\eta\propto1/\sqrt T$ balances the two terms to $O(1/\sqrt T)$ (Ghadimi and Lan 2013). The first term is the deterministic progress of the earlier section; the second is a floor that a constant step cannot get below. Arjevani et al. (2023) prove that $O(\epsilon^{-4})$ stochastic gradients to reach $\mathbb E\Vert\nabla L\Vert\le\epsilon$ is optimal for this class, so SGD is worst-case optimal for smooth nonconvex stochastic problems.

**The noise floor, exactly.** For a scalar quadratic $L(x)=\tfrac\mu2x^2$ with gradient noise $\sigma\xi_t$, $\xi_t$ independent with mean 0 and variance 1, the iteration is $x_{t+1}=(1-\eta\mu)x_t-\eta\sigma\xi_t$, an AR(1) process. Its stationary variance $v$ satisfies $v=(1-\eta\mu)^2v+\eta^2\sigma^2$, so

```math
v=\frac{\eta\sigma^2}{\mu(2-\eta\mu)},
```

which is $\eta\sigma^2/(2\mu)$ for small steps and diverges as $\eta\to2/\mu$, the deterministic stability limit. In $d$ dimensions with Hessian $H$ and noise covariance $\Sigma$ the stationary covariance solves the discrete Lyapunov equation $C=(I-\eta H)C(I-\eta H)+\eta^2\Sigma$, and the expected excess loss is $\tfrac12\mathrm{tr}(HC)\approx\tfrac\eta4\mathrm{tr}(\Sigma)$ for small $\eta$. Three practical consequences follow. Halving the learning rate halves the excess loss at stationarity, which is the visible drop at each step decay of a learning-rate schedule. Doubling the batch halves $\Sigma$ and has the same effect on the floor, which is the noise-scale argument of the batch-size section. And averaging the iterates removes the floor without decaying the step: the average of an AR(1) process converges to its mean at rate $1/T$, which is the theoretical basis of Polyak–Ruppert averaging, weight EMA (Chapter 149) and schedule-free optimisation.

```python
# Constant-step SGD on a quadratic: the stationary noise floor.
def op_noise_floor(seed=501, T=200000):
    g = np.random.default_rng(seed)
    mu, sigma = 2.0, 1.0
    for eta in (0.05, 0.2, 0.5):
        x = 0.0; acc = 0.0; burn = T // 10
        noise = g.standard_normal(T)
        for t in range(T):
            x = x - eta * (mu * x + sigma * noise[t])
            if t >= burn: acc += x * x
        print(f'eta={eta}: stationary E[x^2] {acc/(T-burn):.5f}, predicted eta*sigma^2/(mu(2-eta*mu)) '
              f'{eta*sigma**2/(mu*(2-eta*mu)):.5f}')
op_noise_floor()
```

Over 200,000 steps with $\mu=2$ and $\sigma=1$, the measured stationary second moments are 0.01306, 0.06188 and 0.25009 at $\eta=0.05$, 0.2 and 0.5, against the predicted 0.01316, 0.06250 and 0.25000.

### Adam's counterexample

Reddi, Kale and Kumar (2018) consider the online problem on $x\in[-1,1]$ with losses $f_t(x)=Cx$ when $t\equiv1\pmod3$ and $f_t(x)=-x$ otherwise, with $C>2$. The average gradient over a cycle is $(C-2)/3>0$, so the best fixed decision is $x=-1$. Run Adam with $\beta_1=0$ and a small $\beta_2$, here $\beta_2=1/(1+C^2)$, and step $\alpha/\sqrt t$. The large gradient $C$ arrives once every three steps and immediately inflates the second-moment estimate $v_t$, so the step that uses it is divided by roughly $C$; the two small gradients $-1$ that follow arrive after $v_t$ has decayed toward 1 and are divided by roughly 1. Each cycle therefore moves $x$ by about $\alpha(-C/C+2)/\sqrt t>0$ in the direction of increasing loss, and the iterate converges to $x=+1$, the worst point. The failure is that the effective step $\alpha/\sqrt{v_t}$ is not monotone: rare large gradients carry the information, and a short second-moment memory forgets them. AMSGrad uses the running maximum of $v_t$, which makes the effective step non-increasing and restores convergence; larger $\beta_2$, as in practice ($0.95$ to $0.999$), lengthens the memory and in this example also prevents the failure. Later theory shows that for $\beta_2$ close enough to 1, depending on the problem, Adam converges to stationary points without modification (Zhang et al. 2022), which is consistent with practice and with the counterexample, whose $\beta_2$ is small.

```python
# Adam on Reddi, Kale and Kumar's online problem converges to the worst point; AMSGrad does not.
def op_adam_counterexample(T=300000, C=3.0, alpha=0.5):
    b2 = 1.0 / (1.0 + C * C)
    for name in ('Adam', 'AMSGrad'):
        x, v, vmax = 0.0, 0.0, 0.0
        for t in range(1, T + 1):
            gt = C if t % 3 == 1 else -1.0
            v = b2 * v + (1 - b2) * gt * gt; vmax = max(vmax, v)
            denom = math.sqrt(v if name == 'Adam' else vmax)
            x = min(1.0, max(-1.0, x - alpha / math.sqrt(t) * gt / denom))
        print(f'{name}: x after {T} steps {x:+.3f} (optimum -1; per-cycle average gradient (C-2)/3 = {(C-2)/3:.3f})')
op_adam_counterexample()
```

After 300,000 steps with $C=3$, Adam sits at $x=+1.000$, the worst feasible point, and AMSGrad at $-0.999$, near the optimum.

### Mirror descent: choosing the geometry of the step

Gradient descent is the minimiser of a linear model plus a Euclidean proximity term, $x_{t+1}=\arg\min_x\lbrace\eta g_t^\top x+\tfrac12\Vert x-x_t\Vert^2\rbrace$. **Mirror descent** replaces the Euclidean term by the Bregman divergence $D_\psi(x,x_t)=\psi(x)-\psi(x_t)-\nabla\psi(x_t)^\top(x-x_t)$ of a strictly convex function $\psi$ adapted to the constraint set (Nemirovski and Yudin 1983; Beck and Teboulle 2003). On the probability simplex with the negative entropy $\psi(x)=\sum_ix_i\log x_i$, the Bregman divergence is the KL divergence and the update is multiplicative,

```math
x_{t+1,i}\propto x_{t,i}\thinspace e^{-\eta g_{t,i}},
```

the exponentiated-gradient or multiplicative-weights algorithm. The standard analysis bounds the regret of online convex optimisation by $D/\eta+\eta TG^2/2$, where $D$ is the Bregman radius of the set and $G$ bounds the gradients in the dual norm. For the simplex the entropic choice has $D=\log d$ and measures gradients in the $\ell_\infty$ norm, giving regret $G_\infty\sqrt{2T\log d}$; the Euclidean choice has $D=1$ (half the squared diameter $\sqrt2$) and measures gradients in $\ell_2$, giving $G_2\sqrt{2T}$, where $G_2$ can be $\sqrt d$ times $G_\infty$. For losses with coordinates in $[0,1]$ the entropic method is better by a factor of order $\sqrt{d/\log d}$, which is why multiplicative weights is the algorithm of choice for experts, boosting (AdaBoost's reweighting is a multiplicative update, Chapter 9), bandits (Chapter 31), and the KL-regularised policy updates of reinforcement learning (Chapter 36). Adaptive methods are a related idea: AdaGrad is mirror descent with a data-dependent quadratic $\psi$.

```python
# Mirror descent on the simplex (exponentiated gradient) versus projected gradient descent.
def op_project_simplex(v):
    u = np.sort(v)[::-1]; css = np.cumsum(u); k = np.arange(1, len(v) + 1)
    rho = np.nonzero(u * k > css - 1)[0][-1]; theta = (css[rho] - 1) / (rho + 1)
    return np.maximum(v - theta, 0)
def op_mirror(seed=502, d=1000, T=2000):
    g = np.random.default_rng(seed)
    c = g.uniform(0.45, 0.55, d); c[17] = 0.4                      # expected costs; coordinate 17 is best
    C = np.clip(c + 0.3 * g.standard_normal((T, d)), 0, 1)         # observed costs in [0, 1]
    best = C[:, 17].sum(); res = {}
    for eta in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
        x = np.ones(d) / d; r = 0.0
        for t in range(T): r += C[t] @ x; x = x * np.exp(-eta * C[t]); x /= x.sum()
        res[('EG', eta)] = (r - best) / T
    for eta in (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03):
        x = np.ones(d) / d; r = 0.0
        for t in range(T): r += C[t] @ x; x = op_project_simplex(x - eta * C[t])
        res[('PG', eta)] = (r - best) / T
    for m in ('EG', 'PG'):
        k = min((k for k in res if k[0] == m), key=res.get)
        print(f'{m}: best regret per round over the step grid {res[k]:.4f} at eta={k[1]}')
    print(f'  worst-case bounds per round: entropic sqrt(2 log d / T) = {math.sqrt(2*math.log(d)/T):.4f}; '
          f'Euclidean sqrt(2) * sqrt(d) / sqrt(T) = {math.sqrt(2*d/T):.4f}')
op_mirror()
```

On a 1,000-dimensional simplex with noisy costs in $[0,1]$ and 2,000 rounds, the best step on a grid gives exponentiated gradient a regret of 0.0059 per round (at $\eta=3$) and projected gradient 0.0601 (at $\eta=0.0003$), ten times larger. The worst-case bounds per round are 0.0831 for the entropic geometry and 1.0000 for the Euclidean one; both methods do much better than their bounds on this benign stochastic problem, but the ordering is the one the geometry predicts.

### Stability of minima and the edge of stability

At a minimiser $x^\ast$ with Hessian $H$, gradient descent linearises to $e_{t+1}=(I-\eta H)e_t$, so the minimum is linearly stable only if $\lambda_{\max}(H)\le2/\eta$. Gradient descent with step $\eta$ therefore cannot converge to a minimum sharper than $2/\eta$: started near one, it is repelled along the sharp direction until it reaches a flatter region (Wu, Ma and E 2018). In an overparameterised model with a manifold of minima of varying sharpness, the step size selects which minima are reachable, which is a precise sense in which large learning rates bias toward flat solutions. The scalar factorisation $f(x,y)=\tfrac12(xy-1)^2$ shows it in two parameters: its minima form the hyperbola $xy=1$, and the Hessian at a minimum has eigenvalues 0 and $x^2+y^2$, so the sharpness ranges from 2 at $x=y=1$ to infinity along the arms.

Cohen et al. (2021) observed that full-batch training of neural networks goes further: the sharpness rises during training (progressive sharpening) until it reaches $2/\eta$, then hovers there while the loss keeps decreasing non-monotonically (the edge of stability, introduced in this chapter's quadratic-model section). Two lines of theory explain it. Damian, Nichani and Lee (2023) show that the oscillation along the top eigenvector, through the third derivative of the loss, produces a drift that reduces the sharpness whenever it exceeds $2/\eta$ (self-stabilisation). Cohen, Damian, Talwalkar, Kolter and Lee (ICLR 2025, [arXiv:2410.24206](https://arxiv.org/abs/2410.24206)) model the time-averaged trajectory by a differential equation, the **central flow**, which is gradient flow constrained to keep the sharpness at $2/\eta$, and report that it predicts long-run trajectories of real networks accurately; for adaptive optimisers the corresponding flow shows an implicit move toward regions where the preconditioned sharpness is lower, so that larger steps become possible. These are statements about full-batch dynamics; with minibatch noise the corresponding thresholds involve the noise as well.

```python
# Linear stability of minima: gradient descent cannot settle where the sharpness exceeds 2/eta.
def op_stability(T=50000):
    for eta in (0.05, 0.1, 0.2):
        row = []
        for fac in (0.5, 1.1, 1.5, 1.9):
            x, y = math.sqrt(fac * 2 / eta), 0.05                  # f(x, y) = (xy - 1)^2 / 2, sharpness x^2 + y^2 at a minimum
            for t in range(T):
                r = x * y - 1; x, y = x - eta * r * y, y - eta * r * x
            row.append(f'start {fac*2/eta:5.1f} -> {x*x+y*y:6.2f}')
        print(f'eta={eta} (2/eta={2/eta:4.1f}): ' + '; '.join(row) + f'; final |xy-1| {abs(x*y-1):.1e}')
op_stability()
```

For the factorisation, starting from an unbalanced point whose local sharpness is below $2/\eta$, gradient descent converges to a nearby minimum of almost the same sharpness (20.07 from 20.0 at $\eta=0.05$). Starting above $2/\eta$, it never converges to a minimum sharper than $2/\eta$: at $\eta=0.05$ ($2/\eta=40$) starting sharpnesses of 44, 60 and 76 end at minima of sharpness 35.20, 4.78 and 7.04; at $\eta=0.1$ ($2/\eta=20$), 22, 30 and 38 end at 17.24, 3.01 and 3.40; at $\eta=0.2$ ($2/\eta=10$), 11, 15 and 19 end at 8.00, 2.06 and 6.46. In every case the final residual $|xy-1|$ is at rounding level, so these are genuine minima, all below the stability threshold.

**Exercise 5.P1.** A colleague claims that a new first-order method reaches accuracy $10^{-6}$ on every $1$-smooth convex quadratic in $\mathbb R^{10^6}$ within 100 gradient evaluations, starting at distance 1 from the optimum. Is that possible? **Solution.** No. Nesterov's lower bound with $k=100\le(n-1)/2$ gives a quadratic on which any first-order method has gap at least $3/(32\cdot101^2)\approx9.2\times10^{-6}$ after 100 steps. The claim can hold for a restricted class (clustered spectra, low effective dimension), which the colleague must state.

**Exercise 5.P2.** Training with SGD at learning rate $\eta$ plateaus at a loss 0.02 above the value reached by full-batch training. What do the noise-floor formula and its multidimensional analogue predict for halving $\eta$, for doubling the batch, and for averaging the last 10 percent of iterates? **Solution.** The stationary excess loss is about $\tfrac\eta4\mathrm{tr}(\Sigma)$ near a minimum, so halving $\eta$ or doubling the batch (which halves $\Sigma$) each reduce the plateau to about 0.01 once the new stationary state is reached, while averaging removes most of the floor without changing either, provided the iterates have reached stationarity around a single minimum. All three predictions assume a locally quadratic loss and stationary noise.

**Exercise 5.P3.** In a mixture-of-experts router, a weight vector over 256 experts is updated by projected gradient descent onto the simplex and collapses onto a few experts after a few steps. Which update would you try, and why? **Solution.** An entropic (multiplicative) update, which keeps every coordinate positive and moves each in proportion to its current value, so that a single noisy gradient cannot zero a coordinate; its regret scales with $\sqrt{\log256}$ rather than with the Euclidean gradient norm. The collapse of projected updates comes from the projection setting many coordinates exactly to zero.

## Implementation laboratory

```python
import torch, math
torch.manual_seed(0)

# Gradient descent on an ill-conditioned quadratic: rate (kappa-1)/(kappa+1).
H = torch.diag(torch.tensor([2.0, 200.0]))
x = torch.tensor([1.0, 1.0])
eta = 2 / (2 + 200)
for t in range(115):
    x = x - eta * (H @ x)
print(x.norm().item())                         # ~0.14: the initial norm 1.41 shrank tenfold in 115 steps

# Heavy-ball momentum with the optimal parameters reaches the same accuracy much faster.
kappa = 100.0
beta = ((math.sqrt(kappa) - 1) / (math.sqrt(kappa) + 1)) ** 2
eta_hb = 4 / (math.sqrt(2) + math.sqrt(200)) ** 2
x, v = torch.tensor([1.0, 1.0]), torch.zeros(2)
for t in range(60):
    v = beta * v - eta_hb * (H @ x)
    x = x + v
print(x.norm().item())                         # ~1e-3 after 60 steps: rate (sqrt(k)-1)/(sqrt(k)+1) = 9/11

# Adam from scratch matches torch.optim.Adam.
def adam_step(p, g, m, v, t, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    m.mul_(b1).add_(g, alpha=1 - b1)
    v.mul_(b2).addcmul_(g, g, value=1 - b2)
    m_hat = m / (1 - b1 ** t); v_hat = v / (1 - b2 ** t)
    p.sub_(lr * m_hat / (v_hat.sqrt() + eps))

w1 = torch.randn(5, requires_grad=True); w2 = w1.detach().clone().requires_grad_()
opt = torch.optim.Adam([w2], lr=1e-3)
m, v = torch.zeros(5), torch.zeros(5)
for t in range(1, 51):
    target = torch.arange(5.0)
    l1 = ((w1 - target) ** 4).sum(); l1.backward()
    with torch.no_grad(): adam_step(w1, w1.grad, m, v, t)
    w1.grad = None
    l2 = ((w2 - target) ** 4).sum(); opt.zero_grad(); l2.backward(); opt.step()
print(torch.allclose(w1, w2, atol=1e-6))       # True

# Coupled L2 (Adam) versus decoupled decay (AdamW): different trajectories.
def run(decoupled):
    torch.manual_seed(1)
    w = torch.randn(1000, requires_grad=True)
    opt = (torch.optim.AdamW([w], lr=1e-2, weight_decay=0.1) if decoupled
           else torch.optim.Adam([w], lr=1e-2, weight_decay=0.1))
    scale = torch.logspace(-3, 1, 1000)        # coordinates with very different gradient scales
    for _ in range(200):
        loss = (scale * (w - 1) ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return w.detach()
wa, wb = run(False), run(True)
print(wa[:3], wb[:3])                          # the low-gradient coordinates differ markedly

# Sharpness by power iteration with Hessian-vector products.
model = torch.nn.Sequential(torch.nn.Linear(10, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
X, y = torch.randn(256, 10), torch.randn(256, 1)
params = list(model.parameters())
loss = torch.nn.functional.mse_loss(model(X), y)
grads = torch.autograd.grad(loss, params, create_graph=True)
vec = [torch.randn_like(p) for p in params]
for _ in range(50):
    norm = torch.sqrt(sum((u ** 2).sum() for u in vec))
    vec = [u / norm for u in vec]
    hv = torch.autograd.grad(grads, params, grad_outputs=vec, retain_graph=True)
    lam = sum((h * u).sum() for h, u in zip(hv, vec)).item()
    vec = [h.detach() for h in hv]
print("top Hessian eigenvalue ~", lam, "-> GD is stable for lr <", 2 / lam)
```

## Interview questions with model answers

**"Why does a too-large learning rate diverge?"** On the local quadratic model each Hessian eigendirection is multiplied by $1-\eta\lambda_i$ per step; if $\eta>2/\lambda_{\max}$, the sharpest direction grows geometrically. In deep networks the sharpness changes during training, so a rate can be stable early and unstable later, and networks often operate near $\lambda_{\max}\approx2/\eta$.

**"Why does momentum help?"** It averages gradients over about $1/(1-\beta)$ steps, so consistent components accumulate and oscillating components cancel; on ill-conditioned quadratics, optimally tuned momentum reduces the iteration count from order $\kappa$ to order $\sqrt\kappa$.

**"Why does Adam need bias correction?"** The moment estimates start at zero, so early on they equal $(1-\beta^t)$ times the true moving average; dividing by $1-\beta^t$ removes that factor. Without correcting $v$, early steps would be several times too large.

**"Is AdamW the same as Adam with L2?"** No. With plain SGD they coincide; with Adam the L2 gradient is divided by $\sqrt{\hat v}$, so the shrinkage per coordinate depends on its gradient history. AdamW applies a uniform proportional decay outside the adaptive normalization.

**"Why not use Newton's method for a large network?"** The Hessian has $P^2$ entries and costs $O(P^3)$ to invert; it is indefinite in nonconvex regions, where the Newton step can move toward saddles; and minibatch curvature estimates are noisy. Structured approximations (K-FAC, Shampoo) or Hessian-vector products capture some of the benefit.

**"What happens if you double the batch size?"** If you are below the critical batch size, you can roughly double the learning rate (or multiply by $\sqrt2$ for Adam) and reach the same loss in about half the steps; above it, the number of steps barely falls and compute is wasted. Retune warmup, and remember that batch-statistics layers and the noise-induced regularization change.

**"Why warmup?"** Early curvature, gradient scales, and Adam's second-moment estimates are unreliable, and a full-size step can push the model into a sharp or unstable region; warming up lets the sharpness adapt to the learning rate.

**"Why does the loss drop sharply at the end of a cosine or WSD schedule?"** At a constant learning rate the iterate bounces around the basin at a noise level set by $\eta/B$; annealing removes the noise and lets it descend to the bottom of the basin.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. They go beyond the short answers above by asking for the derivation behind a rule of thumb, or for a diagnosis of a training run.

**Q1 (math). "For gradient descent on a quadratic, derive the largest stable learning rate and the convergence rate."** Take $f(w)=\tfrac12(w-w^\ast)^\top H(w-w^\ast)$ with $H$ symmetric positive definite, eigenvalues $\mu=\lambda_{\min}\le\dots\le\lambda_{\max}=L$. The update $w_{t+1}=w_t-\eta H(w_t-w^\ast)$ gives $e_{t+1}=(I-\eta H)e_t$ for the error $e_t=w_t-w^\ast$. In the eigenbasis each component is multiplied by $1-\eta\lambda_i$ per step, so the iteration converges if and only if $\vert1-\eta\lambda_i\vert<1$ for all $i$, that is $0< \eta<2/L$. The worst contraction factor is $\max(\vert1-\eta\mu\vert,\vert1-\eta L\vert)$, minimized when the two are equal, at $\eta=2/(L+\mu)$, which gives the rate $(L-\mu)/(L+\mu)=(\kappa-1)/(\kappa+1)$ with $\kappa=L/\mu$. With $\kappa=100$ the error shrinks by a factor $0.98$ per step, so reducing it by $e^{-1}$ takes about 50 steps, and in general about $\kappa/2$ steps. The practical conclusions are that the largest curvature limits the step size, that the smallest curvature then sets the speed, and that preconditioning, normalization, and good parametrization help by reducing $\kappa$.

**Q2 (math). "What rate does momentum achieve on the same problem?"** Polyak's heavy-ball method, $w_{t+1}=w_t-\eta\nabla f(w_t)+\beta(w_t-w_{t-1})$, with $\eta=4/(\sqrt L+\sqrt\mu)^2$ and $\beta=((\sqrt\kappa-1)/(\sqrt\kappa+1))^2$, contracts the error at the rate $(\sqrt\kappa-1)/(\sqrt\kappa+1)$ per step on quadratics. For $\kappa=100$ this is $9/11\approx0.82$, so the number of steps per factor $e$ drops from about 50 to about 5: the dependence on $\kappa$ becomes $\sqrt\kappa$. The derivation analyses the $2\times2$ linear recurrence per eigen-direction and chooses $\eta,\beta$ so that all its eigenvalues have the same modulus $\sqrt\beta$. Nesterov's accelerated gradient obtains the $\sqrt\kappa$ dependence for all smooth strongly convex functions, not only quadratics; heavy-ball can fail to converge outside the quadratic case. In deep learning, momentum also averages gradient noise over about $1/(1-\beta)$ steps, which is the more important effect for small batches.

**Q3 (math). "Why must the learning rate of SGD decrease for convergence to the minimum, and what happens at a constant rate?"** With unbiased gradient noise of variance $\sigma^2$, consider the one-dimensional quadratic $f(w)=\tfrac{\lambda}2w^2$ and the update $w_{t+1}=(1-\eta\lambda)w_t-\eta\xi_t$. The stationary variance $v$ satisfies $v=(1-\eta\lambda)^2v+\eta^2\sigma^2$, so $v=\eta\sigma^2/(\lambda(2-\eta\lambda))\approx\eta\sigma^2/(2\lambda)$. A constant learning rate therefore converges to a neighbourhood whose size is proportional to $\eta$, and the expected excess loss is about $\eta\sigma^2/4$. To reach the minimum exactly, the steps must satisfy the Robbins–Monro conditions $\sum_t\eta_t=\infty$ (enough total movement) and $\sum_t\eta_t^2< \infty$ (noise averages out), satisfied by $\eta_t\propto1/t$. This also explains why the loss falls sharply at the end of a cosine or warmup–stable–decay schedule: lowering $\eta$ shrinks the noise floor, which shows up as an immediate drop (the schedules discussion below), and why weight averaging, which averages iterates over the noise ball, achieves a similar effect.

**Q4 (depth). "If you multiply the loss by 1000, what happens to SGD and to Adam?"** For plain SGD at fixed parameters, the update is multiplied by 1000, which can cross the stability limit. Adam divides the first-moment estimate by the square root of the second-moment estimate. If the *entire gradient history* is multiplied by a positive constant $c$, the moments scale as $m\mapsto cm$ and $v\mapsto c^2v$, including their bias corrections. Thus the ratio is unchanged when $\epsilon=0$; with the usual denominator $\sqrt{\hat v}+\epsilon$, scaling the gradients replaces the effective $\epsilon$ by $\epsilon/c$. This is scale invariance under a specified history, not an absolute bound on the update. Adam's per-coordinate step can exceed the learning rate: with $\beta_1=0.9$, $\beta_2=0.999$ and a late isolated gradient after a long zero history, the ratio approaches $(1-\beta_1)/\sqrt{1-\beta_2}\approx3.162$. Exercise 5.3 checks a finite-history counterexample. Changing only today's loss scale also does not rescale the existing moments and can cause a transient jump. In mixed-precision training, unscale gradients before clipping and the optimizer update, and perform the finite-gradient checks described in Chapter 40; idealized Adam scale cancellation does not replace this protocol. When $\sqrt{\hat v}\ll\epsilon$, the update is approximately $-\eta\hat m/\epsilon$, a momentum-like update rather than normalized Adam. A very small $\epsilon$ can underflow if stored in float16; its value and the optimizer-state dtype must be chosen together.

**Q5 (depth). "Is the training loss of a neural network convex in its parameters?"** No, and there is a short argument. Permuting the hidden units of a layer, together with the corresponding rows and columns of the adjacent weight matrices, gives a different parameter vector with exactly the same function and loss. If $\theta$ is a minimizer, so is its permutation $\pi(\theta)$. If the loss were convex, the average $(\theta+\pi(\theta))/2$ would also have loss at most the minimum. But that average typically has many hidden units with averaged incoming weights, a very different function, and in practice a much higher loss. Hence there are at least as many equivalent minima as permutations, with higher loss between them. Further non-convexity comes from the rescaling symmetry of ReLU units ($w_{\text{in}}\to cw_{\text{in}}$, $w_{\text{out}}\to w_{\text{out}}/c$). The interesting empirical fact is that most local minima found by SGD in large networks have similar loss, and that after aligning permutations, independently trained solutions are often connected by low-loss paths (linear mode connectivity).

**Q6 (debugging). "The loss of a large Transformer spikes and then slowly recovers, several times per run. What are the likely causes and remedies?"** Common mechanisms are, in rough order of frequency: a learning rate that is too high for the current curvature (sharpness rises during training until it reaches the stability threshold $2/\eta$, the "edge of stability"); Adam's second-moment estimate being stale for parameters that receive rare large gradients, such as embeddings of rare tokens, so a sudden large gradient produces a step much larger than the learning rate, which is worse with $\beta_2$ close to one; attention-logit growth, where query and key norms grow until the softmax saturates; output-logit drift, where the log-partition function grows; and bad data batches. Remedies that are used in published recipes include gradient clipping by global norm (typically at 1.0), lowering $\beta_2$ to 0.95, QK-normalization of queries and keys, the z-loss penalty $10^{-4}\log^2Z$ on the output log-partition, lower learning rate or longer warmup, and as a last resort, rewinding to a checkpoint before the spike and skipping the offending batches. A diagnosis should look at which layer's gradient norm spikes first and at the update-to-weight ratio per layer.

**Q7 (math). "Minimize $\Vert x\Vert^2$ subject to $a^\top x=b$. Then state the KKT conditions."** The Lagrangian is $\Vert x\Vert^2-\nu(a^\top x-b)$. Setting the gradient to zero gives $2x=\nu a$, so $x$ is parallel to $a$. Substituting into the constraint, $\nu\Vert a\Vert^2/2=b$, so $x^\ast=ab/\Vert a\Vert^2$, the orthogonal projection of the origin onto the hyperplane, at distance $\vert b\vert/\Vert a\Vert$. For a general problem $\min f(x)$ subject to $g_i(x)\le0$ and $h_j(x)=0$, the KKT conditions are stationarity, $\nabla f+\sum_i\lambda_i\nabla g_i+\sum_j\nu_j\nabla h_j=0$; primal feasibility; dual feasibility, $\lambda_i\ge0$; and complementary slackness, $\lambda_ig_i(x)=0$. For convex problems satisfying a constraint qualification such as Slater's condition, they are necessary and sufficient. Complementary slackness is what makes SVM solutions sparse: only points on or inside the margin have nonzero multipliers (Chapter 8).

**Q8 (depth). "How should the learning rate change when you increase the batch size, and when does increasing the batch stop helping?"** For SGD, the linear scaling rule multiplies the learning rate by the batch-size factor, because $k$ steps of batch size $B$ with learning rate $\eta$ move the parameters about as much as one step of batch $kB$ with learning rate $k\eta$, as long as the gradient changes little over those $k$ steps. For Adam, square-root scaling is the usual starting point, because the update is normalized and the noise in it scales like $1/\sqrt{B}$. Both rules break down beyond the critical batch size, which is estimated by the gradient noise scale $B_{\text{noise}}=\mathrm{tr}(\Sigma)/\Vert G\Vert^2$, where $\Sigma$ is the per-example gradient covariance and $G$ the true gradient. Below $B_{\text{noise}}$, doubling the batch nearly halves the number of steps; above it, the steps saved fall off and the extra examples are mostly wasted compute. The noise scale grows during training as the gradient shrinks, which is why large-model runs often ramp up the batch size.

**Q9 (depth). “How does rescaling a normalized layer's weight affect its learning rate?”** Work first with an ideal scale-invariant loss, $L(cw)=L(w)$ for every $c>0$ and $w\ne0$. Normalizing an entire activation after a common positive rescaling can produce this property if there is no stability constant, fixed bias that changes the centering, or other term sensitive to the scale. To isolate the effect, use scalar-step SGD.

Differentiate $L(cw)=L(w)$ with respect to the vector $w$ at fixed $c$. The left derivative is $c\nabla L(cw)$, so $\nabla L(cw)=\nabla L(w)/c$. Instead, differentiating with respect to $c$ at $c=1$ gives $w^\top\nabla L(w)=0$. Thus the gradient is tangent to the sphere of constant norm at $w$. Write $w=ru$ with $r=\Vert w\Vert$ and $\Vert u\Vert=1$. The update has tangent length $\eta\Vert\nabla L(u)\Vert/r$. Its small angle relative to the old vector is that tangent length divided by $r$, or about $\eta\Vert\nabla L(u)\Vert/r^2$. The directional step therefore has an effective factor $\eta/r^2$ for the same unit direction. Orthogonal SGD steps increase $r^2$ by $\eta^2\Vert\nabla L(w)\Vert^2$. Weight decay can shrink $r$ while those steps increase it. This helps explain why decay can change the learning dynamics even when rescaling a weight would leave the idealized forward prediction unchanged.

**Q10 (math). "State the convergence rate of gradient descent for an $L$-smooth convex function and give the key step of the proof."** With step $1/L$, $f(w_k)-f^\ast\le L\Vert w_0-w^\ast\Vert^2/(2k)$. Smoothness gives the descent lemma $f(w-\tfrac1L\nabla f(w))\le f(w)-\tfrac1{2L}\Vert\nabla f(w)\Vert^2$. Convexity gives $f(w)-f^\ast\le\nabla f(w)^\top(w-w^\ast)$. Combining them with the identity $\Vert w_{k+1}-w^\ast\Vert^2=\Vert w_k-w^\ast\Vert^2-\tfrac2L\nabla f(w_k)^\top(w_k-w^\ast)+\tfrac1{L^2}\Vert\nabla f(w_k)\Vert^2$ yields $f(w_{k+1})-f^\ast\le\tfrac L2(\Vert w_k-w^\ast\Vert^2-\Vert w_{k+1}-w^\ast\Vert^2)$, which telescopes; since the function values decrease monotonically, the last one is at most the average. The rate is sublinear, $O(1/k)$, against the linear rate of Q1 under strong convexity, and acceleration improves it to $O(1/k^2)$, which is optimal for first-order methods on this class.

**Q11 (depth). "Gradient clipping by global norm versus by value: what is the difference, and does clipping bias the update?"** Clipping by global norm rescales the full gradient vector to norm at most $c$ when it exceeds $c$, preserving its direction. Clipping by value truncates each coordinate to $[-c,c]$, which changes the direction: a gradient with one coordinate of 10 and twenty of 0.8, clipped at 1, keeps a cosine of only 0.58 with the original, because the small coordinates now dominate. Global-norm clipping is the standard choice. Clipping is a biased operation: the expected clipped gradient is not the expected gradient, and with heavy-tailed noise this bias can be substantial. It is nevertheless useful because it bounds the step in rare high-curvature regions, which is its role in recurrent networks and in large-scale training. With Adam, clipping before the moment updates mainly protects the moment estimates from single outliers, since the normalized update is already bounded. A useful monitoring quantity is the fraction of steps that are clipped: if nearly every step is clipped, the threshold is acting as a learning-rate reduction and should be revisited.

For a sharded model, each gradient coordinate may live on exactly one rank. On each rank sum the squares of its owned coordinates, then sum those scalars across ranks and take the square root. If two ranks own gradients $(3)$ and $(4)$, the full norm is $\sqrt{9+16}=5$. With threshold 2, both ranks multiply by $2/5$, yielding $(1.2,1.6)$ with combined norm 2. Clipping locally at 2 would instead give $(2,2)$ with combined norm $2\sqrt2$. If gradients are replicated, count each coordinate only once when constructing the global norm.

**Q12 (depth). "Why are second-order methods such as L-BFGS rarely used to train large networks, while K-FAC, Shampoo, and related methods are used?"** L-BFGS builds a low-rank curvature approximation from differences of consecutive gradients, which assumes deterministic gradients; with minibatch noise, the differences are dominated by noise and the approximation is poor, and its line search also needs consistent function values. It works well for small, full-batch problems such as logistic regression or style-transfer optimization. Full Newton steps cost $O(d^3)$ and need the Hessian, which is impossible for $d\sim10^9$. Structured approximations of curvature make preconditioning affordable: K-FAC approximates each layer's Fisher block by a Kronecker product of input and output covariances, and Shampoo uses Kronecker-factored preconditioners per weight matrix; both invert small matrices periodically and have been shown to reduce the number of steps needed. Their cost is extra memory and computation per step, and their benefit is sensitive to implementation details, which is why Adam variants remain the default.

```python
# Checks for the interview answers of this section.
import numpy as np, torch
rng = np.random.default_rng(0)

# Q1 and Q2: gradient descent and heavy-ball rates on a quadratic with kappa = 100.
lam = np.array([1.0, 10.0, 100.0]); L, mu = lam.max(), lam.min(); kappa = L / mu
def run(method, steps=1000):
    # Measure the asymptotic rate as (|w_2N| / |w_N|)^(1/N), which removes constant and polynomial prefactors.
    w = np.ones(3); wprev = w.copy(); mid = None
    eta_gd = 2 / (L + mu); eta_hb = 4 / (np.sqrt(L) + np.sqrt(mu)) ** 2; beta = ((np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1)) ** 2
    for _ in range(steps):
        g = lam * w
        if method == 'gd': w = w - eta_gd * g
        else: w, wprev = w - eta_hb * g + beta * (w - wprev), w
        if _ == steps // 2 - 1: mid = np.linalg.norm(w)
    return (np.linalg.norm(w) / mid) ** (1 / (steps - steps // 2))
print("Q1 GD rate:", round(run('gd'), 4), " theory (k-1)/(k+1) =", round((kappa - 1) / (kappa + 1), 4))
print("Q2 heavy-ball rate:", round(run('hb'), 4), " theory (sqrt k-1)/(sqrt k+1) =", round((np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1), 4))
w = 1.0
for _ in range(50): w = w - (2.01 / L) * L * w
print("Q1 step slightly above 2/L diverges:", abs(w) > 1)

# Q3: stationary variance of constant-step SGD on a 1-D quadratic.
l3, s3 = 2.0, 1.0
for eta in (0.1, 0.01):
    w = np.zeros(20000)
    for _ in range(3000): w = (1 - eta * l3) * w - eta * s3 * rng.standard_normal(w.size)
    print(f"Q3 eta={eta}: var {w.var():.5f}, theory {eta * s3 ** 2 / (l3 * (2 - eta * l3)):.5f}")

# Q4: Adam's update is invariant to scaling the loss; SGD's is not.
def first_updates(scale, opt_name):
    torch.manual_seed(0); m = torch.nn.Linear(4, 1); x = torch.randn(32, 4); y = torch.randn(32, 1)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2) if opt_name == 'adam' else torch.optim.SGD(m.parameters(), lr=1e-2)
    w0 = m.weight.detach().clone()
    for _ in range(5):
        opt.zero_grad(); (scale * ((m(x) - y) ** 2).mean()).backward(); opt.step()
    return (m.weight.detach() - w0).norm().item()
print("Q4 Adam displacement, scale 1 vs 1000:", round(first_updates(1, 'adam'), 5), round(first_updates(1000, 'adam'), 5))
print("Q4 SGD displacement, scale 1 vs 1000:", round(first_updates(1, 'sgd'), 5), round(first_updates(1000, 'sgd'), 3))
print("Q4 float16(1e-8) =", float(torch.tensor(1e-8, dtype=torch.float16)))

# Q5: averaging a trained network with its hidden-unit permutation raises the loss.
torch.manual_seed(0); X = torch.randn(512, 2); Y = (X[:, :1] * X[:, 1:]).sign()
net = torch.nn.Sequential(torch.nn.Linear(2, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1)); opt = torch.optim.Adam(net.parameters(), 1e-2)
for _ in range(1500): opt.zero_grad(); l = torch.nn.functional.soft_margin_loss(net(X), Y); l.backward(); opt.step()
perm = torch.randperm(32); W1, b1, W2, b2 = (p.detach() for p in net.parameters())
def loss_of(W1_, b1_, W2_, b2_): return torch.nn.functional.soft_margin_loss(torch.relu(X @ W1_.T + b1_) @ W2_.T + b2_, Y).item()
print("Q5 loss at theta, at permuted theta, at their average:", round(loss_of(W1, b1, W2, b2), 4), round(loss_of(W1[perm], b1[perm], W2[:, perm], b2), 4),
      round(loss_of((W1 + W1[perm]) / 2, (b1 + b1[perm]) / 2, (W2 + W2[:, perm]) / 2, b2), 4))

# Q7: constrained least-norm solution.
a = rng.standard_normal(5); b = 3.0; xs = a * b / (a @ a)
u = rng.standard_normal(5); u -= (u @ a) / (a @ a) * a   # a direction inside the constraint set
print("Q7 a.x* =", round(a @ xs, 6), " |x*| vs |x* + u| (also feasible):", round(np.linalg.norm(xs), 4), round(np.linalg.norm(xs + u), 4))

# Q9: scale-invariant loss: gradient orthogonal to w and scaling as 1/c.
wv = torch.randn(10, requires_grad=True); xin = torch.randn(10)
f = lambda w: torch.tanh((w / w.norm()) @ xin)
g1 = torch.autograd.grad(f(wv), wv)[0]; w2 = (3 * wv).detach().requires_grad_(); g3 = torch.autograd.grad(f(w2), w2)[0]
print("Q9 w.grad =", round((wv @ g1).item(), 8), " |grad(3w)|/|grad(w)| =", round((g3.norm() / g1.norm()).item(), 4))

# Q10: GD on a smooth convex function obeys the O(1/k) bound.
A = rng.standard_normal((30, 10)); A[:, -1] *= 1e-3; yb = rng.standard_normal(30)
Lc = np.linalg.eigvalsh(A.T @ A).max(); wstar = np.linalg.lstsq(A, yb, rcond=None)[0]; fstar = 0.5 * np.sum((A @ wstar - yb) ** 2)
wk = np.zeros(10); ok = True
for k in range(1, 2001):
    wk = wk - (A.T @ (A @ wk - yb)) / Lc
    ok &= 0.5 * np.sum((A @ wk - yb) ** 2) - fstar <= Lc * np.sum(wstar ** 2) / (2 * k) + 1e-12
print("Q10 bound held at every step:", ok)

# Q11: value clipping changes the direction, norm clipping does not.
gvec = np.array([10.0] + [0.8] * 20); c = 1.0   # one large coordinate, many small ones
gn = gvec * min(1, c / np.linalg.norm(gvec)); gv = np.clip(gvec, -c, c)
cos = lambda u, v: u @ v / np.linalg.norm(u) / np.linalg.norm(v)
print("Q11 cosine with original: norm clip", round(cos(gvec, gn), 4), " value clip", round(cos(gvec, gv), 4))
```

## Exercises

**Exercise 5.1.** For $L(x,y)=\frac12(x^2+25y^2)$, find the largest stable learning rate, the optimal constant learning rate, and its contraction factor.

*Solution.* Eigenvalues 1 and 25. Stability requires $\eta<2/25=0.08$. The optimal step is $2/(1+25)\approx0.0769$, with factor $24/26\approx0.923$.

**Exercise 5.2.** Show that SGD with an L2 penalty equals multiplicative weight decay, and compute the decay per step for $\eta=0.1$ and $\lambda=5\times10^{-4}$.

*Solution.* $\theta\leftarrow(1-\eta\lambda)\theta-\eta\nabla L$, so the weights are multiplied by $1-5\times10^{-5}$ per step, about a factor $e^{-5}\approx0.0067$ over 100,000 steps in the absence of gradients.

**Exercise 5.3.** Adam with $\beta_1=.9$ and $\beta_2=.999$ receives coordinate gradient $+1$ for 10,000 steps, then $+100$, then $+1$ again. Ignoring the now-tiny bias corrections and epsilon, find the spike update and the number of subsequent steps until the second moment is at most two. Compare $\beta_2=.95$.

*Solution.* Before the spike, $m\approx v\approx1$. At the spike, $m=.9+.1\times100=10.9$ and $v=.999+.001\times10^4=10.999$, so the update magnitude is about $10.9/\sqrt{10.999}=3.287$ times the learning rate. On subsequent unit gradients, $v_j=1+(10.999-1)(.999)^j$. The threshold $v_j\le2$ is reached after 2,302 steps, rather than one time constant of about 1,000. With $\beta_2=.95$, the spike gives $v=500.95$ and an initial normalized step about .487; reaching $v_j\le2$ takes 122 subsequent steps. The first moment decays on its own faster scale, so its transient also matters. A time constant and a specified recovery threshold are different quantities.

```python
import math
for p5_spike_beta in [.999, .95]:
    p5_spike_v = p5_spike_beta+(1-p5_spike_beta)*10000
    p5_spike_steps = math.ceil(math.log(1/(p5_spike_v-1))/math.log(p5_spike_beta))
    assert 1+(p5_spike_v-1)*p5_spike_beta**p5_spike_steps <= 2
    assert 1+(p5_spike_v-1)*p5_spike_beta**(p5_spike_steps-1) > 2
    print('beta2', p5_spike_beta, 'spike update/lr', 10.9/math.sqrt(p5_spike_v),
          'steps until v <= 2', p5_spike_steps)
```

**Exercise 5.4.** Derive the soft-thresholding operator $`\mathrm{prox}_{\eta\lambda|\cdot|}(z)`$.

*Solution.* Minimize $\lambda|x|+\frac{1}{2\eta}(x-z)^2$. For $x>0$ the derivative is $\lambda+(x-z)/\eta=0$, so $x=z-\eta\lambda$, valid when $z>\eta\lambda$. Symmetrically $x=z+\eta\lambda$ when $z<-\eta\lambda$. Otherwise zero is optimal, since the subdifferential $[-\lambda,\lambda]$ at 0 contains $z/\eta$. Hence $x=\mathrm{sign}(z)\max(|z|-\eta\lambda,0)$.

**Exercise 5.5.** Show that if $L(c\theta)=L(\theta)$ for all $c>0$, then $\theta^\top\nabla L(\theta)=0$ and $\nabla L(c\theta)=\nabla L(\theta)/c$.

*Solution.* Differentiate $L(c\theta)=L(\theta)$ with respect to $c$ at $c=1$: $\theta^\top\nabla L(\theta)=0$. Differentiate with respect to $\theta$: $c\nabla L(c\theta)=\nabla L(\theta)$. So the gradient is orthogonal to the weights, each SGD step increases $\Vert\theta\Vert$ (by Pythagoras), and a larger norm means a smaller effective step, which weight decay counteracts.

**Exercise 5.6.** A training run with AdamW, peak learning rate $3\times10^{-4}$, 2,000 warmup steps, and cosine decay over 100,000 steps is extended to 150,000 steps by continuing the cosine schedule from step 100,000. What goes wrong, and what would you do instead?

*Solution.* The cosine has already annealed to its minimum, so continuing it would either keep the learning rate at the minimum (slow progress) or, if the formula is extrapolated past $T$, raise it again along the cosine. Better: re-warm to a moderate rate and decay again, plan a WSD schedule so that a stable-phase checkpoint can be continued, or treat the extension as continued pretraining with its own warmup and decay.

**Exercise 5.7.** Compute the bf16 update threshold: for a weight equal to 0.5 and learning rate $10^{-4}$, does an Adam update survive if applied directly in bf16?

*Solution.* bf16 spacing near 0.5 is $2^{-1}\cdot2^{-7}=2^{-8}\approx0.0039$. An update of about $10^{-4}$ is far below half the spacing ($0.00195$) and rounds away. An fp32 master copy is needed.

**Exercise 5.8.** Show that with $\beta=0$ schedule-free SGD returns the uniform average of the SGD iterates, and explain why plain uniform averaging converges slowly in practice when the initial point is far from the optimum.

*Solution.* With $\beta=0$, $y_t=z_t$, so $z$ follows plain SGD, and $x_{t+1}=\frac{t}{t+1}x_t+\frac{1}{t+1}z_{t+1}$ is the running mean of $z_1,\ldots,z_{t+1}$. The mean weights the early, far-away iterates as much as the recent ones, so the average lags behind the iterates by an amount that decays only like $1/t$. Evaluating gradients at a point between $z$ and the average ($\beta>0$) lets the average itself drive the trajectory, which removes most of this lag.

### Graded practice

The first questions need only the definitions. The later ones ask for a derivation, an implementation, or a diagnosis, and are close to what interviewers ask. Try each one before reading its solution.

**Exercise 5.9 (warm-up).** For $L(x,y)=x^2+4y^2$, take two gradient descent steps from $(2,1)$ with $\eta=0.1$. Give the largest stable step size, the best fixed step size, and its contraction factor.

*Solution.* The gradient is $(2x,8y)$, so each step multiplies $x$ by $1-0.2=0.8$ and $y$ by $1-0.8=0.2$. The iterates are $(1.6,0.2)$ and $(1.28,0.04)$, and the loss goes from 8 to 2.72 to 1.645. The curvatures are 2 and 8, so the stability limit is $2/8=0.25$, the best fixed step is $2/(2+8)=0.2$, and the factor is $(8-2)/(8+2)=0.6$.

**Exercise 5.10 (warm-up).** A dataset has 50,000 examples and the batch size is 128. How many updates are there in 10 epochs, with and without dropping the last incomplete batch? What is wrong with reporting the epoch loss as the plain average of the batch losses?

*Solution.* $50{,}000/128=390.6$. Dropping the last batch gives 390 updates per epoch and 3,900 in total; keeping it gives 391 and 3,910. The last batch has only $50{,}000-390\cdot128=80$ examples, so a plain average over batches gives each of its examples a weight $128/80=1.6$ times larger than the others. Multiply each batch mean by its number of examples, add, and divide by 50,000.

**Exercise 5.11 (reading curves).** Four runs of the same model differ only in learning rate. Run A becomes NaN within 100 steps. Run B falls quickly, then flattens at a high, jittery loss. Run C falls slowly and is still falling smoothly at the end. Run D falls quickly and ends lowest. Order the learning rates, and say what you would try next with B and with C.

*Solution.* The likely order is A, B, D, C from largest to smallest. A is beyond the stability limit. B is stable but large enough for the noise floor to dominate, so decay its learning rate: if the loss drops when the rate is lowered, noise was the limit. C is limited by the number of steps, so raise its rate or train longer. The curves suggest this ordering and do not prove it. B could also be a model too small for the data, which decay would not fix, so the decay test separates the two explanations.

**Exercise 5.12 (common interview question).** SGD without momentum works well at learning rate 0.1. You switch on momentum 0.9 in PyTorch. Which learning rate gives a comparable long-run step? What if momentum then goes from 0.9 to 0.99? What if the library uses $v\leftarrow\beta v+(1-\beta)g$?

*Solution.* PyTorch's velocity tends to $g/(1-\beta)$ for a steady gradient, so the effective step is $\eta/(1-\beta)$. Matching 0.1 at $\beta=0.9$ requires $\eta=0.01$. At $\beta=0.99$ the factor is 100, so $\eta=0.001$. In the averaging convention the velocity tends to $g$ itself, and $\eta$ stays at 0.1 in both cases. The match concerns the steady state only: momentum also changes the response to noise and curvature, so a small sweep is still needed.

**Exercise 5.13 (Adam after a quiet period).** A weight has received zero gradients for a very long time, so $m=v=0$ and the bias corrections equal one. It then receives a single gradient $g>0$, followed by zeros. Ignoring $\epsilon$, find the first step and the total displacement, for $\beta_1=0.9$ and $\beta_2=0.999$. Compare $\beta_2=0.95$.

*Solution.* At the first step $m=0.1g$ and $v=0.001g^2$, so the step is $0.1/\sqrt{0.001}\approx3.16$ times $\eta$, whatever $g$ is. After $j$ more zero gradients, $m$ has been multiplied by $0.9^j$ and $\sqrt v$ by $\sqrt{0.999}^{\thinspace j}$, so the steps form a geometric series with ratio $r=0.9/\sqrt{0.999}$. The total is $3.16/(1-r)\approx31.8$ times $\eta$. With $\beta_2=0.95$ the first step is $0.1/\sqrt{0.05}\approx0.447$ and the total is about 5.8 times $\eta$. This is one reason why a rare token's embedding can jump under Adam, and why lowering $\beta_2$ calms such jumps. A real run rarely has exact zeros, and $\epsilon$ limits the effect when $g$ is tiny.

**Exercise 5.14 (weight-decay half-life).** AdamW runs with $\eta=3\times10^{-4}$ and $\lambda=0.1$. If a weight receives no gradient, after how many steps has it halved? What fraction remains after 100,000 steps?

*Solution.* Each step multiplies the weight by $1-\eta\lambda=1-3\times10^{-5}$. The half-life is $\ln2/(3\times10^{-5})\approx23{,}100$ steps, and after 100,000 steps $e^{-3}\approx0.050$ remains. With a schedule, replace $\eta t$ by the sum of the learning rates, because the decay follows the schedule.

**Exercise 5.15 (write the schedule).** Write a function for linear warmup over 2,000 steps to a peak of $3\times10^{-4}$ followed by cosine decay to zero at step 100,000. Give the learning rate at steps 1,000, 51,000 and 75,500.

*Solution.* The code below defines `p5g_lr`. Step 1,000 is halfway through warmup: $1.5\times10^{-4}$. The decay phase lasts 98,000 steps, so step 51,000 is halfway through it, the cosine is zero, and the rate is again $1.5\times10^{-4}$. Step 75,500 is three quarters through: $\tfrac12(1+\cos(0.75\pi))\approx0.146$ of the peak, about $4.4\times10^{-5}$. Two common mistakes are measuring the cosine from step 0 rather than from the end of warmup, and starting at a rate of exactly zero, which wastes the first update.

**Exercise 5.16 (coding interview).** Without a deep-learning library, implement SGD with momentum and AdamW, and train a logistic regression with both. Check your implementation against PyTorch.

*Solution.* The gradient of the mean cross-entropy is $X^\top(\sigma(Xw)-y)/n$. The two classes below keep their state between calls, which is the point the exercise tests, and the check compares 200 steps with `torch.optim`.

```python
import math, numpy as np, torch
def p5g_lr(step, peak=3e-4, warmup=2000, total=100000):
    if step < warmup: return peak * step / warmup
    progress = min(1., (step - warmup) / (total - warmup))
    return peak * .5 * (1 + math.cos(math.pi * progress))
assert np.allclose([p5g_lr(s) for s in (1000, 51000, 75500)], [1.5e-4, 1.5e-4, 4.393e-5], rtol=1e-3)

class P5gMomentum:
    def __init__(self, lr, beta=.9): self.lr, self.beta, self.v = lr, beta, 0.
    def step(self, w, g):
        self.v = self.beta * self.v + g
        return w - self.lr * self.v
class P5gAdamW:
    def __init__(self, lr, b1=.9, b2=.999, eps=1e-8, wd=.01):
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, b1, b2, eps, wd
        self.m = self.v = 0.; self.t = 0
    def step(self, w, g):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mhat, vhat = self.m / (1 - self.b1**self.t), self.v / (1 - self.b2**self.t)
        return w - self.lr * (mhat / (np.sqrt(vhat) + self.eps) + self.wd * w)

p5g_rng = np.random.default_rng(5)
p5g_X = p5g_rng.normal(size=(400, 5)) * np.array([1., 3., .3, 1., 1.])
p5g_true = np.array([1., -.5, 2., 0., .5])
p5g_y = (p5g_rng.random(400) < 1 / (1 + np.exp(-p5g_X @ p5g_true))).astype(float)
def p5g_loss_grad(w):
    z = p5g_X @ w; p = 1 / (1 + np.exp(-z))
    return np.mean(np.logaddexp(0, z) - p5g_y * z), p5g_X.T @ (p - p5g_y) / len(p5g_y)
for name, mine, make in [('momentum', P5gMomentum(.1), lambda w: torch.optim.SGD([w], lr=.1, momentum=.9)),
                         ('AdamW', P5gAdamW(.05), lambda w: torch.optim.AdamW([w], lr=.05, weight_decay=.01))]:
    w = np.zeros(5); tw = torch.zeros(5, dtype=torch.float64, requires_grad=True); opt = make(tw)
    tX, ty = torch.tensor(p5g_X), torch.tensor(p5g_y)
    for _ in range(200):
        w = mine.step(w, p5g_loss_grad(w)[1])
        opt.zero_grad(); torch.nn.functional.binary_cross_entropy_with_logits(tX @ tw, ty).backward(); opt.step()
    assert np.allclose(w, tw.detach().numpy(), atol=1e-8)
    print(f'{name}: loss {p5g_loss_grad(np.zeros(5))[0]:.4f} -> {p5g_loss_grad(w)[0]:.4f}, matches torch')
```

**Exercise 5.17 (batch size and money).** The gradient noise scale of a run is about 4,096. You can move from batch 1,024 to batch 4,096 by using four times as many devices. In the one-step model of this chapter, how much faster does training finish, and how much more compute does it use? What happens with another factor of four?

*Solution.* Steps are proportional to $1+B_{\text{noise}}/B$, which goes from 5 to 2: training finishes 2.5 times faster if the time per step stays the same. Examples are proportional to $B+B_{\text{noise}}$, which goes from 5,120 to 8,192: 1.6 times more compute. At batch 16,384 the step factor is 1.25, another 1.6 times faster, while compute grows from 8,192 to 20,480, another 2.5 times. The choice depends on the price of time. The noise scale should be measured again later in training, because it usually grows.

**Exercise 5.18 (hard: how large can an Adam step be?).** Show that without bias correction and $\epsilon$, $|m_t|/\sqrt{v_t}\le\frac{1-\beta_1}{\sqrt{1-\beta_2}}\cdot\frac1{\sqrt{1-\beta_1^2/\beta_2}}$ whenever $\beta_1^2<\beta_2$, for every gradient history. Evaluate it for the default values, and describe a history that attains it.

*Solution.* Starting from zero states, $m_t=(1-\beta_1)\sum_k\beta_1^kg_{t-k}$ and $v_t=(1-\beta_2)\sum_k\beta_2^kg_{t-k}^2$. Write each term of $m_t$ as $(\beta_1/\sqrt{\beta_2})^k\cdot\sqrt{\beta_2}^{\thinspace k}g_{t-k}$ and apply the Cauchy-Schwarz inequality:

```math
\Big|\sum_k\beta_1^kg_{t-k}\Big|\le\sqrt{\sum_k\Big(\frac{\beta_1^2}{\beta_2}\Big)^k}\thinspace\sqrt{\sum_k\beta_2^kg_{t-k}^2}
\le\frac1{\sqrt{1-\beta_1^2/\beta_2}}\sqrt{\frac{v_t}{1-\beta_2}}.
```

Multiply by $1-\beta_1$ to finish. For $\beta_1=0.9$ and $\beta_2=0.999$ the bound is $3.162\times2.299\approx7.27$. Equality in Cauchy-Schwarz needs $g_{t-k}$ proportional to $(\beta_1/\beta_2)^k$: gradients that grow by the factor $\beta_2/\beta_1=1.11$ at every step, which is what the start of a divergence looks like. With $\beta_2=0.95$ the bound falls to 1.16. So "Adam's step is about $\eta$" is a statement about typical histories. The guaranteed limit is several times larger.

**Exercise 5.19 (hard: interpolation).** Suppose $Aw^\ast=b$ has an exact solution, and every row $a_i$ of the $N\times d$ matrix $A$ has unit length. SGD picks a random row and updates $w\leftarrow w-(a_i^\top w-b_i)a_i$. Show that the error shrinks linearly in expectation, with no decay of the step size.

*Solution.* Let $e=w-w^\ast$. Because $b_i=a_i^\top w^\ast$, the new error is $e-(a_i^\top e)a_i$, the projection of $e$ orthogonal to $a_i$. By Pythagoras its squared length is $\Vert e\Vert^2-(a_i^\top e)^2$. Averaging over the $N$ rows,

```math
\mathbb E\Vert e_{\text{new}}\Vert^2=\Vert e\Vert^2-\frac{\Vert Ae\Vert^2}N\le\Big(1-\frac{\sigma_{\min}(A)^2}N\Big)\Vert e\Vert^2 .
```

If $A$ has full column rank the factor is below one, so the error decreases geometrically. (This is the randomized Kaczmarz method.) The noise vanishes at the solution because every example has zero residual there. If the system were inconsistent, the residuals at the best $w$ would not all be zero, and the noise floor of this chapter would return.

**Exercise 5.20 (hard: escaping a saddle).** On $L(x,y)=\tfrac12(x^2-y^2)$, start gradient descent at $(1,10^{-6})$ with $\eta=0.1$. How many steps pass until $|y|\ge1$? What happens from $(1,0)$? What does Newton's method do?

*Solution.* The updates are $x\leftarrow0.9x$ and $y\leftarrow1.1y$. We need $1.1^t\ge10^6$, so $t\ge\ln10^6/\ln1.1=144.95$, that is 145 steps. For most of them the loss curve looks flat, close to zero, and the run seems to have converged. Starting with $y$ exactly zero, gradient descent converges to the saddle; any perturbation, including gradient noise, breaks this, and the escape time grows only with the logarithm of how small the perturbation is. Newton's method jumps to the saddle in one step from any starting point, because it looks for a stationary point of any kind.

**Exercise 5.21 (hard: project onto the simplex).** Use the KKT conditions to derive the Euclidean projection of $v$ onto the probability simplex, and project $v=(0.8,0.6,-0.2)$.

*Solution.* Minimize $\tfrac12\Vert p-v\Vert^2$ subject to $\sum_ip_i=1$ and $p_i\ge0$. With multipliers $\theta$ for the sum and $\lambda_i\ge0$ for $-p_i\le0$, stationarity gives $p_i-v_i+\theta-\lambda_i=0$. If $p_i>0$, then $\lambda_i=0$ and $p_i=v_i-\theta$. If $p_i=0$, then $\lambda_i=\theta-v_i\ge0$, so $v_i\le\theta$. Both cases read $p_i=\max(v_i-\theta,0)$, and $\theta$ is fixed by the sum. Suppose the two largest entries stay positive: $0.8+0.6-2\theta=1$ gives $\theta=0.2$ and $p=(0.6,0.4,0)$. The guess is consistent, because $-0.2\le\theta$. Unlike softmax, this projection produces exact zeros.

**Exercise 5.22 (hard: why natural gradient ignores the parameterization).** A Bernoulli model with probability $p$ can be parameterized by $p$ or by the logit $z$, where $p=\sigma(z)$. Let $g_p$ be the derivative of the loss with respect to $p$. Compare the first-order change of $p$ caused by a small step $\eta$ of ordinary and of natural gradient descent in the two parameterizations.

*Solution.* By the chain rule $g_z=p(1-p)g_p$, since $dp/dz=p(1-p)$. An ordinary step in $p$ changes $p$ by $-\eta g_p$. An ordinary step in $z$ changes $z$ by $-\eta g_z$, and hence $p$ by $-\eta p^2(1-p)^2g_p$. At $p=0.01$ these differ by a factor of about 10,000. The Fisher information is $F_p=1/(p(1-p))$ in the first parameterization and $F_z=p(1-p)$ in the second. A natural step in $p$ changes $p$ by $-\eta p(1-p)g_p$. A natural step in $z$ changes $z$ by $-\eta g_z/F_z=-\eta g_p$, and hence $p$ by $-\eta p(1-p)g_p$. The two agree to first order in $\eta$.

**Exercise 5.23 (debugging).** A team moves from batch 256 on one large GPU to gradient accumulation over 8 microbatches of 32 on a small one. They call `backward()` on each microbatch's mean loss and never divide by 8. With SGD the run diverges. With AdamW it looks almost normal, but gradient-norm clipping at 1.0 now triggers on nearly every step. Explain all three observations.

*Solution.* PyTorch adds gradients across `backward()` calls, so the accumulated gradient is the sum of 8 means, 8 times the intended average. SGD's step is proportional to the gradient, so its learning rate is effectively 8 times larger and can cross the stability limit. AdamW divides by the root of the second moment, which also grew by 8, so the constant factor cancels except for $\epsilon$. Clipping looks at the gradient before that normalization: a threshold of 1.0 on a gradient 8 times too long acts like a threshold of 0.125 on the correct one. The fix is to divide each microbatch loss by 8, or by the global token count when the counts differ. The lesson is that an optimizer that hides a scale bug does not remove it.

The next block checks the numbers used in these solutions.

```python
import math, numpy as np
# 5.9 and 5.10
p5g_w = np.array([2., 1.]); p5g_losses = []
for _ in range(3): p5g_losses.append(p5g_w[0]**2 + 4*p5g_w[1]**2); p5g_w = p5g_w * np.array([.8, .2])
assert np.allclose(p5g_losses, [8, 2.72, 1.6448])
assert 50000 // 128 == 390 and math.ceil(50000 / 128) == 391 and 50000 - 390 * 128 == 80
# 5.13: one gradient after a long quiet period
for b2, first, total in [(.999, 3.162, 31.8), (.95, .447, 5.84)]:
    m, v, steps = 0., 0., []
    for t in range(2000):
        g = 7. if t == 0 else 0.
        m, v = .9*m + .1*g, b2*v + (1 - b2)*g*g; steps.append(m / math.sqrt(v))
    assert abs(steps[0] - first) < 1e-3 and abs(sum(steps) - total) < .05
# 5.14, 5.17
assert round(math.log(2) / 3e-5) == 23105 and abs((1 - 3e-5)**100000 - .0498) < 1e-4
assert [1 + 4096 / B for B in (1024, 4096, 16384)] == [5, 2, 1.25]
# 5.18: the bound holds for random histories and is approached by growing gradients
p5g_bound = lambda b1, b2: (1 - b1) / math.sqrt(1 - b2) / math.sqrt(1 - b1*b1/b2)
def p5g_ratio(gs, b1=.9, b2=.999):
    m = v = 0.
    for g in gs: m, v = b1*m + (1 - b1)*g, b2*v + (1 - b2)*g*g
    return abs(m) / math.sqrt(v)
p5g_r = np.random.default_rng(0)
assert max(p5g_ratio(p5g_r.standard_t(1.5, size=60)) for _ in range(5000)) <= p5g_bound(.9, .999)
p5g_worst = p5g_ratio([(.999/.9)**k for k in range(300)])
assert abs(p5g_bound(.9, .999) - 7.27) < .01 and abs(p5g_worst - 7.27) < .01 and abs(p5g_bound(.9, .95) - 1.165) < .01
# 5.19: exact expectation over rows, and its bound
p5g_A = p5g_r.normal(size=(30, 4)); p5g_A /= np.linalg.norm(p5g_A, axis=1, keepdims=True)
p5g_e = p5g_r.normal(size=4)
p5g_new = np.mean([np.sum((p5g_e - (a @ p5g_e) * a)**2) for a in p5g_A])
p5g_fac = 1 - np.linalg.svd(p5g_A, compute_uv=False)[-1]**2 / 30
assert np.isclose(p5g_new, p5g_e @ p5g_e - np.sum((p5g_A @ p5g_e)**2) / 30) and p5g_new <= p5g_fac * (p5g_e @ p5g_e)
# 5.20, 5.21
assert math.ceil(math.log(1e6) / math.log(1.1)) == 145
assert np.allclose(np.maximum(np.array([.8, .6, -.2]) - .2, 0), [.6, .4, 0])
# 5.22: a small natural step changes p equally in both parameterizations
p5g_p, p5g_gp, p5g_eta = .01, 3., 1e-6
p5g_sig = lambda z: 1 / (1 + math.exp(-z)); p5g_z = math.log(p5g_p / (1 - p5g_p))
p5g_dp = -p5g_eta * p5g_p * (1 - p5g_p) * p5g_gp
assert math.isclose(p5g_sig(p5g_z - p5g_eta * p5g_gp) - p5g_p, p5g_dp, rel_tol=1e-4)
assert abs(1 / (p5g_p * (1 - p5g_p))**2 - 10203) < 1
print('Practice checks pass: Adam bound', round(p5g_bound(.9, .999), 3), 'attained', round(p5g_worst, 3), 'Kaczmarz factor', round(p5g_fac, 3))
```

**Exercise 5.24 (debugging, common).** You add an EMA of the weights with $\beta=0.9999$ to a 2,000-step fine-tuning run. The live weights reach 91% validation accuracy, and the averaged weights reach 74%, close to the model before fine-tuning. Is the EMA code wrong?

*Solution.* Probably not. After 2,000 steps the starting weights still have weight $0.9999^{2000}\approx0.82$, so the average is mostly the original model. Choose $\beta$ from the length of the run. An average over about the last 5% of steps, 100 of them, needs $1/(1-\beta)=100$, so $\beta=0.99$, for which the initial weight is $0.99^{2000}\approx2\times10^{-9}$. To rule out a bug, set $\beta=0$ and check that the averaged model equals the live one, then check that buffers such as BatchNorm statistics are copied.

**Exercise 5.25 (hard).** Derive the variance factor $(1-\beta)/(1+\beta)$ for an exponential average of independent noise with variance $v$. What does it become when the noise follows $e_t=ae_{t-1}+\xi_t$, with correlation $a$ between consecutive steps?

*Solution.* In the long run the average is the sum of $(1-\beta)\beta^ke_{t-k}$ over $k\ge0$. For independent terms the variances add:

```math
v(1-\beta)^2\sum_{k\ge0}\beta^{2k}=v\frac{(1-\beta)^2}{1-\beta^2}=v\frac{1-\beta}{1+\beta}.
```

With correlated noise, the covariance at distance $j$ is $va^j$. Each pair of terms $j$ steps apart contributes twice, so the factor is multiplied by $1+2\sum_{j\ge1}(a\beta)^j=(1+a\beta)/(1-a\beta)$. For $\beta=0.99$ and $a=0.9$ this multiplier is $1.891/0.109\approx17.3$. The variance is then 8.7% of $v$, not 0.5%. This is why averaging weights that move slowly helps less than the independent formula suggests.

```python
import numpy as np
assert round(0.9999**2000, 2) == 0.82 and 0.99**2000 < 2e-9                                     # 5.24
s5_beta, s5_a = 0.99, 0.9; s5_k = np.arange(6000); s5_wt = (1 - s5_beta) * s5_beta**s5_k         # 5.25
s5_var = s5_wt @ (s5_a ** np.abs(s5_k[:, None] - s5_k)) @ s5_wt
s5_formula = (1 - s5_beta) / (1 + s5_beta) * (1 + s5_a * s5_beta) / (1 - s5_a * s5_beta)
assert np.isclose(s5_var, s5_formula); print(f"correlated noise: variance factor {s5_formula:.3f}")
```

## Fundamentals and follow-up

### Gradient steps and stability

**Fundamentals.** Minimize $f(w)=\tfrac12w^2$. Starting from $w=4$, take one gradient descent step of size $\eta=1/4$.

**Follow-up.** For $f(w)=\tfrac12aw^2$ with curvature $a>0$, find the constant positive step sizes that converge to zero from every starting point. Explain the boundary.

### Worked solutions

**Fundamentals.** The derivative is $f'(w)=w$. Subtracting $\eta f'(4)$ gives $w=4-1=3$. The objective falls from 8 to $9/2$.

**Follow-up.** The derivative is $aw$. Each step multiplies the current iterate by $1-\eta a$, where $\eta$ is the step size. Repeated multiplication tends to zero exactly when $|1-\eta a|<1$, or $0< \eta<2/a$. At $\eta=2/a$, a nonzero iterate alternates sign with constant magnitude.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

*Algorithms for Optimization* ([B06](source:B06)) covers line search, first- and second-order methods, and constrained optimization with clear pseudocode. The CS229 convex-optimization notes ([S16](source:S16), [S17](source:S17)) summarize convexity, Lagrangians, and KKT conditions. Boyd and Vandenberghe, *Convex Optimization* (freely available), is the standard text; Nocedal and Wright, *Numerical Optimization*, covers quasi-Newton and trust-region methods. Bottou, Curtis, and Nocedal, "Optimization methods for large-scale machine learning" (SIAM Review, 2018), surveys SGD theory. The MIT 6.7960 lecture on scaling rules for optimization ([B03](source:B03)) and *Understanding Deep Learning*, chapters 6 and 7 ([B01](source:B01)), give the deep-learning perspective. Primary sources: Kingma and Ba (2015) for Adam; Reddi, Kale, and Kumar (2018) for its nonconvergence; Loshchilov and Hutter (2019) for AdamW; McCandlish et al. (2018) for the gradient noise scale; Cohen et al. (2021) for the edge of stability; Martens and Grosse (2015) for K-FAC; Yang et al. (2021) for $\mu\mathrm{P}$. Schedule-free optimization: Defazio et al., "The road less scheduled" (NeurIPS 2024).
