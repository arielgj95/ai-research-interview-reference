# Scientific machine learning

Suppose a simulator predicts the temperature along a metal rod. If we need predictions for thousands of material settings, running the same numerical solver each time may be too expensive. A learned model can approximate those runs, but we need to know why its answer is wrong when it disagrees. The solver could be inaccurate, the physical model could omit an effect, or the learned approximation could have failed. We will use equations with known solutions to tell those cases apart and to see what the physics contributes to training.

## Surrogate models

A simulator maps inputs $\lambda$ (material parameters, boundary conditions, or design variables) to outputs $u$, often at a cost of hours per run. A **surrogate** $\hat u=f_\theta(\lambda)$ learned from a set of simulations makes design optimization, uncertainty propagation, and real-time control feasible. The design questions are the usual ones of supervised learning, made sharper by small data. How should the training inputs be sampled (space-filling Latin hypercube or Sobol designs, or adaptive sampling where the surrogate is uncertain, as in Bayesian optimization, Chapter 55)? How far does the surrogate extrapolate, given that outside the sampled region it can be physically implausible even with low in-distribution error? And does it need calibrated uncertainty (Gaussian processes for small data, ensembles for larger data)? Reduced-order models are a classical relative. Proper orthogonal decomposition takes the SVD of solution snapshots (Chapter 1), keeps the leading modes, and evolves their coefficients by projecting the equations, or learns the coefficient dynamics.

## Physics-informed neural networks

Consider a PDE $\mathcal{N}[u]{}(x,t)=0$ on a domain with boundary and initial conditions $\mathcal{B}[u]=0$. A PINN (Raissi, Perdikaris, and Karniadakis, 2019) represents the solution by a network $u_\theta(x,t)$ and minimizes

```math
\mathcal{L}(\theta)=\lambda_r\frac1{N_r}\sum_{j}\big|\mathcal{N}[u_\theta]{}(x_j,t_j)\big|^2+\lambda_b\frac1{N_b}\sum_{j}\big|\mathcal{B}[u_\theta]{}(x^b_j,t^b_j)\big|^2+\lambda_d\frac1{N_d}\sum_j\big|u_\theta(x^d_j,t^d_j)-u_j\big|^2,
```

over residual (collocation) points, boundary and initial points, and optional measurements. Automatic differentiation computes derivatives of the network at the chosen points up to floating-point error. It does not estimate how well those derivatives approximate the solution throughout the domain. For the heat equation $\partial_tu=\alpha\partial_{xx}u$, the residual is $r_\theta=\partial_tu_\theta-\alpha\partial_{xx}u_\theta$. For this pointwise second-order residual, choose an architecture with meaningful second derivatives, such as a tanh network. A piecewise-linear ReLU network has zero second derivative away from its kinks, so a strong-form diffusion residual can be misleading. A weak formulation uses integrals and can work with different regularity assumptions.

**Where PINNs help, and where they do not.** PINNs are mesh-free, handle irregular domains and high dimensions in principle, and combine sparse noisy data with physics naturally. They are attractive for **inverse problems**, where an unknown coefficient (such as $\alpha$) is a trainable parameter inferred from data and physics together. For **forward** problems that classical solvers handle (finite differences, finite elements, or spectral methods), PINNs are usually much slower and less accurate, and they come with no convergence guarantees. The comparison should always be made (the laboratory makes it, and McGreivy and Hakim, 2024, document weak baselines in the literature). Known failure modes are spectral bias against high-frequency solutions (Chapter 51), stiff and multiscale problems, imbalance between loss terms whose gradients differ by orders of magnitude (addressed by adaptive weighting, Wang et al., 2021), causality violations in time-dependent problems (the network fits later times before earlier ones are right, addressed by causal weighting or time marching), discontinuities and shocks, and ill-conditioned optimization landscapes (Krishnapriyan et al., 2021). Hard constraints, which build boundary conditions into the architecture, for example $`u_\theta=g(x)+d(x)\thinspace \mathrm{NN}_\theta(x)`$ with $d$ vanishing on the boundary, remove one loss term and its balancing problem.

## Neural operators

A network fitted to one initial condition ordinarily represents that solution only. To reuse a model across a range of initial conditions or coefficients, supply those quantities as inputs and train over the desired family of problems. A **neural operator** learns the solution operator $\mathcal{G}:a(\cdot)\mapsto u(\cdot)$ that maps input functions (coefficient fields, initial conditions, or forcing) to solution functions, from many solved instances, so that a new instance costs one forward pass.

**DeepONet** (Lu et al., 2021) is motivated by a universal approximation theorem for operators. A branch network encodes the input function from its values at fixed sensor locations into coefficients $b_k(a)$, and a trunk network encodes the query location into basis functions $t_k(y)$: $\mathcal{G}(a)(y)\approx\sum_kb_k(a)t_k(y)$.

**The Fourier neural operator** (Li et al., 2021) lifts the input to a channel dimension and applies layers

```math
v_{l+1}(x)=\sigma\Big(Wv_l(x)+\mathcal{F}^{-1}\big(R_l\cdot\mathcal{F}[v_l]\big)(x)\Big),
```

where $\mathcal{F}$ is the FFT over space, $R_l$ is a learned complex-valued multiplier applied to the lowest $k_{\max}$ modes (truncating the rest), and $W$ is a pointwise linear map that also carries the high frequencies. A spectral multiplication is a global convolution, so every layer has a global receptive field at $O(n\log n)$ cost. If the physical domain, grid convention and Fourier normalization match, the same learned multipliers can be evaluated on another grid that supports the retained modes. That is a statement about parameter reuse. The discretization error and the solutions the model can represent still depend on the resolution, boundary treatment and sampled input. One can train on coarse grids and evaluate on finer ones, with the caveat that the truncated modes limit how much new fine-scale detail the model can produce. For linear, translation-invariant PDEs such as the heat equation, the true solution operator is exactly a Fourier multiplier, $\hat u_k(T)=\hat u_k(0)e^{-\alpha(2\pi k)^2T}$ on a unit periodic domain, which the laboratory uses to check that an FNO learns it and generalizes across resolution. FNOs have been applied to turbulent flow, weather forecasting (FourCastNet), and subsurface flow. Graph neural operators and Transformers on meshes handle irregular geometries, and data-driven weather models (GraphCast and GenCast) now compete with numerical weather prediction on many metrics.

**Evaluation pitfalls.** Report relative $L^2$ error on held-out instances drawn from the same distribution of inputs, and separately out of distribution (different coefficient ranges, longer rollouts, and finer resolution). Long autoregressive rollouts accumulate error and can drift off the physical manifold, which one-step errors do not reveal. Compare speed and accuracy against a classical solver run at matched accuracy, not against a fine-resolution solver at its most expensive setting.

## System identification

Given trajectories $x(t)$ (and controls $`u(t)`$), system identification infers the dynamics $\dot x=f(x,u)$.

**Neural ODEs** (Chen et al., 2018) parameterize $f_\theta$ with a network and integrate with a numerical ODE solver, training by differentiating the loss on predicted trajectories. Backpropagating through the solver's steps costs memory proportional to the number of steps. The **adjoint method** instead solves a second ODE backward in time for the adjoint state $a(t)=\partial L/\partial x(t)$, with $\dot a=-a^\top\partial f/\partial x$, and accumulates parameter gradients $\int a^\top\partial f/\partial\theta\thinspace dt$, at constant memory. Reconstructing $x(t)$ backward can be numerically unstable for stiff or chaotic systems, so checkpointed or "discretize-then-optimize" gradients are often more accurate. Neural ODEs extend to controlled systems, augmented states, and latent ODEs for irregularly sampled series. **Universal differential equations** keep known physics and learn only the missing terms, $`\dot x=f_{\text{known}}(x)+\mathrm{NN}_\theta(x)`$, which is far more data-efficient.

**SINDy** (sparse identification of nonlinear dynamics; Brunton, Proctor, and Kutz, 2016) assumes that $f$ is a sparse combination of candidate functions $\Theta(x)=[1,x,y,x^2,xy,\dots,\sin x,\dots]$, and solves $\dot X\approx\Theta(X)\Xi$ for a sparse coefficient matrix by sequentially thresholded least squares or LASSO (Chapter 7). When the true dynamics have a simple symbolic form in the library, it recovers interpretable equations from little data. It needs derivative estimates, which noise corrupts (total-variation regularized differentiation or weak formulations help), and a library that contains the right terms.

## Differentiable simulation

When a simulator is written in a differentiable framework (JAX, PyTorch, Warp, or Taichi), gradients of outcomes with respect to parameters, initial conditions, or controls are available by automatic differentiation. That enables gradient-based design (aerodynamic shapes and soft robots), inverse problems (inferring material parameters from observed deformations), system identification, and model-based control and reinforcement learning (Chapter 30). Several issues arise. Memory grows with the number of steps, which is managed with checkpointing (Chapter 40) or adjoints. Gradients through chaotic dynamics explode exponentially with the horizon, because the sensitivity to initial conditions is exactly that, so short horizons, truncated backpropagation, or smoothed objectives are needed. Contact and collisions are discontinuous, giving zero or uninformative gradients, which requires smoothed contact models or randomized-smoothing gradient estimators. Implicit solvers are differentiated with the implicit function theorem: at a solution of $g(x,\theta)=0$, $\partial x/\partial\theta=-(\partial g/\partial x)^{-1}\partial g/\partial\theta$, without unrolling solver iterations.

## Structure preservation

**Conservation and symplecticity.** A Hamiltonian system with energy $H(q,p)$ evolves as $\dot q=\partial H/\partial p$ and $\dot p=-\partial H/\partial q$. It conserves $H$ and preserves the canonical phase-space geometry, a property called symplecticity. Volume preservation follows from symplecticity. A generic learned vector field violates both, so learned dynamics gain or lose energy over long rollouts. **Hamiltonian neural networks** (Greydanus et al., 2019) learn a scalar $H_\theta(q,p)$ and obtain dynamics from its gradients, so that the learned flow conserves the learned energy exactly. Lagrangian networks do the same from a learned Lagrangian, and port-Hamiltonian models add dissipation and control. The integrator matters too. Explicit Euler applied to a harmonic oscillator multiplies the energy by $1+h^2\omega^2$ every step, so it spirals outward. **Symplectic integrators** (symplectic Euler, leapfrog, and Störmer–Verlet) preserve the Hamiltonian phase-space structure. For the stable oscillator example below, an appropriate modified quadratic energy is conserved. More general long-time energy estimates require assumptions on the Hamiltonian and the step size. The laboratory shows both.

**Symmetry.** Rotation and translation invariance of physical laws motivates the equivariant architectures of Chapter 49, and forces derived as negative gradients of an invariant learned energy are conservative by construction. That is essential for stable molecular dynamics with machine-learned interatomic potentials.

**Dimensional analysis.** Physical inputs carry units, and a model that adds a length to a time is meaningless. By the Buckingham Π theorem, a physical relation among $n$ variables involving $k$ independent dimensions can be written in terms of $n-k$ dimensionless groups (such as the Reynolds number). Learning in dimensionless variables reduces the input dimension and makes the model generalize across scales. Inputs and outputs should also be normalized consistently and in physically meaningful ways, for example by characteristic scales rather than by dataset statistics alone.

## Verification, validation, and uncertainty

**Verification** asks whether the implementation correctly solves the stated mathematical model. It is checked by convergence tests under refinement against known solutions (the error of a second-order scheme should fall fourfold when the grid spacing halves), by manufactured solutions (choose $u$, compute the forcing that makes it exact, and check that the solver recovers it), and by conservation checks. **Validation** asks whether the model represents reality, using experimental data independent of calibration. Uncertainty in scientific predictions comes from measurement noise, unknown parameters, model-form error (the equations are approximate), numerical discretization error, and, for learned components, epistemic uncertainty from limited training data (Chapter 55). A surrogate trained on simulation data inherits the simulator's model-form error, which no amount of training removes. Reporting must separate these sources. A machine-learning claim in science ("10,000 times faster than the solver") should state the accuracy at which speed is compared, the hardware, the inclusion or exclusion of training and data-generation cost, and the out-of-distribution behaviour.

## Mechanisms in depth: numerical analysis that learned models inherit

Scientific-ML interviews often test whether a candidate knows the numerical analysis that a learned model cannot escape: why a PINN loss is badly conditioned, how to verify that a solver converges at its stated order, how small one-step errors grow in long rollouts, why some integrators conserve energy and others do not, and what "resolution invariance" of a neural operator does and does not mean. This section derives those facts on problems with known solutions.

### Why PINN losses are badly conditioned

Consider the one-dimensional Poisson problem $u''=f$ and a candidate solution containing the mode $\sin(kx)$ with amplitude $a$. The residual term of the PINN loss contains $(u''-f)^2$, and the mode contributes $a^2k^4\sin^2(kx)$ to $(u'')^2$, while the data or boundary terms contain $u$ itself and see the mode with weight proportional to $a^2$. The two loss terms therefore weight a mode of wavenumber $k$ in ratio about $k^4$. For a solution with features at $k=1$ and $k=20$, the residual term's curvature in the high-frequency direction is $20^4=160{,}000$ times that in the low-frequency direction. Gradient descent on such a loss is stiff: a learning rate small enough to be stable for the high-frequency residual makes progress on the boundary term extremely slowly, and the two terms' gradients can differ by orders of magnitude (Wang, Teng and Perdikaris, 2021).

Network spectral bias compounds the problem in the opposite direction: multilayer perceptrons fit low frequencies first, so high-frequency components of the solution are learned slowly even when the loss weights them heavily. Remedies attack the conditioning rather than the symptoms: adaptive weighting of the loss terms based on gradient statistics, Fourier-feature input embeddings that let the network represent high frequencies, hard enforcement of boundary conditions by construction (for example $u_\theta(x)=x(1-x)N_\theta(x)$ on $[0,1]$ with zero boundary values), and curriculum or domain decomposition for multiscale problems. None of these makes a PINN competitive with a classical solver on a standard forward problem; they make it trainable for the inverse and data-assimilation problems where it is useful.

### Verifying the order of a numerical method

Suppose a numerical method uses a grid spacing $h$ and the error measured in a fixed norm is $e(h)\approx Ch^p$ for sufficiently small $h$, with $C>0$. Use the same physical problem and boundary conditions on each grid. If you halve $h$, the leading error becomes $C(h/2)^p$ and the ratio $e(h)/e(h/2)$ is about $2^p$. This suggests the order estimate $\hat p=\log_2[e(h)/e(h/2)]$. For example, errors $0.0040$ and $0.0010$ give a ratio of 4 and estimated order 2. A single pair of runs can be misleading if the leading error has not yet come to dominate.

For a concrete stencil, approximate the second derivative of a smooth $u$ at $x$ by evaluating it at $x-h$, $x$, and $x+h$. Taylor expansion through degree five gives, for bounded sixth derivative near $x$,

```math
u(x\pm h)=u(x)\pm hu'(x)+\frac{h^2}2 u''(x)
 \pm\frac{h^3}6u^{(3)}(x)+\frac{h^4}{24}u^{(4)}(x)
 \pm\frac{h^5}{120}u^{(5)}(x)+O(h^6).
```

Add the expansions and subtract $2u(x)$. The odd powers cancel because the two sample locations are symmetric. Dividing by $h^2$ gives

```math
\frac{u(x+h)-2u(x)+u(x-h)}{h^2}
 =u''(x)+\frac{h^2}{12}u^{(4)}(x)+O(h^4).
```

The leading approximation error is proportional to $h^2$ when the fourth derivative is nonzero. Near a boundary the code may use a different stencil, and its error can determine the observed order of the full method. At very small $h$, the stencil subtracts nearly equal floating-point numbers and amplifies their roundoff by dividing by $h^2$, so error can stop decreasing even for a correct implementation.

**Manufactured solution.** To exercise an entire heat solver, choose the exact temperature $u(x,t)=e^{-t}\sin(\pi x)$ on $0\le x\le1$, $t\ge0$. At the ends, $u$ is zero, and initially $u(x,0)=\sin(\pi x)$. Its derivatives are $u_t=-e^{-t}\sin(\pi x)$ and $u_{xx}=-\pi^2 e^{-t}\sin(\pi x)$. A solver for $u_t=\alpha u_{xx}+f$ must therefore use

```math
f(x,t)=u_t-\alpha u_{xx}=(\alpha\pi^2-1)e^{-t}\sin(\pi x).
```

Run with that forcing and the stated initial and boundary values. Compare the simulated temperatures with the exact ones at the same physical times. To measure spatial order, choose time steps small enough that time-discretization error is negligible compared with the spatial error, or derive how the two errors scale under simultaneous refinement. This verifies the solver on a problem with known answers. Comparison with real temperature data addresses a different question about how well the equations describe the rod.

### Verify a heat solver with a known solution

On a periodic interval of length one, consider $u_t=a u_{xx}$ for diffusivity $a>0$. Choose $u(x,0)=\cos(2\pi x)$. Differentiating twice in space gives $u_{xx}=-(2\pi)^2u$, so $u(x,t)=e^{-a(2\pi)^2t}\cos(2\pi x)$ satisfies the equation and the initial condition. This is a known solution you can compare with a numerical implementation at every grid location.

The zero function also gives $u_t-a u_{xx}=0$ at every point. It gives the wrong answer for these initial data, since at $x=0$ the specified starting temperature is 1. This is a useful diagnostic for a model trained with a differential-equation residual. Check the initial condition, boundary conditions and pointwise error against the known solution separately. Small residuals at sampled interior points alone would give the zero function full marks.

For forward Euler with a centered second difference, let $\Delta x$ be the grid spacing, $\Delta t$ the time step and $r=a\Delta t/\Delta x^2$. The update is $u_i^{n+1}=u_i^n+r(u_{i-1}^n-2u_i^n+u_{i+1}^n)$ with indices wrapped around the grid. A Fourier component $e^{\mathrm i i\theta}$ is multiplied by $1-4r\sin^2(\theta/2)$. This follows by adding the multipliers $e^{\mathrm i\theta}$ and $e^{-\mathrm i\theta}$ from the two neighbors. Requiring the multiplier’s magnitude to be at most one for every mode gives $0\le r\le1/2$. Refine the grid with $\Delta t$ proportional to $\Delta x^2$ to keep that ratio fixed. If the smooth solution and final time are held fixed, the first-order time error and second-order spatial error then both scale like $\Delta x^2$.

Matching this solution checks the discretization in a controlled setting. It does not show that a chosen diffusivity, boundary condition or observation model describes a physical system. That requires an independent comparison with measurements.

### Conserve what crosses a cell face

For a composite rod with constant heat capacity per unit volume, use $u_t=-\partial_x F$, with heat flux $F=-a(x)u_x$ and a positive, possibly discontinuous diffusivity $a$. A cell average $U_i$ represents the integral of $u$ over cell $i$ divided by its width $h$. Integrate the equation over the cell. The derivative of the integral is the flux entering the left face minus the flux leaving the right face. With an explicit time step $\Delta t$,

```math
U_i^{n+1}=U_i^n+\frac{\Delta t}{h}
  \left(F_{i-1/2}^n-F_{i+1/2}^n\right).
```

A single flux value at each shared face appears with opposite signs in the two neighbouring updates. Summing the equations yields

```math
h\sum_i(U_i^{n+1}-U_i^n)=\Delta t\left(F_{\mathrm{left}}^n-F_{\mathrm{right}}^n\right).
```

The total stays constant for insulated ends or periodic boundaries, up to rounding. When a boundary supplies heat, the total changes by the integrated boundary flux. A learned model can preserve this cancellation by predicting one flux per face and applying the balance equation. Estimating both sides of each interior flux independently leaves no reason for their contributions to cancel. [FiPy finite-volume discretization](https://pages.nist.gov/fipy/en/stable/numerical/discret.html).

### Handle a material interface

Assume a sharp interface at the face between two equal-width cells with diffusivities $a_L$ and $a_R$. To approximate its flux, let temperature change linearly on each side between the cell-center temperature and an unknown interface temperature. In a steady local balance the flux is the same on both sides. A flux $F$ causes a drop of $F(h/2)/a_L$ across the left half and $F(h/2)/a_R$ across the right half. Therefore

```math
F=\frac{U_L-U_R}{(h/2)/a_L+(h/2)/a_R}
=-a_{\mathrm{face}}\frac{U_R-U_L}{h},
\qquad
a_{\mathrm{face}}=\frac{2}{1/a_L+1/a_R}.
```

With $h=1$, $U_L=4$, $U_R=0$ and diffusivities 1 and 3, the flux is 6. The interface temperature is $4-6(1/2)=1$. An arithmetic average of the diffusivities gives an incorrect flux of 8 for this layered steady problem. For an interface not at the midpoint, use the actual half-cell distances in the two resistance terms.

In the uniform-grid update with this flux, the coefficient on $U_i^n$ is $1-\Delta t(a_{i-1/2}+a_{i+1/2})/h^2$. The two neighbour coefficients are positive and the row sums to one. Requiring a nonnegative center coefficient makes every update a convex combination. Under that step-size condition and with insulated or periodic boundaries, a new value stays within the old range and a nonnegative initial state stays nonnegative. Conservation alone doesn't impose that step-size condition. Two solvers can both preserve total heat and differ in stability, interface flux accuracy or boundary behavior.

### How one-step errors grow in rollouts

An autoregressive surrogate predicts $x_{t+1}=F_\theta(x_t)$. Suppose each step adds an error of size $\varepsilon$ and the dynamics amplify existing errors by a factor $1+\lambda$ per step, as for a system with positive Lyapunov exponent or a slightly unstable learned map. The error after $T$ steps satisfies $e_{t+1}=(1+\lambda)e_t+\varepsilon$, so

```math
e_T=\varepsilon\frac{(1+\lambda)^T-1}{\lambda}.
```

With $\lambda=0.01$ and $T=500$, $e_T\approx14{,}400\varepsilon$; with $\lambda=0$ the growth is linear, $e_T=500\varepsilon$; with a contracting system, $\lambda<0$, errors saturate near $\varepsilon/|\lambda|$. A one-step error metric cannot distinguish these regimes. That is why surrogate evaluation must report rollout error as a function of horizon, and why training with multi-step unrolled losses, input noise that mimics the model's own errors, or stability-promoting constraints often improves long rollouts at the cost of one-step accuracy. For chaotic systems, pointwise agreement over long horizons is impossible in principle, and evaluation should compare statistics of the attractor (energy spectra, invariant distributions) rather than trajectories.

### When symplectic Euler keeps energy bounded

For the harmonic oscillator $\dot q=p$, $\dot p=-q$, with energy $H=\frac12(q^2+p^2)$, explicit Euler with step $h$ maps $(q,p)$ to $(q+hp,\ p-hq)$. The new energy is exactly

```math
H'=\tfrac12\big((q+hp)^2+(p-hq)^2\big)=(1+h^2)H,
```

so the energy grows geometrically. After 1,000 steps with $h=0.1$ it is about $1.01^{1000}\approx 2.1\times10^4$ times its starting value.

Symplectic Euler uses $p'=p-hq$ and then $q'=q+hp'$. Substituting for $p'$ gives the update matrix

```math
M=\begin{pmatrix}1-h^2&h\\-h&1\end{pmatrix}.
```

Its determinant is $(1-h^2)+h^2=1$, so it preserves area in the plane of position and momentum. To find the energy it preserves, combine $q'^2+p'^2-hq'p'$ with $q'=q+hp'$:

```math
q'^2+p'^2-hq'p'=q^2+hqp'+p'^2
=q^2+(p-hq)p=q^2+p^2-hqp.
```

Thus the modified energy $\tilde H=H-hqp/2$ stays constant exactly in exact arithmetic. Since $|qp|\le(q^2+p^2)/2$, we have $(1-|h|/2)H\le\tilde H\le(1+|h|/2)H$. With $|h|<2$, both factors are positive and these inequalities bound the true energy at every step. For $h=3$, starting at $(q,p)=(1,0)$ gives $(-8,-3)$ and increases the true energy from 0.5 to 36.5 in one step. The modified energy still equals 0.5, but it no longer bounds $H$ because its quadratic form can take negative values. A learned Hamiltonian gives the integrator a candidate conservation law. The step size and the accuracy of the learned law still matter.

```python
import numpy as np

for h in (0.1, 3.0):
    matrix = np.array([[1 - h * h, h], [-h, 1]])
    modified_energy = np.array([[1, -h / 2], [-h / 2, 1]])
    np.testing.assert_allclose(matrix.T @ modified_energy @ matrix, modified_energy)
    np.testing.assert_allclose(np.linalg.det(matrix), 1)
    if h == 3.0:
        q, p = matrix @ [1, 0]
        np.testing.assert_allclose((q ** 2 + p ** 2) / 2, 36.5)
```

### What resolution invariance of a neural operator means

A Fourier neural operator's spectral weights act on the lowest $k_{\max}$ Fourier modes, which are defined for any grid that resolves them. The same parameters can therefore be applied to inputs sampled at a different resolution, which is the basis of the claim of discretization invariance. Two conditions limit it. The input must be resolved at both resolutions: features finer than the coarse grid alias into low modes when sampled coarsely, so a model trained at a coarse resolution never sees, and cannot correctly process, those features at a fine resolution. And pointwise nonlinearities create frequencies above $k_{\max}$ that are represented differently on different grids, so outputs at a new resolution are not exactly the discretization of one underlying continuous operator. Empirically, FNO error often stays nearly constant when the test resolution increases for smooth problems, and degrades when the solution develops features beyond the trained frequencies. "Zero-shot super-resolution" claims should therefore be checked against a solver run at the fine resolution, not against an interpolation of the coarse output.

### The adjoint method's memory and stability trade-off

Backpropagating through $S$ solver steps stores $S$ states, so memory grows with the integration length. The adjoint method instead integrates the adjoint state $a(t)=\partial L/\partial x(t)$ backward in time with $\dot a=-a^\top\partial f/\partial x$, accumulating the parameter gradient $\int a^\top\partial f/\partial\theta\thinspace dt$, and recomputes $x(t)$ backward alongside it. Memory becomes independent of $S$. The cost is that the reconstructed backward trajectory differs from the forward one: for dissipative systems, integrating backward in time is unstable, small errors grow exponentially, and the computed gradient can be inaccurate. Checkpointing (storing a few states and recomputing segments forward) gives exact gradients with memory between the two extremes. For stiff systems, the choice of implicit integrator and of how gradients pass through its nonlinear solve also matters; differentiating through Newton iterations step by step is usually less accurate and more expensive than applying the implicit function theorem at the converged solution.

### Differentiate the update that actually ran

For the scalar decay equation $\dot u=-a u$ and initial value $u_n$, a backward Euler step of size $h$ solves $u_{n+1}-u_n+ha u_{n+1}=0$. Hold $u_n$ fixed and differentiate the residual with respect to $a$:

```math
(1+ha)\frac{\partial u_{n+1}}{\partial a}+h u_{n+1}=0.
```

Since $u_{n+1}=u_n/(1+ha)$, the discrete sensitivity is $-h u_n/(1+ha)^2$. Differentiating the exact continuous flow instead gives $-h u_ne^{-ha}$. With $h=0.5$, $a=2$ and $u_n=1$, these are $-0.125$ and about $-0.184$. Both are correct for their respective maps. A finite difference around the backward Euler code should match the first value. When a parameter is learned through the simulator, check its gradient against a perturbation of the solver output at the same time-step or solver tolerance.

### Dimensionless groups reduce what must be learned

The period $T$ of a pendulum may depend on its length $L$, gravitational acceleration $g$ and mass $m$. These four variables involve three dimensions (length, time, mass). The Buckingham $\Pi$ theorem leaves $4-3=1$ dimensionless group, and only $T\sqrt{g/L}$ is dimensionless, since mass cannot be cancelled by the other variables. Hence $T\sqrt{g/L}$ must be a constant for small oscillations ($2\pi$), with no dependence on mass, a conclusion reached without solving any equation. With amplitude $\theta_0$ included, the relation becomes $T\sqrt{g/L}=\phi(\theta_0)$, a function of one variable instead of four. A surrogate trained on dimensionless inputs needs far fewer samples and extrapolates across scales that keep the dimensionless groups within the training range, while a model trained on raw dimensional inputs can fail when it sees a new combination of the same groups.

### A worked design question: a CFD surrogate from 200 simulations

A team has 200 high-fidelity simulations of airflow over parametrized wing shapes, each taking eight hours, and wants a surrogate for design optimization. The interviewer asks for a plan.

With 200 examples, a large neural operator trained from scratch is likely to overfit. Start with dimensional analysis, expressing outputs as pressure and force coefficients and inputs as Reynolds and Mach numbers and geometry parameters. Compare a Gaussian process or a reduced-order model on principal components of the flow fields against a neural model, with held-out shapes chosen to test interpolation and a separate set that tests extrapolation to the edge of the design space. Because the surrogate will drive an optimizer, which seeks out regions where the surrogate is optimistic, uncertainty estimates and an active-learning loop matter: run the expensive simulator at the optimizer's proposed designs, add them to the data, and refit. Verify that predicted integral quantities such as lift and drag respect known constraints, and report the final design's performance from the high-fidelity simulator, not from the surrogate. The decision criterion is the error of the surrogate at the designs that the optimizer actually selects, which is a different and harder distribution than random held-out shapes.

### Executable scientific-computing checks

```python
# Scientific-ML derivation checks: convergence order, rollout growth, integrator energy, Pi groups.
def scientific_derivation_checks():
    import numpy as np
    x = .7
    err = lambda h: abs((np.sin(x + h) - 2 * np.sin(x) + np.sin(x - h)) / h**2 + np.sin(x))
    order = np.log2(err(1e-2) / err(5e-3))
    assert abs(order - 2) < .01
    assert np.isclose(20**4, 160000)
    lam, eps, T = .01, 1., 500
    e = 0.
    for _ in range(T): e = (1 + lam) * e + eps
    assert np.isclose(e, eps * ((1 + lam)**T - 1) / lam) and 14000 < e < 15000
    h, q, p = .1, 1., 0.
    q2, p2 = q, p
    for _ in range(1000):
        q, p = q + h * p, p - h * q                             # explicit Euler
        p2 = p2 - h * q2; q2 = q2 + h * p2                      # symplectic Euler
    H = .5 * (q * q + p * p); H2 = .5 * (q2 * q2 + p2 * p2)
    assert np.isclose(H, .5 * 1.01**1000, rtol=1e-9)
    assert abs(H2 - .5) < .05
    modified = .5 * (q2 * q2 + p2 * p2) - h / 2 * q2 * p2
    assert np.isclose(modified, .5)                             # exactly conserved modified energy
    dims = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, -2, 0]])   # L, T, M, g in (length, time, mass)
    exponents = np.array([-.5, 1, 0, .5])                       # T * sqrt(g / L)
    assert np.allclose(exponents @ dims, 0)
    print('Scientific ML: observed order', order, 'rollout error', e, 'explicit/symplectic energy', H, H2)

    # Shared interior fluxes cancel; only the two prescribed edge fluxes remain.
    material = np.array([1., 3., 2., 4.])
    temperature = np.array([4., 0., 2., 1.])
    width, step = 1., .05
    effective = 2. / (1. / material[:-1] + 1. / material[1:])
    interior_flux = -effective * np.diff(temperature) / width
    np.testing.assert_allclose(interior_flux[0], 6.)
    for left, right in [(0., 0.), (1.5, .5)]:
        faces = np.r_[left, interior_flux, right]
        updated = temperature - step / width * np.diff(faces)
        np.testing.assert_allclose(width * (updated - temperature).sum(), step * (left - right), atol=1e-14)
        if left == right == 0:
            assert temperature.min() <= updated.min() <= updated.max() <= temperature.max()

    def backward_euler_decay(coefficient):
        return 1. / (1. + .5 * coefficient)

    delta = 1e-5
    discrete_fd = (backward_euler_decay(2. + delta) - backward_euler_decay(2. - delta)) / (2 * delta)
    np.testing.assert_allclose(discrete_fd, -.125, atol=1e-10)
    assert not np.isclose(discrete_fd, -.5 * np.exp(-1.))
    print("Face-flux conservation, interface resistance and discrete gradients passed.")

scientific_derivation_checks()
```

The integrator and rollout checks are exact recurrences; the order estimate uses step sizes where truncation error dominates round-off.

## Theory in depth: numerical analysis, inverse problems and learned simulators

The mechanisms section showed several numerical facts on examples. This part supplies the theory an expert is expected to state and use: when a discretisation converges, why inverse problems need regularisation, what makes PINN optimisation hard and what helps, what a neural operator can and cannot approximate with a linear decoder, how input noise stabilises learned rollouts, how weather models are scored, how to identify dynamics from noisy data, why learned forces must be conservative, how to calibrate simulators and check inference, and why gradients through chaotic systems are useless. Each section ends with a CPU laboratory that uses its own random generator; together they run in about 10 seconds.

### Consistency, stability and convergence

A finite-difference scheme replaces a PDE by a recurrence $U^{n+1}=\mathcal S_hU^n$ on a grid with spacing $h$ and time step $k$. Three properties are distinct. The scheme is **consistent** if the exact solution satisfies the recurrence up to a local truncation error that vanishes as $h,k\to0$ (Taylor expansion gives its order, as for the second difference earlier). It is **stable** if $\lVert\mathcal S_h^n\rVert$ stays bounded for $nk\le T$ uniformly as the grid is refined. It is **convergent** if the computed solution approaches the exact one. The **Lax equivalence theorem** states that for a well-posed linear initial-value problem, a consistent scheme is convergent if and only if it is stable. Stability is therefore the condition that must be checked, and it is a property of the scheme's amplification, not of the PDE.

**Von Neumann analysis.** For a linear constant-coefficient scheme with periodic (or, for the sine modes, Dirichlet) boundaries, each Fourier mode $U_j^n=g^ne^{i\xi jh}$ evolves independently with an amplification factor $g(\xi)$. For the explicit FTCS scheme $U_j^{n+1}=U_j^n+r(U_{j+1}^n-2U_j^n+U_{j-1}^n)$ with $r=ak/h^2$,

```math
g(\xi)=1+r\big(e^{i\xi h}-2+e^{-i\xi h}\big)=1-4r\sin^2(\xi h/2),
```

whose minimum over modes is $1-4r$, reached by the grid-scale mode. Stability requires $\lvert g\rvert\le1$ for every mode, hence $r\le\frac12$, which is the restriction $k\le h^2/(2a)$ used in the main laboratory. It makes explicit diffusion solvers expensive on fine grids, since halving $h$ quarters the step, and is why implicit schemes (Crank–Nicolson, backward Euler, with $\lvert g\rvert\le1$ for all $r$) are used for stiff diffusion. For the advection equation $u_t+cu_x=0$ with first-order upwinding and Courant number $\nu=ck/h$, $g(\xi)=1-\nu(1-e^{-i\xi h})$, and $\lvert g\rvert\le1$ for all $\xi$ if and only if $0\le\nu\le1$: the **CFL condition**, which says that the numerical domain of dependence must contain the physical one. A learned time-stepper inherits the same constraint in a different guise: if its effective amplification of some mode exceeds one, its rollouts diverge however small its one-step error.

The laboratory runs FTCS on 101 points with a smooth initial condition plus noise of size $10^{-10}$. Over the first 50 steps, the highest sine mode was multiplied by 0.9595 per step at $r=0.49$ and by 1.0395 at $r=0.51$, exactly the von Neumann factors $\lvert1-4r\sin^2(\pi m/(2(n-1)))\rvert$, and at $r=0.51$ the solution reached $\max\lvert u\rvert=989$ after 800 steps although its smooth part had decayed. Upwind advection stayed bounded at $\nu=0.9$ ($\max\lvert u\rvert=0.887$ after 300 steps) and reached $2.6\times10^{14}$ at $\nu=1.1$, where the grid-scale amplification is $\lvert1-2\nu\rvert=1.2$.

```python
# Von Neumann stability of the explicit heat scheme: the highest mode grows by |1 - 4r| per step when r > 1/2,
# and an upwind advection scheme is stable only under the CFL condition.
import numpy as np
r56a_rng = np.random.default_rng(5601)
nx = 101
for r in (0.49, 0.51):
    u = np.sin(np.pi * np.linspace(0, 1, nx)) + 1e-10 * r56a_rng.normal(size=nx); u[0] = u[-1] = 0
    j = np.arange(1, nx - 1); m = nx - 2; mode = np.sin(m * np.pi * j / (nx - 1)); amps = []
    for step in range(800):
        u[1:-1] = u[1:-1] + r * (u[2:] - 2 * u[1:-1] + u[:-2]); amps.append(abs(u[1:-1] @ mode))
    g_fit = (amps[50] / amps[0]) ** (1 / 50); g_th = 1 - 4 * r * np.sin(m * np.pi / (2 * (nx - 1))) ** 2
    print(f"FTCS heat, r = {r}: max |u| after 800 steps {np.abs(u).max():.3e}; highest mode multiplied by {g_fit:.4f} per step (steps 1-51), von Neumann |g| = {abs(g_th):.4f}")
for nu in (0.9, 1.1):                                                        # u_t + c u_x = 0, periodic, first-order upwind
    x = np.linspace(0, 1, 200, endpoint=False); u = np.exp(-200 * (x - 0.3) ** 2)
    for _ in range(300): u = u - nu * (u - np.roll(u, 1))
    k = np.pi; print(f"upwind advection, Courant number {nu}: max |u| after 300 steps {np.abs(u).max():.3e}; amplification of the grid-scale mode |1 - 2 nu| = {abs(1 - 2 * nu):.2f}")
```

### Inverse problems and regularisation

A problem is **well posed** in Hadamard's sense if a solution exists, is unique, and depends continuously on the data. Consider heat diffusion on a periodic interval of length one. Let $a>0$ be the diffusion coefficient and $T>0$ the elapsed time. The Fourier mode with integer index $k$ has spatial form $e^{2\pi i kx}$. Differentiating twice multiplies it by $-(2\pi k)^2$, so the heat equation reduces on that mode to a scalar decay equation. The solution sends initial coefficient $\widehat u_k(0)$ to $g_k\widehat u_k(0)$, where $g_k=e^{-a(2\pi k)^2T}$. Each $g_k$ is positive, so exact data in the range of the forward map have a unique preimage. Yet $g_k$ tends to zero as $|k|$ increases. Some arbitrary measured final states can lack a square-integrable preimage entirely.

To see instability even with data in the range, add to the observed final field a unit-norm Fourier mode multiplied by $g_k$. This perturbation has norm $g_k\to0$. Its inverse has norm one for every $k$, because recovering the initial mode divides by $g_k$. Arbitrarily small changes to the measured field can therefore produce an order-one change to the reconstructed field. The same issue appears in inverse problems whose forward maps have rapidly decaying singular values.

**Regularisation.** Tikhonov regularisation solves $\min_u\lVert Gu-y\rVert^2+\lambda\lVert u\rVert^2$, whose solution in the Fourier basis is $\hat u_k=g_k\hat y_k/(g_k^2+\lambda)$: modes with $g_k^2\gg\lambda$ are inverted, modes with $g_k^2\ll\lambda$ are suppressed. Spectral cut-off keeps modes up to some $k_c$. Both methods limit how much a noisy coefficient can grow at the price of smoothing some real detail. For example, take $g_k=0.01$ and a measurement coefficient of $0.02$. Naive inversion gives 2. With $\lambda=0.01$, the regularized solution is $0.01\cdot0.02/(0.0001+0.01)\approx0.0198$. The penalty regards a large coefficient supported by such a weak measurement as expensive. Choose its strength using the noise scale, prior information or held-out measurements. An error curve can have an interior optimum, but its shape depends on where the true signal and noise lie. In the **Bayesian** formulation (Stuart, 2010), a Gaussian prior on $u$ with covariance $C$ and Gaussian noise give a Gaussian posterior whose mean is a Tikhonov solution with penalty $\lVert C^{-1/2}u\rVert^2$, and whose covariance says which features of $u$ the data cannot determine. A PINN solving an inverse problem regularises implicitly, through its architecture, its optimiser and early stopping, which is why its results should be compared with an explicit regularised solution and its uncertainty reported.

In the laboratory, the initial condition (a Gaussian bump plus a box) is diffused for $T=0.0005$ and observed on 256 points with noise of standard deviation $10^{-3}$. The forward damping of modes 5, 20 and 40 is 0.610, $3.7\times10^{-4}$ and $1.9\times10^{-14}$, and naive inversion gives a relative error of $2.5\times10^{136}$. Tikhonov regularisation gave relative errors of 1.541, 0.209, 0.105, 0.114, 0.123 and 0.170 for $\lambda=10^{-8}$ to $10^{-1}$, and a spectral cut-off at $k=10$, 20 and 30 gave 0.126, 0.829 and $1.5\times10^4$. The best reconstructions miss about a tenth of the signal, the part carried by modes that the forward problem erased below the noise; no method recovers it without prior information.

```python
# The backward heat equation is ill posed: recovering u(x, 0) from noisy u(x, T) divides each Fourier mode by
# exp(-a (2 pi k)^2 T). Tikhonov regularisation trades bias for variance; the error is U-shaped in lambda.
import numpy as np
r56b_rng = np.random.default_rng(5602)
N, a, T, noise = 256, 1.0, 0.0005, 1e-3
x = np.linspace(0, 1, N, endpoint=False); k = np.fft.rfftfreq(N, 1 / N); g = np.exp(-a * (2 * np.pi * k) ** 2 * T)
u0 = np.exp(-100 * (x - 0.4) ** 2) + 0.5 * (np.abs(x - 0.7) < 0.05)
uT = np.fft.irfft(np.fft.rfft(u0) * g, n=N) + noise * r56b_rng.normal(size=N); Y = np.fft.rfft(uT)
print(f"forward damping of modes k = 5, 20, 40: {g[5]:.3f}, {g[20]:.1e}, {g[40]:.1e}; noise is amplified by 1/g")
naive = np.fft.irfft(Y / g, n=N); print(f"naive inversion: relative error {np.linalg.norm(naive - u0) / np.linalg.norm(u0):.2e}")
for lam in (1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1):
    rec = np.fft.irfft(Y * g / (g ** 2 + lam), n=N)
    print(f"Tikhonov lambda = {lam:.0e}: relative error {np.linalg.norm(rec - u0) / np.linalg.norm(u0):.3f}")
for kc in (10, 20, 30):
    rec = np.fft.irfft(np.where(k <= kc, Y / g, 0), n=N); print(f"spectral cut-off at k = {kc}: relative error {np.linalg.norm(rec - u0) / np.linalg.norm(u0):.3f}")
```

### Training PINNs: conditioning, the neural tangent kernel and optimisers

The mechanisms section showed that a residual term weights a Fourier mode of wavenumber $k$ by $k^4$ relative to a data term. Three lines of theory refine this. **The neural tangent kernel view** (Wang, Yu and Perdikaris, 2022): in the infinitely wide limit, gradient descent on a PINN loss evolves the residuals and boundary errors linearly with a kernel built from the Jacobians of the residual and boundary terms, and when the eigenvalues of the residual block are much larger than those of the boundary block, the boundary conditions converge far more slowly, which motivates weights that equalise the traces of the two blocks. **Error decomposition**: the error of a trained PINN splits into approximation error (can the network represent the solution?), generalisation error (collocation points versus the whole domain, controlled for stable PDEs by quadrature error and the residual) and optimisation error, and in practice the last dominates. **Conditioning and optimisers** (Rathore et al., 2024): the differential operator in the residual makes the loss's Hessian ill-conditioned, first-order methods stall, and combining Adam with a quasi-Newton or Newton–CG phase reaches much lower loss; Wang et al. (2025) argue that the loss terms' gradients conflict and that second-order preconditioning (they use SOAP) aligns them, and report large accuracy gains on PDE benchmarks, including turbulent flows. Architectural changes in the same direction include adaptive residual networks (PirateNets) and Fourier-feature embeddings against spectral bias. None of these makes a PINN a better forward solver than a classical method on a standard problem (McGreivy and Hakim, 2024, found that 79% of the fluid-PDE papers they reviewed that claimed to outperform a standard method compared with a weak baseline); they make PINNs trainable for inverse and data-assimilation problems.

The laboratory solves $u''=f$ on $[0,1]$ with zero boundary values, $u=\sin\pi x+0.1\sin6\pi x$, with a $1\text{–}32\text{–}32\text{–}1$ tanh network on 128 collocation points. Adam for 3,000 steps reached a loss of $6.8\times10^{-3}$ and a relative $L^2$ error of $1.4\times10^{-3}$; Adam for 1,500 steps followed by at most 300 L-BFGS iterations reached $2.0\times10^{-4}$ and $2.1\times10^{-5}$, 68 times more accurate. One seed and one problem cannot rank optimisers in general; the measurement shows the direction reported in the literature.

```python
# PINN optimisation on u'' = f in [0, 1] with u(0) = u(1) = 0: a quasi-Newton phase after Adam reaches a loss and
# an error that the same budget of Adam does not (one thread, restored afterwards).
import numpy as np, torch, math
r56_threads = torch.get_num_threads(); torch.set_num_threads(1)
with torch.random.fork_rng():
    torch.manual_seed(5603)
    u_true = lambda x: torch.sin(math.pi * x) + 0.1 * torch.sin(6 * math.pi * x)
    f_rhs = lambda x: -(math.pi ** 2) * torch.sin(math.pi * x) - 0.1 * (6 * math.pi) ** 2 * torch.sin(6 * math.pi * x)
    def r56_net(): return torch.nn.Sequential(torch.nn.Linear(1, 32), torch.nn.Tanh(), torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
    xr = torch.linspace(0, 1, 128)[:, None]; xb = torch.tensor([[0.0], [1.0]]); xt = torch.linspace(0, 1, 1001)[:, None]
    def r56_residual(net, x):
        x = x.clone().requires_grad_(True); u = net(x)
        ux = torch.autograd.grad(u.sum(), x, create_graph=True)[0]; uxx = torch.autograd.grad(ux.sum(), x, create_graph=True)[0]
        return (uxx - f_rhs(x))[:, 0]
    def r56_loss(net): return (r56_residual(net, xr) ** 2).mean() + (net(xb) ** 2).mean()
    err = lambda n: ((n(xt) - u_true(xt)).norm() / u_true(xt).norm()).item()
    for label, adam_steps, lbfgs in (("Adam, 3000 steps", 3000, False), ("Adam, 1500 steps, then L-BFGS", 1500, True)):
        torch.manual_seed(5604); net = r56_net(); opt = torch.optim.Adam(net.parameters(), 1e-3)
        for _ in range(adam_steps): loss = r56_loss(net); opt.zero_grad(); loss.backward(); opt.step()
        if lbfgs:
            opt2 = torch.optim.LBFGS(net.parameters(), max_iter=300, line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-15)
            def closure(): opt2.zero_grad(); l = r56_loss(net); l.backward(); return l
            opt2.step(closure)
        print(f"{label}: loss {r56_loss(net).item():.2e}, relative L2 error {err(net):.2e}")
torch.set_num_threads(r56_threads)
```

### What operator learning can approximate

**Universality and its price.** Chen and Chen (1995) proved that a two-network architecture of branch and trunk form can approximate any continuous operator between compact sets of functions, the theorem DeepONet implements; Kovachki, Lanthaler and Mishra (2021) proved universality for Fourier neural operators. Such theorems say nothing about the size required. Lanthaler and Stuart (2023) show that for general Lipschitz or even smooth operators, the number of parameters needed to reach error $\epsilon$ can grow exponentially in $1/\epsilon$, a "curse of parametric complexity", which architectures escape only by exploiting additional structure of specific operators.

**The linear-decoder limit.** A DeepONet output is $\sum_{k=1}^pb_k(a)t_k(y)$: whatever the branch network computes, the output lies in the span of $p$ trunk functions. Its error is therefore at least the best approximation of the solution set by a $p$-dimensional linear space, the **Kolmogorov $p$-width**, which for a finite sample of solutions is estimated by the tail of their singular values (POD). For diffusion, high frequencies decay exponentially, solution sets are close to low-dimensional subspaces, and linear decoders work. For transport, a one-parameter family of translated bumps of width $w$ needs a number of modes proportional to $1/w$, because translation moves energy across all frequencies the bump contains; linear reduced-order models and linear decoders then need many basis functions for even a one-dimensional parameter. Nonlinear decoders (NOMAD; Seidman et al., 2022) or architectures that transport features (convolutions, attention) avoid the limit, which is one reason FNO-like and Transformer operators handle advection-dominated problems better than linear-reconstruction methods.

**Aliasing.** A neural operator is implemented on grids, and pointwise nonlinearities create frequencies that a grid cannot represent, which fold back onto lower ones. Bartolucci et al. (2023) formalise the resulting inconsistency between an operator and its discretisations as operator aliasing and give conditions (band-limited representations with alias-free nonlinearities) under which a network is "representation equivalent" across resolutions; convolutional neural operators (Raonić et al., 2023) are built to satisfy them. This sharpens the earlier discussion of what resolution invariance means.

In the laboratory, translated Gaussian bumps of width 0.05, 0.02 and 0.01 needed 12, 29 and 59 POD modes for 99% of the snapshot energy (15, 37 and 75 for 99.9%), proportional to $1/w$; the same bumps diffused for times between $10^{-5}$ and $10^{-2}$ needed 2 or 3 (3 or 4) modes.

```python
# The linear-decoder limit of operator learning: a one-parameter family of transported bumps needs many POD modes,
# while a one-parameter family of diffused bumps needs few, so a linear reconstruction (as in DeepONet's trunk
# basis or POD) suits diffusion and struggles with transport.
import numpy as np
N = 512; x = np.linspace(0, 1, N, endpoint=False); k = np.fft.rfftfreq(N, 1 / N)
bump = lambda c, w: np.exp(-((((x - c) + 0.5) % 1 - 0.5) ** 2) / (2 * w ** 2))
def r56_modes(S):
    sv = np.linalg.svd(S, compute_uv=False); e = np.cumsum(sv ** 2) / np.sum(sv ** 2)
    return np.searchsorted(e, 0.99) + 1, np.searchsorted(e, 0.999) + 1
for w in (0.05, 0.02, 0.01):
    S = np.stack([bump(c, w) for c in np.linspace(0, 1, 400, endpoint=False)])
    print(f"transport: bump of width {w} shifted by c in [0, 1): POD modes for 99% / 99.9% of the energy {r56_modes(S)}")
for w in (0.05, 0.02, 0.01):
    U0 = np.fft.rfft(bump(0.5, w))
    S = np.stack([np.fft.irfft(U0 * np.exp(-(2 * np.pi * k) ** 2 * t), n=N) for t in np.geomspace(1e-5, 1e-2, 400)])
    print(f"diffusion: the same bump at times t in [1e-5, 1e-2]: POD modes for 99% / 99.9% of the energy {r56_modes(S)}")
```

### Long rollouts: input noise as regularisation

Training a one-step model on inputs perturbed by noise of covariance $s^2I$ minimises, for a linear model $A$,

```math
\mathbb E_\varepsilon\lVert y-A(x+\varepsilon)\rVert^2=\lVert y-Ax\rVert^2+s^2\lVert A\rVert_F^2,
```

because the cross term has zero mean. Over a dataset this is ridge regression with penalty $ns^2$, the linear case of Bishop's (1995) result that training with input noise is Tikhonov regularisation. For a learned dynamical map, the penalty shrinks the eigenvalues, which counteracts the tendency of least squares on short, noisy trajectories to overestimate the spectral radius of a slowly decaying system. The "pushforward trick" (Brandstetter, Worrall and Welling, 2022) and the noise injection of Sanchez-Gonzalez et al. (2020) are nonlinear versions with noise shaped like the model's own errors. Regularisation buys stability, not accuracy: a shrunk map converges to zero instead of diverging, and its long-horizon error saturates rather than vanishing. PDE-Refiner (Lippe et al., 2023) attributes much of the instability of neural PDE solvers to poorly modelled low-amplitude, high-frequency components and refines predictions with a diffusion-style denoising process to model them.

In the laboratory, a 20-dimensional linear system with eigenvalue magnitude 0.995 is fitted from six noisy trajectories of 12 steps. Least squares on inputs augmented with noise of standard deviation 0.1 matched the closed-form ridge solution with $s^2=0.01$ to 0.006 in every entry. Plain least squares had spectral radius 1.010 and relative errors of 0.047 after one step, 0.66 after 50 and 26.76 after 300. With input-noise variance 0.001, 0.003, 0.01 and 0.03, the spectral radius fell to 1.007, 1.001, 0.985 and 0.968, the 300-step error to 10.81, 1.98, 1.00 and 1.00, and the one-step error rose to 0.085 at the largest noise. With so little data, no setting reproduces 300 steps; the regularised maps fail by decaying (error 1.00, the error of predicting zero) instead of exploding.

```python
# Training a one-step model with input noise is Tikhonov regularisation: E||y - A(x + e)||^2 = ||y - Ax||^2 + s^2 ||A||_F^2 per
# sample. Fitted from short noisy trajectories of a slowly decaying system, plain least squares can produce an unstable
# map whose long rollouts diverge; the noise-trained map is shrunk toward stability.
import numpy as np
r56e_rng = np.random.default_rng(5605)
d = 20; Qm, _ = np.linalg.qr(r56e_rng.normal(size=(d, d)))
lam_true = 0.995 * np.exp(1j * r56e_rng.uniform(0, np.pi, d // 2))
B = np.zeros((d, d))
for i, l in enumerate(lam_true): B[2 * i:2 * i + 2, 2 * i:2 * i + 2] = [[l.real, -l.imag], [l.imag, l.real]]
A_true = Qm @ B @ Qm.T
X, Y = [], []
for traj in range(6):
    z = r56e_rng.normal(size=d)
    for t in range(12): z_next = A_true @ z; X.append(z + 0.05 * r56e_rng.normal(size=d)); Y.append(z_next + 0.05 * r56e_rng.normal(size=d)); z = z_next
X, Y = np.array(X), np.array(Y)
def r56_fit(s2): return np.linalg.solve(X.T @ X + len(X) * s2 * np.eye(d), X.T @ Y).T
Xn = np.repeat(X, 50, 0) + 0.1 * r56e_rng.normal(size=(len(X) * 50, d)); Yn = np.repeat(Y, 50, 0)   # explicit noise augmentation, s = 0.1
A_aug = np.linalg.lstsq(Xn, Yn, rcond=None)[0].T
print(f"least squares on inputs augmented with noise of s = 0.1 versus the closed-form ridge with s^2 = 0.01: max entry difference {np.abs(A_aug - r56_fit(0.01)).max():.3f}")
z0 = r56e_rng.normal(size=d); truth = [z0]
for t in range(300): truth.append(A_true @ truth[-1])
for s2 in (0.0, 0.001, 0.003, 0.01, 0.03):
    A = r56_fit(s2); z = z0.copy(); errs = []
    for t in range(300): z = A @ z; errs.append(np.linalg.norm(z - truth[t + 1]) / np.linalg.norm(truth[t + 1]))
    print(f"input-noise variance {s2:5.3f}: spectral radius {np.abs(np.linalg.eigvals(A)).max():.3f} (true 0.995); relative error after 1, 50 and 300 steps {errs[0]:.3f}, {errs[49]:.2f}, {errs[299]:.2f}")
```

### Weather and climate models: blurring, ensembles and proper scores

**Why MSE training blurs.** The forecast minimising expected squared error is the conditional mean $\mathbb E[u_{t+\tau}\mid u_t]$. For scales whose phase is unpredictable at lead time $\tau$, the conditional mean averages over phases and is close to zero, so a deterministic model trained with MSE removes small-scale power as lead time grows. Its forecasts are smooth not because the model is weak but because smoothness is optimal for that loss. The deterministic ML weather models of 2022–2023 (FourCastNet, Pangu-Weather, GraphCast) showed this blurring at long leads while beating operational deterministic forecasts on RMSE.

**Ensembles and proper scores.** A probabilistic forecast is scored by a proper scoring rule. The continuous ranked probability score for a forecast distribution $F$ and outcome $y$ is $\mathrm{CRPS}(F,y)=\mathbb E\lvert X-y\rvert-\frac12\mathbb E\lvert X-X'\rvert$ with $X,X'\sim F$ independent; it reduces to the absolute error for a deterministic forecast and is minimised in expectation by the true distribution (Gneiting and Raftery, 2007). For an ensemble of $M$ members, plugging in the empirical distribution divides the second term by $2M^2$ and penalises small ensembles for their own sampling noise; the **fair CRPS** divides by $2M(M-1)$ and is an unbiased estimate of the CRPS of the distribution the members are drawn from. GenCast (Price et al., 2024) generates ensembles with a diffusion model and reports greater skill than the ECMWF ensemble on 97.4% of 1,320 targets; NeuralGCM (Kochkov et al., 2024) combines a differentiable dynamical core with learned physics and reports ensemble skill competitive with ECMWF's up to 15 days and stable climate simulations; Aurora (Bodnar et al., 2025) is a foundation model trained on over a million hours of Earth-system data and fine-tuned for air quality, waves and cyclone tracks. WeatherBench 2 (Rasp et al., 2024) standardises the evaluation, including spectra and probabilistic scores. These results are the authors' reports (abstracts), measured on reanalysis data whose own errors bound what can be verified.

The laboratory builds fields from 32 Fourier modes with amplitude $1/k$ whose phases are known for $k\le8$ and random beyond. The conditional mean keeps amplitude 0.25 at $k=4$ and has zero amplitude at $k=16$ and 32, while each ensemble member, like the truth, has 0.062 and 0.031. Against 400 possible truths, the conditional mean's MSE was 0.0434, a single member's 0.0877 (twice, as theory predicts for independent draws), and the 50-member ensemble mean's 0.0440. The deterministic conditional mean had CRPS (its MAE) 0.1669; an ensemble of 5 scored 0.1382 with the plug-in estimator and 0.1141 with the fair one, and an ensemble of 50 scored 0.1199 and 0.1176, so the fair estimator barely depends on ensemble size while the plug-in estimator penalises small ensembles.

```python
# Why MSE-trained forecasts blur, and how ensembles are scored: the conditional mean removes the power of every scale
# whose phase is uncertain, and the CRPS (with its fair ensemble estimator) rewards a calibrated ensemble.
import numpy as np
r56f_rng = np.random.default_rng(5606)
N = 256; x = np.linspace(0, 1, N, endpoint=False); ks = np.arange(1, 33); amp = ks ** -1.0
def r56_field(phases): return (amp[:, None] * np.cos(2 * np.pi * ks[:, None] * x[None, :] + phases[:, None])).sum(0)
known = r56f_rng.uniform(0, 2 * np.pi, 32); uncertain = ks > 8                  # phases of scales k > 8 are unpredictable
def r56_draw(M): ph = np.tile(known, (M, 1)); ph[:, uncertain] = r56f_rng.uniform(0, 2 * np.pi, (M, uncertain.sum())); return np.stack([r56_field(p) for p in ph])
truth = r56_draw(400); ens = r56_draw(50)
cond_mean = r56_field(np.where(uncertain, 0.0, known)) - (amp[uncertain][:, None] * np.cos(2 * np.pi * ks[uncertain][:, None] * x[None, :])).sum(0)
spec = lambda f: np.abs(np.fft.rfft(f, axis=-1)[..., 1:33]) / (N / 2)
print(f"amplitude at k = 4, 16, 32: truth {spec(truth).mean(0)[[3, 15, 31]].round(3)}, conditional mean {spec(cond_mean)[[3, 15, 31]].round(3)}, one ensemble member {spec(ens[0])[[3, 15, 31]].round(3)}")
mse = lambda f: np.mean((f - truth) ** 2)
print(f"MSE against 400 truths: conditional mean {mse(cond_mean):.4f}, one ensemble member {mse(ens[0]):.4f}, ensemble mean {mse(ens.mean(0)):.4f}")
def r56_crps(E, y, fair):
    M = len(E); t1 = np.mean(np.abs(E - y), 0); d = np.abs(E[:, None] - E[None, :]).sum((0, 1))
    return np.mean(t1 - d / (2 * M * (M - 1) if fair else 2 * M * M))
for M in (5, 50):
    print(f"ensemble of {M:2d}: CRPS {np.mean([r56_crps(ens[:M], t, False) for t in truth[:100]]):.4f}, fair CRPS {np.mean([r56_crps(ens[:M], t, True) for t in truth[:100]]):.4f}; "
          f"deterministic conditional mean (CRPS = MAE) {np.mean(np.abs(cond_mean - truth[:100])):.4f}")
```

### Identifying dynamics from noisy data: weak forms and DMD

SINDy's strong form needs $\dot x$, and a central difference of states with noise of standard deviation $\sigma$ has error of order $\sigma/\Delta t$, so derivative noise grows as sampling becomes finer. The **weak form** (Messenger and Bortz, 2021) multiplies $\dot x=\Theta(x)\xi$ by a smooth test function $\phi$ with compact support and integrates by parts, $\int\phi\dot x\thinspace dt=-\int\dot\phi\thinspace x\thinspace dt$, which moves the derivative onto the known $\phi$; the regression becomes $-\int\dot\phi x\approx(\int\phi\Theta(x))\xi$, whose noise is averaged over the support of $\phi$ instead of amplified. **Dynamic mode decomposition** fits the best linear map between successive snapshots, $A=X_1X_0^+$, and its eigenvalues and eigenvectors approximate those of the Koopman operator restricted to the span of the measured observables (Brunton et al., 2022). Noise in $X_0$ is an errors-in-variables problem, and least squares biases the eigenvalues toward stronger decay; total-least-squares and forward–backward DMD remove most of the bias (Hemati et al., 2017).

In the laboratory, a damped oscillator is sampled every 0.01 time units for 20 units. The largest coefficient error of the strong form was 0.001, 0.002 and 0.029 at noise levels 0.001, 0.01 and 0.05, and of the weak form (test functions spanning 3 time units) 0.0000, 0.0003 and 0.0021, about ten times smaller. Exact DMD with noise 0.01 estimated continuous-time eigenvalues $-0.1736\pm1.4066i$ against the true $-0.15\pm1.4062i$: the frequency is accurate, and the damping is overestimated by 16%, the errors-in-variables bias.

```python
# Identification from noisy states: finite-difference derivatives amplify noise by about sigma/dt, while the weak form
# integrates against smooth test functions and moves the derivative onto them. DMD recovers the eigenvalues of a linear map.
import numpy as np
r56g_rng = np.random.default_rng(5607)
dt = 0.01; t = np.arange(0, 20, dt); Atrue = np.array([[0.0, 1.0], [-2.0, -0.3]])
Z = np.zeros((len(t), 2)); Z[0] = [2.0, 0.0]
f = lambda z: Atrue @ z
for i in range(len(t) - 1):
    k1 = f(Z[i]); k2 = f(Z[i] + dt / 2 * k1); k3 = f(Z[i] + dt / 2 * k2); k4 = f(Z[i] + dt * k3); Z[i + 1] = Z[i] + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
H = 150                                                                           # test-function half-width in samples
s = np.linspace(-1, 1, 2 * H + 1); phi = (1 - s ** 2) ** 4; dphi = -8 * s * (1 - s ** 2) ** 3 / (H * dt)
for sigma in (0.001, 0.01, 0.05):
    Zn = Z + sigma * r56g_rng.normal(size=Z.shape)
    strong = np.linalg.lstsq(Zn, np.gradient(Zn, dt, axis=0), rcond=None)[0].T          # dZ/dt = A Z, solved for A
    rows_G, rows_b = [], []
    for c in range(H, len(t) - H, 25):                                                   # int phi z' dt = -int phi' z dt
        seg = Zn[c - H:c + H + 1]; rows_G.append((phi[:, None] * seg).sum(0) * dt); rows_b.append(-(dphi[:, None] * seg).sum(0) * dt)
    weak = np.linalg.lstsq(np.array(rows_G), np.array(rows_b), rcond=None)[0].T
    print(f"noise {sigma:5.3f}: max coefficient error, strong form {np.abs(strong - Atrue).max():.3f}, weak form {np.abs(weak - Atrue).max():.4f}")
Zn = Z + 0.01 * r56g_rng.normal(size=Z.shape)
X0, X1 = Zn[:-1].T, Zn[1:].T
Ad = X1 @ np.linalg.pinv(X0)                                                             # exact DMD with full rank
print(f"DMD continuous-time eigenvalues {np.sort_complex(np.log(np.linalg.eigvals(Ad)) / dt).round(4)}, true {np.sort_complex(np.linalg.eigvals(Atrue)).round(4)}")
```

### Learned forces must be conservative

A force field $F(q)$ conserves the energy $\frac12\lVert p\rVert^2+V(q)$ only if $F=-\nabla V$, which in a simply connected domain is equivalent to a zero curl. If a learned force is $-\nabla V+F_\perp$ with $F_\perp$ non-conservative, then along a trajectory $\frac{d}{dt}E=p^\top F_\perp$, which need not average to zero: the work around a closed orbit is the circulation of $F_\perp$, and the error accumulates every orbit even with a symplectic integrator, because symplecticity preserves a modified Hamiltonian only for Hamiltonian vector fields. For the rotational error $F_\perp=\epsilon(-q_2,q_1)$ in a harmonic potential, $\dot E=\epsilon L$ and $\dot L=\epsilon\lVert q\rVert^2$, where $L$ is the angular momentum, so on the circular orbit $E=e^{\epsilon t}$: an error of 1% in the force makes the energy grow by a factor $e^2$ in 200 time units. An error in a learned *potential*, by contrast, gives a conservative force; the trajectory conserves the wrong energy exactly (up to the integrator's bounded error), so the true energy only oscillates within $O(\epsilon)$. This is why machine-learned interatomic potentials predict a scalar energy and obtain forces by differentiation (NequIP, MACE, and the general-purpose MACE-MP-0 model for materials chemistry), and why direct-force models, although cheaper, are used with care. Fu et al. (2023) found that force accuracy on test sets does not predict the stability and observables of molecular-dynamics simulations, so learned force fields must be evaluated by running simulations.

In the laboratory, leapfrog integration for 200 time units with the true force kept the energy at 1.0000; with a conservative error (the gradient of $V+0.01q_1^3$) the true energy stayed within 0.0206 of 1 (1.0093 at the end); with the curl error of size 0.01 it reached 1.6487 at 50 time units and 7.3890 at 200, the predicted $e^{0.5}$ and $e^2$.

```python
# A learned force field must be conservative for energy to be conserved: a small curl component does work on every
# orbit (here dE/dt = eps L and dL/dt = eps |q|^2, so E = exp(eps t) on the circular orbit), even with a symplectic
# integrator; an error in a learned potential only makes the true energy oscillate within O(eps).
import numpy as np
def r56_leapfrog(force, q, p, h, steps):
    E = []
    for _ in range(steps):
        p = p + 0.5 * h * force(q); q = q + h * p; p = p + 0.5 * h * force(q); E.append(0.5 * p @ p + 0.5 * q @ q)
    return np.array(E)
eps = 0.01
true_f = lambda q: -q                                                              # V = |q|^2 / 2
pot_err = lambda q: -q - eps * np.array([3 * q[0] ** 2, 0.0])                      # gradient of V + eps q0^3: conservative
curl_err = lambda q: -q + eps * np.array([-q[1], q[0]])                             # adds a rotational, non-conservative part
q0, p0 = np.array([1.0, 0.0]), np.array([0.0, 1.0]); h, steps = 0.01, 20000
for name, F in (("true force", true_f), ("force from a perturbed potential", pot_err), ("force with a curl error", curl_err)):
    E = r56_leapfrog(F, q0, p0, h, steps)
    print(f"{name}: true energy after 50 and 200 time units {E[4999]:.4f}, {E[-1]:.4f} (start 1.0000); max excursion {np.abs(E - 1).max():.4f}")
print(f"prediction for the curl error on the circular orbit: exp(eps t) = {np.exp(eps * 50):.4f} and {np.exp(eps * 200):.4f}")
```

### Calibrating simulators and checking inference

**Calibration with model discrepancy.** Kennedy and O'Hagan (2001) write an observation as $y(x)=\eta(x,\theta)+\delta(x)+\varepsilon$: a simulator $\eta$ with unknown parameters $\theta$, a model discrepancy $\delta$ (a GP) that represents the simulator's structural error, and noise. Without $\delta$, calibration forces $\theta$ to absorb model error, and the fitted parameters can be physically wrong while the fit looks good. With $\delta$, $\theta$ and $\delta$ are only weakly identifiable, because a change in $\theta$ can often be mimicked by the discrepancy; informative priors on $\delta$ (smoothness, magnitude) or physical constraints are needed. A surrogate of an expensive $\eta$ (a GP emulator, Chapter 55) adds its own uncertainty, which must be propagated.

**Simulation-based inference.** When a simulator can be run but its likelihood cannot be evaluated, approximate Bayesian computation accepts parameters whose simulated summaries are close to the observed ones, and neural methods learn the posterior $q(\theta\mid x)$ (neural posterior estimation), the likelihood or the likelihood ratio from simulated pairs $(\theta,x)$ (Cranmer, Brehmer and Louppe, 2020). Because these posteriors are learned, they must be checked.

**Simulation-based calibration** (Talts et al., 2018) tests an inference procedure without knowing any posterior: draw $\theta\sim p(\theta)$, simulate $y\sim p(y\mid\theta)$, draw $L$ samples from the procedure's posterior given $y$, and record the rank of $\theta$ among them. If the procedure samples the true posterior, then $\theta$ and the $L$ draws are exchangeable given $y$, so the rank is uniform on $\lbrace0,\dots,L\rbrace$. Over-confident posteriors put the truth in the tails too often (a U-shaped histogram), under-confident ones too rarely (a hump), and biased ones skew it. Independent draws from the true posterior satisfy the exchangeability requirement. Consecutive correlated Markov-chain draws need separate care since the simulated parameter and the draws are then no longer interchangeable. With ties, count the $a$ posterior draws below the simulated parameter and the $b$ equal to it. Choose uniformly among the $b+1$ possible ranks $a$ through $a+b$. The test checks calibration averaged over data simulated from the prior. It does not certify inference on a particular dataset.

In the laboratory, a normal model with five observations and the exact posterior gave rank counts near the uniform 200 (201, 198 and 203 at ranks 0, 10 and 19) and a chi-square statistic of 17.0 on 19 degrees of freedom; halving the posterior variance gave 444, 153 and 419 (chi-square 720.1), and shifting the posterior mean by 0.2 gave 463, 169 and 76 (916.4).

```python
# Simulation-based calibration: if posterior draws are correct, the rank of the true parameter among them is uniform.
# An overconfident posterior (variance halved) gives a U-shaped rank histogram; a biased one gives a skewed histogram.
import numpy as np
r56i_rng = np.random.default_rng(5608)
n_obs, L, reps = 5, 19, 4000
def r56_ranks(var_scale, shift):
    ranks = []
    for _ in range(reps):
        theta = r56i_rng.normal(); y = theta + r56i_rng.normal(size=n_obs)            # prior N(0,1), likelihood N(theta,1)
        post_var = 1 / (1 + n_obs); post_mean = post_var * y.sum()
        draws = post_mean + shift + np.sqrt(var_scale * post_var) * r56i_rng.normal(size=L)
        ranks.append(np.sum(draws < theta))
    h = np.bincount(ranks, minlength=L + 1); expected = reps / (L + 1)
    return h, np.sum((h - expected) ** 2 / expected)
for name, vs, sh in (("exact posterior", 1.0, 0.0), ("variance halved", 0.5, 0.0), ("mean shifted by 0.2", 1.0, 0.2)):
    h, chi2 = r56_ranks(vs, sh)
    print(f"{name}: rank counts at 0, 10, 19: {h[0]}, {h[10]}, {h[19]} (uniform: {reps // (L + 1)}); chi-square {chi2:.1f} on {L} degrees of freedom")
```

### Gradients through chaos

For a chaotic system, the sensitivity of the state at time $T$ to the initial state grows like $e^{\lambda T}$, where $\lambda>0$ is the largest Lyapunov exponent. A loss that depends on $x_T$ therefore has gradients of that size, and their direction changes completely between nearby initial conditions: the pathwise gradient exists but is useless for optimisation, and its variance across a batch explodes with the horizon (Metz et al., 2021). Two remedies are standard. Truncating the horizon (shorter unrolls, or truncated backpropagation through time) trades bias for variance. Smoothing the objective, by averaging over perturbations of the initial state or parameters, gives a function whose gradient is bounded; it is estimated by perturbation (score-function or zeroth-order) estimators, or by randomised-smoothing gradients for contact-rich simulators, where Suh et al. (2022) compare first- and zeroth-order gradients and show when each fails. For long-time statistics of ergodic systems, shadowing methods compute derivatives of averages directly. The practical rule is to differentiate statistics of chaotic simulations, not trajectories.

In the laboratory, the logistic map at $r=3.9$ has a Lyapunov exponent of 0.495; $\lvert dx_T/dx_0\rvert$ was $2.4\times10^2$, $1.1\times10^5$, $4.7\times10^9$ and $1.1\times10^{17}$ at $T=10$, 20, 40 and 80, against $e^{\lambda T}$ of $1.4\times10^2$ to $1.6\times10^{17}$. For the mean state over 200 steps, the exact pathwise derivatives at 200 nearby starting points had median magnitude $6.6\times10^{40}$, while the same objective averaged over starting points perturbed with standard deviation 0.01 changed by $-0.103$ per unit shift.

```python
# Gradients through chaos: for the logistic map x' = r x (1 - x) at r = 3.9, |d x_T / d x_0| grows like exp(lambda T),
# so long-horizon gradients are useless, while the gradient of a time-averaged, noise-smoothed objective stays bounded.
import numpy as np
r56j_rng = np.random.default_rng(5609)
r = 3.9; x = 0.3; lyap = []
for t in range(200000): x = r * x * (1 - x); lyap.append(np.log(abs(r * (1 - 2 * x))))
lam = np.mean(lyap[1000:]); print(f"Lyapunov exponent estimated along a long orbit: {lam:.3f}")
for T in (10, 20, 40, 80):
    x, g = 0.3, 1.0
    for t in range(T): g *= r * (1 - 2 * x); x = r * x * (1 - x)
    print(f"T = {T:2d}: |d x_T / d x_0| = {abs(g):.2e}, exp(lambda T) = {np.exp(lam * T):.2e}")
def r56_avg(x0, T=200):
    x, s, g, gs = x0, 0.0, 1.0, 0.0
    for t in range(T): g *= r * (1 - 2 * x); x = r * x * (1 - x); s += x; gs += g
    return s / T, gs / T                                                         # objective and its exact pathwise derivative
x0s = 0.3 + 0.01 * r56j_rng.normal(size=2000)                                    # smoothing: average over perturbed starts
grads = np.array([r56_avg(x0)[1] for x0 in x0s[:200]])
smooth = (np.mean([r56_avg(x)[0] for x in x0s + 0.01]) - np.mean([r56_avg(x)[0] for x in x0s])) / 0.01
print(f"mean state over T = 200: exact pathwise derivatives at 200 nearby starts have median magnitude {np.median(np.abs(grads)):.1e}; "
      f"the objective averaged over starts with noise 0.01 changes by {smooth:.3f} per unit shift (common random numbers)")
```

### Research state, 2024–2026

Three directions dominate. **Foundation models for PDEs** pretrain one network on many physical systems and fine-tune it: multiple physics pretraining (McCabe et al., 2023) with a shared normalisation across systems, Poseidon (Herde et al., 2024), a multiscale operator Transformer pretrained on fluid dynamics that reports sample-efficient transfer to 15 downstream tasks including unseen physics, and The Well (Ohana et al., 2024), a 15 TB collection of 16 simulation datasets intended to test such models beyond the small benchmarks of PDEBench. **Machine-learned weather and Earth-system models** have moved from deterministic to probabilistic forecasting (GenCast), hybrid physics–ML models (NeuralGCM) and foundation models (Aurora), with forecasting centres developing ML systems alongside their numerical models (ECMWF's AIFS is one example). **Optimisation and theory of physics-informed and operator learning**: second-order methods for PINNs (Rathore et al., 2024; Wang et al., 2025), the parametric complexity of operator learning (Lanthaler and Stuart, 2023), aliasing (Bartolucci et al., 2023), and mathematical guides to the field (Kovachki, Lanthaler and Stuart, 2024; Boullé and Townsend, 2024). The open problems are those of the sections above: honest baselines at matched accuracy (McGreivy and Hakim, 2024), long-horizon stability without blurring, uncertainty that includes model-form error, and generalisation outside the training distribution of physical regimes. All 2023–2025 results in this section were read at the level of their abstracts.

## Implementation laboratory

```python
import torch, torch.nn as nn, numpy as np, math, time
torch.manual_seed(0); dev = "cuda" if torch.cuda.is_available() else "cpu"; rng = np.random.default_rng(0)

# 1. Heat equation u_t = a u_xx on [0,1], u(0,t)=u(1,t)=0, u(x,0)=sin(pi x) + 0.5 sin(3 pi x). Exact solution known.
a = 0.1
exact = lambda x, t: torch.sin(math.pi * x) * torch.exp(-a * math.pi ** 2 * t) + 0.5 * torch.sin(3 * math.pi * x) * torch.exp(-9 * a * math.pi ** 2 * t)
net = nn.Sequential(nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1)).to(dev)
opt = torch.optim.Adam(net.parameters(), 1e-3); t0 = time.time()
for it in range(6000):
    xr = torch.rand(2000, 1, device=dev, requires_grad=True); tr = torch.rand(2000, 1, device=dev, requires_grad=True)
    u = net(torch.cat([xr, tr], 1))
    ut = torch.autograd.grad(u.sum(), tr, create_graph=True)[0]; ux = torch.autograd.grad(u.sum(), xr, create_graph=True)[0]
    uxx = torch.autograd.grad(ux.sum(), xr, create_graph=True)[0]
    x0 = torch.rand(200, 1, device=dev); tb = torch.rand(200, 1, device=dev)
    loss = ((ut - a * uxx) ** 2).mean() + ((net(torch.cat([x0, 0 * x0], 1)) - exact(x0, 0 * x0)) ** 2).mean() \
         + (net(torch.cat([0 * tb, tb], 1)) ** 2).mean() + (net(torch.cat([0 * tb + 1, tb], 1)) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
pinn_time = time.time() - t0
xg, tg = torch.meshgrid(torch.linspace(0, 1, 101, device=dev), torch.linspace(0, 1, 101, device=dev), indexing="ij")
with torch.no_grad(): up = net(torch.stack([xg.flatten(), tg.flatten()], 1)).view(101, 101)
ue = exact(xg, tg); rel = lambda a_, b_: ((a_ - b_).norm() / b_.norm()).item()
print(f"PINN: relative L2 error {rel(up, ue):.2e}, training time {pinn_time:.1f} s")
def fd_heat(nx, T=1.0):                                                          # explicit finite differences (FTCS)
    x = np.linspace(0, 1, nx); dx = x[1] - x[0]; dt = 0.4 * dx ** 2 / a; nt = int(np.ceil(T / dt)); dt = T / nt
    u = np.sin(np.pi * x) + 0.5 * np.sin(3 * np.pi * x)
    for _ in range(nt): u[1:-1] = u[1:-1] + a * dt / dx ** 2 * (u[2:] - 2 * u[1:-1] + u[:-2])
    return x, u
for nx in (26, 51, 101):
    t0 = time.time(); x, u = fd_heat(nx); el = time.time() - t0
    ue1 = exact(torch.tensor(x), torch.tensor(1.0)).numpy()
    print(f"finite differences nx={nx:3d}: relative error at t=1 {np.linalg.norm(u - ue1) / np.linalg.norm(ue1):.2e}, time {el * 1e3:.1f} ms")
with torch.no_grad(): up1 = net(torch.stack([torch.linspace(0, 1, 101, device=dev), torch.ones(101, device=dev)], 1))[:, 0]
print(f"PINN relative error at t=1: {rel(up1, exact(torch.linspace(0, 1, 101, device=dev), torch.tensor(1.0, device=dev))):.2e}")

# 2. Fourier neural operator (1D) learning the periodic heat-equation solution operator u(.,0) -> u(.,T); test at a finer grid.
T_, alpha_ = 0.002, 1.0
def sample_ic(n, N, rs):
    k = np.arange(1, 17); c = rs.normal(size=(n, 16)) / k ** 1.5; s = rs.normal(size=(n, 16)) / k ** 1.5
    x = np.linspace(0, 1, N, endpoint=False); u0 = c @ np.cos(2 * np.pi * np.outer(k, x)) + s @ np.sin(2 * np.pi * np.outer(k, x))
    U0 = np.fft.rfft(u0, axis=1); kk = np.arange(U0.shape[1]); uT = np.fft.irfft(U0 * np.exp(-alpha_ * (2 * np.pi * kk) ** 2 * T_), n=N, axis=1)
    return torch.tensor(u0, dtype=torch.float32, device=dev), torch.tensor(uT, dtype=torch.float32, device=dev)
class SpectralConv(nn.Module):
    def __init__(s, c, modes): super().__init__(); s.m = modes; s.w = nn.Parameter(torch.randn(c, c, modes, dtype=torch.cfloat) / c)
    def forward(s, v):
        V = torch.fft.rfft(v); out = torch.zeros_like(V); out[..., :s.m] = torch.einsum("bik,iok->bok", V[..., :s.m], s.w)
        return torch.fft.irfft(out, n=v.shape[-1])
class FNO(nn.Module):
    def __init__(s, c=32, modes=16, L=3):
        super().__init__(); s.lift = nn.Conv1d(2, c, 1); s.proj = nn.Sequential(nn.Conv1d(c, 64, 1), nn.GELU(), nn.Conv1d(64, 1, 1))
        s.spec = nn.ModuleList(SpectralConv(c, modes) for _ in range(L)); s.w = nn.ModuleList(nn.Conv1d(c, c, 1) for _ in range(L))
    def forward(s, u):
        x = torch.linspace(0, 1, u.shape[-1], device=u.device).expand(u.shape[0], -1)
        v = s.lift(torch.stack([u, x], 1))
        for i, (sp, w) in enumerate(zip(s.spec, s.w)): v = sp(v) + w(v); v = nn.functional.gelu(v) if i < len(s.spec) - 1 else v
        return s.proj(v)[:, 0]
fno = FNO().to(dev); opt = torch.optim.Adam(fno.parameters(), 1e-3); rs = np.random.default_rng(1)
u0_tr, uT_tr = sample_ic(2000, 64, rs)
for ep in range(1500):
    idx = torch.randint(0, 2000, (128,), device=dev); loss = ((fno(u0_tr[idx]) - uT_tr[idx]) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    for N in (64, 256):
        u0_te, uT_te = sample_ic(200, N, np.random.default_rng(7)); pred = fno(u0_te)
        print(f"FNO trained at 64 points, tested at {N}: relative L2 error {((pred - uT_te).norm() / uT_te.norm()).item():.3e} "
              f"(identity map error {((u0_te - uT_te).norm() / uT_te.norm()).item():.3f})")

# 3. SINDy: recover a damped oscillator x' = y, y' = -2x - 0.3y from noisy derivatives.
dt = 0.01; tt = np.arange(0, 20, dt); Z = np.zeros((len(tt), 2)); Z[0] = [2.0, 0.0]
for i in range(len(tt) - 1):                                                      # RK4 ground truth
    fz = lambda z: np.array([z[1], -2 * z[0] - 0.3 * z[1]])
    k1 = fz(Z[i]); k2 = fz(Z[i] + dt / 2 * k1); k3 = fz(Z[i] + dt / 2 * k2); k4 = fz(Z[i] + dt * k3); Z[i + 1] = Z[i] + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
Zn = Z + 0.001 * rng.normal(size=Z.shape); dZ = np.gradient(Zn, dt, axis=0)
x, y = Zn[:, 0], Zn[:, 1]; names = ["1", "x", "y", "x^2", "xy", "y^2", "x^3", "sin x"]
Theta = np.stack([np.ones_like(x), x, y, x ** 2, x * y, y ** 2, x ** 3, np.sin(x)], 1)
Xi = np.linalg.lstsq(Theta, dZ, rcond=None)[0]
for _ in range(10):                                                               # sequentially thresholded least squares
    small = np.abs(Xi) < 0.05; Xi[small] = 0
    for j in range(2):
        big = ~small[:, j]; Xi[big, j] = np.linalg.lstsq(Theta[:, big], dZ[:, j], rcond=None)[0]
for j, v in enumerate(["x'", "y'"]):
    print(f"SINDy {v} = " + " + ".join(f"{Xi[i, j]:.3f} {names[i]}" for i in range(len(names)) if Xi[i, j] != 0))

# 4. Energy drift: explicit Euler vs symplectic Euler for a harmonic oscillator (H = (p^2 + q^2) / 2).
h, steps = 0.05, 2000
q, p = 1.0, 0.0; qs, ps = 1.0, 0.0
for _ in range(steps):
    q, p = q + h * p, p - h * q                       # explicit Euler
    ps = ps - h * qs; qs = qs + h * ps                # symplectic Euler (kick then drift)
print(f"energy after {steps} steps (initial 0.5): explicit Euler {(q ** 2 + p ** 2) / 2:.3f} (theory {0.5 * (1 + h ** 2) ** steps:.3f}), "
      f"symplectic Euler {(qs ** 2 + ps ** 2) / 2:.4f}")

# 5. Differentiable simulation: choose the launch speed so that a projectile with drag lands at x = 10.
def land_x(v0, angle=0.6, dt=0.01, k=0.1):
    pos = torch.zeros(2); vel = torch.stack([v0 * torch.cos(torch.tensor(angle)), v0 * torch.sin(torch.tensor(angle))])
    for _ in range(400):
        acc = torch.tensor([0.0, -9.81]) - k * vel * vel.norm()
        vel = vel + dt * acc; new = pos + dt * vel
        if new[1] < 0:                                                            # interpolate the landing point (differentiable in v0)
            frac = pos[1] / (pos[1] - new[1]); return pos[0] + frac * (new[0] - pos[0])
        pos = new
    return pos[0]
v0 = torch.tensor(8.0, requires_grad=True); opt = torch.optim.Adam([v0], lr=0.3)
for it in range(200):
    loss = (land_x(v0) - 10.0) ** 2; opt.zero_grad(); loss.backward(); opt.step()
print(f"differentiable simulation: launch speed {v0.item():.3f} lands at x = {land_x(v0.detach()).item():.4f} (target 10)")
```

**Measured results.** These are from one run on a CPU; the block takes about 100 seconds, most of it PINN training. (An earlier run on an RTX 3090 gave a PINN error of $2.2\times10^{-2}$ and an FNO error of $9.3\times10^{-3}$ at 256 points; the trained networks differ across hardware and random streams, so these single-run numbers illustrate rather than rank.) The PINN for the heat equation reached a relative $L^2$ error of $7.0\times10^{-3}$ over the space–time domain ($1.5\times10^{-2}$ at $t=1$) after 6,000 Adam steps and about 75 s of training. Explicit finite differences reached $1.8\times10^{-3}$, $4.6\times10^{-4}$, and $1.1\times10^{-4}$ at $t=1$ with 26, 51, and 101 grid points, in a few milliseconds each (timings vary between runs). They were more accurate at $t=1$ by one to two orders of magnitude and roughly ten thousand times faster, with error falling fourfold per halving of the grid spacing, as a second-order scheme should (a verification check). The PINN could be trained longer or with better weighting, but the comparison illustrates why PINNs are not a default forward solver. The Fourier neural operator, trained on 2,000 random initial conditions at 64 grid points, predicted the heat-equation solution on new initial conditions with relative error $2.5\times10^{-3}$ at 64 points and $2.5\times10^{-3}$ at 256 points, a resolution never seen in training, compared with 0.227 for the trivial identity map. SINDy recovered $\dot x=1.000y$ and $\dot y=-2.000x-0.300y$ exactly from slightly noisy data, with all spurious library terms thresholded away. After 2,000 steps of size 0.05, explicit Euler inflated the oscillator's energy from 0.5 to 73.7, exactly $0.5(1+h^2)^{2000}$, while symplectic Euler kept it at 0.511, a bounded oscillation. Gradient descent through 400 differentiable simulation steps found a launch speed of 16.29 that lands the projectile at $x=10.0000$.

## Interview questions with model answers

**"What is a PINN, and when would you use one?"** It is a network $u_\theta(x,t)$ trained to minimize the PDE residual at collocation points (computed by autodiff), plus boundary, initial, and data misfits. It is useful for inverse problems and for combining sparse data with physics. For standard forward problems, classical solvers are usually faster and more accurate, so compare against them.

**"Why might a PINN fail to train?"** Loss terms with very different gradient scales, spectral bias against high-frequency solutions, stiffness, violation of temporal causality, discontinuities, and ill-conditioned landscapes. Fixes include adaptive weighting, hard constraints, Fourier features, causal training or time marching, and domain decomposition.

**"How does a Fourier neural operator achieve resolution independence?"** Its learned weights multiply a fixed number of Fourier modes, which are defined independently of the grid, and the pointwise maps are also grid-independent. The same parameters apply at any resolution. It cannot create detail beyond the retained modes.

**"How do you learn dynamics that conserve energy?"** Learn a scalar Hamiltonian and derive the vector field from its symplectic gradient, so that the learned energy is conserved exactly. Integrate with a symplectic method to avoid numerical drift.

**"How would you identify governing equations from data?"** If a symbolic form is plausible, use SINDy with a library of candidate terms and sparse regression, with careful derivative estimation. Otherwise, fit a neural ODE, ideally as a correction to known physics, and validate with long-horizon rollouts and out-of-distribution initial conditions.

**"Your ML weather or flow model is 1,000× faster than the solver. What else must you report?"** Accuracy at matched resolution and horizon, behaviour on long rollouts and extremes, out-of-distribution tests, hardware for both, the cost of generating training data and training, and whether physical constraints are respected.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Scientific ML interviews (for physics-based simulation, weather, materials, or robotics dynamics) test whether a candidate respects numerical analysis while using learning.

**Q1 (depth). "Why do neural networks struggle to fit high-frequency functions, and what helps?"** Networks trained by gradient descent learn low-frequency components of a target much faster than high-frequency ones, the "spectral bias" (Rahaman et al., 2019): for an MLP with standard initialization, the neural-tangent-kernel eigenvalues associated with high-frequency functions are small, so those components converge slowly. This makes PINNs and coordinate networks fit smooth approximations and miss sharp features, boundary layers, or fine textures. Remedies are Fourier feature mappings of the input, $x\mapsto[\sin(2\pi Bx),\cos(2\pi Bx)]$ with random frequencies $B$ (Tancik et al., 2020), which shift the kernel's spectrum towards higher frequencies, as in NeRF's positional encoding (Chapter 51's short questions); periodic activations (SIREN); and multi-scale architectures. The scale of $B$ is a bias–variance knob: too large gives noisy interpolation. In the laboratory, a ReLU MLP fitting $\sin2\pi x+0.5\sin32\pi x$ removes the low-frequency component within 200 steps (residual amplitude $0.006$ of $1.0$) but after 3,000 steps still leaves $0.48$ of the $0.5$ amplitude at the high frequency.

**Q2 (math). "Why does a symplectic integrator keep energy bounded where explicit Euler does not?"** For a harmonic oscillator $\dot q=p$, $\dot p=-q$, explicit Euler maps $(q,p)\to(q+hp,p-hq)$, whose matrix has determinant $1+h^2$, so the phase-space area, and the energy $\tfrac12(q^2+p^2)$, grow by a factor $1+h^2$ every step and diverge exponentially. The leapfrog (Störmer–Verlet) method updates $p$ by half a step, $q$ by a full step with the new $p$, and $p$ by another half step; each sub-step is a shear with determinant one, so the method preserves phase-space volume and is symplectic. It does not conserve the energy exactly, but it exactly conserves a nearby "shadow" Hamiltonian, so the energy error stays bounded, of order $h^2$, for exponentially long times. Learned dynamics models inherit the same issue: a network trained to predict one-step updates is a learned integrator, and architectures that preserve structure (Hamiltonian neural networks, symplectic networks, integration with leapfrog) avoid energy drift in long rollouts (the short questions above). In the laboratory, with $h=0.05$ over 10,000 steps, Euler's energy grows from $0.5$ to $3.5\times10^{10}$, exactly as $0.5(1+h^2)^n$ predicts, while leapfrog's energy error never exceeds $3\times10^{-4}$.

**Q3 (depth). "Your learned simulator is accurate for one step but its rollouts diverge after 50 steps. What do you do?"** One-step training minimizes error on states from the true trajectory distribution, but during a rollout the model sees its own slightly wrong outputs, a distribution shift that compounds, like the behavioural-cloning problem of Chapter 30, Q1. Remedies are training on multi-step rollouts with backpropagation through several steps (more expensive, possibly unstable); adding noise to inputs during training so that the model learns to correct small errors (Sanchez-Gonzalez et al., 2020, used this for learned particle simulators); the "pushforward trick," which feeds the model's own predictions as inputs without backpropagating through them; predicting differences or using architectures that preserve conserved quantities; and evaluating with rollout metrics, not one-step error, during model selection. For chaotic systems, pointwise accuracy beyond the predictability horizon is impossible, so evaluation must also use statistical measures (energy spectra, climatology, ensemble spread), as is standard in ML weather prediction.

**Q4 (depth). "Why nondimensionalize inputs and outputs before training a physics model?"** Physical variables span very different magnitudes in SI units, for example pressures of $10^5$ Pa and velocities of $10$ m/s, which makes the loss dominated by the largest variables and the optimization ill-conditioned (Chapter 5, Q1). Rewriting the equations in dimensionless variables, scaled by characteristic lengths, times, and magnitudes, puts all quantities near unit scale and exposes the dimensionless groups (Reynolds, Mach, Péclet numbers) that actually determine the behaviour, which also tells the model what to condition on: two flows with the same Reynolds number are similar whatever their absolute size. For PINNs, the relative weights of the PDE residual, boundary, and initial-condition losses depend on the units, which is a major reason PINN training is fragile; nondimensionalization and adaptive loss weighting help. It also makes models transferable across scales within the same dimensionless regime and reveals extrapolation when a test case's dimensionless numbers lie outside the training range.

**Q5 (stats). "How should a surrogate model that replaces a simulator be validated?"** Beyond held-out error on random samples, test the regimes in which it will be used: parameter values at and beyond the edges of the training distribution, rare but important events (extremes, instabilities, shocks), long rollouts (Q3), and invariances and conservation laws (mass, energy, momentum) that the solver satisfies exactly. Quantify uncertainty with ensembles or other methods (Chapter 55) and check that it grows where errors grow. Compare against the simulator on the downstream decision, not only on field errors: a surrogate used for design optimization may be exploited by the optimizer in regions where it is wrong, exactly as a learned reward model is exploited in RL (Chapter 35, Q3), so the final candidates must be verified with the simulator. Report speedups together with the accuracy at which they are obtained, since a coarse-grid solver run at the same cost is the fair baseline.

```python
# Checks for the interview answers of this section.
import numpy as np, torch
torch.manual_seed(0)

# Q1: spectral bias: an MLP fits the low-frequency part of the target before the high-frequency part.
x = torch.linspace(0, 1, 512)[:, None]; low = torch.sin(2 * np.pi * x); high = 0.5 * torch.sin(2 * np.pi * 16 * x); y = low + high
net = torch.nn.Sequential(torch.nn.Linear(1, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 1)); opt = torch.optim.Adam(net.parameters(), 1e-3)
for step in range(1, 3001):
    opt.zero_grad(); loss = ((net(x) - y) ** 2).mean(); loss.backward(); opt.step()
    if step in (200, 1000, 3000):
        r = (net(x) - y).detach().squeeze().numpy(); spec = np.abs(np.fft.rfft(r)) / 256
        print(f"Q1 step {step}: residual amplitude at frequency 1 = {spec[1]:.3f}, at frequency 16 = {spec[16]:.3f} (target amplitudes 1.0 and 0.5)")

# Q2: energy drift of explicit Euler vs leapfrog for a harmonic oscillator.
h, steps = 0.05, 10_000
q, p = 1.0, 0.0
for _ in range(steps): q, p = q + h * p, p - h * q
E_euler = 0.5 * (q * q + p * p)
q, p = 1.0, 0.0; Emax = 0
for _ in range(steps):
    p -= 0.5 * h * q; q += h * p; p -= 0.5 * h * q; Emax = max(Emax, abs(0.5 * (q * q + p * p) - 0.5))
print(f"Q2 energy after {steps} steps: Euler {E_euler:.3e} (start 0.5, predicted 0.5 (1+h^2)^n = {0.5 * (1 + h * h) ** steps:.3e}); leapfrog max |error| {Emax:.2e}")
```

**Q6 (math). "Your explicit solver blows up when you halve the grid spacing, although it was fine before. Why?"** Stability of explicit diffusion requires $r=ak/h^2\le\frac12$: von Neumann analysis gives the amplification factor $1-4r\sin^2(\xi h/2)$, whose grid-scale value $1-4r$ falls below $-1$ when $r>\frac12$. Halving $h$ with the same time step quadruples $r$. Round-off excites the grid-scale mode, which then grows by $\lvert1-4r\rvert$ per step (1.0395 at $r=0.51$ in the laboratory, matching the theory to four digits). Either quarter the step, use an implicit scheme, or, for advection, respect the CFL condition $\nu\le1$. By the Lax equivalence theorem, a consistent scheme converges exactly when it is stable, so this check is not optional.

**Q7 (depth). "You need to recover an initial temperature field from a noisy measurement at a later time. How do you approach it?"** Recognise that the problem is ill posed: each Fourier mode is damped by $e^{-a(2\pi k)^2T}$, so inversion amplifies noise in mode $k$ by the inverse of that factor (relative error $10^{136}$ for naive inversion in the laboratory). Regularise: Tikhonov or spectral cut-off with the parameter chosen by the discrepancy principle or cross-validation, or a Bayesian prior whose posterior covariance shows which features the data cannot determine. Expect to lose the information carried by modes damped below the noise level (the best reconstruction there had relative error 0.105). If a PINN is used, compare it with the explicit regularised solution and report its implicit regularisation.

**Q8 (depth). "Your learned interatomic model has excellent force errors but the molecular-dynamics simulation heats up. What is happening?"** If the model predicts forces directly, the field need not be conservative; any curl component does work around orbits, and the energy drifts even with a symplectic integrator (in the laboratory, a 1% rotational error made the energy grow as $e^{\epsilon t}$, by a factor 7.39 over 200 time units, while a 1% potential error kept it within 0.02). Predict a scalar energy and differentiate it, so that forces are conservative by construction; check energy conservation in an NVE run and evaluate with simulation observables, since test-set force accuracy does not predict simulation stability (Fu et al., 2023).

**Q9 (stats). "How should a probabilistic ML weather model be evaluated?"** With proper scoring rules on the full distribution, chiefly CRPS for each variable and lead time, computed with the fair ensemble estimator so that ensemble size is not penalised (0.1141 with 5 members against 0.1176 with 50 in the laboratory, while the plug-in estimator gave 0.1382 and 0.1199); spread–skill ratios for calibration; energy spectra to detect blurring; and event-based scores for extremes. Deterministic RMSE alone rewards the blurred conditional mean, which removes all power at unpredictable scales. Compare with the operational ensemble at matched resolution and lead time, and remember that the verifying analysis has its own errors.

```python
# Checks for Q6 and Q9.
import numpy as np
# Q6: the FTCS amplification factor of the grid-scale mode exceeds 1 in magnitude exactly when r > 1/2.
r56q = np.array([0.25, 0.5, 0.51, 1.0]); print("Q6 |1 - 4r| for r = 0.25, 0.5, 0.51, 1.0:", np.abs(1 - 4 * r56q))
# Q9: CRPS of a Gaussian N(mu, s^2) has the closed form s [z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi)]; compare with the fair ensemble estimator.
from scipy.stats import norm
g56q = np.random.default_rng(5610); mu, s, y = 0.0, 1.0, 0.7; z = (y - mu) / s
closed = s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
E = g56q.normal(mu, s, 2000); fair = np.mean(np.abs(E - y)) - np.abs(E[:, None] - E[None, :]).sum() / (2 * 2000 * 1999)
print(f"Q9 CRPS of N(0,1) at y = 0.7: closed form {closed:.4f}, fair estimate from 2,000 members {fair:.4f}")
```

## Exercises

**Exercise 56.1.** Show that explicit Euler multiplies the energy of $\dot q=p,\ \dot p=-q$ by $1+h^2$ per step.

*Solution.* $q'=q+hp$ and $p'=p-hq$, so $q'^2+p'^2=q^2+2hqp+h^2p^2+p^2-2hpq+h^2q^2=(1+h^2)(q^2+p^2)$.

**Exercise 56.2.** Write the PINN residual for Burgers' equation $u_t+uu_x=\nu u_{xx}$.

*Solution.* $r_\theta=\partial_tu_\theta+u_\theta\partial_xu_\theta-\nu\partial_{xx}u_\theta$, evaluated at collocation points with autodiff.

**Exercise 56.3.** What is the exact solution operator of the periodic heat equation in Fourier space, and what does it imply for an FNO?

*Solution.* $\hat u_k(T)=\hat u_k(0)e^{-\alpha(2\pi k)^2T}$, a diagonal multiplier. A single spectral layer with $R$ equal to this multiplier, with identity lifting and projection, represents it exactly, so the FNO's inductive bias matches the problem.

**Exercise 56.4.** A drag force depends on fluid density $\rho$, speed $v$, diameter $d$, and viscosity $\mu$. How many dimensionless groups govern the drag coefficient?

*Solution.* There are 5 variables (force, $\rho$, $v$, $d$, $\mu$) and 3 dimensions (mass, length, time), so $5-3=2$ groups: the drag coefficient $F/(\rho v^2d^2)$ and the Reynolds number $\rho vd/\mu$. Hence $C_D=\phi(\mathrm{Re})$.

**Exercise 56.5.** Derive the amplification factor of the upwind scheme $U_j^{n+1}=U_j^n-\nu(U_j^n-U_{j-1}^n)$ and show that it is stable if and only if $0\le\nu\le1$.

*Solution.* Substituting $U_j^n=g^ne^{i\theta j}$ gives $g=1-\nu(1-e^{-i\theta})$, so $\lvert g\rvert^2=(1-\nu+\nu\cos\theta)^2+\nu^2\sin^2\theta=1-2\nu(1-\nu)(1-\cos\theta)$. For all $\theta$ this is at most 1 if and only if $\nu(1-\nu)\ge0$, that is $0\le\nu\le1$. At $\theta=\pi$, $\lvert g\rvert=\lvert1-2\nu\rvert$, which exceeds 1 for $\nu>1$.

**Exercise 56.6.** Show that the Tikhonov solution of a diagonal inverse problem $\hat y_k=g_k\hat u_k+\hat\varepsilon_k$ is $\hat u_k=g_k\hat y_k/(g_k^2+\lambda)$ and write its bias and variance per mode for noise variance $\sigma^2$.

*Solution.* Minimising $\lvert\hat y_k-g_k\hat u_k\rvert^2+\lambda\lvert\hat u_k\rvert^2$ per mode gives the formula. Its mean is $\frac{g_k^2}{g_k^2+\lambda}\hat u_k$, so the bias is $-\frac{\lambda}{g_k^2+\lambda}\hat u_k$, and its variance is $\frac{g_k^2\sigma^2}{(g_k^2+\lambda)^2}$. Modes with $g_k^2\gg\lambda$ are unbiased with variance $\sigma^2/g_k^2$; modes with $g_k^2\ll\lambda$ are suppressed, with bias $-\hat u_k$ and small variance.

**Exercise 56.7.** A forecast ensemble has members $\lbrace0,1\rbrace$ and the outcome is $y=1$. Compute the plug-in and fair CRPS.

*Solution.* $\mathbb E\lvert X-y\rvert=\frac12(1+0)=0.5$. The sum of $\lvert x_i-x_j\rvert$ over ordered pairs is 2. Plug-in: $0.5-2/(2\cdot4)=0.25$. Fair: $0.5-2/(2\cdot2)=0$. The fair score treats the two members as a sample from a distribution whose CRPS at $y=1$ is estimated without the small-ensemble penalty.

**Exercise 56.8.** Explain why the posterior rank statistic in simulation-based calibration is uniform when posterior sampling is exact.

*Solution.* Draw $\theta\sim p(\theta)$ and $y\sim p(y\mid\theta)$; then, given $y$, $\theta$ is a draw from $p(\theta\mid y)$, and the $L$ posterior samples are independent draws from the same distribution. The $L+1$ values are exchangeable, so each ordering is equally likely and the rank of $\theta$ is uniform on $\lbrace0,\dots,L\rbrace$ (ties have probability zero for continuous parameters).

**Exercise 56.9.** A surrogate for a composite rod predicts accurate temperatures for one time step. Over a long simulation with insulated ends, the total heat increases. Its network predicts one update value per cell. How would you find the source of the drift and change the update?

*Solution.* Record the change in total heat at every step and compare it with the specified boundary flux, which is zero. Compare interface fluxes on either side of each material boundary with the reference solver. Predict one shared flux per interior face, then compute each update as incoming minus outgoing flux. That restores the global balance. Check stability and temperature accuracy separately after the change, since conservation does not bound local errors.

## Fundamentals and follow-up

### Numerical derivatives and verification

**Fundamentals.** For $u(x)=x^2$, compute the centered difference $(u(x+h)-u(x-h))/(2h)$ at $x=2$ and $h=0.1$.

**Follow-up.** For a smooth function, why does centered differencing often have error proportional to $h^2$, and why can shrinking $h$ eventually make it worse?

### Worked solutions

**Fundamentals.** The difference is $(4.41-3.61)/0.2=4$. The exact derivative is $2x=4$ at this point.

**Follow-up.** Taylor expansion through third order yields numerator $2hu'(x)+h^3u'''(x)/3$ plus higher-order terms when the derivatives exist. Division by $2h$ gives the leading error $h^2u'''(x)/6$. In floating point, almost equal rounded function values are subtracted and the rounding error is then divided by a small number.

## Further reading

Raissi, Perdikaris, and Karniadakis, "Physics-informed neural networks" (J. Comput. Phys. 2019). Karniadakis et al., "Physics-informed machine learning" (Nature Reviews Physics 2021). Krishnapriyan et al., "Characterizing possible failure modes in physics-informed neural networks" (NeurIPS 2021). Wang, Teng, and Perdikaris, "Understanding and mitigating gradient pathologies in PINNs" (2021). McGreivy and Hakim, "Weak baselines and reporting biases lead to overoptimism in machine learning for fluid-related PDEs" (Nature Machine Intelligence 2024). Lu et al., "DeepONet" (Nature Machine Intelligence 2021). Li et al., "Fourier neural operator" (ICLR 2021). Kovachki et al., "Neural operator" (JMLR 2023). Chen et al., "Neural ordinary differential equations" (NeurIPS 2018). Rackauckas et al., "Universal differential equations" (2020). Brunton, Proctor, and Kutz, "SINDy" (PNAS 2016). Greydanus, Dzamba, and Yosinski, "Hamiltonian neural networks" (NeurIPS 2019). Hairer, Lubich, and Wanner, *Geometric Numerical Integration* (2006). Lam et al., "GraphCast" (Science 2023). Brunton and Kutz, *Data-Driven Science and Engineering* (2nd ed., 2022). LeVeque, *Finite Difference Methods for Ordinary and Partial Differential Equations* (2007). Chapter 19 covers ODE-based sequence layers, and Chapter 30 covers model-based control.

For the theory part: LeVeque, *Finite Difference Methods for Ordinary and Partial Differential Equations* (2007), for consistency, stability, von Neumann analysis and the Lax equivalence theorem; Stuart, "Inverse problems: a Bayesian perspective" (Acta Numerica 2010) and Kaipio and Somersalo (2005); Wang, Yu and Perdikaris, "When and why PINNs fail to train" ([arXiv:2007.14527](https://arxiv.org/abs/2007.14527)); Rathore et al., "Challenges in training PINNs: a loss landscape perspective" ([arXiv:2402.01868](https://arxiv.org/abs/2402.01868)); Wang et al., "Gradient alignment in physics-informed neural networks" ([arXiv:2502.00604](https://arxiv.org/abs/2502.00604)); Wang et al., PirateNets ([arXiv:2402.00326](https://arxiv.org/abs/2402.00326)); Lanthaler, Mishra and Karniadakis, "Error estimates for DeepONets" ([arXiv:2102.09618](https://arxiv.org/abs/2102.09618)); Lanthaler and Stuart, "The parametric complexity of operator learning" ([arXiv:2306.15924](https://arxiv.org/abs/2306.15924)); Seidman et al., NOMAD ([arXiv:2206.03551](https://arxiv.org/abs/2206.03551)); Bartolucci et al., "Representation equivalent neural operators" ([arXiv:2305.19913](https://arxiv.org/abs/2305.19913)); Raonić et al., "Convolutional neural operators" ([arXiv:2302.01178](https://arxiv.org/abs/2302.01178)); Kovachki, Lanthaler and Stuart, "Operator learning: algorithms and analysis" ([arXiv:2402.15715](https://arxiv.org/abs/2402.15715)); Boullé and Townsend, "A mathematical guide to operator learning" ([arXiv:2312.14688](https://arxiv.org/abs/2312.14688)); Brandstetter, Worrall and Welling, "Message passing neural PDE solvers" ([arXiv:2202.03376](https://arxiv.org/abs/2202.03376)); Lippe et al., PDE-Refiner ([arXiv:2308.05732](https://arxiv.org/abs/2308.05732)); Gneiting and Raftery, "Strictly proper scoring rules" (JASA 2007); Price et al., GenCast ([arXiv:2312.15796](https://arxiv.org/abs/2312.15796)); Kochkov et al., NeuralGCM ([arXiv:2311.07222](https://arxiv.org/abs/2311.07222)); Bodnar et al., Aurora ([arXiv:2405.13063](https://arxiv.org/abs/2405.13063)); Rasp et al., WeatherBench 2 ([arXiv:2308.15560](https://arxiv.org/abs/2308.15560)); Messenger and Bortz, weak SINDy ([arXiv:2005.04339](https://arxiv.org/abs/2005.04339)); Brunton et al., "Modern Koopman theory for dynamical systems" ([arXiv:2102.12086](https://arxiv.org/abs/2102.12086)); Hemati et al., "De-biasing the dynamic mode decomposition" ([arXiv:1502.03854](https://arxiv.org/abs/1502.03854)); Batzner et al., NequIP ([arXiv:2101.03164](https://arxiv.org/abs/2101.03164)); Batatia et al., MACE ([arXiv:2206.07697](https://arxiv.org/abs/2206.07697)) and MACE-MP-0 ([arXiv:2401.00096](https://arxiv.org/abs/2401.00096)); Fu et al., "Forces are not enough" ([arXiv:2210.07237](https://arxiv.org/abs/2210.07237)); Kennedy and O'Hagan, "Bayesian calibration of computer models" (JRSS B 2001); Cranmer, Brehmer and Louppe, "The frontier of simulation-based inference" ([arXiv:1911.01429](https://arxiv.org/abs/1911.01429)); Talts et al., "Validating Bayesian inference algorithms with simulation-based calibration" ([arXiv:1804.06788](https://arxiv.org/abs/1804.06788)); Metz et al., "Gradients are not all you need" ([arXiv:2111.05803](https://arxiv.org/abs/2111.05803)); Suh et al., "Do differentiable simulators give better policy gradients?" ([arXiv:2202.00817](https://arxiv.org/abs/2202.00817)); McCabe et al., multiple physics pretraining ([arXiv:2310.02994](https://arxiv.org/abs/2310.02994)); Herde et al., Poseidon ([arXiv:2405.19101](https://arxiv.org/abs/2405.19101)); Ohana et al., The Well ([arXiv:2412.00568](https://arxiv.org/abs/2412.00568)). The 2023–2025 papers were read at the level of their abstracts.
