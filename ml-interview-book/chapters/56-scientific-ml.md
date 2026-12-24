# Scientific machine learning

Suppose a simulator predicts the temperature along a metal rod. If we need predictions for thousands of material settings, running the same numerical solver each time may be too expensive. A learned model can approximate those runs, but we need to know why its answer is wrong when it disagrees. The solver could be inaccurate, the physical model could omit an effect, or the learned approximation could have failed. We will use equations with known solutions to tell those cases apart and to see what the physics contributes to training.

Scientific machine learning is the part of machine learning that works with, rather than instead of, the equations of science. Its methods fall into a few families. A **surrogate** replaces an expensive simulator by a cheap learned function. A **physics-informed** model uses the equations as part of its training loss. A **neural operator** learns the map from a problem's inputs (a coefficient field, an initial state) to its solution, so that one network answers a whole family of problems. **System identification** learns the equations themselves from data. **Differentiable simulation** passes gradients through a classical solver. And **structure-preserving** models build conservation laws and symmetries into the architecture. The second half of the chapter covers the numerical analysis that every one of these methods inherits, the theory of inverse problems, learned weather models, and the use of machine learning for scientific discovery more broadly, including protein structure, materials and automated search over programs.

**The running example.** A rod of length 1 has its ends held at temperature 0. Its temperature $u(x,t)$ at position $x\in[0,1]$ and time $t\ge0$ obeys the **heat equation**

```math
\frac{\partial u}{\partial t}=a\frac{\partial^2u}{\partial x^2},\qquad u(0,t)=u(1,t)=0,\qquad u(x,0)=\sin(\pi x).
```

The number $a>0$ is the **diffusivity**, a material property with units of length squared per time: copper has a large $a$ and spreads heat quickly, stainless steel a small one. The equation says that a point warms up when it is colder than the average of its neighbours, since $\partial^2u/\partial x^2$ is positive at a local minimum. We can solve it exactly. Try $u(x,t)=c(t)\sin(\pi x)$. Then $\partial^2u/\partial x^2=-\pi^2c(t)\sin(\pi x)$, and the equation becomes $c'(t)=-a\pi^2c(t)$, so $c(t)=e^{-a\pi^2t}$ and

```math
u(x,t)=e^{-a\pi^2t}\sin(\pi x).
```

With $a=0.1$, the temperature at the midpoint at time $t=1$ is $e^{-0.1\pi^2}=e^{-0.987}=0.3727$. Because we know the answer, every method in this chapter can be checked against it.

## Surrogate models

A simulator maps inputs $\lambda$ (material parameters, boundary conditions, or design variables) to outputs $u$, often at a cost of hours per run. In the running example, $\lambda$ is the diffusivity $a$ and the output is the midpoint temperature at $t=1$; a real case might be a crash simulation that takes a day per car design. A **surrogate** $\hat u=f_\theta(\lambda)$ learned from a set of simulations makes design optimization, uncertainty propagation and real-time control feasible, because each evaluation costs microseconds instead of hours.

The design questions are the usual ones of supervised learning, made sharper by small data. **How should the training inputs be sampled?** With only a few dozen runs, every one must count. Space-filling designs spread the points evenly: a **Latin hypercube** divides each input's range into as many slices as there are runs and puts exactly one run in each slice, so no input value is sampled twice while others are missed; **Sobol** sequences are deterministic low-discrepancy points with a similar purpose. Adaptive sampling instead places new runs where the surrogate is most uncertain or where an optimizer wants to look, as in Bayesian optimization (Chapter 55). **How far does the surrogate extrapolate?** Outside the sampled region it can be physically implausible even with low in-distribution error. **Does it need calibrated uncertainty?** For decisions it usually does; Gaussian processes give it naturally for small data, and ensembles for larger data.

The next program makes these points concrete. The "simulator" is a finite-difference solver for the rod. We sample six values of $a$ in $[0.05,0.5]$ by Latin hypercube, fit a Gaussian process, and ask it about $a=0.1$ and $0.3$ (inside the range) and $a=1.0$ and $1.5$ (outside). Inside, the surrogate is accurate (0.369 against the simulator's 0.372 at $a=0.1$; 0.0517 against 0.0518 at $a=0.3$) and its standard deviation is small. Outside, its mean falls back to the prior mean and predicts a slightly negative temperature at $a=1.0$, which is physically impossible for this problem, but its standard deviation jumps from about 0.001 to 0.37 and so announces that it does not know. A neural network fitted to the same six points would give some answer outside the range with no such warning, which is the strongest argument for surrogates with uncertainty when data are few.

**Reduced-order models** are a classical relative of surrogates. Collect solution fields (snapshots) from many runs as columns of a matrix, take its singular value decomposition (Chapter 1), and keep the leading left singular vectors as a basis. This is **proper orthogonal decomposition** (POD). Any snapshot is then approximated by a few coefficients in that basis, and one either evolves the coefficients by projecting the equations onto the basis (a Galerkin reduced-order model) or learns how the coefficients depend on the inputs. The method works when the snapshots are close to a low-dimensional subspace. For the rod with initial condition $\sin(\pi x)+0.5\sin(3\pi x)$, every solution is $e^{-a\pi^2t}\sin(\pi x)+0.5e^{-9a\pi^2t}\sin(3\pi x)$, a combination of two fixed shapes, so 50 snapshots for different $a$ have exactly two nonzero singular values. The program confirms it (15.17 and 1.26, then zeros). Later, in the section on operator learning, we will see a family where POD needs many modes: solutions that move rather than decay.

```python
import warnings; warnings.filterwarnings('ignore')
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from scipy.stats import qmc

def simulator(a, n=41, T=1.0):
    """Explicit finite differences for u_t = a u_xx on [0, 1], u = 0 at the ends, u(x, 0) = sin(pi x).
    Returns the midpoint temperature at time T (the 'expensive' output)."""
    x = np.linspace(0, 1, n); h = x[1] - x[0]; k = 0.4 * h * h / a; steps = int(np.ceil(T / k)); k = T / steps
    u = np.sin(np.pi * x)
    for _ in range(steps):
        u[1:-1] += a * k / h ** 2 * (u[2:] - 2 * u[1:-1] + u[:-2])
    return u[n // 2]

exact = lambda a: np.exp(-a * np.pi ** 2)                  # known answer for this initial condition
print(f"a = 0.1: simulator {simulator(0.1):.4f}, exact {exact(0.1):.4f}")
# Design: 6 Latin-hypercube samples of a in [0.05, 0.5]; fit a Gaussian-process surrogate to the output.
a_train = qmc.scale(qmc.LatinHypercube(d=1, seed=0).random(6), 0.05, 0.5).ravel()
y_train = np.array([simulator(a) for a in a_train])
gp = GaussianProcessRegressor(ConstantKernel(0.1, (1e-3, 10)) * RBF(0.2, (0.02, 2)), alpha=1e-8, n_restarts_optimizer=5, random_state=0).fit(a_train[:, None], y_train)
for a in (0.1, 0.3, 1.0, 1.5):
    m, s = gp.predict(np.array([[a]]), return_std=True)
    print(f"a = {a:.1f}: surrogate {m[0]:+.4f} (sd {s[0]:.4f}), exact {exact(a):.4f}, "
          f"{'inside' if 0.05 <= a <= 0.5 else 'OUTSIDE'} the training range")
# POD: snapshots of the field for many a, with initial condition sin(pi x) + 0.5 sin(3 pi x).
x = np.linspace(0, 1, 101)
snaps = np.stack([np.exp(-a * np.pi ** 2) * np.sin(np.pi * x) + 0.5 * np.exp(-9 * a * np.pi ** 2) * np.sin(3 * np.pi * x)
                  for a in np.linspace(0.01, 0.5, 50)], 1)
sv = np.linalg.svd(snaps, compute_uv=False)
print("POD singular values (first four):", np.round(sv[:4], 4), "-> the family has exactly two modes")
```

**Practice.** (a) You may afford 10 runs of a simulator with three inputs. Why is a Latin hypercube better than a $3\times3\times3$ grid? (b) The surrogate's prediction outside the training range is negative. Name two ways to prevent physically impossible outputs. (c) Why do the POD singular values of the rod family drop to zero after two?

**Solutions.** (a) A full grid with three levels needs 27 runs; with 10 runs a grid would leave whole inputs at one or two values. A Latin hypercube with 10 runs gives each input 10 distinct values. (b) Model a transformed output that is unconstrained, for example the logarithm of the temperature for a positive quantity, or build the constraint into the output layer (a softplus or exponential). Better still, do not query the surrogate outside its range, and use its uncertainty to detect when this happens. (c) Every snapshot is a combination of $\sin(\pi x)$ and $\sin(3\pi x)$, so the matrix of snapshots has rank two.

## Physics-informed neural networks

Consider a PDE $\mathcal{N}[u]{}(x,t)=0$ on a domain with boundary and initial conditions $\mathcal{B}[u]=0$. For the rod, $\mathcal N[u]=u_t-au_{xx}$ (subscripts denote partial derivatives), and $\mathcal B$ collects $u(0,t)$, $u(1,t)$ and $u(x,0)-\sin(\pi x)$. A **physics-informed neural network** (PINN; Raissi, Perdikaris, and Karniadakis, 2019) represents the solution by a network $u_\theta(x,t)$, a function of the coordinates with weights $\theta$, and minimizes

```math
\mathcal{L}(\theta)=\lambda_r\frac1{N_r}\sum_{j}\big|\mathcal{N}[u_\theta]{}(x_j,t_j)\big|^2+\lambda_b\frac1{N_b}\sum_{j}\big|\mathcal{B}[u_\theta]{}(x^b_j,t^b_j)\big|^2+\lambda_d\frac1{N_d}\sum_j\big|u_\theta(x^d_j,t^d_j)-u_j\big|^2,
```

over residual (collocation) points $(x_j,t_j)$ inside the domain, boundary and initial points, and optional measurements $u_j$. The weights $\lambda_r,\lambda_b,\lambda_d$ balance the three terms. Each term is zero for the exact solution, so the exact solution is a global minimizer.

**How the residual is computed.** The derivatives $u_t$ and $u_{xx}$ of the network are obtained by automatic differentiation: the network is an explicit formula in $x$ and $t$, and backpropagation through it with respect to the inputs (instead of the weights) gives exact derivatives of that formula at the chosen points, up to floating-point error. It does not estimate how well those derivatives approximate the solution throughout the domain; it only evaluates them where we ask. To see the computation without a large network, take the smallest possible "network", a family with one parameter $c$:

```math
u_c(x,t)=e^{-ct}\sin(\pi x).
```

Differentiating, $\partial_tu_c=-cu_c$ and $\partial_{xx}u_c=-\pi^2u_c$, so the residual is $r_c=\partial_tu_c-a\partial_{xx}u_c=(a\pi^2-c)\thinspace u_c$. With $a=0.1$ and $c=0.5$, the residual divided by $u_c$ is $0.987-0.5=0.487$ at every point. The residual loss is $(a\pi^2-c)^2$ times the mean of $u_c^2$, which is zero exactly at $c=a\pi^2=0.987$. The next program computes the same residual by automatic differentiation and trains $c$ by gradient descent on the residual alone; it reaches 0.9870.

For the heat equation the residual needs second derivatives, so choose an architecture with meaningful second derivatives, such as a tanh network. A piecewise-linear ReLU network has zero second derivative away from its kinks, so a strong-form diffusion residual can be misleading: the network can make $u_{xx}=0$ almost everywhere and the residual small without solving anything. A weak formulation multiplies the equation by test functions and integrates by parts, which moves derivatives onto the test functions and works with different regularity assumptions.

**The zero-residual trap.** The zero function also satisfies $u_t-au_{xx}=0$ at every point. It gives the wrong answer for our initial data, since at $x=1/2$ the starting temperature should be 1. A PINN trained on the residual term alone could therefore converge to zero with a perfect residual loss. The boundary and initial terms are what select the right solution, and a small residual is not evidence of a correct solution. The program shows this: the zero function has residual loss exactly 0 and initial-condition loss 0.52.

**Hard constraints** build boundary conditions into the architecture so that they hold for every $\theta$. For example $`u_\theta=g(x)+d(x)\thinspace \mathrm{NN}_\theta(x)`$, with $g$ satisfying the boundary values and $d$ vanishing on the boundary; for the rod, $d(x)=x(1-x)$ and $g=0$ guarantee $u(0)=u(1)=0$. This removes one loss term and its balancing problem.

**Inverse problems.** PINNs are attractive when a coefficient is unknown. Make the diffusivity a trainable parameter alongside the network, and fit it to a few measurements together with the physics. The program does this in its simplest form: from 20 noisy temperature measurements (noise standard deviation 0.01), it recovers $a=0.1009$ against the true 0.1.

```python
import torch, math
torch.manual_seed(0); dt = torch.float64
a_true = 0.1
x = torch.rand(200, dtype=dt, requires_grad=True); t = torch.rand(200, dtype=dt, requires_grad=True)
def residual(u):                                          # r = u_t - a u_xx by automatic differentiation
    u_t = torch.autograd.grad(u.sum(), t, create_graph=True)[0]
    u_x = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x.sum(), x, create_graph=True)[0]
    return u_t - a_true * u_xx
# A one-parameter "network": u_c(x, t) = exp(-c t) sin(pi x). Its residual is (a pi^2 - c) u, by hand and by autograd.
c = torch.tensor(0.5, dtype=dt, requires_grad=True)
u = torch.exp(-c * t) * torch.sin(math.pi * x); r = residual(u)
print(f"residual / u at c = 0.5: {(r / u).mean().item():.4f}  (by hand: a pi^2 - c = {a_true * math.pi ** 2 - 0.5:.4f})")
opt = torch.optim.Adam([c], lr=0.05)
for _ in range(500):
    u = torch.exp(-c * t) * torch.sin(math.pi * x); loss = residual(u).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
print(f"residual-only training: c = {c.item():.4f} (exact a pi^2 = {a_true * math.pi ** 2:.4f}), loss {loss.item():.1e}")
# The trap: the zero function has zero residual everywhere but violates the initial condition.
zero = 0 * x ** 2 + 0 * t                                   # written so autograd can differentiate it twice
ic_error = (zero.detach() - torch.sin(math.pi * x.detach())).pow(2).mean()
print(f"zero function: residual loss {residual(zero).pow(2).mean().item():.1e}, initial-condition loss {ic_error.item():.3f}")
# Inverse problem: treat the diffusivity as unknown and fit it to 20 noisy measurements plus the physics.
a_hat = torch.tensor(0.5, dtype=dt, requires_grad=True)
xd, td = torch.rand(20, dtype=dt), torch.rand(20, dtype=dt)
ud = torch.exp(-a_true * math.pi ** 2 * td) * torch.sin(math.pi * xd) + 0.01 * torch.randn(20, dtype=dt)
opt = torch.optim.Adam([a_hat], lr=0.02)
for _ in range(800):
    pred = torch.exp(-a_hat * math.pi ** 2 * td) * torch.sin(math.pi * xd)   # the family that solves the PDE for any a
    loss = (pred - ud).pow(2).mean(); opt.zero_grad(); loss.backward(); opt.step()
print(f"inferred diffusivity {a_hat.item():.4f} (true {a_true})")
```

**Where PINNs help, and where they do not.** PINNs are mesh-free, handle irregular domains and high dimensions in principle, and combine sparse noisy data with physics naturally. They are attractive for **inverse problems**, as above, and for data assimilation, where measurements and equations must be reconciled. For **forward** problems that classical solvers handle (finite differences, finite elements, or spectral methods), PINNs are usually much slower and less accurate, and they come with no convergence guarantees. The comparison should always be made (the laboratory makes it, and McGreivy and Hakim, 2024, document weak baselines in the literature).

The known failure modes are worth listing in words, because interviewers ask for them. **Spectral bias**: networks learn smooth components of a function before oscillating ones, so solutions with high-frequency content are learned slowly (Chapter 51 discusses the same effect in neural rendering). **Stiff and multiscale problems**, whose solutions change on very different scales. **Imbalance between loss terms** whose gradients differ by orders of magnitude, addressed by adaptive weighting (Wang et al., 2021). **Causality violations** in time-dependent problems: the optimizer may fit later times before earlier ones are right, although information in a time-dependent problem flows forward; causal weighting (down-weighting later times until earlier residuals are small) or time marching (solving one time window after another) address it. **Discontinuities and shocks**, which a smooth network represents poorly. And **ill-conditioned optimization landscapes** (Krishnapriyan et al., 2021), analysed in the theory part of this chapter, where a residual term weights a Fourier mode of wavenumber $k$ by $k^4$.

**Practice.** (a) Write the residual of $u_c=e^{-ct}\sin(2\pi x)$ for the heat equation and find the $c$ that zeros it. (b) Why would a ReLU network give a misleading residual for the heat equation? (c) Design a hard-constrained network for $u(0)=1$, $u(1)=0$ on $[0,1]$.

**Solutions.** (a) $\partial_{xx}u_c=-4\pi^2u_c$, so $r_c=(4a\pi^2-c)u_c$, zero at $c=4a\pi^2$; with $a=0.1$, $c=3.948$. Higher spatial frequencies decay faster, by the square of the frequency. (b) Its second derivative is zero except at kinks, where it is undefined, so $u_{xx}$ computed by autodiff is zero at almost every collocation point and the residual reduces to $u_t$. (c) $`u_\theta(x)=(1-x)+x(1-x)\mathrm{NN}_\theta(x)`$: at $x=0$ it is 1, at $x=1$ it is 0, for every $\theta$.

## Neural operators

A network fitted to one initial condition ordinarily represents that solution only. If the rod starts with a different temperature profile, a PINN must be trained again. To reuse a model across a range of initial conditions or coefficients, supply those quantities as inputs and train over the desired family of problems. A **neural operator** learns the solution operator $\mathcal{G}:a(\cdot)\mapsto u(\cdot)$ that maps input functions (coefficient fields, initial conditions, or forcing) to solution functions, from many solved instances, so that a new instance costs one forward pass. The word "operator" stresses that both input and output are functions, not vectors of fixed length; in practice they are sampled on grids, and a good operator should not depend much on which grid.

### DeepONet

**DeepONet** (Lu et al., 2021) is motivated by a universal approximation theorem for operators (Chen and Chen, 1995). It has two networks. A **branch** network reads the input function at fixed sensor locations and outputs $p$ coefficients $b_k(a)$. A **trunk** network reads a query location $y$ and outputs $p$ basis functions $t_k(y)$. The prediction is their inner product:

```math
\mathcal{G}(a)(y)\approx\sum_{k=1}^pb_k(a)\thinspace t_k(y).
```

The rod shows why this form is natural. If the initial condition is $\sum_kc_k\sin(k\pi x)$, each sine decays independently, so the solution at time $t$ is $\sum_kc_ke^{-a(k\pi)^2t}\sin(k\pi y)$. This is exactly a DeepONet with trunk functions $t_k(y)=\sin(k\pi y)$ and branch outputs $b_k=c_ke^{-a(k\pi)^2t}$. For the initial condition $\sin(\pi x)+0.5\sin(3\pi x)$ with $a=0.1$ and $t=1$, the midpoint value is $e^{-0.987}+0.5e^{-8.883}\sin(3\pi/2)=0.3727-0.00007=0.3726$, and a DeepONet with $p=3$ built from these formulas gives the same number in the next program. A trained DeepONet must discover such a basis from data. The form also reveals its limit: whatever the branch computes, the output lies in the span of the $p$ trunk functions, which the theory part of this chapter turns into a lower bound on its error for problems in which solutions move.

### The Fourier neural operator

**The Fourier neural operator** (FNO; Li et al., 2021) lifts the input to a channel dimension with a pointwise linear map and applies layers

```math
v_{l+1}(x)=\sigma\Big(Wv_l(x)+\mathcal{F}^{-1}\big(R_l\cdot\mathcal{F}[v_l]\big)(x)\Big),
```

where $\mathcal{F}$ is the FFT over space, $R_l$ is a learned complex-valued multiplier applied to the lowest $k_{\max}$ modes (truncating the rest), and $W$ is a pointwise linear map that also carries the high frequencies. Read the spectral term in three steps: transform the hidden field to Fourier coefficients, multiply each of the lowest $k_{\max}$ coefficients by a learned number (a matrix, when there are several channels), and transform back. A multiplication in Fourier space is a convolution in physical space with a kernel that spans the whole domain, so every layer has a global receptive field, at $O(n\log n)$ cost for $n$ grid points thanks to the FFT.

For linear, translation-invariant PDEs such as the heat equation, the true solution operator is exactly a Fourier multiplier. On a periodic interval of length one, the mode $e^{2\pi ikx}$ has second derivative $-(2\pi k)^2$ times itself, so it decays as $\hat u_k(T)=\hat u_k(0)e^{-a(2\pi k)^2T}$. With $a=0.1$ and $T=0.1$ the multipliers for modes 0 to 3 are $1$, $0.674$, $0.206$ and $0.029$. A single spectral layer with $R$ set to these numbers, and identity lifting and projection, reproduces the solution to rounding error, which the next program checks. The FNO's inductive bias therefore matches this problem perfectly, and the laboratory later trains one from data.

**Resolution.** If the physical domain, grid convention and Fourier normalization match, the same learned multipliers can be evaluated on another grid that supports the retained modes. The program applies the same weights to a band-limited input sampled on 16 and on 64 points and gets the same values at the shared points. That is a statement about parameter reuse. The discretization error and the solutions the model can represent still depend on the resolution, boundary treatment and sampled input. One can train on coarse grids and evaluate on finer ones, with the caveat that the truncated modes limit how much new fine-scale detail the model can produce. And a feature that is too fine for the grid causes **aliasing**: sampled on 16 points, the mode $\cos(2\pi\cdot20x)$ is indistinguishable from $\cos(2\pi\cdot4x)$ (because $20=16+4$), so the layer damps it by the factor for mode 4, $1.8\times10^{-3}$, instead of the true factor for mode 20, which is below $10^{-68}$. A later section, on what resolution invariance means, returns to this.

FNOs have been applied to turbulent flow, weather forecasting (FourCastNet), and subsurface flow. Graph neural operators and Transformers on meshes handle irregular geometries, and data-driven weather models (GraphCast and GenCast) now compete with numerical weather prediction on many metrics.

```python
import numpy as np
np.set_printoptions(precision=4, suppress=True)
a, T, kmax = 0.1, 0.1, 8
mult = lambda k: np.exp(-a * (2 * np.pi * k) ** 2 * T)        # exact heat multiplier on the periodic unit interval
def spectral_layer(v, R):
    """The FNO spectral convolution: FFT, multiply the lowest len(R) modes by R, drop the rest, inverse FFT."""
    vh = np.fft.rfft(v); out = np.zeros_like(vh); out[:len(R)] = R * vh[:len(R)]
    return np.fft.irfft(out, n=len(v))
R = mult(np.arange(kmax))
print("multipliers for modes 0..3:", R[:4])
u0 = lambda x: np.cos(2 * np.pi * x) + 0.5 * np.sin(6 * np.pi * x)          # band-limited: modes 1 and 3
exact = lambda x: mult(1) * np.cos(2 * np.pi * x) + 0.5 * mult(3) * np.sin(6 * np.pi * x)
for n in (16, 64):
    x = np.arange(n) / n
    print(f"grid {n:2d}: max error of the spectral layer vs the exact solution {np.abs(spectral_layer(u0(x), R) - exact(x)).max():.1e}")
# Same weights, different grids: values at the shared points agree.
x16, x64 = np.arange(16) / 16, np.arange(64) / 64
print("same weights on 16 and 64 points agree at shared points:", np.allclose(spectral_layer(u0(x16), R), spectral_layer(u0(x64), R)[::4]))
# Aliasing: a mode-20 feature sampled on 16 points looks like mode 4 and is treated as such.
bump = lambda x: np.cos(2 * np.pi * 20 * x)
print(f"mode 20 on 16 points equals mode 4 on 16 points: {np.allclose(bump(x16), np.cos(2 * np.pi * 4 * x16))}; "
      f"the layer multiplies it by {mult(4):.2e} instead of the true {mult(20):.2e}")
# A DeepONet that is exact for the rod: trunk functions sin(k pi y), branch outputs the decayed sine coefficients.
y = np.linspace(0, 1, 201)
def deeponet_exact(coeffs, a=0.1, t=1.0, p=3):
    b = [coeffs[k] * np.exp(-a * ((k + 1) * np.pi) ** 2 * t) for k in range(p)]      # branch: coefficients
    trunk = np.stack([np.sin((k + 1) * np.pi * y) for k in range(p)])                 # trunk: basis functions
    return np.array(b) @ trunk
u_t1 = deeponet_exact([1.0, 0.0, 0.5])
print(f"DeepONet with p = 3 at the rod midpoint: {u_t1[100]:.4f} (exact {np.exp(-0.1 * np.pi ** 2) - 0.5 * np.exp(-0.9 * np.pi ** 2):.4f})")
```

**Evaluation pitfalls.** Report relative $L^2$ error, $\Vert u_{\mathrm{pred}}-u\Vert/\Vert u\Vert$, on held-out instances drawn from the same distribution of inputs, and separately out of distribution (different coefficient ranges, longer rollouts, and finer resolution). Long autoregressive rollouts, in which the model's output at one time is its input at the next, accumulate error and can drift off the physical manifold, which one-step errors do not reveal. Compare speed and accuracy against a classical solver run at matched accuracy, not against a fine-resolution solver at its most expensive setting: a coarse classical solver is often as fast as the network and as accurate.

## System identification

So far the equations were known. Often they are not: we observe a system and want its law of motion. Given trajectories $x(t)$ (and controls $`u(t)`$), system identification infers the dynamics $\dot x=f(x,u)$, where the dot denotes the time derivative.

### Neural ODEs and the adjoint method

**Neural ODEs** (Chen et al., 2018) parameterize $f_\theta$ with a network and integrate with a numerical ODE solver, training by differentiating the loss on predicted trajectories. The simplest way to get the gradient is to backpropagate through the solver's steps, as through any other computation. That costs memory proportional to the number of steps, because every intermediate state is stored for the backward pass.

The **adjoint method** avoids the storage. Define the adjoint state $a(t)=\partial L/\partial x(t)$, the sensitivity of the loss to the state at time $t$. It satisfies its own ODE, run backward in time from $a(T)=\partial L/\partial x(T)$:

```math
\dot a=-a^\top\frac{\partial f}{\partial x},\qquad \frac{dL}{d\theta}=\int_0^Ta^\top\frac{\partial f}{\partial\theta}\thinspace dt .
```

A one-line justification: a small change $\delta x(t)$ at time $t$ is carried forward by the linearized dynamics $\dot{\delta x}=\frac{\partial f}{\partial x}\delta x$, and its effect on the loss, $a(t)^\top\delta x(t)$, must be the same whatever time we measure it at, so its derivative is zero; that requirement gives the adjoint equation. The parameters enter at every instant through $\partial f/\partial\theta$, and the integral adds up their effects. Memory is constant, because the backward pass recomputes $x(t)$ alongside $a(t)$ instead of storing it.

Follow it on the smallest example. Let $\dot x=-\theta x$ with $x(0)=1$, $\theta=0.5$, $T=2$ and loss $L=x(T)^2/2$. The exact solution is $x(T)=e^{-\theta T}$, so $L=e^{-2\theta T}/2$ and $dL/d\theta=-Te^{-2\theta T}=-2e^{-2}=-0.2707$. By the adjoint: $\partial f/\partial x=-\theta$, so $\dot a=\theta a$ and, integrating backward from $a(T)=x(T)$, $a(t)=x(T)e^{\theta(t-T)}$. Also $\partial f/\partial\theta=-x(t)=-e^{-\theta t}$. The integrand is $a(t)\cdot(-e^{-\theta t})=-x(T)e^{-\theta T}$, constant in $t$, so the integral is $-Tx(T)e^{-\theta T}=-Te^{-2\theta T}$, the same answer. The next program computes the gradient three ways (backpropagation through 2,000 RK4 steps, the adjoint, and the formula) and gets $-0.270671$ each time.

Reconstructing $x(t)$ backward can be numerically unstable for stiff or chaotic systems, because a dissipative system run backward amplifies errors, so checkpointed or "discretize-then-optimize" gradients are often more accurate; a later section discusses the trade-off. Neural ODEs extend to controlled systems, augmented states, and latent ODEs for irregularly sampled series. **Universal differential equations** keep known physics and learn only the missing terms, $`\dot x=f_{\text{known}}(x)+\mathrm{NN}_\theta(x)`$, which is far more data-efficient: a model of a pendulum that already knows gravity only has to learn friction.

### SINDy: sparse regression for equations

**SINDy** (sparse identification of nonlinear dynamics; Brunton, Proctor, and Kutz, 2016) assumes that $f$ is a sparse combination of candidate functions $\Theta(x)=[1,x,y,x^2,xy,\dots,\sin x,\dots]$, and solves $\dot X\approx\Theta(X)\Xi$ for a sparse coefficient matrix $\Xi$ by sequentially thresholded least squares (STLSQ) or LASSO (Chapter 7). STLSQ is short enough to state completely: fit ordinary least squares, set every coefficient smaller than a threshold to zero, refit using only the surviving library terms, and repeat until nothing changes.

Take logistic growth $\dot x=x-x^2$ with $x(0)=0.1$, whose exact solution is $x(t)=1/(1+9e^{-t})$. Sample it 801 times between $t=0$ and 8, add noise of standard deviation $0.002$, estimate $\dot x$ by central differences, and use the library $[1,x,x^2,x^3]$. Plain least squares returns small nonzero coefficients for every term, $(0.005,0.982,-0.989,0.004)$, which reads as a four-term law. STLSQ with threshold 0.1 removes the constant and the cubic and refits to $(0,0.998,-0.997,0)$, the true law. When the true dynamics have a simple symbolic form in the library, SINDy recovers interpretable equations from little data. It needs derivative estimates, which noise corrupts badly because differentiation amplifies noise by about $\sigma/\Delta t$ (total-variation regularized differentiation or weak formulations help; the theory part derives the weak form), and a library that contains the right terms; if the truth is $\sin x$ and the library has only polynomials, SINDy returns a Taylor series.

```python
import numpy as np
# Logistic growth x' = x - x^2, sampled from its exact solution, with a little measurement noise.
t = np.linspace(0, 8, 801); dt_ = t[1] - t[0]
rng = np.random.default_rng(4)
x = 1 / (1 + 9 * np.exp(-t)) + 2e-3 * rng.normal(size=t.size)
xdot = np.gradient(x, dt_)                                   # central differences inside, one-sided at the ends
Theta = np.stack([np.ones_like(x), x, x ** 2, x ** 3], 1); names = ["1", "x", "x^2", "x^3"]
def stlsq(Theta, y, threshold=0.1, iters=10):
    """Sequentially thresholded least squares: fit, zero the small coefficients, refit on the rest."""
    xi = np.linalg.lstsq(Theta, y, rcond=None)[0]
    for _ in range(iters):
        small = np.abs(xi) < threshold; xi[small] = 0
        big = ~small; xi[big] = np.linalg.lstsq(Theta[:, big], y, rcond=None)[0]
    return xi
xi_ls = np.linalg.lstsq(Theta, xdot, rcond=None)[0]
xi = stlsq(Theta, xdot)
print("plain least squares:", dict(zip(names, np.round(xi_ls, 3))))
print("STLSQ (threshold 0.1):", dict(zip(names, np.round(xi, 3))))
```

## Differentiable simulation

When a simulator is written in a differentiable framework (JAX, PyTorch, Warp, or Taichi), gradients of outcomes with respect to parameters, initial conditions, or controls are available by automatic differentiation. That enables gradient-based design (aerodynamic shapes and soft robots), inverse problems (inferring material parameters from observed deformations), system identification, and model-based control and reinforcement learning (Chapter 30). The laboratory at the end of the chapter, for example, finds the launch speed of a projectile with air drag by gradient descent through 400 simulation steps.

Several issues arise, and each has a standard remedy. **Memory** grows with the number of steps, which is managed with checkpointing (Chapter 40) or adjoints. **Chaos**: gradients through chaotic dynamics explode exponentially with the horizon, because the sensitivity to initial conditions is exactly that, so short horizons, truncated backpropagation, or smoothed objectives are needed (a later section measures this). **Contact**: collisions are discontinuous, giving zero or uninformative gradients (a ball either hits the wall or misses it), which requires smoothed contact models or randomized-smoothing gradient estimators. **Implicit solvers** are differentiated with the implicit function theorem rather than by unrolling their iterations. At a solution of $g(x,\theta)=0$, differentiate the identity $g(x(\theta),\theta)=0$ with respect to $\theta$: $\frac{\partial g}{\partial x}\frac{dx}{d\theta}+\frac{\partial g}{\partial\theta}=0$, so

```math
\frac{\partial x}{\partial\theta}=-\Big(\frac{\partial g}{\partial x}\Big)^{-1}\frac{\partial g}{\partial\theta}.
```

For example, let $x$ solve $x^3+\theta x-1=0$ with $\theta=0.5$; Newton's method gives $x=0.8351$, and the formula gives $dx/d\theta=-x/(3x^2+\theta)=-0.3222$, which a finite difference confirms. The derivative needs only the converged solution, not the 50 Newton iterations that found it.

The next program checks the adjoint example of the previous section, this implicit derivative, and the backward-Euler sensitivity derived later in the section "Differentiate the update that actually ran".

```python
import math, torch
theta, x0, T, n = 0.5, 1.0, 2.0, 2000
f = lambda x, th: -th * x                                    # dynamics x' = f(x, theta)
def rk4(x, th, h):
    k1 = f(x, th); k2 = f(x + h / 2 * k1, th); k3 = f(x + h / 2 * k2, th); k4 = f(x + h * k3, th)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
h = T / n
# 1. Backpropagation through the solver: stores every step.
th = torch.tensor(theta, dtype=torch.float64, requires_grad=True); x = torch.tensor(x0, dtype=torch.float64)
for _ in range(n): x = rk4(x, th, h)
L = x ** 2 / 2; g_bp = torch.autograd.grad(L, th)[0].item()
# 2. Adjoint: a(T) = dL/dx(T) = x(T); a' = -a df/dx = theta a; dL/dtheta = int_0^T a df/dtheta dt = -int a x dt.
xT = x0 * math.exp(-theta * T); a, xs, g_adj = xT, xT, 0.0
for _ in range(n):                                           # integrate x and a backward together (trapezoid for the integral)
    a_new = a * math.exp(-theta * h); x_new = xs * math.exp(theta * h)   # exact backward flows of this linear system
    g_adj += -h * (a * xs + a_new * x_new) / 2; a, xs = a_new, x_new
exact = -T * x0 ** 2 * math.exp(-2 * theta * T)
print(f"dL/dtheta: backprop {g_bp:.6f}, adjoint {g_adj:.6f}, exact {exact:.6f}")
# 3. Implicit function theorem: x solves g(x, theta) = x^3 + theta x - 1 = 0; dx/dtheta = -(dg/dx)^-1 dg/dtheta.
def solve(th):
    x = 1.0
    for _ in range(50): x -= (x ** 3 + th * x - 1) / (3 * x ** 2 + th)   # Newton iterations
    return x
xs_ = solve(theta); ift = -xs_ / (3 * xs_ ** 2 + theta); fd = (solve(theta + 1e-6) - solve(theta - 1e-6)) / 2e-6
print(f"root {xs_:.6f}; dx/dtheta by implicit function theorem {ift:.6f}, by finite differences {fd:.6f}")
# 4. Backward Euler for u' = -a u: discrete sensitivity versus the sensitivity of the exact flow.
hh, aa, un = 0.5, 2.0, 1.0
print(f"backward Euler sensitivity {-hh * un / (1 + hh * aa) ** 2:.4f}, exact-flow sensitivity {-hh * un * math.exp(-hh * aa):.4f}")
```

## Structure preservation

### Conservation and symplecticity

Many physical systems have a conserved energy. A **Hamiltonian system** with energy $H(q,p)$, where $q$ are positions and $p$ momenta, evolves as

```math
\dot q=\frac{\partial H}{\partial p},\qquad \dot p=-\frac{\partial H}{\partial q}.
```

For a mass on a spring, $H=\frac12(p^2+q^2)$ gives $\dot q=p$ and $\dot p=-q$. Along any trajectory, $\frac{dH}{dt}=\frac{\partial H}{\partial q}\dot q+\frac{\partial H}{\partial p}\dot p=\frac{\partial H}{\partial q}\frac{\partial H}{\partial p}-\frac{\partial H}{\partial p}\frac{\partial H}{\partial q}=0$, so $H$ is conserved. The flow also preserves the canonical geometry of phase space, a property called **symplecticity**; in one degree of freedom it means that the flow preserves areas in the $(q,p)$ plane, and in general it implies preservation of phase-space volume. A generic learned vector field violates both, so learned dynamics gain or lose energy over long rollouts.

**Hamiltonian neural networks** (Greydanus et al., 2019) learn a scalar $H_\theta(q,p)$ and obtain dynamics from its gradients by the equations above, so that the learned flow conserves the learned energy exactly, by the same two-line computation. Lagrangian networks do the same from a learned Lagrangian (useful when momenta are not observed), and port-Hamiltonian models add dissipation and control, for systems that lose energy to friction or receive it from motors.

The integrator matters too. Explicit Euler applied to the spring maps $(q,p)$ to $(q+hp,\ p-hq)$ and multiplies the energy by $1+h^2$ every step, so it spirals outward: with $h=0.1$, after 1,000 steps the energy has grown by $1.01^{1000}\approx2.1\times10^4$. **Symplectic integrators** (symplectic Euler, leapfrog, and Störmer–Verlet) preserve the Hamiltonian phase-space structure. For the stable oscillator example in the next part, an appropriate modified quadratic energy is conserved exactly, which keeps the true energy within a band. More general long-time energy estimates require assumptions on the Hamiltonian and the step size. The laboratory shows both.

### Symmetry

Rotation and translation invariance of physical laws motivates the equivariant architectures of Chapter 49, and forces derived as negative gradients of an invariant learned energy are conservative by construction. That is essential for stable molecular dynamics with machine-learned interatomic potentials, a point the theory part quantifies.

### Dimensional analysis

Physical inputs carry units, and a model that adds a length to a time is meaningless. By the **Buckingham $\Pi$ theorem**, a physical relation among $n$ variables involving $k$ independent dimensions can be written in terms of $n-k$ dimensionless groups (such as the Reynolds number). The groups can be found mechanically. Write a matrix whose columns are the variables and whose rows give the exponents of mass, length and time in each variable's units. A product of powers of the variables is dimensionless exactly when its vector of exponents is in the null space of that matrix, and the null space has dimension $n$ minus the rank.

For the rod, the variables are position $x$, length $l$, time $t$ and diffusivity $a$ (units length²/time); there are two dimensions (length and time), so $4-2=2$ groups, for example $x/l$ and $at/l^2$. The solution can therefore depend on $a$ and $t$ only through the product $at/l^2$, which is visible in $e^{-a\pi^2t}$ for $l=1$: doubling the diffusivity has exactly the same effect as doubling the time. A surrogate trained on the dimensionless input $at/l^2$ needs one input instead of three. The next program finds the groups for the rod, for a pendulum and for drag on a sphere by computing the null space; for drag it returns two groups equivalent to the drag coefficient and the Reynolds number.

Learning in dimensionless variables reduces the input dimension and makes the model generalize across scales. Inputs and outputs should also be normalized consistently and in physically meaningful ways, for example by characteristic scales rather than by dataset statistics alone.

```python
import sympy as sp
def pi_groups(names, dims):
    """Columns of dims: exponents of (mass, length, time) for each variable; returns the dimensionless groups."""
    M = sp.Matrix(dims).T
    groups = []
    for v in M.nullspace():
        v = v * sp.ilcm(*[term.q for term in v])               # clear denominators
        groups.append(sp.Mul(*[sp.Symbol(n) ** e for n, e in zip(names, v)]))
    return M.rank(), groups
# Pendulum: period T, length L, gravity g, mass m.
print("pendulum:", pi_groups(["T", "L", "g", "m"], [[0, 0, 1], [0, 1, 0], [0, 1, -2], [1, 0, 0]]))
# Drag: force F, density rho, speed v, diameter d, viscosity mu.
print("drag:", pi_groups(["F", "rho", "v", "d", "mu"], [[1, 1, -2], [1, -3, 0], [0, 1, -1], [0, 1, 0], [1, -1, -1]]))
# Heat in a rod: temperature ratio u/u0, position x, length l, time t, diffusivity a.
print("rod:", pi_groups(["x", "l", "t", "a"], [[0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 2, -1]]))
```

## Verification, validation, and uncertainty

Two questions sound alike and are not. **Verification** asks whether the implementation correctly solves the stated mathematical model: are the equations solved right? It is checked by convergence tests under refinement against known solutions (the error of a second-order scheme should fall fourfold when the grid spacing halves), by manufactured solutions (choose $u$, compute the forcing that makes it exact, and check that the solver recovers it), and by conservation checks. **Validation** asks whether the model represents reality: are these the right equations? It uses experimental data independent of calibration. A solver can be perfectly verified and still useless if the rod in the laboratory loses heat through its surface, an effect the equation omits.

Uncertainty in scientific predictions has several sources, and they behave differently. **Measurement noise** in the data. **Unknown parameters**, such as the true diffusivity. **Model-form error**, because the equations are approximate. **Numerical discretization error**, which shrinks with refinement. And, for learned components, **epistemic uncertainty** from limited training data (Chapter 55), which shrinks with more data. A surrogate trained on simulation data inherits the simulator's model-form error, which no amount of training removes. Reporting must separate these sources. A machine-learning claim in science ("10,000 times faster than the solver") should state the accuracy at which speed is compared, the hardware, the inclusion or exclusion of training and data-generation cost, and the out-of-distribution behaviour.

## Mechanisms in depth: numerical analysis that learned models inherit

The first half of the chapter introduced the families of scientific machine learning. This part explains the numerical facts that every one of them inherits, because a learned model that replaces or imitates a solver is subject to the same laws as the solver. Interviewers test exactly these facts: why a PINN loss is hard to optimize, how to check that a solver converges at its stated order, how small one-step errors grow in long rollouts, why some integrators conserve energy and others do not, and what "resolution invariance" of a neural operator does and does not mean. Each fact is derived on a problem with a known answer, most often the rod.

### Why PINN losses are badly conditioned

Take the simplest boundary-value problem, the steady rod with a heat source: $u''=f$ on $[0,1]$, where $u''$ is the second derivative. Suppose the current network's error contains a wave $a\sin(kx)$ of amplitude $a$ and wavenumber $k$ (a large $k$ means a fast oscillation). How strongly does each loss term react to this error?

Differentiate the wave twice: $(a\sin kx)''=-ak^2\sin kx$. The residual term of the loss squares $u''-f$, so the wave contributes $a^2k^4\sin^2(kx)$ to it. The data and boundary terms contain $u$ itself, not its derivatives, so they see the same wave with weight proportional to $a^2$. The ratio between the two is $k^4$.

A number makes this concrete. If the solution has features at $k=1$ and at $k=20$, the residual term is $20^4=160{,}000$ times more sensitive to the fast wave than to the slow one. In optimization language, the loss surface is $160{,}000$ times steeper in one direction than in another. Gradient descent on such a surface is **stiff**: a learning rate small enough not to overshoot in the steep direction makes almost no progress in the flat one. In particular the boundary term, which lives in the flat directions, converges very slowly, and the gradients of the two terms can differ by orders of magnitude (Wang, Teng and Perdikaris, 2021).

A second effect works in the opposite direction. Networks trained by gradient descent fit slow components of a target before fast ones (spectral bias, discussed with Q1 below). So the fast parts of the solution are learned slowly even when the residual term weights them heavily.

The remedies address the conditioning rather than the symptoms. **Adaptive weighting** rescales the loss terms from statistics of their gradients, so that each term pulls with comparable strength. **Fourier-feature embeddings** feed $\sin$ and $\cos$ of the inputs at several frequencies to the network, so that fast components are easy to represent. **Hard boundary conditions** remove the boundary term altogether, for example $u_\theta(x)=x(1-x)N_\theta(x)$, which is zero at both ends of the rod for every choice of weights. **Curricula and domain decomposition** split a multiscale problem into easier pieces. None of these makes a PINN competitive with a classical solver on a standard forward problem; they make it trainable for the inverse and data-assimilation problems where it is useful.

### Verifying the order of a numerical method

A numerical method replaces derivatives by differences on a grid with spacing $h$. Its error $e(h)$, measured in some fixed norm (for example the largest absolute error over the grid), usually behaves like

```math
e(h)\approx Ch^p
```

for small $h$, with a constant $C>0$. The exponent $p$ is the **order** of the method: a second-order method ($p=2$) becomes four times more accurate each time the grid spacing is halved.

The order can be measured. Solve the same physical problem, with the same boundary conditions, on two grids. If $h$ is halved, the leading error becomes $C(h/2)^p$, so the ratio of errors is

```math
\frac{e(h)}{e(h/2)}\approx\frac{Ch^p}{C(h/2)^p}=2^p,\qquad\text{so}\qquad \hat p=\log_2\frac{e(h)}{e(h/2)}.
```

For example, errors of 0.0040 and 0.0010 give a ratio of 4, and $\hat p=\log_24=2$. A single pair of runs can mislead if $h$ is still so large that higher-order terms matter, so in practice one uses three or four grids and checks that $\hat p$ settles.

**Where the order comes from.** The rod's equation needs a second derivative. The standard approximation uses the values at $x-h$, $x$ and $x+h$. To see how accurate it is, expand $u$ around $x$ with Taylor's formula, assuming $u$ has six bounded derivatives near $x$:

```math
u(x\pm h)=u(x)\pm hu'(x)+\frac{h^2}2 u''(x)
 \pm\frac{h^3}6u^{(3)}(x)+\frac{h^4}{24}u^{(4)}(x)
 \pm\frac{h^5}{120}u^{(5)}(x)+O(h^6).
```

Add the two expansions. Every term with an odd power of $h$ appears once with a plus and once with a minus sign, so they cancel; this cancellation is the reward for sampling symmetrically. What remains is $2u(x)+h^2u''(x)+\frac{h^4}{12}u^{(4)}(x)+O(h^6)$. Subtract $2u(x)$ and divide by $h^2$:

```math
\frac{u(x+h)-2u(x)+u(x-h)}{h^2}
 =u''(x)+\frac{h^2}{12}u^{(4)}(x)+O(h^4).
```

The leading error is $\frac{h^2}{12}u^{(4)}(x)$, proportional to $h^2$ when the fourth derivative is not zero, so the stencil is second order. Check it on $u=\sin x$ at $x=0.7$ with $h=0.01$: the exact second derivative is $-\sin0.7=-0.6442$, and the error should be about $\frac{h^2}{12}\sin0.7=5.4\times10^{-6}$; halving $h$ divides it by four, and the program at the end of this part measures $\hat p=2.000$.

Two practical warnings. Near a boundary the code may use a different, one-sided stencil, and its lower order can set the observed order of the whole method. And at very small $h$ the stencil subtracts nearly equal floating-point numbers and divides by $h^2$, which magnifies rounding error; the error then stops decreasing and starts to grow, even in a correct implementation. Order is measured in the range of $h$ where truncation dominates rounding.

**Manufactured solution.** To test an entire heat solver rather than one stencil, choose an answer first and work backward to the problem it solves. Take $u(x,t)=e^{-t}\sin(\pi x)$ on the rod, $0\le x\le1$, $t\ge0$. It is zero at both ends, and at $t=0$ it equals $\sin(\pi x)$. Its derivatives are $u_t=-e^{-t}\sin(\pi x)$ and $u_{xx}=-\pi^2e^{-t}\sin(\pi x)$. A solver for the forced equation $u_t=\alpha u_{xx}+f$ reproduces it exactly only if the forcing is

```math
f(x,t)=u_t-\alpha u_{xx}=(\alpha\pi^2-1)e^{-t}\sin(\pi x).
```

With $\alpha=0.1$ the forcing is $(0.987-1)e^{-t}\sin\pi x=-0.013e^{-t}\sin\pi x$, a small cooling term. Run the solver with this forcing and the stated initial and boundary values, and compare its temperatures with $e^{-t}\sin(\pi x)$ at the same times. To measure the spatial order, make the time step small enough that time-discretization error is negligible compared with the spatial error, or derive how the two errors scale when both are refined together. This verifies that the code solves the equations correctly. Whether the equations describe a real rod is a separate question, answered only by measurements.

### Verify a heat solver with a known solution

The same idea works on the periodic version of the rod, a ring of length one, which is the setting of the Fourier analysis below. Consider $u_t=au_{xx}$ with diffusivity $a>0$ and initial condition $u(x,0)=\cos(2\pi x)$. Differentiating twice in space gives $u_{xx}=-(2\pi)^2u$, so

```math
u(x,t)=e^{-a(2\pi)^2t}\cos(2\pi x)
```

satisfies the equation (both sides equal $-a(2\pi)^2u$) and the initial condition. With $a=0.1$ and $t=0.1$ the amplitude is $e^{-0.395}=0.674$. This gives a reference value at every grid point.

**A trap for residual-based models.** The zero function also gives $u_t-au_{xx}=0$ at every point, yet it is wrong for these data: at $x=0$ the starting temperature should be 1. A model trained only to make the equation's residual small at sampled interior points could give the zero function full marks. So check the initial condition, the boundary conditions and the pointwise error against the known solution separately, never the residual alone.

**Stability of the simplest scheme.** Forward Euler in time with the centred second difference in space reads

```math
u_i^{n+1}=u_i^n+r\big(u_{i-1}^n-2u_i^n+u_{i+1}^n\big),\qquad r=\frac{a\Delta t}{\Delta x^2},
```

where $u_i^n$ is the temperature at grid point $i$ and time step $n$, $\Delta x$ the grid spacing, $\Delta t$ the time step, and indices wrap around the ring. To see when it is stable, feed it one Fourier mode, $u_i^n=e^{\mathrm i i\theta}$, a wave that advances by the angle $\theta$ per grid point. The two neighbours contribute $e^{\mathrm i(i\pm1)\theta}=e^{\mathrm i i\theta}e^{\pm\mathrm i\theta}$, so one step multiplies the mode by

```math
g(\theta)=1+r\big(e^{\mathrm i\theta}-2+e^{-\mathrm i\theta}\big)=1+r(2\cos\theta-2)=1-4r\sin^2(\theta/2),
```

using $1-\cos\theta=2\sin^2(\theta/2)$. The mode does not grow if $\vert g\vert\le1$. The worst mode is the zigzag $\theta=\pi$, for which $g=1-4r$, and $\vert1-4r\vert\le1$ requires $0\le r\le\frac12$. For the rod with $a=0.1$ and $\Delta x=0.01$, this means $\Delta t\le\frac12\cdot0.01^2/0.1=0.0005$.

When refining, keep $r$ fixed by choosing $\Delta t$ proportional to $\Delta x^2$. With the smooth solution and final time held fixed, the first-order time error (proportional to $\Delta t$) and the second-order space error (proportional to $\Delta x^2$) then both shrink like $\Delta x^2$, and the measured order is 2.

Matching the known solution checks the discretization in a controlled setting. It does not show that the chosen diffusivity, boundary condition or observation model describes a physical system; that requires an independent comparison with measurements.

### Conserve what crosses a cell face

Now let the rod be made of several materials glued together, a composite rod. Write the heat equation as a **balance law**, $u_t=-\partial_xF$, where $F=-a(x)u_x$ is the **heat flux**, the amount of heat per unit time crossing a point from left to right. The minus sign says that heat flows from hot to cold. The diffusivity $a(x)>0$ may jump where one material meets the next.

A **finite-volume** method stores one number per cell, the cell average $U_i$, which is the integral of $u$ over cell $i$ divided by the cell width $h$. Integrate the balance law over cell $i$: the rate of change of the heat in the cell equals the flux entering through its left face minus the flux leaving through its right face. Denote the face between cells $i-1$ and $i$ by $i-\frac12$. With an explicit time step $\Delta t$,

```math
U_i^{n+1}=U_i^n+\frac{\Delta t}{h}
  \left(F_{i-1/2}^n-F_{i+1/2}^n\right).
```

The key property is that each interior face has **one** flux value, and it appears twice: with a minus sign in the update of the cell on its left (heat leaving) and with a plus sign in the update of the cell on its right (heat entering). Multiply each update by $h$ and add over all cells. Every interior flux cancels, and only the two outer faces remain:

```math
h\sum_i(U_i^{n+1}-U_i^n)=\Delta t\left(F_{\mathrm{left}}^n-F_{\mathrm{right}}^n\right).
```

So the total heat is unchanged, up to rounding, when the ends are insulated (zero flux) or the domain is periodic, and it changes by exactly the heat supplied through the boundary otherwise. For example, with $\Delta t=0.05$, $h=1$ and boundary fluxes 1.5 in and 0.5 out, the total heat rises by $0.05\times(1.5-0.5)=0.05$ per step, whatever the interior values.

This matters for learned models. A network that predicts **one flux per face** and applies the balance equation inherits the cancellation and conserves heat exactly. A network that predicts each cell's new value directly, or estimates the flux separately on the two sides of a face, gives no reason for the two contributions to cancel, and the total heat drifts. [FiPy finite-volume discretization](https://pages.nist.gov/fipy/en/stable/numerical/discret.html).

### Handle a material interface

What flux should a face carry when the materials on its two sides differ? Assume a sharp interface exactly at the face between two cells of equal width $h$, with diffusivities $a_L$ on the left and $a_R$ on the right, and cell temperatures $U_L$ and $U_R$. Let the temperature change linearly on each side, from the cell centre to an unknown interface temperature $u_I$. In a steady local balance, the same flux $F$ crosses both halves (otherwise heat would pile up at the interface).

Each half-cell acts like a resistor. Across the left half, of length $h/2$, the flux $F$ needs a temperature drop $F(h/2)/a_L$; across the right half, a drop $F(h/2)/a_R$. The two drops add up to the total drop $U_L-U_R$:

```math
U_L-U_R=F\Big(\frac{h/2}{a_L}+\frac{h/2}{a_R}\Big)
\quad\Longrightarrow\quad
F=\frac{U_L-U_R}{(h/2)/a_L+(h/2)/a_R}
=-a_{\mathrm{face}}\frac{U_R-U_L}{h},
\qquad
a_{\mathrm{face}}=\frac{2}{1/a_L+1/a_R}.
```

The effective diffusivity of the face is the **harmonic mean** of the two, because resistances in series add.

A numeric example: $h=1$, $U_L=4$, $U_R=0$, $a_L=1$ and $a_R=3$. The harmonic mean is $2/(1+1/3)=1.5$, so $F=1.5\times4=6$. The interface temperature is $u_I=U_L-F(h/2)/a_L=4-3=1$: most of the temperature drop happens in the poorly conducting left half, as it should. The arithmetic mean of the diffusivities, 2, would give a flux of 8, which is wrong for this layered steady problem by a third. For an interface that is not at the midpoint of the two cell centres, use the actual distances in the two resistance terms.

**Positivity and the maximum principle.** On a uniform grid with these face diffusivities, the update of cell $i$ is

```math
U_i^{n+1}=\Big(1-\frac{\Delta t}{h^2}(a_{i-1/2}+a_{i+1/2})\Big)U_i^n+\frac{\Delta t}{h^2}a_{i-1/2}U_{i-1}^n+\frac{\Delta t}{h^2}a_{i+1/2}U_{i+1}^n .
```

The three coefficients add up to 1, and the two neighbour coefficients are positive. If the step is small enough that the centre coefficient is also nonnegative, $\Delta t\le h^2/(a_{i-1/2}+a_{i+1/2})$, every update is a weighted average of old values. Then, with insulated or periodic boundaries, a new value can never leave the range of the old values, and a nonnegative temperature stays nonnegative. Conservation alone does not give this: two solvers can both conserve total heat and still differ in stability, interface accuracy and boundary behaviour. The program at the end of this part checks the interface flux of 6, the cancellation of interior fluxes, and the bounds.

### How one-step errors grow in rollouts

An autoregressive surrogate predicts the next state from the current one, $x_{t+1}=F_\theta(x_t)$, and is run for many steps by feeding each output back in. Suppose each step adds a fresh error of size $\varepsilon$, and the dynamics amplify the error already present by a factor $1+\lambda$ per step; $\lambda>0$ describes a chaotic system (positive Lyapunov exponent) or a slightly unstable learned map. The error $e_t$ then follows the recursion

```math
e_{t+1}=(1+\lambda)e_t+\varepsilon,\qquad e_0=0 .
```

Unroll it: $e_1=\varepsilon$, $e_2=(1+\lambda)\varepsilon+\varepsilon$, and in general $e_T=\varepsilon\sum_{k=0}^{T-1}(1+\lambda)^k$, a geometric sum:

```math
e_T=\varepsilon\frac{(1+\lambda)^T-1}{\lambda}.
```

Three regimes follow, and they look identical in a one-step test:

| Amplification per step | Error after 500 steps |
| --- | --- |
| $\lambda=0.01$ (slightly unstable) | about $14{,}400\varepsilon$ |
| $\lambda=0$ (neutral) | $500\varepsilon$ (linear growth) |
| $\lambda=-0.01$ (contracting) | saturates near $\varepsilon/0.01=100\varepsilon$ |

The first row is $((1.01)^{500}-1)/0.01=(144.8-1)/0.01\approx14{,}400$; the program at the end of this part iterates the recursion and gets 14,377. A one-step error metric therefore cannot tell these models apart. Surrogate evaluation must report rollout error as a function of the horizon, and training often uses multi-step unrolled losses, input noise that imitates the model's own errors, or stability constraints, which improve long rollouts at some cost in one-step accuracy. For chaotic systems, pointwise agreement over long horizons is impossible in principle, so evaluation compares statistics of the long-run behaviour (energy spectra, distributions of states) rather than trajectories.

### When symplectic Euler keeps energy bounded

Return to the mass on a spring, $\dot q=p$, $\dot p=-q$, with energy $H=\frac12(q^2+p^2)$. Explicit Euler with step $h$ maps $(q,p)$ to $(q+hp,\ p-hq)$. Expand the new energy:

```math
H'=\tfrac12\big((q+hp)^2+(p-hq)^2\big)=\tfrac12\big(q^2+2hqp+h^2p^2+p^2-2hqp+h^2q^2\big)=(1+h^2)H .
```

The cross terms cancel, and the energy grows by the factor $1+h^2$ every step. After 1,000 steps with $h=0.1$ it has grown by $1.01^{1000}\approx2.1\times10^4$: starting from 0.5, it reaches about 10,480, which the program confirms.

**Symplectic Euler** changes one detail: it updates the momentum first and uses the new momentum to update the position, $p'=p-hq$ and then $q'=q+hp'$. Substituting $p'$ into the second equation gives $q'=(1-h^2)q+hp$, so the step is the matrix

```math
M=\begin{pmatrix}1-h^2&h\cr -h&1\end{pmatrix}.
```

Its determinant is $(1-h^2)\cdot1-h\cdot(-h)=1$, so it preserves areas in the $(q,p)$ plane, the one-dimensional form of symplecticity. Does it also preserve an energy? Try the quadratic $q^2+p^2-hqp$. Write it for the new state, and use $q'=q+hp'$ to replace $q'$ in two places:

```math
q'^2+p'^2-hq'p'=q'(q'-hp')+p'^2=(q+hp')q+p'^2=q^2+hqp'+p'^2 .
```

Now use $p'=p-hq$ in the last two terms: $hqp'+p'^2=p'(hq+p')=(p-hq)p=p^2-hqp$. So the new value is $q^2+p^2-hqp$, exactly the old one. The **modified energy**

```math
\tilde H=H-\tfrac12hqp
```

is conserved exactly in exact arithmetic. Since $\vert qp\vert\le\frac12(q^2+p^2)=H$, we get $(1-\vert h\vert/2)H\le\tilde H\le(1+\vert h\vert/2)H$. For $\vert h\vert<2$ both factors are positive, and these inequalities trap the true energy in a band around the conserved value: with $h=0.1$ and $\tilde H=0.5$, the true energy stays between $0.5/1.05=0.476$ and $0.5/0.95=0.526$; the program finds 0.521 after 1,000 steps.

The step size still matters. For $h=3$, starting at $(q,p)=(1,0)$, one step gives $p'=-3$ and $q'=1+3(-3)=-8$, so the true energy jumps from 0.5 to $\frac12(64+9)=36.5$. The modified energy is still 0.5, but with $h=3$ the factor $1-h/2$ is negative, so $\tilde H$ no longer bounds $H$. The lesson carries over to learned dynamics: a learned Hamiltonian gives the integrator a candidate conservation law, but the step size and the accuracy of the learned law still decide whether the simulation behaves.

The next program checks the matrix identity $M^\top QM=Q$ for the quadratic form $Q$ of $\tilde H$ at $h=0.1$ and $h=3$, the unit determinant, and the jump to 36.5.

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

A Fourier neural operator's learned weights act on the lowest $k_{\max}$ Fourier modes. A Fourier mode, such as $\cos(2\pi kx)$ on the ring, is defined independently of any grid, so the same weights can be applied to the input sampled on 64 points or on 256 points. This is the basis of the claim of **discretization invariance**. The first half of the chapter showed it exactly for the heat equation on band-limited inputs. Two conditions limit it in general.

First, the input must be resolved at both resolutions. A feature finer than the coarse grid **aliases**: sampled on 16 points, the mode $\cos(2\pi\cdot20x)$ takes exactly the same values as $\cos(2\pi\cdot4x)$, because $20=16+4$. A model trained on the coarse grid therefore never sees the fine feature as itself, and cannot process it correctly when it appears at its true frequency on a fine grid.

Second, the pointwise nonlinearities between spectral layers create frequencies above $k_{\max}$. Squaring $\cos(2\pi kx)$, for instance, produces $\cos(2\pi\cdot2kx)$. Such new frequencies are represented differently on different grids (aliased on the coarse one, resolved on the fine one), so the outputs at two resolutions are not exactly samples of one underlying continuous operator.

In practice, FNO error often stays nearly constant when the test resolution is increased for smooth problems, and it degrades when the solution develops features beyond the trained frequencies. The implementation laboratory shows both outcomes for the same heat problem: on the CPU the error was the same at 64 and 256 points, on the GPU it rose from $2.4\times10^{-3}$ to $9.3\times10^{-3}$. Claims of "zero-shot super-resolution" should therefore be checked against a solver run at the fine resolution, not against an interpolation of the coarse output.

### The adjoint method's memory and stability trade-off

Backpropagating through $S$ solver steps stores $S$ intermediate states, so memory grows with the integration length: a simulation of 10,000 steps of a state with $10^6$ numbers in float32 needs 40 GB just for the stored states. The adjoint method, derived in the first half of the chapter, instead integrates the adjoint state $a(t)=\partial L/\partial x(t)$ backward in time, $\dot a=-a^\top\partial f/\partial x$, accumulates the parameter gradient $\int a^\top\partial f/\partial\theta\thinspace dt$, and recomputes $x(t)$ backward alongside it. Memory no longer depends on $S$.

The price is accuracy. The trajectory reconstructed backward differs from the forward one, and for dissipative systems the difference can be large. The rod shows why: forward in time each Fourier mode decays by $e^{-a(2\pi k)^2t}$, so backward in time it grows by the inverse factor. A rounding error of $10^{-16}$ in mode $k=10$ with $a=0.1$ and $t=0.1$ is multiplied by $e^{39.5}\approx10^{17}$, which destroys the reconstructed state and therefore the gradient.

**Checkpointing** sits between the two extremes. Store the state at a few checkpoints during the forward pass; during the backward pass, recompute each segment forward from its checkpoint. With $\sqrt S$ checkpoints, memory and recomputation both grow like $\sqrt S$, and the gradient is exact. For stiff systems solved with implicit integrators, there is a further choice: differentiating through the Newton iterations of each step one by one is usually less accurate and more expensive than applying the implicit function theorem at the converged solution, as shown in the first half of the chapter.

### Differentiate the update that actually ran

A learned parameter inside a simulator receives the gradient of the discrete update that the code computes, not the gradient of the exact continuous solution. Take the decay equation $\dot u=-au$ and one backward Euler step of size $h$ from $u_n$. Backward Euler evaluates the right-hand side at the new time, so the step solves

```math
u_{n+1}-u_n+hau_{n+1}=0\qquad\Longrightarrow\qquad u_{n+1}=\frac{u_n}{1+ha}.
```

Hold $u_n$ fixed and differentiate the residual with respect to $a$: $(1+ha)\frac{\partial u_{n+1}}{\partial a}+hu_{n+1}=0$, so

```math
\frac{\partial u_{n+1}}{\partial a}=-\frac{hu_{n+1}}{1+ha}=-\frac{hu_n}{(1+ha)^2}.
```

The exact flow over the same interval is $u_ne^{-ha}$, with derivative $-hu_ne^{-ha}$. With $h=0.5$, $a=2$ and $u_n=1$ the two are $-0.5/4=-0.125$ and $-0.5e^{-1}=-0.184$, about 50% apart. Both are correct, for different maps. A finite-difference check of the gradient must therefore perturb the solver output at the same step size or solver tolerance as the code, and it should match $-0.125$, not $-0.184$; the program at the end of this part confirms this.

### Dimensionless groups reduce what must be learned

The period $T$ of a pendulum might depend on its length $L$, the gravitational acceleration $g$ and the mass $m$. Write each variable's units: $T$ is a time, $L$ a length, $g$ a length per time squared, $m$ a mass. Four variables involve three independent dimensions, so the Buckingham $\Pi$ theorem leaves $4-3=1$ dimensionless group. Which one? Mass appears only in $m$, so no product of the others can cancel it: $m$ cannot enter. Among $T$, $L$ and $g$, the combination $g/L$ has units of one over time squared, so $T\sqrt{g/L}$ is dimensionless.

Hence $T\sqrt{g/L}$ must equal a pure number for small oscillations (it is $2\pi$), and the period cannot depend on the mass: a conclusion reached without solving any equation. With a pendulum of length 1 m and $g=9.81$ m/s², this gives $T=2\pi\sqrt{1/9.81}=2.006$ s. If the amplitude $\theta_0$ is included (an angle, already dimensionless), the relation becomes $T\sqrt{g/L}=\phi(\theta_0)$, an unknown function of one variable instead of four.

A surrogate trained on the dimensionless input needs far fewer samples and extrapolates to any length and any planet, provided the dimensionless groups stay within the training range. A model trained on raw $(L,g,m,\theta_0)$ must discover the same structure from data and can fail on a new combination of the same groups. The rod has the same structure, shown earlier: its solution depends on $a$ and $t$ only through $at/l^2$.

### A worked design question: a CFD surrogate from 200 simulations

**Situation.** A team has 200 high-fidelity simulations of airflow over parametrized wing shapes, each costing eight hours, and wants a surrogate to drive design optimization. The interviewer asks for a plan.

**Reasoning.** Two hundred examples are few: a large neural operator trained from scratch would likely overfit. Start with dimensional analysis: express outputs as pressure and force coefficients and inputs as Reynolds and Mach numbers and geometry parameters, which removes units and often reduces the inputs. Compare simple, data-efficient models first, a Gaussian process or a reduced-order model on the principal components of the flow fields, against a neural model. Hold out shapes in two ways: random shapes test interpolation, and shapes at the edge of the design space test extrapolation.

The surrogate will drive an optimizer, and optimizers seek out regions where the surrogate is too optimistic, the same effect as the exploitation of a learned reward model in reinforcement learning. So uncertainty estimates and an **active-learning loop** matter: run the expensive simulator at the designs the optimizer proposes, add them to the data, refit, and repeat. Check that predicted integral quantities such as lift and drag respect known physical constraints.

**Answer.** Report the final design's performance from the high-fidelity simulator, not from the surrogate. The decision criterion is the surrogate's error at the designs the optimizer actually selects, which is a different and harder distribution than random held-out shapes. With eight hours per run, an active-learning budget of 50 extra runs costs 400 simulator-hours and is usually worth it.

### Executable scientific-computing checks

The next program repeats the derivations of this part. Look at the first printed line: the observed order of the second difference, the rollout error after 500 steps with $\lambda=0.01$ and $\varepsilon=1$, and the energies of explicit and symplectic Euler after 1,000 steps from energy 0.5. The program also checks, by assertions, the interface flux of 6, the cancellation of interior fluxes with insulated and with driven boundaries, the bounds on the updated temperatures, the backward-Euler sensitivity $-0.125$, and the pendulum's dimensionless group.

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

| Check | Derived | Measured |
| --- | --- | --- |
| Order of the second difference | 2 | 2.000 |
| Rollout error, $\lambda=0.01$, 500 steps | $\approx14{,}400\varepsilon$ | $14{,}377\varepsilon$ |
| Explicit Euler energy after 1,000 steps | $0.5\times1.01^{1000}=10{,}480$ | 10,480 |
| Symplectic Euler energy after 1,000 steps | between 0.476 and 0.526 | 0.521 |

The integrator and rollout checks are exact recurrences; the order estimate uses step sizes where truncation error dominates round-off.

## Theory in depth: numerical analysis, inverse problems and learned simulators

The mechanisms part showed numerical facts on examples. This part supplies the theory behind them, in the order in which a scientific-ML system meets it. A learned simulator is a time-stepping scheme, so we first ask when a scheme converges. Many scientific tasks run the equations backward, from observations to causes, so we then study why such inverse problems need regularization. Next come the two main learning approaches, PINNs and neural operators, and what limits each. Then we return to long rollouts, to weather models and how their forecasts are scored, to learning equations from noisy data, to conservative forces, to checking whether an inference procedure is calibrated, and finally to gradients through chaotic systems. Each section ends with a small CPU laboratory with its own random generator; together they run in about 10 seconds.

### Consistency, stability and convergence

A finite-difference scheme for a time-dependent equation turns the current grid values $U^n$ into the next ones, $U^{n+1}=\mathcal S_hU^n$, where $h$ is the grid spacing and $k$ the time step. Three properties sound alike and must be kept apart.

A scheme is **consistent** if the exact solution, plugged into the scheme, satisfies it up to a small **local truncation error** that vanishes as $h$ and $k$ go to zero. Taylor expansion gives its order, as for the second difference above. A scheme is **stable** if repeated application does not blow up: the size of $\mathcal S_h^n$ stays bounded for all steps up to a fixed final time $T=nk$, uniformly as the grid is refined. A scheme is **convergent** if its computed solution approaches the exact one as the grid is refined.

Consistency alone is not enough: a scheme can make tiny errors at each step that are amplified without bound. The **Lax equivalence theorem** states that, for a well-posed linear initial-value problem, a consistent scheme converges if and only if it is stable. Stability is therefore the property that must be checked, and it belongs to the scheme, not to the equation.

**Von Neumann analysis** checks it mode by mode. For a linear scheme with constant coefficients on a periodic grid, each Fourier mode $U_j^n=g^ne^{\mathrm i\xi jh}$ evolves on its own, multiplied at every step by an **amplification factor** $g(\xi)$. For the explicit heat scheme (forward in time, centred in space, called FTCS) $U_j^{n+1}=U_j^n+r(U_{j+1}^n-2U_j^n+U_{j-1}^n)$ with $r=ak/h^2$, the calculation of the previous part gives

```math
g(\xi)=1+r\big(e^{\mathrm i\xi h}-2+e^{-\mathrm i\xi h}\big)=1-4r\sin^2(\xi h/2).
```

Its smallest value, $1-4r$, belongs to the zigzag mode on the grid scale. Stability requires $\vert g\vert\le1$ for every mode, hence $r\le\frac12$, that is $k\le h^2/(2a)$. This restriction makes explicit diffusion solvers expensive on fine grids: halving $h$ quarters the allowed time step, so the work grows eightfold (twice the points, four times the steps). Implicit schemes such as backward Euler and Crank–Nicolson have $\vert g\vert\le1$ for every $r$, which is why they are used for stiff diffusion.

For **advection**, $u_t+cu_x=0$ (a profile moving at speed $c$), the first-order upwind scheme has Courant number $\nu=ck/h$ and amplification factor $g(\xi)=1-\nu(1-e^{-\mathrm i\xi h})$. Its magnitude is at most 1 for all modes if and only if $0\le\nu\le1$ (Exercise 56.5 derives this). This is the **CFL condition**: in one step the true solution moves a distance $ck$, and the scheme, which only looks one cell upstream, can follow only if $ck\le h$. A learned time-stepper inherits the same constraint in another guise: if its effective amplification of some mode exceeds 1, its rollouts diverge however small its one-step error.

**What the laboratory does and what to look at.** It runs FTCS on 101 grid points with a smooth initial condition plus noise of size $10^{-10}$, and upwind advection at two Courant numbers. Look at whether the measured growth of the highest mode per step equals the von Neumann factor, and at the size of the solution at the end.

| Scheme and setting | Predicted factor of the worst mode | Measured factor | Largest value at the end |
| --- | --- | --- | --- |
| FTCS heat, $r=0.49$ | 0.9595 | 0.9595 | 0.679 after 800 steps |
| FTCS heat, $r=0.51$ | 1.0395 | 1.0395 | 989 after 800 steps |
| Upwind, $\nu=0.9$ | 0.80 | | 0.887 after 300 steps |
| Upwind, $\nu=1.1$ | 1.20 | | $2.6\times10^{14}$ after 300 steps |

At $r=0.51$ the smooth part of the solution has long decayed; the value 989 is the $10^{-10}$ noise multiplied by $1.0395^{800}$. A 2% violation of the stability limit turns invisible noise into the whole answer.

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

A problem is **well posed** in Hadamard's sense if a solution exists, is unique, and depends continuously on the data (small changes in the data cause small changes in the solution). The forward heat problem is well posed. The backward one, recovering the initial temperature from a later measurement, is not, and the rod shows why.

On the ring of length one, write the temperature as a sum of Fourier modes $e^{2\pi\mathrm ikx}$ with integer $k$. Differentiating a mode twice multiplies it by $-(2\pi k)^2$, so the heat equation reduces, mode by mode, to the decay equation $\dot c=-a(2\pi k)^2c$. The solution therefore maps the initial coefficient $\widehat u_k(0)$ to

```math
\widehat u_k(T)=g_k\widehat u_k(0),\qquad g_k=e^{-a(2\pi k)^2T}.
```

Every $g_k$ is positive, so exact data have a unique preimage: divide each coefficient by $g_k$. But $g_k$ falls extremely fast. With $a=0.1$ and $T=0.1$: $g_1=0.67$, $g_3=0.029$, $g_5=5.2\times10^{-5}$, $g_{10}=7.2\times10^{-18}$.

Now add a tiny perturbation to the measurement: mode $k$ with amplitude $g_k$, which is itself tiny. Recovering the initial state divides it by $g_k$ and produces a change of amplitude 1 in the reconstruction, for every $k$. So arbitrarily small changes in the data cause order-one changes in the answer: the inverse does not depend continuously on the data. With measurement noise of $10^{-3}$, mode 10 is reconstructed with noise $10^{-3}/(7.2\times10^{-18})\approx10^{14}$. The same issue appears in every inverse problem whose forward map has rapidly decaying singular values (deblurring, tomography, seismic imaging).

**Regularization** trades some accuracy for stability. **Tikhonov regularization** solves $\min_u\Vert Gu-y\Vert^2+\lambda\Vert u\Vert^2$: fit the data, but penalize large solutions. In the Fourier basis it decouples into one scalar problem per mode, $\min\vert y_k-g_ku_k\vert^2+\lambda\vert u_k\vert^2$; setting the derivative to zero gives

```math
\hat u_k=\frac{g_k\hat y_k}{g_k^2+\lambda}.
```

Modes with $g_k^2\gg\lambda$ are inverted almost exactly ($\hat u_k\approx\hat y_k/g_k$); modes with $g_k^2\ll\lambda$ are suppressed ($\hat u_k\approx g_k\hat y_k/\lambda\approx0$). For example, with $g_k=0.01$ and a measured coefficient of 0.02, naive inversion gives 2, while $\lambda=0.01$ gives $0.01\times0.02/(0.0001+0.01)=0.0198$: the penalty treats a large coefficient supported by such a weak measurement as implausible. **Spectral cut-off** is the blunter version: invert the modes up to some $k_c$ and discard the rest.

Both methods limit how much noise can grow, at the price of smoothing away real detail. Their strength ($\lambda$ or $k_c$) is chosen from the noise level (the discrepancy principle: fit the data only to within the noise), from prior information, or on held-out measurements. The error as a function of $\lambda$ typically has an interior minimum: too little regularization lets noise through, too much erases signal.

In the **Bayesian** formulation (Stuart, 2010), a Gaussian prior on $u$ with covariance $C$ and Gaussian noise give a Gaussian posterior whose mean is a Tikhonov solution with penalty $\Vert C^{-1/2}u\Vert^2$, and whose covariance says which features of $u$ the data cannot determine. A PINN solving an inverse problem regularizes implicitly, through its architecture, its optimizer and early stopping; its result should therefore be compared with an explicit regularized solution, and its uncertainty reported.

**The laboratory.** The initial condition, a Gaussian bump plus a box, is diffused for $T=0.0005$ and observed on 256 points with noise of standard deviation $10^{-3}$. Look at how quickly the forward map damps the modes, and at the U shape of the error as the regularization strength varies.

| Method | Setting | Relative error |
| --- | --- | --- |
| Naive inversion | | $2.5\times10^{136}$ |
| Tikhonov | $\lambda=10^{-8}$ | 1.541 |
| Tikhonov | $\lambda=10^{-6}$ | 0.209 |
| Tikhonov | $\lambda=10^{-4}$ | 0.105 |
| Tikhonov | $\lambda=10^{-3}$ | 0.114 |
| Tikhonov | $\lambda=10^{-2}$ | 0.123 |
| Tikhonov | $\lambda=10^{-1}$ | 0.170 |
| Spectral cut-off | $k_c=10$ | 0.126 |
| Spectral cut-off | $k_c=20$ | 0.829 |
| Spectral cut-off | $k_c=30$ | $1.5\times10^4$ |

The forward damping of modes 5, 20 and 40 is 0.610, $3.7\times10^{-4}$ and $1.9\times10^{-14}$. The best reconstructions still miss about a tenth of the signal, the part carried by modes that the forward problem pushed below the noise; no method recovers it without prior information.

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

The mechanisms part showed that a residual term weights a Fourier mode of wavenumber $k$ by $k^4$ relative to a data term. Three lines of theory refine this picture.

**The neural tangent kernel view.** For a very wide network trained with small steps, the network behaves almost like a linear model in its parameters, and gradient descent changes the residuals and boundary errors linearly through a matrix called the **neural tangent kernel**, built from the Jacobians of the residual and boundary terms with respect to the weights. Wang, Yu and Perdikaris (2022) observe that, when the eigenvalues of the residual block of this matrix are much larger than those of the boundary block, the boundary errors shrink far more slowly; with a ratio of $10^4$, a boundary error needs about $10^4$ times as many steps as a residual error of the same size. This motivates loss weights chosen to equalize the traces (sums of eigenvalues) of the two blocks.

**Error decomposition.** The error of a trained PINN has three parts. The **approximation error** asks whether a network of this size can represent the solution at all. The **generalization error** asks whether small residuals at the collocation points imply small residuals everywhere; for stable equations it is controlled by the quadrature error of the collocation points and the size of the residual. The **optimization error** asks whether training found good weights. In practice the last one dominates.

**Conditioning and optimizers.** Rathore et al. (2024) show that the differential operator inside the residual makes the Hessian of the loss badly conditioned, so first-order methods such as Adam stall, and that following Adam with a quasi-Newton (L-BFGS) or Newton–CG phase reaches a much lower loss. Wang et al. (2025) argue that the gradients of the different loss terms point in conflicting directions and that a second-order preconditioner (they use SOAP) aligns them, and they report large accuracy gains on PDE benchmarks including turbulent flows. Architectural changes in the same direction include adaptive residual networks (PirateNets) and Fourier-feature embeddings against spectral bias.

None of this makes a PINN a better forward solver than a classical method on a standard problem: McGreivy and Hakim (2024) found that 79% of the fluid-PDE papers they reviewed that claimed to outperform a standard method had compared against a weak baseline. These advances make PINNs trainable for inverse and data-assimilation problems.

**The laboratory.** It solves $u''=f$ on the rod $[0,1]$ with zero end values and exact solution $u=\sin\pi x+0.1\sin6\pi x$ (a slow and a fast component), with a tanh network of two hidden layers of 32 units on 128 collocation points, and compares two optimizers with the same budget of gradient evaluations. Look at the final loss and the relative $L^2$ error.

| Optimizer | Loss | Relative $L^2$ error |
| --- | --- | --- |
| Adam, 3,000 steps | $6.8\times10^{-3}$ | $1.4\times10^{-3}$ |
| Adam, 1,500 steps, then up to 300 L-BFGS iterations | $2.0\times10^{-4}$ | $2.1\times10^{-5}$ |

The second run is 68 times more accurate. One seed and one problem cannot rank optimizers in general; the measurement shows the direction reported in the literature.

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

**Universality and its price.** Chen and Chen (1995) proved that an architecture of branch-and-trunk form can approximate any continuous operator between compact sets of functions to any accuracy; this is the theorem DeepONet implements. Kovachki, Lanthaler and Mishra (2021) proved the same kind of universality for Fourier neural operators. Such theorems say that a network exists, not how large it must be. Lanthaler and Stuart (2023) show that for general Lipschitz or even smooth operators, the number of parameters needed to reach error $\epsilon$ can grow exponentially in $1/\epsilon$, a "curse of parametric complexity". Architectures escape it only by exploiting additional structure of the specific operators they learn, such as the diagonal Fourier structure of the heat equation.

**The linear-decoder limit.** A DeepONet's output is $\sum_{k=1}^pb_k(a)t_k(y)$. Whatever the branch network computes, the output is a combination of the same $p$ trunk functions, so it always lies in one fixed $p$-dimensional space of functions. Its error is therefore at least the error of the best approximation of all the true solutions by a single $p$-dimensional linear space. That best error is called the **Kolmogorov $p$-width** of the solution set, and for a finite sample of solutions it is estimated from the tail of their singular values (POD).

For diffusion, the $p$-width is small. In the rod every solution is a sum of sines whose fast components decay like $e^{-a(k\pi)^2t}$, so a few sines capture almost everything, and a linear decoder works. For **transport** it is large. Consider a bump of width $w$ moving along a ring: $u(x)=\phi((x-c)/w)$ for shifts $c\in[0,1)$. Each shifted bump contains the same frequencies up to about $1/w$, with different phases, and a fixed linear space must contain all of them to represent every shift. So the number of modes grows like $1/w$, although the family has only one parameter (the shift). Nonlinear decoders (NOMAD; Seidman et al., 2022) or architectures that move features around (convolutions, attention) avoid this limit, which is one reason FNO-like and Transformer operators handle advection-dominated problems better than methods with a linear reconstruction.

**Aliasing.** A neural operator is implemented on grids, and pointwise nonlinearities create frequencies that a grid cannot represent, which fold back onto lower ones, as described in the mechanisms part. Bartolucci et al. (2023) formalize the resulting inconsistency between an operator and its discretizations as **operator aliasing** and give conditions (band-limited representations with alias-free nonlinearities) under which a network is "representation equivalent" across resolutions; convolutional neural operators (Raonić et al., 2023) are built to satisfy them.

**The laboratory.** It counts how many POD modes are needed for 99% and 99.9% of the snapshot energy (the sum of squared singular values), for transported bumps of three widths and for the same bump diffused for times between $10^{-5}$ and $10^{-2}$. Look at how the transport counts scale with $1/w$ while the diffusion counts stay tiny.

| Family | Width $w$ | Modes for 99% | Modes for 99.9% |
| --- | --- | --- | --- |
| Transported bump | 0.05 | 12 | 15 |
| Transported bump | 0.02 | 29 | 37 |
| Transported bump | 0.01 | 59 | 75 |
| Diffused bump | 0.05, 0.02, 0.01 | 2, 2, 3 | 3, 4, 4 |

Halving the width from 0.02 to 0.01 doubles the transport count (29 to 59), as $1/w$ predicts.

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

A one-step model is trained on true states but, during a rollout, receives its own slightly wrong outputs. A common remedy is to add noise to the inputs during training. For a linear one-step model $A$ the effect can be computed exactly. Let the input be $x+\varepsilon$, where $\varepsilon$ has mean zero and covariance $s^2I$, and expand the squared error:

```math
\Vert y-A(x+\varepsilon)\Vert^2=\Vert y-Ax\Vert^2-2(y-Ax)^\top A\varepsilon+\varepsilon^\top A^\top A\varepsilon .
```

The middle term has mean zero because $\varepsilon$ does. The last has mean $s^2\thinspace\mathrm{tr}(A^\top A)=s^2\Vert A\Vert_F^2$, the sum of squared entries of $A$ times $s^2$. Therefore

```math
\mathbb E_\varepsilon\Vert y-A(x+\varepsilon)\Vert^2=\Vert y-Ax\Vert^2+s^2\Vert A\Vert_F^2 .
```

Over $n$ samples this is ridge regression with penalty $ns^2$: training with input noise is Tikhonov regularization, the linear case of a result by Bishop (1995).

Why does this help rollouts? A learned dynamical map is applied over and over, so its largest eigenvalue in magnitude, the **spectral radius**, decides whether errors grow ($>1$) or shrink ($<1$). Least squares fitted to short, noisy trajectories of a slowly decaying system tends to overestimate the spectral radius, and a map with spectral radius 1.01 multiplies errors by $1.01^{300}\approx20$ over 300 steps. The ridge penalty shrinks all eigenvalues, which counteracts the overestimate. The "pushforward trick" (Brandstetter, Worrall and Welling, 2022) and the noise injection of Sanchez-Gonzalez et al. (2020) are nonlinear versions, with noise shaped like the model's own errors.

Regularization buys stability, not accuracy. A shrunk map converges to zero instead of diverging, so its long-horizon error saturates near the error of predicting zero rather than vanishing. PDE-Refiner (Lippe et al., 2023) attributes much of the instability of neural PDE solvers to poorly modelled low-amplitude, high-frequency components and refines each prediction with a diffusion-style denoising process to model them.

**The laboratory.** A 20-dimensional linear system whose eigenvalues have magnitude 0.995 (a slowly decaying system) is fitted from six noisy trajectories of 12 steps each. First the program checks the identity above: least squares on inputs augmented with noise of standard deviation 0.1 matched the closed-form ridge solution with $s^2=0.01$ to within 0.006 in every entry. Then it fits maps with increasing input-noise variance. Look at the spectral radius (true value 0.995) and at the relative error after 1, 50 and 300 steps.

| Input-noise variance | Spectral radius | Error, 1 step | Error, 50 steps | Error, 300 steps |
| --- | --- | --- | --- | --- |
| 0 (plain least squares) | 1.010 | 0.047 | 0.66 | 26.76 |
| 0.001 | 1.007 | 0.047 | 0.61 | 10.81 |
| 0.003 | 1.001 | 0.048 | 0.58 | 1.98 |
| 0.01 | 0.985 | 0.054 | 0.68 | 1.00 |
| 0.03 | 0.968 | 0.085 | 0.90 | 1.00 |

With so little data no setting reproduces 300 steps. The regularized maps fail by decaying (error 1.00, the error of predicting zero) instead of exploding, and the price is a higher one-step error at the largest noise.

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

**Why training with squared error blurs.** Among all forecasts that depend only on today's state $u_t$, the one with the smallest expected squared error is the **conditional mean** $\mathbb E[u_{t+\tau}\mid u_t]$. Consider one small-scale wave whose phase is unpredictable at lead time $\tau$: tomorrow it may be $\cos(kx+\varphi)$ with $\varphi$ anywhere between 0 and $2\pi$. Averaging over the phase gives zero. So the optimal squared-error forecast keeps the predictable large scales and sets the unpredictable small scales to zero, and the forecast looks smooth. Its smoothness is optimal for the loss, not a weakness of the model. The deterministic machine-learning weather models of 2022–2023 (FourCastNet, Pangu-Weather, GraphCast) showed this blurring at long lead times while beating operational deterministic forecasts on root-mean-square error.

The price is that a blurred forecast is not a possible weather state: it underestimates extremes, and its energy spectrum (the amount of variance at each spatial scale) falls off at small scales. An **ensemble**, a set of forecasts each of which looks like real weather, represents the uncertainty instead of averaging it away.

**Proper scores.** A probabilistic forecast is scored by a **proper scoring rule**, one whose expected value is best when the forecast distribution is the true one, so that a forecaster cannot gain by misreporting. The **continuous ranked probability score** for a forecast distribution $F$ and outcome $y$ is

```math
\mathrm{CRPS}(F,y)=\mathbb E\vert X-y\vert-\tfrac12\mathbb E\vert X-X'\vert,\qquad X,X'\sim F\ \text{independent}.
```

The first term rewards forecasts close to the outcome; the second rewards spread, which stops the score from favouring overconfident forecasts. For a deterministic forecast both draws are the same number, the second term is zero, and the CRPS is the absolute error. It is proper (Gneiting and Raftery, 2007).

For an ensemble of $M$ members $x_1,\dots,x_M$, the natural estimate replaces expectations by averages. The second term then becomes $\frac1{2M^2}\sum_{i,j}\vert x_i-x_j\vert$, which includes the $M$ zero terms $i=j$ and therefore underestimates the spread of a small ensemble; this **plug-in** CRPS penalizes small ensembles for their own sampling noise. The **fair CRPS** divides by $2M(M-1)$ instead and is an unbiased estimate of the CRPS of the distribution the members come from. A two-member example: members 0 and 1, outcome 1. The first term is $\frac12(1+0)=0.5$; the sum over ordered pairs of $\vert x_i-x_j\vert$ is 2. Plug-in: $0.5-2/8=0.25$. Fair: $0.5-2/4=0$.

**Recent systems.** GenCast (Price et al., 2024) generates ensembles with a diffusion model and reports greater skill than the ECMWF ensemble on 97.4% of 1,320 evaluation targets. NeuralGCM (Kochkov et al., 2024) combines a differentiable dynamical core with learned physics and reports ensemble skill competitive with ECMWF's up to 15 days and stable climate simulations. Aurora (Bodnar et al., 2025) is a foundation model trained on over a million hours of Earth-system data and fine-tuned for air quality, ocean waves and cyclone tracks. WeatherBench 2 (Rasp et al., 2024) standardizes the evaluation, including spectra and probabilistic scores. These results are the authors' reports, read in their abstracts, and they are measured against reanalysis data whose own errors bound what can be verified.

**The laboratory.** It builds random fields from 32 Fourier modes with amplitude $1/k$; the phases of modes up to $k=8$ are known at forecast time, those beyond are random. Look first at the amplitude kept at each scale, then at the scores.

| Forecast | Amplitude at $k=4$ | at $k=16$ | at $k=32$ |
| --- | --- | --- | --- |
| Truth or any ensemble member | 0.25 | 0.062 | 0.031 |
| Conditional mean | 0.25 | 0 | 0 |

| Forecast | MSE | CRPS, plug-in | CRPS, fair |
| --- | --- | --- | --- |
| Conditional mean | 0.0434 | 0.1669 | 0.1669 |
| One member | 0.0877 | | |
| Mean of 50 members | 0.0440 | | |
| Ensemble of 5 | | 0.1382 | 0.1141 |
| Ensemble of 50 | | 0.1199 | 0.1176 |

A single member has twice the squared error of the conditional mean, as theory predicts for an independent draw from the same distribution, yet the ensemble scores best on CRPS. The fair estimator barely depends on the ensemble size (0.1141 and 0.1176), while the plug-in estimator punishes the small ensemble.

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

SINDy, introduced in the first half of the chapter, regresses estimated derivatives $\dot x$ on a library of candidate terms. The derivative estimate is its weak point. A central difference $(x_{t+1}-x_{t-1})/(2\Delta t)$ of states measured with noise of standard deviation $\sigma$ has noise of order $\sigma/\Delta t$. Sampling more finely therefore makes the derivatives noisier: with $\sigma=0.01$ and $\Delta t=0.01$, the derivative noise is of order 1, as large as the signal in many problems.

**The weak form** (Messenger and Bortz, 2021) avoids differentiating the data. Multiply the model $\dot x=\Theta(x)\xi$ by a smooth **test function** $\phi(t)$ that is zero outside a short window, and integrate over time. Integration by parts moves the derivative from the noisy $x$ onto the known $\phi$; the boundary terms vanish because $\phi$ is zero at the ends of its window:

```math
\int\phi\thinspace\dot x\thinspace dt=-\int\dot\phi\thinspace x\thinspace dt
\qquad\Longrightarrow\qquad
-\int\dot\phi\thinspace x\thinspace dt\approx\Big(\int\phi\thinspace\Theta(x)\thinspace dt\Big)\xi .
```

Each choice of $\phi$ gives one row of a regression for the coefficients $\xi$. Both sides are integrals of the data against smooth functions, so the noise is averaged over the window instead of amplified by division by $\Delta t$.

**Dynamic mode decomposition** (DMD) assumes linear dynamics, $x_{t+1}\approx Ax_t$, and fits the best $A$ from snapshots: stack the states as columns of $X_0=[x_0,\dots,x_{n-1}]$ and $X_1=[x_1,\dots,x_n]$ and set $A=X_1X_0^+$, the least-squares solution ($X_0^+$ is the pseudoinverse). The eigenvalues and eigenvectors of $A$ approximate those of the **Koopman operator**, the linear operator that advances any measured quantity along the dynamics, restricted to the span of the quantities actually measured (Brunton et al., 2022). A discrete eigenvalue $\mu$ corresponds to the continuous rate $\log(\mu)/\Delta t$, whose real part is the damping and imaginary part the frequency.

Noise in $X_0$ makes this an **errors-in-variables** problem: least squares assumes the inputs are exact, and noisy inputs bias the fitted map toward smaller eigenvalues, that is, toward stronger damping. Total-least-squares and forward–backward DMD remove most of this bias (Hemati et al., 2017).

**The laboratory.** A damped oscillator is sampled every 0.01 time units for 20 units. The program fits the strong form (finite-difference derivatives) and the weak form (test functions spanning 3 time units) at three noise levels, then runs exact DMD at noise 0.01. Look at how the weak form's error stays about ten times smaller, and at which part of the DMD eigenvalue is biased.

| Noise level | Largest coefficient error, strong form | Weak form |
| --- | --- | --- |
| 0.001 | 0.001 | 0.0000 |
| 0.01 | 0.002 | 0.0003 |
| 0.05 | 0.029 | 0.0021 |

| | Damping | Frequency |
| --- | --- | --- |
| True continuous eigenvalue | $-0.15$ | 1.4062 |
| DMD estimate at noise 0.01 | $-0.1736$ | 1.4066 |

The frequency is accurate to four digits, while the damping is overestimated by 16%: the errors-in-variables bias acts on the decay, exactly as predicted.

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

A particle with position $q$ and momentum $p$ (unit mass) moving under a force $F(q)$ has $\dot q=p$ and $\dot p=F(q)$. If the force is the negative gradient of a potential, $F=-\nabla V$, the energy $E=\frac12\Vert p\Vert^2+V(q)$ is conserved:

```math
\frac{dE}{dt}=p^\top\dot p+\nabla V^\top\dot q=p^\top F+\nabla V^\top p=p^\top(F+\nabla V)=0 .
```

Now let a learned force contain an error that is not a gradient, $F=-\nabla V+F_\perp$. The same computation gives $\frac{dE}{dt}=p^\top F_\perp$, which need not average to zero. Over one closed orbit, the energy change is the work of $F_\perp$ around the loop, its circulation, and it adds up orbit after orbit. A symplectic integrator does not save us, because its bounded-energy guarantee holds only for vector fields that come from a Hamiltonian.

**A worked example.** Take the harmonic potential $V=\frac12\Vert q\Vert^2$ in the plane and a small rotational error $F_\perp=\epsilon(-q_2,q_1)$, which pushes the particle along circles around the origin. Then $\dot E=p^\top F_\perp=\epsilon(q_1p_2-q_2p_1)=\epsilon L$, where $L$ is the angular momentum. And $L$ itself changes as $\dot L=q_1F_2-q_2F_1=\epsilon(q_1^2+q_2^2)=\epsilon\Vert q\Vert^2$, since the gradient part of the force exerts no torque. On a circular orbit of radius $\rho$, $q=\rho(\cos t,\sin t)$ and $p=\rho(-\sin t,\cos t)$, so $E$, $L$ and $\Vert q\Vert^2$ all equal $\rho^2$, and both equations become $\dot E=\epsilon E$, so

```math
E(t)=E(0)e^{\epsilon t}.
```

A force error of 1% ($\epsilon=0.01$) makes the energy grow by $e^{0.5}=1.65$ in 50 time units and by $e^2=7.39$ in 200.

An error in a learned **potential** behaves quite differently. A potential $V+\delta V$ still gives a conservative force, so the trajectory conserves the wrong energy exactly (up to the integrator's bounded error), and the true energy only oscillates by about the size of $\delta V$. This is why machine-learned interatomic potentials predict a scalar energy and obtain forces by differentiation (NequIP, MACE, and the general-purpose MACE-MP-0 model for materials chemistry), and why direct-force models, although cheaper, are used with care. Fu et al. (2023) found that force accuracy on test sets does not predict the stability and observables of molecular-dynamics simulations, so learned force fields must be evaluated by running simulations.

**The laboratory.** It integrates the oscillator with leapfrog for 200 time units from energy 1 with three force fields. Look at the end energies and compare them with $e^{\epsilon t}$.

| Force | Energy at $t=50$ | Energy at $t=200$ | Largest deviation from 1 |
| --- | --- | --- | --- |
| True force | 1.0000 | 1.0000 | |
| Gradient of $V+0.01q_1^3$ (conservative error) | 1.0012 | 1.0093 | 0.0206 |
| True force plus curl error, $\epsilon=0.01$ | 1.6487 | 7.3890 | 6.3890 |

The curl error reproduces $e^{0.5}$ and $e^2$ to four digits, while a potential error of the same size keeps the energy within 2%.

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

**Calibration with model discrepancy.** Suppose a simulator $\eta(x,\theta)$ predicts a measurement at input $x$ (a position along the rod, say) given unknown physical parameters $\theta$ (the diffusivity). Kennedy and O'Hagan (2001) model an observation as

```math
y(x)=\eta(x,\theta)+\delta(x)+\varepsilon,
```

where $\delta(x)$ is the **model discrepancy**, the simulator's structural error (for the rod, heat lost through the surface, which the equation omits), modelled as a Gaussian process, and $\varepsilon$ is measurement noise. Without $\delta$, calibration forces $\theta$ to absorb the model error: the fitted diffusivity becomes whatever value best mimics the missing heat loss, and the fit can look good while the parameter is physically wrong. With $\delta$, a new difficulty appears: $\theta$ and $\delta$ are only weakly identifiable, because a change in $\theta$ can often be imitated by a change in the discrepancy. Informative priors on $\delta$ (its smoothness and size) or physical constraints are needed. When $\eta$ is expensive and replaced by a surrogate (a Gaussian-process emulator, Chapter 55), the surrogate's uncertainty must be propagated too.

**Simulation-based inference.** Some simulators can be run but their likelihood $p(y\mid\theta)$ cannot be written down, for example a stochastic simulation of cell populations. **Approximate Bayesian computation** draws parameters from the prior, simulates, and keeps the parameters whose simulated summaries are close to the observed ones. Neural methods learn the posterior $q(\theta\mid y)$ directly (neural posterior estimation), or the likelihood, or the likelihood ratio, from simulated pairs $(\theta,y)$ (Cranmer, Brehmer and Louppe, 2020). Because these posteriors are learned, they must be checked.

**Simulation-based calibration** (Talts et al., 2018) checks an inference procedure without knowing any true posterior. Repeat many times: draw $\theta\sim p(\theta)$ from the prior, simulate data $y\sim p(y\mid\theta)$, run the procedure to get $L$ posterior draws given $y$, and record the **rank** of $\theta$ among them (how many draws are smaller). If the procedure samples the true posterior, then given $y$ the true $\theta$ is itself a draw from that posterior, so $\theta$ and the $L$ draws are $L+1$ exchangeable values; every position in their ordering is equally likely, and the rank is uniform on $\lbrace0,\dots,L\rbrace$. With $L=19$ draws and 4,000 repetitions, each of the 20 ranks should appear about 200 times.

The shape of the rank histogram diagnoses the failure. An **over-confident** posterior is too narrow, so the truth falls outside the bulk of the draws too often: excess counts at both ends, a U shape. An **under-confident** posterior gives a hump in the middle. A **biased** posterior skews the histogram to one side. Three technical remarks. Independent draws from the true posterior satisfy the exchangeability assumption; consecutive, correlated Markov-chain draws do not, and need thinning or separate care. With ties (discrete parameters), count the $a$ draws below the true value and the $b$ equal to it, and choose the rank uniformly among $a,\dots,a+b$. And the test checks calibration averaged over data simulated from the prior; it does not certify inference on one particular dataset.

**The laboratory.** It uses a normal model with five observations, where the exact posterior is known, and compares it with a posterior whose variance is halved and one whose mean is shifted by 0.2. Look at the counts at the two ends and the middle (uniform would be 200 each) and at the chi-square statistic, which for 19 degrees of freedom should be about 19 if the ranks are uniform.

| Posterior | Count at rank 0 | Rank 10 | Rank 19 | Chi-square (19 d.f.) |
| --- | --- | --- | --- | --- |
| Exact | 201 | 198 | 203 | 17.0 |
| Variance halved (over-confident) | 444 | 153 | 419 | 720.1 |
| Mean shifted by 0.2 (biased) | 463 | 169 | 76 | 916.4 |

The over-confident posterior produces the U shape, the biased one a skew toward low ranks.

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

In a **chaotic** system, two nearby initial states separate exponentially fast: a difference $\delta x_0$ grows on average like $e^{\lambda t}\delta x_0$, where $\lambda>0$ is the largest **Lyapunov exponent**. The derivative $dx_T/dx_0$ is exactly this sensitivity, so a loss that depends on the state at time $T$ has gradients of size about $e^{\lambda T}$. Worse, their direction changes completely between nearby starting points. The pathwise gradient exists, but it is useless for optimization, and its variance across a batch explodes with the horizon (Metz et al., 2021).

The **logistic map** $x_{t+1}=rx_t(1-x_t)$ shows it. At $r=3.9$ it is chaotic with $\lambda\approx0.495$, so after 40 steps a perturbation has grown by about $e^{0.495\times40}=e^{19.8}\approx4\times10^8$, and the gradient of $x_{40}$ with respect to $x_0$ is of that size.

Two remedies are standard. **Truncating the horizon** (shorter unrolls, or truncated backpropagation through time) gives gradients of bounded size at the price of bias, since effects beyond the horizon are ignored. **Smoothing the objective**, by averaging it over small random perturbations of the initial state or parameters, gives a function whose gradient is bounded; it is estimated by perturbation (score-function or zeroth-order) estimators, or by randomized-smoothing gradients for contact-rich simulators, where Suh et al. (2022) compare first- and zeroth-order gradients and show when each fails. For long-time statistics of ergodic systems, shadowing methods compute derivatives of averages directly. The practical rule is: differentiate statistics of chaotic simulations, not trajectories.

**The laboratory.** It measures $\vert dx_T/dx_0\vert$ for the logistic map at $r=3.9$ and compares it with $e^{\lambda T}$, then compares two gradient estimates for the mean state over 200 steps. Look at the agreement in order of magnitude, and at the contrast in the last two lines.

| Horizon $T$ | $\vert dx_T/dx_0\vert$ | $e^{\lambda T}$ |
| --- | --- | --- |
| 10 | $2.4\times10^2$ | $1.4\times10^2$ |
| 20 | $1.1\times10^5$ | $2.0\times10^4$ |
| 40 | $4.7\times10^9$ | $4.0\times10^8$ |
| 80 | $1.1\times10^{17}$ | $1.6\times10^{17}$ |

For the mean state over 200 steps, the exact pathwise derivatives at 200 nearby starting points had median magnitude $6.6\times10^{40}$, a meaningless number, while the same objective averaged over starting points perturbed with standard deviation 0.01 changed by $-0.103$ per unit shift, a usable slope.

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

## Machine learning for scientific discovery

The methods so far accelerate or improve the solution of known equations. Since about 2020 a second use has grown quickly: machine learning as a tool for finding new things, such as the structure of a protein, a stable crystal, or a better algorithm. Interviewers for research roles ask about these systems, mostly to see whether a candidate understands what was actually shown and how such claims are checked. This section explains four lines of work and the lessons they share. The results are those reported by the authors and, where noted, by their critics; we read the abstracts and summaries, not every detail.

### Protein structure

A protein is a chain of amino acids that folds into a three-dimensional shape, and the shape largely determines what it does. Experimental structure determination takes months per protein. **AlphaFold 2** (Jumper et al., 2021) predicts the shape from the sequence. Its inputs are the sequence and a multiple sequence alignment of related proteins from other organisms. The alignment carries a signal that is easy to state: if two positions in the chain touch in the folded structure, a mutation at one is often compensated by a mutation at the other, so the two columns of the alignment vary together. The network keeps a representation of every pair of positions, refines it with attention across the alignment and across pairs, and a structure module turns it into coordinates with invariant point attention (each residue carries a local frame, and attention uses quantities that do not change when all frames move together, the idea of Chapter 49). **AlphaFold 3** (Abramson et al., 2024) extends prediction to complexes of proteins with DNA, RNA, small molecules and ions, and replaces the structure module with a diffusion model over atom coordinates (Chapter 24), trained with random rotations rather than built-in equivariance. The 2024 Nobel Prize in Chemistry recognized protein structure prediction (Hassabis and Jumper) together with computational protein design (Baker).

Two cautions belong in any answer about this work. The models were trained on the Protein Data Bank, so their accuracy is highest for proteins similar to known ones and must be checked on proteins that differ; the reported confidence scores (per-residue estimates of accuracy) are part of the output for this reason. And a predicted static structure is not the protein's behaviour: flexible regions, multiple conformations and dynamics are harder, and the confidence scores tend to be low there.

**Generative design** reverses the question: instead of predicting the shape of a given sequence, produce a new structure with a desired property, then a sequence that folds into it. Diffusion models over protein backbones, such as RFdiffusion (Watson et al., 2023), generate structures conditioned on a target, and a separate sequence-design network proposes sequences; designs are filtered by predicted structure and confidence and then tested in the laboratory. The machine-learning ingredients (diffusion over 3D frames, equivariance or augmentation, conditional generation) are those of Chapters 24 and 49; what distinguishes the field is that the final evaluation is an experiment.

### Materials

A new crystalline material is interesting only if it is stable, that is, if no combination of other compounds with the same atoms has lower energy. Stability is computed with density functional theory (DFT), which costs hours per candidate. **GNoME** (Merchant et al., 2023) trained graph networks on known crystals to predict energies, used them to screen very many generated candidates, computed DFT for the most promising, added the results to the training data, and repeated. This is the surrogate-plus-active-learning loop of the first section at enormous scale. The abstract reports 2.2 million structures that are more stable, in the calculation, than the combinations of materials known before, and that 736 of the stable ones had already been made independently by other groups. For comparison, earlier work had identified about 48,000 stable crystals.

The critique is as instructive as the claim. Cheetham and Seshadri (2024) examined a random subset and reported scant evidence of compounds that are at once novel, credible and useful; among their points were that many entries order metal ions in ways that are unlikely in real materials, and that a predicted stable composition is not yet a material with a demonstrated function. In the same period an autonomous laboratory (A-Lab; Szymanski et al., 2023) reported synthesizing 41 new compounds out of 58 targets in 17 days, and Leeman et al. (2024) argued that about two thirds of the claimed successes were probably known, compositionally disordered versions of the predicted ordered compounds; the journal later published a correction concerning the identification of the structures. The lesson for an interview is general: "new" must be checked against the literature by domain experts, "stable" in a calculation is not "made", and "made" requires unambiguous characterization.

### Algorithms and mathematics

Large language models can propose programs, and a program can be checked automatically. **FunSearch** (Romera-Paredes et al., 2023) combined the two in an evolutionary loop: an LLM writes variants of a function (for example a priority rule used by a greedy algorithm), an evaluator runs each and scores it, the best programs are kept in a database and used in the prompts for the next generation, and the process repeats for many iterations. Searching over programs rather than over solutions has an advantage that the paper stresses: the result is a short program that a mathematician can read. On the cap set problem (large sets of points in a high-dimensional grid with no three on a line), FunSearch found constructions larger than the best previously known in some dimensions. **AlphaEvolve** (2025) extended the idea to whole code bases and reported, among other results, a procedure that multiplies two $4\times4$ complex-valued matrices with 48 scalar multiplications, one fewer than the 49 obtained by applying Strassen's 1969 method recursively. Dumas, Pernet and Sedoglavic (2025) then gave a 48-multiplication algorithm with rational coefficients, removing the need for complex numbers.

Why does this work where free-form "AI discovery" often does not? Because the evaluator is exact and cheap: a matrix-multiplication scheme is correct or not, and a cap set either has three points on a line or not. The language model only needs to propose candidates that are sometimes better; it does not need to be trusted. Where no such evaluator exists, as for a hypothesis about a disease, the same loop produces plausible text, not results, and the evaluation has to be an experiment.

### Closing the loop: experiment design

Every example above is a loop: propose, evaluate, update, propose again. When each evaluation is an expensive experiment, the proposing step should use what has been learned so far. Bayesian optimization does this with a surrogate that has uncertainty (Chapter 55): fit a Gaussian process to the experiments so far, and choose the next setting to maximize an **acquisition function** that balances a high predicted value against high uncertainty. The simplest is the upper confidence bound $m(s)+\beta\thinspace\sigma(s)$, where $m$ and $\sigma$ are the posterior mean and standard deviation at setting $s$ and $\beta$ (here 2) controls how adventurous the search is.

The next program runs a toy "self-driving laboratory". A hidden yield curve has a broad, modest peak and a narrow, high one. Each campaign has 15 noisy experiments, starting from 3 random ones. Over 20 campaigns, random search chose a setting with mean true yield 0.720 and found the narrow peak in 7 campaigns; the upper-confidence-bound policy reached 0.756 and found the peak in 12. The gain is real but modest, and it depends on the kernel's length scale being able to represent a narrow peak; a surrogate that is too smooth would never look there. Real self-driving laboratories add constraints (safety, cost per experiment, batches of experiments run in parallel) and several objectives, but the core decision is this one.

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
# A hidden "experiment": the yield of a process as a function of one setting in [0, 1], measured with noise.
truth = lambda s: np.exp(-((s - 0.73) / 0.06) ** 2) + 0.4 * np.exp(-((s - 0.25) / 0.15) ** 2)
grid = np.linspace(0, 1, 501)
def run(policy, budget=15, seed=0):
    rng = np.random.default_rng(seed); X = list(rng.random(3)); y = [truth(x) + 0.02 * rng.normal() for x in X]
    while len(X) < budget:
        if policy == "random":
            x = rng.random()
        else:                                                  # upper confidence bound: mean + 2 standard deviations
            gp = GaussianProcessRegressor(ConstantKernel(1.0, (1e-2, 10)) * RBF(0.1, (0.02, 1)) + WhiteKernel(1e-3, (1e-6, 1e-1)),
                                          normalize_y=True, random_state=0).fit(np.array(X)[:, None], y)
            m, s = gp.predict(grid[:, None], return_std=True); x = grid[np.argmax(m + 2 * s)]
        X.append(x); y.append(truth(x) + 0.02 * rng.normal())
    return truth(X[int(np.argmax(y))])                        # true yield of the setting we would choose
res = {p: [run(p, seed=s) for s in range(20)] for p in ("random", "UCB")}
print(f"best possible yield {truth(grid).max():.3f}")
for p, v in res.items():
    print(f"{p:6s}: true yield of the chosen setting after 15 experiments, mean over 20 campaigns {np.mean(v):.3f}; "
          f"campaigns that found the narrow peak (yield > 0.9): {sum(np.array(v) > 0.9)}/20")
```

**Practice.** (a) Why is FunSearch's evaluator the critical component, and what would go wrong with a noisy evaluator? (b) A paper reports 10,000 "new stable materials". List three checks before you believe "new" and "material". (c) In the self-driving-lab program, what happens to the advantage of UCB if the length-scale lower bound is raised to 0.3?

**Solutions.** (a) The loop keeps whatever scores best, so it optimizes the evaluator, not the intended goal. With a noisy evaluator, programs that were lucky once enter the database and are copied; the search then chases noise, the same over-optimization that affects learned reward models (Chapter 35). Re-evaluating the best candidates several times, or on held-out instances, limits this. (b) Compare each composition and structure with experimental databases, including disordered variants of known phases; check that the computed stability is robust to the DFT settings and to competing phases; and require synthesis with unambiguous structure determination, plus a measured property, before calling it a material. (c) The surrogate can no longer represent a peak of width 0.06, so it smooths it away and its uncertainty there is small; the acquisition rarely visits it. When we ran this change, UCB's mean yield fell to 0.501 and it found the peak in only 3 of 20 campaigns, worse than random search. Model assumptions decide where a Bayesian optimizer looks.

### Research state, 2024–2026

Four directions dominate the field in 2024 to 2026. The results below are the authors' reports, read at the level of their abstracts.

**Foundation models for PDEs.** The idea is borrowed from language models: pretrain one network on many physical systems, then fine-tune it on a new one with little data. Multiple physics pretraining (McCabe et al., 2023) trains on several fluid systems at once, with a shared normalization so that fields of very different magnitudes can share one network. Poseidon (Herde et al., 2024), a multiscale operator Transformer pretrained on fluid dynamics, reports sample-efficient transfer to 15 downstream tasks, including physics not seen in pretraining. The Well (Ohana et al., 2024) is a 15 TB collection of 16 simulation datasets intended to test such models beyond the small benchmarks of PDEBench. Whether the transfer holds for physics far from the pretraining data is the open question, exactly as for graph foundation models in Chapter 49.

**Machine-learned weather and Earth-system models.** The field has moved from deterministic forecasts, which blur for the reason derived above, to probabilistic ones (GenCast), hybrid physics–ML models (NeuralGCM) and foundation models (Aurora), and forecasting centres now develop machine-learned systems alongside their numerical models (ECMWF's AIFS is one example).

**Optimization and theory of physics-informed and operator learning.** Second-order methods for PINNs (Rathore et al., 2024; Wang et al., 2025) address the conditioning problem of the $k^4$ weighting; the parametric complexity of operator learning (Lanthaler and Stuart, 2023) and operator aliasing (Bartolucci et al., 2023) describe what operator networks can and cannot do; and mathematical guides now organize the field (Kovachki, Lanthaler and Stuart, 2024; Boullé and Townsend, 2024).

**Machine learning for discovery** in biology, materials and mathematics is the subject of the preceding subsections.

The open problems are those of this chapter: honest baselines at matched accuracy (McGreivy and Hakim, 2024), long-horizon stability without blurring, uncertainty that includes model-form error, and generalization outside the physical regimes seen in training.

## Implementation laboratory

The last laboratory puts the main methods of the chapter side by side. It has five parts. First, the heat equation on the rod, $u_t=au_{xx}$ with zero end temperatures and initial condition $\sin(\pi x)+0.5\sin(3\pi x)$, whose exact solution is known, is solved by a PINN and by explicit finite differences at three resolutions. Second, a Fourier neural operator is trained on 2,000 random initial conditions of the periodic heat equation at 64 grid points and tested at 64 and at 256 points. Third, SINDy is run on a damped oscillator. Fourth, explicit and symplectic Euler are compared on the spring. Fifth, gradient descent through 400 steps of a differentiable projectile simulation finds the launch speed that hits a target at $x=10$.

When reading the output, look at three things: whether the finite-difference error falls fourfold per halving of the grid spacing (the verification check for a second-order scheme), how the PINN's error and training time compare with those of finite differences, and whether the FNO's error changes when the resolution changes.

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

**Measured results.** The block uses the GPU when one is available, and the trained networks differ between CPU and GPU because the random streams and floating-point reductions differ. Both runs are reported; finite differences, SINDy, the integrators and the projectile give the same numbers on both.

| Method | CPU run | GPU run (RTX 3090) |
| --- | --- | --- |
| PINN, relative $L^2$ error over space and time | $7.0\times10^{-3}$ (about 42–75 s of training) | $2.2\times10^{-2}$ (about 16 s) |
| PINN, relative error at $t=1$ | $1.5\times10^{-2}$ | $3.3\times10^{-2}$ |
| FNO at 64 points (trained resolution) | $2.5\times10^{-3}$ | $2.4\times10^{-3}$ |
| FNO at 256 points (never seen in training) | $2.5\times10^{-3}$ | $9.3\times10^{-3}$ |
| Identity map (baseline for the FNO) | 0.227 | 0.227 |

| Finite differences | 26 points | 51 points | 101 points |
| --- | --- | --- | --- |
| Relative error at $t=1$ | $1.8\times10^{-3}$ | $4.6\times10^{-4}$ | $1.1\times10^{-4}$ |
| Time | about 1 ms | a few ms | about 10 ms |

Three conclusions follow. Finite differences were one to two orders of magnitude more accurate than the PINN at $t=1$ and several thousand times faster, and their error fell by a factor of 4.0 at each halving of the spacing, the signature of a correct second-order solver. The PINN could be trained longer or with better loss weighting, but the comparison illustrates why PINNs are not a default forward solver. The FNO beat the trivial identity map by a factor of about 90 at its training resolution; on the CPU its error did not change at 256 points, on the GPU it grew almost fourfold, a reminder from the section on resolution invariance that transfer to a finer grid must be measured, not assumed.

The other three parts behave exactly as derived. SINDy recovered $\dot x=1.000y$ and $\dot y=-2.000x-0.300y$ from slightly noisy data, with all spurious library terms thresholded away. After 2,000 steps of size 0.05, explicit Euler inflated the spring's energy from 0.5 to 73.7, which is exactly $0.5(1+0.05^2)^{2000}$, while symplectic Euler kept it at 0.511, inside the band predicted by its modified energy. Gradient descent through the differentiable simulation found a launch speed of 16.29, which lands the projectile at $x=10.0000$.

## Interview questions with model answers

**"What is a PINN, and when would you use one?"** A PINN is a neural network $u_\theta(x,t)$ that represents the solution of a differential equation as a function of the coordinates. It is trained to make the equation's residual small at many collocation points, with derivatives computed by automatic differentiation, and to match the boundary conditions, the initial condition and any measurements. For the rod, the residual is $\partial_tu_\theta-a\partial_{xx}u_\theta$. I would use one for an inverse problem, such as inferring an unknown diffusivity from a few temperature sensors, or to combine sparse data with physics. For a standard forward problem a classical solver is usually much faster and more accurate, so I would always compare against one.

**"Why might a PINN fail to train?"** The main causes are: loss terms whose gradients differ by orders of magnitude, because a residual term weights a mode of wavenumber $k$ by $k^4$ relative to a data term; spectral bias, which makes the network learn fast-varying components slowly; stiffness and multiple scales; violation of temporal causality, when later times are fitted before earlier ones are right; discontinuities such as shocks; and badly conditioned loss landscapes. The fixes match the causes: adaptive loss weighting, hard boundary constraints, Fourier-feature inputs, causal weighting or time marching, domain decomposition, and a second-order optimizer phase after Adam.

**"How does a Fourier neural operator achieve resolution independence?"** Its learned weights multiply a fixed number of Fourier modes, and a Fourier mode such as $\cos(2\pi kx)$ is defined independently of the grid; its other operations are pointwise. So the same parameters can be applied to inputs sampled at any resolution that resolves the retained modes. The limits are that it cannot create detail beyond the retained modes, that features finer than the training grid alias, and that pointwise nonlinearities create frequencies that different grids represent differently, so transfer to a new resolution must be measured.

**"How do you learn dynamics that conserve energy?"** Learn a scalar energy, the Hamiltonian $H_\theta(q,p)$, and derive the motion from its gradients, $\dot q=\partial H_\theta/\partial p$ and $\dot p=-\partial H_\theta/\partial q$. Then $dH_\theta/dt=0$ by construction, so the learned energy is conserved exactly. Integrate with a symplectic method such as leapfrog, which keeps the energy error bounded instead of letting it drift; explicit Euler would multiply the energy of a spring by $1+h^2$ every step.

**"How would you identify governing equations from data?"** If a simple symbolic form is plausible, I would use SINDy: build a library of candidate terms, estimate derivatives carefully (or use the weak form, which avoids differentiating noisy data), and fit sparse coefficients by thresholded least squares. Otherwise I would fit a neural ODE, preferably as a correction to known physics (a universal differential equation). In both cases I would validate with long-horizon rollouts and with initial conditions outside the training range, not only with one-step errors.

**"Your ML weather or flow model is 1,000 times faster than the solver. What else must you report?"** The accuracy at which the speed is compared, ideally against the classical solver at matched resolution and horizon (a coarse solver is the fair baseline); behaviour on long rollouts and on extremes; out-of-distribution tests; the hardware used for both; the cost of generating the training data and of training, and the number of queries needed to recover it; and whether physical constraints such as conservation are respected.

## Hard interview questions with worked answers

Each question names its type: math, depth, debugging, stats or systems. Scientific ML interviews (for physics-based simulation, weather, materials, or robotics dynamics) test whether a candidate respects numerical analysis while using learning. While preparing this edition we found no reliable public report of interview questions specific to scientific machine learning, so the questions are ours.

**Q1 (depth). "Why do neural networks struggle to fit high-frequency functions, and what helps?"** Networks trained by gradient descent learn the slowly varying components of a target much faster than the fast ones. This is called **spectral bias** (Rahaman et al., 2019). One explanation uses the neural tangent kernel: for a standard multilayer perceptron the kernel's eigenvalues are small for high-frequency functions, and in the kernel picture each component converges at a rate proportional to its eigenvalue, so fast components converge slowly.

The consequence for scientific ML is that PINNs and coordinate networks first fit a smooth approximation and miss sharp features, boundary layers and fine textures. The standard remedy is a **Fourier-feature mapping** of the input, $x\mapsto[\sin(2\pi Bx),\cos(2\pi Bx)]$ with random frequencies $B$ (Tancik et al., 2020), which shifts the kernel's spectrum toward higher frequencies; NeRF's positional encoding is the same idea (Chapter 51). Periodic activations (SIREN) and multiscale architectures are alternatives. The scale of $B$ is a bias–variance knob: too large, and the network interpolates noisily between training points.

The program below fits $\sin2\pi x+0.5\sin32\pi x$ with a ReLU network and measures the amplitude of the remaining error at the two frequencies. Look at how quickly each one shrinks.

| Training step | Residual amplitude at frequency 1 (target amplitude 1.0) | At frequency 16 (target amplitude 0.5) |
| --- | --- | --- |
| 200 | 0.006 | 0.488 |
| 1,000 | 0.003 | 0.488 |
| 3,000 | 0.004 | 0.478 |

The slow component is fitted within 200 steps; after 3,000 steps almost all of the fast one is still missing.

**Q2 (math). "Why does a symplectic integrator keep energy bounded where explicit Euler does not?"** For the spring $\dot q=p$, $\dot p=-q$, explicit Euler maps $(q,p)$ to $(q+hp,\ p-hq)$. The matrix of this map has determinant $1+h^2$, so every step enlarges areas in the phase plane by that factor, and the energy $\frac12(q^2+p^2)$ grows by the same factor $1+h^2$ per step: exponential divergence.

The **leapfrog** (Störmer–Verlet) method updates $p$ by half a step, then $q$ by a full step using the new $p$, then $p$ by another half step. Each sub-step changes only one variable using the other, a shear, whose matrix has determinant 1; so the method preserves phase-space area and is symplectic. It does not conserve the energy exactly, but it exactly conserves a nearby "shadow" Hamiltonian (for symplectic Euler we computed it, $H-\frac12hqp$), so the energy error stays bounded, of order $h^2$ for leapfrog, for exponentially long times.

Learned dynamics inherit the same issue: a network trained to predict one-step updates is a learned integrator. Architectures that preserve structure (Hamiltonian networks, symplectic networks, integration with leapfrog) avoid energy drift in long rollouts. In the program below, with $h=0.05$ over 10,000 steps, Euler's energy grows from 0.5 to $3.49\times10^{10}$, exactly $0.5(1+h^2)^{10000}$, while leapfrog's energy error never exceeds $3.1\times10^{-4}$.

**Q3 (depth). "Your learned simulator is accurate for one step but its rollouts diverge after 50 steps. What do you do?"** The cause is a distribution shift. One-step training shows the model true states only, but during a rollout it receives its own slightly wrong outputs, which it never saw in training; its errors on those inputs feed the next step and compound. This is the same problem as behavioural cloning in imitation learning (Chapter 30, Q1).

The remedies follow from the cause. Train on multi-step rollouts, backpropagating through several steps (more expensive, possibly unstable). Add noise to the inputs during training so that the model learns to correct small errors; for a linear model this is ridge regression and shrinks the spectral radius, and Sanchez-Gonzalez et al. (2020) used it for learned particle simulators. The **pushforward trick** feeds the model's own predictions as inputs without backpropagating through them. Predict differences rather than full states, or use architectures that preserve conserved quantities. And select models by rollout error as a function of horizon, not by one-step error. For chaotic systems, pointwise accuracy beyond the predictability horizon is impossible, so evaluation must also use statistics (energy spectra, climatology, ensemble spread), as is standard in machine-learning weather prediction.

**Q4 (depth). "Why nondimensionalize inputs and outputs before training a physics model?"** Physical variables span very different magnitudes in SI units: a pressure of $10^5$ Pa next to a velocity of 10 m/s. The loss is then dominated by the largest variables and the optimization is badly conditioned (Chapter 5, Q1). Rewriting the equations in dimensionless variables, each divided by a characteristic scale, puts all quantities near 1.

It also exposes the **dimensionless groups** (Reynolds, Mach, Péclet numbers) that actually determine the behaviour, which tells the model what to condition on: two flows with the same Reynolds number behave alike whatever their absolute size, and for the rod, doubling the diffusivity is the same as doubling the time. For PINNs, the relative weights of the residual, boundary and initial-condition losses depend on the units chosen, which is a major reason PINN training is fragile; nondimensionalization and adaptive weighting help. Finally, it makes models transferable across scales within the same dimensionless regime and reveals extrapolation: a test case whose dimensionless numbers lie outside the training range is out of distribution even if each raw input is within range.

**Q5 (stats). "How should a surrogate model that replaces a simulator be validated?"** Held-out error on random samples is only the start. Test the regimes in which the surrogate will be used: parameter values at and beyond the edges of the training distribution; rare but important events such as extremes, instabilities and shocks; long rollouts (Q3); and the invariances and conservation laws (mass, energy, momentum) that the solver satisfies exactly. Quantify uncertainty with ensembles or another method (Chapter 55), and check that the predicted uncertainty grows where the errors grow.

Then compare against the simulator on the downstream decision, not only on field errors. A surrogate used for design optimization will be exploited by the optimizer in regions where it is wrong, exactly as a learned reward model is exploited in reinforcement learning (Chapter 35, Q3), so the final candidates must be verified with the simulator. Report speedups together with the accuracy at which they are obtained, since a coarse-grid solver run at the same cost is the fair baseline.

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

**Q6 (math). "Your explicit solver blows up when you halve the grid spacing, although it was fine before. Why?"** Explicit diffusion is stable only if $r=ak/h^2\le\frac12$, where $k$ is the time step and $h$ the grid spacing. Von Neumann analysis gives the amplification factor $1-4r\sin^2(\xi h/2)$, whose value for the grid-scale zigzag mode is $1-4r$, and this falls below $-1$ exactly when $r>\frac12$. Halving $h$ while keeping the same time step quadruples $r$: a run at $r=0.25$ becomes a run at $r=1$, where the zigzag mode is multiplied by $\vert1-4\vert=3$ every step. Rounding error always contains a little of that mode, and it then grows until it dominates (by $1.0395$ per step at $r=0.51$ in the laboratory, matching the theory to four digits).

The fixes: quarter the time step whenever $h$ is halved, switch to an implicit scheme, or, for advection, respect the CFL condition $\nu\le1$. By the Lax equivalence theorem a consistent scheme converges exactly when it is stable, so this check is not optional. The program below prints $\vert1-4r\vert$ for four values of $r$.

| $r$ | 0.25 | 0.5 | 0.51 | 1.0 |
| --- | --- | --- | --- | --- |
| $\vert1-4r\vert$ | 0 | 1 | 1.04 | 3 |

**Q7 (depth). "You need to recover an initial temperature field from a noisy measurement at a later time. How do you approach it?"** First recognize that the problem is ill posed. Each Fourier mode of the temperature is damped by $g_k=e^{-a(2\pi k)^2T}$, so inversion divides the noise in mode $k$ by $g_k$, which is astronomically small for high $k$ (naive inversion had relative error $2.5\times10^{136}$ in the laboratory). Then regularize: Tikhonov, $\hat u_k=g_k\hat y_k/(g_k^2+\lambda)$, or a spectral cut-off, with the strength chosen by the discrepancy principle (fit the data only to within the noise) or by cross-validation; or a Bayesian prior whose posterior covariance shows which features the data cannot determine. Expect to lose the information in modes damped below the noise level: the best reconstruction in the laboratory still had relative error 0.105. If a PINN is used, compare it with the explicit regularized solution and report its implicit regularization.

**Q8 (depth). "Your learned interatomic model has excellent force errors but the molecular-dynamics simulation heats up. What is happening?"** If the model predicts forces directly, the force field need not be the gradient of any energy. Any non-gradient (curl) component does work around closed orbits, $dE/dt=p^\top F_\perp$, and the energy drifts even with a symplectic integrator. In the laboratory, a 1% rotational error made the energy grow like $e^{\epsilon t}$, by a factor 7.39 over 200 time units, while a 1% error in the potential kept it within 0.02. The fix is to predict a scalar energy and differentiate it, so that forces are conservative by construction; to check energy conservation in a constant-energy (NVE) simulation; and to evaluate with simulation observables, since test-set force accuracy does not predict simulation stability (Fu et al., 2023).

**Q9 (stats). "How should a probabilistic ML weather model be evaluated?"** With proper scoring rules on the whole forecast distribution, chiefly the CRPS for each variable and lead time, computed with the fair ensemble estimator so that ensemble size is not penalized. In the laboratory the fair CRPS was 0.1141 with 5 members and 0.1176 with 50, while the plug-in estimator gave 0.1382 and 0.1199. Add spread–skill ratios to check calibration (the ensemble spread should match the error of the ensemble mean), energy spectra to detect blurring, and event-based scores for extremes. Deterministic RMSE alone rewards the blurred conditional mean, which removes all variance at unpredictable scales. Compare with the operational ensemble at matched resolution and lead time, and remember that the verifying analysis has its own errors.

The program below checks the closed form of the CRPS of a Gaussian forecast, $s\big[z(2\Phi(z)-1)+2\varphi(z)-1/\sqrt\pi\big]$ with $z=(y-\mu)/s$ and $\Phi$, $\varphi$ the standard normal distribution and density, against the fair estimate from 2,000 members. For $N(0,1)$ and outcome $y=0.7$ both give 0.4216.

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

**Q10 (depth). "PINN, neural operator, or classical solver: how do you choose?"** Start from the number of problems to be solved and from what is known. For one forward problem with known equations, coefficients and geometry, a classical solver (finite differences, finite elements, spectral methods) is faster, more accurate and comes with error estimates; a PINN is rarely justified. For an inverse problem with sparse, noisy measurements and a known equation family, a PINN (or a classical adjoint-based method) fits the unknown coefficients and the solution together, and its implicit regularisation should be compared with an explicit one. For many problems from one family, such as thousands of initial conditions in a design loop, a neural operator amortizes the cost: training is expensive once, and each new instance is one forward pass; it pays off only if the number of queries is large and the queries come from the training distribution. In every case, measure against a classical solver at matched accuracy.

**Q11 (systems). "Design a machine-learned emulator that replaces a regional weather model for 48-hour forecasts."** Data: years of the numerical model's own analyses and forecasts on its grid, with the variables it predicts, split by time (train on earlier years, validate and test on later ones) so that the test covers unseen weather. Model: an autoregressive network that maps the state at time $t$ (plus boundary conditions from the global model at the region's edges, and static fields such as orography) to the state at $t+6$ hours, with a graph or Transformer architecture that handles the grid; train first on one step, then fine-tune on multi-step rollouts to control error growth. Probabilistic output, by a diffusion or ensemble approach, because a deterministic network trained with MSE blurs small scales. Evaluation: RMSE and CRPS per variable and lead time against the numerical model and against observations, energy spectra to detect blurring, and event scores for extremes such as heavy precipitation. Operations: the emulator runs in seconds on a GPU instead of an hour on a cluster, but it depends on the numerical system for its initial conditions, so the data-assimilation pipeline stays; monitor for drift when the climate or the observing system changes, and keep the numerical model as a fallback.

**Q12 (depth). "What did AlphaFold demonstrate, and what did it not?"** It demonstrated that the static structure of many single protein chains can be predicted from sequence and evolutionary information with accuracy often close to experiment, and AlphaFold 3 extended this to many complexes. It did not show that folding dynamics, multiple conformations, or the effect of every mutation are predicted reliably; accuracy is lower for proteins unlike those in the training set and for flexible regions, which the model's own confidence scores usually flag. In an interview, the useful habit is to separate the benchmark result (accuracy on held-out structures in a blind assessment) from the broader claim (understanding of folding), and to treat confidence scores as part of the prediction.

**Q13 (stats). "A model claims hundreds of thousands of new stable materials. How would you evaluate the claim?"** Separate three properties. Novelty: compare compositions and structures with experimental databases, counting near-duplicates and disordered variants of known phases as known. Credibility: check that the predicted stability survives changes in DFT settings and the inclusion of competing phases, and that structures are chemically reasonable (for example, that ion orderings are plausible). Utility: whether any candidate has been synthesized with unambiguous structure determination and has a measured property of interest. Report the fraction passing each filter on a random sample, as Cheetham and Seshadri did for GNoME. A large count from a screening pipeline is a measure of the pipeline's throughput, not of discoveries.

**Q14 (math). "Derive the adjoint equation for $\dot x=f(x,\theta)$ with loss $L(x(T))$."** Introduce a multiplier $a(t)$ and write $L=L(x(T))-\int_0^Ta^\top(\dot x-f)\thinspace dt$, which equals $L$ for any $a$ because $\dot x-f=0$. Perturb $\theta$; the state changes by $\delta x$ with $\delta x(0)=0$. Integrate the term $-\int a^\top\delta\dot x$ by parts: it becomes $-a(T)^\top\delta x(T)+\int\dot a^\top\delta x$. Collecting terms, $\delta L=\big(\partial L/\partial x(T)-a(T)\big)^\top\delta x(T)+\int\big(\dot a+(\partial f/\partial x)^\top a\big)^\top\delta x\thinspace dt+\int a^\top(\partial f/\partial\theta)\delta\theta\thinspace dt$. Choose $a(T)=\partial L/\partial x(T)$ and $\dot a=-(\partial f/\partial x)^\top a$ to remove every term containing the unknown $\delta x$; what remains is $dL/d\theta=\int_0^Ta^\top\partial f/\partial\theta\thinspace dt$. On the scalar example of the chapter ($\dot x=-\theta x$, $L=x(T)^2/2$), this gives $-Te^{-2\theta T}=-0.2707$ for $\theta=0.5$, $T=2$.

**Q15 (debugging). "An FNO trained at 64 grid points is accurate there but much worse at 256 points on the same test functions. What could be wrong?"** First check the bookkeeping: the FFT normalization and the grid convention (endpoint included or not) must match between resolutions, or the same weights mean different things. Then check aliasing: if the training inputs contained features finer than 64 points can represent, they were folded into low modes during training, and at 256 points the same features appear at their true frequency, which the network never learned to handle. Third, pointwise nonlinearities create high frequencies that are represented differently on the two grids, so the model is not one continuous operator discretized twice; band-limiting the input and output, or architectures designed to be alias-free, reduce this. Finally compare with a classical solver run at 256 points, not with an interpolation of the 64-point output.

## Exercises

**Exercise 56.1.** Show that explicit Euler multiplies the energy of $\dot q=p,\ \dot p=-q$ by $1+h^2$ per step.

*Solution.* One step gives $q'=q+hp$ and $p'=p-hq$. Square and add: $q'^2=q^2+2hqp+h^2p^2$ and $p'^2=p^2-2hpq+h^2q^2$. The cross terms $\pm2hqp$ cancel, leaving $q'^2+p'^2=(1+h^2)(q^2+p^2)$. Since the energy is half of $q^2+p^2$, it is multiplied by $1+h^2$. With $h=0.1$ that is 1% per step, and $1.01^{1000}\approx2.1\times10^4$ after 1,000 steps.

**Exercise 56.2.** Write the PINN residual for Burgers' equation $u_t+uu_x=\nu u_{xx}$.

*Solution.* Move every term to one side and replace $u$ by the network: $r_\theta=\partial_tu_\theta+u_\theta\thinspace\partial_xu_\theta-\nu\thinspace\partial_{xx}u_\theta$. The derivatives are computed by automatic differentiation at the collocation points, and the loss is the mean of $r_\theta^2$ there, plus the boundary and initial terms. The product $u_\theta\partial_xu_\theta$ makes the residual nonlinear in the network output, and for small $\nu$ the solution develops steep fronts, which is where PINNs struggle.

**Exercise 56.3.** What is the exact solution operator of the periodic heat equation in Fourier space, and what does it imply for an FNO?

*Solution.* Each Fourier mode $e^{2\pi\mathrm ikx}$ is an eigenfunction of the second derivative with eigenvalue $-(2\pi k)^2$, so it evolves independently: $\hat u_k(T)=\hat u_k(0)e^{-\alpha(2\pi k)^2T}$, a diagonal multiplier. With $\alpha=0.1$ and $T=0.1$ the factors for $k=0,1,2,3$ are $1$, $0.674$, $0.206$ and $0.029$. A single FNO spectral layer with $R$ set to these factors, and identity lifting and projection, represents the operator exactly; the program in the section on neural operators checks it to rounding error. So the FNO's inductive bias matches this problem perfectly.

**Exercise 56.4.** A drag force depends on fluid density $\rho$, speed $v$, diameter $d$, and viscosity $\mu$. How many dimensionless groups govern the drag coefficient?

*Solution.* There are 5 variables (the force $F$, $\rho$, $v$, $d$, $\mu$) and 3 dimensions (mass, length, time), so $5-3=2$ groups. A natural choice is the drag coefficient $F/(\rho v^2d^2)$ (force divided by a dynamic pressure times an area) and the Reynolds number $\rho vd/\mu$ (inertia compared with viscosity). Hence $C_D=\phi(\mathrm{Re})$: one curve replaces a function of four variables. The null-space computation in the section on dimensional analysis returns an equivalent pair.

**Exercise 56.5.** Derive the amplification factor of the upwind scheme $U_j^{n+1}=U_j^n-\nu(U_j^n-U_{j-1}^n)$ and show that it is stable if and only if $0\le\nu\le1$.

*Solution.* Substitute $U_j^n=g^ne^{\mathrm i\theta j}$. The left neighbour contributes $e^{-\mathrm i\theta}$ times the mode, so $g=1-\nu(1-e^{-\mathrm i\theta})=1-\nu+\nu\cos\theta-\mathrm i\nu\sin\theta$. Its squared magnitude is

```math
\vert g\vert^2=(1-\nu+\nu\cos\theta)^2+\nu^2\sin^2\theta=1-2\nu(1-\nu)(1-\cos\theta),
```

as expanding and using $\cos^2\theta+\sin^2\theta=1$ shows. Since $1-\cos\theta\ge0$, $\vert g\vert^2\le1$ for every $\theta$ if and only if $\nu(1-\nu)\ge0$, that is $0\le\nu\le1$. At the zigzag mode $\theta=\pi$, $\vert g\vert=\vert1-2\nu\vert$, which is 0.8 for $\nu=0.9$ and 1.2 for $\nu=1.1$, the two cases of the laboratory.

**Exercise 56.6.** Show that the Tikhonov solution of a diagonal inverse problem $\hat y_k=g_k\hat u_k+\hat\varepsilon_k$ is $\hat u_k=g_k\hat y_k/(g_k^2+\lambda)$ and write its bias and variance per mode for noise variance $\sigma^2$.

*Solution.* For one mode, minimize $\vert\hat y_k-g_ku\vert^2+\lambda\vert u\vert^2$ over $u$. The derivative is $-2g_k(\hat y_k-g_ku)+2\lambda u$; setting it to zero gives $u(g_k^2+\lambda)=g_k\hat y_k$, the formula. Its mean is $\frac{g_k^2}{g_k^2+\lambda}\hat u_k$, so the bias is $-\frac{\lambda}{g_k^2+\lambda}\hat u_k$; its variance is $\frac{g_k^2\sigma^2}{(g_k^2+\lambda)^2}$. Modes with $g_k^2\gg\lambda$ are nearly unbiased with variance $\sigma^2/g_k^2$; modes with $g_k^2\ll\lambda$ are suppressed, with bias close to $-\hat u_k$ and small variance. For example, with $g_k=0.1$, $\lambda=10^{-4}$ and $\sigma=10^{-3}$, the bias factor is $10^{-4}/0.0101=0.0099$ and the standard deviation $0.1\times10^{-3}/0.0101=0.0099$.

**Exercise 56.7.** A forecast ensemble has members $\lbrace0,1\rbrace$ and the outcome is $y=1$. Compute the plug-in and fair CRPS.

*Solution.* The first term is the mean absolute error of the members, $\frac12(\vert0-1\vert+\vert1-1\vert)=0.5$. The sum of $\vert x_i-x_j\vert$ over all ordered pairs is $0+1+1+0=2$. Plug-in: $0.5-2/(2\cdot2^2)=0.25$. Fair: $0.5-2/(2\cdot2\cdot1)=0$. The fair score treats the two members as a sample from a distribution and estimates that distribution's CRPS without the small-ensemble penalty.

**Exercise 56.8.** Explain why the posterior rank statistic in simulation-based calibration is uniform when posterior sampling is exact.

*Solution.* Draw $\theta\sim p(\theta)$ and then $y\sim p(y\mid\theta)$. The pair $(\theta,y)$ then has the joint distribution $p(\theta)p(y\mid\theta)=p(y)p(\theta\mid y)$, so given $y$, $\theta$ is a draw from the posterior $p(\theta\mid y)$. The $L$ posterior samples are independent draws from the same distribution. So the $L+1$ values are independent and identically distributed given $y$, every ordering of them is equally likely, and the rank of $\theta$ is uniform on $\lbrace0,\dots,L\rbrace$ (ties have probability zero for continuous parameters). With $L=19$ each rank has probability $1/20$.

**Exercise 56.9.** A surrogate for a composite rod predicts accurate temperatures for one time step. Over a long simulation with insulated ends, the total heat increases. Its network predicts one update value per cell. How would you find the source of the drift and change the update?

*Solution.* Record the change in total heat at every step; with insulated ends the boundary flux is zero, so any change is a model error. Compare the fluxes implied on either side of each material interface with the reference solver, since interfaces are where independent per-cell predictions most often disagree. Then change the architecture: predict one shared flux per interior face and compute each cell's update as incoming minus outgoing flux. The interior fluxes then cancel in the sum, and the total heat is conserved to rounding. Check stability and temperature accuracy separately after the change, since conservation does not bound local errors.

### More practice, from easy to hard

All questions, numbers and solutions below are ours. The program at the end of the section checks every number.

**Exercise 56.10 (easy).** For the rod with $a=0.1$ and initial condition $\sin(\pi x)$, what is the midpoint temperature at $t=2$, and when has it fallen to half its initial value?

*Solution.* $e^{-0.1\pi^2\cdot2}=e^{-1.974}=0.139$. Half is reached when $e^{-a\pi^2t}=1/2$, at $t=\ln2/(a\pi^2)=0.693/0.987=0.702$.

**Exercise 56.11 (easy).** An explicit heat solver with $a=0.1$ uses grid spacing $h=0.01$. What is the largest stable time step, how many steps reach $T=1$, and how does the total work change when $h$ is halved?

*Solution.* Stability needs $ak/h^2\le1/2$, so $k\le h^2/(2a)=0.0005$, and $T=1$ takes 2,000 steps. Halving $h$ doubles the number of grid points and quarters the step, so there are 8,000 steps on twice as many points: eight times the work.

**Exercise 56.12 (easy).** A solver's errors are 0.012 at $h$ and 0.0031 at $h/2$. Estimate its order.

*Solution.* $\log_2(0.012/0.0031)=\log_2 3.87=1.95$, so the method is second order, as expected for a centred second difference.

**Exercise 56.13 (easy).** A relation involves six variables whose units use mass, length and time. How many dimensionless groups govern it, assuming the three dimensions are independent?

*Solution.* $6-3=3$.

**Exercise 56.14 (easy).** A prediction is $(1.0,2.1)$ and the truth $(1,2)$. Compute the relative $L^2$ error.

*Solution.* The difference is $(0,0.1)$ with norm 0.1; the truth has norm $\sqrt5=2.236$; the relative error is $0.1/2.236=0.045$.

**Exercise 56.15 (medium).** A learned simulator adds error $\varepsilon=10^{-3}$ per step and its dynamics amplify existing errors by $1.02$ per step. What is the error after 100 steps, and after 100 steps if the amplification were 1?

*Solution.* $e_{100}=\varepsilon\big((1.02)^{100}-1\big)/0.02=10^{-3}\cdot(7.245-1)/0.02=0.312$. Without amplification the error grows linearly, to $100\varepsilon=0.1$. A 2% amplification triples the error over 100 steps.

**Exercise 56.16 (medium).** Symplectic Euler with $h=0.5$ starts the oscillator at $(q,p)=(1,0)$. Between which values must the true energy stay?

*Solution.* The modified energy $\tilde H=H-hqp/2$ equals $0.5$ at the start and is conserved. From $(1-h/2)H\le\tilde H\le(1+h/2)H$, the true energy satisfies $\tilde H/1.25\le H\le\tilde H/0.75$, that is, between 0.4 and 0.667.

**Exercise 56.17 (medium).** A forward map damps a mode by $g=0.001$, and the measured coefficient is $0.0015$. Compute the naive inversion and the Tikhonov solution with $\lambda=10^{-4}$.

*Solution.* Naive: $0.0015/0.001=1.5$. Tikhonov: $g\hat y/(g^2+\lambda)=1.5\times10^{-6}/(10^{-6}+10^{-4})=0.0149$. The regularized answer treats a large coefficient supported by such a weakly observed mode as implausible.

**Exercise 56.18 (medium).** The outcome is $y=3$. Compute the CRPS of the deterministic forecast 2, and the plug-in and fair CRPS of the two-member ensemble $\lbrace2,4\rbrace$.

*Solution.* Deterministic: $\vert2-3\vert=1$. Ensemble: $\mathbb E\vert X-y\vert=1$; the sum of $\vert x_i-x_j\vert$ over ordered pairs is 4. Plug-in: $1-4/(2\cdot4)=0.5$. Fair: $1-4/(2\cdot2)=0$. The ensemble that brackets the outcome scores better than the forecast that misses by one.

**Exercise 56.19 (medium).** For $\dot x=\theta x$ with $x(0)=1$ and loss $L=x(T)$, use the adjoint method to compute $dL/d\theta$ at $\theta=0.1$, $T=3$.

*Solution.* $a(T)=\partial L/\partial x(T)=1$ and $\dot a=-\theta a$, so $a(t)=e^{\theta(T-t)}$. With $\partial f/\partial\theta=x(t)=e^{\theta t}$, the integrand is $e^{\theta T}$, constant, and $dL/d\theta=Te^{\theta T}=3e^{0.3}=4.05$. Directly: $L=e^{\theta T}$ and $dL/d\theta=Te^{\theta T}$.

**Exercise 56.20 (medium).** A neural operator will be queried 50 times. Training it costs as much as 2,000 runs of the classical solver, and each query costs $10^{-4}$ runs. Is it worth it? From how many queries on?

*Solution.* Fifty queries with the solver cost 50 runs, far less than 2,000. The operator pays off once the number of queries $n$ satisfies $2000+10^{-4}n< n$, that is from about $n=2{,}001$ on, provided its accuracy is acceptable and the queries come from its training distribution.

**Exercise 56.21 (hard).** Translated bumps of width $w$ need a number of POD modes proportional to $1/w$ for a fixed accuracy. The laboratory measured 59 modes at $w=0.01$ for 99% of the energy. Estimate the number at $w=0.002$, and say what it implies for a DeepONet with a linear decoder.

*Solution.* Five times narrower, so about $5\cdot59\approx295$ modes. A DeepONet's output lies in the span of its $p$ trunk functions, so it needs $p$ of that order to reach the same accuracy, even though the family has a single parameter (the position). A decoder that can move features (nonlinear decoders, convolutions, attention) avoids this cost.

**Exercise 56.22 (hard).** For the logistic map at $r=3.9$, the Lyapunov exponent is 0.495. After how many steps does a perturbation of the initial state grow by $10^8$, and what does this mean for gradient-based fitting of the initial state to a long trajectory?

*Solution.* $e^{0.495T}=10^8$ gives $T=8\ln10/0.495=37.2$ steps. Beyond a few dozen steps the gradient with respect to the initial state is astronomically large and changes direction between nearby points, so gradient descent on a long-horizon trajectory loss is useless; fit short windows, or fit statistics of the trajectory.

**Exercise 56.23 (hard).** In simulation-based calibration with 4,000 simulations and 19 posterior draws each, what count do you expect in each rank bin if inference is correct, and what histogram shape signals an over-confident posterior?

*Solution.* There are 20 possible ranks (0 to 19), so about $4000/20=200$ per bin. An over-confident posterior is too narrow, so the true parameter falls outside the bulk of the draws too often, giving excess counts at ranks 0 and 19: a U shape.

**Exercise 56.24 (hard).** You must design the evaluation for an ML-accelerated solver whose authors claim a 1,000-fold speedup. Write the protocol.

*Solution.* Fix accuracy first: choose the error measure that matters downstream and run the classical solver at the coarsest resolution that reaches the ML model's error, which is the fair baseline. Time both on stated hardware, with and without the cost of generating training data and of training, and give the number of queries at which the ML model breaks even. Test out of distribution (new parameter ranges, longer horizons, finer grids), report long-rollout behaviour and conservation errors, and publish the code and seeds. A speedup measured against the most expensive solver setting, at unstated accuracy, is not evidence.

**Exercise 56.25 (hard).** Training a linear one-step model with input noise of variance $s^2$ is ridge regression. Derive the penalty for one sample.

*Solution.* For input $x$, target $y$ and noise $\varepsilon$ with mean zero and covariance $s^2I$, expand $\Vert y-A(x+\varepsilon)\Vert^2=\Vert y-Ax\Vert^2-2(y-Ax)^\top A\varepsilon+\Vert A\varepsilon\Vert^2$. The middle term has mean zero. The last has mean $\mathbb E[\varepsilon^\top A^\top A\varepsilon]=s^2\mathrm{tr}(A^\top A)=s^2\Vert A\Vert_F^2$. So the expected loss is $\Vert y-Ax\Vert^2+s^2\Vert A\Vert_F^2$, a ridge penalty on the weights.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
# The small hand calculations of this chapter.
import math
import numpy as np
near = lambda x, y, tol=6e-4: np.allclose(x, y, atol=tol, rtol=0)
e, ln, pi = math.exp, math.log, math.pi
# Running example and PINN residual.
assert near([e(-.1 * pi ** 2), .1 * pi ** 2 - .5, .1 * pi ** 2, 4 * .1 * pi ** 2], [.3727, .487, .987, 3.948])
assert near(e(-.1 * pi ** 2) + .5 * e(-.9 * pi ** 2) * math.sin(3 * pi / 2), .3726)
# Heat multipliers on the periodic interval and the aliasing factors.
assert near([e(-.1 * (2 * pi * k) ** 2 * .1) for k in range(4)], [1, .674, .206, .029], 6e-4) and e(-.1 * (2 * pi * 4) ** 2 * .1) < 2e-3 and e(-.1 * (2 * pi * 20) ** 2 * .1) < 1e-68
# Adjoint, implicit function theorem, backward Euler.
x = 1.0
for _ in range(50): x -= (x ** 3 + .5 * x - 1) / (3 * x ** 2 + .5)
assert near([-2 * e(-2), x, -x / (3 * x ** 2 + .5), -.5 / 4, -.5 * e(-1)], [-.2707, .8351, -.3222, -.125, -.1839])
# Explicit Euler energy growth and Strassen count.
assert near([1.01 ** 1000 / 1e4, 7 * 7], [2.1, 49], 0.05)
# Exercises.
assert near([e(-.2 * pi ** 2), ln(2) / (.1 * pi ** 2), .01 ** 2 / .2, 1 / .0005, math.log2(.012 / .0031)], [.139, .702, .0005, 2000, 1.95], 6e-3)
assert near([.1 / math.sqrt(5), 1e-3 * (1.02 ** 100 - 1) / .02, .5 / 1.25, .5 / .75], [.045, .312, .4, .667])
assert near([.0015 / .001, .001 * .0015 / (1e-6 + 1e-4), 1 - 4 / 8, 1 - 4 / 4, 3 * e(.3)], [1.5, .0149, .5, 0, 4.05], 6e-3)
assert near([2000 / (1 - 1e-4), 5 * 59, 8 * ln(10) / .495, 4000 / 20], [2000.2, 295, 37.2, 200], 0.05)
# Dimensional analysis: null spaces of the dimension matrices.
def n_groups(dims): return len(dims) - np.linalg.matrix_rank(np.array(dims, float))
assert [n_groups([[0, 0, 1], [0, 1, 0], [0, 1, -2], [1, 0, 0]]), n_groups([[1, 1, -2], [1, -3, 0], [0, 1, -1], [0, 1, 0], [1, -1, -1]]), n_groups([[0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 2, -1]])] == [1, 2, 2]
# Second pass: mechanisms, theory, laboratory and answers.
assert near([1e-4 / 12 * math.sin(.7), e(-.1 * 4 * pi ** 2 * .1), .5 * .01 ** 2 / .1, .1 * pi ** 2 - 1], [5.37e-6, .674, .0005, -.013], 1e-3)
assert near([2 / (1 + 1 / 3), 1.5 * 4, 4 - 6 / 2, (1 + 3) / 2 * 4, .05 * (1.5 - .5)], [1.5, 6, 1, 8, .05])
assert near([1.01 ** 500, (1.01 ** 500 - 1) / .01, .5 / 1.05, .5 / .95, .5 * (64 + 9)], [144.8, 14377, .476, .526, 36.5], 0.6)
assert near([1e4 * 1e6 * 4 / 1e9, .1 * (2 * pi * 10) ** 2 * .1, 2 * pi / math.sqrt(9.81), 1.01 ** 300], [40, 39.48, 2.006, 19.8], 2e-2) and abs(1e-4 / 12 * math.sin(.7) / 5.37e-6 - 1) < 1e-2
gk = lambda k: e(-.1 * (2 * pi * k) ** 2 * .1)
assert near([gk(1), gk(3), gk(5) * 1e5, gk(10) * 1e18, 1e-3 / gk(10) / 1e14], [.674, .0286, 5.17, 7.16, 1.40], 1e-2)
assert near([.5 - 2 / 8, .5 - 2 / 4, e(.5), e(2), e(.495 * 40) / 1e8, 4000 / 20], [.25, 0, 1.6487, 7.389, 3.97, 200], 6e-3) and round(e(.495 * 40) / 1e8) == 4
assert near([1e-4 / .0101, .1 * 1e-3 / .0101, .227 / 2.5e-3, 1.81e-3 / 4.55e-4, 4.55e-4 / 1.14e-4], [.0099, .0099, 90.8, 3.98, 3.99], 1e-2)
print("second-pass numbers of Chapter 56 agree with the text")
print("all small calculations of Chapter 56 agree with the text")
```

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

*Added in December 2026.* Read as abstracts, summaries and search extracts: Jumper et al., "Highly accurate protein structure prediction with AlphaFold" (Nature 2021); Abramson et al., [AlphaFold 3](https://www.nature.com/articles/s41586-024-07487-w) (Nature 2024); Watson et al., "De novo design of protein structure and function with RFdiffusion" (Nature 2023); Merchant et al., [Scaling deep learning for materials discovery](https://www.nature.com/articles/s41586-023-06735-9) (Nature 2023); Cheetham and Seshadri, "Artificial intelligence driving materials discovery? Perspective on the article: Scaling deep learning for materials discovery" (Chemistry of Materials 2024); Szymanski et al., "An autonomous laboratory for the accelerated synthesis of novel materials" (Nature 2023), and its author correction; Leeman et al., "Challenges in high-throughput inorganic materials prediction and autonomous synthesis" (PRX Energy 2024); Romera-Paredes et al., [Mathematical discoveries from program search with large language models](https://www.nature.com/articles/s41586-023-06924-6) (Nature 2023); [AlphaEvolve white paper](https://arxiv.org/abs/2506.13131) (2025); Dumas, Pernet and Sedoglavic, [rational 48-multiplication algorithm for 4x4 matrices](https://arxiv.org/abs/2506.13242) (2025).
