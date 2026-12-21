# State estimation, SLAM and visual–inertial odometry

A phone's gyroscope can tell that the phone turned between two images. It reports the turn quickly, but a small bias accumulates over time. An image can help correct that drift when it shows a familiar object. It also arrives later, and the estimator must apply it at the time the image was taken. These two observations illustrate the problems covered here. We have to decide what each sensor tells us, when it applies and how much to trust it.

**Odometry** estimates how the device moves over time. **Visual–inertial odometry** combines camera observations with an inertial measurement unit (IMU), whose gyroscopes report angular velocity and whose accelerometers measure specific force. **Simultaneous localisation and mapping**, or SLAM, also maintains a map and can use observations of places revisited to correct the trajectory. The starting point in both cases is a filter that combines a prediction with a new measurement. We build that filter before introducing rotations, sensor calibration and the batch optimization problems that larger systems solve.

```python
import math
import numpy as np
rng = np.random.default_rng(155)
```

## Estimation as inference over a hidden state

A **state** $x_t$ holds the quantities we want at time $t$, such as position, velocity, orientation or sensor bias. An input $u_t$, such as an IMU reading, helps predict the new state from the old one. Write this as $x_t=f(x_{t-1},u_t)+w_t$, where $w_t$ models uncertainty in the transition. A measurement $z_t=h(x_t)+v_t$ reports some consequence of the state, with measurement error $v_t$. A GPS receiver might report position directly, while a camera might report where a feature lands in pixels.

The **Bayes filter** keeps a probability distribution over the state. Suppose the previous distribution is $p(x_{t-1}\mid z_{1:t-1},u_{1:t-1})$. To predict the current distribution, take every possible previous state, propagate it through its conditional motion distribution, and average those possibilities against the previous probabilities:

```math
p(x_t\mid z_{1:t-1},u_{1:t}) =
\int p(x_t\mid x_{t-1},u_t)\,
     p(x_{t-1}\mid z_{1:t-1},u_{1:t-1})\,dx_{t-1}.
```

Here we treat the controls as given, assume that the current state depends on the past through the previous state and current input, and assume each measurement's noise is conditionally independent of past data given its state. When $z_t$ arrives, multiply the predicted density by $p(z_t\mid x_t)$ and divide by its integral over $x_t$. The multiplier favours states that could reasonably have produced the new measurement. The divisor makes the probabilities sum to one. The Kalman filter computes this update exactly under a particular model. Other filters approximate it when the distributions or transformations make the integral hard to evaluate.

### The Kalman filter

The Kalman filter starts from a Gaussian state with mean $\hat x$ and covariance $P$. The **covariance** describes uncertainty along each state coordinate and how errors in different coordinates vary together. The matrices $F$ and $H$ specify linear motion and measurement models. Let the independent, zero-mean motion and measurement errors have covariances $Q$ and $R$. For this derivation the motion is $x_t=Fx_{t-1}+w_t$ and the measurement is $z_t=Hx_t+v_t$. A known motion input can also be added to the predicted mean.

The motion model sends the previous mean to $\hat x^-=F\hat x$. Here a superscript minus means the prediction before the new measurement. The old uncertainty passes through the same linear map and the new noise contributes its own covariance, giving $P^-=FPF^\top+Q$. The innovation $\nu=z_t-H\hat x^-$ is the measurement minus the predicted measurement. It contains the state prediction error mapped through $H$, plus measurement noise. Those errors are independent, so

```math
S=\mathop{\mathrm{Cov}}\nolimits (\nu)=HP^-H^\top+R.
```

The covariance between the state prediction error $e^-=x_t-\hat x^-$ and the innovation is $P^-H^\top$. For jointly Gaussian errors, subtracting $K\nu$ from $e^-$ with $K=P^-H^\top S^{-1}$ makes the remaining error uncorrelated with $\nu$, since $\mathop{\mathrm{Cov}}\nolimits (e^--K\nu,\nu)=P^-H^\top-KS=0$. Joint normality then makes that remaining error independent of the observation. This is the conditional-mean update $\hat x=\hat x^-+K\nu$.

For the revised covariance, expand the new error as $(I-KH)e^- - Kv_t$ and use independence again. This gives the Joseph form

```math
P=(I-KH)P^-(I-KH)^\top+KRK^\top.
```

In exact arithmetic the expression simplifies to $(I-KH)P^-$ for the optimal gain: the two quadratic terms combine into $KSK^\top$ and one cross term cancels. In code the Joseph form is usually safer because both terms are explicitly positive semidefinite. Compute the gain by solving the corresponding linear system with $S$.

**Consistency** is the property that the filter's reported covariance matches its actual errors. It is tested with the **normalised estimation error squared**, $\mathrm{NEES}=e^\top P^{-1}e$ with $e=x-\hat x$, which for a consistent filter follows a chi-square distribution whose mean is the state dimension. In simulation, where the true state is known, averaging NEES over Monte Carlo runs is the standard check; on real data, where it is not, the normalised innovation squared $\nu^\top S^{-1}\nu$ plays the same role. The laboratory runs a constant-velocity filter on a two-dimensional state: with the correct measurement noise the mean NEES is 1.92 (expected 2); if the filter assumes measurements are ten times more precise than they are, the mean NEES is 11.96, an overconfident filter whose covariance understates its errors, which in a real system causes it to reject good measurements and diverge; if it assumes them ten times noisier, NEES is 1.03, a conservative filter that wastes information.

```python
def run_kf(R_true, R_model, q=0.05, steps=300, runs=200, dt=0.1):
    F_ = np.array([[1, dt], [0, 1]]); H = np.array([[1.0, 0]])
    Q = q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
    nees = []
    for _ in range(runs):
        x = np.zeros(2); xh = np.zeros(2); P = np.eye(2)
        for _ in range(steps):
            x = F_ @ x + rng.multivariate_normal(np.zeros(2), Q)
            z = H @ x + rng.normal(0, math.sqrt(R_true))
            xh = F_ @ xh; P = F_ @ P @ F_.T + Q
            S = H @ P @ H.T + R_model; K = P @ H.T / S
            xh = xh + (K * (z - H @ xh)).ravel(); P = (np.eye(2) - K @ H) @ P
        e = x - xh; nees.append(e @ np.linalg.solve(P, e))
    return np.mean(nees)
print("NEES (expect 2): correct R %.2f; R underestimated 10x %.2f; R overestimated 10x %.2f"
      % (run_kf(1.0, 1.0), run_kf(1.0, 0.1), run_kf(1.0, 10.0)))
```

### The Kalman update as least squares, and its other forms

The Kalman update is also the solution of a least-squares problem, and this view connects filtering to the optimisation-based estimators later in the chapter. With prior $x\sim\mathcal N(\hat x^-,P^-)$ and measurement $z=Hx+v$, $v\sim\mathcal N(0,R)$, the posterior density is proportional to $\exp(-\tfrac12 J(x))$ with

```math
J(x)=(x-\hat x^-)^\top(P^-)^{-1}(x-\hat x^-)+(z-Hx)^\top R^{-1}(z-Hx).
```

Setting the gradient to zero gives the normal equations $\big((P^-)^{-1}+H^\top R^{-1}H\big)\hat x=(P^-)^{-1}\hat x^-+H^\top R^{-1}z$, and the posterior covariance is the inverse Hessian of $J(x)/2$, $P=\big((P^-)^{-1}+H^\top R^{-1}H\big)^{-1}$. The matrix inversion lemma, $(A+UCV)^{-1}=A^{-1}-A^{-1}U(C^{-1}+VA^{-1}U)^{-1}VA^{-1}$, turns this into $P=P^--P^-H^\top S^{-1}HP^-=(I-KH)P^-$ with $K=P^-H^\top S^{-1}$, the covariance-form update given above. Three consequences follow. First, for a nonlinear $h$ the EKF update is one Gauss–Newton step on $J$ from the prior mean; the **iterated EKF** keeps iterating Gauss–Newton on the same cost, relinearising $h$ at the new estimate (Bell and Cathey, 1993), and seeks a local maximum of the posterior density under the Gaussian prior. Second, the **information form** stores $\Lambda=P^{-1}$ and $\eta=\Lambda\hat x$; an update adds $H^\top R^{-1}H$ and $H^\top R^{-1}z$, which is cheap when the state is large and each measurement touches few variables, while prediction becomes expensive because it requires inverting. Factor graphs are the batch version of the information form. Third, **square-root** filters propagate a factor $L$ with $P=LL^\top$ (or $\Lambda=L^\top L$) through orthogonal QR updates; the condition number of $L$ is the square root of that of $P$, so they lose half as many digits, which matters in single precision on embedded processors and for states mixing metres with micro-radians per second.

**Tuning $Q$ and $R$** is part of the job and interviewers ask how it is done rather than whether. $Q$ is set from the sensor's noise densities (from Allan variance, next section) and inflated for unmodelled effects such as vibration, scale-factor error and discretisation. $R$ comes from the measurement process: for a feature measurement, the pixel noise of the detector or tracker (often 0.5 to 1.5 pixels), inflated for model errors such as rolling shutter. They are then checked on data with the consistency tests below. Since the innovation covariance should equal $S$, a filter can estimate $R$ or $Q$ online by matching the sample covariance of recent innovations to $S$ (covariance matching), and offline the autocovariance least-squares method (Odelson, Rajamani and Rawlings, 2006) solves for $Q$ and $R$ from the innovations' autocorrelations. Adaptive schemes need care: an outlier interpreted as a noise increase makes the filter ignore the next good measurements. Finally, the filter estimates $x_t$ from data up to $t$; the **Rauch–Tung–Striebel smoother** runs a backward pass, $`\hat x_{t\mid T}=\hat x_t+C_t(\hat x_{t+1\mid T}-\hat x^-_{t+1})`$ with $`C_t=P_tF^\top(P^-_{t+1})^{-1}`$, and gives the estimate given all data, which is what offline ground-truth pipelines and calibration use.

## Rotations and poses as Lie groups

Orientations and rigid motions are not vectors: adding two rotation matrices does not give a rotation, and Euler angles have singularities (gimbal lock) and discontinuities. Every modern estimator therefore treats them as elements of matrix **Lie groups**, sets that are smooth manifolds and groups at once, and does its calculus in the tangent space at the identity, the **Lie algebra**, which is a vector space. A candidate in this field is expected to manipulate these objects fluently, to derive Jacobians, and to know which convention a library uses, because convention mismatches are among the most common bugs in estimation code (Solà, Deray and Atchuthan, 2018; Barfoot, 2024, Chapters 7–8).

**The rotation group.** $SO(3)=\lbrace R\in\mathbb R^{3\times3}:R^\top R=I,\ \det R=1\rbrace$ has three degrees of freedom. Its Lie algebra consists of skew-symmetric matrices $`[\phi]_\times`$, written with the **hat** operator from a vector $\phi\in\mathbb R^3$; the **vee** operator is its inverse. The exponential map is Rodrigues' formula: with $\theta=\lVert\phi\rVert$,

```math
\exp([\phi]_\times)=I+\frac{\sin\theta}{\theta}[\phi]_\times+\frac{1-\cos\theta}{\theta^2}[\phi]_\times^2,
```

a rotation by angle $\theta$ about the axis $\phi/\theta$. Its inverse, the logarithm, is $\theta=\arccos\big((\mathrm{tr}R-1)/2\big)$ and $\phi=\frac{\theta}{2\sin\theta}(R-R^\top)^\vee$. Both formulas need care numerically: near $\theta=0$ the coefficients are replaced by their Taylor series ($1-\theta^2/6$ and so on), and near $\theta=\pi$ the factor $1/\sin\theta$ blows up while $R-R^\top$ vanishes, so the axis is recovered from the symmetric part of $R$, as derived below. The implementation uses $`\mathop{\mathrm{atan2}}\nolimits`$ of the sine magnitude and the cosine from the trace to recover the principal angle. Quaternions represent the same group with four numbers and a double cover ($q$ and $-q$ are the same rotation); they are cheap to compose and renormalise and are the usual storage format, while rotation matrices are convenient for derivations.

**Perturbations and Jacobians.** An estimator represents uncertainty in orientation by a small vector $\delta\theta$ in the tangent space, and the convention must be fixed. A **right** (local, body-frame) perturbation is $`R=\hat R\exp([\delta\theta]_\times)`$; a **left** (global, world-frame) perturbation is $`R=\exp([\delta\theta]_\times)\hat R`$. The two are related by the **adjoint**: $`\hat R\exp([\delta\theta]_\times)=\exp([\hat R\delta\theta]_\times)\hat R`$, because $`R[\phi]_\times R^\top=[R\phi]_\times`$, so a covariance in one convention is $\Sigma_\text{left}=\hat R\thinspace\Sigma_\text{right}\hat R^\top$ in the other. The exponential map does not turn sums into products, $\exp(\phi+\delta\phi)\neq\exp(\phi)\exp(\delta\phi)$; to first order,

```math
\exp([\phi+\delta\phi]_\times)\approx\exp([\phi]_\times)\exp([J_r(\phi)\delta\phi]_\times),\qquad
J_r(\phi)=I-\frac{1-\cos\theta}{\theta^2}[\phi]_\times+\frac{\theta-\sin\theta}{\theta^3}[\phi]_\times^2,
```

where $J_r$ is the **right Jacobian** of $SO(3)$, and the left Jacobian is $J_l(\phi)=J_r(-\phi)$. Its inverse has the closed form $`J_r^{-1}(\phi)=I+\tfrac12[\phi]_\times+\big(\tfrac1{\theta^2}-\tfrac{1+\cos\theta}{2\theta\sin\theta}\big)[\phi]_\times^2`$. These Jacobians appear whenever an estimator differentiates through an exponential or a logarithm: in IMU preintegration, in residuals of the form $\log(R_1^\top R_2)$, and in the covariance of composed poses. A useful identity, used below for the invariant filter, is $`J_l(\phi)[\phi]_\times=\exp([\phi]_\times)-I`$, which follows from the series $`J_l=\sum_{n\ge0}[\phi]_\times^n/(n+1)!`$.

**Rigid motions.** $SE(3)$ contains the $4\times4$ matrices $`T=\begin{bmatrix}R&t\cr 0&1\end{bmatrix}`$, with Lie algebra vectors $\xi=(\rho,\phi)$ and exponential $`\exp(\xi^\wedge)=\begin{bmatrix}\exp([\phi]_\times)&J_l(\phi)\rho\cr 0&1\end{bmatrix}`$; the translation part is not $\rho$ but $J_l(\phi)\rho$, because the motion is a screw. Its adjoint is the $6\times6$ matrix $`\mathrm{Ad}_T=\begin{bmatrix}R&[t]_\times R\cr 0&R\end{bmatrix}`$ (in the $(\rho,\phi)$ ordering), which moves perturbations between frames. For inertial navigation, the group $SE_2(3)$ of "extended poses" $(R,v,p)$ embedded in $5\times5$ matrices has exponential $`(\exp([\phi]_\times),J_l(\phi)\rho_v,J_l(\phi)\rho_p)`$; it is the natural state space of the invariant filter below. Many systems use the simpler product $SO(3)\times\mathbb R^3$, perturbing rotation on the group and translation additively, which is legitimate as long as the convention is used consistently everywhere.

**The reprojection Jacobian.** The most frequently asked derivation in this field is the Jacobian of a reprojection residual with respect to the camera pose. Let the camera-to-world pose be $(R,t)$, so a world point $p_w$ has camera coordinates $p_c=R^\top(p_w-t)=(X,Y,Z)$, and let the residual be $r=z-\pi(p_c)$ with $\pi(p_c)=(f_xX/Z+c_x,\ f_yY/Z+c_y)$. Perturb the pose on the right, $`R\leftarrow R\exp([\delta\theta]_\times)`$ and $t\leftarrow t+R\thinspace\delta\rho$ (the first-order form of $`T\exp(\xi^\wedge)`$). Then

```math
p_c'=\exp(-[\delta\theta]_\times)R^\top(p_w-t-R\delta\rho)\approx(I-[\delta\theta]_\times)(p_c-\delta\rho)\approx p_c-\delta\rho+[p_c]_\times\delta\theta,
```

using $`-[\delta\theta]_\times p_c=[p_c]_\times\delta\theta`$. Hence $`\partial p_c/\partial(\delta\rho,\delta\theta)=\begin{bmatrix}-I&[p_c]_\times\end{bmatrix}`$, and by the chain rule

```math
\frac{\partial r}{\partial(\delta\rho,\delta\theta)}=-\begin{bmatrix}f_x/Z&0&-f_xX/Z^2\\0&f_y/Z&-f_yY/Z^2\end{bmatrix}\begin{bmatrix}-I&[p_c]_\times\end{bmatrix},\qquad
\frac{\partial r}{\partial p_w}=-\begin{bmatrix}f_x/Z&0&-f_xX/Z^2\\0&f_y/Z&-f_yY/Z^2\end{bmatrix}R^\top .
```

A world-to-camera parameterisation, or a left perturbation, changes the signs and the frame in which $`[\cdot]_\times`$ is evaluated; the answer is right only together with its convention.

The laboratory implements these maps and checks them numerically, which is how such code is tested in practice: over 200 random rotations with angles up to 3.1 radians, $\log(\exp(\phi))$ returns $\phi$ to $10^{-13}$, the Jacobian identity holds to first order, $J_r^{-1}J_r=I$ to machine precision, and the logarithm stays accurate at an angle $10^{-7}$ short of $\pi$. The analytic reprojection Jacobian agrees with finite differences to a relative error of $2\times10^{-7}$. Finally, a Gauss–Newton pose solver (perspective-$`n`$-point) is run twice from the same initial guess: once with the update applied in the same right-perturbation convention as the Jacobian, and once with the Jacobian derived for right perturbations but the update applied on the left. The consistent solver reaches the noise floor (an RMS reprojection error of 0.72 pixels) in four iterations; the mismatched one takes two to three more, because each step is rotated by the adjoint. The mismatch does not prevent convergence here because the pose was close, which is precisely why such bugs survive testing: the optimiser still converges, and the visible symptoms are slower convergence and, more dangerously, a covariance expressed in the wrong frame.

```python
def hat(w): return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
def vee(W): return np.array([W[2, 1], W[0, 2], W[1, 0]])
def so3_exp(w):
    th = np.linalg.norm(w); W = hat(w)
    if th < 1e-8: return np.eye(3) + W + W @ W / 2
    return np.eye(3) + math.sin(th) / th * W + (1 - math.cos(th)) / th ** 2 * W @ W
def so3_log(R):
    cosine = np.clip((np.trace(R) - 1) / 2, -1, 1)
    skew_axis = vee(R - R.T) / 2
    sine = np.linalg.norm(skew_axis)
    angle = math.atan2(sine, cosine)
    if angle < 1e-8:
        return skew_axis
    if math.pi - angle < 1e-6:
        axis_outer = ((R + R.T) / 2 - cosine * np.eye(3)) / (1 - cosine)
        index = np.argmax(np.diag(axis_outer))
        axis = axis_outer[:, index]
        axis = axis / np.linalg.norm(axis)
        if axis @ skew_axis < 0:
            axis = -axis
        return angle * axis
    return (angle / sine) * skew_axis

test_axis = np.array([1.0, -2.0, 3.0]) / math.sqrt(14)
for test_offset in (0.0, 1e-9, 1e-7, 9e-7, 1.1e-6):
    test_R = so3_exp((math.pi - test_offset) * test_axis)
    assert np.allclose(so3_exp(so3_log(test_R)), test_R, atol=1e-9, rtol=0.0)

def Jr(w):
    th = np.linalg.norm(w); W = hat(w)
    if th < 1e-8: return np.eye(3) - W / 2
    return np.eye(3) - (1 - math.cos(th)) / th ** 2 * W + (th - math.sin(th)) / th ** 3 * W @ W
def Jr_inv(w):
    th = np.linalg.norm(w); W = hat(w)
    if th < 1e-8: return np.eye(3) + W / 2
    return np.eye(3) + W / 2 + (1 / th ** 2 - (1 + math.cos(th)) / (2 * th * math.sin(th))) * W @ W
def Jl(w): return Jr(-w)
rl = np.random.default_rng(1551)
worst = dict(exp_log=0.0, jacobian=0.0, jr_inverse=0.0, adjoint=0.0)
for _ in range(200):
    w = rl.normal(size=3); w *= rl.uniform(0.01, 3.1) / np.linalg.norm(w); d = rl.normal(size=3) * 1e-6
    worst['exp_log'] = max(worst['exp_log'], np.abs(so3_log(so3_exp(w)) - w).max())
    worst['jacobian'] = max(worst['jacobian'], np.abs(so3_exp(w + d) - so3_exp(w) @ so3_exp(Jr(w) @ d)).max() / 1e-6)
    worst['jr_inverse'] = max(worst['jr_inverse'], np.abs(Jr_inv(w) @ Jr(w) - np.eye(3)).max())
    Rr = so3_exp(rl.normal(size=3)); worst['adjoint'] = max(worst['adjoint'], np.abs(Rr @ so3_exp(w) @ Rr.T - so3_exp(Rr @ w)).max())
print({k: '%.1e' % v for k, v in worst.items()}, "(the Jacobian entry is a first-order residual divided by the step)")
w = np.array([1.0, 2, 2]) / 3 * (math.pi - 1e-7)
print("log near pi: error %.1e" % np.abs(so3_log(so3_exp(w)) - w).max())
fxp = fyp = 500.0; cxp, cyp = 320.0, 240.0
def project_cw(R, t, pw):                         # (R, t) is the camera-to-world pose
    pc = R.T @ (pw - t); return np.array([fxp * pc[0] / pc[2] + cxp, fyp * pc[1] / pc[2] + cyp]), pc
def retract_right(R, t, xi): return R @ so3_exp(xi[3:]), t + R @ xi[:3]
def reproj_jac(R, t, pw):                         # d(projection)/d(drho, dtheta) for a right perturbation
    _, pc = project_cw(R, t, pw); X, Y, Z = pc
    Jpi = np.array([[fxp / Z, 0, -fxp * X / Z ** 2], [0, fyp / Z, -fyp * Y / Z ** 2]])
    return Jpi @ np.hstack([-np.eye(3), hat(pc)])
R0, t0, pw0 = so3_exp(np.array([0.1, -0.2, 0.3])), np.array([0.5, -0.2, -3.0]), np.array([0.3, 0.4, 2.0])
Jn = np.zeros((2, 6)); u0 = project_cw(R0, t0, pw0)[0]
for k in range(6):
    e = np.zeros(6); e[k] = 1e-6; Jn[:, k] = (project_cw(*retract_right(R0, t0, e), pw0)[0] - u0) / 1e-6
print("reprojection Jacobian vs finite differences: relative error %.1e" % (np.abs(Jn - reproj_jac(R0, t0, pw0)).max() / np.abs(Jn).max()))
pts_pnp = rl.uniform([-2, -2, 4], [2, 2, 8], (40, 3))
R_true, t_true = so3_exp(np.array([0.05, -0.1, 0.2])), np.array([0.2, 0.1, -0.5])
obs_pnp = np.array([project_cw(R_true, t_true, p)[0] for p in pts_pnp]) + rl.normal(0, 0.5, (40, 2))
def gauss_newton_pnp(update, iters=15):
    R, t = so3_exp(np.array([0.3, 0.2, -0.3])), np.array([0.6, -0.4, 0.4]); hist = []
    for _ in range(iters):
        Hn = np.zeros((6, 6)); b = np.zeros(6); cost = 0.0
        for p, z in zip(pts_pnp, obs_pnp):
            u, _ = project_cw(R, t, p); r = z - u; J = -reproj_jac(R, t, p)
            Hn += J.T @ J; b += J.T @ r; cost += r @ r
        hist.append(math.sqrt(cost / len(pts_pnp))); R, t = update(R, t, np.linalg.solve(Hn, -b))
    return hist
print("RMS reprojection error per iteration, consistent convention:", np.round(gauss_newton_pnp(retract_right)[:8], 2))
print("RMS reprojection error per iteration, left update:          ",
      np.round(gauss_newton_pnp(lambda R, t, xi: (so3_exp(xi[3:]) @ R, t + xi[:3]))[:8], 2))
```

### The extended and error-state Kalman filters

With nonlinear $f$ and $h$, the **extended Kalman filter** (EKF) linearises them at the current estimate, using Jacobians $F=\partial f/\partial x$ and $H=\partial h/\partial x$ in the covariance equations while propagating the mean through the nonlinear functions. Linearisation error is the EKF's weakness: when the estimate is far from the truth or the function strongly curved, the Jacobian is wrong and the filter can become inconsistent. The **unscented Kalman filter** propagates a small set of sigma points through the nonlinearity instead, and **iterated** EKFs relinearise the update several times; both are developed below.

Orientation does not live in a vector space, so filters for robots and headsets use the **error-state** (or multiplicative) formulation: the nominal state holds the orientation as a rotation matrix or quaternion, and the filter estimates a small three-dimensional error $\delta\theta$ with $`R=\hat R\exp([\delta\theta]_\times)`$, resetting the error to zero after each update. This keeps the covariance three-dimensional and the error small enough for linearisation to be accurate. The Lie-group tools of the previous section make this systematic, and the next section derives the full filter.

### Inertial navigation and why IMUs drift

An IMU measures angular velocity (gyroscope) and specific force (accelerometer: acceleration minus gravity) in its own frame, at hundreds of hertz, corrupted by noise and slowly varying **biases**. Integrating them gives orientation, velocity and position, but errors grow quickly. A constant accelerometer bias $b_a$ produces a position error $\tfrac12b_at^2$; a gyroscope bias $b_g$ tilts the estimated orientation by $b_gt$, which projects gravity into the horizontal plane and produces a position error of about $\tfrac16gb_gt^3$. In the laboratory, a 0.02 m/s² accelerometer bias produces 36 m of drift after a minute, and a gyroscope bias of 0.01 degrees per second (typical of consumer-grade sensors) produces 62 m, both matching the formulas. This is why IMUs alone cannot navigate for long and why estimating biases online, using cameras or other sensors to observe them, is central to visual–inertial systems. IMU noise is characterised by **Allan variance** analysis of a stationary recording, which separates white noise (angle or velocity random walk) from bias instability and bias random walk; these parameters set the process noise $Q$.

```python
g, ba, bg = 9.81, 0.02, math.radians(0.01)            # 0.02 m/s^2 accel bias, 0.01 deg/s gyro bias
dt = 0.005; t_end = 60.0; n = int(t_end / dt)
pa = va = 0.0; pg = vg = 0.0; tilt = 0.0
for _ in range(n):
    va += ba * dt; pa += va * dt
    tilt += bg * dt; vg += g * math.sin(tilt) * dt; pg += vg * dt
print("after 60 s: accel-bias drift %.1f m (formula %.1f), gyro-bias drift %.2f m (formula %.2f)"
      % (pa, 0.5 * ba * t_end ** 2, pg, g * bg * t_end ** 3 / 6))
```

**From a datasheet to $Q$.** Allan variance $\sigma^2(\tau)$ is half the mean squared difference between consecutive averages of the signal over windows of length $\tau$. On a log–log plot of **Allan deviation** $\sigma(\tau)$, the square root of the Allan variance, white rate noise gives a slope of $-\tfrac12$, and its value at $\tau=1$ s is the noise density $\sigma_g$ (gyroscope, rad/s/$`\sqrt{\text{Hz}}`$, often quoted as angle random walk in deg/$`\sqrt{\text{h}}`$, where 1 deg/$`\sqrt{\text{h}}`$ $=2.9\times10^{-4}$ rad/s/$`\sqrt{\text{Hz}}`$) or $\sigma_a$ (accelerometer, m/s²/$`\sqrt{\text{Hz}}`$, or velocity random walk). A slope of $+\tfrac12$ is the bias random walk, with density $\sigma_{bg}$ or $\sigma_{ba}$, and the flat minimum between them is the bias instability, which is not a Markov process and is approximated by the random walk. Two conversions are needed and often confused. A discrete IMU sample at period $\Delta t$ has white-noise standard deviation $\sigma_g/\sqrt{\Delta t}$; over one step, the angle error variance it adds is $(\sigma_g/\sqrt{\Delta t})^2\Delta t^2=\sigma_g^2\Delta t$, so the discrete process noise is the density squared times the step, whatever the sampling rate. A bias random walk adds $\sigma_{bg}^2\Delta t$ to the bias variance per step. Datasheet values are measured on a still sensor at constant temperature, so filters inflate them, typically by factors of 2 to 10, to cover vibration, temperature changes and scale-factor errors.

### Why the rotation logarithm changes near a half turn

For a rotation of angle $\theta$ about a unit axis $a$, the skew part of its matrix gives $\sin\theta\thinspace a$. At $\theta=\pi$, this is zero even though the rotation is far from the identity. Near a half turn, dividing it by $\sin\theta$ amplifies small errors. The symmetric part still carries the axis. Rodrigues' formula gives $(R+R^\top)/2=\cos\theta\thinspace I+(1-\cos\theta)aa^\top$. Subtract the known identity term and divide by $1-\cos\theta$ to recover the outer product $aa^\top$. Its longest column is a nonzero multiple of the axis. Normalize that column, and use the sign of the skew part to choose the direction when it can distinguish the two signs. Exactly at $\pi$, either sign yields the same rotation, so check the round trip in matrix space rather than requiring identical axis vectors.

### Apply a late camera measurement at its capture time

A device rotates in a plane. At time zero its estimated heading is zero and its heading error variance is $0.04$ $\text{rad}^2$. The gyro reports a constant $0.2$ rad/s and the estimator adds $0.01$ $\text{rad}^2$ of process variance per second. A camera measurement of $0.10$ rad with variance $0.007$ $\text{rad}^2$ was captured at 0.3 s. It reaches the estimator at 0.5 s. Assume the angle remains in a single unwrapped local coordinate, the gyro rate is used as a known input, and the camera noise is independent. Find the corrected heading at 0.5 s.

**Worked answer.** At capture time the gyro prediction is $0.2(0.3)=0.06$ rad. Its variance is $0.04+0.01(0.3)=0.043$ $\text{rad}^2$. The innovation is $0.10-0.06=0.04$ rad, and $H=1$ because the camera observes heading directly in this model. The scalar gain is $0.043/(0.043+0.007)=0.86$. Correct the heading at 0.3 s to $0.06+0.86(0.04)=0.0944$ rad and its variance to $(1-0.86)0.043=0.00602$ $\text{rad}^2$. Propagating the remaining 0.2 s gives $0.0944+0.2(0.2)=0.1344$ rad and variance $0.00602+0.01(0.2)=0.00802$ $\text{rad}^2$.

Applying the measurement at arrival instead would compare it with a prediction of $0.10$ rad. The resulting innovation would be zero, so the estimate would miss the correction even as the filter shrinks its uncertainty. A system can address delays by retaining recent states and inputs long enough to make the correction and replay later updates. In this example the direct heading measurement makes heading observable. A real device with only relative landmarks may have no absolute heading reference and cannot claim this kind of correction without additional information.

```python
prediction = 0.2 * 0.3
predicted_variance = 0.04 + 0.01 * 0.3
gain = predicted_variance / (predicted_variance + 0.007)
corrected = prediction + gain * (0.10 - prediction)
variance = (1 - gain) * predicted_variance
remaining_time = 0.5 - 0.3
assert math.isclose(corrected + 0.2 * remaining_time, 0.1344)
assert math.isclose(variance + 0.01 * remaining_time, 0.00802)
assert math.isclose(0.10 - 0.2 * 0.5, 0.0, abs_tol=1e-12)
```

## The error-state Kalman filter for inertial navigation

The workhorse of visual–inertial, lidar–inertial and GNSS–inertial systems is the **error-state** (indirect) EKF driven by the IMU. Its structure is the answer to a standard interview question, "write down the error dynamics of an IMU filter", and its details are where implementations go wrong.

**States.** The **nominal state** is $\hat x=(\hat p,\hat v,\hat R,\hat b_a,\hat b_g)$: position and velocity in the world frame, the body-to-world rotation, and the two biases. It is propagated by integrating the IMU without noise. The **error state** is the 15-vector $\delta x=(\delta p,\delta v,\delta\theta,\delta b_a,\delta b_g)$ with $p=\hat p+\delta p$, $v=\hat v+\delta v$, $`R=\hat R\exp([\delta\theta]_\times)`$ (a right, body-frame perturbation) and additive biases. The filter's mean of $\delta x$ is zero after every reset, and its covariance $P$ is $15\times15$. Working with the error has three advantages: the attitude error is a minimal three-vector away from singularities, it stays small so linearisation is accurate, and its dynamics are slow, so updates can arrive at a lower rate than the IMU.

**Kinematics.** The gyroscope measures $\omega_m=\omega+b_g+n_g$ and the accelerometer the specific force $f_m=R^\top(a-g)+b_a+n_a$, with $g=(0,0,-9.81)$ m/s² in a z-up world frame. The true kinematics are $\dot p=v$, $\dot v=R(f_m-b_a-n_a)+g$, $`\dot R=R[\omega_m-b_g-n_g]_\times`$, and the biases are random walks. The nominal state uses the same equations with the estimated biases and no noise.

**Error dynamics.** Subtract nominal from true dynamics and keep first-order terms. Position is trivial: $\dot{\delta p}=\delta v$. For velocity, write $\hat f=f_m-\hat b_a$, so the true specific force is $\hat f-\delta b_a-n_a$, and expand $`R=\hat R(I+[\delta\theta]_\times)`$:

```math
\dot v=\hat R(I+[\delta\theta]_\times)(\hat f-\delta b_a-n_a)+g\quad\Rightarrow\quad
\dot{\delta v}=-\hat R[\hat f]_\times\delta\theta-\hat R\thinspace \delta b_a-\hat R\thinspace n_a,
```

using $`[\delta\theta]_\times\hat f=-[\hat f]_\times\delta\theta`$ and dropping the product of small terms. For attitude, with $\hat\omega=\omega_m-\hat b_g$, differentiate $`R=\hat R\exp([\delta\theta]_\times)`$: $`\dot R=\hat R[\hat\omega]_\times\exp([\delta\theta]_\times)+\hat R\exp([\delta\theta]_\times)[\dot{\delta\theta}]_\times`$ to first order, and this must equal $`\hat R\exp([\delta\theta]_\times)[\hat\omega-\delta b_g-n_g]_\times`$. Multiplying by $`\exp(-[\delta\theta]_\times)\hat R^\top`$ and using $`\exp(-[\delta\theta]_\times)[\hat\omega]_\times\exp([\delta\theta]_\times)\approx[\hat\omega]_\times-[[\delta\theta]_\times\hat\omega]_\times`$ gives

```math
\dot{\delta\theta}=-[\hat\omega]_\times\delta\theta-\delta b_g-n_g,\qquad \dot{\delta b_a}=n_{ba},\qquad\dot{\delta b_g}=n_{bg}.
```

Collecting terms, $\dot{\delta x}=F\delta x+Gn$ with

```math
F=\begin{bmatrix}0&I&0&0&0\\0&0&-\hat R[\hat f]_\times&-\hat R&0\\0&0&-[\hat\omega]_\times&0&-I\\0&0&0&0&0\\0&0&0&0&0\end{bmatrix}.
```

Each block has a meaning worth stating in an interview: an attitude error rotates the measured specific force, which near hover is dominated by gravity, so tilt errors leak $g\thinspace\delta\theta$ into horizontal acceleration (the coupling that makes roll and pitch observable); accelerometer bias enters velocity rotated into the world frame; gyroscope bias enters the attitude error directly.

**Discretisation.** Over an IMU period, the transition matrix is $\Phi=\exp(F\Delta t)\approx I+F\Delta t+\tfrac12F^2\Delta t^2$, and the discrete process noise is $Q_d=\int_0^{\Delta t}\Phi(\tau)GQ_cG^\top\Phi(\tau)^\top d\tau$, computed exactly by Van Loan's method (the matrix exponential of $`\begin{bmatrix}-F&GQ_cG^\top\cr 0&F^\top\end{bmatrix}\Delta t`$) or, at IMU rates, approximated by $GQ_cG^\top\Delta t$ with $Q_c=\mathrm{diag}(\sigma_a^2I,\sigma_g^2I,\sigma_{ba}^2I,\sigma_{bg}^2I)$. The first-order approximation is accurate at hundreds of hertz; it is not at the 20 to 50 Hz used by some low-power designs, where the omitted terms make the filter overconfident in attitude.

**Update, injection and reset.** A measurement $z=h(x)+\nu$ is linearised with respect to the error state, $H=\partial h/\partial\delta x$ evaluated at the nominal state, which for most sensors means the chain rule through $`R=\hat R\exp([\delta\theta]_\times)`$ as in the reprojection Jacobian above. After the standard update gives $\delta\hat x$, it is **injected** into the nominal state ($\hat p\leftarrow\hat p+\delta\hat p$, $`\hat R\leftarrow\hat R\exp([\delta\hat\theta]_\times)`$, and so on), and the error is **reset** to zero. Strictly, the reset changes the reference of the attitude error, so the covariance should be transformed by the reset Jacobian $`G_r=\mathrm{blkdiag}(I,I,I-[\tfrac12\delta\hat\theta]_\times,I,I)`$, $P\leftarrow G_rPG_r^\top$ (Solà, 2017). Its effect is second order in the correction and is negligible when corrections are small; it matters after large corrections, for example at initialisation or after a loop closure.

The laboratory runs this filter on a simulated minute of three-dimensional motion with a 100 Hz IMU (white noise densities $2\times10^{-3}$ rad/s/$`\sqrt{\text{Hz}}`$ and $2\times10^{-2}$ m/s²/$`\sqrt{\text{Hz}}`$, random-walk biases) and 10 Hz position fixes with 5 cm noise, as from motion capture or RTK GNSS, over 30 Monte Carlo runs. The mean NEES of the 15-dimensional error is 14.2 (expected 15; with 30 runs and 12 evaluation times this is within sampling error, slightly on the conservative side), so the filter is consistent. The bias estimates converge: the gyroscope bias error falls from 3.8 to 0.6 milli-radians per second between 5 and 60 seconds, and the accelerometer bias error from 0.031 to 0.007 m/s². Yaw is estimated to a fraction of a degree although only positions are measured, because the motion accelerates in changing directions, which makes the full attitude observable through the $`-\hat R[\hat f]_\times`$ coupling. The reset Jacobian changes nothing visible in this run, as expected with small corrections.

```python
GRAV = np.array([0, 0, -9.81])
sg_d, sa_d, swg_d, swa_d = 2e-3, 2e-2, 2e-5, 4e-4        # noise densities: gyro, accel, gyro-bias walk, accel-bias walk
dt_imu, pos_every, sig_pos = 0.01, 10, 0.05
Qd_imu = np.diag(np.r_[np.zeros(3), np.full(3, sa_d ** 2), np.full(3, sg_d ** 2), np.full(3, swa_d ** 2), np.full(3, swg_d ** 2)]) * dt_imu
def eskf_F(Rh, f_hat, w_hat):
    F = np.zeros((15, 15)); F[0:3, 3:6] = np.eye(3)                     # order: dp, dv, dtheta, dba, dbg
    F[3:6, 6:9] = -Rh @ hat(f_hat); F[3:6, 9:12] = -Rh
    F[6:9, 6:9] = -hat(w_hat); F[6:9, 12:15] = -np.eye(3)
    return F
def run_eskf(seed, reset_jacobian=True, T_end=60.0):
    r = np.random.default_rng(seed)
    bg, ba = r.normal(0, 0.01, 3), r.normal(0, 0.1, 3)
    Rt, vt, pt = np.eye(3), np.zeros(3), np.zeros(3)
    Rh, vh, ph, bgh, bah = so3_exp(r.normal(0, 1e-3, 3)).T, np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)
    P = np.diag(np.r_[np.full(3, 1e-4), np.full(3, 1e-4), np.full(3, 1e-6), np.full(3, 0.1 ** 2), np.full(3, 0.01 ** 2)])
    out = []
    for k in range(int(T_end / dt_imu)):
        t = k * dt_imu
        w = np.array([0.6 * math.sin(0.7 * t), 0.5 * math.cos(0.5 * t), 0.4 * math.sin(0.3 * t + 1)])
        aw = np.array([1.5 * math.sin(0.4 * t), 1.2 * math.cos(0.33 * t), 0.5 * math.sin(0.9 * t)])
        wm = w + bg + r.normal(0, sg_d / math.sqrt(dt_imu), 3)
        fm = Rt.T @ (aw - GRAV) + ba + r.normal(0, sa_d / math.sqrt(dt_imu), 3)
        pt = pt + vt * dt_imu + 0.5 * aw * dt_imu ** 2; vt = vt + aw * dt_imu; Rt = Rt @ so3_exp(w * dt_imu)
        bg = bg + r.normal(0, swg_d * math.sqrt(dt_imu), 3); ba = ba + r.normal(0, swa_d * math.sqrt(dt_imu), 3)
        w_hat, f_hat = wm - bgh, fm - bah; awh = Rh @ f_hat + GRAV          # nominal propagation
        Fd = np.eye(15) + eskf_F(Rh, f_hat, w_hat) * dt_imu
        ph = ph + vh * dt_imu + 0.5 * awh * dt_imu ** 2; vh = vh + awh * dt_imu; Rh = Rh @ so3_exp(w_hat * dt_imu)
        P = Fd @ P @ Fd.T + Qd_imu
        if (k + 1) % pos_every == 0:                                         # position fix
            z = pt + r.normal(0, sig_pos, 3); H = np.zeros((3, 15)); H[:, 0:3] = np.eye(3); Rm_ = sig_pos ** 2 * np.eye(3)
            K = P @ H.T @ np.linalg.inv(H @ P @ H.T + Rm_); dx = K @ (z - ph); IKH = np.eye(15) - K @ H
            P = IKH @ P @ IKH.T + K @ Rm_ @ K.T                              # Joseph form
            ph, vh, Rh = ph + dx[0:3], vh + dx[3:6], Rh @ so3_exp(dx[6:9]); bah, bgh = bah + dx[9:12], bgh + dx[12:15]
            if reset_jacobian:
                G = np.eye(15); G[6:9, 6:9] = np.eye(3) - hat(dx[6:9] / 2); P = G @ P @ G.T
        if (k + 1) % 500 == 0:
            e = np.r_[pt - ph, vt - vh, so3_log(Rh.T @ Rt), ba - bah, bg - bgh]
            out.append((e @ np.linalg.solve(P, e), np.linalg.norm(bg - bgh), np.linalg.norm(ba - bah), math.degrees(abs(e[8]))))
    return np.array(out)
res_eskf = np.array([run_eskf(s) for s in range(30)])
print("ESKF mean NEES over 30 runs: %.1f (expected 15)" % res_eskf[:, :, 0].mean())
print("at 5 s / 60 s: gyro-bias error %.4f / %.4f rad/s, accel-bias error %.3f / %.3f m/s^2, yaw error %.2f / %.2f deg" % (
    *res_eskf[:, [0, 11], 1].mean(0), *res_eskf[:, [0, 11], 2].mean(0), *res_eskf[:, [0, 11], 3].mean(0)))
res_noreset = np.array([run_eskf(s, reset_jacobian=False) for s in range(30)])
print("without the reset Jacobian: mean NEES %.1f" % res_noreset[:, :, 0].mean())
```

### The invariant extended Kalman filter

The EKF's Jacobians depend on the current estimate: $F$ contains $`\hat R[\hat f]_\times`$, and measurement Jacobians contain $\hat R$ and $\hat p$. When the estimate is wrong, so are the Jacobians, and two problems follow: the linearised error dynamics no longer describe the actual error, and the linearised system can acquire information in directions that are unobservable (next section). The **invariant EKF** (Barrau and Bonnabel, 2017) removes the dependence for a large class of systems by choosing the error to match the group structure.

A system on a matrix Lie group with dynamics $\dot X=f_u(X)$ is **group affine** if $f_u(AB)=f_u(A)B+Af_u(B)-Af_u(I)B$ for all $A,B$. Inertial navigation on $SE_2(3)$, with $X=(R,v,p)$ and $`f_u(X)=(R[\omega]_\times,\ Ra+g,\ v)`$, satisfies this. For such systems, the **right-invariant error** $\eta=\hat XX^{-1}$, whose components are $\eta_R=\hat RR^\top$, $\eta_v=\hat v-\eta_Rv$ and $\eta_p=\hat p-\eta_Rp$, evolves independently of the trajectory. For the IMU (bias-free here), direct differentiation gives

```math
\dot\eta_R=\hat R[\omega]_\times R^\top-\hat R[\omega]_\times R^\top=0,\qquad \dot\eta_v=(I-\eta_R)g,\qquad\dot\eta_p=\eta_v .
```

The inputs $\omega$, $a$ and the states have disappeared. Barrau and Bonnabel's **log-linear property** goes further: if $\xi_t$ solves the linear system $\dot\xi=A\xi$ with $A$ the Jacobian of the error dynamics at $\eta=I$, then $\eta_t=\exp(\xi_t)$ holds exactly, for errors of any size. Here $A$ is constant: writing $\xi=(\xi_R,\xi_v,\xi_p)$, $`\dot\xi_v=[g]_\times\xi_R`$ and $\dot\xi_p=\xi_v$. The identity $`J_l(\phi)[\phi]_\times=\exp([\phi]_\times)-I`$ from the previous section shows why: in logarithmic coordinates $\xi_v=J_l^{-1}(\xi_R)\eta_v$, and $`J_l^{-1}(\xi_R)(I-\exp([\xi_R]_\times))g=-[\xi_R]_\times g=[g]_\times\xi_R`$ exactly.

The consequences are practical. Because $A$ and the measurement Jacobians for "group-invariant" observations (for example, a landmark seen in the body frame, or a position fix in the world frame, depending on the choice of left or right error) do not depend on the estimate, the linearised filter has the same unobservable subspace as the true system wherever it is linearised, so it does not acquire spurious information and remains consistent without first-estimate tricks. It also converges from large initial errors where the standard EKF diverges, which matters for initialisation. Biases break the group-affine structure; practical invariant filters for VIO and legged robots (Hartley et al., 2020; Wu et al., 2017) treat them in an "imperfect" invariant form, retaining most of the benefit. The equivariant-filter framework (van Goor, Hamel and Mahony, 2023) generalises the construction to systems with symmetry but without the group-affine property.

The laboratory checks the log-linear property numerically. Five random trajectories with arbitrary rotation rates and specific forces are integrated twice, from the true initial state and from one with a 40-degree attitude error and offset velocity and position. After 10 seconds, the logarithm of the right-invariant error agrees with $\exp(At)\xi_0$ to $10^{-11}$, with the same constant $A$ for every trajectory. The standard EKF's linearised error propagation, evaluated along the estimate as a filter must, mispredicts the position error by 2 percent for a 2-degree initial attitude error, 9 percent at 10 degrees and 35 percent at 40 degrees.

```python
from scipy.linalg import expm
def se23_log(R, v, p):
    phi = so3_log(R); Ji = np.linalg.inv(Jl(phi)); return np.r_[phi, Ji @ v, Ji @ p]
def imu_step(R, v, p, w, a, dt):
    acc = R @ a + GRAV
    return R @ so3_exp(w * dt), v + acc * dt, p + v * dt + 0.5 * acc * dt ** 2
A_inv = np.zeros((9, 9)); A_inv[3:6, 0:3] = hat(GRAV); A_inv[6:9, 3:6] = np.eye(3)   # constant invariant-error Jacobian
ri = np.random.default_rng(1553)
for deg in (2, 10, 40):
    w_inv, w_std = 0.0, 0.0
    for trial in range(5):
        R, v, p = so3_exp(ri.normal(size=3)), ri.normal(size=3), ri.normal(size=3)
        ex = ri.normal(size=3); ex *= math.radians(deg) / np.linalg.norm(ex)
        Rh, vh, ph = so3_exp(ex) @ R, v + 0.1 * ri.normal(size=3), p + 0.1 * ri.normal(size=3)
        xi0 = se23_log(Rh @ R.T, vh - Rh @ R.T @ v, ph - Rh @ R.T @ p)
        e0 = np.r_[so3_log(Rh.T @ R), v - vh, p - ph]                  # standard error (R = Rh exp(dtheta))
        dt, n = 0.005, 2000; Phi = np.eye(9)
        for k in range(n):
            t = k * dt
            w = np.array([math.sin(0.9 * t + trial), 0.7 * math.cos(0.4 * t), 0.5])
            a = np.array([math.cos(t), 0.5 * math.sin(2 * t), 9.81 + 0.3 * math.sin(t)])
            F = np.zeros((9, 9)); F[0:3, 0:3] = -hat(w); F[3:6, 0:3] = -Rh @ hat(a); F[6:9, 3:6] = np.eye(3)
            Phi = (np.eye(9) + F * dt) @ Phi                            # standard Jacobian, evaluated along the estimate
            R, v, p = imu_step(R, v, p, w, a, dt); Rh, vh, ph = imu_step(Rh, vh, ph, w, a, dt)
        eR = Rh @ R.T
        w_inv = max(w_inv, np.abs(se23_log(eR, vh - eR @ v, ph - eR @ p) - expm(A_inv * n * dt) @ xi0).max())
        e_true = np.r_[so3_log(Rh.T @ R), v - vh, p - ph]
        w_std = max(w_std, np.linalg.norm(e_true[6:] - (Phi @ e0)[6:]) / np.linalg.norm(e_true[6:]))
    print("initial attitude error %2d deg: invariant error predicted to %.0e; standard EKF position-error misprediction %.0f%%"
          % (deg, w_inv, 100 * w_std))
```

### Sigma-point filters

The **unscented Kalman filter** (Julier and Uhlmann, 1997) replaces Jacobians by deterministic sampling. For an $n$-dimensional Gaussian, $2n+1$ sigma points $\mathcal X_0=\hat x$ and $`\mathcal X_{\pm i}=\hat x\pm\big(\sqrt{(n+\lambda)P}\big)_i`$ (columns of a matrix square root, usually a Cholesky factor) with weights $W_0=\lambda/(n+\lambda)$ and $W_{\pm i}=1/(2(n+\lambda))$, $\lambda=\alpha^2(n+\kappa)-n$, are passed through the nonlinearity, and the mean and covariance are recomputed from the transformed points. This captures the mean correctly to second order for any nonlinearity, at the cost of $2n+1$ function evaluations, with no derivatives. Two cautions are standard interview material. The weight $W_0$ is negative for small $\alpha$, so the recomputed covariance can lose positive definiteness, and square-root forms are used to prevent it. On manifolds, sigma points must be generated as $`\hat R\exp([\delta\theta_i]_\times)`$ and averaged on the group (iteratively, by averaging logarithms around the current mean), not by averaging rotation matrices or quaternions componentwise. In practice the UKF's advantage over a well-implemented error-state or iterated EKF is often small for VIO, where the dominant nonlinearity is in the measurement and is handled by relinearisation; it is larger for strongly nonlinear, low-rate problems and for systems whose Jacobians are difficult to derive.

## Particle filters and Monte Carlo localisation

Kalman filters represent one Gaussian. When the posterior is multimodal, as in **global localisation** (a robot switched on in a known map without knowing where it is), in symmetric environments, or after a "kidnapping", a Gaussian is the wrong family. The **particle filter** represents the posterior by weighted samples $\lbrace x^{(i)},w^{(i)}\rbrace$. In the bootstrap form, each step samples every particle from the motion model, $x_t^{(i)}\sim p(x_t\mid x_{t-1}^{(i)},u_t)$, multiplies its weight by the measurement likelihood $p(z_t\mid x_t^{(i)})$, and normalises. This is sequential importance sampling with the motion model as proposal. Weights become concentrated over time (**degeneracy**): after a few informative measurements, a few particles carry nearly all the weight. The **effective sample size** $N_\text{eff}=1/\sum_i(w^{(i)})^2$ measures this, and the filter **resamples**, drawing particles in proportion to their weights and resetting the weights to uniform, when $N_\text{eff}$ falls below a threshold such as $N/2$. Resampling too often discards diversity (**sample impoverishment**); never resampling wastes particles.

**Resampling schemes.** Multinomial resampling draws $N$ independent indices. **Systematic** resampling draws one uniform $u\in[0,1/N)$ and takes the points $u+k/N$ through the cumulative weights; it is $O(N)$, and a particle with expected count $Nw$ receives either $\lfloor Nw\rfloor$ or $\lceil Nw\rceil$ copies, so the resampling noise is much lower. The laboratory measures this: for a particle whose expected count is 2.5, multinomial resampling gives a variance of 2.49 in the number of copies (the binomial value), and systematic resampling 0.25 (the minimum possible for a non-integer count).

**Monte Carlo localisation** (Dellaert et al., 1999) is the particle filter for localisation in a known map, the method behind the classic ROS localisation package (AMCL), with likelihood fields or beam models for laser scans. Practical details matter. Weights are computed in log space and normalised after subtracting the maximum, because likelihoods of 360 laser beams underflow. Measurement models are deliberately flattened (raised to a power below one, or with inflated noise), because scan beams are not independent and an exact product makes the filter overconfident. To recover from failure, a small fraction of particles is injected at random poses when the average likelihood drops (augmented MCL), and the number of particles is adapted to the posterior's spread by KLD-sampling (Fox, 2003), from many during global localisation to few during tracking.

The laboratory localises a robot in a 10 m square room from range measurements to five beacons, starting with particles spread uniformly over the room and all headings. With 100 particles, only 17 of 40 runs localise to within half a metre after 80 steps, because no particle starts near the true pose and resampling then concentrates them on a wrong mode; with 300 particles 31 of 40 succeed, and with 2,000 particles all 40 do, with a median error of 0.10 to 0.12 metres. The two resampling schemes give the same success rates here, because failures are caused by the initial coverage of the state space rather than by resampling noise. The particle count needed grows exponentially with the dimension of the space that must be covered, which is why particle filters are used for low-dimensional problems such as planar localisation and not for full VIO states.

```python
beacons = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [3.0, 7.0]])
def mcl(n_particles, resampler, seed, steps=80, sr=0.3, ess_frac=0.5):
    r = np.random.default_rng(seed)
    xt = np.array([2.0, 2.0, 0.3])
    X = np.c_[r.uniform(0, 10, (n_particles, 2)), r.uniform(-math.pi, math.pi, n_particles)]   # global localisation
    logw = np.zeros(n_particles); n_res = 0
    for k in range(steps):
        v, w = 0.5, 0.15
        xt = xt + np.array([v * math.cos(xt[2]), v * math.sin(xt[2]), w]) + r.normal(0, [0.02, 0.02, 0.01])
        xt[:2] = np.clip(xt[:2], 0.5, 9.5)
        vn = v + r.normal(0, 0.05, n_particles); wn = w + r.normal(0, 0.03, n_particles)   # sample the motion model
        X = X + np.c_[vn * np.cos(X[:, 2]), vn * np.sin(X[:, 2]), wn]
        z = np.linalg.norm(beacons - xt[:2], axis=1) + r.normal(0, sr, len(beacons))
        d = np.linalg.norm(X[:, None, :2] - beacons[None], axis=2)
        logw += -0.5 * np.sum((d - z) ** 2, 1) / sr ** 2                    # weights in log space
        wn_ = np.exp(logw - logw.max()); wn_ /= wn_.sum()
        if 1.0 / np.sum(wn_ ** 2) < ess_frac * n_particles:                # resample when the ESS is low
            X = X[resampler(wn_, r)]; logw = np.zeros(n_particles); n_res += 1
    wn_ = np.exp(logw - logw.max()); wn_ /= wn_.sum()
    return np.linalg.norm(wn_ @ X[:, :2] - xt[:2]), n_res
def multinomial(w, r): return r.choice(len(w), len(w), p=w)
def systematic(w, r):
    u = (r.uniform() + np.arange(len(w))) / len(w); return np.minimum(np.searchsorted(np.cumsum(w), u), len(w) - 1)
for n in (100, 300, 2000):
    for name, fn in (("multinomial", multinomial), ("systematic", systematic)):
        res = [mcl(n, fn, s) for s in range(40)]; e = np.array([q[0] for q in res])
        print("%5d particles, %-11s: %2d/40 runs within 0.5 m, median error %.2f m" % (n, name, (e < 0.5).sum(), np.median(e)))
rv = np.random.default_rng(1561); wv = np.full(1000, 1.0); wv[0] = 2.5; wv /= wv.sum()
for name, fn in (("multinomial", multinomial), ("systematic", systematic)):
    c = [np.sum(fn(wv, rv) == 0) for _ in range(2000)]
    print("copies of a particle with expected count %.2f, %-11s: mean %.2f, variance %.2f" % (1000 * wv[0], name, np.mean(c), np.var(c)))
```

**FastSLAM** (Montemerlo et al., 2002) applies Rao–Blackwellisation to SLAM. Given the robot's whole path, landmarks are conditionally independent, so each particle carries a path hypothesis and a small independent EKF per landmark: the particles handle the nonlinear, possibly multimodal path, and closed-form Gaussian updates handle the map. Each particle also carries its own data association, which makes the filter robust to ambiguous associations. Its weakness is the same degeneracy: after a long loop, resampling has eliminated all but a few ancestral paths, so the filter cannot represent the uncertainty of an old trajectory, and its consistency degrades with loop length. Rao–Blackwellised particle filters on occupancy grids (GMapping; Grisetti, Stachniss and Burgard, 2007) use a scan-matched proposal, which needs far fewer particles than the motion model because laser scans are much more informative than odometry.

### An EKF with landmarks

The laboratory implements an EKF that localises a wheeled robot in a plane from noisy odometry and range–bearing observations of four known landmarks. The measurement Jacobian of range $r$ and bearing $\phi$ with respect to the pose $(x,y,\theta)$, for a landmark at offset $(d_x,d_y)$, is

```math
H=\begin{bmatrix}-d_x/r&-d_y/r&0\\d_y/r^2&-d_x/r^2&-1\end{bmatrix},
```

the bearing innovation is wrapped to $(-\pi,\pi]$, and observations whose normalised innovation exceeds the 99.9 percent chi-square threshold (13.8 for two degrees of freedom) are rejected as outliers, the standard **gating** used against bad data association. After 60 seconds, dead reckoning from odometry alone has drifted 1.07 m, while the EKF's error is 0.04 m (0.06 m on average over the run). The same structure, with landmarks estimated rather than known, is EKF-SLAM; its cost grows quadratically with the number of landmarks, and its linearisation errors accumulate, which is why modern systems use sliding-window filters or optimisation.

```python
landmarks = np.array([[5.0, 5.0], [-5.0, 5.0], [0.0, -6.0], [8.0, -2.0]])
def motion(x, u, dt=0.1):
    v, w = u; th = x[2]
    return np.array([x[0] + v * math.cos(th) * dt, x[1] + v * math.sin(th) * dt, x[2] + w * dt])
def observe(x, lm):
    d = lm - x[:2]; r = math.hypot(*d)
    return np.array([r, math.atan2(d[1], d[0]) - x[2]])
wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
x = np.zeros(3); xh = np.zeros(3); xd = np.zeros(3); P = np.eye(3) * 0.01
Qm = np.diag([0.02, 0.02, 0.005]) ** 2; Rm = np.diag([0.1, math.radians(2)]) ** 2
err_ekf, err_dr = [], []
for k in range(600):
    u = np.array([1.0, 0.25 * math.sin(k / 60)])
    x = motion(x, u) + rng.multivariate_normal(np.zeros(3), Qm)
    um = u + rng.normal(0, [0.05, 0.02])                  # noisy odometry
    xd = motion(xd, um)
    th = xh[2]; Fx = np.array([[1, 0, -um[0] * math.sin(th) * 0.1], [0, 1, um[0] * math.cos(th) * 0.1], [0, 0, 1]])
    xh = motion(xh, um); P = Fx @ P @ Fx.T + Qm + np.diag([0.005, 0.005, 0.002]) ** 2
    for lm in landmarks:
        z = observe(x, lm) + rng.multivariate_normal(np.zeros(2), Rm)
        d = lm - xh[:2]; q = d @ d; r = math.sqrt(q)
        Hx = np.array([[-d[0] / r, -d[1] / r, 0], [d[1] / q, -d[0] / q, -1]])
        innov = z - observe(xh, lm); innov[1] = wrap(innov[1])
        S = Hx @ P @ Hx.T + Rm
        if innov @ np.linalg.solve(S, innov) > 13.8: continue          # chi-square gate, 2 dof, 0.1%
        K = P @ Hx.T @ np.linalg.inv(S)
        xh = xh + K @ innov; xh[2] = wrap(xh[2]); P = (np.eye(3) - K @ Hx) @ P
    err_ekf.append(np.linalg.norm(x[:2] - xh[:2])); err_dr.append(np.linalg.norm(x[:2] - xd[:2]))
print("position error after 60 s: dead reckoning %.2f m, EKF with landmarks %.2f m (mean %.2f m)"
      % (err_dr[-1], err_ekf[-1], np.mean(err_ekf)))
```

## Visual–inertial odometry

Cameras and IMUs complement each other. The IMU is fast, works in the dark and during fast motion, and makes metric scale and gravity direction observable, but drifts; the camera observes the environment, constraining drift, but fails under blur, low texture, and fast rotation, and a single camera cannot observe metric scale. **Visual–inertial odometry** (VIO) fuses them to estimate the pose, velocity and IMU biases, together with a set of tracked visual features.

The **front end** detects and tracks features: corners tracked with optical flow (Kanade–Lucas–Tomasi) or descriptors matched across frames (ORB, or learned features such as SuperPoint with learned matchers), with outlier rejection by geometric verification (random sample consensus over essential matrices or IMU-predicted motion). **Direct** methods skip features and minimise photometric error over pixels with gradient. The **back end** estimates the state from feature tracks and IMU measurements, in one of two families.

**Filtering**: the multi-state constraint Kalman filter (MSCKF; Mourikis and Roumeliotis, 2007) keeps a sliding window of past camera poses in an error-state EKF and uses each feature track as a constraint among the poses that saw it, without adding the feature to the state (it is triangulated and its error projected out), so the cost is linear in the number of features. **Optimisation**: sliding-window nonlinear least squares over a window of keyframes (OKVIS, Leutenegger et al., 2015; VINS-Mono, Qin et al., 2018), with older states **marginalised** into a prior. Optimisation relinearises around better estimates and tends to be more accurate; filtering is cheaper. Both use **IMU preintegration** (Lupton and Sukkarieh, 2012; Forster et al., 2017): the IMU measurements between two keyframes are integrated once into relative rotation, velocity and position increments expressed in the first keyframe's frame, with Jacobians with respect to the biases, so that when the biases are re-estimated the increments are corrected to first order rather than re-integrated.

**Observability** shapes VIO's behaviour. With a moving camera and IMU, global position (three directions) and rotation about gravity (yaw) cannot be determined from the measurements; roll and pitch are observable because gravity is, and scale is observable from accelerometer data when the motion includes acceleration. An EKF whose linearisation points change can wrongly acquire information in the unobservable directions, becoming overconfident and inconsistent; first-estimate Jacobians and observability-constrained filters (Huang, Mourikis and Roumeliotis; Hesch et al., 2014) fix this by keeping the linearised system's unobservable directions correct. Degenerate motions (constant velocity, pure rotation) make scale or biases unobservable even with an IMU, so initialisation routines require sufficient excitation.

### IMU preintegration, derived

Between keyframes $i$ and $j$, an optimisation-based estimator cannot re-integrate the raw IMU samples every time it changes the estimate of the state at $i$, because a window holds thousands of samples and Gauss–Newton relinearises many times. Preintegration (Lupton and Sukkarieh, 2012; Forster et al., 2017) separates the part of the integral that depends on the state from the part that depends only on the measurements. Integrating the kinematics over the samples $k=i,\dots,j-1$ with period $\Delta t$ gives

```math
R_j=R_i\prod_k\exp\big([\tilde\omega_k-b_g-\eta_k^g]_\times\Delta t\big),\qquad
v_j=v_i+g\Delta t_{ij}+\sum_kR_k(\tilde a_k-b_a-\eta^a_k)\Delta t,
```

```math
p_j=p_i+v_i\Delta t_{ij}+\tfrac12g\Delta t_{ij}^2+\sum_k\Big[v_k\Delta t+\tfrac12R_k(\tilde a_k-b_a-\eta^a_k)\Delta t^2\Big]-\ldots
```

The trick is to move every state-dependent quantity to one side by expressing the increments in the frame of keyframe $i$:

```math
\Delta R_{ij}=R_i^\top R_j,\qquad \Delta v_{ij}=R_i^\top(v_j-v_i-g\Delta t_{ij}),\qquad \Delta p_{ij}=R_i^\top\big(p_j-p_i-v_i\Delta t_{ij}-\tfrac12g\Delta t_{ij}^2\big).
```

The right-hand sides involve only the states; the left-hand sides can be computed from the IMU samples and the biases alone, by the recursion, starting from $\Delta R=I$ and $\Delta v=\Delta p=0$,

```math
\Delta p\leftarrow\Delta p+\Delta v\thinspace \Delta t+\tfrac12\Delta R(\tilde a_k-b_a)\Delta t^2,\quad
\Delta v\leftarrow\Delta v+\Delta R(\tilde a_k-b_a)\Delta t,\quad
\Delta R\leftarrow\Delta R\exp\big([\tilde\omega_k-b_g]_\times\Delta t\big).
```

Gravity has disappeared from the measured increments; it reappears in the residuals, which is why preintegrated factors work before gravity's direction is known.

**Noise.** Writing the measured increments as the true ones perturbed by noise, $`\Delta\tilde R_{ij}=\Delta R_{ij}\exp([\delta\phi_{ij}]_\times)`$, $\Delta\tilde v_{ij}=\Delta v_{ij}+\delta v_{ij}$ and $\Delta\tilde p_{ij}=\Delta p_{ij}+\delta p_{ij}$, and expanding each step to first order using the $SO(3)$ Jacobians, the 9-dimensional noise vector obeys a linear recursion,

```math
\delta\phi\leftarrow\Delta R_{k,k+1}^\top\delta\phi+J_r^k\eta^g_k\Delta t,\quad
\delta v\leftarrow\delta v-\Delta R_{ik}[\tilde a_k-b_a]_\times\delta\phi\thinspace \Delta t+\Delta R_{ik}\eta^a_k\Delta t,
```

```math
\delta p\leftarrow\delta p+\delta v\thinspace \Delta t-\tfrac12\Delta R_{ik}[\tilde a_k-b_a]_\times\delta\phi\thinspace \Delta t^2+\tfrac12\Delta R_{ik}\eta^a_k\Delta t^2,
```

with $J_r^k=J_r((\tilde\omega_k-b_g)\Delta t)$. The covariance $\Sigma_{ij}$ of the factor is therefore propagated as $\Sigma\leftarrow A_k\Sigma A_k^\top+B_k\Sigma_\eta B_k^\top$ with $A_k$ and $B_k$ read off these equations, and its inverse weights the residual.

**Bias correction.** The increments depend on the biases at which they were integrated. When the optimiser changes the bias by $\delta b$, re-integration would be exact but expensive; instead, the Jacobians of the increments with respect to the biases are accumulated during preintegration by differentiating the same recursions, and the increments are corrected to first order:

```math
\Delta\tilde R_{ij}(b_g+\delta b_g)\approx\Delta\tilde R_{ij}\exp\Big(\Big[\tfrac{\partial\Delta\bar R}{\partial b_g}\delta b_g\Big]_\times\Big),\quad
\Delta\tilde v_{ij}(b+\delta b)\approx\Delta\tilde v_{ij}+\tfrac{\partial\Delta\bar v}{\partial b_g}\delta b_g+\tfrac{\partial\Delta\bar v}{\partial b_a}\delta b_a,
```

and similarly for position. Systems re-integrate when $\delta b$ becomes large, since the approximation error grows quadratically. The residuals of the preintegrated factor are then $r_{\Delta R}=\log\big(\Delta\tilde R_{ij}(b)^\top R_i^\top R_j\big)$, $r_{\Delta v}=R_i^\top(v_j-v_i-g\Delta t_{ij})-\Delta\tilde v_{ij}(b)$ and $r_{\Delta p}$ analogously, with Jacobians with respect to the states derived as in the reprojection example.

The laboratory implements the recursions for one second of 200 Hz data. When the biases change by $\delta b_g$ of 0.001, 0.01 and 0.1 rad/s (with accelerometer changes ten times larger in m/s²), the first-order correction leaves rotation errors of $6.4\times10^{-6}$, $6.4\times10^{-4}$ and $6.4\times10^{-2}$ degrees, a hundredfold increase for each tenfold change, confirming the quadratic error, while ignoring the bias change altogether gives errors of 0.07, 0.7 and 7.4 degrees. A second check compares the propagated covariance with a Monte Carlo of 4,000 noisy re-integrations: the nine standard deviations agree to within 2 percent, the sampling error at that number of runs.

```python
rp = np.random.default_rng(1554)
dt_p, n_p = 0.005, 200                                          # one second between keyframes at 200 Hz
wm_p = np.array([[0.8 * math.sin(3 * k * dt_p), 0.5, -0.4 * math.cos(2 * k * dt_p)] for k in range(n_p)]) + rp.normal(0, 0.01, (n_p, 3))
am_p = np.array([[1.0 + math.sin(2 * k * dt_p), 0.3, 9.81 + 0.5 * math.cos(4 * k * dt_p)] for k in range(n_p)]) + rp.normal(0, 0.05, (n_p, 3))
def preintegrate(bg, ba, jac=False):
    dR, dv, dp = np.eye(3), np.zeros(3), np.zeros(3)
    dR_bg, dv_bg, dv_ba, dp_bg, dp_ba = (np.zeros((3, 3)) for _ in range(5))
    for w, a in zip(wm_p, am_p):
        wc, ac = w - bg, a - ba; dRk = so3_exp(wc * dt_p)
        if jac:                                                  # bias Jacobians (Forster et al. 2017, appendix)
            dp_ba += dv_ba * dt_p - 0.5 * dR * dt_p ** 2
            dp_bg += dv_bg * dt_p - 0.5 * dR @ hat(ac) @ dR_bg * dt_p ** 2
            dv_ba += -dR * dt_p
            dv_bg += -dR @ hat(ac) @ dR_bg * dt_p
            dR_bg = dRk.T @ dR_bg - Jr(wc * dt_p) * dt_p
        dp = dp + dv * dt_p + 0.5 * dR @ ac * dt_p ** 2; dv = dv + dR @ ac * dt_p; dR = dR @ dRk
    return (dR, dv, dp, (dR_bg, dv_bg, dv_ba, dp_bg, dp_ba)) if jac else (dR, dv, dp)
dR0, dv0, dp0, (dR_bg, dv_bg, dv_ba, dp_bg, dp_ba) = preintegrate(np.zeros(3), np.zeros(3), jac=True)
for s in (0.001, 0.01, 0.1):
    dbg = s * np.array([1.0, -0.5, 0.7]); dba = 10 * s * np.array([0.5, 1.0, -0.8])
    dR1, dv1, dp1 = preintegrate(dbg, dba)                      # exact re-integration
    dRc = dR0 @ so3_exp(dR_bg @ dbg); dvc = dv0 + dv_bg @ dbg + dv_ba @ dba; dpc = dp0 + dp_bg @ dbg + dp_ba @ dba
    rot_err = lambda Ra: math.degrees(np.linalg.norm(so3_log(Ra.T @ dR1)))
    print("bias change %.3f rad/s, %.2f m/s^2: first-order correction errs %.1e deg, %.1e m/s, %.1e m; ignoring it %.1e deg, %.1e m/s, %.1e m"
          % (s, 10 * s, rot_err(dRc), np.linalg.norm(dvc - dv1), np.linalg.norm(dpc - dp1), rot_err(dR0), np.linalg.norm(dv0 - dv1), np.linalg.norm(dp0 - dp1)))
sgd, sad = 0.01, 0.05                                            # per-sample noise standard deviations
def exp_batch(W):
    th = np.linalg.norm(W, axis=1)[:, None, None]; K = np.zeros((len(W), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -W[:, 2], W[:, 1], -W[:, 0]; K = K - K.transpose(0, 2, 1)
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * K @ K
M = 4000; mc = np.random.default_rng(1555)
dRb, dvb, dpb = np.tile(np.eye(3), (M, 1, 1)), np.zeros((M, 3)), np.zeros((M, 3))
dR, dv, dp = np.eye(3), np.zeros(3), np.zeros(3); Sig = np.zeros((9, 9))
for w, a in zip(wm_p, am_p):
    A = np.eye(9); B = np.zeros((9, 6)); dRk = so3_exp(w * dt_p)          # covariance recursion
    A[0:3, 0:3] = dRk.T; A[3:6, 0:3] = -dR @ hat(a) * dt_p; A[6:9, 0:3] = -0.5 * dR @ hat(a) * dt_p ** 2; A[6:9, 3:6] = np.eye(3) * dt_p
    B[0:3, 0:3] = Jr(w * dt_p) * dt_p; B[3:6, 3:6] = dR * dt_p; B[6:9, 3:6] = 0.5 * dR * dt_p ** 2
    Sig = A @ Sig @ A.T + B @ np.diag([sgd ** 2] * 3 + [sad ** 2] * 3) @ B.T
    wn = w + mc.normal(0, sgd, (M, 3)); an = a + mc.normal(0, sad, (M, 3))  # Monte Carlo re-integrations
    acc = np.einsum('mij,mj->mi', dRb, an)
    dpb = dpb + dvb * dt_p + 0.5 * acc * dt_p ** 2; dvb = dvb + acc * dt_p; dRb = dRb @ exp_batch(wn * dt_p)
    acc0 = dR @ a; dp = dp + dv * dt_p + 0.5 * acc0 * dt_p ** 2; dv = dv + acc0 * dt_p; dR = dR @ dRk
E = np.c_[np.array([so3_log(dR.T @ Rm) for Rm in dRb]), dvb - dv, dpb - dp]
ratio = np.sqrt(np.diag(np.cov(E.T))) / np.sqrt(np.diag(Sig))
print("Monte Carlo / propagated standard deviations: min %.3f, max %.3f" % (ratio.min(), ratio.max()))
```

### The multi-state constraint Kalman filter

The MSCKF (Mourikis and Roumeliotis, 2007) is the standard filter-based VIO and the basis of OpenVINS (Geneva et al., 2020). Its state is the current IMU error state plus the errors of the last $M$ camera poses, which are **clones**: when an image arrives, the current camera pose (computed from the IMU pose and the camera–IMU extrinsics) is appended to the state, and the covariance is augmented as $`P\leftarrow\begin{bmatrix}I\cr J\end{bmatrix}P\begin{bmatrix}I\cr J\end{bmatrix}^\top`$, where $J$ is the Jacobian of the clone with respect to the existing state. The oldest clones are marginalised, which in a filter simply means deleting their rows and columns.

Features are not kept in the state. When a feature's track ends (it leaves the view, or its oldest observation is about to be marginalised), its position $\hat p_f$ is triangulated from the clones that saw it, by Gauss–Newton over the reprojection errors. Stacking the linearised reprojection residuals of its $m$ observations gives

```math
r=H_x\thinspace \delta x+H_f\thinspace \delta p_f+n,\qquad r\in\mathbb R^{2m},\ H_f\in\mathbb R^{2m\times3}.
```

The feature error $\delta p_f$ is correlated with the state error (the feature was triangulated from the same poses) and is not in the state, so the residual cannot be used directly. The MSCKF removes it by projecting onto the **left null space** of $H_f$: take $N$ with orthonormal columns spanning that null space, computed from a QR decomposition of $H_f$ or by Givens rotations, so that $N^\top H_f=0$; then

```math
r_o=N^\top r=N^\top H_x\thinspace \delta x+N^\top n,
```

a residual of dimension $2m-3$ with noise covariance $\sigma^2I$ when $n$ is isotropic, which is used in a standard EKF update. The projection is exactly equivalent to adding the feature to the state with an uninformative prior, updating, and marginalising it: the information that $r_o$ gives about $\delta x$, $H_x^\top NN^\top H_x/\sigma^2$, equals the Schur complement $H_x^\top H_x/\sigma^2-H_x^\top H_f(H_f^\top H_f)^{-1}H_f^\top H_x/\sigma^2$, because $NN^\top=I-H_f(H_f^\top H_f)^{-1}H_f^\top$. When many features are processed together, the stacked $H_o$ has more rows than the state has columns, and a further QR decomposition compresses it to at most the state dimension before the update. The cost is linear in the number of features and cubic in the window length. Features that are tracked for a long time can instead be kept in the state as **SLAM features**, which gives better accuracy for persistent landmarks at the cost of a larger state, and OpenVINS supports both.

The laboratory constructs a feature seen by five clones in a 30-dimensional state. The projected residual has dimension 7, $N^\top H_f$ vanishes to $4\times10^{-16}$, and the information from the projection equals the marginalised information to $2\times10^{-15}$. A Monte Carlo of 4,000 updates then compares the null-space update with the tempting shortcut of treating the triangulated feature as a known landmark and using the full residual: the projection gives a mean NEES of 30.1 (expected 30), while the shortcut gives 58.4. It double-counts the measurements, once to triangulate the feature and once to update the state, and is about twice as overconfident.

```python
rm_ = np.random.default_rng(1556)
m_obs, nx, sig_px = 5, 30, 1.0
Hx = rm_.normal(size=(2 * m_obs, nx)) * 0.5; Hf = rm_.normal(size=(2 * m_obs, 3)); Pc = np.diag(rm_.uniform(0.5, 2.0, nx))
Lxx, Lxf, Lff = Hx.T @ Hx / sig_px ** 2, Hx.T @ Hf / sig_px ** 2, Hf.T @ Hf / sig_px ** 2
info_marg = Lxx - Lxf @ np.linalg.solve(Lff, Lxf.T)                 # feature marginalised (flat prior)
Qfull, _ = np.linalg.qr(Hf, mode='complete'); Nn = Qfull[:, 3:]     # left null space of Hf
Ho = Nn.T @ Hx; info_proj = Ho.T @ Ho / sig_px ** 2
print("residual dimension %d, max |N^T Hf| %.0e, projection vs marginalisation %.0e"
      % (Nn.shape[1], np.abs(Nn.T @ Hf).max(), np.abs(info_proj - info_marg).max()))
nees_p, nees_n = [], []
for _ in range(4000):
    xs_ = rm_.multivariate_normal(np.zeros(nx), Pc); f = rm_.normal(size=3) * 3
    z = Hx @ xs_ + Hf @ f + rm_.normal(0, sig_px, 2 * m_obs)
    K = Pc @ Ho.T @ np.linalg.inv(Ho @ Pc @ Ho.T + sig_px ** 2 * np.eye(Nn.shape[1]))
    xp = K @ (Nn.T @ z); Pp = Pc - K @ Ho @ Pc
    fh = np.linalg.lstsq(Hf, z, rcond=None)[0]                      # triangulate at the prior mean, then pretend it is known
    K2 = Pc @ Hx.T @ np.linalg.inv(Hx @ Pc @ Hx.T + sig_px ** 2 * np.eye(2 * m_obs))
    xn = K2 @ (z - Hf @ fh); Pn = Pc - K2 @ Hx @ Pc
    nees_p.append((xs_ - xp) @ np.linalg.solve(Pp, xs_ - xp)); nees_n.append((xs_ - xn) @ np.linalg.solve(Pn, xs_ - xn))
print("mean NEES (expected %d): null-space projection %.1f, feature treated as known %.1f" % (nx, np.mean(nees_p), np.mean(nees_n)))
```

### Observability, consistency and first-estimate Jacobians

A system is **observable** if its initial state can be determined from its outputs over time. For a linear(ised) system with transition matrices $\Phi_k$ and measurement Jacobians $H_k$, the local observability matrix is $`\mathcal O=\begin{bmatrix}H_0\cr H_1\Phi_0\cr H_2\Phi_1\Phi_0\cr \vdots\end{bmatrix}`$, and its null space contains the directions about which the measurements carry no information. For VIO with point features, the nonlinear system has exactly four unobservable directions: global position (three) and rotation about gravity (yaw). For planar SLAM with relative landmark measurements, it has three: global $x$, $y$ and heading. A correct estimator must not gain information in these directions; its covariance there should only grow.

The problem (Huang, Mourikis and Roumeliotis, 2008–2010; Hesch et al., 2014) is that the standard EKF evaluates $\Phi_k$ at the posterior estimate $\hat x_{k\mid k}$ and $H_{k+1}$ at the prior $\hat x_{k+1\mid k}$, and these change after every update. The products in $\mathcal O$ then no longer telescope the way they do when every Jacobian is evaluated at the same (true) trajectory, and the null space shrinks: the linearised filter believes, for example, that heading is observable. It acquires spurious information, its covariance in that direction shrinks below the truth, and it becomes overconfident and inconsistent. Three fixes exist. **First-estimate Jacobians** (FEJ) evaluate every Jacobian involving a given state at the first estimate of that state (the prior for the robot pose, the initial estimate for a landmark), which restores the correct null space at the price of slightly worse linearisation points. **Observability-constrained** EKFs (OC-EKF) modify the Jacobians minimally so that the null space is the correct one. The **invariant EKF** achieves it by construction, as shown above. Optimisation-based estimators face the same problem in their marginalisation priors, whose linearisation point is fixed while the rest of the window is relinearised, and they use FEJ for the states connected to the prior.

The laboratory reproduces the effect in planar EKF-SLAM: a robot drives around one landmark for 500 steps, measuring its position relative to the robot. With Jacobians at the standard EKF linearisation points, the observability matrix has only two null directions (its third-smallest singular value, relative to the largest, is $3.7\times10^{-2}$); with FEJ it has three. Over 100 Monte Carlo runs, the standard EKF reports a heading standard deviation of 0.128 rad while its actual heading error is 0.212 rad RMS, and its mean NEES is 13.4 against an expected 5; the FEJ filter reports 0.191 rad against an actual 0.186 rad, with mean NEES 7.9. FEJ removes the spurious heading information; its remaining excess in NEES comes from ordinary linearisation error with a noisy, single-landmark map.

```python
def C2(th): return np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
Jrot2 = np.array([[0, -1.0], [1, 0]])
def rel_meas(s): return C2(s[2]).T @ (s[3:5] - s[0:2])            # landmark position in the robot frame
def rel_H(s):
    C = C2(s[2]); d = s[3:5] - s[0:2]; return np.hstack([-C.T, (-C.T @ Jrot2 @ d)[:, None], C.T])
def motion_F(s_from, s_to):                                        # robot block uses the displacement between linearisation points
    F = np.eye(5); F[0, 2] = -(s_to[1] - s_from[1]); F[1, 2] = s_to[0] - s_from[0]; return F
def run_slam(seed, fej, steps=500, dt=0.5, Qv=0.1 ** 2, Qw=0.05 ** 2, Rz=0.2 ** 2):
    r = np.random.default_rng(seed)
    s = np.array([0, 0, 0, 4.0, 2.0]); sh = s.copy(); Ps = np.diag([1e-6, 1e-6, 1e-6, 1.0, 1.0])
    sh[3:5] = C2(sh[2]) @ (rel_meas(s) + r.normal(0, math.sqrt(Rz), 2)) + sh[0:2]   # landmark from first observation
    first_l, prev_prior, rows, Phi_acc = sh[3:5].copy(), sh.copy(), [], np.eye(5)
    for k in range(steps):
        v, w = 1.0, 0.25 + 0.1 * math.sin(0.2 * k)
        s = s + np.r_[v * dt * math.cos(s[2]), v * dt * math.sin(s[2]), w * dt, 0, 0]
        vm, wm = v + r.normal(0, math.sqrt(Qv)), w + r.normal(0, math.sqrt(Qw))
        post = sh.copy(); sh = sh + np.r_[vm * dt * math.cos(sh[2]), vm * dt * math.sin(sh[2]), wm * dt, 0, 0]
        F = motion_F(prev_prior if fej else post, sh)
        G = np.zeros((5, 2)); G[0, 0] = dt * math.cos(post[2]); G[1, 0] = dt * math.sin(post[2]); G[2, 1] = dt
        Ps = F @ Ps @ F.T + G @ np.diag([Qv, Qw]) @ G.T
        lin = sh.copy()
        if fej: lin[3:5] = first_l
        H = rel_H(lin); Phi_acc = F @ Phi_acc; rows.append(H @ Phi_acc); prev_prior = sh.copy()
        z = rel_meas(s) + r.normal(0, math.sqrt(Rz), 2)
        K = Ps @ H.T @ np.linalg.inv(H @ Ps @ H.T + Rz * np.eye(2)); sh = sh + K @ (z - rel_meas(sh)); Ps = (np.eye(5) - K @ H) @ Ps
    sv = np.linalg.svd(np.vstack(rows), compute_uv=False)
    e = s - sh; e[2] = (e[2] + math.pi) % (2 * math.pi) - math.pi
    return sv[-3] / sv[0], e @ np.linalg.solve(Ps, e), math.sqrt(Ps[2, 2]), e[2]
for fej in (False, True):
    res = [run_slam(sd, fej) for sd in range(100)]
    print("%-12s third-smallest singular value of O %.1e | mean NEES %.1f (expected 5) | heading: reported std %.3f, actual RMS %.3f rad" % (
        "FEJ-EKF:" if fej else "standard EKF:", res[0][0], np.mean([q[1] for q in res]), np.mean([q[2] for q in res]), math.sqrt(np.mean([q[3] ** 2 for q in res]))))
```

### Initialisation

A VIO system must start with estimates of gravity's direction, velocity, scale (monocular), and the gyroscope bias, and a poor start causes divergence. The standard **visual–inertial alignment** (Mur-Artal and Tardós, 2017; Qin, Li and Shen, 2018) proceeds in steps. A short monocular structure-from-motion solution gives camera rotations and positions $\bar p_k$ up to an unknown scale $s$. The gyroscope bias is estimated first, by least squares on the rotation residuals $`\log\big((\Delta\tilde R_{k,k+1}\exp([\tfrac{\partial\Delta\bar R}{\partial b_g}\delta b_g]_\times))^\top R_k^\top R_{k+1}\big)`$, since visual rotations are accurate. With the rotations known, the preintegrated velocity and position equations are **linear** in the remaining unknowns, the per-keyframe velocities, gravity in the first frame and the scale:

```math
s\bar p_{k+1}=s\bar p_k+v_k\Delta t+\tfrac12g\Delta t^2+R_k\Delta p_{k,k+1},\qquad v_{k+1}=v_k+g\Delta t+R_k\Delta v_{k,k+1}.
```

They are solved by linear least squares, gravity is then refined on the sphere of radius 9.81 m/s² (two degrees of freedom), and the accelerometer bias, poorly observable at this stage, is either set to zero or estimated in a later nonlinear refinement. Scale is visible only through acceleration: if the camera moves at constant velocity, the term $s(\bar p_{k+1}-\bar p_k)$ can be matched by any scale with rescaled velocities, and the system is singular. Robust systems therefore check the excitation, for example the variance of the accelerometer or the conditioning of the linear system, before accepting an initialisation, and stereo or depth sensors avoid the problem.

The laboratory runs this alignment on ten keyframes 0.5 seconds apart, with up-to-scale positions carrying 2 mm of noise (in the scaled frame) and noisy accelerometers, over 50 runs at four levels of acceleration. With 1 m/s² of acceleration amplitude the scale is recovered as $2.494\pm0.020$ (true 2.5); at 0.2 m/s² as $2.34\pm0.10$; at 0.05 m/s² as $1.18\pm0.18$; and at constant velocity it collapses to zero. The estimates at low excitation are not merely noisy but biased towards zero: the scale multiplies noisy visual positions, and the errors-in-variables effect (regression dilution) attenuates it when the acceleration signal, $\tfrac12a\Delta t^2$ per interval, is not much larger than the position noise. A system that accepted the 0.05 m/s² initialisation would start with half the true scale.

```python
def vio_align(excite, seed, K=10, dt=0.005, per=100, acc_noise=0.05, pos_noise=0.002, s_true=2.5):
    r = np.random.default_rng(seed)
    R, v, p = np.eye(3), np.array([0.5, 0, 0]), np.zeros(3); Rs, ps, pre = [R], [p], []
    for k in range(K - 1):
        dR, dv, dp = np.eye(3), np.zeros(3), np.zeros(3)
        for j in range(per):
            t = (k * per + j) * dt
            w = np.array([0.3 * math.sin(t), 0.2, 0.4 * math.cos(0.7 * t)])
            aw = excite * np.array([math.sin(2.3 * t), math.cos(1.7 * t), 0.5 * math.sin(3.1 * t)])
            f = R.T @ (aw - GRAV) + r.normal(0, acc_noise, 3)
            dp = dp + dv * dt + 0.5 * dR @ f * dt ** 2; dv = dv + dR @ f * dt; dR = dR @ so3_exp(w * dt)
            p = p + v * dt + 0.5 * aw * dt ** 2; v = v + aw * dt; R = R @ so3_exp(w * dt)
        Rs.append(R); ps.append(p); pre.append((dv, dp))
    pbar = [pk / s_true + r.normal(0, pos_noise, 3) for pk in ps]          # up-to-scale visual positions
    T = per * dt; n = 3 * K + 4; rows, rhs = [], []                        # unknowns: K velocities, gravity, scale
    for k, (dv, dp) in enumerate(pre):
        A = np.zeros((3, n)); A[:, 3 * k:3 * k + 3] = T * np.eye(3); A[:, 3 * K:3 * K + 3] = 0.5 * T ** 2 * np.eye(3)
        A[:, -1] = -(pbar[k + 1] - pbar[k]); rows.append(A); rhs.append(-Rs[k] @ dp)
        B = np.zeros((3, n)); B[:, 3 * k:3 * k + 3] = -np.eye(3); B[:, 3 * k + 3:3 * k + 6] = np.eye(3)
        B[:, 3 * K:3 * K + 3] = -T * np.eye(3); rows.append(B); rhs.append(Rs[k] @ dv)
    return np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0][-1]
for excite in (1.0, 0.2, 0.05, 0.0):
    sc = np.array([vio_align(excite, sd) for sd in range(50)])
    print("acceleration amplitude %.2f m/s^2: scale %.3f +- %.3f (true 2.5)" % (excite, sc.mean(), sc.std()))
```

## Factor graphs and nonlinear least squares

A **factor graph** represents the joint posterior over many variables (poses, velocities, biases, landmarks) as a product of factors, each depending on a few variables: a prior, an IMU preintegration factor between consecutive states, a reprojection factor between a pose and a landmark, an odometry factor, a GPS factor, a loop-closure factor. With Gaussian noise, the maximum a posteriori estimate minimises a sum of squared, covariance-weighted residuals,

```math
x^*=\arg\min_x\sum_k\lVert r_k(x)\rVert^2_{\Sigma_k},\qquad \lVert r\rVert^2_\Sigma=r^\top\Sigma^{-1}r,
```

solved by **Gauss–Newton** or **Levenberg–Marquardt**: linearise each residual, $r_k(x\oplus\delta)\approx r_k(x)+J_k\delta$ (with $\oplus$ the manifold update for rotations), solve the normal equations $\left(\sum J_k^\top\Sigma_k^{-1}J_k\right)\delta=-\sum J_k^\top\Sigma_k^{-1}r_k$, and iterate. The system matrix is sparse because each factor touches few variables, and sparse Cholesky factorisation with a good variable ordering solves it efficiently; incremental solvers such as iSAM2 (Kaess et al., 2012) update the factorisation as new factors arrive instead of re-solving. Libraries such as GTSAM, Ceres and g2o implement these methods. The **gauge freedom** of unobservable directions must be fixed (anchoring the first pose) or the system is singular.

**Pose-graph optimisation** is the simplest SLAM back end: variables are poses, factors are relative-pose measurements from odometry and from **loop closures** (recognising a previously visited place). The laboratory builds a square loop of 20 poses in $SE(2)$ with noisy odometry, adds one accurate loop-closure factor between the last and first poses, and optimises with Gauss–Newton: the trajectory error falls from 0.284 m (odometry) to 0.153 m, because the loop closure distributes the accumulated error around the loop.

```python
def v2t(p):
    c, s = math.cos(p[2]), math.sin(p[2]); return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1]])
def t2v(T): return np.array([T[0, 2], T[1, 2], math.atan2(T[1, 0], T[0, 0])])
true = []
p = np.zeros(3)
for side in range(4):
    for _ in range(5):
        true.append(p.copy()); p = t2v(v2t(p) @ v2t(np.array([1.0, 0, 0])))
    p = t2v(v2t(p) @ v2t(np.array([0, 0, math.pi / 2])))
true = np.array(true); N = len(true)
edges = []
for i in range(N - 1):
    meas = t2v(np.linalg.inv(v2t(true[i])) @ v2t(true[i + 1])) + rng.normal(0, [0.05, 0.05, 0.03])
    edges.append((i, i + 1, meas))
odo = [np.zeros(3)]
for i, j, m in edges: odo.append(t2v(v2t(odo[-1]) @ v2t(m)))
odo = np.array(odo)
edges.append((N - 1, 0, t2v(np.linalg.inv(v2t(true[N - 1])) @ v2t(true[0]))))   # loop closure (accurate)
def residual(xs, i, j, m):
    e = t2v(np.linalg.inv(v2t(m)) @ np.linalg.inv(v2t(xs[i])) @ v2t(xs[j])); e[2] = wrap(e[2]); return e
xs = odo.copy()
for it in range(10):
    Hm = np.zeros((3 * N, 3 * N)); bv = np.zeros(3 * N)
    for i, j, m in edges:
        e = residual(xs, i, j, m); Ji = np.zeros((3, 3)); Jj = np.zeros((3, 3))
        for k in range(3):                      # numerical Jacobians, adequate for a small graph
            dx = np.zeros(3); dx[k] = 1e-6
            xp = xs.copy(); xp[i] = xs[i] + dx; Ji[:, k] = (residual(xp, i, j, m) - e) / 1e-6
            xp = xs.copy(); xp[j] = xs[j] + dx; Jj[:, k] = (residual(xp, i, j, m) - e) / 1e-6
        for (a, Ja) in ((i, Ji), (j, Jj)):
            bv[3 * a:3 * a + 3] += Ja.T @ e
            for (b_, Jb) in ((i, Ji), (j, Jj)): Hm[3 * a:3 * a + 3, 3 * b_:3 * b_ + 3] += Ja.T @ Jb
    Hm[:3, :3] += np.eye(3) * 1e6                 # anchor the first pose (gauge freedom)
    xs = xs + np.linalg.solve(Hm, -bv).reshape(N, 3)
ate = lambda est: np.sqrt(np.mean(np.sum((est[:, :2] - true[:, :2]) ** 2, 1)))
print("trajectory RMSE: odometry %.3f m, after pose-graph optimisation %.3f m" % (ate(odo), ate(xs)))
```

In **bundle adjustment**, cameras and landmarks are optimised jointly, and the system has a special structure: each landmark block is small and independent of the others given the cameras. Eliminating the landmarks with the **Schur complement** produces a reduced system over the cameras alone,

```math
\left(H_{cc}-H_{cl}H_{ll}^{-1}H_{lc}\right)\delta_c=b_c-H_{cl}H_{ll}^{-1}b_l,
```

where $H_{ll}$ is block diagonal and cheap to invert; the landmarks are then recovered by back-substitution. The laboratory checks that the reduced 6 by 6 system reproduces the solution of the full 46 by 46 system. **Marginalisation** in sliding-window estimators uses the same algebra to remove old variables while keeping their information as a prior on the remaining ones; it fixes the linearisation point of that prior, which is another source of inconsistency that first-estimate Jacobians address.

```python
nc, nl = 6, 40
Hcc = np.zeros((nc, nc)); Hll = np.zeros(nl); Hcl = np.zeros((nc, nl))
for l in range(nl):
    for c in rng.choice(nc, 3, replace=False):
        a = rng.normal(); bb = rng.normal()
        Hcc[c, c] += a * a; Hll[l] += bb * bb; Hcl[c, l] += a * bb
Hcc += np.eye(nc); Hll += 1.0
bc, bl = rng.normal(size=nc), rng.normal(size=nl)
full = np.block([[Hcc, Hcl], [Hcl.T, np.diag(Hll)]])
sol = np.linalg.solve(full, np.r_[bc, bl])
Sch = Hcc - Hcl @ np.diag(1 / Hll) @ Hcl.T
xc = np.linalg.solve(Sch, bc - Hcl @ (bl / Hll))
xl = (bl - Hcl.T @ xc) / Hll
assert np.allclose(sol, np.r_[xc, xl])
print("Schur complement: %dx%d reduced system reproduces the %dx%d solve" % (nc, nc, nc + nl, nc + nl))
```

### Solvers in practice: damping, ordering, incremental updates and marginalisation

**Levenberg–Marquardt** solves $(H+\lambda D)\delta=-b$, with $D$ the identity or the diagonal of $H$, increasing $\lambda$ when a step fails to reduce the cost and decreasing it when it succeeds; it interpolates between Gauss–Newton and scaled gradient descent and is robust far from the minimum. **Dogleg** methods (used by default in GTSAM's incremental solver) combine the two steps inside a trust region and avoid re-solving the system for each trial $\lambda$. Robust losses enter the solver as per-residual weights recomputed at each iteration (the iteratively reweighted least squares of the robustness section), and the robust losses' non-convexity is the reason a good initial estimate matters.

**Ordering and fill-in.** Sparse Cholesky factorisation of $H=LL^\top$ eliminates variables one at a time, and eliminating a variable connects all its neighbours, creating **fill-in**: new non-zeros in $L$ that were zero in $H$. The order changes fill-in dramatically. In bundle adjustment, eliminating landmarks first (the Schur complement) creates fill only among cameras that share landmarks, while eliminating cameras first would connect every landmark seen by a camera. Finding the order with minimum fill is NP-hard; approximate minimum degree (AMD) and its column variant COLAMD are used in practice, and constrained versions keep recent variables last for incremental solving.

**iSAM2** (Kaess et al., 2012) represents the factored system as a **Bayes tree**, a directed tree of cliques obtained from the elimination order. A new factor affects only the cliques containing its variables and their path to the root, so only that part of the tree is re-eliminated, and relinearisation is done only for variables whose linear update exceeded a threshold ("fluid relinearisation"). For odometry, new factors touch recent variables near the root and updates are cheap; a loop closure touches old variables and re-eliminates a large part of the tree, which is why loop closures cause latency spikes in incremental smoothers.

**Marginalisation and its price.** Sliding-window estimators remove old states $x_m$ by the Schur complement on the information matrix, $\Lambda_{rr}-\Lambda_{rm}\Lambda_{mm}^{-1}\Lambda_{mr}$, leaving a dense prior on the remaining states $x_r$ that were connected to $x_m$. Two consequences are standard interview topics. First, fill-in: marginalising a keyframe connects all landmarks it observed, which destroys the sparsity of the window, so systems either marginalise the landmarks along with it or drop the measurements of landmarks that would become connected (OKVIS and VINS-Mono do variants of this). Second, the prior is linear, fixed at the linearisation point used when it was created; later relinearisation of the remaining states is inconsistent with it unless their Jacobians in the prior are evaluated at the same point, which is FEJ again. **Sparsification** methods (for example, nonlinear factor recovery; Mazuran et al., 2016) replace the dense prior with a sparse set of factors that best approximates it in the Kullback–Leibler sense, keeping long-term maps sparse.

**Certifiable estimation.** Pose-graph optimisation is non-convex because of the rotations, and local solvers can converge to wrong minima from a poor initialisation. SE-Sync (Rosen et al., 2019) solves a semidefinite relaxation that is provably tight below a noise level that covers typical problems, and returns either a globally optimal solution with a certificate or an indication that the relaxation is not tight. Rotation averaging and chordal initialisation (solving for rotations first, by relaxing them to unconstrained matrices and projecting back onto $`SO(3)`$) are the cheap, widely used approximations of the same idea.

## Visual front ends and two-view geometry

**Kanade–Lucas–Tomasi tracking** is Gauss–Newton on image intensities. To find the displacement $d$ of a patch $T$ (the template from the previous image) in the new image $I$, minimise $\sum_x(I(x+d)-T(x))^2$. Linearising $I(x+d+\delta)\approx I(x+d)+\nabla I^\top\delta$ gives the normal equations $\big(\sum\nabla I\nabla I^\top\big)\delta=\sum\nabla I\thinspace(T(x)-I(x+d))$. The **inverse-compositional** form (Baker and Matthews, 2004) linearises the template instead of the image, so the $2\times2$ Hessian $\sum\nabla T\nabla T^\top$ is computed once per feature rather than once per iteration, which is what real-time trackers use. The same Hessian is the **structure tensor**: its smaller eigenvalue is the Shi–Tomasi corner score, and a patch on a straight edge has a rank-one Hessian, the **aperture problem**, where motion along the edge is unobservable. The linearisation is valid only within roughly the scale of the image texture, so large motions are handled by **image pyramids**, tracking coarse-to-fine, or by predicting each feature's position from the IMU's rotation, $u'\approx K R_{c_2c_1}K^{-1}u$ for distant points, which is the cheaper and more common fix in VIO. Tracking quality is checked by forward–backward consistency (track back and compare) and by the final photometric error.

The laboratory tracks a 21-pixel patch of smooth random texture displaced by $(9.37,-6.62)$ pixels. Starting from zero displacement, single-level tracking converges to a wrong solution after 30 iterations because the displacement exceeds the texture scale; a three-level pyramid recovers $(9.373,-6.609)$; and a single level started from a prediction within 0.7 pixels, as an IMU would provide, converges to the same answer in four iterations. The remaining error of about 0.01 pixel comes from bilinear interpolation. The Hessian of the textured patch has eigenvalues 63.5 and 76.2; that of a straight edge has a zero eigenvalue.

```python
from scipy.ndimage import map_coordinates, gaussian_filter
rk = np.random.default_rng(1558)
Hk = Wk = 128
img0 = gaussian_filter(rk.normal(size=(Hk, Wk)), 2.0); img0 /= img0.std()
true_shift = np.array([9.37, -6.62])                             # (dx, dy) in pixels
yy, xx = np.mgrid[0:Hk, 0:Wk].astype(float)
img1 = map_coordinates(img0, [yy - true_shift[1], xx - true_shift[0]], order=3, mode='reflect')   # img1(x) = img0(x - d)
def klt(I0, I1, c, d0, half=10, iters=30):
    """Inverse-compositional Lucas-Kanade for a translation."""
    py, px = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
    T = map_coordinates(I0, [c[1] + py, c[0] + px], order=1)
    gy, gx = np.gradient(T); J = np.c_[gx.ravel(), gy.ravel()]; Hn = J.T @ J      # Hessian computed once
    d = d0.copy()
    for it in range(iters):
        Iw = map_coordinates(I1, [c[1] + py + d[1], c[0] + px + d[0]], order=1)
        step = np.linalg.solve(Hn, J.T @ (Iw - T).ravel()); d = d - step
        if np.linalg.norm(step) < 1e-4: break
    return d, it + 1
def pyramid_klt(I0, I1, c, levels=3):
    d = np.zeros(2)
    for L in reversed(range(levels)):
        s = 2 ** L
        A_, B_ = (gaussian_filter(I0, s / 2), gaussian_filter(I1, s / 2)) if L else (I0, I1)
        d, _ = klt(A_[::s, ::s], B_[::s, ::s], c / s, d / s); d = d * s
    return d
cpt = np.array([64.0, 64.0])
d, it = klt(img0, img1, cpt, np.zeros(2)); print("single level from zero: (%.3f, %.3f) after %d iterations; truth (9.37, -6.62)" % (*d, it))
print("three-level pyramid:    (%.3f, %.3f)" % tuple(pyramid_klt(img0, img1, cpt)))
d, it = klt(img0, img1, cpt, np.array([9.0, -6.0])); print("single level from an IMU-like prediction: (%.3f, %.3f) after %d iterations" % (*d, it))
def patch_hessian_eigs(I, c, half=10):
    py, px = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
    gy, gx = np.gradient(map_coordinates(I, [c[1] + py, c[0] + px], order=1)); J = np.c_[gx.ravel(), gy.ravel()]
    return np.linalg.eigvalsh(J.T @ J)
print("Hessian eigenvalues: textured patch", patch_hessian_eigs(img0, cpt).round(1), "| straight edge", patch_hessian_eigs(np.tanh((xx - 64) / 3.0), cpt).round(3))
```

**Descriptors and learned matching.** Indirect front ends detect keypoints (FAST, Harris, or learned detectors such as SuperPoint) and describe them (binary ORB descriptors compared by Hamming distance, or learned floating-point descriptors), then match with mutual nearest neighbours and Lowe's ratio test, or with learned matchers that reason jointly over both images with attention (SuperGlue, LightGlue) or produce dense correspondences (LoFTR, RoMa). Learned components are more robust to illumination and viewpoint change and are now standard for relocalisation and loop closure; for frame-to-frame tracking at high rate on embedded hardware, KLT and FAST remain common because they are cheap and their failure modes are well understood. Feature **distribution** matters as much as count: features concentrated in one image region give poorly conditioned pose estimates, so detectors enforce a grid or a minimum spacing.

**Direct methods** minimise the photometric error of pixels with gradient over the poses and inverse depths. Direct sparse odometry (Engel, Koltun and Cremers, 2018) models image formation as $I(x)=G\big(t\thinspace V(x)\thinspace B(x)\big)$, with $G$ the camera's response function, $V$ the lens vignetting, $t$ the exposure time and $B$ the scene irradiance; after $G$ and $V$ are calibrated photometrically, the residual between a pixel $p$ in frame $i$ and its projection $p'$ in frame $j$ is $(I_j[p']-b_j)-\frac{t_je^{a_j}}{t_ie^{a_i}}(I_i[p]-b_i)$, with per-frame affine brightness parameters $a,b$ estimated jointly with the poses. Without that calibration, auto-exposure changes violate brightness constancy and the method fails. Direct methods use edges and weak texture that feature methods ignore and are accurate when calibrated, but they have a narrower basin of convergence and are sensitive to rolling shutter and timing.

**Two-view geometry for odometry.** For calibrated cameras, the essential matrix $`E=[t]_\times R`$ satisfies $x_2^\top Ex_1=0$ for normalised image points. It has five degrees of freedom; the **five-point algorithm** (Nistér, 2004) solves the minimal problem and is used inside RANSAC; the **eight-point algorithm** solves linearly for $E$ (or $F$ for uncalibrated cameras) after Hartley's normalisation of coordinates, which is required for numerical accuracy, and projects onto the essential manifold by setting the singular values to $(1,1,0)$. Decomposing $E=U\mathrm{diag}(1,1,0)V^\top$ gives two rotations, $UWV^\top$ and $UW^\top V^\top$ with $W$ a 90-degree rotation about $z$, and translation $\pm u_3$; the correct one of the four combinations is the one that puts triangulated points in front of both cameras (the cheirality test). The translation's scale is lost. Given 3D points, **perspective-$`n`$-point** solves for the pose from three points (P3P, up to four solutions) inside RANSAC, then refines by Gauss–Newton on the reprojection error, which is how trackers localise against a map. For planar scenes, the **homography** $H=K(R+tn^\top/d)K^{-1}$ relates the views; it decomposes into up to four solutions, two physically valid (Faugeras and Lustman, 1988; Malis and Vargas, 2007). ORB-SLAM initialises by computing both a homography and a fundamental matrix and choosing by a score, because the essential matrix is degenerate for planar scenes and for pure rotation, where the translation is zero and the epipolar constraint vanishes.

**RANSAC** needs enough iterations to draw at least one all-inlier minimal sample with probability $p$: if the inlier ratio is $w$ and the sample size $s$, then $N=\log(1-p)/\log(1-w^s)$. For $p=0.99$ and $s=5$, $N$ is 26 at $w=0.7$, 146 at $w=0.5$ and 1,893 at $w=0.3$; for the eight-point algorithm at $w=0.3$ it is about 70,000, and for a three-point solver at $w=0.1$ it is 4,603. This is why minimal solvers with small $s$ matter and why IMU priors that reduce the problem to two points (rotation known) or one point (planar motion) are used. Modern variants score hypotheses by robust likelihoods (MSAC, MAGSAC++), refine with local optimisation (LO-RANSAC), and sample good matches first (PROSAC).

## SLAM systems

**Simultaneous localisation and mapping** builds a map while localising in it. A complete visual SLAM system (for example ORB-SLAM3; Campos et al., 2021) has a tracking thread (estimate the current pose against the local map), a local mapping thread (create landmarks and run local bundle adjustment over recent keyframes), and a loop-closing thread (detect revisits with place recognition, typically a bag of visual words over descriptors as in DBoW2, verify geometrically, and run pose-graph optimisation and global bundle adjustment). Keyframe selection controls the map's size; map points are culled when they are rarely observed; and **relocalisation** recovers when tracking is lost. Learned components increasingly replace parts of the pipeline: learned features and matchers for robustness under illumination change, learned depth priors for monocular scale, and end-to-end systems such as DROID-SLAM (Teed and Deng, 2021) that iterate learned dense correspondences with a differentiable bundle adjustment layer.

Failure modes are the substance of the job. Low texture (white walls), repetitive structure (corridors, fences) and dynamic objects (people, vehicles) corrupt data association; fast motion and low light blur images; rolling-shutter cameras expose rows at different times, so fast motion distorts geometry unless the model accounts for it; auto-exposure changes break photometric methods; and wrong loop closures (perceptual aliasing) can corrupt the entire map, so loop closures are verified geometrically and back ends use robust losses or switchable constraints that can reject them.

### Learned and foundation-model SLAM, 2021–2026

Learning has entered SLAM in three waves, and an interviewer for a research role expects a candidate to place recent systems in this landscape and to say what each still lacks.

**Learned components inside classical pipelines.** Learned features and matchers (SuperPoint, LightGlue), learned place recognition (NetVLAD; AnyLoc, which aggregates DINOv2 features without task-specific training; Keetha et al., 2023), learned monocular depth used as a prior or a factor, and learned inertial odometry, which regresses displacement and its uncertainty from a window of IMU data and fuses it in an EKF for pedestrians (TLIO; Liu et al., 2020). In 2026 this remains the dominant production pattern: the estimator is classical and its behaviour can be analysed, and learning improves its inputs. Monocular VIO with metric depth priors from foundation depth models is an active example (MDE-VIO, arXiv:2602.11323, located during this revision and not read in full).

**Differentiable optimisation with learned updates.** DROID-SLAM (Teed and Deng, 2021) iterates a recurrent network that predicts dense optical-flow corrections and confidence weights, followed by a differentiable dense bundle-adjustment layer over poses and inverse depths, trained end to end on synthetic data; DPVO and DPV-SLAM (Teed, Lipson and Deng, 2023; Lipson, Teed and Deng, 2024) make it sparse and much cheaper. These systems are far more robust than feature pipelines on hard sequences but need a GPU and lack the explicit uncertainty and IMU integration of filter-based VIO.

**Geometric foundation models.** DUSt3R and MASt3R regress dense pointmaps for an image pair in a common frame, with confidences, without known intrinsics; VGGT (Wang et al., 2025) regresses cameras, depth and point maps for many frames in one forward pass. Systems built on them treat the network as a front end and keep a classical back end: MASt3R-SLAM (Murai, Dexheimer and Davison, 2025) runs in real time with Sim(3) pose-graph optimisation and loop closure on MASt3R's two-view predictions; VGGT-SLAM (Maggio, Lim and Carlone, 2025) aligns VGGT submaps and found that for uncalibrated feed-forward submaps a similarity transform is not enough, so it optimises submap alignments on the projective group SL(4); VGGT-SLAM 2.0 (arXiv:2601.19887, January 2026) reports a redesigned factor graph that removes the high-dimensional drift and planar degeneracy of the first version, and real-time operation on an embedded GPU. Dense Gaussian-splatting SLAM (SplaTAM, MonoGS, both 2024) optimises a photorealistic map jointly with poses, trading accuracy and speed for a renderable representation. On the multi-sensor side, OKVIS2-X (arXiv:2510.04612), an extension of the OKVIS2 system of Leutenegger and colleagues, combines a classical keyframe VIO with dense depth, lidar and GNSS. Several of these 2025–2026 claims come from the papers' abstracts and have not been independently reproduced here.

**What remains open,** and is a good research-interview discussion: calibrated uncertainty for learned front ends (the networks' confidences are not probabilities, so fusing them with an IMU in a filter needs calibration); metric scale and gravity, which purely visual foundation models do not provide; real-time operation on embedded power budgets; the absence of the guarantees, such as consistency and observability, that classical estimators can be analysed for; and evaluation, since many learned systems are benchmarked on the same handful of datasets they were tuned on.

## Camera models and calibration

The pinhole model projects a point in camera coordinates to normalised coordinates $(X/Z,Y/Z)$ and then to pixels with the intrinsic matrix $K$ (focal lengths, principal point, rarely skew). Real lenses add **distortion**. The Brown–Conrady model multiplies normalised coordinates by a radial polynomial $1+k_1r^2+k_2r^4+k_3r^6$ and adds tangential terms; wide-angle and fisheye lenses need models such as Kannala–Brandt (equidistant projection with polynomial corrections) or the unified and double-sphere models. Distortion is easy to apply and harder to invert; undistortion is commonly solved by fixed-point iteration $x\leftarrow x_d/(1+k_1r^2+k_2r^4)$. In the laboratory, for a strongly distorting lens over normalised coordinates up to 0.6 (a wide field), one iteration leaves errors of 22.3 pixels at a focal length of 800, three iterations 2.0 pixels and ten iterations below a thousandth of a pixel. Production code precomputes undistortion maps once per camera and uses lookups.

```python
k1, k2 = -0.28, 0.07
def distort(xn): r2 = (xn ** 2).sum(-1, keepdims=True); return xn * (1 + k1 * r2 + k2 * r2 ** 2)
def undistort(xd, iters):
    x = xd.copy()
    for _ in range(iters): r2 = (x ** 2).sum(-1, keepdims=True); x = xd / (1 + k1 * r2 + k2 * r2 ** 2)
    return x
pts = rng.uniform(-0.6, 0.6, (1000, 2))
for iters in (1, 3, 10):
    err = np.abs(undistort(distort(pts), iters) - pts).max() * 800       # pixels at f = 800
    print("undistortion with %2d fixed-point iterations: max error %.3f px" % (iters, err))
```

**Intrinsic calibration** observes a known target (a checkerboard or a grid of fiducial markers) from many poses and estimates intrinsics, distortion and target poses by nonlinear least squares, initialised in closed form from homographies (Zhang, 2000). Good practice covers the whole image, including corners where distortion is largest, includes tilted views (fronto-parallel views do not constrain focal length well), checks the reprojection error distribution across the image rather than only its mean, and validates on held-out images. **Extrinsic** calibration between cameras, and between cameras and IMU, estimates relative poses; **camera–IMU calibration** (as in Kalibr; Furgale et al., 2013) estimates the rotation and translation between sensors and the **time offset** between their clocks, which matters because an offset of a few milliseconds during fast rotation produces large errors. Many systems estimate the time offset online as part of the state. Calibration drifts with temperature, shocks and lens focus changes, so deployed systems monitor reprojection residuals and recalibrate or estimate parameters online.

**Zhang's method, derived.** A planar target at $Z=0$ maps to the image by the homography $H=\lambda K[r_1\ r_2\ t]$, where $r_1,r_2$ are the first two columns of the target's rotation. Since $r_1$ and $r_2$ are orthonormal, writing $h_1,h_2$ for the columns of $H$ and $\omega=K^{-\top}K^{-1}$ (the image of the absolute conic) gives two linear constraints per view: $h_1^\top\omega h_2=0$ and $h_1^\top\omega h_1=h_2^\top\omega h_2$. The symmetric $\omega$ has five unknowns with zero skew, so three views in general position determine it, $K$ follows by Cholesky factorisation of $\omega$, and the extrinsics of each view by $r_1=\lambda K^{-1}h_1$, $r_2=\lambda K^{-1}h_2$, $r_3=r_1\times r_2$, $t=\lambda K^{-1}h_3$, re-orthonormalised. The closed form ignores distortion and noise; it initialises the nonlinear refinement over all parameters. The constraints also explain the advice to tilt the target: for views related by rotation about the optical axis only, the constraints are degenerate and the focal length is not determined.

**Camera–IMU time offset.** Camera timestamps usually lag the true exposure time by a roughly constant offset $t_d$ (exposure, readout and transfer), and an error $\delta t$ during rotation at rate $\omega$ is an attitude error $\omega\thinspace\delta t$. Online estimation (Li and Mourikis, 2014; VINS-Mono's variant shifts the feature observations) adds $t_d$ to the state: a feature observed at stamped time $t$ is predicted at $t-t_d$, and to first order its image position moves with the feature's image velocity, $u(t-t_d)\approx u(t)-\dot u\thinspace t_d$, which gives the Jacobian with respect to $t_d$. Offline, a quick estimate correlates the angular rate from the gyroscope with the rate implied by consecutive camera rotations. The laboratory does this for 60 seconds of motion with a true offset of 12.3 ms. Interpolating the raw 200 Hz gyroscope at the shifted camera times gives 13.25 ms, and 13.1 to 13.3 ms across other random seeds, a consistent bias of about 0.8 to 0.9 ms: the noise variance of a linearly interpolated sample depends on where it falls between two IMU samples (it is smallest midway), so the cost function contains a ripple that pulls the minimum. Smoothing the gyroscope with a centred moving average before interpolation, which introduces no phase shift, removes the bias and gives 12.0 ms here and 12.0 to 12.4 ms across seeds. The offset matters: uncorrected, 12.3 ms at 3 rad/s is a 2.1-degree attitude error, 18 pixels at a focal length of 500.

```python
rt_ = np.random.default_rng(1564)
td_true, f_imu, f_cam, T_rec = 0.0123, 200.0, 30.0, 60.0          # camera stamps lag the IMU clock by 12.3 ms
def omega_true(t): return np.c_[2.0 * np.sin(2.1 * t) * np.sin(0.37 * t), 1.5 * np.cos(1.3 * t + 0.4 * np.sin(0.9 * t)), 1.0 * np.sin(3.1 * t)]
t_imu = np.arange(0, T_rec, 1 / f_imu); gyro = omega_true(t_imu) + rt_.normal(0, 0.02, (len(t_imu), 3))
t_cam = np.arange(0, T_rec, 1 / f_cam)
cam_rate = omega_true(t_cam[:-1] + 0.5 / f_cam) + rt_.normal(0, 0.02, (len(t_cam) - 1, 3))   # from consecutive camera rotations
cam_stamp = t_cam[:-1] + 0.5 / f_cam + td_true
def offset_cost(td, gy):
    tq = cam_stamp - td; ok = (tq > 0) & (tq < T_rec - 0.01)
    g_ = np.c_[[np.interp(tq[ok], t_imu, gy[:, i]) for i in range(3)]].T
    return np.mean(np.sum((g_ - cam_rate[ok]) ** 2, 1))
from scipy.optimize import minimize_scalar
kern = np.ones(9) / 9                                               # centred 45 ms moving average: no phase shift
gyro_s = np.c_[[np.convolve(gyro[:, i], kern, mode='same') for i in range(3)]].T
for label, gy in (("raw gyro", gyro), ("smoothed gyro", gyro_s)):
    grid = np.arange(-0.05, 0.05, 0.001); i0 = np.argmin([offset_cost(x, gy) for x in grid])
    td = minimize_scalar(lambda x: offset_cost(x, gy), bounds=(grid[i0] - 0.002, grid[i0] + 0.002), method='bounded', options={'xatol': 1e-6}).x
    print("time offset estimated with the %-13s %.2f ms (true %.1f ms)" % (label + ":", 1e3 * td, 1e3 * td_true))
print("an uncorrected 12.3 ms offset at 3 rad/s: %.1f degrees, %.0f px at f = 500" % (math.degrees(3 * td_true), 500 * 3 * td_true))
```

**Rolling shutter and continuous time.** A rolling-shutter sensor exposes row $v$ at time $t_0+v\thinspace t_r$, with line delay $t_r$ (a full readout of 10 to 30 ms is typical), so during motion each row has its own pose. Discrete-time estimators approximate the pose of row $v$ by $T(t_0)\exp\big((v\thinspace t_r)\thinspace\xi^\wedge\big)$ with a constant-velocity twist $\xi$ estimated in the state. **Continuous-time** estimators represent the trajectory as a function, which also handles asynchronous sensors (lidar points, events, IMU) without interpolation hacks. The common choice is a **cumulative cubic B-spline on the Lie group** (Lovegrove, Patron-Perez and Sibley, 2013; Sommer et al., 2020), $T(u)=T_{i}\prod_{j=1}^{3}\exp\big(\tilde B_j(u)\thinspace\Omega_{i+j}\big)$ with $\Omega_{i+j}=\log(T_{i+j-1}^{-1}T_{i+j})$ and cumulative basis functions $\tilde B_j$: it is $C^2$, so angular velocity and acceleration are analytic and IMU measurements become residuals on the spline's derivatives, and each time depends on only four control poses, keeping the problem sparse. Gaussian-process trajectory priors (Barfoot, Tong and Särkkä, 2014) achieve the same with a white-noise-on-acceleration prior that yields a sparse, exactly interpolable posterior. The knot spacing trades smoothness against the ability to follow aggressive motion.

**Event cameras** report, per pixel and asynchronously with microsecond resolution, an event $(x,y,t,\pm)$ whenever the log intensity changes by a contrast threshold $C$ (typically 0.1 to 0.5): $\log I(x,t)-\log I(x,t_\text{last})=\pm C$. Linearising, an edge moving with image velocity $\dot u$ produces events at a rate proportional to $-\nabla\log I\cdot\dot u$, so events encode motion and edges, not intensity. They have no motion blur and a dynamic range above 120 dB, and they fail in static scenes, where nothing changes. Estimators use them either as a continuous-time measurement stream (event-based VIO with splines) or by **contrast maximisation** (Gallego, Rebecq and Scaramuzza, 2018): warp events by a candidate motion to a reference time and choose the motion that makes the image of warped events sharpest.

## Robustness and data association

Least squares is fragile: a single wrong correspondence can pull the solution far away because its squared residual dominates. **Robust losses** (Huber, Cauchy, Tukey) grow more slowly for large residuals and are minimised by **iteratively reweighted least squares**, which downweights large residuals at each iteration. In the laboratory, a line fit with 15 percent gross outliers gives slope and intercept 1.85 and 3.60 by least squares, but 1.98 and 1.20 with Huber weights (truth 2 and 1). Robust losses need a reasonable initialisation and are combined with outlier rejection: random sample consensus for geometric models, chi-square gating of innovations in filters, and consistency checks between sensors.

```python
xsamp = rng.uniform(0, 10, 100); ysamp = 2 * xsamp + 1 + rng.normal(0, 0.2, 100)
ysamp[:15] += rng.uniform(5, 20, 15)                    # 15% gross outliers
A = np.c_[xsamp, np.ones(100)]
ls = np.linalg.lstsq(A, ysamp, rcond=None)[0]
w = np.ones(100); hub = ls
for _ in range(30):
    rres = ysamp - A @ hub; dlt = 0.5
    w = np.where(np.abs(rres) <= dlt, 1.0, dlt / np.abs(rres))
    hub = np.linalg.lstsq(A * np.sqrt(w)[:, None], ysamp * np.sqrt(w), rcond=None)[0]
print("slope/intercept: least squares %.2f/%.2f, Huber IRLS %.2f/%.2f (truth 2/1)" % (*ls, *hub))
```

**Influence and choice of loss.** For an M-estimator minimising $\sum\rho(r_i)$, IRLS uses weights $w(r)=\rho'(r)/r$. Huber's loss is quadratic up to a threshold $\delta$ and linear beyond, $w=\min(1,\delta/|r|)$: convex, so it has a unique minimum, but an outlier's influence $\rho'(r)$ stays at $\delta$ however large $r$ is, so many outliers still bias the solution. Cauchy's loss $\rho=\tfrac{c^2}2\log(1+r^2/c^2)$ has influence decaying as $1/r$; Geman–McClure and the truncated least squares (TLS) loss $\rho=\min(r^2,\bar c^2)$ have redescending influence that falls to zero, so gross outliers are ignored entirely, but the losses are non-convex and IRLS from a poor start converges to a wrong local minimum. Thresholds are set in units of the noise standard deviation, for example $\bar c$ at the 99th percentile of the inlier residual distribution (for a 3D residual, $\bar c^2=\chi^2_{3,0.99}\sigma^2\approx11.3\sigma^2$).

**Graduated non-convexity** (Black and Rangarajan, 1996; Yang et al., 2020) gets the robustness of TLS without its initialisation sensitivity. It replaces the loss by a family $\rho_\mu$ that is convex for one value of the control parameter and approaches the true loss as $\mu$ moves, and it alternates a weighted least-squares solve with a closed-form weight update while gradually increasing non-convexity. For TLS, with $\mu$ increasing from $\mu_0=\bar c^2/(2r_\text{max}^2-\bar c^2)$ by a factor of about 1.4 per iteration, the weight of a residual $r$ is 1 if $r^2\le\frac{\mu}{\mu+1}\bar c^2$, 0 if $r^2\ge\frac{\mu+1}{\mu}\bar c^2$, and $\bar c\sqrt{\mu(\mu+1)}/|r|-\mu$ in between. GNC needs only a non-minimal solver for the weighted problem (here, weighted Kabsch registration), no initial guess, and no random sampling, and it is used for registration, pose-graph optimisation with bad loop closures, and shape alignment. **Certifiable** robust solvers (TEASER++; Yang, Shi and Carlone, 2021) go further and return a certificate of global optimality for registration with up to 99 percent outliers by decoupling scale, rotation and translation and using maximum-clique pruning of inconsistent correspondences.

The laboratory registers two point sets of 200 correspondences with 1 cm noise and an increasing fraction of random outliers, over 20 trials each, comparing least squares, Huber IRLS, GNC with TLS, and RANSAC with 1,000 three-point hypotheses. Least squares fails at 30 percent outliers (median rotation error 7.6 degrees); Huber survives 30 and 70 percent with errors of 0.2 and 0.7 degrees but fails at 90 percent (24.7 degrees); GNC-TLS and RANSAC both reach the noise floor up to 70 percent (0.09 degrees at 30 percent, 0.14 degrees at 70 percent). At 90 percent, GNC succeeds in 13 of 20 trials and RANSAC in only 9: with $w=0.1$ and $s=3$, the formula above asks for 4,603 iterations, and 1,000 give a success probability of $1-(1-10^{-3})^{1000}\approx0.63$. At 95 percent GNC succeeds in 9 of 20 trials and RANSAC in 1, which is where certifiable methods with correspondence pruning, or better correspondences, are needed.

```python
def kabsch(A, B, w):
    """Weighted least-squares R, t minimising sum w_i |R a_i + t - b_i|^2 (Arun et al. / Umeyama, via SVD)."""
    w = w / w.sum(); ma, mb = w @ A, w @ B
    U, _, Vt = np.linalg.svd(((A - ma) * w[:, None]).T @ (B - mb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ D @ U.T
    return R, mb - R @ ma
def irls_register(A, B, weight_fn, iters=50):
    w = np.ones(len(A))
    for _ in range(iters):
        R, t = kabsch(A, B, w + 1e-12); w = weight_fn(np.linalg.norm(A @ R.T + t - B, axis=1))
    return R, t
def gnc_tls(A, B, cbar, factor=1.4, max_iter=100):
    R, t = kabsch(A, B, np.ones(len(A))); r2 = np.sum((A @ R.T + t - B) ** 2, 1)
    mu = cbar ** 2 / max(2 * r2.max() - cbar ** 2, 1e-9)
    for _ in range(max_iter):
        lo, hi = mu / (mu + 1) * cbar ** 2, (mu + 1) / mu * cbar ** 2
        w = np.where(r2 <= lo, 1.0, np.where(r2 >= hi, 0.0, cbar * np.sqrt(mu * (mu + 1) / np.maximum(r2, 1e-30)) - mu))
        R, t = kabsch(A, B, w + 1e-12); r2 = np.sum((A @ R.T + t - B) ** 2, 1)
        if np.all((w < 1e-6) | (w > 1 - 1e-6)) and mu > 1e3: break
        mu *= factor
    return R, t
def ransac_register(A, B, thr, iters, rs):
    best = (0, None)
    for _ in range(iters):
        idx = rs.choice(len(A), 3, replace=False); R, t = kabsch(A[idx], B[idx], np.ones(3))
        inl = np.linalg.norm(A @ R.T + t - B, axis=1) < thr
        if inl.sum() > best[0]: best = (inl.sum(), inl)
    return kabsch(A[best[1]], B[best[1]], np.ones(best[1].sum()))
rg = np.random.default_rng(1559); Nreg, sig_reg = 200, 0.01
for frac in (0.3, 0.7, 0.9, 0.95):
    errs = np.zeros((20, 4))
    for trial in range(20):
        Rt_, tt_ = so3_exp(rg.normal(size=3)), rg.normal(size=3)
        A_ = rg.uniform(-1, 1, (Nreg, 3)); B_ = A_ @ Rt_.T + tt_ + rg.normal(0, sig_reg, (Nreg, 3))
        k = int(frac * Nreg); B_[:k] = rg.uniform(-2, 2, (k, 3)) + tt_                # gross outliers
        sols = [kabsch(A_, B_, np.ones(Nreg)), irls_register(A_, B_, lambda r: np.minimum(1, 0.05 / np.maximum(r, 1e-12))),
                gnc_tls(A_, B_, cbar=5 * sig_reg * math.sqrt(3)), ransac_register(A_, B_, 5 * sig_reg * math.sqrt(3), 1000, rg)]
        errs[trial] = [math.degrees(np.linalg.norm(so3_log(R.T @ Rt_))) for R, _ in sols]
    print("%2d%% outliers, median rotation error (deg): LS %.2f | Huber %.2f | GNC-TLS %.3f | RANSAC %.3f; successes (<5 deg) GNC %d/20, RANSAC %d/20"
          % (100 * frac, *np.median(errs, 0), (errs[:, 2] < 5).sum(), (errs[:, 3] < 5).sum()))
```

## Lidar and multi-sensor odometry

Lidar measures geometry directly, with centimetre range accuracy to 100 metres or more, independent of lighting, and is the primary sensor of most autonomous vehicles and many mobile robots. Its estimation problems differ from vision: there are no features to track in the usual sense, the scan is captured while the sensor moves, and some environments are geometrically degenerate.

**Iterative closest point.** ICP (Besl and McKay, 1992; Chen and Medioni, 1992) aligns a source scan to a target by alternating two steps: associate each source point with its nearest target point, then solve for the rigid transform that minimises the residuals of those pairs, until convergence. With **point-to-point** residuals $\lVert Rs_i+t-d_i\rVert^2$, the transform has a closed form: centre both sets, form the cross-covariance $W=\sum(s_i-\bar s)(d_i-\bar d)^\top$, take its SVD $W=U\Sigma V^\top$, and set $R=V\mathrm{diag}(1,1,\det(VU^\top))U^\top$ and $t=\bar d-R\bar s$ (Arun, Huang and Blostein, 1987; the determinant correction prevents reflections). With **point-to-plane** residuals $\big((Rs_i+t-d_i)\cdot n_i\big)^2$, using the target's surface normals, the residual ignores sliding along the surface, which is where point-to-point wastes iterations, and convergence is much faster near the solution. It has no closed form, but linearising the rotation, $`R\approx(I+[\delta\theta]_\times)R_k`$, makes each residual linear in $(\delta\theta,\delta t)$ with Jacobian row $\big((s_i'\times n_i)^\top,\ n_i^\top\big)$, so each iteration is a $6\times6$ least-squares solve. Generalised ICP (Segal, Haehnel and Thrun, 2009) models both scans' local surfaces as Gaussians and becomes plane-to-plane. ICP's basin of convergence is limited by the nearest-neighbour association: it needs an initial guess within roughly the scale of the geometry, from IMU or wheel odometry or a constant-velocity model, and global registration with features (FPFH) plus robust solvers such as GNC or TEASER++ when no guess exists. Correspondences are rejected by distance thresholds and normal compatibility, and robust kernels are standard. Normals are estimated by principal component analysis of each point's neighbourhood: the eigenvector of the smallest eigenvalue of the local covariance.

**Degeneracy.** In a long corridor, a tunnel or open terrain, some motions do not change any point-to-plane residual: translating along a corridor whose walls, floor and ceiling are all parallel to the motion. The $6\times6$ Hessian $\sum J_i^\top J_i$ then has a zero (or tiny) eigenvalue, and its eigenvector is the degenerate direction. Zhang, Kaess and Singh (2016) detect this by thresholding the eigenvalues and solve only in the well-constrained subspace, leaving the degenerate direction to the motion prior; this is the principled version of "trust the IMU and wheels along the corridor". The same eigen-analysis is used to monitor localisation integrity.

The laboratory aligns two scans of a box-shaped room displaced by 0.51 m and rotated by 9 degrees. Point-to-point ICP needs 11 iterations to reach 1 cm translation error, point-to-plane 2. For a corridor with only side walls, floor and ceiling, the smallest eigenvalue of the point-to-plane Hessian is zero to machine precision, and its eigenvector is pure translation along the corridor; for the room, the smallest eigenvalue is 0.12 of the largest.

```python
from scipy.spatial import cKDTree
ric = np.random.default_rng(1560)
def box_scan(n, corridor=False):
    pts, nrm = [], []
    L = (40.0, 3.0, 3.0) if corridor else (8.0, 6.0, 3.0)
    faces = [(1, -1), (1, 1), (2, -1), (2, 1)] + ([] if corridor else [(0, -1), (0, 1)])
    for axis, sgn in faces:
        Pp = ric.uniform(-0.5, 0.5, (n, 3)) * L; Pp[:, axis] = sgn * L[axis] / 2
        nv = np.zeros(3); nv[axis] = -sgn; pts.append(Pp); nrm.append(np.tile(nv, (n, 1)))
    return np.vstack(pts), np.vstack(nrm)
def icp(src, dst, dst_n, plane, iters=30):
    tree = cKDTree(dst); R, t = np.eye(3), np.zeros(3); hist = []
    for _ in range(iters):
        S = src @ R.T + t; _, j = tree.query(S)
        if plane:                                       # linearised point-to-plane step over a small twist
            nn = dst_n[j]; J = np.c_[np.cross(S, nn), nn]; r = np.sum((S - dst[j]) * nn, 1)
            dx = np.linalg.solve(J.T @ J, -J.T @ r); dR = so3_exp(dx[:3]); R, t = dR @ R, dR @ t + dx[3:]
        else:                                           # closed-form point-to-point step
            Rk, tk = kabsch(S, dst[j], np.ones(len(S))); R, t = Rk @ R, Rk @ t + tk
        hist.append(t.copy())
    return hist
R_icp, t_icp = so3_exp(np.array([0.02, -0.03, 0.15])), np.array([0.4, -0.3, 0.1])
dst, dst_n = box_scan(1500)
src = (dst[ric.permutation(len(dst))[:3000]] - t_icp) @ R_icp + ric.normal(0, 0.01, (3000, 3))   # (R_icp, t_icp) maps src to dst
for plane in (False, True):
    err = [np.linalg.norm(t - t_icp) for t in icp(src, dst, dst_n, plane)]
    print("%-14s translation error after 1, 5, 30 iterations: %.3f, %.3f, %.4f m; below 1 cm from iteration %d"
          % ("point-to-plane" if plane else "point-to-point", err[0], err[4], err[-1], next(k + 1 for k, e in enumerate(err) if e < 0.01)))
for corr in (False, True):
    Pp, Nn_ = box_scan(1500, corridor=corr); J = np.c_[np.cross(Pp, Nn_), Nn_]; ev, V = np.linalg.eigh(J.T @ J)
    print("%-8s smallest/largest Hessian eigenvalue %.1e, weakest direction (rotation xyz, translation xyz) %s"
          % ("corridor" if corr else "room", ev[0] / ev[-1], np.round(np.abs(V[:, 0]), 2)))
```

**Motion distortion.** A spinning lidar takes 100 ms per revolution, during which a vehicle at 20 m/s moves 2 metres, so each point must be transformed to a common time using the motion over the sweep, from the IMU or from the previous odometry estimate ("deskewing"). Uncorrected, the scan is warped and ICP converges to a biased pose.

**LOAM and its descendants.** LOAM (Zhang and Singh, 2014) extracts edge points (high local curvature) and planar points (low curvature) from each scan line, matches edges to lines and planes to planes in the map, and splits the problem into a fast, rough odometry at scan rate and a slower, accurate mapping step. LeGO-LOAM added ground segmentation for ground vehicles, and LIO-SAM (Shan et al., 2020) put lidar odometry, preintegrated IMU, GNSS and loop closures into an iSAM2 factor graph. **FAST-LIO2** (Xu et al., 2022) is a tightly coupled **iterated error-state Kalman filter**: IMU propagation, deskewing by backward propagation through the sweep, and a measurement update that registers raw points (no feature extraction) to the map by point-to-plane residuals, iterated to convergence, with the map in an incremental k-d tree (ikd-Tree) that supports insertion and deletion. Its Kalman gain is computed in a form whose cost scales with the state dimension rather than with the thousands of residuals. KISS-ICP (Vizzo et al., 2023) showed that point-to-point ICP with careful deskewing, adaptive thresholds and voxel downsampling is competitive without an IMU. These are the systems interviewers in robotics and autonomous driving expect a candidate to describe and compare.

**Other sensors.** **Wheel odometry** gives velocity in the body frame and is fused as a velocity or preintegrated relative-pose factor; slip violates its model, so it is gated by consistency with the IMU, and the planar-motion constraint of ground vehicles adds observability. **GNSS** can be fused loosely, as position and velocity fixes with reported covariances that must not be trusted blindly (multipath in cities produces confident errors of tens of metres), or tightly, as raw pseudorange and carrier-phase measurements with clock-bias states, which uses even fewer than four satellites; RTK reaches centimetre accuracy with a base station. GNSS makes global position and yaw observable and is the standard fix for VIO's unobservable directions outdoors, after estimating the transformation between the odometry frame and the Earth frame. **Magnetometers** give yaw indoors but are disturbed by steel and motors. **Radar** measures range and Doppler velocity through rain, fog and dust; the Doppler measurement of static points gives the ego-velocity directly, which makes 4D imaging radar attractive for odometry in degraded conditions. **Ultra-wideband** ranging gives decimetre ranges to anchors and is fused as range factors.

## Maps for localisation and planning

The map an estimator builds depends on its use. **Sparse landmark maps** (3D points with descriptors) serve relocalisation and loop closure. **Occupancy grids** (Elfes, 1989) store, per cell, the log-odds $l=\log\frac{p}{1-p}$ of being occupied; under an independence assumption, Bayes' rule becomes addition, $l\leftarrow l+\log\frac{p(\text{occ}\mid z)}{1-p(\text{occ}\mid z)}-l_0$, with an inverse sensor model that marks cells along a ray as free and the endpoint as occupied. The log-odds are clamped to a range, as in OctoMap (Hornung et al., 2013), which stores them in an octree; otherwise a cell observed occupied for a long time needs as many free observations to change, and moving objects leave permanent ghosts. **Truncated signed distance fields** (Curless and Levoy, 1996; KinectFusion, Newcombe et al., 2011) store per voxel a running weighted average of the signed distance to the nearest surface along the sensor ray, truncated to a band $\pm\tau$ around the surface, $D\leftarrow(WD+w\thinspace d)/(W+w)$, $W\leftarrow\min(W+w,W_\text{max})$; the surface is the zero level set, extracted as a mesh by marching cubes. Averaging many noisy depth maps gives surfaces far more accurate than any single one, and the weight cap lets the map adapt to change. Voxel hashing (Nießner et al., 2013) stores only voxels near surfaces. **Euclidean signed distance fields** (ESDFs) store the distance to the nearest obstacle everywhere, which planners need for collision costs and gradients; Voxblox (Oleynikova et al., 2017) computes them incrementally from a TSDF. **Meshes**, **surfels**, and recently **Gaussian splats** and neural fields give compact or photorealistic maps. For long-term operation, maps must handle change (seasons, furniture), and large maps are divided into submaps that can be moved rigidly when a loop closure corrects their poses, rather than re-integrating all the data.

The laboratory fuses 100 depth measurements with 1 cm noise along one ray into a TSDF with 1 cm voxels and a weight cap of 64: the surface estimate improves from 6.5 mm error after one frame to 3.5 mm after ten and 2.1 mm after a hundred, consistent with averaging the noise over the capped weight ($1\text{ cm}/\sqrt{64}\approx1.3$ mm). The second part shows why log-odds are clamped: a cell occupied by a parked car for 500 scans needs 1,045 free observations to flip without clamping, and 9 with a clamp at 3.5.

```python
rmp = np.random.default_rng(1562)
vox = np.arange(1.8, 2.2, 0.01); surf, trunc = 2.003, 0.05          # voxels every 1 cm along a ray
Dv = np.zeros_like(vox); Wv = np.zeros_like(vox)
def zero_crossing(D, W):
    ok = W > 0; i = np.where(ok[:-1] & ok[1:] & (D[:-1] > 0) & (D[1:] <= 0))[0][0]
    return vox[i] + 0.01 * D[i] / (D[i] - D[i + 1])                  # interpolated zero level
for k in range(1, 101):
    sdf = surf + rmp.normal(0, 0.01) - vox                           # projective signed distance
    m = sdf > -trunc                                                 # no update far behind the surface
    d = np.clip(sdf / trunc, -1, 1)
    Dv[m] = (Wv[m] * Dv[m] + d[m]) / (Wv[m] + 1); Wv[m] = np.minimum(Wv[m] + 1, 64)
    if k in (1, 10, 100): print("TSDF after %3d frames: surface at %.4f m (true %.3f)" % (k, zero_crossing(Dv * trunc, Wv), surf))
l_occ, l_free = math.log(0.7 / 0.3), math.log(0.4 / 0.6)
for clamp in (None, 3.5):
    L = 0.0
    for _ in range(500): L = L + l_occ if clamp is None else min(L + l_occ, clamp)
    n = 0
    while L > 0: L = L + l_free if clamp is None else max(L + l_free, -clamp); n += 1
    print("log-odds clamp %-4s: free observations needed after the car leaves: %d" % (clamp, n))
```

**Place recognition and relocalisation.** Loop closure and relocalisation start by retrieving candidate places: bags of binary words over ORB descriptors (DBoW2) with an inverted index, or global descriptors from networks (NetVLAD, and foundation-model features as in AnyLoc), compared by nearest-neighbour search. Candidates are verified geometrically (essential matrix or PnP with RANSAC, then a minimum inlier count) and, in sequences, temporally. For lidar, Scan Context encodes a scan as a polar height grid that is rotation-searchable. Precision matters more than recall: a missed loop costs some drift, a false loop can destroy the map.

## Observability and scale

A single camera cannot measure metric scale: multiplying every point and the camera translation by the same factor leaves every projection unchanged, which the laboratory verifies. Scale must come from another source: an IMU's accelerometer (VIO), a second camera with a known baseline (stereo), wheel odometry, a depth sensor, a known object size, or a learned metric-depth prior with its own uncertainty. The general principle is that before designing an estimator one should determine which quantities the sensors can determine and under what motions, because an estimator will happily report confident values for unobservable quantities if its model or linearisation allows it.

```python
Kc = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1.0]])
X = rng.uniform([-2, -2, 4], [2, 2, 8], (50, 3)); tcam = np.array([0.3, 0.0, 0.1])
proj = lambda X, t: (lambda u: u[:, :2] / u[:, 2:])((X + t) @ Kc.T)
for s in (0.5, 3.0):
    assert np.allclose(proj(X, tcam), proj(s * X, s * tcam))
print("scaling points and translation by any s leaves projections identical: scale needs an IMU, stereo or a known size")
```

## Evaluating odometry and SLAM

Trajectory errors are meaningful only after the estimate and the ground truth are expressed in the same frame, and the alignment must remove exactly the unobservable degrees of freedom, no more. **Absolute trajectory error** (ATE; Sturm et al., 2012) aligns the whole estimated trajectory to ground truth by the least-squares transform and reports the RMS position error. The alignment is Umeyama's closed form (1991): with centred positions and the SVD of their cross-covariance, $R=UDV^\top$ with $D$ fixing the determinant, $s=\mathrm{tr}(\Sigma D)/\sigma_a^2$ for a similarity, and $t=\bar b-sR\bar a$. Which group to use follows from observability: **Sim(3)** (7 degrees of freedom) for monocular visual odometry, whose scale is arbitrary; **SE(3)** (6) for stereo or RGB-D; and **4 degrees of freedom**, yaw and translation, for visual–inertial systems, whose roll and pitch are observable from gravity and are therefore part of what is being evaluated (Zhang and Scaramuzza, 2018). Aligning a VIO estimate in SE(3) hides tilt errors, which in a drone are real errors: the controller levels the wrong way.

**Relative pose error** (RPE) compares relative motions over fixed distances or time intervals, $E_i=(Q_i^{-1}Q_{i+\Delta})^{-1}(P_i^{-1}P_{i+\Delta})$, and reports translational and rotational parts, often as percent drift per distance as in the KITTI benchmark (100 to 800 m segments). It measures local accuracy independent of where an early error occurred, which ATE mixes into every later pose. Further pitfalls: ground truth has its own errors and latency (motion-capture marker offsets need hand–eye calibration; RTK GNSS is centimetre-level only with a fix); timestamps must be associated with a tolerance; results on a few sequences are high-variance, and non-deterministic systems (multithreaded, RANSAC) must be run several times with spread reported; and success rate (or percentage of tracked frames) must be reported with error, because a system that fails on hard sequences and is evaluated only where it succeeds looks better than it is. Standard datasets include EuRoC and TUM-VI (VIO with motion capture), KITTI and the Hilti and Newer College datasets (outdoor and lidar), and TartanAir (synthetic, hard). Tools such as evo and rpg_trajectory_evaluation implement the alignments; a candidate should know which one their numbers used.

The laboratory evaluates an estimated trajectory with small random-walk drift and a 2-degree roll error, plus an arbitrary yaw and offset (which are unobservable and harmless). With SE(3) alignment the ATE is 0.081 m, about the same as the same drift without any roll error (0.083 m with 4-DoF alignment), so the roll error has vanished from the metric; with the correct 4-DoF alignment the ATE is 0.303 m, revealing it.

```python
def umeyama(A, B, scale=False):
    """Least-squares s, R, t with B ~ s R A + t (Umeyama 1991)."""
    ma, mb = A.mean(0), B.mean(0); Ac, Bc = A - ma, B - mb
    U, S, Vt = np.linalg.svd(Bc.T @ Ac / len(A)); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / (Ac ** 2).sum(1).mean() if scale else 1.0
    return s, R, mb - s * R @ ma
def align_4dof(A, B):
    """Yaw and translation only: the unobservable directions of visual-inertial odometry."""
    ma, mb = A.mean(0), B.mean(0); Ac, Bc = A - ma, B - mb
    psi = math.atan2(np.sum(Ac[:, 0] * Bc[:, 1] - Ac[:, 1] * Bc[:, 0]), np.sum(Ac[:, 0] * Bc[:, 0] + Ac[:, 1] * Bc[:, 1]))
    R = so3_exp(np.array([0, 0, psi])); return 1.0, R, mb - R @ ma
ate_rmse = lambda A, B, s, R, t: math.sqrt(np.mean(np.sum((s * A @ R.T + t - B) ** 2, 1)))
re_ = np.random.default_rng(1563)
tt = np.linspace(0, 120, 1200)
truth_traj = np.c_[20 * np.cos(tt / 15), 12 * np.sin(tt / 10), 3 * np.sin(tt / 7) + tt / 40]
gauge = so3_exp(np.array([0, 0, 0.6])); shift = np.array([5.0, -3.0, 1.0])     # yaw and position: unobservable
tilt = so3_exp(np.array([math.radians(2.0), 0, 0]))                             # 2-degree roll error: a real error
drift = np.cumsum(re_.normal(0, 0.003, truth_traj.shape), 0)
est_traj = (truth_traj @ tilt.T) @ gauge.T + shift + drift
for name, fn in (("SE(3), 6-DoF", lambda A, B: umeyama(A, B)), ("yaw + translation, 4-DoF", align_4dof), ("Sim(3), 7-DoF", lambda A, B: umeyama(A, B, True))):
    print("ATE after %-24s alignment: %.3f m" % (name, ate_rmse(est_traj, truth_traj, *fn(est_traj, truth_traj))))
est_ok = truth_traj @ gauge.T + shift + drift
print("same drift without the roll error, 4-DoF alignment: %.3f m" % ate_rmse(est_ok, truth_traj, *align_4dof(est_ok, truth_traj)))
```

## Engineering a real-time estimator

Estimators run on embedded processors with hard timing constraints. Production implementations are written in C++ with fixed-size linear algebra (Eigen's fixed-size matrices avoid heap allocation and enable compile-time unrolling), no dynamic allocation in the real-time loop, preallocated buffers, and careful threading: the front end runs at camera rate, the IMU propagation at IMU rate, and optimisation and loop closure in lower-priority threads that never block the output. **Timestamps** are the most common source of subtle bugs: sensors must be time-synchronised (hardware triggering, or estimation of offsets), every measurement carries the time of its acquisition rather than its arrival, and out-of-order data are buffered or handled explicitly. Numerical care matters: covariance matrices are symmetrised, square-root or information-form implementations improve conditioning, and angles are wrapped consistently.

**Diagnosing from logged data** is a core skill. Logs from flights or drives (for example ROS bags or flight-controller logs) are replayed deterministically through the estimator, and the analyst checks: timestamp monotonicity and gaps; IMU saturation and vibration (accelerometer spectra show propeller frequencies that alias into the estimate if not filtered); innovation sequences and NIS against chi-square bounds (a filter whose NIS is consistently high is overconfident or mis-modelled); bias estimates (they should vary slowly; jumps indicate problems); feature counts and track lengths over time (drops coincide with failures); and comparisons with ground truth where available (motion capture, RTK GPS), using absolute trajectory error after alignment and relative pose error over fixed distances, which measures drift independent of the start. Changes are validated by replaying a library of logged failure cases in continuous integration.

## Worked design: VIO for a small drone

**Requirements.** 200 Hz pose and velocity output for the flight controller, under 10 ms latency, on an embedded processor shared with other tasks; indoor and outdoor flight up to 10 m/s; no GPS indoors.

**Sensors.** A global-shutter stereo camera pair (stereo gives scale instantly and global shutter avoids rolling-shutter distortion at speed), hardware-triggered and synchronised with a 1 kHz IMU mounted on vibration dampers.

**Estimator.** IMU propagation at 1 kHz provides the high-rate output; a sliding-window optimisation (or MSCKF for lower compute) fuses stereo feature tracks at 30 Hz with preintegrated IMU factors and estimates biases and the camera–IMU time offset; marginalisation keeps the window bounded. Initialisation requires a short stationary period for gravity and gyroscope bias.

**Robustness.** Feature tracking with IMU-predicted search windows for fast rotation; gating of outliers; detection of degraded conditions (few features, high NIS) that switches the flight controller to a conservative mode; and a separate health monitor. **Validation.** Motion-capture ground truth indoors, absolute and relative trajectory errors on a test-flight library, consistency (NEES) in simulation, and timing measurements on the target hardware under load.

## Interview questions with model answers

**"Derive the Kalman gain."** Minimise the trace of the posterior covariance $(I-KH)P^-(I-KH)^\top+KRK^\top$ over $K$; setting the derivative to zero gives $K=P^-H^\top(HP^-H^\top+R)^{-1}$.

**"How do you know your filter is consistent?"** In simulation, the average NEES should match the state dimension within chi-square bounds; on real data, the normalised innovation squared should be chi-square distributed and the innovations white. Overconfidence (NEES too high) indicates underestimated noise, linearisation errors, or spurious information in unobservable directions.

**"Filtering or optimisation for VIO?"** Filters (MSCKF) are cheaper and have bounded latency; sliding-window optimisation relinearises and is usually more accurate at higher cost. Both use preintegration and marginalisation; the choice depends on compute and accuracy requirements.

**"What does IMU preintegration buy?"** It integrates IMU data between keyframes once into relative motion increments with bias Jacobians, so optimisation can change biases and linearisation points without re-integrating raw measurements.

**"Which states are unobservable in VIO?"** Global position and yaw about gravity; scale and biases become unobservable under degenerate motions such as constant velocity or pure rotation.

**"Why use a robust loss?"** Least squares gives outliers quadratic influence; robust losses limit it and are minimised by reweighting. They need good initialisation and complement, not replace, outlier rejection.

**"What is the Schur complement trick?"** Eliminating landmarks, whose blocks are independent given the cameras, reduces bundle adjustment to a much smaller camera system; landmarks are recovered by back-substitution. The same algebra marginalises old states in sliding windows.

## Hard interview questions with worked answers

**Q1 (drift). "A VIO system drifts in yaw slowly but steadily during hover. Diagnose."** Yaw is unobservable from vision and IMU alone, so slow yaw drift is expected, but a steady trend suggests a gyroscope bias poorly estimated during hover (low excitation), a magnetometer-free system with inconsistent linearisation acquiring false yaw information, or a camera–IMU rotation calibration error. Check bias estimates and their covariance, compare with a run using first-estimate Jacobians, check calibration residuals, and add an absolute heading source if the application needs it.

**Q2 (time offset). "Errors appear only during fast rotations. What do you suspect?"** A camera–IMU time offset or rolling-shutter effect: a timing error $\delta t$ during rotation at rate $\omega$ gives an angular error $\omega\delta t$, which is large only when rotating fast. Estimate the offset online, check hardware timestamping, and model rolling shutter if the camera has one.

**Q3 (log debugging). "After a firmware update, a drone's position estimate jumps occasionally. You have flight logs. Walk through the analysis."** Check timestamps for non-monotonic or duplicated values and gaps; check IMU rate and saturation; plot NIS for visual updates and look for spikes at the jump times; check feature counts and the outlier rejection rate; compare bias estimates before and after; replay the logs through the old and new estimator versions to isolate the change; and add the case to the regression suite.

**Q4 (loop closure). "One bad loop closure distorted the whole map. How do you prevent this?"** Verify candidates geometrically (enough inliers to a consistent relative pose), require temporal consistency (several consecutive detections), use robust losses or switchable constraints in the pose graph so inconsistent closures are downweighted, and monitor the change in residuals after adding a closure, reverting if the map's consistency worsens.

**Q5 (calibration). "Reprojection error after calibration is 0.2 pixels, but the deployed stereo depth is biased by 3 percent at 5 m. Why?"** Low mean reprojection error can coexist with biased parameters if the calibration data did not cover the image or depth range (for example, all close-range, fronto-parallel views), or if the baseline or focal length is poorly constrained. Recalibrate with views covering the full field and tilted poses, validate depth against known distances, and check for thermal drift.

**Q6 (Jacobian derivation). "Derive the Jacobian of a reprojection residual with respect to the pose, then tell me what changes if the library uses left perturbations."** State the convention first: camera-to-world $(R,t)$, $p_c=R^\top(p_w-t)$, right perturbation $`R\exp([\delta\theta]_\times)`$, $t+R\delta\rho$. Then $`\partial p_c/\partial(\delta\rho,\delta\theta)=[-I\ \ [p_c]_\times]`$, and the residual Jacobian is minus the projection Jacobian times that (derived in the Lie-group section). With a left perturbation $`\exp([\delta\theta]_\times)R`$, $t+\delta\rho$, one gets $`p_c'\approx R^\top(I-[\delta\theta]_\times)(p_w-t)-R^\top\delta\rho`$, so $`\partial p_c/\partial\delta\theta=R^\top[p_w-t]_\times`$ and $\partial p_c/\partial\delta\rho=-R^\top$: the same derivative expressed in the world frame, related to the first by the adjoint. Close by saying how you would verify it: a finite-difference check using the library's own retraction, which catches convention mismatches that a symbolic check of the formula would not.

**Q7 (consistency). "Your VIO's NEES in simulation is three times the state dimension. List causes in the order you would check them."** First, noise parameters: an underestimated $Q$ (IMU densities taken from a datasheet without inflation) or $R$ (pixel noise without model errors); check by scaling them and watching NEES. Second, discretisation: a first-order $\Phi$ at a low IMU rate. Third, spurious information in unobservable directions: compare NEES restricted to yaw and position, and rerun with FEJ or an invariant formulation; if the yaw covariance shrinks without any absolute heading source, this is the cause. Fourth, double-counting: features used both to triangulate and to update without null-space projection, or the same IMU data in two factors. Fifth, missing reset Jacobians or mismatched perturbation conventions between propagation and update. Sixth, outliers that pass the gate. Each has a distinct signature, which is why NEES is examined per block of the state and over time rather than as one number.

**Q8 (lidar degeneracy). "Your lidar-inertial odometry drifts several metres in a long tunnel but nowhere else. Why, and what would you do?"** The tunnel's walls, floor and ceiling are parallel to the direction of travel, so translation along the tunnel does not change any point-to-plane residual: the registration Hessian has a near-zero eigenvalue in that direction, and the solution there is determined by noise and by the IMU, whose double-integrated acceleration drifts quadratically. Detect it by monitoring the Hessian's smallest eigenvalue and its eigenvector; in the degenerate subspace, do not let the scan update move the estimate (solution remapping), rely on wheel odometry or radar Doppler velocity, which observe forward speed directly, and add features that break the symmetry (lights, cross-passages) if the sensor sees them. Report reduced confidence to downstream consumers.

**Q9 (filter or smoother). "When would you choose MSCKF over a sliding-window optimiser, and vice versa?"** MSCKF has bounded, predictable cost (one EKF update per batch of finished tracks, cost linear in features), low latency, and a small memory footprint, so it suits small drones, headsets and phones; its weaknesses are a single linearisation per measurement and sensitivity to initial errors. Sliding-window optimisation relinearises, uses robust losses naturally, and is more accurate with poor initial estimates and aggressive motion, at higher and more variable cost; its marginalisation prior needs FEJ for consistency. Many products run a filter for the high-rate output and an optimiser or a pose graph for mapping and loop closure. Quantify with your own numbers: on embedded CPUs, MSCKF variants run at camera rate in a few milliseconds per frame with tens of clones; optimisers with 10 keyframes take tens of milliseconds per solve.

**Q10 (initialisation failure). "Monocular VIO sometimes starts with the wrong scale and never recovers. Explain and fix."** Scale enters through acceleration; with weak excitation during initialisation, the linear alignment is ill conditioned and, as the laboratory shows, biased towards zero scale by regression dilution. A wrong scale also corrupts the accelerometer-bias estimate, which can absorb part of the error and make the wrong solution self-consistent. Fixes: require excitation (thresholds on accelerometer variance and on the conditioning of the alignment system), delay initialisation until it is reached, refine with nonlinear optimisation including gravity magnitude and bias priors, monitor scale consistency afterwards (for example against a known object size or a barometer), and use stereo or depth if the product cannot guarantee motion.

**Q11 (particle filter). "Your MCL works in testing but sometimes converges to the wrong room in a building with identical rooms. What do you change?"** This is symmetric ambiguity: the measurements genuinely support several poses. Keep the multimodal posterior longer by resampling only when the ESS is low and with a low-variance scheme; do not report a pose until the posterior is unimodal (cluster the particles and check the weight of the largest cluster); add information that breaks symmetry (Wi-Fi or UWB, door signs, the path taken since start-up); and inject random particles when the measurement likelihood drops, to recover from a wrong convergence. Increasing the particle count helps only if failures come from poor coverage rather than from true ambiguity.

**Q12 (time synchronisation in practice). "A headset's VIO jitters during head shakes. The cameras and IMU are on different chips. Walk through it."** Head shakes are fast rotations, so timing errors appear as attitude errors $\omega\thinspace\delta t$. Check whether timestamps are taken at exposure (mid-exposure for global shutter, per row for rolling shutter) or at arrival; whether the clocks are synchronised by hardware (a shared trigger or timestamping in one clock domain) or by software, which leaves variable latency; whether the estimator estimates a constant offset and whether the offset actually varies (clock drift, exposure changes, which shift mid-exposure time); and whether rolling shutter is modelled. Measure the offset as in the laboratory, before and after exposure changes, and plot it over a long session.

**Q13 (research). "Would you replace your VIO front end with a geometric foundation model?"** Discuss gains and costs concretely. Gains: robustness in low texture and large viewpoint changes, dense geometry, relocalisation. Costs: GPU compute and latency far beyond an embedded VIO budget, uncalibrated confidences that cannot be fused with IMU covariances without calibration, no metric scale or gravity from monocular images alone, and failure modes that are hard to predict. A sensible design uses the model at low rate for map building, relocalisation and loop closure, while the high-rate estimator stays classical, and evaluates on held-out environments with success rates, not only on the benchmarks the model was trained near.

**Q14 (marginalisation). "Why does marginalising old states in a sliding window make the system dense, and what do OKVIS and VINS-Mono do about it?"** The Schur complement connects every pair of variables adjacent to the eliminated one; a keyframe observes many landmarks, so eliminating it creates a dense block among them and the next keyframe. The systems limit this by marginalising the landmarks seen only by the departing keyframe together with it, dropping measurements that would create fill-in (accepting some information loss), and choosing whether to marginalise the oldest or the second-newest frame depending on parallax (VINS-Mono) so that frames without new information are dropped cheaply.

## Exercises

**Exercise 155.1.** Show that for a scalar random walk observed with noise, the steady-state Kalman gain depends only on the ratio $Q/R$.

*Solution.* With $F=H=1$, the steady-state prior variance solves $P^-=P^-R/(P^-+R)+Q$, a quadratic in $P^-/R$ with coefficients depending only on $Q/R$; hence $K=P^-/(P^-+R)$ depends only on $Q/R$.

**Exercise 155.2.** Derive the $\tfrac16gb_gt^3$ position error from a gyroscope bias.

*Solution.* The tilt error grows as $b_gt$; the horizontal acceleration error is $g\sin(b_gt)\approx gb_gt$; integrating twice gives $\tfrac16gb_gt^3$.

**Exercise 155.3.** Why must the first pose (or a prior) be fixed in pose-graph optimisation?

*Solution.* Relative measurements are unchanged by applying the same rigid transform to every pose, so the normal-equation matrix has a null space (three dimensions in $SE(2)$, six in $`SE(3)`$) and is singular. Anchoring one pose removes the gauge freedom.

**Exercise 155.4.** Write the information-form update for a linear measurement and explain when it is preferable.

*Solution.* With information matrix $\Lambda=P^{-1}$ and vector $\eta=\Lambda\hat x$, a measurement adds $H^\top R^{-1}H$ to $\Lambda$ and $H^\top R^{-1}z$ to $\eta$. It is preferable when many measurements are fused at once or when the prior is very uncertain (near-zero information), and it underlies factor-graph solvers.

**Exercise 155.5.** A stereo camera has baseline 10 cm and focal length 600 pixels. Estimate the depth error at 5 m for a disparity error of 0.25 pixels.

*Solution.* $Z=fb/d$, so $\partial Z/\partial d=-Z^2/(fb)$; $|\delta Z|=25\cdot0.25/(600\cdot0.1)\approx0.10$ m, two percent of the depth.

**Exercise 155.6.** Design a test that would detect an inconsistent VIO filter before deployment.

*Solution.* Monte Carlo simulation with realistic sensor noise, biases, calibration errors and trajectories that include degenerate segments; compute NEES over time against chi-square bounds for each run; check unobservable directions for spurious information gain (covariance shrinking in yaw or global position without absolute measurements); and repeat on replayed real logs with ground truth using NIS and trajectory errors.

**Exercise 155.7.** Show that $`J_l(\phi)[\phi]_\times=\exp([\phi]_\times)-I`$ and use it to show that the invariant error's velocity component evolves linearly in logarithmic coordinates.

*Solution.* $`\exp([\phi]_\times)=\sum_{n\ge0}[\phi]_\times^n/n!`$ and $`J_l(\phi)=\sum_{n\ge0}[\phi]_\times^n/(n+1)!`$, so $`J_l[\phi]_\times=\sum_{n\ge0}[\phi]_\times^{n+1}/(n+1)!=\exp([\phi]_\times)-I`$. With $\dot\eta_v=(I-\eta_R)g$ and $`\eta_R=\exp([\xi_R]_\times)`$ constant, $\xi_v=J_l^{-1}(\xi_R)\eta_v$ has derivative $`J_l^{-1}(I-\exp([\xi_R]_\times))g=-[\xi_R]_\times g=[g]_\times\xi_R`$, a constant linear function of $\xi_R$.

**Exercise 155.8.** In the ESKF, why does an attitude error $\delta\theta$ produce a horizontal velocity error even when the vehicle is not accelerating, and how large is it?

*Solution.* At rest the accelerometer measures $\hat f=-R^\top g$ (plus noise), and the filter forms the acceleration $\hat R\hat f+g$ with $`\hat R=R\exp(-[\delta\theta]_\times)`$. To first order this is $`R(I-[\delta\theta]_\times)\hat f+g=R[\hat f]_\times\delta\theta`$, which is the $`-\hat R[\hat f]_\times`$ block of $F$ seen from the estimate's side; its magnitude is $g$ times the horizontal component of $\delta\theta$, since $\hat f$ is vertical. A 1-milliradian tilt error produces about 0.01 m/s² of spurious horizontal acceleration, 0.6 m/s after a minute. Conversely, this coupling is what lets position or velocity measurements correct tilt.

**Exercise 155.9.** A feature is observed in $m$ clones. How many scalar constraints does the MSCKF extract from it, and why can a feature seen twice with a pure-rotation motion give none?

*Solution.* $2m-3$: the $2m$ reprojection residuals minus the three dimensions of the feature position removed by the null-space projection. With two observations, one constraint remains, the epipolar constraint. Under pure rotation the feature's depth is unconstrained and the triangulation is singular ($H_f$ loses rank), and the epipolar constraint carries no information about translation; implementations reject features with insufficient parallax before triangulating.

**Exercise 155.10.** Derive the RANSAC iteration count and compute it for $p=0.999$, $w=0.5$, $s=8$ and $s=5$.

*Solution.* A sample is all-inlier with probability $w^s$; $N$ independent samples all fail with probability $(1-w^s)^N$, which must be at most $1-p$, so $N=\log(1-p)/\log(1-w^s)$. For $s=8$: $\log(0.001)/\log(1-1/256)=1{,}765$; for $s=5$: $\log(0.001)/\log(1-1/32)=218$.

**Exercise 155.11.** Show that for point-to-plane ICP, translation along a direction $u$ is unobservable if every normal is orthogonal to $u$, and state the corresponding eigenvector of the Hessian.

*Solution.* The residual is $(Rs_i+t-d_i)\cdot n_i$; adding $\alpha u$ to $t$ changes it by $\alpha\thinspace u\cdot n_i=0$ for all $i$. The Jacobian rows are $((s_i\times n_i)^\top,n_i^\top)$, and $(0,u)$ is orthogonal to all of them, so $(0,u)$ is in the null space of $J^\top J$.

**Exercise 155.12.** A TSDF uses a weight cap $W_\text{max}=64$ and depth noise of 1 cm. What is the steady-state standard deviation of the surface estimate, and how quickly does it follow a surface that moves by 5 cm?

*Solution.* With the cap, the update is an exponential moving average with factor $1/(W_\text{max}+1)$, so the variance is about $\sigma^2\alpha/(2-\alpha)$ with $\alpha=1/65$, a standard deviation of $1\text{ cm}\times\sqrt{1/129}\approx0.9$ mm. A step change decays with time constant about 65 frames, so after 65 frames 37 percent of the 5 cm offset remains: the cap trades noise against responsiveness, and dynamic scenes need a lower cap or explicit change detection.

**Exercise 155.13.** Why must a VIO estimate be aligned to ground truth with 4 degrees of freedom rather than 6, and what error would 6-DoF alignment hide?

*Solution.* Roll and pitch are observable in VIO through gravity, so they are part of the estimate's accuracy; only yaw and position are gauge freedoms. A 6-DoF alignment rotates the estimate to best fit the ground truth, absorbing a constant tilt error, which the laboratory shows reduces ATE from 0.30 to 0.08 m.

**Exercise 155.14.** Compute the discrete process-noise variance per step for a gyroscope with angle random walk 0.2 deg/$`\sqrt{\text{h}}`$ sampled at 400 Hz, and the attitude standard deviation after 10 minutes of pure integration.

*Solution.* $0.2\text{ deg}/\sqrt{\text h}=0.2\times(\pi/180)/60\ \text{rad}/\sqrt{\text s}=5.8\times10^{-5}$ rad/$`\sqrt{\text s}`$. Per step, the variance is $\sigma_g^2\Delta t=(5.8\times10^{-5})^2\times0.0025=8.5\times10^{-12}$ rad²; the sampling rate does not change the growth. After 600 s, the standard deviation is $5.8\times10^{-5}\sqrt{600}=1.4\times10^{-3}$ rad, 0.08 degrees, consistent with $0.2\sqrt{1/6}$ deg.

## Read a scalar Kalman update from its error budget

A tracker has a position prediction of 10 m and a sensor reports 14 m. Assume the prediction and measurement are unbiased and their errors are independent, with variances of 9 and 1 square metres. These variances summarize typical squared error about the real position. To combine them, choose a dimensionless weight $K$ on the measurement and put weight $1-K$ on the prediction. The weights sum to one, so the combined estimate still measures position in metres and remains unbiased.

The estimate is $10+K(14-10)$. The term $14-10$ is the innovation, the part of the measurement unexplained by the prediction. The variance of the combined error is $9(1-K)^2+K^2$. Multiplication by a constant scales variance by its square, and the cross term is zero by independence and zero mean. The derivative with respect to $K$ is $-18(1-K)+2K$, which is zero at $K=0.9$. Its derivative is the positive constant 20, so the stationary point minimizes the variance. The update yields 13.6 m because the sensor is more precise in this example. If the errors share a cause, a covariance term enters this calculation and the best weight can change.

## Fundamentals and follow-up

### Kalman updates and uncertainty

**Fundamentals.** A scalar prediction is 10 and a measurement is 14. With gain $K=1/4$, update by adding $K$ times measurement minus prediction. What is the new estimate?

**Follow-up.** With independent, unbiased scalar errors, the prediction variance is 9 and the measurement variance is 1. Find the variance-minimizing weight on the measurement and justify its direction.

### Worked solutions

**Fundamentals.** The innovation is $14-10=4$. The estimate becomes $10+(1/4)4=11$.

**Follow-up.** Let $K$ weight the measurement and $1-K$ weight the prediction. Independence makes the combined error variance $9(1-K)^2+K^2$. The derivative is $-18(1-K)+2K$, which is zero at $K=0.9$. The second derivative is positive. The measurement gets more weight because its error variance is smaller.

## Further reading

Rudolf Kalman, "A new approach to linear filtering and prediction problems" (1960); Yaakov Bar-Shalom, X. Rong Li and Thiagalingam Kirubarajan, *Estimation with Applications to Tracking and Navigation* (2001), for NEES, NIS and consistency; Sebastian Thrun, Wolfram Burgard and Dieter Fox, *Probabilistic Robotics* (2005); Timothy Barfoot, *State Estimation for Robotics* (2017; 2nd edition 2024); Joan Solà, Jérémie Deray and Dinesh Atchuthan, "A micro Lie theory for state estimation in robotics" (2018); Simon Julier and Jeffrey Uhlmann, "A new extension of the Kalman filter to nonlinear systems" (1997); Anastasios Mourikis and Stergios Roumeliotis, "A multi-state constraint Kalman filter for vision-aided inertial navigation" (ICRA 2007); Joel Hesch et al., "Consistency analysis and improvement of vision-aided inertial navigation" (IEEE T-RO 2014); Todd Lupton and Salah Sukkarieh, "Visual-inertial-aided navigation for high-dynamic motion in built environments without initial conditions" (IEEE T-RO 2012); Christian Forster et al., "On-manifold preintegration for real-time visual-inertial odometry" (IEEE T-RO 2017); Stefan Leutenegger et al., "Keyframe-based visual-inertial odometry using nonlinear optimization" (OKVIS, IJRR 2015); Tong Qin, Peiliang Li and Shaojie Shen, "VINS-Mono" (IEEE T-RO 2018); Carlos Campos et al., "ORB-SLAM3" (IEEE T-RO 2021); Frank Dellaert and Michael Kaess, "Factor graphs for robot perception" (2017); Michael Kaess et al., "iSAM2" (IJRR 2012); Bill Triggs et al., "Bundle adjustment — a modern synthesis" (1999); Zachary Teed and Jia Deng, "DROID-SLAM" (NeurIPS 2021); Jakob Engel, Vladlen Koltun and Daniel Cremers, "Direct sparse odometry" (TPAMI 2018); Dorian Gálvez-López and Juan Tardós, "Bags of binary words for fast place recognition in image sequences" (IEEE T-RO 2012); Zhengyou Zhang, "A flexible new technique for camera calibration" (TPAMI 2000); Paul Furgale, Joern Rehder and Roland Siegwart, "Unified temporal and spatial calibration for multi-sensor systems" (IROS 2013); Richard Hartley and Andrew Zisserman, *Multiple View Geometry in Computer Vision* (2nd edition, 2004). Chapters 51, 94, 154 and 156 develop related topics. Additional sources for the expanded sections: Joan Solà, "Quaternion kinematics for the error-state Kalman filter" (arXiv:1711.02508, 2017); Axel Barrau and Silvère Bonnabel, "The invariant extended Kalman filter as a stable observer" (IEEE TAC 2017); Ross Hartley et al., "Contact-aided invariant extended Kalman filtering for robot state estimation" (IJRR 2020); Kanzhi Wu et al., "An invariant-EKF VINS algorithm for improving consistency" (IROS 2017); Pieter van Goor, Tarek Hamel and Robert Mahony, "Equivariant filter (EqF)" (IEEE TAC 2023); Bradley Bell and Frederick Cathey, "The iterated Kalman filter update as a Gauss–Newton method" (IEEE TAC 1993); Brian Odelson, Murali Rajamani and James Rawlings, "A new autocovariance least-squares method for estimating noise covariances" (Automatica 2006); Frank Dellaert, Dieter Fox, Wolfram Burgard and Sebastian Thrun, "Monte Carlo localization for mobile robots" (ICRA 1999); Dieter Fox, "Adapting the sample size in particle filters through KLD-sampling" (IJRR 2003); Michael Montemerlo et al., "FastSLAM" (AAAI 2002); Giorgio Grisetti, Cyrill Stachniss and Wolfram Burgard, "Improved techniques for grid mapping with Rao-Blackwellized particle filters" (IEEE T-RO 2007); Guoquan Huang, Anastasios Mourikis and Stergios Roumeliotis, "Observability-based rules for designing consistent EKF SLAM estimators" (IJRR 2010); Patrick Geneva et al., "OpenVINS: a research platform for visual-inertial estimation" (ICRA 2020); Raúl Mur-Artal and Juan Tardós, "Visual-inertial monocular SLAM with map reuse" (RA-L 2017); Mladen Mazuran et al., "Nonlinear factor recovery for long-term SLAM" (IJRR 2016); David Rosen et al., "SE-Sync" (IJRR 2019); Simon Baker and Iain Matthews, "Lucas-Kanade 20 years on: a unifying framework" (IJCV 2004); David Nistér, "An efficient solution to the five-point relative pose problem" (TPAMI 2004); Ezio Malis and Manuel Vargas, "Deeper understanding of the homography decomposition for vision-based control" (INRIA RR-6303, 2007); Michael Black and Anand Rangarajan, "On the unification of line processes, outlier rejection, and robust statistics" (IJCV 1996); Heng Yang et al., "Graduated non-convexity for robust spatial perception" (RA-L 2020); Heng Yang, Jingnan Shi and Luca Carlone, "TEASER: fast and certifiable point cloud registration" (IEEE T-RO 2021); Mingyang Li and Anastasios Mourikis, "Online temporal calibration for camera-IMU systems" (IJRR 2014); Steven Lovegrove, Alonso Patron-Perez and Gabe Sibley, "Spline fusion" (BMVC 2013); Christiane Sommer et al., "Efficient derivative computation for cumulative B-splines on Lie groups" (CVPR 2020); Timothy Barfoot, Chi Hay Tong and Simo Särkkä, "Batch continuous-time trajectory estimation as exactly sparse Gaussian process regression" (RSS 2014); Guillermo Gallego, Henri Rebecq and Davide Scaramuzza, "A unifying contrast maximization framework for event cameras" (CVPR 2018); Paul Besl and Neil McKay, "A method for registration of 3-D shapes" (TPAMI 1992); K. S. Arun, T. S. Huang and S. D. Blostein, "Least-squares fitting of two 3-D point sets" (TPAMI 1987); Aleksandr Segal, Dirk Haehnel and Sebastian Thrun, "Generalized-ICP" (RSS 2009); Ji Zhang and Sanjiv Singh, "LOAM: lidar odometry and mapping in real-time" (RSS 2014); Ji Zhang, Michael Kaess and Sanjiv Singh, "On degeneracy of optimization-based state estimation problems" (ICRA 2016); Tixiao Shan et al., "LIO-SAM" (IROS 2020); Wei Xu et al., "FAST-LIO2" (IEEE T-RO 2022); Ignacio Vizzo et al., "KISS-ICP" (RA-L 2023); Alberto Elfes, "Using occupancy grids for mobile robot perception and navigation" (Computer 1989); Armin Hornung et al., "OctoMap" (Autonomous Robots 2013); Brian Curless and Marc Levoy, "A volumetric method for building complex models from range images" (SIGGRAPH 1996); Richard Newcombe et al., "KinectFusion" (ISMAR 2011); Matthias Nießner et al., "Real-time 3D reconstruction at scale using voxel hashing" (SIGGRAPH Asia 2013); Helen Oleynikova et al., "Voxblox" (IROS 2017); Shinji Umeyama, "Least-squares estimation of transformation parameters between two point patterns" (TPAMI 1991); Jürgen Sturm et al., "A benchmark for the evaluation of RGB-D SLAM systems" (IROS 2012); Zichao Zhang and Davide Scaramuzza, "A tutorial on quantitative trajectory evaluation for visual(-inertial) odometry" (IROS 2018); Wenxin Liu et al., "TLIO: tight learned inertial odometry" (RA-L 2020); Nikhil Keetha et al., "AnyLoc" (RA-L 2023); Zachary Teed, Lahav Lipson and Jia Deng, "Deep patch visual odometry" (NeurIPS 2023); Lahav Lipson, Zachary Teed and Jia Deng, "Deep patch visual SLAM" (ECCV 2024); Jianyuan Wang et al., "VGGT: visual geometry grounded transformer" (CVPR 2025); Riku Murai, Eric Dexheimer and Andrew Davison, "MASt3R-SLAM" (CVPR 2025); Dominic Maggio, Hyungtae Lim and Luca Carlone, "VGGT-SLAM: dense RGB SLAM optimized on the SL(4) manifold" ([arXiv:2505.12549](https://arxiv.org/abs/2505.12549), checked); "VGGT-SLAM 2.0" ([arXiv:2601.19887](https://arxiv.org/abs/2601.19887), checked, January 2026); "OKVIS2-X" ([arXiv:2510.04612](https://arxiv.org/abs/2510.04612), checked); "MDE-VIO" ([arXiv:2602.11323](https://arxiv.org/abs/2602.11323), checked); Keetha et al., "SplaTAM" (CVPR 2024); Hidenobu Matsuki et al., "Gaussian splatting SLAM" (CVPR 2024).
