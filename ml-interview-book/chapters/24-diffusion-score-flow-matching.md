# Diffusion, score matching, and flow matching

Take a clean image and add a little Gaussian noise. Repeat until the image is almost indistinguishable from noise. Because we chose every step in this process, we can construct training examples at any noise level. A diffusion model learns to use the noisy image and its noise level to make a prediction that helps undo one step. At generation time it starts with noise and uses these predictions repeatedly to produce an image.

Flow matching also starts from noise, then moves samples along paths. It learns a velocity, a vector that says which direction to move and how fast at a given location and time. The two methods use related training ideas. We will first write down the finite sequence of Gaussian transitions, then see how a continuous-time model describes the movement of an entire distribution.

![Known noising dynamics construct training pairs; a learned reverse process defines generation.](../diagrams/foundation-diffusion.pdf)

## Denoising diffusion probabilistic models

### The forward process

Let $x_0\in\mathbb R^d$ be a clean example and let $T$ be the number of noising steps. At step $t$ we choose a noise variance $\beta_t\in(0,1)$, typically increasing with $t$. Write $I$ for the $d\times d$ identity matrix and $\mathcal N(x;\mu,\Sigma)$ for the Gaussian density at $x$ with mean $\mu$ and covariance $\Sigma$. The symbol $q$ denotes the forward process, whose parameters are fixed during training.

```math
q(x_t\mid x_{t-1})=\mathcal{N}\big(x_t;\sqrt{1-\beta_t}\thinspace x_{t-1},\ \beta_tI\big).
```

Scaling the previous state by $\sqrt{1-\beta_t}$ while adding noise of variance $\beta_t$ keeps the total variance bounded: if $x_{t-1}$ has unit variance, $x_t$ has variance $(1-\beta_t)+\beta_t=1$. Simply adding unscaled noise would make the variance grow without bound (the "variance exploding" alternative, below).

**Closed-form marginals.** Let $\alpha_t=1-\beta_t$ and $\bar\alpha_t=\prod_{s=1}^t\alpha_s$. Then

```math
q(x_t\mid x_0)=\mathcal{N}\big(x_t;\sqrt{\bar\alpha_t}\thinspace x_0,\ (1-\bar\alpha_t)I\big),\qquad x_t=\sqrt{\bar\alpha_t}\thinspace x_0+\sqrt{1-\bar\alpha_t}\thinspace \epsilon,\quad\epsilon\sim\mathcal{N}(0,I).
```

*Derivation by induction.* If $x_{t-1}=\sqrt{\bar\alpha_{t-1}}x_0+\sqrt{1-\bar\alpha_{t-1}}\thinspace \epsilon'$, then $x_t=\sqrt{\alpha_t}x_{t-1}+\sqrt{1-\alpha_t}\thinspace \epsilon''=\sqrt{\bar\alpha_t}x_0+\sqrt{\alpha_t(1-\bar\alpha_{t-1})}\thinspace \epsilon'+\sqrt{1-\alpha_t}\thinspace \epsilon''$. The two independent Gaussian noise terms combine into one with variance $\alpha_t(1-\bar\alpha_{t-1})+1-\alpha_t=1-\alpha_t\bar\alpha_{t-1}=1-\bar\alpha_t$. $\square$

Any noise level can therefore be sampled in one step, which makes training efficient. At the final step $T$, $\bar\alpha_T$ is a finite product and stays positive. We choose the schedule so that this product is small, making the coefficient of $x_0$ small and the conditional covariance close to $I$. Starting generation with a standard Gaussian is then an approximation whose quality depends on the terminal noise level and the scale of the data. The signal-to-noise ratio for a data coordinate of unit variance is $\mathrm{SNR}(t)=\bar\alpha_t/(1-\bar\alpha_t)$. This is the ratio of the squared data coefficient to the squared noise coefficient. For a coordinate with a different data variance, multiply by that variance. The schedule decreases the ratio as it decreases $\bar\alpha_t$.

### The reverse process and the tractable posterior

Generation starts from $x_T\sim\mathcal N(0,I)$ and samples one step at a time from the learned reverse transition $p_\theta(x_{t-1}\mid x_t)$. The exact reverse conditional $q(x_{t-1}\mid x_t)$ depends on the unknown data distribution, so during training we use a conditional that also includes the clean example $x_0$.

For $t\ge2$, put $u=x_{t-1}$, $a=\alpha_t$, $b=\beta_t$, and $c=\bar\alpha_{t-1}$. Given $x_0$, the prior on $u$ is Gaussian with mean $\sqrt c\thinspace x_0$ and covariance $(1-c)I$. Given $u$, the likelihood for $x_t$ is Gaussian with mean $\sqrt a\thinspace u$ and covariance $bI$. Bayes' rule multiplies the prior and the likelihood. Hence minus twice the log posterior, up to terms independent of $u$, is

```math
\begin{aligned}
\frac{\|x_t-\sqrt a\,u\|^2}{b}
 +\frac{\|u-\sqrt c\,x_0\|^2}{1-c}
 &= \lambda\|u\|^2-2u^\top h+\text{constant},\\
\lambda&=\frac{a}{b}+\frac{1}{1-c},\qquad
h=\frac{\sqrt a}{b}x_t+\frac{\sqrt c}{1-c}x_0.
\end{aligned}
```

The symbol $\lambda$ is the scalar precision, the inverse variance in each coordinate. Completing the square gives $\lambda\Vert u-h/\lambda\Vert^2$ plus another constant. Using $a+b=1$ and $ac=\bar\alpha_t$ gives the posterior covariance $\tilde\beta_t I$ and mean $\tilde\mu_t$,

```math
\tilde\beta_t=\frac{b(1-c)}{1-ac},\qquad
\tilde\mu_t=\frac{b\sqrt c}{1-ac}x_0+\frac{(1-c)\sqrt a}{1-ac}x_t.
```

At $t=1$, the posterior of $x_{t-1}$ given $x_0$ is a point mass at that known example. The training bound treats that last reverse step as the likelihood of $x_0$ under a learned decoder. For $t\ge2$, the model uses a Gaussian with a learned mean $\mu_\theta(x_t,t)$ and a variance $\sigma_t^2$.

### The variational bound and the noise-prediction loss

Let $x_{1:T}$ stand for $(x_1,\ldots,x_T)$. The reverse model assigns joint density $p_\theta(x_{0:T})=p(x_T)\prod_{t=1}^T p_\theta(x_{t-1}\mid x_t)$. To lower-bound $\log p_\theta(x_0)$, take the expectation under the forward chain $q(x_{1:T}\mid x_0)$ of $\log p_\theta(x_{0:T})-\log q(x_{1:T}\mid x_0)$. This is Jensen's inequality for the concave logarithm applied to the joint density divided by the forward density. The forward Gaussian chain has positive density everywhere on $x_{1:T}$.

To group that expectation by reverse steps, factor the forward-trajectory density in reverse order while holding $x_0$ fixed. The forward Markov property implies that once $x_t$ is given, later states carry no additional information about $x_{t-1}$. Therefore

```math
q(x_{1:T}\mid x_0)=q(x_T\mid x_0)\prod_{t=2}^T q(x_{t-1}\mid x_t,x_0).
```

Take the negative of the lower bound and group each log ratio with the same variables. Write $D_{\mathrm{KL}}(q\Vert p)=\mathbb E_q[\log(q/p)]$ for the Kullback–Leibler divergence. The result is

```math
\begin{aligned}
-\log p_\theta(x_0) \le {}&
 D_{\mathrm{KL}}\big(q(x_T\mid x_0)\Vert p(x_T)\big)\\
 &+ \sum_{t=2}^T\mathbb E_{q(x_t\mid x_0)}
   D_{\mathrm{KL}}\big(q(x_{t-1}\mid x_t,x_0)\Vert p_\theta(x_{t-1}\mid x_t)\big)\\
 &-\mathbb E_{q(x_1\mid x_0)}\log p_\theta(x_0\mid x_1).
\end{aligned}
```

The first term measures the difference between the terminal forward density and the sampling prior. The sum compares the learned Gaussian reverse transitions with the posteriors derived above. The last term measures reconstruction from $x_1$.

For fixed positive variances, the terms of a Gaussian KL that depend on the predicted mean are $\Vert\tilde\mu_t-\mu_\theta\Vert^2/(2\sigma_t^2)$. To see this, expand $\Vert U-\mu_\theta\Vert^2$ around the posterior mean $\tilde\mu_t$. The cross term averages to zero because $\mathbb E[U-\tilde\mu_t]=0$. The remaining term $\mathbb E\Vert U-\tilde\mu_t\Vert^2$ depends only on the posterior variance. The KL equals the mean term exactly when the two variances coincide. Substituting $x_0=(x_t-\sqrt{1-\bar\alpha_t}\epsilon)/\sqrt{\bar\alpha_t}$ into $\tilde\mu_t$ gives

```math
\tilde\mu_t=\frac{1}{\sqrt{\alpha_t}}\Big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon\Big),
```

which suggests parameterizing $\mu_\theta$ the same way with a network $\epsilon_\theta(x_t,t)$ that predicts the noise. Each KL term then becomes a weighted squared error in noise predictions, $\frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}\Vert\epsilon-\epsilon_\theta(x_t,t)\Vert^2$. Ho, Jain, and Abbeel (2020) found that dropping the weights works better for sample quality:

```math
\mathcal{L}_{\text{simple}}=\mathbb{E}_{x_0,\ t\sim\mathcal{U}\lbrace1,\ldots,T\rbrace,\ \epsilon\sim\mathcal{N}(0,I)}\Big[\big\Vert\epsilon-\epsilon_\theta\big(\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,\ t\big)\big\Vert^2\Big].
```

**Training** is then remarkably simple: take a data point, pick a random timestep, add the corresponding noise in one step, and regress the network's output onto the added noise. One uniformly sampled timestep per example gives an unbiased Monte Carlo estimate of the mean over timesteps; multiply by the number of timesteps for the unnormalized sum. The network must receive $t$ (through sinusoidal or Fourier embeddings fed into every block, as with positional encodings), because the same noisy image means different things at different noise levels; without timestep conditioning the denoiser cannot know how much noise to remove. Architectures are U-Nets with residual blocks and attention at low resolutions, or Transformers on patches (DiT), with timestep and conditioning information injected by adaptive normalization (scale and shift predicted from the embeddings).

**Sampling** (ancestral) iterates, for $t=T,\ldots,1$,

```math
x_{t-1}=\frac{1}{\sqrt{\alpha_t}}\Big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t)\Big)+\sigma_tz,\qquad z\sim\mathcal{N}(0,I),
```

with variance $\sigma_t^2$ chosen for the learned reverse transition. The reference sampler below uses the fixed choice $\sigma_t^2=\beta_t$ for $t\ge2$. Another common fixed choice is $\tilde\beta_t$, the variance of the posterior that conditions on the clean example. For $t=1$ the reference sampler returns the predicted mean without drawing noise. This needs $T$ network evaluations, the main cost of diffusion models.

**Why it trains so easily.** Unlike a GAN, there is no adversary and no minimax game: the regression problem has a conditional-mean optimum in unrestricted function space, although the neural parameter objective remains nonconvex and training can still be unstable. At high noise the clean example is difficult to infer, while the optimal noise prediction approaches $x_t$ itself; at low noise the model must distinguish small corruption from genuine detail. The network learns a family of denoising tasks with shared weights. The likelihood connection discourages some forms of mode dropping but does not guarantee perfect mode coverage.

### Parameterizations: noise, data, score, velocity

Predicting $\epsilon$, predicting $x_0$, and predicting the score are equivalent up to known affine transformations at each $t$: $\hat x_0=(x_t-\sqrt{1-\bar\alpha_t}\hat\epsilon)/\sqrt{\bar\alpha_t}$. They differ in how errors are weighted and in numerical behaviour. $\epsilon$-prediction is poorly conditioned near $t=T$, where recovering $x_0$ from it divides by the small $\sqrt{\bar\alpha_t}$; $x_0$-prediction is poorly conditioned near $t=0$. The velocity parameterization $v=\sqrt{\bar\alpha_t}\epsilon-\sqrt{1-\bar\alpha_t}x_0$ (Salimans and Ho, 2022) rotates between them: with $\sqrt{\bar\alpha_t}=\cos\phi$ and $\sqrt{1-\bar\alpha_t}=\sin\phi$, $x_t=\cos\phi\thinspace x_0+\sin\phi\thinspace \epsilon$ and $v=\frac{dx_t}{d\phi}$, which is well behaved at both ends and is used by many current models and by flow matching.

## Score-based models and stochastic differential equations

### The score and score matching

The score of a density is $\nabla_x\log p(x)$, a vector field pointing toward higher density. It does not depend on the normalizing constant: for $p=\tilde p/Z$, $\nabla_x\log p=\nabla_x\log\tilde p$. If we knew the score, Langevin dynamics, $x\leftarrow x+\frac\eta2\nabla_x\log p(x)+\sqrt\eta\thinspace z$, would sample from $p$ as $\eta\to0$ and the number of steps grows (Chapter 3). Learning the score directly is hard: the target $\nabla\log p_{\text{data}}$ is unknown. Hyvärinen's score matching begins with $\tfrac12\mathbb E_p\Vert s_\theta-\nabla\log p\Vert^2$. Expanding the square leaves a cross term $-\int s_\theta^\top\nabla p\thinspace dx$. If the density and field are differentiable and their boundary flux vanishes, integration by parts changes this term to $\mathbb E_p[\mathop{\mathrm{div}}\nolimits s_\theta]$. Here $\mathop{\mathrm{div}}\nolimits s_\theta=\sum_j\partial s_{\theta,j}/\partial x_j$ is the Jacobian trace. The squared norm of the true score has no trainable parameters, so the remaining objective is $\mathbb E_p[\mathop{\mathrm{div}}\nolimits s_\theta+\tfrac12\Vert s_\theta\Vert^2]$. Evaluating that trace can be costly.

**Denoising score matching** (Vincent, 2011) sidesteps both problems. Perturb data with Gaussian noise, $\tilde x=x+\sigma\epsilon$; the conditional score is known in closed form, $\nabla_{\tilde x}\log q(\tilde x\mid x)=-(\tilde x-x)/\sigma^2=-\epsilon/\sigma$. Minimizing

```math
\mathbb{E}_{x,\epsilon}\big\Vert s_\theta(\tilde x)+\epsilon/\sigma\big\Vert^2
```

yields the score of the noisy marginal $q_\sigma(\tilde x)=\int q(\tilde x\mid x)p(x)dx$. The reason is the same as for any squared-error regression: the minimizer is the conditional expectation of the target, $\mathbb{E}[\nabla\log q(\tilde x\mid x)\mid\tilde x]$, and the expected conditional score equals the marginal score, because $\nabla q_\sigma(\tilde x)=\int\nabla_{\tilde x}q(\tilde x\mid x)p(x)dx=\int q(\tilde x\mid x)\nabla\log q(\tilde x\mid x)p(x)dx$, and dividing by $q_\sigma(\tilde x)$ turns the integral into an expectation over $x\mid\tilde x$. The DDPM noise-prediction network is therefore a scaled score model: $s_\theta(x_t,t)=-\epsilon_\theta(x_t,t)/\sqrt{1-\bar\alpha_t}$. Tweedie's formula expresses the same fact: $\mathbb{E}[x_0\mid x_t]=\big(x_t+(1-\bar\alpha_t)\nabla\log q_t(x_t)\big)/\sqrt{\bar\alpha_t}$, so the optimal denoiser and the score determine each other.

Noise is essential, not incidental. Data lie near low-dimensional manifolds where the data score is undefined or wild, and low-density regions have few samples to learn from, so a single score model trained on clean data is inaccurate exactly where sampling starts. Training at many noise levels (Song and Ermon, 2019) fills space with usable score estimates and lets sampling anneal from high noise to low.

### The SDE view

Song et al. (2021) unified these models as discretizations of a forward SDE

```math
dx=f(x,t)\thinspace dt+g(t)\thinspace dW_t
```

that diffuses data into noise. The DDPM chain is a discretization of the variance-preserving (VP) SDE $dx=-\frac12\beta(t)x\thinspace dt+\sqrt{\beta(t)}\thinspace dW$; adding noise of growing variance without rescaling gives the variance-exploding (VE) SDE $dx=\sqrt{d\sigma^2(t)/dt}\thinspace dW$, the continuous version of noise-conditional score networks. Anderson (1982) showed that the time reversal of such a process is again an SDE,

```math
dx=\big[f(x,t)-g(t)^2\nabla_x\log p_t(x)\big]dt+g(t)\thinspace d\bar W_t,
```

run backward from $t=T$ to $0$, which requires only the score of the marginal $p_t$ at each time, exactly what denoising score matching estimates. Sampling integrates the reverse SDE with the learned score, by Euler-Maruyama or with predictor-corrector steps that interleave Langevin corrections.

### The probability-flow ODE

The same marginal densities $p_t$ are produced by a deterministic ODE,

```math
\frac{dx}{dt}=f(x,t)-\frac12g(t)^2\nabla_x\log p_t(x).
```

Its marginals match the SDE's because both satisfy the same Fokker-Planck equation: the diffusion term $\frac12g^2\Delta p$ of the SDE can be rewritten as a drift $-\frac12g^2\nabla\log p$ in the continuity equation, since $\nabla\cdot(p\nabla\log p)=\nabla\cdot\nabla p=\Delta p$. Integrating the probability-flow ODE from noise to data gives a deterministic, invertible map, a continuous normalizing flow (Chapter 23), which enables exact likelihood computation (via the instantaneous change of variables), latent-space interpolation, and deterministic encoding of images into noise. It also lets sampling use high-order ODE solvers with large steps.

### Fast deterministic sampling: DDIM and solvers

DDIM (Song, Meng, and Ermon, 2021) defines a family of non-Markovian forward processes with the same marginals $q(x_t\mid x_0)$, so a model trained with the DDPM objective can be sampled with any of them. The deterministic member uses the predicted clean image $\hat x_0=(x_t-\sqrt{1-\bar\alpha_t}\epsilon_\theta)/\sqrt{\bar\alpha_t}$ and jumps directly to an earlier time $s< t$:

```math
x_s=\sqrt{\bar\alpha_s}\thinspace \hat x_0+\sqrt{1-\bar\alpha_s}\thinspace \epsilon_\theta(x_t,t).
```

Because the update re-noises the current estimate of $x_0$ to the target noise level, steps can skip many timesteps: 50 or fewer steps give quality close to 1,000 ancestral steps. DDIM is a first-order discretization of the probability-flow ODE. Higher-order solvers designed for its semi-linear structure (DPM-Solver, DEIS, UniPC) reach good quality in 10 to 20 steps; Karras et al. (2022, EDM) analysed the design space of noise levels, preconditioning, and Heun's second-order method. Fewer steps cost quality because the ODE's trajectories are curved, and a few large solver steps accumulate discretization error. The fair measure of sampling cost is the number of function evaluations (NFE), since each network call dominates the cost; a second-order step costs two evaluations.

### Noise schedules and loss weighting

The linear schedule of DDPM ($\beta_t$ from $10^{-4}$ to $0.02$) destroys information too quickly for low-resolution images, leaving many steps near pure noise. The cosine schedule (Nichol and Dhariwal, 2021) sets $\bar\alpha_t=\cos^2\big(\frac{t/T+s}{1+s}\cdot\frac\pi2\big)$, decreasing SNR more gradually. Higher resolutions need more noise at a given step, because neighbouring pixels are correlated and averaging recovers the signal; schedules are shifted toward higher noise for large images. Schedules should end with SNR exactly zero; otherwise the model is never trained on pure noise, but sampling starts from it, causing brightness biases ("zero terminal SNR"; Lin et al., 2024).

Which noise levels matter is controlled by the loss weighting. The unweighted $\epsilon$ loss implicitly weights the $x_0$-reconstruction error by the SNR, emphasizing low-noise steps where small details are refined; the ELBO weighting differs again. Min-SNR weighting (Hang et al., 2023) caps the weight of low-noise timesteps, speeding convergence. Sampling timesteps non-uniformly during training (for example from a logit-normal distribution concentrating on intermediate noise) is an equivalent lever, used in recent flow-matching models.

## Conditioning and guidance

**Conditioning.** Class labels enter through embeddings added to the timestep embedding; text enters through cross-attention from image features to text-encoder tokens (CLIP or T5 encoders), injected at several resolutions; images (for inpainting, super-resolution, or editing) enter by concatenation with the noisy input.

**Classifier guidance** (Dhariwal and Nichol, 2021) uses Bayes' rule on scores: $\nabla\log p_t(x\mid c)=\nabla\log p_t(x)+\nabla\log p_t(c\mid x)$. A separate classifier trained on noisy images supplies the second term, scaled by a guidance weight $w>1$ to sharpen class adherence. It requires training a noise-robust classifier, and gradients from such classifiers can behave adversarially.

**Classifier-free guidance** (Ho and Salimans, 2022) trains one network both conditionally and unconditionally, by dropping the condition (replacing it with a null token) for a random 10 to 20% of training examples. At sampling, it extrapolates from the unconditional toward the conditional prediction:

```math
\tilde\epsilon=\epsilon_\theta(x_t,\varnothing)+w\big(\epsilon_\theta(x_t,c)-\epsilon_\theta(x_t,\varnothing)\big).
```

At zero noise the guided score is that of $p(x)p(c\mid x)^w$, which sharpens the implicit classifier; this is the usual motivation, but the sampler does not actually produce that distribution, as the section on what guidance samples derives below. Guidance weights of 3 to 10 dramatically improve prompt adherence and perceived quality at the cost of diversity, saturated colours, and artifacts at high weights; it is the single most important sampling knob in text-to-image models. It doubles the cost per step unless both predictions are batched together or the guidance is distilled into the model. The fidelity-diversity trade-off of guidance mirrors truncation in GANs.

## Latent diffusion and systems considerations

Diffusion in pixel space at high resolution is expensive, because every step processes the full image. Latent diffusion (Rombach et al., 2022) first trains an autoencoder, a VAE with perceptual and adversarial losses and a small KL penalty, that compresses images by a factor of 8 in each spatial dimension into a latent with a few channels, then trains the diffusion model in that latent space. The decoder restores fine detail. The system is a composition of a text encoder, a latent denoiser, and a decoder, each trained separately; Stable Diffusion is the canonical example. Video models extend the latent to space-time.

**Training memory and compute.** Each training step processes one noise level per example, so the cost per step is one forward and backward pass of the denoiser, like a classifier, and training parallelizes well. Batch sizes are large, and an exponential moving average of the weights (decay 0.9999) is used for sampling, because the raw weights fluctuate. Mixed precision needs care at extreme noise levels, where predictions are divided by small quantities; FP16 overflows more easily than BF16.

**Inference.** A sample costs NFE times one network evaluation of the full latent, all positions at once. Unlike autoregressive decoding, each evaluation is a large parallel computation with high arithmetic intensity, so diffusion inference is compute-bound and benefits from batching. There is no KV cache analogue across steps, because the input changes at every step; only the conditioning (text-encoder outputs and their cross-attention keys and values) can be computed once and reused across steps. Debugging advice follows from the theory: oversmoothed samples suggest too few steps, a poor solver, or insufficient guidance; oversaturated, high-contrast images suggest guidance that is too strong (rescaling or interval guidance helps); a brightness or colour shift suggests a schedule mismatch at the terminal noise level.

**Diffusion likelihood.** Through the ELBO or the probability-flow ODE, diffusion models give competitive likelihoods (variational diffusion models reached state of the art in bits per dimension), but the weighting that gives good samples is not the one that gives good likelihoods.

**Discrete data.** Text and other discrete data do not fit Gaussian noising. Discrete diffusion corrupts tokens by masking or random replacement (D3PM, masked diffusion language models) and learns to reverse it; masked diffusion has become competitive at moderate scale and allows parallel, any-order generation. Autoregression still dominates general text generation, because its exact likelihood, simple training, and efficient KV-cached decoding scale well.

**Beyond sampling.** Score distillation sampling (DreamFusion) uses a pretrained 2D diffusion model as a critic to optimize a 3D representation (Chapter 51). Image editing inverts an image into noise with the deterministic ODE and regenerates with a modified prompt.

## Flow matching

### Probability paths and the continuity equation

Consider a time-dependent density $p_t(x)$ for $t\in[0,1]$ moving from a noise distribution $p_0$ to the data distribution $p_1$. If mass moves with velocity field $u_t(x)$, conservation of mass is expressed by the continuity equation

```math
\frac{\partial p_t}{\partial t}+\nabla\cdot\big(p_tu_t\big)=0.
```

In one dimension: the rate at which density increases at a point equals the net inflow of mass, $-\frac{\partial}{\partial x}(p_tu_t)$. A velocity field satisfying this equation for a given path generates it: integrating the ODE $\dot x=u_t(x)$ from $x_0\sim p_0$ produces $x_t\sim p_t$ at every time. If we could learn a field $v_\theta\approx u_t$, we could sample by solving the ODE. The difficulty is that the marginal velocity $u_t$ of an interesting path is intractable.

### Conditional flow matching

Flow matching (Lipman et al., 2023; Liu et al., 2023; Albergo and Vanden-Eijnden, 2023) builds the marginal path from simple conditional paths. Choose a coupling of noise $x_0$ and data $x_1$ and, for each pair, a path between them with known velocity. The simplest is the straight line

```math
x_t=(1-t)\thinspace x_0+t\thinspace x_1,\qquad\frac{dx_t}{dt}=x_1-x_0.
```

The marginal velocity field that generates the mixture of all these conditional paths is the conditional expectation of the conditional velocities,

```math
u_t(x)=\mathbb{E}\big[x_1-x_0\ \big|\ x_t=x\big].
```

This can be verified from the continuity equation: each conditional path satisfies it with its own velocity, and averaging the conditional equations weighted by the posterior over pairs gives the marginal equation with the averaged velocity. Since the minimizer of a squared error is the conditional expectation (Chapter 3), regressing on the conditional velocity recovers the marginal one:

```math
\mathcal{L}_{\text{CFM}}=\mathbb{E}_{t\sim\mathcal{U}[0,1],\ (x_0,x_1)}\big\Vert v_\theta\big((1-t)x_0+tx_1,\ t\big)-(x_1-x_0)\big\Vert^2.
```

The gradients of this conditional objective equal those of regressing on the intractable marginal velocity (the two losses differ by a constant independent of $\theta$). Training needs no ODE simulation, no score, and no divergence computation: sample noise, data, and a time, interpolate, and regress, exactly as simple as diffusion training. Sampling solves $\dot x=v_\theta(x,t)$ from $t=0$ to $1$ with any ODE solver.

**Relation to diffusion.** General Gaussian conditional paths $x_t=\alpha_tx_1+\sigma_tx_0$ with $x_0\sim\mathcal{N}(0,I)$ have conditional velocity $\dot\alpha_tx_1+\dot\sigma_tx_0$, and the diffusion probability-flow ODEs are flow-matching models with particular $(\alpha_t,\sigma_t)$ (with time reversed relative to the diffusion convention). Velocity prediction is a rotated parameterization of noise and data prediction, as noted above. The straight-line path is one choice that, empirically, trains and samples well; Stable Diffusion 3 and many recent image and video models use it ("rectified flow" in their terminology).

### Couplings, crossing paths, and straightness

With an independent coupling (pair each data point with independently drawn noise), the straight conditional paths of different pairs cross. At a crossing point, the marginal velocity averages different directions, so the learned ODE trajectories are curved even though every conditional path is straight, and a curved trajectory needs many solver steps. The variance of the regression target given $x_t$ is also high, slowing training.

**Optimal-transport couplings** pair noise and data to minimize the expected squared distance, which for the squared Euclidean cost produces non-crossing straight paths (the displacement interpolation of optimal transport). Exact OT between large datasets is expensive, so minibatch OT (Tong et al., 2023; Pooladian et al., 2023) solves a small assignment problem within each batch, reducing crossing and curvature. Optimal transport in raw pixel space is not semantically meaningful in high dimensions, and minibatch couplings are only approximately optimal, so the benefit is clearest in low dimensions and latent spaces.

**Rectified flow and reflow** (Liu, Gong, and Liu, 2023) straighten paths iteratively: train a flow, generate pairs $(x_0,x_1)$ by integrating its ODE from noise, and retrain on these deterministic pairs. Because a flow's trajectories never cross, the new coupling has no crossings, and each reflow makes the trajectories straighter. A perfectly straight flow can be integrated in one Euler step, $x_1=x_0+v_\theta(x_0,0)$, giving one-step generation; in practice reflow followed by distillation reaches good quality in one to a few steps. The connection between curvature and solver error is direct: the local error of an Euler step is proportional to the trajectory's acceleration $\frac{d^2x}{dt^2}$, which vanishes for straight, constant-speed paths.

**Practicalities.** Endpoint regions can be difficult: near $t=0$ the target velocity has high variance, and some models sample $t$ non-uniformly (logit-normal) to concentrate training on intermediate times. Guidance applies to flow models in the same form as to diffusion, with velocities in place of noise predictions. Time is embedded as in diffusion. Fixed-step solvers make inference cost predictable and compile well; adaptive solvers vary the number of steps per sample, which complicates batching. Flow matching is used for speech synthesis (Voicebox, F5-style text-to-speech), protein and molecule generation, and robot action generation (policies that output action chunks by flow matching).

## Distillation to few steps

Many evaluations per sample motivated distillation. Progressive distillation (Salimans and Ho, 2022) trains a student to match two teacher steps with one, halving the steps repeatedly. Consistency models (Song et al., 2023) train a network $f_\theta(x_t,t)$ to map every point on a probability-flow trajectory to the same endpoint $x_0$, enforced by requiring consistent outputs at adjacent times, allowing one- or two-step sampling. Adversarial distillation adds a discriminator loss to sharpen few-step samples, and distribution-matching distillation trains a one-step generator so that its output distribution matches the teacher's, using score differences as gradients. Distilled one-step models behave like GAN generators: fast, sharp, and somewhat less diverse.

## Derivation clinic: posterior means, scores, and probability paths

### Complete the square for a reverse diffusion step

Write $z=x_{t-1}$, $a=\alpha_t$, $b=\bar\alpha_{t-1}$, and $\beta=1-a$. The conditional log density of $z$ given $x_t,x_0$ is, up to constants,

```math
-\frac{\Vert x_t-\sqrt a\thinspace z\Vert ^2}{2\beta}
-\frac{\Vert z-\sqrt b\thinspace x_0\Vert ^2}{2(1-b)}.
```

Collect its quadratic and linear terms. The precision is $a/\beta+1/(1-b)=(1-ab)/(\beta(1-b))$, so the variance is $\beta(1-b)/(1-ab)$. Multiplying that variance by the linear coefficient $\sqrt a\thinspace x_t/\beta+\sqrt b\thinspace x_0/(1-b)$ gives the posterior mean printed earlier. At $t=1$, $b=1$ and conditioning on $x_0$ collapses the posterior to a point; the separate reconstruction term handles this boundary. A formula involving division by $1-b$ must not be applied literally there.

This posterior is conditioned on the clean example during training. At generation time, $x_0$ is unknown, and marginalizing over it generally produces a non-Gaussian reverse conditional. A Gaussian reverse model is justified as a useful small-step approximation and learned parameterization, not because Gaussian corruption forces every reverse marginal to be Gaussian. A two-mode clean distribution already supplies a counterexample.

### Derive Tweedie's identity rather than memorizing a score conversion

For $Y=aX+\sigma\epsilon$ with independent standard Gaussian $\epsilon$, the noisy marginal is $p_Y(y)=\int p_X(x)\mathcal{N}(y;ax,\sigma^2I)\thinspace dx$. Under conditions permitting differentiation under the integral,

```math
\begin{aligned}
\nabla_y\log p_Y(y)
&=\frac{\int p_X(x)\mathcal{N}(y;ax,\sigma^2I)
[-(y-ax)/\sigma^2]dx}{p_Y(y)}\\
&=-\frac{y-a\mathbb{E}[X\mid Y=y]}{\sigma^2}.
\end{aligned}
```

Hence $\mathbb{E}[X\mid Y=y]=(y+\sigma^2\nabla_y\log p_Y(y))/a$ for $a\ne0$. The optimal noise predictor is $\mathbb{E}[\epsilon\mid Y=y]=-\sigma\nabla_y\log p_Y(y)$. Squared-error regression targets a conditional expectation, not the exact latent noise of every training pair. At a high noise level in a variance-preserving process, $Y$ is mostly the added noise, making that noise easier to predict, while the clean data become harder to infer. At a low noise level, distinguishing tiny corruption from genuine detail is the challenge. These statements concern statistical targets; the neural-network objective can still be nonconvex and have many parameter minima.

### Equivalent parameterizations do not imply equivalent training

With $x_t=a_tx_0+\sigma_t\epsilon$ and $a_t^2+\sigma_t^2=1$, a noise-prediction error $\delta\epsilon$ induces clean-prediction error $\delta x_0=-(\sigma_t/a_t)\delta\epsilon$. Thus a uniform MSE on clean predictions corresponds to noise MSE weighted by $\sigma_t^2/a_t^2=1/\mathrm{SNR}(t)$. Changing the output parameterization while leaving the numerical loss weight unchanged changes the relative emphasis on noise levels. At endpoints with $a_t=0$ or $\sigma_t=0$, the affine conversions can be singular. A claim that all prediction targets are "the same" must state both the loss weighting and the nondegenerate time range.

Sampling timesteps nonuniformly is a separate choice. To estimate an objective $\sum_tw_t\ell_t$ using $t\sim q(t)$, use $w_t\ell_t/q(t)$ when $q(t)>0$ wherever $w_t\ne0$. Omitting the importance correction defines a different objective. A uniform draw estimates the mean over timesteps directly; multiply by the number of timesteps to estimate the unnormalized sum. Constant global factors can be absorbed into a learning rate, but timestep-dependent factors cannot.

### Why conditional flow regression gives the marginal velocity

Choose a joint coupling of endpoints $(X_0,X_1)$ and a differentiable path $X_t$. A common straight path is $X_t=(1-t)X_0+tX_1$, with conditional velocity $U_t=X_1-X_0$. Squared-error regression at time $t$ gives $v^\ast(x,t)=\mathbb{E}[U_t\mid X_t=x]$. To show that this is a valid marginal transport field, take any smooth compactly supported test function $\varphi$:

```math
\frac{d}{dt}\mathbb{E}[\varphi(X_t)]
=\mathbb{E}[\nabla\varphi(X_t)^\top U_t]
=\int\nabla\varphi(x)^\top v^\ast(x,t)p_t(x)\thinspace dx.
```

Integration by parts gives $\partial_tp_t=-\nabla\cdot(p_tv^\ast)$ in the weak sense. This is the continuity equation, so under suitable existence and regularity conditions, integrating the learned field transports the intended marginals. Individual conditional paths can cross; the marginal field averages their velocities at a crossing and need not reconstruct every endpoint pairing. Straight conditional paths do not guarantee that every learned ODE trajectory is straight or that one Euler step is exact.

### Same marginals do not mean the same sample paths

The probability-flow ODE and the associated diffusion SDE can share all one-time marginal distributions while producing different couplings across time. Matching $p_t$ does not establish equality of trajectory distributions. Numerical discretization and score error can also break marginal agreement in practice. To diagnose a poor sampler, separate score approximation, solver error, endpoint mismatch, and guidance-induced distribution changes; compare smaller step sizes with the same score network before retraining it.

### Laboratory: Gaussian posterior and target conversions

```python
def diffusion_depth_checks():
    import numpy as np
    a, b = 0.9, 0.7
    beta = 1-a
    variance = 1/(a/beta+1/(1-b))
    assert np.isclose(variance, beta*(1-b)/(1-a*b))
    xt, x0 = 0.4, -0.2
    mean = variance*(np.sqrt(a)*xt/beta+np.sqrt(b)*x0/(1-b))
    closed = (np.sqrt(b)*beta*x0+np.sqrt(a)*(1-b)*xt)/(1-a*b)
    assert np.isclose(mean, closed)
    signal, noise = 0.8, 0.6
    clean, eps = 2., -1.
    noisy = signal*clean+noise*eps
    velocity = signal*eps-noise*clean
    assert np.isclose(signal*noisy-noise*velocity, clean)
    assert np.isclose(noise*noisy+signal*velocity, eps)
    weights = np.array([1., 2., 3.])
    losses = np.array([2., 4., 8.])
    proposal = np.array([0.2, 0.3, 0.5])
    assert np.isclose(proposal @ (weights*losses/proposal), weights @ losses)
    print("diffusion depth: reverse square completion, rotations, importance weights passed")
diffusion_depth_checks()
```

## Few-step generation: consistency models and distillation in detail

Sampling speed is the main practical drawback of diffusion and flow models, and interviews at labs that ship image, video or audio generators often ask how one-step and few-step samplers work, what they preserve and what they lose. This section derives the consistency condition on a case with a closed-form answer and describes the main distillation methods precisely.

### Progressive distillation

A deterministic sampler such as DDIM maps noise to data through $N$ steps. Progressive distillation (Salimans and Ho, 2022) trains a student whose single step from time $t$ to $t-2\Delta$ matches two teacher steps. Because the teacher is deterministic, the target is a fixed function of the student's input, so training is ordinary regression; for a data-prediction parameterization, the student is trained to output the $\hat x_0$ that, used in one DDIM step, lands where the teacher's two steps land. After training, the student becomes the next teacher. Each round halves the number of steps, so going from 1,024 steps to 4 takes eight rounds. Errors accumulate across rounds, and the method distils one particular deterministic sampler, including its guidance weight; changing the guidance scale or the conditioning distribution requires distilling again, or conditioning the student on the guidance scale.

### The consistency condition, solved exactly for Gaussian data

The probability-flow ODE (earlier in this chapter) defines deterministic trajectories from noise to data. A consistency model (Song et al., 2023) learns a function $f_\theta(x_t,t)$ that maps any point on a trajectory to the trajectory's endpoint at the smallest time $\varepsilon$, so that $f_\theta(x_t,t)=f_\theta(x_s,s)$ for all points on the same trajectory, with the boundary condition $f_\theta(x,\varepsilon)=x$. One evaluation then generates a sample.

For one-dimensional Gaussian data $x_0\sim\mathcal N(0,\sigma_d^2)$ with variance-exploding noise $x_t=x_0+t\thinspace z$, the marginal at time $t$ is $\mathcal N(0,\sigma_d^2+t^2)$ and its score is $-x/(\sigma_d^2+t^2)$. The probability-flow ODE $\frac{dx}{dt}=-t\nabla\log p_t(x)=\frac{tx}{\sigma_d^2+t^2}$ has solutions $x_t=c\sqrt{\sigma_d^2+t^2}$, so trajectories scale every point by the ratio of standard deviations, and the exact consistency function to $\varepsilon\approx0$ is

```math
f(x_t,t)=x_t\frac{\sigma_d}{\sqrt{\sigma_d^2+t^2}}.
```

The executable check integrates the ODE numerically and confirms this map. The example also shows why consistency models are parameterized as $f_\theta(x,t)=c_{\text{skip}}(t)x+c_{\text{out}}(t)F_\theta(x,t)$ with $c_{\text{skip}}(\varepsilon)=1$ and $c_{\text{out}}(\varepsilon)=0$: the boundary condition then holds by construction, and the network only learns the correction away from the identity, which for this Gaussian is a simple shrinkage.

*Consistency distillation* trains $f_\theta$ so that its outputs at adjacent times $t_{n+1}$ and $t_n$ agree, where $x_{t_n}$ is obtained from $x_{t_{n+1}}$ by one step of an ODE solver using a pretrained diffusion model, and the target network is an exponential moving average of $f_\theta$. *Consistency training* removes the pretrained model by using the same noise sample at both times, which yields an unbiased estimate of the required score in the limit of fine time steps. Sampling can use one step, or several: denoise to an estimate of $x_0$, add noise back to an intermediate time, and denoise again, trading compute for quality. Improved training schedules and losses narrowed the gap to multi-step diffusion, but one-step samples generally remain somewhat below the best multi-step quality on diverse datasets.

### Distribution matching and adversarial distillation

Distribution-matching distillation (Yin et al., 2024) trains a one-step generator $G_\theta$ to minimize the KL divergence between its output distribution and the teacher's data distribution. The gradient of this KL with respect to generator parameters involves the difference between two scores evaluated at noised generator outputs: the score of the generator's own (fake) distribution and the score of the real distribution given by the teacher. The fake score is not known, so a second diffusion model is trained online on generator samples to estimate it. A regression loss on a small set of teacher noise-to-image pairs stabilizes training. Adversarial diffusion distillation, used in few-step image models, adds a discriminator, often built on pretrained features, so that samples look realistic even when the score-matching signal is weak.

These methods share a trade-off with GANs. They are fast, sharp and strong on prompt alignment, but they tend to reduce diversity, because both reverse-KL-like objectives and adversarial losses are mode-seeking. Evaluation should therefore report diversity measures (recall in feature space, coverage of prompts with many valid outputs) alongside FID and alignment scores, and compare at matched numbers of network evaluations.

### A worked question: making a video model ten times faster

An interviewer asks how to cut the sampling cost of a 50-step video diffusion model by a factor of ten. Options in increasing order of training cost: a better ODE solver at 15 to 25 steps, which needs no training; guidance distillation, which removes the separate unconditional pass and halves cost per step; progressive or consistency distillation to 4 to 8 steps; and distribution-matching or adversarial distillation to 1 to 2 steps. Each carries risks to check: temporal consistency across frames can degrade more than per-frame quality, rare prompts and motions can collapse to typical outputs, and safety filters tuned on the teacher's outputs must be re-evaluated. A good answer chooses based on the latency target, keeps the teacher as a quality reference, and measures diversity and temporal coherence explicitly.

### Executable consistency check

```python
# Consistency check: the exact consistency map for Gaussian data under the VE probability-flow ODE.
def consistency_checks():
    import numpy as np
    from scipy.integrate import solve_ivp
    sigma_d, T = 0.5, 10.
    ode = lambda t, x: t * x / (sigma_d**2 + t**2)
    for x_T in [-7., 1.3, 12.]:
        sol = solve_ivp(ode, (T, 1e-6), [x_T], rtol=1e-10, atol=1e-12)
        exact = x_T * sigma_d / np.sqrt(sigma_d**2 + T**2)
        assert abs(sol.y[0, -1] - exact) < 1e-7
    # Mapping the noise distribution N(0, sigma_d^2 + T^2) through f gives the data distribution.
    rng = np.random.default_rng(0)
    xT = rng.normal(scale=np.sqrt(sigma_d**2 + T**2), size=200000)
    x0 = xT * sigma_d / np.sqrt(sigma_d**2 + T**2)
    assert abs(x0.std() - sigma_d) < .005
    assert 1024 / 2**8 == 4                                    # eight halvings of progressive distillation
    print('Consistency: exact map verified; sample std', x0.std())
consistency_checks()
```

The ODE check is deterministic; the distributional check is a seeded sample. Real data are not Gaussian, so the learned consistency map is far from linear; the example only fixes the meaning of the consistency condition.

## Beyond Gaussian noise on continuous data

The chapter so far corrupts continuous data with Gaussian noise and learns to reverse it. Four extensions are now asked about in research interviews: diffusion on discrete tokens, which has produced language models trained without left-to-right factorization; generalizations of the noising path to arbitrary pairs of distributions (interpolants and Schrödinger bridges); autoregressive image models that compete with diffusion; and GFlowNets, which train samplers for unnormalized targets over discrete objects.

### Masked diffusion for discrete data

**The forward process.** For a sequence $x_0=(x^1,\ldots,x^n)$ of tokens, add a special mask token and corrupt each position independently: at time $t\in[0,1]$, position $i$ is masked with probability $1-\alpha_t$ and otherwise kept, with $\alpha_0=1$ and $\alpha_1=0$. This is the absorbing-state case of discrete diffusion (D3PM; Austin et al., 2021). A masked token stays masked as $t$ grows, so the reverse process only has to decide what to put in masked positions; unmasked positions are copied.

**The bound reduces to weighted masked language modelling.** Sahoo et al. (MDLM, 2024) and Shi et al. (2024) showed that in continuous time the negative ELBO is

```math
-\log p_\theta(x_0)\le\int_0^1\frac{-\alpha_t'}{1-\alpha_t}\thinspace\mathbb{E}_{x_t\sim q(\cdot\mid x_0)}\Big[\sum_{i:\thinspace x_t^i=\mathrm{mask}}-\log p_\theta\big(x_0^i\mid x_t\big)\Big]dt,
```

a time-weighted cross-entropy on the masked positions, as in BERT but with a masking rate that varies from 0 to 1 and a weight that makes the sum a likelihood bound. For the linear schedule $\alpha_t=1-t$ the weight is $1/t$. Two facts follow and are easy to test in an interview. First, the denoiser does not need the time as input, because the masking pattern already shows how much is masked. Second, with the exact conditionals $p(x^i\mid\text{unmasked})$, the bound equals the entropy of the data: the integral over $t$ averages, over random orders, the log-likelihood of an autoregressive factorization in that order, and every exact factorization gives the same likelihood. The laboratory computes the integral for a random distribution over three tokens and finds 2.882912 nats against an entropy of 2.882912. Masked diffusion is therefore an any-order autoregressive model trained on all orders at once, which is both its strength (no left-to-right bias, natural infilling) and its cost (it must model every conditional, many more than a left-to-right model needs).

**Score entropy.** SEDD (Lou, Meng and Ermon, 2024) parameterizes discrete diffusion by the "concrete score", the ratios $p_t(y)/p_t(x)$ between neighbouring sequences, the discrete analogue of $\nabla\log p$, and trains it with a score-entropy loss; with the absorbing process it is closely related to the masked objective above.

**Sampling and its failure mode.** Generation starts from an all-mask sequence and unmasks positions over $T$ steps. Unmasking $k$ positions in one step samples them from their individual conditionals given the current context, independently of each other, so dependencies among positions unmasked together are lost. In the laboratory, two tokens that are always equal come out different half of the time when they are unmasked in the same step, and never when they are unmasked one at a time. Fewer steps are faster but less accurate, the same trade-off as speculative and parallel decoding (Chapter 44). Remasking low-confidence tokens and choosing which positions to unmask by confidence are common heuristics.

**At scale.** LLaDA (Nie et al., 2025) trained an 8-billion-parameter masked diffusion language model from scratch and reports in-context learning competitive with LLaMA3 8B, instruction following after supervised fine-tuning, and better performance than GPT-4o on a reversal poem-completion task, which is consistent with training on all orders rather than left to right. These are the authors' benchmarks; the inference cost of many denoising steps with full bidirectional attention, which cannot reuse a KV cache in the usual way, is the practical obstacle.

### Interpolants and Schrödinger bridges

**Stochastic interpolants.** Flow matching (above) builds a path from noise to data. Albergo and Vanden-Eijnden generalize the construction to any two distributions $\rho_0$ and $\rho_1$: draw $(x_0,x_1)$ from a coupling of the two and $z\sim\mathcal{N}(0,I)$, and define

```math
x_t=\alpha(t)x_0+\beta(t)x_1+\gamma(t)z,\qquad \alpha(0)=\beta(1)=1,\ \alpha(1)=\beta(0)=\gamma(0)=\gamma(1)=0.
```

The velocity $b(t,x)=\mathbb{E}[\dot x_t\mid x_t=x]$ is learned by regression, exactly as in conditional flow matching, and transports $\rho_0$ to $\rho_1$; the noise term $\gamma$ smooths the intermediate densities and also yields a score, so the same model supports an ODE or an SDE sampler. Image-to-image translation, super-resolution and data-to-data problems fit without passing through pure noise.

**Schrödinger bridges.** Among all stochastic processes that start at $\rho_0$ and end at $\rho_1$, the Schrödinger bridge is the one closest in KL divergence to a reference process, usually Brownian motion. Its static version is entropy-regularized optimal transport,

```math
\pi^\ast=\arg\min_{\pi\in\Pi(\rho_0,\rho_1)}\int c(x,y)\thinspace d\pi(x,y)-\varepsilon H(\pi),\qquad c(x,y)=\frac{\Vert x-y\Vert^2}{2},
```

where $\varepsilon$ is proportional to the reference diffusion's variance. For discrete marginals $a,b$ the solution has the form $\pi^\ast=\mathrm{diag}(u)\thinspace e^{-C/\varepsilon}\thinspace\mathrm{diag}(v)$, and the Sinkhorn algorithm finds $u,v$ by alternately rescaling rows and columns to match the marginals (iterative proportional fitting). As $\varepsilon\to0$ the coupling approaches the optimal transport plan; in one dimension with squared cost, that plan is the monotone matching of quantiles. The laboratory runs Sinkhorn on six points per side: the mass on the monotone matching is 0.28 at $\varepsilon=1$, 0.53 at $\varepsilon=0.1$, and 1.00 at $\varepsilon=0.002$. For small $\varepsilon$ the updates must be computed in the log domain, because $e^{-C/\varepsilon}$ underflows; the plain-domain version returns NaN at $\varepsilon=0.01$ on this example. The dynamic bridge is learned by alternating fits of forward and backward diffusions (diffusion Schrödinger bridge; De Bortoli et al., 2021) or by bridge matching. The connection to the rest of the chapter is that a diffusion model is a bridge between data and a Gaussian with a fixed noising process, and that straighter paths, from optimal or entropic couplings, need fewer sampling steps (rectified flow and minibatch OT couplings above).

### Autoregressive image generation after diffusion

Raster-order autoregression over image tokens (PixelCNN, Chapter 22; VQ-GAN Transformers) needs one network evaluation per token and imposes an arbitrary order. Two designs changed the comparison with diffusion.

**Next-scale prediction.** VAR (Tian et al., 2024) tokenizes an image into a pyramid of token maps of increasing resolution with a multi-scale vector-quantized autoencoder, and generates one whole map per step, conditioned on all coarser maps, with tokens inside a map predicted in parallel. For $256\times256$ images the official configuration uses maps of side $1,2,3,4,5,6,8,10,13,16$: 680 tokens in 10 steps instead of 256 tokens in 256 steps. The order follows the structure of images (coarse to fine) rather than a raster scan, and the authors report ImageNet $256\times256$ FID of 1.80 for their largest model, better than the diffusion Transformers they compared with, together with scaling-law behaviour like that of language models. The paper won a NeurIPS 2024 best paper award.

**Continuous tokens with a diffusion head.** MAR (Li et al., 2024) keeps autoregression over a set of image tokens in random order but makes the tokens continuous: each token's distribution is modelled by a small diffusion model conditioned on the Transformer's output, trained with a per-token diffusion loss. This removes vector quantization and its reconstruction error while keeping the autoregressive backbone. The general lesson for interviews is that "autoregressive versus diffusion" is not a choice of a single axis: one can mix the order of generation, the token type (discrete or continuous), and the per-step likelihood model.

### GFlowNets: sampling in proportion to a reward

Many scientific problems require sampling discrete compositional objects $x$ (molecules, graphs, sets, programs) in proportion to an unnormalized reward $R(x)$, for diversity, rather than finding a single maximizer. A GFlowNet (Bengio et al., 2021) builds $x$ by a sequence of actions in a directed acyclic graph of partial objects, with a forward policy $P_F(s'\mid s)$, and trains it so that terminal objects are sampled with probability $R(x)/Z$.

**Trajectory balance.** For a complete trajectory $\tau=(s_0\to\cdots\to s_n=x)$, a backward policy $P_B$ that distributes probability over the parents of each state, and a learned scalar $\log Z$, the trajectory-balance loss (Malkin et al., 2022) is

```math
\mathcal{L}(\tau)=\Big(\log Z+\sum_{j}\log P_F(s_{j+1}\mid s_j)-\log R(x)-\sum_j\log P_B(s_j\mid s_{j+1})\Big)^2.
```

If it is zero on every trajectory, then summing $Z\prod P_F=R(x)\prod P_B$ over the trajectories that end in $x$ (using that $P_B$ is normalized over parents) gives $P_F^\top(x)=R(x)/Z$, the desired sampler, and $Z=\sum_xR(x)$. When the state graph is a tree, each object has one trajectory and $P_B=1$. The loss can be minimized on trajectories from any distribution with full support, so GFlowNets train off-policy, which is their main difference from policy-gradient methods with an entropy bonus; with a tree-structured graph the two coincide with maximum-entropy RL (Chapter 30). The laboratory trains a GFlowNet over the eight binary strings of length three, built by appending bits, on uniformly sampled trajectories: the learned sampling probabilities match $R/\sum R$ to three decimals and $\log Z$ matches $\log\sum R=3.178$.

### Executable checks beyond Gaussian diffusion

```python
# Checks beyond Gaussian diffusion: the masked-diffusion bound equals the entropy with exact
# conditionals, parallel unmasking loses dependence, entropic OT (the static Schrodinger bridge) by
# Sinkhorn, GFlowNet trajectory balance on a small tree, and the token count of next-scale prediction.
import itertools, numpy as np, torch
from scipy import integrate
rng = np.random.default_rng(0); torch.manual_seed(0)

# 1. Masked diffusion with the linear schedule: NELBO = int_0^1 (1/t) E[sum over masked i of -log p(x_i | unmasked)] dt.
n, V = 3, 3
P = rng.dirichlet(np.ones(V ** n) * 0.5).reshape([V] * n)       # an arbitrary joint over 3 tokens
H = -(P * np.log(P)).sum()
def cond_entropy_sum(mask):                                     # sum_{i masked} H(X_i | X_unmasked), exact
    obs = [i for i in range(n) if not mask[i]]; total = 0.
    for i in [j for j in range(n) if mask[j]]:
        Pio = P.sum(axis=tuple(j for j in range(n) if j not in obs + [i]))     # joint of (obs..., i) in index order
        Po = Pio.sum(axis=sorted(obs + [i]).index(i))
        total += -(Pio * np.log(Pio)).sum() + (Po * np.log(Po)).sum()
    return total
def integrand(t):
    return sum(t ** sum(m) * (1 - t) ** (n - sum(m)) * cond_entropy_sum(m) for m in itertools.product([0, 1], repeat=n)) / t
nelbo = integrate.quad(integrand, 0, 1)[0]
print(f"masked-diffusion bound with exact conditionals {nelbo:.6f} nats = entropy {H:.6f}"); assert abs(nelbo - H) < 1e-6

# 2. Parallel unmasking samples each masked token from its own marginal and loses their dependence.
Pxy = np.array([[0.5, 0.0], [0.0, 0.5]])                          # two tokens that are always equal
one_step = np.outer(Pxy.sum(1), Pxy.sum(0)); print("P(tokens differ): one-step parallel", one_step[0, 1] + one_step[1, 0],
                                                  " two steps (one token at a time)", 0.0)
assert one_step[0, 1] + one_step[1, 0] == 0.5

# 3. Entropic optimal transport by Sinkhorn: marginals are matched; as epsilon -> 0 the coupling becomes monotone.
x = np.sort(rng.normal(size=6)); y = np.sort(rng.normal(2, .5, size=6)); a = b = np.ones(6) / 6
Cost = (x[:, None] - y[None, :]) ** 2
from scipy.special import logsumexp
for eps in (1.0, 0.1, 0.002):                                    # log-domain updates: exp(-C/eps) underflows
    f, g = np.zeros(6), np.zeros(6)
    for _ in range(20000):
        f = eps * np.log(a) - eps * logsumexp((g[None, :] - Cost) / eps, axis=1)
        g = eps * np.log(b) - eps * logsumexp((f[:, None] - Cost) / eps, axis=0)
    Pi = np.exp((f[:, None] + g[None, :] - Cost) / eps)
    print(f"eps={eps}: marginal error {abs(Pi.sum(1) - a).max():.1e}, mass on the diagonal (monotone matching) {np.trace(Pi):.3f}")
assert np.trace(Pi) > 0.99 and abs(Pi.sum(1) - a).max() < 1e-3
with np.errstate(all='ignore'):                                   # the same updates in the plain domain at eps = 0.01
    Kmat, u = np.exp(-Cost / 0.01), np.ones(6)
    for _ in range(5000): v = b / (Kmat.T @ u); u = a / (Kmat @ v)
print("plain-domain Sinkhorn at eps=0.01 returns finite values:", bool(np.isfinite(u).all() and np.isfinite(v).all()))

# 4. GFlowNet with trajectory balance on binary strings of length 3 built by appending bits (a tree, P_B = 1).
R = torch.tensor([1., 2., 3., 4., 1., 8., 2., 3.])                    # reward of each terminal string
logits = torch.zeros(7, 2, requires_grad=True); logZ = torch.zeros(1, requires_grad=True)   # 7 internal nodes
opt = torch.optim.Adam([logits, logZ], lr=0.05)
def node(prefix): return (1 << len(prefix)) - 1 + int(''.join(map(str, prefix)) or '0', 2)
for step in range(3000):
    bits = [list(map(int, f"{i:03b}")) for i in rng.integers(0, 8, 32)]   # off-policy: uniform trajectories
    loss = 0.
    for s in bits:
        logpf = sum(torch.log_softmax(logits[node(s[:j])], 0)[s[j]] for j in range(3))
        loss = loss + (logZ + logpf - torch.log(R[int(''.join(map(str, s)), 2)])) ** 2
    opt.zero_grad(); (loss / 32).backward(); opt.step()
with torch.no_grad():
    probs = torch.tensor([float(torch.exp(sum(torch.log_softmax(logits[node(list(map(int, f'{i:03b}'))[:j])], 0)[int(f'{i:03b}'[j])]
                                              for j in range(3)))) for i in range(8)])
print("GFlowNet sampling probabilities", probs.numpy().round(3), "target", (R / R.sum()).numpy().round(3),
      "log Z", round(logZ.item(), 3), "log sum R", round(np.log(R.sum().item()), 3))
assert torch.allclose(probs, R / R.sum(), atol=0.01) and abs(logZ.item() - np.log(R.sum().item())) < 0.02

# 5. Next-scale prediction (VAR): token maps 1x1, ..., 16x16 in 10 steps vs 256 raster steps.
scales = [1, 2, 3, 4, 5, 6, 8, 10, 13, 16]
print("VAR tokens", sum(s * s for s in scales), "in", len(scales), "steps; raster autoregression: 256 tokens in 256 steps")
```

## Theory in depth: likelihood, convergence, solvers, guidance, memorisation and one-step maps

The derivations above are the core of diffusion and flow models. Research interviews in 2025–2026 go further on six questions: what the training loss is in likelihood terms and what a "weighting" really chooses; what guarantees that a sampler with an imperfect score lands near the data distribution; how fast samplers are derived and why they differ at low step counts; what classifier-free guidance samples; why a model that minimises its training objective would memorise, and why trained models usually do not; and how one-step generators are defined. Each is derived here and, where a CPU can test it, checked on data for which the score is known exactly, so that the laboratories measure the theory without the noise of a trained network.

### The continuous-time ELBO and what a loss weighting chooses

Use the variance-preserving notation $z_t=\alpha_tx+\sigma_t\epsilon$ with $\alpha_t^2+\sigma_t^2=1$, signal-to-noise ratio $\mathrm{SNR}(t)=\alpha_t^2/\sigma_t^2$ decreasing in $t$, and log-SNR $\lambda=\log\mathrm{SNR}$. Kingma et al. (2021) showed that the diffusion term of the ELBO, between two times $s< t$, is a scaled denoising error: if the model's reverse step has the form of the true posterior $q(z_s\mid z_t,x)$ with $x$ replaced by a prediction $\hat x(z_t)$, the KL divergence between the two Gaussians reduces to

```math
\mathrm{KL}\big(q(z_s\mid z_t,x)\Vert p(z_s\mid z_t)\big)=\tfrac12\big(\mathrm{SNR}(s)-\mathrm{SNR}(t)\big)\Vert x-\hat x(z_t;t)\Vert^2 .
```

Summing over $T$ equal steps and letting $T\to\infty$ turns the sum into an integral,

```math
\mathcal L_\infty=-\tfrac12\thinspace\mathbb E\int_0^1\mathrm{SNR}'(t)\thinspace\Vert x-\hat x(z_t;t)\Vert^2dt=\tfrac12\thinspace\mathbb E\int_{\mathrm{SNR}_{\min}}^{\mathrm{SNR}_{\max}}\Vert x-\hat x(z_v;v)\Vert^2dv,
```

after the change of variables $v=\mathrm{SNR}(t)$, where $z_v$ denotes the noisy sample at SNR $v$. Two consequences are worth an interview answer. First, **the continuous-time ELBO depends on the noise schedule only through its endpoints**: between them, the schedule is a change of variables. It still matters for training, because it is the sampling distribution of the Monte Carlo estimator, and so it controls the estimator's variance; Kingma et al. learn the schedule to minimise that variance. Second, **more steps give a tighter bound**: for a discrete grid the denoising error is evaluated at the noisier end of each interval, where it is larger, so $\mathcal L_T\ge\mathcal L_\infty$ and $\mathcal L_T$ decreases as the grid is refined.

**Loss weightings are ELBO weightings.** Writing the integral in $\lambda$, using $dv=e^\lambda d\lambda$ and $\Vert x-\hat x\Vert^2=e^{-\lambda}\Vert\epsilon-\hat\epsilon\Vert^2$ (because $`x-\hat x=-(\sigma/\alpha)(\epsilon-\hat\epsilon)`$), gives

```math
\mathcal L_\infty=\tfrac12\thinspace\mathbb E\int_{\lambda_{\min}}^{\lambda_{\max}}\Vert\epsilon-\hat\epsilon(z_\lambda;\lambda)\Vert^2d\lambda :
```

**the ELBO is the $\epsilon$-prediction loss with uniform weight in log-SNR.** Every practical loss is $\frac12\mathbb E\int w(\lambda)\Vert\epsilon-\hat\epsilon\Vert^2d\lambda$ for some implied weight $w$, which can be read off by converting the target and the time distribution. Three examples, derived here and verified numerically in the laboratory. The $\epsilon$-loss with $t$ uniform under the cosine schedule $\lambda=-2\log\tan(\pi t/2)$ has $w(\lambda)=\lvert dt/d\lambda\rvert=\frac{1}{2\pi\cosh(\lambda/2)}$, which peaks at $\lambda=0$ and falls like $e^{-\lvert\lambda\rvert/2}$ in both directions. The $v$-loss has $\Vert v-\hat v\Vert^2=\Vert\epsilon-\hat\epsilon\Vert^2/\alpha^2=(1+e^{-\lambda})\Vert\epsilon-\hat\epsilon\Vert^2$, so with the cosine schedule $w(\lambda)=\frac{1}{\pi}e^{-\lambda/2}$. Rectified-flow training with $x_t=(1-t)x+t\epsilon$, $t$ uniform, regresses the velocity $\epsilon-x$, whose error is $(\epsilon-\hat\epsilon)/(1-t)$, and $\lambda=2\log\frac{1-t}{t}$; multiplying the density of $\lambda$ by $(1-t)^{-2}$ gives $w(\lambda)=\frac12e^{-\lambda/2}$, the same shape as the cosine $v$-loss. Logit-normal sampling of $t$, used by Stable Diffusion 3, multiplies this by a bump around $\lambda=0$.

Kingma and Gao (2023) showed what such weightings mean. If $w(\lambda)$ is monotonically decreasing, the weighted loss equals an average of ELBOs of the data corrupted by Gaussian noise at a random level, with level distribution determined by $-w'$: training with a monotone weighting is maximum likelihood on noise-augmented data. The $e^{-\lambda/2}$ weights above are monotone; the cosine $\epsilon$-loss and logit-normal sampling are not. The practical reading is that weightings trade likelihood (uniform in $\lambda$, which gives much weight to tiny noise levels that affect only imperceptible detail) for perceptual quality (weight on the middle of the noise range, where structure is decided).

```python
# Continuous-time diffusion ELBO: invariance to the noise schedule, the schedule's effect on variance, and T-step bounds.
def diffusion_elbo_checks():
    import numpy as np
    rng = np.random.default_rng(2401)
    s2 = 4.0                                            # data x ~ N(0, s2); exact denoiser x_hat = E[x | z_v] at SNR v
    mse = lambda v: s2 / (1 + v * s2)                   # posterior variance = E||x - x_hat||^2 at SNR v
    vmin, vmax = np.exp(-10.0), np.exp(10.0)            # log-SNR from -10 to 10
    exact = 0.5 * np.log((1 + vmax * s2) / (1 + vmin * s2))      # (1/2) int_{vmin}^{vmax} mse(v) dv
    schedules = {                                       # log-SNR lambda(t), t in [0, 1], decreasing, same endpoints
        'linear in log-SNR': lambda t: 10 - 20 * t,
        'cosine (VP)': lambda t: -2 * np.log(np.tan(np.pi / 2 * (0.0000454 + (1 - 2 * 0.0000454) * t))),
        'cubic in t': lambda t: 10 - 20 * t ** 3}
    for name, lam in schedules.items():
        t = np.linspace(0, 1, 200001); L = lam(t)
        L = 10 - 20 * (L.max() - L) / (L.max() - L.min())                      # pin both endpoints exactly
        integrand = -0.5 * np.gradient(np.exp(L), t) * mse(np.exp(L))      # -(1/2) SNR'(t) E||x - x_hat||^2
        val = np.sum((integrand[1:] + integrand[:-1]) / 2 * np.diff(t))
        tt = rng.random(200000); idx = np.minimum((tt * 200000).astype(int), 200000)  # one-sample-per-example estimator
        x = rng.normal(0, np.sqrt(s2), 200000); v = np.exp(L[idx]); z = np.sqrt(v / (1 + v)) * x + np.sqrt(1 / (1 + v)) * rng.normal(size=200000)
        alpha, sig2 = np.sqrt(v / (1 + v)), 1 / (1 + v)
        x_hat = alpha * s2 / (alpha ** 2 * s2 + sig2) * z
        mc = -0.5 * np.gradient(np.exp(L), t)[idx] * (x - x_hat) ** 2
        print(f"{name:18s}: integral {val:.4f} (exact {exact:.4f}); Monte Carlo {mc.mean():.3f} +- {mc.std() / np.sqrt(len(mc)):.3f}, per-sample standard deviation {mc.std():.3g}")
        assert abs(val - exact) < 1e-3
    # Discrete-time bounds with T steps on the linear log-SNR grid decrease towards the continuous one (Kingma et al. 2021).
    prev = np.inf
    for T in (10, 100, 1000):
        v = np.exp(10 - 20 * np.arange(T + 1) / T)                      # v_0 > v_1 > ... > v_T
        L_T = 0.5 * np.sum((v[:-1] - v[1:]) * mse(v[1:]))               # SNR difference times the denoising error at the noisier end
        print(f"T={T:5d}: diffusion loss {L_T:.4f}  (continuous-time {exact:.4f})")
        assert exact < L_T < prev; prev = L_T
    # Implied ELBO weights w(lambda) of common losses with uniform t, in units of the epsilon-loss (the ELBO has w = 1).
    lam = np.linspace(-8, 8, 9)
    t_cos = 2 / np.pi * np.arctan(np.exp(-lam / 2))                       # cosine schedule: lambda = -2 log tan(pi t / 2)
    dt_cos = np.abs(np.gradient(2 / np.pi * np.arctan(np.exp(-np.linspace(-8, 8, 160001) / 2)), np.linspace(-8, 8, 160001)))[::20000]
    w_eps_cos = dt_cos                                                    # epsilon loss, uniform t: density of lambda
    w_v_cos = dt_cos * (1 + np.exp(-lam))                                 # v loss = (1 + e^-lambda) epsilon loss
    lam_f = np.linspace(-8, 8, 160001); t_rf = 1 / (1 + np.exp(lam_f / 2))  # rectified flow: lambda = 2 log((1 - t) / t)
    dt_rf = np.abs(np.gradient(t_rf, lam_f))[::20000]
    w_rf = dt_rf / (1 - 1 / (1 + np.exp(lam / 2))) ** 2                   # velocity loss = epsilon loss / (1 - t)^2
    print("lambda:                " + " ".join(f"{x:7.1f}" for x in lam))
    print("eps-loss, cosine:      " + " ".join(f"{x:7.4f}" for x in w_eps_cos) + "   (predicted sech(lambda/2) / (2 pi))")
    print("v-loss, cosine / e^(-lambda/2):     " + " ".join(f"{x:7.4f}" for x in w_v_cos / np.exp(-lam / 2)))
    print("flow matching, uniform t / e^(-lambda/2): " + " ".join(f"{x:7.4f}" for x in w_rf / np.exp(-lam / 2)))
    assert np.allclose(w_eps_cos, 1 / (2 * np.pi * np.cosh(lam / 2)), rtol=1e-4)
    assert np.allclose(w_v_cos / np.exp(-lam / 2), 1 / np.pi, rtol=1e-4) and np.allclose(w_rf / np.exp(-lam / 2), 0.5, rtol=1e-4)
diffusion_elbo_checks()
```

With Gaussian data of variance 4 and the exact denoiser, the continuous-time diffusion loss between log-SNR $-10$ and $10$ is $\frac12\log\frac{1+4e^{10}}{1+4e^{-10}}=5.6931$ nats for a linear-in-$`\lambda`$, a cosine and a cubic schedule (the integrals agree to $5\times10^{-4}$), but the per-sample standard deviation of the one-sample estimator is 11.1, 177 and 12.2: the same objective, estimated with very different variance. On the linear grid, $\mathcal L_T$ is 16.59, 6.25 and 5.75 for $T=10$, 100 and 1,000, decreasing towards 5.69. The implied weights printed by the laboratory match the three closed forms to four digits.

### When does a sampler land near the data? Convergence bounds

Let the forward SDE be $dx=f\thinspace dt+g\thinspace dW$ with marginals $p_t$, and let the sampler integrate the reverse SDE with a learned score $s_\theta$ from an initial distribution $\pi\approx p_T$. Three things can go wrong: the initial distribution, the score and the discretisation. The continuous-time part of the analysis uses Girsanov's theorem: two diffusions with the same noise coefficient $g$ and drifts that differ by $g^2(s_\theta-\nabla\log p_t)$ have path measures whose KL divergence is

```math
\mathrm{KL}(\text{true reverse path}\Vert\text{model path})=\mathrm{KL}(p_T\Vert\pi)+\tfrac12\int_0^Tg(t)^2\thinspace\mathbb E_{p_t}\Vert s_\theta(x,t)-\nabla\log p_t(x)\Vert^2dt,
```

and the data-processing inequality bounds the KL divergence between the final marginals by the same quantity. The score-error term is exactly a weighted denoising score-matching loss, which links training loss and sample quality. Chen et al. (2022) turned this into a polynomial-time guarantee for the discretised sampler assuming only an $L^2$-accurate score and mild conditions on the data, and Benton et al. (2023) sharpened the discretisation analysis to show that at most $\tilde O\big(d\log^2(1/\delta)/\varepsilon^2\big)$ steps suffice to reach accuracy $\varepsilon^2$ in KL for any distribution with finite second moments, smoothed by Gaussian noise of variance $\delta$: linear in the dimension, up to logarithms. The early-stopping level $\delta$ is essential, because data on a manifold have no density and their score diverges as $t\to0$. For the deterministic probability-flow ODE the Girsanov argument does not apply (there is no noise to absorb a drift error, and the ODE need not contract errors); Chen et al. (2023) obtain polynomial guarantees for it only with an added stochastic corrector step.

The laboratory makes these terms visible on one-dimensional Gaussian data, where every sampler output is Gaussian and its KL divergence to the target is exact. With the exact score, the KL divergence from discretisation falls about a hundredfold for each tenfold increase in the number of steps (reverse SDE $2.2\times10^{-2}$, $1.3\times10^{-4}$ and $1.2\times10^{-6}$ for 10, 100 and 1,000 steps; probability-flow ODE $2.4\times10^{-3}$, $3.9\times10^{-5}$ and $4.1\times10^{-7}$), as expected when the mean error is first order in the step and KL is quadratic in it. Starting from $\mathcal N(0,1)$ rather than $p_1$ costs nothing visible here because $\mathrm{KL}(p_1\Vert\mathcal N(0,1))=2.2\times10^{-5}$ and the reverse dynamics contract it further. With a constant bias $\delta$ added to the score, the measured KL of the SDE sampler stays below the Girsanov bound $\frac12\delta^2\int\beta$ (0.0029 against 0.0126 at $\delta=0.05$, 0.0459 against 0.2010 at $\delta=0.2$) and grows like $\delta^2$, while the probability-flow ODE with the same biased score is twelve times worse (0.0353 and 0.5650): its trajectories do not forget the error.

```python
# Sampler error on Gaussian data, where every sampler output is Gaussian: discretisation, initialisation and score error.
def sampler_error_checks():
    import numpy as np
    m0, s0sq, bmin, bmax, eps = 1.0, 0.25, 0.1, 20.0, 1e-3            # data N(1, 0.25); VP-SDE with linear beta(t)
    beta = lambda t: bmin + t * (bmax - bmin)
    alpha = lambda t: np.exp(-0.5 * (bmin * t + 0.5 * (bmax - bmin) * t ** 2))
    mean_t = lambda t: alpha(t) * m0; var_t = lambda t: alpha(t) ** 2 * s0sq + 1 - alpha(t) ** 2
    def kl(m1, v1, m2, v2): return 0.5 * (np.log(v2 / v1) + (v1 + (m1 - m2) ** 2) / v2 - 1)
    def run(N, sde, delta=0.0, exact_init=True):
        ts = np.linspace(1.0, eps, N + 1); m, V = (mean_t(1.0), var_t(1.0)) if exact_init else (0.0, 1.0)
        for t, t_next in zip(ts[:-1], ts[1:]):
            h, b = t - t_next, beta(t)
            # score s(x) = -(x - mean_t)/var_t + delta is linear in x, so the update is x <- a x + c (+ noise)
            k = 1.0 if sde else 0.5                                 # reverse SDE uses beta*score, the ODE beta/2*score
            a = 1 + h * (0.5 * b - k * b / var_t(t)); c = h * k * b * (mean_t(t) / var_t(t) + delta)
            m, V = a * m + c, a * a * V + (b * h if sde else 0.0)
        return kl(mean_t(eps), var_t(eps), m, V)                     # KL(true marginal || sampler output)
    for N in (10, 100, 1000):
        print(f"N={N:5d} steps, exact score: KL reverse-SDE {run(N, True):.2e}, probability-flow ODE {run(N, False):.2e}")
    init_term = kl(mean_t(1.0), var_t(1.0), 0.0, 1.0)
    print(f"starting from N(0,1) instead of p_1 adds at most KL(p_1 || N(0,1)) = {init_term:.1e}; measured with 1000 steps: SDE {run(1000, True, exact_init=False):.2e}")
    int_beta = bmin * (1 - eps) + 0.5 * (bmax - bmin) * (1 - eps ** 2)
    for delta in (0.05, 0.1, 0.2):
        bound = 0.5 * delta ** 2 * int_beta                          # Girsanov: (1/2) int beta(t) E||score error||^2 dt
        sde_kl, ode_kl = run(4000, True, delta), run(4000, False, delta)
        print(f"score bias {delta}: Girsanov bound {bound:.4f}; measured KL reverse-SDE {sde_kl:.4f}, probability-flow ODE {ode_kl:.4f}")
        assert sde_kl <= bound
sampler_error_checks()
```

### Fast solvers, derived

Use the EDM form of the probability-flow ODE (Karras et al., 2022), $x_\sigma=y+\sigma n$ with the denoiser $D(x;\sigma)=\mathbb E[y\mid x_\sigma=x]$:

```math
\frac{dx}{d\sigma}=\frac{x-D(x;\sigma)}{\sigma}.
```

**DDIM is the first-order exponential integrator.** Rewrite the ODE as $\frac{d}{d\sigma}\frac x\sigma=-\frac{D}{\sigma^2}$, integrate from $\sigma$ to $\sigma'$ holding $D$ at its value at the start, and obtain

```math
x_{\sigma'}=\frac{\sigma'}{\sigma}x_\sigma+\Big(1-\frac{\sigma'}{\sigma}\Big)D(x_\sigma;\sigma),
```

which is the deterministic DDIM update in this parameterisation (and coincides with Euler's method in $\sigma$, because the linear part is integrated exactly by the same formula). The step is exact whenever the denoiser's output is constant along the step, which holds at high noise, where $D$ is nearly the data mean, and is why DDIM tolerates large steps there. **DPM-Solver-2** (Lu et al., 2022) keeps the exact treatment of the linear part and evaluates $D$ at the midpoint in log-$`\sigma`$, $\sigma_m=\sqrt{\sigma\sigma'}$, after a first-order step to it, giving second-order accuracy per step for two network evaluations. **Heun's method** (EDM) averages the slope at the start and at an Euler prediction of the end: second order in $\sigma$, but without the exact linear part, so it can overshoot when steps are very large. **The time grid matters as much as the order.** EDM spaces noise levels as $\sigma_i=\big(\sigma_{\max}^{1/\rho}+\frac{i}{N-1}(\sigma_{\min}^{1/\rho}-\sigma_{\max}^{1/\rho})\big)^\rho$ with $\rho=7$, which concentrates steps at small $\sigma$ where the denoiser changes quickly.

**Preconditioning, derived.** EDM writes $D=c_{\mathrm{skip}}x+c_{\mathrm{out}}F_\theta(c_{\mathrm{in}}x,c_{\mathrm{noise}})$ and chooses the coefficients so that the network's input and its regression target have unit variance at every $\sigma$. With data of standard deviation $\sigma_d$, $\mathrm{Var}(x)=\sigma^2+\sigma_d^2$, so $c_{\mathrm{in}}=1/\sqrt{\sigma^2+\sigma_d^2}$. The target is $F^\ast=(y-c_{\mathrm{skip}}x)/c_{\mathrm{out}}$, whose variance is $\big[(1-c_{\mathrm{skip}})^2\sigma_d^2+c_{\mathrm{skip}}^2\sigma^2\big]/c_{\mathrm{out}}^2$. Choosing $c_{\mathrm{skip}}$ to minimise the numerator (so that the network's errors are amplified as little as possible) gives $c_{\mathrm{skip}}=\sigma_d^2/(\sigma^2+\sigma_d^2)$, and unit variance then requires $c_{\mathrm{out}}=\sigma\sigma_d/\sqrt{\sigma^2+\sigma_d^2}$. At low noise the model mostly copies its input and predicts a small, rescaled noise correction; at high noise it predicts the clean data. The same logic explains a 2025 result: Li and He (2025) argue that when a network has limited capacity relative to the data dimension (large-patch Transformers on raw pixels), predicting the clean image, which lies near a low-dimensional manifold, is feasible where predicting the full-dimensional noise or velocity "fails catastrophically" (their phrase), and they report competitive ImageNet results from such "just image Transformers" with patch sizes 16 and 32.

```python
# Probability-flow ODE solvers with the exact denoiser of a 1-D mixture: error against NFE for grids and solver orders.
def ode_solver_checks():
    import numpy as np
    rng = np.random.default_rng(2402)
    pis, mus, sds = np.array([0.3, 0.7]), np.array([-2.0, 1.5]), np.array([0.2, 0.5])
    def D(x, s):                                                     # E[y | x = y + s n] for the mixture, exactly
        var = sds ** 2 + s ** 2
        logw = np.log(pis) - 0.5 * np.log(var) - 0.5 * (x[:, None] - mus) ** 2 / var
        w = np.exp(logw - logw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
        return (w * (sds ** 2 * x[:, None] + s ** 2 * mus) / var).sum(1)
    smax, smin = 80.0, 0.002
    def grid(N, rho):
        i = np.arange(N); g = (smax ** (1 / rho) + i / (N - 1) * (smin ** (1 / rho) - smax ** (1 / rho))) ** rho
        return np.r_[g, 0.0]
    def solve(x, sig, method):
        nfe = 0
        for s, s_next in zip(sig[:-1], sig[1:]):
            d = (x - D(x, s)) / s; nfe += 1                         # dx/dsigma = (x - D(x; sigma)) / sigma
            if method == 'euler' or s_next == 0:
                x = x + (s_next - s) * d
            elif method == 'heun':                                  # EDM's second-order step (trapezoid)
                xe = x + (s_next - s) * d; d2 = (xe - D(xe, s_next)) / s_next; nfe += 1
                x = x + (s_next - s) * 0.5 * (d + d2)
            elif method == 'dpm2':                                  # exponential integrator, data prediction at the log-midpoint
                sm = np.sqrt(s * s_next); xm = sm / s * x + (1 - sm / s) * D(x, s)
                x = s_next / s * x + (1 - s_next / s) * D(xm, sm); nfe += 1
        return x, nfe
    x0 = smax * rng.normal(size=2000)
    ref, _ = solve(x0.copy(), grid(2000, 7.0), 'heun')
    for method, rho in (('euler', 1.0), ('euler', 7.0), ('heun', 7.0), ('dpm2', 7.0)):
        row = []
        for N in (4, 8, 16, 32):
            steps = N if method == 'euler' else N // 2 + 1         # match the number of network evaluations
            x, nfe = solve(x0.copy(), grid(steps, rho), method)
            row.append(f"NFE {nfe:2d}: {np.abs(x - ref).mean():.4f}")
        print(f"{method:5s} rho={rho:.0f}: mean |x - x_ref|  " + "; ".join(row))
    xs = ref; frac_left = (xs < 0).mean()
    print(f"reference sampler: fraction in the left component {frac_left:.3f} (data 0.300)")
    # EDM preconditioning: with c_skip, c_out from unit-variance targets, the regression target has variance 1 at every sigma.
    sd = 1.0
    for s in (0.01, 1.0, 80.0):
        c_skip, c_out = sd ** 2 / (s ** 2 + sd ** 2), s * sd / np.sqrt(s ** 2 + sd ** 2)
        y = sd * rng.normal(size=200000); xx = y + s * rng.normal(size=200000)
        print(f"sigma={s:6}: c_skip {c_skip:.4f}, c_out {c_out:.4f}, variance of the target (y - c_skip x)/c_out {np.var((y - c_skip * xx) / c_out):.4f}")
ode_solver_checks()
```

On a two-component mixture with the exact denoiser and a reference solution from 2,000 Heun steps, the mean transport error at 8, 16 and 32 network evaluations is 1.30, 1.11 and 0.77 for Euler on a uniform $\sigma$ grid and 0.35, 0.16 and 0.070 for Euler (DDIM) on the $\rho=7$ grid: the grid alone is worth a factor of ten. At 17 and 33 evaluations, Heun reaches 0.21 and 0.033 and DPM-Solver-2 0.074 and 0.021. At 5 evaluations Heun's error is 5.5, worse than first order, while DPM-Solver-2's is 0.76: the exact linear part is what makes very few steps safe. The preconditioning check confirms unit target variance at $\sigma=0.01$, 1 and 80 (0.996, 0.998, 1.003).

### What classifier-free guidance samples

At a fixed noise level, write $p_u$ for the unconditional marginal density and $p_c$ for the marginal conditioned on $c$. The guided score $(1-w)\nabla\log p_u+w\nabla\log p_c$ is the gradient of $\log(p_u^{1-w}p_c^w)$. If that product is integrable, normalize it to obtain a tilted density at this noise level. The missing step in the sampling argument is that these densities would need to follow the same forward noising process. In general, taking the product of powers after adding noise gives a different result from adding noise to the clean product of powers.

For example, take $w=1/2$ and let the clean marginal densities be centered Gaussians of variances 1 and 4. A normalized geometric mean of Gaussian densities averages their precisions, the reciprocals of the variances. The clean geometric mean therefore has variance $1/(1/2+1/8)=1.6$. Adding independent Gaussian noise of variance one gives variance $2.6$. If you add noise to each original Gaussian first, their variances become 2 and 5, so their geometric mean has variance $1/(1/4+1/10)=20/7$. The two paths give different densities. They agree in special cases, such as equal fields or $w=0$ or $w=1$. The variance calculation explains why applying the guided score at every time does not in general implement the original reverse diffusion for the clean tilted density. [Bradley and Nakkiran, Classifier-Free Guidance Is a Predictor-Corrector](https://arxiv.org/abs/2408.09000).

The laboratory shows both effects with exact scores. For two Gaussian classes at $\pm1$ with standard deviation 0.6, the CFG ODE at $w=7$ produces samples with mean 2.217 and standard deviation 0.300, whereas the tilted target has mean 1.176 and standard deviation 0.488: guidance overshoots the target it is supposed to sample and concentrates more. When the guided class has two modes, at 0.5 and 2.5, with the other class at $-1.5$, guidance with $w=4$ at all noise levels sends 99.8 percent of samples to the far mode (unguided: 50.3 percent near 0.5, 49.7 percent near 2.5). Restricting guidance to $\sigma\ge1$ gives the same collapse, and restricting it to $\sigma\le1$ leaves the mode proportions intact (49.8 percent near 0.5) but also leaves the within-mode spread unchanged (0.301 against 0.300 unguided), because at low noise the conditional and unconditional scores agree inside each mode. Guidance at high noise decides which mode a sample joins, which is where it destroys diversity; Kynkäänniemi et al. (2024) find on real models that guidance is harmful at high noise, largely unnecessary at low noise and useful in the middle, and that restricting it to that interval improves ImageNet-512 FID from 1.81 to 1.40.

**Autoguidance** (Karras et al., 2024) replaces the unconditional model by a smaller or less-trained version of the same conditional model, $D_1+w(D_1-D_0)$. The authors' argument is that the weak model makes the same kinds of errors as the strong one, only larger, so extrapolating away from it removes errors (improving quality) without the push away from other classes that reduces variation; they report record ImageNet FIDs of 1.01 at $64\times64$ and 1.25 at $512\times512$. Guidance also costs a second network evaluation per step unless it is distilled into the model (Meng et al., 2022) or applied only on an interval.

```python
# What classifier-free guidance samples: exact scores of a two-class 1-D mixture, the CFG ODE versus the tilted target.
def guidance_checks():
    import numpy as np
    rng = np.random.default_rng(2403)
    mu, s = 1.0, 0.6                                                  # class c = +1: N(+1, 0.36); class -1: N(-1, 0.36)
    def scores(x, sig):                                               # exact conditional (c = +1) and unconditional scores
        v = s ** 2 + sig ** 2
        sc = -(x - mu) / v
        lp, lm = -0.5 * (x - mu) ** 2 / v, -0.5 * (x + mu) ** 2 / v
        wp = 1 / (1 + np.exp(lm - lp))
        su = wp * (-(x - mu) / v) + (1 - wp) * (-(x + mu) / v)
        return sc, su
    def sample(w, interval=None, n=20000, steps=400):
        sig = (80 ** (1 / 7) + np.arange(steps) / (steps - 1) * (0.002 ** (1 / 7) - 80 ** (1 / 7))) ** 7
        sig = np.r_[sig, 0.0]; x = 80 * rng.normal(size=n)
        def drift(x, sg):                                             # dx/dsigma = -sigma * guided score
            sc, su = scores(x, sg)
            ww = w if (interval is None or interval[0] <= sg <= interval[1]) else 1.0
            return -sg * (su + ww * (sc - su))
        for a, b in zip(sig[:-1], sig[1:]):
            d = drift(x, a); xe = x + (b - a) * d
            x = x + (b - a) * 0.5 * (d + drift(xe, b)) if b > 0 else xe
        return x
    xg = np.linspace(-6, 8, 140001); dx = xg[1] - xg[0]
    def norm_pdf(x, m, v): return np.exp(-0.5 * (x - m) ** 2 / v) / np.sqrt(2 * np.pi * v)
    p_c = norm_pdf(xg, mu, s ** 2); p_u = 0.5 * p_c + 0.5 * norm_pdf(xg, -mu, s ** 2)
    for w in (1.0, 3.0, 7.0):
        tilt = p_u ** (1 - w) * p_c ** w; tilt /= tilt.sum() * dx      # p(x) p(c|x)^w, normalised
        tm = (xg * tilt).sum() * dx; tsd = np.sqrt(((xg - tm) ** 2 * tilt).sum() * dx)
        xs = sample(w)
        print(f"w={w:3.0f}: CFG ODE samples mean {xs.mean():.3f}, std {xs.std():.3f};  tilted target p(x)p(c|x)^w mean {tm:.3f}, std {tsd:.3f}")
        if w == 7.0: assert xs.mean() > tm + 0.5 and xs.std() < tsd - 0.1
    # Guidance decides mode membership at high noise: class +1 now has two modes, at 0.5 and 2.5; class -1 sits at -1.5.
    comps_c, comps_o = [(0.5, 0.5, 0.3), (0.5, 2.5, 0.3)], [(1.0, -1.5, 0.3)]
    comps_u = [(0.5 * a, m, sd) for a, m, sd in comps_c + comps_o]
    def mix_score(x, comps, sg):
        logs = np.stack([np.log(a) - 0.5 * np.log(sd ** 2 + sg ** 2) - 0.5 * (x - m) ** 2 / (sd ** 2 + sg ** 2) for a, m, sd in comps])
        r = np.exp(logs - logs.max(0)); r /= r.sum(0)
        return sum(r[i] * (-(x - m) / (sd ** 2 + sg ** 2)) for i, (a, m, sd) in enumerate(comps))
    scores = lambda x, sg: (mix_score(x, comps_c, sg), mix_score(x, comps_u, sg))   # rebinds the closure used by sample()
    for w, iv, label in ((1.0, None, 'no guidance'), (4.0, None, 'w=4 at all noise levels'),
                         (4.0, (1.0, 80.0), 'w=4 only for sigma >= 1'), (4.0, (0.0, 1.0), 'w=4 only for sigma <= 1')):
        xs = sample(w, iv); near, far = ((xs > -0.5) & (xs < 1.5)).mean(), ((xs > 1.5) & (xs < 3.5)).mean()
        if label.startswith('w=4 at'): assert near < 0.05
        if label.endswith('<= 1'): assert 0.45 < near < 0.55
        print(f"{label:25s}: fraction in the mode at 0.5 {near:.3f}, at 2.5 {far:.3f}; std within the mode at 2.5 {xs[(xs > 1.5) & (xs < 3.5)].std():.3f}")
guidance_checks()
```

### Why a perfect denoiser memorises, and why trained models do not

Train on $n$ examples $y_1,\dots,y_n$. The denoising objective's minimiser over all functions is the posterior mean under the empirical distribution $\hat p=\frac1n\sum_i\delta_{y_i}$, which is available in closed form:

```math
D^\ast(x;\sigma)=\sum_{i=1}^n\mathrm{softmax}_i\Big(-\frac{\Vert x-y_i\Vert^2}{2\sigma^2}\Big)y_i .
```

As $\sigma\to0$ the softmax becomes one-hot on the nearest training point, so the probability-flow ODE driven by $D^\ast$ ends exactly on a training example: **a model that minimises its training objective perfectly can only reproduce its training set.** Generalisation therefore requires that the trained network does *not* reach this minimiser, and three lines of work identify why. Kadkhodaie et al. (2023) train two networks on non-overlapping subsets of an image dataset and find that, once each subset is large enough, they learn nearly the same score and generate the same images from the same noise, distinct from both training sets; they describe the networks' inductive bias as shrinkage in a basis adapted to image geometry, with oscillating harmonic structure along contours. Kamb and Ganguli (2024) show that two biases of convolutional denoisers, locality and translation equivariance, prevent optimal score matching, and that "local score machines" built from these biases alone predict the outputs of trained convolutional diffusion models with median $r^2$ of about 0.95 on CIFAR-10, MNIST, FashionMNIST and CelebA, generating new images as mosaics of locally consistent training patches. Bonnaire et al. (2025) find two time scales in training: a time $\tau_{\mathrm{gen}}$ at which samples become good, independent of $n$, and a later time $\tau_{\mathrm{mem}}$ at which memorisation begins, growing linearly with $n$; for large enough $n$ relative to the model, memorisation does not appear even with unlimited training. Memorisation is nevertheless real at scale: Carlini et al. (2023) extracted near-copies of training images, mostly highly duplicated ones, from a deployed text-to-image model, which is why deduplication and the nearest-neighbour tests of Chapter 22 matter.

The laboratory runs the probability-flow ODE with the exact empirical denoiser of 20 points near a circle: all 2,000 samples land on training points (median distance zero to floating-point precision). Replacing the empirical distribution by a Gaussian kernel density estimate with bandwidth 0.1, whose denoiser is also closed form, produces new points (none within $10^{-3}$ of a training point, median distance 0.10) but they are blurred copies that lie further from the circle (median 0.076 against 0.032 for the memorised samples). Smoothing alone creates novelty without structure; the inductive biases of the network are what make novel samples respect the data's geometry.

```python
# Memorisation: the exact optimal denoiser of a finite training set reproduces it; a smoothed denoiser generates new points.
def memorisation_checks():
    import numpy as np
    rng = np.random.default_rng(2405)
    n = 20; th = rng.uniform(0, 2 * np.pi, n)
    Y = np.c_[np.cos(th), np.sin(th)] + 0.05 * rng.normal(size=(n, 2))           # training set: 20 points near a circle
    def D_emp(x, s, h=0.0):                                                       # optimal denoiser for (1/n) sum N(y_i, h^2 I)
        v = s ** 2 + h ** 2
        logw = -0.5 * ((x[:, None, :] - Y[None]) ** 2).sum(-1) / v
        w = np.exp(logw - logw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
        return (w[:, :, None] * (h ** 2 * x[:, None, :] + s ** 2 * Y[None]) / v).sum(1)
    def sample(h, m=2000, steps=200):
        sig = (80 ** (1 / 7) + np.arange(steps) / (steps - 1) * (0.002 ** (1 / 7) - 80 ** (1 / 7))) ** 7
        sig = np.r_[sig, 0.0]; x = 80 * rng.normal(size=(m, 2))
        for a, b in zip(sig[:-1], sig[1:]):
            d = (x - D_emp(x, a, h)) / a; xe = x + (b - a) * d
            x = x + (b - a) * 0.5 * (d + (xe - D_emp(xe, b, h)) / b) if b > 0 else xe
        return x
    for h, label in ((0.0, 'exact empirical score'), (0.1, 'smoothed, bandwidth 0.1')):
        xs = sample(h); dmin = np.sqrt(((xs[:, None] - Y[None]) ** 2).sum(-1)).min(1)
        on_circle = np.abs(np.linalg.norm(xs, axis=1) - 1)
        print(f"{label:24s}: median distance to the nearest training point {np.median(dmin):.1e}, "
              f"fraction within 1e-3 of a training point {np.mean(dmin < 1e-3):.3f}, median distance from the circle {np.median(on_circle):.3f}")
        if h == 0.0: assert np.mean(dmin < 1e-3) > 0.99
memorisation_checks()
```

### Flow maps: one-step generation by learning the solution operator

Few-step methods learn the solution operator of the probability-flow ODE instead of its velocity. With the convention $z_t=(1-t)x+t\epsilon$ ($t=0$ data, $t=1$ noise) and marginal velocity $v(z,t)$, the **flow map** $X_{r,t}$ sends $z_t$ to $z_r$ along the ODE trajectory, and the **average velocity** over $[r,t]$ is

```math
u(z_t,r,t)=\frac{1}{t-r}\int_r^tv(z_\tau,\tau)\thinspace d\tau,\qquad X_{r,t}(z_t)=z_t-(t-r)\thinspace u(z_t,r,t).
```

Differentiating $(t-r)u=\int_r^tv\thinspace d\tau$ with respect to $t$ along the trajectory gives the **MeanFlow identity** (Geng et al., 2025)

```math
u(z_t,r,t)=v(z_t,t)-(t-r)\frac{d}{dt}u(z_t,r,t),\qquad\frac{d}{dt}=v\cdot\nabla_z+\partial_t .
```

The right-hand side contains the instantaneous velocity, which conditional flow matching replaces by its unbiased conditional target $\epsilon-x$, and the total derivative of the network's own output, computed by a Jacobian–vector product. Training regresses $u_\theta$ onto the stop-gradient of that right-hand side, with no teacher; sampling in one step is $x=\epsilon-u_\theta(\epsilon,0,1)$. The authors report FID 3.43 with one network evaluation on ImageNet $256\times256$, trained from scratch. Other members of the family characterise the same object differently. Consistency models learn the map to the data end only, $X_{0,t}$, enforced by agreement at neighbouring times; continuous-time consistency models (sCM; Lu and Song, 2024) stabilise this objective and report two-step FID 1.88 on ImageNet $512\times512$. Shortcut models (Frans et al., 2024) condition on the step size and enforce self-consistency, one jump of size $2d$ equalling two jumps of size $d$. Boffi et al. (2024, 2025) give a unified framework in which flow maps are characterised by Eulerian, Lagrangian or semigroup (progressive) conditions, and any distillation scheme becomes a self-distillation method. Inductive moment matching (Zhou et al., 2025) trains few-step samplers with a distribution-level criterion and reports FID 1.99 on ImageNet $256\times256$ with 8 steps.

Why not take one Euler step with the instantaneous velocity? At $t=1$ the noisy sample is pure noise, independent of the data, so $v(z,1)=\mathbb E[\epsilon-x\mid\epsilon=z]=z-\mathbb E[x]$, and one Euler step $z-v(z,1)$ returns $\mathbb E[x]$ for every noise sample: the velocity field averages over all data points that could be reached, and only the average along the curved trajectory, which is what $u$ is, maps noise to a sample.

On Gaussian data the flow map is closed form, because each trajectory scales with the marginal standard deviation, $z_r=z_t\sqrt{\mathrm{var}(r)/\mathrm{var}(t)}$ with $\mathrm{var}(t)=(1-t)^2s^2+t^2$. The laboratory checks the MeanFlow identity by finite differences along a trajectory (both sides 0.34389644), the shortcut self-consistency (one jump and two jumps agree to eight digits), one-step sampling with the exact average velocity (sample standard deviation 0.7001 for data standard deviation 0.7), and the collapse of a single Euler step to the data mean, including for a two-component mixture whose every noise sample is mapped to its mean 0.45.

```python
# Flow maps on Gaussian data: the MeanFlow identity, one-step sampling, shortcut self-consistency, and one Euler step.
def flow_map_checks():
    import numpy as np
    rng = np.random.default_rng(2406)
    s = 0.7                                                 # data x ~ N(0, s^2); z_t = (1 - t) x + t eps, t = 0 data, t = 1 noise
    var = lambda t: (1 - t) ** 2 * s ** 2 + t ** 2
    v = lambda z, t: z * (t - (1 - t) * s ** 2) / var(t)    # marginal velocity E[eps - x | z_t = z]
    u = lambda z, r, t: z * (1 - np.sqrt(var(r) / var(t))) / (t - r)   # average velocity over [r, t] along the trajectory
    z, r, t, h = 0.83, 0.2, 0.75, 1e-6
    du_dt = (u(z + h * v(z, t), r, t + h) - u(z - h * v(z, t), r, t - h)) / (2 * h)   # total derivative along the flow
    print(f"MeanFlow identity: u = {u(z, r, t):.8f}, v - (t - r) du/dt = {v(z, t) - (t - r) * du_dt:.8f}")
    assert abs(u(z, r, t) - (v(z, t) - (t - r) * du_dt)) < 1e-7
    m = 0.4                                                 # shortcut consistency: one jump r->t equals two jumps via m
    z_mid = z - (t - m) * u(z, m, t)
    two_jumps = z - (t - m) * u(z, m, t) - (m - r) * u(z_mid, r, m)
    print(f"shortcut self-consistency: one jump {z - (t - r) * u(z, r, t):.8f}, two jumps {two_jumps:.8f}")
    eps = rng.normal(size=200000)
    one_step = eps - u(eps, 0.0, 1.0)                       # x = z_1 - u(z_1, 0, 1)
    euler = eps - v(eps, 1.0)                               # one Euler step with the instantaneous velocity
    print(f"one-step flow map: sample std {one_step.std():.4f} (data {s}); one Euler step: sample std {euler.std():.1e}, mean {euler.mean():.1e}")
    # The Euler step returns E[x] for any data: at t = 1, v(z, 1) = z - E[x]. Check on a two-component mixture.
    w, mus, sds = np.array([0.3, 0.7]), np.array([-2.0, 1.5]), np.array([0.2, 0.5])
    def v_mix(z, t):                                         # E[eps - x | z_t = z] for mixture data, exactly
        a, b = 1 - t, t; var_k = a ** 2 * sds ** 2 + b ** 2
        logp = np.log(w) - 0.5 * np.log(var_k) - 0.5 * (z[:, None] - a * mus) ** 2 / var_k
        r_ = np.exp(logp - logp.max(1, keepdims=True)); r_ /= r_.sum(1, keepdims=True)
        ex = mus + a * sds ** 2 / var_k * (z[:, None] - a * mus)       # E[x | z, k]
        ee = b / var_k * (z[:, None] - a * mus)                         # E[eps | z, k]
        return (r_ * (ee - ex)).sum(1)
    xe = eps[:1000] - v_mix(eps[:1000], 1.0)
    print(f"mixture data: one Euler step maps every noise sample to {xe.min():.4f}..{xe.max():.4f}; data mean {np.dot(w, mus):.4f}")
flow_map_checks()
```

### Distribution-matching distillation: the score-difference gradient

A one-step generator $x=G_\theta(z)$ with output density $p_\theta$ can be trained to minimise $\mathrm{KL}(p_\theta\Vert p_{\text{data}})=\mathbb E_z[\log p_\theta(G_\theta(z))-\log p_{\text{data}}(G_\theta(z))]$. Differentiating, the terms in which $\theta$ moves the sample give $\mathbb E_z\big[(\nabla_x\log p_\theta(x)-\nabla_x\log p_{\text{data}}(x))^\top\partial_\theta G_\theta(z)\big]$, and the remaining term is $\mathbb E_{p_\theta}[\partial_\theta\log p_\theta(x)]=\partial_\theta\int p_\theta=0$. The gradient is therefore a difference of two scores pushed through the generator's Jacobian (Yin et al., 2023). Neither score is usable as it stands: both distributions concentrate on thin sets where scores are undefined, so DMD evaluates them on noised samples at random noise levels, with the "real" score from the pretrained diffusion model and the "fake" score from a second diffusion model trained online on the generator's samples. A regression loss on teacher noise–image pairs (DMD) or a GAN loss and two-time-scale updates (DMD2) stabilise training. Because the objective is a reverse KL, it is mode seeking (Chapter 22), which is why distilled one-step models need diversity measured explicitly.

### Training practice that the theory explains

Three practices of 2023–2025 follow from the points above. **Post-hoc EMA** (Karras et al., 2024): the averaging length of the weight EMA matters as much as the learning rate, and storing a few snapshots of two EMA profiles lets the averaging length be chosen after training by reconstructing any EMA as a linear combination of the stored ones. **Representation alignment** (REPA; Yu et al., 2024) adds a loss that aligns a projection of the denoiser's hidden states on noisy inputs with a pretrained encoder's features of the clean image; the authors report large gains in training speed and quality for DiT and SiT models, consistent with the view that much of a diffusion model's training cost is spent learning a representation. **Latent-space design** (Chapter 22): the reconstruction–generation trade-off of tokenizers and representation autoencoders changes what the diffusion model must learn. Resolution-dependent timestep shifts and video-specific practice are in Chapter 157; reinforcement learning of flow models in Chapter 152.

## Implementation laboratory

The arrays below use Python indices from 0 to $T-1$. Index 0 stores the coefficients for forward step 1 and for the final reverse step. We derive each step's noise variance from the cosine curve, clip the individual variances, then recompute the cumulative products from those actual steps. This keeps the training marginal and reverse update consistent after clipping. The checks cover positivity, the cumulative schedule and the last sampling step.

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

def data(n):                                          # a 2D mixture of eight Gaussians on a circle
    ang = torch.randint(0, 8, (n,)) * (2 * math.pi / 8)
    return torch.stack([2 * ang.cos(), 2 * ang.sin()], -1) + 0.1 * torch.randn(n, 2)

class Net(nn.Module):                                  # time-conditioned MLP
    def __init__(self, h=256):
        super().__init__()
        self.t_emb = nn.Sequential(nn.Linear(32, h), nn.SiLU())
        self.net = nn.Sequential(nn.Linear(2 + h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))
    def forward(self, x, t):                           # t in [0, 1]
        freqs = torch.exp(torch.linspace(0, math.log(1000), 16))
        e = torch.cat([torch.sin(t[:, None] * freqs), torch.cos(t[:, None] * freqs)], -1)
        return self.net(torch.cat([x, self.t_emb(e)], -1))

# DDPM with a cosine schedule: closed-form marginals, epsilon-prediction, ancestral and DDIM sampling.
T = 1000
offset = 0.008
grid = torch.linspace(0.0, 1.0, T + 1, dtype=torch.float64)
cosine = torch.cos((grid + offset) / (1 + offset) * math.pi / 2).square()
betas = (1 - cosine[1:] / cosine[:-1]).clamp(min=1e-8, max=0.999).float()
alphas = 1 - betas
abar = alphas.cumprod(dim=0)
assert ((betas > 0) & (betas < 1)).all()
assert (abar[1:] < abar[:-1]).all()
torch.testing.assert_close(abar[:1], alphas[:1], rtol=0, atol=0)
assert 0 < abar[-1] < 1e-7

def forward_noise(clean, indices, noise):
    shape = (clean.shape[0],) + (1,) * (clean.ndim - 1)
    retention = abar[indices].reshape(shape)
    return retention.sqrt() * clean + (1 - retention).sqrt() * noise


# Two images share shape, with a different timestep for each image.
spatial = torch.arange(24, dtype=torch.float32).reshape(2, 1, 3, 4)
steps = torch.tensor([0, T - 1])
noise = torch.ones_like(spatial)
batched = forward_noise(spatial, steps, noise)
for i, index in enumerate(steps):
    expected = abar[index].sqrt() * spatial[i] + (1 - abar[index]).sqrt() * noise[i]
    torch.testing.assert_close(batched[i], expected)

eps_net = Net(); opt = torch.optim.Adam(eps_net.parameters(), 1e-3)
for step in range(4000):
    x0 = data(512); t = torch.randint(0, T, (512,)); eps = torch.randn_like(x0)
    xt = forward_noise(x0, t, eps)
    loss = F.mse_loss(eps_net(xt, t.float() / T), eps)
    opt.zero_grad(); loss.backward(); opt.step()
print("DDPM training loss:", loss.item())

def ancestral_step(x, predicted_noise, t):
    mean = (x - betas[t] / (1 - abar[t]).sqrt() * predicted_noise) / alphas[t].sqrt()
    if t == 0:
        return mean
    return mean + betas[t].sqrt() * torch.randn_like(x)


# Index zero represents the final reverse step. It must not consume RNG state.
fixture = torch.tensor([[2.0, -1.0]])
predicted_noise = torch.tensor([[0.5, 0.1]])
rng_state = torch.random.get_rng_state()
last = ancestral_step(fixture, predicted_noise, 0)
assert torch.equal(rng_state, torch.random.get_rng_state())
expected_last = (fixture - betas[0].sqrt() * predicted_noise) / alphas[0].sqrt()
torch.testing.assert_close(last, expected_last)


@torch.no_grad()
def ancestral(n):
    x = torch.randn(n, 2)
    for t in reversed(range(T)):
        e = eps_net(x, torch.full((n,), t / T))
        x = ancestral_step(x, e, t)
    return x


@torch.no_grad()
def ddim(n, steps=50):
    ts = torch.linspace(T - 1, 0, steps).long(); x = torch.randn(n, 2)
    for i, t in enumerate(ts):
        e = eps_net(x, torch.full((n,), t.item() / T))
        x0_hat = (x - (1 - abar[t]).sqrt() * e) / abar[t].sqrt()
        a_next = abar[ts[i + 1]] if i + 1 < steps else torch.tensor(1.0)
        x = a_next.sqrt() * x0_hat + (1 - a_next).sqrt() * e
    return x

def mode_coverage(x):
    ang = torch.arange(8) * (2 * math.pi / 8); centers = torch.stack([2 * ang.cos(), 2 * ang.sin()], -1)
    d = torch.cdist(x, centers); near = d.min(1).values < 0.5
    return near.float().mean().item(), torch.bincount(d.argmin(1)[near], minlength=8).tolist()
print("ancestral (1000 NFE): on-mode fraction, counts:", mode_coverage(ancestral(2000)))
print("DDIM (50 NFE):        on-mode fraction, counts:", mode_coverage(ddim(2000)))

# Flow matching with straight paths; Euler sampling with few steps.
v_net = Net(); opt = torch.optim.Adam(v_net.parameters(), 1e-3)
for step in range(4000):
    x1 = data(512); x0 = torch.randn_like(x1); t = torch.rand(512)
    xt = (1 - t)[:, None] * x0 + t[:, None] * x1
    loss = F.mse_loss(v_net(xt, t), x1 - x0)
    opt.zero_grad(); loss.backward(); opt.step()

@torch.no_grad()
def euler(n, steps):
    x = torch.randn(n, 2)
    for i in range(steps):
        t = torch.full((n,), i / steps); x = x + v_net(x, t) / steps
    return x
for k in [1, 4, 16, 64]:
    print(f"flow matching, {k:2d} Euler steps: on-mode fraction", round(mode_coverage(euler(2000, k))[0], 3))

# Denoising score matching recovers the score of a noisy 1D Gaussian mixture: compare with the exact score.
sigma = 0.5
score_net = nn.Sequential(nn.Linear(1, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))
opt = torch.optim.Adam(score_net.parameters(), 1e-3)
base = lambda n: torch.where(torch.rand(n, 1) < 0.5, torch.full((n, 1), -2.0), torch.full((n, 1), 2.0))
for _ in range(3000):
    x = base(1024); e = torch.randn_like(x)
    loss = ((score_net(x + sigma * e) + e / sigma) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
xs = torch.linspace(-3, 3, 7)[:, None]
mix = torch.distributions.MixtureSameFamily(torch.distributions.Categorical(torch.tensor([0.5, 0.5])),
                                            torch.distributions.Normal(torch.tensor([-2.0, 2.0]), torch.tensor([sigma, sigma])))
xg = xs.clone().requires_grad_(); exact, = torch.autograd.grad(mix.log_prob(xg).sum(), xg)
print("learned score:", score_net(xs).squeeze().detach().numpy().round(2))
print("exact score:  ", exact.squeeze().numpy().round(2))
```

### Match the array index to the diffusion step

| Theoretical state | Array index | Cumulative retention |
| --- | ---: | --- |
| Clean state $x_0$ | None | 1 |
| First noised state $x_1$ | 0 | $\alpha_1$ |
| Noised state $x_t$ | $t-1$ | $\prod_{j=1}^t\alpha_j$ |
| Start of the reverse sampler, $x_T$ | $T-1$ | $\prod_{j=1}^T\alpha_j$ |

During forward noising the batch can contain a separate index for each image. Gather one scalar per example and insert singleton feature dimensions before multiplying. For images shaped $(B,C,H,W)$ the resulting coefficients have shape $(B,1,1,1)$. In the reverse direction, index zero takes the final step from $x_1$ to the clean endpoint. The lab tests both the spatial broadcast and that the final reverse step leaves the noise generator untouched. [Ho, Jain and Abbeel, Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)

### Compare solvers with the same evaluation budget

Suppose a flow uses the scalar velocity $v(t,x)=2tx$, from time 0 to 1, starting at $x(0)=1$. Since $(d/dt)\log x(t)=2t$, integrating gives $\log x(t)=t^2$, hence $x(1)=e$. Euler uses one velocity evaluation per step. Heun uses two: first take an Euler trial step, then average the starting slope and the slope at the trial endpoint. With a budget of 20 evaluations, compare 20 Euler steps with 10 Heun steps. Both run to time 1 and use the exact same velocity. The test isolates integration error. A learned model would also introduce velocity estimation error.

```python
from math import e

def integrate_velocity(steps, use_heun):
    step = 1 / steps
    x = 1.0
    evaluations = 0

    def velocity(t, state):
        nonlocal evaluations
        evaluations += 1
        return 2 * t * state

    for j in range(steps):
        t = j * step
        first = velocity(t, x)
        if use_heun:
            trial = x + step * first
            second = velocity(t + step, trial)
            x += step * (first + second) / 2
        else:
            x += step * first
    return x, evaluations

euler_result, euler_evals = integrate_velocity(20, False)
heun_result, heun_evals = integrate_velocity(10, True)
assert euler_evals == heun_evals == 20
assert abs(heun_result - e) < abs(euler_result - e)
```

## Interview questions with model answers

**"Why can we sample $x_t$ directly from $x_0$?"** Composing Gaussian steps gives a Gaussian: $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon$, by induction with variances adding.

**"Why does predicting noise work?"** The ELBO's per-step KL terms are squared differences of Gaussian means, and parameterizing the mean through the noise turns them into weighted noise-regression losses; the noise predictor is also a scaled score estimate by denoising score matching.

**"Why does denoising score matching learn the marginal score?"** Squared-error regression learns the conditional expectation of its target, and the expected conditional score given the noisy point equals the score of the noisy marginal.

**"How does DDIM sample faster?"** It uses a deterministic, non-Markovian process with the same marginals, which discretizes the probability-flow ODE; re-noising the predicted clean sample allows large jumps between noise levels.

**"What is classifier-free guidance?"** Train with the condition randomly dropped, and at sampling extrapolate from the unconditional to the conditional prediction with weight $w>1$, which approximates sampling from $p(x)p(c\mid x)^w$: better adherence, less diversity.

**"Diffusion versus flow matching?"** Both learn a time-dependent field and sample by integrating it; flow matching regresses velocities along chosen paths (often straight lines), diffusion regresses noise or scores along Gaussian noising paths. With Gaussian paths they are equivalent up to parameterization; straight and OT-coupled paths reduce curvature and sampling steps.

**"Why can't you cache across diffusion steps like a KV cache?"** The input changes at every step, so activations change; only the conditioning computations are reusable.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Diffusion questions at research interviews often ask the candidate to connect the different parametrizations (noise, data, score, velocity) and to explain guidance and sampling speed from first principles.

**Q1 (math). "Relate the noise, data, score, and velocity parametrizations of a diffusion model."** With the forward process $x_t=\alpha_tx_0+\sigma_t\epsilon$, $\epsilon\sim\mathcal{N}(0,I)$, the conditional score is $\nabla_{x_t}\log q(x_t\mid x_0)=-(x_t-\alpha_tx_0)/\sigma_t^2=-\epsilon/\sigma_t$. Denoising score matching makes the network's score estimate converge to the marginal score $\nabla\log q_t(x_t)=-\mathbb{E}[\epsilon\mid x_t]/\sigma_t$. So a noise predictor $\hat\epsilon$ gives the score $-\hat\epsilon/\sigma_t$, and a data predictor follows from the same identity, $\hat x_0=(x_t-\sigma_t\hat\epsilon)/\alpha_t$. The velocity parametrization predicts $v=\alpha_t\epsilon-\sigma_tx_0$ (with $\alpha_t^2+\sigma_t^2=1$), from which $\hat x_0=\alpha_tx_t-\sigma_t\hat v$ and $\hat\epsilon=\sigma_tx_t+\alpha_t\hat v$. All four contain the same information, but the loss weighting over noise levels and the conditioning of the regression target differ: predicting $\epsilon$ is ill-posed at very low noise for $x_0$ and at very high noise for $\epsilon$ itself, and $v$-prediction is well-behaved at both ends, which is why it is used for distillation and for high-resolution models.

**Q2 (math). "State Tweedie's formula and use it to explain why the optimal denoiser is the posterior mean."** For $x_t=\alpha_tx_0+\sigma_t\epsilon$, Tweedie's formula says $\mathbb{E}[x_0\mid x_t]=(x_t+\sigma_t^2\nabla\log q_t(x_t))/\alpha_t$. It follows from differentiating $q_t(x_t)=\int q(x_t\mid x_0)q(x_0)\thinspace dx_0$ under the integral and using the Gaussian conditional score. The denoising loss $\mathbb{E}\Vert\hat x_0(x_t)-x_0\Vert^2$ is minimized by the conditional mean, so the optimal denoiser is the posterior mean, and Tweedie's formula shows that learning this mean is equivalent to learning the score. Two consequences are worth stating. At high noise, the posterior mean is a blurry average of many possible images, so a one-step prediction of $x_0$ looks blurry even when the model is perfect; sampling recovers sharpness by taking many small steps. And for Gaussian data, $x_0\sim\mathcal{N}(\mu,s^2)$, the posterior mean is linear in $x_t$, which gives a closed-form check that the laboratory performs.

**Q3 (math). "Derive classifier-free guidance and explain why it reduces diversity."** By Bayes' rule, $\nabla\log p(x_t\mid c)=\nabla\log p(x_t)+\nabla\log p(c\mid x_t)$. Classifier guidance scales the classifier term by $w$, sampling from a distribution proportional to $p(x_t)p(c\mid x_t)^w$. Classifier-free guidance obtains the classifier gradient implicitly as $\nabla\log p(c\mid x_t)=\nabla\log p(x_t\mid c)-\nabla\log p(x_t)$, using one network trained with the condition randomly dropped. In terms of noise predictions, $\tilde\epsilon=\epsilon(x_t,\varnothing)+s\thinspace(\epsilon(x_t,c)-\epsilon(x_t,\varnothing))$ with guidance scale $s=1+w$; $s=1$ is the plain conditional model. Raising $p(c\mid x)$ to a power $w>0$ sharpens the distribution towards inputs that the implicit classifier finds most typical of $c$, so samples become more prototypical and less diverse (in the laboratory's one-dimensional example, with classes $\mathcal{N}(\pm1,1)$, the class-$`+1`$ distribution has mean $1.0$ and standard deviation $1.0$ at $w=1$, while $w=3$ moves the mean to $1.44$ and shrinks the standard deviation to $0.80$), with better FID at moderate scales and worse at high ones, and saturated colours or artefacts at very high scales. The guided score is generally not the score of any diffusion process's marginals, so guided sampling is a heuristic, which explains the need for tuning.

**Q4 (depth). "Why does diffusion sampling need many steps, and how do DDIM, higher-order solvers, and distillation reduce them?"** The reverse process with Gaussian transitions is accurate only for small steps, because the true reverse transition is close to Gaussian only when the noise added per step is small. Equivalently, sampling numerically integrates an ODE or SDE whose trajectories are curved, and coarse steps accumulate discretization error. DDIM uses a deterministic update that corresponds to integrating the probability-flow ODE with a first-order method, allowing 20 to 50 steps instead of 1,000 with the same trained network. Higher-order ODE solvers designed for the diffusion ODE (DPM-Solver, DEIS, Heun's method in EDM) reach good quality in 10 to 20 steps. Progressive distillation trains a student to match two teacher steps in one, halving the steps repeatedly; consistency models train a network to map any point on a trajectory directly to its endpoint, enabling one- or two-step generation. Flow matching with straighter paths (Q7) reduces curvature itself.

**Q5 (depth). "What is the probability-flow ODE, and what does it give you that the SDE does not?"** Song et al. (2021) showed that the reverse-time SDE has a deterministic counterpart, $dx=[f(x,t)-\tfrac12g(t)^2\nabla\log p_t(x)]\thinspace dt$, whose solutions have the same marginal distributions $p_t$ as the stochastic process. It gives three things. A deterministic, invertible map between noise and data, so images can be encoded to latents and edited, which DDIM inversion uses. Exact log-likelihood computation via the instantaneous change of variables (Chapter 19, Q7), integrating the divergence of the drift. And access to off-the-shelf ODE solvers with adaptive step sizes. The stochastic sampler, in turn, corrects errors: noise injected at each step contracts accumulated errors, so with an imperfect score the SDE can give better samples than the ODE at the same number of steps; EDM (Karras et al., 2022) found that a moderate amount of stochasticity is best.

**Q6 (depth). "What goes wrong if the noise schedule does not reach pure noise at the last step?"** Many schedules used in practice, including the original Stable Diffusion's, leave a small signal at the final step: the signal-to-noise ratio at $t=T$ is small but not zero. During training the model always sees some residual of the image at $t=T$, in particular its mean brightness, while at sampling time it starts from pure noise with zero mean. The model has therefore learned to preserve the low-frequency content of its input, and generates images whose mean brightness is close to medium grey, unable to produce very dark or very bright images. Lin et al. (2024) fixed this by rescaling the schedule to zero terminal SNR, switching to $v$-prediction (since $\epsilon$-prediction is degenerate at zero SNR), and adjusting the sampler to start at the last time step; "offset noise," adding a per-image constant to the training noise, was an earlier workaround. The general lesson is that training and sampling must see the same distribution at every noise level.

**Q7 (math). "Why does conditional flow matching learn the marginal vector field, and why are straight paths useful?"** Choose a path between a noise sample $x_0$ and a data sample $x_1$, for example $x_t=(1-t)x_0+tx_1$, whose conditional velocity is $u_t=x_1-x_0$. The marginal vector field that transports the noise distribution to the data distribution is $u_t(x)=\mathbb{E}[x_1-x_0\mid x_t=x]$. Regressing a network on the conditional velocities, $\mathbb{E}\Vert v_\theta(x_t,t)-(x_1-x_0)\Vert^2$, has the same minimizer as regressing on the marginal field, because the conditional expectation minimizes squared error, exactly as in denoising score matching. So training needs no simulation and no knowledge of the marginal field. Although each conditional path is straight, the marginal flow is curved where paths cross; rectified flow (Liu et al., 2023) re-pairs noise and data by running the learned ODE and retraining on the resulting couplings, which straightens trajectories and allows few-step sampling, and minibatch optimal-transport couplings achieve a similar effect during training. For a one-dimensional Gaussian target, the marginal field is linear in $x$ and can be computed in closed form, which the laboratory compares with a Monte Carlo estimate.

**Q8 (breadth). "Why are large image models latent diffusion models?"** Running diffusion on pixels means every denoising step processes a full-resolution image, for example $512\times512\times3=786{,}432$ values. Latent diffusion (Rombach et al., 2022) first trains an autoencoder that compresses images by a factor of 8 in each spatial dimension into a latent of $64\times64\times4=16{,}384$ values, 48 times fewer, removing imperceptible high-frequency detail that is costly to model; diffusion then runs in the latent space, and the decoder maps the final latent back to pixels. Compute per step falls by roughly the compression factor, which made high-resolution text-to-image generation affordable. The autoencoder's reconstruction quality bounds the final image quality (fine text and small faces are classic failure cases), and more latent channels (16 in newer models) trade compression for fidelity. Video models apply the same idea with spatio-temporal compression.

**Q9 (math). "Write the DDPM training loss and say which weighting the simple loss corresponds to."** The variational bound decomposes into KL terms between Gaussian transitions, each of which reduces to a weighted squared error between the true and predicted noise: $L_{t-1}=\frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}\Vert\epsilon-\epsilon_\theta(x_t,t)\Vert^2$ up to constants, in DDPM notation, where $\beta_t$ is the noise added at step $t$, $\sigma_t^2$ the reverse-process variance, $\alpha_t=1-\beta_t$, and $\bar\alpha_t=\prod_{s\le t}\alpha_s$. Ho et al. (2020) dropped the weights and sampled $t$ uniformly, $`L_{\text{simple}}=\mathbb{E}_{t,x_0,\epsilon}\Vert\epsilon-\epsilon_\theta(\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,t)\Vert^2`$, which down-weights the low-noise terms relative to the bound and gave better samples, though worse likelihood. Later work (Kingma et al., 2021; Karras et al., 2022) made the weighting over noise levels, expressed as a function of the signal-to-noise ratio, an explicit design choice: the ELBO corresponds to one weighting, and sample quality is best with weightings that emphasize intermediate noise levels.

```python
# Checks for the interview answers of this section.
import numpy as np, torch
rng = np.random.default_rng(0)

# Q1: conversions between epsilon, x0, and v predictions are exact identities.
x0 = rng.standard_normal(5); eps = rng.standard_normal(5); a = 0.6; s = np.sqrt(1 - a ** 2); xt = a * x0 + s * eps; v = a * eps - s * x0
print("Q1 x0 from eps:", np.abs((xt - s * eps) / a - x0).max(), " x0 from v:", np.abs(a * xt - s * v - x0).max(), " eps from v:", np.abs(s * xt + a * v - eps).max())

# Q2: for Gaussian data, Tweedie's formula gives the linear posterior mean.
mu, sd = 2.0, 0.5; a2, s2 = 0.8, 0.6
x0s = rng.normal(mu, sd, 2_000_000); xts = a2 * x0s + s2 * rng.standard_normal(x0s.size)
var_t = a2 ** 2 * sd ** 2 + s2 ** 2; score = lambda x: -(x - a2 * mu) / var_t
for xq in (1.0, 2.5):
    m = np.abs(xts - xq) < 0.01
    print(f"Q2 x_t={xq}: empirical E[x0|x_t] {x0s[m].mean():.4f}, Tweedie {(xq + s2 ** 2 * score(xq)) / a2:.4f}")

# Q3: CFG as a combination of conditional and unconditional predictions, and its effect on a 1-D mixture.
# Data: class c=+1 ~ N(+1, 1), class -1 ~ N(-1, 1). Guided density proportional to p(x) p(c|x)^w.
xs = np.linspace(-8, 8, 4001); px = 0.5 * np.exp(-(xs - 1) ** 2 / 2) + 0.5 * np.exp(-(xs + 1) ** 2 / 2); pcx = 1 / (1 + np.exp(-2 * xs))
for w in (0, 1, 3):
    g = px * pcx ** w; g /= g.sum(); mean = (xs * g).sum(); sdv = np.sqrt(((xs - mean) ** 2 * g).sum())
    print(f"Q3 w={w}: guided mean {mean:.3f}, sd {sdv:.3f}")

# Q7: marginal flow-matching field for x0 ~ N(0,1), x1 ~ N(m, s^2), x_t = (1-t) x0 + t x1, versus Monte Carlo.
m1, s1, t = 3.0, 0.5, 0.4
X0 = rng.standard_normal(4_000_000); X1 = rng.normal(m1, s1, X0.size); Xt = (1 - t) * X0 + t * X1; U = X1 - X0
var_t7 = (1 - t) ** 2 + t ** 2 * s1 ** 2; cov = -(1 - t) + t * s1 ** 2   # Cov(x_t, x1 - x0)
for xq in (0.5, 1.5):
    msk = np.abs(Xt - xq) < 0.01; closed = m1 + cov / var_t7 * (xq - t * m1)
    print(f"Q7 x={xq}: Monte Carlo E[x1-x0|x_t] {U[msk].mean():.4f}, closed form {closed:.4f}")

# Q8: latent compression factor.
print("Q8 pixels vs latent values:", 512 * 512 * 3, 64 * 64 * 4, round(512 * 512 * 3 / (64 * 64 * 4), 1))

# Q9: the forward marginal from the closed form matches iterating the per-step process.
T = 1000; betas = np.linspace(1e-4, 0.02, T); abar = np.cumprod(1 - betas)
z = np.full(200_000, 1.5)
for b in betas[:500]: z = np.sqrt(1 - b) * z + np.sqrt(b) * rng.standard_normal(z.size)
print(f"Q9 after 500 steps: mean {z.mean():.4f} vs {np.sqrt(abar[499]) * 1.5:.4f}, var {z.var():.4f} vs {1 - abar[499]:.4f}; terminal SNR {abar[-1] / (1 - abar[-1]):.2e}")
```

**Q10 (math). "Show that a masked diffusion model trained with the continuous-time bound is a mixture of autoregressive models over all orders."** Mask each position independently with probability $t$, the linear schedule. The bound is $\int_0^1\frac1t\thinspace\mathbb{E}\big[\sum_{i\text{ masked}}-\log p_\theta(x^i\mid x_{\text{unmasked}})\big]dt$. Group the terms by the masked set $M$ of size $m$ and a position $i\in M$: the probability of $M$ is $t^m(1-t)^{n-m}$, and $\int_0^1t^{m-1}(1-t)^{n-m}dt=\frac{(m-1)!(n-m)!}{n!}$, which is exactly the probability that, in a uniformly random order of the $n$ positions, the positions outside $M$ come first and $i$ comes next. Summing gives the expected log-loss of an autoregressive model whose order is drawn uniformly at random. With exact conditionals every order gives the entropy, so the bound is tight, as the laboratory confirms on a small example.

**Q11 (depth). "Why is Sinkhorn computed in the log domain, and what does $\varepsilon$ control in a Schrödinger bridge?"** The kernel $e^{-C/\varepsilon}$ underflows to zero for costs much larger than $\varepsilon$, and the scaling vectors overflow to compensate, producing NaN. Writing $u=e^{f/\varepsilon}$, $v=e^{g/\varepsilon}$ and updating $f,g$ with log-sum-exp keeps every quantity finite. $\varepsilon$ is the entropic regularization, proportional to the reference process's diffusion coefficient: large $\varepsilon$ gives a diffuse coupling close to the independent one, small $\varepsilon$ approaches the deterministic optimal-transport map, and the number of Sinkhorn iterations needed grows as $\varepsilon$ shrinks.

**Q12 (depth). "You must propose many diverse molecules with high predicted binding. Compare a GFlowNet, a policy-gradient agent, and MCMC."** A policy-gradient agent maximizing expected reward concentrates on one mode; an entropy bonus helps but does not give samples proportional to the reward unless the problem is a tree and the bonus is the maximum-entropy one. MCMC targets $R(x)/Z$ exactly in the limit but mixes slowly between separated modes of a discrete space. A GFlowNet amortizes sampling: after training, each sample costs one forward rollout, and trajectory balance can be trained off-policy, for example on replayed high-reward trajectories, while targeting $R(x)/Z$. Its risks are mode coverage that depends on exploration during training and a biased sampler where the loss is not driven to zero. Evaluate by the number of distinct high-reward modes found per oracle call and by checking sampling frequencies against rewards on a tractable subset.

```python
# Checks for Q10-Q12.
import numpy as np
from math import factorial
from scipy import integrate
from scipy.special import logsumexp
# Q10: the time integral of t^(m-1) (1-t)^(n-m) equals (m-1)!(n-m)!/n!.
for n, m in ((4, 1), (4, 3), (7, 5)):
    num = integrate.quad(lambda t: t ** (m - 1) * (1 - t) ** (n - m), 0, 1)[0]
    print(f"Q10 n={n} m={m}: integral {num:.6f}, (m-1)!(n-m)!/n! = {factorial(m - 1) * factorial(n - m) / factorial(n):.6f}")
    assert abs(num - factorial(m - 1) * factorial(n - m) / factorial(n)) < 1e-9
# Q11: the plain-domain kernel underflows; log-sum-exp stays finite.
C = (np.arange(5)[:, None] - np.arange(5)[None, :]) ** 2 * 10.
print("Q11 smallest entry of exp(-C/eps) at eps=0.01:", np.exp(-C / 0.01).min(), " log-sum-exp finite:", bool(np.isfinite(logsumexp(-C / 0.01, axis=1)).all()))
# Q12: a reward maximizer covers one object; proportional sampling covers all modes.
R = np.array([10., 9.5, 9., 1., 1.]); print("Q12 proportional sampler", np.round(R / R.sum(), 3), "; argmax policy only index", R.argmax())
```

**Q13 (math). "Your colleague says flow matching with uniform $t$ is 'not a likelihood objective'. Is that right?"** Partly. Write any diffusion or flow loss in log-SNR $\lambda$ as $\frac12\mathbb E\int w(\lambda)\Vert\epsilon-\hat\epsilon\Vert^2d\lambda$; the continuous-time ELBO is the case $w=1$. For the straight path $x_t=(1-t)x+t\epsilon$, $\lambda=2\log\frac{1-t}{t}$, the velocity error is $(\epsilon-\hat\epsilon)/(1-t)$, and uniform $t$ gives $w(\lambda)=\frac12e^{-\lambda/2}$. That is not the ELBO, but it is monotonically decreasing, so by Kingma and Gao (2023) it equals an average of ELBOs of the data corrupted by Gaussian noise at a random level: maximum likelihood on noise-augmented data. Logit-normal sampling of $t$ makes the weight non-monotone, and then that reading is lost. The likelihood itself can still be computed for any trained model through the probability-flow ODE.

**Q14 (depth). "What guarantees that a diffusion sampler with an imperfect score produces approximately the right distribution?"** For the reverse SDE, Girsanov's theorem bounds the KL divergence between the true and model path measures by the initialisation error $\mathrm{KL}(p_T\Vert\pi)$ plus $\frac12\int g^2\mathbb E\Vert s_\theta-\nabla\log p_t\Vert^2dt$, a weighted score-matching loss, and the data-processing inequality passes the bound to the final marginal; discretisation adds a term controlled by the step size, which Benton et al. (2023) show needs only about $d\log^2(1/\delta)/\varepsilon^2$ steps for KL accuracy $\varepsilon^2$ at early-stopping noise $\delta$. Two caveats: the bound is for data smoothed at level $\delta$, since manifold data have no score at $t=0$, and it does not cover the deterministic ODE, which does not contract errors and needs a corrector for its guarantees. The laboratory shows the difference on Gaussian data: the same score bias gives about twelve times more KL through the ODE than through the SDE.

**Q15 (depth). "Guidance at $w=7$ makes images over-saturated and less diverse. Explain from theory, and propose two fixes."** At each noise level the guided score combines the conditional and unconditional score fields. The resulting tilted densities generally differ from the forward-noised versions of the clean tilted target, as the two-Gaussian example shows. A large guidance weight can therefore move samples far from the distribution suggested by the clean-density formula. Analyses on mixtures show that large $w$ pushes samples to the far boundary of the class support, and with score errors off it; in the laboratory, $w=7$ moves the class mean from 1 to 2.2 where the tilted target would put it at 1.18. Guidance applied at high noise also decides which mode of the class a sample joins, which is where diversity is lost. Fixes: restrict guidance to an interval of intermediate noise levels (Kynkäänniemi et al., 2024), use autoguidance with a weaker version of the model to improve quality without the push away from other classes (Karras et al., 2024), lower $w$ with a better conditional model, or rescale the guided prediction's norm to the conditional one's to avoid saturation.

**Q16 (math). "Why can't one Euler step of a flow-matching model generate an image, and what do MeanFlow and consistency models learn instead?"** At $t=1$ the noisy sample is pure noise, independent of the data, so the optimal velocity is $v(z,1)=z-\mathbb E[x]$ and one Euler step from any noise sample returns the data mean. The instantaneous velocity averages over every data point a trajectory could reach; generation needs the integral of the velocity along the curved trajectory. Flow-map models learn that integral directly: MeanFlow learns the average velocity $u(z,r,t)$, trained through the identity $u=v-(t-r)\frac{d}{dt}u$ with a Jacobian–vector product, and samples with $x=\epsilon-u(\epsilon,0,1)$; consistency models learn the map to the data end, $X_{0,t}$, by enforcing agreement along trajectories; shortcut models condition on the step size and enforce that one double step equals two single steps.

```python
# Checks for Q13-Q16.
import numpy as np
lam = np.array([-4.0, 0.0, 4.0]); t = 1 / (1 + np.exp(lam / 2))
print("Q13 flow-matching weight at lambda = -4, 0, 4:", np.round(0.5 * np.exp(-lam / 2), 4), " monotone decreasing:", bool(np.all(np.diff(0.5 * np.exp(-lam / 2)) < 0)))
print("Q14 Girsanov bound for a score bias 0.1 on the VP schedule beta in [0.1, 20]:", round(0.5 * 0.1 ** 2 * (0.1 + 0.5 * 19.9), 4))
rng = np.random.default_rng(2407); eps = rng.normal(size=5)
print("Q16 one Euler step from five noise samples with data mean 0.45:", np.round(eps - (eps - 0.45), 6))
```

## Exercises

**Exercise 24.1.** Show that $\tilde\mu_t=\frac{1}{\sqrt{\alpha_t}}\big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon\big)$ when $x_0=(x_t-\sqrt{1-\bar\alpha_t}\epsilon)/\sqrt{\bar\alpha_t}$.

*Solution.* Substitute into $\tilde\mu_t=\frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}x_0+\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t$. Using $\sqrt{\bar\alpha_{t-1}}/\sqrt{\bar\alpha_t}=1/\sqrt{\alpha_t}$, the coefficient of $x_t$ becomes $\frac{\beta_t/\sqrt{\alpha_t}+\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}=\frac{\beta_t+\alpha_t-\bar\alpha_t}{\sqrt{\alpha_t}(1-\bar\alpha_t)}=\frac{1}{\sqrt{\alpha_t}}$, and the coefficient of $\epsilon$ is $-\frac{\beta_t\sqrt{1-\bar\alpha_t}}{\sqrt{\alpha_t}(1-\bar\alpha_t)}=-\frac{\beta_t}{\sqrt{\alpha_t}\sqrt{1-\bar\alpha_t}}$.

**Exercise 24.2.** For the straight path $x_t=(1-t)x_0+tx_1$ with $x_0\sim\mathcal{N}(0,1)$ and a single data point $x_1=c$, what is the marginal velocity field?

*Solution.* Given $x_t=x$, $x_0=(x-tc)/(1-t)$ is determined, so $u_t(x)=c-x_0=\frac{c-x}{1-t}$: every point moves straight toward $c$ and arrives at $t=1$.

**Exercise 24.3.** With classifier-free guidance weight $w=7$ and 30 sampling steps, how many network evaluations does one image need, and how could this be reduced?

*Solution.* $2\cdot30=60$ (conditional and unconditional per step). Batch the two predictions together (same count, better utilization), apply guidance only on a subset of steps, distil guidance into a single conditional model, or use a distilled few-step sampler.

**Exercise 24.4.** Explain why the probability-flow ODE and the reverse SDE produce the same marginals but different individual samples.

*Solution.* Both satisfy the same Fokker-Planck equation for $p_t$, so their distributions at each time agree; but the ODE is deterministic given the initial noise, while the SDE injects fresh noise along the way, so a given starting point maps to different samples.

**Exercise 24.5.** Give the weight in the masked-diffusion bound for the schedule $\alpha_t=\cos(\pi t/2)$ and explain why the value of the bound does not depend on the schedule in continuous time.

*Solution.* $-\alpha_t'/(1-\alpha_t)=\frac{\pi}{2}\sin(\pi t/2)/(1-\cos(\pi t/2))$. Substituting $s=1-\alpha_t$, the masking probability, turns the bound into $`\int_0^1\frac1s\thinspace\mathbb{E}_s[\cdots]ds`$, the linear-schedule form: in continuous time the schedule only reparameterizes time. It still matters for the variance of the Monte Carlo estimate of the integral and for which masking rates training emphasizes.

**Exercise 24.6.** A masked diffusion language model generates 256 tokens in 32 steps, unmasking 8 per step. Name the error this introduces, and two ways to reduce it without increasing the number of steps.

*Solution.* Tokens unmasked in the same step are sampled independently given the context, so their dependencies are ignored (for example, two words of a fixed phrase). Choose which positions to unmask by confidence, so that tokens unmasked together are nearly determined by the context, or allow remasking of low-confidence tokens in later steps; unmasking positions that are far apart, and therefore weakly dependent, also helps.

**Exercise 24.7.** Show that for a GFlowNet on a tree, trajectory balance with zero loss implies $P_F(x)=R(x)/Z$, and that $Z$ is then the total reward.

*Solution.* On a tree every terminal $x$ has one trajectory and $P_B=1$, so zero loss gives $Z\prod_jP_F(s_{j+1}\mid s_j)=R(x)$, that is $P_F(x)=R(x)/Z$. Summing over $x$, the left side sums to 1 because $P_F$ is a probability distribution over terminal objects, so $Z=\sum_xR(x)$.

**Exercise 24.8.** Show that the $v$-prediction loss with the cosine schedule and uniform $t$ corresponds to the ELBO weight $w(\lambda)=\frac1\pi e^{-\lambda/2}$.

*Solution.* With $\alpha^2+\sigma^2=1$, $v-\hat v=\alpha(\epsilon-\hat\epsilon)-\sigma(x-\hat x)$ and $x-\hat x=-(\sigma/\alpha)(\epsilon-\hat\epsilon)$, so $v-\hat v=(\epsilon-\hat\epsilon)/\alpha$ and $\Vert v-\hat v\Vert^2=(1+e^{-\lambda})\Vert\epsilon-\hat\epsilon\Vert^2$. Under the cosine schedule, $t=\frac2\pi\arctan(e^{-\lambda/2})$ and $\lvert dt/d\lambda\rvert=\frac{1}{2\pi\cosh(\lambda/2)}=\frac{e^{-\lambda/2}}{\pi(1+e^{-\lambda})}$. The product is $\frac1\pi e^{-\lambda/2}$.

**Exercise 24.9.** Derive the DDIM update in the EDM parameterisation as the exact solution of the probability-flow ODE when the denoiser's output is held constant over the step. When is that assumption accurate?

*Solution.* $\frac{d}{d\sigma}(x/\sigma)=\frac{x'}{\sigma}-\frac{x}{\sigma^2}=\frac{x-D}{\sigma^2}-\frac{x}{\sigma^2}=-\frac{D}{\sigma^2}$. Integrating with $D$ fixed, $\frac{x_{\sigma'}}{\sigma'}-\frac{x_\sigma}{\sigma}=D\big(\frac1{\sigma'}-\frac1\sigma\big)$, so $x_{\sigma'}=\frac{\sigma'}{\sigma}x_\sigma+(1-\frac{\sigma'}{\sigma})D$. The assumption holds when the posterior mean barely changes over the step: at high noise, where it is close to the data mean, and over short steps at low noise.

**Exercise 24.10.** Prove that the exact empirical denoiser's probability-flow ODE ends on a training point, assuming the trajectory's limit is not equidistant from two training points.

*Solution.* $D^\ast(x;\sigma)=\sum_i\pi_i(x,\sigma)y_i$ with $\pi_i\propto\exp(-\Vert x-y_i\Vert^2/2\sigma^2)$. If $x$ stays bounded and has a unique nearest training point $y_k$ in the limit, the ratios $\pi_i/\pi_k=\exp(-(\Vert x-y_i\Vert^2-\Vert x-y_k\Vert^2)/2\sigma^2)\to0$, so $D^\ast\to y_k$. The DDIM form of the ODE gives $x_{\sigma'}=\frac{\sigma'}{\sigma}x_\sigma+(1-\frac{\sigma'}\sigma)D^\ast$; letting $\sigma'\to0$, the first term vanishes and $x\to y_k$.

**Exercise 24.11.** For Gaussian data $x\sim\mathcal N(0,s^2)$ and the path $z_t=(1-t)x+t\epsilon$, find the average velocity $u(z,0,1)$ and show that $\epsilon-u(\epsilon,0,1)\sim\mathcal N(0,s^2)$.

*Solution.* Trajectories scale with the marginal standard deviation $\sqrt{(1-t)^2s^2+t^2}$, which is 1 at $t=1$ and $s$ at $t=0$, so $z_0=sz_1$ and $u(z,0,1)=z_1-z_0=(1-s)z$. Then $\epsilon-u=s\epsilon\sim\mathcal N(0,s^2)$.

## Fundamentals and follow-up

### Interpolants and velocity

**Fundamentals.** A path moves from noise endpoint $a=2$ to target $b=6$ as $x_t=(1-t)a+tb$ with $0\le t\le1$. Compute the midpoint and the velocity.

**Follow-up.** Two paths are equally likely, with endpoints $(0,4)$ and $(4,0)$. A model sees only the midpoint and time and minimizes squared velocity error. What is its optimal prediction at the crossing?

### Worked solutions

**Fundamentals.** At $t=1/2$ the midpoint is 4. Differentiating with $a$ and $b$ fixed gives the constant velocity $b-a=4$.

**Follow-up.** Both paths give position 2 at $t=1/2$. Their velocities are $+4$ and $-4$. The conditional squared loss of a prediction $v$ is $((v-4)^2+(v+4)^2)/2=v^2+16$, minimized at $v=0$. The conditional mean can be different from every individual path velocity.

## Further reading

The appendix collection on diffusion and flow matching ([B10](source:B10)) contains three complete treatments: a book-length account of the principles of diffusion models, the MIT 6.S184 notes on flow matching and diffusion, and a tutorial for imaging and vision. *Understanding Deep Learning*, chapter 18 ([B01](source:B01)), gives a careful introduction. Primary sources: Sohl-Dickstein et al. (2015); Ho, Jain, and Abbeel, "DDPM" (2020); Song and Ermon (2019); Song et al., "Score-based generative modeling through SDEs" (2021); Song, Meng, and Ermon, "DDIM" (2021); Vincent (2011) for denoising score matching; Nichol and Dhariwal (2021); Dhariwal and Nichol (2021); Ho and Salimans, "Classifier-free diffusion guidance" (2022); Rombach et al., "Latent diffusion" (2022); Karras et al., "Elucidating the design space" (2022); Salimans and Ho (2022) for progressive distillation and $v$-prediction; Song et al., "Consistency models" (2023); Lipman et al., "Flow matching for generative modeling" (2023); Liu, Gong, and Liu, "Rectified flow" (2023); Albergo and Vanden-Eijnden (2023); Tong et al. (2023) for minibatch OT; Esser et al., "Scaling rectified flow Transformers" (2024). Beyond Gaussian diffusion: Austin et al., "Structured denoising diffusion models in discrete state-spaces" (NeurIPS 2021); Sahoo et al., "Simple and effective masked diffusion language models" (NeurIPS 2024); Shi et al., "Simplified and generalized masked diffusion for discrete data" (NeurIPS 2024); Lou, Meng, and Ermon, "Discrete diffusion modeling by estimating the ratios of the data distribution" (ICML 2024); Nie et al., "Large language diffusion models" (2025); Albergo and Vanden-Eijnden, "Building normalizing flows with stochastic interpolants" (ICLR 2023); Albergo, Boffi, and Vanden-Eijnden, "Stochastic interpolants: a unifying framework for flows and diffusions" (2023); De Bortoli et al., "Diffusion Schrödinger bridge" (NeurIPS 2021); Cuturi, "Sinkhorn distances" (NeurIPS 2013); Tian et al., "Visual autoregressive modeling: scalable image generation via next-scale prediction" (NeurIPS 2024); Li et al., "Autoregressive image generation without vector quantization" (NeurIPS 2024); Bengio et al., "Flow network based generative models for non-iterative diverse candidate generation" (NeurIPS 2021); Malkin et al., "Trajectory balance: improved credit assignment in GFlowNets" (NeurIPS 2022).
