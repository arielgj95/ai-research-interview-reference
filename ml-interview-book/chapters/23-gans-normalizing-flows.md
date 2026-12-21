# Generative adversarial networks and normalizing flows

Suppose you want a model that generates new images. One approach is to give it a random input and train another network to judge whether the result could have come from the training set. This is a generative adversarial network, or GAN. Another approach is to start with a distribution whose density you can compute, then learn an invertible transformation that bends it into the shape of the data. This is a normalizing flow. Its inverse lets you score an observed image as well as generate one.

## Generative adversarial networks

### The game

A generator $G_\theta$ maps noise $z\sim p(z)$ to samples $G_\theta(z)$, inducing a distribution $p_g$. A discriminator $D_\phi:x\mapsto(0,1)$ estimates the probability that $x$ is real. Goodfellow et al. (2014) defined the minimax game

```math
\min_G\max_DV(D,G)=\mathbb{E}_{x\sim p_{\text{data}}}[\log D(x)]+\mathbb{E}_{z\sim p(z)}[\log(1-D(G(z)))].
```

The discriminator is trained as a binary classifier with cross-entropy, labelling real samples 1 and generated samples 0; the generator is trained to fool it.

### The optimal discriminator and the Jensen-Shannon divergence

Fix the generator. Write $a=p_{\mathrm{data}}(x)$ and $b=p_g(x)$ for the two densities at a particular input $x$, measured against the same underlying measure $\mu$. Use counting measure for discrete outcomes or ordinary volume for continuous ones. We can combine the two expectations in the game into one integral because both are now over $x$. At each $x$ the contribution to that integral is $F(y)=a\log y+b\log(1-y)$, where $y=D(x)$. Allow any measurable discriminator taking values in $[0,1]$, including the endpoints for the theoretical optimum. Then each choice of $y$ can be optimized separately.

When $a,b>0$, set $F'(y)=a/y-b/(1-y)=0$. Multiplying by $y(1-y)$ gives $a(1-y)=by$, so $y=a/(a+b)$. The second derivative $-a/y^2-b/(1-y)^2$ is negative throughout $(0,1)$, so this is the unique maximizer. If only $a$ is positive, $F$ increases up to $y=1$. If only $b$ is positive, it decreases from its maximum at $y=0$. The density ratio formula therefore applies anywhere $a+b>0$. Where both densities vanish the choice of $D(x)$ has no effect.

Set $m=(p_{\mathrm{data}}+p_g)/2$. For two densities $p$ and $q$, the Kullback–Leibler divergence is $\mathrm{KL}(p\Vert q)=\int p(x)\log(p(x)/q(x))\thinspace d\mu$, with zero contribution wherever $p=0$. The Jensen–Shannon divergence between $p_{\mathrm{data}}$ and $p_g$ is the average of their two KL divergences to $m$. Substitution gives

```math
\begin{aligned}
V(D^*,G)
&= \int p_{\mathrm{data}}\log\frac{p_{\mathrm{data}}}{2m}\,d\mu
   +\int p_g\log\frac{p_g}{2m}\,d\mu \\
&= \mathrm{KL}(p_{\mathrm{data}}\Vert m)+\mathrm{KL}(p_g\Vert m)-2\log 2.
\end{aligned}
```

The last term comes from integrating each density to one. Each KL divergence is nonnegative. For example, on the support of $p$, the inequality $-\log u\ge 1-u$ for $u>0$ gives $\mathrm{KL}(p\Vert m)\ge 1-\int_{p>0}m(x)\thinspace d\mu\ge0$. Equality requires $m=p$ almost everywhere. The generator with the smallest possible objective therefore has $p_g=p_{\mathrm{data}}$, if its model family can represent that distribution. At this optimum the discriminator outputs $1/2$ wherever the shared density is positive and the value of the game is $-\log 4$.

**Quick exercise.** Suppose real samples are red with probability $3/4$ and blue with probability $1/4$. The generator reverses those probabilities. What does the optimum discriminator output?

**Solution.** The red masses add to one, so $`D^*(\mathrm{red})=(3/4)/1=3/4`$. Likewise $`D^*(\mathrm{blue})=1/4`$. In the red class, there are three real examples per fake example in expectation when the two sources are sampled equally often. The discriminator's red odds are therefore three to one.

### Why optimization is hard

**Saturation.** Early in training the generator is poor and the discriminator easily rejects its samples, $D(G(z))\approx0$. Then $\log(1-D(G(z)))$ is flat: its gradient with respect to the discriminator's logit $\ell$ is $-\sigma(\ell)\approx0$, so the generator receives almost no signal. The non-saturating generator loss maximizes $\log D(G(z))$ instead, whose gradient with respect to the logit is $1-\sigma(\ell)\approx1$ in the same regime. It has the same fixed point but different dynamics, and it is the standard choice; with an optimal discriminator it corresponds to minimizing $D_{\mathrm{KL}}(p_g\Vert p_{\text{data}})-2\thinspace \mathrm{JS}$, a mode-seeking objective.

**Disjoint supports.** Real images lie near a low-dimensional manifold, and early generated images lie near another; the two manifolds are generically disjoint, in which case a perfect discriminator exists, the Jensen-Shannon divergence is constant at $\log2$ regardless of how close the manifolds are, and its gradient with respect to the generator vanishes (Arjovsky and Bottou, 2017). This motivates divergences that remain informative for disjoint supports, such as the Wasserstein distance, and techniques that blur the supports, such as instance noise (adding noise to real and fake inputs of the discriminator).

**Game dynamics.** Simultaneous gradient descent on a minimax game need not converge even for simple problems: on $\min_x\max_yxy$, gradient descent-ascent spirals outward around the equilibrium. GAN training can oscillate, and generator loss values say little about sample quality, since they depend on the discriminator's current strength.

### Mode collapse

The generator may produce only a few distinct outputs, all of which fool the current discriminator. If the discriminator then learns to reject them, the generator jumps to other modes, and the two chase each other. Mode collapse (all samples nearly identical) and mode dropping (some data modes never generated) follow from the mode-seeking nature of the non-saturating objective and from the generator optimizing against a single, momentary discriminator. Remedies include minibatch discrimination and minibatch standard-deviation features (letting the discriminator see statistics across a batch, so it can detect lack of diversity), feature matching (training the generator to match the mean of intermediate discriminator features on real data), unrolled discriminator updates, Wasserstein objectives, and regularization.

### Wasserstein GANs

The Wasserstein-1 (earth mover's) distance is the minimal cost of transporting the mass of one distribution onto the other, with cost equal to distance moved:

```math
W_1(p,q)=\inf_{\gamma\in\Pi(p,q)}\mathbb{E}_{(x,y)\sim\gamma}\Vert x-y\Vert,
```

where a coupling $\gamma$ is a joint distribution on source and destination points. Its source marginal must be $p$ and its destination marginal must be $q$. For two point masses, one at 0 and one at $\delta$, there is only one possible coupling. It moves the full unit of mass by $|\delta|$, so $W_1=|\delta|$. At every nonzero $\delta$, the Jensen–Shannon divergence is $\log 2$. The transport distance decreases continuously to zero as the point masses approach each other and has a corner at zero. Computing it directly is an optimal-transport problem. The Kantorovich-Rubinstein duality gives

```math
W_1(p,q)=\sup_{\Vert f\Vert_L\le1}\ \mathbb{E}_{x\sim p}[f(x)]-\mathbb{E}_{x\sim q}[f(x)],
```

a supremum over 1-Lipschitz functions. The WGAN (Arjovsky, Chintala, and Bottou, 2017) trains a critic $f_\phi$ (no sigmoid, real-valued output) to maximize $`\mathbb{E}_{\text{data}}[f]-\mathbb{E}_g[f]`$, approximating the Kantorovich potential, and the generator to minimize $`-\mathbb{E}_z[f(G(z))]`$. The constraint fixes the scale of the critic. Suppose a critic gives an expectation difference of $c>0$. Multiplying its values by a constant $a>0$ gives difference $ac$, so an unconstrained function class containing all such rescalings has no finite optimum. When the two distributions are identical, every integrable critic has difference zero. The original paper enforced it crudely by clipping weights to a small box, which limits capacity and causes optimization problems. WGAN-GP (Gulrajani et al., 2017) instead penalizes the critic's gradient norm on random interpolates $\hat x$ between real and fake samples,

```math
\lambda\thinspace \mathbb{E}_{\hat x}\big[(\Vert\nabla_{\hat x}f(\hat x)\Vert-1)^2\big],
```

A differentiable optimal critic can have gradient norm one along segments joining optimally coupled points. The training penalty samples interpolates between real and generated draws, which usually come from independent samples rather than that optimal coupling. It controls the sampled gradient norms. To update the critic using this penalty, differentiate the input gradient with respect to the critic parameters. In PyTorch that requires keeping a differentiable graph for the first gradient (`create_graph=True`). Because the critic estimates a distance that remains informative even when it is near-optimal, it can be trained for several steps per generator step, and its loss correlates with sample quality better than the original GAN loss. The relation to modern flow matching and optimal-transport paths is developed in Chapter 24.

### Spectral normalization and other regularizers

The Lipschitz constant of a composition is at most the product of the layers' Lipschitz constants, and for a linear layer that constant is its spectral norm $\sigma_{\max}(W)$; 1-Lipschitz activations such as ReLU and leaky ReLU do not increase it. Spectral normalization (Miyato et al., 2018) divides each weight matrix by an estimate of its largest singular value, obtained with one step of power iteration per training step (Chapter 1), bounding the discriminator's Lipschitz constant. It is cheap, stabilizes training of both standard and Wasserstein objectives, and became a default for discriminators. Regularizing the discriminator matters for reasons beyond overfitting: a discriminator with uncontrolled gradients gives the generator uninformative or exploding gradients. Other regularizers include the $R_1$ penalty $`\frac\gamma2\mathbb{E}_{\text{data}}\Vert\nabla_xD(x)\Vert^2`$ on real data only (Mescheder et al., 2018, which showed it makes training locally convergent), one-sided label smoothing (targets of 0.9 for real samples), and data augmentation applied identically to real and fake images (DiffAugment, ADA), which lets GANs train on small datasets without the discriminator memorizing them.

### Conditional generation and architectures

A conditional GAN feeds a label or other condition $c$ to both networks. The projection discriminator computes $D(x,c)=\psi(\phi(x))+e_c^\top\phi(x)$, an inner product between a class embedding and image features, which is better motivated than concatenating labels to inputs because it corresponds to a log-density-ratio model of a particular form. BigGAN scaled class-conditional GANs with large batches, spectral normalization, and the truncation trick: sampling $z$ from a truncated normal (resampling components with large magnitude) concentrates samples in high-density regions of the latent space, trading diversity for fidelity. StyleGAN maps $z$ through an MLP to an intermediate latent $w$ that modulates each convolutional layer's feature statistics, with noise inputs for stochastic detail, producing highly controllable, high-resolution faces; "truncation in $w$ space" moves $w$ toward its mean.

**Image-to-image translation.** pix2pix trains a conditional GAN with paired data, combining an adversarial loss from a PatchGAN discriminator (which classifies overlapping patches as real or fake, focusing on local texture) with an $\ell_1$ reconstruction loss. CycleGAN handles unpaired translation between domains $X$ and $Y$ with two generators and a cycle-consistency loss $\Vert F(G(x))-x\Vert_1+\Vert G(F(y))-y\Vert_1$; an adversarial loss alone would allow any mapping onto the target distribution, so the cycle constraint is needed to preserve content. BiGAN and ALI add an encoder and a discriminator over $(x,z)$ pairs, learning inference jointly with generation.

**Why GAN losses sharpen images.** Pixel-wise squared error is minimized by the conditional mean, which averages plausible outputs into a blur (Chapter 22). A discriminator penalizes outputs that do not look like real samples, and an average of sharp images is not a plausible sample, so adversarial losses favour picking one sharp mode. Super-resolution and perceptual codecs combine reconstruction, perceptual (feature-space), and adversarial losses for this reason.

### GAN evaluation

Because GANs provide no likelihood, they are evaluated with sample statistics. The Inception Score rewards confident and diverse class predictions but ignores the real data distribution. The Fréchet Inception Distance fits Gaussians to Inception-network features of real and generated images and computes $\Vert\mu_r-\mu_g\Vert^2+\mathrm{tr}\big(\Sigma_r+\Sigma_g-2(\Sigma_r\Sigma_g)^{1/2}\big)$; it is biased for finite samples (it depends on the number of samples), and its feature extractor's biases propagate into it. The Kernel Inception Distance uses an unbiased maximum mean discrepancy estimate with a polynomial kernel on the same features. Precision and recall metrics separate fidelity from diversity. Memorization must be checked separately, for example by nearest-neighbour search of generated samples in the training set.

### $f$-GANs and the discrete case

For any convex $f$ with $f(1)=0$, the $f$-divergence $`D_f(p\Vert q)=\mathbb{E}_q[f(p/q)]`$ has the variational lower bound $`D_f(p\Vert q)\ge\sup_T\mathbb{E}_p[T(x)]-\mathbb{E}_q[f^\ast(T(x))]`$, with $f^\ast$ the convex conjugate. The $f$-GAN (Nowozin, Cseke, and Tomioka, 2016) trains a critic $T$ to tighten this bound and a generator to minimize it, recovering the original GAN (JS), KL, reverse KL, and others as special cases. The Wasserstein GAN is not an $f$-divergence: it uses an integral probability metric with a Lipschitz function class.

GANs are rarely used for text: discrete tokens make $G(z)$ non-differentiable, so the generator must be trained with REINFORCE-style score-function gradients using the discriminator's output as a reward, which is high-variance and unstable, and maximum-likelihood language models trained at scale work far better. The adversarial idea survives in language modelling as reward modelling and preference optimization (Chapters 35 and 36), where a learned scorer guides a policy.

## Normalizing flows

### Change of variables

Let $z\in\mathbb R^d$ have a known density $p_Z$, such as a standard Gaussian. Define $x=f(z)$, where $f$ is a differentiable bijection with a differentiable inverse. The source and target both have dimension $d$. A density describes probability per unit volume. When $f$ stretches a region, the region's probability stays the same and its density decreases.

To see the factor, let $J_f(z)$ be the $d\times d$ matrix whose entry in row $i$, column $j$ is $\partial f_i(z)/\partial z_j$. Near $z$, a small displacement $u$ maps approximately to $J_f(z)u$. A linear map changes volume by the absolute value of its determinant, so a small volume $dz$ near $z$ maps to a volume $dx=|\det J_f(z)|\thinspace dz$ to first order. The mass of a region and its image agree, giving $p_Z(z)\thinspace dz=p_X(x)\thinspace dx$ in the limit. Thus

```math
\log p_X(x)=\log p_Z(z)-\log|\det J_f(z)|,
\qquad z=f^{-1}(x).
```

For example, if $z$ is uniform on $(0,1)$ and $x=3z$, the output is uniform on $(0,3)$. The inverse is $z=x/3$, the forward derivative is $3$, and the density at any $x\in(0,3)$ is $1/3$. Its integral over $(0,3)$ is one.

A flow composes $K$ transforms. Write $z_0=z$, $z_j=f_j(z_{j-1})$ for $1\le j\le K$, and $x=z_K$. The chain rule gives the forward Jacobian as the matrix product $J_{f_K}(z_{K-1})\cdots J_{f_1}(z_0)$. A determinant of a product is the product of the determinants, so the log absolute determinant is $\sum_{j=1}^K\log|\det J_{f_j}(z_{j-1})|$. At training time, start at observed $x$, compute the intermediates in reverse, and use that sum to evaluate the data likelihood. At sampling time, draw $z_0$ and apply the maps in forward order.

A dense $d\times d$ Jacobian usually requires $O(d^3)$ arithmetic to factor and evaluate its determinant with standard elimination. A triangular Jacobian has determinant equal to the product of its diagonal entries, so the determinant itself takes only $O(d)$ arithmetic once those entries are known. Structured flow layers give you this shortcut without requiring each output coordinate to depend on just one input coordinate.

### Elementwise and linear layers

An elementwise affine map $x=a\odot z+b$ has a diagonal Jacobian with log-determinant $\sum_j\log|a_j|$. Normalization layers such as ActNorm (a per-channel affine map initialized from data statistics) are of this form. An invertible $1\times1$ convolution (Glow) applies a learned $C\times C$ matrix $W$ at every spatial position, with log-determinant $HW\log|\det W|$; parameterizing $W$ by its LU decomposition makes the determinant the product of the diagonal of $U$, cheap to compute. Such linear layers permute and mix channels between coupling layers.

### Coupling layers

An affine coupling layer (RealNVP; Dinh, Sohl-Dickstein, and Bengio, 2017) splits $z$ into two parts $(z_A,z_B)$, leaves one unchanged, and transforms the other with scale and shift computed from the first:

```math
x_A=z_A,\qquad x_B=z_B\odot\exp\big(s(z_A)\big)+t(z_A),
```

where $s$ and $t$ are arbitrary neural networks. The Jacobian is block lower triangular,

```math
\frac{\partial x}{\partial z}=\begin{bmatrix}I&0\\\partial x_B/\partial z_A&\mathrm{diag}(\exp(s(z_A)))\end{bmatrix},
```

so its log-determinant is $\sum_js_j(z_A)$, regardless of how complicated $s$ and $t$ are, and the inverse is explicit: $z_A=x_A$, $z_B=(x_B-t(x_A))\odot\exp(-s(x_A))$. Neither $s$ nor $t$ needs to be invertible. A single coupling layer leaves half the variables unchanged, so layers alternate which half is transformed, with permutations or $1\times1$ convolutions between them; a deep stack is expressive, and affine coupling flows are universal approximators of distributions in a suitable sense given enough layers. More flexible elementwise transforms inside couplings (monotone rational-quadratic splines in neural spline flows) improve expressivity per layer.

### Autoregressive flows

An autoregressive flow transforms each dimension conditioned on the previous ones:

```math
x_i=z_i\exp\big(s_i(x_{< i})\big)+t_i(x_{< i}).
```

Its Jacobian is triangular with diagonal $\exp(s_i)$, so the log-determinant is again a sum. The masked autoregressive flow (MAF; Papamakarios, Pavlakou, and Murray, 2017) computes all $s_i,t_i$ from $x$ in one pass of a masked network (MADE), whose weight masks ensure output $i$ depends only on inputs $< i$; density evaluation is therefore parallel, but sampling is sequential, since $x_i$ requires $x_{< i}$, costing $d$ passes. The inverse autoregressive flow (IAF; Kingma et al., 2016) conditions on $z_{< i}$ instead, so sampling is parallel and density evaluation of external data is sequential; IAF suits variational posteriors, where we sample and evaluate our own samples. An affine autoregressive flow with one layer is equivalent to a Gaussian autoregressive model, and stacking layers with different orderings increases flexibility; MAF resembles an autoregressive language model with Gaussian conditionals. Coupling layers are the special case where the autoregressive conditioning is blocked into two halves, trading expressivity per layer for parallel sampling and density evaluation.

### Discrete data and dequantization

Images have discrete pixel values, and a continuous density model trained on discrete points can place arbitrarily high density on them, driving the likelihood to infinity. Uniform dequantization adds noise $u\sim\mathcal{U}[0,1)^D$ to the integer pixel values and models the continuous result; the continuous log-likelihood of dequantized data is then a lower bound on the discrete log-likelihood (Theis, van den Oord, and Bethge, 2016). Variational dequantization (Flow++) learns the noise distribution with a conditional flow, tightening the bound. Likelihoods are reported in bits per dimension, $-\log_2p(x)/D$, after accounting for the scaling of pixel values.

### Multiscale architectures and what likelihood misses

Glow and RealNVP use multiscale designs that "squeeze" spatial dimensions into channels and factor out half of the variables at each scale, directly modelling them as Gaussian, which reduces cost and lets coarse and fine structure be modelled at different depths. Flows achieved competitive bits per dimension and exact latent encodings, enabling interpolation and manipulation. Their samples, however, lagged GANs and later diffusion models in visual quality, and exact likelihood can be misleading as a quality measure: models assign high likelihood to out-of-distribution inputs (a flow trained on CIFAR-10 assigns higher likelihood to SVHN digits; Nalisnick et al., 2019), because likelihood is dominated by low-level statistics such as smoothness rather than semantic content, and a model can have excellent likelihood with poor samples or vice versa (Theis et al., 2016).

### Continuous flows

An ODE $dz/dt=v_\theta(z,t)$ defines an invertible map from $z(0)$ to $z(1)$ for any Lipschitz vector field, because trajectories cannot cross and the ODE can be integrated backward (Chapter 19). Its log-density evolves by $\frac{d\log p}{dt}=-\mathrm{tr}(\partial v/\partial z)$, which needs a trace rather than a determinant and therefore places no architectural restriction on $v$. Continuous normalizing flows trained by maximum likelihood (FFJORD) must integrate ODEs with trace estimators during training, which is slow. Flow matching (Chapter 24) trains the same models by regressing $v_\theta$ onto the known velocity of simple interpolation paths between noise and data, without simulation, which made continuous flows practical at scale. Choosing straight, optimal-transport-like paths reduces the number of integration steps needed at sampling time.

### Comparing flows with other families

A flow gives exact density, exact encoding $z=f^{-1}(x)$, and one-pass sampling (for coupling flows), at the price of restrictive layers, a latent of full data dimension, and memory for activations of a deep invertible stack (which can be avoided by recomputing activations from the outputs, since the network is invertible). Autoregressive models give better likelihoods at the price of sequential sampling. Diffusion models give better samples at the price of many sampling steps. Flows remain valuable as flexible variational posteriors, in simulation-based inference, in physics (sampling Boltzmann distributions with exact reweighting), and as the conceptual parent of flow matching.

## Mechanisms in depth: gradients, metrics and likelihoods in numbers

GAN and flow questions in interviews often hinge on one calculation: the gradient the generator receives when the discriminator wins, the divergence between distributions with disjoint supports, the bias of FID at a given sample size, the log-determinant of a coupling layer, or the conversion of a density into bits per dimension. This section works each out exactly.

### The saturating generator loss gives no gradient when it is needed most

Write the discriminator's output on a generated sample as $D=\sigma(a)$ with logit $a$. The original minimax generator loss is $\log(1-D)$, minimized by the generator; the non-saturating alternative is $-\log D$. Their derivatives with respect to the logit are

```math
\frac{\partial}{\partial a}\log(1-\sigma(a))=-\sigma(a),\qquad
\frac{\partial}{\partial a}\big(-\log\sigma(a)\big)=-(1-\sigma(a)).
```

Early in training the discriminator easily rejects generated samples, so $a$ is very negative. At $a=-6$, $\sigma(a)\approx0.0025$: the saturating loss passes back a gradient of magnitude $0.0025$, while the non-saturating loss passes back about $0.9975$, four hundred times more. Both losses have the same fixed points in the idealized analysis, but they give very different learning signals when the generator is poor. This is why practically every GAN uses the non-saturating loss, even though the Jensen-Shannon analysis of the chapter is stated for the minimax form.

### Disjoint supports: constant Jensen-Shannon divergence, informative Wasserstein distance

Let $P_0$ put all mass on the point $0$ and $P_\theta$ on the point $\theta$. For any $\theta\ne0$ the supports are disjoint, so $\mathrm{JS}(P_0,P_\theta)=\log2$ and $\mathrm{KL}(P_0\Vert P_\theta)=\infty$, while the Wasserstein-1 distance is $|\theta|$. The JS divergence is constant in $\theta$, so a generator trained by minimizing it receives zero gradient no matter how close it is, and the optimal discriminator separates the two points perfectly. The Wasserstein distance decreases smoothly as $\theta\to0$ and gives a useful gradient everywhere. Real images and generated images both lie near low-dimensional manifolds in pixel space, which generically do not overlap, so this toy case captures what happens early in GAN training (Arjovsky, Chintala and Bottou, 2017). The same reasoning explains why instance noise, which blurs both distributions until their supports overlap, and gradient penalties, which keep the discriminator smooth, stabilize training even with JS-type losses.

### FID is biased, and the bias depends on sample size

FID fits Gaussian means $\mu_r,\mu_g$ and covariances $\Sigma_r,\Sigma_g$ to features from real and generated samples. In its Gaussian formula, the covariance term uses a symmetric positive semidefinite matrix:

```math
\mathop{\mathrm{FID}}\nolimits =\|\mu_r-\mu_g\|_2^2+
\mathop{\mathrm{tr}}\nolimits \!\left(\Sigma_r+\Sigma_g
 -2(\Sigma_r^{1/2}\Sigma_g\Sigma_r^{1/2})^{1/2}\right).
```

A positive semidefinite square root keeps the eigenvectors of the matrix and replaces each nonnegative eigenvalue by its square root. In one dimension the covariance matrices are scalars $\sigma_r^2$ and $\sigma_g^2$, so the root in the trace is $\sigma_r\sigma_g$. The covariance term becomes $(\sigma_r-\sigma_g)^2$.

Even if both feature distributions are identical, empirical FID can be positive because the two sample means and covariances fluctuate. For example, if the common variance is $s^2$ in one dimension and both independent samples have size $N$, the mean-difference term alone has expectation $2s^2/N$. That follows by adding the two sample-mean variances. It does not predict the error of any single score. For different models the finite-sample bias can differ, so a fixed sample size makes the comparison easier to interpret but does not remove the bias. Use a fixed feature extractor and preprocessing, and report sample sizes and variation across draws. [Chong and Forsyth on FID bias](https://openaccess.thecvf.com/content_CVPR_2020/html/Chong_Effectively_Unbiased_FID_and_Inception_Score_and_Where_to_Find_CVPR_2020_paper.html).

### Coupling layers have cheap exact log-determinants

An affine coupling layer splits $x=(x_a,x_b)$ and sets $y_a=x_a$, $y_b=x_b\odot e^{s(x_a)}+t(x_a)$. Its Jacobian is block-triangular:

```math
\frac{\partial y}{\partial x}=\begin{pmatrix}I&0\\\partial y_b/\partial x_a&\mathrm{diag}(e^{s(x_a)})\end{pmatrix},
\qquad
\log\Big|\det\frac{\partial y}{\partial x}\Big|=\sum_js_j(x_a).
```

The networks $s$ and $t$ can be arbitrarily complex because they never need to be inverted or differentiated for the determinant: the off-diagonal block does not affect a triangular determinant. Inversion is equally cheap, $x_b=(y_b-t(y_a))\odot e^{-s(y_a)}$. The price is that one half of the variables passes through each layer unchanged, so flows alternate or permute the split and need many layers to mix all dimensions. The executable check computes the Jacobian of a small coupling layer by finite differences and confirms that its log-determinant equals the sum of $s$.

### From a density to bits per dimension

For an 8-bit image, each discrete coordinate $k_i$ takes an integer value from 0 to 255. Add a uniform offset $u_i\in[0,1)$, then divide by 256 to produce a continuous coordinate. With $D$ coordinates, the discrete probability assigned by a continuous density $p$ is the integral over the bin for $k$. The substitution $x=(k+u)/256$ scales volume by $256^{-D}$:

```math
P(k)=256^{-D}\int_{[0,1)^D}p((k+u)/256)\,du.
```

Since the integration domain for $u$ has volume one, that integral is a uniform expectation. Applying concavity of the logarithm gives

```math
\log P(k)\ge \mathbb E_u[\log p((k+u)/256)]-D\log256.
```

Multiplying by $-1/(D\ln 2)$ reverses the inequality and converts nats per image to bits per coordinate. Consequently uniform dequantization gives an upper bound on the discrete bits per dimension. For a $32\times32\times3$ image, $D=3{,}072$. If its expected continuous log-density is $5{,}000$ nats, the bound is $(3{,}072\ln256-5{,}000)/(3{,}072\ln 2)\approx5.65$ bits per dimension. A single random offset produces a Monte Carlo estimate of the bound for that image.

**Practice.** A model gives constant density one throughout the unit interval. What discrete distribution and bits per dimension does it induce after 8-bit dequantization?

**Solution.** Each of the 256 bins has width $1/256$ and density one. Its probability is $1/256$ and its negative log-probability is exactly 8 bits. The dequantization bound is tight because the density is constant throughout each bin. With a variable density, the gap comes from the difference between the log of the bin’s average density and the average of its log.

### High likelihood is not the same as typical

Flows and other likelihood models can assign higher likelihood to an out-of-distribution dataset than to their own training data, as when a model trained on CIFAR-10 assigns higher likelihood to SVHN (Nalisnick et al., 2019). A Gaussian makes the mechanism explicit. For $x\sim\mathcal N(0,I_D)$, the density is highest at the origin, but typical samples have $\Vert x\Vert^2\approx D$, so their log-density is lower than the origin's by about $D/2$ nats, 1,536 nats for $D=3{,}072$. A point near the mode is therefore atypical even though it has the highest density. Simple, low-variance images, such as house numbers with smooth backgrounds, resemble such high-density but atypical points under a model trained on more varied images. Likelihood is dominated by low-level statistics like local smoothness, which explains why it is a poor out-of-distribution score on its own. Typicality tests, likelihood ratios against a background model that captures low-level statistics, or scores computed in a semantic feature space perform better.

### A worked investigation: a GAN collapses after many good epochs

A GAN produces diverse, improving samples for 50 epochs, then within a few epochs its samples collapse to a handful of images and quality falls. The interviewer asks what to check. First inspect the discriminator: if its loss falls toward zero and its outputs saturate, the generator's gradient has vanished or become uninformative, and the generator jumps between modes to escape the current discriminator. Plotting the norms of the discriminator's gradients with respect to its inputs, and its accuracy on held-out real images, shows whether it has started memorizing the training set, which is common on small datasets. Then check the learning-rate balance and the regularization: spectral normalization or gradient penalties that were removed or mis-scaled, or a discriminator that is updated much more often than the generator, accelerate this failure.

The interventions follow: add or strengthen discriminator regularization (an R1 gradient penalty on real data, spectral normalization), use differentiable data augmentation for the discriminator when data are limited, keep an exponential moving average of generator weights for sampling, and save checkpoints selected by a quality metric computed at a fixed sample size, since training curves of GAN losses do not track sample quality. The decision criterion is FID, or precision and recall in feature space, measured consistently over training, together with a visual check for mode coverage.

### Executable GAN and flow checks

```python
# GAN and flow derivation checks: saturation, disjoint supports, FID bias, coupling log-det, bpd.
def gan_flow_checks():
    import numpy as np
    from scipy.linalg import sqrtm
    sig = lambda a: 1 / (1 + np.exp(-a))
    a = -6.
    assert sig(a) < .003 and (1 - sig(a)) / sig(a) > 400
    js = lambda: .5 * (1 * np.log(1 / .5)) + .5 * (1 * np.log(1 / .5))   # disjoint point masses
    assert np.isclose(js(), np.log(2))
    rng = np.random.default_rng(0)
    def fid(X, Y):
        mx, my = X.mean(0), Y.mean(0); Sx, Sy = np.cov(X.T), np.cov(Y.T)
        return float(np.sum((mx - my)**2) + np.trace(Sx + Sy - 2 * np.real(sqrtm(Sx @ Sy))))
    def mean_fid(n, reps=20):
        return np.mean([fid(rng.normal(size=(n, 8)), rng.normal(size=(n, 8))) for _ in range(reps)])
    small, large = mean_fid(500), mean_fid(5000)
    assert small > 0 and 7 < small / large < 13
    W1, W2 = rng.normal(size=(2, 2)) * .3, rng.normal(size=(2, 2)) * .3
    s = lambda xa: np.tanh(W1 @ xa); t = lambda xa: W2 @ xa
    def coupling(x):
        xa, xb = x[:2], x[2:]
        return np.r_[xa, xb * np.exp(s(xa)) + t(xa)]
    x = rng.normal(size=4); h = 1e-6
    J = np.column_stack([(coupling(x + h * e) - coupling(x - h * e)) / (2 * h) for e in np.eye(4)])
    assert np.isclose(np.log(abs(np.linalg.det(J))), s(x[:2]).sum(), atol=1e-8)
    D = 3072
    bpd = (D * np.log(256) - 5000) / (D * np.log(2))
    assert abs(bpd - 5.65) < .01
    z = rng.normal(size=(2000, D))
    gap = np.mean(0.5 * (z**2).sum(1))                          # log p(0) - log p(z) for typical z
    assert abs(gap - D / 2) < 5
    print('GANs and flows: FID at n=500 and 5000', small, large, 'bpd', bpd, 'typical-set gap', gap)
gan_flow_checks()
```

The saturation, coupling and bits-per-dimension results are exact; the FID bias ratio and the typical-set gap are seeded Monte Carlo estimates with tolerances wider than their sampling error.

## Theory in depth: objectives, game dynamics, mode collapse and the expressivity of flows

The sections above give the standard account. An expert interview goes further on four points: what the objectives actually optimised in practice minimise, when gradient methods for the adversarial game converge and why regularisers make them converge, where mode collapse comes from, and what normalising flows can and cannot represent, including the layers that relax the coupling design and the Transformer flows of 2024–2025. Each point is derived here and, where a CPU can test it, checked by a laboratory whose printed numbers are the ones quoted.

### What the non-saturating and $f$-GAN objectives minimise

**The non-saturating loss.** The generator update uses the gradient of $\mathbb E_{p_g}[-\log D(x)]$ with the discriminator held fixed. Arjovsky and Bottou (2017) showed what this gradient is at the optimal discriminator. Let $g=\nabla_\theta p_g$, a signed measure with $\int g=0$ because $p_g$ stays normalised, and write $D^\ast=p_d/(p_d+p_g)$. With $D$ frozen,

```math
\nabla_\theta\mathbb E_{p_g}[-\log D^\ast]=-\int g\log D^\ast .
```

Differentiating the divergences directly, $\nabla_\theta\mathrm{KL}(p_g\Vert p_d)=\int g\log\frac{p_g}{p_d}+\int g=\int g\log\frac{1-D^\ast}{D^\ast}$, and, with $m=\frac12(p_g+p_d)$,

```math
\nabla_\theta\thinspace2\mathrm{JS}(p_g\Vert p_d)=-\int g\frac{p_d}{p_d+p_g}+\int g\log\frac{2p_g}{p_d+p_g}+\int g\Big(1-\frac{p_g}{p_d+p_g}\Big)=\int g\log\big(2(1-D^\ast)\big)=\int g\log(1-D^\ast).
```

Subtracting, $\nabla_\theta[\mathrm{KL}(p_g\Vert p_d)-2\mathrm{JS}(p_g\Vert p_d)]=-\int g\log D^\ast$, the non-saturating gradient. The generator therefore follows the reverse KL, which is mode seeking (Chapter 22), corrected by a JS term with the opposite sign that rewards moving away from the data. This, more than the JS divergence of the minimax analysis, is the theoretical source of the mode dropping observed with the standard loss. The laboratory checks the identity on a 12-point space to a difference of $2\times10^{-10}$.

**$f$-divergences by convex duality.** For a convex $f$ with $f(1)=0$, the conjugate $f^\ast(t)=\sup_u(tu-f(u))$ gives Fenchel's inequality $f(u)\ge tu-f^\ast(t)$ for every $t$, with equality at $t=f'(u)$. Applying it pointwise with $u=p(x)/q(x)$ and $t=T(x)$ and integrating against $q$:

```math
D_f(P\Vert Q)=\int q\thinspace f\Big(\frac pq\Big)\ \ge\ \mathbb E_P[T(x)]-\mathbb E_Q[f^\ast(T(x))],\qquad\text{tight at }T^\ast=f'(p/q).
```

For the KL divergence, $f(u)=u\log u$ and $f^\ast(t)=e^{t-1}$, giving the Nguyen–Wainwright–Jordan (NWJ) bound $\mathrm{KL}\ge\mathbb E_PT-\mathbb E_Qe^{T-1}$, tight at $T^\ast=1+\log(p/q)$. The Donsker–Varadhan bound $\mathrm{KL}\ge\mathbb E_PT-\log\mathbb E_Qe^T$ is tighter for any fixed critic, because $\log y\le y/e$; but adding a free constant to the critic of the NWJ bound and optimising it closes the gap, so over a critic class closed under constant shifts the two suprema coincide. The original GAN is the case $f(u)=u\log u-(u+1)\log\frac{u+1}2$ with $T=\log(2D)$, which turns the bound into $V(D,G)+\log4$. The critic class limits what the bound can see: in the laboratory, with $P=\mathcal N(1,0.5^2)$ and $Q=\mathcal N(0,1)$ (true KL 0.818), linear critics reach 0.500 because they can represent only the mean shift, and quadratic critics, which contain $\log(p/q)$, reach 0.814 on 200,000 samples per distribution.

**Wasserstein-1 in one dimension.** For distributions on the line with distribution functions $F$ and $G$, the optimal coupling is the monotone one (match quantiles), and $W_1=\int\lvert F(x)-G(x)\rvert dx$. The dual is visible by integration by parts: for a 1-Lipschitz $f$, $\mathbb E_Pf-\mathbb E_Qf=-\int f'(x)\big(F(x)-G(x)\big)dx\le\int\lvert F-G\rvert$, with equality for $f'=-\mathrm{sign}(F-G)$. The optimal critic therefore has $\lvert f'\rvert=1$ wherever $F\ne G$, which is the one-dimensional form of the fact that motivates WGAN-GP's penalty (unit gradient norm along transport lines). The laboratory confirms the three quantities agree (1.9954 for a standard normal against a Gamma(2,1) sample).

```python
# What GAN objectives minimise: the non-saturating gradient identity, variational KL bounds, and 1-D Wasserstein duality.
def gan_objective_checks():
    import numpy as np
    from scipy.optimize import minimize
    from scipy.stats import wasserstein_distance
    rng = np.random.default_rng(2302)
    # 1. On a 12-point space, the frozen-D gradient of E_pg[-log D*] equals grad of KL(pg||pd) - 2 JS(pg||pd).
    pd_ = rng.dirichlet(np.ones(12)); theta = rng.normal(size=12)
    pg = lambda th: np.exp(th - th.max()) / np.exp(th - th.max()).sum()
    def kl(a, b): return np.sum(a * np.log(a / b))
    def js(a, b): m = (a + b) / 2; return 0.5 * kl(a, m) + 0.5 * kl(b, m)
    D_star = pd_ / (pd_ + pg(theta))                                  # frozen at the current generator
    h = 1e-6; E = np.eye(12)
    g_ns = np.array([(np.sum(pg(theta + h * e) * -np.log(D_star)) - np.sum(pg(theta - h * e) * -np.log(D_star))) / (2 * h) for e in E])
    g_div = np.array([((kl(pg(theta + h * e), pd_) - 2 * js(pg(theta + h * e), pd_)) - (kl(pg(theta - h * e), pd_) - 2 * js(pg(theta - h * e), pd_))) / (2 * h) for e in E])
    print(f"non-saturating gradient vs grad[KL(pg||pd) - 2 JS]: max difference {np.abs(g_ns - g_div).max():.1e} (gradient norm {np.linalg.norm(g_ns):.3f})")
    assert np.abs(g_ns - g_div).max() < 1e-6
    # 2. Variational lower bounds on KL(P||Q), P = N(1, 0.5^2), Q = N(0, 1); exact value log 2 + 1.25/2 - 1/2.
    xp, xq = 1 + 0.5 * rng.normal(size=200_000), rng.normal(size=200_000)
    true_kl = np.log(2) + 1.25 / 2 - 0.5
    feats = {'linear critic': lambda x, a: a[0] + a[1] * x, 'quadratic critic': lambda x, a: a[0] + a[1] * x + a[2] * x ** 2}
    for name, T in feats.items():
        a0 = np.zeros(2 if name.startswith('linear') else 3)
        nwj = -minimize(lambda a: -(T(xp, a).mean() - np.exp(T(xq, a) - 1).mean()), a0).fun          # f-GAN bound for KL (NWJ)
        dv = -minimize(lambda a: -(T(xp, a).mean() - np.log(np.exp(T(xq, a)).mean())), a0).fun      # Donsker-Varadhan
        print(f"{name:16s}: NWJ (f-GAN) bound {nwj:.4f}, Donsker-Varadhan bound {dv:.4f}, true KL {true_kl:.4f}")
        assert dv >= nwj - 1e-3 and dv <= true_kl + 0.01
    # 3. In 1-D, W1 = integral |F - G|, and the critic f' = -sign(F - G) attains the dual with |f'| = 1.
    a_s, b_s = rng.normal(0, 1, 50_000), rng.gamma(2.0, 1.0, 50_000)
    grid = np.linspace(-6, 20, 26001); dx = grid[1] - grid[0]
    Fa, Fb = np.searchsorted(np.sort(a_s), grid) / len(a_s), np.searchsorted(np.sort(b_s), grid) / len(b_s)
    w1_cdf = np.abs(Fa - Fb).sum() * dx
    fprime = -np.sign(Fa - Fb); f = np.cumsum(fprime) * dx              # 1-Lipschitz critic
    dual = np.interp(a_s, grid, f).mean() - np.interp(b_s, grid, f).mean()
    print(f"W1: integral |F-G| {w1_cdf:.4f}, scipy {wasserstein_distance(a_s, b_s):.4f}, dual with the sign critic {dual:.4f}")
    assert abs(w1_cdf - wasserstein_distance(a_s, b_s)) < 2e-3 and abs(dual - w1_cdf) < 2e-3
gan_objective_checks()
```

### When do gradient methods for the game converge?

Write the parameters of both players as $x=(\theta,\psi)$ and the simultaneous-gradient vector field as $v(x)=(\nabla_\theta L,\ -\nabla_\psi L)$, so that simultaneous gradient descent–ascent (GDA) is $x\leftarrow x-hv(x)$. Near an equilibrium $x^\ast$ with Jacobian $J=\partial v/\partial x$, the error evolves linearly, $e\leftarrow(I-hJ)e$, and it contracts if and only if every eigenvalue $\mu$ of $J$ satisfies $\lvert1-h\mu\rvert<1$. Expanding,

```math
\lvert1-h\mu\rvert^2=1-2h\thinspace\mathrm{Re}\mu+h^2\lvert\mu\rvert^2<1\iff\mathrm{Re}\thinspace\mu>0\ \text{ and }\ h< \frac{2\thinspace\mathrm{Re}\thinspace\mu}{\lvert\mu\rvert^2}
```

(Mescheder, Nowozin and Geiger, 2017). Two consequences follow. Eigenvalues on the imaginary axis, which a purely adversarial interaction produces, defeat GDA at every step size. And when the real parts are small relative to the imaginary parts, the admissible step size is tiny: the game's rotation, not its curvature, sets the learning rate. In the laboratory's regularised game $L=\frac a2\theta^2+b\theta\psi-\frac c2\psi^2$ with $a=c=0.1$ and $b=1$, the eigenvalues are $0.1\pm i$ and the predicted limit is $h^\ast=0.198$; at $0.9h^\ast$ the iterates converge (distance $4.7\times10^{-3}$ after 3,000 steps) and at $1.1h^\ast$ they diverge (distance 679).

**The bilinear game and the fixes.** For $L=\theta\psi$, $`J=\begin{pmatrix}0&1\cr-1&0\end{pmatrix}`$ with eigenvalues $\pm i$. GDA multiplies the distance by $\sqrt{1+h^2}$ per step. Alternating updates give a map with determinant one: the iterates stay on closed orbits. The extragradient method takes a look-ahead step and evaluates the field there, $x_{1/2}=x-hv(x)$, $x\leftarrow x-hv(x_{1/2})$, so the linear map is $I-hJ+h^2J^2$ with eigenvalues $1\mp ih-h^2$ of modulus $\sqrt{1-h^2+h^4}<1$ for $0< h<1$: the second-order term $h^2J^2=-h^2I$ supplies the damping the rotation lacks. Optimistic GDA, $x_{t+1}=x_t-2hv(x_t)+hv(x_{t-1})$, approximates the look-ahead with the previous gradient at no extra cost and also converges (Daskalakis et al., 2017; Gidel et al., 2018). In the laboratory with $h=0.1$, after 1,000 steps from distance 1, GDA reaches 144.8, alternating stays at 0.98, extragradient reaches 0.0069 and optimistic GDA 0.0063.

**Why GAN training needs regularisation to converge.** Mescheder, Geiger and Nowozin (2018) showed that local convergence of unregularised GAN training requires the data and generator distributions to be absolutely continuous, and that in the realistic case of distributions on low-dimensional sets the Dirac-GAN (Chapter 150 works it through) has a Jacobian with purely imaginary eigenvalues, so GDA does not converge; WGAN and WGAN-GP with a finite number of critic steps also fail to converge in general. Zero-centred gradient penalties on real data ($R_1$) or on generated data ($R_2$), and instance noise, add a negative real part to the discriminator's block of the Jacobian and make training locally convergent, even when the distributions lie on lower-dimensional manifolds. Nagarajan and Kolter (2017) proved local stability of simultaneous small steps for the standard GAN under conditions and showed that WGAN can have limit cycles near equilibrium; the two-time-scale update rule (TTUR; Heusel et al., 2017) gives the discriminator a faster learning rate so that, in the stochastic-approximation limit, the generator sees an equilibrated discriminator, and proves convergence to a local Nash equilibrium under assumptions.

**R3GAN.** Huang et al. (2025) combine these results into a minimal modern GAN. The loss is relativistic (Jolicoeur-Martineau, 2018): the discriminator is trained through a logistic loss on the difference $D(x)-D(G(z))$ for paired real and fake samples, and the generator on the reversed difference, so that each fake is judged relative to a real sample rather than against a fixed threshold, which the authors argue counteracts mode dropping. They prove that this loss with both $R_1$ and $R_2$ penalties is locally convergent, unlike most earlier relativistic losses, and with that loss they remove the empirical tricks of StyleGAN2 and use a modern convolutional backbone, reporting better results than StyleGAN2 on FFHQ, ImageNet, CIFAR-10 and Stacked MNIST. The adversarial loss also survives inside other systems: as the perceptual-adversarial term of image and audio tokenizers (VQGAN, neural codecs; Chapters 22 and 159), and as the discriminator term of few-step diffusion distillation (ADD, DMD2; Chapter 24). GigaGAN (Kang et al., 2023) showed that a GAN can be scaled to text-to-image synthesis with a 512-pixel image in 0.13 s, an inference-speed advantage that motivates these distillation methods.

```python
# Game dynamics: spectral radii of GDA, alternating, extragradient and optimistic updates, and the step-size condition.
def game_dynamics_checks():
    import numpy as np
    h, steps = 0.1, 1000
    J = np.array([[0.0, 1.0], [-1.0, 0.0]])                      # bilinear L = theta * psi; v = (psi, -theta), J = dv/dx
    I = np.eye(2)
    maps = {'simultaneous GDA': I - h * J,
            'alternating': np.array([[1, 0], [h, 1]]) @ np.array([[1, -h], [0, 1]]),   # theta first, then psi with the new theta
            'extragradient': I - h * J + h ** 2 * J @ J}
    for name, M in maps.items():
        x = np.array([1.0, 0.0])
        for _ in range(steps): x = M @ x
        print(f"{name:17s}: spectral radius {max(abs(np.linalg.eigvals(M))):.6f}, distance after {steps} steps {np.linalg.norm(x):.4f}")
    # optimistic GDA: x' = x - 2h v(x) + h v(x_prev), a two-step recurrence; companion matrix on (x, x_prev)
    C = np.block([[I - 2 * h * J, h * J], [I, np.zeros((2, 2))]])
    z = np.array([1.0, 0.0, 1.0, 0.0])
    for _ in range(steps): z = C @ z
    print(f"{'optimistic GDA':17s}: spectral radius {max(abs(np.linalg.eigvals(C))):.6f}, distance after {steps} steps {np.linalg.norm(z[:2]):.4f}")
    assert abs(max(abs(np.linalg.eigvals(maps['extragradient']))) - np.sqrt(1 - h ** 2 + h ** 4)) < 1e-12
    # A regularised quadratic game L = a/2 th^2 + b th psi - c/2 psi^2: GDA converges iff h < min 2 Re(mu) / |mu|^2.
    a, b, c = 0.1, 1.0, 0.1
    Jq = np.array([[a, b], [-b, c]]); mu = np.linalg.eigvals(Jq)
    h_star = min(2 * mu.real / abs(mu) ** 2)
    for hh in (0.9 * h_star, 1.1 * h_star):
        x = np.array([1.0, 0.0])
        for _ in range(3000): x = x - hh * Jq @ x
        print(f"regularised game, step {hh:.4f} ({hh / h_star:.1f} x the predicted limit {h_star:.4f}): distance after 3000 steps {np.linalg.norm(x):.3e}")
game_dynamics_checks()
```

### Mode collapse as a best response

Fix the discriminator and ask for the generator that maximises the non-saturating objective $\mathbb E_z[\log D(G(z))]$. Because the objective is an average of a function of each output separately, the maximiser sends every $z$ to $\arg\max_x D(x)$: the best response to a fixed discriminator is a point mass, or a mixture of point masses at ties. A generator never fully reaches this, but any period in which it improves much faster than the discriminator adapts pushes it toward the discriminator's current maxima, which need not be data modes. The discriminator then learns to reject that region, its maxima move, and the generator follows: the chase described earlier. The remedies act on this mechanism. Feature matching and minibatch statistics replace the pointwise objective by one that depends on the whole batch, so a point mass is no longer optimal; unrolled discriminators and TTUR make the generator respond to a discriminator closer to its best response; and gradient penalties keep the discriminator's maxima from being sharp.

The laboratory makes the generator a set of 400 free particles, which removes every architectural effect and leaves only the objective, and the discriminator a logistic regression on 100 random Fourier features, with data on eight modes around a circle. Against a discriminator trained once and then frozen, the particles climb its maxima: after 1,000 ascent steps one mode of eight is covered (at least 2 percent of the particles within 0.5 of it), only 10.7 percent of particles lie within 0.5 of any mode, and they occupy 74 distinct cells of a 0.1 grid. With the discriminator updated three steps for every particle step, the same particles cover all eight modes, 86.3 percent within 0.5 of a mode. This is one seed of a toy problem; it isolates the best-response mechanism and says nothing about the rates at which real generators collapse.

```python
# Mode collapse as a best response: free particles ascend log D of a frozen discriminator, or of one trained alongside them.
def particle_gan_lab():
    import numpy as np
    from threadpoolctl import threadpool_limits
    rng = np.random.default_rng(2301)
    modes = 2 * np.c_[np.cos(np.arange(8) * np.pi / 4), np.sin(np.arange(8) * np.pi / 4)]
    def data(n): return modes[rng.integers(0, 8, n)] + 0.1 * rng.normal(size=(n, 2))
    F = 100; Wf = rng.normal(size=(2, F)); bf = rng.uniform(0, 2 * np.pi, F)          # random Fourier features
    phi = lambda x: np.sqrt(2 / F) * np.cos(x @ Wf + bf)
    def train_D(a, c, X, Y, steps, lr=0.5, l2=1e-3):                                  # logistic regression, real = 1
        for _ in range(steps):
            PX, PY = phi(X), phi(Y)
            gx, gy = -1 / (1 + np.exp(PX @ a + c)), 1 / (1 + np.exp(-(PY @ a + c)))
            a = a - lr * ((PX.T @ gx + PY.T @ gy) / len(X) + l2 * a); c = c - lr * (gx.mean() + gy.mean())
        return a, c
    def grad_logD(a, c, Y):                                                            # non-saturating generator ascent
        s = phi(Y) @ a + c
        ds = (-np.sqrt(2 / F) * np.sin(Y @ Wf + bf) * a) @ Wf.T
        return (1 / (1 + np.exp(s)))[:, None] * ds
    def summary(Y):
        dist = np.linalg.norm(Y[:, None] - modes[None], axis=-1); k = dist.argmin(1); near = dist.min(1) < 0.5
        covered = (np.bincount(k[near], minlength=8) >= 0.02 * len(Y)).sum()
        return covered, near.mean(), len(np.unique(np.round(Y, 1), axis=0))
    with threadpool_limits(1):
        Y0 = 0.3 * rng.normal(size=(400, 2))
        a, c = train_D(np.zeros(F), 0.0, data(400), Y0, 300)                           # (a) discriminator frozen
        Y = Y0.copy()
        for _ in range(1000): Y = Y + 0.05 * grad_logD(a, c, Y)
        cov_a, near_a, distinct_a = summary(Y)
        a, c = np.zeros(F), 0.0; Y = Y0.copy()                                          # (b) alternating updates
        for _ in range(1500):
            a, c = train_D(a, c, data(400), Y, 3)
            Y = Y + 0.05 * grad_logD(a, c, Y)
        cov_b, near_b, distinct_b = summary(Y)
    print(f"frozen discriminator: modes covered {cov_a}/8, particles within 0.5 of a mode {near_a:.3f}, distinct positions at 0.1 resolution {distinct_a}")
    print(f"alternating updates : modes covered {cov_b}/8, particles within 0.5 of a mode {near_b:.3f}, distinct positions at 0.1 resolution {distinct_b}")
    assert cov_a <= 2 and cov_b == 8
particle_gan_lab()
```

### Regularisers and architectures, derived

**Augmentation that does not leak.** Adaptive discriminator augmentation (ADA; Karras et al., 2020) applies a random transformation $T$ to every image the discriminator sees, real or generated. The discriminator then compares $`T_\#p_d`$ with $`T_\#p_g`$, and the generator's optimum is any $p_g$ with $`T_\#p_g=T_\#p_d`$. The augmentation is non-leaking if the map $`p\mapsto T_\#p`$ is injective, so that matching the augmented distributions implies matching the originals. A rotation by a uniformly random multiple of 90 degrees is leaking (it makes every distribution rotation-invariant), but the same rotation applied with probability $p<1$ is not, because the unrotated component still identifies the original; the authors find empirically that the probability must stay below about 0.8 for their set of augmentations. ADA adjusts $p$ during training from a heuristic of discriminator overfitting.

**StyleGAN2's weight demodulation.** A style vector scales the input channels of each convolution, $`w'_{ijk}=s_iw_{ijk}`$ for input channel $i$, output channel $j$ and kernel tap $k$. If the inputs are independent with unit variance, output channel $j$ has standard deviation $\sigma_j=\sqrt{\sum_{i,k}w'^2_{ijk}}$, and dividing the weights by it, $`w''_{ijk}=w'_{ijk}/\sqrt{\sum_{i,k}w'^2_{ijk}+\epsilon}`$, restores unit variance. This replaces the instance normalisation of the first StyleGAN, whose data-dependent statistics produced the characteristic droplet artifacts, by a normalisation computed from the weights alone (Karras et al., 2019).

**The projection discriminator.** For class-conditional generation, write the optimal discriminator's logit as a log density ratio and factor it: $\log\frac{p_d(x,y)}{p_g(x,y)}=\log\frac{p_d(y\mid x)}{p_g(y\mid x)}+\log\frac{p_d(x)}{p_g(x)}$. If both conditionals are softmax models on shared features $\phi(x)$ with class vectors $v_y^d$ and $v_y^g$, the first term is $(v_y^d-v_y^g)^\top\phi(x)$ minus the difference of log-partition functions, which depends only on $x$ and can be absorbed into the second term. The logit is therefore $e_y^\top\phi(x)+\psi(\phi(x))$, the form used by Miyato and Koyama (2018) and by BigGAN: the condition enters by an inner product with the features, not by concatenation.

### What normalising flows can represent

**Universality, and its conditions.** Affine coupling flows are universal approximators of distributions, but early proofs required arbitrarily ill-conditioned layers. Draxler et al. (2024) prove a distributional universality theorem for well-conditioned coupling flows such as RealNVP, and show that volume-preserving flows (whose layers have unit Jacobian determinant, such as NICE's additive couplings) are not universal, characterising what they learn instead. Koehler, Mehta and Risteski (2020) show that a constant number of affine coupling layers can exactly represent a permutation or a $1\times1$ convolution, so the choice of partition does not limit depth, and they study how depth and conditioning trade off. The practical message is that affine couplings are expressive in principle; the difficulty is the conditioning the data force on the map.

**The topological obstruction, made quantitative.** A flow is a continuous bijection, so it maps the connected support of a Gaussian onto a connected set, and to approximate a distribution with two separated modes it must stretch a small region of the base space across the gap. In one dimension the increasing map from $\mathcal N(0,1)$ to a target with density $p$ and distribution function $F$ is unique, $T=F^{-1}\circ\Phi$, with slope $T'(u)=\varphi(u)/p(T(u))$. For the symmetric mixture $\frac12\mathcal N(-m,0.5^2)+\frac12\mathcal N(m,0.5^2)$, symmetry gives $T(0)=0$, and the mixture density at 0 is $\frac{1}{0.5\sqrt{2\pi}}e^{-2m^2}$, so

```math
T'(0)=\frac{1/\sqrt{2\pi}}{e^{-2m^2}/(0.5\sqrt{2\pi})}=\tfrac12e^{2m^2}.
```

The slope at the midpoint alone gives a lower bound on the map’s Lipschitz constant, because any global constant must bound its local derivative. For separations $2m$ of 2, 3 and 4, the midpoint slopes are about 3.7, 45 and 1,490. In higher dimensions the same argument runs through Gaussian isoperimetry: the preimage of the low-density gap must be a set that separates the base Gaussian into two parts of probability $\frac12$ while carrying only the gap's small mass, and the thinnest such set is a slab around a hyperplane, whose width is proportional to that mass; the map must stretch that width into the full gap. Large Lipschitz constants mean large weights or many layers and badly conditioned Jacobians, and a finite-capacity flow leaves a visible bridge of probability between the modes. Mixture base distributions, discrete latents, surjective or stochastic layers, or noise-augmented training (below) avoid the obstruction.

**Rational-quadratic spline flows.** Affine couplings transform each coordinate by an affine function, which is a weak elementwise transform. Neural spline flows (Durkan et al., 2019) use a monotone rational-quadratic spline whose knots are output by the conditioner. On $[-B,B]$ with $K$ bins of widths $w_k$ and heights $h_k$, knots $(x_k,y_k)$, positive knot derivatives $\delta_k$ and bin slopes $s_k=h_k/w_k$, the map in bin $k$ is, with $\xi=(x-x_k)/w_k\in[0,1]$,

```math
g(x)=y_k+\frac{h_k\big[s_k\xi^2+\delta_k\xi(1-\xi)\big]}{s_k+\big(\delta_{k+1}+\delta_k-2s_k\big)\xi(1-\xi)},\qquad
g'(x)=\frac{s_k^2\big[\delta_{k+1}\xi^2+2s_k\xi(1-\xi)+\delta_k(1-\xi)^2\big]}{\big[s_k+(\delta_{k+1}+\delta_k-2s_k)\xi(1-\xi)\big]^2}.
```

The numerator of $g'$ is a sum of positive terms when all $\delta_k>0$, so the spline is strictly increasing; it interpolates the knots with derivatives $\delta_k$ there, so $g'$ is continuous; the log-determinant is $\sum\log g'$; and the inverse solves a quadratic in $\xi$ within the bin, computed in the numerically stable form $\xi=2c/(-b-\sqrt{b^2-4ac})$. Outside $[-B,B]$ the map is the identity. The laboratory checks monotonicity, the analytic derivative against finite differences (error $8\times10^{-10}$), the inverse (error $10^{-15}$) and the continuity of the derivative at the knots.

**Residual flows.** A residual block $y=x+g(x)$ is invertible whenever $\mathrm{Lip}(g)<1$: for fixed $y$, the map $x\mapsto y-g(x)$ is a contraction, so by Banach's fixed-point theorem the iteration $x\leftarrow y-g(x)$ converges to the unique preimage, with error shrinking at least by $\mathrm{Lip}(g)$ per step. Spectral normalisation of $g$'s layers enforces the condition (invertible ResNets; residual flows, Chen et al., 2019). The log-determinant has no structure to exploit, but it has a convergent power series when $\Vert J_g\Vert<1$,

```math
\log\det(I+J_g)=\mathrm{tr}\log(I+J_g)=\sum_{k=1}^\infty\frac{(-1)^{k+1}}k\mathrm{tr}\big(J_g^k\big),
```

whose traces are estimated by Hutchinson's estimator $\mathrm{tr}(A)=\mathbb E[v^\top Av]$ with Rademacher or Gaussian probes, using only vector–Jacobian products. Truncating the series biases the likelihood; Chen et al. make the estimate unbiased with a "Russian roulette" estimator, which draws a random number of terms $N$ and divides the $k$-th term by $P(N\ge k)$, so that each term's expectation is restored. In the laboratory ($\mathrm{Lip}(g)\le0.9$ in five dimensions) fixed-point inversion reaches an error of $6\times10^{-11}$ after 30 iterations, the series with 20 terms matches the exact log-determinant 0.051969, while 2 and 5 terms give 0.0497 and 0.0495, and the Russian-roulette Hutchinson estimate over 40,000 draws is $0.0531\pm0.0030$, consistent with the exact value.

**Continuous flows** (Chapter 19) replace the determinant by the trace in $\frac{d}{dt}\log p=-\mathrm{tr}(\partial v/\partial x)$, estimated by Hutchinson's method during maximum-likelihood training (FFJORD); flow matching (Chapter 24) trains the same models without simulating the ODE.

**Transformer flows, 2024–2025.** Flows had fallen behind in sample quality, and three papers revisited them with Transformers. TarFlow (Zhai et al., 2024) is a masked autoregressive flow whose conditioners are causal Transformer blocks over image patches, with the autoregression direction alternating between blocks. Its three additions are worth understanding as mechanisms. Training on data with Gaussian noise added smooths the target, which removes the near-singular Jacobians that low-dimensional data force on an exact flow (the conditioning problem above). Because the model then has an exact density of the noisy data, its score is available by automatic differentiation, and Tweedie's formula $\mathbb E[x\mid\tilde x]=\tilde x+\sigma^2\nabla\log p_\sigma(\tilde x)$ (Chapter 24) denoises samples after generation. And a guidance method for flows sharpens conditional samples. The authors report state-of-the-art likelihoods on images and, for the first time with a stand-alone flow, sample quality comparable to diffusion models. STARFlow (Gu et al., 2025) proves universality of this architecture, moves it into the latent space of a pretrained autoencoder, and uses a deep-shallow design (one deep Transformer block carrying most of the capacity and a few shallow ones); Jet (Kolesnikov et al., 2024) builds a coupling flow from Vision Transformer blocks. Sampling an autoregressive flow is sequential over patches within each block, so these models trade the one-pass sampling of coupling flows for expressivity; whether exact likelihood is worth that cost against diffusion and flow-matching models remains to be shown by applications that use the likelihood.

```python
# Flow layers in depth: the stretching needed to separate modes, a rational-quadratic spline, and a residual flow.
def flow_layer_checks():
    import numpy as np
    from scipy.stats import norm
    from scipy.optimize import brentq
    rng = np.random.default_rng(2303)
    # 1. The only increasing map from N(0,1) to 0.5 N(-m, 0.5^2) + 0.5 N(m, 0.5^2) has slope 0.5 exp(2 m^2) at the origin.
    for m in (1.0, 1.5, 2.0):
        cdf = lambda x: 0.5 * norm.cdf(x, -m, 0.5) + 0.5 * norm.cdf(x, m, 0.5)
        T = lambda u: brentq(lambda x: cdf(x) - norm.cdf(u), -m - 8, m + 8, xtol=1e-14)
        pdf = lambda x: 0.5 * norm.pdf(x, -m, 0.5) + 0.5 * norm.pdf(x, m, 0.5)
        us = np.linspace(-1, 1, 401)
        slope = max(norm.pdf(u) / pdf(T(u)) for u in us)               # T'(u) = phi(u) / p(T(u))
        print(f"separation 2m = {2 * m:.0f}: largest slope of the transport map {slope:9.2f}, prediction 0.5 exp(2 m^2) = {0.5 * np.exp(2 * m * m):9.2f}")
        assert abs(slope / (0.5 * np.exp(2 * m * m)) - 1) < 0.01
    # 2. Rational-quadratic spline (Durkan et al. 2019) on [-B, B] with K bins: monotone, exact inverse, analytic derivative.
    K, B = 6, 3.0
    w = np.exp(rng.normal(size=K)); w = 2 * B * w / w.sum(); hgt = np.exp(rng.normal(size=K)); hgt = 2 * B * hgt / hgt.sum()
    xk = np.r_[-B, -B + np.cumsum(w)]; yk = np.r_[-B, -B + np.cumsum(hgt)]
    dk = np.r_[1.0, np.exp(rng.normal(size=K - 1)), 1.0]                  # positive knot derivatives, 1 at the ends
    def rqs(x):
        k = np.clip(np.searchsorted(xk, x) - 1, 0, K - 1); s = hgt[k] / w[k]; xi = (x - xk[k]) / w[k]
        den = s + (dk[k + 1] + dk[k] - 2 * s) * xi * (1 - xi)
        y = yk[k] + hgt[k] * (s * xi ** 2 + dk[k] * xi * (1 - xi)) / den
        dydx = s ** 2 * (dk[k + 1] * xi ** 2 + 2 * s * xi * (1 - xi) + dk[k] * (1 - xi) ** 2) / den ** 2
        return y, dydx
    def rqs_inv(y):                                                        # root of a quadratic in xi within the bin
        k = np.clip(np.searchsorted(yk, y) - 1, 0, K - 1); s = hgt[k] / w[k]; r = y - yk[k]; c2 = dk[k + 1] + dk[k] - 2 * s
        a = hgt[k] * (s - dk[k]) + r * c2; b = hgt[k] * dk[k] - r * c2; c = -s * r
        xi = 2 * c / (-b - np.sqrt(b * b - 4 * a * c))
        return xk[k] + xi * w[k]
    x = np.linspace(-B + 1e-9, B - 1e-9, 20001); y, dy = rqs(x)
    fd = (rqs(x + 1e-6)[0] - rqs(x - 1e-6)[0]) / 2e-6
    print(f"spline: minimum derivative {dy.min():.4f} (monotone), max |analytic - finite-difference derivative| {np.abs(dy - fd)[50:-50].max():.1e}, "
          f"max inverse error {np.abs(rqs_inv(y) - x).max():.1e}, derivative continuous at knots: {np.allclose(rqs(xk[1:-1] - 1e-9)[1], rqs(xk[1:-1] + 1e-9)[1], atol=1e-6)}")
    assert dy.min() > 0 and np.abs(rqs_inv(y) - x).max() < 1e-9
    # 3. Residual flow y = x + g(x) with Lip(g) = 0.9: fixed-point inversion and the log-determinant power series.
    d = 5; Wr = rng.normal(size=(d, d)); Wr *= 0.9 / np.linalg.norm(Wr, 2)
    g = lambda x: np.tanh(x @ Wr.T); Jg = lambda x: (1 - np.tanh(Wr @ x) ** 2)[:, None] * Wr
    x0 = rng.normal(size=d); y0 = x0 + g(x0); xi = y0.copy(); errs = []
    for it in range(60): xi = y0 - g(xi); errs.append(np.linalg.norm(xi - x0))
    print(f"residual flow inversion error after 10, 30, 60 fixed-point iterations: {errs[9]:.1e}, {errs[29]:.1e}, {errs[59]:.1e} (rate at most 0.9 per step)")
    A = Jg(x0); exact = np.linalg.slogdet(np.eye(d) + A)[1]
    series = lambda n: sum((-1) ** (k + 1) * np.trace(np.linalg.matrix_power(A, k)) / k for k in range(1, n + 1))
    print(f"log det(I + J_g): exact {exact:.6f}; power series with 2, 5, 20 terms {series(2):.6f}, {series(5):.6f}, {series(20):.6f}")
    # Unbiased estimate: Hutchinson trace with Rademacher probes and a Russian-roulette number of terms, N ~ Geometric(0.5).
    est = []
    for _ in range(40000):
        v = rng.choice([-1.0, 1.0], size=d); n = rng.geometric(0.5); total, Akv = 0.0, v
        for k in range(1, n + 1):
            Akv = A @ Akv; total += (-1) ** (k + 1) * (v @ Akv) / k / 0.5 ** (k - 1)   # divide by P(N >= k)
        est.append(total)
    est = np.array(est)
    print(f"Russian-roulette Hutchinson estimate {est.mean():.4f} +- {est.std() / np.sqrt(len(est)):.4f} (exact {exact:.4f})")
    assert abs(est.mean() - exact) < 4 * est.std() / np.sqrt(len(est))
flow_layer_checks()
```

## Implementation laboratory

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

# Optimal discriminator equals p_data / (p_data + p_g): check by training a classifier on 1D Gaussians.
real = lambda n: torch.randn(n, 1) * 0.5 + 1.0
fake = lambda n: torch.randn(n, 1) * 1.0 - 0.5
D = nn.Sequential(nn.Linear(1, 64), nn.Tanh(), nn.Linear(64, 1)); opt = torch.optim.Adam(D.parameters(), 1e-2)
for _ in range(2000):
    xr, xf = real(512), fake(512)
    loss = F.binary_cross_entropy_with_logits(D(xr), torch.ones(512, 1)) + F.binary_cross_entropy_with_logits(D(xf), torch.zeros(512, 1))
    opt.zero_grad(); loss.backward(); opt.step()
xs = torch.linspace(-2, 3, 6)[:, None]
pr = torch.distributions.Normal(1.0, 0.5).log_prob(xs).exp(); pg = torch.distributions.Normal(-0.5, 1.0).log_prob(xs).exp()
print("learned D:", torch.sigmoid(D(xs)).squeeze().detach().numpy().round(3))
print("optimal D:", (pr / (pr + pg)).squeeze().numpy().round(3))
# They agree where samples exist; at x = 3 both densities are tiny and the classifier extrapolates.

# Saturating versus non-saturating generator gradients when D rejects fakes (logit = -6).
logit = torch.tensor(-6.0, requires_grad=True)
g_sat, = torch.autograd.grad(torch.log(1 - torch.sigmoid(logit)), logit)
g_ns, = torch.autograd.grad(-torch.log(torch.sigmoid(logit)), logit)
print("d/dlogit: saturating", g_sat.item(), " non-saturating", g_ns.item())

# JS is constant for disjoint supports, Wasserstein-1 is not: point masses at distance delta.
for delta in [0.1, 1.0, 10.0]:
    print(f"delta={delta}: JS = log 2 = {math.log(2):.4f},  W1 = {delta}")

# Spectral norm by power iteration.
W = torch.randn(64, 32); u = torch.randn(64)
for _ in range(50):
    v = F.normalize(W.T @ u, dim=0); u = F.normalize(W @ v, dim=0)
print("power iteration sigma_max", (u @ W @ v).item(), " exact", torch.linalg.matrix_norm(W, 2).item())

# A RealNVP-style flow on a 2D two-moons-like density, with exact log-likelihood.
class Coupling(nn.Module):
    def __init__(self, mask):
        super().__init__(); self.register_buffer("mask", mask)
        self.net = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 4))
    def forward(self, z):                                   # z -> x, returns log|det dx/dz|
        s, t = self.net(z * self.mask).chunk(2, -1); s = torch.tanh(s) * (1 - self.mask); t = t * (1 - self.mask)
        return z * self.mask + (1 - self.mask) * (z * torch.exp(s) + t), s.sum(-1)
    def inverse(self, x):
        s, t = self.net(x * self.mask).chunk(2, -1); s = torch.tanh(s) * (1 - self.mask); t = t * (1 - self.mask)
        return x * self.mask + (1 - self.mask) * ((x - t) * torch.exp(-s)), -s.sum(-1)

# Generator direction: z to x. The inverse supplies the log determinant for density.
class Flow(nn.Module):
    def __init__(self, n=8):
        super().__init__()
        self.layers = nn.ModuleList(Coupling(torch.tensor([1.0, 0.0]) if i % 2 == 0 else torch.tensor([0.0, 1.0])) for i in range(n))
    def log_prob(self, x):
        logdet = 0
        for layer in reversed(self.layers):
            x, ld = layer.inverse(x); logdet = logdet + ld
        return torch.distributions.Normal(0, 1).log_prob(x).sum(-1) + logdet
    def sample(self, n):
        z = torch.randn(n, 2)
        for layer in self.layers: z, _ = layer(z)
        return z

def moons(n):
    t = torch.rand(n) * math.pi; which = torch.rand(n) < 0.5
    x = torch.where(which, torch.cos(t), 1 - torch.cos(t)); y = torch.where(which, torch.sin(t), 0.5 - torch.sin(t))
    return torch.stack([x, y], -1) + 0.05 * torch.randn(n, 2)

# Give both masks known, non-unit scales so sign and coordinate errors are visible.
check_flow = Flow(n=2)
with torch.no_grad():
    for layer, raw_scale in zip(check_flow.layers, (0.25, 0.5)):
        for parameter in layer.parameters():
            parameter.zero_()
        layer.net[-1].bias[:2].fill_(raw_scale)
check_z = torch.tensor([[0.3, -0.5], [1.5, 0.2]])
check_x, forward_logdet = check_z, check_z.new_zeros(len(check_z))
for coupling, raw_scale in zip(check_flow.layers, (0.25, 0.5)):
    check_y, ld = coupling(check_x)
    keep = coupling.mask.bool()
    expected_scale = math.exp(math.tanh(raw_scale))
    torch.testing.assert_close(check_y[:, keep], check_x[:, keep])
    torch.testing.assert_close(check_y[:, ~keep], check_x[:, ~keep] * expected_scale)
    restored, inv_ld = coupling.inverse(check_y)
    torch.testing.assert_close(restored, check_x)
    torch.testing.assert_close(ld + inv_ld, torch.zeros_like(ld))
    check_x, forward_logdet = check_y, forward_logdet + ld
expected_logp = torch.distributions.Normal(0, 1).log_prob(check_z).sum(-1) - forward_logdet
torch.testing.assert_close(check_flow.log_prob(check_x), expected_logp)

torch.manual_seed(0)
flow = Flow(); opt = torch.optim.Adam(flow.parameters(), 2e-3)
for step in range(3000):
    loss = -flow.log_prob(moons(512)).mean(); opt.zero_grad(); loss.backward(); opt.step()
print("final NLL per point:", loss.item())

# Invertibility and the change-of-variables log-determinant, checked against a full Jacobian.
x = moons(4)
z = x.clone(); total = torch.zeros(4)
for layer in reversed(flow.layers): z, ld = layer.inverse(z); total += ld
x_back = z.clone()
for layer in flow.layers: x_back, _ = layer(x_back)
print("invertible:", torch.allclose(x, x_back, atol=1e-5))
def inv_all(xi):
    zi = xi[None]
    for layer in reversed(flow.layers): zi, _ = layer.inverse(zi)
    return zi[0]
J = torch.autograd.functional.jacobian(inv_all, x[0])
print("logdet from layers", total[0].item(), " from full Jacobian", torch.logdet(J).item())

# Probability mass integrates to about one on a grid.
g = torch.linspace(-2, 3, 300); gx, gy = torch.meshgrid(g, g, indexing="ij")
grid = torch.stack([gx.flatten(), gy.flatten()], -1)
with torch.no_grad():
    mass = flow.log_prob(grid).exp().sum() * (g[1] - g[0]) ** 2
print("integral of density over the grid:", mass.item())
```

### A round-trip check with alternating masks

Each coupling layer conditions on the coordinates it leaves unchanged. This check uses eight coordinates and alternates the fixed half, so every coordinate is transformed once. To invert the pair, reverse the layer order and subtract the log-scale accumulated by each layer. The full Jacobian check also verifies the sign of the log-determinant used in the likelihood.

```python
import torch

def masked_affine(x, fixed, inverse=False):
    unchanged = x[..., fixed]
    log_scale = 0.1 * torch.tanh(unchanged)
    shift = 0.2 * unchanged
    y = x.clone()
    if inverse:
        y[..., ~fixed] = (x[..., ~fixed] - shift) * torch.exp(-log_scale)
        return y, -log_scale.sum(dim=-1)
    y[..., ~fixed] = x[..., ~fixed] * torch.exp(log_scale) + shift
    return y, log_scale.sum(dim=-1)


fixed = torch.arange(8) % 2 == 0
point = torch.linspace(-1, 1, 8, dtype=torch.float64)
middle, forward_first = masked_affine(point, fixed)
end, forward_second = masked_affine(middle, ~fixed)
reverse_middle, inverse_second = masked_affine(end, ~fixed, inverse=True)
restored, inverse_first = masked_affine(reverse_middle, fixed, inverse=True)
torch.testing.assert_close(restored, point, atol=1e-12, rtol=0)
forward_logdet = forward_first + forward_second
torch.testing.assert_close(forward_logdet + inverse_first + inverse_second,
                           torch.zeros_like(forward_logdet), atol=1e-12, rtol=0)

def composed(x):
    first, _ = masked_affine(x, fixed)
    last, _ = masked_affine(first, ~fixed)
    return last


jacobian = torch.autograd.functional.jacobian(composed, point)
sign, full_logdet = torch.linalg.slogdet(jacobian)
assert sign.item() == 1
torch.testing.assert_close(forward_logdet, full_logdet, atol=1e-12, rtol=0)
```

### Check who receives a gradient

In a discriminator update, the generated batch is a temporary input. Detach it so the loss changes only the discriminator. In a generator update, keep the discriminator's computation differentiable with respect to the generated input while freezing its parameters. If you evaluate the discriminator inside a block that disables all gradient recording, the generator also loses its gradient.

For the Wasserstein gradient penalty, choose a linear critic $D_w(x)=w^\top x$ with $w=(3,4)$. Its input gradient is $w$ at every interpolated point. The norm is 5, so a penalty coefficient of 2 gives $2(5-1)^2=32$. By differentiating the norm, the parameter gradient is $4(5-1)w/5=(9.6,12.8)$. An input gradient computed without retaining its derivative information gives no such parameter update. In a nonlinear critic the penalty samples only certain points, so even a small observed penalty gives no global bound on the gradient. [Gulrajani et al., Improved Training of Wasserstein GANs, §4](https://papers.neurips.cc/paper/2017/file/892c3b1c6dccd52936e27cbd0ff683d6-Paper.pdf#page=4)

```python
import torch
from torch.nn import functional as F

generated = torch.tensor([[2.0, -1.0]], requires_grad=True)
weight = torch.tensor([3.0, 4.0], requires_grad=True)
mix = torch.tensor([[0.25], [0.75]])
real = torch.tensor([[0.0, 2.0], [1.0, 0.0]])
points = (mix * real + (1 - mix) * generated.detach()).requires_grad_()
input_grad, = torch.autograd.grad((points @ weight).sum(), points, create_graph=True)
penalty = 2 * (input_grad.norm(dim=1) - 1).square().mean()
penalty.backward()
torch.testing.assert_close(penalty, torch.tensor(32.0))
torch.testing.assert_close(weight.grad, torch.tensor([9.6, 12.8]))
assert generated.grad is None

weight.grad = None
logits = generated @ (-250 * weight.detach())
loss = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
loss.backward()
assert torch.isfinite(loss)
torch.testing.assert_close(generated.grad, torch.tensor([[750., 1000.]]))
assert weight.grad is None
```

## Interview questions with model answers

**"Derive the optimal discriminator and what the generator then minimizes."** Pointwise maximization of $p_{\text{data}}\log D+p_g\log(1-D)$ gives $D^\ast=p_{\text{data}}/(p_{\text{data}}+p_g)$; substituting yields $2\thinspace \mathrm{JS}(p_{\text{data}}\Vert p_g)-\log4$.

**"Why use the non-saturating generator loss?"** When the discriminator confidently rejects fakes, $\log(1-D(G(z)))$ has gradient near zero; $-\log D(G(z))$ has the same fixed point and a gradient near one in that regime.

**"Why does the Wasserstein GAN help, and why does it need a Lipschitz constraint?"** $W_1$ stays informative for disjoint supports where JS is constant; the Kantorovich-Rubinstein dual is a supremum over 1-Lipschitz critics, infinite without the constraint, enforced by clipping, gradient penalties, or spectral normalization.

**"What is mode collapse?"** The generator covers only a few modes that fool the current discriminator, encouraged by mode-seeking objectives and the alternating game; diversity-aware discriminator features, Wasserstein losses, and regularization reduce it.

**"Why can't a normalizing flow use an arbitrary network?"** It needs invertibility and a tractable Jacobian determinant; coupling and autoregressive layers make the Jacobian triangular so the log-determinant is a sum over the diagonal.

**"MAF versus IAF?"** MAF evaluates densities in parallel and samples sequentially; IAF samples in parallel and evaluates external densities sequentially, which suits variational posteriors.

**"Why can a flow with excellent likelihood give poor samples or misjudge out-of-distribution data?"** Likelihood is dominated by low-level statistics, so it need not track perceptual quality or semantic typicality.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. GAN questions now focus on why training is hard, which has lessons for any min–max problem (adversarial robustness, some RL formulations); flow questions focus on the Jacobian determinant and its consequences.

**Q1 (math). "Why does the original GAN objective give no useful gradient when the real and generated distributions do not overlap?"** With the optimal discriminator, the generator minimizes $2\thinspace\mathrm{JSD}(p_{\text{data}}\Vert p_g)-\log4$. If the supports of the two distributions are disjoint, which is typical early in training because both concentrate on low-dimensional manifolds in a high-dimensional space, the Jensen–Shannon divergence equals $\log2$ whatever the distance between the manifolds: moving the generated distribution closer does not change the loss until they overlap. A near-optimal discriminator then saturates, and the generator's gradient vanishes under the original minimax loss (Arjovsky and Bottou, 2017). The non-saturating loss changes the gradient but not the underlying geometry. The Wasserstein distance, in contrast, decreases continuously as the distributions move closer, for example it equals $\vert\theta\vert$ for two point masses at distance $\theta$, which is the motivation for WGAN.

**Q2 (math). "Why does simultaneous gradient descent fail on the game $\min_x\max_yxy$?"** The unique equilibrium is $(0,0)$. Simultaneous updates are $x\leftarrow x-\eta y$ and $y\leftarrow y+\eta x$, a linear map with matrix $`\begin{pmatrix}1&-\eta\cr \eta&1\end{pmatrix}`$, whose eigenvalues $1\pm i\eta$ have modulus $\sqrt{1+\eta^2}>1$. The iterates spiral outward and diverge for every step size; alternating updates cycle without converging. The vector field of a game is not the gradient of any function, so its rotational component makes gradient methods orbit equilibria. Remedies studied for GANs include optimistic or extragradient methods, which take a look-ahead step and correct, consensus optimization, which adds a penalty on the norm of the vector field, and the practical regularizers of Q3, which damp the discriminator. This bilinear example is the standard explanation of oscillation in GAN training.

**Q3 (depth). "Compare weight clipping, gradient penalty, spectral normalization, and R1 regularization."** WGAN requires the critic to be 1-Lipschitz. Weight clipping enforces this crudely and pushes weights to the clipping bounds, which reduces capacity and can cause vanishing or exploding gradients. WGAN-GP penalizes $(\Vert\nabla_{\hat x}D(\hat x)\Vert-1)^2$ at random interpolates between real and generated points, since the optimal critic has gradient norm one on lines between coupled samples; it works well but needs an extra backward pass. Spectral normalization divides each weight matrix by its largest singular value, estimated by one power-iteration step per update, which is cheap and helps control layer norms. A product of exact layer bounds certifies a sequential network; a finite power-iteration estimate may underestimate the spectral norm and need not certify the constraint. R1 regularization penalizes $\Vert\nabla_xD(x)\Vert^2$ on real data only; Mescheder et al. (2018) showed it gives local convergence for non-saturating GANs, and it is used in StyleGAN. The common thread is controlling how sharply the discriminator can change, which keeps the generator's gradients informative.

**Q4 (math). "Derive the log-determinant of an affine coupling layer."** An affine coupling layer splits $x=(x_a,x_b)$ and outputs $y_a=x_a$, $y_b=x_b\odot\exp(s(x_a))+t(x_a)$, where $s$ and $t$ are arbitrary networks. The Jacobian $\partial y/\partial x$ is block lower triangular, $`\begin{pmatrix}I&0\cr \partial y_b/\partial x_a&\mathrm{diag}(\exp(s(x_a)))\end{pmatrix}`$, so its determinant is the product of the diagonal entries and $\log\vert\det\vert=\sum_js_j(x_a)$, computable in linear time regardless of how complex $s$ and $t$ are. The inverse is equally cheap: $x_a=y_a$, $x_b=(y_b-t(y_a))\odot\exp(-s(y_a))$. These two properties, tractable determinant and tractable inverse, are why coupling layers (RealNVP, Glow) allow exact likelihood training and fast sampling. Alternating which half is transformed, or permuting dimensions between layers, ensures every dimension is eventually transformed.

**Q5 (math). "What is the log-determinant of Glow's invertible $1\times1$ convolution, and how is it kept cheap?"** A $1\times1$ convolution with weight $W\in\mathbb{R}^{c\times c}$ applies $W$ at each of the $h\times w$ spatial positions, so the Jacobian is block-diagonal with $hw$ copies of $W$, and $\log\vert\det\vert=hw\log\vert\det W\vert$. Computing $\det W$ costs $O(c^3)$, cheap for moderate $c$, but Glow also offers an LU parametrization, $W=PL(U+\mathrm{diag}(s))$ with a fixed permutation $P$, lower-triangular $L$ with unit diagonal, and upper-triangular $U$ with zero diagonal, so that $\log\vert\det W\vert=\sum_i\log\vert s_i\vert$ in $O(c)$. The layer generalizes the fixed channel permutations of RealNVP to learned mixing. Its inverse requires $W^{-1}$, computed once per update.

**Q6 (depth). "Why do flows and other likelihood models sometimes assign higher likelihood to out-of-distribution data?"** Nalisnick et al. (2019) found that Glow models trained on CIFAR-10 assign higher likelihood to SVHN test images than to CIFAR-10 test images. Part of the explanation is that likelihood is dominated by low-level statistics: SVHN images are smoother, with less variance in pixel intensities, and a density over pixels gives high density to low-variance inputs. Another part is typicality: in high dimensions, the region of highest density is not where samples lie. For a $d$-dimensional standard Gaussian, the density is highest at the origin, but samples have norm close to $\sqrt d$, so a point near the mode has much higher density than any typical sample and is atypical. Out-of-distribution detection should therefore test whether an input is typical, for example by comparing its log-likelihood to the distribution of training log-likelihoods, or use likelihood ratios that cancel the low-level statistics, rather than threshold the likelihood.

**Q7 (depth). "A flow must map a unimodal Gaussian to a distribution with two well-separated modes. Why is that hard?"** A flow is a continuous bijection, so it maps the connected support of the Gaussian to a connected set; it cannot create two separate components, and to approximate two distant modes it must stretch a thin region of the base space into the low-density gap between them. Near that region the Jacobian is very large, which requires large weights or many layers, and models trained with finite capacity leave visible bridges of probability between the modes. Remedies are a multimodal base distribution, such as a mixture of Gaussians, discrete latent variables, or surjective and stochastic layers; diffusion models and GANs do not share this constraint in the same way, since a GAN generator need not be injective and diffusion sampling is stochastic. This topological argument is a useful reason to prefer one model family over another for data with disconnected support.

**Q8 (breadth). "GANs, VAEs, flows, diffusion: summarize the trade-offs in one answer."** GANs produce sharp samples in a single forward pass but give no likelihood, are unstable to train, and are prone to mode dropping. VAEs give a lower bound on likelihood, a fast encoder and decoder, and a useful latent space, but their samples are blurry when the decoder is a simple Gaussian; they are now mostly used as autoencoders inside latent diffusion. Flows give exact likelihood and exact inversion, but architectural constraints (bijectivity, equal dimensions, tractable determinants) cost capacity and their sample quality lags. Diffusion models give state-of-the-art sample quality and mode coverage, stable training with a simple regression loss, and likelihood bounds, at the cost of many network evaluations per sample, now reduced by distillation and consistency models. Autoregressive models give exact likelihood and dominate discrete data such as text, with sequential sampling. The right choice depends on whether the task needs likelihood, speed, editability, or sample quality.

```python
# Checks for the interview answers of this section.
import numpy as np, torch
rng = np.random.default_rng(0)

# Q1: JSD between disjoint point masses is log 2 regardless of distance; W1 equals the distance.
def jsd(p, q):
    m = (p + q) / 2; kl = lambda a, b: np.sum(np.where(a > 0, a * np.log(np.where(a > 0, a, 1) / np.where(b > 0, b, 1)), 0)); return 0.5 * kl(p, m) + 0.5 * kl(q, m)
grid = np.arange(100)
for dist in (1, 10, 50):
    p = (grid == 0).astype(float); q = (grid == dist).astype(float)
    print(f"Q1 distance {dist}: JSD = {jsd(p, q):.4f} (log 2 = {np.log(2):.4f}), W1 = {dist}")

# Q2: simultaneous gradient descent-ascent on xy spirals outward.
for eta in (0.01, 0.1):
    x, y = 1.0, 1.0
    for _ in range(1000): x, y = x - eta * y, y + eta * x
    print(f"Q2 eta={eta}: |(x,y)| after 1000 steps = {np.hypot(x, y):.3f}, predicted {np.sqrt(2) * (1 + eta ** 2) ** 500:.3f}")

# Q4: affine coupling log-determinant equals sum of s; inverse is exact.
torch.manual_seed(0); D = 6; snet = torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3)); tnet = torch.nn.Linear(3, 3)
def coupling(x): xa, xb = x[:3], x[3:]; return torch.cat([xa, xb * torch.exp(snet(xa)) + tnet(xa)])
x0 = torch.randn(D); J = torch.autograd.functional.jacobian(coupling, x0)
print("Q4 log|det J| vs sum s:", torch.linalg.slogdet(J)[1].item(), snet(x0[:3]).sum().item())
y0 = coupling(x0); xb_rec = (y0[3:] - tnet(y0[:3])) * torch.exp(-snet(y0[:3])); print("Q4 inverse error:", (xb_rec - x0[3:]).abs().max().item())

# Q5: 1x1 conv log-determinant = h w log|det W|; LU parametrization.
import scipy.linalg
c, h, w = 4, 3, 5; W = torch.linalg.qr(torch.randn(c, c))[0] @ torch.diag(torch.tensor([1.5, 0.7, 2.0, 1.1]))
conv = lambda z: torch.einsum('ij,jhw->ihw', W, z.view(c, h, w)).reshape(-1)
Jc = torch.autograd.functional.jacobian(conv, torch.randn(c * h * w))
P_, L_, U_ = scipy.linalg.lu(W.numpy())
print("Q5 log|det| of full Jacobian:", round(torch.linalg.slogdet(Jc)[1].item(), 5), " h w log|det W|:", round(h * w * torch.linalg.slogdet(W)[1].item(), 5), " via LU diag:", round(h * w * np.sum(np.log(np.abs(np.diag(U_)))), 5))

# Q6: typicality: the Gaussian mode has far higher density than typical samples, whose norm is ~sqrt(d).
d = 3072; z = rng.standard_normal((1000, d)); logp = lambda v: -0.5 * np.sum(v ** 2, -1) - 0.5 * d * np.log(2 * np.pi)
print("Q6 mean norm of samples:", round(np.linalg.norm(z, axis=1).mean(), 2), " sqrt(d) =", round(np.sqrt(d), 2), " log p(mode) - mean log p(sample):", round(logp(np.zeros(d)) - logp(z).mean(), 1))
```

**Q9 (math). "What divergence does the non-saturating generator loss minimise?"** At the optimal discriminator, and with the discriminator held fixed during the generator's step, its gradient equals $\nabla_\theta[\mathrm{KL}(p_g\Vert p_{\text{data}})-2\mathrm{JS}(p_g\Vert p_{\text{data}})]$. The derivation differentiates both divergences with respect to $p_g$, uses $\int\nabla_\theta p_g=0$, and finds $\int\nabla_\theta p_g\log\frac{1-D^\ast}{D^\ast}$ and $\int\nabla_\theta p_g\log(1-D^\ast)$, whose difference is $-\int\nabla_\theta p_g\log D^\ast$, the non-saturating gradient. The reverse KL term is mode seeking, and the $-2\mathrm{JS}$ term rewards moving away from the data, so this objective, not the JS divergence of the minimax analysis, explains the tendency to drop modes; its practical advantage is the non-vanishing gradient when $D$ rejects fakes.

**Q10 (math). "Gradient descent–ascent diverges on your game. Give the condition for local convergence and two fixes."** Linearise around the equilibrium: GDA with step $h$ multiplies the error by $I-hJ$, where $J$ is the Jacobian of the simultaneous-gradient field, so it converges locally iff every eigenvalue $\mu$ of $J$ has positive real part and $h<2\mathrm{Re}\mu/\lvert\mu\rvert^2$. Purely adversarial couplings put eigenvalues on the imaginary axis, where no step size works. One fix changes the algorithm: extragradient's linear map $I-hJ+h^2J^2$ has eigenvalue modulus $\sqrt{1-h^2+h^4}<1$ on the bilinear game, and optimistic GDA approximates it with the previous gradient. The other changes the game: zero-centred gradient penalties ($R_1$ on real data, $R_2$ on fakes) or instance noise give the discriminator block a negative-definite part, moving the eigenvalues into the convergent half-plane, which is why they make GAN training locally convergent even for distributions on manifolds (Mescheder et al., 2018). Adam, TTUR and alternating updates change the dynamics further and are not covered by this simple condition.

**Q11 (depth). "Why does a normalising flow struggle with well-separated modes, quantitatively?"** In one dimension the increasing flow from $\mathcal N(0,1)$ to a target is unique, $T=F^{-1}\circ\Phi$, with slope $\varphi(u)/p(T(u))$, so wherever the target density is small the map must be steep. For two modes of standard deviation 0.5 at $\pm m$ the slope at the centre is $\frac12e^{2m^2}$: about 3.7, 45 and 1,490 for separations 2, 3 and 4. In higher dimensions Gaussian isoperimetry gives the same picture, since the preimage of the gap must be a thin separating set. The required Lipschitz constant and condition number explode, so a flow of limited capacity leaves probability in the gap. Remedies are a multimodal base, discrete or stochastic layers, or noise augmentation as in TarFlow, which makes the target density positive everywhere and the map better conditioned, at the cost of a denoising step.

**Q12 (depth). "When would you choose a residual flow over a coupling flow, and what does it cost?"** A residual flow uses unconstrained residual blocks, requiring only $\mathrm{Lip}(g)<1$ (spectral normalisation), so every layer transforms all coordinates with a free-form network. The costs are inversion by fixed-point iteration (a few tens of iterations, each a forward pass), and a log-determinant with no closed form, estimated by a power series of Jacobian traces with Hutchinson probes and made unbiased with a Russian-roulette number of terms, which adds variance to the likelihood gradient. Coupling flows give exact, cheap log-determinants and one-pass inversion but transform only half the coordinates per layer. Residual flows suit density estimation and hybrid generative–discriminative models where free-form layers matter; coupling or autoregressive flows suit sampling-heavy uses.

```python
# Checks for Q9-Q12.
import numpy as np
h = 0.1
print("Q10 extragradient modulus on the bilinear game:", round(abs(1 - 1j * h - h ** 2), 6), " sqrt(1 - h^2 + h^4) =", round(np.sqrt(1 - h ** 2 + h ** 4), 6),
      " GDA modulus:", round(abs(1 - 1j * h), 6))
print("Q11 slopes 0.5 exp(2 m^2) for separations 2, 3, 4:", [round(0.5 * np.exp(2 * m * m), 1) for m in (1.0, 1.5, 2.0)])
```

## Exercises

**Exercise 23.1.** Show that $V(D^\ast,G)=-\log4+2\thinspace \mathrm{JS}(p_{\text{data}}\Vert p_g)$.

*Solution.* $`\mathbb{E}_{p}[\log\frac{p}{p+q}]=\mathbb{E}_p[\log\frac{p}{(p+q)/2}]-\log2=D_{\mathrm{KL}}(p\Vert m)-\log2`$, and similarly for $q$; the sum is $2\thinspace \mathrm{JS}-2\log2$.

**Exercise 23.2.** Compute the log-determinant of an affine coupling layer in which the scale network outputs $s=(0.5,-0.2,0.1)$ for the transformed half.

*Solution.* $0.5-0.2+0.1=0.4$; the layer expands local volume by $e^{0.4}\approx1.49$.

**Exercise 23.3.** Why does WGAN-GP evaluate the gradient penalty on interpolates between real and fake samples?

*Solution.* The optimal critic has unit gradient norm along the straight lines connecting coupled points of the two distributions, and enforcing the constraint everywhere is intractable; penalizing on random interpolates applies it where it matters most.

**Exercise 23.4.** A flow models 8-bit images of $32\times32\times3$ pixels with negative log-likelihood (in nats) of 6,500 per image after uniform dequantization. What is that in bits per dimension?

*Solution.* $6500/(3072\ln2)\approx3.05$ bits per dimension.

**Exercise 23.5.** Show that the Donsker–Varadhan bound is at least the NWJ bound for any fixed critic $T$, and that the two have the same supremum over a critic class closed under adding constants.

*Solution.* With $y=\mathbb E_Qe^T$, DV minus NWJ is $y/e-\log y\ge0$, since $\log y\le y/e$ with equality at $y=e$. For the critic $T+c$, NWJ is $\mathbb E_PT+c-e^{c-1}y$, maximised at $c=1-\log y$, where it equals $\mathbb E_PT-\log y$, the DV value of $T$. So optimising the constant closes the gap.

**Exercise 23.6.** For the regularised game $L=\frac a2\theta^2+b\theta\psi-\frac c2\psi^2$ with $a=c$, find the eigenvalues of the GDA Jacobian and the largest step size for local convergence.

*Solution.* $`J=\begin{pmatrix}a&b\cr-b&a\end{pmatrix}`$ has eigenvalues $a\pm ib$, so $h<2a/(a^2+b^2)$. With $a=0.1$ and $b=1$ this is $0.2/1.01\approx0.198$. Without regularisation ($a=0$) no step size works.

**Exercise 23.7.** Derive the slope of the increasing transport map from $\mathcal N(0,1)$ to a target density $p$, and evaluate it at the origin for the mixture $\frac12\mathcal N(-m,s^2)+\frac12\mathcal N(m,s^2)$.

*Solution.* $T=F^{-1}\circ\Phi$ gives $F(T(u))=\Phi(u)$; differentiating, $p(T(u))T'(u)=\varphi(u)$. By symmetry $T(0)=0$, and $p(0)=\frac{1}{s\sqrt{2\pi}}e^{-m^2/(2s^2)}$, so $T'(0)=s\thinspace e^{m^2/(2s^2)}$; with $s=0.5$ this is $\frac12e^{2m^2}$.

**Exercise 23.8.** Prove that the Russian-roulette estimator $\sum_{k=1}^N a_k/P(N\ge k)$ is unbiased for $\sum_{k=1}^\infty a_k$ when the series converges absolutely.

*Solution.* Write the estimator as $\sum_{k\ge1}\mathbf 1[N\ge k]\thinspace a_k/P(N\ge k)$. Absolute convergence lets expectation and sum be exchanged (dominated convergence applied to $\sum_k\mathbf 1[N\ge k]\lvert a_k\rvert/P(N\ge k)$, whose expectation is $\sum\lvert a_k\rvert$), and $\mathbb E\mathbf 1[N\ge k]=P(N\ge k)$, so the expectation is $\sum_ka_k$. The variance depends on how fast $P(N\ge k)$ decays relative to $\lvert a_k\rvert$.

## Fundamentals and follow-up

### Flow densities under change of units

**Fundamentals.** Let $X$ be uniform on $[0,1]$ and $Y=2X$. What is the density inside the support of $Y$?

**Follow-up.** For a differentiable increasing bijection $y=g(x)$ with $g'(x)>0$, derive the transformed density $p_Y(y)$ from the cumulative distribution.

### Worked solutions

**Fundamentals.** The support is $[0,2]$. Uniformity is preserved by constant stretching, so the density is $1/2$ and integrates to one.

**Follow-up.** Since $g$ is increasing, $P(Y\le y)=P(X\le g^{-1}(y))$. Differentiate this identity. The chain rule gives $p_X(g^{-1}(y))$ times the derivative of the inverse. Differentiating $g(g^{-1}(y))=y$ gives that derivative as $1/g'(g^{-1}(y))$. Regions stretched by a large positive derivative have lower density per unit $y$.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

*Understanding Deep Learning*, chapters 15 and 16 ([B01](source:B01)), and Murphy's advanced-topics book ([B04](source:B04)) cover GANs and flows. Primary sources: Goodfellow et al., "Generative adversarial nets" (2014); Arjovsky and Bottou (2017); Arjovsky, Chintala, and Bottou, "Wasserstein GAN" (2017); Gulrajani et al., "Improved training of Wasserstein GANs" (2017); Miyato et al., "Spectral normalization" (2018); Mescheder, Geiger, and Nowozin (2018); Nowozin, Cseke, and Tomioka, "f-GAN" (2016); Brock, Donahue, and Simonyan, "BigGAN" (2019); Karras et al., "StyleGAN" (2019); Isola et al., "pix2pix" (2017); Zhu et al., "CycleGAN" (2017); Heusel et al. (2017) for FID; Dinh, Sohl-Dickstein, and Bengio, "RealNVP" (2017); Kingma and Dhariwal, "Glow" (2018); Papamakarios, Pavlakou, and Murray, "MAF" (2017); Kingma et al., "IAF" (2016); Papamakarios et al., "Normalizing flows for probabilistic modeling and inference" (JMLR 2021); Nalisnick et al., "Do deep generative models know what they don't know?" (2019).
