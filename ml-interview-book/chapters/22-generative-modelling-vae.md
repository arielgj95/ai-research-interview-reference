# Generative modelling and variational autoencoders

Suppose we want a model that can draw new pictures of simple shapes. One way to describe the pictures is to first choose things we cannot observe directly in the finished image, such as a center, a size, and an orientation. Then draw an image using those choices. A **latent variable** plays the role of one of those unobserved choices. A variational autoencoder uses this construction even when the latent coordinates have no names humans can assign to them.

Drawing a picture from known latent values is one operation. Given a real picture, figuring out which latent values are plausible is another. Training needs to connect the two. The central calculation is a bound that can be evaluated using an approximate distribution over the latent values.

## What "generative model" means

A generative model specifies, explicitly or implicitly, a distribution $p_\theta(x)$ intended to match the data distribution $p_{\text{data}}(x)$. Conditional generative models specify $p_\theta(x\mid c)$ for a condition $c$, such as a class label, a text prompt, or a preceding context. The questions to ask about any family are: can it evaluate $p_\theta(x)$ exactly, approximately, or not at all; how fast can it sample; how is it trained; and what failure modes does its training objective encourage.

### Autoregressive models

By the chain rule (Chapter 3), any distribution over a sequence factorizes as $p(x_{1:T})=\prod_tp(x_t\mid x_{< t})$. An autoregressive model parameterizes each conditional with a network and is trained by maximum likelihood with teacher forcing, which is parallel across positions (Chapters 15 and 16). It gives exact log-likelihoods, is stable to train, and is the dominant approach for text, code, and increasingly for audio and images via discrete tokens. Sampling is sequential: $T$ network evaluations for $T$ tokens. Errors can compound because generation conditions on the model's own samples (exposure bias). The probability of any one complete sequence is tiny: if each of 100 tokens has probability 0.9, the most probable sequence has probability $0.9^{100}\approx2.7\times10^{-5}$, and most of the probability mass lies on a "typical set" of sequences each individually improbable. This is why the highest-probability output (sought by beam search) can be degenerate, repetitive, or short, and why sampling with temperature or nucleus truncation often gives better text than mode-seeking decoding (Chapter 33).

### Autoregressive image and audio models: PixelCNN and WaveNet

Autoregressive modelling of images and audio needs networks whose output at position $t$ depends only on positions before $t$ in a chosen order, while still computing all conditionals in one parallel pass during training. **PixelCNN** orders pixels in raster order (and colour channels within a pixel) and uses **masked convolutions**: the kernel weights at the centre and at all positions after it in raster order are set to zero, so the output at a pixel sees only pixels above it and to its left. Stacking plain masked convolutions leaves a blind spot (pixels above and to the right are never seen); Gated PixelCNN fixes it with separate vertical and horizontal stacks and adds gated activations $`\tanh(W_f*x)\odot\sigma(W_g*x)`$. The output at each pixel is a 256-way softmax over intensities (or a discretised logistic mixture in PixelCNN++). Sampling needs one network evaluation per pixel and channel, $3\times256\times256\approx200{,}000$ for a small colour image, which is why later image models moved to latents, diffusion or parallel decoding of discrete tokens.

**WaveNet** generates raw audio sample by sample (16,000 or more per second) with **dilated causal convolutions**: a causal convolution pads only on the left, so output $t$ depends on inputs at most $t$, and a dilation $d$ skips $d-1$ inputs between taps. With kernel size $k$ and dilations doubling $1,2,4,\dots,2^{L-1}$, the receptive field is $1+(k-1)(2^L-1)$ samples, exponential in depth: ten layers of kernel 2 see 1,024 samples, and repeating the stack extends it further. Outputs are a 256-way softmax over $\mu$-law companded amplitudes, $f(x)=\mathrm{sign}(x)\frac{\ln(1+\mu\lvert x\rvert)}{\ln(1+\mu)}$ with $\mu=255$, which allocates more levels to quiet sounds. Training is parallel; naive sampling is sequential and slow, which led to caching of intermediate activations, distillation into parallel models (Parallel WaveNet), and later to neural codecs whose discrete tokens are modelled by Transformers (Chapter 52). Both models show the general recipe of autoregressive generation: order the variables, mask the network so each output sees only its predecessors, and train with teacher forcing.

### The other families in brief

**Variational autoencoders** introduce latent variables $z$ with a simple prior and a decoder $p_\theta(x\mid z)$, trained by maximizing a lower bound on the likelihood (below). Sampling is one decoder pass. Likelihoods are approximate (bounded). Outputs from Gaussian decoders tend to be blurry.

**Generative adversarial networks** train a generator $x=G(z)$ against a discriminator that tries to tell real from generated samples (Chapter 23). They are implicit models: they sample in one pass but provide no density. They produce sharp images but are unstable to train and prone to mode collapse.

**Normalizing flows** transform a simple base distribution through an invertible network with a tractable Jacobian determinant, giving exact likelihoods and one-pass sampling, at the cost of architectural restrictions (Chapter 23).

**Diffusion models** learn to reverse a gradual noising process, trained by denoising regression; sampling requires many network evaluations (dozens to thousands, fewer with distillation), and likelihoods are available through bounds or an associated ODE (Chapter 24). **Flow matching** trains a continuous-time flow by regressing a velocity field along chosen interpolation paths, closely related to diffusion (Chapter 24).

**Energy-based models** define $p_\theta(x)\propto e^{-E_\theta(x)}$ with an unnormalized energy; the normalizer is intractable, so training needs MCMC or score matching, and sampling is slow.

| Property | Autoregressive | VAE | GAN | Flow | Diffusion / flow matching |
|---|---|---|---|---|---|
| Likelihood | exact | lower bound | none | exact | bound / via ODE |
| Sampling cost | sequential, $T$ passes | one pass | one pass | one pass | many passes |
| Training | MLE, stable | ELBO, stable | adversarial, unstable | MLE, stable | regression, stable |
| Sample quality (images) | good with tokenization | blurry | sharp | moderate | state of the art |
| Mode coverage | good | good | mode collapse risk | good | good |
| Latent space | none | yes, low-dimensional | yes | same dimension as data | noise, same dimension |

### Fidelity versus diversity

Generative quality has two axes. Fidelity (precision) asks whether samples look like real data; diversity (recall) asks whether the samples cover the variety of real data. Maximum-likelihood training minimizes the forward KL divergence $D_{\mathrm{KL}}(p_{\text{data}}\Vert p_\theta)$, which heavily penalizes assigning low probability to real data, so it favours coverage and tends to spread mass into low-quality regions (Chapter 3). Adversarial and mode-seeking objectives favour fidelity and can drop modes. Precision and recall for generative models (Sajjadi et al., 2018; Kynkäänniemi et al., 2019) estimate the two separately, using nearest-neighbour manifolds of real and generated features; the Fréchet Inception Distance mixes them in one number (Chapter 24). Truncation, temperature, and guidance trade diversity for fidelity at sampling time.

## Variational autoencoders

### From autoencoders to a generative model

An ordinary autoencoder maps $x$ to a code $z=e(x)$ and back, $\hat x=d(z)$, trained to minimize reconstruction error. It is not a generative model: nothing specifies which codes are valid, decoding a random $z$ usually produces garbage, and the code space can be irregular, with holes between training codes. A variational autoencoder (Kingma and Welling, 2014; Rezende, Mohamed, and Wierstra, 2014) makes the latent space probabilistic. The generative process is

```math
z\sim p(z)=\mathcal{N}(0,I),\qquad x\sim p_\theta(x\mid z),
```

so the model's marginal likelihood is

```math
p_\theta(x)=\int p_\theta(x\mid z)\thinspace p(z)\thinspace dz.
```

The integral is intractable for a neural decoder, and so is the posterior $p_\theta(z\mid x)=p_\theta(x\mid z)p(z)/p_\theta(x)$. Sampling is easy (draw $z$, decode), but training by maximum likelihood requires the intractable integral.

### The evidence lower bound

Fix an observed $x$ with finite positive marginal likelihood $p_\theta(x)$. The exact posterior $p_\theta(z\mid x)$ describes plausible latent values for this observation. Let $q=q_\phi(z\mid x)$ be a distribution we can sample from and evaluate, such as a Gaussian whose mean and variance come from the encoder. Define

```math
\mathcal L(x)=\mathbb E_{z\sim q}\bigl[\log p_\theta(x,z)-\log q(z\mid x)\bigr].
```

Assume these expectations are well defined. For a finite bound we need $q$ to put no mass on impossible latents under the true posterior. When $q$ gives positive mass where the posterior gives none, the bound is $-\infty$ under the usual extended-value convention.

To see why $\mathcal L$ is a lower bound, use the product rule $p_\theta(x,z)=p_\theta(x)p_\theta(z\mid x)$. The first factor is constant in $z$, so

```math
\mathcal L(x)
=\log p_\theta(x)-
\mathbb E_q\!\left[\log \frac{q(z\mid x)}{p_\theta(z\mid x)}\right]
=\log p_\theta(x)-D_{\mathrm{KL}}\bigl(q\Vert p_\theta(\cdot\mid x)\bigr).
```

The divergence is nonnegative. One way to see the sign is to apply concavity of the logarithm to the ratio of posterior density to $q$ on the support of $q$. Its expectation is the posterior mass on that support, at most one. The expected logarithm is therefore at most $\log1=0$. The bound is exact if $q$ equals the posterior. It is called the **evidence lower bound**, or ELBO, because the marginal likelihood of the observation is also called its evidence.

There is a second way to split the joint density. Write $p_\theta(x,z)=p_\theta(x\mid z)p(z)$ and separate the logarithms. This gives

```math
\mathcal L(x)
=\underbrace{\mathbb E_q[\log p_\theta(x\mid z)]}_{\text{reconstruction term}}
-\underbrace{D_{\mathrm{KL}}(q\Vert p(z))}_{\text{prior term}}.
```

The reconstruction term rewards latent samples that help the decoder assign probability to the observed $x$. The prior term charges for using a distribution that differs from the one we will sample at generation time. The two terms can pull in different directions. The objective lets the decoder and encoder trade reconstruction fidelity against use of the latent variable.

**Example.** Give the two latent values 0 and 1 equal prior probabilities. Suppose the observed outcome $x=1$ has likelihood $1/4$ at $z=0$ and $3/4$ at $z=1$. The evidence is $(1/2)(1/4)+(1/2)(3/4)=1/2$. The posterior probabilities are $1/4$ and $3/4$ because the two joint probabilities are $1/8$ and $3/8$. Take $q$ to put all its mass on $z=1$. The ELBO is $\log(3/8)$, since $q(1)=1$ and the joint at that point is $3/8$. The gap to $\log(1/2)$ is $\log(4/3)$, exactly the divergence of that point mass from the posterior. The omitted latent value contributes to the evidence even though it contributes nothing to this ELBO.

### Amortized inference and its two gaps

Classical variational inference optimizes a separate $q(z)$ for each data point. A VAE amortizes inference: a single encoder network outputs the parameters of $q_\phi(z\mid x)$ for any $x$ in one pass. The total inference error, $D_{\mathrm{KL}}(q_\phi(z\mid x)\Vert p_\theta(z\mid x))$, has two parts (Cremer, Li, and Duvenaud, 2018). The approximation gap arises because the true posterior may not be in the variational family at all (a diagonal Gaussian cannot represent a multimodal or correlated posterior). The amortization gap arises because the encoder may not output the best member of the family for each $x$. Richer families (normalizing-flow posteriors, Chapter 23), iterative refinement of the encoder's output, and importance-weighted bounds reduce them. The importance-weighted bound (IWAE; Burda et al., 2016),

```math
\mathcal{L}_K=\mathbb{E}_{z_{1:K}\sim q}\Big[\log\frac1K\sum_{k=1}^K\frac{p_\theta(x,z_k)}{q_\phi(z_k\mid x)}\Big],
```

satisfies $`\mathrm{ELBO}=\mathcal{L}_1\le\mathcal{L}_K\le\log p_\theta(x)`$ and approaches the log-likelihood as $K\to\infty$; it is also the standard way to estimate a trained VAE's log-likelihood.

### The reparameterization trick

The ELBO's reconstruction term is an expectation over $z\sim q_\phi(z\mid x)$, which depends on the encoder parameters, so its gradient with respect to $\phi$ cannot be obtained by backpropagating through a sampling operation. With a Gaussian encoder, $q_\phi(z\mid x)=\mathcal{N}(\mu_\phi(x),\mathrm{diag}(\sigma_\phi^2(x)))$, write the sample as a deterministic function of the parameters and independent noise:

```math
z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon,\qquad\epsilon\sim\mathcal{N}(0,I).
```

Then $`\mathbb{E}_{q_\phi}[f(z)]=\mathbb{E}_\epsilon[f(\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon)]`$, and the gradient moves inside the expectation over a distribution that does not depend on $\phi$, estimated by ordinary backpropagation with one or a few samples of $\epsilon$. As Chapter 3 showed, this pathwise estimator uses the gradient of the decoder's log-likelihood and typically has far lower variance than the score-function estimator. The encoder outputs $\log\sigma^2$ (or uses a softplus) to keep $\sigma$ positive and numerically stable.

### The KL term in closed form

Start with one coordinate. Under the encoder, $z\sim\mathcal N(\mu,\sigma^2)$, whereas the prior is $\mathcal N(0,1)$. Subtract their Gaussian log densities. The shared $-\log(2\pi)/2$ term cancels, leaving $-\log\sigma-(z-\mu)^2/(2\sigma^2)+z^2/2$. Average under the encoder. Its centered second moment is $\mathbb E[(z-\mu)^2]=\sigma^2$, and its second moment about zero is $\mathbb E[z^2]=\mu^2+\sigma^2$. Substitute those two moments and write $2\log\sigma=\log\sigma^2$. If both distributions factor across the $J$ latent coordinates, their log densities and their KL contributions add:

```math
D_{\mathrm{KL}}(q\Vert p)=\frac12\sum_{j=1}^J\big(\mu_j^2+\sigma_j^2-\log\sigma_j^2-1\big).
```

Each term is zero at $\mu_j=0,\sigma_j=1$. The variance term grows without bound as $\sigma_j$ approaches zero because of $-\log\sigma_j^2$. This is the cost of making a continuous posterior concentrate near a point when the prior has a smooth density there.

### The decoder likelihood determines the loss

The reconstruction term is the decoder's log-likelihood, and its form follows from the assumed observation model. A Gaussian decoder with fixed variance, $p_\theta(x\mid z)=\mathcal{N}(x;\mu_\theta(z),\sigma^2I)$, gives $-\log p=\frac{1}{2\sigma^2}\Vert x-\mu_\theta(z)\Vert^2+\frac D2\log(2\pi\sigma^2)$: mean squared error weighted by $1/(2\sigma^2)$. The weight matters. Using a summed squared error with coefficient one, equivalent to $\sigma^2=\frac12$ when the KL weight is one fixes a particular balance between reconstruction and regularization; a learned or tuned $\sigma$ changes the trade-off, and "the VAE loss is MSE plus KL" hides that choice. A Bernoulli decoder for binary pixels gives binary cross-entropy, computed from logits for stability. Fractional targets in $[0,1]$ can be used as soft labels or as an expected loss under stochastic binarization. The resulting calculation is not a continuous density for the original pixel value. A categorical decoder over 256 intensity levels gives softmax cross-entropy per pixel and is a proper discrete likelihood. A learned decoder variance, per pixel or per image, lets the model calibrate its own reconstruction uncertainty but needs a lower bound on $\sigma$ to avoid degenerate solutions on data with zero-variance regions.

Write $S=\sum_{i=1}^{D}(x_i-\mu_i(z))^2$ for the sum of squared errors across the $D$ observed coordinates of one example. If your code computes the mean, its value is $S/D$. Ignoring a fixed Gaussian normalization constant, the negative ELBO is $S/(2\sigma^2)+\mathrm{KL}$. A loss written as $S+\beta\thinspace\mathrm{KL}$ with $\beta>0$ has the same relative weights when divided by $\beta$, which gives $\sigma^2=\beta/2$. A loss written as $S/D+\beta\thinspace\mathrm{KL}$ instead gives $\sigma^2=D\beta/2$. Check what the library reduces over before choosing the KL weight. Averaging both terms across the batch leaves their relative weights unchanged.

**Why Gaussian VAEs produce blurry samples.** With a fixed-variance Gaussian decoder, the optimal decoder mean for a latent is the conditional mean of $x$ given that latent. When the encoder's posterior is broad, several distinct images share similar latents, and their average is a blurred image; the decoder is rewarded for predicting it. Reconstructions are blurred for this reason. Samples, meanwhile, are drawn from the prior, and regions of the prior that no training posterior covered well (the "holes" left by the mismatch between the aggregate posterior and the prior) decode to implausible images. Better likelihoods (autoregressive or diffusion decoders, perceptual or adversarial losses), richer priors, and hierarchical latents address these.

### Posterior collapse

If the decoder is powerful enough to model the data without the latent, as an autoregressive decoder is for text, the optimum can set $q_\phi(z\mid x)=p(z)$ for every $x$, making the KL term zero, and ignore $z$ entirely. This is posterior collapse: the latent carries no information, and the VAE degenerates into an unconditional decoder. It is detected by a near-zero KL term, by latent dimensions whose posterior means do not vary across inputs ("inactive units", measured by $`\mathrm{Var}_x(\mathbb{E}_q[z_j])`$), or by mutual information between $x$ and $z$ near zero.

Remedies change the optimization or the objective. KL annealing starts with a KL weight of 0 and increases it to 1, letting the model learn to use the latent before the penalty bites. With free bits, choose a threshold $\lambda$ and a grouping of latent coordinates. One version computes the mean KL across examples for each group, then contributes $`\max(\lambda,\overline{\mathrm{KL}}_j)`$ to the loss. Below the threshold that term is constant, so its gradient is zero. For one group with two examples at 0 and 2 nats and $\lambda=1$, averaging first gives a contribution of 1 nat. Clipping each example first would give $(1+2)/2=1.5$ nats, with a different gradient on the second example. State the order of clipping and averaging in the experiment. A weaker decoder (limited receptive field, word dropout for text) forces reliance on $z$. Skip connections from $z$ to every decoder layer, aggressive encoder updates, and $\delta$-VAEs, which constrain the posterior family so that the KL cannot reach zero, are other options.

### Separate prior, reconstruction and swapping tests

Choose inputs A and B. Encode each and hold the sampled latents $z_A$ and $z_B$ fixed. If the decoder sees both a context and a latent, evaluate it on $(A,z_A)$ and $(A,z_B)$ while holding A's context and decoding randomness fixed. Compare the output feature the latent is supposed to affect. Repeat in the other direction and compare with replacing the latent by zeros or a fresh prior draw. In a decoder that sees only $z$, swapping the latent simply swaps the entire input to the decoder. A targeted test then needs an external measurement of the attribute of interest.

For example, the context might specify a shape while the latent carries its color. If a red circle becomes blue when its latent is replaced with one from a blue triangle, the output has used the latent and retained the shape supplied by context. If color stays fixed under both swaps, the decoder may be ignoring the latent for that attribute. A separate prior-sampling test checks whether colors and shapes drawn without an encoded example are plausible. Good reconstructions only assess the parts of latent space the encoder visits.

### The information-theoretic view

Averaging the ELBO over the data distribution and writing $`q(z)=\mathbb{E}_{p_{\text{data}}}[q_\phi(z\mid x)]`$ for the aggregate posterior, the KL term decomposes as

```math
\mathbb{E}_{p_{\text{data}}}\big[D_{\mathrm{KL}}(q_\phi(z\mid x)\Vert p(z))\big]=I_q(x;z)+D_{\mathrm{KL}}(q(z)\Vert p(z)),
```

the mutual information between data and latent under the encoder plus the mismatch between the aggregate posterior and the prior (Hoffman and Johnson, 2016). The KL term thus penalizes the information the latent carries about $x$, which is why posterior collapse is the optimum when the decoder does not need that information. In rate-distortion terms, the KL is the rate (the average number of nats needed to communicate $z$ given the prior) and the negative reconstruction term is the distortion. The $\beta$-VAE (Higgins et al., 2017) weights the KL by $\beta$: $\beta>1$ lowers the rate and pushes toward more compressed, sometimes more disentangled latents at the cost of reconstruction; $\beta<1$ does the reverse. Different $\beta$ trace a rate-distortion curve (Alemi et al., 2018), and the ELBO ($\beta=1$) corresponds to one point on it. This view also explains why VAEs are useful for compression: with bits-back coding, the ELBO in bits is achievable as a lossless code length (Townsend, Bird, and Barber, 2019).

**Disentanglement is not guaranteed.** The hope that each latent dimension captures one interpretable factor of variation (pose, lighting, colour) is not supported by the objective alone: the prior $\mathcal{N}(0,I)$ is rotation-invariant, so any rotation of a good latent space is equally good, and Locatello et al. (2019) proved that unsupervised disentanglement is impossible without inductive biases or supervision. Empirical disentanglement results depend heavily on architectures, hyperparameters, and datasets.

### Variants

**Conditional VAEs** condition both encoder and decoder on side information $c$: $q_\phi(z\mid x,c)$ and $p_\theta(x\mid z,c)$, with prior $p(z\mid c)$ or $p(z)$. The latent then captures variation not explained by $c$, which makes conditional VAEs a standard tool for multimodal prediction, for example future trajectories given a scene, where a deterministic regressor trained with squared error would average the modes (the latent selects among plausible futures).

**Hierarchical VAEs** use several layers of latents, $p(z_1)p(z_2\mid z_1)\cdots p(x\mid z_{1:L})$, with top-down inference networks sharing structure with the generator. NVAE and Very Deep VAEs, with dozens of latent layers and careful normalization, reach image quality and likelihoods competitive with autoregressive models. Diffusion models can be viewed as hierarchical VAEs with a fixed encoder and many layers (Chapter 24).

**Sequence VAEs** encode a sentence or a time series into a latent and decode it with an RNN or Transformer; they are prone to posterior collapse because the autoregressive decoder is strong.

**Set and permutation-invariant VAEs** encode a set with a permutation-invariant encoder (Chapter 13) and decode with a set generator, matching outputs to targets with a permutation-invariant loss such as Chamfer distance or Hungarian matching.

### VQ-VAE: discrete latents

The vector-quantized VAE (van den Oord, Vinyals, and Kavukcuoglu, 2017) replaces the continuous Gaussian latent with a discrete one. The encoder outputs a vector $z_e(x)$ at each spatial position, which is replaced by its nearest codebook entry,

```math
z_q=e_k,\qquad k=\arg\min_j\Vert z_e(x)-e_j\Vert,
```

from a learned codebook $\lbrace e_1,\ldots,e_K\rbrace$. The argmin has no gradient, so training uses the straight-through estimator, copying the decoder's gradient with respect to $z_q$ to $z_e$ (implemented as $z_q=z_e+\mathrm{sg}(e_k-z_e)$, where $\mathrm{sg}$ is stop-gradient). The loss is

```math
\mathcal{L}=-\log p_\theta(x\mid z_q)+\Vert\mathrm{sg}(z_e)-e_k\Vert^2+\beta\Vert z_e-\mathrm{sg}(e_k)\Vert^2.
```

The second term moves codebook vectors toward encoder outputs (often replaced by an exponential moving average of the assigned encoder outputs); the third, the commitment loss with $\beta\approx0.25$, keeps encoder outputs close to their chosen codes. A VQ-VAE is not a standard VAE: with a uniform prior over codes and deterministic quantization, the KL term is the constant $\log K$ and drops out, so there is no stochastic encoder or ELBO trade-off during training. The generative model is completed by training a separate prior over the discrete code grid, typically an autoregressive Transformer or a diffusion model. Discrete tokenizers of this kind (VQ-GAN with adversarial and perceptual losses, and audio codecs with residual vector quantization) turn images and audio into token sequences that language-model-style Transformers can generate (Chapters 26 and 52). Codebook collapse, where few codes are used, is a common failure, addressed by code reinitialization, lower-dimensional codes, cosine similarity, or alternatives such as finite scalar quantization.

**Gumbel-softmax** offers another route to discrete latents: sampling $\arg\max_k(\log\pi_k+g_k)$ with Gumbel noise $g_k$ gives a categorical sample (Chapter 3), and replacing the argmax with a softmax at temperature $\tau$ gives a differentiable relaxation, with bias that vanishes and variance that grows as $\tau\to0$.

## Mechanisms in depth: the ELBO on models we can solve exactly

Variational autoencoders are usually discussed with neural networks whose posteriors cannot be computed. The quantities in the ELBO become much clearer on a model where everything is available in closed form. This section uses a linear-Gaussian model to compute the ELBO and its gap exactly, measures the cost of a mean-field posterior, compares gradient estimators, and connects loss weightings to the decoder's noise model.

### An exact ELBO on a linear-Gaussian model

Let $z\sim\mathcal N(0,1)$ and $x\mid z\sim\mathcal N(wz,\sigma^2)$. The evidence is Gaussian, $x\sim\mathcal N(0,w^2+\sigma^2)$, and the posterior is Gaussian with

```math
z\mid x\sim\mathcal N\Big(\frac{wx}{w^2+\sigma^2},\ \frac{\sigma^2}{w^2+\sigma^2}\Big).
```

For any Gaussian $q(z)=\mathcal N(m,s^2)$, every term of the ELBO has a closed form: $\mathbb E_q[\log p(x\mid z)]=-\frac12\log(2\pi\sigma^2)-\frac{(x-wm)^2+w^2s^2}{2\sigma^2}$ and $\mathrm{KL}(q\Vert p(z))=\frac12(m^2+s^2-1-\log s^2)$. With $w=2$, $\sigma=1$ and $x=1.5$, the log evidence is $\log\mathcal N(1.5;0,5)\approx-1.948$. Setting $q$ to the exact posterior $\mathcal N(0.6,0.2)$ makes the ELBO equal to this value, and any other $q$ gives a smaller value whose deficit is exactly $\mathrm{KL}(q\Vert p(z\mid x))$; the executable check confirms both statements. Two interview points follow from the formulas. The reconstruction term penalizes posterior variance through $w^2s^2/\sigma^2$, while the KL term rewards it through $-\log s^2$; the optimal $s^2$ balances them at the true posterior variance. And maximizing the ELBO over the model parameters $w$ and $\sigma$ with $q$ fixed would bias the model toward parameters under which the chosen $q$ is accurate, which is the general mechanism by which an inflexible encoder distorts the learned decoder.

### The price of a mean-field posterior

Suppose the true posterior over two latent variables is Gaussian with unit variances and correlation $\rho$, and $q$ is restricted to a factorized Gaussian. Minimizing $\mathrm{KL}(q\Vert p)$, the direction used in the ELBO, sets each factor's precision to the corresponding diagonal entry of the posterior precision matrix $\Lambda=\Sigma^{-1}$, which here is $1/(1-\rho^2)$. The minimal KL, and hence the ELBO's irreducible gap for this family, is

```math
\mathrm{KL}_{\min}=\frac12\Big(\sum_i\log\Lambda_{ii}-\log\det\Lambda\Big)=-\frac12\log(1-\rho^2).
```

At $\rho=0.9$ the gap is about $0.83$ nats; at $\rho=0.99$ about $1.96$ nats. The fitted marginal variances are $1-\rho^2$, far smaller than the true marginal variance of 1: reverse-KL mean-field fits are overconfident, matching the conditional rather than the marginal spread. In a VAE, this pushes training toward decoders whose posteriors are nearly factorized, which is one reason VAE latents look disentangled even without any disentanglement objective, and one reason richer posteriors (normalizing-flow encoders, hierarchical latents) improve likelihood.

### Two gradient estimators with very different variances

To differentiate $\mathbb E_{z\sim\mathcal N(\mu,1)}[f(z)]$ with respect to $\mu$, the reparameterization estimator writes $z=\mu+\varepsilon$ and uses $f'(\mu+\varepsilon)$, while the score-function (REINFORCE) estimator uses $f(z)(z-\mu)$. Both are unbiased. For $f(z)=z^2$ at $\mu=0$, the true gradient is $2\mu=0$. The reparameterization estimator is $2\varepsilon$, with variance 4. The score-function estimator is $z^3$, with variance $\mathbb E[z^6]=15$. On this simple quadratic, reparameterization has almost four times lower variance, and the gap typically widens in higher dimensions and for functions with large values, because the score-function estimator multiplies the whole function value by a noisy factor. Reparameterization needs a differentiable $f$ and a continuous latent; for discrete latents, score-function estimators with baselines, relaxations such as Gumbel-softmax, or straight-through estimators are used, each with its own bias-variance trade-off.

### A weighted loss is a choice of decoder noise

Let $D$ be the number of real-valued coordinates reconstructed for one example. A Gaussian decoder with a fixed variance $\sigma^2$ per coordinate has negative log-likelihood

```math
\frac{\|x-\mu(z)\|_2^2}{2\sigma^2}+\frac D2\log(2\pi\sigma^2).
```

For fixed $\sigma^2$, multiply the negative ELBO by $2\sigma^2$ and drop the additive constant. The objective becomes $\Vert x-\mu(z)\Vert_2^2+2\sigma^2\mathrm{KL}$, with the reconstruction term averaged over latent draws. A sum of squared errors plus $\beta\mathrm{KL}$ therefore corresponds to $\sigma^2=\beta/2$. If the code uses the mean over the $D$ outputs instead, multiply that code’s loss by $D$ before matching coefficients, which gives $\sigma^2=D\beta/2$.

**Practice.** An implementation averages squared error across 784 pixels and adds $0.01$ times the per-example KL. You switch to summing squared error. What KL coefficient preserves the objective up to an overall factor?

**Solution.** Multiply both terms by 784. The new coefficient is $7.84$. Using $0.01$ with the summed error would reduce the relative KL penalty by 784. Keep the batch reduction the same in both runs.

If $\sigma^2$ is learned, the logarithmic term is part of the objective. For fixed reconstruction errors, write $R$ for their expected squared sum and differentiate with respect to $s=\sigma^2$: the derivative is $-R/(2s^2)+D/(2s)$. It vanishes at $s=R/D$, the mean squared error per coordinate. If $R=0$, the likelihood rewards taking $s$ toward zero, which motivates constraining the variance in a flexible decoder.

### Importance weighting tightens the bound

The importance-weighted bound with $K$ samples,

```math
\mathcal L_K=\mathbb E\Big[\log\frac1K\sum_{k=1}^K\frac{p(x,z_k)}{q(z_k\mid x)}\Big],
```

equals the ELBO for $K=1$. If $q$ covers the support of the joint density at the observed $x$, each importance weight $w_i=p_\theta(x,z_i)/q_\phi(z_i\mid x)$ has expectation $p_\theta(x)$. Jensen’s inequality then bounds the expected log of their mean by $\log p_\theta(x)$.

For monotonicity, first draw $K+1$ weights and form the $K+1$ averages obtained by leaving out one weight at a time. Their mean is the full average because every weight appears in exactly $K$ of the leave-one-out sums. By concavity of the logarithm, the log of the full average is at least the average of the logs of those smaller averages. Taking expectations gives $\mathcal L_{K+1}\ge\mathcal L_K$, since each smaller average has the law of an average of $K$ independent draws. For convergence of the expected log, one simple sufficient condition is that the weights are bounded above and bounded away from zero. The sample average then converges to the evidence by the law of large numbers, and its log is bounded, so the expectations also converge. With weights arbitrarily close to zero, convergence of their sample averages alone does not justify moving the limit through the expected log. [Importance Weighted Autoencoders](https://arxiv.org/abs/1509.00519).

The lab estimates the three bounds for a linear-Gaussian example. A finite Monte Carlo estimate can fluctuate even when its expectation is monotone. Larger $K$ can also weaken the encoder’s gradient signal during training, so smaller bias in the bound and easier optimization are separate goals.

### Measuring posterior collapse and codebook use

Posterior collapse is visible directly in two statistics. The KL term per latent dimension shows which dimensions carry information: a dimension with KL near zero for all inputs has collapsed to the prior. The *active-unit* count measures the same through the encoder means: a unit is active if $`\mathrm{Var}_x(\mathbb E_q[z_i\mid x])`$ exceeds a small threshold such as $0.01$. This statistic measures variation in posterior means. It can miss information carried by the posterior scale. For example, two input classes can both have posterior mean zero while one has standard deviation $0.2$ and the other has standard deviation $2$. The variance of the means is zero, yet the magnitude of a draw from the latent carries some class information.

For VQ-VAE, the analogue is codebook usage. If code $k$ is selected with frequency $\pi_k$, the usage perplexity $\exp(-\sum_k\pi_k\log\pi_k)$ is the effective number of codes. A codebook of 512 entries with perplexity 40 is mostly unused, which wastes capacity and limits reconstruction quality. Dead codes arise because codebook vectors far from any encoder output are never selected and never updated. Remedies include initializing codes from encoder outputs (k-means), resetting dead codes to recent encoder outputs, exponential-moving-average codebook updates, lower-dimensional or normalized code lookups, and replacing the learned codebook by fixed scalar quantization (FSQ), which avoids the collapse mechanism entirely.

### A worked investigation: a VAE with sharp reconstructions and poor samples

A candidate's VAE reconstructs test images well, but samples from the prior are incoherent. The interviewer asks why both can be true. Good reconstructions mean the decoder can map encoder outputs to images; poor samples mean that prior draws land where the decoder has not learned to produce images. This happens when the aggregate posterior $q(z)=\mathbb E_x[q(z\mid x)]$ does not match the prior: the encodings occupy a small or irregular region, and much of the prior's mass lies in "holes". The KL term per example penalizes each $q(z\mid x)$, not the mismatch of the aggregate, so a small $\beta$ or a weak KL weight produces exactly this symptom.

A diagnosis plan: plot or summarize the aggregate posterior against the prior (for example, compare the covariance of encoder means with the identity), decode interpolations between encodings and samples from the fitted aggregate distribution to see whether the holes explain the failures, and measure the KL per dimension. Interventions include increasing $\beta$ toward 1, learning a richer prior (a mixture or an autoregressive prior over latents, as in VQ-VAE with a PixelCNN or Transformer prior), or fitting a second-stage density model to the encodings. The decision criterion should be sample quality and held-out likelihood together, since either alone can be optimized at the expense of the other.

### Executable VAE checks

```python
# VAE derivation checks: exact ELBO, mean-field gap, estimator variance, IWAE monotonicity.
def vae_derivation_checks():
    import numpy as np
    from scipy.optimize import minimize
    w, sig, x = 2., 1., 1.5
    log_ev = -0.5 * np.log(2 * np.pi * (w**2 + sig**2)) - x**2 / (2 * (w**2 + sig**2))
    def elbo(m, s2):
        rec = -0.5 * np.log(2 * np.pi * sig**2) - ((x - w * m)**2 + w**2 * s2) / (2 * sig**2)
        return rec - 0.5 * (m * m + s2 - 1 - np.log(s2))
    post_m, post_v = w * x / (w**2 + sig**2), sig**2 / (w**2 + sig**2)
    assert np.isclose(elbo(post_m, post_v), log_ev) and np.isclose(log_ev, -1.948, atol=1e-3)
    m, s2 = .2, .5
    kl = 0.5 * (np.log(post_v / s2) + (s2 + (m - post_m)**2) / post_v - 1)
    assert np.isclose(log_ev - elbo(m, s2), kl)
    rho = .9; Lam = np.linalg.inv(np.array([[1, rho], [rho, 1]]))
    gap = 0.5 * (np.log(np.diag(Lam)).sum() - np.log(np.linalg.det(Lam)))
    assert np.isclose(gap, -0.5 * np.log(1 - rho**2))
    def kl_mf(logv):                                            # KL(q || p) for zero-mean factorized q
        v = np.exp(logv); Sq = np.diag(v)
        return 0.5 * (np.trace(Lam @ Sq) - 2 + np.log(np.linalg.det(np.linalg.inv(Lam))) - np.log(v).sum())
    assert np.isclose(minimize(kl_mf, np.zeros(2)).fun, gap, atol=1e-6)
    assert np.isclose(3 * 5, 15)                                # E[z^6] = 15 for a standard normal
    rng = np.random.default_rng(0)
    eps = rng.normal(size=1_000_000)
    assert abs(np.var(2 * eps) - 4) < .05 and abs(np.var(eps**3) - 15) < .5
    def iwae(K, n=40000):
        z = rng.normal(size=(n, K))                             # q = N(0, 1), the prior
        logw = -0.5 * np.log(2 * np.pi * sig**2) - (x - w * z)**2 / (2 * sig**2)
        mx = logw.max(1, keepdims=True)
        return np.mean(mx[:, 0] + np.log(np.exp(logw - mx).mean(1)))
    bounds = [iwae(K) for K in (1, 10, 100)]
    assert bounds[0] < bounds[1] < bounds[2] < log_ev
    print('VAE: log evidence', log_ev, 'mean-field gap', gap, 'IWAE bounds', bounds)
vae_derivation_checks()
```

The ELBO, KL and mean-field results are exact; the estimator-variance and IWAE checks are seeded Monte Carlo estimates whose ordering is many standard errors apart.

## Theory in depth: divergences, collapse, estimators, hierarchies, tokenizers and evaluation

The sections above define the objects; this part derives the results an expert interviewer uses to test whether a candidate understands why the objects behave as they do. It covers which divergence each family of models minimises and what that implies for mode coverage, the exact solution of a linear VAE (which explains posterior collapse and gives the rate–distortion curve in closed form), the gaps of amortised inference and the variance of gradient estimators, hierarchical VAEs, discrete tokenizers as vector quantisers, and the estimators used to evaluate generative models. Each claim that can be tested on a CPU is followed by a laboratory, and every number quoted is printed by it.

### What each family minimises

Maximum likelihood minimises the forward KL divergence. For data drawn from $p_{\text{data}}$,

```math
\mathbb E_{p_{\text{data}}}[-\log p_\theta(x)]=H(p_{\text{data}})+\mathrm{KL}(p_{\text{data}}\Vert p_\theta),
```

and the entropy does not depend on $\theta$. Autoregressive models and flows minimise this exactly; VAEs minimise an upper bound on it; diffusion models minimise a bound that, as shown below and in Chapter 24, is a weighted integral of score errors. GANs minimise other divergences: the Jensen–Shannon divergence at the optimal discriminator of the minimax game, an $f$-divergence in the $f$-GAN family, the Wasserstein-1 distance in the WGAN, and with the non-saturating generator loss a combination that contains the reverse KL $\mathrm{KL}(p_\theta\Vert p_{\text{data}})$ (Chapter 23 derives each).

The direction of a KL divergence decides what a model of limited capacity sacrifices. Fit a single Gaussian $q=\mathcal N(m,s^2)$ to a target $p$. Under the forward KL, only the cross-entropy term depends on $q$,

```math
\mathrm{KL}(p\Vert q)=-H(p)+\tfrac12\log(2\pi s^2)+\frac{\mathbb E_p[(x-m)^2]}{2s^2},
```

and setting the derivatives to zero gives $m=\mathbb E_p[x]$ and $`s^2=\mathrm{Var}_p(x)`$: the forward KL matches moments. Because the expectation is under $p$, any region where $p$ has mass and $q$ has almost none is penalised without bound, so the fit must cover every mode, and when one Gaussian cannot cover two separated modes it puts mass between them. The reverse KL, $\mathrm{KL}(q\Vert p)=\mathbb E_q[\log q-\log p]$, averages under $q$; it is unbounded where $q$ has mass and $p$ has none, and indifferent to regions of $p$ that $q$ ignores, so the fit locks onto one mode. For a mixture $p=\frac12\mathcal N(-2,0.5^2)+\frac12\mathcal N(2,0.5^2)$, the forward fit is $\mathcal N(0,4.25)$ (variance $0.25$ within components plus $4$ between them), and a reverse fit that sits on one component has $p\approx q/2$ wherever $q$ has mass, hence $\mathrm{KL}(q\Vert p)\approx\log2$.

The Jensen–Shannon divergence is symmetric and bounded by $\log2$, so neither argument applies, and the textbook statement that "GANs drop modes because of the divergence they minimise" needs care. In the laboratory the global JS minimiser on this mixture is the broad, covering fit (JS 0.201), close to the forward-KL fit, but there is also a local minimum on a single mode (JS 0.216) where a gradient method started off-centre stops. Mode dropping in GANs is better explained by the non-saturating loss, whose divergence contains the reverse KL, and by the game dynamics (Chapter 23), than by the minimiser of JS.

**The Fisher divergence and the bridge to diffusion.** Score matching minimises the Fisher divergence $F(p\Vert q)=\frac12\mathbb E_p\Vert\nabla\log p-\nabla\log q\Vert^2$, which does not involve the normalising constant of $q$ (Chapter 24). Its link to the KL divergence is an identity worth deriving. Let $p_t$ and $q_t$ be $p$ and $q$ convolved with $\mathcal N(0,tI)$, so both satisfy the heat equation $\partial_tp_t=\frac12\Delta p_t$. Differentiating under the integral and integrating by parts, with boundary terms assumed to vanish,

```math
\frac{d}{dt}\mathrm{KL}(p_t\Vert q_t)=\int\tfrac12\Delta p_t\log\frac{p_t}{q_t}-\int\frac{p_t}{q_t}\tfrac12\Delta q_t
=-\tfrac12\int p_t\thinspace\nabla\log\frac{p_t}{q_t}\cdot\big(\nabla\log p_t-\nabla\log q_t\big)=-F(p_t\Vert q_t).
```

Under mild moment conditions both distributions approach the same increasingly wide Gaussian, so $\mathrm{KL}(p_t\Vert q_t)\to0$ as $t\to\infty$, and integrating gives $\mathrm{KL}(p\Vert q)=\int_0^\infty F(p_t\Vert q_t)\thinspace dt$. Matching scores at every noise level, with the right weighting, is therefore maximum likelihood; this is the reason a diffusion model trained by denoising score matching across noise levels has a likelihood bound (Chapter 24 derives the discrete-time and continuous-time versions).

| Family | What training minimises | Consequence |
|---|---|---|
| Autoregressive, flow | $\mathrm{KL}(p_{\text{data}}\Vert p_\theta)$ exactly | Mass covering; exact likelihood |
| VAE | Upper bound on the forward KL (gap = posterior KL) | Covering, plus blur from the decoder likelihood |
| GAN (minimax / non-saturating / WGAN / $f$-GAN) | JS / $\mathrm{KL}(p_\theta\Vert p_{\text{data}})-2\mathrm{JS}$ / $W_1$ / $D_f$ | Sharp samples; non-saturating loss is mode seeking |
| Score-based EBM | Fisher divergence | No normaliser needed; blind to the relative mass of separated modes |
| Diffusion | Weighted integral of Fisher divergences across noise levels (a KL bound for the ELBO weighting) | Covering at the likelihood weighting; other weightings trade likelihood for sample quality |
| NCE | Logistic loss of data against noise | Density ratio; quality depends on the noise distribution |

The Fisher divergence's blindness deserves a sentence: for two well-separated modes, the score inside each mode does not depend on the mixture weights, so a model with the right shapes and the wrong weights has a near-zero Fisher divergence. Annealing over noise levels fixes this because at large noise the modes overlap and their weights affect the score.

```python
# Divergences: fitting one Gaussian to a two-component mixture by forward KL, reverse KL and Jensen-Shannon.
def divergence_fits():
    import numpy as np
    from scipy.optimize import minimize
    from scipy.stats import norm
    xg = np.linspace(-12, 12, 24001); dx = xg[1] - xg[0]
    p = 0.5 * norm.pdf(xg, -2, 0.5) + 0.5 * norm.pdf(xg, 2, 0.5)          # modes at -2 and +2, std 0.5
    def q_of(th): return norm.pdf(xg, th[0], np.exp(th[1]))
    def kl(a, b): m = a > 1e-300; return np.sum(a[m] * (np.log(a[m]) - np.log(np.maximum(b[m], 1e-300)))) * dx
    def js(a, b): mix = 0.5 * (a + b); return 0.5 * kl(a, mix) + 0.5 * kl(b, mix)
    opts = dict(method='Nelder-Mead', options={'xatol': 1e-8, 'fatol': 1e-12})
    fits = {'forward KL(p||q)': minimize(lambda th: kl(p, q_of(th)), [0.3, 0.0], **opts).x,
            'reverse KL(q||p)': minimize(lambda th: kl(q_of(th), p), [0.3, 0.0], **opts).x,
            'JS, start (0.3, 1)': minimize(lambda th: js(p, q_of(th)), [0.3, 0.0], **opts).x,
            'JS, start (0, 1.5)': minimize(lambda th: js(p, q_of(th)), [0.0, np.log(1.5)], **opts).x}
    for name, th in fits.items():
        q = q_of(th)
        print(f"{name:19s}: mean {th[0]:+.3f}, std {np.exp(th[1]):.3f}, q-mass in the gap |x|<1 {np.sum(q[np.abs(xg) < 1]) * dx:.3f}, "
              f"forward KL {kl(p, q):.3f}, reverse KL {kl(q, p):.3f}, JS {js(p, q):.3f}")
    print(f"p-mass in the gap |x|<1: {np.sum(p[np.abs(xg) < 1]) * dx:.3f}")
    th_f = fits['forward KL(p||q)']
    assert abs(th_f[0]) < 1e-3 and abs(np.exp(th_f[1]) - np.sqrt(4.25)) < 1e-3    # moment matching: variance 0.25 + 4
    assert abs(abs(fits['reverse KL(q||p)'][0]) - 2) < 0.01 and abs(kl(q_of(fits['reverse KL(q||p)']), p) - np.log(2)) < 1e-3
    assert js(p, q_of(fits['JS, start (0, 1.5)'])) < js(p, q_of(fits['JS, start (0.3, 1)']))
divergence_fits()
```

### The linear VAE solved: posterior collapse as an optimum, and the rate–distortion curve

The clearest theory of posterior collapse comes from a VAE simple enough to solve (Lucas et al., 2019). Let the data be $x\sim\mathcal N(0,\Sigma)$ with eigenvalues $\lambda_1\ge\dots\ge\lambda_d$, the decoder $p(x\mid z)=\mathcal N(Wz,\sigma^2I)$ with fixed $\sigma^2$, the prior $\mathcal N(0,I)$, and the encoder $q(z\mid x)=\mathcal N(Vx,\mathrm{diag}(s^2))$. Weight the KL term by $\beta$. In the basis of the principal directions the objective separates, and Lucas et al. show the global optimum has this aligned form, so it suffices to solve one direction with data variance $\lambda$, decoder weight $w$, encoder weight $v$ and posterior variance $s^2$. Averaging over $x$ and the encoder noise,

```math
-\mathcal L_\beta=\frac{\lambda(1-wv)^2+w^2s^2}{2\sigma^2}+\frac\beta2\big(v^2\lambda+s^2-\log s^2-1\big)+\text{const}.
```

Setting the derivative with respect to $s^2$ to zero gives $s^2=\beta\sigma^2/(w^2+\beta\sigma^2)$, and with respect to $v$ gives $v=w/(w^2+\beta\sigma^2)$. Write $c=\beta\sigma^2$ and $u=w^2+c$, so that $1-wv=c/u$. Substituting and using $\beta/2=c/(2\sigma^2)$, every term collapses into

```math
-\mathcal L_\beta=\frac{c}{2\sigma^2}\Big(\frac\lambda u+\log u-\log c\Big)+\text{const},\qquad u\ge c.
```

The function $\lambda/u+\log u$ has its minimum at $u=\lambda$. If $\lambda>c$ that point is feasible and $w^2=\lambda-\beta\sigma^2$; if $\lambda\le c$ the constrained minimum is at $u=c$, which means $w=0$: the decoder ignores this latent dimension, $v=0$, and $s^2=1$, so the posterior equals the prior. Therefore

```math
w_i^2=\big(\lambda_i-\beta\sigma^2\big)^+,\qquad s_i^2=\min\Big(1,\frac{\beta\sigma^2}{\lambda_i}\Big).
```

**Posterior collapse is the optimum, not a failure of optimisation**, for every direction whose data variance is below $\beta\sigma^2$: encoding that direction costs more rate than the reconstruction gain is worth under the assumed noise level. Raising $\beta$ or the decoder variance switches off more directions; the cure for collapse that comes from this mechanism is a smaller $\beta\sigma^2$ (a smaller fixed noise level, or a learned one). Lucas et al. also prove that in the linear case the ELBO adds no spurious local maxima to those of the marginal likelihood, and report that the noise level predicts collapse in deep Gaussian VAEs as well. Collapse can also arise from optimisation: He et al. (2019) show that early in training the encoder lags behind the decoder's moving posterior, so the decoder learns to ignore an uninformative latent before the encoder catches up, and that updating the encoder to convergence before each decoder step ("aggressive" inference-network training) avoids it. With a powerful autoregressive decoder, the third mechanism of the earlier section applies: the decoder needs no latent at all.

**The rate and the distortion in closed form.** At the optimum, the rate (the KL term) and the expected squared reconstruction error of an active direction are

```math
R_i=\tfrac12\big(v^2\lambda+s^2-\log s^2-1\big)=\tfrac12\log\frac{\lambda_i}{\beta\sigma^2},\qquad
\mathbb E(x_i-wz_i)^2=\lambda(1-wv)^2+w^2s^2=\beta\sigma^2,
```

while a collapsed direction has rate 0 and error $\lambda_i$. Summing, $R=\sum_i\frac12\log^+(\lambda_i/\theta)$ and $D_{\mathrm{MSE}}=\sum_i\min(\lambda_i,\theta)$ with $\theta=\beta\sigma^2$. This is the reverse water-filling solution of Shannon's rate–distortion function for a Gaussian source under squared error (Cover and Thomas, Theorem 10.3.3), with the water level set by $\beta\sigma^2$: the linear $\beta$-VAE traces the optimal rate–distortion curve exactly as $\beta$ varies. The rate here also equals the mutual information $I(x;z)$, because the aggregate posterior has variance $v^2\lambda+s^2=(\lambda-c)/\lambda+c/\lambda=1$ and therefore equals the prior, so the second term of the decomposition below vanishes.

### Rate, distortion and the prior

**ELBO surgery, derived.** Average the KL term over the data and write $q(z)=\mathbb E_{p_{\text{data}}}[q(z\mid x)]$. Inserting $q(z)$ inside the logarithm,

```math
\mathbb E_x\mathrm{KL}\big(q(z\mid x)\Vert p(z)\big)=\mathbb E_x\mathbb E_{q(z\mid x)}\Big[\log\frac{q(z\mid x)}{q(z)}+\log\frac{q(z)}{p(z)}\Big]=I_q(x;z)+\mathrm{KL}\big(q(z)\Vert p(z)\big),
```

the decomposition stated earlier (Hoffman and Johnson, 2016). For a factorised prior the second term splits further into the total correlation $\mathrm{KL}(q(z)\Vert\prod_jq(z_j))$ and the per-dimension terms $\sum_j\mathrm{KL}(q(z_j)\Vert p(z_j))$; β-TCVAE (Chen et al., 2018) puts a separate weight on the total correlation to encourage independent latents, which is a modelling choice and does not escape the non-identifiability result of Locatello et al.

**The bound $H-D\le R$.** Define the distortion $D=\mathbb E_x\mathbb E_q[-\log p(x\mid z)]$ in nats and the rate $R=\mathbb E_x\mathrm{KL}(q(z\mid x)\Vert p(z))$. The negative ELBO is $D+R$, and it upper-bounds the cross-entropy, which is at least the data entropy $H$:

```math
D+R\ \ge\ \mathbb E_{p_{\text{data}}}[-\log p_\theta(x)]=H+\mathrm{KL}(p_{\text{data}}\Vert p_\theta)\ \ge\ H .
```

So $H-D\le R$ (Alemi et al., 2018): reconstructing to distortion $D$ requires at least $H-D$ nats of rate. All points on a line $D+R=\text{const}$ have the same ELBO but very different representations, from an autoencoder with high rate and low distortion to a model that ignores the latent ($R=0$, $D\approx H$, possible when the decoder is powerful). The ELBO alone cannot distinguish them, which is why reporting $R$ and $D$ separately is informative and why the $\beta$-VAE is best read as choosing a point on the curve. In the laboratory, at $\beta=1$ the ELBO exceeds the data entropy by exactly the KL divergence between the data and a model whose decoder variance is fixed at 0.5 on the two collapsed directions (0.460 nats); a learned $\sigma^2$ would remove that misfit.

**The optimal prior is the aggregate posterior.** For a fixed encoder, the prior enters the ELBO only through $\mathbb E_x\mathbb E_{q(z\mid x)}[\log p(z)]=\mathbb E_{q(z)}[\log p(z)]=-H(q(z))-\mathrm{KL}(q(z)\Vert p(z))$, which is maximised by $p(z)=q(z)$. With that prior the KL term equals the mutual information, the smallest rate compatible with the encoder, and the "holes" between the aggregate posterior and the prior disappear. The VampPrior (Tomczak and Welling, 2017) approximates the aggregate posterior by a mixture $\frac1K\sum_kq(z\mid u_k)$ over learned pseudo-inputs $u_k$; learned autoregressive or diffusion priors over the latent, and the two-stage VAE of Dai and Wipf (2019), which fits a second VAE to the first one's codes, are the same remedy with more capacity. Dai and Wipf analyse data on a low-dimensional manifold: with a learned decoder variance, the optimum drives $\sigma\to0$, uses as many informative latent dimensions as the manifold has, and leaves the aggregate posterior mismatched with the prior, which is why a second stage is needed for good samples.

```python
# Linear VAE: posterior collapse below the threshold beta*sigma^2, and the reverse water-filling rate-distortion curve.
def linear_vae_collapse():
    import numpy as np, torch
    g = torch.Generator().manual_seed(2201)
    lam = torch.tensor([4.0, 2.0, 1.0, 0.6, 0.3, 0.1], dtype=torch.float64)    # data covariance eigenvalues
    d = len(lam); sig2 = 0.5
    U = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))[0]
    Sigma = U @ torch.diag(lam) @ U.T                                          # x ~ N(0, Sigma), rotated
    def terms(W, V, logs2):                                                    # exact expectations over x and eps
        A = torch.eye(d, dtype=torch.float64) - W @ V
        mse = torch.trace(A @ Sigma @ A.T) + ((W ** 2).sum(0) * logs2.exp()).sum()
        rate = 0.5 * (torch.diag(V @ Sigma @ V.T) + logs2.exp() - logs2 - 1).sum()
        return mse, rate
    for beta in (1.0, 2.5):
        W = (0.01 * torch.randn(d, d, generator=g, dtype=torch.float64)).requires_grad_()
        V = (0.01 * torch.randn(d, d, generator=g, dtype=torch.float64)).requires_grad_()
        logs2 = torch.zeros(d, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([W, V, logs2], lr=0.02)
        for step in range(8000):
            mse, rate = terms(W, V, logs2)
            loss = mse / (2 * sig2) + beta * rate                               # negative beta-ELBO up to a constant
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            mse, rate = terms(W, V, logs2)
            col = torch.linalg.svdvals(W) ** 2
            c = beta * sig2
            pred_col = torch.clamp(lam - c, min=0)
            pred_mse, pred_rate = torch.minimum(lam, torch.tensor(c)).sum(), 0.5 * torch.log(torch.clamp(lam / c, min=1)).sum()
            print(f"beta={beta}: threshold beta*sigma^2={c:.2f}; squared singular values of W "
                  f"{np.round(col.numpy(), 3).tolist()} (predicted {np.round(pred_col.numpy(), 3).tolist()})")
            print(f"   expected squared error {mse.item():.4f} (water-filling {pred_mse.item():.4f}), "
                  f"rate {rate.item():.4f} nats (predicted {pred_rate.item():.4f}), active dimensions {(col > 1e-3).sum().item()}")
            assert torch.allclose(torch.sort(col, descending=True).values, pred_col, atol=2e-3)
            assert abs(mse.item() - pred_mse.item()) < 2e-3 and abs(rate.item() - pred_rate.item()) < 2e-3
    # The beta-ELBO bound H - D <= R (Alemi et al.) on the exact curve, per unit of data entropy.
    H = 0.5 * torch.log(2 * np.pi * np.e * lam).sum()
    for beta in (0.25, 0.5, 1.0, 2.0, 4.0):
        c = beta * sig2; R = 0.5 * torch.log(torch.clamp(lam / c, min=1)).sum()
        mse = torch.minimum(lam, torch.tensor(c)).sum()
        D = 0.5 * d * np.log(2 * np.pi * sig2) + mse / (2 * sig2)               # -E log p(x|z) in nats
        print(f"beta={beta:4}: rate {R.item():6.3f}, distortion {D.item():6.3f}, H - D = {(H - D).item():6.3f}, "
              f"negative ELBO - H = {(D + R - H).item():.3f}")
        assert (H - D).item() <= R.item() + 1e-9
    kl_fixed = 0.5 * sum(l / sig2 - 1 - np.log(l / sig2) for l in lam.tolist() if l < sig2)
    print(f"KL(data || model) from the collapsed directions with sigma^2 fixed at {sig2}: {kl_fixed:.3f} nats")
linear_vae_collapse()
```

The laboratory trains the unrestricted linear VAE (full matrices $W$ and $V$, six latent dimensions, a random rotation of the data) by gradient descent on the exact expected objective. With eigenvalues $(4,2,1,0.6,0.3,0.1)$ and $\sigma^2=0.5$, the squared singular values of $W$ converge to $(3.5,1.5,0.5,0.1,0,0)$ at $\beta=1$ and $(2.75,0.75,0,0,0,0)$ at $\beta=2.5$, matching $(\lambda_i-\beta\sigma^2)^+$: four and two active dimensions. The expected squared error and the rate match the water-filling values (2.400 and 2.171 nats at $\beta=1$; 4.500 and 0.817 nats at $\beta=2.5$), and along the curve $H-D\le R$ holds at every $\beta$, with the gap between the ordinary negative ELBO and the entropy smallest at $\beta=1$.

### Inference gaps and gradient estimators

**The two gaps, measured.** The total gap of an amortised encoder splits as

```math
\log p(x)-\mathrm{ELBO}(q_\phi)=\underbrace{\Big[\log p(x)-\max_{q\in\mathcal Q}\mathrm{ELBO}(q)\Big]}_{\text{approximation}}+\underbrace{\Big[\max_{q\in\mathcal Q}\mathrm{ELBO}(q)-\mathrm{ELBO}(q_\phi(\cdot\mid x))\Big]}_{\text{amortisation}},
```

both terms non-negative. The laboratory uses the model $z\sim\mathcal N(0,1)$, $x\mid z\sim\mathcal N(2\tanh z,0.2^2)$, whose posterior is skewed because $\tanh$ saturates, computes $\log p(x)$ by quadrature, finds the best Gaussian for each $x$ by direct optimisation, and fits an encoder whose mean is linear in $x$ and whose spread is constant. Averaged over 200 data points, the approximation gap is 0.042 nats and the amortisation gap 0.285 nats: the restricted encoder, not the Gaussian family, dominates, which is the pattern Cremer et al. (2018) reported for real VAEs. Five gradient steps on each example's $(m,\log s)$, started from the encoder's output (semi-amortised inference, as in Kim et al., 2018), halve the amortisation gap to 0.139 nats.

**Score-function estimators and baselines.** For a discrete latent, the gradient of $\mathbb E_{q_\phi}[f(z)]$ must use $\nabla_\phi\mathbb E_q[f]=\mathbb E_q[f(z)\nabla_\phi\log q_\phi(z)]$. Because $\mathbb E_q[\nabla_\phi\log q_\phi]=\nabla_\phi\int q_\phi=0$, subtracting any constant $b$ from $f$ keeps the estimator unbiased. The variance of coordinate $j$, $\mathbb E[(f-b)^2s_j^2]-g_j^2$ with $s=\nabla_\phi\log q$, is a quadratic in $b$ minimised at

```math
b_j^\ast=\frac{\mathbb E[f(z)\thinspace s_j(z)^2]}{\mathbb E[s_j(z)^2]},
```

a weighted mean of $f$, close to but not equal to $\mathbb E[f]$. Learned baselines, leave-one-out baselines over several samples, and control variates built from a continuous relaxation (REBAR, Tucker et al. 2017; RELAX) are refinements of the same idea.

**The Gumbel-max trick, proved.** Let $G_k$ be independent standard Gumbel variables, with density $e^{-g}e^{-e^{-g}}$ and distribution function $e^{-e^{-g}}$. The probability that index $j$ attains $\max_k(\theta_k+G_k)$ is

```math
\int e^{-g}e^{-e^{-g}}\prod_{k\ne j}e^{-e^{-(g+\theta_j-\theta_k)}}dg=\int_0^\infty\exp\Big(-u\sum_ke^{\theta_k-\theta_j}\Big)du=\frac{e^{\theta_j}}{\sum_ke^{\theta_k}},
```

after the substitution $u=e^{-g}$. Sampling a categorical variable is thus a deterministic function, the argmax, of the logits and parameter-free noise, but the argmax has zero derivative almost everywhere. The Gumbel-softmax (concrete) relaxation $y=\mathrm{softmax}((\theta+G)/\tau)$ is differentiable; its gradient is that of a different objective, $\mathbb E[f(y)]$ on the simplex, so it is biased for $\mathbb E[f(\text{one-hot})]$. The bias vanishes as $\tau\to0$, while the variance grows, because the softmax approaches a step whose slope near the boundary scales like $1/\tau$. The straight-through variant uses the one-hot sample in the forward pass and the relaxed gradient in the backward pass, and is biased at every temperature.

**Why tighter bounds starve the encoder.** For the importance-weighted bound, write $w_k=p(x,z_k)/q(z_k\mid x)$ with mean $\mu=p(x)$ and variance $\nu$. A second-order expansion of the logarithm around $\mu$ (the delta method) gives

```math
\mathcal L_K=\mathbb E\log\frac1K\sum_kw_k\approx\log p(x)-\frac{\nu}{2K\mu^2}.
```

The encoder parameters $\phi$ enter only through $\nu$, so the true encoder gradient is $-\nabla_\phi\nu/(2K\mu^2)=O(1/K)$, whereas the standard deviation of its Monte Carlo estimate falls only like $1/\sqrt K$: the signal-to-noise ratio of the encoder gradient decays like $1/\sqrt K$. The decoder gradient tends to $\nabla_\theta\log p(x)$, which is $O(1)$, with the same $1/\sqrt K$ noise, so its ratio grows like $\sqrt K$ (Rainforth et al., 2018, who prove the rates $O(\sqrt{M/K})$ and $O(\sqrt{MK})$ with $M$ averaged bound estimates). The doubly reparameterised estimator (DReG; Tucker et al., 2018) removes the offending term. The per-sample gradient $\nabla_\phi\log w_k$ contains a pathwise part $\frac{\partial\log w_k}{\partial z_k}\frac{\partial z_k}{\partial\phi}$ and a score part $-\nabla_\phi\log q_\phi(z_k)$; reparameterising the score part's expectation a second time converts it into a pathwise term, and the total becomes

```math
\nabla_\phi\mathcal L_K=\mathbb E\Big[\sum_k\tilde w_k^2\thinspace\frac{\partial\log w_k}{\partial z_k}\frac{\partial z_k}{\partial\phi}\Big],\qquad\tilde w_k=\frac{w_k}{\sum_jw_j},
```

whose signal-to-noise ratio grows with $K$.

```python
# Inference gaps, gradient estimators for discrete latents, and the signal-to-noise ratio of IWAE gradients.
def inference_and_estimators():
    import numpy as np, torch
    from scipy.optimize import minimize
    rng = np.random.default_rng(2203)
    # 1. Approximation and amortization gaps: z ~ N(0,1), x | z ~ N(2 tanh z, 0.2^2); the posterior is skewed.
    sx = 0.2; f = lambda z: 2 * np.tanh(z)
    def log_joint(x, z): return -0.5 * z ** 2 - 0.5 * np.log(2 * np.pi) - 0.5 * ((x - f(z)) / sx) ** 2 - np.log(sx * np.sqrt(2 * np.pi))
    zg = np.linspace(-8, 8, 16001); dz = zg[1] - zg[0]
    t_gh, w_gh = np.polynomial.hermite.hermgauss(80)
    def elbo(x, m, logs):                                     # Gauss-Hermite expectation over q = N(m, s^2)
        s = np.exp(logs); z = m + np.sqrt(2) * s * t_gh
        return (w_gh * log_joint(x, z)).sum() / np.sqrt(np.pi) + logs + 0.5 * np.log(2 * np.pi * np.e)
    xs = f(rng.normal(size=200)) + sx * rng.normal(size=200)  # data drawn from the model
    logpx = np.array([np.log(np.exp(log_joint(x, zg)).sum() * dz) for x in xs])
    best = np.array([-minimize(lambda th: -elbo(x, *th), [np.arctanh(np.clip(x / 2, -.95, .95)), -1.0]).fun for x in xs])
    def enc(a, x): return a[0] + a[1] * x, a[2]                                         # linear mean, constant spread
    amort_obj = lambda a: -np.mean([elbo(x, *enc(a, x)) for x in xs])
    a_opt = minimize(amort_obj, [0, 0.5, -1.5], method='Nelder-Mead', options={'maxiter': 6000, 'xatol': 1e-6, 'fatol': 1e-9}).x
    amort = np.array([elbo(x, *enc(a_opt, x)) for x in xs])
    semi = []                                                 # semi-amortized: 5 gradient steps per example from the encoder output
    for x in xs:
        th = np.array(enc(a_opt, x), dtype=float)
        for _ in range(5):
            gr = np.array([(elbo(x, th[0] + 1e-5, th[1]) - elbo(x, th[0] - 1e-5, th[1])) / 2e-5,
                           (elbo(x, th[0], th[1] + 1e-5) - elbo(x, th[0], th[1] - 1e-5)) / 2e-5])
            th = th + 0.02 * gr
        semi.append(elbo(x, *th))
    semi = np.array(semi)
    print(f"mean log p(x) {logpx.mean():.4f}; approximation gap {np.mean(logpx - best):.4f} nats; "
          f"amortization gap {np.mean(best - amort):.4f}; after 5 refinement steps {np.mean(best - semi):.4f}")
    assert np.all(best <= logpx + 1e-6) and np.mean(best - amort) > 0 and np.mean(best - semi) < np.mean(best - amort)

    # 2. Gradient estimators for a categorical latent: unbiased but noisy versus biased but quiet.
    g = torch.Generator().manual_seed(2204)
    theta = torch.tensor([0.5, -0.3, 0.2, 0.0], dtype=torch.float64); cvec = torch.tensor([0.0, 0.3, 0.7, 1.0], dtype=torch.float64)
    fy = lambda y: (y @ cvec - 0.6) ** 2
    p = torch.softmax(theta, 0); fk = fy(torch.eye(4, dtype=torch.float64))
    exact = p * (fk - p @ fk)
    M = 200_000
    k = torch.multinomial(p.expand(M, 4), 1, replacement=True, generator=g)[:, 0]
    score = torch.nn.functional.one_hot(k, 4).double() - p
    b_opt = ((fk[k][:, None] * score ** 2).mean(0) / (score ** 2).mean(0))      # optimal per-coordinate constant baseline
    ests = {'score function': fk[k][:, None] * score,
            'score function, mean baseline': (fk[k] - p @ fk)[:, None] * score,
            'score function, optimal baseline': (fk[k][:, None] - b_opt) * score}
    gum = -torch.log(-torch.log(torch.rand(M, 4, generator=g, dtype=torch.float64)))
    def per_sample_grad(fn):                                  # one copy of theta per sample gives per-sample gradients
        T = theta.expand(M, 4).clone().requires_grad_(); fn(T).sum().backward(); return T.grad
    for tau in (1.0, 0.5, 0.1):
        ests[f'Gumbel-softmax tau={tau}'] = per_sample_grad(lambda T: fy(torch.softmax((T + gum) / tau, -1)))
    def straight_through(T):                                  # forward: one-hot sample; backward: softmax at tau = 1
        soft = torch.softmax(T + gum, -1); hard = torch.nn.functional.one_hot(soft.argmax(-1), 4).double()
        return fy(hard - soft.detach() + soft)
    ests['straight-through (tau=1)'] = per_sample_grad(straight_through)
    for name, e in ests.items():
        bias = (e.mean(0) - exact).norm() / exact.norm(); var = e.var(0).sum() / exact.norm() ** 2
        print(f"{name:34s}: relative bias {bias:.3f}, relative variance per sample {var:8.2f}")
    assert (ests['score function, optimal baseline'].var(0).sum() < ests['score function'].var(0).sum())

    # 3. IWAE: encoder-gradient SNR falls like 1/sqrt(K), decoder SNR grows like sqrt(K); DReG repairs the encoder.
    gi = torch.Generator().manual_seed(2205)
    x, mu, m, s = 1.0, 0.0, 0.6, (2 / 3) ** 0.5                  # true posterior N(0.5, 0.5); encoder N(0.6, 2/3)
    snrs = []
    for K in (1, 4, 16, 64):
        z = m + s * torch.randn(100_000, K, generator=gi, dtype=torch.float64)
        logw = -0.5 * (z - mu) ** 2 - 0.5 * (x - z) ** 2 + 0.5 * ((z - m) / s) ** 2
        wt = torch.softmax(logw, -1)
        g_dec = (wt * (z - mu)).sum(-1)                           # d/d mu
        g_enc = (wt * (-(z - mu) + (x - z))).sum(-1)              # d/d encoder mean, reparameterized
        g_dreg = (wt ** 2 * (-(z - mu) + (x - z) + (z - m) / s ** 2)).sum(-1)
        snr = lambda v: (v.mean().abs() / v.std()).item()
        snrs.append((snr(g_dec), snr(g_enc), snr(g_dreg)))
        print(f"K={K:3d}: SNR decoder {snr(g_dec):7.3f}, encoder (reparameterized) {snr(g_enc):6.3f}, encoder (DReG) {snr(g_dreg):6.3f}")
    s0, s3 = snrs[0], snrs[-1]                                    # K grows 64-fold: sqrt(64) = 8
    assert 5 < s3[0] / s0[0] < 11 and 5 < s0[1] / s3[1] < 14 and 5 < s3[2] / s0[2] < 11
inference_and_estimators()
```

In the categorical laboratory ($K=4$ categories, a quadratic $f$, 200,000 single-sample estimates), the plain score-function estimator has a variance of 3.95 times the squared norm of the true gradient, a mean baseline reduces it to 1.10 and the optimal per-coordinate baseline to 0.39, all unbiased. The Gumbel-softmax estimator has relative bias 0.570, 0.326 and 0.058 at $\tau=1$, 0.5 and 0.1, with relative variance rising from 0.59 to 2.33 and 20.09; straight-through has bias 0.429 and variance 3.59, so on this problem it is both biased and as noisy as the unbiased estimator without a baseline. In the IWAE laboratory (Rainforth et al.'s conjugate Gaussian model, a deliberately mismatched encoder, 100,000 repetitions per $K$), multiplying $K$ by 64 multiplies the decoder's signal-to-noise ratio by 8.3 (0.741 to 6.139), divides the reparameterised encoder's by 10 (0.129 to 0.013), and multiplies DReG's by 6.7 (0.496 to 3.333).

### Hierarchical VAEs

A single Gaussian latent layer limits both the prior and the posterior. A hierarchical VAE with top-down generation, $p(z_L)\prod_{l< L}p(z_l\mid z_{>l})\thinspace p(x\mid z_1)$, uses an inference model that follows the same order, $q(z_L\mid x)\prod_{l< L}q(z_l\mid z_{>l},x)$, and shares the top-down network between the two (ladder VAEs, NVAE, VDVAE). The ELBO then splits by layer:

```math
\mathrm{ELBO}=\mathbb E_q[\log p(x\mid z_1)]-\sum_{l=1}^L\mathbb E_{q(z_{>l}\mid x)}\Big[\mathrm{KL}\big(q(z_l\mid z_{>l},x)\Vert p(z_l\mid z_{>l})\big)\Big],
```

each term a closed-form Gaussian KL given a sample of the layers above, so the rate is visible per layer and collapse of individual layers can be monitored. Depth helps for a reason Child (2020) makes precise: a VAE with enough stochastic layers can represent an autoregressive model (one latent layer per variable in a chosen order), so a sufficiently deep VAE is at least as expressive as the autoregressive models it historically trailed. VDVAE reports higher likelihoods than PixelCNN on natural-image benchmarks with samples generated thousands of times faster; NVAE reports 2.91 bits per dimension on CIFAR-10.

Very deep hierarchies are hard to train, and the stabilisers are worth knowing as mechanisms. NVAE parameterises each posterior relative to its prior, $q=\mathcal N(\mu_p+\Delta\mu,\ (\sigma_p\Delta\sigma)^2)$, so that the KL term depends only on the relative quantities: per dimension,

```math
\mathrm{KL}\big(\mathcal N(\mu_p+\Delta\mu,\sigma_p^2\Delta\sigma^2)\Vert\mathcal N(\mu_p,\sigma_p^2)\big)=\tfrac12\Big(\frac{\Delta\mu^2}{\sigma_p^2}+\Delta\sigma^2-\log\Delta\sigma^2-1\Big),
```

which is easy to keep small when the prior shifts during training. NVAE also bounds the Lipschitz constants of the encoder layers with spectral regularisation, and VDVAE skips updates whose gradient norm exceeds a threshold, because rare large KL spikes otherwise destabilise training. A diffusion model is the limiting case of this design with a fixed, unlearned encoder and very many layers (Chapter 24), which removes the amortisation gap and posterior collapse by construction at the cost of many sampling steps.

### Discrete tokenizers as vector quantisers

**VQ is online k-means.** With the decoder held fixed, the codebook terms of the VQ-VAE loss minimise the expected quantisation error $\mathbb E\Vert z_e-e_{k(z_e)}\Vert^2$, the classical vector-quantiser design problem. Its optimality conditions (Lloyd's conditions) are the nearest-neighbour partition, which the argmin implements, and the centroid condition $e_k=\mathbb E[z_e\mid k(z_e)=k]$. The exponential-moving-average codebook update, $N_k\leftarrow\gamma N_k+(1-\gamma)n_k$, $S_k\leftarrow\gamma S_k+(1-\gamma)\sum_{i:k_i=k}z_{e,i}$, $e_k=S_k/N_k$, is a running estimate of each cell's mean: a stochastic version of Lloyd's centroid step.

**Why codes die.** The codebook gradient of $\Vert\mathrm{sg}(z_e)-e_k\Vert^2$ is zero for every code that is not the nearest neighbour of some encoder output, and so is the EMA update. A code that starts outside the region the encoder uses, or is overtaken by its neighbours, never moves again. This is the empty-cell problem of k-means, and its remedies are the k-means remedies: initialise from data (k-means++ or encoder outputs), re-seed codes whose usage falls below a threshold with recent encoder outputs, or update all codes through shared parameters. SimVQ reparameterises the codebook as a learned linear map of a fixed basis so that every gradient step moves every code, and VQGAN-LC initialises 100,000 codes from pretrained features and trains only a projector, reporting over 99 percent utilisation.

**The straight-through gradient is evaluated at the wrong point.** The encoder receives $\partial\mathcal L/\partial z_q$ as if it were $\partial\mathcal L/\partial z_e$. This is the gradient of the decoder loss at the quantised point, and it is a good surrogate only when $\Vert z_e-z_q\Vert$ is small, which is one role of the commitment loss: it keeps the encoder near its codes so that the surrogate is accurate (Huh et al., 2023, who also identify the mismatch between the encoder's output distribution and the codebook as a main cause of instability). The rotation trick (Fifty et al., 2024) instead writes $z_q=\mathrm{sg}(R)\thinspace z_e$, with $R$ the rotation and rescaling that maps $z_e$ onto $e_k$, held constant in the backward pass. The forward value is unchanged, but the encoder now receives $R^\top\partial\mathcal L/\partial z_q$, which encodes the angle between the encoder output and its code; the authors report better reconstruction and utilisation across eleven training set-ups.

**Codebook-free quantisers.** Finite scalar quantisation (FSQ; Mentzer et al., 2023) projects to a few dimensions (typically fewer than ten), bounds each coordinate, for example $f(z_i)=\lfloor L_i/2\rfloor\tanh(z_i)$ for odd $L_i$, and rounds to the nearest integer with a straight-through gradient. The codebook is implicit, the product grid of size $\prod_iL_i$, so levels $(8,5,5,5)$ give 1,000 codes, about 10 bits per token; there are no codebook parameters to die, and the paper reports no codebook collapse and no need for commitment losses, re-seeding or entropy penalties. Lookup-free quantisation (LFQ, in MAGVIT-v2; Yu et al., 2023) takes two levels per dimension, $q_i=\mathrm{sign}(z_i)$, so $d$ dimensions give a $2^d$ vocabulary, and adds an entropy penalty that makes each token's assignment confident while keeping the batch-average code distribution spread, the same two-entropy structure as DINO's centring and sharpening (Chapter 25). Binary spherical quantisation (BSQ; Zhao et al., 2024) first projects to the unit sphere and then binarises, $q=\mathrm{sign}(u)/\sqrt d$, which bounds the quantisation error because every code lies on the same sphere. Residual vector quantisation, used by audio codecs, quantises the residual of each stage with a further codebook (Chapter 159).

**What a tokenizer should optimise is an open question.** A tokenizer serves a generator, and reconstruction quality is not the same as generability. Three 2024–2025 findings, each reported by its authors on ImageNet-scale benchmarks, frame the current state. Increasing the per-token latent dimension improves reconstruction but makes the diffusion model need more capacity and training to reach the same generation quality; aligning the tokenizer's latents with a pretrained vision encoder's features during tokenizer training moves the reconstruction–generation frontier (VA-VAE; Yao et al., 2025, ImageNet 256 FID 1.35). Scaling the tokenizer's encoder gives little benefit, and scaling its decoder improves reconstruction with mixed effects on generation (ViTok; Hansen-Estruch et al., 2025). Replacing the VAE altogether with a frozen representation encoder (DINO, SigLIP or MAE) and a trained decoder gives semantically structured, high-dimensional latents in which a suitably widened diffusion Transformer reaches FID 1.51 without guidance and 1.13 with guidance (representation autoencoders; Zheng et al., 2025). Compression can also go much further than the usual factor of 8 per side: DC-AE reaches spatial compression ratios up to 128 by learning residuals over space-to-channel rearrangements, reporting a 19.1-fold inference speed-up for a 512-pixel diffusion model at better FID. Token count is a separate axis: TiTok represents a 256-pixel image with 32 one-dimensional tokens instead of a $16\times16$ grid. The hypothesis these results suggest, that a latent space is easier to generate in when its geometry reflects semantic similarity, is not yet supported by a theory that predicts generation quality from properties of the latent.

```python
# Vector quantization as online k-means: dead codes under gradient updates, EMA with dead-code reset, Lloyd reference.
def vq_codebook_lab():
    import numpy as np
    rng = np.random.default_rng(2206)
    ang = rng.integers(0, 8, 20000) * np.pi / 4
    X = np.c_[2 * np.cos(ang), 2 * np.sin(ang)] + 0.3 * rng.normal(size=(20000, 2))   # 8 clusters on a circle
    K = 32
    def assign(C, Z): return ((Z[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
    def report(name, C):
        k = assign(C, X); cnt = np.bincount(k, minlength=K); pi = cnt / cnt.sum(); nz = pi[pi > 0]
        mse = ((X - C[k]) ** 2).sum(1).mean()
        print(f"{name:34s}: distortion {mse:.4f}, codes used {int((cnt > 0).sum()):2d}/{K}, perplexity {np.exp(-(nz * np.log(nz)).sum()):5.1f}")
        return mse, k
    init = np.array([3.0, 3.0]) + 0.5 * rng.normal(size=(K, 2))     # codebook initialized away from the data
    C = init.copy()                                                 # (a) gradient step on the codebook loss only
    for step in range(3000):
        Z = X[rng.integers(0, len(X), 512)]; k = assign(C, Z)
        grad = np.zeros_like(C); np.add.at(grad, k, 2 * (C[k] - Z)); C -= 0.05 * grad / len(Z)
    mse_a, _ = report("gradient codebook loss", C)
    C = init.copy(); N_ema = np.zeros(K); S_ema = np.zeros_like(C); decay = 0.99; resets = 0   # (b) EMA + dead-code reset
    for step in range(3000):
        Z = X[rng.integers(0, len(X), 512)]; k = assign(C, Z)
        cnt = np.bincount(k, minlength=K); s = np.zeros_like(C); np.add.at(s, k, Z)
        N_ema = decay * N_ema + (1 - decay) * cnt; S_ema = decay * S_ema + (1 - decay) * s
        live = N_ema > 1e-3; C[live] = S_ema[live] / N_ema[live][:, None]     # code = running mean of its cell
        if step % 100 == 99:                                        # every 100 steps, re-seed rarely used codes from data
            dead = N_ema < 0.05 * len(Z) / K
            C[dead] = Z[rng.integers(0, len(Z), dead.sum())]; S_ema[dead] = 0; N_ema[dead] = 0; resets += dead.sum()
    print(f"   EMA run re-seeded {resets} codes in total")
    mse_b, kb = report("EMA + dead-code reset", C)
    centroid_gap = max(np.linalg.norm(C[j] - X[kb == j].mean(0)) for j in range(K) if (kb == j).any())
    print(f"   largest distance from a code to the mean of its cell (Lloyd's centroid condition): {centroid_gap:.3f}")
    C = X[rng.choice(len(X), K, replace=False)].copy()              # (c) batch Lloyd iterations from data points
    for it in range(100):
        k = assign(C, X)
        for j in range(K):
            if (k == j).any(): C[j] = X[k == j].mean(0)
    mse_c, _ = report("Lloyd (batch k-means), 100 iterations", C)
    assert mse_a > 2 * mse_b and mse_b < 1.1 * mse_c
vq_codebook_lab()
```

The laboratory quantises eight clusters on a circle with 32 codes initialised away from the data. Gradient updates of the codebook loss leave 25 codes dead (7 of 32 used, usage perplexity 5.0, distortion 0.591). EMA updates with re-seeding of codes whose usage falls below 5 percent of the uniform share, checked every 100 steps (25 re-seeds in all), use all 32 codes with perplexity 31.0 and distortion 0.0670, essentially that of 100 batch Lloyd iterations (0.0667), and every code ends within 0.015 of the mean of its cell, the centroid condition.

### Evaluating generative models

No single number captures a generative model, because there are at least three properties to measure: likelihood (coverage of the data distribution in an information-theoretic sense), fidelity (samples look like data) and diversity (samples cover the data's variety), plus memorisation. Bits per dimension and its dequantisation corrections are treated in Chapter 23; this section covers sample-based estimators.

**Precision and recall from nearest neighbours.** Kynkäänniemi et al. (2019) estimate the support of the real distribution in a feature space as the union of balls around real samples $x_i$, with radius $r_i$ the distance to the $k$-th nearest real neighbour, and likewise for generated samples $y_j$. Precision is the fraction of generated samples inside the real support; recall is the fraction of real samples inside the generated support. Naeem et al. (2020) point out that these estimates are not reliable for identical distributions or with outliers, and propose two alternatives computed from the real balls only:

```math
\mathrm{density}=\frac{1}{kM}\sum_{j=1}^M\sum_{i=1}^N\mathbf 1\big[y_j\in B(x_i,r_i)\big],\qquad
\mathrm{coverage}=\frac1N\sum_{i=1}^N\mathbf 1\big[\exists\thinspace j:\ y_j\in B(x_i,r_i)\big].
```

Density counts how many real balls contain each generated sample, divided by $k$; for identical distributions its expectation is close to 1, because a ball sized to contain $k$ other real points contains about $k$ points of any equally distributed sample. Coverage asks whether each real point's neighbourhood is reached by at least one sample, which is robust to generated outliers that inflate recall.

**Kernel distances and unbiasedness.** The squared maximum mean discrepancy with kernel $\kappa$ is $\mathrm{MMD}^2(P,Q)=\mathbb E\kappa(x,x')+\mathbb E\kappa(y,y')-2\mathbb E\kappa(x,y)$, and dropping the diagonal terms of the within-sample sums gives an unbiased U-statistic. The Kernel Inception Distance uses this estimator with the polynomial kernel $(x^\top y/d+1)^3$ on Inception features (Bińkowski et al., 2018); CMMD uses CLIP embeddings with a Gaussian kernel (Jayasumana et al., 2023). FID, by contrast, plugs sample means and covariances into a nonlinear function (the matrix square root), and is biased upward by an amount of order $1/n$, so FIDs from different sample sizes are not comparable.

**The feature space matters as much as the distance.** Stein et al. (2023) ran a large human study and found that no existing metric correlated strongly with human judgements of realism, that diffusion models were judged more realistic than FID suggests, partly because of FID's reliance on Inception-v3, and that DINOv2 ViT-L/14 features allow a richer evaluation; they also found that models memorise training images on small datasets such as CIFAR-10, and that none of the metrics they tested separates memorisation from good generalisation. A memorisation check therefore needs its own test, for example comparing each sample's distance to its nearest training image with the distribution of nearest-neighbour distances between held-out and training images, and inspecting the closest pairs.

```python
# Evaluation: k-NN precision/recall and density/coverage under truncation; unbiased KID versus biased FID.
def generative_metrics_lab():
    import numpy as np
    from scipy.linalg import sqrtm
    from scipy.spatial.distance import cdist
    rng = np.random.default_rng(2207)
    d, n, k = 8, 2000, 5
    real = rng.normal(size=(n, d))
    r_real = np.sort(cdist(real, real), 1)[:, k]                      # radius of each real point's k-NN ball
    for t in (0.6, 0.8, 1.0, 1.25):                                    # generator N(0, t^2 I): t < 1 is "truncated"
        fake = t * rng.normal(size=(n, d)); r_fake = np.sort(cdist(fake, fake), 1)[:, k]
        D_fr = cdist(fake, real)
        inside = D_fr <= r_real[None, :]                               # fake j inside the ball of real i
        precision = inside.any(1).mean(); recall = (cdist(real, fake) <= r_fake[None, :]).any(1).mean()
        density = inside.sum() / (k * n); coverage = inside.any(0).mean()
        print(f"scale {t:4}: precision {precision:.3f}, recall {recall:.3f}, density {density:.3f}, coverage {coverage:.3f}")
    def fid(A, B):
        return float(((A.mean(0) - B.mean(0)) ** 2).sum() + np.trace(np.cov(A.T) + np.cov(B.T) - 2 * np.real(sqrtm(np.cov(A.T) @ np.cov(B.T)))))
    def kid(A, B):                                                     # unbiased MMD^2, kernel (x.y/d + 1)^3
        kAA, kBB, kAB = (A @ A.T / d + 1) ** 3, (B @ B.T / d + 1) ** 3, (A @ B.T / d + 1) ** 3
        m = len(A)
        return (kAA.sum() - np.trace(kAA)) / (m * (m - 1)) + (kBB.sum() - np.trace(kBB)) / (m * (m - 1)) - 2 * kAB.mean()
    for m in (100, 1000):
        f_vals, k_vals = [], []
        for rep in range(40):
            A, B = rng.normal(size=(m, d)), rng.normal(size=(m, d))
            f_vals.append(fid(A, B)); k_vals.append(kid(A, B))
        f_vals, k_vals = np.array(f_vals), np.array(k_vals)
        print(f"same distribution, {m} samples each: FID {f_vals.mean():.4f} +- {f_vals.std() / np.sqrt(40):.4f}, "
              f"KID {k_vals.mean():+.5f} +- {k_vals.std() / np.sqrt(40):.5f}")
        assert abs(k_vals.mean()) < 3 * k_vals.std() / np.sqrt(40) + 1e-4 and f_vals.mean() > 0
generative_metrics_lab()
```

With real data $\mathcal N(0,I_8)$, 2,000 samples per set and $k=5$, a generator $\mathcal N(0,t^2I)$ shows the fidelity–diversity trade-off of truncation directly: at $t=0.6$ precision is 1.000 and recall 0.431, at $t=1.25$ precision 0.794 and recall 0.992. Even the perfect generator ($t=1$) scores precision 0.946 and recall 0.957, the bias of the $k$-NN support estimate in the tails that Naeem et al. criticise, while its density is 1.007. Density rises above 1 for the concentrated generator (1.684) and falls for the dispersed one (0.624), and coverage is highest near $t=1$ (0.967). For two samples of the same 8-dimensional Gaussian, FID averages 0.54 at 100 samples per set and 0.053 at 1,000 (40 repetitions each), a bias falling about tenfold with tenfold more samples, while KID averages $+0.00705\pm0.00670$ and $-0.00025\pm0.00044$ (mean and standard error), consistent with zero at both sizes.

## Energy-based models and noise-contrastive estimation

An energy-based model defines $p_\theta(x)=e^{-E_\theta(x)}/Z(\theta)$ with an arbitrary network $E_\theta$ and an intractable normalizer $Z(\theta)=\int e^{-E_\theta(x)}dx$. The flexibility is complete, since any scalar function defines a model, and the difficulty is entirely in training and sampling. Interviewers use EBMs to test whether a candidate understands the role of the partition function, which also appears in softmax classifiers, contrastive learning and diffusion.

**The likelihood gradient has two phases.** Differentiating $\log p_\theta(x)=-E_\theta(x)-\log Z(\theta)$ and using $\nabla_\theta\log Z=-\mathbb E_{p_\theta}[\nabla_\theta E_\theta]$ gives

```math
\nabla_\theta\thinspace\mathbb E_{\text{data}}[\log p_\theta]=-\mathbb E_{\text{data}}[\nabla_\theta E_\theta(x)]+\mathbb E_{x\sim p_\theta}[\nabla_\theta E_\theta(x)].
```

Training lowers the energy of data (the positive phase) and raises the energy of the model's own samples (the negative phase). The negative phase requires samples from the model, usually by Langevin dynamics, $x\leftarrow x-\frac\epsilon2\nabla_xE_\theta(x)+\sqrt\epsilon\thinspace\xi$, which needs many steps to mix. Contrastive divergence starts short chains at data points and runs only a few steps, which makes training feasible but biases the gradient: the negative samples stay close to the data, so the model is not penalized for spurious low-energy regions far away. Persistent chains, replay buffers of past samples, and regularization of energy magnitudes are common remedies.

**Avoiding the normalizer.** Score matching (Chapter 24) fits $\nabla_x\log p_\theta=-\nabla_xE_\theta$, which does not depend on $Z$, and is the route that led to diffusion models. Noise-contrastive estimation (Gutmann and Hyvärinen, 2010) turns density estimation into classification: draw noise samples from a known distribution $q$ and train a logistic classifier to distinguish data from noise with logit $\log\tilde p_\theta(x)-\log q(x)$, where $\tilde p_\theta(x)=e^{-E_\theta(x)+c}$ and the log-normalizer $c$ is learned as a free parameter. When the noise ratio and model are adequate, the optimal classifier's logit is the true log density ratio, so the learned $c$ estimates $-\log Z$ and the model becomes self-normalized. The estimator's efficiency depends on the noise distribution: noise far from the data makes classification trivial and gradients uninformative. Negative sampling in word2vec is a simplified NCE, and InfoNCE (Chapter 25) is its multi-class version, which explains why contrastive objectives estimate density ratios rather than densities.

**Where EBMs appear today.** Few systems train standalone EBMs at scale, but the energy view is common: a classifier's logits define an energy over inputs whose log-sum-exp gives an out-of-distribution score (Chapter 57), reward models and verifiers act as energies over candidate outputs, and joint energy models over inputs and labels combine classification with generation.

```python
# NCE check: fit an unnormalized Gaussian and its normalizer by logistic classification.
def nce_check():
    import numpy as np
    from scipy.optimize import minimize
    rng = np.random.default_rng(0)
    data = rng.normal(1.5, .7, size=20000); noise = rng.normal(0, 2., size=20000)
    logq = lambda x: -0.5 * (x / 2.)**2 - np.log(2. * np.sqrt(2 * np.pi))
    def loss(params):
        mu, log_s, c = params
        logp = lambda x: -0.5 * ((x - mu) / np.exp(log_s))**2 + c
        logit_d, logit_n = logp(data) - logq(data), logp(noise) - logq(noise)
        return np.mean(np.logaddexp(0, -logit_d)) + np.mean(np.logaddexp(0, logit_n))
    mu, log_s, c = minimize(loss, [0., 0., 0.]).x
    true_c = -np.log(.7 * np.sqrt(2 * np.pi))
    assert abs(mu - 1.5) < .03 and abs(np.exp(log_s) - .7) < .03 and abs(c - true_c) < .05
    print('NCE: mean', mu, 'std', np.exp(log_s), 'learned log-normalizer', c, 'true', true_c)
nce_check()
```

A finite example makes the normalizing constant concrete. Give three states energies $0,\log 2,\log 4$. Each unnormalized weight is $e^{-E}$, giving $1,1/2,1/4$. The partition function is their sum, $7/4$, so the probabilities are $4/7,2/7,1/7$. Adding the same constant to every energy multiplies all weights and their sum by the same factor. The probabilities stay fixed. For a large state space even computing that sum can be the hard part.

### Hopfield networks: memory as descent on an energy

A Hopfield network (Hopfield, 1982) stores binary patterns $\xi^\mu\in\lbrace-1,1\rbrace^N$, $\mu=1,\ldots,P$, as minima of the energy

```math
E(s)=-\tfrac12\thinspace s^\top Ws,\qquad W=\frac1N\sum_\mu\xi^\mu\xi^{\mu\top}-\frac PN I,
```

the Hebbian rule with the diagonal set to zero. Retrieval starts from a corrupted pattern and updates one unit at a time, $s_i\leftarrow\mathrm{sign}(h_i)$ with local field $h_i=\sum_jW_{ij}s_j$.

**Energy never increases.** Because $W$ is symmetric with zero diagonal, changing unit $i$ by $\Delta s_i$ changes the energy by $\Delta E=-\Delta s_i\thinspace h_i$. The update makes $s_i$ agree in sign with $h_i$, so $\Delta s_i\thinspace h_i\ge0$ and $\Delta E\le0$. The state space is finite, so asynchronous dynamics reach a fixed point. (Synchronous updates of all units can instead oscillate between two states.) The laboratory recovers a stored pattern of 200 units from a 20 percent corruption with the energy decreasing at every one of the 1,000 updates.

**Capacity.** The local field at a stored pattern is the pattern itself plus crosstalk from the other $P-1$ patterns, a sum of roughly independent terms with variance about $P/N$. When the load $\alpha=P/N$ grows, the crosstalk flips bits, and statistical-physics analysis (Amit, Gutfreund and Sompolinsky, 1985) shows that retrieval with a small fraction of errors breaks down at $\alpha_c\approx0.138$. The laboratory, with $N=200$, retrieves 18 of 20 tested patterns at load 0.10, 13 of 20 at 0.14, 4 of 20 at 0.20 and none at 0.30. A capacity linear in $N$ with a small constant, and spurious minima formed by mixtures of patterns, are why classical Hopfield networks are not practical memories.

### Modern Hopfield networks and attention

Dense associative memories (Krotov and Hopfield, 2016) replace the quadratic interaction by a sharper function $F$, $E=-\sum_\mu F(\xi^{\mu\top}s)$, which reduces crosstalk: a polynomial of degree $n$ raises the capacity to order $N^{n-1}$, and an exponential gives capacity exponential in $N$ (Demircigil et al., 2017). Ramsauer et al. (2021) extended this to continuous states $\xi\in\mathbb{R}^d$ with the patterns as rows of $X\in\mathbb{R}^{P\times d}$ and energy

```math
E(\xi)=-\frac1\beta\log\sum_{\mu=1}^{P}\exp\big(\beta\thinspace x_\mu^\top\xi\big)+\frac12\xi^\top\xi+\text{const}.
```

The first term is concave in $\xi$ and the second convex. The concave-convex procedure minimizes such a sum by setting the gradient of the convex part at the new point equal to minus the gradient of the concave part at the current point, which gives the update

```math
\xi^{\mathrm{new}}=X^\top\mathrm{softmax}\big(\beta X\xi\big),
```

and each such step decreases the energy. This is exactly a softmax attention read with query $\xi$, keys and values $X$, and inverse temperature $\beta$ (the $1/\sqrt d$ of a Transformer). For well-separated patterns, one update retrieves the closest pattern almost exactly, and the number of patterns that can be stored and retrieved grows exponentially with $d$. In the laboratory, 1,000 random unit patterns in 64 dimensions with $\beta=64$ return a noisy query to its stored pattern with cosine 1.0000 after one update. With small $\beta$ the update instead returns an average of many patterns (a metastable state), which is the regime in which attention mixes information rather than retrieving one item. The correspondence gives a second reading of attention, as one step of associative-memory retrieval, and it is the same object as the regression view of sequence layers in Chapter 19: softmax attention is the kernel regression estimator, and the delta rule is online least squares.

### Boltzmann machines and contrastive divergence

A Boltzmann machine is an energy-based model over binary units, $p(x)\propto e^{-E(x)}$ with $E(x)=-\frac12x^\top Wx-b^\top x$; the Hopfield energy with stochastic units at temperature 1. With hidden units it can represent rich distributions, but every quantity of interest needs sampling from a coupled system. The **restricted** Boltzmann machine (RBM) removes connections within a layer: visible $v\in\lbrace0,1\rbrace^{n_v}$, hidden $h\in\lbrace0,1\rbrace^{n_h}$,

```math
E(v,h)=-v^\top Wh-b^\top v-c^\top h.
```

**Conditionals factorize.** For fixed $v$ the energy is a sum of terms each involving one $h_j$, so the hidden units are conditionally independent with $p(h_j=1\mid v)=\sigma(c_j+v^\top W_{:j})$, and likewise $p(v_i=1\mid h)=\sigma(b_i+W_{i:}h)$. Block Gibbs sampling alternates the two layers.

**Free energy.** Summing out the hidden units in closed form,

```math
F(v)=-\log\sum_he^{-E(v,h)}=-b^\top v-\sum_j\log\big(1+e^{c_j+v^\top W_{:j}}\big),\qquad p(v)=\frac{e^{-F(v)}}{Z}.
```

**Gradient and contrastive divergence.** As for any EBM (the two-phase gradient above), $`\partial\log p(v)/\partial W=\mathbb{E}[vh^\top\mid v]-\mathbb{E}_{p}[vh^\top]`$: a data term computed exactly from the factorized conditional and a model term that needs samples from the RBM. Contrastive divergence (CD-$`k`$; Hinton, 2002) starts a Gibbs chain at each data point and runs $k$ steps, using the result as the model sample. With $k=1$ this is cheap and works in practice, but the update is biased, and it is not the gradient of any objective function (Sutskever and Tieleman, 2010); the bias grows when the chain mixes slowly, which happens as the weights grow during training. Persistent CD (Tieleman, 2008) keeps the chains running across parameter updates instead of restarting them at the data, which reduces the bias when the learning rate is small. The laboratory computes the exact expected CD-1 update for a 6-visible, 4-hidden RBM by enumeration: its cosine with the exact gradient is 0.999 at the initial weights, 0.962 with weights four times larger, and 0.823 with weights eight times larger. Training with CD-1 raises the exact log-likelihood per example from $-4.16$ to $-3.91$ nats; the maximum possible on this data, the negative empirical entropy, is $-3.22$.

**Why this history matters in interviews.** RBMs stacked into deep belief networks were the first successful method for pretraining deep networks (Hinton, Osindero and Teh, 2006). They were displaced by better initialization, normalization and end-to-end training, but the ideas recur: the positive and negative phases are those of contrastive learning, the partition-function problem is that of every EBM, and the energy view of attention is the modern Hopfield network above.

### Deep belief networks and greedy layer-wise pretraining

A **deep belief network** (DBN; Hinton, Osindero and Teh, 2006) is a generative model with several layers of binary hidden units. Its top two layers form an RBM (an undirected associative memory), and the lower layers are directed, sigmoid belief-net connections pointing down to the visible units: $p(v,h^1,\dots,h^L)=p(v\mid h^1)\thinspace p(h^1\mid h^2)\cdots p(h^{L-2}\mid h^{L-1})\thinspace p(h^{L-1},h^L)$, with $`p(h^{l-1}_i=1\mid h^l)=\sigma(b_i+W_{i:}h^l)`$. It must not be confused with a **deep Boltzmann machine** (Salakhutdinov and Hinton, 2009), in which every layer is undirected and inference combines bottom-up and top-down input.

**Greedy training.** Exact maximum likelihood is intractable, so the DBN is trained one layer at a time. Train an RBM on the data; then use its hidden activation probabilities $p(h^1\mid v)$ as data for a second RBM; and so on. The justification (Hinton et al., 2006) is a variational bound. For any distribution $q(h^1\mid v)$,

```math
\log p(v)\ge\mathbb E_{q(h^1\mid v)}\left[\log p(h^1)+\log p(v\mid h^1)\right]+\mathcal H\left(q(h^1\mid v)\right).
```

After the first RBM is trained, take $q$ to be its posterior $p_1(h^1\mid v)$ and write the RBM's own marginal over $h^1$ as the prior $p(h^1)$; then the bound is tight. Now freeze $p(v\mid h^1)$ and $q$, and replace the prior $p(h^1)$ by a second RBM trained to maximise $\mathbb E_q[\log p(h^1)]$, the only term that depends on it. If the second RBM is initialised with the transposed weights of the first, it starts at the old prior, so the bound can only increase as it is trained. The bound on the data log-likelihood therefore improves with each added layer (not the likelihood itself, which is only bounded). In practice each RBM is trained with contrastive divergence, which is itself biased, so the guarantee holds only in idealised form.

**Uses.** The DBN can generate (alternating Gibbs sampling in the top RBM, then one top-down pass), and the up-pass weights initialise a deep feed-forward network for discriminative **fine-tuning** by backpropagation. Hinton and Salakhutdinov (Science, 2006) used the same stacking to pretrain deep autoencoders that reduced dimension far better than PCA. Erhan et al. (JMLR 2010) analysed why unsupervised pretraining helped: it acts as an unusual regulariser that puts the parameters in a basin from which supervised training generalises better, with the largest gains when labelled data are scarce and networks deep. By about 2012, ReLU activations, careful initialisation (Glorot and Bengio, 2010; He et al., 2015), dropout, batch normalisation and larger labelled datasets made from-scratch training work, and layer-wise RBM pretraining fell out of use. Its idea survives in self-supervised pretraining followed by fine-tuning (Chapter 25), and its stacking principle in greedy layer-wise training of other models.

**Laboratory.** The code below trains an RBM with 16 hidden units on binarised $8\times8$ digits (1,400 training and 397 test images) and computes its *exact* test log-likelihood by enumerating the $2^{16}$ hidden states. Then it stacks two RBMs (100 and 50 hidden units) and compares their features, and a fine-tuned network initialised from them, with raw pixels and random initialisation when only 5 or 50 labels per class are available (means and standard errors over ten random label draws).

```python
import numpy as np, time
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
# Laboratory: a two-layer deep belief network on binarised 8x8 digits, trained greedily with CD-1.
dbn_rng = np.random.default_rng(2201)
dbn_X, dbn_y = load_digits(return_X_y=True)
dbn_X = (dbn_X >= 8).astype(float)                                   # 1797 x 64 binary images
dbn_perm = dbn_rng.permutation(len(dbn_X)); dbn_X, dbn_y = dbn_X[dbn_perm], dbn_y[dbn_perm]
dbn_tr, dbn_te = slice(0, 1400), slice(1400, None)
dbn_sig = lambda a: 1 / (1 + np.exp(-a))

def rbm_train(V, n_hidden, epochs, rng, lr=0.05, batch=20, k=1):
    n_vis = V.shape[1]
    W = rng.normal(0, 0.01, (n_vis, n_hidden)); b = np.log((V.mean(0) + 1e-3) / (1 - V.mean(0) + 1e-3)); c = np.zeros(n_hidden)
    for _ in range(epochs):
        for s in range(0, len(V), batch):
            v0 = V[s:s + batch]; ph0 = dbn_sig(v0 @ W + c)
            vk, phk = v0, ph0
            for _ in range(k):                                         # k steps of block Gibbs sampling
                hk = (rng.random(phk.shape) < phk).astype(float)
                vk = (rng.random(v0.shape) < dbn_sig(hk @ W.T + b)).astype(float)
                phk = dbn_sig(vk @ W + c)
            W += lr * (v0.T @ ph0 - vk.T @ phk) / len(v0)            # positive minus negative phase
            b += lr * (v0 - vk).mean(0); c += lr * (ph0 - phk).mean(0)
    return W, b, c

def rbm_exact_loglik(V, W, b, c):
    """Exact average log p(v): enumerate the 2^H hidden states to get log Z (feasible for H <= ~20)."""
    H = W.shape[1]
    hs = ((np.arange(2 ** H)[:, None] >> np.arange(H)) & 1).astype(float)
    logZ_terms = hs @ c + np.logaddexp(0, hs @ W.T + b).sum(1)        # sum over v in closed form for each h
    logZ = np.logaddexp.reduce(logZ_terms)
    free = -(V @ b) - np.logaddexp(0, V @ W + c).sum(1)               # free energy F(v)
    return (-free - logZ).mean()

t0 = time.time()
dbn_W1, dbn_b1, dbn_c1 = rbm_train(dbn_X[dbn_tr], 16, 30, np.random.default_rng(2202))
p_ind = dbn_X[dbn_tr].mean(0).clip(1e-3, 1 - 1e-3)
ind_ll = (dbn_X[dbn_te] * np.log(p_ind) + (1 - dbn_X[dbn_te]) * np.log(1 - p_ind)).sum(1).mean()
print(f"exact test log-likelihood per image: independent pixels {ind_ll:.2f} nats, RBM with 16 hidden units "
      f"{rbm_exact_loglik(dbn_X[dbn_te], dbn_W1, dbn_b1, dbn_c1):.2f} nats ({time.time()-t0:.1f} s)")

# Greedy stacking: the second RBM models the first layer's hidden activation probabilities.
dbn_W1b, dbn_b1b, dbn_c1b = rbm_train(dbn_X[dbn_tr], 100, 30, np.random.default_rng(2203))
dbn_H1 = dbn_sig(dbn_X @ dbn_W1b + dbn_c1b)
dbn_W2, dbn_b2, dbn_c2 = rbm_train(dbn_H1[dbn_tr], 50, 30, np.random.default_rng(2204))
dbn_H2 = dbn_sig(dbn_H1 @ dbn_W2 + dbn_c2)

def few_label_accuracy(F, n_per_class, seeds=10):
    acc = []
    for s in range(seeds):
        r = np.random.default_rng(2210 + s)
        idx = np.concatenate([r.choice(np.flatnonzero(dbn_y[dbn_tr] == k), n_per_class, replace=False) for k in range(10)])
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(F[dbn_tr][idx], dbn_y[dbn_tr][idx])
        acc.append(clf.score(F[dbn_te], dbn_y[dbn_te]))
    return np.mean(acc), np.std(acc) / np.sqrt(seeds)
dbn_rand = np.random.default_rng(2205).normal(0, 0.1, (64, 100))
for name, dbn_F in [("raw pixels", dbn_X), ("random 100-unit layer", dbn_sig(dbn_X @ dbn_rand)),
                ("RBM layer 1 (100)", dbn_H1), ("DBN layers 1+2 (100+50)", np.hstack([dbn_H1, dbn_H2]))]:
    m5, s5 = few_label_accuracy(dbn_F, 5); m50, s50 = few_label_accuracy(dbn_F, 50)
    print(f"{name:26s} accuracy with 5 labels/class {m5:.3f} +- {s5:.3f}; with 50 labels/class {m50:.3f} +- {s50:.3f}")

def dbn_finetune(Ws, X, y, steps, rng_seed, lr=0.5, wd=1e-4):
    """Backpropagation through sigmoid layers initialised with Ws (list of (W, c)), plus a new softmax layer."""
    r = np.random.default_rng(rng_seed)
    layers = [(W.copy(), c.copy()) for W, c in Ws]
    Wo = r.normal(0, 0.01, (layers[-1][0].shape[1], 10)); bo = np.zeros(10)
    Y = np.eye(10)[y]
    for _ in range(steps):
        acts = [X]
        for W, c in layers:
            acts.append(dbn_sig(acts[-1] @ W + c))
        z = acts[-1] @ Wo + bo; z -= z.max(1, keepdims=True); P = np.exp(z); P /= P.sum(1, keepdims=True)
        g = (P - Y) / len(X)
        gWo = acts[-1].T @ g + wd * Wo; gbo = g.sum(0); delta = g @ Wo.T
        Wo -= lr * gWo; bo -= lr * gbo
        for i in range(len(layers) - 1, -1, -1):
            W, c = layers[i]
            delta = delta * acts[i + 1] * (1 - acts[i + 1])
            gW = acts[i].T @ delta + wd * W; gc = delta.sum(0)
            delta = delta @ W.T
            layers[i] = (W - lr * gW, c - lr * gc)
    def predict(Xn):
        a = Xn
        for W, c in layers:
            a = dbn_sig(a @ W + c)
        return (a @ Wo + bo).argmax(1)
    return predict

def finetune_accuracy(init, n_per_class, seeds=10, steps=1500):
    acc = []
    for s in range(seeds):
        r = np.random.default_rng(2210 + s)
        idx = np.concatenate([r.choice(np.flatnonzero(dbn_y[dbn_tr] == k), n_per_class, replace=False) for k in range(10)])
        pred = dbn_finetune(init(s), dbn_X[dbn_tr][idx], dbn_y[dbn_tr][idx], steps, 2230 + s)
        acc.append((pred(dbn_X[dbn_te]) == dbn_y[dbn_te]).mean())
    return np.mean(acc), np.std(acc) / np.sqrt(seeds)
dbn_pre = lambda s: [(dbn_W1b, dbn_c1b), (dbn_W2, dbn_c2)]
def dbn_random(s):
    r = np.random.default_rng(2240 + s)
    return [(r.normal(0, 1 / 8, (64, 100)), np.zeros(100)), (r.normal(0, 0.1, (100, 50)), np.zeros(50))]
for n in (5, 50):
    (mp, sp), (mr, sr) = finetune_accuracy(dbn_pre, n), finetune_accuracy(dbn_random, n)
    print(f"fine-tuned 64-100-50-10 network, {n} labels/class: DBN initialisation {mp:.3f} +- {sp:.3f}, random initialisation {mr:.3f} +- {sr:.3f}")
```

The RBM with 16 hidden units improves the exact test log-likelihood from $-25.30$ nats per image (independent pixels) to $-20.14$, so the hidden units capture real dependencies between pixels. The features tell a more nuanced story. For a *linear* classifier, RBM features are better than random sigmoid features (0.795 against 0.737 accuracy with 5 labels per class) but not better than raw pixels (0.799 with 5 labels; 0.894–0.898 against 0.920 with 50), because a linear classifier on 64 binary pixels is already a reasonable model on this easy dataset. The benefit appears where the method was designed to help: a *deep* network fine-tuned by backpropagation from the DBN weights reaches 0.783 with 5 labels per class against 0.737 from random initialisation, and 0.917 against 0.908 with 50 labels. The gain shrinks as labels increase, which is the pattern Erhan et al. reported. The experiment is small (one architecture and dataset, ten label draws, standard errors about 0.01), so it illustrates the mechanism rather than estimating the size of the effect in general.

### Executable Hopfield and Boltzmann checks

```python
# Hopfield networks and Boltzmann machines: energy descent, capacity near 0.14 N, modern Hopfield
# retrieval equals attention, the RBM free energy, and the bias of contrastive divergence.
import itertools, numpy as np, torch
rng = np.random.default_rng(0)

# 1. Classical Hopfield network: asynchronous updates never increase E = -1/2 s^T W s.
N = 200
def hebb(X): W = X.T @ X / N; np.fill_diagonal(W, 0); return W
X = rng.choice([-1, 1], size=(10, N)); W = hebb(X)
s = X[0].copy(); s[rng.choice(N, 40, replace=False)] *= -1                # 20% of bits corrupted
E_hist = [-0.5 * s @ W @ s]
for sweep in range(5):
    for i in rng.permutation(N):
        s[i] = 1 if W[i] @ s >= 0 else -1; E_hist.append(-0.5 * s @ W @ s)
assert np.all(np.diff(E_hist) <= 1e-12); print("energy never increases; recovered pattern 0:", bool((s == X[0]).all()))

# 2. Capacity: fraction of stored bits that are stable under one update, as the load P/N grows.
for alpha in (0.05, 0.10, 0.14, 0.20, 0.30):
    P = int(alpha * N); Xs = rng.choice([-1, 1], size=(P, N)); Ws = hebb(Xs)
    unstable = np.mean(np.sign(Xs @ Ws) != Xs)
    # retrieval from a 5%-corrupted start, synchronous until fixed
    ok = 0
    for mu in range(min(P, 20)):
        z = Xs[mu].copy(); z[rng.choice(N, 10, replace=False)] *= -1
        for _ in range(30): z = np.where(Ws @ z >= 0, 1, -1)
        ok += np.mean(z == Xs[mu]) > 0.99
    print(f"load {alpha:.2f}: unstable bits {unstable:.4f}, patterns retrieved {ok}/{min(P, 20)}")

# 3. Modern Hopfield network: one update xi <- X^T softmax(beta X xi) is attention with the pattern matrix as keys and values.
d, P = 64, 1000
Xm = rng.normal(size=(P, d)); Xm /= np.linalg.norm(Xm, axis=1, keepdims=True)
q = Xm[123] + 0.05 * rng.normal(size=d)
beta = 64.0
att = torch.softmax(torch.tensor(beta * Xm @ q)[None], -1) @ torch.tensor(Xm)
xi = (Xm.T @ np.exp(beta * Xm @ q - (beta * Xm @ q).max())) / np.exp(beta * Xm @ q - (beta * Xm @ q).max()).sum()
assert np.allclose(att.numpy()[0], xi)
print(f"modern Hopfield, {P} patterns in {d} dimensions: cosine to the stored pattern after one update {xi @ Xm[123] / np.linalg.norm(xi):.4f}")

# 4. RBM with 6 visible and 4 hidden units: free energy, exact likelihood gradient, CD-1 bias.
nv, nh = 6, 4
Wr, b, c = rng.normal(0, .5, (nv, nh)), rng.normal(0, .3, nv), rng.normal(0, .3, nh)
V = np.array(list(itertools.product([0, 1], repeat=nv))); Hh = np.array(list(itertools.product([0, 1], repeat=nh)))
sig = lambda z: 1 / (1 + np.exp(-z))
def free_energy(v, W, b, c): return -v @ b - np.logaddexp(0, c + v @ W).sum(-1)
# brute-force marginal: -log sum_h exp(-E(v,h)) equals the closed-form free energy
E_vh = -(V @ Wr @ Hh.T) - (V @ b)[:, None] - (Hh @ c)[None, :]
assert np.allclose(-np.log(np.exp(-E_vh).sum(1)), free_energy(V, Wr, b, c)); print("RBM free energy formula: ok")
data = V[rng.choice(len(V), 200, p=rng.dirichlet(np.ones(len(V)) * 0.3))]
def exact_grad(W, b, c):
    pv = np.exp(-free_energy(V, W, b, c)); pv /= pv.sum()
    ph_d, ph_m = sig(c + data @ W), sig(c + V @ W)
    return data.T @ ph_d / len(data) - (V * pv[:, None]).T @ ph_m
def cd1_expected(W, b, c):                                  # exact expectation of the CD-1 gradient, by enumeration
    ph_d = sig(c + data @ W)
    p_h = np.prod(np.where(Hh[None], ph_d[:, None], 1 - ph_d[:, None]), -1)          # (n_data, 16)
    pv_h = sig(b + Hh @ W.T)                                                         # (16, nv)
    p_v1 = np.prod(np.where(V[None], pv_h[:, None], 1 - pv_h[:, None]), -1)         # (16, 64)
    w_v1 = (p_h @ p_v1).mean(0)                                                      # distribution of v1
    return data.T @ ph_d / len(data) - (V * w_v1[:, None]).T @ sig(c + V @ W)
for scale in (0.5, 2.0, 4.0):                              # larger weights: slower mixing, larger CD-1 bias
    Ws_ = Wr * (scale / 0.5)
    ge, gc = exact_grad(Ws_, b, c), cd1_expected(Ws_, b, c)
    cos = (ge * gc).sum() / np.linalg.norm(ge) / np.linalg.norm(gc)
    print(f"weight scale x{scale / 0.5:.0f}: CD-1 vs exact gradient cosine {cos:.3f}, relative bias {np.linalg.norm(gc - ge) / np.linalg.norm(ge):.3f}")
def loglik(W, b, c):
    logZ = np.log(np.exp(-free_energy(V, W, b, c)).sum()); return -(free_energy(data, W, b, c)).mean() - logZ
W2 = np.zeros((nv, nh)); b2 = np.zeros(nv); c2 = np.zeros(nh); r = np.random.default_rng(1); ll0 = loglik(W2, b2, c2)
for step in range(2000):
    ph = sig(c2 + data @ W2); h = (r.random(ph.shape) < ph).astype(float)
    v1 = (r.random(data.shape) < sig(b2 + h @ W2.T)).astype(float); ph1 = sig(c2 + v1 @ W2)
    W2 += 0.05 * (data.T @ ph - v1.T @ ph1) / len(data); b2 += 0.05 * (data - v1).mean(0); c2 += 0.05 * (ph - ph1).mean(0)
_, cnt = np.unique(data, axis=0, return_counts=True); best = (cnt / cnt.sum() * np.log(cnt / cnt.sum())).sum()
print(f"exact log-likelihood per example: start {ll0:.3f}, after CD-1 training {loglik(W2, b2, c2):.3f}, "
      f"maximum possible (minus the empirical entropy) {best:.3f}")
assert loglik(W2, b2, c2) > ll0 + 0.2
```

## Implementation laboratory

```python
import torch, torch.nn as nn, torch.nn.functional as F, math
torch.manual_seed(0)

# A VAE on a two-dimensional mixture-of-Gaussians dataset, with an explicit ELBO.
def data(n):
    centers = torch.tensor([[2.0, 0.0], [-2.0, 0.0], [0.0, 2.0], [0.0, -2.0]])
    return centers[torch.randint(0, 4, (n,))] + 0.3 * torch.randn(n, 2)

class VAE(nn.Module):
    def __init__(self, x_dim=2, z_dim=2, h=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(x_dim, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2 * z_dim))
        self.dec = nn.Sequential(nn.Linear(z_dim, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, x_dim))
        self.log_sigma_x = nn.Parameter(torch.tensor(-1.0))         # learned decoder noise level
    def forward(self, x, beta=1.0):
        mu, logvar = self.enc(x).chunk(2, -1)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)     # reparameterization
        x_mu = self.dec(z)
        var_x = torch.exp(2 * self.log_sigma_x)
        recon = 0.5 * ((x - x_mu) ** 2 / var_x + 2 * self.log_sigma_x + math.log(2 * math.pi)).sum(-1)   # -log p(x|z), summed
        kl = 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).sum(-1)                                        # summed over z dims
        return (recon + beta * kl).mean(), recon.mean(), kl.mean()

vae = VAE(); opt = torch.optim.Adam(vae.parameters(), lr=2e-3)
for step in range(3000):
    beta = min(1.0, step / 1000)                                  # KL annealing
    loss, rec, kl = vae(data(512), beta)
    opt.zero_grad(); loss.backward(); opt.step()
print(f"negative ELBO {loss.item():.3f}  recon {rec.item():.3f}  KL {kl.item():.3f}")

# Samples from the prior should fall near the four modes.
with torch.no_grad():
    samples = vae.dec(torch.randn(4000, 2))
    centers = torch.tensor([[2.0, 0.0], [-2.0, 0.0], [0.0, 2.0], [0.0, -2.0]])
    nearest = torch.cdist(samples, centers).argmin(1)
    print("fraction of samples per mode:", torch.bincount(nearest, minlength=4).float().div(4000).tolist())

# Importance-weighted bound tightens toward log p(x) as K grows.
@torch.no_grad()
def iwae_bound(x, K):
    mu, logvar = vae.enc(x).chunk(2, -1); std = torch.exp(0.5 * logvar)
    z = mu + std * torch.randn(K, *mu.shape)
    log_q = torch.distributions.Normal(mu, std).log_prob(z).sum(-1)
    log_pz = torch.distributions.Normal(0, 1).log_prob(z).sum(-1)
    log_px_z = torch.distributions.Normal(vae.dec(z), vae.log_sigma_x.exp()).log_prob(x).sum(-1)
    return (torch.logsumexp(log_px_z + log_pz - log_q, 0) - math.log(K)).mean()
xt = data(1000)
print("bounds: K=1", iwae_bound(xt, 1).item(), " K=10", iwae_bound(xt, 10).item(), " K=200", iwae_bound(xt, 200).item())

# Closed-form KL versus Monte Carlo.
mu, logvar = torch.randn(5), torch.randn(5)
q = torch.distributions.Normal(mu, torch.exp(0.5 * logvar))
zs = q.sample((200000,))
mc = (q.log_prob(zs) - torch.distributions.Normal(0, 1).log_prob(zs)).sum(-1).mean()
print("KL closed form", (0.5 * (mu ** 2 + logvar.exp() - logvar - 1)).sum().item(), " Monte Carlo", mc.item())

# Vector quantization with the straight-through estimator and commitment loss.
codebook = nn.Parameter(torch.randn(16, 4))
z_e = torch.randn(32, 4, requires_grad=True)
idx = torch.cdist(z_e, codebook).argmin(1)
z_q = codebook[idx]
z_st = z_e + (z_q - z_e).detach()                 # forward value z_q, gradient flows to z_e
vq_loss = F.mse_loss(z_e.detach(), z_q) + 0.25 * F.mse_loss(z_e, z_q.detach())
(z_st.sum() + vq_loss).backward()
print("straight-through gradient reaches encoder:", z_e.grad.abs().sum().item() > 0,
      " codebook gets gradient:", codebook.grad.abs().sum().item() > 0, " codes used:", idx.unique().numel())
```

## Interview questions with model answers

**"Derive the ELBO."** Write $\log p(x)=\log\int q(z\mid x)\frac{p(x,z)}{q(z\mid x)}dz$ and apply Jensen's inequality; the gap equals $D_{\mathrm{KL}}(q(z\mid x)\Vert p(z\mid x))$. Splitting $p(x,z)=p(x\mid z)p(z)$ gives reconstruction minus $D_{\mathrm{KL}}(q(z\mid x)\Vert p(z))$.

**"Why do we need the reparameterization trick?"** The expectation is over a distribution that depends on the encoder parameters, so we cannot backpropagate through sampling; writing $z=\mu+\sigma\epsilon$ moves the randomness into parameter-free noise, giving a low-variance pathwise gradient.

**"Why are VAE samples blurry?"** A fixed-variance Gaussian decoder is optimized by the conditional mean of $x$ given $z$, which averages the images sharing similar latents; prior regions not covered by the aggregate posterior decode poorly.

**"What is posterior collapse and how do you fix it?"** A strong decoder models the data without the latent, so the optimum sets $q(z\mid x)=p(z)$ and the KL to zero. Use KL annealing, free bits, a weaker decoder, or constrained posterior families, and monitor the KL per dimension.

**"What does $\beta$ do in a $\beta$-VAE?"** It weights the rate (KL) against distortion (reconstruction); larger $\beta$ compresses more and may encourage disentanglement, at the cost of reconstruction quality and likelihood.

**"How is a VQ-VAE trained if quantization has no gradient?"** With the straight-through estimator, copying the gradient from the quantized vector to the encoder output, plus a codebook loss and a commitment loss; a separate prior over codes is trained afterwards.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Generative-modelling interviews mix derivations (bounds and their gaps) with evaluation questions, where the trap is usually to equate likelihood with sample quality.

**Q1 (math). "Show that the gap between the log-likelihood and the ELBO is a KL divergence."** For any distribution $q(z\mid x)$, write $`\log p(x)=\mathbb{E}_q[\log p(x)]=\mathbb{E}_q[\log p(x,z)-\log p(z\mid x)]`$, using $p(x)=p(x,z)/p(z\mid x)$. Adding and subtracting $\log q(z\mid x)$ gives $`\log p(x)=\mathbb{E}_q[\log p(x,z)-\log q(z\mid x)]+\mathbb{E}_q[\log q(z\mid x)-\log p(z\mid x)]`$, that is, $\log p(x)=\mathrm{ELBO}+\mathrm{KL}(q(z\mid x)\Vert p(z\mid x))$. Since the KL term is non-negative, the ELBO is a lower bound, tight exactly when $q$ equals the true posterior. Maximizing the ELBO over $q$ therefore performs approximate posterior inference, and over the model parameters it performs approximate maximum likelihood; the two are coupled, which is why a restricted $q$ biases the learned model towards posteriors that $q$ can represent. In a conjugate Gaussian model, where the posterior is Gaussian, a Gaussian $q$ closes the gap exactly, which the laboratory verifies.

**Q2 (depth). "Distinguish the approximation gap from the amortization gap."** The total gap between $\log p(x)$ and the ELBO achieved by a VAE's encoder has two parts (Cremer et al., 2018). The approximation gap is the gap at the best member of the variational family for this particular $x$, $\log p(x)-\max_{q\in\mathcal{Q}}\mathrm{ELBO}(q)$, due to the family being too simple (for example a diagonal Gaussian when the posterior is correlated or multimodal). The amortization gap is the additional loss from using the encoder's output $q_\phi(z\mid x)$ instead of the optimal $q$ for that $x$, because one network must produce good posteriors for all inputs. Cremer et al. found the amortization gap often dominates. Remedies differ: richer families (normalizing-flow posteriors) shrink the first; larger encoders, or a few steps of per-example optimization starting from the encoder's output (semi-amortized inference), shrink the second.

**Q3 (math). "What is the importance-weighted bound, and why can tighter bounds give worse encoders?"** With $K$ samples $z_k\sim q(z\mid x)$, $`\mathcal{L}_K=\mathbb{E}[\log\frac1K\sum_kp(x,z_k)/q(z_k\mid x)]`$. By Jensen's inequality applied to the unbiased estimate inside the logarithm, $`\mathcal{L}_K\le\log p(x)`$, and Burda et al. (2016) showed $`\mathcal{L}_K`$ increases monotonically in $K$ and converges to $\log p(x)$ (Chapter 3, Q14). The surprise, shown by Rainforth et al. (2018), is that the signal-to-noise ratio of the gradient estimate for the encoder parameters decreases like $1/\sqrt K$ as $K$ grows, while that for the decoder increases like $\sqrt K$. As the bound tightens, it depends less on $q$, so its gradient with respect to $q$ is mostly noise. Remedies include using different objectives for the encoder and decoder, or doubly reparameterized gradient estimators, which remove the problematic score-function terms.

**Q4 (math). "With a Gaussian decoder of fixed variance $\sigma^2$, what does the reconstruction term become, and why does the choice of $\sigma$ matter?"** The log-likelihood of $x\in\mathbb{R}^D$ under $\mathcal{N}(\mu_\theta(z),\sigma^2I)$ is $-\Vert x-\mu_\theta(z)\Vert^2/(2\sigma^2)-\tfrac D2\log(2\pi\sigma^2)$. The ELBO is then, up to constants, $-\Vert x-\mu\Vert^2/(2\sigma^2)-\mathrm{KL}(q\Vert p)$, so multiplying by $2\sigma^2$ gives a mean-squared-error objective with a KL weight $2\sigma^2$. Choosing $\sigma$ is equivalent to choosing $\beta$ in a $\beta$-VAE: a large $\sigma$ makes the KL term dominate and leads to blurry reconstructions or posterior collapse, a small $\sigma$ makes the model an almost deterministic autoencoder with a poor prior match. Many implementations that use plain MSE implicitly set $\sigma^2=1/2$ on data scaled to $[0,1]$, which is a large noise level for images. Learning $\sigma$ (per pixel or globally) is better justified and removes the arbitrary weight (Rybkin et al., 2021).

**Q5 (math). "Convert a model's negative log-likelihood of 3,000 nats per CIFAR-10 image into bits per dimension. Can you compare it with a likelihood of a discrete model?"** A CIFAR-10 image has $32\times32\times3=3072$ dimensions, so 3,000 nats is $3000/(3072\ln2)\approx1.41$ bits per dimension. For a continuous density model trained on 8-bit data, the comparison with discrete models requires dequantization: adding uniform noise $u\in[0,1)^D$ to the integer pixels and scaling to $[0,1]$ turns the continuous log-density into a lower bound on the discrete log-likelihood, after correcting for the scaling: $`\log P(x)\ge\mathbb{E}_u[\log p((x+u)/256)]-D\log256`$. Without dequantization, a continuous model can put arbitrarily high density on the 256 discrete values and report a meaningless likelihood. Reported bits per dimension also depend on whether the correction for scaling was included, and a model that reports likelihood on data scaled to $[-1,1]$ must correct with $D\log128$ instead. These conventions are a common source of wrong comparisons.

**Q6 (depth). "Why does high likelihood not imply good samples, and vice versa?"** Theis, van den Oord, and Bethge (2016) gave a simple argument. Mix a good model $p$ with weight $0.01$ and pure noise with weight $0.99$. The log-likelihood of the mixture is at least $\log0.01+\log p(x)$, so it is worse by at most $\log100\approx4.6$ nats per image, negligible against thousands of nats, while 99% of its samples are noise. Conversely, a model that memorizes the training set produces perfect samples and has terrible likelihood on test data. Likelihood measures coverage of the data distribution, emphasizing all modes; sample-quality metrics such as FID measure fidelity and diversity under a feature extractor. The two can rank models differently, so both should be reported, and claims about one should not be made with the other.

**Q7 (math). "Define FID, and say what biases it has."** Fréchet Inception Distance fits Gaussians to Inception-v3 features of real and generated images, with means $\mu_r,\mu_g$ and covariances $\Sigma_r,\Sigma_g$, and computes the Fréchet (2-Wasserstein) distance between the Gaussians: $\Vert\mu_r-\mu_g\Vert^2+\mathrm{tr}(\Sigma_r+\Sigma_g-2(\Sigma_r\Sigma_g)^{1/2})$. It is biased by sample size: computed from $N$ samples, the estimate is larger than the infinite-sample value, with a bias that depends on the model, so FIDs computed from different numbers of samples cannot be compared (in the laboratory, two independent samples from the same 64-dimensional Gaussian give an FID of $3.3$ with 500 points each, $0.35$ with 5,000, and $0.03$ with 50,000, though the true value is zero), and Chong and Forsyth (2020) proposed extrapolating to infinite $N$. It depends on the feature extractor and image preprocessing (resizing filters change it noticeably), it reduces two different failure modes, low fidelity and low diversity, to one number (precision and recall metrics separate them), and it is insensitive to aspects the Inception network ignores. It also rewards matching ImageNet-like feature statistics, which can be gamed.

**Q8 (depth). "Is unsupervised disentanglement possible?"** Locatello et al. (2019) proved that without inductive biases on both models and data, unsupervised learning of disentangled representations is impossible: for any generative model with independent latent factors, there are infinitely many transformations of the latents that produce the same data distribution but entangle the factors, and the data alone cannot distinguish them. A large empirical study then found that random seeds and hyperparameters mattered more than the choice of method for standard disentanglement metrics, and that the metrics did not reliably predict usefulness downstream. The positive reading is that disentanglement requires assumptions or weak supervision, such as pairs of examples that differ in a known number of factors, temporal structure, or interventions, which is also the message of identifiability theory for nonlinear ICA.

**Q9 (debugging). "In your VQ-VAE, only a few codebook vectors are ever used. Why, and how do you fix it?"** Codebook collapse occurs because only the selected code vectors receive updates: codes that start far from the encoder's outputs are never chosen, never move, and stay dead, while a few popular codes absorb everything. The fixes are updating the codebook with exponential moving averages of the assigned encoder outputs (more stable than gradient updates through the codebook loss); reinitializing dead codes to randomly chosen recent encoder outputs; initializing the codebook with k-means on encoder outputs; lower-dimensional codes with L2-normalized lookup (cosine similarity), as in ViT-VQGAN; and replacing learned codebooks by fixed quantization grids such as finite scalar quantization (FSQ), which has no codebook to collapse. Codebook usage, the perplexity of code assignments, should be monitored throughout training, since reconstruction loss alone can hide the problem.

```python
# Checks for the interview answers of this section.
import numpy as np
from scipy import stats
rng = np.random.default_rng(0)

# Q1: in the conjugate model z ~ N(0,1), x|z ~ N(z, s2), log p(x) - ELBO(q) = KL(q || posterior).
s2, x = 0.5, 1.3
post_mu, post_var = x / (1 + s2), s2 / (1 + s2); logpx = stats.norm.logpdf(x, 0, np.sqrt(1 + s2))
def elbo(m, v, n=400_000):
    z = rng.normal(m, np.sqrt(v), n); return np.mean(stats.norm.logpdf(x, z, np.sqrt(s2)) + stats.norm.logpdf(z) - stats.norm.logpdf(z, m, np.sqrt(v)))
kl = lambda m, v: 0.5 * (v / post_var + (m - post_mu) ** 2 / post_var - 1 + np.log(post_var / v))
for m, v in ((post_mu, post_var), (0.0, 1.0)):
    print(f"Q1 q=N({m:.3f},{v:.3f}): log p(x) - ELBO = {logpx - elbo(m, v):.4f}, KL(q||post) = {kl(m, v):.4f}")

# Q3: the importance-weighted bound increases with K towards log p(x).
for K in (1, 5, 50, 500):
    z = rng.normal(0.0, 1.0, (20000, K)); w = stats.norm.logpdf(x, z, np.sqrt(s2))   # q = prior, so log w = log p(x|z)
    LK = np.mean(np.log(np.mean(np.exp(w), 1)))
    print(f"Q3 K={K:>3}: L_K = {LK:.4f}   (log p(x) = {logpx:.4f})")

# Q5: nats per image to bits per dimension.
print("Q5 bits/dim:", round(3000 / (3072 * np.log(2)), 3), " dequantization offset per dim (bits):", np.log2(256))

# Q6: mixing a model with 99% noise costs at most log 100 nats.
print("Q6 log 100 =", round(np.log(100), 3))

# Q7: FID between Gaussians, closed form, and its upward bias at small sample size.
from scipy.linalg import sqrtm
def fid(m1, C1, m2, C2): return np.sum((m1 - m2) ** 2) + np.trace(C1 + C2 - 2 * np.real(sqrtm(C1 @ C2)))
d = 64; A = rng.standard_normal((d, d)) / np.sqrt(d); C = A @ A.T + 0.1 * np.eye(d); mu = np.zeros(d)
for N in (500, 5000, 50000):
    X1 = rng.multivariate_normal(mu, C, N); X2 = rng.multivariate_normal(mu, C, N)
    print(f"Q7 N={N:>5}: FID between two samples of the same Gaussian = {fid(X1.mean(0), np.cov(X1.T), X2.mean(0), np.cov(X2.T)):.3f} (true value 0)")
```

**Q10 (math). "Prove that asynchronous Hopfield dynamics converge, and say why synchronous updates may not."** With $W$ symmetric and $W_{ii}=0$, flipping unit $i$ changes $E=-\frac12s^\top Ws$ by $\Delta E=-\Delta s_i\sum_jW_{ij}s_j=-\Delta s_ih_i$; the zero diagonal removes the self-term and symmetry makes the two cross terms equal. The update sets $s_i=\mathrm{sign}(h_i)$, so $\Delta s_ih_i\ge0$ and the energy does not increase; with finitely many states and ties broken consistently, the dynamics stop at a fixed point. Under synchronous updates all units change at once and the single-unit argument fails; the network can cycle between two states, for example two units with negative coupling that flip together forever.

**Q11 (depth). "In what sense is softmax attention a Hopfield network update?"** The modern Hopfield energy $-\beta^{-1}\log\sum_\mu e^{\beta x_\mu^\top\xi}+\frac12\Vert\xi\Vert^2$ is a concave plus a convex function, and the concave-convex procedure gives $\xi\leftarrow X^\top\mathrm{softmax}(\beta X\xi)$, which decreases the energy. This is attention with query $\xi$ and the stored patterns as keys and values. Large $\beta$ retrieves a single pattern in one step, with capacity exponential in the dimension for separated patterns; small $\beta$ averages patterns. The view explains why attention can act as a content-addressable memory and why the temperature controls whether it retrieves or mixes.

**Q12 (depth). "Why is contrastive divergence biased, and when does the bias matter?"** The exact gradient needs the model expectation $`\mathbb{E}_p[vh^\top]`$, a sample from the equilibrium distribution. CD-$`k`$ replaces it with the state of a $k$-step Gibbs chain started at the data, which is close to the data distribution rather than the model's; the update is not the gradient of any objective. The bias is small when the chain mixes in a few steps and large when the energy landscape has high barriers, which develops as the weights grow; then CD learns a model with spurious modes far from the data that the short chains never visit. Persistent chains, more steps, or tempering reduce it, and the exact computation on a small RBM shows the cosine to the true gradient falling from 0.999 to 0.82 as the weights are scaled up.

```python
# Checks for Q10-Q12.
import numpy as np
# Q10: two units with negative coupling flip together forever under synchronous updates.
W = np.array([[0., -1.], [-1., 0.]]); s = np.array([1, 1]); states = [tuple(s)]
for _ in range(4): s = np.where(W @ s >= 0, 1, -1); states.append(tuple(s))
print("Q10 synchronous trajectory:", states)
# Q11: attention output equals the Hopfield update; small beta averages, large beta retrieves.
rng = np.random.default_rng(2); X = rng.normal(size=(50, 16)); X /= np.linalg.norm(X, axis=1, keepdims=True)
q = X[7] + 0.1 * rng.normal(size=16)
for beta in (1., 50.):
    a = np.exp(beta * X @ q - (beta * X @ q).max()); a /= a.sum(); xi = X.T @ a
    print(f"Q11 beta={beta}: largest attention weight {a.max():.3f}, cosine to the stored pattern {xi @ X[7] / np.linalg.norm(xi):.3f}")
```

**Q13 (math). "Your β-VAE with a Gaussian decoder uses only a few of its latent dimensions. Is that an optimisation failure?"** Not necessarily, and the linear VAE shows why. With decoder noise $\sigma^2$ and KL weight $\beta$, the optimum along a principal direction of data variance $\lambda$ has decoder weight $w^2=(\lambda-\beta\sigma^2)^+$ and posterior variance $\min(1,\beta\sigma^2/\lambda)$: every direction with $\lambda\le\beta\sigma^2$ is collapsed at the global optimum, because encoding it costs $\frac12\log(\lambda/\beta\sigma^2)$ nats of rate for a reconstruction gain the assumed noise level does not reward. The test is to compare the per-dimension KL with the data spectrum and the effective noise level $\beta\sigma^2$; if the switched-off dimensions are exactly those below the threshold, the cure is a smaller $\beta$ or a learned decoder variance, not a training trick. If informative dimensions are off, the cause is dynamic (lagging inference network, which aggressive encoder updates fix) or a decoder powerful enough to model the data without $z$ (which needs a weaker decoder, free bits or a different objective). The same calculation shows the linear $\beta$-VAE traces the Gaussian rate–distortion curve by reverse water-filling with water level $\beta\sigma^2$.

**Q14 (math). "Why does training the encoder with a large-$`K`$ IWAE bound make it worse, and what fixes it?"** By the delta method, $\mathcal L_K\approx\log p(x)-\mathrm{Var}(w)/(2Kp(x)^2)$, so the encoder affects the bound only through a term of order $1/K$, while the Monte Carlo noise of its gradient estimate decreases only like $1/\sqrt K$; the encoder's signal-to-noise ratio therefore falls like $1/\sqrt K$, whereas the decoder's gradient tends to $\nabla\log p(x)$ and its ratio grows like $\sqrt K$ (Rainforth et al., 2018). The doubly reparameterised estimator removes the high-variance score-function term by reparameterising it again, giving $\sum_k\tilde w_k^2\thinspace\partial_z\log w_k\thinspace\partial_\phi z_k$, whose ratio grows with $K$. Alternatives are to train the encoder with a smaller $K$ than the decoder or to mix bounds (PIWAE, MIWAE, CIWAE). The laboratory shows the three rates on a conjugate Gaussian model: 64 times more samples multiply the decoder ratio by 8.3, divide the standard encoder ratio by about 10, and multiply DReG's by 6.7.

**Q15 (depth). "Do GANs drop modes because the Jensen–Shannon divergence is mode seeking?"** Only partly. Forward KL is mass covering and reverse KL is mode seeking, for reasons visible in where each takes its expectation. JS is symmetric and bounded, and on a two-mode target its global minimiser over single Gaussians can be the covering fit: in the laboratory the covering fit has JS 0.201 and the fit to one mode 0.216, which is only a local minimum. The mode seeking seen in practice comes from the non-saturating generator loss, whose divergence at the optimal discriminator is $\mathrm{KL}(p_g\Vert p_{\text{data}})-2\mathrm{JS}$ and so contains the reverse KL, and from the game dynamics, in which the generator chases a momentary discriminator. A precise answer separates the divergence at the optimum from the objective actually optimised and from the optimisation path.

**Q16 (depth). "A perfect generator scores precision 0.95 in your metric. Is the metric broken?"** The improved precision and recall estimate each distribution's support by a union of $k$-nearest-neighbour balls, which systematically misses the tails: a sample from the true distribution that falls beyond the outermost real points is outside every ball. In the laboratory a generator identical to the data scores precision 0.946 and recall 0.957 with $k=5$ in 8 dimensions. Density and coverage, which use the real balls only and normalise by $k$, behave better at this point (density 1.007), and coverage is robust to generated outliers. The practical rules are to compare models only at the same $k$, sample size and feature extractor, to report the value for a held-out real set against the training set as a reference, and to use an unbiased kernel distance (KID, CMMD) when a single number is needed, since FID's bias depends on the sample size.

**Q17 (breadth). "What is a deep belief network, and why did layer-wise pretraining stop being used?"** A DBN is a generative model whose top two layers form an RBM and whose lower layers are directed sigmoid connections down to the data. It is trained greedily: an RBM on the data, then another RBM on the first one's hidden probabilities, and so on; each added layer, initialised from the transposed weights below, cannot decrease a variational lower bound on the data log-likelihood. The stack then initialises a deep network that is fine-tuned by backpropagation, which helped most with scarce labels and deep sigmoid networks. ReLUs, good initialisation, normalisation, dropout and large labelled datasets made random initialisation work, and contrastive or masked self-supervised pretraining replaced RBMs as the way to use unlabelled data. Do not confuse it with a deep Boltzmann machine, which is undirected at every layer.

```python
# Checks for Q13-Q16.
import numpy as np
lam, c = np.array([4.0, 2.0, 1.0, 0.6, 0.3, 0.1]), 0.5          # data spectrum and beta * sigma^2
print("Q13 active directions:", int((lam > c).sum()), " rate (nats):", round(0.5 * np.log(np.maximum(lam / c, 1)).sum(), 4),
      " expected squared error:", np.minimum(lam, c).sum())
rng = np.random.default_rng(2208)                                   # Q14: delta method for the IWAE gap
w = np.exp(rng.normal(-0.5, 1.0, size=(20000, 50)))                 # log-normal weights with mean 1
gap = 0.0 - np.log(w.mean(1)).mean()
print("Q14 log p - L_K for K=50:", round(gap, 4), " delta-method prediction:", round(w.var() / (2 * 50), 4))
```

## Exercises

**Exercise 22.1.** Show that $\sigma^2-\log\sigma^2-1\ge0$ with equality only at $\sigma=1$.

*Solution.* Let $u=\sigma^2>0$ and $g(u)=u-\log u-1$; $g'(u)=1-1/u$ vanishes at $u=1$, $g''(u)=1/u^2>0$, and $g(1)=0$.

**Exercise 22.2.** A VAE on $28\times28$ images uses `F.mse_loss(x_hat, x)` (mean over pixels) plus the summed KL. What implicit weighting does this choose, and what goes wrong?

*Solution.* The reconstruction is divided by 784 relative to the summed form, which is equivalent to multiplying the KL by 784 (or using a decoder variance of 392 instead of $\frac12$). The KL dominates, latents carry little information, reconstructions are blurry, and posterior collapse is likely.

**Exercise 22.3.** Prove that the IWAE bound with $K$ samples is at least the ELBO.

*Solution.* By Jensen, $\mathbb{E}[\log\frac1K\sum_kw_k]\ge\frac1K\sum_k\mathbb{E}[\log w_k]=\mathbb{E}[\log w_1]$, which is the ELBO with $w=p(x,z)/q(z\mid x)$.

**Exercise 22.4.** Why is the forward-KL objective of maximum likelihood "mass-covering", and how does that relate to blurry or low-quality samples?

*Solution.* $D_{\mathrm{KL}}(p_{\text{data}}\Vert p_\theta)$ is infinite if $p_\theta$ assigns zero density where data exist, so the model must spread mass over all data regions, including the gaps between modes when its family is too restrictive; samples drawn from those gaps look implausible.

**Exercise 22.5.** Estimate the variance of the crosstalk term in the local field of a Hopfield network at a stored pattern, and use it to explain why the capacity is proportional to $N$.

*Solution.* At pattern $\xi^1$, $h_i\xi_i^1=\frac{N-1}{N}+\frac1N\sum_{\mu\ne1}\sum_{j\ne i}\xi_i^1\xi_i^\mu\xi_j^\mu\xi_j^1$. The double sum has about $(P-1)(N-1)$ independent $\pm1$ terms, so the crosstalk has variance about $P/N$. A bit flips when the crosstalk is below $-1$, so the error rate depends on $P/N$ only, and keeping it small requires $P$ proportional to $N$.

**Exercise 22.6.** Derive $p(h_j=1\mid v)=\sigma(c_j+v^\top W_{:j})$ for an RBM and the closed-form free energy.

*Solution.* $p(h\mid v)\propto\exp(\sum_jh_j(c_j+v^\top W_{:j}))=\prod_j\exp(h_ja_j)$ with $a_j=c_j+v^\top W_{:j}$, a product of independent Bernoulli factors with $p(h_j=1)=e^{a_j}/(1+e^{a_j})=\sigma(a_j)$. Summing $e^{-E}$ over $h$ gives $e^{b^\top v}\prod_j(1+e^{a_j})$, so $F(v)=-b^\top v-\sum_j\log(1+e^{a_j})$.

**Exercise 22.7.** In a modern Hopfield network with unit-norm patterns whose pairwise cosine is at most $m<1$, how large must $\beta$ be for one update from a query equal to pattern 1 to put weight at least $1-\delta$ on pattern 1, with $P$ patterns?

*Solution.* The weight on pattern 1 is $1/(1+\sum_{\mu\ne1}e^{\beta(x_\mu^\top x_1-1)})\ge1/(1+(P-1)e^{-\beta(1-m)})$. This is at least $1-\delta$ when $(P-1)e^{-\beta(1-m)}\le\delta/(1-\delta)$, that is $\beta\ge\frac{1}{1-m}\log\frac{(P-1)(1-\delta)}{\delta}$. The required inverse temperature grows only logarithmically with the number of patterns, the source of the exponential capacity.

**Exercise 22.8.** A linear $\beta$-VAE is trained on data whose covariance has eigenvalues $(5,3,1)$, with decoder variance $\sigma^2=1$ and $\beta=2$. Which latent directions are active, what is the rate, and what is the expected squared reconstruction error?

*Solution.* The water level is $\beta\sigma^2=2$, so the directions with eigenvalues 5 and 3 are active and the third collapses. The rate is $\frac12\log(5/2)+\frac12\log(3/2)\approx0.458+0.203=0.661$ nats, and the expected squared error is $2+2+1=5$: the water level on each active direction plus the full variance of the collapsed one.

**Exercise 22.9.** Derive the KL divergence of NVAE's residual posterior $\mathcal N(\mu_p+\Delta\mu,\sigma_p^2\Delta\sigma^2)$ from its prior $\mathcal N(\mu_p,\sigma_p^2)$, and say why the parameterisation helps.

*Solution.* For univariate Gaussians, $\mathrm{KL}(\mathcal N(m_1,s_1^2)\Vert\mathcal N(m_2,s_2^2))=\log\frac{s_2}{s_1}+\frac{s_1^2+(m_1-m_2)^2}{2s_2^2}-\frac12$. With $m_1-m_2=\Delta\mu$, $s_1=\sigma_p\Delta\sigma$ and $s_2=\sigma_p$ this is $-\log\Delta\sigma+\frac{\Delta\sigma^2}{2}+\frac{\Delta\mu^2}{2\sigma_p^2}-\frac12$, the formula in the text. The prior's own parameters cancel except in the scale of $\Delta\mu$, so the encoder only has to learn a correction relative to the prior, and the KL stays small and smooth when the prior moves during training.

**Exercise 22.10.** An FSQ tokenizer uses levels $(8,8,8,5,5,5)$ and produces a $16\times16$ grid of tokens per image. How large is the implicit codebook, how many bits does one image use, and how does that compare with TiTok's 32 tokens at the same codebook size?

*Solution.* The codebook has $8^3\cdot5^3=64{,}000$ entries, $\log_264{,}000\approx15.97$ bits per token, so a grid of 256 tokens carries about 4,088 bits and 32 tokens about 511 bits. The generator's sequence is eight times shorter for the one-dimensional tokenizer, which is its point; whether 511 bits suffice is an empirical question about reconstruction and generation quality.

**Exercise 22.11.** Show that subtracting a constant baseline $b$ from $f$ leaves the score-function estimator unbiased, and derive the variance-minimising $b$ for one coordinate.

*Solution.* $\mathbb E_q[b\thinspace\nabla\log q]=b\int\nabla q=b\thinspace\nabla\int q=0$. The second moment of coordinate $j$ is $\mathbb E[(f-b)^2s_j^2]$, a convex quadratic in $b$ whose derivative $-2\mathbb E[(f-b)s_j^2]$ vanishes at $b_j^\ast=\mathbb E[fs_j^2]/\mathbb E[s_j^2]$; the mean is unchanged, so this minimises the variance.

**Exercise 22.12.** Show that an RBM over $(h^1,h^2)$ with weights $W^\top$ and biases swapped has the same marginal over $h^1$ as the first RBM over $(v,h^1)$ has over its hidden layer, and explain why this makes the DBN bound tight when the second layer is added.

*Solution.* The first RBM has $p(v,h^1)\propto\exp(v^\top Wh^1+b^\top v+c^\top h^1)$, so its marginal is $p(h^1)\propto e^{c^\top h^1}\prod_i(1+e^{b_i+W_{i:}h^1})$. An RBM over $(h^1,h^2)$ with energy $-(h^{2\top}W^\top h^1+c^\top h^1+b^\top h^2)$, i.e. $h^2$ playing the role of $v$, has $p(h^1)\propto e^{c^\top h^1}\sum_{h^2}e^{h^{2\top}(W^\top h^1+b)}=e^{c^\top h^1}\prod_i(1+e^{b_i+W_{i:}h^1})$, the same function. Replacing the first RBM's implicit prior on $h^1$ by this RBM therefore leaves the model distribution unchanged, so with $q=p_1(h^1\mid v)$, the exact posterior, the bound equals $\log p(v)$ at that moment; training the second RBM then increases $\mathbb E_q[\log p(h^1)]$ and hence the bound.

## Fundamentals and follow-up

### Latent variables and marginalization

**Fundamentals.** A latent variable has two equally likely states. The conditional probability of observing a particular output is 0.2 in the first state and 0.8 in the second. What is the output's marginal probability?

**Follow-up.** The model above uses an approximate posterior that puts probability $1/2$ on each latent state. Compute the true posterior. What assumption would make the equal-weight approximate posterior exact?

### Worked solutions

**Fundamentals.** Sum the joint probabilities over the two states to obtain $0.5\cdot0.2+0.5\cdot0.8=0.5$.

**Follow-up.** The joint probabilities with the observation are 0.1 and 0.4. Dividing by their sum gives posterior probabilities 0.2 and 0.8. With equal priors, the posterior would remain equal if the observation were equally probable under both states, since likelihood and prior jointly determine each state's weight.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

*Understanding Deep Learning*, chapters 14 to 17 ([B01](source:B01)), covers generative models, VAEs, and flows with clear figures; Murphy's *Probabilistic Machine Learning: Advanced Topics*, the chapters on variational autoencoders and generative models ([B04](source:B04)), gives a thorough treatment; *Dive into Deep Learning* ([B02](source:B02)) includes implementations. Primary sources: Kingma and Welling, "Auto-encoding variational Bayes" (2014); Rezende, Mohamed, and Wierstra (2014); Burda, Grosse, and Salakhutdinov, "Importance weighted autoencoders" (2016); Cremer, Li, and Duvenaud (2018) on inference gaps; Higgins et al. (2017) for $\beta$-VAE; Alemi et al., "Fixing a broken ELBO" (2018); Bowman et al. (2016) on posterior collapse in text VAEs; Locatello et al. (2019) on disentanglement; Vahdat and Kautz, "NVAE" (2020); van den Oord, Vinyals, and Kavukcuoglu, "Neural discrete representation learning" (2017); Jang, Gu, and Poole (2017) and Maddison, Mnih, and Teh (2017) for Gumbel-softmax. Hopfield and Boltzmann machines: Hopfield, "Neural networks and physical systems with emergent collective computational abilities" (PNAS 1982); Amit, Gutfreund, and Sompolinsky, "Storing infinite numbers of patterns in a spin-glass model of neural networks" (PRL 1985); Krotov and Hopfield, "Dense associative memory for pattern recognition" (NeurIPS 2016); Demircigil et al., "On a model of associative memory with huge storage capacity" (J. Stat. Phys. 2017); Ramsauer et al., "Hopfield networks is all you need" (ICLR 2021); Hinton, "Training products of experts by minimizing contrastive divergence" (Neural Computation 2002); Tieleman, "Training restricted Boltzmann machines using approximations to the likelihood gradient" (ICML 2008); Sutskever and Tieleman, "On the convergence properties of contrastive divergence" (AISTATS 2010); Hinton, Osindero, and Teh, "A fast learning algorithm for deep belief nets" (Neural Computation 2006).
