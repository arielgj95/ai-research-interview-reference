# Generative modelling and variational autoencoders

Suppose we want a model that can draw new pictures of simple shapes. One way to do it has two steps. First choose things that nobody will see directly in the finished picture: a centre, a size, an angle. Then draw the picture from these choices. A **latent variable** plays the role of such a hidden choice. "Latent" only means hidden. A variational autoencoder uses this construction even when its hidden numbers have no names that a person could give them.

Drawing a picture from known hidden values is one task. The other task goes backwards: given a real picture, which hidden values are plausible? Training needs both. The central calculation of this chapter is a number that we *can* compute, that is never larger than the number we really want, and that connects the two tasks. It is called the evidence lower bound.

The chapter starts with a model so small that every quantity fits on a sheet of paper. We then give each of these quantities a name, and we follow the same small model, and its continuous twin, through the bound, the gap, the gradient, and the ways in which training fails. After that come models with discrete hidden codes, the tokenizers that turn images into tokens, the question of how to judge a generative model, and the older family of energy-based models, which leads to Hopfield networks and Boltzmann machines.

**What you should know.** You need conditional probability, Bayes' rule, the mean and the variance, the Gaussian distribution, and the idea of an expectation (Chapter 3). You also need to know that a network is trained by following the gradient of a loss (Chapters 2 and 13). Everything about generative models is built here. "log" is the natural logarithm, so information is measured in **nats**. One nat is $1/\ln2\approx1.443$ bits.

**The letters of this chapter.**

| Symbol | Meaning |
|---|---|
| $x$ | one observation, for example an image with $D$ numbers |
| $z$ | the latent variable, with $J$ numbers or with a few discrete values |
| $p(z)$ | the prior: how $z$ is drawn when the model generates |
| $p_\theta(x\mid z)$ | the decoder, a network with weights $\theta$ |
| $p_\theta(x)$ | the evidence, or marginal likelihood: the probability of $x$ with $z$ summed out |
| $p_\theta(z\mid x)$ | the posterior: which $z$ is plausible after we saw $x$ |
| $q_\phi(z\mid x)$ | the encoder, an approximation of the posterior, with weights $\phi$ |
| $p_{\text{data}}(x)$ | the unknown distribution from which the training data come |
| $\beta$ | the weight of the KL term, and from the Hopfield section on an inverse temperature |

## A generative model small enough for paper

### Two boxes and one coin

There are two boxes. Box 0 contains a coin that shows heads with probability $1/4$. Box 1 contains a coin that shows heads with probability $3/4$. Somebody picks a box at random, throws the coin from it, and tells us only the result. We write $z$ for the box, which stays hidden, and $x$ for the result, with $x=1$ for heads.

*Generating* is easy. Draw $z$, then draw $x$ given $z$. This order, from the causes to the effect, is called **ancestral sampling**.

*Evaluating* is a second question: how probable is the observation $x=1$ under this model? We do not know the box, so we add up both possibilities:

```math
p(x=1)=\underbrace{\tfrac12\cdot\tfrac14}_{\text{box 0}}+\underbrace{\tfrac12\cdot\tfrac34}_{\text{box 1}}=\tfrac18+\tfrac38=\tfrac12 .
```

This number is the **evidence**, or **marginal likelihood**. "Marginal" means that the hidden variable was summed out. The two products $1/8$ and $3/8$ are the joint probabilities $p(x=1,z)=p(z)\thinspace p(x=1\mid z)$.

*Inferring* is the third question: we saw heads, so which box was it? Bayes' rule divides each joint probability by their sum:

```math
p(z=0\mid x=1)=\frac{1/8}{1/2}=\frac14,\qquad p(z=1\mid x=1)=\frac{3/8}{1/2}=\frac34 .
```

This is the **posterior**. Before the throw both boxes were equally likely. After heads, box 1 is three times as likely as box 0.

Everything in this chapter is one of these three questions, asked about models in which the sum is too long to write down.

### The same model with a continuous hidden value

Now let the hidden value be a real number. We take

```math
z\sim\mathcal N(0,1),\qquad x\mid z\sim\mathcal N(wz,\sigma^2),
```

which says: draw a standard Gaussian number, multiply it by $w$, and add noise with standard deviation $\sigma$. We use $w=2$, $\sigma=1$, and we observe $x=1.5$. This **linear-Gaussian model** is our second companion.

*Evidence.* We can write $x=wz+\sigma\epsilon$ with a second standard Gaussian number $\epsilon$ that is independent of $z$. A sum of independent Gaussian numbers is Gaussian, and the variances add. So $x\sim\mathcal N(0,w^2+\sigma^2)=\mathcal N(0,5)$, and

```math
\log p(x)=-\tfrac12\log(2\pi\cdot5)-\frac{1.5^2}{2\cdot5}=-1.7237-0.2250=-1.9487 .
```

*Posterior.* Bayes' rule says that the posterior is proportional to prior times likelihood. We collect the exponent as a function of $z$:

```math
-\frac{z^2}{2}-\frac{(x-wz)^2}{2\sigma^2}
=-\frac12\Big(1+\frac{w^2}{\sigma^2}\Big)z^2+\frac{wx}{\sigma^2}z+\text{const}.
```

A Gaussian with mean $m$ and variance $s^2$ has the exponent $-\frac{z^2}{2s^2}+\frac{m}{s^2}z+\text{const}$. We compare the two. The factor of $z^2$ gives $1/s^2=1+w^2/\sigma^2=(\sigma^2+w^2)/\sigma^2$. The factor of $z$ gives $m=s^2\thinspace wx/\sigma^2$. Therefore

```math
z\mid x\sim\mathcal N\Big(\frac{wx}{w^2+\sigma^2},\ \frac{\sigma^2}{w^2+\sigma^2}\Big)=\mathcal N(0.6,\ 0.2).
```

Without noise we would say $z=1.5/2=0.75$. The posterior mean 0.6 is a little closer to zero, because the prior says that values near zero are more common. The variance dropped from 1 to 0.2: the observation told us a lot about $z$.

### Why the sum becomes impossible

With two boxes the evidence is a sum of two terms. With a latent vector of $J$ numbers and a neural decoder it is the integral

```math
p_\theta(x)=\int p_\theta(x\mid z)\thinspace p(z)\thinspace dz,
```

and nobody can solve it on paper, because $p_\theta(x\mid z)$ contains a network. We could approximate the integral on a grid. With 10 points per coordinate and $J=20$ coordinates this needs $10^{20}$ network calls for one image.

The next idea is sampling. The integral is the average of $p_\theta(x\mid z)$ over draws from the prior, so draw many $z$ and average. This is unbiased, but it fails in practice, and it is important to see why. For a given image, almost every random $z$ decodes to a completely different image, and $p_\theta(x\mid z)$ is practically zero. The average is carried by a few lucky draws. In many dimensions the lucky draws never come.

The program tests this with the linear-Gaussian model, copied $d$ times: every coordinate has its own latent. The exact answer is known. We compare two estimates with 10,000 draws. The first draws from the prior. The second draws from a guide that is close to the posterior, only 20% wider in variance, and corrects for the difference with the weight $p(x,z)/q(z)$. This correction is **importance sampling** (Chapter 3): $\int p(x,z)\thinspace dz=\int q(z)\frac{p(x,z)}{q(z)}dz$, so the average of the weights under $q$ is again the evidence.

```python
# Averaging p(x|z) over draws from the prior: fine in 1 dimension, hopeless in 50.
import numpy as np


def evidence_by_prior_sampling(d, proposal, draws=10_000, repeats=200, w=2.0):
    rng = np.random.default_rng(d)
    x = rng.normal(size=d) * np.sqrt(w**2 + 1)        # one observation of the model
    exact = -0.5 * np.sum(x**2 / (w**2 + 1) + np.log(2 * np.pi * (w**2 + 1)))
    if proposal == "prior":
        m, v = np.zeros(d), 1.0
    else:                                             # a little wider than exact
        m, v = w * x / (w**2 + 1), 1.2 / (w**2 + 1)
    estimates = []
    for _ in range(repeats):
        z = m + np.sqrt(v) * rng.normal(size=(draws, d))
        log_w = (-0.5 * ((x - w * z)**2 + np.log(2 * np.pi)).sum(1)
                 - 0.5 * (z**2).sum(1)
                 + 0.5 * ((z - m)**2 / v + np.log(v)).sum(1))
        top = log_w.max()
        estimates.append(top + np.log(np.mean(np.exp(log_w - top))))
    return exact, np.mean(estimates) - exact


print("dimension  exact log p(x)   error with prior draws   error with guided draws")
for d in (1, 5, 20, 50):
    exact, err_prior = evidence_by_prior_sampling(d, "prior")
    _, err_guided = evidence_by_prior_sampling(d, "guided")
    print(f"{d:6d} {exact:16.2f} {err_prior:20.3f} {err_guided:24.4f}")
```

| Dimension $d$ | Exact $\log p(x)$ | Average error, draws from the prior | Average error, guided draws |
|---|---|---|---|
| 1 | -1.78 | 0.002 | 0.0002 |
| 5 | -10.58 | 0.004 | below 0.0001 |
| 20 | -40.44 | -3.152 | -0.0002 |
| 50 | -115.64 | -58.379 | 0.0003 |

In 50 dimensions, blind sampling misses the log-evidence by 58 nats. The guided estimate is almost exact with the same number of draws. The lesson is the idea of the whole chapter: **to evaluate or train a model with hidden variables, learn a guide that proposes good hidden values for each observation.** The guide is the encoder. The next sections define the goal, and then the guide enters.

## What "generative model" means

A generative model describes a distribution $p_\theta(x)$ that should match the data distribution $p_{\text{data}}(x)$. It can do so explicitly, with a formula for the density, or implicitly, with a program that draws samples but cannot tell how probable they are. A **conditional** generative model describes $p_\theta(x\mid c)$ for a condition $c$: a class label, a text prompt, or the beginning of a document.

Four questions sort all families. Can the model evaluate $p_\theta(x)$ exactly, approximately, or not at all? How fast can it sample? How is it trained? And which mistakes does its training objective forgive?

**Maximum likelihood** is the most common objective. We choose the weights that make the training data as probable as possible, which means that we maximize the average of $\log p_\theta(x)$ over the data. In the example of the two boxes, the data are coin results. If heads appear in half of the throws, any model with $p(x=1)=1/2$ has the largest likelihood. Note already now that this does not say which *hidden* story is right. A single fair coin without any boxes gives the same likelihood. We will need this remark when we discuss collapse.

### Autoregressive models

By the chain rule of probability, every distribution over a sequence can be written as a product of next-element predictions:

```math
p(x_{1:T})=p(x_1)\thinspace p(x_2\mid x_1)\cdots p(x_T\mid x_1,\ldots,x_{T-1})=\prod_{t=1}^Tp(x_t\mid x_{< t}).
```

Here $x_{< t}$ means all elements before position $t$. Nothing is approximated. An **autoregressive model** uses a network for each factor. This gives an exact likelihood, because each factor is a softmax or another normalized distribution, and a product of normalized conditional distributions is normalized automatically.

Take three bits with $p(x_1=1)=0.6$, then $p(x_2=1\mid x_1)=0.3$ or $0.8$ for $x_1=0$ or $1$, and $p(x_3=1\mid x_1,x_2)$ equal to 0.1, 0.5, 0.5 and 0.9 for the pasts 00, 01, 10 and 11. Then $p(1,1,1)=0.6\cdot0.8\cdot0.9=0.432$ and $p(0,0,0)=0.4\cdot0.7\cdot0.9=0.252$. The program checks that the eight products add up to 1 and that sampling one bit after the other produces these frequencies.

Training uses **teacher forcing**: every position is predicted from the *true* earlier elements. All positions can therefore be computed in one parallel pass (Chapters 15 and 16). Sampling is different. It is sequential, with one network call per element, because each element must exist before the next one can be predicted. Also, the model now conditions on its own outputs. Early mistakes lead it into pasts that it never saw in training. This is called **exposure bias**.

**The most probable sequence is not a typical one.** Suppose each of 100 tokens has a likely value with probability 0.9 and a rare value with probability 0.1. The single most probable sequence uses the likely value 100 times. Its probability is only $0.9^{100}\approx2.7\times10^{-5}$. Almost all sequences that we sample contain several rare values: with probability 0.936 there are between 5 and 15 of them. Each such sequence is less probable than the best one, but there are enormously many. This large group is called the **typical set**. It explains a surprise of text generation. A decoder that searches for the most probable text (beam search) finds something that no person would write: short, generic, or repetitive. Sampling with a temperature, or from the smallest set of tokens that holds for example 90% of the probability, stays close to typical text (Chapter 33). The same happens with Gaussian latents. The most probable point of $\mathcal N(0,I)$ in $J$ dimensions is the origin, but samples have a length near $\sqrt J$, because the expected squared length is $J$. In 100 dimensions a sample has length about 10 and is never near the origin.

```python
# An autoregressive model of three bits, and the typical set of a long sequence.
from itertools import product
from math import comb
import numpy as np


def autoregressive_bits():
    first = 0.6                                       # p(x1 = 1)
    second = {0: 0.3, 1: 0.8}                         # p(x2 = 1 | x1)
    third = {(0, 0): 0.1, (0, 1): 0.5, (1, 0): 0.5, (1, 1): 0.9}
    pick = lambda p, bit: p if bit else 1 - p
    joint = {(a, b, c): pick(first, a) * pick(second[a], b) * pick(third[a, b], c)
             for a, b, c in product((0, 1), repeat=3)}
    assert np.isclose(sum(joint.values()), 1)         # no normalizer is needed
    rng = np.random.default_rng(0)
    counts = dict.fromkeys(joint, 0)
    for _ in range(100_000):                          # ancestral sampling
        a = int(rng.random() < first)
        b = int(rng.random() < second[a])
        c = int(rng.random() < third[a, b])
        counts[a, b, c] += 1
    assert max(abs(counts[k] / 1e5 - joint[k]) for k in joint) < 0.005
    print("p(1,1,1) =", round(joint[1, 1, 1], 4),
          " p(0,0,0) =", round(joint[0, 0, 0], 4))


autoregressive_bits()
# 100 independent tokens; the likely word has probability 0.9 at every place.
number_rare = [comb(100, k) * 0.1**k * 0.9**(100 - k) for k in range(101)]
print("most probable sequence:", f"{number_rare[0]:.2e}",
      " P(5 to 15 rare words):", round(sum(number_rare[5:16]), 3))
```

### Autoregressive image and audio models: PixelCNN and WaveNet

Images and sounds have no natural reading order, so we choose one. Then we need a network whose output at position $t$ depends only on earlier positions, but which computes all outputs in one pass during training. The trick is to cut connections.

**PixelCNN** (van den Oord et al., 2016) reads pixels row by row, from left to right. It uses **masked convolutions**: the weights of the kernel that touch later pixels are set to zero. In the first layer the centre is also set to zero, because the output for a pixel must not see the pixel itself. In later layers the centre is allowed, since the features there no longer contain it. The output at each pixel is a softmax over the 256 intensities. PixelCNN++ replaces this by a mixture of logistic distributions whose probability is integrated over each intensity cell.

A stack of these plain masked convolutions has a **blind spot**. A $3\times3$ kernel moves information down only from the row above, and at most one column to the side per row. So the pixel one row up can be reached one column to the right, and two rows up two columns to the right, but not further. Pixels that lie far to the right in the nearby rows above are never seen, no matter how many layers we use. **Gated PixelCNN** repairs this with two stacks. A vertical stack looks at all rows above without any mask inside a row. A horizontal stack looks at the pixels to the left in the current row and receives the vertical stack as an additional input. The model also uses the gate $`\tanh(W_f\ast x)\odot\sigma(W_g\ast x)`$: one convolution computes features, the other one computes numbers between 0 and 1 that let them pass. Here $\ast$ is a convolution, $\odot$ multiplies element by element, and $\sigma$ is the sigmoid.

Sampling needs one network call per pixel and colour channel. For an image with 256 by 256 pixels and 3 channels this is $196{,}608$ calls. This price is the reason why later image models moved to compact latents, to diffusion, or to the parallel decoding of tokens.

**WaveNet** (van den Oord et al., 2016) generates sound sample by sample, 16,000 or more per second. It uses **dilated causal convolutions**. "Causal" means that the convolution is padded only on the left, so output $t$ sees inputs up to $t$. "Dilation $d$" means that the kernel skips $d-1$ inputs between its taps. A layer with kernel size $k$ and dilation $d$ extends the view into the past by $(k-1)d$ samples. If the dilations are $1,2,4,\ldots,2^{L-1}$, these extensions add up to $(k-1)(1+2+\cdots+2^{L-1})=(k-1)(2^L-1)$. With the current sample itself, the **receptive field** is

```math
1+(k-1)(2^L-1).
```

It grows exponentially with the number of layers $L$. Ten layers with kernel size 2 see 1,024 samples. That is 64 milliseconds at 16,000 samples per second, so WaveNet repeats the stack several times.

The output is again a softmax over 256 values. Before that, the amplitude $x\in[-1,1]$ is **companded** with the $\mu$-law

```math
f(x)=\mathrm{sign}(x)\thinspace\frac{\ln(1+\mu\lvert x\rvert)}{\ln(1+\mu)},\qquad\mu=255 .
```

It spends more of the 256 levels on quiet sounds, where the ear notices errors. For example, the quiet amplitude 0.01 becomes $\ln(3.55)/\ln(256)=0.228$, so the lowest 1% of the amplitude range receives almost 23% of the levels. Naive sampling is slow. Implementations store the activations that will be needed again. Parallel WaveNet distilled the slow model into a parallel one that its authors report to be more than 20 times faster than real time. Later systems model the discrete tokens of a neural codec with a Transformer (Chapters 52 and 159).

The program uses the gradient as a detector: an input pixel is seen exactly if the output has a nonzero derivative with respect to it. Look at the printed triangle that is missing on the right.

```python
# Which pixels can a stack of masked convolutions see? Ask the gradient.
import torch
import torch.nn.functional as F


def seen_pixels(stack, size=9, row=5, col=4, layers=6):
    image = torch.zeros(1, 1, size, size, requires_grad=True)
    stack(image, layers)[0, 0, row, col].backward()
    return (image.grad[0, 0] != 0).int()


def plain_stack(x, layers):
    # The first layer hides the centre; later layers may use it.
    for layer in range(layers):
        kernel = torch.ones(1, 1, 3, 3)
        kernel[0, 0, 1, 1 if layer == 0 else 2:] = 0
        kernel[0, 0, 2] = 0
        x = F.conv2d(x, kernel, padding=1)
    return x


def two_stacks(x, layers):
    # Vertical stack: all rows above. Horizontal stack: the row to the left.
    vertical = horizontal = x
    for layer in range(layers):
        above = F.conv2d(F.pad(vertical, (1, 1, 1, 0)), torch.ones(1, 1, 2, 3))
        if layer == 0:                                # rows above, not this one
            above = F.pad(vertical, (0, 0, 1, 0))[:, :, :-1]
        row = torch.tensor([[[[1.0, 0.0]]]]) if layer == 0 else torch.ones(1, 1, 1, 2)
        horizontal = F.conv2d(F.pad(horizontal, (1, 0)), row) + above
        vertical = above
    return horizontal


allowed = torch.zeros(9, 9, dtype=torch.int)
allowed[:5] = 1
allowed[5, :4] = 1
for name, stack in (("plain", plain_stack), ("two stacks", two_stacks)):
    seen = seen_pixels(stack)
    assert torch.all(seen <= allowed)                 # never the pixel or its future
    print(f"{name:10s} sees {int(seen.sum())} of {int(allowed.sum())} earlier pixels")
    if name == "plain":
        print("\n".join(" ".join(".#"[v] for v in line) for line in seen[:6].tolist()))


def wavenet_receptive_field(kernel, layers):
    x = torch.zeros(1, 1, 3000, requires_grad=True)
    y = x
    for layer in range(layers):
        d = 2**layer
        y = F.conv1d(F.pad(y, ((kernel - 1) * d, 0)), torch.ones(1, 1, kernel),
                     dilation=d)
    y[0, 0, -1].backward()
    return int((x.grad != 0).sum())


for kernel, layers in ((2, 10), (3, 6)):
    assert wavenet_receptive_field(kernel, layers) == 1 + (kernel - 1) * (2**layers - 1)
print("ten causal layers of kernel 2 see", wavenet_receptive_field(2, 10), "samples")
```

| Network | Result |
|---|---|
| Plain masked convolutions, 6 layers | sees 43 of 49 earlier pixels; the missing 6 are the blind spot |
| Vertical and horizontal stack | sees all 49 |
| Causal dilated convolutions, kernel 2, 10 layers | sees 1,024 samples, as the formula says |

The general recipe of autoregressive generation is always the same: choose an order, mask the network so that every output sees only its past, and train with teacher forcing.

### The other families in brief

**Variational autoencoders** add latent variables $z$ with a simple prior and a decoder $p_\theta(x\mid z)$. They are trained by maximizing a lower bound on the likelihood. Sampling takes one pass through the decoder. With a simple Gaussian decoder the images tend to be blurry, and we will see exactly why.

**Generative adversarial networks** train a generator $x=G(z)$ against a discriminator, a classifier that tries to tell real from generated samples (Chapter 23). They are implicit: they sample in one pass, but give no density. Their images are sharp. Training can be unstable, and the generator may produce only a part of the variety in the data. This is **mode collapse**, where a *mode* is a peak or a separate group of the distribution.

**Normalizing flows** push a simple distribution through an invertible network whose change of volume can be computed (Chapter 23). They give exact likelihoods. The price is that every layer must be invertible, so the latent has as many numbers as the data.

**Diffusion models** learn to reverse a gradual addition of noise. Training is a simple regression. Sampling needs many network calls, often dozens, or only a few after distillation (Chapter 24). **Flow matching** learns a velocity field along chosen paths from noise to data and is closely related.

**Energy-based models** define $p_\theta(x)\propto e^{-E_\theta(x)}$ with an arbitrary network $E_\theta$ that gives a low number, the *energy*, to plausible inputs. The factor that would make the probabilities sum to one is unknown, which makes training and sampling hard. They have their own section at the end of this chapter.

| Property | Autoregressive | VAE | GAN | Flow | Diffusion / flow matching |
|---|---|---|---|---|---|
| Likelihood | exact | lower bound | none | exact | bound, or via an ODE |
| Sampling cost | sequential, $T$ passes | one pass | one pass | one pass (some designs: $T$) | many passes |
| Training | maximum likelihood, stable | bound, stable | adversarial, unstable | maximum likelihood, stable | regression, stable |
| Sample quality (images) | good with a tokenizer | blurry with a simple decoder | sharp | moderate | very good |
| Coverage of the modes | good | good | may drop modes | good | good |
| Latent space | none | yes, low-dimensional | yes | same dimension as data | noise, same dimension |

The table describes tendencies and not laws. Modern systems combine the columns. A typical text-to-image model uses a VAE to compress images, a GAN loss to sharpen its decoder, and a diffusion or autoregressive model on the compressed codes.

### Fidelity versus diversity

A generator can fail in two different ways. Its samples may look wrong. This is a lack of **fidelity**, also called precision. Or its samples may look fine but always show the same few things. This is a lack of **diversity**, also called recall. A model that prints one perfect photograph of a cat again and again has perfect fidelity and almost no diversity. A model that prints random noise in half of the cases and otherwise covers the whole data set has good diversity and poor fidelity.

Maximum likelihood punishes missing diversity very strongly, because a real image with probability near zero costs an unlimited number of nats. It is much more tolerant towards bad samples. The next section derives this. Adversarial training has the opposite tendency. At sampling time one can also trade one for the other. A lower temperature, truncation of the latent, and guidance (Chapter 24) all give up diversity to gain fidelity. The section on evaluation shows how to measure the two separately.

## Which mistakes does training forgive?

Every family compares two distributions, the data and the model, and reduces some measure of their difference. If the model were flexible enough, all sensible measures would lead to the same perfect answer. Real models are not flexible enough, so the measure decides *which* error remains. Interviewers like this topic because it explains blurry images, dropped modes and the differences between VAEs, GANs and diffusion models with one idea.

### Two directions of the same divergence

The Kullback–Leibler divergence from $p$ to $q$ is

```math
D_{\mathrm{KL}}(p\Vert q)=\mathbb E_{x\sim p}\left[\log\frac{p(x)}{q(x)}\right].
```

It is zero only if the two distributions are equal, and positive otherwise (Chapter 3). The average runs over the *first* distribution. This small detail has large consequences.

Take three cells: a left mode, an empty valley, and a right mode. The target is $p=(0.49,\ 0.02,\ 0.49)$. Imagine a poor model that can only do one of two things. It can *cover* everything with one broad hill, $q_1=(0.25,\ 0.50,\ 0.25)$. Or it can sit on *one mode*, $q_2=(0.96,\ 0.02,\ 0.02)$.

*Forward KL: average over the target.* For the broad hill,

```math
D_{\mathrm{KL}}(p\Vert q_1)=2\cdot0.49\log\frac{0.49}{0.25}+0.02\log\frac{0.02}{0.50}=0.659-0.064=0.595 .
```

For the single mode, the right cell contributes $0.49\log(0.49/0.02)=1.567$, the left one $0.49\log(0.49/0.96)=-0.330$, and the sum is $1.238$. The forward KL prefers the broad hill. Half of the data lie in the right cell, and a model that calls them almost impossible is punished heavily.

*Reverse KL: average over the model.* Now the roles change:

```math
D_{\mathrm{KL}}(q_1\Vert p)=0.50\log\frac{0.50}{0.02}+2\cdot0.25\log\frac{0.25}{0.49}=1.609-0.336=1.273,
```

while $D_{\mathrm{KL}}(q_2\Vert p)=0.582$. The reverse KL prefers the single mode. The broad hill puts half of its samples into the valley, where the target says that nothing should be. The missing right mode costs little, because the model never goes there.

```python
# Forward and reverse KL on three cells: left mode, empty valley, right mode.
import numpy as np

target = np.array([0.49, 0.02, 0.49])
kl = lambda a, b: float(np.sum(a * np.log(a / b)))
cover = np.array([0.25, 0.50, 0.25])                  # a broad hill over everything
one_mode = np.array([0.96, 0.02, 0.02])               # sits on the left mode
print("candidate   KL(target||q)   KL(q||target)")
for name, q in (("cover", cover), ("one mode", one_mode)):
    print(f"{name:9s} {kl(target, q):12.3f} {kl(q, target):15.3f}")
assert kl(target, cover) < kl(target, one_mode)
assert kl(one_mode, target) < kl(cover, target)
```

In words: the forward KL is **mode covering**, also called mass covering. It says "never call a real example impossible". The reverse KL is **mode seeking**. It says "never produce something that is not real". Maximum likelihood uses the forward direction. Variational inference uses the reverse direction for the posterior, and we will meet it soon.

### What each family minimises

**Maximum likelihood is forward KL.** Write the average negative log-likelihood and add and subtract $\log p_{\text{data}}$:

```math
\mathbb E_{p_{\text{data}}}[-\log p_\theta(x)]=\underbrace{\mathbb E_{p_{\text{data}}}[-\log p_{\text{data}}(x)]}_{H(p_{\text{data}})}+D_{\mathrm{KL}}(p_{\text{data}}\Vert p_\theta).
```

The first term is the entropy of the data. It does not depend on $\theta$. So maximizing the likelihood is the same as minimizing the forward KL. Autoregressive models and flows do this exactly. A VAE minimizes an upper bound of it. Diffusion models minimize a bound too, which is a weighted sum over noise levels.

**One Gaussian for two modes.** Let us fit $q=\mathcal N(m,s^2)$ to a density $p$. Only one term of the forward KL depends on $q$:

```math
D_{\mathrm{KL}}(p\Vert q)=-H(p)+\tfrac12\log(2\pi s^2)+\frac{\mathbb E_p[(x-m)^2]}{2s^2}.
```

The derivative with respect to $m$ is $-\mathbb E_p[x-m]/s^2$. It is zero for $m=\mathbb E_p[x]$. The derivative with respect to $s^2$ is $\frac1{2s^2}-\frac{\mathbb E_p[(x-m)^2]}{2s^4}$. It is zero for $`s^2=\mathrm{Var}_p(x)`$. So the forward fit copies the mean and the variance. This is called **moment matching**.

Take the mixture $p=\frac12\mathcal N(-2,0.5^2)+\frac12\mathcal N(2,0.5^2)$. Its mean is 0. Its variance has two parts: $0.25$ inside each component, and $2^2=4$ from the distance of the components to the middle. The forward fit is therefore $\mathcal N(0,4.25)$. It puts 37% of its samples between $-1$ and $1$, where the data have only 2%. For images, such samples lie between the real images and look wrong.

The reverse fit sits on one component. There $p\approx q/2$, because the component has weight one half. So $D_{\mathrm{KL}}(q\Vert p)\approx\mathbb E_q[\log 2]=\log2=0.693$. The model pays 0.693 nats for ignoring half of the data, and nothing more.

**Jensen–Shannon.** The original GAN game leads, for a perfect discriminator, to the Jensen–Shannon divergence. It compares both distributions with their average $m=\frac12(p+q)$:

```math
\mathrm{JS}(p,q)=\tfrac12D_{\mathrm{KL}}(p\Vert m)+\tfrac12D_{\mathrm{KL}}(q\Vert m).
```

It is symmetric. It is also at most $\log2$: since $m\ge p/2$, the ratio $p/m$ is at most 2 everywhere, and the same holds for $q$. A missing mode therefore costs only a limited amount. It is often said that "GANs drop modes because of the divergence they minimise". This needs care. In the program below, the *best* single Gaussian for JS is the broad, covering one (JS 0.201). A fit on one mode has JS 0.216. It is only a local minimum, where a gradient method stops if it started off centre. Two other reasons explain dropped modes better. The generator loss used in practice, called non-saturating, corresponds to $D_{\mathrm{KL}}(p_\theta\Vert p_{\text{data}})-2\thinspace\mathrm{JS}$, which contains the mode-seeking reverse KL. And the generator plays against a discriminator that changes all the time (Chapter 23).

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

| Fit | Mean | Standard deviation | Samples in the gap | Forward KL | Reverse KL | JS |
|---|---|---|---|---|---|---|
| Forward KL | 0.000 | 2.062 | 0.372 | 0.724 | 2.098 | 0.201 |
| Reverse KL | 2.000 | 0.500 | 0.023 | 15.280 | 0.693 | 0.216 |
| JS, started near one mode | 2.000 | 0.501 | 0.023 | 15.259 | 0.693 | 0.216 |
| JS, started broad | 0.000 | 2.042 | 0.375 | 0.724 | 2.072 | 0.201 |

**The Fisher divergence and the bridge to diffusion.** The **score** of a density is the gradient of its logarithm, $\nabla_x\log p(x)$. It is an arrow that points towards more probable places. The Fisher divergence compares arrows instead of probabilities:

```math
F(p\Vert q)=\tfrac12\mathbb E_{x\sim p}\big\Vert\nabla\log p(x)-\nabla\log q(x)\big\Vert^2 .
```

Its advantage is that an unknown normalizing constant of $q$ disappears, because the gradient of a constant is zero. Its weakness appears with two modes that lie far apart. Inside each mode the arrows do not depend on how much weight the mode has. A model with the right shapes and the wrong weights, for example 90% and 10% instead of half and half, has a Fisher divergence near zero.

Noise repairs this. If we blur both distributions, the modes begin to overlap, and then their weights do influence the arrows. The following identity makes this precise. Let $p_t$ and $q_t$ be the densities of $x+\sqrt t\thinspace\epsilon$, that is, $p$ and $q$ after adding Gaussian noise of variance $t$. Then

```math
D_{\mathrm{KL}}(p\Vert q)=\int_0^\infty F(p_t\Vert q_t)\thinspace dt .
```

In words: matching the arrows at *every* noise level, with equal weight per unit of variance, is maximum likelihood. This is the reason why a diffusion model, which learns scores at all noise levels, has a bound on its likelihood (Chapter 24).

*Derivation.* Adding noise spreads a density like heat. In formulas, $\partial_tp_t=\frac12\Delta p_t$, where $\Delta$ is the sum of the second derivatives. The same equation holds for $q_t$. We differentiate the KL divergence $\int p_t\log\frac{p_t}{q_t}$ with the product rule. The change of $p_t$ in front of the logarithm gives the first integral below. The change of $p_t$ inside the logarithm gives $\int\partial_tp_t=0$, because the total mass stays 1. The change of $q_t$ gives the second integral:

```math
\frac{d}{dt}D_{\mathrm{KL}}(p_t\Vert q_t)=\int\tfrac12\Delta p_t\thinspace\log\frac{p_t}{q_t}\thinspace dx-\int\frac{p_t}{q_t}\thinspace\tfrac12\Delta q_t\thinspace dx .
```

Now integrate by parts. This moves one derivative to the other factor and changes the sign. We assume that the densities fall fast enough for the boundary terms to vanish. Write $r=\nabla\log\frac{p_t}{q_t}=\nabla\log p_t-\nabla\log q_t$. We also use $\nabla p_t=p_t\nabla\log p_t$ and $\nabla\frac{p_t}{q_t}=\frac{p_t}{q_t}r$. The first integral becomes $-\frac12\int p_t\thinspace\nabla\log p_t\cdot r$, and the second one, with its minus sign, $+\frac12\int p_t\thinspace\nabla\log q_t\cdot r$. Together this is $-\frac12\int p_t\Vert r\Vert^2=-F(p_t\Vert q_t)$. After a very long time both densities are the same wide hill, and the divergence is zero (this holds under mild conditions on the moments). So the divergence at time 0 is the sum of all later decreases, which is the identity.

*Check with numbers.* Let $p=\mathcal N(0,1)$ and $q=\mathcal N(1,1)$. The KL divergence of two Gaussians with equal variance is the squared distance of the means divided by twice the variance, here $1/2$. After noise of variance $t$ both variances are $1+t$, the scores are $-x/(1+t)$ and $-(x-1)/(1+t)$, and their difference is $1/(1+t)$ in absolute value. So $F=\frac1{2(1+t)^2}$, and $\int_0^\infty\frac{dt}{2(1+t)^2}=\frac12$. It agrees.

| Family | What training minimises | Consequence |
|---|---|---|
| Autoregressive, flow | the forward KL, exactly | covers all data; exact likelihood |
| VAE | an upper bound of the forward KL; the gap is a KL between posteriors | covers all data; blur comes from the simple decoder |
| GAN | original game: JS. Non-saturating: $D_{\mathrm{KL}}(p_\theta\Vert p_{\text{data}})-2\thinspace\mathrm{JS}$. WGAN: the Wasserstein-1 distance. $f$-GAN: an $f$-divergence | sharp samples; the non-saturating loss seeks modes |
| Energy-based model with score matching | the Fisher divergence | no normalizer needed; blind to the weights of separated modes |
| Diffusion | a weighted integral of Fisher divergences over noise levels | covers all data with the likelihood weights; other weights give up likelihood for sample quality |
| Noise-contrastive estimation | a logistic loss of data against noise | learns a density ratio; quality depends on the noise |

## Variational autoencoders

### From autoencoders to a generative model

An ordinary **autoencoder** consists of two networks. The encoder maps $x$ to a short code $z=e(x)$, and the decoder maps the code back, $\hat x=d(z)$. Training reduces the reconstruction error. The code must be short or restricted in another way. Otherwise the networks could simply copy the input.

This is not a generative model. Nothing says which codes are valid. If we train on digits and then decode a random code, we usually get garbage, because the codes of the training images may lie on thin curves with large empty regions between them.

A **variational autoencoder**, or VAE (Kingma and Welling, 2013; Rezende, Mohamed and Wierstra, 2014), starts from the other end. It first writes down how data are generated:

```math
z\sim p(z)=\mathcal N(0,I),\qquad x\sim p_\theta(x\mid z).
```

This is the model of the two boxes with a Gaussian vector in place of the box and a neural network in place of the two coins. The **decoder** network receives $z$ and returns the parameters of a distribution over $x$, for example the mean of every pixel. The evidence is the integral $p_\theta(x)=\int p_\theta(x\mid z)p(z)\thinspace dz$. We saw that this integral cannot be computed by blind sampling. So we add a guide: an **encoder** network that receives $x$ and returns a distribution $q_\phi(z\mid x)$, usually a Gaussian with mean $\mu_\phi(x)$ and with its own variance for each coordinate, $\sigma_\phi^2(x)$. It should put its mass where the posterior does.

So the VAE looks like an autoencoder with noise in the middle, but the roles differ. The decoder *is* the model. The encoder is a tool for training it and for analysing data.

### The evidence lower bound

We want to maximize $\log p_\theta(x)$, which we cannot compute. We now derive something computable that is never larger. We write $q(z)$ for the encoder's distribution for this one $x$.

*Step 1: insert the guide.* Multiply and divide by $q(z)$:

```math
\log p_\theta(x)=\log\int q(z)\thinspace\frac{p_\theta(x,z)}{q(z)}\thinspace dz=\log\mathbb E_{z\sim q}\left[\frac{p_\theta(x,z)}{q(z)}\right].
```

*Step 2: exchange the logarithm and the average.* The logarithm is concave: it bends downwards. So the logarithm of an average is at least the average of the logarithms. This is Jensen's inequality. For example, $\log\frac{1+4}{2}=0.916$, but $\frac{\log1+\log4}{2}=0.693$. We get

```math
\log p_\theta(x)\ \ge\ \mathcal L(x)=\mathbb E_{z\sim q}\big[\log p_\theta(x,z)-\log q(z)\big].
```

$\mathcal L(x)$ is the **evidence lower bound**, or **ELBO**. We need that $q$ gives no probability to values of $z$ that are impossible under the posterior. Otherwise the bound is $-\infty$, which is true but useless.

**How large is the gap?** Jensen's inequality tells us the direction but not the size. The product rule tells us both. Write $p_\theta(x,z)=p_\theta(x)\thinspace p_\theta(z\mid x)$. The first factor does not contain $z$, so it leaves the average:

```math
\mathcal L(x)=\log p_\theta(x)-\mathbb E_q\left[\log\frac{q(z)}{p_\theta(z\mid x)}\right]
=\log p_\theta(x)-D_{\mathrm{KL}}\big(q(z)\Vert p_\theta(z\mid x)\big).
```

This is an equation, not an inequality. **The gap is exactly the divergence from the guide to the true posterior.** It is the reverse direction of the KL, averaged over the guide. The bound is tight if and only if the guide equals the posterior.

**The form that we train.** The posterior is unknown, so we split the joint probability in the other way, $p_\theta(x,z)=p_\theta(x\mid z)\thinspace p(z)$. This gives

```math
\mathcal L(x)
=\underbrace{\mathbb E_{z\sim q}[\log p_\theta(x\mid z)]}_{\text{reconstruction term}}
-\underbrace{D_{\mathrm{KL}}\big(q(z)\Vert p(z)\big)}_{\text{prior term}} .
```

Everything here can be computed. The reconstruction term asks: if we encode $x$ and decode again, how probable is $x$? The prior term is a price. It measures how far the guide for this $x$ moved away from the prior, from which we draw at generation time. The two terms pull in different directions. A guide that points exactly at one $z$ helps the reconstruction but is expensive. A guide equal to the prior is free but says nothing about $x$.

**Example: the two boxes.** We saw heads. The evidence is $1/2$, so $\log p(x)=-0.6931$. We try guides that say "box 1 with probability $q_1$".

*The point guess*, $q_1=1$. The only $z$ is box 1, with joint probability $3/8$. So $\mathcal L=\log\frac38-\log1=-0.9808$. The gap is $\log\frac12-\log\frac38=\log\frac43=0.2877$. The omitted box contributes to the evidence, but this guide cannot see it.

*The undecided guide*, $q_1=1/2$. The reconstruction term is $\frac12\log\frac14+\frac12\log\frac34=-0.8370$. The prior term is zero, because the guide equals the prior. So $\mathcal L=-0.8370$, and the gap is $0.1438$.

*The posterior*, $q_1=3/4$. The reconstruction term is $\frac14\log\frac14+\frac34\log\frac34=-0.5623$, the prior term is $\frac14\log\frac{1/4}{1/2}+\frac34\log\frac{3/4}{1/2}=0.1308$, and $\mathcal L=-0.6931$. The gap is zero.

```python
# The two-box model: evidence, posterior and the bound for several choices of q.
import numpy as np


def two_box_model(q1):
    prior = np.array([0.5, 0.5])
    likelihood = np.array([0.25, 0.75])       # p(x = 1 | z) for z = 0 and z = 1
    joint = prior * likelihood
    evidence = joint.sum()
    posterior = joint / evidence
    q = np.array([1 - q1, q1])
    used = q > 0                              # 0 log 0 counts as 0
    kl = lambda a, b: np.sum(a[used] * np.log(a[used] / b[used]))
    reconstruction = np.sum(q * np.log(likelihood))
    bound = reconstruction - kl(q, prior)
    # First form of the bound, and the gap.
    assert np.isclose(bound, np.sum(q[used] * np.log(joint[used] / q[used])))
    assert np.isclose(np.log(evidence) - bound, kl(q, posterior))
    return reconstruction, kl(q, prior), bound, kl(q, posterior)


print("q(z=1)  reconstruction  KL to prior    ELBO  gap to log(1/2)")
for q1 in (0.0, 0.5, 0.75, 0.9, 1.0):
    rec, rate, bound, gap = two_box_model(q1)
    print(f"{q1:5.2f} {rec:14.4f} {rate:13.4f} {bound:9.4f} {gap:12.4f}")
```

| $q(z=1)$ | Reconstruction | Prior term | ELBO | Gap to $\log\frac12$ |
|---|---|---|---|---|
| 0.00 | -1.3863 | 0.6931 | -2.0794 | 1.3863 |
| 0.50 | -0.8370 | 0.0000 | -0.8370 | 0.1438 |
| 0.75 | -0.5623 | 0.1308 | -0.6931 | 0.0000 |
| 0.90 | -0.3975 | 0.3681 | -0.7656 | 0.0725 |
| 1.00 | -0.2877 | 0.6931 | -0.9808 | 0.2877 |

Look at the reconstruction column. It gets better and better towards $q_1=1$, but the best bound is at $3/4$. The best reconstruction does not give the best model of the data.

**The two jobs of the bound.** Rearranged, the equation is $\log p_\theta(x)=\mathcal L(x)+D_{\mathrm{KL}}(q\Vert p_\theta(z\mid x))$. If we change only the encoder, the left side is fixed, so raising $\mathcal L$ must lower the divergence. The encoder learns the posterior. If we change the decoder, raising $\mathcal L$ pushes a lower bound of the likelihood upwards. The EM algorithm (Chapter 10) does the same two jobs in turns: the E-step sets $q$ to the exact posterior, and the M-step changes $\theta$. A VAE does both at once, with an approximate posterior.

**What an imperfect guide does to the decoder.** For a fixed $q$, only $\log p_\theta(x,z)$ depends on $\theta$, so $\nabla_\theta\mathcal L=\mathbb E_q[\nabla_\theta\log p_\theta(x,z)]$. If $q$ is the exact posterior, this equals the true gradient $\nabla_\theta\log p_\theta(x)$. We test this on the parameter $a=p(x=1\mid z=1)$, whose value is $3/4$. The evidence is $\frac12\cdot\frac14+\frac12a$, so the derivative of its logarithm is $\frac{1/2}{1/2}=1$. The bound with the posterior gives $q_1/a=\frac{3/4}{3/4}=1$. Correct. With the undecided guide it gives $\frac{1/2}{3/4}=0.667$. The decoder learns with a wrong gradient. In general it is pulled towards models whose posteriors are easy for the guide. A restricted encoder does not only waste some nats. It distorts the model that we learn.

### An exact ELBO on a linear-Gaussian model

For the continuous companion, $z\sim\mathcal N(0,1)$ and $x\mid z\sim\mathcal N(wz,\sigma^2)$, we can write the bound for any Gaussian guide $q=\mathcal N(m,s^2)$. In the reconstruction term we need the average of $(x-wz)^2$ under $q$. Write $z=m+s\epsilon$ with a standard Gaussian $\epsilon$. Then $x-wz=(x-wm)-ws\epsilon$. Squared and averaged, the mixed term vanishes because $\epsilon$ has mean zero, and $\epsilon^2$ has mean 1:

```math
\mathbb E_q[\log p(x\mid z)]=-\tfrac12\log(2\pi\sigma^2)-\frac{(x-wm)^2+w^2s^2}{2\sigma^2}.
```

The prior term is $\frac12(m^2+s^2-1-\log s^2)$. We derive it in the next section.

Now put in $w=2$, $\sigma=1$, $x=1.5$ and the exact posterior $m=0.6$, $s^2=0.2$. The reconstruction term is $-0.9189-\frac{0.3^2+4\cdot0.2}{2}=-1.3639$. The prior term is $\frac12(0.36+0.2-1+1.6094)=0.5847$. The difference is $-1.9487$, exactly the log-evidence that we computed at the beginning. For every other $m$ and $s^2$ the bound is smaller, and the program at the end of this group of sections confirms that the missing amount is $D_{\mathrm{KL}}(q\Vert p(z\mid x))$.

The formulas also show how the uncertainty $s^2$ is chosen. The reconstruction term punishes it through $w^2s^2/(2\sigma^2)$: noise in $z$ becomes an error in $x$. The prior term rewards it through $\frac12\log s^2$. Setting the derivative of the bound to zero, $-\frac{w^2}{2\sigma^2}-\frac12+\frac1{2s^2}=0$, gives $s^2=\frac{\sigma^2}{w^2+\sigma^2}$, the posterior variance. If the decoder reacts strongly to $z$ (large $w$) or if the data have little noise (small $\sigma$), the encoder must be precise.

### The KL term in closed form

Start with one coordinate. The encoder says $\mathcal N(\mu,\sigma^2)$, and the prior is $\mathcal N(0,1)$. The two log densities are

```math
\log q(z)=-\tfrac12\log(2\pi)-\log\sigma-\frac{(z-\mu)^2}{2\sigma^2},\qquad
\log p(z)=-\tfrac12\log(2\pi)-\frac{z^2}{2}.
```

We subtract. The constant $-\frac12\log(2\pi)$ cancels:

```math
\log\frac{q(z)}{p(z)}=-\log\sigma-\frac{(z-\mu)^2}{2\sigma^2}+\frac{z^2}{2}.
```

Now we average over $z\sim q$. The average of $(z-\mu)^2$ is the variance $\sigma^2$, so the second term becomes $-\frac12$. The average of $z^2$ is $\mu^2+\sigma^2$, because the variance is $\mathbb E[z^2]-\mu^2$. With $\log\sigma=\frac12\log\sigma^2$ we get $\frac12(\mu^2+\sigma^2-\log\sigma^2-1)$. If the encoder treats the $J$ coordinates independently, the log densities are sums, and so is the divergence:

```math
D_{\mathrm{KL}}(q\Vert p)=\frac12\sum_{j=1}^J\big(\mu_j^2+\sigma_j^2-\log\sigma_j^2-1\big).
```

*Numbers.* For $\mu=0.6$ and $\sigma^2=0.2$ this is $0.5847$ nats, as above. For $\mu=0,\sigma=1$ it is zero. For $\mu=3,\sigma^2=0.01$ it is $\frac12(9+0.01+4.605-1)=6.31$ nats.

Read the terms as prices. Moving the mean away from zero costs $\mu^2/2$. Being very precise costs $-\frac12\log\sigma^2$, which grows without limit as $\sigma\to0$, but slowly: ten times smaller $\sigma$ costs $\log10=2.3$ nats more. This is the reason why the encoder stays blurred. A guide that points at a single value would cost infinitely much.

In code the encoder returns $\log\sigma^2$, often called `logvar`. Any real number is allowed there, and $\sigma=e^{\text{logvar}/2}$ is always positive.

### The decoder likelihood determines the loss

The reconstruction term is $\log p_\theta(x\mid z)$. Its form follows from the distribution that we choose for the pixels. "The VAE loss is squared error plus KL" hides this choice, and the hidden choice causes many failures.

**Gaussian decoder.** Let $\hat x=\mu_\theta(z)$ be the output of the network and let every one of the $D$ values have the same noise variance $\sigma^2$. Then

```math
-\log p_\theta(x\mid z)=\frac{\Vert x-\mu_\theta(z)\Vert^2}{2\sigma^2}+\frac D2\log(2\pi\sigma^2).
```

So we get a squared error, but with the weight $1/(2\sigma^2)$. The variance is an assumption about the data: how far may a real image differ from the decoder's output and still count as normal?

**Bernoulli decoder.** For binary pixels the decoder returns one logit per pixel, and the loss is the binary cross-entropy, computed from logits for stability. People also use it for grey values between 0 and 1. The numbers are then a useful loss, but not a likelihood of the grey values, because the Bernoulli distribution knows only 0 and 1.

**Categorical decoder.** A softmax over the 256 intensity levels of each pixel gives a proper probability for 8-bit images.

**Learned variance.** $\sigma$ can be one learned number, or one number per pixel. A lower limit is needed. If some pixels are constant in the data, for example a black border, the model can predict them exactly, and the likelihood grows without limit as $\sigma\to0$.

**Why Gaussian VAEs produce blurry samples.** Suppose the encoder's uncertainty is so large that two different images share the same region of the latent space. In the first image a certain pixel is black, $x=0$, and in the second it is white, $x=1$. The decoder sees the same $z$ and must return one number $m$. The average squared error is $\frac12\big(m^2+(1-m)^2\big)$. Its derivative is $2m-1$, so the best answer is $m=0.5$: grey. **With a squared error, the best prediction is the average of all possible answers, and the average of several sharp images is a blurry image.** The same happens in every model that predicts an uncertain image with a squared error. A sharper edge at the wrong place would cost more than a soft edge everywhere.

There is a second effect for *samples*. They start from the prior, and the prior may put mass on places where no training image was encoded. The decoder never learned what to do there. We come back to these holes below.

The remedies follow from the causes. A decoder that can express dependent pixels (autoregressive or diffusion) may choose *one* sharp answer. A perceptual or adversarial loss does not reward averages. A richer prior fills the holes, and more latent layers reduce the uncertainty that has to be averaged.

### A weighted loss is a choice of decoder noise

Most code contains something like `loss = squared_error + beta*kl`. Which model does it train? Let $S=\Vert x-\hat x\Vert^2$ be the *sum* of the squared errors over the $D$ values of one example. The true loss, without the constant, is

```math
\frac{S}{2\sigma^2}+\mathrm{KL}.
```

If we multiply a loss by a positive constant, its minimum stays at the same place. Multiplying by $2\sigma^2$ gives $S+2\sigma^2\thinspace\mathrm{KL}$. We compare this with $S+\beta\thinspace\mathrm{KL}$ and find $\sigma^2=\beta/2$. So `sum of squared errors + KL` assumes the noise variance $1/2$. For pixels between 0 and 1 that is enormous. A standard deviation of 0.71 means that black and white can hardly be told apart.

If the code uses the *mean* over the $D$ values, $S/D+\beta\thinspace\mathrm{KL}$, multiply by $D$ first: $S+D\beta\thinspace\mathrm{KL}$, so $\sigma^2=D\beta/2$. For a digit image with $D=784$ and $\beta=1$ this is a noise variance of 392. The model believes that pixels are pure noise and ignores the latent. Averaging *both* terms over the batch changes nothing, because it scales them equally.

**Practice.** An implementation averages the squared error over 784 pixels and adds $0.01$ times the KL of the example. You switch to summing the squared error. Which KL coefficient keeps the same objective, up to a common factor?

**Solution.** Multiply both terms by 784. The new coefficient is $7.84$. If you keep $0.01$ with the summed error, the relative KL price becomes 784 times smaller. Keep the reduction over the batch the same in both runs.

**A learned variance chooses the weight itself.** Now the term $\frac D2\log(2\pi\sigma^2)$ matters. Let $R$ be the expected squared error $\mathbb E[S]$, and write $s=\sigma^2$. The derivative of $\frac{R}{2s}+\frac D2\log s$ is $-\frac{R}{2s^2}+\frac{D}{2s}$. It vanishes at $s=R/D$, the mean squared error per value. So the best noise variance is the error that the decoder really makes. Rybkin, Daniilidis and Levine (2020) recommend such calibrated decoders and compute this variance directly. If $R$ can go to zero, $s$ follows it to zero and the likelihood explodes. This is the case that needs a lower limit.

### The reparameterization trick

We want the gradient of the bound with respect to the encoder weights $\phi$. The reconstruction term is $\mathbb E_{z\sim q_\phi}[f(z)]$ with $f(z)=\log p_\theta(x\mid z)$. The difficulty is that $\phi$ decides which $z$ we draw. Automatic differentiation can follow calculations, but a random draw is not a calculation with a derivative.

The trick is to separate the randomness from the parameters. Instead of drawing $z$ from $\mathcal N(\mu,\sigma^2)$, draw a standard Gaussian number and compute

```math
z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon,\qquad\epsilon\sim\mathcal N(0,I).
```

This $z$ has the right distribution. But now the random part $\epsilon$ does not depend on $\phi$, and $z$ is an ordinary function of $\mu$ and $\sigma$. So the derivative may move inside the average:

```math
\nabla_\phi\thinspace\mathbb E_{\epsilon}\big[f(\mu_\phi+\sigma_\phi\odot\epsilon)\big]=\mathbb E_\epsilon\big[\nabla_\phi f(\mu_\phi+\sigma_\phi\odot\epsilon)\big].
```

One draw of $\epsilon$ per example gives an unbiased estimate, and ordinary backpropagation computes it. The chain rule gives $\partial z/\partial\mu=1$ and $\partial z/\partial\sigma=\epsilon$.

*Example.* Let $f(z)=z^2$, $\mu=0.5$, $\sigma=1$. We draw $\epsilon=0.3$, so $z=0.8$ and $f'(z)=1.6$. The estimate of the derivative with respect to $\mu$ is $1.6$. The derivative with respect to $\sigma$ is estimated by $1.6\cdot0.3=0.48$. The exact average is $\mathbb E[z^2]=\mu^2+\sigma^2$, with the derivatives $2\mu=1$ and $2\sigma=2$. A single draw is noisy, but on average it is right.

The trick needs two things: a differentiable $f$, and a distribution that can be written as a smooth function of fixed noise. A discrete $z$ has no such form. If $\mu$ moves a little, a drawn class either stays the same or jumps.

### Two gradient estimators with very different variances

There is an older estimator that needs no derivative of $f$ at all. Differentiate the density instead of the sample. Because $\nabla q=q\nabla\log q$,

```math
\nabla_\phi\int f(z)q_\phi(z)\thinspace dz=\int f(z)\nabla_\phi q_\phi(z)\thinspace dz=\mathbb E_{z\sim q_\phi}\big[f(z)\thinspace\nabla_\phi\log q_\phi(z)\big].
```

This is the **score-function estimator**, called REINFORCE in reinforcement learning. For $q=\mathcal N(\mu,1)$ the derivative of $\log q=-\frac12(z-\mu)^2+\text{const}$ with respect to $\mu$ is $z-\mu$. So the estimate is $f(z)(z-\mu)$.

Compare the two for $f(z)=z^2$ at $\mu=0$, where the true derivative is 0. The reparameterized estimate is $2z=2\epsilon$, with variance 4. The score-function estimate is $z^2\cdot z=\epsilon^3$, with variance $\mathbb E[\epsilon^6]=15$. (The even moments of a standard Gaussian are $1,\ 3,\ 15$ for the powers 2, 4 and 6.) Both are right on average. The second is almost four times noisier.

In many dimensions the difference becomes dramatic. The program uses $f(z)=\Vert z\Vert^2$ with $\mu=0.5$ in each of $d$ coordinates, and asks only for the derivative with respect to the first coordinate, whose true value is 1.

```python
# Two unbiased estimates of one gradient: how the noise grows with the dimension.
import numpy as np

print("   d   variance, pathwise   variance, score function   with mean baseline")
for d in (1, 10, 100):
    eps = np.random.default_rng(d).normal(size=(200_000, d))
    z = 0.5 + eps                                     # z ~ N(0.5, I), f(z) = |z|^2
    f = (z**2).sum(1)
    pathwise = 2 * z[:, 0]                            # estimates of d/d mu_1 = 1
    score = f * eps[:, 0]
    baseline = (f - 1.25 * d) * eps[:, 0]             # E f = d (0.25 + 1)
    for estimate in (pathwise, score, baseline):
        assert abs(estimate.mean() - 1) < 5 * estimate.std() / np.sqrt(len(eps))
    print(f"{d:4d} {pathwise.var():16.2f} {score.var():24.1f} {baseline.var():22.1f}")
```

| $d$ | Pathwise (reparameterized) | Score function | Score function with mean baseline |
|---|---|---|---|
| 1 | 3.99 | 18.8 | 12.2 |
| 10 | 3.99 | 243.3 | 38.4 |
| 100 | 4.00 | 16,434.6 | 310.5 |

The pathwise estimate looks at the slope of $f$ in the first coordinate only. The other 99 coordinates do not matter. The score-function estimate multiplies the *whole* value of $f$, which contains the noise of all coordinates, by the noise of the first one. Subtracting the average of $f$, a **baseline**, removes the largest part of this and keeps the estimate unbiased, but it remains far noisier. This is why VAEs with continuous latents are easy to train with one sample per image.

### A VAE without a framework

We now put the pieces together for a model with a known answer. The data are points in the plane. The latent is one number, the decoder is $\mathcal N(zw,\sigma^2I)$ with a vector $w\in\mathbb R^2$, and the encoder is $\mathcal N(v^\top x,s^2)$. This is a VAE in which both networks are linear. The model for $x$ is Gaussian with covariance $ww^\top+\sigma^2I$. It is known as probabilistic PCA. Its best parameters are known: if the data covariance has the eigenvalues $\lambda_1>\lambda_2$, then $w$ points along the first eigenvector, $\sigma^2=\lambda_2$, and $\Vert w\Vert^2=\lambda_1-\lambda_2$. Then the model covariance has exactly the eigenvalues $\lambda_1$ and $\lambda_2$ of the data. The posterior variance is $\sigma^2/(\Vert w\Vert^2+\sigma^2)=\lambda_2/\lambda_1$.

The program computes all gradients by hand. Follow the line `d_z`: it is the derivative of the loss with respect to the sample. From there one path goes to $\mu$ with the factor 1, and one to the log-variance $c$ with the factor $\frac{\partial z}{\partial c}=\frac12e^{c/2}\epsilon$. That is the whole reparameterization trick.

```python
# A VAE without a framework: all gradients by hand, compared with the exact answer.
import numpy as np


def negative_elbo_and_grads(p, x, eps):
    """x: (n, 2). Decoder N(z w, s2 I), encoder N(x v, e^c). p = (w, log s2, v, c)."""
    w, log_s2, v, c = p[:2], p[2], p[3:5], p[5]
    s2, std, n = np.exp(log_s2), np.exp(c / 2), len(x)
    mu = x @ v
    z = mu + std * eps                                # reparameterized sample
    error = x - z[:, None] * w
    loss = np.mean((error**2).sum(1) / (2 * s2) + np.log(2 * np.pi * s2)
                   + 0.5 * (mu**2 + std**2 - c - 1))
    d_z = -(error @ w) / s2                           # d loss / d z, per example
    d_mu = d_z + mu                                   # dz/dmu = 1, plus the KL term
    d_w = -(z[:, None] * error).mean(0) / s2
    d_log_s2 = np.mean(1 - (error**2).sum(1) / (2 * s2))
    d_v = (x * d_mu[:, None]).mean(0)
    d_c = np.mean(d_z * eps * std / 2) + 0.5 * (std**2 - 1)
    return loss, np.array([*d_w, d_log_s2, *d_v, d_c])


rng = np.random.default_rng(6)
true_cov = np.array([[2.0, 1.2], [1.2, 1.5]])
data = rng.multivariate_normal([0, 0], true_cov, size=4000)
data -= data.mean(0)
# Check the hand-made gradient against finite differences.
p, eps = rng.normal(size=6), rng.normal(size=4000)
grad = negative_elbo_and_grads(p, data, eps)[1]
numeric = [(negative_elbo_and_grads(p + h, data, eps)[0]
            - negative_elbo_and_grads(p - h, data, eps)[0]) / 2e-5
           for h in 1e-5 * np.eye(6)]
assert np.allclose(grad, numeric, atol=1e-6)
p, m, v = np.array([0.1, 0.1, 0.0, 0.0, 0.0, 0.0]), np.zeros(6), np.zeros(6)
for t in range(1, 6001):                              # Adam with a falling step size
    x = data[rng.integers(0, 4000, 200)]
    g = negative_elbo_and_grads(p, x, rng.normal(size=200))[1]
    m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g**2
    p -= 0.02 * (1 - t / 6000) * m / (1 - 0.9**t) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
lam, vec = np.linalg.eigh(data.T @ data / 4000)       # lam[0] < lam[1]
w, s2 = p[:2], np.exp(p[2])
bound = -np.mean([negative_elbo_and_grads(p, data, rng.normal(size=4000))[0]
                  for _ in range(200)])
exact = -0.5 * (np.log(lam).sum() + 2 * np.log(2 * np.pi) + 2)
print("                 learned     exact optimum")
print(f"noise variance  {s2:8.4f}  {lam[0]:12.4f}")
print(f"squared length  {w @ w:8.4f}  {lam[1] - lam[0]:12.4f}")
print(f"direction match {abs(w @ vec[:, 1]) / np.sqrt(w @ w):8.4f}  {1:12.4f}")
print(f"encoder var     {np.exp(p[5]):8.4f}  {lam[0] / lam[1]:12.4f}")
print(f"ELBO per point  {bound:8.4f}  {exact:12.4f}  (= mean log-likelihood)")
assert abs(bound - exact) < 0.005
```

| Quantity | Learned with noisy gradients | Exact optimum |
|---|---|---|
| Noise variance $\sigma^2$ | 0.5200 | 0.5178 |
| $\Vert w\Vert^2$ | 2.5103 | 2.5013 |
| Direction of $w$, cosine with the first eigenvector | 1.0000 | 1 |
| Encoder variance | 0.1732 | 0.1715 |
| ELBO per point | -3.0622 | -3.0613, the best mean log-likelihood |

The bound reaches the exact log-likelihood. This is possible here because the true posterior is Gaussian with a mean that is linear in $x$, so the encoder can represent it exactly. With a neural decoder it usually cannot.

### Amortized inference and its two gaps

Classical variational inference solves a new optimization problem for each observation: find the best $q$ for this $x$. A VAE trains one encoder that returns a good $q$ for every $x$ in one pass. The cost of inference is spread over all examples, like a debt that is paid in small parts. This is called **amortized inference**.

The total gap $D_{\mathrm{KL}}(q_\phi(z\mid x)\Vert p_\theta(z\mid x))$ has two causes (Cremer, Li and Duvenaud, 2018). First, the true posterior may not be a Gaussian with independent coordinates. Even the best member of our family then differs from it. This is the **approximation gap**. Second, the encoder may not return the best member for this particular $x$. This is the **amortization gap**. Cremer and coauthors found that the second cause is often the more important one.

The remedies are different. Richer families reduce the first gap, for example posteriors built with a normalizing flow. A larger encoder reduces the second one. So does **semi-amortized inference** (Kim et al., 2018): start from the encoder's answer and improve it with a few gradient steps for this example. The section "Inference gaps and gradient estimators" measures both gaps.

### The price of a mean-field posterior

An encoder with independent coordinates is called **mean-field**. What does it cost if the true posterior has correlated coordinates? Take two latent variables whose posterior is Gaussian with mean zero, variances 1 and correlation $\rho$:

```math
\Sigma=\begin{pmatrix}1&\rho\cr\rho&1\end{pmatrix},\qquad
\Lambda=\Sigma^{-1}=\frac1{1-\rho^2}\begin{pmatrix}1&-\rho\cr-\rho&1\end{pmatrix}.
```

$\Lambda$ is called the precision matrix. Let $q$ have the variances $v_1$ and $v_2$ and no correlation. For two Gaussians with mean zero in two dimensions,

```math
D_{\mathrm{KL}}(q\Vert p)=\tfrac12\big(\Lambda_{11}v_1+\Lambda_{22}v_2-2-\log\det\Lambda-\log v_1-\log v_2\big).
```

The derivative with respect to $v_1$ is $\frac12(\Lambda_{11}-1/v_1)$, so the best choice is $v_1=1/\Lambda_{11}=1-\rho^2$. We put this in. The first two terms become $1+1$ and cancel the $-2$:

```math
\mathrm{KL}_{\min}=\tfrac12\Big(\log\Lambda_{11}+\log\Lambda_{22}-\log\det\Lambda\Big)=-\tfrac12\log(1-\rho^2),
```

where we used $\Lambda_{11}=\Lambda_{22}=\frac1{1-\rho^2}$ and $\det\Lambda=\frac1{1-\rho^2}$.

At $\rho=0.9$ the gap is $0.83$ nats, at $\rho=0.99$ it is $1.96$ nats. No training can remove it. Look also at the fitted variance $1-\rho^2=0.19$ for $\rho=0.9$. The true variance of each coordinate is 1. The fit is far too certain. This is the mode-seeking direction of the KL at work: the guide must stay inside the narrow diagonal cloud of the posterior, so it shrinks.

In a VAE the decoder can react. It can choose a representation in which the posterior has almost independent coordinates, because then the bound is tighter. This is one reason why VAE latents sometimes look nicely separated although nothing in the loss asks for it.

### Executable VAE checks

The program checks the statements of the last sections: the exact bound on the linear-Gaussian model, the gap, the mean-field price, the two variances, and the importance-weighted bounds that we introduce later.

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

The bound, the gap and the mean-field price are exact calculations. The variances and the last three numbers are Monte Carlo estimates with a fixed seed. The three bounds $-4.079$, $-2.006$ and $-1.954$ use 1, 10 and 100 samples from the prior as a guide. They rise towards the exact value $-1.9487$.

### Variants

**Conditional VAEs** give side information $c$ to all parts: the encoder $q_\phi(z\mid x,c)$, the decoder $p_\theta(x\mid z,c)$, and often a learned prior $p(z\mid c)$. The latent then describes what $c$ does not determine. A typical use is the prediction of future paths. A car in front of a junction may turn left or go straight. A regression with squared error predicts the average, a path into the middle of the junction, for the same reason that averages of images are blurry. In a conditional VAE the latent chooses one of the possible futures, and the decoder draws this one.

**Hierarchical VAEs** use several layers of latents. They have their own section below. Diffusion models can be seen as hierarchical VAEs with a fixed encoder and very many layers (Chapter 24).

**Sequence VAEs** encode a sentence or a time series into a latent vector and decode it with a recurrent network or a Transformer (Bowman et al., 2015). They suffer often from posterior collapse, because the decoder already sees the earlier words.

**A VAE over time** has one latent per time step and a prior that depends on the past, $p(z_t\mid z_{< t},\text{action})$. The bound is then a sum over time: reconstruct each observation, and pay the divergence between the guide, which has seen the new observation, and the prediction, which has not. World models for reinforcement learning such as Dreamer are trained in this way (Chapter 30). The KL term has a direct meaning there: it is the surprise that the new observation brings.

**Set VAEs** encode a set of elements with an encoder whose output does not depend on their order (Chapter 13). The decoder returns a set, and the loss must not depend on the order either. It first matches the generated elements to the true ones, for example with the Hungarian algorithm, or it sums the distances to the nearest neighbours in both directions, which is the Chamfer distance.

## Does the model use its latent variable?

### Posterior collapse

Return to the boxes, but now the hidden coin is thrown *twice*, and we see the pair $(x_1,x_2)$. Two heads have the probability $\frac12\cdot\frac1{16}+\frac12\cdot\frac9{16}=0.3125$, and so do two tails. Each mixed pair has $\frac12\cdot\frac3{16}+\frac12\cdot\frac3{16}=0.1875$. The two results are correlated: if the first is heads, we probably have box 1, and the second is probably heads too.

Two different models describe these data perfectly.

*Model A uses the box.* It draws $z$ and then both results independently given $z$. After two heads the posterior says box 1 with probability $\frac{9/32}{10/32}=0.9$. The prior term for this pair is $0.9\log\frac{0.9}{0.5}+0.1\log\frac{0.1}{0.5}=0.368$ nats. For a mixed pair the posterior stays at one half, and the prior term is 0. The average over all pairs is $0.625\cdot0.368=0.230$ nats.

*Model B ignores the box.* Its decoder is autoregressive. It draws $x_1$ with probability $1/2$, and then $x_2$ equal to $x_1$ with probability $0.3125/0.5=0.625$. It never looks at $z$. The posterior is then equal to the prior, the prior term is zero, and the bound is tight.

Both models give every pair the same probability, so both reach the same ELBO, $-1.355$ nats per pair, which is minus the entropy of the data. Nothing in the objective prefers A. This situation, in which the posterior is equal to the prior and the latent carries no information, is called **posterior collapse**. If the decoder can model the data alone, a VAE has no reason to pay for the latent. And if the encoder is imperfect, model A pays an additional gap that model B avoids. Then collapse is *better* for the bound.

A second road leads to collapse even with a weak decoder. If the assumed pixel noise is large, the reconstruction gains little from a precise latent, and the price is not worth it. We solve this case exactly below.

**How to see it.** The prior term is close to zero, for all inputs or for single coordinates. Or the encoder means do not change from input to input. Or an exchange of the latents changes nothing in the output. The next sections define these tests.

**Remedies** change the path of the optimization, the objective, or the decoder.

*KL annealing*, also called warm-up, starts with the weight 0 for the prior term and raises it slowly to 1. The latent becomes useful before it has to be paid for (Bowman et al., 2015).

*Free bits* (Kingma et al., 2016) make the first $\lambda$ nats of a group of latent coordinates free. The code averages the KL of each group over the batch and puts $`\max(\lambda,\overline{\mathrm{KL}}_j)`$ into the loss. Below the threshold this is a constant, its gradient is zero, and there is no pressure to remove information. The order matters. Take one group, two examples with 0 and 2 nats, and $\lambda=1$. Averaging first gives $\max(1,1)=1$. Clipping each example first gives $(1+2)/2=1.5$, and a different gradient for the second example. State in a report which version was used.

*A weaker decoder* must ask the latent. One can limit how far it looks back, or hide a part of the earlier words or pixels during training (word dropout). Chen et al. (2016) use this on purpose: a decoder that models only local texture leaves the global structure to the latent.

*Other options* are connections from $z$ to every layer of the decoder; several encoder updates per decoder update; and $\delta$-VAEs (Razavi et al., 2019), which choose a family of posteriors that cannot come closer to the prior than a fixed distance $\delta$.

A remedy costs something. Free bits change the objective, and a weaker decoder is a weaker model. Ask first whether the latent is needed at all. For pure density modelling, model B is as good as model A. If you want a representation or control over the output, then the latent must carry information.

### Measuring posterior collapse and codebook use

*KL per coordinate.* Average $\frac12(\mu_j^2+\sigma_j^2-\log\sigma_j^2-1)$ over the data for each coordinate $j$. A coordinate near zero has collapsed.

*Active units* (Burda et al., 2015). Coordinate $j$ counts as active if the encoder mean varies between inputs, $`\mathrm{Var}_x(\mathbb E_q[z_j\mid x])>0.01`$. This test looks at means only and can miss information that is stored in the spread. Suppose two classes both have posterior mean 0, but standard deviations 0.2 and 2. The variance of the means is zero. Still, one draw of $z$ tells us something: a value like 3 can hardly come from the first class.

*Codebook perplexity.* Later we meet models whose latent is an entry of a list, the codebook. If entry $k$ is chosen with frequency $\pi_k$, then

```math
\exp\Big(-\sum_k\pi_k\log\pi_k\Big)
```

is the effective number of entries in use. If four entries are used equally often and the others never, the entropy is $\log4$ and the perplexity is 4. A codebook with 512 entries and perplexity 40 is mostly wasted.

### Laboratory: a strong decoder on digits

We train VAEs on 1,400 images of handwritten digits with 8 by 8 pixels, made black and white, and test on 397 others. The latent has 8 coordinates. We compare two decoders. In the first, the pixels are independent once $z$ is known. In the second, each pixel may also look at the earlier pixels, through masked weights as in PixelCNN. Then we try three remedies on the second decoder. The estimate of $\log p(x)$ uses 500 importance samples per image. The *probe* is a linear classifier that predicts the digit from the encoder means, a test of what the latent knows. The *swap loss* says how many nats of $\log p(x\mid z)$ we lose if we give the decoder the latent of another image.

```python
# A VAE on 8x8 digits whose decoder may also look at the earlier pixels.
import math
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

torch.set_num_threads(4)
digits_x, digits_y = load_digits(return_X_y=True)
order = np.random.default_rng(2201).permutation(len(digits_x))
bits = torch.tensor((digits_x >= 8)[order], dtype=torch.float32)
labels = digits_y[order]
train_x, test_x = bits[:1400], bits[1400:]


class DigitVAE(nn.Module):
    def __init__(self, context, z_dim=8, hidden=256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 2 * z_dim))
        self.from_z = nn.Linear(z_dim, hidden)
        self.into = nn.Parameter(0.05 * torch.randn(hidden, 64))
        self.out = nn.Parameter(0.05 * torch.randn(64, hidden))
        self.skip = nn.Parameter(torch.zeros(64, 64))
        self.bias = nn.Parameter(torch.zeros(64))
        # Hidden unit h sees the first limit[h] pixels. Pixel i listens only
        # to hidden units with limit < i, so it never sees itself or the future.
        limit = torch.randint(1, 64, (hidden,))
        pixel = torch.arange(1, 65)
        see = (pixel[None, :] <= limit[:, None]).float()
        self.register_buffer("into_mask", see if context else 0 * see)
        listen = (limit[None, :] < pixel[:, None]).float()
        self.register_buffer("out_mask", listen if context else 1 + 0 * listen)
        earlier = torch.tril(torch.ones(64, 64), -1)
        self.register_buffer("skip_mask", earlier if context else 0 * earlier)

    def posterior(self, x):
        mu, logvar = self.encoder(x).chunk(2, -1)
        return mu, logvar.clamp(-8, 4)

    def log_px_given_z(self, x, z, seen=None):
        seen = x if seen is None else seen
        h = torch.relu(seen @ (self.into * self.into_mask).T + self.from_z(z))
        logits = h @ (self.out * self.out_mask).T + self.bias
        logits = logits + seen @ (self.skip * self.skip_mask).T
        return -nn.functional.binary_cross_entropy_with_logits(
            logits, x.expand_as(logits), reduction="none").sum(-1)

    def terms(self, x, hide=0.0):
        mu, logvar = self.posterior(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        kl = 0.5 * (mu**2 + logvar.exp() - logvar - 1)
        seen = x * (torch.rand_like(x) >= hide)
        return self.log_px_given_z(x, z, seen), kl

    @torch.no_grad()
    def log_px(self, x, samples=500):
        """Importance-weighted estimate of log p(x)."""
        mu, logvar = self.posterior(x)
        q = torch.distributions.Normal(mu, torch.exp(0.5 * logvar))
        prior = torch.distributions.Normal(0.0, 1.0)
        z = q.sample((samples,))
        log_w = (self.log_px_given_z(x, z) + prior.log_prob(z).sum(-1)
                 - q.log_prob(z).sum(-1))
        return (torch.logsumexp(log_w, 0) - math.log(samples)).mean().item()


def train_digit_vae(context, seed, free=0.0, warmup=0, hide=0.0, epochs=100):
    torch.manual_seed(seed)
    model = DigitVAE(context)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
    step = 0
    for epoch in range(epochs):
        for index in torch.randperm(1400).split(50):
            rec, kl = model.terms(train_x[index], hide)
            # Free bits: average over the batch first, then clip each coordinate.
            kl_term = kl.mean(0).clamp(min=free).sum()
            beta = min(1.0, step / warmup) if warmup else 1.0
            loss = -rec.mean() + beta * kl_term
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += 1
    return model


@torch.no_grad()
def digit_report(model):
    rec, kl = model.terms(test_x)
    mu_train, mu_test = model.posterior(train_x)[0], model.posterior(test_x)[0]
    probe = LogisticRegression(max_iter=2000).fit(mu_train, labels[:1400])
    # Swap test: use the latent of another test image and see what is lost.
    kept = model.log_px_given_z(test_x, mu_test)
    swapped = model.log_px_given_z(test_x, mu_test.roll(1, 0))
    return [rec.mean().item(), kl.sum(1).mean().item(), model.log_px(test_x),
            probe.score(mu_test, labels[1400:]), (kept - swapped).mean().item()]


settings = {"pixels independent given z": dict(context=False),
            "sees earlier pixels": dict(context=True),
            "  + KL warm-up": dict(context=True, warmup=1500),
            "  + free bits, 0.6 each": dict(context=True, free=0.6),
            "  + half of the pixels hidden": dict(context=True, hide=0.5)}
digit_models, digit_results = {}, {}
print("decoder                        log p(x|z)    KL  log p(x)  probe  swap loss")
for name, options in settings.items():
    models = [train_digit_vae(seed=s, **options) for s in range(3)]
    rows = np.array([digit_report(m) for m in models])
    digit_models[name], digit_results[name] = models[0], rows
    rec, kl, log_px, accuracy, loss = rows.mean(0)
    print(f"{name:30s} {rec:9.2f} {kl:6.2f} {log_px:8.2f}  {accuracy:.3f} {loss:9.1f}"
          f"   sd: KL {rows[:, 1].std(ddof=1):.2f}, log p {rows[:, 2].std(ddof=1):.2f}")
# The causal masks work: changing pixel 30 cannot change the terms of pixels 1-30.
model = digit_models["sees earlier pixels"]
a, b = test_x[:1].clone(), test_x[:1].clone()
b[0, 29] = 1 - b[0, 29]
path = model.out * model.out_mask @ (model.into * model.into_mask)
assert torch.all(torch.triu(path) == 0)
```

| Decoder (means over 3 seeds) | $\log p(x\mid z)$ | KL | $\log p(x)$ | Probe | Swap loss |
|---|---|---|---|---|---|
| Pixels independent given $z$ | -11.63 | 6.68 | -17.24 | 0.904 | 47.9 |
| Sees earlier pixels | -14.81 | 2.31 | -16.81 | 0.842 | 8.0 |
| Sees earlier pixels, KL warm-up | -12.28 | 5.17 | -16.85 | 0.849 | 26.0 |
| Sees earlier pixels, 0.6 free nats per coordinate | -12.12 | 5.27 | -16.80 | 0.850 | 22.0 |
| Sees earlier pixels, half of them hidden in training | -12.24 | 5.87 | -17.23 | 0.889 | 35.7 |

The strong decoder has the better likelihood, and it uses its latent much less. The KL falls from 6.7 to 2.3 nats, and a wrong latent costs 8 nats instead of 48. This is a partial collapse. With this small network and data set we did not see a complete one.

Now compare the second row with the third and fourth. Their likelihoods agree within 0.05 nats, but the KL is more than twice as large with a remedy. So the likelihood really does not tell whether the latent is used. Hiding pixels gives the most informative latent among the strong decoders, but it costs 0.4 nats of likelihood, because this decoder is not trained on complete pasts. The experiment is small: one data set, one architecture, three seeds. It shows the mechanism and not the size of the effect in other models.

As a comparison, on the same split a model with independent pixels and no latent reaches $-25.30$ nats, and the restricted Boltzmann machine at the end of the chapter $-20.14$.

### The linear VAE solved: posterior collapse as an optimum, and the rate–distortion curve

The second road to collapse can be calculated completely (Lucas et al., 2019). We use linear networks and a fixed noise level. The data are $x\sim\mathcal N(0,\Sigma)$. The eigenvalues $\lambda_1\ge\dots\ge\lambda_d$ of $\Sigma$ are the variances along the principal directions. The decoder is $\mathcal N(Wz,\sigma^2I)$, the encoder is $\mathcal N(Vx,\mathrm{diag}(s^2))$, and the KL term has the weight $\beta$. Lucas and coauthors show that a global optimum uses one latent coordinate per principal direction. So we may solve one direction alone: data variance $\lambda$, decoder weight $w$, encoder weight $v$, posterior variance $s^2$.

*Step 1: write the loss.* With $z=vx+s\epsilon$ the reconstruction error is $x-wz=(1-wv)x-ws\epsilon$. Its average square is $\lambda(1-wv)^2+w^2s^2$. The mean of the posterior is $vx$ and has the average square $v^2\lambda$. So

```math
-\mathcal L_\beta=\frac{\lambda(1-wv)^2+w^2s^2}{2\sigma^2}+\frac\beta2\big(v^2\lambda+s^2-\log s^2-1\big)+\text{const}.
```

*Step 2: the best encoder.* Write $c=\beta\sigma^2$. Setting the derivative with respect to $s^2$ to zero gives $\frac{w^2}{2\sigma^2}+\frac\beta2\big(1-\frac1{s^2}\big)=0$, so $s^2=\frac{c}{w^2+c}$. The derivative with respect to $v$ gives $-\frac{\lambda w(1-wv)}{\sigma^2}+\beta\lambda v=0$, so $v=\frac{w}{w^2+c}$.

*Step 3: put them in.* Let $u=w^2+c$. Then $1-wv=c/u$ and $s^2=c/u$. We take the common factor $\frac{c}{2\sigma^2}$, which is $\frac\beta2$, out of all terms:

```math
-\mathcal L_\beta=\frac{c}{2\sigma^2}\Big[\frac{\lambda c}{u^2}+\frac{w^2}{u}+\frac{\lambda w^2}{u^2}+\frac cu-\log\frac cu-1\Big]+\text{const}.
```

The first and third term add up to $\lambda(c+w^2)/u^2=\lambda/u$. The second and fourth add up to $(w^2+c)/u=1$, which cancels the $-1$. What remains is

```math
-\mathcal L_\beta=\frac{c}{2\sigma^2}\Big(\frac\lambda u+\log u-\log c\Big)+\text{const},\qquad u\ge c.
```

*Step 4: the best decoder.* The function $\lambda/u+\log u$ has the derivative $-\lambda/u^2+1/u$ and its minimum at $u=\lambda$. But $u=w^2+c$ cannot be smaller than $c$. If $\lambda>c$, the minimum is allowed, and $w^2=\lambda-c$. If $\lambda\le c$, the function rises for all allowed $u$, the best choice is $u=c$, and then $w=0$, $v=0$ and $s^2=1$. The decoder ignores this coordinate, and the posterior is the prior. Together, with $(a)^+=\max(a,0)$,

```math
w_i^2=\big(\lambda_i-\beta\sigma^2\big)^+,\qquad s_i^2=\min\Big(1,\frac{\beta\sigma^2}{\lambda_i}\Big).
```

**Posterior collapse is here the optimum and not a failure of the training**, for every direction whose variance is at most $\beta\sigma^2$. To encode this direction costs more nats than the better reconstruction is worth, *under the assumed noise*. A larger $\beta$ or a larger $\sigma^2$ switches more directions off. The cure is a smaller $\beta\sigma^2$, or a learned noise level. Lucas and coauthors also prove that the linear ELBO has no additional bad local maxima compared with the exact likelihood, and they find that the observation noise helps to explain collapse in deep Gaussian VAEs as well.

Later work derives such thresholds more generally. Li et al. (2025) find in a stability analysis that the collapsed solution takes over when the decoder variance exceeds the largest eigenvalue of the data covariance, in agreement with our formula for $\beta=1$. Doutsas and Figliuzzi (2026) derive a critical $\beta$ for other latent distributions and likelihoods with affine decoders, which can be computed before training. Both are preprints.

Collapse can also have dynamic causes. He et al. (2019) observe that early in training the encoder lags behind the posterior of the changing decoder. The latent is then a bad source of information, and the decoder learns to ignore it before the encoder catches up. Updating the encoder several times before each decoder step avoids this. So there are three different diseases with the same symptom: a noise level that is too high, a decoder that needs no help, and an encoder that comes too late.

**The rate and the distortion.** The **rate** $R$ is the KL term. The **distortion** is the reconstruction error. For an active direction we insert the solution. With $v=w/\lambda$, $w^2=\lambda-c$ and $s^2=c/\lambda$, the sum $v^2\lambda+s^2$ is $\frac{\lambda-c}{\lambda}+\frac c\lambda=1$. So

```math
R_i=\tfrac12\big(v^2\lambda+s^2-\log s^2-1\big)=\tfrac12\log\frac{\lambda_i}{\beta\sigma^2},\qquad
\mathbb E(x_i-wz_i)^2=\frac{c^2}{\lambda}+\frac{(\lambda-c)c}{\lambda}=c=\beta\sigma^2 .
```

A collapsed direction has rate 0 and error $\lambda_i$. For example, with $\lambda=4$ and $c=0.5$ the rate is $\frac12\log8=1.04$ nats, and the remaining error is 0.5. With $\lambda=0.3$ the rate is 0, and the error is 0.3.

Imagine a landscape in which direction $i$ is a hill of height $\lambda_i$, and let the water rise to the level $c$. Only what stands out of the water is encoded. What lies below remains as error. This solution is known from information theory as **reverse water-filling**. It is the best possible trade between rate and squared error for Gaussian data (Cover and Thomas, Theorem 10.3.3). So the linear $\beta$-VAE follows the optimal rate–distortion curve exactly if we vary $\beta$.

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

The program trains full matrices $W$ and $V$ on rotated data with the eigenvalues $(4,2,1,0.6,0.3,0.1)$ and $\sigma^2=0.5$. It knows nothing about the principal directions.

| | $\beta=1$, threshold 0.5 | $\beta=2.5$, threshold 1.25 |
|---|---|---|
| Squared singular values of $W$ | 3.5, 1.5, 0.5, 0.1, 0, 0 | 2.75, 0.75, 0, 0, 0, 0 |
| Predicted, $(\lambda_i-\beta\sigma^2)^+$ | the same | the same |
| Active coordinates | 4 | 2 |
| Rate, learned and predicted | 2.171 and 2.171 nats | 0.817 and 0.817 nats |
| Squared error, learned and predicted | 2.400 and 2.400 | 4.500 and 4.500 |

### The noise level decides: a nonlinear test

Does the threshold help with neural networks? We train VAEs with one hidden layer on the grey digits and vary only the noise variance of the Gaussian decoder. A coordinate counts as alive if its average KL is above 0.02 nats. The second column counts the principal directions whose variance lies above the noise. In a linear VAE this would be the number of living coordinates.

```python
# The noise level of a Gaussian decoder decides how many latent coordinates live.
# Uses digits_x, order and the imports of the previous digit program.
grey = torch.tensor(digits_x[order] / 16, dtype=torch.float32)
grey_train, grey_test = grey[:1400], grey[1400:]
spectrum = torch.linalg.eigvalsh(torch.cov(grey_train.T)).flip(0)


def train_gaussian_vae(noise, seed=0, z_dim=20, steps=6000):
    """noise: a fixed variance per pixel, or None to learn one variance."""
    torch.manual_seed(seed)
    enc = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 2 * z_dim))
    dec = nn.Sequential(nn.Linear(z_dim, 128), nn.ReLU(), nn.Linear(128, 64))
    log_var = nn.Parameter(torch.tensor(math.log(noise or 0.1)))
    params = [*enc.parameters(), *dec.parameters()] + ([] if noise else [log_var])
    optimizer = torch.optim.Adam(params, lr=1e-3)

    def terms(x, eps):
        mu, lv = enc(x).chunk(2, -1)
        lv = lv.clamp(-10, 4)
        x_hat = dec(mu + torch.exp(0.5 * lv) * eps)
        sq = ((x - x_hat)**2).sum(-1)
        rec = -0.5 * sq / log_var.exp() - 32 * (math.log(2 * math.pi) + log_var)
        return rec, 0.5 * (mu**2 + lv.exp() - lv - 1), sq, mu, lv

    for step in range(steps):
        x = grey_train[torch.randint(0, 1400, (100,))]
        rec, kl, *_ = terms(x, torch.randn(100, z_dim))
        loss = (kl.sum(-1) - rec).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        rec, kl, sq, mu, lv = terms(grey_test, torch.randn(397, z_dim))
        active = int((kl.mean(0) > 0.02).sum())
        return (log_var.exp().item(), active, kl.sum(-1).mean().item(),
                sq.mean().item(), (rec - kl.sum(-1)).mean().item())


print("noise variance   PCA directions above it   active z   KL   squared error   ELBO")
noise_table = {}
for noise in (0.005, 0.02, 0.05, 0.1, 0.5, 32.0, None):
    var, active, kl, sq, bound = noise_table[noise] = train_gaussian_vae(noise)
    print(f"{var:8.4f} {'learned' if noise is None else 'fixed  '} "
          f"{int((spectrum > var).sum()):12d} {active:18d} {kl:9.2f} {sq:9.3f}"
          f" {bound:12.1f}")
print("largest eigenvalues:", [round(v, 3) for v in spectrum[:4].tolist()],
      " total variance:", round(spectrum.sum().item(), 3))
```

| Noise variance | Principal directions above it | Living coordinates (of 20) | KL | Squared error | ELBO on test images |
|---|---|---|---|---|---|
| 0.005 | 46 | 20 | 36.09 | 0.401 | 34.6 |
| 0.02 | 30 | 13 | 16.67 | 0.753 | 30.9 |
| 0.05 | 18 | 11 | 9.71 | 1.144 | 15.9 |
| 0.1 | 12 | 7 | 5.71 | 1.624 | 1.0 |
| 0.5 (summed error + KL) | 3 | 3 | 0.61 | 4.058 | -41.3 |
| 32 (mean error + KL) | 0 | 0 | 0.00 | 4.751 | -169.8 |
| 0.0066, learned | 43 | 14 | 23.84 | 0.570 | 34.9 |

The row with 0.5 is the popular loss "summed squared error plus KL". It uses 3 coordinates and removes only 15% of the squared error. The row with 32 is "mean squared error plus KL". It has collapsed completely, exactly as Exercise 22.2 predicts. Learning the noise level repairs both without a search for $\beta$, and gives the best bound. The count of principal directions predicts the trend and the complete collapse. It is not exact for the nonlinear network, which needs fewer coordinates because it can follow curved shapes. This table comes from one seed per row.

ELBO values of a density can be positive, because a density may be larger than 1. They are comparable within the table, since all rows use the same data and the same scale.

### The information-theoretic view

Average the prior term over the data. Let $`q(z)=\mathbb E_{x\sim p_{\text{data}}}[q_\phi(z\mid x)]`$ be the distribution of the codes of all data together. It is called the **aggregate posterior**. Insert it into the logarithm as $\frac{q(z\mid x)}{p(z)}=\frac{q(z\mid x)}{q(z)}\cdot\frac{q(z)}{p(z)}$:

```math
\mathbb E_x\thinspace D_{\mathrm{KL}}\big(q(z\mid x)\Vert p(z)\big)=\mathbb E_x\mathbb E_{q(z\mid x)}\Big[\log\frac{q(z\mid x)}{q(z)}\Big]+\mathbb E_{q(z)}\Big[\log\frac{q(z)}{p(z)}\Big]=I_q(x;z)+D_{\mathrm{KL}}\big(q(z)\Vert p(z)\big).
```

The first part is the **mutual information**: how much a code tells about its input. The second part says how badly the prior describes the codes. Hoffman and Johnson (2016) called this "ELBO surgery".

*Example.* Take the single throw with the exact posterior as guide. Heads gives $(\frac14,\frac34)$ and tails gives $(\frac34,\frac14)$. Both are equally frequent, so the aggregate posterior is $(\frac12,\frac12)$, equal to the prior. The second part is zero, and the prior term of $0.1308$ nats is pure information about the coin.

So the prior term is a tax on information. This explains collapse once more: if the decoder does not need the information, the best tax is zero.

**The $\beta$-VAE** (Higgins et al., 2017) multiplies the prior term by $\beta$. A larger $\beta$ gives a lower rate and worse reconstructions, a smaller $\beta$ the opposite. The ordinary ELBO is the case $\beta=1$. For $\beta>1$ the objective lies below the ELBO. It is still a lower bound of the log-likelihood, but a looser one. For $\beta<1$ it is in general no bound at all. The information bottleneck for classification has the same form, with the prediction of a label in place of the reconstruction (Chapter 25).

**Compression.** The prior term is a real cost in bits. Suppose a sender and a receiver share the model. The sender picks $z$ from $q(z\mid x)$, sends $z$ with a code built for the prior, which costs $-\log p(z)$, and then sends $x$ given $z$, which costs $-\log p(x\mid z)$. The choice of $z$ was random, and this randomness is not wasted: the sender lets other bits of the message make the choice, and the receiver, who can recompute $q(z\mid x)$ after decoding $x$, gets these bits back. This refund is $-\log q(z\mid x)$. On average the total is $\mathbb E_q[-\log p(z)-\log p(x\mid z)+\log q(z\mid x)]=-\mathcal L(x)$. The negative ELBO is the length of an actual lossless code. This is called **bits-back coding**. Townsend, Bird and Barber (2019) built a practical version.

**Disentanglement is not guaranteed.** One would like each latent coordinate to describe one factor: position, size, colour. The objective does not ask for this. The prior $\mathcal N(0,I)$ looks the same after every rotation. Let $Q$ be a rotation, for example by 45 degrees. Replace $z$ by $Qz$ in the encoder, and let the decoder turn it back first. Every term of the bound stays the same, but each new coordinate is now a mixture of the old ones. Locatello et al. (2019) prove a general statement of this kind: without assumptions about the models *and* the data, unsupervised learning of disentangled representations is impossible. They trained more than 12,000 models, and well-disentangled ones could not be identified without supervision. One caution for the picture above: an encoder with *independent* coordinates breaks the symmetry between rotations a little, because after a rotation the posterior may need correlations. This is a preference created by the restricted guide and not by the data.

### Rate, distortion and the prior

**The bound $H-D\le R$.** Now measure the distortion in nats, $D=\mathbb E_x\mathbb E_q[-\log p(x\mid z)]$. Then the negative ELBO is $D+R$. It is at least the cross-entropy of the model, and this is at least the entropy $H$ of the data:

```math
D+R\ \ge\ \mathbb E_{p_{\text{data}}}[-\log p_\theta(x)]=H+D_{\mathrm{KL}}(p_{\text{data}}\Vert p_\theta)\ \ge\ H .
```

So $R\ge H-D$ (Alemi et al., 2018). In words: if the decoder still needs only $D$ nats to describe the data, the code must have carried the other $H-D$ nats.

All points on a line $D+R=\text{const}$ have the same ELBO. For the pairs of coin throws, $H=1.355$ nats. Model A has $R=0.230$ and $D=1.125$. Model B has $R=0$ and $D=1.355$. The same bound, two very different representations. This is why papers on representation learning report $R$ and $D$ separately, and why $\beta$ is best understood as the choice of a point on the curve.

In the linear program above, the smallest distance between the negative ELBO and the entropy occurs at $\beta=1$. It is 0.460 nats and not zero. The reason is not the bound but the model: its noise is fixed at 0.5 also in the two collapsed directions, whose true variances are 0.3 and 0.1. A learned noise per direction would remove this misfit.

**The parts of the prior term.** If the prior is a product of independent coordinates, the second part of the surgery can be split again:

```math
D_{\mathrm{KL}}\big(q(z)\Vert p(z)\big)=D_{\mathrm{KL}}\Big(q(z)\Big\Vert\prod_jq(z_j)\Big)+\sum_jD_{\mathrm{KL}}\big(q(z_j)\Vert p(z_j)\big).
```

To see this, insert $\prod_jq(z_j)$ into the logarithm as before. The first term is the **total correlation**. It is zero exactly if the coordinates of the codes are independent. The $\beta$-TCVAE (Chen et al., 2018) puts the extra weight on this term only. It asks for independent coordinates without taxing the information. This is a modelling choice. It does not escape the impossibility result.

**The best prior is the aggregate posterior.** Keep the encoder fixed and ask which prior gives the best bound. The prior enters only through $\mathbb E_x\mathbb E_{q(z\mid x)}[\log p(z)]=\mathbb E_{q(z)}[\log p(z)]$. This is minus a cross-entropy, and it is largest for $p(z)=q(z)$. Then the second part of the surgery vanishes, and the tax equals the information, which is the smallest possible value for this encoder.

If the prior stays $\mathcal N(0,I)$ and the codes do not fill it evenly, there are **holes**: places where the prior draws often but where no training image was encoded. Samples from there look bad. Several methods learn a better prior. The **VampPrior** (Tomczak and Welling, 2017) uses a mixture $\frac1K\sum_kq(z\mid u_k)$ of encoder outputs at learned *pseudo-inputs* $u_k$, which imitates the average over the data. Others train a second model on the codes: an autoregressive model, a diffusion model, or a second VAE. Dai and Wipf (2019) propose the second VAE after an analysis of data that lie on a surface of low dimension. There the learned noise level goes to zero, the first VAE finds the surface, but it does not learn how the data are distributed on it. The second stage learns this. Latent diffusion follows the same two-stage pattern.

### Separate prior, reconstruction and swapping tests

Good reconstructions do not prove that a VAE is a good generator, and good samples do not prove that it uses its latent. Test three things separately.

*Reconstruction.* Encode a held-out image and decode it. This tests only the places of the latent space that the encoder visits.

*Prior samples.* Draw $z$ from the prior and decode. This tests the places that generation visits.

*Swapping.* This test is for decoders that see a context as well as a latent. Choose inputs A and B, encode both, and keep the sampled latents $z_A$ and $z_B$ fixed. Decode the context of A once with $z_A$ and once with $z_B$, with the same decoder randomness. Compare the feature that the latent should control. Repeat in the other direction, and also with a zero latent and with a fresh draw from the prior.

For example, let the context give a shape and the latent its colour. The context says "circle", and the encoded image is red. Now use the latent of a blue triangle. If the circle becomes blue, the decoder uses the latent for the colour and the context for the shape, as intended. If the colour stays red, the decoder ignores the latent for this attribute. If the output becomes a triangle, the latent has carried more than the colour.

If the decoder sees *only* $z$, a swap exchanges the whole input, and the output must change completely. This proves nothing about single attributes. Then an external measurement of the attribute is needed.

### A worked investigation: a VAE with sharp reconstructions and poor samples

*The interviewer says: "Your VAE reconstructs test images well, but samples from the prior are garbage. How can both be true?"*

Reconstructions pass through the encoder, samples do not. So the decoder works where the encoder puts its codes, and the prior puts samples somewhere else. The aggregate posterior $q(z)$ does not match $p(z)$. The prior term is an average over single images. It allows a mismatch of the total if the reconstruction gains enough, and with a small $\beta$ it allows a lot. Sharp reconstructions together with bad samples are the typical sign of a small $\beta$ or a small $\sigma^2$: the model has become nearly an ordinary autoencoder.

*How do we check it?* First compare the codes with the prior. For the encoder means plus the posterior variance, compute mean and covariance and compare them with $0$ and $I$. Look at pairs of coordinates for clusters and holes. Second, fit a simple density to the codes of the training images, for example a Gaussian mixture, sample from it and decode. If these samples look good, the holes were the reason. Third, decode points on a line between two encoded images. Fourth, look at the KL per coordinate. Dead coordinates are harmless, but very expensive ones often have a strange distribution.

*What do we change?* The easiest repair keeps the autoencoder and learns a better prior on its codes. This is what latent diffusion does. Alternatively raise $\beta$ towards 1 and accept worse reconstructions, or learn the noise level. Judge the result by held-out likelihood *and* by sample quality. Each of the two can be improved at the expense of the other.

## Better bounds and better gradients

### Importance weighting tightens the bound

The ELBO draws one hidden value and takes a logarithm. What happens if we draw several, average first, and take the logarithm afterwards? Let $z_1,\ldots,z_K$ be independent draws from $q$, and give each one its **importance weight** $w_k=p_\theta(x,z_k)/q(z_k\mid x)$. The **importance-weighted bound** (IWAE; Burda, Grosse and Salakhutdinov, 2015) is

```math
\mathcal L_K=\mathbb E\Big[\log\frac1K\sum_{k=1}^Kw_k\Big].
```

For $K=1$ it is the ELBO. Three statements explain why it is useful.

*It is a lower bound.* Every weight has the average $\int q\thinspace\frac{p(x,z)}q\thinspace dz=p_\theta(x)$, provided that $q$ covers all $z$ with $p(x,z)>0$. So the average of $K$ weights has the same mean. The logarithm of an average with noise is, on average, too small (Jensen).

*Example.* Take the boxes with the undecided guide. The weights are $\frac{1/8}{1/2}=0.25$ for box 0 and $\frac{3/8}{1/2}=0.75$ for box 1. One draw gives $\frac12\log0.25+\frac12\log0.75=-0.837$. Two draws give the averages 0.25, 0.5 and 0.75 with the probabilities $\frac14,\frac12,\frac14$. So $\mathcal L_2=\frac14\log0.25+\frac12\log0.5+\frac14\log0.75=-0.765$. The truth is $-0.693$. The more draws, the closer.

*It never gets worse with more samples.* Draw $K+1$ weights. Leave out one of them at a time and average the remaining $K$. This gives $K+1$ smaller averages. Their mean is the full average, because each weight appears in exactly $K$ of them. The logarithm is concave, so the logarithm of the full average is at least the mean of the logarithms of the smaller averages. Take expectations on both sides. Each smaller average behaves like an average of $K$ independent draws. So $\mathcal L_{K+1}\ge\mathcal L_K$.

*It converges to the log-evidence* $\log p_\theta(x)$ as $K$ grows, under a condition on the weights. A simple sufficient one is that they are bounded from above and bounded away from zero. Then the average converges by the law of large numbers, its logarithm stays bounded, and the expectation follows. With weights that can come arbitrarily close to zero, one needs a further argument, because a rare small average has a very negative logarithm.

*How fast?* Let the weights have mean $\mu=p_\theta(x)$ and variance $\nu$. The average of $K$ weights has variance $\nu/K$. We expand the logarithm around $\mu$ to second order, $\log y\approx\log\mu+\frac{y-\mu}\mu-\frac{(y-\mu)^2}{2\mu^2}$, and take the expectation. The linear term vanishes:

```math
\mathcal L_K\approx\log p_\theta(x)-\frac{\nu}{2K\mu^2}.
```

This is the **delta method**. In the example $\nu=0.0625$ and $\mu=0.5$, so the predicted gap is $0.125/K$. The true gaps are 0.144 for $K=1$ and 0.072 for $K=2$. So the gap falls like $1/K$, and it is large if the weights vary much, that is, if the guide is bad.

With large $K$, this bound is the standard way to *evaluate* a VAE. It needs only a trained encoder. We used it with 500 samples in the digit laboratory. Say in a report how many samples were used, because a small $K$ makes a model look worse than it is.

### Why tighter bounds starve the encoder

It seems natural to *train* with a large $K$ too. For the decoder this helps. For the encoder it can hurt (Rainforth et al., 2018).

Look at the formula of the delta method. The encoder has influence only through the variance $\nu$, and this term is divided by $K$. So the true gradient for the encoder shrinks like $1/K$. For very large $K$ any guide gives the right answer, so there is nothing left to learn. The estimate of this gradient has noise too. It comes from an average over $K$ draws, and its standard deviation falls only like $1/\sqrt K$. The **signal-to-noise ratio**, the size of the mean divided by the standard deviation, behaves for the encoder like

```math
\frac{1/K}{1/\sqrt K}=\frac1{\sqrt K},\qquad\text{and for the decoder like}\qquad\frac{1}{1/\sqrt K}=\sqrt K,
```

because the decoder gradient tends to $\nabla_\theta\log p_\theta(x)$, which does not shrink. With $M$ independent copies of the bound per example, the rates are $\sqrt{M/K}$ and $\sqrt{MK}$. More copies help both. More samples inside the logarithm help only the decoder.

**The repair: doubly reparameterized gradients** (DReG; Tucker et al., 2018). Differentiate the bound with respect to $\phi$. With $\tilde w_k=w_k/\sum_jw_j$, the derivative of $\log\frac1K\sum_kw_k$ is $\sum_k\tilde w_k\thinspace\nabla_\phi\log w_k$. The weight $w_k$ depends on $\phi$ in two ways: through the sample $z_k$, and directly through the density $q_\phi$ in its denominator:

```math
\nabla_\phi\log w_k=\underbrace{\frac{\partial\log w_k}{\partial z_k}\frac{\partial z_k}{\partial\phi}}_{\text{path}}-\underbrace{\nabla_\phi\log q_\phi(z_k)}_{\text{score}} .
```

The score part is the noisy one. Its contribution is $-\mathbb E[\tilde w_k\nabla_\phi\log q_\phi(z_k)]$. This has the form of a score-function estimate for the function $\tilde w_k$. We know from the comparison of the two estimators that such an average can be written as a pathwise estimate instead, where only the dependence of $\tilde w_k$ on its sample $z_k$ is differentiated: $\mathbb E\big[\frac{\partial\tilde w_k}{\partial z_k}\frac{\partial z_k}{\partial\phi}\big]$. The derivative of the normalized weight is $\frac{\partial\tilde w_k}{\partial z_k}=(\tilde w_k-\tilde w_k^2)\frac{\partial\log w_k}{\partial z_k}$. Put both parts together: $\tilde w_k-(\tilde w_k-\tilde w_k^2)=\tilde w_k^2$. So

```math
\nabla_\phi\mathcal L_K=\mathbb E\Big[\sum_k\tilde w_k^2\thinspace\frac{\partial\log w_k}{\partial z_k}\frac{\partial z_k}{\partial\phi}\Big].
```

The ratio for this estimate grows with $K$. It also has a nice property for $K=1$. If the guide equals the posterior, then $w=p_\theta(x)$ for every $z$, its derivative in $z$ is zero, and the estimate has no noise at all. The usual estimate keeps fluctuating around zero there.

Rainforth and coauthors propose three other remedies: PIWAE trains the encoder with a smaller $K$ than the decoder, MIWAE averages several bounds with a small $K$, and CIWAE mixes the ELBO with the tight bound.

### Inference gaps and gradient estimators

**The two gaps, measured.** Let $\mathcal Q$ be the family of guides that the encoder can return. The total gap is the sum of the two parts from above:

```math
\log p(x)-\mathrm{ELBO}(q_\phi)=\underbrace{\Big[\log p(x)-\max_{q\in\mathcal Q}\mathrm{ELBO}(q)\Big]}_{\text{approximation gap}}+\underbrace{\Big[\max_{q\in\mathcal Q}\mathrm{ELBO}(q)-\mathrm{ELBO}(q_\phi)\Big]}_{\text{amortization gap}} .
```

We inserted the best guide and subtracted it again. Both parts are at least zero. To measure them we need a model whose evidence we can compute. The program uses $z\sim\mathcal N(0,1)$ and $x\mid z\sim\mathcal N(2\tanh z,0.2^2)$. The function $\tanh$ becomes flat for large $z$. An observation near 2 therefore allows many large values of $z$, and the posterior is skewed. A one-dimensional integral on a fine grid gives $\log p(x)$. The best Gaussian for each $x$ is found by direct optimization. The amortized encoder is deliberately simple: a mean that is linear in $x$, and one constant spread.

**Gradients through a discrete choice.** If $z$ is a category, the reparameterization trick does not work directly. The score-function estimator does. We saw that a baseline reduces its noise. Why is it allowed? Because $\mathbb E_q[\nabla_\phi\log q_\phi]=\int\nabla_\phi q_\phi\thinspace dz=\nabla_\phi1=0$. So $f(z)-b$ gives the same average as $f(z)$ for every constant $b$. Which $b$ is best? Write $s_j=\partial\log q_\phi/\partial\phi_j$ for one coordinate. The mean of the estimate is fixed, so we minimize the second moment $\mathbb E[(f-b)^2s_j^2]$. Its derivative in $b$ is $-2\mathbb E[(f-b)s_j^2]$, which is zero for

```math
b_j^\ast=\frac{\mathbb E[f(z)\thinspace s_j(z)^2]}{\mathbb E[s_j(z)^2]} .
```

This is a weighted average of $f$. It is close to, but not equal to, the plain average. Learned baselines, and baselines from the other samples of the same batch, follow the same idea. REBAR (Tucker et al., 2017) and RELAX (Grathwohl et al., 2017) use a differentiable approximation of the discrete choice as a baseline and stay unbiased.

**The Gumbel-max trick, proved.** A category can be drawn with noise that does not depend on the parameters. Let category $k$ have the logit $\theta_k$. Add to each logit an independent **Gumbel** random number $G_k$ and take the largest. A Gumbel number has the distribution function $P(G\le g)=e^{-e^{-g}}$ and the density $e^{-g}e^{-e^{-g}}$. Category $j$ wins with value $G_j=g$ if $G_k\le g+\theta_j-\theta_k$ for all other $k$. So

```math
P(j\text{ wins})=\int e^{-g}e^{-e^{-g}}\prod_{k\ne j}e^{-e^{-(g+\theta_j-\theta_k)}}\thinspace dg .
```

Substitute $u=e^{-g}$, so $du=-e^{-g}dg$, and $g$ from $-\infty$ to $\infty$ becomes $u$ from $\infty$ to 0. The exponents add up, and the first factor is the term $k=j$ of the sum:

```math
P(j\text{ wins})=\int_0^\infty\exp\Big(-u\sum_ke^{\theta_k-\theta_j}\Big)\thinspace du=\frac{1}{\sum_ke^{\theta_k-\theta_j}}=\frac{e^{\theta_j}}{\sum_ke^{\theta_k}} .
```

This is the softmax probability.

**Gumbel-softmax** (Jang, Gu and Poole, 2016; Maddison, Mnih and Teh, 2016). The argmax still has no useful derivative. So we replace it by a softmax with a temperature $\tau$: $y=\mathrm{softmax}((\theta+G)/\tau)$. For small $\tau$ the vector $y$ is nearly one-hot. Its gradient is easy to compute, but it is the gradient of a *different* objective, because $y$ is a mixture of categories and not one of them. The estimate is therefore biased. As $\tau\to0$ the bias vanishes, but the softmax becomes a steep step with a slope near $1/\tau$, and the noise grows. The **straight-through** version uses the one-hot sample in the forward pass and the gradient of the soft version in the backward pass. It is biased at every temperature.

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

*Gaps.* Averaged over 200 observations, the approximation gap is 0.042 nats and the amortization gap 0.285 nats. The limited encoder costs much more than the Gaussian shape. Five gradient steps per observation, started from the encoder's answer, reduce the second gap to 0.139 nats.

*Estimators for four categories* (200,000 single-sample estimates each; numbers relative to the true gradient):

| Estimator | Relative bias | Relative variance |
|---|---|---|
| Score function | 0.001 | 3.95 |
| Score function, mean baseline | 0.002 | 1.10 |
| Score function, best baseline | 0.001 | 0.39 |
| Gumbel-softmax, $\tau=1$ | 0.570 | 0.59 |
| Gumbel-softmax, $\tau=0.5$ | 0.326 | 2.33 |
| Gumbel-softmax, $\tau=0.1$ | 0.058 | 20.09 |
| Straight-through, $\tau=1$ | 0.429 | 3.59 |

The bias of the first three is only the remaining noise of the experiment. In this small problem the unbiased estimator with a good baseline is the best choice. With thousands of latents, a good baseline is much harder to find.

*Signal-to-noise ratios* for a Gaussian model with a slightly wrong encoder (100,000 repetitions):

| $K$ | Decoder | Encoder, usual gradient | Encoder, DReG |
|---|---|---|---|
| 1 | 0.741 | 0.129 | 0.496 |
| 4 | 1.513 | 0.048 | 0.838 |
| 16 | 3.072 | 0.024 | 1.676 |
| 64 | 6.139 | 0.013 | 3.333 |

From $K=1$ to $K=64$ the theory predicts a factor of 8. The decoder improves by 8.3, the usual encoder gradient gets worse by about 10, and DReG improves by 6.7.

A newer idea avoids the sampling noise altogether. If the decoder is linear in $z$, the average over $\epsilon$ can be computed on paper, as we did for the linear-Gaussian model. Shao et al. (2025) use such an analytic gradient to guide the encoder early in training and then move to the usual estimator for a nonlinear decoder.

### Hierarchical VAEs

One Gaussian layer of latents is a poor description of images. A **hierarchical VAE** uses several layers. Generation runs from the top layer $L$, which holds coarse decisions, down to layer 1, which holds details:

```math
p(z_L)\thinspace p(z_{L-1}\mid z_L)\cdots p(z_1\mid z_{>1})\thinspace p(x\mid z_{1:L}).
```

Here $z_{>l}$ are all layers above layer $l$. The guide goes through the layers in the same order, $q(z_L\mid x)\prod_{l< L}q(z_l\mid z_{>l},x)$. In each layer it corrects the prediction of the prior with information from the image. Ladder VAEs, NVAE and VDVAE let the prior and the guide share this top-down network.

Because both products have the same order, the logarithm of their ratio is a sum with one term per layer:

```math
\mathrm{ELBO}=\mathbb E_q[\log p(x\mid z_{1:L})]-\sum_{l=1}^L\mathbb E_{q(z_{>l}\mid x)}\Big[D_{\mathrm{KL}}\big(q(z_l\mid z_{>l},x)\Vert p(z_l\mid z_{>l})\big)\Big].
```

Each divergence is between two Gaussians and has a closed form, once the layers above are sampled. So we can see how many nats each layer carries, and whether a layer has collapsed.

**Why depth helps.** Child (2020) points out that a deep enough VAE contains the autoregressive models. Give every pixel its own latent layer, in reading order, and let the decoder copy $z_l$ into pixel $l$. Then $p(z_l\mid z_{>l})$ is an autoregressive factor. So a deep VAE is at least as expressive, and it can also find shorter descriptions that need fewer layers than pixels. His VDVAE reports higher likelihoods than PixelCNN on natural images, with samples that are thousands of times faster. NVAE (Vahdat and Kautz, 2020) reports 2.91 bits per dimension on CIFAR-10.

**Why depth is hard, and what helps.** The prior of a layer is itself learned and moves during training. If the guide has to aim at a moving target, the KL term jumps. NVAE lets the guide state only a *correction* to the prior. If the prior is $\mathcal N(\mu_p,\sigma_p^2)$, the guide is $\mathcal N(\mu_p+\Delta\mu,\ (\sigma_p\Delta\sigma)^2)$. The general formula for two Gaussians is

```math
D_{\mathrm{KL}}\big(\mathcal N(m_1,s_1^2)\Vert\mathcal N(m_2,s_2^2)\big)=\log\frac{s_2}{s_1}+\frac{s_1^2+(m_1-m_2)^2}{2s_2^2}-\frac12 .
```

We insert the four values. $\mu_p$ cancels, and in the fraction $\sigma_p^2$ cancels in the first part:

```math
\mathrm{KL}=\tfrac12\Big(\frac{\Delta\mu^2}{\sigma_p^2}+\Delta\sigma^2-\log\Delta\sigma^2-1\Big).
```

For $\Delta\mu=0.5$, $\Delta\sigma=0.8$ and $\sigma_p=2$ this is $\frac12(0.0625+0.64+0.4463-1)=0.074$ nats. If the prior moves, the guide moves with it, and the price stays the same. NVAE also limits how strongly the layers may react to their input (spectral regularization). VDVAE skips updates whose gradient norm is above a threshold. Its author reports that fewer than 0.01% of the updates are skipped, and that these few would destabilize the network.

A diffusion model is the extreme case: very many layers, all with the size of the data, and a guide that is fixed and only adds noise (Chapter 24). With a fixed guide there is no encoder to train, so there is no amortization problem and no collapse. The price is many sampling steps.

## Discrete latents and tokenizers

### VQ-VAE: discrete latents

Language models are excellent at predicting sequences of tokens. If we can turn an image into a short sequence of integers, the same machinery can generate images. The **vector-quantized VAE** (VQ-VAE; van den Oord, Vinyals and Kavukcuoglu, 2017) does this.

The encoder returns a grid of vectors, for example $32\times32$ vectors for an image. Each vector $z_e(x)$ is replaced by the nearest entry of a learned list of $K$ vectors, the **codebook** $\lbrace e_1,\ldots,e_K\rbrace$:

```math
z_q=e_k,\qquad k=\arg\min_j\Vert z_e(x)-e_j\Vert .
```

The integer $k$ is the token. The decoder receives only the vectors $z_q$. With $K=512$ entries, one token carries at most $\log_2512=9$ bits.

*Example.* The codebook has the entries $(1,1)$, $(1,0)$ and $(-1,0)$, and the encoder says $z_e=(0.9,0.2)$. The squared distances are $0.01+0.64=0.65$, then $0.01+0.04=0.05$, and $3.61+0.04=3.65$. The second entry wins, so $z_q=(1,0)$.

**How does the encoder learn?** The choice of the nearest entry has no useful derivative. If $z_e$ moves a little, $k$ does not change, so the derivative of $z_q$ is zero almost everywhere. The **straight-through estimator** pretends that the quantizer is the identity: it copies the gradient at $z_q$ to $z_e$. In code this is one line, $z_q=z_e+\mathrm{sg}(e_k-z_e)$. The function $\mathrm{sg}$, "stop gradient", returns its input but has derivative zero. The forward value is $e_k$. The derivative with respect to $z_e$ is 1. Suppose the decoder would like to have $(0,2)$, with a squared-error loss. The gradient at $z_q$ is $2\big((1,0)-(0,2)\big)=(2,-4)$, and the encoder receives exactly this. The program below prints it.

**The loss** has three terms:

```math
\mathcal L=-\log p_\theta(x\mid z_q)+\Vert\mathrm{sg}(z_e)-e_k\Vert^2+\beta\Vert z_e-\mathrm{sg}(e_k)\Vert^2 .
```

The first is the reconstruction. It trains the decoder and, through the copied gradient, the encoder. It gives nothing to the codebook. The second moves the chosen entry towards the encoder output. The third is the **commitment loss**. It moves the encoder output towards its entry, so that the encoder does not run away. The authors use $\beta=0.25$ and report that results hardly change between 0.1 and 2.

**Where is the KL term?** The guide is deterministic: it puts probability 1 on one entry. With a uniform prior over $K$ entries, the divergence is $1\cdot\log\frac{1}{1/K}=\log K$ for every image. It is a constant and drops out. So there is no trade-off with a prior during training, and the latent cannot collapse to the prior in the sense above.

**The second stage.** Samples need a real prior over the grid of tokens, because neighbouring tokens depend on each other. After the first stage one freezes encoder and decoder and trains a model on the token sequences. It can be an autoregressive Transformer, a masked model that fills in many tokens per step (MaskGIT; Chang et al., 2022), or a discrete diffusion model. **VQGAN** (Esser, Rombach and Ommer, 2020) added a perceptual loss and an adversarial loss to the first stage. These give sharp details at stronger compression, and a Transformer then learns the token sequences. VQ-VAE-2 (Razavi et al., 2019) uses grids at several resolutions, so that coarse and fine information get separate codes. Speech and music use the same recipe (Chapters 52 and 159).

**A second route to discrete latents** is the Gumbel-softmax trick. The encoder returns logits over the codebook, noise is added, and a soft choice is made whose temperature falls during training. Here the KL term is not constant.

### Discrete tokenizers as vector quantisers

**VQ is online k-means.** Keep encoder and decoder fixed and look only at the codebook. Its loss is the average of $\Vert z_e-e_{k(z_e)}\Vert^2$. This is exactly the objective of k-means clustering (Chapter 10). Two conditions hold at an optimum. Each vector belongs to its nearest entry, which the argmin does. And each entry is the mean of the vectors that belong to it, $e_k=\mathbb E[z_e\mid k(z_e)=k]$. These are Lloyd's conditions.

The common **moving-average update** estimates this mean from batches. Let $n_k$ be the number of vectors in the batch that chose entry $k$. With a decay $\gamma$ near 0.99,

```math
N_k\leftarrow\gamma N_k+(1-\gamma)n_k,\qquad S_k\leftarrow\gamma S_k+(1-\gamma)\sum_{i:k_i=k}z_{e,i},\qquad e_k=\frac{S_k}{N_k}.
```

$N_k$ is a running count and $S_k$ a running sum, so their ratio is a running mean. No gradient is needed for the codebook.

**Why entries die.** An entry changes only if some vector chooses it. An entry that starts far away from the data, or that is surrounded by better placed neighbours, is never chosen, never moves, and stays useless. k-means has the same problem with empty clusters. And the problem gets worse because the encoder moves during training: entries that were good yesterday are left behind today. Lu et al. (2026) make this movement the centre of their analysis. This failure is called **codebook collapse**.

The remedies are those of k-means and a few more. Start the entries at encoder outputs. Move rarely used entries to recent encoder outputs. Search in a space of few dimensions, with vectors of length 1, as in ViT-VQGAN (Yu et al., 2021). Or update all entries together: SimVQ (Zhu et al., 2024) writes the codebook as a fixed basis multiplied by one learned matrix, so every step moves every entry. VQGAN-LC (Zhu et al., 2024) starts with 100,000 features of a pretrained image encoder and trains only a projection of all of them. Its authors report that more than 99% of the entries are used.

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

The data are eight clusters on a circle, and the 32 entries start in a corner far away from them.

| Method | Squared error | Entries used | Perplexity |
|---|---|---|---|
| Gradient steps on the codebook loss | 0.5910 | 7 of 32 | 5.0 |
| Moving average, with moved dead entries | 0.0670 | 32 of 32 | 31.0 |
| Ordinary k-means, 100 rounds | 0.0667 | 32 of 32 | 30.3 |

With plain gradients 25 entries stay dead. Checking the usage every 100 steps and moving the rare entries, 25 times in total, gives the quality of k-means. Every entry ends within 0.015 of the mean of its cluster.

**The straight-through gradient belongs to the wrong point.** The gradient was computed at $z_q$ and is applied at $z_e$. That is a good approximation if the two are close. The commitment loss therefore has a second purpose: it keeps the approximation valid. Huh et al. (2023) name the mismatch between the distribution of encoder outputs and that of the codebook as a main cause of unstable training. The **rotation trick** (Fifty et al., 2024) writes the quantizer as a rotation and a rescaling $R$ that maps $z_e$ onto $e_k$, and treats $R$ as a constant in the backward pass. The forward value is unchanged. The encoder now receives $R^\top g$ instead of $g$. The gradient is turned back by the angle between the two vectors. For example, let $z_e=(1,0)$ and $e_k=(0,1)$, so $R$ turns by 90 degrees to the left. A gradient $g=(0,1)$, which says "shorter along the entry", arrives as $R^\top g=(1,0)$, "shorter along your own direction". With straight-through it would arrive as $(0,1)$, a push to the side. The authors report better reconstruction and usage in 11 training settings.

### Quantizers without a learned codebook

If a learned list causes trouble, use a fixed grid.

**Finite scalar quantization** (FSQ; Mentzer et al., 2023) reduces the vector to a few numbers, typically fewer than ten, squeezes each number into a small interval, and rounds it to an integer. For an odd number $L_i$ of levels,

```math
f(z_i)=\lfloor L_i/2\rfloor\tanh(z_i),\qquad q_i=\mathrm{round}\big(f(z_i)\big).
```

With $L_i=5$ the possible values are $-2,-1,0,1,2$. The implicit codebook is the product grid with $\prod_iL_i$ points. Levels $(8,5,5,5)$ give 1,000 codes, which is about 10 bits. (Even numbers of levels need a small shift.) The gradient passes the rounding with straight-through. There are no entries that could die. The authors report no codebook collapse and no need for commitment losses or re-seeding.

*Example.* The input $(0.3,-1.5,0.05)$ with levels $(5,5,3)$ is squeezed to $2\tanh0.3=0.58$, $2\tanh(-1.5)=-1.81$ and $\tanh0.05=0.05$. Rounding gives $(1,-2,0)$. Shifted to start at zero, these are the digits $(3,0,1)$. As a number with place values 1, 5 and 25 the token is $3+0+25=28$, out of 75.

**Lookup-free quantization** (LFQ, in MAGVIT-v2; Yu et al., 2023) uses only the sign of each number. $d$ numbers give $2^d$ codes, and the token is read as a binary number. An additional entropy term asks for two things at once: each single vector should be sure about its bits, and over a batch all codes should appear. (The self-supervised method DINO balances the same two wishes; Chapter 25.) The authors report that both reconstruction and generation improve as this vocabulary grows, which they did not see with the ordinary VQ-VAE.

**Binary spherical quantization** (BSQ; Zhao et al., 2024) first scales the vector to length 1 and then takes signs, $q=\mathrm{sign}(u)/\sqrt d$. Inputs and codes lie on the same sphere, so the quantization error is bounded.

**Residual quantization.** Quantize the vector, subtract the result, quantize the remainder with the next codebook, and so on. The sum of the chosen entries approximates the vector better and better. $S$ stages with $K$ entries describe $K^S$ combinations, but store only $S\cdot K$ vectors. For $K=16$ and $S=2$ these are 256 combinations from 32 stored vectors. RQ-VAE (Lee et al., 2022) uses it for images, with one shared codebook for all stages. SoundStream (Zeghidour et al., 2021) uses it for sound. If later stages are dropped at random in training, one model works at several bit rates.

```python
# Four quantizers. Each returns the quantized vector and an integer token.
import numpy as np
import torch


def straight_through(z, z_hard):
    # Value of z_hard in the forward pass, gradient of the identity backwards.
    return z + (z_hard - z).detach()


def vq(z, codebook):
    index = torch.cdist(z, codebook).argmin(-1)
    return straight_through(z, codebook[index]), index


def fsq(z, levels):
    """Odd numbers of levels: round floor(L/2) tanh(z) to an integer."""
    levels = torch.tensor(levels)
    half = levels // 2
    bounded = half * torch.tanh(z)
    digits = torch.round(bounded).long() + half       # 0 .. L-1 in each coordinate
    place = torch.cumprod(torch.cat([torch.ones(1).long(), levels[:-1]]), 0)
    return straight_through(bounded, torch.round(bounded)), (digits * place).sum(-1)


def lfq(z):
    bits = (z > 0).long()
    token = (bits * 2**torch.arange(z.shape[-1])).sum(-1)
    return straight_through(z, 2.0 * bits - 1), token


def residual_vq(z, codebooks):
    rest, total, tokens = z, torch.zeros_like(z), []
    for codebook in codebooks:
        index = torch.cdist(rest, codebook).argmin(-1)
        total = total + codebook[index]
        rest = rest - codebook[index]
        tokens.append(index)
    return straight_through(z, total), torch.stack(tokens, -1)


z = torch.tensor([[0.9, 0.2]], requires_grad=True)
z_q, token = vq(z, torch.tensor([[1.0, 1.0], [1.0, 0.0], [-1.0, 0.0]]))
((z_q - torch.tensor([[0.0, 2.0]]))**2).sum().backward()
print("VQ: token", token.item(), " value", z_q.tolist(),
      " encoder gradient", z.grad.tolist())
value, token = fsq(torch.tensor([[0.3, -1.5, 0.05]]), (5, 5, 3))
print("FSQ: value", value.tolist(), " token", token.item(), "of", 5 * 5 * 3)
value, token = lfq(torch.tensor([[0.3, -1.5, 0.05]]))
print("LFQ: value", value.tolist(), " token", token.item(), "of", 2**3)


def kmeans(x, k, steps=30):
    centres = x[:k].clone()
    for _ in range(steps):
        index = torch.cdist(x, centres).argmin(-1)
        for j in range(k):
            if (index == j).any():
                centres[j] = x[index == j].mean(0)
    return centres


torch.manual_seed(8)
points, test_points = torch.randn(20_000, 4), torch.randn(20_000, 4)
one_book = kmeans(points, 256)
stage_1 = kmeans(points, 16)
left = points - stage_1[torch.cdist(points, stage_1).argmin(-1)]
stage_2 = kmeans(left, 16)
error = lambda q: ((q - test_points)**2).sum(-1).mean().item()
print("squared error on 4 numbers of variance 1, always 8 bits per vector:")
print(f"  one codebook of 256 vectors   {error(vq(test_points, one_book)[0]):.3f}")
print(f"  two residual codebooks of 16  "
      f"{error(residual_vq(test_points, [stage_1, stage_2])[0]):.3f}")
quarter = torch.tensor([-1.5104, -0.4528, 0.4528, 1.5104])
each = quarter[(test_points[..., None] - quarter).abs().argmin(-1)]
print(f"  four levels per number        {error(each):.3f}")
print(f"  rate-distortion limit         {4 * 2**(-2 * 8 / 4):.3f}")
```

The last part compares the methods at the same price, 8 bits for a vector of four independent standard Gaussian numbers.

| Quantizer, 8 bits per vector | Squared error (without coding: 4) |
|---|---|
| One codebook with 256 entries | 0.402 |
| Two residual codebooks with 16 entries | 0.487 |
| Four fixed levels per number (best positions for a Gaussian) | 0.466 |
| Theoretical limit for very long blocks | 0.250 |

One large learned codebook is the best of the three, because it can place its entries freely. But it has to store and search 256 vectors, and for 16 bits it would be 65,536. The structured methods lose a little quality and scale easily. The limit is $4\cdot2^{-2R}$ with $R=2$ bits per number, the rate–distortion function of a Gaussian. It is reached only if very long blocks are quantized together.

### Latent autoencoders for diffusion

**Latent diffusion** (Rombach et al., 2021) also has two stages, but with continuous codes. First train an autoencoder that maps, for example, $512\times512\times3$ pixels to $64\times64\times4$ numbers. Then train a diffusion model on these codes. The diffusion model works with 48 times fewer numbers and does not spend effort on invisible details.

This autoencoder is trained like a VAE, but it is used differently. Its loss contains a pixel error, a perceptual error (the distance between features of a pretrained network), and an adversarial loss for sharp texture. The KL term towards the standard normal distribution has a very small weight. The codes are therefore *not* distributed like $\mathcal N(0,I)$, and nobody samples them from that prior. The small penalty only keeps the codes from growing without limit. The diffusion model is the learned prior, the second stage that we met in the section on holes. One practical point: the codes have an arbitrary scale. Diffusion schedules assume numbers with standard deviation near 1. So one divides the codes by their measured standard deviation.

**How many channels?** Here is the central trade-off. More numbers per position keep more detail, so the reconstruction improves. But the generator must now learn a distribution over more numbers, and many of them describe fine, irregular detail.

A small experiment shows both parts. The autoencoder is PCA on 8 by 8 digits with a varying number of components. The generator is always the same: a Gaussian mixture with ten parts, fitted to the codes. We measure quality with the **energy distance** between two sets of images, $2\mathbb E\Vert a-b\Vert-\mathbb E\Vert a-a'\Vert-\mathbb E\Vert b-b'\Vert$, which is zero for equal distributions. An unbiased estimate can be slightly negative.

```python
# More latent channels: better reconstruction, but a harder distribution to learn.
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

images = load_digits().data / 16
images = images[np.random.default_rng(10).permutation(len(images))]
training, held_out = images[:1000], images[1000:]


def energy_distance(a, b):
    """Zero for equal distributions; an unbiased estimate from two samples."""
    n, m = len(a), len(b)
    return (2 * cdist(a, b).mean() - cdist(a, a).sum() / (n * (n - 1))
            - cdist(b, b).sum() / (m * (m - 1)))


print("channels   reconstruction error   energy distance: decoded   generated")
channel_table = []
for channels in (2, 4, 8, 16, 32, 48):
    pca = PCA(channels).fit(training)                 # encoder and decoder
    codes = pca.transform(training)
    decoded = pca.inverse_transform(pca.transform(held_out))
    error = ((decoded - held_out)**2).sum(1).mean()
    generated = []
    for seed in range(5):                             # the same generator every time
        generator = GaussianMixture(10, covariance_type="full", reg_covar=1e-4,
                                    random_state=seed).fit(codes)
        samples = pca.inverse_transform(generator.sample(2000)[0])
        generated.append(energy_distance(samples, held_out))
    row = (channels, error, energy_distance(decoded, held_out), np.mean(generated))
    channel_table.append(row)
    print(f"{row[0]:6d} {row[1]:18.3f} {row[2]:26.4f} {row[3]:15.4f}")
```

| Channels | Reconstruction error | Energy distance, decoded real images | Energy distance, generated images | Part added by the generator |
|---|---|---|---|---|
| 2 | 3.323 | 0.3252 | 0.3326 | 0.007 |
| 4 | 2.415 | 0.1329 | 0.1320 | -0.001 |
| 8 | 1.544 | 0.0408 | 0.0464 | 0.006 |
| 16 | 0.718 | 0.0031 | 0.0114 | 0.008 |
| 32 | 0.170 | -0.0059 | 0.0031 | 0.009 |
| 48 | 0.008 | -0.0074 | 0.0030 | 0.010 |

From 2 to 16 channels the autoencoder is the bottleneck, and generation improves with it. From 32 to 48 the reconstruction error falls by another factor of 20, but the generated images do not become better. The part added by the generator grows slowly. In this toy the generated quality only stops improving. With large networks and images, Yao et al. (2025) report that it can get worse: more channels improve reconstruction, but the diffusion model then needs to be much larger and to train longer for the same quality.

### What makes a latent space easy to generate?

Reconstruction quality does not settle this question. The recent work can be sorted by its answer. All numbers below are FID values on ImageNet at $256\times256$ pixels as reported by the authors. FID is explained in the section on evaluation, and smaller is better.

*Give the codes a meaning.* VA-VAE (Yao et al., 2025) trains the autoencoder so that its codes agree with the features of a pretrained vision encoder, and reports 1.35. **Representation autoencoders** (RAE; Zheng et al., 2025) go further. They use a frozen pretrained encoder such as DINO, SigLIP or MAE as the first stage and train only a decoder. The codes have many dimensions but are semantically ordered. With an adapted diffusion Transformer they report 1.51 without and 1.13 with guidance. Tong et al. (2026) compare this approach with the VAE of the FLUX model for text-to-image models between 0.5 and 9.8 billion parameters and find it better at all sizes in pretraining. An improved version by Singh et al. (2026) reports 1.06 after 80 epochs.

*Train both stages together.* With the ordinary diffusion loss this does not work and can even make the result worse. A plausible reason is that the encoder can make the task easy by producing codes with little content. REPA-E (Leng et al., 2025) reports this failure. Its solution is to train the autoencoder through a representation-alignment loss instead. The authors report an FID of 1.12 with guidance and 1.69 without.

*Look at the geometry.* Du et al. (2026) disagree with the usual explanation that detailed codes are hard to generate because of their content. They argue that the decoder reacts very strongly to small errors in certain directions. If the diffusion model measures errors in the decoder's metric, most of the penalty disappears. They report 0.984.

*Change the size.* ViTok (Hansen-Estruch et al., 2025) finds that a larger encoder gives almost nothing, while a larger decoder improves reconstruction with mixed effects on generation. DC-AE (Chen et al., 2024) reaches a spatial compression of up to 128 per side, by learning the difference to a simple rearrangement of pixels into channels, and reports 19.1 times faster inference for a 512-pixel model on an H100 GPU with a better FID.

For *discrete* tokens the questions are similar. TiTok (Yu et al., 2024) describes a 256-pixel image with a sequence of 32 tokens instead of a grid of 256. NesTok (Zhang et al., 2026) trains sequences whose length can vary, so that one tokenizer serves several budgets. FeaTok (Zhang et al., 2026) trains its tokens to reconstruct pretrained features instead of pixels. Kubaty and coauthors (2026) keep the tokenizer and change only the choice of the codes. The nearest entry for each position is not the best choice for the whole image, and several sequences may reconstruct it equally well. They prefer the one that an autoregressive model can predict more easily.

*Drop the tokens.* A sequence model does not need integers. GIVT (Tschannen et al., 2023) predicts real-valued codes with a Gaussian mixture at the output instead of a softmax, and MAR (Li et al., 2024) uses a small diffusion model for each position.

What is established is modest: reconstruction error alone does not predict generation quality, and pretrained features help in many reported settings. Why they help is not settled. There is no accepted theory that predicts, from the properties of a latent space, how well a given generator will do.

### Can one representation both understand and generate?

A multimodal model should answer questions about images and also draw them (Chapter 26). It would be elegant to use the same visual tokens for both. But the two tasks want different things. *Understanding* needs meaning: "a dog on a beach", independent of the exact fur. *Generation* needs a complete description, from which every pixel can be decoded. A tokenizer trained on pixel error keeps the fur and has no reason to organize tokens by meaning. An encoder trained for meaning throws the fur away.

There are three strategies, and strong systems exist for each. *One set of tokens for everything*: Chameleon (2024) trains one Transformer on text and image tokens from a single tokenizer. *Two separate paths*: Janus (Wu et al., 2024) uses one encoder for understanding and another for generation. Its authors argue that a single encoder suffers from a conflict between the two roles. *One tokenizer that keeps both levels*: VQRAE (Du et al., 2025) starts from a pretrained encoder, uses its continuous features for understanding, and quantizes them for generation. EvoTok (Li et al., 2026) uses residual quantization, with early stages for details and later stages for meaning. UniWeTok (Zhuang et al., 2026) uses binary codes with 128 bits per token. HYDRA-X (Zhang et al., 2026) uses one vision Transformer for images and videos.

The third group reports good results on both tasks in 2025 and 2026. These are results of the authors, with different data, sizes and benchmarks. They show that sharing is possible. They do not show that it is better than two separate paths at equal cost. To decide this, one would need a comparison with the same data, the same number of tokens and the same compute, measured on reconstruction, generation and understanding. We did not find one.

## Evaluating generative models

Two images side by side convince nobody. An interviewer will ask how you know that model A is better than model B. No single number answers this, because at least four things can go wrong. The model may assign low probability to real data. Its samples may look wrong. They may lack variety. Or they may be copies of the training images.

### Likelihood in bits per dimension

If a model can evaluate or bound its likelihood, the average negative log-likelihood on *held-out* data is a clean measure. It is the forward KL plus the entropy of the data, and it is the length of a lossless code. To compare images of different sizes, divide by the number of values $D$, and divide by $\log2$ to change nats into bits:

```math
\text{bits per dimension}=\frac{-\log p_\theta(x)}{D\log2}.
```

A CIFAR-10 image has $32\cdot32\cdot3=3072$ values. A negative log-likelihood of 3,000 nats is $3000/(3072\cdot0.6931)=1.41$ bits per dimension. An uncompressed 8-bit image needs 8.

**The trap: a density is not a probability.** Pixels are integers from 0 to 255. A continuous model returns a density, and a density can be arbitrarily large. Imagine a model that puts a very narrow bump on each of the 256 integers. Its density at the data points grows without limit as the bumps get narrower, although it has learned nothing.

**Dequantization** repairs this. Spread each integer over its cell: add uniform noise $u$ between $-\frac12$ and $\frac12$ to every value. The continuous model implies a probability for the integer image $x$, namely its mass in the cell around $x$. By Jensen's inequality,

```math
\log P_\theta(x)=\log\int_{\text{cell}}p_\theta(x+u)\thinspace du=\log\mathbb E_u[p_\theta(x+u)]\ \ge\ \mathbb E_u[\log p_\theta(x+u)] .
```

The cell has volume 1, so the integral is an average. The average log density with noise is therefore a lower bound on the log-probability of a discrete model. Now both kinds of model can be compared. The narrow bumps are punished, because most of the noisy points miss them.

If the values are first scaled to $[0,1]$ by dividing by 256, the density changes by the factor 256 in every coordinate. Then one must subtract $D\log256$, that is, add 8 bits per dimension to the score. For data scaled to $[-1,1]$ the factor is 128, and one adds 7 bits. Missing or double corrections are a common source of wrong tables.

The program uses one pixel with four grey levels and the frequencies $0.1,0.4,0.4,0.1$. No model can be better than the entropy, 1.722 bits.

```python
# Bits per dimension: a density on 4 grey levels, with and without dequantization.
import numpy as np
from scipy.stats import norm

levels = np.arange(4)
frequency = np.array([0.1, 0.4, 0.4, 0.1])
entropy = -np.sum(frequency * np.log2(frequency))
print(f"entropy of the data: {entropy:.3f} bits per pixel")
# Uniform noise spreads grey level k over the cell from k - 1/2 to k + 1/2.
offset = (np.arange(10_000) + 0.5) / 10_000 - 0.5
one_hill = [(1.0, 1.5)]
four_bumps = list(zip(frequency, levels))
print("model               density at the levels   with uniform noise   cell masses")
for name, parts, std in (("one Gaussian", one_hill, 1.0),
                         ("one Gaussian", one_hill, 0.85),
                         ("four bumps", four_bumps, 0.1),
                         ("four bumps", four_bumps, 0.01)):
    log_density = lambda y: np.logaddexp.reduce(
        [np.log(f) + norm.logpdf(y, c, std) for f, c in parts])
    cdf = lambda y: sum(f * norm.cdf(y, c, std) for f, c in parts)
    naive = -np.sum(frequency * log_density(levels)) / np.log(2)
    spread = log_density(levels[:, None] + offset).mean(1)
    noisy = -np.sum(frequency * spread) / np.log(2)
    cells = -np.sum(frequency * np.log2(cdf(levels + 0.5) - cdf(levels - 0.5)))
    assert entropy <= cells + 1e-9 and cells <= noisy + 1e-9
    print(f"{name:12s} {std:5.2f} {naive:21.3f} {noisy:20.3f} {cells:13.3f}")
```

| Model | Density at the levels (wrong) | With uniform noise (valid bound) | Exact cell masses |
|---|---|---|---|
| One Gaussian, $\sigma=1$ | 1.795 | 1.855 | 1.816 |
| One Gaussian, $\sigma=0.85$ | 1.740 | 1.823 | 1.752 |
| Four bumps, $\sigma=0.1$ | -0.274 | 5.718 | 1.722 |
| Four bumps, $\sigma=0.01$ | -3.596 | 597.527 | 1.722 |

The wrong score of the narrow bumps is below the entropy, which is impossible for a real code. The noisy score never goes below the entropy. It can be far too pessimistic, as the bumps show: as a discrete model they are perfect. The best discrete model is not always the best target for the noisy bound. Learned noise, called variational dequantization, reduces this difference (Chapter 23).

### Why likelihood and sample quality can disagree

Theis, van den Oord and Bethge (2015) gave a short argument that every candidate should know.

*Good likelihood, terrible samples.* Take a good model $p$ and mix it with pure noise $r$: with probability 0.01 sample from $p$, with probability 0.99 from $r$. Then

```math
\log\big(0.01\thinspace p(x)+0.99\thinspace r(x)\big)\ge\log\big(0.01\thinspace p(x)\big)=\log p(x)-\log100 .
```

The mixture loses at most 4.61 nats *per image*. For a CIFAR-10 image this is 0.002 bits per dimension. Nobody would notice it in a table, but 99% of its samples are noise.

*Great samples, terrible likelihood.* A model that stores the training images and prints one of them has perfect samples. It gives every other image the probability zero.

So likelihood asks whether the model *covers* the data. Sample quality asks whether typical outputs look right. In many dimensions these are nearly independent questions. Report both, and do not support a claim about one with a number for the other.

### FID: what it measures and what it hides

The **Fréchet Inception Distance** (FID; Heusel et al., 2017) compares two sets of images. Send all images through the Inception-v3 network, a classifier, and keep a feature vector of 2,048 numbers for each. Compute the mean $\mu_r$ and covariance $\Sigma_r$ of the real features, and $\mu_g$ and $\Sigma_g$ of the generated ones. Treat both sets as Gaussian and take the squared Fréchet distance, also known as the squared Wasserstein-2 distance:

```math
\mathrm{FID}=\Vert\mu_r-\mu_g\Vert^2+\mathrm{tr}\big(\Sigma_r+\Sigma_g-2(\Sigma_r\Sigma_g)^{1/2}\big).
```

With one feature this is easy to read. The covariances are variances, and the trace term is $\sigma_r^2+\sigma_g^2-2\sigma_r\sigma_g=(\sigma_r-\sigma_g)^2$. If the real feature has mean 0 and standard deviation 1, and the generated one mean 0.3 and standard deviation 0.8, the FID is $0.09+0.04=0.13$. The first part sees a wrong average, the second a wrong spread, for example too little variety.

FID has known problems. *It is biased.* Two samples from the *same* distribution never have exactly the same mean and covariance, and every difference counts as positive. Already the mean term has the expectation $\frac{2}{N}\mathrm{tr}(\Sigma)$ for $N$ images on each side. In the program at the end of the hard questions, two samples of one 64-dimensional Gaussian have an FID of 3.3 with 500 points, 0.35 with 5,000 and 0.03 with 50,000. The truth is 0. So never compare FID values that were computed with different numbers of images. Chong and Forsyth (2019) add that even with equal numbers the bias differs between models, so that the wrong model may win. They extrapolate to infinitely many samples.

*It depends on details of the image processing.* Parmar, Zhang and Zhu (2021) show that the resizing filter and JPEG compression change the value. *It mixes two failures* into one number, wrong images and missing variety. *It looks only at means and covariances* of the features. And *it depends on one network*, which was trained to classify ImageNet. Jayasumana et al. (2023) report cases in which FID contradicts human raters. In 2026, Yang et al. trained generators directly to reduce this kind of distance. They reach an FID of 0.72 with one step, and at the same time find that a better FID can go together with visually worse samples. They therefore propose a metric that combines several feature spaces. A number that everybody optimizes stops being a good judge.

**An unbiased alternative.** The **maximum mean discrepancy** compares similarities instead of moments. Let $\kappa(x,y)$ be a kernel, a function that is large for similar inputs. Then

```math
\mathrm{MMD}^2(P,Q)=\mathbb E\thinspace\kappa(x,x')+\mathbb E\thinspace\kappa(y,y')-2\thinspace\mathbb E\thinspace\kappa(x,y),
```

with $x,x'$ from $P$ and $y,y'$ from $Q$. If the distributions agree, pairs from different sets are as similar as pairs from the same set, and the sum is zero. For the estimate, average the kernel over all pairs, but leave out the pairs of a point with itself. These would be too similar and would bring back a bias. The **Kernel Inception Distance** (KID; Bińkowski et al., 2018) uses the kernel $(x^\top y/d+1)^3$ on Inception features. CMMD (Jayasumana et al., 2023) uses CLIP features and a Gaussian kernel.

### Precision, recall, density and coverage

To separate fidelity from variety, we ask two questions. Is a generated sample near some real one? Is a real sample near some generated one?

Kynkäänniemi et al. (2019) define "near" with nearest neighbours in a feature space. Draw a ball around each real sample $x_i$, with the radius $r_i$ equal to the distance to its $k$-th nearest real neighbour. The union of the balls estimates where real data live. **Precision** is the share of generated samples that lie in this region. **Recall** exchanges the roles: it is the share of real samples that lie in the region built from the generated ones.

*Example in one dimension.* Take $k=1$. The real samples are 0, 1, 2 and an outlier at 10. The radii are 1, 1, 1 and 8. The generated samples are 0.5, 5 and 15. The ball around 10 reaches from 2 to 18, so it contains 5 and 15. All three samples count as real, and the precision is 1. One outlier made a huge region valid. This is a weakness that Naeem et al. (2020) criticise. They propose two numbers that use only the real balls. With $N$ real samples and $M$ generated samples $y_j$,

```math
\mathrm{density}=\frac1{kM}\sum_{j=1}^M\sum_{i=1}^N\mathbf 1\big[y_j\in B(x_i,r_i)\big],\qquad
\mathrm{coverage}=\frac1N\sum_{i=1}^N\mathbf 1\big[\text{some }y_j\in B(x_i,r_i)\big].
```

$B(x_i,r_i)$ is the ball, and $\mathbf 1[\cdot]$ is 1 if the statement is true and 0 otherwise. Density counts *how many* real balls contain a sample, instead of asking for only one. Coverage asks how many real balls were hit. In the example, 0.5 lies in two balls and the others in one each, so the density is $4/3$. Balls 0, 1 and 10 are hit, so the coverage is $3/4$. For two equal distributions the density is close to 1: a ball that was sized to hold $k$ of the other real points holds about $k$ of any $N$ equally distributed points.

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

The real data are $\mathcal N(0,I)$ in 8 dimensions, and the generator is $\mathcal N(0,t^2I)$. A value $t<1$ imitates truncation.

| Scale $t$ | Precision | Recall | Density | Coverage |
|---|---|---|---|---|
| 0.6 | 1.000 | 0.431 | 1.684 | 0.853 |
| 0.8 | 0.992 | 0.784 | 1.389 | 0.966 |
| 1.0 (perfect) | 0.946 | 0.957 | 1.007 | 0.967 |
| 1.25 | 0.794 | 0.992 | 0.624 | 0.893 |

Truncation raises precision and lowers recall, as expected. The perfect generator reaches only 0.946 and 0.957, because the balls miss the thin outer regions of the distribution. So a precision of 0.95 can be perfect. Always report the value of a second real data set as the reference.

The same program compares two samples of one distribution. With 100 samples each, the FID formula gives 0.54 on average, and with 1,000 samples 0.053, ten times less. The kernel distance gives $0.00705\pm0.00670$ and $-0.00025\pm0.00044$ (mean and standard error over 40 repetitions), in agreement with zero at both sizes.

### The feature space, and human judgement

All these numbers depend on the features. Stein et al. (2023) collected a large number of human judgements of realism and compared them with 17 metrics. No metric correlated strongly with the judgements. People found diffusion models more realistic than their FID suggested. One reason was the Inception network, and features of the self-supervised DINOv2 model gave a richer picture. For a product, a blind side-by-side comparison by people, with prompts from real use, remains the reference. Automatic numbers serve for daily work and for finding regressions. For text-to-image models one must also check whether the image follows the prompt. No metric in this section does this.

### Is the model copying?

A memorizing model has excellent FID, precision and recall. Stein et al. found that none of the metrics they studied separates memorization from other effects. It needs a test of its own.

For every generated sample, compute the distance to its nearest *training* image. Small distances alone prove nothing, because simple images resemble each other. So compute the same distances for held-out real images as a reference. If the generated samples are much closer to the training set than fresh real images are, the model copies. Then look at the closest pairs with your own eyes.

```python
# Copies or new images? Compare distances to the nearest training image.
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.datasets import load_digits
from sklearn.mixture import GaussianMixture

images = load_digits().data / 16
images = images[np.random.default_rng(10).permutation(len(images))]
training, held_out = images[:1000], images[1000:]
noise = np.random.default_rng(11).normal(size=(797, 64))


def fraction_too_close(samples):
    """Share of samples nearer to training data than 95% of the held-out images."""
    limit = np.quantile(cdist(held_out, training).min(1), 0.05)
    return (cdist(samples, training).min(1) < limit).mean()


pick = np.random.default_rng(12).integers(0, 1000, 797)
mixture = GaussianMixture(10, covariance_type="full", reg_covar=1e-3, random_state=0)
mixture.fit(training)
shifted = np.roll(training[pick].reshape(-1, 8, 8), 1, axis=2).reshape(-1, 64)
candidates = {"held-out images": held_out,
              "training images + small noise": training[pick] + 0.02 * noise,
              "training images, moved by one pixel": shifted,
              "Gaussian mixture, 10 parts": mixture.sample(797)[0]}
copies = {name: fraction_too_close(x) for name, x in candidates.items()}
for name, share in copies.items():
    print(f"{name:36s} share suspiciously close: {share:.3f}")
```

| Set | Share closer than 95% of the held-out images |
|---|---|
| Held-out images (reference) | 0.049 |
| Training images with a little noise | 1.000 |
| Training images, moved by one pixel | 0.000 |
| Samples of a Gaussian mixture | 0.000 |

The test finds the noisy copies perfectly. It misses the moved copies completely. A shift by one pixel changes almost every pixel value, although we see the same digit. Theis and coauthors warned of exactly this. Therefore repeat the test in a feature space that ignores small shifts. The mixture gives 0 and not the expected 0.05. Its samples are on average *further* from the training images than real images are. This is not a sign of creativity, but of low fidelity.

**A practical report** contains: held-out likelihood if available; FID or KID with the number of images, the feature network and the image processing; precision and recall, or density and coverage, with a real-against-real reference; a copy test; a human comparison; several training seeds; and the sampling settings, because guidance and truncation move all numbers.

## Energy-based models and noise-contrastive estimation

All models so far were built so that their probabilities add up to one, or so that a bound is available. An **energy-based model** gives up this restriction. Any network $E_\theta$ that returns one number defines a distribution:

```math
p_\theta(x)=\frac{e^{-E_\theta(x)}}{Z(\theta)},\qquad Z(\theta)=\int e^{-E_\theta(x)}\thinspace dx .
```

Low energy means high probability. $Z$ is the **partition function**, the number that makes everything add up to one.

*A finite example.* Three states have the energies $0$, $\log2$ and $\log4$. The weights $e^{-E}$ are $1$, $\frac12$ and $\frac14$. Their sum is $Z=\frac74$, so the probabilities are $\frac47$, $\frac27$ and $\frac17$. If we add 5 to every energy, all weights and also $Z$ are multiplied by $e^{-5}$, and the probabilities stay the same. Only energy *differences* have a meaning. For images the sum would run over all possible images, and $Z$ cannot be computed.

The same problem hides in other places: a softmax over a million words, a contrastive loss, a posterior in Bayesian statistics. This is why interviewers like the topic.

**The likelihood gradient has two phases.** We differentiate $\log p_\theta(x)=-E_\theta(x)-\log Z(\theta)$. For the second part,

```math
\nabla_\theta\log Z=\frac1Z\int\nabla_\theta e^{-E_\theta(x)}\thinspace dx=-\int\frac{e^{-E_\theta(x)}}{Z}\nabla_\theta E_\theta(x)\thinspace dx=-\mathbb E_{x\sim p_\theta}[\nabla_\theta E_\theta(x)] .
```

So

```math
\nabla_\theta\thinspace\mathbb E_{\text{data}}[\log p_\theta]=-\mathbb E_{\text{data}}[\nabla_\theta E_\theta(x)]+\mathbb E_{x\sim p_\theta}[\nabla_\theta E_\theta(x)] .
```

The first term, the **positive phase**, lowers the energy at the data. The second term, the **negative phase**, raises the energy at the places where the *model* puts its mass. Without it, the network could lower the energy everywhere and learn nothing. At the optimum both averages are equal. In the example with three states, let the energy of state 1 be a parameter. Its gradient is minus the share of state 1 in the data plus its probability $\frac47$ in the model. If the data show state 1 in only 40% of the cases, the gradient of the likelihood is $-0.4+0.571=0.171$: raise this energy.

**Sampling is the hard part.** The negative phase needs samples from the model. **Langevin dynamics** walks downhill on the energy and adds noise:

```math
x\leftarrow x-\frac\epsilon2\nabla_xE_\theta(x)+\sqrt\epsilon\thinspace\xi,\qquad\xi\sim\mathcal N(0,I).
```

For small steps $\epsilon$ and a long run, the points are distributed almost like $p_\theta$. But "long" can be very long. If two valleys are separated by a hill, a walker needs a rare lucky sequence of steps to cross it.

**Contrastive divergence** starts short chains at the data and runs only a few steps. This makes training possible. But the samples stay near the data, so the model does not learn about its own low-energy regions elsewhere. The program shows this for an energy with two valleys. The parameter $\theta$ tilts the landscape. The data prefer the right valley with 75%.

```python
# An energy with two wells: Langevin sampling, and what short chains cannot see.
import numpy as np


def two_wells(theta, x):
    """E(x) = 2 (x^2 - 1)^2 + theta x: wells near -1 and +1, tilted by theta."""
    return 2 * (x**2 - 1)**2 + theta * x


grid = np.linspace(-3, 3, 6001)
weight = lambda theta: np.exp(-two_wells(theta, grid))
mean_x = lambda theta: np.sum(grid * weight(theta)) / np.sum(weight(theta))
share_right = lambda theta: np.sum(weight(theta)[grid > 0]) / np.sum(weight(theta))
langevin_rng = np.random.default_rng(14)


def langevin(x, theta, steps, eps=0.01):
    for _ in range(steps):
        slope = 8 * x * (x**2 - 1) + theta
        x = x - eps / 2 * slope + np.sqrt(eps) * langevin_rng.normal(size=x.shape)
    return x


# All chains start in the right well of a symmetric landscape.
for steps in (10, 100, 1000, 10_000):
    x = langevin(np.full(20_000, 1.0), 0.0, steps)
    print(f"{steps:6d} steps: share of chains in the right well {np.mean(x > 0):.3f}")
# Data: 75% right, 25% left. The model starts with theta = 0, half and half.
theta_exact = min(np.linspace(-1.5, 0, 1501), key=lambda t: abs(share_right(t) - 0.75))
data_x = np.where(langevin_rng.random(20_000) < 0.75, 1.0, -1.0)
data_x = langevin(data_x, theta_exact, 200)           # settle inside each well
print(f"model with the right tilt {theta_exact:.3f}: share right "
      f"{share_right(theta_exact):.3f}")
# Gradient of log-likelihood in theta: -E_data[x] + E_model[x].
exact = -data_x.mean() + mean_x(0.0)
print(f"exact gradient at theta = 0: {exact:.3f}")
for steps in (10, 100, 1000, 10_000):
    negatives = langevin(data_x.copy(), 0.0, steps)   # contrastive divergence
    print(f"  chains of {steps:5d} steps started at the data: "
          f"{-data_x.mean() + negatives.mean():.3f}")
```

| Steps per chain | Chains in the right valley, all started right, symmetric landscape | Estimated gradient for $\theta$ (exact: $-0.489$) |
|---|---|---|
| 10 | 1.000 | -0.025 |
| 100 | 0.916 | -0.116 |
| 1,000 | 0.558 | -0.449 |
| 10,000 | 0.499 | -0.469 |

Chains of 10 steps have almost no chance to change the valley. They return the proportions of the data, the two phases cancel, and the gradient is nearly zero although the model is wrong. Common repairs keep the chains alive between updates (**persistent chains**), store old samples in a buffer and start from them, keep the energies small with a penalty, or add noise at several levels so that the valleys are connected. The last idea leads to diffusion models.

**Avoiding the normalizer: score matching.** The score is $\nabla_x\log p_\theta(x)=-\nabla_xE_\theta(x)$. $Z$ does not depend on $x$ and disappears. So we can fit the score instead of the density (Chapter 24).

**Avoiding the normalizer: classification.** **Noise-contrastive estimation** (NCE; Gutmann and Hyvärinen, 2010) turns the problem into a question with two answers. Mix the data with an equal number of noise samples from a known density $r(x)$, and train a classifier to tell them apart. By Bayes' rule, the perfect classifier says

```math
P(\text{data}\mid x)=\frac{p_{\text{data}}(x)}{p_{\text{data}}(x)+r(x)}=\sigma\Big(\log\frac{p_{\text{data}}(x)}{r(x)}\Big),
```

where $\sigma$ is the sigmoid. Its logit is the logarithm of a density ratio. So we *write* the logit as $-E_\theta(x)+c-\log r(x)$, with a free number $c$, and train with the ordinary logistic loss. If the network can represent the truth and there is enough data, then $-E_\theta(x)+c$ becomes $\log p_{\text{data}}(x)$, and $c$ becomes $-\log Z$. The normalizer was learned like any other parameter.

The noise matters. If it lies far from the data, the classification is trivial, the loss is near zero, and nothing is learned about the shape of the data. Good noise is similar to the data. In the program, the model learns a Gaussian without being told its normalizer: mean 1.504 (true 1.5), standard deviation 0.697 (0.7), and $c=-0.559$ (true $-0.562$).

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

Negative sampling in word2vec is a simplified form of NCE. InfoNCE, the loss of contrastive learning, is a version with many classes (Chapter 25). This explains why contrastive losses learn density *ratios* and not densities.

**Where energies appear today.** A classifier defines an energy over its inputs, $-\log\sum_ye^{f_y(x)}$ with the logits $f_y$, which is used to detect unusual inputs (Chapter 57). Grathwohl et al. (2019) train this energy together with the classifier. Reward models and verifiers can be read as energies over answers. For images, the difficulty of sampling long kept energy-based models at low resolutions, as Lee and coauthors (2026) describe. They train a Transformer energy function on latent codes and report an FID of 3.82 on ImageNet at $256\times256$ without guidance. Equilibrium matching (Wang and Du, 2025) learns the gradient of an implicit energy that does not depend on time and samples by gradient descent. The authors report 1.90.

### Hopfield networks: memory as descent on an energy

You hear three notes and remember the whole song. A **Hopfield network** (Hopfield, 1982) is a simple model of this. It stores patterns, and it completes a damaged pattern by going downhill on an energy.

The state is a vector $s$ with $N$ units, each $+1$ or $-1$. We store $P$ patterns $\xi^1,\ldots,\xi^P$ of the same form. The energy and the weights are

```math
E(s)=-\tfrac12\thinspace s^\top Ws,\qquad W=\frac1N\sum_{\mu=1}^P\xi^\mu(\xi^\mu)^\top-\frac PN I .
```

The rule for $W$ is called **Hebb's rule**: units that agree in many patterns get a positive connection. The last term removes the diagonal, so that no unit is connected to itself. To retrieve, update one unit after the other:

```math
s_i\leftarrow\mathrm{sign}(h_i),\qquad h_i=\sum_jW_{ij}s_j .
```

The number $h_i$ is the **local field**, the weighted vote of the other units.

*Example.* We store $\xi^1=(1,1,1,1,1,1)$ and $\xi^2=(1,-1,1,-1,1,-1)$ and start from pattern 1 with a wrong first unit, $s=(-1,1,1,1,1,1)$. The overlaps with the patterns are $\xi^1\cdot s=4$ and $\xi^2\cdot s=-2$. So $h_1=\frac{1\cdot4+1\cdot(-2)}6-\frac26\cdot(-1)=\frac46$. It is positive, so the first unit flips to $+1$. The state is now pattern 1. The energy fell from $-0.667$ to $-2$.

**Energy never increases.** Change only unit $i$, by the amount $\Delta s_i$. $W$ is symmetric and has a zero diagonal, so the terms of $s^\top Ws$ that contain unit $i$ are $2s_i\sum_jW_{ij}s_j=2s_ih_i$. Therefore

```math
\Delta E=-\Delta s_i\thinspace h_i .
```

The update gives $s_i$ the sign of $h_i$. If it changes, $\Delta s_i$ has the sign of $h_i$ too, and $\Delta E\le0$. In the example, $\Delta E=-2\cdot\frac46=-1.333$. There are finitely many states, so the network must stop at a state where no unit wants to change. If *all* units are updated at the same time, the argument fails, and the network can jump between two states forever.

```python
# Two stored patterns of six units: the classical and the modern update.
import numpy as np

patterns = np.array([[1, 1, 1, 1, 1, 1], [1, -1, 1, -1, 1, -1]])
W = (patterns.T @ patterns - 2 * np.eye(6)) / 6       # Hebb's rule, zero diagonal
energy = lambda s: -0.5 * s @ W @ s
state = np.array([-1, 1, 1, 1, 1, 1])                 # pattern 1 with one wrong unit
print("fields", np.round(W @ state, 3).tolist(), " energy", round(energy(state), 3))
for i in range(6):
    before, field = energy(state), W[i] @ state
    new = 1 if field >= 0 else -1
    change = new - state[i]
    state[i] = new
    assert np.isclose(energy(state) - before, -change * field)
print("settled", state.tolist(), " energy", round(energy(state), 3))
unit = patterns / np.sqrt(6)                          # stored vectors of length 1
query = np.array([-1, 1, 1, 1, 1, 1]) / np.sqrt(6)
for beta in (0.1, 1.0, 10.0):
    weights = np.exp(beta * unit @ query)
    weights /= weights.sum()
    print(f"beta {beta:4.1f}: weights {np.round(weights, 3).tolist()}")
```

**Capacity.** How many patterns fit? Start exactly at pattern 1 and look at unit $i$, multiplied by its correct value:

```math
h_i\xi_i^1=\frac{N-1}N+\frac1N\sum_{\mu\ne1}\sum_{j\ne i}\xi_i^1\xi_i^\mu\xi_j^\mu\xi_j^1 .
```

The first term is the signal, almost 1. The second is **crosstalk** from the other patterns. For random patterns it is a sum of $(P-1)(N-1)$ terms that are $+1$ or $-1$ with equal probability, divided by $N$. Its variance is about $PN/N^2=P/N$. The unit is wrong if the crosstalk is below $-1$. So the error rate depends only on the load $P/N$, and the number of patterns can grow only in proportion to $N$. The exact analysis with methods from physics gives a critical load near 0.14 (Amit, Gutfreund and Sompolinsky, 1985). Above it, errors cause further errors, and the memory breaks down completely. Mixtures of several patterns are additional, false minima.

In the laboratory at the end of this section, with $N=200$ units and a start with 5% wrong bits, 18 of 20 tested patterns are retrieved at load 0.10, 13 of 20 at 0.14, 4 of 20 at 0.20, and none at 0.30. A pattern with 20% wrong bits is recovered at load 0.05, and the energy falls or stays equal in each of the 1,000 updates.

### Modern Hopfield networks and attention

The crosstalk is large because the energy is quadratic: many weak similarities add up and beat one strong similarity. **Dense associative memories** (Krotov and Hopfield, 2016) use a steeper function of the similarity, $E=-\sum_\mu F(\xi^\mu\cdot s)$. If $F$ is a power $n$, the strong similarity wins more clearly and the capacity grows like $N^{n-1}$. With an exponential function it grows exponentially with $N$ (Demircigil et al., 2017).

Ramsauer et al. (2020) use continuous vectors $\xi\in\mathbb R^d$. The stored patterns are the rows $x_\mu$ of a matrix $X$, and the energy is

```math
E(\xi)=-\frac1\beta\log\sum_{\mu=1}^P\exp(\beta\thinspace x_\mu^\top\xi)+\tfrac12\xi^\top\xi .
```

The first term is low if $\xi$ is similar to a stored pattern. The second keeps $\xi$ from growing. The number $\beta$ is an inverse temperature: a large $\beta$ counts only the best match.

*Where is the minimum?* The gradient of the first term is $-\sum_\mu a_\mu x_\mu$, with the softmax weights $a_\mu=e^{\beta x_\mu^\top\xi}/\sum_\nu e^{\beta x_\nu^\top\xi}$. The gradient of the second is $\xi$. Setting the sum to zero suggests the update

```math
\xi^{\text{new}}=\sum_\mu a_\mu x_\mu=X^\top\mathrm{softmax}(\beta X\xi) .
```

*Does it go downhill?* The first term is concave (minus a convex log-sum-exp), so it lies below each of its tangents. Replace it by its tangent at the present $\xi$. The result lies above the true energy and touches it at the present point. The update is exactly the minimum of this upper curve. So the energy at the new point is at most the upper curve there, which is at most the energy at the old point. This is known as the concave–convex procedure.

**This update is attention.** The query is $\xi$, the keys and the values are the stored patterns, and $\beta$ plays the role of $1/\sqrt d$ in a Transformer. One attention step is one step of memory retrieval. In the example with six units, scaled to vectors of length 1, the similarities of the damaged pattern are $\frac46$ and $-\frac26$. With $\beta=0.1$ the weights are 0.525 and 0.475, so the output is almost the average of both patterns. With $\beta=1$ they are 0.731 and 0.269. With $\beta=10$ the first weight is 1.000 after rounding. A small $\beta$ *mixes*, a large $\beta$ *retrieves*. A state between, which averages a group of similar patterns, is called metastable.

If the patterns are well separated, one update is enough, and the number of patterns can grow exponentially with $d$. Exercise 22.7 derives why. In the laboratory, 1,000 random patterns in 64 dimensions with $\beta=64$ return a noisy query to its pattern with cosine 1.0000 after one update.

There is another reading of the same formula. Softmax attention is a kernel regression: a weighted average of values, with weights given by the similarity of the keys (Chapter 19). A recent thesis connects memory and generation (Pham, 2026). Diffusion models with little training data have an energy valley around each training sample, and with more data new valleys appear that blend several samples. The author sees in these "false" memories the beginning of generalization.

### Boltzmann machines and contrastive divergence

A **Boltzmann machine** is a Hopfield network with random updates. Its units are 0 or 1, and $p(x)\propto e^{-E(x)}$ with $E(x)=-\frac12x^\top Wx-b^\top x$. With additional hidden units it can describe complicated distributions, but every quantity needs samples from a system in which everything is connected with everything.

The **restricted Boltzmann machine** (RBM) has visible units $v$ and hidden units $h$, and connections only *between* the two groups:

```math
E(v,h)=-v^\top Wh-b^\top v-c^\top h .
```

**Conditionals factorize.** Fix $v$. Then $-E$ is a sum $\sum_jh_ja_j$ plus a constant, with $a_j=c_j+v^\top W_{:j}$, where $W_{:j}$ is column $j$. The exponential of a sum is a product, so the hidden units are independent given $v$. Each one is 1 with probability

```math
p(h_j=1\mid v)=\frac{e^{a_j}}{1+e^{a_j}}=\sigma(a_j),\qquad\text{and in the same way}\qquad p(v_i=1\mid h)=\sigma(b_i+W_{i:}h).
```

So we can sample a whole layer at once and alternate between the layers. This is **block Gibbs sampling**.

**Free energy.** The hidden units can be summed out on paper. Because of the product form, the sum over $2^{n_h}$ states becomes a product of $n_h$ small sums:

```math
\sum_he^{-E(v,h)}=e^{b^\top v}\prod_j\big(1+e^{a_j}\big),\qquad\text{so}\qquad F(v)=-b^\top v-\sum_j\log\big(1+e^{c_j+v^\top W_{:j}}\big)
```

and $p(v)=e^{-F(v)}/Z$. *Example:* one visible and one hidden unit with $W=2$, $b=0$ and $c=-1$. For $v=0$ the weight is $1+e^{-1}=1.368$, for $v=1$ it is $1+e^{1}=3.718$. So $p(v=1)=3.718/5.086=0.731$. Although $b=0$, the visible unit prefers 1, because the hidden unit pulls it up.

**Gradient and contrastive divergence.** The two phases of an energy-based model become

```math
\frac{\partial\log p(v)}{\partial W}=\mathbb E\big[vh^\top\mid v\big]-\mathbb E_{(v,h)\sim p}\big[vh^\top\big] .
```

The first term is exact, because $\mathbb E[h\mid v]=\sigma(a)$. The second needs samples from the model. **Contrastive divergence** with $k$ steps, CD-1 for a single step (Hinton, 2002), starts a Gibbs chain at the data point, runs these steps, and uses the end of the chain. Often $k=1$.

This is an approximation with a bias. Sutskever and Tieleman (2010) prove that the CD update is not the gradient of any function. The bias is small if one step already forgets the start. It grows with the weights, because then the chain hardly moves. **Persistent CD** (Tieleman, 2008) continues the chains from update to update instead of restarting them at the data. With small learning rates the model changes slowly, and the chains can follow it.

The laboratory has an RBM so small that everything can be enumerated.

| Size of the weights | Cosine between the expected CD-1 update and the exact gradient | Relative size of the error |
|---|---|---|
| start values | 0.999 | 0.104 |
| 4 times larger | 0.962 | 0.430 |
| 8 times larger | 0.823 | 0.634 |

The direction stays useful even where the size of the error is large. Training with CD-1 raises the exact log-likelihood per example from $-4.16$ to $-3.91$ nats. The best possible value on these data, minus the entropy of the training sample, is $-3.22$. An RBM with four hidden units cannot reach it.

**Why this history matters in interviews.** Stacks of RBMs were the first successful way to prepare deep networks for training. Better initialization, normalization and training from end to end replaced them. The ideas are still in use. Positive and negative phases return in contrastive learning, the partition function is the problem of every energy-based model, and the energy view of attention is the modern Hopfield network.

### Deep belief networks and greedy layer-wise pretraining

A **deep belief network** (DBN; Hinton, Osindero and Teh, 2006) is a generative model with several layers of binary hidden units. Its two top layers form an RBM. All lower connections point downwards:

```math
p(v,h^1,\dots,h^L)=p(v\mid h^1)\thinspace p(h^1\mid h^2)\cdots p(h^{L-2}\mid h^{L-1})\thinspace p(h^{L-1},h^L),
```

with $`p(h^{l-1}_i=1\mid h^l)=\sigma(b_i+W_{i:}h^l)`$. To generate, run Gibbs sampling in the top RBM and then sample once from layer to layer down to $v$. Do not confuse it with a **deep Boltzmann machine** (Salakhutdinov and Hinton, 2009). There no connection has a direction, and the inference of a layer needs information from below and from above.

**Greedy training.** The exact likelihood is out of reach, so the layers are trained one after the other. Train an RBM on the data. Compute the probabilities of its hidden units for each training example. Treat them as data for a second RBM, and so on.

*Why should this improve the model?* The ELBO gives the answer. With $h^1$ as the latent variable and any guide $q$,

```math
\log p(v)\ge\mathbb E_{q(h^1\mid v)}\big[\log p(h^1)+\log p(v\mid h^1)\big]+H\big(q(h^1\mid v)\big),
```

where $H$ is the entropy. Now read the trained first RBM as a model with a prior $p(h^1)$, its own marginal over $h^1$, and the decoder $p(v\mid h^1)$. For an RBM the posterior $p(h^1\mid v)$ is known exactly. Use it as $q$. Then the bound is *tight*: it equals $\log p(v)$.

Next, freeze $q$ and the decoder and improve only the prior. The bound contains the prior only in $\mathbb E_q[\log p(h^1)]$, which is the log-likelihood of the hidden activations. So train a second RBM on them. If it starts with the weights of the first one, turned around (Exercise 22.12), it begins as exactly the old prior, and every improvement raises the bound.

What is guaranteed? The bound rises. The true $\log p(v)$ itself may go up and down, because the bound is no longer tight after the first change. But it can never fall below its value at the start, since the bound started there and only rose. This argument needs a second hidden layer with as many units as the visible layer, so that the weights can be copied, and exact likelihood training. In practice people use other layer sizes and contrastive divergence. Then the guarantee is only a motivation.

**Uses.** The weights of the upward pass can start a deep classifier, which is then trained with labels by backpropagation. This is **fine-tuning**. Hinton and Salakhutdinov (2006) used the same stacking to start deep autoencoders, which compressed better than PCA. Erhan et al. (2010) studied why it helps. Their experiments support a regularization effect: the pretrained start leads the supervised training into a region of solutions that generalize better. From about 2012, ReLU units, careful initialization, dropout, batch normalization and large labelled data sets made training from a random start work, and pretraining with RBMs disappeared. Its idea lives on in self-supervised pretraining followed by fine-tuning (Chapter 25).

**Laboratory.** The program trains an RBM with 16 hidden units on black-and-white digits (1,400 training and 397 test images) and computes its *exact* test log-likelihood by going through all $2^{16}=65{,}536$ hidden states. Then it stacks two RBMs with 100 and 50 hidden units. It compares their features with raw pixels, and a deep network started from them with one started at random, when only 5 or 50 labels per class are known.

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

The RBM reaches $-20.14$ nats per test image. A model with independent pixels reaches $-25.30$. So the hidden units describe real dependencies. (The VAEs of the digit laboratory, trained with other settings, reached about $-17$ on the same split.)

| Features or start | 5 labels per class | 50 labels per class |
|---|---|---|
| Linear classifier on raw pixels | 0.799 | 0.920 |
| Linear classifier on 100 random units | 0.737 | 0.877 |
| Linear classifier on RBM layer 1 | 0.795 | 0.894 |
| Linear classifier on layers 1 and 2 | 0.789 | 0.898 |
| Deep network, started from the DBN and fine-tuned | 0.783 | 0.917 |
| Deep network, random start | 0.737 | 0.908 |

The standard errors over ten label draws are about 0.01 with 5 labels and 0.003 with 50. The result is mixed, and it is worth reading honestly. For a *linear* classifier, RBM features beat random features but not the raw pixels. On this easy data set the pixels are already good. The benefit appears where the method was meant to help: a *deep* network gains almost 5 points from the pretrained start when labels are few, and only 1 point when there are more. This is the pattern that Erhan et al. describe. It is one small data set and one architecture, so it illustrates the mechanism and does not measure the effect in general.

### Executable Hopfield and Boltzmann checks

This program checks the energy descent, the capacity, the equality of the modern update with attention, the free energy, and the bias of contrastive divergence. All numbers were quoted above.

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

The last program puts the main parts into PyTorch in the form that interviewers ask for: a VAE class with an explicit bound, the learned noise level, KL warm-up, the importance-weighted bound, a check of the closed-form KL, and vector quantization with straight-through. Four Gaussian clusters in the plane are the data. When you write such a class yourself, check three things first. Both terms are *summed* over their coordinates and only then averaged over the batch. The noise is drawn anew in each call. And the constant $\log(2\pi)$ is included if you want to report the value.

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

The negative ELBO of the last batch is 2.255 nats, with 3.527 nats of KL. The reconstruction part is negative, because the learned noise is small and the density is larger than 1. The four clusters receive 24.3% to 25.5% of the samples. The bounds on 1,000 new points rise from $-2.211$ ($K=1$) to $-2.062$ ($K=10$) and $-2.031$ ($K=200$). The gap of 0.18 nats is what the Gaussian guide and the encoder lose. We can compare with the truth. If the clusters did not overlap, the entropy would be $\log4+1+\log(2\pi\cdot0.09)=1.816$ nats. So about 0.2 nats remain to the best possible value $-1.816$: a continuous map from one round Gaussian cloud must stretch some of its mass over the empty space between the four clusters.

## Interview questions with model answers

These answers are short enough to be spoken in one or two minutes. Say the idea first, then the formula, then a limitation.

**"Derive the ELBO."** Let $q(z\mid x)$ be any distribution over the latent. Then $\log p(x)=\log\int q(z\mid x)\frac{p(x,z)}{q(z\mid x)}dz$, the logarithm of an average under $q$. By Jensen's inequality it is at least the average of the logarithm, $\mathbb E_q[\log p(x,z)-\log q(z\mid x)]$. The gap is exactly $D_{\mathrm{KL}}(q(z\mid x)\Vert p(z\mid x))$, so the bound is tight if $q$ is the true posterior. With $p(x,z)=p(x\mid z)p(z)$ it becomes reconstruction minus the KL divergence to the prior.

**"Why do we need the reparameterization trick?"** The encoder decides from which distribution we sample, and we cannot backpropagate through a random draw. We write $z=\mu+\sigma\epsilon$ with $\epsilon\sim\mathcal N(0,I)$. The randomness no longer depends on the parameters, so the derivative passes through $\mu$ and $\sigma$. The estimate uses the slope of the decoder's log-likelihood and has low variance. It needs a continuous latent and a differentiable decoder.

**"Why are VAE samples blurry?"** For two reasons. A Gaussian decoder with a fixed variance is trained by squared error, and the best answer under squared error is the average of all images that share this latent value. An average of sharp images is blurred. Second, samples come from the prior, and the prior may hit regions that no training image was encoded to. A decoder that can choose one sharp answer, more precise latents, and a learned prior help.

**"What is posterior collapse and how do you fix it?"** The encoder returns the prior for every input, so the latent carries no information. First find the cause. If the assumed decoder noise is too large, a precise latent is not worth its price: lower the noise or $\beta$, or learn the noise. If the decoder can model the data alone, weaken it or guarantee some nats with free bits. If the encoder is too slow at the start, use KL warm-up or more encoder steps. Watch the KL per coordinate and test whether swapped latents change the output.

**"What does $\beta$ do in a $\beta$-VAE?"** It is the price of information. The KL term is the rate, the nats that the latent carries. The reconstruction term is the distortion. A larger $\beta$ buys less information and accepts worse reconstructions. With a Gaussian decoder, $\beta$ and the noise variance act through their product, as long as we ignore the constant of the likelihood. A large $\beta$ can encourage separated factors, but nothing guarantees it.

**"How is a VQ-VAE trained if quantization has no gradient?"** The forward pass uses the nearest codebook entry. The backward pass copies the decoder's gradient to the encoder output, as if the quantizer were the identity. A codebook loss or a moving average moves the entries to the encoder outputs, and a commitment loss keeps the encoder near its entries. Afterwards a second model learns the distribution of the tokens.

**"What is the reconstruction loss of an autoencoder measuring?"** *(Reported: company not stated, PracHub, 2026, in our wording.)* It measures how well the input can be recovered from the code. It is best read as a negative log-likelihood of the input given the code. Squared error means Gaussian noise with a fixed variance, and binary cross-entropy means binary pixels. A low value proves that the code keeps the information that this noise model values. It does not prove that the code is useful for a later task, or that random codes decode to something sensible. A plain autoencoder with a large code can reach a low loss by copying. A VAE adds the price for information.

**"Why is the KL divergence not symmetric, and when does the direction matter?"** *(Reported: company not stated, PracHub, 2026, in our wording.)* Because the average is taken under the first distribution. For $p=(0.5,0.5)$ and $q=(0.9,0.1)$, $D_{\mathrm{KL}}(p\Vert q)=0.511$ and $D_{\mathrm{KL}}(q\Vert p)=0.368$ nats. If $p$ is the data and $q$ a limited model, minimizing $D_{\mathrm{KL}}(p\Vert q)$ covers all data and may produce samples between the modes. Minimizing $D_{\mathrm{KL}}(q\Vert p)$ stays where $p$ is large and may drop modes. This is also the price of variational inference: a guide with one peak settles on one part of a posterior with several. There are special families in which both directions agree, for example Gaussians with the same covariance. The Jensen–Shannon divergence is a symmetric alternative.

**"FID went down after our change. Can we ship?"** Not on this basis alone. Check that both values use the same number of images, the same features and the same image processing. Compare the difference with the variation between seeds. Look at precision and recall, since FID may have improved by losing variety. Test for copies of training images. And run a blind human comparison on prompts from the product.

## Hard interview questions with worked answers

Interviews on generative modelling mix derivations with questions about evaluation. The usual trap is to treat likelihood and sample quality as the same thing. Say clearly which distribution an average is taken under. Most mistakes in this field are mistakes about this.

**Q1 (math). "Show that the gap between the log-likelihood and the ELBO is a KL divergence."** $\log p(x)$ does not depend on $z$, so it equals its own average under any $q(z\mid x)$. Bayes' rule gives $p(x)=p(x,z)/p(z\mid x)$ for every $z$. So $`\log p(x)=\mathbb E_q[\log p(x,z)-\log p(z\mid x)]`$. Add and subtract $\log q(z\mid x)$ inside the average:

```math
\log p(x)=\underbrace{\mathbb E_q\Big[\log\frac{p(x,z)}{q(z\mid x)}\Big]}_{\text{ELBO}}+\underbrace{\mathbb E_q\Big[\log\frac{q(z\mid x)}{p(z\mid x)}\Big]}_{D_{\mathrm{KL}}(q\Vert p(z\mid x))}.
```

The second term is never negative, so the first is a lower bound, with equality exactly if $q$ is the posterior. Raising the ELBO in $q$ is approximate inference. Raising it in the model parameters is approximate maximum likelihood. The two influence each other: with a limited $q$, the model is drawn towards posteriors that $q$ can represent. In a Gaussian model with a linear decoder the posterior is Gaussian, and a Gaussian $q$ closes the gap. The program below checks this.

**Q2 (depth). "Distinguish the approximation gap from the amortization gap."** Fix one $x$. The approximation gap is what remains with the *best* member of the family of guides, $\log p(x)-\max_{q\in\mathcal Q}\mathrm{ELBO}(q)$. It exists because, for example, a Gaussian with independent coordinates cannot describe a correlated or a two-peaked posterior. The amortization gap is what we lose in addition because one network has to answer for all inputs, $\max_{q\in\mathcal Q}\mathrm{ELBO}(q)-\mathrm{ELBO}(q_\phi(\cdot\mid x))$. To measure it, take the encoder's answer for a test image and optimize its mean and variance for this image alone. The improvement is the amortization gap. The rest of the way to an estimate of $\log p(x)$ is the approximation gap. Cremer et al. (2018) found the amortization gap often larger. The cures differ: flow posteriors for the first; larger encoders or a few refinement steps for the second.

**Q3 (math). "What is the importance-weighted bound, and why can tighter bounds give worse encoders?"** With $K$ draws $z_k\sim q(z\mid x)$ and weights $w_k=p(x,z_k)/q(z_k\mid x)$ it is $`\mathcal L_K=\mathbb E[\log\frac1K\sum_kw_k]`$. The average of the weights is an unbiased estimate of $p(x)$, so by Jensen's inequality its logarithm is too small on average. The bound rises with $K$ and tends to $\log p(x)$. But a tight bound hardly depends on $q$: with infinitely many samples every guide gives the right answer. The encoder's gradient therefore shrinks like $1/K$, while its noise shrinks only like $1/\sqrt K$. The signal-to-noise ratio falls like $1/\sqrt K$. For the decoder it grows like $\sqrt K$ (Rainforth et al., 2018). Use different objectives for encoder and decoder, or doubly reparameterized gradients.

**Q4 (math). "With a Gaussian decoder of fixed variance $\sigma^2$, what does the reconstruction term become, and why does the choice of $\sigma$ matter?"** For $x$ with $D$ values it is $-\Vert x-\mu_\theta(z)\Vert^2/(2\sigma^2)-\frac D2\log(2\pi\sigma^2)$. Multiply the negative ELBO by $2\sigma^2$: the objective is the summed squared error plus $2\sigma^2$ times the KL. So the noise level plays the role of $\beta$. A large $\sigma$ makes information expensive and leads to blur or collapse. A small $\sigma$ makes the model almost an ordinary autoencoder, whose codes do not match the prior. The common loss "summed squared error plus KL" assumes $\sigma^2=\frac12$, which is very large for pixels in $[0,1]$. In our digit experiment it left 3 of 20 coordinates alive. A learned $\sigma$ avoids the choice (Rybkin et al., 2020).

**Q5 (math). "Convert a model's negative log-likelihood of 3,000 nats per CIFAR-10 image into bits per dimension. Can you compare it with a likelihood of a discrete model?"** There are 3,072 values, so $3000/(3072\ln2)=1.41$ bits per dimension. For a continuous model this number means nothing until we know how it was computed. The model must be evaluated on *dequantized* data, integers plus uniform noise. Then its average log density is a lower bound on the log-probability of a discrete model. Scaling must be corrected. With pixels divided by 256, $`\log P(x)\ge\mathbb E_u[\log p((x+u)/256)]-D\log256`$, which adds 8 bits per dimension. For data in $[-1,1]$ it is $D\log128$, or 7 bits. If 3,000 nats is the raw value on $[0,1]$ data without the correction, the comparable number is $1.41+8=9.41$ bits, worse than no compression at all. This shows how much depends on the convention.

**Q6 (depth). "Why does high likelihood not imply good samples, and vice versa?"** Mix a good model $p$ with weight 0.01 and noise with weight 0.99. The log-likelihood of the mixture is at least $\log p(x)-\log100$. It loses at most 4.6 nats per image out of thousands, but 99% of its samples are noise. In the other direction, a model that prints stored training images has perfect samples and gives new images the probability zero. Likelihood measures the coverage of the data. Sample quality measures typical outputs, seen through some feature network or through human eyes. In high dimensions the two are nearly independent (Theis et al., 2015). Report both.

**Q7 (math). "Define FID, and say what biases it has."** Compute Inception-v3 features of real and generated images, take means $\mu_r,\mu_g$ and covariances $\Sigma_r,\Sigma_g$, and compute $\Vert\mu_r-\mu_g\Vert^2+\mathrm{tr}(\Sigma_r+\Sigma_g-2(\Sigma_r\Sigma_g)^{1/2})$. With a finite number of images it is too large on average. In the program below, two samples of the same 64-dimensional Gaussian give 3.3 with 500 points each, 0.35 with 5,000 and 0.03 with 50,000, although the true value is 0. So values with different sample sizes cannot be compared. The bias also depends on the model (Chong and Forsyth, 2019). With 2,048 features one needs well over 2,048 images, because otherwise the covariance matrix does not even have full rank. FID also depends on resizing and compression, mixes missing variety with bad images, uses only two moments, and sees only what Inception sees.

**Q8 (depth). "Is unsupervised disentanglement possible?"** Not without assumptions. Locatello et al. (2019) prove that for a model with independent latent factors there are infinitely many changes of the latent variables that produce exactly the same data distribution but mix the factors. Data alone cannot tell which version is the right one. The simplest case is a rotation of a Gaussian latent. In their study with more than 12,000 trained models, well-disentangled ones could not be recognized without supervision, and more disentanglement did not seem to reduce the number of examples that later tasks needed. The positive lesson is that one needs extra information: pairs of examples that differ in few factors, the order in time, interventions, or some labels.

**Q9 (debugging). "In your VQ-VAE, only a few codebook vectors are ever used. Why, and how do you fix it?"** Only selected entries are updated. An entry that starts far from the encoder outputs is never selected and never moves. During training the encoder moves too and leaves entries behind. *Diagnose* with the number of used entries and the perplexity per batch and over the whole data set. The reconstruction loss can look fine while most entries are dead. *Fix:* initialize with encoder outputs or k-means; use moving averages; move rarely used entries to recent encoder outputs; search in few dimensions with normalized vectors; update all entries through one shared matrix; or use a fixed grid such as FSQ. Check after each change that reconstruction *and* the second-stage model improve, because more used entries also make the token sequence harder to predict.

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

**Q10 (math). "Prove that asynchronous Hopfield dynamics converge, and say why synchronous updates may not."** Let $W$ be symmetric with zero diagonal and $E=-\frac12s^\top Ws$. Changing unit $i$ by $\Delta s_i$ changes the energy by $-\Delta s_i\sum_jW_{ij}s_j=-\Delta s_ih_i$. Symmetry makes the row and the column contribute equally, which removes the factor $\frac12$. The zero diagonal removes a term in $\Delta s_i^2$. The update sets $s_i$ to the sign of $h_i$, so $\Delta s_ih_i\ge0$ and the energy does not rise. There are $2^N$ states. With a fixed rule for ties no state can return after a change, so the process stops. If all units move together, the single-unit calculation does not apply. Two units with the weight $-1$ between them, started equal, both flip in every step forever.

**Q11 (depth). "In what sense is softmax attention a Hopfield network update?"** Take the energy $-\frac1\beta\log\sum_\mu e^{\beta x_\mu^\top\xi}+\frac12\Vert\xi\Vert^2$. It is a concave plus a convex function. Replacing the concave part by its tangent and minimizing gives $\xi\leftarrow X^\top\mathrm{softmax}(\beta X\xi)$, which never raises the energy. This is attention with the query $\xi$ and the stored patterns as keys and values. A large $\beta$ retrieves one pattern, a small one averages. The analogy has limits. In a Transformer keys and values are different projections, and one layer makes only one step, not a descent to a minimum.

**Q12 (depth). "Why is contrastive divergence biased, and when does the bias matter?"** The exact gradient needs samples from the model's own distribution. CD starts at the data and runs $k$ steps, so its samples are still close to the data. The model is not corrected in regions far from the data where it wrongly has low energy. The update is not the gradient of any function. The bias is small if a few steps already mix, and large if high energy barriers separate regions, which develops as the weights grow. In our small RBM the cosine with the exact gradient fell from 0.999 to 0.823. In the example with two valleys, chains of 10 steps found only 5% of the gradient. Persistent chains, more steps, or tempering help.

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

**Q13 (math). "Your β-VAE with a Gaussian decoder uses only a few of its latent dimensions. Is that an optimisation failure?"** Not necessarily. In a linear VAE the best decoder weight for a principal direction with variance $\lambda$ is $w^2=(\lambda-\beta\sigma^2)^+$. Every direction with $\lambda\le\beta\sigma^2$ is switched off at the global optimum, because its information costs more than the assumed noise level rewards. So compare the number of living coordinates with the number of principal directions above $\beta\sigma^2$. If they roughly agree, lower $\beta$ or learn the noise. If directions far above the threshold are missing, look for a lagging encoder or a decoder that models the data alone. With a smaller threshold the rate grows as $\frac12\log(\lambda/\beta\sigma^2)$ per direction, which is reverse water-filling on the Gaussian rate–distortion curve.

**Q14 (math). "Why does training the encoder with a large-$`K`$ IWAE bound make it worse, and what fixes it?"** By a second-order expansion, $\mathcal L_K\approx\log p(x)-\mathrm{Var}(w)/(2Kp(x)^2)$. The encoder appears only in a term of size $1/K$, while the noise of its gradient falls like $1/\sqrt K$. DReG writes the score part of the gradient as a second pathwise term and obtains $\sum_k\tilde w_k^2\thinspace\partial_{z_k}\log w_k\thinspace\partial_\phi z_k$. Its ratio of signal to noise grows with $K$. In our Gaussian test, 64 times more samples multiplied the decoder's ratio by 8.3, divided the usual encoder ratio by about 10, and multiplied that of DReG by 6.7. A simple alternative is several independent bounds with a small $K$.

**Q15 (depth). "Do GANs drop modes because the Jensen–Shannon divergence is mode seeking?"** Only partly. JS is symmetric and at most $\log2$. For one Gaussian on two modes the covering fit is even the global optimum (0.201 against 0.216 for one mode), and the single mode is a local minimum. In practice generators use the non-saturating loss. At the perfect discriminator it corresponds to $D_{\mathrm{KL}}(p_g\Vert p_{\text{data}})-2\thinspace\mathrm{JS}$, which contains the mode-seeking direction. And the discriminator is never perfect: the generator follows its present weaknesses. So separate three things: the divergence at the optimum, the loss that is really used, and the path of training.

**Q16 (depth). "A perfect generator scores precision 0.95 in your metric. Is the metric broken?"** It is limited, and we should know how. The balls around real samples miss the thin outer parts of the distribution, so even true samples sometimes fall outside. In our test with $k=5$ in 8 dimensions, the perfect generator has precision 0.946 and recall 0.957. The density is 1.007, close to its ideal value. So compare models only with the same $k$, sample size and features, and print the score of a second set of real images as the reference. If one number is needed, use an unbiased kernel distance.

**Q17 (breadth). "What is a deep belief network, and why did layer-wise pretraining stop being used?"** It is a generative model whose two top layers form an RBM and whose lower layers have directed connections down to the data. Each layer is trained as an RBM on the activations of the layer below. Under idealized conditions, adding a layer raises a variational bound that starts at the likelihood of the smaller model. The stack then initializes a deep classifier. It helped most with few labels and sigmoid units. Better activations and initialization, normalization, dropout, and large labelled data sets made it unnecessary. Self-supervised pretraining took over the role of using unlabelled data.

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

**Q18 (math). "Explain a VAE from the beginning: the generative model, the bound, why it splits into two terms, and why it can be trained with gradients. What changes in a β-VAE, and when is the latent ignored?"** *(Reported: Google, PracHub, 2026, in our wording.)* Use a fixed order. *Model:* draw $z$ from $\mathcal N(0,I)$, then $x$ from $p_\theta(x\mid z)$. *Problem:* $p_\theta(x)$ is an integral over all $z$, and random $z$ almost never explain a given $x$. *Guide:* an encoder $q_\phi(z\mid x)$ proposes good values. *Bound:* add and subtract $\log q$ as in Q1. *Split:* write the joint probability as decoder times prior. This is why there is a reconstruction term and a KL term. *Closed form:* for Gaussians the KL is $\frac12\sum_j(\mu_j^2+\sigma_j^2-\log\sigma_j^2-1)$. For other priors, estimate it by $\log q(z)-\log p(z)$ at the samples. *Gradient:* $z=\mu+\sigma\epsilon$. *β-VAE:* the KL gets a price $\beta$, which moves the model along the rate–distortion curve. *Ignored latent:* if the decoder can model $x$ alone, or if the assumed noise is too large, the best guide is the prior. Give the example of the two coin throws if there is time.

**Q19 (math). "You estimate a KL divergence from samples and get a negative number. Is there a bug?"** *(Reported: Google, PracHub, 2026, for language models, in our wording.)* Not necessarily. The KL divergence is $\mathbb E_q[\log\frac{q(z)}{p(z)}]$. The average is never negative, but single terms can be. For $q=\mathcal N(0.1,1)$ and $p=\mathcal N(0,1)$ the logarithm of the ratio is $0.1z-0.005$, which is negative for every $z<0.05$, that is, for 48% of the draws. The true value is 0.005, and the standard deviation of one term is 0.1. So an average of 100 draws has a standard error of 0.01 and is often negative. Compare the estimate with its standard error. If the value is significantly below zero, there *is* a bug: the samples do not come from $q$, or one of the two densities is not normalized, or the tokens were filtered. If a closed form exists, use it. One can also average $\frac pq-1-\log\frac pq$, which is never negative and has the same mean, because $\mathbb E_q[p/q]=1$.

**Q20 (coding). "All reconstructions of your VAE look like the average image, and the KL is 0.0. Here is the loss line: `loss = F.mse_loss(x_hat, x) + kl.mean()`. Find the problem."** `mse_loss` averages over the batch *and* over the $D$ pixels, and here `kl.mean()` may also average over the latent coordinates. With the KL summed over the coordinates, the line corresponds to a noise variance of $D/2$ per pixel. For 784 pixels that is 392. No principal direction of the data has such a variance, so everything collapses. (If the KL is averaged over $J$ coordinates as well, the threshold is $D/(2J)$, still far too large.) The repair: `rec = ((x_hat - x)**2).sum(-1)`, `kl = 0.5 * (mu**2 + logvar.exp() - logvar - 1).sum(-1)`, and `loss = (rec / (2 * var) + 0.5 * D * log(var) + kl).mean()` with a learned variance that is bounded from below. Test it: the KL must be positive, swapping latents must change the output, and the squared error must be clearly below the total variance of the data. The total variance is exactly the error of a decoder that always returns the average image.

**Q21 (design). "We need an image tokenizer for an autoregressive generator. How do you choose the codebook size and the grid?"** Start with a budget in bits. A grid with $n$ tokens and $K$ codes has at most $n\log_2K$ bits. For 256 tokens and $K=16{,}384$ these are $256\cdot14=3{,}584$ bits per image. The generator needs one step per token, unless it predicts several at once, so $n$ decides the latency. A larger $K$ improves the reconstruction without more steps, but the softmax becomes larger and each token harder to predict. Then make a small grid of experiments with both stages. Measure reconstruction on faces and text separately, because these fail first. Measure the used entropy of the codebook and not only its size. Train a small generator on each tokenizer, since reconstruction does not predict generation reliably. If $K$ must be very large, use FSQ, LFQ or residual codes. If the product also has to understand images, test the tokens on that task as well.

**Q22 (depth). "Why does latent diffusion not sample its latents from the normal prior of the VAE?"** Because the codes do not follow it. The KL weight in these autoencoders is tiny, so that the reconstruction stays sharp. The aggregate posterior is then a complicated distribution with holes with respect to $\mathcal N(0,I)$. The penalty only limits the size of the codes. The diffusion model learns the real distribution of the codes, so it *is* the prior of the full model. In the language of this chapter, the total bound contains $D_{\mathrm{KL}}(q(z)\Vert p(z))$, and the second stage reduces exactly this term.

**Q23 (research). "Someone claims that a new tokenizer is better because its reconstruction FID is lower. Which experiment would convince you?"** Keep everything after the tokenizer equal: the same generator, the same number of tokens or numbers per image, the same training compute, at least two generator sizes, and several seeds. Tune the noise schedule or the learning rate for each tokenizer with the same effort, since latent spaces have different scales. Report generation FID with 50,000 images, precision and recall, a second feature space, and human preference. Include a control in which the old tokenizer gets the same training data and decoder size, because both improve reconstruction without any new idea. The claim is supported if generation improves for both generator sizes. It is contradicted if the advantage disappears with the larger generator or with the control.

## Exercises

Try each exercise on paper before you read the solution. Exercises 22.1 to 22.12 belong to the central results of the chapter. The further ones begin with short calculations and become harder.

### Core exercises

**Exercise 22.1.** Show that $\sigma^2-\log\sigma^2-1\ge0$ with equality only at $\sigma=1$.

*Solution.* Let $u=\sigma^2>0$ and $g(u)=u-\log u-1$. The derivative $g'(u)=1-\frac1u$ is negative for $u<1$ and positive for $u>1$. So $g$ falls until $u=1$ and rises afterwards. Its only minimum is $g(1)=0$. This is the part of the Gaussian KL that belongs to the variance, so a wrong variance always costs something.

**Exercise 22.2.** A VAE on $28\times28$ images uses `F.mse_loss(x_hat, x)` (mean over pixels) plus the summed KL. What implicit weighting does this choose, and what goes wrong?

*Solution.* The reconstruction is divided by 784 compared with the summed form. Multiply the whole loss by 784: it is the summed squared error plus 784 times the KL. A Gaussian decoder with variance $\sigma^2$ gives the KL weight $2\sigma^2$, so $\sigma^2=392$ instead of the $\frac12$ of the summed form. The model believes that pixels are almost pure noise. Information about the image is never worth its price. The latents carry little or nothing, and the decoder returns the average image.

**Exercise 22.3.** Prove that the IWAE bound with $K$ samples is at least the ELBO.

*Solution.* The logarithm is concave, so for any positive weights $\log\frac1K\sum_kw_k\ge\frac1K\sum_k\log w_k$. Take expectations. The right side is $\frac1K\sum_k\mathbb E[\log w_k]=\mathbb E[\log w_1]$, because all draws have the same distribution. With $w=p(x,z)/q(z\mid x)$ this is the ELBO.

**Exercise 22.4.** Why is the forward-KL objective of maximum likelihood "mass-covering", and how does that relate to blurry or low-quality samples?

*Solution.* $D_{\mathrm{KL}}(p_{\text{data}}\Vert p_\theta)$ averages $\log\frac{p_{\text{data}}}{p_\theta}$ over the data. If $p_\theta$ is close to zero where data exist, the logarithm is huge. If $p_\theta$ is large where no data exist, the average does not notice it directly. The only cost is that this mass is missing elsewhere. A model that is too simple therefore spreads its mass over all data and also over the gaps between the modes. Samples from the gaps look wrong.

**Exercise 22.5.** Estimate the variance of the crosstalk term in the local field of a Hopfield network at a stored pattern, and use it to explain why the capacity is proportional to $N$.

*Solution.* At pattern $\xi^1$, $h_i\xi_i^1=\frac{N-1}{N}+\frac1N\sum_{\mu\ne1}\sum_{j\ne i}\xi_i^1\xi_i^\mu\xi_j^\mu\xi_j^1$. The double sum has $(P-1)(N-1)$ terms. Each is $\pm1$ with equal probability, and different terms are uncorrelated. So the variance is $(P-1)(N-1)/N^2\approx P/N$. The unit flips if the crosstalk is below $-1$. For a Gaussian crosstalk the probability is that of a deviation of $\sqrt{N/P}$ standard deviations. It depends only on $P/N$. To keep it small, $P$ must stay a small fraction of $N$. For $P/N=0.1$ it is about 0.0008, near the 0.0010 of the laboratory.

**Exercise 22.6.** Derive $p(h_j=1\mid v)=\sigma(c_j+v^\top W_{:j})$ for an RBM and the closed-form free energy.

*Solution.* For fixed $v$, $p(h\mid v)\propto\exp(\sum_jh_ja_j)=\prod_je^{h_ja_j}$ with $a_j=c_j+v^\top W_{:j}$. This is a product of independent factors. Each $h_j$ has the weights $1$ for 0 and $e^{a_j}$ for 1, so $p(h_j=1)=\frac{e^{a_j}}{1+e^{a_j}}=\sigma(a_j)$. Summing over all $h$ gives $e^{b^\top v}\prod_j(1+e^{a_j})$. The free energy is minus the logarithm: $F(v)=-b^\top v-\sum_j\log(1+e^{a_j})$.

**Exercise 22.7.** In a modern Hopfield network with unit-norm patterns whose pairwise cosine is at most $m<1$, how large must $\beta$ be for one update from a query equal to pattern 1 to put weight at least $1-\delta$ on pattern 1, with $P$ patterns?

*Solution.* The similarity of the query with pattern 1 is 1, and with the others at most $m$. The weight on pattern 1 is $\frac{1}{1+\sum_{\mu\ne1}e^{\beta(x_\mu^\top x_1-1)}}\ge\frac1{1+(P-1)e^{-\beta(1-m)}}$. This is at least $1-\delta$ if $(P-1)e^{-\beta(1-m)}\le\frac{\delta}{1-\delta}$. Solve for $\beta$:

```math
\beta\ge\frac1{1-m}\log\frac{(P-1)(1-\delta)}{\delta} .
```

For $P=1000$, $m=0.5$ and $\delta=0.01$ this is $2\log(999\cdot99)=23.0$. The number of patterns enters only through a logarithm. This is the source of the exponential capacity.

**Exercise 22.8.** A linear $\beta$-VAE is trained on data whose covariance has eigenvalues $(5,3,1)$, with decoder variance $\sigma^2=1$ and $\beta=2$. Which latent directions are active, what is the rate, and what is the expected squared reconstruction error?

*Solution.* The water level is $\beta\sigma^2=2$. The directions with 5 and 3 are active, and the third collapses. The rate is $\frac12\log\frac52+\frac12\log\frac32=0.458+0.203=0.661$ nats. The error is the water level for each active direction and the full variance for the collapsed one: $2+2+1=5$.

**Exercise 22.9.** Derive the KL divergence of NVAE's residual posterior $\mathcal N(\mu_p+\Delta\mu,\sigma_p^2\Delta\sigma^2)$ from its prior $\mathcal N(\mu_p,\sigma_p^2)$, and say why the parameterisation helps.

*Solution.* For two Gaussians, $D_{\mathrm{KL}}=\log\frac{s_2}{s_1}+\frac{s_1^2+(m_1-m_2)^2}{2s_2^2}-\frac12$. Here $m_1-m_2=\Delta\mu$, $s_1=\sigma_p\Delta\sigma$ and $s_2=\sigma_p$. So the result is $-\log\Delta\sigma+\frac{\Delta\sigma^2}2+\frac{\Delta\mu^2}{2\sigma_p^2}-\frac12$. The mean of the prior has cancelled, and its spread remains only as the scale of $\Delta\mu$. The encoder learns a correction relative to the prior. If the prior moves in training, the guide moves with it, and the price does not jump.

**Exercise 22.10.** An FSQ tokenizer uses levels $(8,8,8,5,5,5)$ and produces a $16\times16$ grid of tokens per image. How large is the implicit codebook, how many bits does one image use, and how does that compare with TiTok's 32 tokens at the same codebook size?

*Solution.* The codebook has $8^3\cdot5^3=512\cdot125=64{,}000$ entries, or $\log_264{,}000=15.97$ bits per token. The grid of 256 tokens has 4,088 bits. With 32 tokens there are 511 bits. The sequence for the generator is eight times shorter. Whether 511 bits are enough for an image of this kind is a question for an experiment on reconstruction *and* generation.

**Exercise 22.11.** Show that subtracting a constant baseline $b$ from $f$ leaves the score-function estimator unbiased, and derive the variance-minimising $b$ for one coordinate.

*Solution.* $\mathbb E_q[b\nabla\log q]=b\int q\frac{\nabla q}q=b\nabla\int q=b\nabla1=0$. So the mean does not change. The variance is the second moment minus the squared mean, and only the second moment $\mathbb E[(f-b)^2s_j^2]$ depends on $b$. It is a parabola in $b$ with the derivative $-2\mathbb E[(f-b)s_j^2]$. This is zero for $b_j^\ast=\mathbb E[fs_j^2]/\mathbb E[s_j^2]$.

**Exercise 22.12.** Show that an RBM over $(h^1,h^2)$ with weights $W^\top$ and biases swapped has the same marginal over $h^1$ as the first RBM over $(v,h^1)$ has over its hidden layer, and explain why this makes the DBN bound tight when the second layer is added.

*Solution.* The first RBM has $p(v,h^1)\propto\exp(v^\top Wh^1+b^\top v+c^\top h^1)$. Sum over $v$: $p(h^1)\propto e^{c^\top h^1}\prod_i(1+e^{b_i+W_{i:}h^1})$. In the second RBM, $h^2$ takes the role of $v$, with as many units: $p(h^1,h^2)\propto\exp\big((h^2)^\top Wh^1+c^\top h^1+b^\top h^2\big)$. Sum over $h^2$, and the same function of $h^1$ appears. So replacing the prior of $h^1$ by this second RBM changes nothing in the model of $v$. With $q$ equal to the exact posterior of the first RBM, the bound equals $\log p(v)$ at this moment. Training the second RBM raises $\mathbb E_q[\log p(h^1)]$, and with it the bound.

### Warm-up

**Exercise 22.13.** In the example of the two boxes we now see tails, $x=0$. Compute the evidence and the posterior.

*Solution.* The joint probabilities are $\frac12\cdot\frac34=\frac38$ for box 0 and $\frac12\cdot\frac14=\frac18$ for box 1. The evidence is $\frac12$. The posterior is $\frac34$ for box 0 and $\frac14$ for box 1.

**Exercise 22.14.** An autoregressive model gives a sentence of three tokens the conditional probabilities 0.5, 0.2 and 0.9. What are its probability, its negative log-likelihood in nats, and its bits per token?

*Solution.* The product is $0.09$. The negative logarithm is $2.408$ nats, which is $3.474$ bits, or $1.158$ bits per token.

**Exercise 22.15.** An encoder returns $\mu=(1,0)$ and $\sigma^2=(0.5,1)$. Compute the KL divergence from the standard normal prior. Which coordinate is idle?

*Solution.* First coordinate: $\frac12(1+0.5-\log0.5-1)=\frac12(0.5+0.693)=0.597$. Second: $\frac12(0+1-0-1)=0$. The total is 0.597 nats. The second coordinate is idle for this input. To call it collapsed, one must see this for all inputs.

**Exercise 22.16.** How many samples does a stack of 8 causal layers with kernel size 3 and dilations $1,2,4,\ldots,128$ see?

*Solution.* $1+(3-1)(2^8-1)=1+2\cdot255=511$.

**Exercise 22.17.** A VQ tokenizer turns a $256\times256\times3$ image with 8 bits per value into a $16\times16$ grid of tokens with 1,024 codes. What is the compression factor?

*Solution.* The image has $196{,}608\cdot8=1{,}572{,}864$ bits. The tokens have $256\cdot10=2{,}560$ bits. The factor is about 614. Much of the difference must be filled in by the decoder, which knows what images look like.

**Exercise 22.18.** Real features have mean 2 and standard deviation 3 in one dimension, generated ones mean 1 and standard deviation 1. Compute the one-dimensional FID.

*Solution.* $(2-1)^2+(3-1)^2=1+4=5$. Most of it comes from the missing spread.

**Exercise 22.19.** A codebook has 8 entries. Four are used with frequency $\frac14$ each. Compute the perplexity. What is it if the frequencies are $0.7,0.1,0.1,0.1$?

*Solution.* In the first case the entropy is $\log4$, and the perplexity is 4. In the second, the entropy is $-0.7\log0.7-0.3\log0.1=0.2497+0.6908=0.9404$ nats, and the perplexity is $e^{0.9404}=2.56$. Four entries are used, but the effective number is 2.6.

### Calculations and derivations

**Exercise 22.20.** For the linear-Gaussian model with $w=2$, $\sigma=1$ and $x=1.5$, use the prior $\mathcal N(0,1)$ as the guide. Compute the ELBO, and check the gap with the KL formula for two Gaussians.

*Solution.* The prior term is 0. The reconstruction term is $-0.9189-\frac{1.5^2+4\cdot1}{2}=-4.0439$. The gap is $-1.9487+4.0439=2.0952$. The posterior is $\mathcal N(0.6,0.2)$, so $D_{\mathrm{KL}}=\log\frac{\sqrt{0.2}}{1}+\frac{1+0.36}{0.4}-\frac12=-0.8047+3.4-0.5=2.0953$. The two agree up to rounding.

**Exercise 22.21.** Show that $\nabla_\theta\log p_\theta(x)=\mathbb E_{p_\theta(z\mid x)}[\nabla_\theta\log p_\theta(x,z)]$, and check it for the two boxes with the parameter $a=p(x=1\mid z=1)$.

*Solution.* $\nabla\log p_\theta(x)=\frac{1}{p_\theta(x)}\int\nabla p_\theta(x,z)\thinspace dz=\int\frac{p_\theta(x,z)}{p_\theta(x)}\nabla\log p_\theta(x,z)\thinspace dz$, and the fraction is the posterior. For the boxes, $\log p(x=1,z=1)=\log\frac12+\log a$ has the derivative $\frac1a=\frac43$, and the other box does not contain $a$. The posterior weight $\frac34$ gives $\frac34\cdot\frac43=1$. Directly, $\log(\frac18+\frac a2)$ has the derivative $\frac{1/2}{1/2}=1$.

**Exercise 22.22.** For the two boxes with the undecided guide, compute $\mathcal L_3$ of the importance-weighted bound.

*Solution.* The number $n$ of draws from box 1 among three has the probabilities $\frac18,\frac38,\frac38,\frac18$ for $n=0,1,2,3$. The average weight is $0.25+n/6$, that is, $0.25$, $0.4167$, $0.5833$ and $0.75$. So $\mathcal L_3=\frac18(-1.3863)+\frac38(-0.8755)+\frac38(-0.5390)+\frac18(-0.2877)=-0.7397$. It lies above $\mathcal L_2=-0.7651$ and below $-0.6931$.

**Exercise 22.23.** Let $f(z)=(z-2)^2$ and $z\sim\mathcal N(\mu,1)$. Compute the variance of the pathwise estimate of the derivative with respect to $\mu$ for general $\mu$. Why is it so convenient that it does not depend on $\mu$?

*Solution.* The estimate is $2(z-2)=2(\mu-2)+2\epsilon$. Its mean is $2(\mu-2)$, the exact derivative of $\mathbb E f=(\mu-2)^2+1$. Its variance is 4 for every $\mu$. Far from the optimum the signal $2\vert\mu-2\vert$ is large compared with the noise, so training makes fast progress there. The score-function estimate contains $f(z)$ itself, so its noise grows with the distance.

**Exercise 22.24.** A model may use only a Gaussian $q=\mathcal N(m,s^2)$ for data that are $-1$ or $+1$ with probability one half each. What does maximum likelihood give, and which share of the samples lies within 0.5 of a data point?

*Solution.* Moment matching gives $m=0$ and $s^2=1$. The share near $+1$ is $P(0.5< z< 1.5)=0.9332-0.6915=0.2417$, and the same near $-1$. So 48% of the samples are near a data point and more than half are not. 38% lie between $-0.5$ and $0.5$, where there are no data at all.

**Exercise 22.25.** Prove $\mathrm{JS}(p,q)\le\log2$ and say when equality holds. What does this mean for the gradient of a generator that is far from the data?

*Solution.* With $m=\frac12(p+q)$ we have $\frac pm=\frac{2p}{p+q}\le2$, so $D_{\mathrm{KL}}(p\Vert m)\le\log2$, and the same for $q$. The average is at most $\log2$. Equality holds if $\frac{p}{p+q}=1$ wherever $p>0$, that is, if $p$ and $q$ have no common region. Then JS stays exactly $\log2$ if the generator moves a little. Its gradient is zero. This is one motivation for the Wasserstein distance (Chapter 23).

**Exercise 22.26.** Two latent coordinates have a Gaussian posterior with correlation 0.6 and variances 1. How many nats does an encoder with independent coordinates lose at best? Which variance does it report?

*Solution.* $-\frac12\log(1-0.36)=0.223$ nats. The variance is $1-0.36=0.64$ instead of 1.

### Code and diagnosis

**Exercise 22.27.** Someone writes `z = torch.normal(mu, sigma)` instead of `mu + sigma * eps`. The program runs, the loss falls at first, and the encoder never learns from the reconstruction. Explain.

*Solution.* `torch.normal` draws a sample but does not pass gradients to `mu` and `sigma`. The decoder still learns, so the loss falls. The encoder receives a gradient only from the KL term, which pushes $\mu$ to 0 and $\sigma$ to 1. The result is a complete collapse. Use the explicit formula or `Normal(mu, sigma).rsample()`. A good test: check that the gradient of the reconstruction loss alone with respect to the encoder weights is not zero.

**Exercise 22.28.** A decoder has a learned noise variance per pixel. After some epochs the loss falls to large negative values and then becomes NaN. What happened?

*Solution.* Some pixels are constant, for example at the border. The decoder predicts them exactly, so the likelihood grows without limit as their variance goes to zero, and finally the program divides by zero. Set a lower limit for the variance, for example the squared width of one intensity step, or add dequantization noise to the data, or use one variance for all pixels. A likelihood that comes mainly from constant pixels also says nothing about the images.

**Exercise 22.29.** You replace the codebook lookup by the straight-through line but write `z_q = z_e + (e_k - z_e)` without the stop-gradient. What do the encoder and the codebook receive?

*Solution.* Algebraically this is just $e_k$. The derivatives with respect to $z_e$ are $1-1=0$, so the encoder gets no gradient from the reconstruction. The codebook entry receives the decoder's gradient directly. The encoder then learns only through the commitment loss, which makes it follow the codebook and not describe the image. The bracket must be detached.

**Exercise 22.30.** Two teams report FID 4.1 (with 10,000 images) and FID 4.6 (with 5,000 images) for the same task. Team one claims a win. What do you answer? Use the rule that the bias falls like $1/N$.

*Solution.* Write $`\text{FID}_N\approx\text{FID}_\infty+\frac cN`$. With an unknown $c$ for each model the values cannot be compared. If both models had the same true value and the same $c$, the difference would be $c(\frac1{5000}-\frac1{10000})=\frac c{10000}$. So $c=5000$ explains the whole difference of 0.5: a bias of 1.0 at 5,000 images and 0.5 at 10,000. Then both have the true value 3.6. Ask both teams for the same number of images, or fit a line in $1/N$ for each model and extrapolate.

### Harder questions

**Exercise 22.31.** For the pairs of coin throws, let the decoder be the autoregressive model B, which ignores $z$. Let a user add free bits with $\lambda=0.1$ nats. What does the encoder do at the optimum, and what does the reported ELBO lose?

*Solution.* Take the decoder as fixed first. The modified loss is the distortion plus $\max(0.1,\mathrm{KL})$. Every encoder with an average KL of at most 0.1 nats has the same loss, $1.355+0.1=1.455$. Nothing tells it what to encode. The *true* negative ELBO is $1.355$ plus the KL. So nats that the decoder ignores cost up to 0.1 nats of the true bound.

Now let the decoder learn too. If it uses 0.1 nats of information about the pair, its distortion can fall to $1.355-0.1=1.255$. The modified loss is then $1.255+0.1=1.355$, better than $1.455$. So free bits turn the indifference between models A and B into a preference for an informative latent, up to $\lambda$ nats. In the ideal case the true ELBO loses nothing, because $D+R$ is still $1.355$. In practice the encoder is imperfect and there is a loss. This is why one reports the true ELBO, without the clipping.

**Exercise 22.32.** Derive the rate–distortion function of a Gaussian from the linear VAE: with one direction of variance $\lambda$, show that a rate of $R$ nats leaves the squared error $\lambda e^{-2R}$. How much does one more bit help?

*Solution.* An active direction has $R=\frac12\log\frac\lambda c$ and the error $c$. Solve for $c=\lambda e^{-2R}$. One bit is $R=\log2$, so the error is multiplied by $e^{-2\log2}=\frac14$. In decibels this is $10\log_{10}4=6.02$ dB per bit, the known rule of signal processing. For the quantizer experiment, 2 bits per number give the limit $4\cdot\frac1{16}=0.25$ for four numbers.

**Exercise 22.33.** Consider $D_{\mathrm{KL}}(q(z)\Vert p(z))=0$ for the aggregate posterior and $\mathcal N(0,I)$. Does this guarantee good samples? Give an argument for and against.

*Solution.* For: samples from the prior then have the same distribution as codes of real images, so there are no holes. The decoder sees at generation time what it saw in training. Against: the decoder may still be bad. In a completely collapsed model $q(z\mid x)=p(z)$ for all $x$, so the aggregate posterior matches perfectly, but every sample is a draw from the unconditional decoder. With a simple Gaussian decoder this is a blurry average. So a matching aggregate posterior is needed for good samples from this prior, but it is not enough. One also needs a decoder that turns codes into plausible images.

**Exercise 22.34.** Show that for one Gaussian latent and a guide equal to the exact posterior, the pathwise gradient of the $K=1$ bound without the score part has zero variance, while the usual gradient does not.

*Solution.* With $q(z)=p(z\mid x)$ the weight $w(z)=p(x,z)/q(z)=p(x)$ is constant in $z$. So $\frac{\partial\log w}{\partial z}=0$ for every $z$, and the path part $\frac{\partial\log w}{\partial z}\frac{\partial z}{\partial\phi}$ is exactly zero in each sample. The usual gradient adds $-\nabla_\phi\log q_\phi(z)$ at the sample. For the mean of a Gaussian this is $-(z-\mu)/\sigma^2=-\epsilon/\sigma$, with mean zero and variance $1/\sigma^2$. It is only noise. Dropping it is allowed because its mean is zero. This is the idea of "sticking the landing" (Roeder, Wu and Duvenaud, 2017). For $K>1$ simply dropping it would create a bias, and DReG is the correct form.

**Exercise 22.35.** An energy-based model has the energy $E(x)=\frac{x^2}{2s^2}$, and its data are $\mathcal N(0,1)$. Write the likelihood gradient with respect to $a=1/s^2$, find the fixed point, and say what CD-0 (negative samples equal to the data) would learn.

*Solution.* $E=\frac a2x^2$ and $\partial_aE=\frac12x^2$. The gradient is $-\frac12\mathbb E_{\text{data}}[x^2]+\frac12\mathbb E_{\text{model}}[x^2]=-\frac12+\frac1{2a}$, since the model has variance $1/a$. It is zero at $a=1$. This is right. With the negative samples equal to the data, both phases cancel for every $a$. Nothing is learned. Contrastive divergence with few steps lies between these cases: it learns from how far the chain moves away from the data.

## Check the hand calculations

This program repeats the small calculations of the text, the answers and the exercises. If you change a number in one of the examples, change it here too and see which statements still hold.

```python
from math import exp, log, log2, log10, pi, sqrt, tanh
from statistics import NormalDist


def near(x, y, tol=0.006):
    x, y = (v if isinstance(v, (list, tuple)) else [v] for v in (x, y))
    return len(x) == len(y) and all(abs(a - b) <= tol * abs(b) + 1e-12
                                    for a, b in zip(x, y))


kl_list = lambda p, q: sum(a * log(a / b) for a, b in zip(p, q) if a > 0)
kl_gauss = lambda m1, v1, m2, v2: 0.5 * (log(v2 / v1) + (v1 + (m1 - m2)**2) / v2 - 1)
phi = NormalDist().cdf
# The two boxes and the linear-Gaussian model.
assert near([1 / 8 + 3 / 8, (3 / 8) / (1 / 2)], [0.5, 0.75])
assert near([-0.5 * log(10 * pi), 1.5**2 / 10], [-1.7237, 0.2250], 1e-4)
rec = -0.5 * log(2 * pi) - (0.3**2 + 4 * 0.2) / 2
assert near([rec, kl_gauss(0.6, 0.2, 0, 1)], [-1.3639, 0.5847], 1e-4)
assert near(rec - kl_gauss(0.6, 0.2, 0, 1), -1.9487, 1e-4)
# Autoregressive models: 100 tokens, calls per image, the companding curve.
assert near([0.9**100, 0.6 * 0.8 * 0.9, 0.4 * 0.7 * 0.9], [2.7e-5, 0.432, 0.252], 0.02)
assert 256 * 256 * 3 == 196_608 and 1 + 1 * (2**10 - 1) == 1024
assert near([1024 / 16_000, log(1 + 2.55) / log(256)], [0.064, 0.228])
# Two directions of the KL on three cells; JS is at most log 2.
p, q1, q2 = (0.49, 0.02, 0.49), (0.25, 0.5, 0.25), (0.96, 0.02, 0.02)
assert near([kl_list(p, q1), kl_list(p, q2)], [0.595, 1.238], 1e-3)
assert near([kl_list(q1, p), kl_list(q2, p)], [1.273, 0.582], 1e-3)
assert near([0.98 * log(0.49 / 0.25), 0.02 * log(25)], [0.659, 0.064], 0.01)
# The KL as an integral of Fisher divergences for N(0,1) and N(1,1).
total = sum(0.5 / (1 + t)**2 * 0.001 for t in (0.001 * (i + 0.5) for i in range(10**6)))
assert near(total + 0.5 / 1001, kl_gauss(0, 1, 1, 1), 1e-5)
# Jensen's example, the wrong gradient, prices of the Gaussian KL.
assert near([log(2.5), (log(1) + log(4)) / 2], [0.916, 0.693], 1e-3)
assert near([0.75 / 0.75, 0.5 / 0.75], [1, 0.667], 1e-3)
assert near([kl_gauss(3, 0.01, 0, 1), log(10)], [6.31, 2.303], 1e-3)
# Loss weights and noise: 784 pixels.
assert near([784 * 0.01, 784 / 2, sqrt(0.5)], [7.84, 392, 0.71], 0.01)
assert near([-0.5 * log(1 - r * r) for r in (0.9, 0.99, 0.6)], [0.83, 1.96, 0.223])
# Two throws from the same box.
both, mixed = 0.5 / 16 + 0.5 * 9 / 16, 3 / 16
entropy = -2 * both * log(both) - 2 * mixed * log(mixed)
rate = 2 * both * kl_list((0.9, 0.1), (0.5, 0.5))
assert near([both, mixed, both / 0.5, (9 / 32) / (10 / 32)],
            [0.3125, 0.1875, 0.625, 0.9])
assert near([entropy, rate, entropy - rate], [1.355, 0.230, 1.125], 1e-3)
assert near(kl_list((0.9, 0.1), (0.5, 0.5)), 0.368, 1e-3)
# The linear VAE for one direction; the digits table.
lam, c = 4.0, 0.5
w2, s2 = lam - c, c / lam
v = sqrt(w2) / lam
assert near([lam * (1 - sqrt(w2) * v)**2 + w2 * s2, v * v * lam + s2], [c, 1])
assert near([0.5 * log(lam / c), 1 - 4.058 / 4.751], [1.04, 0.146])
# The importance-weighted bound with an undecided guide.
bound_2 = 0.25 * log(0.25) + 0.5 * log(0.5) + 0.25 * log(0.75)
bound_3 = (log(0.25) + 3 * log(0.25 + 1 / 6) + 3 * log(0.25 + 1 / 3) + log(0.75)) / 8
assert near([(log(0.25) + log(0.75)) / 2, bound_2, bound_3],
            [-0.837, -0.765, -0.7397], 1e-3)
assert near([log(0.5) + 0.837, log(0.5) - bound_2, 0.0625 / 2 / 0.25],
            [0.144, 0.072, 0.125], 0.01)
assert near([6.139 / 0.741, 0.129 / 0.013, 3.333 / 0.496], [8.3, 9.9, 6.7], 0.01)
# Residual posterior, quantizers, compression.
assert near(kl_gauss(0.5, 4 * 0.64, 0, 4), 0.074)
assert [round(f) for f in (2 * tanh(0.3), 2 * tanh(-1.5), tanh(0.05))] == [1, -2, 0]
assert 3 + 0 * 5 + 1 * 25 == 28 and 8 * 5**3 == 1000 and 8**3 * 5**3 == 64_000
assert near([log2(1000), log2(64_000), 256 * log2(64_000), 32 * log2(64_000)],
            [9.97, 15.97, 4088, 511], 1e-3)
assert 512 * 512 * 3 / (64 * 64 * 4) == 48 and 256 * 14 == 3584 and 2**14 == 16_384
assert near([4 * 2**(-2 * 2), 10 * log10(4)], [0.25, 6.02], 1e-3)
# Evaluation: bits per dimension, one-dimensional FID, density and coverage.
assert near([3000 / (3072 * log(2)), log(100), log(100) / (3072 * log(2))],
            [1.41, 4.61, 0.002], 0.09)
assert near([0.3**2 + 0.2**2, (2 - 1)**2 + (3 - 1)**2], [0.13, 5])
real, radius, fake = (0, 1, 2, 10), (1, 1, 1, 8), (0.5, 5, 15)
hits = [[abs(y - x) <= r for y in fake] for x, r in zip(real, radius)]
assert sum(map(sum, hits)) / 3 == 4 / 3 and sum(map(any, hits)) / 4 == 0.75
# Energies: three states, a small RBM, the Hopfield example.
assert near([1 / 1.75, 0.5 / 1.75, 0.25 / 1.75, 4 / 7 - 0.4],
            [4 / 7, 2 / 7, 1 / 7, 0.171])
assert near([1 + exp(-1), 1 + exp(1)], [1.368, 3.718], 1e-3)
assert near((1 + exp(1)) / (2 + exp(1) + exp(-1)), 0.731, 1e-3)
assert near([(4 - 2) / 6 + 2 / 6, -2 * 4 / 6], [4 / 6, -1.333], 1e-3)
assert near(log(4) + 1 + log(2 * pi * 0.09), 1.816, 1e-3)
# Answers and exercises.
assert near([kl_list((0.5, 0.5), (0.9, 0.1)), kl_list((0.9, 0.1), (0.5, 0.5))],
            [0.511, 0.368], 2e-3)
assert near([phi(-0.05), kl_gauss(0.1, 1, 0, 1)], [0.48, 0.005], 2e-3)
assert near([2 * log(999 * 99), phi(-sqrt(10))], [23.0, 0.0008], 0.03)
assert near([0.5 * log(2.5), 0.5 * log(1.5)], [0.458, 0.203], 2e-3)
assert near([-log(0.09), -log2(0.09), -log2(0.09) / 3], [2.408, 3.474, 1.158], 1e-3)
assert near(kl_gauss(1, 0.5, 0, 1), 0.597, 1e-3) and 1 + 2 * 255 == 511
assert near(256 * 256 * 24 / 2560, 614, 1e-3)
uneven = -0.7 * log(0.7) - 0.3 * log(0.1)
assert near([uneven, exp(uneven)], [0.9404, 2.56], 1e-3)
assert near([-0.5 * log(2 * pi) - 6.25 / 2, kl_gauss(0, 1, 0.6, 0.2)],
            [-4.0439, 2.0953], 1e-4)
assert near([phi(1.5) - phi(0.5), phi(0.5) - phi(-0.5)], [0.2417, 0.383], 2e-3)
assert near([5000 / 5000, 5000 / 10_000, 4.6 - 1.0, 4.1 - 0.5], [1, 0.5, 3.6, 3.6])
assert near(kl_list((0.5, 0.5), (0.2, 0.8)), 0.223, 2e-3)
assert near([entropy + 0.1, entropy - 0.1], [1.455, 1.255], 1e-3)
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### Latent variables and marginalization

**Fundamentals.** A latent variable has two equally likely states. The conditional probability of observing a particular output is 0.2 in the first state and 0.8 in the second. What is the output's marginal probability?

**Follow-up.** The model above uses an approximate posterior that puts probability $1/2$ on each latent state. Compute the true posterior. What assumption would make the equal-weight approximate posterior exact?

### Worked solutions

**Fundamentals.** Each state contributes its prior probability times the probability of the output in this state. The sum is $0.5\cdot0.2+0.5\cdot0.8=0.1+0.4=0.5$.

**Follow-up.** The joint probabilities with the observation are 0.1 and 0.4. Dividing by their sum 0.5 gives the posterior probabilities 0.2 and 0.8. So the approximation $(0.5,0.5)$ is wrong here. Its price is the gap $0.5\log\frac{0.5}{0.2}+0.5\log\frac{0.5}{0.8}=0.458-0.235=0.223$ nats. Equal weights would be exact if the observation were equally probable in both states, because then it would tell nothing about the state. They would also be exact if an unequal prior compensated the likelihoods, here a prior of 0.8 for the first state and 0.2 for the second: $0.8\cdot0.2=0.2\cdot0.8$. The posterior depends on the product of both.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

*Understanding Deep Learning*, chapters 14 to 17 ([B01](source:B01)), covers generative models, VAEs, and flows with clear figures; Murphy's *Probabilistic Machine Learning: Advanced Topics*, the chapters on variational autoencoders and generative models ([B04](source:B04)), gives a thorough treatment; *Dive into Deep Learning* ([B02](source:B02)) includes implementations. Primary sources: Kingma and Welling, "Auto-encoding variational Bayes" (2014); Rezende, Mohamed, and Wierstra (2014); Burda, Grosse, and Salakhutdinov, "Importance weighted autoencoders" (2016); Cremer, Li, and Duvenaud (2018) on inference gaps; Higgins et al. (2017) for $\beta$-VAE; Alemi et al., "Fixing a broken ELBO" (2018); Bowman et al. (2016) on posterior collapse in text VAEs; Locatello et al. (2019) on disentanglement; Vahdat and Kautz, "NVAE" (2020); van den Oord, Vinyals, and Kavukcuoglu, "Neural discrete representation learning" (2017); Jang, Gu, and Poole (2017) and Maddison, Mnih, and Teh (2017) for Gumbel-softmax. Hopfield and Boltzmann machines: Hopfield, "Neural networks and physical systems with emergent collective computational abilities" (PNAS 1982); Amit, Gutfreund, and Sompolinsky, "Storing infinite numbers of patterns in a spin-glass model of neural networks" (PRL 1985); Krotov and Hopfield, "Dense associative memory for pattern recognition" (NeurIPS 2016); Demircigil et al., "On a model of associative memory with huge storage capacity" (J. Stat. Phys. 2017); Ramsauer et al., "Hopfield networks is all you need" (ICLR 2021); Hinton, "Training products of experts by minimizing contrastive divergence" (Neural Computation 2002); Tieleman, "Training restricted Boltzmann machines using approximations to the likelihood gradient" (ICML 2008); Sutskever and Tieleman, "On the convergence properties of contrastive divergence" (AISTATS 2010); Hinton, Osindero, and Teh, "A fast learning algorithm for deep belief nets" (Neural Computation 2006).

*Added in December 2026.* What was read for this edition, and how far. Links to arXiv lead to the abstract. Each abstract was compared with the sentences of this chapter that use it. Where the list says so, passages of the paper were looked up as well. Some technical details of well-known methods were not checked against the papers again: the two stacks of Gated PixelCNN, the companding of WaveNet, the losses of VQGAN, and the definitions of FID, KID, precision and recall. They are carried over from the earlier edition and derived or programmed here. No experiment of these works was repeated, and all quoted scores are those of the authors. Most works of 2026 are preprints.

**Autoregressive models.** Abstracts: van den Oord et al., ["Pixel recurrent neural networks"](https://arxiv.org/abs/1601.06759) (2016), and ["Conditional image generation with PixelCNN decoders"](https://arxiv.org/abs/1606.05328) (2016); Salimans et al., ["PixelCNN++"](https://arxiv.org/abs/1701.05517) (2017); van den Oord et al., ["WaveNet"](https://arxiv.org/abs/1609.03499) (2016), and ["Parallel WaveNet"](https://arxiv.org/abs/1711.10433) (2017); Holtzman et al., ["The curious case of neural text degeneration"](https://arxiv.org/abs/1904.09751) (2019).

**VAEs, bounds and gradients.** Abstracts: Kingma and Welling, ["Auto-encoding variational Bayes"](https://arxiv.org/abs/1312.6114) (2013); Rezende et al., ["Stochastic backpropagation and approximate inference in deep generative models"](https://arxiv.org/abs/1401.4082) (2014); Burda et al., ["Importance weighted autoencoders"](https://arxiv.org/abs/1509.00519) (2015); Cremer et al., ["Inference suboptimality in variational autoencoders"](https://arxiv.org/abs/1801.03558) (2018); Kim et al., ["Semi-amortized variational autoencoders"](https://arxiv.org/abs/1802.02550) (2018); Rainforth et al., ["Tighter variational bounds are not necessarily better"](https://arxiv.org/abs/1802.04537) (2018); Tucker et al., ["Doubly reparameterized gradient estimators for Monte Carlo objectives"](https://arxiv.org/abs/1810.04152) (2018); Roeder et al., ["Sticking the landing"](https://arxiv.org/abs/1703.09194) (2017); Tucker et al., ["REBAR"](https://arxiv.org/abs/1703.07370) (2017); Grathwohl et al., ["Backpropagation through the void"](https://arxiv.org/abs/1711.00123) (2017), which presents RELAX; Jang et al., ["Categorical reparameterization with Gumbel-softmax"](https://arxiv.org/abs/1611.01144) (2016); Maddison et al., ["The concrete distribution"](https://arxiv.org/abs/1611.00712) (2016); Rybkin et al., ["Simple and effective VAE training with calibrated decoders"](https://arxiv.org/abs/2006.13202) (2020); Shao et al., ["Zero-variance gradients for variational autoencoders"](https://arxiv.org/abs/2508.03587) (2025). A longer introduction by Kingma and Welling is ["An introduction to variational autoencoders"](https://arxiv.org/abs/1906.02691) (2019).

**Collapse, rate and prior.** Abstract and the section on stationary points: Lucas et al., ["Don’t blame the ELBO!"](https://arxiv.org/abs/1911.02469) (2019). Abstracts: Bowman et al., ["Generating sentences from a continuous space"](https://arxiv.org/abs/1511.06349) (2015); He et al., ["Lagging inference networks and posterior collapse in variational autoencoders"](https://arxiv.org/abs/1901.05534) (2019); Razavi et al., ["Preventing posterior collapse with delta-VAEs"](https://arxiv.org/abs/1901.03416) (2019); Li et al., ["Posterior collapse as a phase transition in variational autoencoders"](https://arxiv.org/abs/2510.01621) (2025); Doutsas and Figliuzzi, ["Beyond Gaussian and Dirichlet beta-VAEs"](https://arxiv.org/abs/2612.25602) (2026); Hirn, ["Latent spectroscopy"](https://arxiv.org/abs/2605.22691) (2026), which studies the same thresholds in linear VAEs as a method to rank features; Alemi et al., ["Fixing a broken ELBO"](https://arxiv.org/abs/1711.00464) (2017); Chen et al., ["Isolating sources of disentanglement in variational autoencoders"](https://arxiv.org/abs/1802.04942) (2018); Locatello et al., ["Challenging common assumptions in the unsupervised learning of disentangled representations"](https://arxiv.org/abs/1811.12359) (2018); Tomczak and Welling, ["VAE with a VampPrior"](https://arxiv.org/abs/1705.07120) (2017); Dai and Wipf, ["Diagnosing and enhancing VAE models"](https://arxiv.org/abs/1903.05789) (2019); Townsend et al., ["Practical lossless compression with latent variables using bits back coding"](https://arxiv.org/abs/1901.04866) (2019); Chen et al., ["Variational lossy autoencoder"](https://arxiv.org/abs/1611.02731) (2016). Free bits are described in an appendix of Kingma et al., ["Improving variational inference with inverse autoregressive flow"](https://arxiv.org/abs/1606.04934) (2016), which was looked up. Not opened again for this edition: Higgins et al., "beta-VAE" (ICLR 2017); Hoffman and Johnson, "ELBO surgery" (2016); Cover and Thomas, *Elements of Information Theory*. Their results are derived in the text.

**Hierarchical VAEs.** Abstracts, and the passages on residual normal distributions and on gradient skipping: Vahdat and Kautz, ["NVAE"](https://arxiv.org/abs/2007.03898) (2020); Child, ["Very deep VAEs generalize autoregressive models and can outperform them on images"](https://arxiv.org/abs/2011.10650) (2020). Abstract: Sønderby et al., ["Ladder variational autoencoders"](https://arxiv.org/abs/1602.02282) (2016).

**Discrete latents.** Abstract and the section on training: van den Oord et al., ["Neural discrete representation learning"](https://arxiv.org/abs/1711.00937) (2017). Abstracts: Razavi et al., ["Generating diverse high-fidelity images with VQ-VAE-2"](https://arxiv.org/abs/1906.00446) (2019); Esser et al., ["Taming transformers for high-resolution image synthesis"](https://arxiv.org/abs/2012.09841) (2020); Chang et al., ["MaskGIT"](https://arxiv.org/abs/2202.04200) (2022); Huh et al., ["Straightening out the straight-through estimator"](https://arxiv.org/abs/2305.08842) (2023); Fifty et al., ["Restructuring vector quantization with the rotation trick"](https://arxiv.org/abs/2410.06424) (2024); Zhu et al., ["Addressing representation collapse in vector quantized models with one linear layer"](https://arxiv.org/abs/2411.02038) (2024); Zhu et al., ["Scaling the codebook size of VQGAN to 100,000"](https://arxiv.org/abs/2406.11837) (2024); Lu et al., ["Beyond stationarity: rethinking codebook collapse in vector quantization"](https://arxiv.org/abs/2602.18896) (2026); Zeghidour et al., ["SoundStream"](https://arxiv.org/abs/2107.03312) (2021). Abstracts and the sections that define the quantizer: Yu et al., ["Vector-quantized image modeling with improved VQGAN"](https://arxiv.org/abs/2110.04627) (2021); Mentzer et al., ["Finite scalar quantization"](https://arxiv.org/abs/2309.15505) (2023); Yu et al., ["Language model beats diffusion: tokenizer is key to visual generation"](https://arxiv.org/abs/2310.05737) (2023); Zhao et al., ["Image and video tokenization with binary spherical quantization"](https://arxiv.org/abs/2406.07548) (2024); Lee et al., ["Autoregressive image generation using residual quantization"](https://arxiv.org/abs/2203.01941) (2022). Three further works of 2026 on stable training of quantizers were seen as abstracts and are not used in the text: [StableVQ](https://arxiv.org/abs/2609.26774), [VP-VAE](https://arxiv.org/abs/2602.17133) and [distributional matching](https://arxiv.org/abs/2607.15933).

**Latent spaces for generators.** Abstract and the sections on the autoencoder: Rombach et al., ["High-resolution image synthesis with latent diffusion models"](https://arxiv.org/abs/2112.10752) (2021). Abstracts: Yao et al., ["Reconstruction vs. generation"](https://arxiv.org/abs/2501.01423) (2025); Hansen-Estruch et al., ["Learnings from scaling visual tokenizers"](https://arxiv.org/abs/2501.09755) (2025); Zheng et al., ["Diffusion transformers with representation autoencoders"](https://arxiv.org/abs/2510.11690) (2025); Tong et al., ["Scaling text-to-image diffusion transformers with representation autoencoders"](https://arxiv.org/abs/2601.16208) (2026); Singh et al., ["Improved baselines with representation autoencoders"](https://arxiv.org/abs/2605.18324) (2026); Du et al., ["Rethinking the reconstruction-generation gap in representation autoencoders"](https://arxiv.org/abs/2609.31620) (2026); Leng et al., ["REPA-E"](https://arxiv.org/abs/2504.10483) (2025); Chen et al., ["Deep compression autoencoder"](https://arxiv.org/abs/2410.10733) (2024); Yu et al., ["An image is worth 32 tokens for reconstruction and generation"](https://arxiv.org/abs/2406.07550) (2024); Zhang et al., ["NesTok"](https://arxiv.org/abs/2609.36756) (2026); Zhang et al., ["FeaTok"](https://arxiv.org/abs/2610.22060) (2026); Kubaty et al., ["Same tokenizer, better tokens"](https://arxiv.org/abs/2611.33261) (2026); Tschannen et al., ["GIVT"](https://arxiv.org/abs/2312.02116) (2023); Li et al., ["Autoregressive image generation without vector quantization"](https://arxiv.org/abs/2406.11838) (2024). On one representation for both tasks: [Chameleon](https://arxiv.org/abs/2405.09818) (2024); Wu et al., ["Janus"](https://arxiv.org/abs/2410.13848) (2024); Du et al., ["VQRAE"](https://arxiv.org/abs/2511.23386) (2025); Li et al., ["EvoTok"](https://arxiv.org/abs/2603.12108) (2026); Zhuang et al., ["UniWeTok"](https://arxiv.org/abs/2602.14178) (2026); Zhang et al., ["HYDRA-X"](https://arxiv.org/abs/2606.13289) (2026). This is a selection. Several new tokenizers appear every month, and the search was not exhaustive.

**Evaluation.** Abstract and the sections on likelihood and on nearest neighbours: Theis et al., ["A note on the evaluation of generative models"](https://arxiv.org/abs/1511.01844) (2015). Abstracts: Heusel et al., ["GANs trained by a two time-scale update rule converge to a local Nash equilibrium"](https://arxiv.org/abs/1706.08500) (2017), which introduced FID; Chong and Forsyth, ["Effectively unbiased FID and Inception Score and where to find them"](https://arxiv.org/abs/1911.07023) (2019); Parmar et al., ["On aliased resizing and surprising subtleties in GAN evaluation"](https://arxiv.org/abs/2104.11222) (2021); Bińkowski et al., ["Demystifying MMD GANs"](https://arxiv.org/abs/1801.01401) (2018); Sajjadi et al., ["Assessing generative models via precision and recall"](https://arxiv.org/abs/1806.00035) (2018); Kynkäänniemi et al., ["Improved precision and recall metric for assessing generative models"](https://arxiv.org/abs/1904.06991) (2019); Naeem et al., ["Reliable fidelity and diversity metrics for generative models"](https://arxiv.org/abs/2002.09797) (2020); Jayasumana et al., ["Rethinking FID"](https://arxiv.org/abs/2401.09603) (2023); Stein et al., ["Exposing flaws of generative model evaluation metrics"](https://arxiv.org/abs/2306.04675) (2023); Yang et al., ["Representation Fréchet loss for visual generation"](https://arxiv.org/abs/2604.28190) (2026).

**Energies and memories.** Abstracts: Krotov and Hopfield, ["Dense associative memory for pattern recognition"](https://arxiv.org/abs/1606.01164) (2016); Demircigil et al., ["On a model of associative memory with huge storage capacity"](https://arxiv.org/abs/1702.01929) (2017); Ramsauer et al., ["Hopfield networks is all you need"](https://arxiv.org/abs/2008.02217) (2020); Pham, ["Memorization and generalization in generative models"](https://arxiv.org/abs/2611.26797) (2026, a thesis); Du and Mordatch, ["Implicit generation and generalization in energy-based models"](https://arxiv.org/abs/1903.08689) (2019); Grathwohl et al., ["Your classifier is secretly an energy based model"](https://arxiv.org/abs/1912.03263) (2019); Lee et al., ["Scaling transformer energy-based models for high quality image synthesis"](https://arxiv.org/abs/2610.31889) (2026); Wang and Du, ["Equilibrium matching"](https://arxiv.org/abs/2510.02300) (2025). Summaries of the abstract pages were read for Gutmann and Hyvärinen, ["Noise-contrastive estimation"](https://proceedings.mlr.press/v9/gutmann10a.html) (2010), Erhan et al., ["Why does unsupervised pre-training help deep learning?"](https://www.jmlr.org/papers/v11/erhan10a.html) (2010), and Amit, Gutfreund and Sompolinsky, ["Storing infinite numbers of patterns in a spin-glass model of neural networks"](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.55.1530) (1985), and a search extract for Sutskever and Tieleman, ["On the convergence properties of contrastive divergence"](https://proceedings.mlr.press/v9/sutskever10a.html) (2010). In Hinton, Osindero and Teh, ["A fast learning algorithm for deep belief nets"](https://www.cs.toronto.edu/~hinton/absps/fastnc.pdf) (2006), the passage on the bound was read. Not opened again: Hopfield (PNAS 1982); Hinton, "Training products of experts by minimizing contrastive divergence" (2002); Tieleman (ICML 2008); Salakhutdinov and Hinton, "Deep Boltzmann machines" (2009); Hinton and Salakhutdinov (Science, 2006).

The questions marked as reported come from PracHub: [VAEs, ELBO, KL and reparameterization](https://prachub.com/interview-questions/explain-vaes-elbo-kl-and-reparameterization) (the page names Google, a technical screen, August 2026), [KL divergence in language models](https://prachub.com/interview-questions/explain-kl-divergence-in-language-models) (Google, the same round and month; our question treats one of its follow-ups), [the reconstruction loss of an autoencoder](https://prachub.com/interview-questions/what-is-the-reconstruction-loss-in-an-autoencoder-measuring-conceptually) and [the asymmetry of the KL divergence](https://prachub.com/interview-questions/why-is-kl-divergence-not-symmetric) (both without a company, November 2026). We saw all four pages as summaries. The wording and the answers are ours. Whether and where these questions were really asked was not verified.
