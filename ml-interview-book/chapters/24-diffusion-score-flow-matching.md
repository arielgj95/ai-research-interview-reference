# Diffusion, score matching, and flow matching

Drop a little ink into a glass of water. After one second you can still see where the drop fell. After an hour the water is evenly grey, and nobody can say where the ink started. Spreading is easy. Going back is hard: you would need to know, at every place and every moment, in which direction the ink must move to form the drop again.

A diffusion model does this with data. We take a clean image and add a little random noise, again and again, until only noise is left. We choose every step ourselves, so we can make as many training examples as we like, at every noise level. A network learns to look at a noisy image and to say which part of it is noise. To generate a new image we start with pure noise and use the network many times to go back.

Flow matching reaches the same goal with a slightly different question. It asks the network for a *velocity*: in which direction, and how fast, should this noisy point move now? Then it follows the arrows from noise to data.

![Known noising dynamics construct training pairs; a learned reverse process defines generation.](../diagrams/foundation-diffusion.pdf)

**What you should know.** You need the mean, the variance and the Gaussian distribution (Chapter 3), the gradient (Chapter 2), and the idea that a network is trained by reducing a loss (Chapter 13). Everything else is built here. We start with one number instead of an image. All formulas are the same for an image, because the noise is added to each pixel value separately.

**A warning about notation.** The literature uses the letters in different ways, and interviewers know that candidates mix them up. This table shows how the chapter uses them.

| Part of the chapter | Time 0 | Last time | Clean data | Noise |
| --- | --- | --- | --- | --- |
| Diffusion | clean | pure noise, at step $T$ | $x_0$ | $\epsilon$ |
| Flow matching, main section | pure noise | clean, at time 1 | $x_1$ | $x_0$ |
| Theory sections on weights and flow maps | clean | pure noise, at time 1 | $x$ | $\epsilon$ |

So $x_0$ is the clean image in one paper and the noise in another. In an interview, say in your first sentence which end is the data.

## Denoising diffusion probabilistic models

This is the original, step-by-step form of the method (Ho, Jain and Abbeel, 2020), usually called DDPM.

### The forward process, first with numbers

Let the clean value be $x_0=2$. One noising step does two things. It *shrinks* the value a little, and it *adds* a little Gaussian noise:

```math
x_t=\sqrt{1-\beta_t}\thinspace x_{t-1}+\sqrt{\beta_t}\thinspace z_t,\qquad z_t\sim\mathcal N(0,1).
```

Here $t$ counts the steps, $\beta_t$ is a small number between 0 and 1 that we choose, and $z_t$ is fresh random noise with mean 0 and variance 1. The factor in front of the noise is $\sqrt{\beta_t}$, because multiplying a random number by $c$ multiplies its variance by $c^2$. So the added noise has variance $\beta_t$.

**Why shrink?** Suppose the data have variance 1. After shrinking, the variance is $1-\beta_t$. The noise adds $\beta_t$. Together this is 1 again. The size of the numbers stays the same at all steps, which is comfortable for the network. Without shrinking, the variance grows with every step. This second variant exists too, and it is called *variance exploding*. The one with shrinking is called *variance preserving*.

Take two steps with $\beta_1=\beta_2=0.2$. After the first step,

```math
x_1=\sqrt{0.8}\cdot2+\sqrt{0.2}\thinspace z_1=1.789+\sqrt{0.2}\thinspace z_1 .
```

The mean is 1.789 and the variance 0.2. In the second step we multiply everything by $\sqrt{0.8}$ again. The mean becomes $0.8\cdot2=1.6$. The variance of the old noise becomes $0.8\cdot0.2=0.16$, and the new noise adds $0.2$. In total the variance is $0.36$. So

```math
x_2=0.8\cdot2+0.6\thinspace\epsilon,\qquad\epsilon\sim\mathcal N(0,1),\qquad 0.6=\sqrt{0.36}.
```

This is the important observation: two steps of noise can be done in *one* step. We used the fact that the sum of two independent Gaussian numbers is again Gaussian, and that their variances add.

### The jump to any step

Now with letters. Let $\alpha_t=1-\beta_t$ be the part of the variance that one step keeps. Let

```math
\bar\alpha_t=\alpha_1\alpha_2\cdots\alpha_t
```

be the product of these factors up to step $t$. In the example $\bar\alpha_2=0.8\cdot0.8=0.64$. Then for every step

```math
x_t=\sqrt{\bar\alpha_t}\thinspace x_0+\sqrt{1-\bar\alpha_t}\thinspace\epsilon,\qquad\epsilon\sim\mathcal N(0,I).
```

For an image, $x_0$ is a long vector of $d$ numbers and $I$ is the identity matrix. This only says that every pixel gets its own independent noise.

*Proof, one step at a time.* For $t=1$ this is the definition of a step. Assume that it holds for $t-1$. Then the next step multiplies the signal factor $\sqrt{\bar\alpha_{t-1}}$ by $\sqrt{\alpha_t}$, which gives $\sqrt{\bar\alpha_t}$. The variance of the old noise, $1-\bar\alpha_{t-1}$, is multiplied by $\alpha_t$, and the new noise adds $1-\alpha_t$:

```math
\alpha_t(1-\bar\alpha_{t-1})+1-\alpha_t=1-\alpha_t\bar\alpha_{t-1}=1-\bar\alpha_t .
```

So the formula also holds for $t$, and therefore for all steps. $\square$

This jump makes training cheap. To train at step 700 we do not run 700 steps. We draw one noise vector and do one addition.

**The signal-to-noise ratio** says how much of the image is left. It compares the variance of the signal part with the variance of the noise part. For data with variance 1,

```math
\mathrm{SNR}(t)=\frac{\bar\alpha_t}{1-\bar\alpha_t}.
```

In the example it is $0.8/0.2=4$ after the first step and $0.64/0.36=1.78$ after the second. The list of all $\beta_t$ is called the *noise schedule*. We choose it so that the ratio is almost zero at the last step $T$. Then $x_T$ looks like a sample of $\mathcal N(0,I)$, and at generation time we may start from such a sample.

Written as a density, the jump is $q(x_t\mid x_0)=\mathcal N(x_t;\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I)$. The letter $q$ always means the noising process, which we fix ourselves. The letter $p_\theta$ means the learned process, where $\theta$ are the weights of the network.

### One step back, if we knew the clean image

We want to go from $x_t$ to $x_{t-1}$. This is a question about probability: *given* the noisier value, which less noisy values are plausible? In general we cannot answer it, because the answer depends on all images in the world. But during training we *know* the clean image $x_0$. With $x_0$ known the answer is a simple Gaussian.

Go back to the example. We observe $x_2=1.0$, and we know $x_0=2$. Two pieces of information speak about $x_1$. From the clean side: $x_1$ is near $1.789$ with variance $0.2$. From the noisy side: $x_2=\sqrt{0.8}\thinspace x_1+$ noise of variance $0.2$, so $x_1$ is near $1.0/\sqrt{0.8}=1.118$, with variance $0.2/0.8=0.25$. We combine the two like two measurements. Each one is weighted by its *precision*, which is one divided by the variance:

```math
\text{precisions: }\ \frac1{0.2}=5,\quad\frac1{0.25}=4;\qquad
\text{mean}=\frac{5\cdot1.789+4\cdot1.118}{9}=1.491;\qquad\text{variance}=\frac19=0.111 .
```

So $x_1$ is a Gaussian number with mean 1.491 and variance 0.111. It lies between the two pieces of information, and it is more certain than either of them.

**The same with letters.** Bayes' rule multiplies the two densities. The product of two Gaussian densities has the exponent

```math
-\frac12\left[\frac{\Vert x_t-\sqrt{\alpha_t}\thinspace u\Vert^2}{\beta_t}+\frac{\Vert u-\sqrt{\bar\alpha_{t-1}}\thinspace x_0\Vert^2}{1-\bar\alpha_{t-1}}\right],
```

where $u$ stands for the unknown $x_{t-1}$. We expand both squares and sort by powers of $u$. In front of $\Vert u\Vert^2$ stands the total precision

```math
\lambda=\frac{\alpha_t}{\beta_t}+\frac1{1-\bar\alpha_{t-1}}
=\frac{\alpha_t(1-\bar\alpha_{t-1})+\beta_t}{\beta_t(1-\bar\alpha_{t-1})}
=\frac{1-\bar\alpha_t}{\beta_t(1-\bar\alpha_{t-1})}.
```

For the last step we used $\alpha_t+\beta_t=1$ and $\alpha_t\bar\alpha_{t-1}=\bar\alpha_t$. In front of $-2u$ stands the vector

```math
h=\frac{\sqrt{\alpha_t}}{\beta_t}x_t+\frac{\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_{t-1}}x_0 .
```

An expression $\lambda\Vert u\Vert^2-2u^\top h$ equals $\lambda\Vert u-h/\lambda\Vert^2$ plus something without $u$. You can check this by multiplying out. This trick is called *completing the square*. It shows that $u$ is Gaussian with mean $h/\lambda$ and variance $1/\lambda$:

```math
\tilde\beta_t=\frac{\beta_t(1-\bar\alpha_{t-1})}{1-\bar\alpha_t},\qquad
\tilde\mu_t=\frac{\beta_t\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_t}\thinspace x_0+\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\thinspace x_t .
```

Put in the numbers: $\tilde\beta_2=0.2\cdot0.2/0.36=0.111$, and both weights are $0.497$. The mean is $0.497\cdot2+0.497\cdot1.0=1.491$. It agrees.

For $t=1$ the state before is the clean image itself. There is no uncertainty left, and $1-\bar\alpha_0=0$. Do not put this into a formula that divides by it. The training bound below treats the last step separately.

**A common mistake.** This Gaussian holds only when $x_0$ is given. Without $x_0$ the step back is a *mixture* over all possible clean images, and a mixture of Gaussians usually has several peaks. Imagine a noisy picture that could come from a cat or from a dog. If the steps are small, however, the possible clean images hardly disagree about the next tiny step, and one Gaussian is a good approximation. This is the reason why the original method uses about 1,000 small steps.

### What the network learns: from a bound to a simple loss

The learned process starts from noise and makes $T$ steps back. Each one is a Gaussian $p_\theta(x_{t-1}\mid x_t)$ whose mean $\mu_\theta(x_t,t)$ comes from the network and whose variance $\sigma_t^2$ we fix. We would like to make the training images probable, so we want a large $\log p_\theta(x_0)$. This number is hard to compute, because we would have to add up all possible noise paths that lead to $x_0$. We replace it by a lower bound that we *can* compute. This is the same trick as in the variational autoencoder (Chapter 22). Here the hidden variables are the noisy states $x_1,\ldots,x_T$.

*Step 1: insert the noising process.* Write $x_{1:T}$ for all noisy states. We multiply and divide by the known density $q(x_{1:T}\mid x_0)$:

```math
\log p_\theta(x_0)=\log\mathbb E_{q}\left[\frac{p_\theta(x_{0:T})}{q(x_{1:T}\mid x_0)}\right]\ge\mathbb E_{q}\left[\log\frac{p_\theta(x_{0:T})}{q(x_{1:T}\mid x_0)}\right].
```

The inequality is Jensen's inequality: the logarithm of an average is at least the average of the logarithms (Chapter 3).

*Step 2: read the noise path backwards.* The noise path can be described from the end to the start:

```math
q(x_{1:T}\mid x_0)=q(x_T\mid x_0)\prod_{t=2}^Tq(x_{t-1}\mid x_t,x_0).
```

This is allowed because of the chain rule of probability. Once $x_t$ is known, the later and even noisier states say nothing more about $x_{t-1}$. Now each factor $q(x_{t-1}\mid x_t,x_0)$ has a partner $p_\theta(x_{t-1}\mid x_t)$ about the same variable.

*Step 3: put partners together.* The average logarithm of a ratio of two densities is the Kullback–Leibler divergence, $D_{\mathrm{KL}}(q\Vert p)=\mathbb E_q[\log(q/p)]$. It is zero if the two are equal, and positive otherwise. With a minus sign on both sides,

```math
\begin{aligned}
-\log p_\theta(x_0)\le{}&D_{\mathrm{KL}}\big(q(x_T\mid x_0)\Vert p(x_T)\big)\\
&+\sum_{t=2}^T\mathbb E\thinspace D_{\mathrm{KL}}\big(q(x_{t-1}\mid x_t,x_0)\Vert p_\theta(x_{t-1}\mid x_t)\big)\\
&-\mathbb E\log p_\theta(x_0\mid x_1).
\end{aligned}
```

In words: the last noisy state should look like the noise that we start from. Every learned step back should agree with the step that knows the clean image. And the last step should give the clean image. The first term contains no weights. The sum in the middle is what we train.

*Step 4: two Gaussians with the same variance.* If two Gaussians have the same variance $\sigma^2$, the divergence between them is only the squared distance of the means:

```math
D_{\mathrm{KL}}=\frac{\Vert\tilde\mu-\mu_\theta\Vert^2}{2\sigma^2}.
```

For example, if the right mean is 1.491, the network says 1.3 and the variance is 0.2, the cost is $0.191^2/0.4=0.091$. If the variances differ but are fixed, a constant is added. It has no influence on training.

*Step 5: predict the noise instead of the mean.* From the jump we get $x_0=(x_t-\sqrt{1-\bar\alpha_t}\thinspace\epsilon)/\sqrt{\bar\alpha_t}$. We put this into the formula for $\tilde\mu_t$. After simplifying (Exercise 24.1) we get

```math
\tilde\mu_t=\frac1{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\thinspace\epsilon\right).
```

Check it in the example. There $x_2=1.0=1.6+0.6\epsilon$, so $\epsilon=-1$, and the formula gives $1.118\cdot(1+0.2/0.6)=1.491$ again. The only unknown in this formula is the noise $\epsilon$. So we let the network predict it, and call the prediction $\epsilon_\theta(x_t,t)$. Then the difference of the means is a multiple of the difference of the noises, and each term of the sum becomes

```math
\frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}\Vert\epsilon-\epsilon_\theta(x_t,t)\Vert^2 .
```

*Step 6: drop the factor.* Ho, Jain and Abbeel found that the images look better if the factor in front is left out:

```math
\mathcal L_{\text{simple}}=\mathbb E_{x_0,t,\epsilon}\Big[\big\Vert\epsilon-\epsilon_\theta\big(\sqrt{\bar\alpha_t}\thinspace x_0+\sqrt{1-\bar\alpha_t}\thinspace\epsilon,\ t\big)\big\Vert^2\Big].
```

The factor is large for small $t$, where the noise is hardly visible. Without it, the network spends more of its effort on the middle and high noise levels, where the content of the image is decided. The price is that the loss is no longer the bound on the likelihood. The section on loss weights below makes this precise.

### Training and sampling in plain steps

**Training.** Take a clean image. Draw a random step $t$. Draw noise. Mix the two with one addition. Ask the network for the noise, and reduce the squared error. That is all. No opponent has to be balanced as in a GAN, and no sampling happens during training.

The network must be told the step $t$. The same grey, grainy picture can be a clean photo of sand or a very noisy photo of a face. The number $t$ is turned into a vector with sine and cosine functions, like a position in a transformer (Chapter 16), and it is given to every block. The network itself is a U-Net, that is, a convolutional network that shrinks the image and enlarges it again, or a transformer on image patches (a *diffusion transformer*, DiT). In both, the time vector usually controls a scale and a shift after normalization.

**Sampling.** Start with $x_T\sim\mathcal N(0,I)$. For $t=T,T-1,\ldots,1$ compute the mean with the predicted noise and add a little fresh noise:

```math
x_{t-1}=\frac1{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t)\right)+\sigma_tz,\qquad z\sim\mathcal N(0,I).
```

This is called *ancestral sampling*. Common choices for the variance $\sigma_t^2$ are $\beta_t$ and $\tilde\beta_t$. In the last step no noise is added, because nothing would remove it. The cost is one run of the network per step, so 1,000 runs for one batch of images. This is the main weakness of the method, and much of this chapter is about removing it.

**Why add noise while we are removing noise?** The step back is a random variable with a spread. The mean alone would ignore this spread. If we always took only this mean, the samples would become too similar and too smooth. (There is a correct way without fresh noise. It uses a different formula, as we will see with DDIM.)

### Two possible data values: what the best network says

We can compute the best possible network for a tiny data set. Let the clean value be $-1$ or $+1$, each with probability one half. Use the second noise level from before, $x_2=0.8x_0+0.6\epsilon$. We observe $x_2=0.3$. What should the network say?

The value came from $+1$ or from $-1$. In the first case the noise part is $0.3-0.8=-0.5$, in the second $0.3+0.8=1.1$. The Gaussian density compares $e^{-0.5^2/0.72}=0.707$ with $e^{-1.1^2/0.72}=0.186$. So the probability of $+1$ is $0.707/(0.707+0.186)=0.791$. The expected clean value is

```math
\hat x_0=0.791\cdot(+1)+0.209\cdot(-1)=0.583 .
```

No clean value is $0.583$! The best answer under a squared error is the *average* of the possible answers. For images, such an average of many possible images is blurry. This is why one single prediction from high noise looks blurry, even with a perfect network. Sampling needs several steps: each small step decides a little, and then the network looks again.

The predicted noise that belongs to it is $\hat\epsilon=(0.3-0.8\cdot0.583)/0.6=-0.277$. In general the average for this data set is $\hat x_0=\tanh(\sqrt{\bar\alpha_t}\thinspace x_t/(1-\bar\alpha_t))$, and here $\tanh(0.8\cdot0.3/0.36)=0.583$. We will use this example several times.

### Four things a network can predict

The noise, the clean image, the score (next section) and the velocity contain the same information. If you know the noisy image and one of them, you can calculate the others. Write $a=\sqrt{\bar\alpha_t}$ and $\sigma=\sqrt{1-\bar\alpha_t}$, so $x_t=ax_0+\sigma\epsilon$ and $a^2+\sigma^2=1$.

From a predicted noise we get the clean image as $\hat x_0=(x_t-\sigma\hat\epsilon)/a$. At very high noise $a$ is close to zero. Then we divide by a tiny number, and a small error in $\hat\epsilon$ becomes a huge error in the image. In the other direction, $\hat\epsilon=(x_t-a\hat x_0)/\sigma$ divides by a tiny number at very *low* noise.

The **velocity** avoids both problems (Salimans and Ho, 2022). It is defined as

```math
v=a\epsilon-\sigma x_0,\qquad\text{and back:}\quad \hat x_0=ax_t-\sigma\hat v,\qquad\hat\epsilon=\sigma x_t+a\hat v .
```

There is no division. To check the first formula, put in the definitions: $a(ax_0+\sigma\epsilon)-\sigma(a\epsilon-\sigma x_0)=(a^2+\sigma^2)x_0=x_0$. With numbers: $x_0=2$ and $\epsilon=-1$ give $x_t=1.0$ and $v=0.8\cdot(-1)-0.6\cdot2=-2.0$. Back: $0.8\cdot1.0-0.6\cdot(-2.0)=2.0$ and $0.6\cdot1.0+0.8\cdot(-2.0)=-1.0$. The name comes from geometry. If $a=\cos\phi$ and $\sigma=\sin\phi$, the point $x_t$ moves on a circle arc from data to noise, and $v$ is its derivative with respect to the angle $\phi$.

**Same information does not mean same training.** An error of 0.1 in the noise is an error of $\frac{\sigma}{a}\cdot0.1$ in the clean image. So a squared error in the clean image is the squared error in the noise multiplied by $\sigma^2/a^2=1/\mathrm{SNR}$. If you change what the network predicts and keep an unweighted loss, you change which noise levels count most. Whoever says "all predictions are equivalent" must add "after correcting the weights, and away from the two ends".

**A second lever is how often each step is drawn.** If we draw $t$ with probabilities $p_t$ instead of evenly, the loss of step $t$ counts $p_t$ times. If we want the old objective with new probabilities, we must divide by them. For instance, a step that is drawn twice as often must count half. Whoever leaves out this correction trains a different objective. This can be intended, but it should be a decision.

## Scores and stochastic differential equations

So far the network predicts noise. There is a second way to see the same network: it tells us in which direction the data are more probable. This view explains *why* the method works, and it leads to faster samplers.

### The score: an arrow towards more probable places

The **score** of a density $p$ is the gradient of its logarithm, $\nabla_x\log p(x)$. A gradient points in the direction in which a function grows fastest (Chapter 2). So the score is an arrow at every place $x$, and it points towards places where data are more probable.

*By hand.* For a Gaussian with mean $\mu$ and variance $\sigma^2$, the logarithm of the density is $-\frac{(x-\mu)^2}{2\sigma^2}$ plus a constant. The derivative is $-(x-\mu)/\sigma^2$. With $\mu=0$ and $\sigma^2=1$, the score at $x=3$ is $-3$: "go back to the centre, and hurry". At $x=0.1$ it is only $-0.1$. If the variance is 4, the score at $x=3$ is $-0.75$, because 3 is not unusual any more.

**Why the logarithm is useful.** Many models give a density only up to a constant factor: $p=\tilde p/Z$, where $Z$ is a sum or integral over all possible images. Nobody can compute this $Z$. But $\log p=\log\tilde p-\log Z$, and $\log Z$ does not depend on $x$. Its gradient is zero. The score does not need $Z$.

**A sampler from the score.** If we know the score, we can take small steps along the arrows and add some noise each time:

```math
x\leftarrow x+\frac\eta2\nabla_x\log p(x)+\sqrt\eta\thinspace z,\qquad z\sim\mathcal N(0,I).
```

This is *Langevin dynamics*. The arrows pull the point to probable places, and the noise prevents all points from collecting at the peak. With very small steps $\eta$ and very many of them, the points are distributed like $p$ (Chapter 3).

### Learning the score without knowing it

We want a network $s_\theta(x)$ close to the score of the data. The obvious loss is the average of $\frac12\Vert s_\theta(x)-\nabla\log p(x)\Vert^2$. But we do not know $\nabla\log p$. If we did, we would be finished. There are two ways out.

**First way: integrate by parts** (Hyvärinen, 2005). Expand the square. The term $\frac12\Vert\nabla\log p\Vert^2$ has no $\theta$ in it, so we drop it. The mixed term is, in one dimension,

```math
-\int p(x)\thinspace s_\theta(x)\frac{p'(x)}{p(x)}dx=-\int s_\theta(x)p'(x)dx=\int s_\theta'(x)p(x)dx .
```

We used that the derivative of $\log p$ is $p'/p$. The last step is integration by parts: the derivative moves from $p$ to $s_\theta$, and the sign changes. The boundary term is zero if the density goes to zero fast enough far away. What remains is $\mathbb E_p[s_\theta'(x)+\frac12s_\theta(x)^2]$, and the unknown score is gone. In many dimensions $s_\theta'$ becomes the *divergence*, the sum $\sum_j\partial s_{\theta,j}/\partial x_j$.

*By hand.* Let the data have mean 0 and variance 4, and let the model be $s(x)=-\lambda x$ with one unknown number $\lambda$. Then $s'=-\lambda$ and $\frac12s^2=\frac12\lambda^2x^2$, whose average is $2\lambda^2$. The loss is $-\lambda+2\lambda^2$. Its derivative $-1+4\lambda$ is zero at $\lambda=1/4$. This is one divided by the variance, exactly the true score.

The weak point is the cost. For an image with a million numbers, the divergence needs a million derivatives.

**Second way: denoise** (Vincent, 2011). Add noise to the data: $\tilde x=x+\sigma\epsilon$. If the clean $x$ is known, then $\tilde x$ is Gaussian around $x$, and its score is simple:

```math
\nabla_{\tilde x}\log q(\tilde x\mid x)=-\frac{\tilde x-x}{\sigma^2}=-\frac{\epsilon}{\sigma}.
```

It points from the noisy point back to the clean one. **Denoising score matching** simply uses this arrow as the target:

```math
\mathbb E_{x,\epsilon}\Big\Vert s_\theta(\tilde x)+\frac\epsilon\sigma\Big\Vert^2 .
```

But this target is different for every clean $x$. Why does the network learn the score of the *whole* noisy distribution? A squared-error regression learns the average target for each input (Chapter 3). For a given noisy point, the network learns the average arrow over all clean points that could have produced it. We now show that this average arrow is the score.

### Tweedie's formula: the score and the denoiser are the same thing

Let $Y=aX+\sigma\epsilon$, where $X$ is a clean example. The density of $Y$ is found by adding up over all clean points:

```math
p_Y(y)=\int p_X(x)\thinspace\mathcal N(y;ax,\sigma^2I)\thinspace dx .
```

Take the gradient in $y$. The gradient of a Gaussian density is the density itself times $-(y-ax)/\sigma^2$. Then divide by $p_Y(y)$, because $\nabla\log p_Y=\nabla p_Y/p_Y$:

```math
\nabla_y\log p_Y(y)=\int\underbrace{\frac{p_X(x)\mathcal N(y;ax,\sigma^2I)}{p_Y(y)}}_{\text{Bayes: density of }x\text{ given }y}\left(-\frac{y-ax}{\sigma^2}\right)dx=-\frac{y-a\thinspace\mathbb E[X\mid Y=y]}{\sigma^2}.
```

The marked fraction is Bayes' rule. So the integral is an average over the clean points that fit to $y$. This proves the claim. (The gradient may be moved inside the integral here, because the Gaussian is smooth and decays quickly.) Solve for the average clean point:

```math
\mathbb E[X\mid Y=y]=\frac{y+\sigma^2\nabla_y\log p_Y(y)}{a}.
```

This is **Tweedie's formula**. In words: to denoise, take the noisy point, walk along the score by an amount $\sigma^2$, and undo the shrinking. In the same way, the best noise prediction is $\mathbb E[\epsilon\mid Y=y]=-\sigma\nabla_y\log p_Y(y)$. So the DDPM network *is* a score model, up to a factor:

```math
s_\theta(x_t,t)=-\frac{\epsilon_\theta(x_t,t)}{\sqrt{1-\bar\alpha_t}} .
```

*Check with the two-point data set.* There $y=0.3$, $a=0.8$, $\sigma=0.6$, and the best noise prediction was $-0.277$. The score is $0.277/0.6=0.462$. Tweedie gives $(0.3+0.36\cdot0.462)/0.8=0.583$, the same average clean value as before. The arrow points to the right, towards the nearer data point $+1$.

**Do not say that the network finds the noise that was added.** It finds the *average* noise that fits to the picture. At high noise the picture is almost only noise, so this is easy, while the clean image is a guess. At low noise it is the other way round.

### Why we need many noise levels

Could we learn the score of the clean data directly and use Langevin dynamics? This fails for two reasons. Images fill only a very thin part of the space of all pixel combinations. Outside this part the density is zero and its logarithm is not defined. And we have no training examples there, but this is where sampling starts: at a random point.

Noise solves both problems. With a lot of noise the data cloud fills the space, and there are arrows everywhere. They are coarse: they only show the way to the region of images. With little noise the arrows are precise, but only near the images. So we start with the coarse arrows and change slowly to the precise ones. Song and Ermon (2019) proposed this, and it is the same procedure as DDPM sampling.

### From many small steps to continuous time

Now let the number of steps grow and their size shrink. In the limit the noising process is a *stochastic differential equation* (SDE):

```math
dx=f(x,t)\thinspace dt+g(t)\thinspace dW .
```

Do not be afraid of this notation. It is a recipe for a small time step $dt$: move by $f\cdot dt$, and add Gaussian noise with variance $g^2dt$. The symbol $dW$ stands for a random number with mean 0 and variance $dt$. The part $f$ is called the *drift* and $g$ the *diffusion coefficient*. The noise has variance $dt$, not standard deviation $dt$, because the variances of independent steps add. With 10 steps of variance 0.1 or 100 steps of variance 0.01, we arrive at the same total variance 1.

DDPM fits into this picture. Let $\beta_t=\beta(t)dt$ be small. Then $\sqrt{1-\beta_t}\approx1-\frac12\beta_t$, and one DDPM step is $x-\frac12\beta(t)x\thinspace dt$ plus noise of variance $\beta(t)dt$. So the drift is $-\frac12\beta(t)x$ and $g^2=\beta(t)$. This is the **variance-preserving SDE**. If we only add noise and never shrink, then $f=0$ and $g^2$ is the speed at which the noise variance grows. This is the **variance-exploding SDE**.

### Running time backwards

Which recipe takes noise back to data? Tweedie's formula gives a short answer. In one small forward step, $x'=x+f\thinspace dt+$ noise of variance $g^2dt$. Suppose that we see $x'$. The average of the value before the noise is, by Tweedie with $a=1$ and $\sigma^2=g^2dt$,

```math
x+f\thinspace dt\approx x'+g^2dt\thinspace\nabla\log p_t(x')\quad\Longrightarrow\quad x\approx x'-\big[f-g^2\nabla\log p_t(x')\big]dt .
```

We also need fresh noise of variance $g^2dt$, for the spread of the step back. So the reverse process is

```math
dx=\big[f(x,t)-g(t)^2\nabla_x\log p_t(x)\big]dt+g(t)\thinspace d\bar W,
```

where time runs from $T$ down to 0. This is an informal derivation. Anderson (1982) gave the exact statement. The result is remarkable: to go back, we need nothing about the data except the score of the noisy data at each time. And this is what the network has learned. A simple solver takes small steps with this recipe (*Euler–Maruyama*). A *predictor–corrector* sampler adds a few Langevin steps at each noise level to repair errors.

### The same distributions without any randomness

There is also a recipe without noise that produces the same distributions. We need an equation for how a density changes. Think of a corridor with people. The number of people in one section changes only when people walk in or out. For a density $p$ whose points move with velocity $u$ this reads

```math
\frac{\partial p}{\partial t}=-\nabla\cdot(p\thinspace u),
```

which is called the **continuity equation**. The product $p\thinspace u$ is the flow of people, and the divergence $\nabla\cdot$ measures how much more flows out than in. For random motion with drift $f$ and noise $g$, the *Fokker–Planck equation* adds a term that spreads the density out:

```math
\frac{\partial p}{\partial t}=-\nabla\cdot(p\thinspace f)+\frac12g^2\Delta p .
```

Here $\Delta p$ is the sum of the second derivatives. It is negative at a peak, so peaks become lower, as with the ink. Now use a small trick. Since $\nabla p=p\nabla\log p$, we have $\Delta p=\nabla\cdot\nabla p=\nabla\cdot(p\nabla\log p)$. We put this into the equation:

```math
\frac{\partial p}{\partial t}=-\nabla\cdot\Big(p\big[f-\tfrac12g^2\nabla\log p\big]\Big).
```

This is a continuity equation again! So the points can move *without noise* with the velocity in the brackets, and the density at every time is the same:

```math
\frac{dx}{dt}=f(x,t)-\frac12g(t)^2\nabla_x\log p_t(x).
```

This is the **probability-flow ODE**. An ODE (ordinary differential equation) is a recipe for movement without randomness.

*Check by hand.* Let the data be Gaussian with variance 1. Only add noise, with $f=0$ and $g=1$. At time $t$ the variance is $1+t$, and the score is $-x/(1+t)$. The ODE is $\frac{dx}{dt}=\frac{x}{2(1+t)}$, and its solution is $x(t)=x(0)\sqrt{1+t}$, as you can check by taking the derivative. From $t=0$ to $t=3$ every point is multiplied by 2. A Gaussian with variance 1 whose points are multiplied by 2 has variance 4, and $1+3=4$. The simple stretching gives the same distribution as the random noise.

**What the ODE gives us.** The way from noise to data is now a fixed map. The same noise always gives the same image. We can run it backwards and find the noise that belongs to a real image, which helps with editing. We can compute the likelihood of an image by following how the volume changes along the path (Chapter 23). And we can use good numerical solvers with large steps.

**Same distributions, different paths.** The SDE and the ODE agree in the distribution at every single time. They do not agree in how a point moves. In the example, the ODE takes the point 1 to exactly 2. The SDE takes it to $1$ plus noise of variance 3. Follow all points and you get the same cloud, but the connection between start and end is different. This is a popular interview question. Also, the agreement holds for the *exact* score. With a learned score and large steps, the two samplers give different results. Fresh noise can repair some earlier errors, and this is why stochastic samplers can be better when many steps are allowed, while the ODE is better with few steps.

### DDIM: skip most of the steps

DDIM (Song, Meng and Ermon, 2021) uses a network trained as in DDPM and needs no new training. Its idea is easy. At step $t$ the network gives a noise estimate $\hat\epsilon$. From it compute the clean estimate $\hat x_0=(x_t-\sqrt{1-\bar\alpha_t}\thinspace\hat\epsilon)/\sqrt{\bar\alpha_t}$. Now go to an earlier step $s$, which may be far away, and mix the two estimates in the amounts that belong to $s$:

```math
x_s=\sqrt{\bar\alpha_s}\thinspace\hat x_0+\sqrt{1-\bar\alpha_s}\thinspace\hat\epsilon,\qquad s\text{ earlier than }t .
```

*By hand.* In the two-point example, $x_2=0.3$, $\hat x_0=0.583$ and $\hat\epsilon=-0.277$. Go to step 1, where $\bar\alpha_1=0.8$:

```math
x_1=0.894\cdot0.583+0.447\cdot(-0.277)=0.521-0.124=0.397 .
```

The point moved from $0.3$ towards $+1$. Then the network looks again.

Why is this allowed? The training loss uses only the jump formula, that is, the distribution of each $x_t$ given $x_0$. It never uses how two noisy steps are connected with each other. So we may choose another connection with the same jump formula. DDIM chooses one without fresh noise. A mixed version uses fresh noise with a part $\eta_t^2$ of the variance and the predicted noise for the rest, with factor $\sqrt{1-\bar\alpha_s-\eta_t^2}$. This includes DDPM's sampler as a special case.

With 50 steps or fewer, DDIM comes close to the quality of 1,000 random steps. For small steps it follows the probability-flow ODE. It is the simplest solver, of first order: it assumes that the prediction stays constant during the step.

**Better solvers** also use how the prediction *changes*. *Heun's method* makes a trial step, asks the network again at the new place, and uses the average of both arrows. *DPM-Solver*, *DEIS* and *UniPC* solve the linear part of the equation exactly and use earlier predictions to estimate the change. They reach good quality with about 10 to 20 calls. Karras and colleagues (2022, "EDM") studied all these choices separately.

**How to compare samplers.** Count the *number of function evaluations* (NFE), that is, calls of the network. A Heun step needs two calls, so 10 Heun steps cost the same as 20 DDIM steps. Few steps cost quality because the paths are curved, and a large straight step leaves the curve.

### Which noise levels get the attention?

**The schedule.** The first DDPM schedule increased $\beta_t$ linearly from 0.0001 to 0.02. For small images it destroys the content too early, and many steps are spent on almost pure noise. The *cosine schedule* (Nichol and Dhariwal, 2021) goes down more gently: $\bar\alpha_t$ follows the function $\cos^2\big(\frac{t/T+s}{1+s}\cdot\frac\pi2\big)$ with a small number $s$, divided by its value at $t=0$.

**Large images need more noise.** Neighbouring pixels of a large image are nearly equal. Take four equal pixels, each with independent noise of standard deviation 1. Their average has noise of standard deviation only $1/\sqrt4=0.5$, but the same signal. So with the same noise per pixel, the content of a large image stays visible longer. This is why the schedule is shifted to higher noise when the resolution grows (Chapter 157 calculates such a shift).

**The last step must be pure noise.** Sampling starts from pure noise. If a small part of the image is still present at the last *training* step, the network has learned to use it, for example the average brightness. In sampling this hint is only random noise with mean zero. Then all images come out with medium brightness, and "a completely black picture" is impossible. The repair is a schedule that ends with a signal of exactly zero (Lin and colleagues, 2024). Then the network must not predict noise at the last step, because noise given pure noise teaches nothing about the image. Velocity or clean-image prediction works.

**The weights.** We saw that a squared error in the noise equals the squared error in the clean image times the signal-to-noise ratio. So the simple loss puts a very large weight on clean-image errors at low noise, where only fine details are missing. *Min-SNR* (Hang and colleagues, 2023) limits this weight, for example to 5, and training becomes faster. Another way is to draw middle noise levels more often. The *logit-normal* choice does this: draw a Gaussian number and send it through the sigmoid function.

**Keep inputs and outputs at size one.** EDM adds a useful detail. Its denoiser is $D(x)=c_{\text{skip}}x+c_{\text{out}}F_\theta(c_{\text{in}}x)$, where $F_\theta$ is the network and the three factors depend on the noise level. At low noise $c_{\text{skip}}$ is close to 1: the picture is almost correct, and the network adds a small correction. At high noise it is close to 0, and the network draws the picture itself. In both cases the network's input and its target have variance one.

### Laboratory: check the formulas of this section

The program compares the variance and mean from the square completion with the closed formulas. It also checks the velocity conversion with $x_0=2$ and $\epsilon=-1$, and that dividing by the drawing probability gives back the wanted sum.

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

## Conditioning and guidance

A model that draws *some* image is not very useful. We want an image of a red bicycle in the snow.

**How the condition enters the network.** A class label is turned into a vector and added to the time vector. A text is read by a text encoder, and the image positions look at the text tokens through cross-attention (Chapter 16), or text and image tokens are put into one sequence with joint attention. An input image, for example the photo to be edited, is usually stuck to the noisy image as additional channels. For control by edges, depth or body pose, *ControlNet* keeps the trained model frozen and trains a copy of its encoder that reads the control image. The copy is connected through layers that start with all weights zero. So at the beginning nothing changes, and the trained model cannot be damaged.

**Conditioning alone is too weak.** The network learns to follow the text only on average, and the images are often vague. Guidance makes the condition stronger.

**Classifier guidance** starts from Bayes' rule, $p(x\mid c)\propto p(x)\thinspace p(c\mid x)$. Take the logarithm and the gradient:

```math
\nabla_x\log p_t(x\mid c)=\nabla_x\log p_t(x)+\nabla_x\log p_t(c\mid x).
```

The first term is the model without a condition. The second is the gradient of a classifier: "how must I change the image so that it looks more like class $c$?" We may multiply this second term by a number $w$ larger than 1 (Dhariwal and Nichol, 2021). The disadvantage is that we need an additional classifier that works on noisy images.

**Classifier-free guidance** (Ho and Salimans, 2022) needs no classifier. Solve the equation above for the classifier term: it is the score with condition minus the score without. So we train *one* network for both cases. For 10 to 20% of the training examples we replace the text by an empty token $\varnothing$. In sampling we call the network twice and extrapolate:

```math
\tilde\epsilon=\epsilon_\theta(x_t,\varnothing)+w\big(\epsilon_\theta(x_t,c)-\epsilon_\theta(x_t,\varnothing)\big).
```

*By hand.* For one pixel let the prediction be 0.2 without the text and 0.5 with it, and let $w=3$. The result is $0.2+3\cdot0.3=1.1$. This is far beyond the prediction with the text. With $w=0$ the text is ignored. With $w=1$ we get the plain conditional model. With $w>1$ we exaggerate the difference that the text makes.

**Beware of two conventions.** The original paper writes $(1+w)\epsilon_\theta(x_t,c)-w\epsilon_\theta(x_t,\varnothing)$. There $w=0$ is the plain conditional model, and its $w$ is ours minus one. Ask which one is meant before you compare guidance values.

**What it costs.** The images follow the text better and look cleaner. But they become less varied, and with a high $w$ the colours are too strong and errors appear. It also doubles the cost of each step, because there are two predictions. (They can be put into one batch, but the work is still double. A distilled model can learn to give the guided result in one call.) At a noise level of zero, the guided score belongs to the density $p(x)\thinspace p(c\mid x)^w$. It is often said that guided sampling draws from this density. This is not true, and we show why in the theory part.

## Latent diffusion and practical systems

**The problem.** An image of 512 times 512 pixels with three colours has 786,432 numbers. Every step of the sampler works on all of them, although most of them describe fine texture.

**The idea** (Rombach and colleagues, 2022). First train an *autoencoder*: an encoder that makes the image small and a decoder that restores it. It is trained with a loss on pixels, a perceptual loss, an adversarial loss that keeps the texture sharp, and a small penalty that keeps the compressed numbers in a reasonable range. The compressed image is called the *latent*. With a factor of 8 in height and width and 4 channels, it has $64\cdot64\cdot4=16{,}384$ numbers, 48 times fewer. Then train the diffusion model on latents. To generate, run the diffusion model in the small space, and use the decoder once at the end. The system has three parts: a text encoder, a denoiser for latents, and a decoder. Stable Diffusion is the well-known example. For video, the latent also has a time axis.

The compression is also a limit. What the autoencoder loses, the diffusion model cannot bring back. Small text and small faces are typical victims. So first encode and decode real images, without any diffusion. If the text is already broken there, a better denoiser will not help.

**What makes a good latent space?** This question has become active again. More channels give better reconstructions, but the latents are harder to generate. *REPA* (Yu and colleagues, 2024) pushes the inner features of the denoiser towards those of a pretrained image encoder such as DINOv2. The authors report more than 17.5 times faster training for their transformer model. *Representation autoencoders* (Zheng and colleagues, 2025) go further. They replace the usual encoder by such a pretrained encoder and train only a decoder. The other direction also exists. *JiT* (Li and He, 2025) uses no latent at all. A plain transformer works on large pixel patches and predicts the clean image. The argument is that clean images lie in a thin part of the space, while noise fills the whole space, so a network with limited width can represent the clean image more easily. This shows again that the choice of the predicted quantity matters in practice.

**Training.** One training step looks at one noise level per image, so it costs one forward and one backward pass, like a classifier. For sampling one uses an *exponential moving average* of the weights: after each update, 99.99% of the old average plus 0.01% of the new weights. The raw weights jump around, and the average is calmer. Low precision needs care at the extreme noise levels, where we divide by small numbers.

**Inference.** The cost is the number of network calls times one pass over the whole latent, plus the decoder. In each call, all positions are computed at once. This is a large parallel calculation that uses a GPU well, and it is limited by computing speed, not by memory speed as in text generation (Chapter 44). The noisy input changes in every step. So there is no exact counterpart of the key-value cache of language models. Only the text part can be computed once and used again. Some systems reuse inner features of the previous step because they change slowly, but this is an approximation.

**Finding errors.** Blurry images suggest too few steps, a weak solver or too little guidance. Too strong colours and contrast suggest too much guidance. A shift in brightness suggests that the schedule does not end in pure noise. Good training loss but bad samples suggest an error in the sampler: compare with very many small steps before you train again.

**Likelihood.** Diffusion models can also give a likelihood, by the bound or by the ODE, and the values are competitive. But the weights that are best for likelihood are not the weights that give the nicest images.

## Flow matching

Now we start again with a simpler question. We have a cloud of noise points and a cloud of data points. How should the points move so that the first cloud becomes the second? In this section time 0 is noise and time 1 is data, so $x_0$ is a *noise* vector and $x_1$ a *data* point.

### A velocity for every place and time

A velocity field $u_t(x)$ is an arrow at every place $x$ and time $t$. A point follows the arrows: $\dot x=u_t(x)$, where the dot means the derivative in time. If all points of a cloud follow the arrows, the cloud changes, and its density $p_t$ obeys the continuity equation from the last section:

```math
\frac{\partial p_t}{\partial t}+\nabla\cdot(p_tu_t)=0.
```

If this equation holds and the field is regular enough, we say that $u_t$ *generates* the path of densities $p_t$. So we only have to learn a field whose path starts at noise and ends at data. But where do we get training targets? Nobody gives us the arrows.

### Conditional flow matching: learn from straight lines

The idea (Lipman and colleagues, Liu and colleagues, Albergo and Vanden-Eijnden, all published in 2023) is to build the targets from pairs. Draw a noise point $x_0$ and a data point $x_1$, and connect them with a straight line:

```math
x_t=(1-t)\thinspace x_0+t\thinspace x_1,\qquad\text{velocity}=\frac{dx_t}{dt}=x_1-x_0 .
```

*By hand.* Noise $x_0=-1$, data $x_1=3$, time $t=0.25$. The point is at $0.75\cdot(-1)+0.25\cdot3=0$, and the velocity is $4$. If we follow it for the remaining time 0.75, we arrive at $0+0.75\cdot4=3$.

The training loss is a plain regression on this velocity:

```math
\mathcal L_{\text{CFM}}=\mathbb E_{t,x_0,x_1}\big\Vert v_\theta\big((1-t)x_0+tx_1,\ t\big)-(x_1-x_0)\big\Vert^2,\qquad t\text{ uniform in }[0,1].
```

Draw noise, data and a time. Mix. Predict the velocity. Reduce the squared error. This is as simple as diffusion training.

### Why does this work, if the lines cross?

Many lines go through the same place. Suppose that at time one half a point at $x=0$ can belong to the pair $(-1,+1)$, with velocity $+2$, or to the pair $(+1,-1)$, with velocity $-2$. The network sees only $x=0$ and $t=0.5$. It cannot know which pair is meant. With a squared error it learns the average, here 0. In general,

```math
v^{\ast}(x,t)=\mathbb E[X_1-X_0\mid X_t=x].
```

Is a field of averages still correct? Yes. This is the main theorem of flow matching, and the proof is short. Take any smooth function $\varphi$ that is zero far away. We use it like a measuring instrument: we follow its average over the cloud. By the chain rule,

```math
\frac{d}{dt}\mathbb E[\varphi(X_t)]=\mathbb E\big[\nabla\varphi(X_t)^\top(X_1-X_0)\big].
```

Now split the average on the right. First average over all pairs that go through the same place $x$, then over all places. The first average turns $X_1-X_0$ into $v^{\ast}(x,t)$, because $\nabla\varphi(X_t)$ is a fixed vector when the place is fixed:

```math
\frac{d}{dt}\int\varphi(x)p_t(x)dx=\int\nabla\varphi(x)^\top v^{\ast}(x,t)\thinspace p_t(x)dx=-\int\varphi(x)\thinspace\nabla\cdot\big(p_tv^{\ast}\big)dx .
```

The last step is integration by parts. This holds for *every* measuring function $\varphi$. So the two densities must agree: $\partial_tp_t=-\nabla\cdot(p_tv^{\ast})$. This is the continuity equation. The field of averages moves the cloud correctly. $\square$

Note what we did *not* show. A single point does not follow its training line. At a crossing the learned paths do not cross; the points turn away from each other. Only the cloud as a whole is right.

**The loss does not go to zero.** Even the perfect network has an error at crossings: it says 0, and the targets are $+2$ and $-2$, so the squared error there is 4. The loss of the conditional problem and the loss against the true average field differ by a constant that does not depend on the weights. So their gradients are equal. A loss that stays at a value above zero is normal. To judge the model, look at samples.

**Generation.** Start at a noise point and follow the learned arrows from time 0 to 1. The simplest solver is Euler: $x\leftarrow x+h\thinspace v_\theta(x,t)$ with step size $h$.

**One step is not enough**, although the training lines are straight. If noise and data are paired independently, the point at time 0 is pure noise and tells nothing about the data. The best velocity is $v^{\ast}(x_0,0)=\mathbb E[X_1]-x_0$. One full step lands at $x_0+v^{\ast}=\mathbb E[X_1]$, the average of all data. If the data are the values 1 and 3, every point lands at 2. The paths must bend later, when it becomes clear which data point is near.

### How flow matching and diffusion are related

Both mix data and noise: $x_t=\alpha_tx_1+\sigma_tx_0$, with Gaussian noise $x_0$. The velocity of such a path is $\dot\alpha_tx_1+\dot\sigma_tx_0$. For the straight path $\alpha_t=t$ and $\sigma_t=1-t$. For the diffusion path the two factors lie on a circle, $\alpha^2+\sigma^2=1$. If the noise is Gaussian, the probability-flow ODE of diffusion *is* a flow-matching model with another choice of $\alpha_t$ and $\sigma_t$, and with time running in the other direction. A trained model can even be converted from one path to the other, by scaling the input and changing the time.

So what is really different? First, the path and the weights are chosen more freely, and the training needs no theory of random processes. Second, the start need not be Gaussian noise. It can be a low-resolution image or a measurement. Third, the straight path trains and samples well in practice. Stable Diffusion 3 and many later image and video models use it, often under the name *rectified flow*. An answer such as "flow matching has straight paths and diffusion has curved ones" is not enough: only the training lines are straight.

### Straighter paths: couplings and reflow

If noise and data are paired at random, many lines cross, the learned paths bend, and the solver needs many steps. Two ideas reduce the crossings.

**Pair better.** *Optimal transport* chooses the pairs so that the total squared distance is as small as possible. In one dimension this is easy: sort both sets, and join the smallest with the smallest. Lines of this kind do not cross. For millions of images the exact solution is too expensive, so one solves the problem inside each training batch (*minibatch optimal transport*). This is only approximate, and the distance between pixels says little about the meaning of images. The gain is clearest in few dimensions. There is also a trap with conditions. If you pair within a batch and ignore the text, the noise that belongs to a text is no longer distributed like the noise used for sampling.

**Reflow** (Liu, Gong and Liu, 2023). Train a flow. Start from many noise points, follow the flow, and store each start with its end. Then train a second flow on these pairs. The paths of an ODE never cross, because each place has only one arrow. The new pairs are therefore better sorted, and the lines between them cross less. If the paths were perfectly straight with constant speed, one step would be exact. The error of an Euler step is proportional to the acceleration of the path, and this is zero for constant velocity. In practice the errors of the first model enter the pairs, so reflow is combined with distillation.

### Practical points

Middle times are usually drawn more often, for example with the logit-normal choice. Guidance works as before, with velocities in place of noises. A solver with a fixed number of steps has a predictable cost. A solver that adapts its steps makes batches harder, because every sample needs a different number. Flow matching is used for images and video, for speech, for molecules and proteins, and for robot actions (Chapter 94). A short program from scratch is in Chapter 150, and training with rewards is in Chapter 152.

## Few-step generation: one to eight network calls

A diffusion model may need 50 network calls for one image. With guidance that is 100. For a video, or for a robot that must react, this is too slow. This part explains how people get down to a few calls, or to one. The methods differ in *what the fast model is asked to learn*. There are three answers: copy the teacher's path, learn the jump along the path, or match only the final distribution.

### Progressive distillation: two steps become one

Take a trained model, the *teacher*, with a deterministic sampler such as DDIM. Its start point fixes its end point. We train a *student* whose one step does the work of two teacher steps (Salimans and Ho, 2022).

*By hand.* Suppose the noise level goes from 4 to 2 to 1. We use the DDIM step for data plus noise, $x'=\frac{\sigma'}{\sigma}x+\big(1-\frac{\sigma'}{\sigma}\big)\hat x_0$. The teacher starts at $x=8$ and guesses $\hat x_0=2$. So $x'=\frac12\cdot8+\frac12\cdot2=5$. There it guesses $\hat x_0=3$, and $x''=\frac12\cdot5+\frac12\cdot3=4$. The student must go from 8 to 4 in one step, from level 4 to level 1. Its guess $g$ must satisfy $\frac14\cdot8+\frac34g=4$. So $g=8/3\approx2.67$. This number is the student's training target. It is a fixed function of the input, so the training is ordinary regression.

When the student is good, it becomes the next teacher. Every round halves the number of steps. From 1,024 steps to 4 steps we need $\log_2(1024/4)=8$ rounds. Errors of one round enter the next. The guidance weight is also baked in: a student of a teacher with $w=5$ knows only $w=5$, unless it receives $w$ as an extra input.

### Consistency models: jump to the end of the path

The probability-flow ODE gives every noisy point one path and one end. A *consistency function* $f(x_t,t)$ answers directly: where does this path end? All points on the same path have the same end. So

```math
f(x_t,t)=f(x_s,s)\quad\text{for all points on one path},\qquad f(x,\varepsilon)=x .
```

Here $\varepsilon$ is the smallest noise level, almost zero. The second equation is the *boundary condition*: at the end of the path we are already there. Without it, a network that always answers 0 would satisfy the first equation perfectly.

**An example that we can solve completely.** The data are one number with distribution $\mathcal N(0,\sigma_d^2)$. We add noise of standard deviation $t$. The noisy number then has variance $\sigma_d^2+t^2$, and its score is $-x/(\sigma_d^2+t^2)$. For this noising process the probability-flow ODE is $dx/dt=-t\cdot\text{score}$, so

```math
\frac{dx}{dt}=\frac{t\thinspace x}{\sigma_d^2+t^2}.
```

Divide by $x$. The left side becomes the derivative of $\log x$, and the right side is the derivative of $\frac12\log(\sigma_d^2+t^2)$. So $x_t=c\sqrt{\sigma_d^2+t^2}$ with a constant $c$ for each path. In words: every point keeps its place relative to the width of the cloud. Going to $t=0$ gives

```math
f(x_t,t)=x_t\frac{\sigma_d}{\sqrt{\sigma_d^2+t^2}}.
```

With $\sigma_d=3$ and $t=4$ the width of the cloud is $\sqrt{9+16}=5$. A point at $x_t=10$ ends at $10\cdot3/5=6$.

**How the boundary condition is built in.** The network output $F_\theta$ is used as $f_\theta(x,t)=c_{\text{skip}}(t)x+c_{\text{out}}(t)F_\theta(x,t)$. The two factors are chosen so that $c_{\text{skip}}(\varepsilon)=1$ and $c_{\text{out}}(\varepsilon)=0$. Then $f_\theta(x,\varepsilon)=x$ holds whatever the network says.

**Training.** Take two neighbouring noise levels on one path, and make the two answers agree. The answer at the lower noise serves as the target. No gradient flows through it, and it may come from a slowly moving average of the weights. How do we find two points on the same path? In *consistency distillation* a pretrained diffusion model makes one solver step from the first point to the second. In *consistency training* there is no teacher. We take one data point and one noise vector and use them at both levels, $x_0+tz$ and $x_0+sz$. For one pair this is not the same path. On average, and for very small gaps between the levels, it gives the right training signal.

Why does the knowledge travel from the end of the path to its beginning? Near $\varepsilon$ the boundary condition gives correct answers. The next level copies them, then the next. An early mistake is copied too. This makes the training delicate, and most later work is about making it stable.

**Several steps.** One call gives an image. For more quality: jump to the end, add noise again up to a middle level, and jump once more. Each round costs one call.

The next program solves the ODE numerically and compares it with the formula.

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

The first check is exact up to the numerical solver. The second uses random samples with a fixed seed. Real data are not Gaussian, and their consistency function is not a simple shrinking. The example only shows what the condition means.

### Flow maps and MeanFlow: learn the average velocity

A flow model knows the velocity *now*. For one big jump we need the *average* velocity over the whole trip. If you drive at 30 km/h for one hour and at 90 km/h for the next, the average is 60 km/h, and one multiplication gives the distance: $2\cdot60=120$ km. The speed at the start would give 60 km, which is wrong.

In this part $z_t=(1-t)x+t\epsilon$, so $t=0$ is data and $t=1$ is noise. Let $v(z,t)$ be the velocity field. The *average velocity* on the path between times $r$ and $t$ is

```math
u(z_t,r,t)=\frac{1}{t-r}\int_r^tv(z_\tau,\tau)\thinspace d\tau .
```

The jump from $t$ to $r$ is then exact: $z_r=z_t-(t-r)\thinspace u(z_t,r,t)$. A function that makes such jumps between any two times is called a *flow map*. One jump from noise to data is $x=\epsilon-u(\epsilon,0,1)$.

How can we train $u$ without computing the integral? Multiply by $t-r$, so that $(t-r)u=\int_r^tv\thinspace d\tau$. Now differentiate with respect to $t$ and follow the path while doing so. On the left we use the product rule. On the right the derivative of an integral with respect to its upper end is the integrand:

```math
u+(t-r)\frac{du}{dt}=v\qquad\Longrightarrow\qquad u(z_t,r,t)=v(z_t,t)-(t-r)\frac{du}{dt}.
```

This is the *MeanFlow identity* (Geng et al., 2025). It contains no integral. The symbol $du/dt$ means the total change along the path. The point moves with velocity $v$ while the time also changes, so $\frac{du}{dt}=\nabla_zu\cdot v+\partial_tu$. Automatic differentiation computes this in one forward pass, a *Jacobian–vector product*. For $v$ we use the simple target $\epsilon-x$ of the training pair, as in flow matching. The right side, with its gradient stopped, is the regression target for $u_\theta$. No teacher is needed.

*By hand.* Let the data be $\mathcal N(0,s^2)$ with $s=0.7$. As before, every path keeps its place relative to the width of the cloud. The width is 1 at $t=1$ and $s$ at $t=0$. So a noise value $\epsilon=2$ ends at $1.4$. The average velocity is $2-1.4=0.6$, and $2-0.6=1.4$. The velocity at the start is different: noise and data are independent there, the data mean is 0, so $v(2,1)=2-0=2$. One Euler step with it lands at $2-2=0$, the data mean. This happens for *every* noise value.

The authors report an FID of 3.43 on ImageNet at $256\times256$ with one call. FID is a distance between generated and real images; smaller is better (Chapter 22). The follow-up work [*Improved Mean Flows*](https://arxiv.org/abs/2512.02012) found a weakness: the target contains the network itself, so the network chases a moving target. The authors solve the identity for $v$. The network's combination $u_\theta+(t-r)\frac{du_\theta}{dt}$, with a stopped gradient in the second part, is now compared with the fixed target $\epsilon-x$. They also give the guidance weight to the network as an input, so it can be changed after training. They report 1.72 with one call.

**The family.** Many names, one object. A consistency model learns only jumps to the end. A *shortcut model* (Frans et al., 2024) learns jumps of several sizes and asks that one jump of size $2d$ equals two jumps of size $d$. Continuous-time consistency models let the gap between neighbouring levels go to zero and need special care for stability (Lu and Song, 2024, report 1.88 in two steps at $512\times512$). Boffi and co-authors show that all these conditions describe the same flow map, and that each distillation method has a version without a teacher. *Inductive moment matching* (Zhou et al., 2025) compares whole groups of samples instead of single ones and reports 1.99 with 8 steps at $256\times256$. All numbers are those of the authors. They come from different networks and sizes, so they do not form a ranking.

The next program checks the identities on Gaussian data. Both sides of the MeanFlow identity give 0.34389644, and one jump agrees with two half jumps. One-step samples have standard deviation 0.7001 instead of 0.7. The single Euler step gives the data mean, also for a mixture with mean 0.45.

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

### Distribution matching: only the final crowd must be right

The methods above copy paths. But nobody needs the path. It is enough that the *distribution* of the outputs is right. *Distribution-matching distillation* (DMD; Yin et al., 2024) trains a generator $x=G_\theta(z)$ that makes an image from noise $z$ in one call. Let $p_\theta$ be the distribution of its outputs. We want to reduce

```math
\mathrm{KL}(p_\theta\Vert p_{\text{data}})=\mathbb E_z\big[\log p_\theta(G_\theta(z))-\log p_{\text{data}}(G_\theta(z))\big].
```

The derivative with respect to $\theta$ has two parts, because $\theta$ appears in two places. It moves the sample, and it changes the function $\log p_\theta$ itself. The second part is zero on average:

```math
\mathbb E_{p_\theta}[\partial_\theta\log p_\theta]=\int p_\theta\frac{\partial_\theta p_\theta}{p_\theta}dx=\partial_\theta\int p_\theta\thinspace dx=\partial_\theta1=0 .
```

The first part stays. By the chain rule,

```math
\nabla_\theta\mathrm{KL}=\mathbb E_z\Big[\big(\nabla_x\log p_\theta(x)-\nabla_x\log p_{\text{data}}(x)\big)^\top\partial_\theta G_\theta(z)\Big].
```

This is a difference of two scores. Gradient *descent* moves a sample along the data score, towards places with many real images. It also moves it against its own score, away from places where the generator already puts too many samples. *By hand:* the generator makes $\mathcal N(2,1)$ and the data are $\mathcal N(0,1)$. At $x=3$ the generator's score is $-(3-2)=-1$ and the data score is $-3$. The difference is $+2$. Descent moves the sample to the left. At every $x$ the difference is $+2$, so the whole crowd moves towards 0. When the two are equal, the difference is zero and the training rests.

Where do the scores come from? The data score comes from the pretrained diffusion model. The generator's score is unknown, so a second diffusion model is trained all the time on the generator's own outputs. Clean images lie on a thin set, where the score is not defined. So both scores are evaluated after adding noise to the generated image. The first version added a regression loss on stored teacher pairs, to keep all modes alive. DMD2 replaced it by a GAN loss, and the second model is updated more often than the generator.

**Adversarial distillation** adds a *discriminator*, a network that tries to tell generated images from real ones, as in a GAN (Chapter 23). The images are sharp even after one step.

**The price is diversity.** The KL above is large where the generator puts images that the data do not have. It hardly punishes the generator for *leaving out* some kinds of images. Adversarial losses have a similar tendency. So a one-step model can look excellent image by image and still show the same face again and again. Report a diversity measure, for example recall, or many samples for one prompt. FID alone, or the alignment with the text alone, does not show the problem.

### Drifting models: train the distribution to move

A proposal of 2026, [*drifting models*](https://arxiv.org/html/2602.04770), turns the picture around. In diffusion, a sample moves during *generation*. Here samples move during *training*, and generation is one call.

Take a batch of generated points and a batch of real points. Every generated point is pulled towards real points nearby and pushed away from other generated points nearby. "Nearby" is measured by a kernel $k(x,y)=e^{-\Vert x-y\Vert/\tau}$, which is 1 at distance 0 and falls with the distance. The *drift* $V$ is the difference of the two weighted averages. The training asks the generator to produce, for the same noise, the moved point: the loss is $\Vert f_\theta(\epsilon)-\mathrm{sg}(f_\theta(\epsilon)+V)\Vert^2$. Here $\mathrm{sg}$ means "treat as a constant".

If the generated distribution equals the data distribution, pull and push cancel and $V=0$. The authors say openly that the reverse is not proven in general: $V=0$ does not automatically mean that the distributions are equal. Distances between raw pixels are nearly useless, so on ImageNet the drift is computed in the features of a pretrained encoder. They report an FID of 1.54 in latent space with one call. The result is recent, and we have not found independent long-term experience with it. In an interview, describe it as a promising direction, not as the new standard.

### A worked question: make a video model ten times faster

*The model needs 50 steps with guidance, so 100 calls. The product needs at most 10. What do you do?*

Start with what costs no training. A better solver and noise grid may reach 20 steps, so 40 calls. Applying guidance only at middle noise levels saves some more. This is a factor of about 2.5 to 3, not 10.

Then *guidance distillation*: the student receives $w$ as an input and learns the guided output in one call. Now 20 steps cost 20 calls. Then distil to 4 to 8 steps with a progressive or consistency method. This reaches the target. Only if the target were one or two calls would I use distribution matching or an adversarial loss, because there the risk for diversity is larger and the training is less stable.

What can go wrong? Single frames can look good while objects flicker or motion becomes smaller. Rare prompts can fall back to typical ones. Safety filters that were tuned on the teacher must be tested again. So I keep the teacher as a reference and compare for the same prompts: quality per frame, consistency over time, amount of motion, diversity over several seeds, and human preference. And I measure the real time, not only the calls. The text encoder and the video decoder do not get faster, and after distillation they can take most of the time.

## Beyond Gaussian noise on continuous data

Until now we added Gaussian noise to numbers. But a word is not a number. You cannot take "cat" and add 0.3. This part covers four relatives of diffusion: masks for text, paths between any two distributions, modern autoregressive image models, and a sampler for objects with a reward.

### Masked diffusion for text

**Destroying a sentence.** The noise is a special token, the *mask*. At time $t$ each token is replaced by the mask with probability $1-\alpha_t$, independently of the others. At time 0 nothing is masked, $\alpha_0=1$. At time 1 everything is masked, $\alpha_1=0$. The simplest schedule is $\alpha_t=1-t$, so $t$ is just the share of masked tokens. This is one case of the discrete diffusion of Austin et al. (D3PM, 2021).

**Repairing it.** A visible token is always correct, so we copy it. The network only has to guess the masked ones. It sees *all* visible tokens, left and right. The training looks like BERT (Chapter 25): mask some tokens and predict them with cross-entropy. Two things are new. The share of masked tokens varies from 0 to 1, and a weight makes the sum a bound on the likelihood (Sahoo et al., 2024; Shi et al., 2024):

```math
-\log p_\theta(x_0)\le\int_0^1\frac{-\alpha_t'}{1-\alpha_t}\thinspace\mathbb{E}\Big[\sum_{i\text{ masked}}-\log p_\theta\big(x_0^i\mid\text{visible tokens}\big)\Big]dt .
```

The prime means the derivative in time. For $\alpha_t=1-t$ the weight is $1/t$. The reason for this weight: at small $t$ only few tokens are masked, about $tn$ of $n$. The weight $1/t$ makes up for that.

**What the bound means.** Think of the deck of all possible orders in which $n$ tokens can be revealed. For each order there is an autoregressive model: predict the first token, then the second given the first, and so on. The bound is the *average log-loss over all orders*. Question Q10 below gives the proof. If the network knows every conditional probability exactly, each order gives the same total, by the chain rule of probability. Then the bound is equal to the true $-\log p$. In the program below, for a random distribution over three tokens, the integral gives 2.882912 nats, and the entropy is also 2.882912.

*By hand.* Two tokens are always equal: "AA" or "BB", each with probability one half. The first revealed token costs $\log2$, the second costs 0 because it is known. Total $\log 2=0.693$, in both orders. This is the entropy of a fair coin.

**Does the network need the time as input?** No. It can count the masks.

**Sampling, and the main weakness.** Start with only masks. In every step, reveal some tokens. If you reveal several at once, each is drawn *without knowing the others*. In our example both tokens are "A" or "B" with probability one half each. Revealed together they differ half of the time: "AB" and "BA" appear, although they are impossible. Revealed one after the other they are always equal. This is the central trade-off: fewer steps are faster but ignore dependencies between tokens that are revealed together. Helpful tricks: reveal the tokens first about which the model is most certain, and allow uncertain tokens to be masked again.

**Another view: ratios.** SEDD (Lou, Meng and Ermon, 2024) learns ratios $p_t(y)/p_t(x)$ between a sentence and its neighbours, which differ in one token. The score $\nabla\log p$ also tells how the probability changes when you move a little. In a space without small moves, ratios take this role.

### Diffusion language models in practice

LLaDA (Nie et al., 2025) trained a masked diffusion model with 8 billion parameters from scratch. The authors report results comparable to LLaMA3 8B for learning from examples in the prompt. They also report that it completes poems backwards better than GPT-4o. This fits: a model trained on all orders has no preferred direction.

Why do most products still use autoregressive models? Three reasons. First, the *KV cache*. An autoregressive model computes each earlier token once and keeps the result (Chapter 44). In a diffusion model every token sees every other one. When a token is revealed, all intermediate results change. Second, the length must be fixed in advance. Third, the training is less efficient: the model must learn all conditionals, not only those from left to right.

**Block diffusion** ([Arriola et al., 2025](https://arxiv.org/abs/2503.09573)) is the compromise. Divide the text into blocks, for example of 16 tokens. The *blocks* are generated from left to right. Inside a block, masked diffusion works in parallel. Finished blocks never change, so their results can be cached. The length is flexible again. With block length 1 it is an ordinary autoregressive model. With one single block it is full diffusion.

*By hand.* We want 256 tokens. Autoregressive: 256 calls in sequence. Blocks of 16 with 4 steps each: 16 blocks times 4 steps, 64 calls. That is a quarter of the calls. Each call processes 16 positions instead of one. On a graphics processor with few parallel requests this costs almost the same, because reading the weights from memory takes most of the time. With many parallel requests the arithmetic itself becomes the limit, and the advantage shrinks. So always ask: at which batch size was the speed measured?

**Diffusion as a drafter.** Another combination is speculative decoding. The diffusion mode proposes several tokens at once, and the autoregressive mode checks them. [Nemotron-Labs-Diffusion](https://arxiv.org/abs/2607.05722) (2026) puts both modes, and the combination, into one model. Its authors report that the 8B version produces six times more tokens per call than Qwen3-8B at comparable accuracy. If the check uses the exact acceptance rule (Chapter 44), the output distribution is that of the autoregressive mode, and only the speed depends on the quality of the drafts.

**A good interview answer** to "Will diffusion replace autoregressive language models?" names the condition. The advantage is latency when few requests run in parallel, and natural filling of gaps, for example in code. The disadvantage is caching, high throughput and mature tools. Speeds of more than a thousand tokens per second come from vendors, on their own hardware. Compare at the same quality, the same hardware and the same number of parallel users.

### Paths between any two distributions

**Stochastic interpolants.** Suppose you want to turn a blurred photo into a sharp one. Why start from pure noise, when the blurred photo is already almost right? Albergo and Vanden-Eijnden build a path between any two distributions. Draw a pair $(x_0,x_1)$, for example blurred and sharp, and noise $z$:

```math
x_t=\alpha(t)x_0+\beta(t)x_1+\gamma(t)z .
```

At the start only $x_0$ may be present: $\alpha(0)=1$ and $\beta(0)=\gamma(0)=0$. At the end only $x_1$: $\beta(1)=1$ and $\alpha(1)=\gamma(1)=0$. An example is $\alpha=1-t$, $\beta=t$, $\gamma=\sqrt{t(1-t)}$. The velocity is learned by regression, exactly as in flow matching. The noise in the middle is useful for two reasons. It makes the densities smooth. And it allows several sharp photos for one blurred photo. A purely deterministic path from a fixed start could give only one.

**Schrödinger bridges.** Many random processes lead from the first distribution to the second. The *Schrödinger bridge* is the one that is closest to a chosen simple process, usually Brownian motion, the random walk of a particle in water. If we look only at start and end, we get a well-known problem: *optimal transport with an entropy term*. We look for a table $\pi$, where $\pi_{ij}$ says how much mass goes from point $i$ to point $j$:

```math
\min_\pi\sum_{ij}C_{ij}\pi_{ij}-\varepsilon H(\pi),\qquad C_{ij}=\tfrac12\Vert x_i-y_j\Vert^2 .
```

The first term wants short trips. The entropy $H$ wants to spread the mass. The number $\varepsilon$ decides who wins. The rows and columns of $\pi$ must have the given sums.

**Sinkhorn's algorithm.** The solution always has the form $\pi_{ij}=u_iK_{ij}v_j$ with $K_{ij}=e^{-C_{ij}/\varepsilon}$. The algorithm is simple. Scale the rows so that the row sums are right. Now the column sums are wrong; scale the columns. Repeat.

*By hand.* Two points on each side, at 0 and at $\sqrt2$, each with mass one half. Staying costs 0, crossing costs $\frac12\cdot2=1$. With $\varepsilon=1$ the table $K$ has 1 on the diagonal and $e^{-1}=0.368$ beside it. Each row has the sum 1.368 and must have 0.5. So the diagonal gets $0.5/1.368=0.3655$, and the other entries get 0.1345. The columns are right too, by symmetry. So $0.731$ of the mass stays. With $\varepsilon=0.1$ it is 0.99995.

For small $\varepsilon$ the numbers $e^{-C/\varepsilon}$ become zero in the computer and the algorithm divides zero by zero. The cure is to compute with logarithms. In the program below six points are matched. The share of mass on the cheapest matching is 0.28 for $\varepsilon=1$, 0.53 for 0.1 and 1.00 for 0.002. The simple version already returns "not a number" at $\varepsilon=0.01$.

**The link to diffusion.** A diffusion model is a bridge from data to noise with a *fixed* outward process. The Schrödinger bridge optimizes this process as well. The diffusion Schrödinger bridge (De Bortoli et al., 2021) learns it by alternating: fit the backward process, then the forward one, and so on. That is Sinkhorn with neural networks.

### Autoregressive image generation after diffusion

Early autoregressive image models generated token by token, row by row. A picture has no natural reading order, and one call per token is slow. Two designs changed this.

**Next scale instead of next token.** VAR (Tian et al., 2024) works like a painter: first a rough sketch, then more and more detail. The image is a stack of token maps with sides 1, 2, 3, 4, 5, 6, 8, 10, 13 and 16. Each step produces one whole map, given all coarser ones. These are $1+4+9+16+25+36+64+100+169+256=680$ tokens, but only 10 calls. The tokens *inside* a map are drawn in parallel. This has the weakness we met with masks; here the coarser maps already fix most of the dependencies. The authors report an ImageNet FID of 1.80 at $256\times256$. The paper received a best paper award at NeurIPS 2024.

**Continuous tokens.** Turning image patches into a finite vocabulary loses detail. MAR (Li et al., 2024) keeps continuous tokens. The transformer produces a vector for the next position, and a *small* diffusion model turns this vector into the token. So the large network decides what belongs there, and the small one draws a sample.

The lesson for an interview: "autoregressive or diffusion?" mixes several questions. In which order are the parts generated? Are the tokens discrete or continuous? How is one part sampled? The answers can be combined freely.

### GFlowNets: sample in proportion to a reward

A chemist wants 100 *different* molecules that are probably good. An optimizer gives the single best one, many times. What we want is a sampler: a molecule with twice the reward should appear twice as often. So $p(x)=R(x)/Z$, where $Z=\sum_xR(x)$ is the sum of all rewards. There are far too many molecules to compute $Z$ directly.

A *GFlowNet* (Bengio et al., 2021) builds the object step by step, for example atom by atom. The *forward policy* $P_F(s'\mid s)$ gives the probability of the next step.

*By hand.* Three objects with rewards 1, 3 and 4. So $Z=8$. In the first step we choose left or right. Left leads to a second choice between the first two objects, right leads to the third. Imagine water. Eight litres enter at the top, and one, three and four litres must come out at the bottom. Then $1+3=4$ litres go left and 4 go right, so left has probability $4/8=0.5$. On the left, the first object gets $1/4$ and the second $3/4$. Check: $0.5\cdot0.75=0.375=3/8$. This picture gives the method its name: a *flow* network.

**Trajectory balance.** The network does not know how much water to send. It learns this from a condition. For a tree, every path must satisfy $Z\cdot\prod P_F=R(x)$: total water times all shares is the water at the end. In general one molecule can be built in several orders, so several paths lead to the same object. We must not count it several times. A *backward policy* $P_B(s\mid s')$ divides the object's water among its possible predecessors, so its shares add up to 1. The loss (Malkin et al., 2022) is the squared difference of the logarithms, with $\log Z$ as an extra learned number:

```math
\mathcal{L}(\tau)=\Big(\log Z+\sum_j\log P_F(s_{j+1}\mid s_j)-\log R(x)-\sum_j\log P_B(s_j\mid s_{j+1})\Big)^2 .
```

If it is zero for every path $\tau$, then $Z\prod P_F=R(x)\prod P_B$. Add this over all paths that end in $x$. On the left we get $Z$ times the probability of generating $x$. On the right the backward shares add up to 1, and $R(x)$ stays. So the probability of $x$ is $R(x)/Z$. $\square$

The paths for training may come from anywhere, for example from old good molecules. That is a difference from simple policy gradients. There is a close relation to reinforcement learning with an entropy bonus (Chapter 30). On a tree both give the same sampler, if the reward there is $\log R$. When several paths lead to one object, the entropy method would prefer objects with many paths, unless the reward is corrected by $P_B$.

In the program below a GFlowNet learns to sample the eight binary strings of length three. The probabilities agree with $R/Z$ to three decimals, and the learned $\log Z$ is 3.178, the correct value.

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

## Theory in depth: likelihood, guarantees, solvers, guidance and memorisation

The earlier parts are enough for most interviews. Research interviews go further, with five questions. What does a loss weight really choose? When is the sampler guaranteed to be close to the data? Why are some solvers better? What does guidance really sample? And why does a model not simply repeat its training images? For each question there is a small experiment on data whose exact score we know. So no training error disturbs the result.

### What a loss weight chooses

Use $z_t=\alpha_tx+\sigma_t\epsilon$ with $\alpha_t^2+\sigma_t^2=1$. The *signal-to-noise ratio* is $\mathrm{SNR}=\alpha_t^2/\sigma_t^2$, and $\lambda=\log\mathrm{SNR}$ is its logarithm. Large $\lambda$ means almost clean, $\lambda=0$ means equal parts, and very negative $\lambda$ means almost pure noise.

**Step 1: one step of the bound.** The likelihood bound contains one KL divergence for each reverse step, from time $t$ to an earlier time $s$. It compares two Gaussians with the same variance. The true one uses the real $x$, the model uses its guess $\hat x$. Kingma et al. (2021) simplified it to

```math
\mathrm{KL}=\tfrac12\big(\mathrm{SNR}(s)-\mathrm{SNR}(t)\big)\Vert x-\hat x\Vert^2 .
```

*By hand.* We check it with the numbers from the first part of this chapter. There a clean value was noised in two steps with $\beta=0.2$. The signal-to-noise ratios were $0.8/0.2=4$ after one step and $0.64/0.36=1.78$ after two. If the guess is wrong by 1, the formula gives $\frac12(4-1.78)=1.11$. Now directly: the posterior of $x_1$ has variance $1/9=0.111$, and $x_0$ enters its mean with the factor $0.894\cdot5/9=0.497$. So a mistake of 1 shifts the mean by 0.497. The KL of two Gaussians with equal variance is the squared shift divided by twice the variance: $0.247/0.222=1.11$. The same number.

**Step 2: infinitely many steps.** Add up all steps. The sum becomes an integral over the SNR. With $\mathrm{SNR}=e^\lambda$ a small piece is $e^\lambda d\lambda$. The error in $x$ and the error in $\epsilon$ belong together: from $z=\alpha x+\sigma\epsilon$ follows $x-\hat x=-(\sigma/\alpha)(\epsilon-\hat\epsilon)$, so $\Vert x-\hat x\Vert^2=e^{-\lambda}\Vert\epsilon-\hat\epsilon\Vert^2$. The two exponentials cancel:

```math
\mathcal L=\tfrac12\thinspace\mathbb E\int_{\lambda_{\min}}^{\lambda_{\max}}\Vert\epsilon-\hat\epsilon(z_\lambda)\Vert^2d\lambda .
```

**The likelihood bound is the noise loss with equal weight for every $\lambda$.** Two consequences follow. First, the shape of the noise schedule does not matter for the *value* of the bound, only its two end points. The schedule only decides how fast we walk along the $\lambda$ axis. It still matters for the *training*, because it decides where the random samples fall, and so how noisy the estimate is. Second, more steps give a better bound. With finitely many steps the error is measured at the noisier end of each piece, where it is larger.

**Step 3: read off the weight of any loss.** Every usual loss has the form $\frac12\mathbb E\int w(\lambda)\Vert\epsilon-\hat\epsilon\Vert^2d\lambda$ (up to a constant factor). The weight $w$ is the product of two things: how often a value of $\lambda$ is drawn, and the factor that turns the target's error into a noise error. Take rectified flow, $z=(1-t)x+t\epsilon$ with uniform $t$. The target is $\epsilon-x$. For a given $z$, the errors satisfy $x-\hat x=-\frac{t}{1-t}(\epsilon-\hat\epsilon)$. So the error of $\epsilon-x$ is $\big(1+\frac{t}{1-t}\big)(\epsilon-\hat\epsilon)=\frac{\epsilon-\hat\epsilon}{1-t}$. The factor is $(1-t)^{-2}$. Next, $\lambda=2\log\frac{1-t}{t}$, so $\lvert d\lambda/dt\rvert=\frac{2}{t(1-t)}$, and the drawing density is $\frac{t(1-t)}{2}$. The product is

```math
w(\lambda)=\frac{t(1-t)}{2}\cdot\frac{1}{(1-t)^2}=\frac12\cdot\frac{t}{1-t}=\tfrac12e^{-\lambda/2}.
```

The other cases follow in the same way (Exercise 24.8):

| Training | Weight $w(\lambda)$ | Always falling? |
| --- | --- | --- |
| Likelihood bound | 1 | constant |
| Noise loss, cosine schedule, uniform $t$ | $1/(2\pi\cosh(\lambda/2))$ | no, largest at 0 |
| Velocity loss, cosine schedule, uniform $t$ | $e^{-\lambda/2}/\pi$ | yes |
| Rectified flow, uniform $t$ | $e^{-\lambda/2}/2$ | yes |
| Rectified flow, logit-normal $t$ | the line above times a bump | no |

Why does "always falling" matter? Kingma and Gao (2023) showed: if $w$ never rises with $\lambda$, the loss is an average of likelihood bounds for data to which some noise was added. So the training is maximum likelihood after all, on noisy copies of the data. The practical meaning of all weights is the same. The likelihood spends much effort on tiny noise that no eye can see. Image models give more weight to the middle, where shapes are decided.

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

The data are Gaussian with variance 4 and the denoiser is exact. Three schedules give the same loss, 5.6931 nats. But the standard deviation of a one-sample estimate is 11.1, 177 and 12.2. The second schedule would need about 250 times as many samples for the same accuracy, since $(177/11.1)^2\approx254$. With 10, 100 and 1,000 steps the bound is 16.59, 6.25 and 5.75. It approaches 5.69 from above.

### When is the sampler close to the data?

Three things can go wrong. We start from a perfect Gaussian instead of the true noisy distribution. The learned score has errors. And the computer takes finite steps. We ask how these errors add up.

For the first two there is a clear answer. Compare two random walks with the *same* random kicks but different drifts. How well can an observer tell which of the two produced a path? *Girsanov's theorem* gives the KL divergence of the paths: at every moment, the squared drift difference divided by twice the noise variance, added up over time. In the reverse process the drift contains $g^2$ times the score, and the noise variance per unit of time is $g^2$. So a score error $e$ gives $\frac{(g^2e)^2}{2g^2}=\frac12g^2e^2$. Together with the start error:

```math
\mathrm{KL}\le\mathrm{KL}(p_T\Vert\pi)+\tfrac12\int_0^Tg(t)^2\thinspace\mathbb E\Vert s_\theta(x,t)-\nabla\log p_t(x)\Vert^2dt .
```

Here $\pi$ is the Gaussian from which we start. The sum on the right is the exact KL for whole paths. We care only about the end point, and forgetting information can never increase a KL divergence (Chapter 3). Hence the sign $\le$ for the final samples.

The integral is a weighted score-matching loss. This is the important message: **a small training loss guarantees good samples**, for the random sampler and up to step errors. *By hand:* a score error of 0.1 everywhere and $\int g^2dt=10$ give at most $\frac12\cdot0.01\cdot10=0.05$ nats.

**How many steps?** Chen et al. (2022) proved that a number of steps that grows only like a polynomial is enough. Benton et al. (2023) showed that about $d/\varepsilon^2$ steps suffice, up to logarithms, for a KL of $\varepsilon^2$ in dimension $d$. The result is for data with a little noise added. Without it, data on a thin surface have no density, and their score grows without limit. For practice these bounds are far too pessimistic: images have hundreds of thousands of dimensions, and 50 steps are enough. The bounds must hold for the worst case.

**Why does this not hold for the ODE?** Without random kicks an observer sees the difference of two paths at once. The KL of paths is infinite, and the argument breaks down. This has a practical side. The noise of the SDE sampler makes the process forget earlier errors. The ODE carries them to the end. Chen et al. (2023) give guarantees for an ODE sampler with additional random correction steps.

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

The experiment uses Gaussian data, so every KL is exact. With the correct score, ten times more steps reduce the KL about a hundred times: for the SDE $2.2\cdot10^{-2}$, $1.3\cdot10^{-4}$ and $1.2\cdot10^{-6}$ at 10, 100 and 1,000 steps. The ODE is better here, with $2.4\cdot10^{-3}$, $3.9\cdot10^{-5}$ and $4.1\cdot10^{-7}$. Now we add a constant error to the score. For 0.05 the SDE has a KL of 0.0029, below the bound 0.0126. For 0.2 it has 0.0459, below 0.2010. The ODE has 0.0353 and 0.5650, about twelve times more. So: with a good score the ODE wins, with a poor score noise helps. This is one example with a very simple error, not a law.

### Why some solvers need fewer steps

Use the form with data plus noise, $x_\sigma=y+\sigma n$. Let $D(x;\sigma)$ be the denoiser, the best guess of $y$. The probability-flow ODE is

```math
\frac{dx}{d\sigma}=\frac{x-D(x;\sigma)}{\sigma}.
```

In words: $x-D$ is the estimated noise part. If $\sigma$ falls by one percent, remove one percent of it.

**DDIM is exact when the guess does not change.** Suppose $D$ is constant during a step. Then the noise part $x-D$ simply shrinks in proportion to $\sigma$:

```math
x_{\sigma'}=D+\frac{\sigma'}{\sigma}(x_\sigma-D).
```

This is the DDIM step. At high noise the best guess hardly changes: it is near the data mean. So large steps are safe there. At low noise, $D$ decides between nearby images, and small steps are needed.

**Better: use a second look.** *DPM-Solver-2* first goes to a middle level, $\sigma_m=\sqrt{\sigma\sigma'}$, evaluates $D$ there, and then makes the full step with this better guess. *Heun's method* makes a trial step to the end, computes the slope there, and uses the mean of both slopes. Both need two calls per step. Their error per step falls much faster when steps get smaller. They are called second-order methods. The difference shows for huge steps. Heun averages slopes, and the slope at the end has $\sigma'$ in the denominator, which is small. So it can overshoot. DPM-Solver treats the shrinking of the noise exactly and stays stable.

**Where to put the steps.** EDM (Karras et al., 2022) spaces the levels evenly in $\sigma^{1/7}$ and not in $\sigma$. *By hand:* go from 80 to 0.002 in three levels. The middle one, evenly in $\sigma$, would be 40. Now with the root: $80^{1/7}=1.870$ and $0.002^{1/7}=0.412$, mean 1.141, and $1.141^7=2.5$. So the middle level is 2.5, and half of the effort goes to low noise.

**Scaling the network's inputs and outputs.** The noisy input has variance $\sigma^2+\sigma_d^2$, where $\sigma_d$ is the data's standard deviation. With $\sigma$ from 0.002 to 80 a raw network would see inputs of very different size. EDM writes $D=c_{\text{skip}}x+c_{\text{out}}F_\theta(c_{\text{in}}x)$ and wants the input and the target of $F_\theta$ to have variance 1 at every level.

The input: $c_{\text{in}}=1/\sqrt{\sigma^2+\sigma_d^2}$. The target of $F_\theta$ is $(y-c_{\text{skip}}x)/c_{\text{out}}$. Insert $x=y+\sigma n$: the numerator is $(1-c_{\text{skip}})y-c_{\text{skip}}\sigma n$, with variance $(1-c_{\text{skip}})^2\sigma_d^2+c_{\text{skip}}^2\sigma^2$. The network's errors are multiplied by $c_{\text{out}}$, so we want it small, and so we choose $c_{\text{skip}}$ to make this variance as small as possible. Setting the derivative to zero gives $-(1-c_{\text{skip}})\sigma_d^2+c_{\text{skip}}\sigma^2=0$, so

```math
c_{\text{skip}}=\frac{\sigma_d^2}{\sigma^2+\sigma_d^2},\qquad c_{\text{out}}=\frac{\sigma\thinspace\sigma_d}{\sqrt{\sigma^2+\sigma_d^2}} .
```

The second formula is the square root of the smallest variance. Look at the extremes. Without noise, $c_{\text{skip}}=1$: copy the input. With much noise, $c_{\text{skip}}\approx0$: ignore the input and let the network predict the clean image. Between them the network predicts a mixture. This is again the idea of the velocity target.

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

The program uses a mixture of two Gaussians with the exact denoiser. With 8, 16 and 32 calls the evenly spaced grid has errors of 1.30, 1.11 and 0.77. The EDM grid has 0.35, 0.16 and 0.070 with the same simple method. *The grid alone gives a factor of about ten at 32 calls.* With 17 and 33 calls Heun reaches 0.21 and 0.033, DPM-Solver-2 0.074 and 0.021. With only 5 calls Heun fails with 5.5, while DPM-Solver-2 has 0.76. The variance of the scaled target is 0.996, 0.998 and 1.003 at three very different noise levels, so it is 1 as planned.

### What guidance really samples

We said that guidance with weight $w$ samples from $p(x)\thinspace p(c\mid x)^w$. That is the usual story, and it is only an intuition. At *one* noise level the guided score does belong to such a tilted density. But the diffusion sampler needs more. The densities at all noise levels must come from *one* clean density by adding noise. They do not.

*By hand.* Take $w=\frac12$ and two clean Gaussians with mean 0 and variances 1 and 4. A product of powers of Gaussians averages the *precisions*, which are the reciprocals of the variances. First tilt, then add noise of variance 1: the precision is $\frac12\cdot1+\frac12\cdot\frac14=0.625$, the variance is 1.6, and with noise 2.6. Now first add noise, then tilt, as the sampler does: the variances are 2 and 5, the precision is $\frac12\cdot\frac12+\frac12\cdot\frac15=0.35$, and the variance is 2.86. The two results differ. ([Bradley and Nakkiran](https://arxiv.org/abs/2408.09000) study what guidance does instead.)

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

The experiment shows two effects with exact scores.

*Guidance overshoots.* Two classes sit at $+1$ and $-1$ with standard deviation 0.6. With $w=7$ the intuition promises a mean of 1.176 and a standard deviation of 0.488. The sampler really gives 2.217 and 0.300. This is the over-saturated look of strong guidance.

*Guidance at high noise removes modes.* Now the wanted class has two groups, at 0.5 and at 2.5, and the other class is at $-1.5$. Without guidance each group gets half of the samples. With $w=4$, 99.8 percent go to the far group. The reason: at high noise a sample has not yet chosen a group, and guidance pushes it away from the other class. If we use guidance only at high noise, $\sigma\ge1$, the result is just as bad. If we use it only at $\sigma\le1$, both groups survive, 49.8 percent near 0.5.

Kynkäänniemi et al. (2024) report the matching result for real images: guidance harms at high noise, does little at low noise, and helps in the middle. Limiting it to a middle interval improved the ImageNet-512 FID from 1.81 to 1.40, and it saves calls.

**Autoguidance** (Karras et al., 2024) asks a different question. Why should we compare with a model *without a condition*? Compare instead with a *worse* model of the same task, for example a smaller one trained for a shorter time: $D_{\text{good}}+(w-1)(D_{\text{good}}-D_{\text{bad}})$ with $w>1$. Both make similar mistakes, and the bad one makes larger ones. Moving away from the bad model removes mistakes and does not push away from other classes. So quality rises and diversity suffers less. The authors report FIDs of 1.01 at $64\times64$ and 1.25 at $512\times512$.

### Why does the model not just repeat its training images?

The training loss has a perfect solution, and it is a bad one. With $n$ training images $y_1,\dots,y_n$, the best denoiser is the average of all training images, weighted by how well each one explains the noisy input:

```math
D(x;\sigma)=\sum_{i=1}^nw_iy_i,\qquad w_i=\frac{e^{-\Vert x-y_i\Vert^2/2\sigma^2}}{\sum_je^{-\Vert x-y_j\Vert^2/2\sigma^2}} .
```

*By hand.* Training points 0 and 1, input $x=0.4$. At $\sigma=1$ the exponents are $-0.08$ and $-0.18$, so the weights are 0.525 and 0.475. The guess 0.475 is a mixture. At $\sigma=0.1$ the exponents are $-8$ and $-18$. The weight of the first point is 0.99995. As the noise goes to zero, only the nearest training image counts. So the sampler ends exactly on a training image. **A perfectly trained model can only copy.**

So real models are creative *because* they do not reach the optimum. Why not? Four findings help.

*The network prefers simple structures.* Kadkhodaie et al. (2023) trained two networks on two halves of a dataset that share no image. With enough images per half, both networks turned the same noise into nearly the same new image.

*It looks locally.* Kamb and Ganguli (2024) showed that a convolutional denoiser sees only small patches, and treats all places alike. A formula with only these two limits predicts the outputs of trained networks well, with a median $r^2$ near 0.95 on small image sets. The new images are mosaics of training patches that fit together locally.

*It takes time.* Bonnaire et al. (2025) found two times in training. Good samples appear at a first time that does not depend on $n$. Copying starts at a later time that grows in proportion to $n$. Stop between them. With more data the window is wider.

*But copying is real.* Carlini et al. (2023) extracted near-copies of training images from a widely used text-to-image model. Most of them had been in the training data many times. So remove duplicates, and compare samples with their nearest training images (Chapter 22). Compare in a feature space as well, because a slightly shifted copy has a large pixel distance.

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

The program uses 20 points near a circle. With the perfect denoiser all 2,000 samples land exactly on training points. Then we replace each point by a small cloud of width 0.1. Now the samples are new, with a median distance of 0.10 to the nearest training point. But they are worse: their median distance from the circle is 0.076 instead of 0.032. So blurring the training set makes new samples, but not good ones. The good ones need a network whose preferences fit the data.

### Three training habits that follow from the theory

*Averaged weights, chosen afterwards.* Samplers use a moving average of the weights (EMA). Its length matters a lot, and the best length is not known in advance. Karras et al. (2024) store a few averages during training and combine them later into an average of any length.

*Help the network to understand images.* REPA, described above, compares inner features with those of a pretrained encoder. This shortens the training. It suggests that a large part of diffusion training is spent on learning what is in the image.

*Design the latent space for the generator.* More channels give a better reconstruction but a harder generation problem. Chapter 22 treats this trade-off. Video-specific choices are in Chapter 157, rewards for flow models in Chapter 152.

## Diffusion and flow models for downstream tasks

Suppose a company has a large text-to-image model. It was trained on billions of images. To draw a street with correct shadows and distances, it must know something about light, depth and objects. Can we use this knowledge for tasks other than drawing? For example to measure depth, to find objects, to repair a photo or to control a robot? These uses are called *downstream tasks*. Interviewers ask about them in two forms: "How would you adapt a pretrained diffusion model to task X?" and "Why diffusion at all, and not a plain network that predicts the answer?"

There are five ways to use such a model.

| Way | What the model gives | Example |
| --- | --- | --- |
| Generate the answer | a sample of the answer, given the input | depth map, boxes, robot actions |
| Start weights | a good initial network, used in one pass | depth, surface normals, segmentation |
| Features | inner activations | matching points, classification |
| Prior | "what do natural images look like?" | removing blur, filling holes |
| Data source | training images | rare classes, rare events |

### First question: is there one answer or are there many?

A plain network trained with squared error learns the *average* answer. Consider one pixel at the edge of a glass door. With probability 0.7 the depth is 2 m (the glass), and with 0.3 it is 10 m (the wall behind). Squared error gives $0.7\cdot2+0.3\cdot10=4.4$ m. There is nothing at 4.4 m. Absolute error gives the median, 2 m. That is a real surface, but the second possibility is lost. A diffusion model gives 2 m in 70 percent of its samples and 10 m in 30 percent.

So the rule is: **if several different answers are right, sample; if there is nearly one right answer, regression is cheaper and often better.** A robot that can pass an obstacle on the left or on the right needs a sampler, since the average goes straight into the obstacle. The depth of an ordinary photo has mostly one answer. There, sampling brings randomness that nobody wants.

### Dense prediction: depth, surface normals, segmentation

*Dense* means one answer per pixel. [Marigold](https://arxiv.org/abs/2312.02145) (Ke et al., 2024) shows the simple recipe. Take Stable Diffusion. Encode the depth map with the same image encoder: repeat its one channel three times and scale it to the encoder's range. Now the model learns to denoise the *depth* latents. The latents of the photo are given as extra input channels. The first layer therefore has twice as many input channels. Its weights are copied and divided by two, so that its activations keep their size.

Two details are worth knowing. The model was fine-tuned only on *synthetic* scenes. Real depth sensors have holes and errors at edges and glass, while rendered depth is perfect in every pixel. The knowledge of real photos is already in the pretrained model. And the training took only a few days on one graphics card.

**What does the model predict?** *Relative* depth, with unknown scale and shift. One photo does not show whether a room is large or a dollhouse. For the evaluation one finds the best scale $s$ and shift $b$ first. *By hand:* the prediction at three pixels is $d=(0,\ 0.5,\ 1)$, and the truth is $(2,\ 3,\ 5)$ m. The means are 0.5 and 3.333. Least squares gives $s=\frac{(-0.5)(-1.333)+0+(0.5)(1.667)}{0.25+0+0.25}=3$ and $b=3.333-3\cdot0.5=1.833$. The fitted depths are 1.833, 3.333 and 4.833. The relative errors are 0.083, 0.111 and 0.033, on average 0.076. For a robot this is not enough: it needs metres. Then add a known length, a second camera or a distance sensor (Chapter 51).

**Do we need many steps?** No, and the history is instructive. The first version needed many steps and averaged several samples. [Martin Garcia et al.](https://arxiv.org/abs/2409.11355) found an error in the sampler: with few steps it gave the network a time that did not match the noise level. After the repair a single step was about as good as the slow version, and more than 200 times faster. Then they went further. They trained the network from end to end as an ordinary regression model with one step and a loss on depth. This was better than the diffusion versions. [GenPercept](https://arxiv.org/abs/2403.06090) (Xu et al.) came to a similar conclusion for several tasks: for a task with one answer the random multi-step process hurts a little, and a direct loss on the image helps with details.

The conclusion is important, and many candidates miss it. The value was in the *pretrained weights*, not in the diffusion process. So compare always with a strong plain network, for example a self-supervised encoder with a small decoder (Chapter 25).

**Segmentation** works the same way: the answer is a map with a label per pixel. Labels have no order, though. Class 5 is not "more" than class 2, so adding Gaussian noise to the number is meaningless. One uses one channel per class, colours, or a learned code. Sampling helps when experts disagree, for example on the border of a tumour. Then several samples show several plausible borders.

### Object detection: from noisy boxes to boxes

[DiffusionDet](https://arxiv.org/abs/2211.09788) (Chen et al., 2023) treats boxes as the data. In training, noise is added to the four numbers of each true box, and the network learns to give back the true box. It looks at the image features inside the noisy box. At test time we start from random boxes. The advantage: the number of boxes and of steps can be chosen *after* training. The image encoder, which is the expensive part, runs only once. When a model trained on COCO is applied to crowded scenes without further training, more boxes gave 5.3 points of average precision and more steps 4.8 points (authors' numbers).

### Classification: which text explains the image best?

A text-to-image model can classify without any training ([Li et al., 2023](https://arxiv.org/abs/2303.16203)). Add noise to the image. Let the model remove it once with the text "a photo of a cat" and once with "a photo of a dog". The text with the smaller error wins.

Why is this right? The error is a bound on the likelihood, as we saw in the theory part. Smaller error means larger $p(x\mid c)$. With equal class probabilities, Bayes' rule says: choose the largest $p(x\mid c)$.

*By hand.* A model knows two classes. Its guess for the clean value is $+1$ for class A and $-1$ for class B. The clean input is $x=0.4$. Up to a signal-to-noise ratio of 4 the likelihood loss is $\frac12\cdot4\cdot(x-\hat x)^2$. For A it is $2\cdot0.36=0.72$, for B it is $2\cdot1.96=3.92$. The probability of A is $e^{-0.72}/(e^{-0.72}+e^{-3.92})=0.961$. Here the bound is exact: a signal-to-noise ratio of 4 is the same as Gaussian classes with standard deviation 0.5, and Bayes' rule gives the same 0.961.

*A practical trick:* use the *same* noise and the same noise levels for all texts. The error varies strongly with the noise, much more than with the text. In the difference of two errors the common part cancels. This is a paired comparison, as in Chapter 4.

*The cost:* with 1,000 classes and 100 noise samples each, one image needs 100,000 calls. In practice one removes poor classes early. The accuracy is below that of good classifiers. The method is a good test of what a generator has understood, for example whether it distinguishes "a horse on a person" from "a person on a horse".

### Features: matching points between images

Where is the left ear of this cat in another photo of another cat? Add a little noise to both photos, run the network once and keep the activations of a middle layer. For the point in the first photo, find the most similar vector in the second. This is DIFT ([Tang et al., 2023](https://arxiv.org/abs/2306.03881)). Without any training for matching, it was 19 points better than DINO features and 14 points better than OpenCLIP on the SPair-71k test.

Two choices matter. The *noise level*: with much noise only coarse meaning remains, with little noise mostly texture. The *layer*: deep layers know meaning, layers near the output know position. Choose both on validation data. The relation also works in the opposite direction. REPA and representation autoencoders use pretrained *understanding* models to improve *generators*.

### Repairing measurements: the model as a prior

A photo is blurred, a scan is incomplete, a part is missing. We know how the measurement came about: $y=A(x_0)+\text{noise}$, where $A$ is for example the blur. But many images $x_0$ fit the same $y$. We want one that fits *and* looks natural. A generator that was trained only on clean images knows what is natural. It never needs to see the blur in training.

**The equation.** Bayes' rule for the noisy state $x_t$, in logarithms and after taking the gradient:

```math
\nabla\log p(x_t\mid y)=\underbrace{\nabla\log p(x_t)}_{\text{score of the generator}}+\underbrace{\nabla\log p(y\mid x_t)}_{\text{fit to the measurement}} .
```

It has the same form as classifier guidance. The first term we have. The second is difficult, because the measurement belongs to the *clean* image and we only have the noisy $x_t$. We would have to average over all clean images that fit $x_t$.

**The approximation.** *Diffusion posterior sampling* (DPS; [Chung et al., 2023](https://arxiv.org/abs/2209.14687)) puts the denoiser's best guess $\hat x_0(x_t)$ in place of all clean images. For Gaussian measurement noise with variance $\sigma_y^2$,

```math
\nabla\log p(y\mid x_t)\approx-\frac{1}{2\sigma_y^2}\nabla_{x_t}\Vert y-A(\hat x_0(x_t))\Vert^2 .
```

The gradient goes back through the denoiser, which roughly doubles the cost or more. In return, it works for almost every $A$ that can be differentiated.

*By hand, with the error visible.* The data are $x_0\sim\mathcal N(0,1)$. We measure $y=x_0+$ noise with variance 0.25, and we see $y=1$. The exact answer is a Gaussian with mean $1/1.25=0.8$ and variance $0.25/1.25=0.2$. Now look at one step in the middle: $x_t=0.8x_0+0.6\epsilon$, and $x_t=0.5$. The best guess is $\hat x_0=0.8\cdot0.5=0.4$. It is not certain: given $x_t$, the variance of $x_0$ is $1-0.64=0.36$. The true gradient takes both uncertainties into account: $0.8\cdot(1-0.4)/(0.25+0.36)=0.787$. DPS forgets the 0.36: $0.8\cdot0.6/0.25=1.92$. That is 2.4 times too much. So DPS pulls too hard, above all at high noise. In practice people tune a step size, or use the missing variance.

**Filling holes.** RePaint ([Lugmayr et al., 2022](https://arxiv.org/abs/2201.09865)) is even simpler. In each step, the hole comes from the model, and the known part comes from the true image, with the right amount of noise added. Alone, this gives seams that do not fit, because the known part is inserted without looking at the hole. So the method goes a few steps back to more noise and forward again, several times. Then both parts can adapt to each other.

**A warning for medicine and measurement.** The result looks natural even where nothing was measured. The prior *invents* plausible details. A missing tumour can be painted as healthy tissue, because healthy tissue is more common. Show several samples and the region where they differ. Check that the result agrees with $y$. And do not use it as evidence for details that the measurement does not contain.

### Synthetic training data

Can generated images train a classifier? [Azizi et al. (2023)](https://arxiv.org/abs/2304.08466) fine-tuned a text-to-image model on ImageNet. A classifier trained *only* on its images reached 64.96 percent accuracy on real images at $256\times256$ and 69.24 percent at $1024\times1024$. Real images alone are still better. But adding generated images to the real ones improved several classifiers.

Where does the new information come from? A generator trained on the same data cannot know more than these data. The gain comes from outside: the pretrained generator has seen billions of other images. It also acts as a strong form of augmentation. So the questions to ask are these. Is the label still right after generation? Do the images cover rare cases, or only typical ones? Strong guidance reduces the variety. And is the test set real and separate? A generator that saw the test images leaks them into the training data. A good test plots the accuracy against the number of generated images, for several mixing ratios, with the same training time for all.

### Actions, plans and molecules

**Robot actions.** *Diffusion Policy* ([Chi et al., 2023](https://arxiv.org/abs/2303.04137)) denoises a short sequence of future actions, given camera images. People solve the same task in different ways, so this is a case with many right answers. The robot executes only the first few actions, looks again and plans again. The authors report an average improvement of 46.9 percent over earlier methods in 12 tasks. Chapter 94 explains the method, and also why flow matching with few steps is popular here.

**Planning.** *Diffuser* ([Janner et al., 2022](https://arxiv.org/abs/2205.09991)) denoises a whole trajectory of states and actions at once. Planning becomes a kind of image editing. The start and the goal are known "pixels", and the way between is the hole. A gradient of the expected reward guides the samples to good plans. Two dangers: the plan may be physically impossible, and guidance leads away from the data, where the reward estimate is unreliable (Chapter 30).

**Proteins and molecules.** Here the data are positions in space. A rotated molecule is the same molecule, so the network must treat rotations correctly. This is called *equivariance* (Chapter 49). RFdiffusion ([Watson et al., 2023](https://www.nature.com/articles/s41586-023-06415-8)) generates protein backbones, for example with the condition "must bind here". Another network then finds a matching amino-acid sequence, a structure predictor filters the designs, and the laboratory tests the rest. The generator only proposes. Whether the protein works is decided by the experiment. When you quote a success rate, ask how many designs were made, how they were filtered and what counted as a success.

### One model that reads, writes and draws

Can one network handle text and images? *Transfusion* ([Zhou et al., 2024](https://arxiv.org/abs/2408.11039)) uses one transformer with two losses. For text it predicts the next token. For image patches it predicts the noise. The attention is causal for text, and inside one image all patches see each other. The alternative turns images into discrete tokens, so that one loss is enough, but it loses detail. Chapters 26 and 158 continue this topic. A frequent follow-up question is why the two losses must be balanced: their units differ, so one can dominate the shared weights.

### Which method should I choose?

| Situation | Reasonable first choice | Reason |
| --- | --- | --- |
| One right answer, much labelled data | plain regression or classification | one pass, easy to test |
| One right answer, few labels | pretrained diffusion or self-supervised weights, one pass | the weights carry the knowledge |
| Several right answers | diffusion or flow matching | samples instead of the average |
| Known measurement process, clean images available | generator as prior | no retraining for a new blur |
| Rare class | synthetic data, tested on real data | more variety, but check labels |
| Hard time limit | regression, or a distilled sampler | few calls |

**A worked design question.** *"We have 5,000 labelled images of surface scratches on metal, and a pretrained text-to-image model. How would you use it to improve scratch segmentation?"*

First I would ask what counts. Which mistake is expensive, a missed scratch or a false alarm? How fast must it be? Then I build a baseline: a pretrained encoder with a small decoder, trained on the 5,000 images. Without it, no later number means anything.

Then I test two uses of the generator, separately. *As start weights:* take the denoising network, fix the noise level, and train it from end to end as a segmentation network with one pass. *As a data source:* generate scratches on images of clean metal by filling a drawn mask. The mask is then also the label. This label can be wrong, because the model may paint a smaller scratch, or none. So I check a random sample by hand and filter with the baseline.

I would not sample segmentation maps with many steps. A scratch has mostly one right border, and we have a time limit.

The split is by production batch, not by image. Otherwise nearly equal images are in the training and the test set. The test set contains only real images, also from a new machine. I compare the baseline, start weights, generated data and both together, with several seeds each. I report the recall for small scratches at a fixed rate of false alarms. If generated data help only on the average but not for small scratches, they did not solve the problem.

## Implementation laboratory

Now we build everything on a small example: points in the plane that lie in eight groups on a circle. One network learns to predict noise, another learns velocities. We compare the 1,000-step sampler, DDIM with 50 steps, and flow matching with 1, 4, 16 and 64 Euler steps. A last small network learns a score that we also know exactly.

One detail causes many errors. In the formulas the steps are numbered from 1 to $T$. Python arrays start at 0. So index 0 holds the values of the *first* noising step. It is also the *last* step when we generate.

| State | Index in the array | Share of signal variance that is left |
| --- | ---: | --- |
| Clean data $x_0$ | none | 1 |
| After the first step, $x_1$ | 0 | $\alpha_1$ |
| After step $t$, $x_t$ | $t-1$ | $\alpha_1\alpha_2\cdots\alpha_t$ |
| Start of generation, $x_T$ | $T-1$ | $\alpha_1\alpha_2\cdots\alpha_T$ |

The program computes the noise of each step from the cosine curve, limits very large values, and *then* multiplies the limited steps again. If one limits the steps but keeps the old products, training and sampling use different noise levels.

**Shapes.** Every image in a batch has its own time. So the factor is a vector with $B$ numbers. The images have the shape $(B,C,H,W)$: batch, channels, height, width. Python cannot multiply these two directly in the way we want. We reshape the vector to $(B,1,1,1)$. Then each image is multiplied by its own number. If you forget this, you get an error message, or, when $B$ happens to equal $W$, a wrong result *without* an error message.

The program also checks the last step: no new noise is added there. [Ho, Jain and Abbeel](https://arxiv.org/abs/2006.11239) describe the original method.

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
def ddim(n, steps=50, limit=None):                     # limit: known range of the clean data
    ts = torch.linspace(T - 1, 0, steps).long(); x = torch.randn(n, 2)
    for i, t in enumerate(ts):
        e = eps_net(x, torch.full((n,), t.item() / T))
        x0_hat = (x - (1 - abar[t]).sqrt() * e) / abar[t].sqrt()
        if limit is not None:                          # keep x0_hat in range, then make e agree with it
            x0_hat = x0_hat.clamp(-limit, limit)
            e = (x - abar[t].sqrt() * x0_hat) / (1 - abar[t]).sqrt()
        a_next = abar[ts[i + 1]] if i + 1 < steps else torch.tensor(1.0)
        x = a_next.sqrt() * x0_hat + (1 - a_next).sqrt() * e
    return x

def mode_coverage(x):
    ang = torch.arange(8) * (2 * math.pi / 8); centers = torch.stack([2 * ang.cos(), 2 * ang.sin()], -1)
    d = torch.cdist(x, centers); near = d.min(1).values < 0.5
    return near.float().mean().item(), torch.bincount(d.argmin(1)[near], minlength=8).tolist()
print("ancestral (1000 NFE): on-mode fraction, counts:", mode_coverage(ancestral(2000)))
print("DDIM (50 NFE):        on-mode fraction, counts:", mode_coverage(ddim(2000)))
print("DDIM, x0_hat limited: on-mode fraction, counts:", mode_coverage(ddim(2000, limit=2.5)))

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

**A failure worth understanding.** The program runs DDIM twice. The first version follows the formula literally. Only about 7 percent of its points end near a group, while 98 percent do so with 1,000 random steps. The network is the same, so the network is not the problem. What is it?

Look at the first step. The schedule ends with $\bar\alpha\approx2.4\cdot10^{-9}$, so almost nothing of the signal is left. DDIM computes the clean estimate by dividing by $\sqrt{\bar\alpha}\approx0.00005$. That is a multiplication by about 20,000. The network's noise estimate is wrong by perhaps 0.1. The clean estimate is then wrong by about 2,000, although the data lie between $-2.5$ and $2.5$. The next step is far away, at a level with more signal, and uses this absurd estimate. The 1,000 small steps avoid the problem, since they never jump far on the basis of one estimate.

The second version limits the clean estimate to the range of the data, $-2.5$ to $2.5$. Now about 95 percent of the points are near a group. This limit is common in practice for images, whose pixels have a known range. For latents without a fixed range, other repairs are better: start at a slightly lower noise level, or train the network to predict the velocity or the clean image. Then nothing is divided by a tiny number.

This is a typical interview question: *"The training loss is fine, slow sampling works, fast sampling gives rubbish. Where do you look?"* The answer: at the first steps, at the size of $\hat x_0$.

Read the output in this order. Are all eight groups present, with similar counts? What share of the points is close to a group? How do the four flow results improve with the number of steps? One Euler step gives points near the middle of the circle, the data mean. This is what the theory predicts.

### Compare solvers fairly: count calls, not steps

A solver with two calls per step does twice the work. So compare at the same number of *calls*. Take the velocity $v(t,x)=2tx$ from time 0 to 1 with $x(0)=1$. Dividing by $x$, the logarithm of $x$ grows at the rate $2t$. So $\log x(t)=t^2$ and $x(1)=e\approx2.718$. We give each method 20 calls: Euler makes 20 steps, Heun makes 10.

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

Heun is closer, although its steps are twice as long. This comparison contains only the error of the solver. With a learned velocity there is also the error of the network, and no solver can remove that one.

## Interview questions with model answers

**"Why can we compute $x_t$ directly from $x_0$, without all the steps between?"** Each step multiplies by a number and adds independent Gaussian noise. A sum of independent Gaussians is Gaussian again, and the variances add up. So many small steps have the same distribution as one large one: $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon$. This makes training cheap, because we can jump to any noise level.

**"Why does it work to predict the noise?"** If we know the noisy image and the noise, we know the clean image. So the noise is only another way to write the answer. The likelihood bound compares Gaussians with equal variance, which gives squared distances between means. Written with the noise, each of them is a squared noise error times a weight. The predicted noise is also the score, up to the factor $-1/\sqrt{1-\bar\alpha_t}$.

**"In score matching the target uses one single clean image. Why does the network learn the score of the whole distribution?"** With squared error, the best prediction is the average of the targets for the same input. Many clean images could have produced the same noisy image. The average of their individual scores, weighted by how probable each is, is exactly the score of the noisy distribution.

**"How is DDIM faster than DDPM?"** It takes the same network. From the noise estimate it computes a clean estimate, and then puts back the *same* predicted noise in the smaller amount of a much earlier step. No fresh noise is added. This is a way of solving the probability-flow ODE, so large steps are possible. For very large first steps one must watch the division by a tiny signal factor.

**"What is classifier-free guidance?"** During training the condition is sometimes removed. So one network knows both cases. In sampling we go from the prediction without the condition in the direction of the prediction with it, and beyond: $\tilde\epsilon=\epsilon_\varnothing+w(\epsilon_c-\epsilon_\varnothing)$. With $w=1$ this is the plain conditional model. Larger $w$ follows the text better and gives less variety. It costs two predictions per step.

**"What is the difference between diffusion and flow matching?"** Both learn a field that moves noise to data. Diffusion starts from a noising process and learns noise or score. Flow matching chooses the paths directly, often straight lines, and learns the velocity. For Gaussian noise the two can be converted into each other. What remains different is the choice of the path, of the loss weight and of the sampler.

**"Language models have a KV cache. Why does a diffusion model not have one?"** In text generation, earlier tokens stay the same, so their keys and values stay valid. In diffusion the whole input changes in each step. Only things that do not depend on the noisy image can be kept, such as the encoded text. Reusing inner features of the previous step is possible, but it is an approximation, and its error must be measured.

## Hard interview questions with worked answers

Here the interviewer wants you to connect the pieces. Say first which convention you use: whether $t=0$ is data or noise, and what $w=1$ means. Many wrong answers come from mixing conventions.

**Q1 (math). "How are the predictions of noise, clean data, score and velocity related?"**

Write $x_t=a\thinspace x_0+\sigma\epsilon$ with $a^2+\sigma^2=1$. *The clean data:* solve for $x_0$, so $\hat x_0=(x_t-\sigma\hat\epsilon)/a$. *The score:* given $x_0$, the distribution of $x_t$ is Gaussian with mean $ax_0$ and variance $\sigma^2$. The gradient of its logarithm is $-(x_t-ax_0)/\sigma^2=-\epsilon/\sigma$. After averaging over the possible $x_0$, the score is $-\hat\epsilon/\sigma$. *The velocity:* $v=a\epsilon-\sigma x_0$. To go back, compute $ax_t-\sigma v=a^2x_0+a\sigma\epsilon-a\sigma\epsilon+\sigma^2x_0=x_0$. In the same way $\sigma x_t+av=\epsilon$.

So they contain the same information. Why does the choice matter? Because errors are magnified differently. At high noise $a$ is tiny. Then $\hat x_0$ computed from $\hat\epsilon$ is divided by a tiny number. At low noise $\sigma$ is tiny. Then $\hat\epsilon$ computed from $\hat x_0$ is divided by a tiny number, and the noise itself is hard to see in the input. The velocity needs no division at either end. That is why it is popular for few-step models. The choice also changes the weight of each noise level in the loss.

**Q2 (math). "State Tweedie's formula. Why is the best denoiser an average?"**

The formula is $\mathbb E[x_0\mid x_t]=\big(x_t+\sigma^2\nabla\log q_t(x_t)\big)/a$. *Derivation:* the noisy density is $q_t(x_t)=\int q(x_t\mid x_0)q(x_0)\thinspace dx_0$. Take the gradient. For the Gaussian, $\nabla q(x_t\mid x_0)=-\frac{x_t-ax_0}{\sigma^2}q(x_t\mid x_0)$. Divide by $q_t(x_t)$. Then the weights under the integral become $q(x_0\mid x_t)$, by Bayes' rule. So $\nabla\log q_t(x_t)=-\frac{x_t-a\mathbb E[x_0\mid x_t]}{\sigma^2}$. Solving for the expectation gives the formula.

Squared error is smallest for the mean, so the best denoiser is this average. Two consequences: at high noise many images are possible, and their average is blurred, even for a perfect network. And learning to denoise is the same as learning the score.

**Q3 (math). "Derive classifier-free guidance. Why does the variety fall?"**

Bayes' rule in logarithms, after the gradient: $\nabla\log p(x_t\mid c)=\nabla\log p(x_t)+\nabla\log p(c\mid x_t)$. Solve for the last term: it is the conditional score minus the unconditional one. Multiply it by $w$ and add it again to the unconditional score. Since the noise prediction is the score times $-\sigma$, we get $\tilde\epsilon=\epsilon_\varnothing+w(\epsilon_c-\epsilon_\varnothing)$.

At a single noise level this belongs to the density $p(x)p(c\mid x)^w$. Watch the conventions: here $w=1$ is the plain conditional model. The paper by Ho and Salimans writes $p(x\mid c)p(c\mid x)^{w'}$ with $w'=w-1$, and there $w'=0$ is the plain model.

Why less variety? Let two classes be $\mathcal N(1,1)$ and $\mathcal N(-1,1)$. With $w=1$ the first class has mean 1 and standard deviation 1. With $w=3$ the tilted density has mean 1.44 and standard deviation 0.80. Points near the border between the classes lose probability, because a classifier is unsure there. What remains is typical and similar. The real sampler does not follow this tilted density exactly and goes even further (Q15).

**Q4 (depth). "Why does diffusion need many steps, and what are the ways out?"**

One step back is close to a Gaussian only when little noise is removed. Seen as an ODE: the path is curved, and a long straight step leaves it. There are three ways out. *A better solver* with the same network: DDIM with about 50 calls, Heun or DPM-Solver with about 10 to 20. *Straighter paths*: rectified flow or better pairing. *A new network that learns the jump*: progressive distillation halves the steps again and again, consistency models and MeanFlow learn the jump itself, distribution matching trains a generator with one to four steps so that the crowd of its images is right. The first way is free. The last ones cost training and often some variety.

**Q5 (depth). "What does the probability-flow ODE offer, compared with the SDE?"**

The ODE is $dx=[f-\frac12g^2\nabla\log p_t]\thinspace dt$. It has the same distribution at each time as the random process, but no random kicks. So it gives an *invertible* map between noise and image, which is useful for editing: go from an image to its noise and back with another text. It gives a *likelihood*, by adding up how the volume changes along the path (Chapter 23). And it allows good numerical *solvers*. The advantage of the SDE: its fresh noise makes the process forget earlier errors. With an imperfect network and enough steps, some randomness often helps.

**Q6 (depth). "What goes wrong if the schedule does not end in pure noise?"**

In training, the last level still contains a little of the image. Above all the mean brightness can be read from it, because averaging over many pixels removes the noise. *By hand:* suppose the signal factor is 0.068 and the brightness of the image is 0.5. The mean of 16,384 noise values has a standard deviation of only $1/128=0.008$, while the signal part of the mean is 0.034. So the network can see the brightness, more than four standard deviations above the noise. In sampling we start with pure noise, whose mean is about 0. The network reads this as "medium brightness". So very dark and very bright images do not appear.

Lin et al. (2024) change the schedule so that the last level has no signal, predict the velocity, and start sampling at this last level. Noise prediction is not usable there: the input *is* the noise, so predicting it teaches nothing about the image. An older trick, *offset noise*, adds one random constant to the noise of a whole image. The general lesson: training and sampling must see the same inputs at every level.

**Q7 (math). "Why may we train a flow on straight lines between random pairs, although the real flow is not straight?"**

The field we need is $u_t(x)=\mathbb E[x_1-x_0\mid x_t=x]$, the average velocity of all lines through the point $x$ at time $t$. We cannot compute it. But squared error against the *single* velocity $x_1-x_0$ has this average as its best answer. So we train with random pairs and learn the average field.

At crossings the average differs from both lines. The learned flow therefore bends, and its paths never cross. *Reflow* (Liu et al., 2023) runs the learned flow, takes its start and end points as new pairs, and trains again. These pairs cross less, so the paths become straighter and fewer steps are enough. Pairing noise and data by optimal transport within a batch has a similar effect.

**Q8 (breadth). "Why do large image models work on latents?"**

A $512\times512$ image has 786,432 numbers. The latent with $64\times64\times4$ has 16,384, which is 48 times fewer. The encoder removes fine texture that the eye hardly sees. The denoiser, which is called many times, works on the small version. The decoder is needed once. The limit: what the encoder has lost never comes back, such as small text. More channels, for example 16, keep more, but make the latents harder to generate. Newer work also goes without a latent, with large pixel patches and prediction of the clean image.

**Q9 (math). "Write down the DDPM loss. Which weight does the simple loss have?"**

Each step of the bound is a KL divergence between two Gaussians with the same variance $\sigma_t^2$. That is the squared difference of the means divided by $2\sigma_t^2$. Both means have the form $\frac{1}{\sqrt{\alpha_t}}\big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon\big)$, one with the true noise and one with the predicted noise. In the difference $x_t$ cancels, and we get

```math
L_{t-1}=\mathbb E\left[\frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}\Vert\epsilon-\epsilon_\theta(x_t,t)\Vert^2\right].
```

The simple loss replaces the fraction by 1 and draws $t$ uniformly. Compared with the bound, this gives less attention to very low noise. There the fraction is large, because $1-\bar\alpha_t$ is small. The images become better and the likelihood worse. Today the weight as a function of the noise level is an open design choice.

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

**Q10 (math). "Show that the bound of a masked diffusion model is the average loss of autoregressive models over all orders."**

*Step 1.* Each of $n$ positions is masked with probability $t$. A certain set $M$ with $m$ positions is masked with probability $t^m(1-t)^{n-m}$. *Step 2.* In the bound, the loss for a position $i$ in $M$ has the factor $1/t$. Integrate over the time:

```math
\int_0^1t^{m-1}(1-t)^{n-m}dt=\frac{(m-1)!\thinspace(n-m)!}{n!} .
```

*Step 3.* Now draw a random order of all $n$ positions. How probable is it that the positions outside $M$ come first and then $i$? The $n-m$ outside positions can be arranged in $(n-m)!$ ways, the remaining $m-1$ positions after $i$ in $(m-1)!$ ways, out of $n!$ orders. This is the same number. *Step 4.* So each pair $(M,i)$ has the same weight in both sums, and the bound is the average loss over all orders.

Be careful with one phrase. This is an average of *log-losses*. It is not the log-loss of a mixture model that first draws an order and then a text. A mixture averages *probabilities*, and by Jensen's inequality its log-loss is smaller or equal. So the average loss is a bound for the mixture. With perfect conditional probabilities all orders give the same value, and there is no difference.

**Q11 (depth). "Why does one compute Sinkhorn with logarithms? What does $\varepsilon$ do?"**

The method uses numbers $e^{-C/\varepsilon}$. With cost 10 and $\varepsilon=0.01$ this is $e^{-1000}$, which the computer rounds to 0. Then we divide by zero. With logarithms we store $-1000$, and sums are computed with the log-sum-exp trick: take out the largest term first.

$\varepsilon$ controls how random the pairing is. In a Schrödinger bridge it belongs to the strength of the random motion. Large $\varepsilon$: almost independent pairs. Small $\varepsilon$: almost the cheapest fixed pairing, but the method needs more iterations.

**Q12 (depth). "We need many different molecules with high predicted binding. Compare a GFlowNet, a policy gradient and MCMC."**

*Policy gradient* maximises the expected reward. The best policy makes the best molecule again and again. An entropy bonus gives more variety, but when several paths lead to the same molecule it prefers those with many paths, unless this is corrected. *MCMC* draws in proportion to the reward if it runs long enough. But it changes the molecule in small steps, and between two good groups there may be only bad molecules. Then it stays in one group for a very long time. *A GFlowNet* learns to build molecules with probability $R/Z$. After training, each sample is independent and costs one construction. It can also learn from old data. Its risk: what training never visits, it does not know.

I would compare the number of *different* good molecules per call of the expensive reward. On a small problem where all objects can be listed, I would check that the frequencies agree with the rewards. And the reward is itself only a prediction. A search finds its errors, so some candidates must be tested in the laboratory.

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

**Q13 (math). "Flow matching with uniform $t$ is not a likelihood objective. Is this right?"**

Partly. Write the loss with the noise error and the log signal-to-noise ratio $\lambda$. The likelihood bound has weight 1 everywhere. For $x_t=(1-t)x+t\epsilon$ we have $\lambda=2\log\frac{1-t}t$. The clean estimate has the error $x-\hat x=-\frac{t}{1-t}(\epsilon-\hat\epsilon)$. The velocity is $\epsilon-x$, so its error is $(\epsilon-\hat\epsilon)\big(1+\frac t{1-t}\big)=\frac{\epsilon-\hat\epsilon}{1-t}$. The derivative is $\lvert d\lambda/dt\rvert=\frac{2}{t(1-t)}$. So a value of $\lambda$ is drawn with density $\frac{t(1-t)}2$. The weight is density times factor, as in the theory part:

```math
w(\lambda)=\frac{t(1-t)}{2}\cdot\frac{1}{(1-t)^2}=\frac12\cdot\frac{t}{1-t}=\tfrac12e^{-\lambda/2}.
```

It is not constant, so it is not the bound for clean data. But it always falls with $\lambda$. By Kingma and Gao, it is then an average of likelihood bounds for data with some added noise. With logit-normal times the weight rises and falls, and this reading is lost. In every case the likelihood of the trained model can still be computed with the ODE.

**Q14 (depth). "The score network is not perfect. What guarantees good samples?"**

For the reverse SDE: the KL divergence between data and samples is at most the start error plus $\frac12\int g^2\thinspace\mathbb E\Vert s_\theta-\nabla\log p_t\Vert^2dt$. The integral is a weighted form of the training loss. The reason is Girsanov's theorem for the whole paths, and the fact that looking only at the end point cannot increase a KL divergence. Finite steps add another term. About $d/\varepsilon^2$ steps, up to logarithms, are enough for a KL of $\varepsilon^2$ (Benton et al., 2023).

Two limits. The result holds for data with a little noise, because data on a thin surface have no score. And it does not hold for the ODE, which keeps all errors. In our Gaussian experiment the same score error gave about twelve times more KL with the ODE.

**Q15 (depth). "Guidance with $w=7$ gives too strong colours and little variety. Explain it and propose two repairs."**

The guided score at each noise level belongs to some density. But these densities do not come from one clean density by adding noise. So the sampler does not draw from $p(x)p(c\mid x)^w$, and it goes further than this formula says. In our experiment the formula promises a mean of 1.18 and the sampler gives 2.22. Large values in latents or pixels appear as too strong colours. The variety is lost early: at high noise, guidance decides which group a sample joins, and it prefers groups far away from other classes.

*Repairs:* use guidance only at middle noise levels, which also saves calls. Or use autoguidance, which compares with a weaker version of the same model instead of a model without the condition. Simpler: a lower $w$, or scaling the guided prediction back to the size of the conditional one, which reduces the colours but does not bring back the variety. I would measure text agreement *and* variety for several values, because one number hides the trade-off.

**Q16 (math). "Why can one Euler step of a flow model not draw an image? What do MeanFlow and consistency models learn instead?"**

With $z_t=(1-t)x+t\epsilon$, start at $t=1$. The input is pure noise $\epsilon$ and tells nothing about $x$. So the best velocity is $\epsilon-\mathbb E[x]$. One step gives $\epsilon-(\epsilon-\mathbb E[x])=\mathbb E[x]$: the average of all images, for every noise value. The velocity is only the *first direction*, and the path bends later.

For one jump we need the average velocity along the path. MeanFlow learns it with the identity $u=v-(t-r)\frac{du}{dt}$. Consistency models learn the end point directly: all points of one path must give the same answer. Shortcut models get the step size as an input and ask that one double step equals two single steps. Then one call can give different images for different noise.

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

*Solution.* We start from the mean that uses the clean image:

```math
\tilde\mu_t=\frac{\sqrt{\bar\alpha_{t-1}}\thinspace\beta_t}{1-\bar\alpha_t}x_0+\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t.
```

*Step 1: replace the clean image.* Because $\bar\alpha_t=\bar\alpha_{t-1}\alpha_t$, we have $\sqrt{\bar\alpha_{t-1}}/\sqrt{\bar\alpha_t}=1/\sqrt{\alpha_t}$. The first term becomes

```math
\frac{\beta_t}{\sqrt{\alpha_t}(1-\bar\alpha_t)}\left(x_t-\sqrt{1-\bar\alpha_t}\thinspace\epsilon\right).
```

*Step 2: collect the factors of the noisy image.* We write both with the denominator $\sqrt{\alpha_t}(1-\bar\alpha_t)$. The numerator is $\beta_t+\alpha_t(1-\bar\alpha_{t-1})=\beta_t+\alpha_t-\bar\alpha_t$. Since $\beta_t+\alpha_t=1$, this is $1-\bar\alpha_t$. It cancels, and $1/\sqrt{\alpha_t}$ remains.

*Step 3: the factor of the noise.* It is $-\frac{\beta_t\sqrt{1-\bar\alpha_t}}{\sqrt{\alpha_t}(1-\bar\alpha_t)}=-\frac{1}{\sqrt{\alpha_t}}\cdot\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}$. Together this is the claimed formula.

*Check with numbers:* the example at the beginning of the chapter gives 1.4907 with both formulas.

**Exercise 24.2.** For the straight path $x_t=(1-t)x_0+tx_1$ with $x_0\sim\mathcal{N}(0,1)$ and a single data point $x_1=c$, what is the marginal velocity field?

*Solution.* There is only one data point. So if we know where we are, we also know which noise we came from. From $x=(1-t)x_0+tc$ follows $x_0=(x-tc)/(1-t)$.

The velocity of the line is $c-x_0$. Insert $x_0$ and use the common denominator $1-t$: $\frac{c(1-t)-x+tc}{1-t}=\frac{c-x}{1-t}$.

*In words:* distance that is left, divided by time that is left. *Example:* $c=3$, $x=1$, $t=0.5$. The velocity is $2/0.5=4$. After the remaining 0.5 time units we have moved by 2 and are at 3. Every point arrives exactly at $c$ at time 1.

**Exercise 24.3.** With classifier-free guidance weight $w=7$ and 30 sampling steps, how many network evaluations does one image need, and how could this be reduced?

*Solution.* Each step needs one prediction with the text and one without. That is $2\cdot30=60$ evaluations.

Computing both in one batch does not reduce the number of evaluations, but often the waiting time. To reduce the number: use guidance only in some of the steps, often the middle ones; train a student that takes the guidance weight as an input and needs one evaluation per step, so 30; or train a few-step student with guidance built in, for example 4 evaluations. The students must be trained, and variety should be checked, because it often falls.

**Exercise 24.4.** Explain why the probability-flow ODE and the reverse SDE produce the same marginals but different individual samples.

*Solution.* Think of a crowd that spreads out in a street. The *density* of the crowd can develop in the same way, whether each person follows a fixed rule or also makes random small steps. For the density only the net flow at each place matters.

In formulas: both processes satisfy the same equation for the density $p_t$, the Fokker-Planck equation. The noise of the reverse SDE spreads the points, and its stronger drift along the score pulls them together again. The two effects cancel exactly for the density.

For a *single* point they do not cancel. The ODE takes the same starting point always to the same end. The SDE takes it to a different end each time. Two warnings: the equality holds with the exact score and tiny steps. With a learned score and large steps the two samplers have different errors.

**Exercise 24.5.** Give the weight in the masked-diffusion bound for the schedule $\alpha_t=\cos(\pi t/2)$ and explain why the value of the bound does not depend on the schedule in continuous time.

*Solution.* *Step 1: the derivative.* $\alpha_t'=-\frac\pi2\sin(\pi t/2)$. The weight is $-\alpha_t'/(1-\alpha_t)$, so

```math
\frac{\frac\pi2\sin(\pi t/2)}{1-\cos(\pi t/2)}.
```

*Step 2: change the clock.* Let $s=1-\alpha_t$ be the share of masked tokens. It runs from 0 to 1. And $ds=-\alpha_t'\thinspace dt$. So weight times $dt$ becomes $ds/s$. The bound is then the integral over $s$ from 0 to 1 of $\frac1s$ times the expected loss at the masking share $s$. The schedule has disappeared.

*In words:* the network sees a text with, say, 30 percent masks. It does not matter at what time this happens. A schedule only says how fast we run through the masking shares.

*What still depends on it:* in training we estimate the integral with random times. The schedule decides which shares come up often, and so how noisy the estimate is. In sampling with few steps it decides how many tokens are revealed per step.

**Exercise 24.6.** A masked diffusion language model generates 256 tokens in 32 steps, unmasking 8 per step. Name the error this introduces, and two ways to reduce it without increasing the number of steps.

*Solution.* The eight tokens of one step are drawn independently of each other. Each fits the visible context, but perhaps they do not fit together. *Example:* the text allows "New York" and "Los Angeles". Two masks filled at the same time may give "New Angeles".

*First remedy:* reveal the positions where the network is most certain. If a token has a probability of 0.99, hardly any freedom is left, and independence does little harm. *Second:* allow corrections. Uncertain tokens are masked again and guessed anew when more context is visible. *Third:* reveal positions that are far apart, since neighbours usually depend more on each other. The first remedy has a price: it reduces variety, similar to a low temperature.

**Exercise 24.7.** Show that for a GFlowNet on a tree, trajectory balance with zero loss implies $P_F(x)=R(x)/Z$, and that $Z$ is then the total reward.

*Solution.* *Step 1.* On a tree there is exactly one path to each end $x$. So there is only one way back, and the backward probability is 1.

*Step 2.* Loss zero means that for every end $Z\cdot(\text{product of the forward shares})=R(x)$. The product of the shares along the only path is the probability $P_F(x)$ to end in $x$. So $P_F(x)=R(x)/Z$.

*Step 3.* Add over all ends. The probabilities add up to 1, so $1=\frac1Z\sum_xR(x)$ and $Z=\sum_xR(x)$.

*By hand:* rewards 1, 3 and 4 give $Z=8$ and the probabilities 1/8, 3/8 and 4/8. Nobody told the network the value of $Z$. It follows from the condition.

**Exercise 24.8.** Show that the $v$-prediction loss with the cosine schedule and uniform $t$ corresponds to the ELBO weight $w(\lambda)=\frac1\pi e^{-\lambda/2}$.

*Solution.* We write $\alpha$ and $\sigma$ for signal and noise with $\alpha^2+\sigma^2=1$, and $\lambda=\log(\alpha^2/\sigma^2)$. So $\sigma^2/\alpha^2=e^{-\lambda}$.

*Step 1: express the velocity error by the noise error.* Let $\delta=\epsilon-\hat\epsilon$. Because $z=\alpha x+\sigma\epsilon$ is known, an error of the noise causes the error $x-\hat x=-\frac\sigma\alpha\delta$ of the clean image. With $v=\alpha\epsilon-\sigma x$ we get

```math
v-\hat v=\alpha\delta+\frac{\sigma^2}{\alpha}\delta=\frac{\alpha^2+\sigma^2}{\alpha}\delta=\frac{\delta}{\alpha}.
```

The squared error is multiplied by $1/\alpha^2=1+\sigma^2/\alpha^2=1+e^{-\lambda}$.

*Step 2: which noise levels does a uniform time give?* In the cosine schedule $\alpha=\cos(\pi t/2)$ and $\sigma=\sin(\pi t/2)$. So $\tan(\pi t/2)=\sigma/\alpha=e^{-\lambda/2}$, and $t=\frac2\pi\arctan(e^{-\lambda/2})$. The derivative of $\arctan u$ is $1/(1+u^2)$, and that of $e^{-\lambda/2}$ is $-\frac12e^{-\lambda/2}$. The density of $\lambda$ is therefore

```math
\left\vert\frac{dt}{d\lambda}\right\vert=\frac2\pi\cdot\frac{1}{1+e^{-\lambda}}\cdot\frac12e^{-\lambda/2}=\frac{e^{-\lambda/2}}{\pi(1+e^{-\lambda})}.
```

*Step 3: multiply.* The factor $1+e^{-\lambda}$ cancels, and $\frac1\pi e^{-\lambda/2}$ remains. This is a weight on the noise loss, integrated over $\lambda$. It falls as $\lambda$ grows, so noisy levels get more weight than in the exact bound.

**Exercise 24.9.** Derive the DDIM update in the EDM parameterisation as the exact solution of the probability-flow ODE when the denoiser's output is held constant over the step. When is that assumption accurate?

*Solution.* In this notation $x=\text{clean}+\sigma\epsilon$, and the ODE is $\frac{dx}{d\sigma}=\frac{x-D}{\sigma}$, where $D$ is the clean estimate.

*Step 1: look at the ratio.* We take $x/\sigma$. By the quotient rule its derivative is $\frac{1}{\sigma}\cdot\frac{x-D}{\sigma}-\frac{x}{\sigma^2}=-\frac{D}{\sigma^2}$. The $x$ has disappeared.

*Step 2: integrate* from $\sigma$ to $\sigma'$ with constant $D$. The integral of $-1/\sigma^2$ is $1/\sigma$. So $\frac{x'}{\sigma'}-\frac{x}{\sigma}=D\left(\frac1{\sigma'}-\frac1\sigma\right)$.

*Step 3: multiply* by $\sigma'$:

```math
x'=\frac{\sigma'}{\sigma}x+\left(1-\frac{\sigma'}{\sigma}\right)D.
```

*By hand:* $x=5$, $D=1$, from $\sigma=4$ to $\sigma'=2$: $x'=0.5\cdot5+0.5\cdot1=3$. The distance to the clean estimate has halved together with the noise.

*When is it accurate?* When $D$ hardly changes during the step. This holds at very high noise, where $D$ is always near the mean of the data, and at very low noise, where the image is already fixed. In between, the image "decides" what it will be. There short steps are needed.

**Exercise 24.10.** Prove that the exact empirical denoiser's probability-flow ODE ends on a training point, assuming the trajectory's limit is not equidistant from two training points.

*Solution.* If the training set is all we know, the best denoiser is a weighted average of the training points $y_i$:

```math
D(x;\sigma)=\sum_i\pi_iy_i,\qquad\pi_i\propto\exp\left(-\frac{\Vert x-y_i\Vert^2}{2\sigma^2}\right).
```

*Step 1: the weights.* Let the path converge to a point $x^{\ast}$, and let $y_k$ be the training point closest to it. By assumption it is the only closest one. Then there is a number $c>0$ such that, near the end, $\Vert x-y_i\Vert^2-\Vert x-y_k\Vert^2\ge c$ for all other $i$. So $\pi_i/\pi_k\le e^{-c/(2\sigma^2)}$. For $\sigma\to0$ this goes to 0. All the weight moves to $y_k$, and $D\to y_k$.

*Step 2: the path follows.* From Exercise 24.9, a path from the fixed level $\sigma_1$ to $\sigma'$ gives $x'$ as $\frac{\sigma'}{\sigma_1}x_1$ plus a weighted average of the values of $D$ on the way. The factors add up to 1. The first factor goes to 0. A value of $D$ at a level $s$ has the weight $\sigma'\thinspace ds/s^2$. So for small $\sigma'$ nearly all the weight lies at levels near $\sigma'$ itself, where $D$ is near $y_k$. Hence $x'\to y_k$.

*In words:* the *perfect* solution of the training task can only repeat training images. Real models make new images because they do *not* learn this solution. The network is limited and smooths between the points.

**Exercise 24.11.** For Gaussian data $x\sim\mathcal N(0,s^2)$ and the path $z_t=(1-t)x+t\epsilon$, find the average velocity $u(z,0,1)$ and show that $\epsilon-u(\epsilon,0,1)\sim\mathcal N(0,s^2)$.

*Solution.* *Step 1: the spread at each time.* Signal and noise are independent, so the variances add: $(1-t)^2s^2+t^2$. At $t=1$ the standard deviation is 1, at $t=0$ it is $s$.

*Step 2: the paths.* All distributions are centred Gaussians. The flow only stretches or compresses the line, and each point keeps its position relative to the spread. So $z_0/s=z_1/1$, that is $z_0=sz_1$.

*Step 3: the average velocity* is the distance divided by the time, which is 1: $u(z,0,1)=z_1-z_0=(1-s)z$.

*Step 4: one jump.* $\epsilon-u(\epsilon,0,1)=\epsilon-(1-s)\epsilon=s\epsilon$. This is distributed as $\mathcal N(0,s^2)$, exactly like the data.

*Compare:* the velocity at $t=1$ is $z-\mathbb E[x]=z$, since the data mean is 0. One Euler step gives $\epsilon-\epsilon=0$ for every noise value. All variety is lost. This small example contains the whole idea of MeanFlow.

### More practice, from easy to hard

I looked for real questions on the web in December 2026. I found preparation pages, not confirmed reports from candidates. One page on generative vision asks how time and noise in flow matching differ from DDPM ([aiinterviewprep](https://aiinterviewprep.substack.com/p/generative-vision-interview-questions-088)). A well-known collection asks for the denoising score matching loss and its intuition ([Aman's AI Journal](https://aman.ai/primers/ai/interview/)). A guide for a research position at Autodesk lists explaining diffusion models ([Dataford](https://dataford.io/interview-guides/autodesk/ai-research-scientist)). Exercises 24.17 and 24.20 use the first two topics. All other questions, and all numbers and solutions, are ours.

**Exercise 24.12 (easy).** Two noising steps use $\beta_1=0.1$ and $\beta_2=0.3$. The clean value is 3 and the total noise is 0.5. Compute $x_2$ and the signal-to-noise ratio.

*Solution.* The signal shares are $0.9$ and $0.7$. Their product is $\bar\alpha_2=0.63$. So $x_2=\sqrt{0.63}\cdot3+\sqrt{0.37}\cdot0.5=2.381+0.304=2.685$. The ratio is $0.63/0.37=1.70$. Do not forget the square roots: the shares are variances, and the values are multiplied by their roots.

**Exercise 24.13 (easy).** Let $a=0.6$, $\sigma=0.8$, $x_t=1.4$, and let the network predict the noise $\hat\epsilon=1$. Compute the clean estimate, the score and the velocity. Check the velocity by going back.

*Solution.* Clean estimate: $(1.4-0.8\cdot1)/0.6=1$. Score: $-1/0.8=-1.25$. Velocity: $0.6\cdot1-0.8\cdot1=-0.2$. Back: $a\thinspace x_t-\sigma v=0.84+0.16=1$. This is the clean estimate again.

**Exercise 24.14 (easy).** In flow matching with a straight path, the noise is $-2$ and the data value is 3. Where is the point at $t=0.4$, and what is the training target? Make one Euler step of length 0.3 with this velocity.

*Solution.* Position: $0.6\cdot(-2)+0.4\cdot3=0$. Target: $3-(-2)=5$, at every time. The step gives $0+0.3\cdot5=1.5$. Check with the formula at $t=0.7$: $0.3\cdot(-2)+0.7\cdot3=1.5$. On a straight line with constant velocity Euler makes no error. The *learned* field is an average over many lines, and there Euler does make errors.

**Exercise 24.15 (easy).** One network call takes 0.05 s and the decoder 0.3 s. A model uses 40 steps with guidance. A distilled model uses 4 steps, and guidance is built in. How much faster is it?

*Solution.* First model: 80 calls, $80\cdot0.05+0.3=4.3$ s. Second: $4\cdot0.05+0.3=0.5$ s. That is 8.6 times faster, not 20 times as the number of calls suggests. The decoder now takes 60 percent of the time. The next improvement must start there.

**Exercise 24.16 (easy).** One paper reports a guidance weight of 6.5 and writes $(1+w)\epsilon_c-w\epsilon_\varnothing$. Our code computes $\epsilon_\varnothing+w(\epsilon_c-\epsilon_\varnothing)$. Which value do we set?

*Solution.* Sort our formula: $w\epsilon_c-(w-1)\epsilon_\varnothing$. The factor of $\epsilon_c$ must be the same, so our $w=1+6.5=7.5$. Check the other one: $w-1=6.5$. Correct.

**Exercise 24.17 (easy, common topic).** How do time and noise in flow matching differ from the original DDPM?

*Solution.* *Time.* DDPM has a fixed number of steps, for example 1,000, and data are at $t=0$. Flow matching has a continuous time from 0 to 1, and in many papers data are at $t=1$. The number of steps is chosen only in sampling. *Noise.* DDPM adds a little noise in each step by a schedule. The variance stays the same, and the end is only approximately pure noise. Flow matching mixes one noise vector and one data vector linearly. At the end it is *exactly* pure noise. The variance is smaller in the middle: with data of variance 1 it is $0.5^2+0.5^2=0.5$ there. *Target:* noise in one case, velocity in the other. *Sampler:* the original DDPM adds fresh noise, a flow follows an ODE.

A strong answer adds what is *not* different. With Gaussian noise each of the two models can be converted into the other, by rescaling the input and the time. The straight path is a special choice of schedule. A strong answer also corrects a common mistake: the training lines are straight, but the learned paths are generally not.

**Exercise 24.18 (easy).** Sampling or plain regression? (a) Metric depth from a stereo camera on a robot. (b) A colour version of a black-and-white photo. (c) The grasp of a cup from any side. (d) The number of people in a photo. (e) A sharp version of a strongly blurred face, for a police report.

*Solution.* (a) Regression, with an estimate of the uncertainty: there is mostly one answer, and time is short. (b) Sampling: a car may be red or blue, and the average is a dull brown. (c) Sampling: the average of a grasp from the left and one from the right hits the cup. (d) Regression or counting detections. (e) Neither should be used as evidence. A generator would invent a plausible face, and that may be another real person. This is a question about honesty more than about models.

**Exercise 24.19 (easy).** A depth model predicts $d=(0,1,2)$. The truth is $(1,4,4)$ m. Find the best scale and shift by least squares, and the mean relative error.

*Solution.* The means are 1 and 3. The scale is $\frac{(-1)(-2)+0\cdot1+1\cdot1}{1+0+1}=1.5$ and the shift $3-1.5\cdot1=1.5$. The fitted values are 1.5, 3 and 4.5. The relative errors are 0.5, 0.25 and 0.125, on average 0.292. Note: this number may not be compared with that of a model that gives metres directly. Here the truth was used to find the scale.

**Exercise 24.20 (medium, common topic).** Write down the loss for denoising score matching and explain it with one example. Why is the loss usually multiplied by $\sigma^2$?

*Solution.* Take a clean $x$ and noise $\epsilon$, and set $\tilde x=x+\sigma\epsilon$. The loss is $\mathbb E\Vert s_\theta(\tilde x)+\epsilon/\sigma\Vert^2$. *Example:* $x=2$, $\sigma=0.5$, $\tilde x=2.6$. The noise part is 0.6, so $\epsilon=1.2$ and the target is $-1.2/0.5=-2.4$. The arrow points back to the clean value.

*Intuition:* "from which direction did the noise come?" For the same noisy point there are several possible clean points. The network learns the average arrow, and this is the score of the noisy data.

*The factor:* the target $-\epsilon/\sigma$ has the size $1/\sigma$. Its square is 10,000 for $\sigma=0.01$ and 0.01 for $\sigma=10$. Without a correction the smallest noise would decide nearly everything. Multiplied by $\sigma^2$, the loss is $\Vert\sigma s_\theta+\epsilon\Vert^2$. Now all levels have a target of size 1. And this is the simple DDPM loss, with $\hat\epsilon=-\sigma s_\theta$.

**Exercise 24.21 (medium).** Data are 0 with probability 0.8 and 4 with probability 0.2. The noise is $\mathcal N(0,1)$, and the path is straight with data at $t=1$. What is the best velocity at $x=1$, $t=0.5$?

*Solution.* *Step 1: which noise belongs to each case?* From $1=0.5x_0+0.5x_1$ we get $x_0=2-x_1$. For data 0 the noise is 2, for data 4 it is $-2$. *Step 2: the weights.* Both noise values are equally probable. So only the data probabilities count: 0.8 and 0.2. *Step 3: the velocities* $x_1-x_0$ are $-2$ and $6$. *Step 4: average:* $0.8\cdot(-2)+0.2\cdot6=-0.4$. The point moves slowly in the direction of 0. No training line has this velocity.

**Exercise 24.22 (medium).** The clean estimate is $\hat x_0=(x_t-\sqrt{1-\bar\alpha}\thinspace\hat\epsilon)/\sqrt{\bar\alpha}$. The noise estimate is wrong by 0.1. How large is the error of $\hat x_0$ for $\bar\alpha=0.5$ and for $\bar\alpha=2.43\cdot10^{-9}$? Name three repairs.

*Solution.* The error is multiplied by $\sqrt{(1-\bar\alpha)/\bar\alpha}$. For 0.5 the factor is 1, and the error stays 0.1. For the second value the factor is about 20,300, and the error is about 2,030. Repairs: limit $\hat x_0$ to the known range of the data; start sampling where some signal is left, for example at $\bar\alpha=0.001$, where the factor is 32; or train with velocity or clean-data prediction. For the second repair the start should then have the right distribution too, and this is not exactly pure noise.

**Exercise 24.23 (medium, coding).** Find the mistakes in this noising function, and write a test that finds them. `x0` has the shape (batch, features), and `t` holds one step per example.

```python
# fragment
def noise_bad(x0, t):
    e = rng.random(x0.shape)
    a = abar[t[0]]
    return np.sqrt(a) * x0 + (1 - a) * e, e
```

*Solution.* There are three. (1) `random` draws *uniform* numbers between 0 and 1. We need `standard_normal`. (2) `t[0]` uses the time of the first example for all. (3) The square root of $1-\bar\alpha$ is missing.

None of them gives an error message, and the training loss will fall. So a statistical test is needed. If we undo the formula, the result must be standard normal, separately at low and at high noise.

```python
# Exercise 24.23: the wrong and the right version of one noising step.
import numpy as np
rng = np.random.default_rng(0); B = 4000
abar = np.linspace(0.99, 0.01, 100)

def noise_bad(x0, t):                       # three mistakes
    e = rng.random(x0.shape)
    a = abar[t[0]]
    return np.sqrt(a) * x0 + (1 - a) * e, e

def noise_good(x0, t):
    e = rng.standard_normal(x0.shape)
    a = abar[t].reshape(-1, 1)              # one number per example
    return np.sqrt(a) * x0 + np.sqrt(1 - a) * e, e

def passes(f):                              # all noise levels in one batch, clean value 1
    t = rng.integers(0, 100, B); x0 = np.ones((B, 8)); x, _ = f(x0, t)
    z = (x - np.sqrt(abar[t])[:, None]) / np.sqrt(1 - abar[t])[:, None]
    low, high = z[t < 50], z[t >= 50]       # after undoing the formula: standard normal at every level
    return all(abs(p.mean()) < 0.03 and abs(p.std() - 1) < 0.03 for p in (low, high))
print("bad version passes:", passes(noise_bad), " good version passes:", passes(noise_good))
assert not passes(noise_bad) and passes(noise_good)
```

Why separately? Mistake (3) may partly hide in an average over all noise levels.

**Exercise 24.24 (medium).** A diffusion classifier has 100 classes. For each pair of image and class we want 100 noise samples. How many calls are that? Now test all classes with 20 samples first and only the best 10 with 80 more. Then explain with these errors why the same noise should be used for all classes: class A has 1.0, 2.0, 3.0, class B has 1.1, 2.2, 3.1.

*Solution.* All at once: $100\cdot100=10{,}000$ calls. In two rounds: $100\cdot20+10\cdot80=2{,}800$. The price is a small risk that the right class is removed in the first round.

*Same noise:* the differences B minus A are 0.1, 0.2 and 0.1. The mean is 0.133, with standard deviation 0.058. A is better each time. If the noise were different for the two classes, we would compare means of 2.0 and 2.13, whose single values vary by about 1. With three samples nobody could see this difference.

**Exercise 24.25 (medium).** A camera adds two pixels: $y=x_1+x_2=2$, without noise. The prior for both is $\mathcal N(0,1)$, independent. Describe the distribution of $(x_1,x_2)$ given $y$. What does this teach about image restoration?

*Solution.* Write the pixels by sum $s=x_1+x_2$ and difference $d=x_1-x_2$. For independent Gaussians with equal variance, sum and difference are independent. The measurement fixes $s=2$ and says *nothing* about $d$. So $d$ keeps its prior distribution $\mathcal N(0,2)$. The result is $x_1=1+d/2$ and $x_2=1-d/2$. Each pixel has mean 1 and variance $2/4=0.5$.

The lesson: a measurement fixes some directions and leaves others completely open. There the image comes from the prior alone. All samples fit $y$ perfectly. So "it agrees with the measurement" does not mean "the details are real".

**Exercise 24.26 (medium).** A robot policy uses flow matching with 16 steps. It passes an obstacle on the left or on the right. To save time, a colleague uses one step, without new training. Now the robot drives into the obstacle. Why? What do you propose?

*Solution.* At the start of the flow the input is pure noise and says nothing about left or right. The best velocity points to the *average* action. One step goes there: straight ahead. This is the same failure as with regression. With several steps the point leaves the middle, and the network sees to which side it tends.

Proposals: try 2, 4 and 8 steps, and measure the success rate, not only the error of the actions. Train a one-step model (MeanFlow, consistency or distribution matching). Start from the last plan instead of pure noise, since the next plan is usually similar. Or use the waiting time: the robot executes the present plan while the next one is computed.

**Exercise 24.27 (medium).** One transformer learns text and images. The text loss is 2.5 nats per token, the image loss is 0.5 per patch value. A colleague says: "The text loss is five times larger, so text dominates." Is this right?

*Solution.* Not necessarily. What changes the weights is the *gradient*, not the value of the loss. One can add a constant to a loss without any effect on training. A noise loss also has a part that no model can remove. And the number of terms matters: how many tokens and patches are in a batch, and does one take sums or means?

I would measure the size of the gradient of each loss in the shared layers, and the angle between the two gradients. If they point in opposite directions, the tasks conflict. Then I would try several weights and judge by the results: text quality and image quality on separate test sets, compared with two specialised models of the same total cost.

**Exercise 24.28 (hard).** 10,000 proteins were generated, 300 passed a computer filter, 96 were tested, and 12 bound to the target. A colleague writes "success rate 12.5 percent". Check the statement and give an interval. Which comparison is missing?

*Solution.* $12/96=12.5$ percent is the rate among the *tested* designs. The 95 percent Wilson interval (Chapter 4) is 7.3 to 20.6 percent. It is not the rate of the generator, because the 96 were selected from 10,000. How were the 96 chosen from the 300, at random or as the best? This must be reported.

The missing comparison: another generator with the *same* filter, the same number of tests and the same laboratory. Otherwise we do not know whether the generator or the filter is responsible. Also say what "bound" means: at which concentration, repeated how often, with which control. And similar designs are not independent, so the interval may be too narrow. One should group similar sequences.

**Exercise 24.29 (hard).** Prior $\mathcal N(0,1)$, noisy state $x_t=ax_0+\sigma\epsilon$ with $a^2+\sigma^2=1$, measurement $y=x_0+n$ with noise variance $\sigma_y^2$. Derive the exact gradient of $\log p(y\mid x_t)$ and compare it with DPS. When is DPS good?

*Solution.* *Step 1: what does the noisy value tell us about the clean one?* Both are Gaussian with variance 1, and their covariance is $a$. So $x_0$ given $x_t$ is Gaussian with mean $ax_t$ and variance $1-a^2=\sigma^2$.

*Step 2: the measurement.* It adds independent noise, so the variances add up: $y$ given $x_t$ is Gaussian with mean $ax_t$ and variance $\sigma_y^2+\sigma^2$.

*Step 3: the gradient* with respect to $x_t$. By the chain rule it is

```math
\frac{a\thinspace(y-ax_t)}{\sigma_y^2+\sigma^2}.
```

*Step 4: compare.* DPS has only $\sigma_y^2$ in the denominator. It is too large by the factor $1+\sigma^2/\sigma_y^2$. This is near 1 only when the diffusion noise is much smaller than the measurement noise, so near the end of sampling. Very exact measurements are the hard case. There the factor becomes huge at high noise, and the sampler can become unstable.

**Exercise 24.30 (hard).** Can a rotation of the noise change the image of a flow model, if the data distribution does not change under rotations? What must hold for the network?

*Solution.* Let $R$ be a rotation. Suppose the velocity field satisfies $v(Rx,t)=Rv(x,t)$. This is called *equivariant*: if the input turns, the arrows turn too. Let $x(t)$ be a path. Then $y(t)=Rx(t)$ has the derivative $R\thinspace v(x,t)=v(Rx,t)=v(y,t)$. So $y$ is a path of the same flow. If the noise is rotated, the result is rotated by the same rotation. The noise $\mathcal N(0,I)$ is equally probable in all directions, so the samples are too. Every rotation of a molecule then has the same probability, as it should.

This holds for the ideal field. A plain network learns it only approximately, from rotated training examples. An equivariant network (Chapter 49) has it built in, but is often slower and more restricted. Which is better is decided by experiment. For ordinary photos we do *not* want it: the sky is usually at the top.

**Exercise 24.31 (hard, coding).** Write a sampler for the setting of Exercise 24.29 with $y=1$ and $\sigma_y^2=0.25$. Compare no guidance, DPS and the exact gradient with the true posterior.

*Solution.* The posterior has mean 0.8 and variance 0.2. The noisy data are $\mathcal N(0,1)$ at every level, so the score of the prior is $-x$. We add the gradient from Exercise 24.29 and use the DDPM step.

```python
# Exercise 24.31: posterior sampling for prior N(0,1), measurement y = x0 + noise of variance 0.25, y = 1.
import numpy as np
def sample(guide, n=40000, steps=1000, y=1.0, vy=0.25, seed=0):
    rng = np.random.default_rng(seed); x = rng.standard_normal(n)
    beta = np.linspace(1e-4, 0.02, steps); ab = np.cumprod(1 - beta)
    for t in reversed(range(steps)):
        a = np.sqrt(ab[t]); prior = -x                      # noisy data are N(0,1) at every level
        extra = {"none": np.inf, "dps": vy, "exact": vy + 1 - ab[t]}[guide]
        score = prior + a * (y - a * x) / extra             # the best clean guess is a*x
        x = (x + beta[t] * score) / np.sqrt(1 - beta[t])
        if t > 0: x = x + np.sqrt(beta[t]) * rng.standard_normal(n)
    return x.mean(), x.var()
for g in ("none", "dps", "exact"): print(f"{g:5s} mean {sample(g)[0]:.3f} variance {sample(g)[1]:.3f}")
print("target mean 0.800 variance 0.200")
m, v = sample("exact"); assert abs(m - 0.8) < 0.02 and abs(v - 0.2) < 0.02
```

Without guidance the samples are the prior: mean 0 and variance 1. The exact gradient gives 0.80 and 0.20. DPS gives a mean of 0.98 and a variance of 0.12. It believes the measurement too much and is too sure of itself. In a report with "uncertainty from several samples" this would be a serious mistake, and no single image would show it.

**Exercise 24.32 (hard, a longer interview case).** "Our new text-to-image model has a better FID than the old one, but users prefer the old one. You have two weeks. What do you do?"

*Solution.* *First, understand the complaint.* I look at pairs of images from both models for the same texts, without knowing which is which. I sort the mistakes: wrong content, broken text and hands, too similar images, wrong style, slow answers. I check whether users saw the same settings: number of steps, guidance, image size.

*Second, question the number.* FID compares two clouds of features. It does not see whether an image fits *its* text. It depends on the number of images, and its features come from a classifier. A lower guidance weight often improves FID, because the variety rises, while users like clear images that follow the text. So maybe the two models were compared at different points of the same trade-off. I draw the whole curve of text agreement against FID for both, over many guidance values.

*Third, search for the cause by exchanging parts.* Old decoder with the new denoiser: is it the latent space? Many steps instead of few: is it the sampler? Averaged weights or raw ones? The same texts with and without the automatic rewriting of prompts?

*Fourth, decide.* I set up a test in which people choose between two images, with real user texts, a random left-right order and separate results for each type of text. If the old model wins at every guidance value, I do not release the new one. If it wins only for some types, I fix these with data or with preference training (Chapter 152). FID stays as an alarm for large errors, but no longer decides alone.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
# The small hand calculations of this chapter.
import numpy as np
near = lambda x, y, tol=6e-4: np.allclose(x, y, atol=tol, rtol=0)

# Two noising steps with beta = 0.2, clean value 2, total noise -1.
al, b1, b2 = 0.8, 0.8, 0.64
assert near(0.8 * 0.2 + 0.2, 0.36) and near(np.sqrt(b2) * 2, 1.6)
x2 = 0.8 * 2 + 0.6 * (-1)
w0, wt = 0.2 * np.sqrt(b1) / 0.36, 0.2 * np.sqrt(al) / 0.36
assert near([w0, wt, 0.2 * 0.2 / 0.36], [0.4969, 0.4969, 0.1111])
assert near(w0 * 2 + wt * x2, 1.4907) and near((x2 + 0.2 / 0.6) / np.sqrt(al), 1.4907)

# Data at -1 and +1: denoiser, noise, score, one DDIM step.
D = np.tanh(0.8 * 0.3 / 0.36); e = (0.3 - 0.8 * D) / 0.6
assert near([D, e, -e / 0.6], [0.5828, -0.2771, 0.4618])
assert near((0.3 + 0.36 * (-e / 0.6)) / 0.8, D)
assert near(np.sqrt(0.8) * D + np.sqrt(0.2) * e, 0.3974)

# Gaussian KL, velocity target, schedule.
assert near((1.4907 - 1.3) ** 2 / (2 * 0.2), 0.0909)
assert near(0.8 * (-1) - 0.6 * 2, -2.0) and near(0.8 * 1.0 - 0.6 * (-2.0), 2.0) and near(0.6 * 1.0 + 0.8 * (-2.0), -1.0)

# Probability flow for data N(0,1) with variance 1+t: factor 2 between t=0 and t=3.
x, n = 1.0, 30000
for k in range(n):
    t = 3 * k / n; x += 3 / n * x / (2 * (1 + t))
assert near(x, 2.0)

# Guidance on noise predictions; tilted density for classes N(+-1,1), w=3.
assert near(0.2 + 3 * (0.5 - 0.2), 1.1)
g = np.linspace(-12, 12, 200001); lp = lambda m: -(g - m) ** 2 / 2
pu = np.logaddexp(lp(1), lp(-1)); q = pu + 3 * (lp(1) - pu); q = np.exp(q - q.max()); q /= q.sum()
m = (g * q).sum(); assert near([m, np.sqrt(((g - m) ** 2 * q).sum())], [1.44, 0.80], 6e-3)

# Convex blurring: compressing 512x512x3 to 64x64x4.
assert 512 * 512 * 3 == 786432 and 64 * 64 * 4 == 16384 and 786432 // 16384 == 48

# Masked diffusion: two equal fair bits; one step, one after the other, the bound.
assert near(2 * 0.5 * 0.5, 0.5)
assert near(np.log(2), 0.6931)

# Sinkhorn by hand: costs 0 and 1, eps 1; GFlowNet tree with rewards 1, 3, 4.
k = np.exp(-1.0); assert near(1 / (1 + k), 0.7311) and near(1 / (1 + np.exp(-10)), 1.0)
assert near([4 / 8, 1 / 4, 3 / 4], [0.5, 0.25, 0.75])

# Depth: mean and median of an ambiguous pixel; scale and shift.
assert near(0.7 * 2 + 0.3 * 10, 4.4)
d, z = np.array([0, .5, 1.]), np.array([2, 3, 5.])
s, b = np.polyfit(d, z, 1); assert near([s, b], [3, 1.8333])
assert near(np.mean(np.abs(s * d + b - z) / z), 0.0759)

# Diffusion classifier with class centres +-1, x = 0.4, final signal-to-noise ratio 4.
la, lb = 0.5 * 4 * 0.6 ** 2, 0.5 * 4 * 1.4 ** 2
assert near([la, lb, 1 / (1 + np.exp(la - lb))], [0.72, 3.92, 0.9608])

# Posterior sampling: prior N(0,1), y = 1 with noise variance 0.25, noisy state x = 0.8 x0 + 0.6 e.
assert near([1 / 1.25, 0.25 / 1.25], [0.8, 0.2])
xt = 0.5; mean, var = 0.8 * xt, 1 - 0.64
exact, dps = 0.8 * (1 - mean) / (0.25 + var), 0.8 * (1 - mean) / 0.25
assert near([exact, dps, dps / exact], [0.7869, 1.92, 2.44])

# Mean velocity: data 1 or 3 at pure noise; one Euler step returns 2.
assert near(0.4 - (0.4 - 2), 2)
# Convergence bound with a constant score error of 0.1 and integral of g^2 equal to 10.
assert near(0.5 * 0.01 * 10, 0.05)
# Bound, weights, solver grid and guided densities of the theory part.
assert near([0.8 / 0.2, 0.64 / 0.36, 0.5 * (4 - 16 / 9), w0 ** 2 / (2 / 9)], [4, 1.7778, 1.1111, 1.1111])
assert near([80 ** (1 / 7), 0.002 ** (1 / 7)], [1.870, 0.412], 1e-3) and near(((80 ** (1 / 7) + 0.002 ** (1 / 7)) / 2) ** 7, 2.5, 0.05)
assert near([1 / 0.625 + 1, 1 / 0.35], [2.6, 2.857])

# Few-step models and other relatives of diffusion.
assert near([1000 / 2 ** 8, 10 * 3 / 5, 2 - 0.7 * 2], [3.9063, 6, 0.6])
assert near(4 / 8 * 3 / 4, 3 / 8) and sum(k * k for k in (1, 2, 3, 4, 5, 6, 8, 10, 13, 16)) == 680
assert near([0.5 / (1 + np.exp(-1)), 0.5 / (1 + np.exp(1))], [0.3655, 0.1345])

# The laboratory failure and the brightness signal of question Q6.
assert near(np.sqrt((1 - 2.43e-9) / 2.43e-9) * 0.1, 2029, 1) and near(np.sqrt(0.999 / 0.001), 31.6, 0.05)
assert near(0.5 * 0.068 * np.sqrt(16384), 4.35, 0.01)

# Practice exercises 24.12 to 24.28.
assert near(np.sqrt(0.63) * 3 + np.sqrt(0.37) * 0.5, 2.6853) and near(0.63 / 0.37, 1.7027)
assert near([(1.4 - 0.8) / 0.6, 0.6 - 0.8, 0.6 * 1.4 + 0.8 * 0.2], [1, -0.2, 1])
assert near([0.6 * -2 + 0.4 * 3, 0.3 * -2 + 0.7 * 3], [0, 1.5]) and near((80 * 0.05 + 0.3) / (4 * 0.05 + 0.3), 8.6)
d, z = np.arange(3.), np.array([1, 4, 4.]); s, b = np.polyfit(d, z, 1)
assert near([s, b, np.mean(np.abs(s * d + b - z) / z)], [1.5, 1.5, 0.2917])
assert near([-0.6 / 0.25, 0.8 * -2 + 0.2 * 6], [-2.4, -0.4])
gap = np.array([0.1, 0.2, 0.1]); assert near([gap.mean(), gap.std(ddof=1)], [0.1333, 0.0577])
p, n, q = 12 / 96, 96, 1.96 ** 2
mid, half = (p + q / 2 / n) / (1 + q / n), np.sqrt(q) / (1 + q / n) * np.sqrt(p * (1 - p) / n + q / 4 / n ** 2)
assert near([mid - half, mid + half], [0.073, 0.206])
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### Interpolants and velocity

**Fundamentals.** A path moves from noise endpoint $a=2$ to target $b=6$ as $x_t=(1-t)a+tb$ with $0\le t\le1$. Compute the midpoint and the velocity.

**Follow-up.** Two paths are equally likely, with endpoints $(0,4)$ and $(4,0)$. A model sees only the midpoint and time and minimizes squared velocity error. What is its optimal prediction at the crossing?

### Worked solutions

**Fundamentals.** The midpoint belongs to $t=1/2$: $0.5\cdot2+0.5\cdot6=4$. The velocity is the change of position per unit of time. We sort the formula by $t$: $x_t=a+t(b-a)$. So the position grows by $b-a=4$ per unit of time, at every time. Check: from 2 in half a time unit with velocity 4 to $2+0.5\cdot4=4$. Correct.

**Follow-up.** Both paths are at $0.5\cdot0+0.5\cdot4=2$ at the midpoint. The first has the velocity $4-0=4$, the second $0-4=-4$. The model sees the same input in both cases, so it can give only one answer $v$. The average squared error is

```math
\frac{(v-4)^2+(v+4)^2}{2}=\frac{2v^2+32}{2}=v^2+16.
```

It is smallest for $v=0$. The best answer is a velocity that *neither* of the two paths has. The remaining error of 16 cannot be removed by training. It is not a sign of a bad model. And the result is still right for the whole: at the crossing equally many points go up and down, so the net flow is zero.

## Further reading

The appendix collection on diffusion and flow matching ([B10](source:B10)) contains three complete treatments: a book-length account of the principles of diffusion models, the MIT 6.S184 notes on flow matching and diffusion, and a tutorial for imaging and vision. *Understanding Deep Learning*, chapter 18 ([B01](source:B01)), gives a careful introduction. Primary sources: Sohl-Dickstein et al. (2015); Ho, Jain, and Abbeel, "DDPM" (2020); Song and Ermon (2019); Song et al., "Score-based generative modeling through SDEs" (2021); Song, Meng, and Ermon, "DDIM" (2021); Vincent (2011) for denoising score matching; Nichol and Dhariwal (2021); Dhariwal and Nichol (2021); Ho and Salimans, "Classifier-free diffusion guidance" (2022); Rombach et al., "Latent diffusion" (2022); Karras et al., "Elucidating the design space" (2022); Salimans and Ho (2022) for progressive distillation and $v$-prediction; Song et al., "Consistency models" (2023); Lipman et al., "Flow matching for generative modeling" (2023); Liu, Gong, and Liu, "Rectified flow" (2023); Albergo and Vanden-Eijnden (2023); Tong et al. (2023) for minibatch OT; Esser et al., "Scaling rectified flow Transformers" (2024). Beyond Gaussian diffusion: Austin et al., "Structured denoising diffusion models in discrete state-spaces" (NeurIPS 2021); Sahoo et al., "Simple and effective masked diffusion language models" (NeurIPS 2024); Shi et al., "Simplified and generalized masked diffusion for discrete data" (NeurIPS 2024); Lou, Meng, and Ermon, "Discrete diffusion modeling by estimating the ratios of the data distribution" (ICML 2024); Nie et al., "Large language diffusion models" (2025); Albergo and Vanden-Eijnden, "Building normalizing flows with stochastic interpolants" (ICLR 2023); Albergo, Boffi, and Vanden-Eijnden, "Stochastic interpolants: a unifying framework for flows and diffusions" (2023); De Bortoli et al., "Diffusion Schrödinger bridge" (NeurIPS 2021); Cuturi, "Sinkhorn distances" (NeurIPS 2013); Tian et al., "Visual autoregressive modeling: scalable image generation via next-scale prediction" (NeurIPS 2024); Li et al., "Autoregressive image generation without vector quantization" (NeurIPS 2024); Bengio et al., "Flow network based generative models for non-iterative diverse candidate generation" (NeurIPS 2021); Malkin et al., "Trajectory balance: improved credit assignment in GFlowNets" (NeurIPS 2022).

On the newer topics of this chapter. Downstream tasks: Ke et al., [Marigold](https://arxiv.org/abs/2312.02145) (2023); Garcia et al., [fine-tuning image-conditional diffusion models is easier than you think](https://arxiv.org/abs/2409.11355) (2024); Xu et al., [GenPercept](https://arxiv.org/abs/2403.06090) (2024); Chen et al., [DiffusionDet](https://arxiv.org/abs/2211.09788) (2022); Li et al., [Diffusion Classifier](https://arxiv.org/abs/2303.16203) (2023); Tang et al., [DIFT](https://arxiv.org/abs/2306.03881) (2023); Chung et al., [diffusion posterior sampling](https://arxiv.org/abs/2209.14687) (2022); Lugmayr et al., [RePaint](https://arxiv.org/abs/2201.09865) (2022); Azizi et al., [synthetic data from diffusion models](https://arxiv.org/abs/2304.08466) (2023). Decisions and mixed models: Janner et al., [Diffuser](https://arxiv.org/abs/2205.09991) (2022); Chi et al., [Diffusion Policy](https://arxiv.org/abs/2303.04137) (2023); Zhou et al., [Transfusion](https://arxiv.org/abs/2408.11039) (2024). Language: Arriola et al., [block diffusion](https://arxiv.org/abs/2503.09573) (2025). Training and few steps: Yu et al., [REPA](https://arxiv.org/abs/2410.06940) (2024); Zheng et al., [representation autoencoders](https://arxiv.org/abs/2510.11690) (2025); Li and He, [JiT](https://arxiv.org/abs/2511.13720) (2025); Geng et al., [Improved Mean Flows](https://arxiv.org/abs/2512.02012) (2025); [Drifting models](https://arxiv.org/abs/2602.04770) (2026).
