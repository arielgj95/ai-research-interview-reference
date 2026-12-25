# Generative adversarial networks and normalizing flows

Suppose you want a model that generates new images. One approach is to give it a random input and train another network to judge whether the result could have come from the training set. This is a generative adversarial network, or GAN. Another approach is to start with a distribution whose density you can compute, then learn an invertible transformation that bends it into the shape of the data. This is a normalizing flow. Its inverse lets you score an observed image as well as generate one.

Both ideas share the first half of the plan. Draw random numbers $z$ from a simple distribution, and push them through a learned function to get a sample $x$. They differ in how the function is trained. A GAN never writes down the probability of $x$. It only asks a second network whether the samples look right. A flow restricts the function so strongly that the probability of every $x$ can be computed exactly, and then it is trained by maximum likelihood, like a Gaussian fitted to data.

You need to know probability at the level of Chapter 3 and backpropagation from Chapter 2. You do not need to have seen a game between two networks. The chapter begins with a game that has three numbers in total and that you can play on paper. We keep that game through the whole GAN half and replace it only where its two outcomes are too few. The flow half follows one layer in the plane in the same way. The programs run on a CPU, most of them in seconds.

One warning belongs at the start. Many statements about GANs assume a *perfect* discriminator, that is, one that has fully solved its task for the present generator. In real training the discriminator is never perfect. We say each time which of the two cases we are in.

## Generative adversarial networks

### The game

**The two players.** The **generator** $G$ is a network that turns random numbers $z$, drawn from a simple distribution such as a standard Gaussian, into a sample $G(z)$. The distribution of its samples is written $p_g$, and the distribution of the real data is written $p_d$. Nobody can compute $p_g(x)$ for a large network. We can only draw from it. Such a model is called **implicit**.

The **discriminator** $D$ is a classifier. It receives one input $x$, which is a real example or a generated one, and returns a number $D(x)$ between 0 and 1. This is its estimate of the probability that $x$ is real. Inside, a network computes a **logit** $a$, any real number, and the **sigmoid** $\sigma(a)=1/(1+e^{-a})$ turns it into a probability.

**A game with three numbers.** The data are balls that are red with probability 3/4 and blue with probability 1/4. The generator has one number $g$, the probability that it makes a red ball. To see it as a function of noise, let $z$ be uniform between 0 and 1, and let $G(z)$ be red if $z< g$ and blue otherwise. The discriminator has two numbers, $D(\text{red})$ and $D(\text{blue})$. The generator should end at $g=3/4$, but nobody tells it so. All it ever learns comes through the discriminator.

**What the discriminator wants.** It should give real inputs a high value and generated inputs a low one. The usual loss of such a classifier is the cross-entropy. A real input costs $-\log D(x)$, and a generated input costs $-\log(1-D(x))$. Making the average loss small is the same as making the following value large:

```math
V(D,G)=\mathbb E_{x\sim p_d}[\log D(x)]+\mathbb E_{z}[\log(1-D(G(z)))].
```

Here $\mathbb E_{x\sim p_d}$ is the average over real examples, and $\mathbb E_z$ is the average over the noise.

*By hand.* The generator starts at $g=0.5$. A discriminator that knows nothing says 1/2 for both colours. Then $V=\log\frac12+\log\frac12=-1.386$. A better one says 0.6 for red and 0.3 for blue. The real part is $0.75\log0.6+0.25\log0.3=-0.684$, and the generated part is $0.5\log0.4+0.5\log0.7=-0.636$. Together this is −1.321, which is higher. So red is a little more suspicious of being real, and this discriminator has noticed it.

**What the generator wants.** It wants to be taken for real, so it wants the opposite: a low $V$. Goodfellow et al. (2014) wrote this as

```math
\min_G\max_DV(D,G).
```

This is a **minimax game**. Read it from the inside to the outside. For a given generator, the discriminator makes $V$ as large as possible. The generator is then chosen so that this largest value is as small as possible. Because one player gains exactly what the other loses, the game is called **zero-sum**. A pair of strategies in which neither player can improve by changing only its own strategy is a **Nash equilibrium**.

**How it is trained.** In practice both networks take small gradient steps in turn. Draw a batch of real examples and a batch of noise. Compute the generated examples. Update the parameters of $D$ to increase $V$, treating the generated examples as fixed inputs. Then draw noise again, send the generated examples through $D$, and update the parameters of $G$. The gradient reaches $G$ by the chain rule *through the discriminator*: how does the output of $D$ change with the image, and how does the image change with the parameters of $G$? The discriminator is therefore not only a judge. Its slope tells the generator in which direction to move each pixel.

### The optimal discriminator and the Jensen-Shannon divergence

**One input at a time.** Fix the generator. Which discriminator is the best? Write $a=p_d(x)$ and $b=p_g(x)$ for the two densities at one particular input $x$. For colours these are probabilities, and for images they are densities with respect to volume. More generally they are densities with respect to a common reference measure $\mu$, which covers both cases. The value is a sum or an integral over $x$, and the contribution of our input is

```math
F(y)=a\log y+b\log(1-y),\qquad y=D(x).
```

We allow every function $D$ with values between 0 and 1. Then the choice at one $x$ does not influence the choice at another, and each $y$ can be optimized alone.

When $a$ and $b$ are both positive, set the derivative to zero: $F'(y)=a/y-b/(1-y)=0$. Multiplying by $y(1-y)$ gives $a(1-y)=by$, so $y=a/(a+b)$. The second derivative $-a/y^2-b/(1-y)^2$ is negative everywhere, so this is the only maximum. If only $a$ is positive, $F$ grows up to $y=1$. If only $b$ is positive, the best choice is $y=0$. The same formula covers these cases:

```math
D^\ast(x)=\frac{p_d(x)}{p_d(x)+p_g(x)} .
```

Where both densities are zero, the choice of $D(x)$ has no effect.

**What it says.** If real and generated examples are shown equally often, $D^\ast(x)$ is the exact probability that $x$ is real, by Bayes' rule. Its logit is $\log\frac{D^\ast}{1-D^\ast}=\log\frac{p_d(x)}{p_g(x)}$. So a classifier trained on samples learns the logarithm of a ratio of two densities, although it sees neither density. This is the reason why the method works at all. The same trick estimates importance weights in Chapter 58.

**The value at the optimum.** Let $m=(p_d+p_g)/2$ be the average of the two distributions. Then $D^\ast=p_d/(2m)$ and $1-D^\ast=p_g/(2m)$. Insert both:

```math
V(D^\ast,G)=\int p_d\log\frac{p_d}{2m}\thinspace d\mu+\int p_g\log\frac{p_g}{2m}\thinspace d\mu .
```

Each logarithm splits into $\log\frac{p_d}{m}-\log2$, and each density integrates to one, so the two terms $-\log2$ come out:

```math
V(D^\ast,G)=\mathrm{KL}(p_d\Vert m)+\mathrm{KL}(p_g\Vert m)-2\log2=2\thinspace\mathrm{JS}(p_d,p_g)-\log4 .
```

Here $\mathrm{KL}(p\Vert q)=\int p\log(p/q)\thinspace d\mu$ is the Kullback–Leibler divergence of Chapter 3, where places with $p=0$ contribute nothing. The **Jensen–Shannon divergence** JS is the average of the two KL divergences to the middle $m$.

**The best generator.** A KL divergence is never negative. One short proof uses $-\log u\ge1-u$ for $u>0$: then $\mathrm{KL}(p\Vert m)=\int p\thinspace(-\log\frac mp)\ge\int_{p>0}(p-m)=1-\int_{p>0}m\ge0$. Equality needs $m=p$ almost everywhere. So the smallest possible value is $-\log4\approx-1.386$, and it is reached only when $p_g=p_d$, provided the generator can represent the data distribution at all. The discriminator then says 1/2 everywhere. It is not broken. There is simply nothing left to tell apart.

**In the colour game.** At $g=0.5$ the best discriminator says $0.75/1.25=0.6$ for red and $0.25/0.75=0.333$ for blue. The value is −1.3187, so the divergence is $(-1.3187+1.3863)/2=0.0338$. At $g=0.25$ it is 0.1308, and at $g=0.75$ it is 0.

**Quick exercise.** Suppose real samples are red with probability 3/4 and blue with probability 1/4. The generator reverses those probabilities. What does the optimum discriminator output?

**Solution.** The red masses add to one, so $`D^\ast(\mathrm{red})=(3/4)/1=3/4`$. Likewise $`D^\ast(\mathrm{blue})=1/4`$. In the red class, there are three real examples per fake example in expectation when the two sources are sampled equally often. The discriminator's red odds are therefore three to one.

### Two rounds of the game by hand

Now the generator moves. Hold $D$ fixed at its best values for $g=0.5$, which are 0.6 and 1/3. The part of $V$ that depends on $g$ is

```math
g\log(1-D(\text{red}))+(1-g)\log(1-D(\text{blue})).
```

Its derivative with respect to $g$ is $\log0.4-\log0.667=-0.511$. The generator goes downhill, so it increases $g$ and makes more red balls. That is right, since the data contain more red. With a step size of 0.2 the new value is $g=0.602$.

The discriminator answers. For $g=0.602$ its best values are $0.75/1.352=0.555$ and $0.25/0.648=0.386$. Both are closer to 1/2. The derivative for the generator is now $\log0.445-\log0.614=-0.321$, and the next step leads to 0.667. The steps become shorter and shorter, and the generator creeps towards 3/4.

**What happens if the discriminator does not answer?** Keep it at the values for $g=0.5$. The derivative $-0.511$ does not contain $g$ at all. It stays the same, and the generator continues until it makes only red balls. It has not learned the data. It has found the one colour that this frozen judge likes best. This tiny failure is the seed of *mode collapse*, which has its own section below.

The program plays both versions. It uses the second kind of generator loss, which the next section explains.

```python
# The colour game: one number for the generator, two for the discriminator.
import numpy as np

data = np.array([0.75, 0.25])


def model(g):
    return np.array([g, 1 - g])


def best_discriminator(g):
    return data / (data + model(g))


def value(g, D):
    return data @ np.log(D) + model(g) @ np.log(1 - D)


def generator_slope(D, kind):
    # Derivative with respect to g while the discriminator stays fixed.
    if kind == "saturating":
        return np.log(1 - D[0]) - np.log(1 - D[1])
    return -(np.log(D[0]) - np.log(D[1]))


for g in (0.25, 0.5, 0.75):
    D = best_discriminator(g)
    v = value(g, D)
    slopes = [generator_slope(D, k) for k in ("saturating", "non-saturating")]
    print(f"g={g:.2f}: D*=({D[0]:.3f}, {D[1]:.3f}), value {v:.4f}, "
          f"JS {(v + np.log(4)) / 2:.4f}, slopes {np.round(slopes, 4)}")


def play(refresh, rounds=200, step=0.02):
    g = 0.5
    D = best_discriminator(g)
    for _ in range(rounds):
        if refresh:
            D = best_discriminator(g)
        g = np.clip(g - step * generator_slope(D, "non-saturating"), 0.001, 0.999)
    return g


print("discriminator kept up to date: g =", round(play(True), 4))
print("discriminator frozen:          g =", round(play(False), 4))
```

| $g$ | best $D$ for red, blue | value $V$ | JS | slope, saturating loss | slope, non-saturating loss |
|---:|---|---:|---:|---:|---:|
| 0.25 | 0.750, 0.250 | −1.1247 | 0.1308 | −1.0986 | −1.0986 |
| 0.50 | 0.600, 0.333 | −1.3187 | 0.0338 | −0.5108 | −0.5878 |
| 0.75 | 0.500, 0.500 | −1.3863 | 0 | 0 | 0 |

With a discriminator that is solved again after every step, the generator ends at 0.75. With a frozen one it runs to 0.999, the limit that the program allows.

### Why optimization is hard

The analysis above says that the right answer is the best point of the game. It does not say that gradient steps find it. Four things go wrong in practice, and the next sections take them one after the other.

First, **saturation**. When the discriminator is sure of itself, the original generator loss is flat, and almost no gradient arrives. A changed loss repairs this, but it also changes what is being minimized.

Second, **disjoint supports**. The *support* of a distribution is the region where it has probability. Real images fill only a thin part of the space of all pixel values, and so do generated ones. If the two parts do not touch, a perfect discriminator exists, the Jensen–Shannon divergence is stuck at $\log2$, and it does not show whether the generator came closer.

Third, the **dynamics of the game**. Two players who each go downhill on their own loss can circle around the solution forever, or even move away from it. For the same reason the loss curves of a GAN say little about the quality of the samples. A generator loss that rises may only mean that the discriminator became stronger.

Fourth, **mode collapse**. The generator may produce a few kinds of samples and leave out the rest.

### The saturating generator loss gives no gradient when it is needed most

**The derivative of the sigmoid.** Let $a$ be the logit for a generated sample, so $D=\sigma(a)$. We need one derivative. From $\sigma(a)=(1+e^{-a})^{-1}$ we get $\sigma'(a)=e^{-a}/(1+e^{-a})^2=\sigma(a)(1-\sigma(a))$, because $e^{-a}/(1+e^{-a})=1-\sigma(a)$.

**Two losses.** In the original game the generator decreases $\log(1-D)$. This is called the **saturating** loss. The alternative is to decrease $-\log D$, the **non-saturating** loss. Both want a large $D$. Their slopes in the logit follow from the chain rule:

```math
\frac{d}{da}\log(1-\sigma(a))=\frac{-\sigma(a)(1-\sigma(a))}{1-\sigma(a)}=-\sigma(a),\qquad
\frac{d}{da}\big(-\log\sigma(a)\big)=-(1-\sigma(a)).
```

| Logit $a$ | $D=\sigma(a)$ | slope, saturating | slope, non-saturating |
|---:|---:|---:|---:|
| −6 | 0.0025 | −0.0025 | −0.9975 |
| −2 | 0.119 | −0.119 | −0.881 |
| 0 | 0.5 | −0.5 | −0.5 |
| 2 | 0.881 | −0.881 | −0.119 |

Look at the first row. Early in training the generator is poor, and the discriminator rejects its samples with ease. The logit is far below zero. The saturating loss then passes back 0.0025, and the other loss 0.9975, about four hundred times more. So the original loss is silent exactly when the generator needs help. The non-saturating loss is strong there and becomes quiet when the sample is already accepted.

This slope is only the first factor. The full gradient for the parameters $\theta$ of the generator is

```math
\frac{\partial\thinspace\text{loss}}{\partial\theta}=\frac{\partial\thinspace\text{loss}}{\partial a}\cdot\frac{\partial a}{\partial x}\cdot\frac{\partial G_\theta(z)}{\partial\theta}.
```

The middle factor is the slope of the discriminator with respect to its input. If the discriminator is flat around the generated sample, the non-saturating loss does not help either. We come back to this when we limit and shape that slope.

**Is it still the same game?** The Jensen–Shannon analysis was made for the minimax form. With the non-saturating loss the two players no longer have exactly opposite goals, so the game is not zero-sum. In the ideal analysis both forms rest at the same point: when $p_g=p_d$ and $D=1/2$ everywhere, the discriminator is flat, and no gradient flows. But on the way there the generator follows a different divergence. The next section finds out which one.

### What the non-saturating and $f$-GAN objectives minimise

**The question.** Suppose the discriminator is perfect for the present generator, and the generator takes one small step on $\mathbb E_{p_g}[-\log D^\ast]$ while $D^\ast$ is held fixed. Of which function is this the gradient?

We write the calculation as a sum over outcomes. For densities, replace the sum by an integral. Let $\theta$ be one parameter of the generator, and let $s(x)=\partial p_g(x)/\partial\theta$ be the change of the probability of $x$. Probabilities always add up to 1, so $\sum_xs(x)=0$. Holding $D^\ast$ fixed, the gradient is

```math
\frac{\partial}{\partial\theta}\sum_xp_g(x)\big(-\log D^\ast(x)\big)=-\sum_xs(x)\log D^\ast(x).
```

**The answer.** Consider twice the KL divergence from the average $m=(p_d+p_g)/2$ to the data, $2\thinspace\mathrm{KL}(m\Vert p_d)=2\sum_xm\log(m/p_d)$. If $p_g$ changes by $s$, then $m$ changes by $s/2$. The product rule gives

```math
\frac{\partial}{\partial\theta}\thinspace2\thinspace\mathrm{KL}(m\Vert p_d)=2\sum_x\frac{s}{2}\Big(\log\frac{m}{p_d}+1\Big)=\sum_xs\log\frac{m}{p_d}.
```

The $+1$ disappeared because the changes $s$ add up to zero. Now $m/p_d=(p_d+p_g)/(2p_d)=1/(2D^\ast)$. So the last sum is $-\sum_xs\log D^\ast-\log2\sum_xs$, and its second part is again zero. What remains is exactly the gradient from above:

```math
\nabla_\theta\thinspace\mathbb E_{p_g}[-\log D^\ast]\Big|_{D^\ast\text{ fixed}}=\nabla_\theta\thinspace2\thinspace\mathrm{KL}(m\Vert p_d).
```

**The older form.** Arjovsky and Bottou (2017) wrote the same quantity as a difference. To see that it is the same, collect the terms with $p_g$ and with $p_d$:

```math
\begin{aligned}
\mathrm{KL}(p_g\Vert p_d)-2\thinspace\mathrm{JS}(p_g,p_d)
&=\sum p_g\log\frac{p_g}{p_d}-\sum p_g\log\frac{p_g}{m}-\sum p_d\log\frac{p_d}{m}\\
&=\sum p_g\log\frac{m}{p_d}+\sum p_d\log\frac{m}{p_d}=2\thinspace\mathrm{KL}(m\Vert p_d).
\end{aligned}
```

The minus sign in front of JS is often explained as "the generator is pushed away from the data". That reading is misleading. The two terms belong together, and their sum is never negative and is zero only for $p_g=p_d$. Shannon et al. (2020) show that non-saturating training approximately minimizes a proper divergence of this kind, and that it resembles the reverse KL divergence.

*Check in the colour game.* At $g=0.5$ the average is $m=(0.625,0.375)$. The derivative of $2\thinspace\mathrm{KL}(m\Vert p_d)$ with respect to $g$ is $\log\frac{0.625}{0.75}-\log\frac{0.375}{0.25}=\log0.5556=-0.5878$. This is the number in the last column of the table above.

**Why it drops modes.** A **mode** is a region where the data are concentrated, for example one breed of dog. Let the data have two equal clusters, $p_d=(0.5,0.5)$, and let the generator serve only the first, $p_g=(1,0)$. Then $m=(0.75,0.25)$. How strongly does each measure complain?

| Measure | value for $p_g=(1,0)$ | cost of leaving out a cluster | cost of inventing samples |
|---|---:|---|---|
| Forward KL, $\mathrm{KL}(p_d\Vert p_g)$, maximum likelihood | infinite | infinite | bounded |
| Reverse KL, $\mathrm{KL}(p_g\Vert p_d)$ | 0.693 | bounded | infinite |
| Twice JS, minimax game | 0.431 | bounded | bounded |
| $2\thinspace\mathrm{KL}(m\Vert p_d)$, non-saturating loss | 0.262 | bounded, and small | infinite |

The third column looks at a place where the data have probability and the generator has none. The fourth looks at a place where the generator has probability and the data have none. The non-saturating loss is the most forgiving about a missing cluster, and very strict about implausible samples. So it prefers a few good kinds of samples to all kinds with some bad ones. This is called **mode-seeking** behaviour, and Chapter 22 draws the pictures for the forward and the reverse KL divergence. It is one reason for missing modes. The dynamics of the game are another.

**$f$-divergences by convex duality.** The Jensen–Shannon divergence came out of one particular classifier loss. The same construction works for a whole family. Let $f$ be a convex function on the positive numbers with $f(1)=0$. The **$f$-divergence** averages $f$ of the density ratio under the second distribution:

```math
D_f(P\Vert Q)=\sum_xq(x)\thinspace f\Big(\frac{p(x)}{q(x)}\Big).
```

If $P=Q$, all ratios are 1 and the result is 0. We cannot compute it for a GAN, because the ratio is unknown. We need a form that uses only averages over samples.

**The convex conjugate, by hand.** For a slope $t$, define $f^\ast(t)=\max_u\thinspace(tu-f(u))$. This is the largest height by which the straight line $tu$ exceeds the curve $f(u)$. Take $f(u)=u\log u$, which belongs to the KL divergence. The derivative of $tu-u\log u$ is $t-\log u-1$, and it is zero at $u=e^{t-1}$. Inserting gives $te^{t-1}-e^{t-1}(t-1)=e^{t-1}$. So $f^\ast(t)=e^{t-1}$.

Because $f^\ast(t)$ is the *largest* value of $tu-f(u)$, every single $u$ satisfies $f(u)\ge tu-f^\ast(t)$. This is **Fenchel's inequality**. It is an equality when $t$ is the slope of $f$ at $u$, that is, $t=f'(u)$. At each $x$, insert $u=p(x)/q(x)$ and let the slope be the output of a function $T(x)$. Multiply by $q(x)$ and add over $x$:

```math
D_f(P\Vert Q)\ \ge\ \mathbb E_P[T(x)]-\mathbb E_Q[f^\ast(T(x))],\qquad\text{with equality for }T^\ast=f'(p/q).
```

The right side contains only averages over samples. So train a network $T$, the **critic**, to make it as large as possible. This gives the $f$-GAN of Nowozin, Cseke and Tomioka (2016). The generator, which is one of the two distributions, then makes the result as small as possible.

*By hand.* Take $p=(0.75,0.25)$ and $q=(0.25,0.75)$. For the KL divergence the exact value is $0.75\log3-0.25\log3=0.549$. The best critic is $T^\ast=1+\log(p/q)=(2.099,-0.099)$. The bound is $0.75\cdot2.099-0.25\cdot0.099-0.25\cdot3-0.75\cdot\frac13=0.549$. It is tight.

**The original GAN is one member.** Choose $f(u)=u\log u-(u+1)\log\frac{u+1}2$. Its slope is $\log\frac{2u}{1+u}$. Setting this equal to $t$ and solving gives the conjugate $f^\ast(t)=-\log(2-e^t)$. Write the critic as $T=\log(2D)$. Then $-f^\ast(T)=\log(2-2D)$, and the bound becomes $\mathbb E_{p_d}\log D+\mathbb E_{p_g}\log(1-D)+\log4$, which is $V(D,G)+\log4$.

The next program tests three members of the family on the colour game and finds each conjugate also by brute force.

```python
# Variational form of three f-divergences on the colour game (p data, q model).
import numpy as np

p, q = np.array([0.75, 0.25]), np.array([0.25, 0.75])
families = {
    "KL(p||q)": (lambda u: u * np.log(u), lambda u: np.log(u) + 1,
                 lambda t: np.exp(t - 1)),
    "KL(q||p)": (lambda u: -np.log(u), lambda u: -1 / u,
                 lambda t: -1 - np.log(-t)),
    "chi-square": (lambda u: (u - 1) ** 2, lambda u: 2 * (u - 1),
                   lambda t: t + t**2 / 4),
}
for name, (f, slope, conjugate) in families.items():
    ratio = p / q
    exact = q @ f(ratio)
    best = slope(ratio)

    def bound(T):
        return p @ T - q @ conjugate(T)

    # The conjugate, found by brute force over u, must agree with the formula.
    u = np.linspace(1e-6, 60, 2_000_001)
    brute = max(best[0] * u - f(u))
    assert abs(brute - conjugate(best[0])) < 1e-6
    print(f"{name:10s} exact {exact:.4f}, best critic {np.round(best, 3)}, "
          f"bound {bound(best):.4f}, bound with critic 0.8 T {bound(0.8 * best):.4f}")
    assert abs(bound(best) - exact) < 1e-12 and bound(0.8 * best) < exact
```

| Divergence | $f(u)$ | conjugate $f^\ast(t)$ | exact | bound with the best critic | bound with 0.8 times that critic |
|---|---|---|---:|---:|---:|
| $\mathrm{KL}(p\Vert q)$ | $u\log u$ | $e^{t-1}$ | 0.5493 | 0.5493 | 0.4915 |
| $\mathrm{KL}(q\Vert p)$ | $-\log u$ | $-1-\log(-t)$, for $t<0$ | 0.5493 | 0.5493 | 0.5262 |
| Chi-square | $(u-1)^2$ | $t+t^2/4$ | 1.3333 | 1.3333 | 1.2800 |

Two practical lessons follow. The conjugate may exist only for some $t$, as in the second row. Then the last layer of the critic must keep its output in the allowed range. And a wrong critic gives a value that is too *small*. The generator can make the bound small in two ways, by matching the data or by finding places where the critic is weak.

**A critic can only see what it can express.** For the KL divergence the bound reads $\mathbb E_PT-\mathbb E_Qe^{T-1}$ and is named after Nguyen, Wainwright and Jordan (**NWJ**). A second bound, by **Donsker and Varadhan**, is $\mathbb E_PT-\log\mathbb E_Qe^T$. For one fixed critic the second is at least as large, because $\log y\le y/e$ for every $y>0$. If we may add a constant to the critic and choose it well, the two become equal (Exercise 23.5). In the laboratory program further below, $P$ is $\mathcal N(1,0.5^2)$ and $Q$ is $\mathcal N(0,1)$, with a true KL divergence of 0.818. Critics of the form $a_0+a_1x$ reach only 0.500, because they see the shift of the mean but not the different width. Critics with an additional $x^2$ contain the true log ratio and reach 0.814 on 200,000 samples from each side.

### Disjoint supports: constant Jensen-Shannon divergence, informative Wasserstein distance

The colour game has only two outcomes, so distance means nothing there. Red is not closer to blue than to green. For images distance matters. An image shifted by one pixel is close to the original. We now need a line.

**The one-point game.** All real data lie at the point 0. The generator has one number $\theta$ and always produces the point $\theta$. Everybody can see what it should do: move to 0. What do the divergences say?

As long as $\theta\ne0$, the two distributions have no point in common. At 0 the ratio $p_d/m$ is $1/(1/2)=2$, and at $\theta$ the ratio $p_g/m$ is 2 as well. Both KL terms are $\log2$, so JS is $\log2=0.693$. This holds for $\theta=10$, for $\theta=1$ and for $\theta=0.001$. The KL divergence is infinite for all of them. Neither measure changes when the generator comes closer, so neither has a useful gradient. Only at $\theta=0$ does JS jump to 0.

The perfect discriminator tells the same story. It says 1 at the point 0 and 0 at the point $\theta$. What it says anywhere else has no influence on its loss, so nothing makes it slope towards the data.

**Why this is the normal case for images.** Real images lie near a **manifold**, a curved surface of much lower dimension than the number of pixels. A generator with 100 noise numbers produces at most a 100-dimensional surface in a space of perhaps 196,608 pixel values. Two such thin surfaces hardly ever overlap in a set that has positive probability, just as two curves in a room usually miss each other. Arjovsky and Bottou (2017) prove statements of this type. In that case a perfect discriminator exists, the Jensen–Shannon divergence is constant, and the generator loss of the minimax game has no gradient.

**Two ways out.** One is to blur both distributions. **Instance noise** (Sønderby et al., 2016) adds Gaussian noise to the real *and* to the generated inputs of the discriminator. Then both have a density everywhere, they overlap, and the noise can be reduced during training. The other way is to use a distance that knows about distance.

### Wasserstein GANs

**Moving earth.** Think of the generated distribution as a pile of earth and of the real one as a hole of the same total size. The **Wasserstein-1 distance**, also called the earth mover's distance, is the smallest amount of work that fills the hole. Work is mass times distance. A transport plan is a joint distribution $\gamma(x,y)$ that says how much mass goes from place $x$ to place $y$. It is called a **coupling**. Everything that leaves $x$ must add up to $p(x)$, and everything that arrives at $y$ must add up to $q(y)$. The set of such plans is $\Pi(p,q)$, and

```math
W_1(p,q)=\inf_{\gamma\in\Pi(p,q)}\mathbb E_{(x,y)\sim\gamma}\Vert x-y\Vert .
```

*In the one-point game* there is only one plan: carry everything from $\theta$ to 0. So $W_1=|\theta|$. It falls steadily as the generator approaches, and its slope is 1 or −1 at every distance. Compare this with the constant $\log2$ above.

*By hand with three places.* The places are 0, 1 and 3. Distribution $p$ has mass 1/2 at 0 and at 1. Distribution $q$ has mass 1/2 at 1 and at 3. One plan shifts everybody by one place: half a unit from 0 to 1, and half a unit from 1 to 3. The work is $0.5\cdot1+0.5\cdot2=1.5$. Another plan leaves the mass at 1 alone and carries half a unit from 0 to 3. The work is $0.5\cdot3=1.5$ as well. No plan is cheaper, as we show in a moment.

**The other side: prices.** We cannot search over all plans for images. A second form of the same number helps. Let $f$ be any function that never changes faster than the distance, $|f(x)-f(y)|\le\Vert x-y\Vert$. Such a function is called **1-Lipschitz**, and the smallest constant $L$ with $|f(x)-f(y)|\le L\Vert x-y\Vert$ is its **Lipschitz constant**. For every plan and every such function,

```math
\mathbb E_p[f(x)]-\mathbb E_q[f(y)]=\mathbb E_{(x,y)\sim\gamma}[f(x)-f(y)]\le\mathbb E_{(x,y)\sim\gamma}\Vert x-y\Vert .
```

The first step only uses that the plan has the right totals. So the difference of the two averages is never larger than the work of any plan. The **Kantorovich–Rubinstein duality** says that the best function reaches the best plan exactly:

```math
W_1(p,q)=\sup_{\Vert f\Vert_L\le1}\ \mathbb E_{x\sim p}[f(x)]-\mathbb E_{x\sim q}[f(x)].
```

Here $\Vert f\Vert_L$ is the Lipschitz constant. We have proved the direction "at most". The equality is the duality theorem of linear programming, applied to the search for a plan.

*In the example* take $f(x)=-x$. The average under $p$ is $-0.5$ and under $q$ it is $-2$. The difference is 1.5. A plan with work 1.5 and a function with difference 1.5 prove each other optimal. The program solves both problems numerically.

```python
# Wasserstein-1 as two linear programs: the cheapest plan and the best critic.
import numpy as np
from scipy.optimize import linprog

places = np.array([0.0, 1.0, 3.0])
p, q = np.array([0.5, 0.5, 0.0]), np.array([0.0, 0.5, 0.5])
cost = abs(places[:, None] - places[None, :])
n = len(places)
# Primal: a plan with n * n entries, row sums p and column sums q.
rows = np.kron(np.eye(n), np.ones(n))
columns = np.kron(np.ones(n), np.eye(n))
plan = linprog(cost.ravel(), A_eq=np.vstack([rows, columns]), b_eq=np.r_[p, q])
# Dual: a value f per place with f_i - f_j <= |x_i - x_j| for every pair.
pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
A = np.array([np.eye(n)[i] - np.eye(n)[j] for i, j in pairs])
b = np.array([cost[i, j] for i, j in pairs])
critic = linprog(q - p, A_ub=A, b_ub=b, bounds=[(-10, 10)] * n)
f = critic.x - critic.x[-1]
print("primal", round(plan.fun, 6), " plan (rows: from, columns: to)")
print(abs(plan.x.reshape(n, n)).round(3))
print("dual  ", round(-critic.fun, 6), " critic values", f.round(3))
assert abs(plan.fun + critic.fun) < 1e-9
```

Both sides give 1.5. The critic values are 3, 2 and 0 at the places 0, 1 and 3, which is $f(x)=3-x$. This is our function plus a constant, and the constant does not matter.

Why not solve the first problem directly in a GAN? For $n$ generated and $n$ real points of equal mass it is a matching problem, and an exact solution costs about $n^3$ operations (Chapter 51 meets the same cost for point clouds). A small batch also gives a poor picture of the full distributions. So GANs take the dual side and learn $f$.

**On a line there is a formula.** Let $F$ and $H$ be the distribution functions of $p$ and $q$, that is, $F(x)$ is the mass of $p$ at or below $x$. Across the point $x$ the net amount $|F(x)-H(x)|$ has to be carried, so

```math
W_1(p,q)=\int|F(x)-H(x)|\thinspace dx .
```

In the example the difference is 0.5 between 0 and 1 and again 0.5 between 1 and 3. This gives $0.5\cdot1+0.5\cdot2=1.5$. The dual side fits too. Integration by parts gives $\mathbb E_pf-\mathbb E_qf=-\int f'(x)(F(x)-H(x))\thinspace dx$. With $|f'|\le1$ this is largest when $f'$ is $-1$ where $F>H$ and $+1$ where $F< H$. So the best critic has slope 1 or −1 wherever something must be carried.

**The Wasserstein GAN** (WGAN; Arjovsky, Chintala and Bottou, 2017) uses the dual form. The discriminator is now called a **critic**, because it no longer gives a probability. It has no sigmoid and may return any real number. It is trained to make $\mathbb E_{p_d}[f]-\mathbb E_{p_g}[f]$ large, and the generator is trained to make $-\mathbb E_z[f(G(z))]$ small, that is, to raise the score of its own samples.

**Why the constraint is needed.** Suppose a critic achieves a difference of $c>0$. Multiply all its values by 100, and the difference is $100c$. Without a limit on the slope there is no best critic. The Lipschitz constraint fixes the scale.

**What changes for training.** The distance stays informative when the critic is good. So one can train the critic for several steps before each step of the generator, and the better critic does not silence the generator. In the one-point game the best critic has slope 1 between the two points, whatever the distance, and the generator feels a constant pull. The abstract of the paper also claims learning curves that are useful for debugging. That holds as long as the critic is close to optimal and the constraint is met.

**Weight clipping.** The original paper enforced the constraint crudely. After each step, every weight of the critic is forced into a small interval, for example from −0.01 to 0.01. This does bound the slope, but at a value that nobody chose. Take a critic with one input, two hidden layers of 32 units and one output. If all weights have size at most $c$, the slope is at most $32^2c^3=1024c^3$. For $c=0.01$ this is 0.001, and for $c=0.1$ it is 1.02. With more layers it becomes tiny or huge very quickly. Gulrajani et al. (2017) report exactly this: gradients that vanish or explode with depth, and critics that learn overly simple functions.

**The gradient penalty.** Their alternative, **WGAN-GP**, adds a term to the loss of the critic:

```math
\lambda\thinspace\mathbb E_{\hat x}\big[(\Vert\nabla_{\hat x}f(\hat x)\Vert-1)^2\big],\qquad\hat x=\epsilon x_{\text{real}}+(1-\epsilon)x_{\text{fake}},\quad\epsilon\text{ uniform on }[0,1].
```

It asks for a slope of length 1 at random points on the line between a real and a generated sample. The paper uses $\lambda=10$ and five critic steps per generator step.

*Why slope exactly 1, and why there?* Look again at the proof of the easy direction. If plan and critic are both optimal, the inequality is an equality, so $f(x)-f(y)=\Vert x-y\Vert$ for every pair that the plan connects. A function that may change by at most 1 per unit of length, and that changes by the full length between $x$ and $y$, must change at rate 1 all along the straight line between them. So a differentiable optimal critic has gradient norm 1 on these lines.

*What is not exact about it.* The penalty uses real and generated samples that were drawn independently. The lines of the best plan connect *matched* pairs, which are unknown. The penalty also acts only at the sampled points, and it is a soft wish and not a hard limit. A critic can exceed slope 1 at some price. Finally, the penalty is defined for each input separately. Batch normalization would make the output for one input depend on the others, so the authors remove it from the critic.

**Four critics on a problem with a known answer.** Real data are $\mathcal N(3,1)$ and generated data are $\mathcal N(0,1)$. The distance is 3, because shifting everything by 3 is optimal. The program trains the same small critic under four rules. The last column divides the gap by the largest slope. This quotient is an honest lower bound for the distance, since dividing a function by its largest slope makes it 1-Lipschitz.

```python
# One critic, four ways to limit it. True distance W1 = 3 between N(3, 1) and N(0, 1).
import torch
from torch import nn

torch.set_num_threads(1)


def train_critic(rule, seed, steps=1500):
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    critic = nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(),
                           nn.Linear(32, 1))
    if rule == "spectral norm":
        for layer in critic:
            if isinstance(layer, nn.Linear):
                nn.utils.parametrizations.spectral_norm(layer)
    adam = torch.optim.Adam(critic.parameters(), 1e-3, betas=(0.0, 0.9))
    for _ in range(steps):
        real = 3 + torch.randn(256, 1, generator=g)
        fake = torch.randn(256, 1, generator=g)
        loss = critic(fake).mean() - critic(real).mean()
        if rule == "gradient penalty":
            mix = torch.rand(256, 1, generator=g)
            x = (mix * real + (1 - mix) * fake).requires_grad_()
            slope, = torch.autograd.grad(critic(x).sum(), x, create_graph=True)
            loss = loss + 10 * ((slope.norm(dim=1) - 1) ** 2).mean()
        adam.zero_grad()
        loss.backward()
        adam.step()
        if rule.startswith("clip"):
            c = float(rule.split()[1])
            with torch.no_grad():
                for w in critic.parameters():
                    w.clamp_(-c, c)
    x = torch.linspace(-3, 6, 901)[:, None].requires_grad_()
    slope, = torch.autograd.grad(critic(x).sum(), x)
    with torch.no_grad():
        real = 3 + torch.randn(100_000, 1, generator=g)
        fake = torch.randn(100_000, 1, generator=g)
        gap = (critic(real).mean() - critic(fake).mean()).item()
    return gap, slope.abs().max().item()


for rule in ("clip 0.01", "clip 0.1", "gradient penalty", "spectral norm"):
    out = torch.tensor([train_critic(rule, seed) for seed in range(3)])
    ratio = (out[:, 0] / out[:, 1]).mean()
    print(f"{rule:17s} gap {out[:, 0].mean():8.4f}  largest slope "
          f"{out[:, 1].max():8.4f}  gap / slope {ratio:.3f}")
```

| Rule | gap $\mathbb E_{\text{real}}f-\mathbb E_{\text{fake}}f$ | largest slope | gap divided by slope |
|---|---:|---:|---:|
| Clip at 0.01 | 0.0009 | 0.0005 | 1.96 |
| Clip at 0.1 | 0.68 | 0.49 | 1.46 |
| Gradient penalty | 3.43 | 1.22 | 2.85 |
| Spectral normalization (next section) | 3.00 | 1.00 | 3.00 |

With clipping at 0.01 the generator would receive a pull of at most 0.0005. The gradient penalty gives a pull of the right size, but its raw gap of 3.43 is *larger* than the true distance, because the slope is above 1 in places. So the critic loss of a WGAN-GP is not a certified distance. All numbers are averages over three seeds of a problem with one dimension. They illustrate the mechanism and do not rank the methods for images.

The next program is the laboratory for the last three sections. It checks the gradient identity of the non-saturating loss on a space with 12 points, the two bounds for the KL divergence, and the formula on the line together with its critic.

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

The gradient of the non-saturating loss agrees with that of $\mathrm{KL}(p_g\Vert p_d)-2\thinspace\mathrm{JS}$ to about $2\times10^{-10}$. The linear critics reach 0.500 and the quadratic ones 0.814 of the true 0.818. And for a normal sample against a sample from a Gamma distribution, the integral of $|F-H|$, the library function and the critic with slopes ±1 all give 1.9954.

### Check who receives a gradient

Two bookkeeping errors spoil many first GAN programs. Both concern the question of which numbers are treated as constants.

In a discriminator update, the generated batch is a temporary input. **Detach** it, so that the loss changes only the discriminator and no work is wasted on the generator. In a generator update, keep the discriminator's computation differentiable with respect to the generated input, but do not change its parameters. If you evaluate the discriminator inside a block that disables all gradient recording, the generator also loses its gradient.

**The gradient penalty needs a derivative of a derivative.** The penalty contains $\nabla_xf(x)$, which is itself the result of a backward pass. To train the critic with it, we must know how this gradient changes with the weights. So the backward pass has to be recorded as a computation of its own. In PyTorch that is the option `create_graph=True` (Chapter 2 explains second-order derivatives in detail).

*By hand.* Choose the linear critic $f(x)=w^\top x$ with $w=(3,4)$. Its input gradient is $w$ at every point, with length 5. With a coefficient of 2 the penalty is $2(5-1)^2=32$. Now the derivative with respect to the weights. The length $\Vert w\Vert$ has the gradient $w/\Vert w\Vert=(0.6,0.8)$. The chain rule gives $2\cdot2(5-1)\cdot(0.6,0.8)=(9.6,12.8)$. A step against this gradient makes $w$ shorter, as it should be. If the input gradient is computed without `create_graph=True`, PyTorch treats it as a constant, and this whole update is missing. The program still runs, which makes the error hard to notice.

A nonlinear critic has a different gradient at each point, and the penalty samples only some of them. So even a small observed penalty gives no global bound on the slope. The formula and the sampling rule are in [Gulrajani et al., Improved Training of Wasserstein GANs, §4](https://papers.neurips.cc/paper/2017/file/892c3b1c6dccd52936e27cbd0ff683d6-Paper.pdf#page=4).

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

The first half checks the 32 and the (9.6, 12.8), and it checks that the detached generated batch received nothing. The second half is a generator step for a critic that rejects a sample with an enormous margin. The logit is −500. Computed as a probability first, this would be 0, and its logarithm would be infinite. The combined function `binary_cross_entropy_with_logits` stays finite, and the sample receives the gradient (750, 1000), while the critic's weights receive none.

### Spectral normalization and other regularizers

**The slope of a network.** A linear layer $x\mapsto Wx$ stretches a vector by at most the factor $\sigma_{\max}(W)$, the largest singular value of $W$. This number is called the **spectral norm**, and it is the Lipschitz constant of the layer. ReLU and leaky ReLU never stretch a difference, because their slopes are at most 1 in size. If one layer stretches by at most 2 and the next by at most 3, both together stretch by at most 6. So the product of the spectral norms bounds the slope of the whole network.

**Spectral normalization** (Miyato et al., 2018) uses $W/\sigma_{\max}(W)$ in place of $W$ in every layer of the discriminator. Each layer then has Lipschitz constant 1, and so has the network.

**Power iteration.** Computing all singular values in every training step would be expensive. We need only the largest. Start with a vector $u$, and repeat

```math
v\leftarrow\frac{W^\top u}{\Vert W^\top u\Vert},\qquad u\leftarrow\frac{Wv}{\Vert Wv\Vert},\qquad\sigma_{\max}\approx u^\top Wv .
```

Two half steps together multiply $u$ by $WW^\top$. Each repetition enlarges the direction of the largest singular value more than the others, and after some repetitions only this direction is left (Chapter 1 gives the proof).

*By hand.* Let $`W=\begin{pmatrix}3&0\cr4&5\end{pmatrix}`$ and start with $u=(1,0)$. Then $W^\top u=(3,0)$, so $v=(1,0)$. Next $Wv=(3,4)$ with length 5, so the first estimate is 5 and $u=(0.6,0.8)$. Second round: $W^\top u=(5,4)$, with length 6.403, so $v=(0.781,0.625)$. Then $Wv=(2.343,6.247)$, with length 6.672. The exact value is $\sqrt{45}=6.708$. After two rounds the error is about half a percent.

**One round per training step is enough**, because the weights change little from step to step. The vector $u$ is stored and used as the start of the next round. The next program shows this for a matrix that drifts slowly.

```python
# Power iteration for the spectral norm: by hand, warm-started, and for a convolution.
import torch
from torch.nn import functional as F

W = torch.tensor([[3.0, 0.0], [4.0, 5.0]], dtype=torch.float64)
exact = torch.linalg.matrix_norm(W, 2)
u = torch.tensor([1.0, 0.0], dtype=torch.float64)
estimates = []
for _ in range(4):
    v = F.normalize(W.T @ u, dim=0)
    u = F.normalize(W @ v, dim=0)
    estimates.append(round((u @ W @ v).item(), 4))
print("hand example:", estimates, "exact", round(exact.item(), 4))

# One step per update is enough because the weights change slowly.
torch.manual_seed(0)
W = torch.randn(64, 32)
u = F.normalize(torch.randn(64), dim=0)
ratios = []
for step in range(300):
    W = W + 0.003 * torch.randn(64, 32)
    v = F.normalize(W.T @ u, dim=0)
    u = F.normalize(W @ v, dim=0)
    ratios.append((u @ W @ v / torch.linalg.matrix_norm(W, 2)).item())
print("estimate / exact after 1, 10, 100, 300 updates:",
      [round(ratios[k - 1], 4) for k in (1, 10, 100, 300)])

# A convolution is a bigger matrix than its reshaped kernel.
kernel = torch.ones(1, 1, 3, 3) / 3
reshaped = torch.linalg.matrix_norm(kernel.reshape(1, -1), 2)
size = 12


def convolve(x):
    return F.conv2d(x.reshape(1, 1, size, size), kernel, padding=1).reshape(-1)


operator = torch.func.jacrev(convolve)(torch.zeros(size * size))
print("kernel as a 1 x 9 matrix:", round(reshaped.item(), 4), " true operator:",
      round(torch.linalg.matrix_norm(operator, 2).item(), 4))
```

| Situation | estimate |
|---|---|
| Hand example, rounds 1 to 4 | 5, 6.6717, 6.7077, 6.7082 (exact 6.7082) |
| Drifting matrix, estimate divided by exact value | 0.756 after 1 update, 0.996 after 10, 1.000 after 100 |
| Convolution: kernel written as a 1 × 9 matrix | 1.0 |
| The same convolution as a full linear map on a 12 × 12 image | 2.885 |

Two limits belong to an honest answer. First, the estimate approaches the true value from *below*, so before it has settled the layer is slightly steeper than 1. Second, for a convolution the common implementation reshapes the kernel into a matrix and takes the norm of that. Miyato et al. do the same. It is a useful size, but it is not the norm of the convolution as a map on images. A 3 × 3 kernel with all entries 1/3 has a reshaped norm of 1, but it stretches a constant image by almost 3. So spectral normalization *controls* the slope of a convolutional discriminator, but the product of the numbers is not a certificate. A product bound is also often far too large, because the directions of maximal stretch of neighbouring layers rarely line up.

Why does it help? A discriminator with uncontrolled slopes gives the generator either no direction or a violent one. With limited slopes the push stays moderate. This is useful for the standard loss as well as for the Wasserstein loss. It costs little, since no second backward pass is needed.

**The $R_1$ penalty.** Mescheder, Geiger and Nowozin (2018) punish every slope of the discriminator at *real* data points:

```math
R_1=\frac\gamma2\thinspace\mathbb E_{x\sim p_d}\big[\Vert\nabla_xD(x)\Vert^2\big].
```

Here $D(x)$ is the output before the sigmoid. The target is slope 0 and not slope 1, so this is called a **zero-centred** penalty. The idea: when the generator has reached the data, there should be no force left on it. A penalty that asks for slope 1 keeps pushing even then. The $R_2$ penalty is the same average over *generated* points. The section on game dynamics shows by calculation why such a term produces convergence.

**Label smoothing.** Use the target 0.9 in place of 1 for real samples. The best discriminator becomes $0.9\thinspace p_d/(p_d+p_g)$. It never becomes completely sure, so its logits stay finite. The smoothing should be **one-sided**. If the target for generated samples were 0.1, the best answer would be $(0.9\thinspace p_d+0.1\thinspace p_g)/(p_d+p_g)$. In a region with generated samples and no real data this is 0.1 and not 0, and the wrong samples there are criticized less.

**Other losses.** The table collects the common choices. The logit or critic value is $a$ for a real and $b$ for a generated sample, and $\mathrm{softplus}(u)=\log(1+e^u)$, so $-\log\sigma(a)=\mathrm{softplus}(-a)$ and $-\log(1-\sigma(b))=\mathrm{softplus}(b)$. The last column says what the generator minimizes if the critic is optimal.

| Loss | the discriminator minimizes | the generator minimizes | meaning for the generator |
|---|---|---|---|
| Minimax | softplus(−a) + softplus(b) | −softplus(b) | twice JS |
| Non-saturating | the same | softplus(−b) | $2\thinspace\mathrm{KL}(m\Vert p_d)$ |
| Least squares | $(a-1)^2+b^2$ | $(b-1)^2$ | a chi-square type of divergence for suitable targets |
| Hinge | max(0, 1 − a) + max(0, 1 + b) | −b | twice the total variation, up to a constant |
| Wasserstein | b − a, with limited slope | −b | $W_1$ |
| Relativistic pairs | softplus(b − a) | softplus(a − b) | in its minimax form, a JS divergence of *pairs* |

*The hinge row, derived.* At one $x$ the discriminator maximizes $-p_d\max(0,1-y)-p_g\max(0,1+y)$. Between $y=-1$ and $y=1$ this is $y(p_d-p_g)-p_d-p_g$, a straight line in $y$. So the best choice is $y=1$ where $p_d>p_g$ and $y=-1$ where $p_d< p_g$. The generator minimizes $-\sum_xp_g(x)D^\ast(x)$. The value of the discriminator's game is $-2\sum_x\min(p_d,p_g)$, and this equals $2\thinspace\mathrm{TV}-2$. The **total variation** TV is half the sum of $|p_d-p_g|$. With $D^\ast$ held fixed, the generator's gradient is exactly that of $2\thinspace\mathrm{TV}$. The hinge loss ignores samples that are already beyond the margin, as in a support vector machine (Chapter 8). It is usually combined with a penalty or with normalization.

**Relativistic losses.** The classic discriminator judges each sample alone: is this one real? The **relativistic** discriminator (Jolicoeur-Martineau, 2018) compares two samples: is this real one more realistic than this generated one? The loss of the pair is $\mathrm{softplus}(b-a)$. What is the best discriminator? Imagine that somebody shows you a pair in random order, and you must say which one is real. By Bayes' rule the odds that the first is real are

```math
\frac{p_d(x)\thinspace p_g(y)}{p_g(x)\thinspace p_d(y)}=\frac{p_d(x)/p_g(x)}{p_d(y)/p_g(y)} .
```

The logarithm of these odds is a difference of two terms, one for each sample. So the best $D$ is again $\log(p_d/p_g)$, now plus an arbitrary constant, because only differences count. The smallest average loss is $\log2-\mathrm{JS}$, where this JS compares the pairs (real, generated) with the pairs (generated, real). In the colour game at $g=0.25$ this JS is 0.2300, larger than the 0.1308 for single samples, since two samples show more than one.

There is one important practical difference. In the classic loss a single threshold separates all real samples from all generated ones. Once a generated sample is past the threshold, the loss is content, wherever the sample is. In the relativistic loss each generated sample is compared with real samples from all over the data. Sun et al. (2020) prove for the loss on a finite data set that separate judging has exponentially many bad basins, which appear as mode collapse, and that pairing has none. This is a statement about the shape of the loss. It does not say that gradient steps converge, and without a penalty they need not.

### Regularisers and architectures, derived

**The discriminator can memorize.** With few training images the discriminator learns them by heart. It then rejects everything else, including good generated images, and its advice becomes useless. The signs are a discriminator that is very sure on training images and unsure on *held-out real* images, and an FID that improves first and then gets worse.

**Augmentation that does not leak.** For a classifier we would flip, crop and recolour the training images. For a GAN this has a trap. If only the real images are augmented, the generator learns to produce flipped and recoloured images, because they now belong to the "real" data. The remedy is to apply the same random transformation $T$ to *every* image that the discriminator sees, real or generated, and to send the generator's gradient through $T$. This is the idea of **DiffAugment** (Zhao et al., 2020) and of **adaptive discriminator augmentation**, ADA (Karras et al., 2020).

Is that enough? Write $T_\ast p$ for the distribution that results when samples of $p$ are transformed by $T$. The discriminator compares $T_\ast p_d$ with $T_\ast p_g$. At the best point they are equal. We need that this implies $p_d=p_g$. So the map from $p$ to $T_\ast p$ must be one-to-one. Then the augmentation is called **non-leaking**.

*By hand.* Suppose an image has only two orientations, upright and upside down. The data are upright with probability $q$. The augmentation is used with probability $r$, and it then picks an orientation at random. The transformed share of upright images is $q'=(1-r)q+r/2$. For $r<1$ we can solve for $q$, so equal $q'$ means equal $q$, and nothing leaks. For $r=1$ we get $q'=1/2$ for every $q$. All information is destroyed, and the generator may produce images upside down. For $r=0.9$ the formula still works, but a difference of 0.1 between data and generator shrinks to 0.01, and the discriminator may not notice it.

This matches what Karras et al. found. In theory every probability below 1 is safe for many transformations. In their experiments leaks are unlikely as long as the probability stays below 0.8. ADA starts at zero and adjusts the probability during training by a measure of how strongly the discriminator overfits.

### When do gradient methods for the game converge?

**The smallest example that goes wrong.** Two players have one number each. The first chooses $\theta$ and wants the product $\theta\psi$ to be small. The second chooses $\psi$ and wants it to be large. The only point where both are content is $(0,0)$. This is the **bilinear game**. The slopes are $\psi$ for the first player and $\theta$ for the second. With step size $h$, both move at the same time:

```math
\theta_{\text{new}}=\theta-h\psi,\qquad\psi_{\text{new}}=\psi+h\theta .
```

This is **gradient descent–ascent**, GDA. *By hand* with $h=1$ from $(1,0)$: the next points are $(1,1)$, $(0,2)$ and $(-2,2)$. The distances from the solution are 1, 1.41, 2 and 2.83. The point circles outwards. A smaller step does not cure this. The new squared distance is

```math
(\theta-h\psi)^2+(\psi+h\theta)^2=(1+h^2)(\theta^2+\psi^2),
```

because the mixed terms cancel. The factor $1+h^2$ is above 1 for every step size.

Compare ordinary minimization. There, one function goes down in every small step. Here each player's step is right for itself, but it changes the problem of the other. The arrows of the two slopes form a whirl. They are not the slopes of any single landscape.

**A test with eigenvalues.** Put all parameters into one vector $x=(\theta,\psi)$. Let $L$ be the function that the first player lowers and the second raises, and collect the directions in the field $v(x)=(\nabla_\theta L,-\nabla_\psi L)$. Then GDA is $x\leftarrow x-hv(x)$. Near a solution $x^\ast$ the field is approximately linear, $v(x)\approx J(x-x^\ast)$, where $J$ is the matrix of derivatives of $v$. The error $e=x-x^\ast$ is multiplied by $I-hJ$ in every step.

If $J$ has the eigenvalue $\mu$, then $I-hJ$ has the eigenvalue $1-h\mu$. The error dies out if and only if all these numbers have size below 1. The eigenvalues of a game may be complex, $\mu=\alpha+i\beta$. Then

```math
|1-h\mu|^2=(1-h\alpha)^2+h^2\beta^2=1-2h\alpha+h^2(\alpha^2+\beta^2)<1
\iff\alpha>0\ \text{ and }\ h< \frac{2\alpha}{\alpha^2+\beta^2}.
```

This is the condition of Mescheder, Nowozin and Geiger (2017). The real part $\alpha$ pulls towards the solution. The imaginary part $\beta$ rotates around it. If the real part is zero, no step size works. If it is small compared with the rotation, only tiny steps work.

*The bilinear game again.* Here $`J=\begin{pmatrix}0&1\cr-1&0\end{pmatrix}`$. The eigenvalues solve $\mu^2+1=0$, so they are $\pm i$. There is rotation and no pull.

*With a little curvature.* Take $L=\frac a2\theta^2+b\theta\psi-\frac c2\psi^2$ with $a=c=0.1$ and $b=1$. Each player now has a bowl of its own. The matrix is $`\begin{pmatrix}0.1&1\cr-1&0.1\end{pmatrix}`$, with eigenvalues $0.1\pm i$. The largest step is $2\cdot0.1/(0.01+1)=0.198$. In the program below, a step at 0.9 times this limit converges (distance 0.0047 after 3,000 steps), and at 1.1 times the limit it diverges (distance 679).

**Repairs that change the algorithm.** *Alternating updates* let the second player already see the new value of the first. In the bilinear game one round then has determinant 1. The points stay on a closed curve, and neither escape nor arrive.

The *extragradient* method looks ahead. It takes a trial step, computes the slopes there, goes back, and makes the real step with those slopes: $x_{1/2}=x-hv(x)$ and $x\leftarrow x-hv(x_{1/2})$. For a linear field one round multiplies the error by $I-hJ+h^2J^2$. In the bilinear game $J^2=-I$, so the eigenvalues are $1-h^2\mp ih$, with squared size $(1-h^2)^2+h^2=1-h^2+h^4$. This is below 1 for $0< h<1$. *By hand* with $h=0.5$ from $(1,0)$: the trial point is $(1,0.5)$. The slopes there give the step to $(0.75,0.5)$, at distance 0.90. The look-ahead supplied the pull that was missing.

*Optimistic* GDA uses the previous slope as a prediction of the next one: $x_{t+1}=x_t-2hv(x_t)+hv(x_{t-1})$. This is almost as good and needs no second evaluation. Daskalakis et al. (2017) prove convergence for bilinear games, and Gidel et al. (2018) develop the look-ahead view for GANs.

*Averaging* is an older idea. When the points circle around the solution without running away, their average lies near the centre. Chapter 31 shows that in a zero-sum game two players with no-regret strategies reach a Nash equilibrium *in the average over time*, although the present strategies may never settle. For networks this argument is only a guide, because the average of two sets of weights is not the average of the two functions. In practice one keeps an exponential moving average of the generator's weights and draws the final samples from it.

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

| Method, $h=0.1$, 1,000 steps from distance 1 | factor per step | final distance |
|---|---:|---:|
| Simultaneous GDA | 1.00499 | 144.8 |
| Alternating | 1.00000 | 0.98 |
| Extragradient | 0.99504 | 0.0069 |
| Optimistic GDA | 0.99494 | 0.0063 |

**From the toy to a GAN: the one-point game as a dynamic.** Real data at 0, generated data at $\theta$, and a linear discriminator with the logit $\psi x$. At the real point the logit is always 0. This model is known as the **Dirac-GAN** (Mescheder, Geiger and Nowozin, 2018), after the name of a distribution at a single point. The discriminator raises $\log(1-\sigma(\psi\theta))$, whose slope in $\psi$ is $-\sigma(\psi\theta)\theta$. The generator raises the logit of its sample, which increases with $\theta$ if $\psi>0$. Near the solution $\theta=\psi=0$ the sigmoid is 1/2, so the field is

```math
J=\begin{pmatrix}0&-\frac12\cr\frac12&0\end{pmatrix},\qquad\mu=\pm\tfrac i2 .
```

Again there is only rotation. The generator moves left, the discriminator tilts, the generator overshoots, and the discriminator must turn around. Mescheder et al. show that this is not an accident of the toy. Unregularized training converges locally when both distributions have densities, but the proof breaks down when they lie on thin sets, as images do.

**The penalty adds the pull.** The $R_1$ penalty is $\frac\gamma2$ times the squared slope of the logit at the real point. That slope is $\psi$. So the discriminator pays $\frac\gamma2\psi^2$, and the term $-\gamma\psi$ enters its update. It acts like friction. The matrix gets $\gamma$ in its lower right corner, and the eigenvalues solve

```math
\mu^2-\gamma\mu+\tfrac14=0\quad\Longrightarrow\quad\mu=\frac{\gamma\pm\sqrt{\gamma^2-1}}2 .
```

For $\gamma<1$ this is $\frac\gamma2$ plus an imaginary part: pull and rotation. For $\gamma=1$ both eigenvalues are 1/2, and the rotation is gone. For $\gamma=2$ they are 0.134 and 1.866. The small one now makes the approach slow, because the discriminator is so stiff that it reports too late where the generator is. So more penalty is not always better.

```python
# The one-point game: data at 0, generator at theta, critic D(x) = psi * x.
import numpy as np


def sigmoid(a):
    return 1 / (1 + np.exp(-a))


def play_point_game(loss, h=0.1, critic_steps=1, critic_rate=1.0, gamma=0.0,
                    steps=2000):
    theta, psi = 1.0, 0.0
    for _ in range(steps):
        for _ in range(critic_steps):
            # Uphill direction of the critic: it wants a low score at theta.
            up = -theta if loss == "wasserstein" else -sigmoid(psi * theta) * theta
            if loss == "wasserstein + unit slope":
                up = -theta - 2 * (abs(psi) - 1) * np.sign(psi)
            psi += h * critic_rate * (up - gamma * psi)
        # The generator raises its score psi * theta.
        gain = 1.0 if loss.startswith("wasserstein") else sigmoid(-psi * theta)
        theta += h * gain * psi
    return np.hypot(theta, psi)


runs = {
    "classic loss, no penalty": dict(loss="classic"),
    "classic, 5 critic steps": dict(loss="classic", critic_steps=5),
    "classic, critic rate x 10": dict(loss="classic", critic_rate=10.0),
    "wasserstein, no penalty": dict(loss="wasserstein"),
    "wasserstein + unit slope, 5": dict(loss="wasserstein + unit slope",
                                        critic_steps=5),
    "classic + R1": dict(loss="classic", gamma=1.0),
    "wasserstein + R1": dict(loss="wasserstein", gamma=1.0),
}
for name, options in runs.items():
    print(f"{name:28s} distance to the solution {play_point_game(**options):.2e}")

# Largest eigenvalue size of one simultaneous step near the solution.
for gamma in (0.0, 0.3, 1.0, 2.0):
    J = np.array([[0, -0.5], [0.5, gamma]])
    step = np.eye(2) - 0.1 * J
    print(f"gamma {gamma}: eigenvalues of J {np.round(np.linalg.eigvals(J), 3)}, "
          f"size after one step {max(abs(np.linalg.eigvals(step))):.4f}")
```

| Rule, $h=0.1$, 2,000 rounds from distance 1 | final distance |
|---|---:|
| Classic non-saturating loss | 0.20 |
| The same, 5 discriminator steps per round | 0.15 |
| The same, discriminator rate 10 times larger | 0.09 |
| Wasserstein loss without constraint | 1.02 |
| Wasserstein loss with "slope 1" penalty, 5 critic steps | 2.00 |
| Classic loss with $R_1$, $\gamma=1$ | about $10^{-35}$ |
| Wasserstein loss with $R_1$, $\gamma=1$ | about $10^{-46}$ |

Read three things from this table. The Wasserstein loss alone does not converge, and neither does WGAN-GP with a fixed number of critic steps. The critic is asked to have slope 1 even at the solution, so it always pushes. This is a result of Mescheder et al. The classic non-saturating loss creeps inwards, but at an ever slower pace. The linear test cannot see this, because for alternating steps its factor is exactly 1. The curvature of the sigmoid supplies a tiny pull, and the authors prove a merely logarithmic speed for it. With $R_1$ both losses converge fast.

**Two time scales.** Heusel et al. (2017) give the discriminator a larger learning rate than the generator, called TTUR, the two time-scale update rule. If the generator is slow enough in comparison, it sees a discriminator that has already adapted, and the authors prove convergence to a local Nash equilibrium under stated assumptions. A faster discriminator alone is no cure, though. In the one-point game a rate that is $r$ times larger changes the eigenvalues from $\pm\frac i2$ to $\pm\frac i2\sqrt r$. They stay imaginary. The assumptions of the theorem include that the discriminator would settle if the generator stood still, and in the one-point game without a penalty it does not.

**What the theory does and does not say.** Nagarajan and Kolter (2017) prove local stability for small simultaneous steps of the traditional GAN under suitable conditions, and they show that the Wasserstein GAN can run in a cycle near the solution. All these theorems speak about a neighbourhood of a solution that the networks can represent. They do not say that training reaches the neighbourhood.

**R3GAN.** Huang et al. (2025) use this theory as a construction plan. They take the relativistic pair loss for diversity and add *both* zero-centred penalties, $R_1$ on real and $R_2$ on generated data. They prove that the pair loss with one of the penalties is locally convergent, and that without a penalty it may not converge. In their experiments one penalty was still not enough. On a data set with 1,000 known modes, training with $R_1$ alone diverged for the classic and for the relativistic loss. The reason they give is that early in training the penalty at real points hardly affects the discriminator at generated points, and there its gradient exploded. With both penalties, the classic loss found 693 modes and the relativistic one all 1,000. With this loss they removed the special tricks of StyleGAN2, replaced its network by a modern convolutional one, and report better FID than StyleGAN2 on several data sets.

### Mode collapse

**What it looks like.** The generator produces only a few distinct outputs, and each of them fools the present discriminator. If the discriminator then learns to reject them, the generator jumps to other modes, and the two chase each other. One speaks of **mode collapse** when nearly all samples look alike, and of **mode dropping** when some kinds of data are never generated. Mode dropping is easy to overlook, because each single image looks good.

We have already met three contributions. The non-saturating objective charges little for a missing cluster. The updates of the two players can circle. And the discriminator that judges the generator is only the present one, not the best one.

Several remedies let the discriminator see more than one sample at a time. **Minibatch discrimination** (Salimans et al., 2016) gives each sample additional features that say how similar the other samples in its batch are. The **minibatch standard deviation** (Karras et al., 2017) is a simpler version. For each feature, compute the standard deviation over the batch, average these numbers to a single value, and append it as one more feature map near the end of the discriminator. If all generated samples are alike, this number is small, and the batch is easy to recognize as generated. **Feature matching** (Salimans et al., 2016) trains the generator to reproduce the average inner features of real data in place of a high score for each single sample. **Unrolled GANs** (Metz et al., 2016) let the generator look at how the discriminator *would* respond after some more steps.

**Two samples are harder to fake than one.** PacGAN (Lin et al., 2017) shows several samples at once, all real or all generated, and the authors prove a connection between this packing and mode collapse. A calculation shows the idea. The data have ten equal clusters. Generator A leaves out two clusters and spreads evenly over the other eight, 0.125 each. Generator B serves all ten, but unevenly: five with 0.14 and five with 0.06. For single samples both have the same total variation from the data, 0.2. Now look at pairs. A real pair avoids the two missing clusters in both places with probability $0.8^2=0.64$. So for generator A the total variation between pairs is $1-0.64=0.36$. For generator B it is only 0.24. Packing makes the missing clusters more visible than the uneven ones.

### Mode collapse as a best response

**The argument in one line.** Fix the discriminator, and ask for the generator with the highest average score. The score is an average over single samples, $\mathbb E_z[\log D(G(z))]$, and nothing connects one sample with another. So the best choice for *every* $z$ is the same point: the place where $D$ is largest. The best response to a fixed discriminator is a generator with a single output, or a mixture of several outputs if $D$ has ties.

In the colour game we saw this when the frozen discriminator drove $g$ to 1. A real generator never reaches this extreme. But whenever it improves much faster than the discriminator adapts, it moves in this direction, towards the present peaks of $D$, which need not be data modes.

The relativistic loss does not change this argument. For fixed $D$ the loss still falls with the score of each single generated sample. What it changes is the landscape on which both players move.

The remedies act on the weak point. Minibatch statistics and packing make the score depend on the whole batch, so that a single repeated output is no longer optimal. Unrolling and a faster discriminator bring the opponent closer to its best response. Gradient penalties keep the peaks of $D$ flat.

**A laboratory without a generator network.** The program below replaces the generator by 400 free points that climb the gradient of $\log D$ directly. This removes every effect of the architecture. The discriminator is a logistic regression on 100 random Fourier features, and the data are eight clusters on a circle. A cluster counts as covered if at least 2 percent of the points lie within 0.5 of it.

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

| Discriminator | clusters covered | points within 0.5 of a cluster | distinct positions (grid of 0.1) |
|---|---:|---:|---:|
| Trained once, then frozen; 1,000 steps of the points | 1 of 8 | 10.7% | 74 |
| Updated 3 times before every step of the points | 8 of 8 | 86.3% | 109 |

Against the frozen judge the points pile up on its peaks, and most of these peaks are not even near a data cluster. This is one seed of a toy problem. It isolates the best-response mechanism and says nothing about how often real generators collapse.

### An experiment: five settings, eight seeds each

Now a complete small GAN. The generator turns 8 random numbers into a point in the plane, and both networks have two hidden layers with 64 units. The data are again eight clusters on a circle of radius 2, with a standard deviation of 0.1. A single run would prove nothing, because GAN results vary strongly with the seed. So the program trains eight seeds side by side, each with its own weights and data, by giving every weight matrix a leading axis for the seed.

We compare the plain non-saturating loss, the same with the batch spread as an additional input, the same with $R_1$ and with $R_1+R_2$, and the relativistic pair loss with both penalties. The learning rate, the 4,000 steps and $\gamma=0.1$ were fixed before the comparison and are the same for all. A cluster counts as covered if at least 2 percent of 4,000 samples lie within 0.3 of its centre.

```python
# Small GANs on eight clusters: four losses, eight seeds each, trained side by side.
import math
import torch
from torch.nn import functional as F

torch.set_num_threads(4)
SEEDS, BATCH, NOISE, WIDTH = 8, 128, 8, 64
angles = torch.arange(8) * math.pi / 4
centres = 2 * torch.stack([angles.cos(), angles.sin()], 1)


def real_batch(n, g):
    k = torch.randint(0, 8, (SEEDS, n), generator=g)
    return centres[k] + 0.1 * torch.randn(SEEDS, n, 2, generator=g)


def new_network(sizes, g):
    # Every weight has a leading axis for the seed, so the eight runs never mix.
    net = []
    for a, b in zip(sizes, sizes[1:]):
        w = torch.randn(SEEDS, a, b, generator=g) * math.sqrt(2 / a)
        net += [w.requires_grad_(), torch.zeros(SEEDS, 1, b, requires_grad=True)]
    return net


def run(net, x):
    for i in range(0, len(net), 2):
        x = x @ net[i] + net[i + 1]
        if i < len(net) - 2:
            x = F.leaky_relu(x, 0.2)
    return x


def score(D, x, see_batch):
    if see_batch:
        # One extra input: how far the points of this batch are spread.
        spread = x.std(1, keepdim=True).mean(2, keepdim=True)
        x = torch.cat([x, spread.expand(-1, x.shape[1], 1)], 2)
    return run(D, x)


def slope_penalty(D, x, see_batch):
    x = x.detach().requires_grad_()
    total = score(D, x, see_batch).sum()
    grad, = torch.autograd.grad(total, x, create_graph=True)
    return grad.square().sum(2).mean(1).sum()


def train(kind, steps=4000, gamma=0.1):
    g = torch.Generator().manual_seed(23)
    see_batch = "batch" in kind
    G = new_network([NOISE, WIDTH, WIDTH, 2], g)
    D = new_network([2 + see_batch, WIDTH, WIDTH, 1], g)
    adam_g = torch.optim.Adam(G, 5e-4, betas=(0.0, 0.99))
    adam_d = torch.optim.Adam(D, 5e-4, betas=(0.0, 0.99))
    for _ in range(steps):
        real = real_batch(BATCH, g)
        fake = run(G, torch.randn(SEEDS, BATCH, NOISE, generator=g))
        # Discriminator: the fake batch is detached, so only D changes.
        r = score(D, real, see_batch)
        f = score(D, fake.detach(), see_batch)
        if "pairs" in kind:
            loss_d = F.softplus(f - r).mean((1, 2)).sum()
        else:
            loss_d = (F.softplus(-r) + F.softplus(f)).mean((1, 2)).sum()
        if "R1" in kind:
            loss_d = loss_d + gamma / 2 * slope_penalty(D, real, see_batch)
        if "R2" in kind:
            loss_d = loss_d + gamma / 2 * slope_penalty(D, fake, see_batch)
        adam_d.zero_grad()
        loss_d.backward()
        adam_d.step()
        # Generator: gradients flow through D, but only G is updated.
        f = score(D, fake, see_batch)
        if "pairs" in kind:
            r = score(D, real, see_batch).detach()
            loss_g = F.softplus(r - f).mean((1, 2)).sum()
        else:
            loss_g = F.softplus(-f).mean((1, 2)).sum()
        adam_g.zero_grad()
        loss_g.backward(inputs=G)
        adam_g.step()
    with torch.no_grad():
        x = run(G, torch.randn(SEEDS, 4000, NOISE, generator=g))
    distance, nearest = torch.cdist(x, centres.expand(SEEDS, 8, 2)).min(2)
    good = distance < 0.3
    modes, quality = [], good.float().mean(1)
    for s in range(SEEDS):
        counts = torch.bincount(nearest[s][good[s]], minlength=8)
        modes.append(int((counts >= 80).sum()))
    return modes, quality


gan_results = {}
for kind in ("plain", "plain, batch spread", "plain + R1", "plain + R1 + R2",
             "pairs + R1 + R2"):
    modes, quality = train(kind)
    gan_results[kind] = (modes, quality)
    print(f"{kind:20s} clusters covered per seed {modes}, mean {sum(modes) / 8:.2f}; "
          f"points near a cluster {quality.mean():.2f} "
          f"({quality.min():.2f} to {quality.max():.2f})")
```

| Loss | clusters covered in the eight runs | mean | points within 0.3 of a centre (lowest to highest run) |
|---|---|---:|---|
| Plain | 1, 3, 3, 3, 3, 4, 2, 4 | 2.88 | 0.16 (0.11 to 0.28) |
| Plain with batch spread | 7, 8, 8, 8, 8, 7, 8, 8 | 7.75 | 0.56 (0.45 to 0.68) |
| Plain + $R_1$ | 8, 8, 8, 8, 7, 1, 8, 7 | 6.88 | 0.28 (0.12 to 0.42) |
| Plain + $R_1+R_2$ | 8, 8, 8, 8, 8, 6, 8, 8 | 7.75 | 0.33 (0.22 to 0.41) |
| Pairs + $R_1+R_2$ | 8 in all runs | 8.00 | 0.35 (0.32 to 0.42) |

The plain loss misses most clusters in every run. Every remedy helps a great deal. The pair loss with both penalties is the most reliable one here. But look at the last column. In no setting do more than 56 percent of the points lie near a cluster on average. The rest forms bridges between the clusters. The network is a continuous function of its noise, and so it cannot jump from one cluster to the next. We meet the same obstacle for flows.

Do not read a ranking of methods from this table. A larger $\gamma$, more steps or another network could change the order. Lucic et al. (2017) compared many losses at scale and found that most reach similar scores with enough tuning and restarts. What the experiment does show is how much a single seed can mislead. For "plain + $R_1$" one could have reported 8 clusters or 1.

### Conditional generation and architectures

**Giving orders to a GAN.** A **conditional** GAN (Mirza and Osindero, 2014) receives a condition $c$, for example a class label or a text, in *both* networks. The generator learns to use it only because the discriminator sees the pair $(x,c)$ and rejects a good picture of a cat under the label "dog". A discriminator without the label would accept it.

**The projection discriminator.** How should the label enter the discriminator? Start from what the best logit is, the log ratio of the joint densities, and split it:

```math
\log\frac{p_d(x,c)}{p_g(x,c)}=\log\frac{p_d(c\mid x)}{p_g(c\mid x)}+\log\frac{p_d(x)}{p_g(x)} .
```

Suppose both class probabilities are softmax classifiers on the same features $\phi(x)$, with class vectors $v_c^d$ and $v_c^g$. The logarithm of a softmax is the score $v_c^\top\phi(x)$ minus a normalizer that does not depend on $c$. So the first term is $(v_c^d-v_c^g)^\top\phi(x)$ plus something that depends only on $x$. Call the difference $e_c$, and put everything that depends only on $x$ into one function $\psi$:

```math
\text{logit}(x,c)=e_c^\top\phi(x)+\psi(\phi(x)).
```

This is the **projection discriminator** (Miyato and Koyama, 2018). The label enters as an inner product between its embedding and the image features. *Small example:* $\phi(x)=(2,1)$, $e_{\text{cat}}=(1,0)$, $e_{\text{dog}}=(-1,1)$. The same image gets the bonus 2 as a cat and −1 as a dog.

**BigGAN** (Brock et al., 2018) scaled class-conditional GANs up. Its **truncation trick** draws the noise from a truncated normal distribution, redrawing components that are too large. Typical noise gives typical images. A narrow truncation gives better single images and less variety. Chapter 22 shows this trade between fidelity and diversity with precision and recall.

**StyleGAN** (Karras et al., 2018) changed how the noise enters. A small network maps $z$ to an intermediate vector $w$. At every resolution $w$ sets the strength of each feature channel, called the **style**, and additional noise supplies random details such as the position of single hairs. Coarse layers then control pose and shape, fine layers control colour and texture, and the parts can be mixed. "Truncation in $w$ space" moves $w$ towards its average.

**StyleGAN2's weight demodulation, step by step.** In a convolution let $w_{ijk}$ be the weight from input channel $i$ to output channel $j$ at kernel position $k$. The style gives a factor $s_i$ for each input channel. Multiplying the channel is the same as multiplying its weights, $`w'_{ijk}=s_iw_{ijk}`$. If the inputs are independent with variance 1, variances add, and the output channel has standard deviation

```math
\sigma_j=\sqrt{\sum_{i,k}(w'_{ijk})^2} .
```

Dividing the weights by $\sigma_j$ restores variance 1. *By hand:* two input channels with weights 3 and 4 and styles 2 and 0.5 give 6 and 2, so $\sigma=\sqrt{40}=6.32$. The new weights are 0.949 and 0.316, whose squares add up to 1. The ratio 3 to 1 that the style wanted has survived, and the total size is fixed.

The first StyleGAN used **instance normalization** here, which divides by the standard deviation *measured* in each image. The authors traced droplet-like blobs in the images to it. Their hypothesis is that the generator creates a strong local spike to control the measured statistics. Demodulation uses only the weights and an assumption about the inputs, so there is no statistic to manipulate, and the blobs disappeared.

**Image-to-image translation with pairs.** **pix2pix** (Isola et al., 2016) translates, for example, a label map into a photograph. It has pairs of input and desired output. The loss adds the absolute pixel error, which fixes the coarse content, and a conditional adversarial loss. Its **PatchGAN** discriminator does not judge the whole image but every patch of some size, and it averages the answers. This is a judgement about texture. It has few parameters and works for any image size.

**Without pairs.** **CycleGAN** (Zhu et al., 2017) has photographs of horses and photographs of zebras, but no horse and zebra in the same pose. Two generators, $F$ from $X$ to $Y$ and $H$ from $Y$ to $X$, are trained with one discriminator in each domain, and with the **cycle consistency loss**

```math
\Vert H(F(x))-x\Vert_1+\Vert F(H(y))-y\Vert_1 .
```

Why is the adversarial loss alone not enough? It only checks that the outputs look like zebras. A generator that maps every horse to some zebra, unrelated to the input, passes this test. With the cycle loss the input must be recoverable from the output, so its content must be kept somewhere.

*What the cycle does not guarantee.* Suppose each domain has two kinds of images, "grazing" and "running". A generator that turns every grazing horse into a running zebra and every running horse into a grazing one, together with a second generator that swaps back, has a cycle loss of zero and perfect marginal distributions. The method therefore relies on the network's preference for simple local changes. A further known effect is that the generator can hide the information about the input in a nearly invisible high-frequency pattern (Chu et al., 2017). In an application, compare with real pairs for a small set.

**Learning the way back.** **BiGAN** (Donahue et al., 2016) and **ALI** (Dumoulin et al., 2016) add an encoder $E$ from images to noise. The discriminator sees pairs, either $(x,E(x))$ for real images or $(G(z),z)$ for generated ones. If the two joint distributions agree, encoder and generator are inverse to each other in the sense of distributions, and the encoder can be used as a feature extractor.

**Why GAN losses sharpen images.** Suppose the blurred input leaves open whether an edge lies at pixel 10 or at pixel 11, each with probability one half. For pixel 10 the possible values are 0 and 1. The squared error is smallest for the average 0.5, so the output is a grey edge that occurs in no real image. A discriminator recognizes grey edges at once. It rewards the generator for *choosing* one of the two sharp versions. Super-resolution (SRGAN; Ledig et al., 2016) and learned codecs therefore combine a reconstruction loss, a perceptual loss on the features of a pretrained network, and an adversarial loss. The price is honesty. The chosen detail is plausible and may be wrong, which matters for medical or forensic images.

**Discriminators for things other than images.** The scheme is useful wherever we have examples of "natural" and no formula for it. HMR (Kanazawa et al., 2017) recovers a 3D body from a photograph. Many bodies with impossible joints would fit the 2D key points, so a discriminator that has seen a database of human bodies judges whether the predicted pose and shape are human (Chapter 154). In imitation learning a discriminator compares pairs of state and action from an expert with those of the learner (Chapter 30).

### GAN evaluation

A GAN gives no likelihood, so it is judged by comparing samples. The scores are derived in Chapter 22, so here are only the meanings and the traps. The **Inception Score** rewards confident and varied class predictions and never looks at the real data. The **Fréchet Inception Distance** (FID) compares the mean and the covariance of network features of real and generated images. The **Kernel Inception Distance** compares the same features with a kernel and has an unbiased estimate. **Precision and recall** separate "the samples look real" from "all kinds of data are generated", and for a suspected mode collapse recall is the number to look at. None of these scores notices that a generator copies training images. For that, search the nearest training images of generated samples in a feature space and compare with the distances for held-out real images.

### FID is biased, and the bias depends on sample size

FID fits a Gaussian to each set of features, with means $\mu_r,\mu_g$ and covariances $\Sigma_r,\Sigma_g$, and computes

```math
\mathrm{FID}=\Vert\mu_r-\mu_g\Vert^2+\mathrm{tr}\big(\Sigma_r+\Sigma_g-2(\Sigma_r^{1/2}\Sigma_g\Sigma_r^{1/2})^{1/2}\big).
```

The root of a positive semidefinite matrix keeps the eigenvectors and takes the root of each eigenvalue. In one dimension the covariance part is simply $(\sigma_r-\sigma_g)^2$.

**Two samples from the same distribution do not give 0.** In one dimension with variance $s^2$ and $N$ samples on each side, the two sample means differ by chance. The expected squared difference is the sum of the two variances of the means, $2s^2/N$. So the estimate is positive on average, and it falls like $1/N$. In the check program below, with 8 features, the average FID between two samples of the same Gaussian is 0.097 for 500 samples and 0.011 for 5,000.

The size of the bias also depends on the generator. Chong and Forsyth (2019) show that model A can get a better score than model B only because its bias is smaller, and that a fixed number of samples does not remove this. They propose to extrapolate to infinitely many samples. The minimum of good practice: the same feature network, the same preprocessing, the same large sample size, and several repetitions.

### A worked investigation: a GAN collapses after many good epochs

*A GAN produces diverse, improving samples for 50 epochs. Then within a few epochs its samples collapse to a handful of images, and the quality falls. What do you check?*

Start with the discriminator. Look at its loss, and at its logits for training images, held-out real images and generated images. If the loss falls towards zero and the logits for training images rise while those for held-out images fall, the discriminator has begun to memorize. This is common with small data sets. Then plot the size of its gradient with respect to its inputs, separately for real and generated images. An explosion at generated images points to missing regularization there.

Next look at what changed shortly before. Was a learning-rate schedule active? Was a penalty applied only every few steps with a wrong factor? Does the discriminator receive many more updates than the generator? Do the activations of the discriminator grow without limit? Huang et al. (2026) report such a growth as a hidden reason for a plateau in FID while training still looks stable.

The repairs follow from the finding. Against memorization use differentiable augmentation of all images, or more data. Against steep slopes use $R_1$, and $R_2$ if the explosion happens at generated samples, or spectral normalization. Against oscillation lower the learning rates and avoid strong momentum. For sampling use an exponential moving average of the generator's weights, which averages out the circling. Go back to the last good checkpoint, because a collapsed pair of networks rarely recovers. In future save checkpoints and choose among them by FID and recall at a fixed sample size, since the GAN losses do not tell which one is good.

### $f$-GANs and the discrete case

**What the family is good for.** The $f$-GAN section showed that every $f$-divergence can be trained through a critic. The Wasserstein distance is not in this family. It is an **integral probability metric**: the largest difference of averages over a set of functions. With the 1-Lipschitz functions the result is $W_1$. With the unit ball of a kernel space it is the maximum mean discrepancy of Chapter 22. The $f$-divergences look only at density *ratios* and ignore distance. The integral metrics know the geometry of the space through the chosen set of functions.

**Text breaks the chain rule.** A language generator outputs probabilities for the next token, and then *one* token is chosen. The choice jumps. A tiny change of the parameters almost never changes the token, so the derivative of the sample is zero almost everywhere. The path from the discriminator back to the generator is cut. In our colour game this is the step "red if $z< g$". There we escaped because we could write down the sum over both colours. For sentences the sum has far too many terms.

**First way out: the score function.** Use $\nabla_\theta\mathbb E_{x\sim p_\theta}[r(x)]=\mathbb E[r(x)\nabla_\theta\log p_\theta(x)]$, where $r(x)=\log D(x)$ is a reward (Chapter 29 calls this REINFORCE). SeqGAN (Yu et al., 2016) trains a text generator in this way. The estimate is correct on average but very noisy, and the reward moves while one learns from it.

**Second way out: a soft choice.** We need two facts. The *Gumbel trick* writes sampling as an argmax. Draw independent uniform numbers $U_i$, set $G_i=-\log(-\log U_i)$, called Gumbel noise, and choose the $i$ with the largest $a_i+G_i$, where $a_i$ are the logits. Then $i$ is chosen with its softmax probability $e^{a_i}/\sum_je^{a_j}$.

*Why?* Look at $E_i=e^{-(a_i+G_i)}=e^{-a_i}\cdot(-\log U_i)$. The number $-\log U_i$ has an exponential distribution with rate 1, so $E_i$ is an exponential waiting time with rate $e^{a_i}$. The largest $a_i+G_i$ is the *smallest* waiting time. In a race of independent exponential clocks, the first to ring is clock $i$ with probability equal to its share of the total rate. That is the softmax.

The second fact is that the argmax can be softened. The **Gumbel-softmax** or **Concrete** sample (Jang et al., 2016; Maddison et al., 2016) is

```math
y_i=\frac{e^{(a_i+G_i)/\tau}}{\sum_je^{(a_j+G_j)/\tau}} .
```

For a small **temperature** $\tau$ the vector $y$ is almost a unit vector. For a large one it is blurred. It is a smooth function of the logits, so backpropagation works. The discriminator now sees soft mixtures and not real tokens. That is a bias. The **straight-through** variant sends the hard choice forwards and uses the derivative of the soft one backwards. This is biased as well.

The program measures both ways on the colour game at $g=0.5$. The discriminator is extended to mixtures by a logit that is linear between the two colours.

```python
# Gradients through a coin: softmax relaxation, hard samples, score function, exact.
import numpy as np

rng = np.random.default_rng(23)
logits = np.array([0.0, 0.0])
reward = np.array([np.log(0.6), np.log(1 / 3)])
p = np.exp(logits) / np.exp(logits).sum()
exact = p[0] * p[1] * (reward[0] - reward[1])
n = 200_000
gumbel = -np.log(-np.log(rng.uniform(size=(n, 2))))
choice = (logits + gumbel).argmax(1)
print("share of the first colour with the Gumbel trick", round((choice == 0).mean(), 3))


def log_d(share):
    # A smooth discriminator between the two colours: linear in the logit.
    a = np.log(reward_probability / (1 - reward_probability))
    return -np.logaddexp(0, -(share * a[0] + (1 - share) * a[1]))


reward_probability = np.exp(reward)
score = np.where(choice == 0, p[1], -p[0]) * reward[choice]
print(f"exact slope {exact:.4f}")
print(f"score function      mean {score.mean():.4f}, spread {score.std():.3f}")
for tau in (2.0, 1.0, 0.5, 0.1):
    y = 1 / (1 + np.exp(-((logits + gumbel) @ np.array([1, -1])) / tau))
    h = 1e-5
    outer = (log_d(y + h) - log_d(y - h)) / (2 * h)
    slope = outer * y * (1 - y) / tau
    print(f"relaxed, tau {tau:3.1f}    mean {slope.mean():.4f}, "
          f"spread {slope.std():.3f}")
```

| Estimator of the slope (exact 0.1469) | mean | spread of one sample |
|---|---:|---:|
| Score function | 0.1487 | 0.402 |
| Soft choice, $\tau=2$ | 0.0631 | 0.014 |
| Soft choice, $\tau=1$ | 0.0979 | 0.045 |
| Soft choice, $\tau=0.5$ | 0.1258 | 0.106 |
| Soft choice, $\tau=0.1$ | 0.1456 | 0.353 |

A high temperature gives quiet but wrong gradients. A low one gives right but noisy gradients. There is no free choice.

**In practice** GANs are rarely used for text. Maximum likelihood gives an exact, quiet training signal for every token, and it scales. The adversarial idea survives in language modelling in another form, as a learned judge. Reward models and preference optimization (Chapters 35 and 36) train a scorer on human choices and let it guide a policy.

### Where adversarial training is used today

As general image generators, GANs were overtaken by diffusion models from about 2021 on (Dhariwal and Nichol, 2021). The adversarial *loss* is still in wide use, because it does one thing that other losses do not. It makes a single network call produce a sharp and plausible output.

**Tokenizers and autoencoders.** An image tokenizer compresses an image into a small grid of codes, and a decoder restores it. A plain pixel loss gives blurred reconstructions. VQGAN (Esser et al., 2020) adds a perceptual loss and a patch discriminator. The two gradients have very different sizes, so it balances them at the last layer of the decoder:

```math
\lambda=\frac{\Vert\nabla\mathcal L_{\text{rec}}\Vert}{\Vert\nabla\mathcal L_{\text{GAN}}\Vert+\delta} .
```

*Example:* gradient norms of 2 and 0.05 give $\lambda\approx40$, and after weighting both have norm 2. The adversarial term is switched on only after a warm-up, when the reconstructions already make sense. The constant $\delta$ is tiny and prevents a division by zero.

**Audio.** A vocoder turns a compact description of sound into a waveform. HiFi-GAN (Kong et al., 2020) uses several discriminators, and each sees the waveform arranged in rows of another prime length, so that repeated patterns become visible. It uses the least-squares loss, a feature matching loss with weight 2 and a mel-spectrogram loss with weight 45. The authors report speech 167.9 times faster than real time on one V100 GPU. Chapter 159 explains these systems, and the speech model VITS, which combines a GAN decoder with a normalizing flow.

**Fewer diffusion steps.** A diffusion model needs many network calls per image (Chapter 24). Adversarial diffusion distillation (ADD; Sauer et al., 2023) trains a student with one to four steps. A teacher supplies the content, and a discriminator keeps the images sharp. DMD2 (Yin et al., 2024) adds a GAN loss on *real* images to distribution matching distillation, so that the student is not limited by the errors of the teacher. It also updates the network that estimates the student's score more often than the student, a two time-scale rule once more. Adversarial post-training (Lin et al., 2025) fine-tunes a pretrained video diffusion model against real data and generates two seconds of video in one step. DMAD (Yu et al., 2026) goes back to the formula at the beginning of this chapter. The logit of a perfect discriminator is a log density ratio. Its slope is the difference of two scores, and that is exactly what distribution matching needs. So two discriminator heads replace the additional diffusion model.

**One-step generators with a critic as the main teacher.** GigaGAN (Kang et al., 2023) showed text-to-image synthesis of a 512-pixel image in 0.13 seconds. Since 2025 there is a new series of simple, stable GANs. The table lists numbers that the authors report for class-conditional ImageNet at 256 × 256 pixels with one network call. They come from different setups. NextGAN, for example, starts from a pretrained generator and compares images in the features of frozen networks, while R3GAN2 trains both networks from scratch without such features. And FID itself uses pretrained features. So they are not a ranking.

| Work | main idea | reported FID |
|---|---|---:|
| GAT (Hyun et al., September 2025) | pure transformers in the latent space of an autoencoder, extra supervision for early layers | 2.18 |
| Adversarial flow models (Lin et al., November 2025) | the generator is guided to a deterministic map from noise to data | 2.38, deeper versions 1.94 |
| CAT (Hyun et al., May 2026) | intermediate images of the generator are aligned with the final one | 1.56 |
| NextGAN (Lou et al., November 2026) | the *slope* of the critic is trained by regression on the displacement between generated and real features | 1.54, adversarial form 1.36 |
| R3GAN2 (Huang et al., December 2026) | the discriminator is rebuilt so that its activations cannot grow | 1.52 with 131 million parameters |

For orientation, the diffusion transformer DiT of 2022 reported 2.27 with many steps. So for this benchmark one-step GANs are again at the level of strong diffusion models. What the table does not show: how the methods behave on open text prompts, how much variety they lose, and how sensitive they are to their settings. The works of 2026 are mostly preprints. We have not repeated any of these experiments.

**What to remember for a design discussion.** Use an adversarial loss when the output must be sharp in one step and a good regression or distillation loss already gives the coarse content. Do not use it alone when you need a likelihood, when every rare kind of data must be covered, or when nobody can watch the training.

## Normalizing flows

### Change of variables

**The idea.** A flow starts from numbers $z$ with a density that we know, usually a standard Gaussian, and turns them into data $x=f(z)$ by a function with an inverse. The inverse is what a GAN does not have. With it we can ask for any given $x$: from which $z$ did it come? Then we know its probability density, once we have corrected for the stretching.

**In one dimension.** Let $z$ be uniform between 0 and 1, and let $x=3z$. The probability that was spread over a length of 1 is now spread over a length of 3. So the density of $x$ is 1/3 between 0 and 3. In general, a tiny interval of length $dz$ around $z$ becomes an interval of length $|f'(z)|\thinspace dz$. Its probability is the same as before. Probability is density times length, so $p_Z(z)\thinspace dz=p_X(x)\thinspace|f'(z)|\thinspace dz$, and therefore $p_X(x)=p_Z(z)/|f'(z)|$.

**In several dimensions** lengths become volumes. Let $x$ and $z$ have $d$ coordinates each. The **Jacobian** $J_f(z)$ is the $d\times d$ matrix whose entry in row $i$ and column $j$ is $\partial f_i/\partial z_j$. It says how a tiny step in $z$ changes $x$. In two dimensions the unit steps to the right and upwards become the two columns of $J$. The small square between them becomes a parallelogram. For the columns $(a,c)$ and $(b,d)$ its area is $|ad-bc|$, which is the absolute value of the determinant. The same is true for volumes in any dimension. So

```math
\log p_X(x)=\log p_Z(z)-\log|\det J_f(z)|,\qquad z=f^{-1}(x).
```

This is the **change-of-variables formula** (Chapter 3 derives it with distribution functions). Where the map stretches, the density falls. Where it compresses, the density rises. The map must be differentiable and one-to-one with a differentiable inverse, and $x$ and $z$ must have the *same number* of coordinates.

If you compute in the direction from data to noise, with $g=f^{-1}$, the sign changes: $\log p_X(x)=\log p_Z(g(x))+\log|\det J_g(x)|$, because the determinants of a map and of its inverse are reciprocal. Most mistakes in flow programs are mistakes of this sign.

**One layer that we follow.** Take two coordinates and the map

```math
x_1=z_1,\qquad x_2=z_2\cdot2^{z_1}+z_1 .
```

The first coordinate stays. The second is stretched by $2^{z_1}$ and shifted by $z_1$. *Forwards by hand:* $z=(1,0.5)$ gives $x_1=1$ and $x_2=0.5\cdot2+1=2$. *Backwards:* from $x=(1,2)$ we read $z_1=1$, and then $z_2=(2-1)/2=0.5$. We never had to solve a difficult equation.

The Jacobian at this point has the first row $(1,0)$, because $x_1$ does not depend on $z_2$. The second row contains $\partial x_2/\partial z_1=z_2\cdot2^{z_1}\ln2+1=1.693$ and $\partial x_2/\partial z_2=2^{z_1}=2$. The determinant is $1\cdot2-0\cdot1.693=2$. The complicated entry 1.693 plays no role.

Now the density. The base is $\log p_Z(z)=-\log(2\pi)-\frac12(1^2+0.5^2)=-1.838-0.625=-2.463$. Subtracting $\log2=0.693$ gives $\log p_X(1,2)=-3.156$. The program confirms this, checks that the density adds up to 1 over the plane, and compares it with samples.

```python
# One coupling layer followed by hand: x1 = z1, x2 = z2 * 2**z1 + z1.
import math
import torch

real = torch.float64


def to_data(z):
    z1, z2 = z.unbind(-1)
    return torch.stack([z1, z2 * 2**z1 + z1], -1)


def log_density(x):
    x1, x2 = x.unbind(-1)
    z1, z2 = x1, (x2 - x1) / 2**x1
    log_base = -0.5 * (z1**2 + z2**2) - math.log(2 * math.pi)
    return log_base - x1 * math.log(2)


z = torch.tensor([1.0, 0.5], dtype=real)
x = to_data(z)
J = torch.autograd.functional.jacobian(to_data, z)
print("x =", x.tolist(), " Jacobian", J.tolist())
print("log|det J|", round(torch.linalg.slogdet(J)[1].item(), 4),
      " log p(x)", round(log_density(x).item(), 4))

# The density integrates to one, and samples have the shares it predicts.
a = torch.linspace(-6, 6, 1201, dtype=real)
b = torch.linspace(-40, 60, 10001, dtype=real)
grid = torch.stack(torch.meshgrid(a, b, indexing="ij"), -1)
p = log_density(grid).exp() * (a[1] - a[0]) * (b[1] - b[0])
box = (grid[..., 0] > 0) & (grid[..., 1] > 1)
torch.manual_seed(0)
s = to_data(torch.randn(1_000_000, 2, dtype=real))
share = ((s[:, 0] > 0) & (s[:, 1] > 1)).double().mean()
print("total mass", round(p.sum().item(), 4), " P(x1 > 0, x2 > 1): grid",
      round(p[box].sum().item(), 3), " samples", round(share.item(), 3))
```

The probability of the region $x_1>0,\ x_2>1$ is 0.204, computed once from the density and once by counting a million samples.

**Several layers.** One simple layer is not enough, so a flow composes $K$ maps: $z_0=z$, then $z_j=f_j(z_{j-1})$, and finally $x=z_K$. By the chain rule the Jacobian of the whole is the product of the Jacobians, and the determinant of a product is the product of the determinants. The logarithm turns this into a sum:

```math
\log p_X(x)=\log p_Z(z_0)-\sum_{j=1}^K\log|\det J_{f_j}(z_{j-1})| .
```

For training, start at the observed $x$, go backwards through the layers to $z_0$, and collect the terms on the way. For sampling, draw $z_0$ and go forwards.

**What training does.** Flows are trained by **maximum likelihood**: change the parameters so that the average of $\log p_X(x)$ over the data rises. *The smallest example:* one coordinate, $x=az+b$ with $a>0$, and the data points 1 and 3. Here $z=(x-b)/a$ and $\log p_X(x)=-\frac12\log(2\pi)-\frac{(x-b)^2}{2a^2}-\log a$. The derivative with respect to $b$ is zero at the mean, $b=2$. With respect to $a$, the average of $\frac{(x-b)^2}{a^3}-\frac1a$ is zero for $a^2=\frac12(1+1)=1$. So this flow is a fitted Gaussian. The two terms pull in opposite directions. The first wants to press all data to the origin, where the base density is highest. The log-determinant charges for this compression. Without the second term the model would collapse to $a\to\infty$, so this term must never be forgotten.

By the argument of Chapter 22, maximum likelihood is the same as minimizing the forward KL divergence. So a flow is punished severely for missing data, and only mildly for producing samples that do not exist. This is the opposite of the tendency of a GAN.

**The cost problem.** For a general $d\times d$ matrix the determinant costs about $d^3$ operations. For a small image with $d=3072$ this is about $3\cdot10^{10}$ per image and layer. If all entries above the diagonal are zero, the matrix is **triangular**, and its determinant is the product of the diagonal entries. That needs only $d$ multiplications. This one fact shapes nearly all architectures below. Each of them allows complicated dependencies in one triangle and keeps the other one empty.

### Elementwise and linear layers

**Elementwise scale and shift.** The map $x=a\odot z+b$ treats every coordinate alone, where $\odot$ is multiplication entry by entry. Its Jacobian is diagonal, with log-determinant $\sum_j\log|a_j|$. **ActNorm** (Kingma and Dhariwal, 2018) is such a layer with one scale and one shift per channel. They are set from the first batch so that the outputs have mean 0 and variance 1, and then they are trained like other parameters. It replaces batch normalization, which is awkward in a flow, because its result for one example depends on the other examples.

A nonlinear function of each coordinate is allowed too, if it is strictly increasing. For $x_j=h(z_j)$ the log-determinant is $\sum_j\log h'(z_j)$. For example, images have values between 0 and 1. The inverse of the sigmoid maps them to the whole line, where a Gaussian base makes sense.

**Mixing channels: the 1 × 1 convolution.** Elementwise layers do not let coordinates talk to each other. **Glow** (Kingma and Dhariwal, 2018) multiplies the vector of $C$ channels at every pixel by the same $C\times C$ matrix $W$. For an image with height $H$ and width $B$, the full Jacobian consists of $HB$ copies of $W$ on the diagonal, one per pixel. The determinants multiply, so

```math
\log|\det J|=HB\log|\det W| .
```

*Example:* $`W=\begin{pmatrix}2&1\cr0&0.5\end{pmatrix}`$ has determinant 1. It mixes the channels and changes no volume. With 3 in place of 2 the determinant is 1.5, and an 8 × 8 image contributes $64\log1.5=25.95$.

The determinant costs about $C^3$, which is fine for moderate $C$. One can store $W=PL(U+\mathrm{diag}(s))$ instead. Here $P$ is a fixed permutation, $L$ is lower triangular with ones on the diagonal, and $U$ is strictly upper triangular. Then $\log|\det W|=\sum_i\log|s_i|$, because a permutation has determinant ±1 and the triangular factors contribute only their diagonals. For sampling, $W^{-1}$ is computed once and reused.

**Planar layers.** Rezende and Mohamed (2015) used $f(z)=z+u\thinspace h(w^\top z+b)$, with vectors $u$ and $w$. It pushes points along the single direction $u$. The Jacobian is the identity plus a matrix of rank one, $I+u\thinspace h'\thinspace w^\top$. Its determinant is $1+h'\thinspace w^\top u$. *Why?* Every vector perpendicular to $w$ stays as it is, which gives $d-1$ eigenvalues 1. The vector $u$ is mapped to $(1+h'w^\top u)u$, which gives the last one. This layer is simple, but one needs many of them, and its inverse has no formula.

### Coupling layers

Our example layer is a **coupling layer**. The general form (RealNVP; Dinh, Sohl-Dickstein and Bengio, 2016) splits the coordinates into two groups $z_A$ and $z_B$. The first group passes unchanged. The second is scaled and shifted by amounts computed from the first:

```math
x_A=z_A,\qquad x_B=z_B\odot e^{s(z_A)}+t(z_A).
```

The functions $s$ and $t$ are arbitrary neural networks, called the **conditioner**. In the example $s(z_1)=z_1\ln2$ and $t(z_1)=z_1$.

**The inverse is explicit.** From $x_A$ we know $z_A$. So we can compute $s(z_A)$ and $t(z_A)$ again, exactly the same numbers as in the forward direction, and undo them: $z_B=(x_B-t(x_A))\odot e^{-s(x_A)}$. The networks $s$ and $t$ never have to be inverted. That is the whole trick.

### Coupling layers have cheap exact log-determinants

Sort the coordinates so that group $A$ comes first. The Jacobian has four blocks:

```math
\frac{\partial x}{\partial z}=\begin{pmatrix}I&0\\\partial x_B/\partial z_A&\mathrm{diag}(e^{s(z_A)})\end{pmatrix},\qquad
\log\Big|\det\frac{\partial x}{\partial z}\Big|=\sum_js_j(z_A).
```

The upper left block is the identity, because $x_A=z_A$. The upper right block is zero, because $x_A$ does not depend on $z_B$. The lower right block is diagonal, because each coordinate of $x_B$ depends on its own coordinate of $z_B$ only. The lower left block contains the derivatives of the networks and can be anything. It does not enter the determinant of a triangular matrix. So the log-determinant is the sum of the outputs of the scale network, which we have computed anyway.

*Example.* If the scale network returns $(0.5,-0.2,0.1)$, the log-determinant is 0.4, and volumes near this point grow by the factor $e^{0.4}=1.49$.

**The price.** One group is not changed at all. So the layers must alternate: in the next layer the other group is kept. Between the layers one can also permute the coordinates or use a 1 × 1 convolution. Many layers are needed until every coordinate has influenced every other one in a useful way. A version without scaling, $x_B=z_B+t(z_A)$, is called **additive coupling** (NICE; Dinh et al., 2014). It never changes volumes.

**Numerical care.** The factor $e^s$ can overflow, and its inverse $e^{-s}$ can magnify rounding errors. So programs limit $s$, for example with a scaled hyperbolic tangent. Behrmann et al. (2020) show that common invertible networks can become impossible to invert *numerically*, although the formula for the inverse is exact. A round-trip test belongs into every flow program.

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

The program prints nothing when all is well. It compares three things: the recovered point with the original, the sum of the forward and the backward log-determinants with zero, and the cheap sum with the determinant of the full 8 × 8 Jacobian, all to an accuracy of $10^{-12}$. Copy this pattern for any new layer you write.

### Autoregressive flows

**From two groups to all coordinates.** A coupling layer uses one half to change the other. An **autoregressive flow** goes further. Coordinate $i$ is scaled and shifted by amounts that depend on *all* coordinates before it:

```math
x_i=z_i\thinspace e^{s_i(x_1,\ldots,x_{i-1})}+t_i(x_1,\ldots,x_{i-1}).
```

$x_i$ does not depend on $z_{i+1}$ or later ones, so the Jacobian is triangular with the diagonal entries $e^{s_i}$. The log-determinant is again $\sum_is_i$.

This is a model that we know from other places. Given the earlier coordinates, $x_i$ is Gaussian with mean $t_i$ and standard deviation $e^{s_i}$. So one such layer is an autoregressive model with Gaussian conditionals. Our example layer is the case of two coordinates: $x_1$ is standard Gaussian, and $x_2$ given $x_1$ is Gaussian with mean $x_1$ and standard deviation $2^{x_1}$. Stacking layers with different orders makes the conditionals of the whole much richer than Gaussian.

**One direction is fast, the other is slow.** Suppose $x$ is given and we want its density. All inputs of all $s_i$ and $t_i$ are known, so everything can be computed at the same time: $z_i=(x_i-t_i)e^{-s_i}$. Now suppose we want to sample. For $x_3$ we need $s_3(x_1,x_2)$, so $x_2$ must be finished first, and for that $x_1$. This takes $d$ steps one after the other.

**One network for all conditionals.** It would be wasteful to train $d$ separate networks. **MADE** (Germain et al., 2015) uses a single network and removes connections with **masks**, zeros multiplied into the weight matrices. Give every input $i$ the label $i$. Give every hidden unit a label $m$ between 1 and $d-1$, and let it see only units of the layer before with a label at most $m$. Then a hidden unit with label $m$ knows only the inputs 1 to $m$. Let output $i$ see only hidden units with $m< i$. Then output $i$ depends only on the inputs before $i$.

*By hand* for $d=3$: hidden units have label 1 or 2. Output 1 sees no hidden unit, so it is a constant. Output 2 sees the units with label 1, which know $x_1$. Output 3 sees all units, which know $x_1$ and $x_2$.

```python
# A masked network whose output i sees only earlier inputs, and the flow built on it.
import torch
from torch import nn

torch.manual_seed(0)
d, hidden = 4, 32
inputs = torch.arange(1, d + 1)
labels = torch.arange(hidden) % (d - 1) + 1
outputs = torch.cat([inputs, inputs])
# A hidden unit with label m may see inputs 1..m; output i may see units with m < i.
mask_in = (labels[:, None] >= inputs[None, :]).double()
mask_mid = (labels[:, None] >= labels[None, :]).double()
mask_out = (outputs[:, None] > labels[None, :]).double()


class MaskedLinear(nn.Linear):
    def __init__(self, mask):
        super().__init__(mask.shape[1], mask.shape[0])
        self.register_buffer("mask", mask)

    def forward(self, x):
        return nn.functional.linear(x, self.weight * self.mask, self.bias)


net = nn.Sequential(MaskedLinear(mask_in), nn.Tanh(), MaskedLinear(mask_mid),
                    nn.Tanh(), MaskedLinear(mask_out)).double()


def density_direction(x):
    # One pass gives every scale and shift, because x is known completely.
    s, t = net(x).chunk(2, -1)
    return (x - t) * torch.exp(-s), -s.sum(-1)


def sampling_direction(z):
    # Coordinate i needs x before i, so the network runs d times.
    x = torch.zeros_like(z)
    for i in range(d):
        s, t = net(x).chunk(2, -1)
        x = torch.cat([x[:i], (z[i] * torch.exp(s[i]) + t[i])[None], x[i + 1:]])
    return x


z = torch.randn(d, dtype=torch.float64)
x = sampling_direction(z)
back, logdet = density_direction(x)
J = torch.autograd.functional.jacobian(lambda v: density_direction(v)[0], x)
print("Jacobian dz/dx:\n", J.detach().numpy().round(3) + 0.0)
print("largest entry above the diagonal", J.triu(1).abs().max().item())
print("round trip error", f"{(back - z).abs().max().item():.1e}",
      " log-determinant", round(logdet.item(), 6),
      " full Jacobian", round(torch.linalg.slogdet(J)[1].item(), 6))
assert torch.allclose(back, z) and torch.allclose(logdet, torch.linalg.slogdet(J)[1])
```

The printed Jacobian has zeros above the diagonal. The round trip is exact to about $10^{-17}$, and the cheap log-determinant −0.206175 agrees with the full one. Look at the two functions. The density direction calls the network once, the sampling direction four times for four coordinates.

**MAF and IAF.** The **masked autoregressive flow** (MAF; Papamakarios et al., 2017) stacks the layers in the form above, where the conditioner looks at the *data* side $x$. Densities are fast and samples are slow. The **inverse autoregressive flow** (IAF; Kingma et al., 2016) lets the conditioner look at the *noise* side, $x_i=z_i\thinspace e^{s_i(z_1,\ldots,z_{i-1})}+t_i(z_1,\ldots,z_{i-1})$. When we sample, all $z$ are known, so sampling is one pass. The density of a point from outside is slow, because its $z$ must be found one by one. The density of a sample that the IAF has just produced itself is free, since its $z$ is still known.

| Layer | density of given data | sampling | typical use |
|---|---|---|---|
| Coupling | 1 pass | 1 pass | images, when both directions must be fast |
| MAF | 1 pass | $d$ passes | density estimation, inference from simulators |
| IAF | $d$ passes | 1 pass | posterior in a variational method, fast student networks |

A coupling layer is the middle way. It is an autoregressive layer with only two steps, and it pays for the speed with a weaker transformation per layer. In our example with two coordinates the two are the same thing.

A practical remedy for slow sampling exists. The equations $x=z\odot e^{s(x)}+t(x)$ can be solved by guessing all $x$ and repeating the update for all coordinates at once, which is called **Jacobi iteration**. After $k$ rounds at least the first $k$ coordinates are exact, and often far fewer than $d$ rounds suffice, when distant coordinates hardly matter.

### Splines: a more flexible function per coordinate

Affine couplings only scale and shift. Whatever the conditioner says, a Gaussian coordinate stays Gaussian once the conditioning coordinates are fixed. One layer cannot turn its one hill into two. Any strictly increasing function is allowed for each coordinate, as long as we can invert it and know its slope. So let the conditioner output the shape of a flexible increasing curve.

**Rational-quadratic splines.** Neural spline flows (Durkan et al., 2019) divide an interval from $-B$ to $B$ into $K$ bins. The conditioner outputs the widths $w_k$ and heights $h_k$ of the bins and the slopes $\delta_k$ at the borders, all positive. In each bin the curve is a quotient of two quadratic polynomials. Let the bin start at $(x_k,y_k)$, let $q_k=h_k/w_k$ be its average slope, and let $\xi=(x-x_k)/w_k$ run from 0 to 1. Then

```math
g(x)=y_k+\frac{h_k\big[q_k\xi^2+\delta_k\xi(1-\xi)\big]}{q_k+(\delta_{k+1}+\delta_k-2q_k)\xi(1-\xi)},\qquad
g'(x)=\frac{q_k^2\big[\delta_{k+1}\xi^2+2q_k\xi(1-\xi)+\delta_k(1-\xi)^2\big]}{\big[q_k+(\delta_{k+1}+\delta_k-2q_k)\xi(1-\xi)\big]^2}.
```

*Check the ends.* At $\xi=0$ the fraction is 0, so $g=y_k$, and the slope is $q_k^2\delta_k/q_k^2=\delta_k$. At $\xi=1$ the value is $y_k+h_k$ and the slope is $\delta_{k+1}$. So neighbouring bins fit together in value and in slope. The slope formula has only positive terms in the numerator, so the curve always rises.

*By hand.* One bin from (0, 0) to (1, 1), so $q=1$, with slopes 2 at the left and 0.5 at the right. In the middle, $\xi=0.5$: the numerator is $0.25+2\cdot0.25=0.75$, and the denominator is $1+(2.5-2)\cdot0.25=1.125$. So $g=0.667$. The slope is $(0.5\cdot0.25+2\cdot0.25+2\cdot0.25)/1.125^2=0.889$.

**The inverse** means solving $g(x)=y$ for $\xi$. Multiply by the denominator, and a quadratic equation $a\xi^2+b\xi+c=0$ remains. With $r=y-y_k$ and $e=\delta_{k+1}+\delta_k-2q_k$ it has $a=h_k(q_k-\delta_k)+re$, $b=h_k\delta_k-re$ and $c=-q_kr$. The right root is best computed as $\xi=2c/(-b-\sqrt{b^2-4ac})$, because this form subtracts no nearly equal numbers (Chapter 6). In the example with $y=2/3$: $a=-0.667$, $b=1.667$, $c=-0.667$. The root of $b^2-4ac$ is 1, and $\xi=-1.333/(-2.667)=0.5$, as it should be.

Outside the interval the curve continues as the identity. The log-determinant is $\sum\log g'$. **Neural autoregressive flows** (Huang et al., 2018) go one step further and use a small monotone network for each coordinate, but then the inverse has to be found numerically.

### Residual flows

**An ordinary residual block, with a condition.** Coupling and autoregressive layers restrict *which* coordinate sees which. A residual block $y=x+g(x)$ changes all coordinates at once with a free network $g$. When does it have an inverse? When $g$ changes more slowly than its input, that is, when its Lipschitz constant $L$ is below 1.

*Proof.* We are given $y$ and look for $x$ with $x=y-g(x)$. Define the map $T(x)=y-g(x)$. For two points, $\Vert T(x)-T(x')\Vert=\Vert g(x)-g(x')\Vert\le L\Vert x-x'\Vert$. So $T$ brings all points closer together, and by Banach's fixed-point theorem it has exactly one fixed point. Repeating $x\leftarrow y-g(x)$ from any start approaches it, and the error shrinks at least by the factor $L$ each time.

*By hand.* $g(x)=0.5x$ and $y=3$, with the solution 2. Start at 3. The next values are 1.5, 2.25, 1.875 and 2.06. The errors 1, 0.5, 0.25, 0.125 halve every time.

Spectral normalization, which we know from GAN discriminators, keeps the condition: divide each weight matrix by its norm and multiply by 0.9, for example. This gives invertible residual networks (Behrmann et al., 2018).

**The log-determinant** of $I+J_g$ has no triangle to use. But it has a series. For numbers, $\log(1+u)=u-\frac{u^2}2+\frac{u^3}3-\cdots$ if $|u|<1$. The logarithm of a determinant is the sum of the logarithms of the eigenvalues $1+u_i$. Adding the series over all eigenvalues turns the sums $\sum_iu_i^k$ into traces of powers:

```math
\log\det(I+J_g)=\sum_{k=1}^\infty\frac{(-1)^{k+1}}k\thinspace\mathrm{tr}\big(J_g^k\big).
```

**Hutchinson's estimator** computes such traces without forming the matrix. Choose a vector $v$ with random signs ±1. Then $\mathbb E[v^\top Av]=\sum_{ij}A_{ij}\mathbb E[v_iv_j]=\sum_iA_{ii}$, because $v_i^2=1$ and different signs average to zero. *By hand:* $`A=\begin{pmatrix}1&2\cr3&4\end{pmatrix}`$. The vector $(1,1)$ gives 10 and $(1,-1)$ gives 0. The other two sign vectors repeat these values. The average is 5, the trace. We need only products $J_g^kv$, and each multiplication by $J_g$ is one vector–Jacobian product in automatic differentiation.

**An infinite sum in finite time.** Stopping after a fixed number of terms gives a biased likelihood. Chen et al. (2019) use the **Russian roulette** estimator. Draw a random number of terms $N$, and divide the $k$-th term by the probability $P(N\ge k)$ that it is reached. *By hand:* the terms are 0.5 and −0.125, and we continue after the first with probability 1/2. We return 0.5 in half of the cases, and $0.5-0.125/0.5=0.25$ in the other half. The average is 0.375, the exact sum. Exercise 23.8 has the general proof. The price is noise in the likelihood and in its gradient.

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

This laboratory belongs to three sections. Its first lines are used further below, where we ask how much a flow must stretch. The spline part finds a smallest slope of 0.098, an agreement of the slope formula with finite differences to about $8\times10^{-10}$, and an inverse that is exact to $10^{-15}$. The residual part has $L=0.9$ in five dimensions:

| Quantity | result |
|---|---|
| Error of the inverse after 10, 30, 60 repetitions | $2.4\times10^{-4}$, $5.9\times10^{-11}$, $1.6\times10^{-16}$ |
| Exact log-determinant | 0.051969 |
| Series with 2, 5, 20 terms | 0.049720, 0.049525, 0.051969 |
| Russian roulette with random probes, 40,000 draws | 0.0531 ± 0.0030 |

The inverse is found faster than the guarantee of 0.9 per step says, because the actual slopes near the point are smaller.

### Continuous flows

**Infinitely many infinitely small layers.** Take a residual block with a small step, $z\leftarrow z+h\thinspace v(z)$, and let the step go to zero. The result is a differential equation. A point starts at $z(0)$ and follows a velocity field:

```math
\frac{dz}{dt}=v_\theta(z,t),\qquad x=z(1).
```

If $v$ is Lipschitz in $z$, exactly one path runs through each point. Paths cannot cross, and one can go back by following the velocity backwards in time. So the map from $z(0)$ to $z(1)$ is always invertible, *without any restriction* on the architecture of $v$ (Chapter 19).

**How the density changes along a path.** One small step has the Jacobian $I+hJ$, where $J=\partial v/\partial z$. In two dimensions write it out:

```math
\det\begin{pmatrix}1+ha&hb\\hc&1+hd\end{pmatrix}=(1+ha)(1+hd)-h^2bc=1+h(a+d)+h^2(ad-bc).
```

The first-order term contains only $a+d$, the **trace**. In any dimension the off-diagonal entries enter only with $h^2$ or higher powers. So the logarithm of the volume change of one step is $h\thinspace\mathrm{tr}(J)$ up to terms of order $h^2$. Adding all steps and letting $h$ go to zero gives

```math
\frac{d}{dt}\log p(z(t))=-\mathrm{tr}\Big(\frac{\partial v}{\partial z}\Big),\qquad
\log p_X(x)=\log p_Z(z(0))-\int_0^1\mathrm{tr}\Big(\frac{\partial v}{\partial z}\Big)dt .
```

This is what Chapter 24 calls "adding up how the volume changes along the path". The trace is the **divergence** of the velocity field: how strongly the flow spreads out at this place.

*Check with a known case.* In one dimension let $v=az$. The solution is $z(1)=e^az(0)$. The map stretches by $e^a$, so the log density changes by $-a$. The formula gives $-\int_0^1a\thinspace dt=-a$. For a linear field $v=Az$ in many dimensions, the map is $e^A$, and the formula says $\log|\det e^A|=\mathrm{tr}(A)$.

**The cost.** The trace needs only the $d$ diagonal entries, but automatic differentiation needs one backward pass for each of them. **FFJORD** (Grathwohl et al., 2018) uses Hutchinson's estimator instead, one pass with a random vector $v$ that is kept fixed along the whole path.

```python
# A continuous flow: density along the path, trace estimates, and the exact answer.
import numpy as np
from scipy.linalg import expm

rng = np.random.default_rng(23)
d = 6
A = 0.4 * rng.normal(size=(d, d))


def velocity(z):
    return np.tanh(A @ z)


def jacobian(z):
    return (1 - np.tanh(A @ z) ** 2)[:, None] * A


def follow(z, steps, trace):
    # Classical Runge-Kutta for the position and the change of the log density.
    h, change = 1 / steps, 0.0
    for _ in range(steps):
        k1 = velocity(z)
        k2 = velocity(z + h / 2 * k1)
        k3 = velocity(z + h / 2 * k2)
        k4 = velocity(z + h * k3)
        middle = z + h / 2 * k2
        end = z + h * k3
        change -= h / 6 * (trace(z) + 4 * trace(middle) + trace(end))
        z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return z, change


z0 = rng.normal(size=d)
z1, change = follow(z0, 50, lambda z: np.trace(jacobian(z)))
# Reference: finite differences of the whole map from start to end.
eps = 1e-5
columns = [(follow(z0 + eps * e, 50, lambda z: 0)[0]
            - follow(z0 - eps * e, 50, lambda z: 0)[0]) / (2 * eps) for e in np.eye(d)]
print("change of log density", round(change, 6), " minus log|det| of the whole map",
      round(-np.linalg.slogdet(np.array(columns).T)[1], 6))
estimates = []
for _ in range(2000):
    # One random sign vector is kept for the whole path.
    v = rng.choice([-1.0, 1.0], size=d)
    estimates.append(follow(z0, 10, lambda z: v @ (jacobian(z) @ v))[1])
spread = np.std(estimates)
print(f"with one random probe per path: mean {np.mean(estimates):.4f}, "
      f"spread {spread:.4f}, error of the mean {spread / 2000**0.5:.4f}")
# For a linear velocity A z the answer is known: log|det exp(A)| = trace(A).
print("linear velocity: log|det exp(A)|", round(np.linalg.slogdet(expm(A))[1], 6),
      " trace(A)", round(np.trace(A), 6))
```

| Quantity | value |
|---|---|
| Change of the log density with exact traces | 0.460117 |
| Minus the log-determinant of the whole map, from finite differences | 0.460120 |
| One random probe per path: mean and spread | 0.456 and 1.639 |
| Linear field: log-determinant of $e^A$ and trace of $A$ | −0.415636 and −0.415636 |

The estimate with one probe is right on average, but a single value has a spread of 1.6 nats, far more than the quantity itself. For the average over a large data set this is harmless. For comparing the likelihoods of two single images use the exact trace or many probes.

**Training.** FFJORD maximizes the likelihood. It has to solve the differential equation in every training step, with more and more evaluations as the field becomes complicated. **Flow matching** (Chapter 24) trains the same kind of model without solving anything. It regresses the velocity on the known velocities of simple paths between noise and data. After training, the likelihood can still be computed with the formula above. So most of what is called a "flow" model for images today is a continuous flow whose likelihood is rarely looked at.

### Discrete data and dequantization

**The trap.** A pixel has one of 256 values. A flow gives a *density* over real numbers. If we train a density on data that lie exactly on 256 points, it can put a very narrow and very high spike on each of them. A spike of width $w$ on each point has the height $1/(256w)$, which grows without limit as $w$ shrinks. The likelihood goes to infinity, and the model has learned nothing except that the values are discrete.

**The repair.** Spread each discrete value over its interval. Add to the integer $k$ a random number $u$, uniform between 0 and 1, and train on $k+u$. This is **uniform dequantization**. Now the best density is limited, and there is an exact relation to a discrete model, as the next section shows. The relation is due to Theis, van den Oord and Bethge (2015).

### From a density to bits per dimension

**From density to probability.** Let $k$ be an image with $D$ integer values from 0 to 255. We add offsets $u$ and divide by 256, so $x=(k+u)/256$ lies between 0 and 1. Given a density $p$ for $x$, the natural probability of the image $k$ is the mass of its little box. The box has side length 1/256 in each of the $D$ directions. Written as an integral over $u$,

```math
P(k)=256^{-D}\int_{[0,1)^D}p\Big(\frac{k+u}{256}\Big)du=256^{-D}\thinspace\mathbb E_u\Big[p\Big(\frac{k+u}{256}\Big)\Big].
```

The integral is an average over uniform $u$, because the box of all $u$ has volume 1. These $P(k)$ are never negative and add up to 1, so we have a proper discrete model.

**The bound.** The logarithm of an average is at least the average of the logarithms (Jensen's inequality, Chapter 3). So

```math
\log P(k)\ge\mathbb E_u\Big[\log p\Big(\frac{k+u}{256}\Big)\Big]-D\log256 .
```

The right side is what we train and report. It is a *lower* bound for the log-likelihood of the discrete model.

*By hand.* One pixel with only two values, 0 and 1, and no division. On the interval for the value 0, the model density is 0.9 in the first half and 0.3 in the second half. So $P(0)=0.6$ and $\log P(0)=-0.511$. The average of the logarithms is $\frac12(\log0.9+\log0.3)=-0.655$. The bound is 0.144 too low. If the density were constant on the interval, the bound would be exact.

**Bits per dimension.** To compare images of different sizes, one divides by the number of coordinates and uses the base 2:

```math
\text{bits per dimension}=-\frac{\log P(k)}{D\ln2} .
```

This is the number of bits per pixel value that an ideal compressor with this model would need. Eight bits are the cost without any model. A lower bound for the likelihood gives an *upper* bound for the bits.

*Example.* A 32 × 32 colour image has $D=3{,}072$. If its average continuous log density on the scale from 0 to 1 is 5,000 nats, the result is $(3072\ln256-5000)/(3072\ln2)=8-2.35=5.65$ bits per dimension. A single random $u$ gives a noisy estimate of the bound for this image. A frequent error is to forget the term $D\log256$, or to add it although the density was already computed on the scale from 0 to 256. Then the result is wrong by exactly 8 bits.

**Practice.** A model gives constant density one throughout the unit interval. What discrete distribution and bits per dimension does it induce after 8-bit dequantization?

**Solution.** Each of the 256 bins has width 1/256 and density one. Its probability is 1/256, and its negative log-probability is exactly 8 bits. The dequantization bound is tight because the density is constant throughout each bin. With a variable density, the gap comes from the difference between the log of the bin’s average density and the average of its log.

**A better noise.** Uniform noise asks the flow to model a flat distribution within each little box, which is unnatural for a smooth network. **Variational dequantization** (Flow++; Ho et al., 2019) learns the distribution $q(u\mid k)$ of the offset with a second, conditional flow. The same argument with importance weights gives

```math
\log P(k)\ge\mathbb E_{u\sim q(u\mid k)}\big[\log p(k+u)-\log q(u\mid k)\big],
```

here without the division by 256. The bound becomes exact when $q$ is proportional to $p$ within the box. *In the small example* choose $q$ with density 1.5 in the first half and 0.5 in the second. The logarithm of $p/q$ is then $\log0.6$ in both halves, and the bound equals $\log P(0)$.

### Multiscale architectures and what likelihood misses

**Saving work.** An image flow that carries all 3,072 numbers through all layers is expensive. RealNVP and Glow use a **multiscale architecture**. The **squeeze** operation turns each 2 × 2 block of pixels into one pixel with four times as many channels. A 32 × 32 × 3 image becomes 16 × 16 × 12. This only reorders numbers, so its log-determinant is 0. After some coupling layers, half of the channels are **factored out**. They are declared finished and compared directly with a Gaussian, and only the other half goes on.

*Counting:* of the 3,072 numbers, 1,536 leave at the first scale. The rest, 16 × 16 × 6, is squeezed to 8 × 8 × 24. Again half of it leaves, 768 numbers, and the last 768 go through the deepest layers. No number is lost, so the whole map stays invertible.

These flows reached good bits per dimension and exact latent codes, with which one can move between two faces or change an attribute. Their samples looked worse than those of GANs and later of diffusion models.

**Likelihood and sample quality are different things.** Theis et al. (2015) give a simple argument. Mix a good model $p$ with weight 0.01 and pure noise with weight 0.99. The log-likelihood of the mixture is at least $\log0.01+\log p(x)$, so it falls by at most 4.6 nats per image. In thousands of nats this is invisible. But 99 of 100 samples are noise. In the other direction, a model that stores the training images produces perfect samples and has a terrible likelihood on new images.

### High likelihood is not the same as typical

**The surprise.** Train a flow on photographs of cars, dogs and ships (CIFAR-10), and ask it for the likelihood of house numbers (SVHN). The house numbers receive a *higher* likelihood than the training domain. Nalisnick et al. (2018) showed this for flows, variational autoencoders and autoregressive models.

**A Gaussian explains half of it.** Take $x$ from $\mathcal N(0,I_D)$. The density is highest at the origin. But a sample has the squared length $\Vert x\Vert^2\approx D$, since $D$ coordinates with average square 1 add up. Its log density is lower than that of the origin by $\frac12\Vert x\Vert^2$, about $D/2$ nats. For $D=3{,}072$ this is 1,536 nats. The spread of this number between samples is only $\sqrt{D/2}\approx39$ nats. So no sample ever comes near the origin. The point of highest density is completely *untypical*.

Samples live in the **typical set**, a thin shell where the density is moderate but the volume is enormous. An unusually smooth image with little contrast, such as a house number on a plain wall, is like a point closer to the origin. It has a high density under the model, and yet the model would practically never produce it.

**The other half** is what the likelihood pays attention to. Most of the nats of an image are spent on predicting a pixel from its neighbours. Kirichenko et al. (2020) find that flows learn local pixel correlations, which are not specific to the training images. Smooth images are easy in this respect, whatever they show.

**There is also a question of principle.** A density depends on the coordinates. An invertible change of variables can raise the density of one image and lower that of another without changing which images are common. One can even choose coordinates in which the density is the same everywhere. Le Lan and Dinh (2020) conclude that a perfect density alone cannot guarantee the detection of anomalies.

**What to do instead.** Test whether the log-likelihood of a batch is *close to its usual value*, not whether it is high. This is a typicality test (Nalisnick et al., 2019). Or divide by the likelihood under a background model that knows only low-level statistics, a likelihood ratio (Ren et al., 2019). Or fit the density in the feature space of a good network. Always test a detector on several kinds of foreign data, because each method can fail on some kind.

### What normalising flows can represent

**Universality, and its conditions.** Can a stack of coupling layers produce every distribution? Teshima et al. (2020) prove that couplings of the affine kind together with invertible linear maps are universal approximators. Such proofs used layers that may stretch or compress without limit, which are useless in practice. Draxler et al. (2024) prove universality for well-conditioned coupling flows such as RealNVP. They also show that **volume-preserving** flows, such as those with only additive couplings, are *not* universal. The reason is easy to see for the simplest case: if no layer changes volumes, the density of $x$ equals the base density at the corresponding $z$. So its highest value is always that of the base Gaussian, whatever the data need. Koehler, Mehta and Risteski (2020) show that a constant number of affine couplings can reproduce any permutation or 1 × 1 convolution. So the choice of the split is not the bottleneck.

The practical message: the layers are expressive in principle. What makes flows hard is how strongly the data force the map to stretch.

**A flow cannot tear space.** The map is continuous. The base Gaussian lives on the whole space, which is connected. The image of a connected set under a continuous map is connected. So a flow can never produce two islands with an exactly empty sea between them. It has to leave a bridge. To make the bridge thin, it must stretch a small strip of the base space across the whole gap.

**How much stretching? In one dimension we can calculate it.** The increasing map $T$ from $\mathcal N(0,1)$ to a target sends each quantile to the same quantile. Let $\Phi$ and $\varphi$ be the distribution function and the density of the standard Gaussian, and $F$ and $p$ those of the target. Then $F(T(u))=\Phi(u)$. Differentiate both sides: $p(T(u))\thinspace T'(u)=\varphi(u)$, so

```math
T'(u)=\frac{\varphi(u)}{p(T(u))} .
```

The slope is large where the target has little probability. Take the target with two halves $\mathcal N(-m,0.5^2)$ and $\mathcal N(m,0.5^2)$. By symmetry $T(0)=0$. Both halves contribute equally at 0, so the density there is $p(0)=\frac1{0.5\sqrt{2\pi}}e^{-m^2/(2\cdot0.25)}=\frac{2}{\sqrt{2\pi}}e^{-2m^2}$. Therefore

```math
T'(0)=\frac{1/\sqrt{2\pi}}{2e^{-2m^2}/\sqrt{2\pi}}=\tfrac12e^{2m^2}.
```

| Distance between the two centres, $2m$ | slope in the middle |
|---:|---:|
| 2 | 3.7 |
| 3 | 45 |
| 4 | 1,490 |
| 8 | $3.9\times10^{13}$ |

The first three rows are confirmed by the laboratory program in the section on residual flows. The slope explodes, because it contains the square of the distance in the exponent.

**In more dimensions** there is more freedom, but not much more. The part of the base space that is sent into the gap must separate the Gaussian into two halves. By the Gaussian isoperimetric inequality, the cheapest separator is a slab around a plane through the middle. The probability of the slab is about its width times 0.4, and this must equal the tiny probability of the gap. So the slab is extremely thin, and it has to be stretched over the full gap. Cornish et al. (2019) prove that a flow must become arbitrarily close to numerically non-invertible in order to approximate such targets well. Salmona et al. (2022) prove a similar trade-off for GAN and VAE generators, because these too are single continuous maps. A generator need not be invertible, but it also cannot jump.

**Ways around it.** Use a base distribution that already has several islands, such as a mixture of Gaussians. Add a discrete variable that chooses the island. Use layers that are not one-to-one, or layers with fresh noise. SurVAE flows (Nielsen et al., 2020) build a common framework for such layers. Or smooth the *data* with a little noise, so that the sea is no longer empty, and remove the noise afterwards. This last way is what the image flows of today do.

### An experiment: a flow against a density that we know

Images do not tell us how good a flow is, because the true density is unknown. So we choose targets for which it is known. The first is a bent Gaussian, $x_1=z_1$ and $x_2=0.4z_2+z_1^2$. A single affine coupling layer with $t(x_1)=x_1^2$ represents it exactly. The other targets are two round clusters with standard deviation 0.5 at distances 2, 4 and 8. The flow has six affine coupling layers with small networks. We report $\mathrm{KL}(p_d\Vert p_{\text{flow}})$, the average of $\log p_d-\log p_{\text{flow}}$ over 100,000 fresh points, in nats, for four seeds. In the last row the base is a mixture of two Gaussians with a learned distance.

```python
# How well can a small flow copy a known density? Four seeds, exact answer available.
import math
import torch
from torch.nn import functional as F

torch.set_num_threads(4)
SEEDS, WIDTH, LAYERS = 4, 32, 6
LOG2PI = math.log(2 * math.pi)


def curved(n, g):
    # A bent Gaussian: one coupling layer can represent it exactly.
    z = torch.randn(n, 2, generator=g)
    return torch.stack([z[:, 0], 0.4 * z[:, 1] + z[:, 0] ** 2], 1)


def curved_logp(x):
    z2 = (x[:, 1] - x[:, 0] ** 2) / 0.4
    return -0.5 * (x[:, 0] ** 2 + z2**2) - LOG2PI - math.log(0.4)


def two_clusters(m):
    def draw(n, g):
        side = 2 * torch.randint(0, 2, (n,), generator=g) - 1
        x = 0.5 * torch.randn(n, 2, generator=g)
        return x + torch.stack([m * side, 0 * side], 1)

    def logp(x):
        a = torch.stack([-((x[:, 0] - s * m) ** 2) / 0.5 for s in (-1, 1)])
        rest = -(x[:, 1] ** 2) / 0.5 - LOG2PI - math.log(0.25)
        return torch.logsumexp(a, 0) - math.log(2) + rest
    return draw, logp


def make_flow(g, clusters_in_base):
    sizes = [1, WIDTH, WIDTH, 2]
    layers = []
    for _ in range(LAYERS):
        net = []
        for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
            small = 0.01 if i == 2 else 1.0
            w = small * torch.randn(SEEDS, a, b, generator=g) / math.sqrt(a)
            net += [w.requires_grad_(), torch.zeros(SEEDS, 1, b, requires_grad=True)]
        layers.append(net)
    start = 2.0 if clusters_in_base else 0.0
    mean = torch.full((SEEDS, 1), start, requires_grad=clusters_in_base)
    return layers, mean


def log_prob(flow, x):
    layers, mean = flow
    parts = [x[..., :1], x[..., 1:]]
    logdet = 0.0
    for k, net in enumerate(layers):
        keep, move = parts[k % 2], parts[1 - k % 2]
        h = torch.tanh(keep @ net[0] + net[1])
        h = torch.tanh(h @ net[2] + net[3])
        s, t = (h @ net[4] + net[5]).chunk(2, -1)
        s = 2 * torch.tanh(s / 2)
        parts[1 - k % 2] = (move - t) * torch.exp(-s)
        logdet = logdet - s[..., 0]
    z1, z2 = parts[0][..., 0], parts[1][..., 0]
    # The base is N(0, I), or an equal mixture of two Gaussians at -mean and +mean.
    base = torch.logaddexp(-0.5 * (z1 - mean) ** 2, -0.5 * (z1 + mean) ** 2)
    return base - math.log(2) - 0.5 * z2**2 - LOG2PI + logdet


def share_between(flow, half_width):
    # Probability that the flow puts into the strip |x1| < half_width.
    a = torch.linspace(-half_width, half_width, 401)
    b = torch.linspace(-5, 5, 401)
    grid = torch.cartesian_prod(a, b).expand(SEEDS, -1, 2)
    return log_prob(flow, grid).exp().sum(1) * (a[1] - a[0]) * (b[1] - b[0])


def excess_loss(draw, logp, clusters_in_base, steps=2500):
    g = torch.Generator().manual_seed(23)
    flow = make_flow(g, clusters_in_base)
    weights = [w for net in flow[0] for w in net]
    weights += [flow[1]] if clusters_in_base else []
    adam = torch.optim.Adam(weights, 3e-3)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(adam, steps)
    for _ in range(steps):
        x = draw(SEEDS * 256, g).reshape(SEEDS, 256, 2)
        loss = -log_prob(flow, x).mean(1).sum()
        adam.zero_grad()
        loss.backward()
        adam.step()
        plan.step()
    with torch.no_grad():
        x = draw(100_000, g)
        difference = logp(x) - log_prob(flow, x.expand(SEEDS, -1, 2))
        strip = share_between(flow, 2.0)
    return difference.mean(1), difference.std(1).max() / 100_000**0.5, strip


flow_results = {}
for name, target, mixed in (
        ("bent Gaussian, plain base", (curved, curved_logp), False),
        ("clusters 2 apart, plain base", two_clusters(1.0), False),
        ("clusters 4 apart, plain base", two_clusters(2.0), False),
        ("clusters 8 apart, plain base", two_clusters(4.0), False),
        ("clusters 8 apart, mixture base", two_clusters(4.0), True)):
    kl, error, strip = excess_loss(*target, mixed)
    flow_results[name] = kl, strip
    print(f"{name:31s} KL(data || flow) per seed {[round(v, 4) for v in kl.tolist()]}"
          f" +- {error:.4f}")
    if "8 apart" in name:
        print(f"{'':31s} mass of the flow at |x1| < 2:",
              [round(v, 4) for v in strip.tolist()])
```

| Target and base | KL per seed | flow mass between −2 and 2 on the first axis |
|---|---|---|
| Bent Gaussian | 0.008, 0.009, 0.012, 0.010 | |
| Clusters 2 apart | 0.004, 0.003, 0.004, 0.004 | |
| Clusters 4 apart | 0.012, 0.013, 0.012, 0.011 | |
| Clusters 8 apart | 0.020, 0.017, 0.014, 0.017 | 0.2% to 0.5% |
| Clusters 8 apart, mixture base | 0.007, 0.008, 0.008, 0.006 | 0.05% to 0.16% |

The error grows with the distance, and the mixture base more than halves it. For clusters 8 apart, the true probability of the strip between them is about 0.003 percent. The flow puts at least 50 times as much there. This is the bridge.

But look at the *size* of the numbers. A slope of $10^{13}$ was needed for a perfect map, and the flow certainly does not have it. Still the KL divergence is only about 0.02 nats. Why is that so cheap? If a flow wastes a share $\epsilon$ of its mass on the bridge, all other densities fall by the factor $1-\epsilon$, and the average log-likelihood falls by $-\log(1-\epsilon)\approx\epsilon$. For half a percent this is 0.005 nats. So maximum likelihood hardly punishes a bridge, while a person who looks at the samples sees points where no data exist. The rest of the 0.02 nats comes from the shape of the clusters near the bridge. Even the bent Gaussian, which one layer could copy exactly, keeps an error of about 0.01, since a small network with hyperbolic tangents copies $x_1^2$ only roughly at the edges, and training was short. This is a small experiment in the plane. It shows the mechanism, not the performance of large flows.

### Flows as posteriors and in simulation-based inference

Flows are weak where the picture matters most and strong where the *probability* is the product. Four uses show this.

**A better posterior in a variational autoencoder.** The encoder of a VAE usually outputs a Gaussian with independent coordinates (Chapter 22). The true posterior may be curved or have dependent coordinates, and then the bound is loose. Rezende and Mohamed (2015) start from the Gaussian sample $z_0$ of the encoder and push it through $K$ flow layers. The density of the result is known from the change of variables, so the bound becomes

```math
\text{ELBO}=\mathbb E_{z_0\sim q_0}\Big[\log p(x,z_K)-\log q_0(z_0\mid x)+\sum_{j=1}^K\log|\det J_{f_j}(z_{j-1})|\Big].
```

Here we only evaluate densities of samples that we have produced ourselves. So the inverse autoregressive flow is the natural choice. It samples in one pass, and its log-determinant comes for free.

**Inference from a simulator.** Many sciences have a program that simulates data $x$ from parameters $\theta$: the spread of a disease, a collision of particles, the merger of two black holes. The program has no formula for the likelihood $p(x\mid\theta)$. We observe one $x$ and want the posterior $p(\theta\mid x)$. **Neural posterior estimation** draws many $\theta$ from the prior, simulates an $x$ for each, and trains a *conditional* flow $q(\theta\mid x)$, whose conditioner sees $x$, by maximum likelihood on the pairs. Why is this correct? For each fixed $x$,

```math
\mathbb E_{\theta\sim p(\theta\mid x)}[-\log q(\theta\mid x)]=\mathrm{KL}\big(p(\theta\mid x)\Vert q(\theta\mid x)\big)+\text{the entropy of }p(\theta\mid x),
```

and the entropy does not depend on $q$. So the best $q$ is the true posterior for every $x$ that the simulations cover. After training, a new observation needs one network call. This is **amortized** inference.

*A case with a known answer.* The prior is $\mathcal N(0,1)$, and the simulator adds noise with variance 0.25. The exact posterior is Gaussian. Its precision, the inverse variance, is the sum of the precisions, $1+4=5$. So the variance is 0.2 and the mean is $4x/5=0.8x$.

```python
# Inference from a simulator: learn p(theta | x) from simulated pairs only.
import math
import torch

torch.manual_seed(23)
torch.set_num_threads(1)


def simulate(n):
    # Prior N(0, 1); the simulator adds noise of variance 0.25. Its density is not used.
    theta = torch.randn(n)
    return theta, theta + 0.5 * torch.randn(n)


# Conditional flow with one affine layer: theta = mean(x) + exp(s) * z.
w = torch.zeros(3, requires_grad=True)
adam = torch.optim.Adam([w], 0.02)


def log_q(theta, x):
    z = (theta - w[0] * x - w[1]) * torch.exp(-w[2])
    return -0.5 * z**2 - 0.5 * math.log(2 * math.pi) - w[2]


for _ in range(2000):
    loss = -log_q(*simulate(512)).mean()
    adam.zero_grad()
    loss.backward()
    adam.step()
slope, shift, log_sd = w.tolist()
print(f"learned posterior: mean {slope:.3f} x {shift:+.3f}, variance "
      f"{math.exp(2 * log_sd):.3f}   exact: mean 0.800 x, variance 0.200")


def ranks(scale, repeats=5000, draws=99):
    # Simulation-based calibration: the rank of the true theta must be uniform.
    theta, x = simulate(repeats)
    sd = math.exp(log_sd) * scale
    q = slope * x[:, None] + shift + sd * torch.randn(repeats, draws)
    r = (q < theta[:, None]).sum(1)
    return torch.histc(r.double(), 5, 0, 100) / repeats


for scale in (1.0, 0.6):
    print(f"posterior width x {scale}: share of ranks in five equal bins",
          [round(v, 3) for v in ranks(scale).tolist()])
```

The learned posterior has the mean $0.805x+0.012$ and the variance 0.195. The program never used the density of the simulator.

**How to check it without a known answer.** Draw $\theta$ from the prior, simulate $x$, draw 99 values from $q(\theta\mid x)$, and count how many are below the true $\theta$. If $q$ is right, the true value is just another draw, so this rank is uniform between 0 and 99. This is **simulation-based calibration** (Talts et al., 2018). In the program the ranks fall into five equal bins with shares of 0.19 to 0.22, close to 0.2 each. When we make the posterior artificially too narrow by the factor 0.6, the outer bins fill up, 0.31 and 0.30 against 0.13 in the middle. A U-shape means too much confidence. A hump in the middle means too little. The test is necessary and not sufficient: a $q$ that ignores $x$ and returns the prior passes it.

In real problems one draws the simulations near the actual observation in several rounds. This changes the distribution of $\theta$ and must be corrected, for example by automatic posterior transformation (Greenberg et al., 2019). Another variant learns the *likelihood* $p(x\mid\theta)$ with an autoregressive flow and then samples with standard methods (Papamakarios et al., 2018). Newer systems use continuous flows trained by flow matching. For gravitational waves Dax et al. (2023) report 30 percent less training time and better accuracy than comparable discrete flows.

**Sampling in physics, with exact correction.** For a molecule we know the energy $E(x)$ and want samples from the density proportional to $e^{-E(x)}$, in suitable units. A flow $q$ gives samples and their exact density. So each sample gets the **importance weight** $w=e^{-E(x)}/q(x)$, and weighted averages are correct in the limit, even if the flow is imperfect. This is a **Boltzmann generator** (Noé et al., 2018). *Example:* the weights 1, 1, 2, 4 give an effective sample size of $(1+1+2+4)^2/(1+1+4+16)=64/22=2.9$ out of 4. The danger is silent. If the flow misses a mode completely, no sample ever falls there, all weights look harmless, and the effective sample size is high. Feng et al. (2026) make this point and propose a training loss that searches for missing modes. Tan et al. (2025) use transformer flows of the kind described below for small peptides and move the samples to the right distribution in several steps.

**The shape of an error distribution.** Regressing the position of a joint with a squared error assumes Gaussian errors, and with an absolute error Laplace errors. **Residual log-likelihood estimation** (RLE; Li et al., 2021) learns the shape. The network predicts a position $\hat\mu$ and a width $\hat\sigma$. The normalized error $\bar x=(\mu_g-\hat\mu)/\hat\sigma$, with $\mu_g$ the true position, is scored by a flow that is shared by all images. By the change of variables the loss is

```math
-\log p_\phi(\bar x)+\log\hat\sigma .
```

*Example:* true position 5, prediction 4, width 2. Then $\bar x=0.5$, and the penalty for the width is $\log2$. To make the start easier, the flow learns only a correction to a fixed simple density such as a Laplace distribution. In use, the network's $\hat\mu$ is the answer, and the flow is not run at all. The authors report a gain of 12.4 points of average precision on their pose benchmark over the same network with an absolute error (Chapter 154 has the context).

**A bridge between text and sound.** The speech model VITS (Kim et al., 2021) is a variational autoencoder with a flow and a GAN loss. From the text it predicts a simple Gaussian for each phoneme. From real audio its encoder computes much richer hidden vectors. An invertible network connects the two. In training it maps the audio vectors to the simple space, and the log-determinant keeps the likelihood correct. In use it runs backwards, from a text-based Gaussian sample to audio vectors, and the decoder makes sound (Chapter 159).

### Flows for images today

**Why they came back.** For years flows had worse samples than GANs and diffusion models. From late 2024 on, several works returned to them with transformers.

**TarFlow** (Zhai et al., 2024) is a masked autoregressive flow over image patches. The image is cut into patches, and the scale and shift for patch $i$ come from a causal transformer that sees the patches before it. The next block runs through the patches in the opposite order. Three additions improve the pictures.

The first is *noise on the training data*. The authors add Gaussian noise with a standard deviation of about 0.05, for pixels between −1 and 1. The usual uniform dequantization noise has a standard deviation of only about 0.002. With that tiny noise, sampling had constant numerical problems. This is our topological obstacle again: images lie near a thin surface, and an invertible map from a full-dimensional Gaussian to a thin surface is almost singular. More noise makes the target thicker.

The second is *removing the noise again*. The flow models the density $q$ of noisy images $y=x+\text{noise}$ exactly, so automatic differentiation gives its score $\nabla\log q(y)$. Tweedie's formula (Chapter 24) then returns the average clean image, $\mathbb E[x\mid y]=y+\sigma^2\nabla\log q(y)$. *A small check:* clean data $\mathcal N(0,1)$ and noise variance 0.25 give $q=\mathcal N(0,1.25)$. At $y=1$ the score is −0.8, and the clean estimate is $1-0.25\cdot0.8=0.8$. This is the posterior mean of the simulator example above.

The third is *guidance*, which moves the predicted scale and shift away from those of an unconditional model, as in diffusion.

The authors report 2.99 bits per dimension on ImageNet at 64 × 64 pixels, against 3.81 for Glow and 3.69 for Flow++, and samples comparable in quality to diffusion models. Sampling goes patch by patch, with a cache of keys and values as in a language model. They mention about 2 minutes for 32 guided images of 64 × 64 pixels on one A100 GPU.

**What followed.** The table lists what the authors report. The FID values are for ImageNet at 256 × 256 pixels, with guidance where the authors use it. They come from different autoencoders and setups.

| Work | main idea | reported result |
|---|---|---|
| Jet (Kolesnikov et al., December 2024) | coupling layers with vision transformers, simplified | strong for coupling flows, "still behind" the best models in visual quality |
| STARFlow (Gu et al., June 2025) | TarFlow in the latent space of an autoencoder, one deep block and a few shallow ones, proof of universality | FID 2.40, quoted by the SimFlow paper |
| BiFlow (Lu et al., December 2025) | a second network learns the way back, so the exact slow inverse is not needed | sampling up to 100 times faster than the causal inverse |
| SimFlow (Zhao et al., December 2025) | autoencoder and flow trained together with a fixed noise variance | FID 2.15, and 1.91 with an additional alignment loss |
| SRC-Flow (Jiang et al., May 2026) | flow on compact features of a pretrained image encoder | FID 1.65 |
| STARFlow2 (Shen et al., May 2026) and AutoFlow (Zhang et al., December 2026) | the flow shares the causal mask and the cache with a language model, or serves as its output head for continuous vectors | text and images in one model, for AutoFlow also robot actions |

The last row names the most interesting argument for flows today. An autoregressive flow *is* a causal transformer. So it fits into a language model without a second kind of generation. And unlike a diffusion head it gives the exact likelihood of the next vector in one evaluation.

**Honest limits.** In latent space the "exact likelihood" is that of the latent vectors, not of the image. With added noise it is that of the noisy data. BiFlow gives up the exact inverse. And whether a likelihood is worth its price compared with diffusion depends on an application that uses it, such as inference, compression or reweighting. For images alone the question is open. The works of 2026 are mostly preprints.

### Comparing flows with other families

| Family | density of a given $x$ | sampling | main strength | main weakness |
|---|---|---|---|---|
| GAN | none | one call | sharp samples at once | unstable training, missing modes, no density |
| VAE | lower bound | one call | encoder, stable training | blur with a simple decoder |
| Coupling flow | exact | one call | exact both ways | weak layers, all dimensions carried along |
| Autoregressive flow | exact, fast | one step per coordinate or patch | strong density, fits causal transformers | slow sampling |
| Continuous flow, flow matching | exact with an ODE solver | several to many calls | any network, stable training | many calls, likelihood is expensive |
| Diffusion | bound, or exact ODE likelihood | many calls | quality and coverage | speed |
| Autoregressive model on tokens | exact | one step per token | text, scaling | slow sampling, needs tokens |

One more property of flows is useful in training. Backpropagation normally stores the activations of all layers. In an invertible network each layer's input can be recomputed from its output, so the memory does not grow with depth. The recomputation costs time, and it relies on a numerically clean inverse.

A short rule for the choice: take a flow when you need the number $\log p(x)$ or an exact inverse, and the dimension is moderate. Take a diffusion or flow-matching model when you need the best samples. Take an adversarial loss when you need them in one step.

## Implementation laboratory

### Executable GAN and flow checks

This program collects small checks of formulas in this chapter: the ratio of the two generator slopes, the value $\log2$ for separate points, the bias of FID, the log-determinant of a coupling layer against finite differences, the example with 5.65 bits, and the distance between the highest and the typical density in 3,072 dimensions.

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

It prints an average FID of 0.097 for 500 samples and 0.0107 for 5,000, a ratio of about nine for ten times more samples, and a gap of 1,534.7 nats, close to $D/2=1{,}536$. The saturation, coupling and bits-per-dimension results are exact. The FID ratio and the gap are seeded Monte Carlo estimates with tolerances wider than their sampling error.

### A discriminator, power iteration and a complete flow

The next program is the original laboratory of this chapter. Read it in five parts. A small network is trained to separate two Gaussians, and its output is compared with $p_d/(p_d+p_g)$. Then come the two generator slopes, the constant JS, and power iteration on a 64 × 32 matrix. The main part is a RealNVP with eight coupling layers for the "two moons", two interleaved half circles. Its last lines are the checks that every flow needs: inversion, the log-determinant against the full Jacobian, and a total mass of 1 on a grid.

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

| Check | result |
|---|---|
| Learned $D$ at $x=-2,-1,0,1,2,3$ | 0.000, 0.002, 0.206, 0.851, 0.848, 0.647 |
| Best $D$ at the same points | 0.000, 0.001, 0.235, 0.860, 0.860, 0.235 |
| Slopes at logit −6 | −0.0025 and −0.9975 |
| Spectral norm, power iteration and exact | 12.3527 and 12.3534 |
| Negative log-likelihood of the flow on the last batch | 0.352 nats per point |
| Log-determinant, layers and full Jacobian | 2.27190 and 2.27190 |
| Total mass on the grid | 1.0000 |

The last three rows depend a little on the machine. With another number of CPU threads the same seed gave 0.379 nats and a log-determinant of 2.52573, because sums are added in another order and 3,000 training steps amplify the last digits. The *agreement* of the two log-determinants does not change. For the same reason the two training experiments of this chapter fix the number of threads, and yet another processor may give slightly different values.

At $x=3$ the learned discriminator is far off, 0.647 against 0.235. Both densities are tiny there, so almost no training point has taught it anything. This is a warning about every statement that assumes a perfect discriminator. It is good only where the samples are.

## Interview questions with model answers

**"Derive the optimal discriminator and what the generator then minimizes."** At each $x$ the discriminator maximizes $p_d\log D+p_g\log(1-D)$. Setting the derivative $p_d/D-p_g/(1-D)$ to zero gives $D^\ast=p_d/(p_d+p_g)$. Insert it, and pull a factor 2 out of the denominators so that the average $m=(p_d+p_g)/2$ appears. The result is $2\thinspace\mathrm{JS}(p_d,p_g)-\log4$. It is smallest for $p_g=p_d$, and then $D=1/2$ everywhere. All of this assumes a perfect discriminator and unlimited networks.

**"Why use the non-saturating generator loss?"** Early in training the discriminator rejects generated samples with a very negative logit $a$. The slope of $\log(1-\sigma(a))$ is $-\sigma(a)$, almost zero. The slope of $-\log\sigma(a)$ is $-(1-\sigma(a))$, almost −1. At $a=-6$ the factor between them is about 400. In the ideal analysis both losses rest at the same point. The non-saturating one follows another divergence on the way, $2\thinspace\mathrm{KL}(m\Vert p_d)$, which is more tolerant of missing modes.

**"Why does the Wasserstein GAN help, and why does it need a Lipschitz constraint?"** The Wasserstein distance measures how far mass must be carried. So it still changes when two distributions do not overlap, where the Jensen–Shannon divergence is stuck at $\log2$. In its dual form it is the largest difference of averages over functions with slope at most 1. Without the limit, multiplying the critic by 100 multiplies the difference by 100, and there is no maximum. Clipping, gradient penalties and spectral normalization enforce the limit approximately.

**"What is mode collapse?"** The generator covers only a few kinds of data, although each single sample may look good. Against a fixed discriminator the best response is to repeat the single highest-scoring output, because the loss judges samples one by one. The non-saturating objective charges little for missing modes, and the alternating updates let the generator chase the current peaks. Remedies let the discriminator see several samples (batch statistics, packing), compare real and generated samples in pairs, or smooth the discriminator with $R_1$ and $R_2$. Measure recall over several seeds, not only FID.

**"Why can't a normalizing flow use an arbitrary network?"** It needs an inverse, to find the $z$ of a given $x$, and the log-determinant of the Jacobian, to correct for the change of volume. For a general matrix the determinant costs about $d^3$. Coupling and autoregressive layers have a triangular Jacobian, so the log-determinant is a sum over the diagonal. Residual flows ask only for a Lipschitz constant below 1, and continuous flows allow any smooth velocity field but need a differential equation solver.

**"MAF versus IAF?"** Both scale and shift each coordinate by functions of earlier ones. In a MAF these functions look at the data $x$. A given point is evaluated in one pass, but sampling needs one pass per coordinate. In an IAF they look at the noise $z$. Sampling is one pass, and evaluating a foreign point is slow. A variational posterior evaluates only its own samples, so IAF fits there. Density estimation fits MAF.

**"Why can a flow with excellent likelihood give poor samples or misjudge out-of-distribution data?"** Likelihood is an average over nats that are mostly spent on local pixel statistics. Mixing in 99 percent noise samples costs at most 4.6 nats per image, which nobody notices among thousands. And high density is not the same as typical: the centre of a high-dimensional Gaussian has the highest density and is never sampled. Smooth foreign images can lie closer to it than the training data.

**"Is the loss of a GAN going down a good sign?"** Not by itself. Each loss is measured against the present opponent. The generator loss can rise because the discriminator improved, and both can stay constant while the samples get better. Watch FID, recall and samples at fixed noise, the logits on training and held-out real images, and the size of the discriminator's input gradients.

**"Name three places where an adversarial loss is used today."** In the decoders of image tokenizers, where a pixel loss alone gives blur. In vocoders, which turn a spectrogram into a waveform in one pass. And in the distillation of diffusion models to one to four steps, where the discriminator keeps the outputs sharp. In all three a reconstruction or distillation loss fixes the content, and the adversarial loss fixes the details.

**"What does a flow give you that a diffusion model does not?"** An exact density of a given point in one pass, an exact inverse, and for coupling flows a sample in one pass. A diffusion model can compute a likelihood through its probability-flow ODE, but this needs many network calls and a trace estimate. The price of the flow is the restricted architecture and usually worse samples at equal size.

**"Explain the change-of-variables technique for the distribution of a transformed variable."** *(Reported: PracHub, 2026, company not stated, in our wording.)* Let $x=f(z)$ with an invertible, differentiable $f$. The probability of a tiny box stays the same, but its volume is multiplied by $|\det J_f|$. So $p_X(x)=p_Z(z)/|\det J_f(z)|$ with $z=f^{-1}(x)$. Give an example at once: $z$ uniform on $(0,1)$ and $x=-\log z$. Then $z=e^{-x}$, and $|dz/dx|=e^{-x}$ is the density, an exponential distribution. If $f$ is not one-to-one, add the contributions of all $z$ that lead to the same $x$.

**"What is the spectral norm, and how is it related to singular values?"** *(Reported: PracHub, 2026, company not stated, in our wording.)* It is the largest factor by which a matrix stretches a vector, $\max_{\Vert v\Vert=1}\Vert Wv\Vert$, and it equals the largest singular value. It is also the Lipschitz constant of the linear layer. Power iteration estimates it from products with $W$ and $W^\top$. GAN discriminators divide by it so that their slope stays limited, and invertible residual networks use it to keep the slope of a block below 1.

## Hard interview questions with worked answers

GAN questions are mostly questions about training two players at once, and the answers carry over to any problem with a minimum and a maximum, such as adversarial robustness. Flow questions are mostly about one determinant and its consequences. In both cases say first which idealization you use: a perfect discriminator, unlimited networks, exact arithmetic.

**Q1 (math). "Why does the original GAN objective give no useful gradient when the real and generated distributions do not overlap?"**

With the best discriminator, the generator minimizes $2\thinspace\mathrm{JS}(p_d,p_g)-\log4$. If the two supports are disjoint, the average $m$ is half of $p_d$ where the data are, and half of $p_g$ where the generated samples are. Both density ratios to $m$ are 2, so both KL terms are $\log2$ and JS is $\log2$. This holds for every distance. Moving the generated samples closer changes nothing until they touch, so the gradient is zero.

The situation is typical for images, because both distributions lie near thin surfaces in a space of very many dimensions (Arjovsky and Bottou, 2017). A discriminator close to the perfect one is flat around the samples, and its logits are extreme.

The non-saturating loss repairs the factor that comes from the sigmoid. It does not repair the geometry, because the slope of the discriminator in the input can still be useless. The Wasserstein distance does: for two points at distance $\theta$ it is $|\theta|$. Instance noise and gradient penalties also work, by making the two distributions overlap or by keeping the discriminator smooth.

**Q2 (math). "Why does simultaneous gradient descent fail on the game $\min_x\max_yxy$?"**

The only equilibrium is $(0,0)$. The updates are $x\leftarrow x-\eta y$ and $y\leftarrow y+\eta x$, a linear map with the matrix $`\begin{pmatrix}1&-\eta\cr\eta&1\end{pmatrix}`$. Its eigenvalues $1\pm i\eta$ have the size $\sqrt{1+\eta^2}>1$. So the distance grows in every step, for every step size. With $\eta=0.1$ and 1,000 steps the factor is $1.01^{500}\approx145$.

The deeper reason: the arrows of the two players form a rotation. They are not the gradient of any function, so nothing decreases. Alternating updates preserve areas, and the points circle without converging. Extragradient and optimistic updates look ahead and thereby create the missing pull. Consensus optimization adds a penalty on the length of the whole vector field. In GANs the usual repair is to change the game by a gradient penalty on the discriminator.

**Q3 (depth). "Compare weight clipping, gradient penalty, spectral normalization, and R1 regularization."**

*Clipping* forces all weights into a small box. It bounds the slope by a number that depends on depth and width in an uncontrolled way. Gradients vanish or explode, and the critic becomes too simple. *WGAN-GP* pulls the slope towards 1 at random points between real and generated samples. The reason is that the best critic has slope 1 along the lines between matched points. It is a soft constraint at sampled points and needs a second backward pass. *Spectral normalization* divides each weight matrix by an estimate of its largest singular value. It is cheap and works at all points at once. But the estimate comes from below, a convolution kernel written as a matrix is not the convolution itself, and the product of layer norms can be far above the true slope. $R_1$ pulls the slope towards 0 at real data. It does not make the critic a Wasserstein critic. Its purpose is convergence: at the solution no force remains, and near the solution it acts like friction.

What they have in common: they limit how sharply the discriminator may change, so that the generator receives a moderate and useful push. If one of them must be chosen for a new project, $R_1$ together with $R_2$, or spectral normalization, is a reasonable start. Then measure.

**Q4 (math). "Derive the log-determinant of an affine coupling layer."**

Split $x=(x_a,x_b)$, and set $y_a=x_a$ and $y_b=x_b\odot e^{s(x_a)}+t(x_a)$. Order the coordinates with $a$ first. The Jacobian is $`\begin{pmatrix}I&0\cr\partial y_b/\partial x_a&\mathrm{diag}(e^{s(x_a)})\end{pmatrix}`$. The zero is there because $y_a$ does not depend on $x_b$. The determinant of a triangular matrix is the product of its diagonal, so $\log|\det|=\sum_js_j(x_a)$. The derivatives of the networks $s$ and $t$ sit in the lower left block and never enter.

The inverse is $x_a=y_a$ and $x_b=(y_b-t(y_a))\odot e^{-s(y_a)}$. It uses $s$ and $t$ forwards, so they can be any networks. The price: half of the coordinates stay unchanged, so layers must alternate. A good last sentence: in a test, compare the sum with the full Jacobian for a small input, because sign errors do not show up in a round-trip test.

**Q5 (math). "What is the log-determinant of Glow's invertible $1\times1$ convolution, and how is it kept cheap?"**

The layer multiplies the $c$ channels at each of the $h\cdot w$ positions by the same matrix $W$. Different positions do not mix. So the Jacobian has $hw$ copies of $W$ on its diagonal, and $\log|\det J|=hw\log|\det W|$. The determinant of $W$ costs about $c^3$ once, not once per position.

For large $c$ one stores $W=PL(U+\mathrm{diag}(s))$ with a fixed permutation $P$, a lower triangular $L$ with ones on the diagonal and a strictly upper triangular $U$. Then $\log|\det W|=\sum_i\log|s_i|$. The layer replaces the fixed channel permutations of RealNVP by a learned mixture. For sampling, $W^{-1}$ is computed once and stored.

**Q6 (depth). "Why do flows and other likelihood models sometimes assign higher likelihood to out-of-distribution data?"**

Nalisnick et al. (2018) found that models trained on CIFAR-10 give a higher likelihood to house numbers than to the training domain. One part of the explanation is what the likelihood measures. Most nats are spent on predicting pixels from their neighbours, and smooth images are easy in that respect. The other part is geometry. For a standard Gaussian in $d$ dimensions the density is highest at the origin, but samples have length near $\sqrt d$. A point with little contrast lies further inside, with a higher density than any real sample, and it is untypical for exactly this reason.

So one should not threshold the likelihood. Test whether it is close to the usual value, or divide by a background model, or work in a semantic feature space. And even a perfect density does not settle the question, because densities change with the choice of coordinates.

**Q7 (depth). "A flow must map a unimodal Gaussian to a distribution with two well-separated modes. Why is that hard?"**

A flow is continuous and one-to-one. The base distribution has connected support, and a continuous map keeps connected sets connected. So the result cannot have two separate islands. The flow can only stretch a thin strip of the base space over the gap, and a bridge of samples remains. The thinner the bridge, the larger the stretch, and the closer the layer comes to being impossible to invert in floating-point numbers.

Remedies: a base distribution with several modes, a discrete latent variable, layers that are stochastic or not one-to-one, or noise on the data. A GAN generator is not required to be invertible, but it is also one continuous map of a connected noise space, so it also leaves bridges. In our small experiment, at best 56 percent of the GAN samples lay near a cluster. Diffusion models with random sampling steps escape, because noise is added on the way.

**Q8 (breadth). "GANs, VAEs, flows, diffusion: summarize the trade-offs in one answer."**

I would organize it by three questions. *Can it sample fast?* GANs, VAEs and coupling flows need one call. Diffusion and flow matching need several to many, and distillation reduces this. Autoregressive models need one step per token. *Does it know a probability?* Flows and autoregressive models give it exactly, VAEs and diffusion give a bound (diffusion also an exact value through its ODE), GANs give none. *How is it trained?* VAEs, diffusion, flows and autoregressive models minimize one loss, which is stable. GANs play a game, which is delicate and can lose modes.

Then the present roles. Diffusion and flow matching lead for images, audio and video. Autoregressive models lead for text. VAEs with a small adversarial loss are the compressors in front of them. Adversarial losses make few-step generation sharp. Classical flows are used where the density itself is needed, in inference and physics, and autoregressive flows are returning as continuous output heads of transformers. The choice depends on whether the task needs likelihood, speed, control or quality.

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

**Q9 (math). "What divergence does the non-saturating generator loss minimise?"**

With the best discriminator held fixed during the generator's step, the gradient is $-\sum_xs(x)\log D^\ast(x)$, where $s$ is the change of $p_g$ and $\sum_xs=0$. The gradient of $2\thinspace\mathrm{KL}(m\Vert p_d)$ is $\sum_xs\log\frac{m}{p_d}$. Because $m/p_d=1/(2D^\ast)$, the two agree, and the constant $\log2$ drops out.

The same quantity equals $\mathrm{KL}(p_g\Vert p_d)-2\thinspace\mathrm{JS}(p_g,p_d)$, the form in which Arjovsky and Bottou gave it. Do not conclude from the minus sign that the generator is pushed away from the data. The sum is a proper divergence, zero only at $p_g=p_d$. It charges at most a bounded amount for a missing mode and an unlimited amount for implausible samples, so it seeks modes. Its practical advantage is the strong slope when the discriminator rejects the samples. And in real training the discriminator is not perfect, so the statement describes a tendency.

**Q10 (math). "Gradient descent–ascent diverges on your game. Give the condition for local convergence and two fixes."**

Linearize around the solution. One step multiplies the error by $I-hJ$, where $J$ is the matrix of derivatives of the field of both players' slopes. For an eigenvalue $\mu=\alpha+i\beta$ the size of $1-h\mu$ is below 1 exactly if $\alpha>0$ and $h<2\alpha/(\alpha^2+\beta^2)$. Purely opposing players have $\alpha=0$, and no step size works.

The first fix changes the algorithm. Extragradient has the linear map $I-hJ+h^2J^2$, and on the bilinear game its eigenvalues have size $\sqrt{1-h^2+h^4}<1$. Optimistic updates approximate it with the previous slope. The second fix changes the game. A zero-centred gradient penalty adds $\gamma$ to the discriminator's diagonal block, and the eigenvalues get the real part $\gamma/2$, as long as $\gamma$ is not too large. This is why $R_1$ gives local convergence even for data on thin surfaces (Mescheder et al., 2018). Adam and unequal learning rates change the dynamics further and are not covered by this simple condition.

**Q11 (depth). "Why does a normalising flow struggle with well-separated modes, quantitatively?"**

In one dimension the increasing map from $\mathcal N(0,1)$ to a target is unique, and its slope is the base density divided by the target density, $\varphi(u)/p(T(u))$. So it is steep wherever the target has little mass. For two modes with standard deviation 0.5 at $\pm m$, the slope in the middle is $\frac12e^{2m^2}$: 3.7, 45 and 1,490 for distances 2, 3 and 4. In more dimensions the strip that is sent into the gap must still separate the Gaussian into halves, so it must be thin, and the stretch is similar.

Then add the point that many candidates miss. Maximum likelihood hardly punishes the failure. A bridge with a share $\epsilon$ of the mass costs only about $\epsilon$ nats. In our experiment a flow with clusters 8 apart had a KL divergence of 0.02 and still put at least 50 times too much mass between them. So one must look at samples or at a precision measure, not only at the likelihood.

**Q12 (depth). "When would you choose a residual flow over a coupling flow, and what does it cost?"**

A residual flow uses free-form blocks $y=x+g(x)$ and asks only that $g$ has a Lipschitz constant below 1. Every layer transforms all coordinates. The costs: the inverse is a fixed-point iteration, a few tens of passes. The log-determinant is an infinite series of traces, estimated with random probes, and made unbiased with a random number of terms. This puts noise into the likelihood and its gradient. And a constant below 1 means that a single block can stretch by less than a factor of 2, so strong stretching needs many blocks.

Coupling flows give the exact log-determinant and the inverse in one pass, but change only half of the coordinates per layer. I would choose residual flows when an unrestricted, symmetric architecture matters more than exact cheap likelihoods, for example for a joint classifier and density model. For fast sampling I would choose coupling, and for density alone autoregressive layers.

```python
# Checks for Q9-Q12.
import numpy as np
h = 0.1
print("Q10 extragradient modulus on the bilinear game:", round(abs(1 - 1j * h - h ** 2), 6), " sqrt(1 - h^2 + h^4) =", round(np.sqrt(1 - h ** 2 + h ** 4), 6),
      " GDA modulus:", round(abs(1 - 1j * h), 6))
print("Q11 slopes 0.5 exp(2 m^2) for separations 2, 3, 4:", [round(0.5 * np.exp(2 * m * m), 1) for m in (1.0, 1.5, 2.0)])
```

**Q13 (implementation). "Your WGAN-GP trains without an error, but the critic's slope grows without limit. Where do you look?"**

First I would check that the penalty reaches the weights. If the input gradient was computed without `create_graph=True`, it is a constant for the optimizer. The loss value contains the penalty, but its gradient does not. A test takes one minute. For the linear critic with $w=(3,4)$ and the coefficient 2, the weights must receive (9.6, 12.8).

Then the reduction. The slope must be a norm per example, over all its pixels, and then an average over the batch. Taking one norm over the whole batch gives a different and much weaker penalty per example. Then the sum trick: I differentiate the *sum* of the critic outputs with respect to the inputs, which gives each example its own gradient only if examples do not influence each other. Batch normalization in the critic breaks this. Further candidates are a penalty that is applied every 16 steps and not multiplied by 16, and half precision, in which small slopes can be rounded to zero. ReLU is not the culprit, although its second derivative is zero almost everywhere. The slope of the network still depends on the weights through the active paths.

**Q14 (math). "What does a relativistic discriminator learn, and does it cure mode collapse?"**

It is trained with $\mathrm{softplus}(D(y)-D(x))$ on pairs of a real $x$ and a generated $y$. For a pair shown in random order the odds that $x$ is the real one are the ratio of $p_d/p_g$ at $x$ and at $y$. So the best $D$ is $\log(p_d/p_g)$ plus a constant. It learns the same function as the classic one, but only up to a shift, since only differences enter.

For a fixed $D$ the best response of the generator is still to repeat the highest-scoring output. So the best-response argument for collapse remains. What improves is the landscape: Sun et al. (2020) prove that the pair loss has no bad basins on a finite data set, where the separate loss has exponentially many. Convergence is another matter. Without a gradient penalty the training need not converge. In the experiments of the R3GAN paper all 1,000 modes were found only with the pair loss *and* both penalties.

**Q15 (design). "We compress product images to a small code and the reconstructions are blurred. Would you add a GAN loss? How?"**

First I ask what the images are for. If customers must see true details such as the text on a label, an adversarial loss is dangerous, because it invents plausible details. Then I would rather spend more bits or a larger decoder.

If plausible texture is enough, I start from a stable model with a pixel loss and a perceptual loss. I add a patch discriminator, because the coarse content is already fixed and only texture is missing. I switch it on after a warm-up, with a weight that balances the gradient norms at the last decoder layer, and with $R_1$ or spectral normalization. I watch three things separately: distortion against the original, a perceptual or feature distance, and the share of visible errors in a human check of text and faces. I expect the pixel error to get slightly *worse* while the pictures look better. That is not a bug. A sharp guess has a larger squared error than the average. I keep the version without the adversarial loss as a baseline, and train at least three seeds.

**Q16 (depth). "You trained a conditional flow as a posterior for a simulator. How do you know that it is right?"**

There are three levels. *The method on a known case.* With prior $\mathcal N(0,1)$ and noise variance 0.25 the exact posterior is $\mathcal N(0.8x,0.2)$. If the program does not find this, there is a bug. *Calibration on simulated data.* Draw a true $\theta$, simulate, sample from the posterior and note the rank of the truth. The ranks must be uniform. A U-shape means too narrow, a hump too wide, a slope means bias. This test is an average over the prior, so a posterior that ignores the data passes it. So I also check that the posterior is narrower than the prior, and I compare the expected log density of the truth with that of simpler models. *The real observation.* Simulate from the fitted posterior and compare with the measurement. If the real data lie outside everything the simulator produced, the network extrapolates, and no amount of calibration on simulations detects this.

If the inverse direction matters, I also check the round trip of the flow and the total mass on a grid for a low-dimensional case.

**Q17 (project). "Choose a generative model from a project of yours. Where did its data come from? Follow one example from its origin to the exact input and target the model saw."** *(Reported: ByteDance, PracHub, 2026, in our wording.)*

The interviewer checks whether you know your own pipeline. For a GAN on product photos a good answer follows one picture. It names the source and the permission, the filter that let it pass, the crop and the interpolation, the scaling to values between −1 and 1, and the random augmentation. Then it says what "target" means here. There is no target image. The picture is a *positive example* for the discriminator, the noise vector is the input of the generator, and the label "real" with or without smoothing is the only target. Say that the same augmentation was applied to generated images, and why (leaking).

For a flow the interesting step is the dequantization: which noise was added, and with which scaling the bits per dimension were computed. Add how you removed duplicates, how you kept near copies out of the test set, and one mistake that you found on the way, for example two different resizing methods for training images and for FID. Do not invent numbers that you do not remember.

**Q18 (concepts). "What is the difference between a generative and a discriminative model? Where does a GAN fit?"** *(Reported: Google, PracHub, 2026, for a spam filter, in our wording.)*

A discriminative model learns $p(y\mid x)$, the label given the input, for example logistic regression. A generative model learns how the inputs come about, $p(x)$ or $p(x\mid y)p(y)$, for example naive Bayes. With Bayes' rule the second also gives a classifier. For a spam filter both can be right. The generative one often needs fewer examples if its assumptions roughly hold, and the discriminative one is usually better with much data.

A GAN contains both. The discriminator is an ordinary discriminative classifier for "real or generated". The generator is a generative model, though one that only samples and cannot state $p(x)$. The bridge is the density ratio: the classifier's logit is $\log(p_d/p_g)$. That is how a discriminative learner can train a generative one.

## Exercises

The first eight exercises repeat the main ideas. The others go from easy to hard.

**Exercise 23.1.** Show that $V(D^\ast,G)=-\log4+2\thinspace\mathrm{JS}(p_d\Vert p_g)$.

*Solution.* Write $p$ for the data, $q$ for the generator and $m=(p+q)/2$. Then $`\mathbb E_p[\log\frac{p}{p+q}]=\mathbb E_p[\log\frac{p}{2m}]=\mathrm{KL}(p\Vert m)-\log2`$. In the same way the second term is $\mathrm{KL}(q\Vert m)-\log2$. JS is the average of the two KL terms, so the sum is $2\thinspace\mathrm{JS}-2\log2$.

**Exercise 23.2.** Compute the log-determinant of an affine coupling layer in which the scale network outputs $s=(0.5,-0.2,0.1)$ for the transformed half.

*Solution.* It is the sum, $0.5-0.2+0.1=0.4$. The layer expands the local volume by $e^{0.4}\approx1.49$, so the density falls by this factor.

**Exercise 23.3.** Why does WGAN-GP evaluate the gradient penalty on interpolates between real and fake samples?

*Solution.* A differentiable optimal critic has unit gradient norm along the straight lines between points that the best transport plan connects. Enforcing the constraint everywhere is impossible. Random interpolates put the penalty in the region between the two distributions, where the generated samples have to travel. They are only an approximation of the right lines, because the pairs are drawn independently.

**Exercise 23.4.** A flow models 8-bit images of $32\times32\times3$ pixels with negative log-likelihood (in nats) of 6,500 per image after uniform dequantization. What is that in bits per dimension?

*Solution.* There are 3,072 dimensions. If the density was computed for the values $k+u$ between 0 and 256, the discrete bound equals the density, and the result is $6500/(3072\ln2)\approx3.05$ bits per dimension. If the density was computed after a division by 256, one would have to add 8.

**Exercise 23.5.** Show that the Donsker–Varadhan bound is at least the NWJ bound for any fixed critic $T$, and that the two have the same supremum over a critic class closed under adding constants.

*Solution.* Let $y=\mathbb E_Qe^T$. The NWJ bound is $\mathbb E_PT-y/e$, and the Donsker–Varadhan bound is $\mathbb E_PT-\log y$. Their difference is $y/e-\log y$. This is never negative, because $\log y\le y/e$, with equality at $y=e$. For the critic $T+c$ the NWJ bound is $\mathbb E_PT+c-e^{c-1}y$. The derivative $1-e^{c-1}y$ is zero at $c=1-\log y$. There the bound equals $\mathbb E_PT-\log y$, the Donsker–Varadhan value of $T$. So optimizing the constant closes the gap.

**Exercise 23.6.** For the regularised game $L=\frac a2\theta^2+b\theta\psi-\frac c2\psi^2$ with $a=c$, find the eigenvalues of the GDA Jacobian and the largest step size for local convergence.

*Solution.* The field is $(a\theta+b\psi,\thinspace-b\theta+a\psi)$, so $`J=\begin{pmatrix}a&b\cr-b&a\end{pmatrix}`$. The equation $(a-\mu)^2+b^2=0$ gives $\mu=a\pm ib$. The step must satisfy $h<2a/(a^2+b^2)$. With $a=0.1$ and $b=1$ this is $0.2/1.01\approx0.198$. Without regularisation, $a=0$, no step size works.

**Exercise 23.7.** Derive the slope of the increasing transport map from $\mathcal N(0,1)$ to a target density $p$, and evaluate it at the origin for the mixture $\frac12\mathcal N(-m,s^2)+\frac12\mathcal N(m,s^2)$.

*Solution.* The map preserves quantiles, $F(T(u))=\Phi(u)$. Differentiating gives $p(T(u))T'(u)=\varphi(u)$. By symmetry $T(0)=0$, and $p(0)=\frac1{s\sqrt{2\pi}}e^{-m^2/(2s^2)}$. So $T'(0)=s\thinspace e^{m^2/(2s^2)}$. With $s=0.5$ this is $\frac12e^{2m^2}$.

**Exercise 23.8.** Prove that the Russian-roulette estimator $\sum_{k=1}^Na_k/P(N\ge k)$ is unbiased for $\sum_{k=1}^\infty a_k$ when the series converges absolutely.

*Solution.* Write the estimator as an infinite sum with a switch: $\sum_{k\ge1}\mathbf 1[N\ge k]\thinspace a_k/P(N\ge k)$, where $\mathbf 1[\cdot]$ is 1 if the statement holds and 0 otherwise. The expectation of the switch is $P(N\ge k)$, which cancels the denominator, so each term has the expectation $a_k$. Exchanging expectation and infinite sum is allowed because the sum of the expected absolute values is $\sum|a_k|$, which is finite (dominated convergence). The variance is another matter. It depends on how fast $P(N\ge k)$ falls compared with $|a_k|$.

### Warm-up

**Exercise 23.9.** The data are red with probability 0.9. The generator makes red with probability 0.3. What does the best discriminator say for each colour, and in which direction does the generator move?

*Solution.* For red $0.9/1.2=0.75$, and for blue $0.1/0.8=0.125$. Red looks much more real, so the generator increases its share of red, for both kinds of loss.

**Exercise 23.10.** A discriminator gives the logit −4 to a generated sample. Compute the slopes of the two generator losses.

*Solution.* $\sigma(-4)=0.018$. The saturating loss has the slope −0.018, the non-saturating one −0.982, about 55 times more.

**Exercise 23.11.** Both networks of a GAN are perfect. What is the discriminator's loss, the sum of both cross-entropy terms? Is this a sign of failure?

*Solution.* The discriminator says 1/2 everywhere, so the loss is $2\log2=1.386$. It is the right value at the solution. But a discriminator that has learned nothing has the same loss, so the number alone proves nothing.

**Exercise 23.12.** Distribution $p$ has mass 0.4 at 0 and 0.6 at 2. Distribution $q$ has mass 1 at 1. Compute $W_1$ and a critic that proves it.

*Solution.* Everything must go to 1, and every point travels a distance of 1. So $W_1=1$. The critic $f(x)=|x-1|$ is 1-Lipschitz, with averages 1 under $p$ and 0 under $q$. The difference is 1.

**Exercise 23.13.** For $z=(-1,2)$ apply the layer $x_1=z_1$, $x_2=z_2\cdot2^{z_1}+z_1$. Give $x$, the log-determinant and $\log p_X(x)$.

*Solution.* $x_1=-1$ and $x_2=2\cdot0.5-1=0$. The log-determinant is $-\ln2=-0.693$. The base density is $-1.838-\frac12(1+4)=-4.338$. Subtracting the log-determinant gives −3.645. The layer compresses here, so the density rises.

**Exercise 23.14.** An invertible 1 × 1 convolution uses $`W=\begin{pmatrix}1&2\cr3&4\end{pmatrix}`$ on a 16 × 16 image with two channels. Compute its log-determinant.

*Solution.* $\det W=4-6=-2$. The absolute value counts, so the result is $256\ln2=177.4$. A negative determinant only means that the orientation is mirrored.

**Exercise 23.15.** Estimate the spectral norm of $`W=\begin{pmatrix}2&0\cr0&1\end{pmatrix}`$ with power iteration from $u=(1,1)/\sqrt2$. How fast does it converge?

*Solution.* After one round $v\propto(2,1)$ and $Wv\propto(4,1)$. After $k$ rounds $u\propto(4^k,1)$. The unwanted part shrinks by the factor 4 each time, the square of the ratio of the singular values. The first estimate is $\Vert Wv\Vert=\sqrt{17/5}=1.84$, and the second is $\Vert W(8,1)\Vert/\sqrt{65}=\sqrt{257/65}=1.99$.

### Calculations and derivations

**Exercise 23.16.** The data have the two clusters with probabilities (0.5, 0.5), and the generator has (0.9, 0.1). Compute the reverse KL divergence and $2\thinspace\mathrm{KL}(m\Vert p_d)$.

*Solution.* Reverse KL: $0.9\ln1.8+0.1\ln0.2=0.529-0.161=0.368$. The average is $m=(0.7,0.3)$, so $2(0.7\ln1.4+0.3\ln0.6)=2(0.2355-0.1532)=0.165$. The non-saturating objective complains less than half as much.

**Exercise 23.17.** Show that with smoothed labels, 0.9 for real and 0 for generated samples, the best discriminator is $0.9p_d/(p_d+p_g)$. What does the logit look like far from the generated samples?

*Solution.* At one $x$ the discriminator maximizes $p_d(0.9\log y+0.1\log(1-y))+p_g\log(1-y)$. The derivative is $\frac{0.9p_d}{y}-\frac{0.1p_d+p_g}{1-y}$. Setting it to zero gives $0.9p_d(1-y)=y(0.1p_d+p_g)$, so $y=0.9p_d/(p_d+p_g)$. Where $p_g=0$ this is 0.9, and the logit is $\ln9=2.2$ and not infinite.

**Exercise 23.18.** Compute the convex conjugate of $f(u)=(u-1)^2$, treating $u$ as any real number, and the best critic.

*Solution.* Maximize $tu-(u-1)^2$. The derivative $t-2(u-1)$ is zero at $u=1+t/2$. The value is $t+\frac{t^2}2-\frac{t^2}4=t+\frac{t^2}4$. The best critic is the slope, $T^\ast=2(p/q-1)$. Since density ratios cannot be negative, the relevant slopes start at −2.

**Exercise 23.19.** In the one-point game with $R_1$ and simultaneous steps, find the eigenvalues for $\gamma=0.6$ and the largest possible step size.

*Solution.* $\mu=\frac{0.6\pm\sqrt{0.36-1}}2=0.3\pm0.4i$. Then $\alpha^2+\beta^2=0.25$, so $h<2\cdot0.3/0.25=2.4$. The product of the two eigenvalues is always 1/4 here, so as long as they are complex the limit is $4\gamma$.

**Exercise 23.20.** The discriminator's learning rate is $r$ times that of the generator. Find the eigenvalues in the one-point game without a penalty and with $R_1$. What does this say about two time scales?

*Solution.* The second row of $J$ is multiplied by $r$. Without a penalty $\mu^2+\frac r4=0$, so $\mu=\pm\frac i2\sqrt r$. The rotation becomes faster, and there is still no pull. With the penalty $\mu^2-r\gamma\mu+\frac r4=0$, and the real part is $\frac{r\gamma}2$ as long as the roots are complex. So a faster discriminator strengthens the pull of a penalty but cannot replace it.

**Exercise 23.21.** Real data are uniform on two points, and the generator always outputs the first. A discriminator sees packs of $k$ samples. How large is the total variation between real and generated packs?

*Solution.* The generated pack is always (first, …, first). A real pack looks like this with probability $2^{-k}$. The total variation is $1-2^{-k}$: 0.5, 0.75, 0.875, … A collapsed generator becomes easier to recognize with every additional sample.

**Exercise 23.22.** A flow layer in one dimension is $x=z^3$. Give the density of $x$ for a standard Gaussian $z$. Is this a legal flow layer?

*Solution.* $z=x^{1/3}$ and $dx/dz=3z^2$. So $p_X(x)=\varphi(x^{1/3})/(3|x|^{2/3})$ for $x\ne0$. The map is one-to-one, but its slope is 0 at $z=0$. The inverse is not differentiable there, and the density is infinite at $x=0$. The formula holds elsewhere, and the total mass is 1, but a layer with slope 0 is numerically dangerous. One uses maps with a positive lower bound for the slope.

**Exercise 23.23.** Show that a flow with only additive coupling layers and a standard Gaussian base in two dimensions cannot represent a density that is higher than $\frac1{2\pi}$ anywhere.

*Solution.* Additive layers have log-determinant 0. So $p_X(x)=p_Z(z)\le\frac1{2\pi}=0.159$ for every $x$. A Gaussian with standard deviation 0.5 has the peak $\frac1{2\pi\cdot0.25}=0.637$, so it is out of reach. NICE therefore adds a final diagonal scaling layer. This allows one global change of volume and still no local one.

**Exercise 23.24.** Derive the density change of the linear continuous flow $dz/dt=Az$ for $`A=\begin{pmatrix}0&-1\cr1&0\end{pmatrix}`$, and explain it.

*Solution.* The trace is 0, so the log density does not change along a path. The field is a rotation around the origin, and rotations preserve areas. A field can move points a lot and still leave densities unchanged. Only its divergence matters.

**Exercise 23.25.** How large is the variance of Hutchinson's estimator $v^\top Av$ with random signs for $`A=\begin{pmatrix}1&2\cr3&4\end{pmatrix}`$? What changes for a diagonal matrix?

*Solution.* The values are 10 and 0, each with probability one half, so the mean is 5 and the variance is 25. In general the diagonal contributes nothing, because $v_i^2=1$. The variance is $\sum_{i< j}(A_{ij}+A_{ji})^2=5^2$. For a diagonal matrix one probe is exact.

### Code and diagnosis

**Exercise 23.26.** A student's flow has a training loss that falls to −∞, but the samples are useless. The code computes `logp = base.log_prob(z) + logdet`, where `z, logdet = forward(x)` and `logdet` is `s.sum(-1)` for `z = (x - t) * torch.exp(-s)`. Find the error.

*Solution.* The map from $x$ to $z$ divides by $e^s$. Its log-determinant is $-\sum s$ and not $+\sum s$. With the wrong sign the model is rewarded for pressing all data to the origin. A growing $s$ drives $z$ to zero, where the base density is highest, and at the same time the false `logdet` grows without limit. A comparison with the full Jacobian of a small input finds this at once. A round-trip test does not find it, because the inverse itself is right.

**Exercise 23.27.** In a GAN program the generator does not learn. Its update computes `with torch.no_grad(): score = D(G(z))` and then a loss of `score`. What is wrong, and what is the right way to save work?

*Solution.* Inside `no_grad` nothing is recorded, so no gradient reaches the generator, and the backward pass fails or does nothing. The discriminator must be part of the recorded computation. To save work and avoid stale gradients, freeze the discriminator's *parameters* with `requires_grad_(False)` during the generator step, or ask the backward pass only for the generator's parameters, as the experiment program does with `backward(inputs=G)`.

**Exercise 23.28.** Write a function that computes the $R_1$ penalty for a batch of images, and state how you would test it.

*Solution.*

```python
# Exercise 23.28: the R1 penalty and a test with a known answer.
import torch


def r1_penalty(discriminator, images, gamma):
    images = images.detach().requires_grad_()
    scores = discriminator(images)
    grad, = torch.autograd.grad(scores.sum(), images, create_graph=True)
    # One squared norm per image, over all its pixels, then the batch average.
    return gamma / 2 * grad.square().flatten(1).sum(1).mean()


pixels = torch.randn(5, 3, 4, 4)
scale = torch.tensor(2.0, requires_grad=True)
value = r1_penalty(lambda x: (scale * x).flatten(1).sum(1), pixels, gamma=1.0)
value.backward()
# Slope 2 at each of 48 pixels: 1/2 * 48 * 4 = 96, derivative 1/2 * 48 * 2 * 2 = 96.
assert abs(value.item() - 96) < 1e-3 and abs(scale.grad.item() - 96) < 1e-3
print("R1 penalty test passed")
```

The test uses a discriminator whose slope is known, and it checks the derivative with respect to the parameter as well. Further tests: the penalty must not change when the batch is duplicated, and it must be computed on the scores before the sigmoid.

**Exercise 23.29.** The FID of model A is 6.1 with 10,000 samples, and that of model B is 5.4 with 50,000 samples. Which one is better?

*Solution.* One cannot say. The estimate is too large on average, and the excess falls roughly like one over the number of samples. A was measured with five times fewer samples, so its score contains more bias. Recompute both with the same number, the same real statistics and the same resizing, and several times. Even then the bias may differ between the models, and extrapolating to infinitely many samples is better.

**Exercise 23.30.** A flow is trained on 8-bit images with the scaling $x=k/255$ and without noise. The reported result is 1.2 bits per dimension, far better than the literature. What happened?

*Solution.* The data lie on 256 points per coordinate, so the density can build spikes, and the continuous likelihood is not a bound for anything discrete. Add uniform noise before the scaling, $x=(k+u)/256$, and include the term $D\log256$. A quick test: with a constant density on the unit cube the program must report exactly 8 bits.

### Harder questions

**Exercise 23.31.** Show that $W_1$ between $\mathcal N(\mu,1)$ and $\mathcal N(0,1)$ in one dimension is $|\mu|$, by a plan and by a critic.

*Solution.* The plan that shifts every point by $\mu$ has the cost $|\mu|$, so $W_1\le|\mu|$. The critic $f(x)=\mathrm{sign}(\mu)\thinspace x$ is 1-Lipschitz, and the difference of the averages is $|\mu|$, so $W_1\ge|\mu|$. This is the test problem of the critic experiment, with $\mu=3$.

**Exercise 23.32.** Let the best discriminator of the hinge loss be fixed. In which regions does the generator receive a gradient from it? Why is this no contradiction to the usefulness of the loss?

*Solution.* The best $D$ is +1 where $p_d>p_g$ and −1 where $p_d< p_g$. It is constant in each region, so its slope is 0 almost everywhere, and a sample inside a region feels nothing. In practice the discriminator is a smooth network with a penalty or spectral normalization, not this ideal function, and its transition between the regions has a finite slope. The example shows again that statements about divergences hold for perfect discriminators, while the learning signal comes from imperfect ones.

**Exercise 23.33.** Prove that any distribution on the line with a positive continuous density can be produced from a standard Gaussian by one increasing map. Why does this not make deep flows unnecessary in many dimensions?

*Solution.* Take $T=F^{-1}\circ\Phi$. If $z$ is Gaussian, $\Phi(z)$ is uniform on (0, 1), and $F^{-1}$ of a uniform number has the distribution function $F$. $T$ is increasing and differentiable, because $F'=p>0$. In many dimensions the same works coordinate by coordinate: first $x_1$, then $x_2$ given $x_1$, and so on. So an autoregressive flow with *arbitrary* increasing functions needs only one layer. The conditional distribution functions depend on the earlier coordinates in a complicated way, though, and affine or spline layers approximate them only roughly. Depth replaces this missing flexibility.

**Exercise 23.34.** A Boltzmann generator is trained on samples from only one of two equally likely states of a molecule. The importance weights of its samples are all about equal. What is the effective sample size, and what is the true error of an average?

*Solution.* With equal weights the effective sample size is the number of samples, the best possible value. But all samples come from one state. If the quantity of interest is 0 in the first state and 1 in the second, the estimate is about 0 and the truth is 0.5. The weights can correct the *shape* of what the flow covers. They say nothing about regions where the flow never goes. In theory a flow has positive density everywhere and the estimate converges, but the needed number of samples may be astronomically large. One needs independent evidence, such as simulations at high temperature or from other starting points.

**Exercise 23.35.** Explain why a perfect discriminator between data and model lets you *correct* the samples of a generator, and what limits this in practice.

*Solution.* The logit $a(x)=\log(p_d/p_g)$ gives the density ratio $e^{a(x)}$. So one can accept a generated sample with a probability proportional to $e^{a(x)}$, or give it this weight. The accepted samples follow $p_d$. Two limits: a mode that the generator never visits cannot be recovered, because $p_g=0$ there. And a real discriminator gives a rough estimate of the ratio, whose errors are exponentiated. It should be calibrated on held-out data first (Chapter 11).

**Exercise 23.36.** For the least-squares loss with target $b$ for real, $a$ for generated samples in the discriminator, and target $c$ in the generator, find the best discriminator. For which targets does it stop pushing at the solution?

*Solution.* At one $x$ minimize $p_d(D-b)^2+p_g(D-a)^2$. The derivative is zero at $D^\ast=\frac{b\thinspace p_d+a\thinspace p_g}{p_d+p_g}$. When $p_g=p_d$, it is the constant $\frac{a+b}2$. A constant discriminator has slope 0 in $x$, so no sample is pushed, whatever $c$ is. The value of $c$ changes the size of the pull on the way: the generator's slope in $D$ is proportional to $D-c$.

### Check the hand calculations

This program repeats the small calculations of the text and of the exercises. It stops with an error if one of them is wrong.

```python
# The small calculations of this chapter, repeated by the computer.
from math import exp, log, pi, sqrt
import numpy as np


def near(x, y, tol=0.006):
    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
    return len(x) == len(y) and all(abs(x - y) <= tol * abs(y) + 1e-12)


def kl_div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    keep = a > 0
    return float(np.sum(a[keep] * np.log(a[keep] / b[keep])))


def js_div(a, b):
    middle = (np.asarray(a) + np.asarray(b)) / 2
    return (kl_div(a, middle) + kl_div(b, middle)) / 2


def sig(a):
    return 1 / (1 + exp(-a))


# The colour game.
assert near([0.75 * log(0.6) + 0.25 * log(0.3), 0.5 * log(0.4) + 0.5 * log(0.7)],
            [-0.684, -0.636])
g, path = 0.5, []
for _ in range(2):
    red, blue = 0.75 / (0.75 + g), 0.25 / (1.25 - g)
    slope = log(1 - red) - log(1 - blue)
    g = g - 0.2 * slope
    path += [red, blue, slope, g]
assert near(path, [0.6, 0.333, -0.511, 0.602, 0.555, 0.386, -0.321, 0.667])
assert near([sig(-6), 1 - sig(-6), sig(-2), sig(2)],
            [0.0025, 0.9975, 0.119, 0.881], 0.02)
one, data = [1, 0], [0.5, 0.5]
mix = [0.75, 0.25]
assert near([kl_div(one, data), 2 * js_div(one, data), 2 * kl_div(mix, data)],
            [0.693, 0.431, 0.262])
assert near(kl_div(one, data) - 2 * js_div(one, data), 2 * kl_div(mix, data), 1e-9)
p, q = np.array([0.75, 0.25]), np.array([0.25, 0.75])
pairs, swapped = np.outer(p, q).ravel(), np.outer(q, p).ravel()
assert near([js_div(p, q), js_div(pairs, swapped)], [0.1308, 0.2300])
T = 1 + np.log(p / q)
assert near([*T, p @ T - q @ np.exp(T - 1), kl_div(p, q)],
            [2.099, -0.099, 0.549, 0.549])
assert near(1024 * np.array([0.01, 0.1]) ** 3, [0.001, 1.02], 0.03)
w = np.array([3.0, 4.0])
assert near(4 * (np.linalg.norm(w) - 1) * w / 5, [9.6, 12.8])
# Two games, look-ahead, eigenvalues.
points, x = [], np.array([1.0, 0.0])
for _ in range(3):
    x = np.array([x[0] - x[1], x[1] + x[0]])
    points.append(tuple(x))
assert points == [(1, 1), (0, 2), (-2, 2)]
J = np.array([[0, 1], [-1, 0]])
x = np.array([1.0, 0.0])
assert near(x - 0.5 * J @ (x - 0.5 * J @ x), [0.75, 0.5])
for gamma, expected in ((0.6, [0.3 + 0.4j]), (2.0, [0.134, 1.866])):
    mu = np.linalg.eigvals([[0, -0.5], [0.5, gamma]])
    assert all(min(abs(mu - e)) < 1e-3 for e in expected)
# Packing, projection, demodulation, balance of gradients.
clusters = np.full(10, 0.1)
missing = np.r_[[0, 0], [0.125] * 8]
uneven = np.r_[[0.14] * 5, [0.06] * 5]
for model, single, double in ((missing, 0.2, 0.36), (uneven, 0.2, 0.24)):
    gap = abs(np.outer(clusters, clusters) - np.outer(model, model)).sum() / 2
    assert near([abs(clusters - model).sum() / 2, gap], [single, double])
styled = np.array([3 * 2, 4 * 0.5])
assert near([sqrt(40), *styled / sqrt(40)], [6.32, 0.949, 0.316])
# Flows: density of the followed layer, 1 x 1 convolution, series, traces.
assert near([-log(2 * pi) - 0.625 - log(2), 0.5 * log(2) * 2 + 1], [-3.156, 1.693])
assert near([64 * log(1.5), exp(0.4), 256 * log(2)], [25.95, 1.49, 177.4])
xi = 0.5
assert near([(xi**2 + 2 * xi * (1 - xi)) / 1.125,
             (0.5 * xi**2 + 2 * xi * (1 - xi) + 2 * (1 - xi) ** 2) / 1.125**2],
            [0.667, 0.889])
a, b, c = -1 + 2 / 3 * 0.5, 2 - 2 / 3 * 0.5, -2 / 3
assert near([a, b, 2 * c / (-b - sqrt(b * b - 4 * a * c))], [-0.667, 1.667, 0.5])
value, seen = 3.0, []
for _ in range(4):
    value = 3 - 0.5 * value
    seen.append(value)
assert near(seen, [1.5, 2.25, 1.875, 2.06])
A = np.array([[1, 2], [3, 4]])
probes = [np.array(v) @ A @ np.array(v) for v in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
assert probes == [10, 0, 0, 10] and np.var(probes) == 25
# Dequantization, bits, typical set, bridge.
assert near([log(0.6), (log(0.9) + log(0.3)) / 2], [-0.511, -0.655])
assert near(0.75 * log(0.9 / 1.5) + 0.25 * log(0.3 / 0.5), log(0.6))
assert near([5000 / 3072 / log(2), 6500 / 3072 / log(2), log(100), sqrt(1536)],
            [2.35, 3.05, 4.6, 39.2])
assert near(0.5 * np.exp(2 * np.array([1, 1.5, 2, 4]) ** 2),
            [3.7, 45, 1490, 3.9e13], 0.02)
assert 16 * 16 * 6 == 1536 == 8 * 8 * 24 and 8 * 8 * 12 == 768
# Posteriors and weights.
assert near([1 / (1 + 4), 4 / 5, 1 - 0.25 / 1.25, 64 / 22], [0.2, 0.8, 0.8, 2.9])
# Exercises.
assert near([0.9 / 1.2, 0.1 / 0.8, sig(-4), sig(4) / sig(-4)],
            [0.75, 0.125, 0.018, 55], 0.01)
assert near(-log(2 * pi) - 2.5 + log(2), -3.645)
assert near([sqrt(17 / 5), sqrt(257 / 65)], [1.84, 1.99])
assert near([kl_div([0.9, 0.1], data), 2 * kl_div([0.7, 0.3], data)], [0.368, 0.165])
assert near([log(9), 1 / (2 * pi), 1 / (0.5 * pi)], [2.2, 0.159, 0.637])
assert near([1.01**500, 2 * 0.3 / 0.25], [145, 2.4])
print("all small calculations of this chapter: passed")
```

## Fundamentals and follow-up

### Flow densities under change of units

**Fundamentals.** Let $X$ be uniform on $[0,1]$ and $Y=2X$. What is the density inside the support of $Y$?

**Follow-up.** For a differentiable increasing bijection $y=g(x)$ with $g'(x)>0$, derive the transformed density $p_Y(y)$ from the cumulative distribution.

### Worked solutions

**Fundamentals.** The support is $[0,2]$. Uniformity is preserved by constant stretching, and the total probability of 1 is now spread over a length of 2. So the density is 1/2, and it integrates to one.

**Follow-up.** Since $g$ is increasing, $Y\le y$ happens exactly when $X\le g^{-1}(y)$. So $P(Y\le y)=P(X\le g^{-1}(y))$. Differentiate both sides with respect to $y$. The left side gives $p_Y(y)$. By the chain rule the right side gives $p_X(g^{-1}(y))$ times the derivative of the inverse. That derivative follows from $g(g^{-1}(y))=y$. Differentiating gives $g'(g^{-1}(y))\cdot(g^{-1})'(y)=1$, so $(g^{-1})'(y)=1/g'(g^{-1}(y))$. Together

```math
p_Y(y)=\frac{p_X(g^{-1}(y))}{g'(g^{-1}(y))} .
```

Regions that are stretched by a large derivative have a lower density per unit of $y$. With $g(x)=2x$ this is $1/2$, the answer above. For a decreasing $g$ the derivative is negative, and its absolute value takes its place.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

*Understanding Deep Learning*, chapters 15 and 16 ([B01](source:B01)), and Murphy's advanced-topics book ([B04](source:B04)) cover GANs and flows. A complete review of flows is Papamakarios et al., ["Normalizing flows for probabilistic modeling and inference"](https://arxiv.org/abs/1912.02762) (JMLR 2021), and a survey is Kobyzev et al., ["Normalizing flows: an introduction and review of current methods"](https://arxiv.org/abs/1908.09257) (2019).

*Added in December 2026.* What was read for this edition, and how far. Links to arXiv lead to the abstract, and each abstract was compared with the sentences of this chapter that use it. For the works marked "read in part" we also looked up the passages that the chapter quotes in the full text. No experiment of these works was repeated. Works of 2026 are mostly preprints.

**The game and its objectives.** Goodfellow et al., ["Generative adversarial networks"](https://arxiv.org/abs/1406.2661) (2014); Arjovsky and Bottou, ["Towards principled methods for training generative adversarial networks"](https://arxiv.org/abs/1701.04862) (2017), whose theorems are taken from the earlier edition of this chapter, since the abstract does not state them; Shannon et al., ["Non-saturating GAN training as divergence minimization"](https://arxiv.org/abs/2010.08029) (2020); Nowozin, Cseke and Tomioka, ["f-GAN"](https://arxiv.org/abs/1606.00709) (2016); Mao et al., ["Least squares generative adversarial networks"](https://arxiv.org/abs/1611.04076) (2016); Lim and Ye, ["Geometric GAN"](https://arxiv.org/abs/1705.02894) (2017), a margin view close to the hinge loss; Arjovsky, Chintala and Bottou, ["Wasserstein GAN"](https://arxiv.org/abs/1701.07875) (2017); Gulrajani et al., ["Improved training of Wasserstein GANs"](https://arxiv.org/abs/1704.00028) (2017, read in part: penalty, sampling rule, settings, clipping experiments, batch normalization); Jolicoeur-Martineau, ["The relativistic discriminator"](https://arxiv.org/abs/1807.00734) (2018); Sun, Fang and Schwing, ["Towards a better global loss landscape of GANs"](https://arxiv.org/abs/2011.04926) (2020). The derivations of the best discriminator for pairs and for the hinge loss, and the identity with the KL divergence of the average, are written out here and checked numerically.

**Regularization and dynamics.** Miyato et al., ["Spectral normalization for generative adversarial networks"](https://arxiv.org/abs/1802.05957) (2018, read in part: power iteration and the treatment of convolutions); Mescheder, Nowozin and Geiger, ["The numerics of GANs"](https://arxiv.org/abs/1705.10461) (2017); Mescheder, Geiger and Nowozin, ["Which training methods for GANs do actually converge?"](https://arxiv.org/abs/1801.04406) (2018, read in part: the one-point example, its penalties and the slow convergence of the non-saturating loss); Nagarajan and Kolter, ["Gradient descent GAN optimization is locally stable"](https://arxiv.org/abs/1706.04156) (2017); Heusel et al., ["GANs trained by a two time-scale update rule converge to a local Nash equilibrium"](https://arxiv.org/abs/1706.08500) (2017), which also introduces FID; Daskalakis et al., ["Training GANs with optimism"](https://arxiv.org/abs/1711.00141) (2017); Gidel et al., ["A variational inequality perspective on generative adversarial networks"](https://arxiv.org/abs/1802.10551) (2018); Roth et al., ["Stabilizing training of generative adversarial networks through regularization"](https://arxiv.org/abs/1705.09367) (2017), which connects noise and gradient penalties; Sønderby et al., ["Amortised MAP inference for image super-resolution"](https://arxiv.org/abs/1610.04490) (2016), the source of instance noise, a detail that the abstract does not mention; Zhao et al., ["Differentiable augmentation for data-efficient GAN training"](https://arxiv.org/abs/2006.10738) (2020); Karras et al., ["Training generative adversarial networks with limited data"](https://arxiv.org/abs/2006.06676) (2020, read in part: leaking and the limit of 0.8).

**Mode collapse.** Salimans et al., ["Improved techniques for training GANs"](https://arxiv.org/abs/1606.03498) (2016); Metz et al., ["Unrolled generative adversarial networks"](https://arxiv.org/abs/1611.02163) (2016); Lin et al., ["PacGAN"](https://arxiv.org/abs/1712.04086) (2017); Karras et al., ["Progressive growing of GANs"](https://arxiv.org/abs/1710.10196) (2017, read in part: the minibatch standard deviation); Khayatkhoei et al., ["Disconnected manifold learning for generative adversarial networks"](https://arxiv.org/abs/1806.00880) (2018); Lucic et al., ["Are GANs created equal?"](https://arxiv.org/abs/1711.10337) (2017); Kurach et al., ["A large-scale study on regularization and normalization in GANs"](https://arxiv.org/abs/1807.04720) (2018).

**Conditions, architectures, translation, discrete data.** Mirza and Osindero, ["Conditional generative adversarial nets"](https://arxiv.org/abs/1411.1784) (2014); Miyato and Koyama, ["cGANs with projection discriminator"](https://arxiv.org/abs/1802.05637) (2018); Brock, Donahue and Simonyan, ["BigGAN"](https://arxiv.org/abs/1809.11096) (2018); Karras et al., ["StyleGAN"](https://arxiv.org/abs/1812.04948) (2018) and ["StyleGAN2"](https://arxiv.org/abs/1912.04958) (2019, read in part: the droplets and the demodulation); Isola et al., ["pix2pix"](https://arxiv.org/abs/1611.07004) (2016); Zhu et al., ["CycleGAN"](https://arxiv.org/abs/1703.10593) (2017); Chu, Zhmoginov and Sandler, ["CycleGAN, a master of steganography"](https://arxiv.org/abs/1712.02950) (2017); Donahue et al., ["Adversarial feature learning"](https://arxiv.org/abs/1605.09782) (2016); Dumoulin et al., ["Adversarially learned inference"](https://arxiv.org/abs/1606.00704) (2016); Ledig et al., ["SRGAN"](https://arxiv.org/abs/1609.04802) (2016); Kanazawa et al., ["End-to-end recovery of human shape and pose"](https://arxiv.org/abs/1712.06584) (2017); Yu et al., ["SeqGAN"](https://arxiv.org/abs/1609.05473) (2016); Jang et al., ["Categorical reparameterization with Gumbel-softmax"](https://arxiv.org/abs/1611.01144) (2016); Maddison et al., ["The concrete distribution"](https://arxiv.org/abs/1611.00712) (2016); Chong and Forsyth, ["Effectively unbiased FID and inception score"](https://arxiv.org/abs/1911.07023) (2019). Details of the architectures that go beyond the abstracts, such as the patches of pix2pix, are general knowledge from the earlier edition.

**Adversarial losses today.** Esser et al., ["Taming transformers for high-resolution image synthesis"](https://arxiv.org/abs/2012.09841) (2020, read in part: the weight between the losses and the warm-up); Kong et al., ["HiFi-GAN"](https://arxiv.org/abs/2010.05646) (2020, read in part: discriminators and loss weights); Kang et al., ["Scaling up GANs for text-to-image synthesis"](https://arxiv.org/abs/2303.05511) (2023); Dhariwal and Nichol, ["Diffusion models beat GANs on image synthesis"](https://arxiv.org/abs/2105.05233) (2021); Peebles and Xie, ["Scalable diffusion models with transformers"](https://arxiv.org/abs/2212.09748) (2022); Sauer et al., ["Adversarial diffusion distillation"](https://arxiv.org/abs/2311.17042) (2023); Yin et al., ["Improved distribution matching distillation"](https://arxiv.org/abs/2405.14867) (2024); Lin et al., ["Diffusion adversarial post-training for one-step video generation"](https://arxiv.org/abs/2501.08316) (2025); Yu et al., ["DMAD"](https://arxiv.org/abs/2610.02188) (2026); Huang et al., ["The GAN is dead; long live the GAN!"](https://arxiv.org/abs/2501.05441) (2025, read in part: the loss, both propositions, the experiment with 1,000 modes and the list of changes); Hyun et al., ["Scalable GANs with transformers"](https://arxiv.org/abs/2509.24935) (2025) and ["Cross-scale aligned supervision for training GANs"](https://arxiv.org/abs/2605.26449) (2026); Lin et al., ["Adversarial flow models"](https://arxiv.org/abs/2511.22475) (2025); Lou et al., ["NextGAN"](https://arxiv.org/abs/2611.06270) (2026, introduction read); Huang et al., ["Magnitude-preserving discriminators enable efficient GANs"](https://arxiv.org/abs/2612.25388) (2026).

**Flow layers.** Rezende and Mohamed, ["Variational inference with normalizing flows"](https://arxiv.org/abs/1505.05770) (2015); Dinh et al., ["NICE"](https://arxiv.org/abs/1410.8516) (2014) and ["Density estimation using Real NVP"](https://arxiv.org/abs/1605.08803) (2016, read in part: the multiscale architecture); Kingma and Dhariwal, ["Glow"](https://arxiv.org/abs/1807.03039) (2018); Germain et al., ["MADE"](https://arxiv.org/abs/1502.03509) (2015); Papamakarios, Pavlakou and Murray, ["Masked autoregressive flow for density estimation"](https://arxiv.org/abs/1705.07057) (2017); Kingma et al., ["Improving variational inference with inverse autoregressive flow"](https://arxiv.org/abs/1606.04934) (2016); Huang et al., ["Neural autoregressive flows"](https://arxiv.org/abs/1804.00779) (2018); Durkan et al., ["Neural spline flows"](https://arxiv.org/abs/1906.04032) (2019); Behrmann et al., ["Invertible residual networks"](https://arxiv.org/abs/1811.00995) (2018); Chen et al., ["Residual flows for invertible generative modeling"](https://arxiv.org/abs/1906.02735) (2019); Chen et al., ["Neural ordinary differential equations"](https://arxiv.org/abs/1806.07366) (2018); Grathwohl et al., ["FFJORD"](https://arxiv.org/abs/1810.01367) (2018); Behrmann et al., ["Understanding and mitigating exploding inverses in invertible neural networks"](https://arxiv.org/abs/2006.09347) (2020); Nielsen et al., ["SurVAE flows"](https://arxiv.org/abs/2007.02731) (2020); Draxler et al., ["Free-form flows"](https://arxiv.org/abs/2310.16624) (2023), which trains a second network as an approximate inverse.

**Likelihood, typical sets, expressive power.** Theis, van den Oord and Bethge, ["A note on the evaluation of generative models"](https://arxiv.org/abs/1511.01844) (2015, read in part: noise on discrete data and the mixture argument); Ho et al., ["Flow++"](https://arxiv.org/abs/1902.00275) (2019); Nalisnick et al., ["Do deep generative models know what they don’t know?"](https://arxiv.org/abs/1810.09136) (2018) and ["Detecting out-of-distribution inputs to deep generative models using typicality"](https://arxiv.org/abs/1906.02994) (2019); Ren et al., ["Likelihood ratios for out-of-distribution detection"](https://arxiv.org/abs/1906.02845) (2019); Kirichenko, Izmailov and Wilson, ["Why normalizing flows fail to detect out-of-distribution data"](https://arxiv.org/abs/2006.08545) (2020); Le Lan and Dinh, ["Perfect density models cannot guarantee anomaly detection"](https://arxiv.org/abs/2012.03808) (2020); Teshima et al., ["Coupling-based invertible neural networks are universal diffeomorphism approximators"](https://arxiv.org/abs/2006.11469) (2020); Draxler et al., ["On the universality of volume-preserving and coupling-based normalizing flows"](https://arxiv.org/abs/2402.06578) (2024); Koehler, Mehta and Risteski, ["Representational aspects of depth and conditioning in normalizing flows"](https://arxiv.org/abs/2010.01155) (2020); Cornish et al., ["Relaxing bijectivity constraints with continuously indexed normalising flows"](https://arxiv.org/abs/1909.13833) (2019); Verine et al., ["On the expressivity of bi-Lipschitz normalizing flows"](https://arxiv.org/abs/2107.07232) (2021); Salmona et al., ["Can push-forward generative models fit multimodal distributions?"](https://arxiv.org/abs/2206.14476) (2022); Liu and Regier, ["An empirical comparison of GANs and normalizing flows for density estimation"](https://arxiv.org/abs/2006.10175) (2020), a warning against GANs where an accurate density is needed.

**Flows for inference and science.** Cranmer, Brehmer and Louppe, ["The frontier of simulation-based inference"](https://arxiv.org/abs/1911.01429) (2019); Greenberg, Nonnenmacher and Macke, ["Automatic posterior transformation for likelihood-free inference"](https://arxiv.org/abs/1905.07488) (2019); Papamakarios, Sterratt and Murray, ["Sequential neural likelihood"](https://arxiv.org/abs/1805.07226) (2018); Talts et al., ["Validating Bayesian inference algorithms with simulation-based calibration"](https://arxiv.org/abs/1804.06788) (2018); Dax et al., ["Flow matching for scalable simulation-based inference"](https://arxiv.org/abs/2305.17161) (2023); Noé et al., ["Boltzmann generators"](https://arxiv.org/abs/1812.01729) (2018); Tan et al., ["Scalable equilibrium sampling with sequential Boltzmann generators"](https://arxiv.org/abs/2502.18462) (2025); Feng et al., ["Mode coverage in normalizing flow Boltzmann generators via log-ratio variation"](https://arxiv.org/abs/2609.09473) (2026); Li et al., ["Human pose regression with residual log-likelihood estimation"](https://arxiv.org/abs/2107.11291) (2021, read in part: the loss and the use at test time); Kim, Kong and Son, ["Conditional variational autoencoder with adversarial learning for end-to-end text-to-speech"](https://arxiv.org/abs/2106.06103) (2021).

**Flows for images since 2024.** Zhai et al., ["Normalizing flows are capable generative models"](https://arxiv.org/abs/2412.06329) (2024, read in part: noise, denoising, guidance, the table of bits per dimension and the sampling time); Kolesnikov, Pinto and Tschannen, ["Jet"](https://arxiv.org/abs/2412.15129) (2024); Gu et al., ["STARFlow"](https://arxiv.org/abs/2506.06276) (2025) and, for video, ["STARFlow-V"](https://arxiv.org/abs/2511.20462) (2025); Lu et al., ["Bidirectional normalizing flow"](https://arxiv.org/abs/2512.10953) (2025); Zhao et al., ["SimFlow"](https://arxiv.org/abs/2512.04084) (2025); Chen et al., ["Normalizing flows with iterative denoising"](https://arxiv.org/abs/2604.20041) (2026); Shen et al., ["STARFlow2"](https://arxiv.org/abs/2605.08029) (2026); Jiang et al., ["SRC-Flow"](https://arxiv.org/abs/2605.18267) (2026); Zhang et al., ["AutoFlow"](https://arxiv.org/abs/2612.29152) (2026).

**Reported interview questions.** They come from PracHub: [the change-of-variables technique](https://prachub.com/interview-questions/explain-the-change-of-variables-jacobian-technique-for-finding-the-distribution-of-a-transformed-random-variable), [the spectral norm](https://prachub.com/interview-questions/what-is-the-spectral-operator-norm-and-how-does-it-relate-to-singular-values), [the origin of the data of a generative model](https://prachub.com/interview-questions/where-did-the-training-data-for-your-generative-model-come-from) (ByteDance) and [generative and discriminative models](https://prachub.com/interview-questions/generative-vs-discriminative) (Google). The pages were seen as summaries, and we did not verify where the questions come from. A search for reported questions that name GANs or normalizing flows found none on that site. The other questions are our own or were already part of this chapter.
