# Multimodal learning and sensor fusion

An image search system can use a photograph and its caption to learn what the words “red kayak” look like. A robot can use two sensors to estimate the distance to the same wall. Both systems learn from more than one kind of input. Each kind of input is called a **modality**: images, text, sound, touch, laser distances, or the angles of a robot's joints. But the two systems have different needs. For search, the image and the text must be comparable even when only one of them is available at query time. For the distance, the sensors are present together, and their measurements have to agree in time and space.

We begin with three pictures and their captions, then turn to two readings of one wall. The picture example shows how an encoder learns to match images with text and how to tell when that matching fails. The wall example shows how to combine measurements and what happens when two sensors make the same mistake. Both examples help answer the same question. When a model receives several inputs, does it use the information in each one?

## Two small examples

### Three pictures and three captions

An encoder turns each picture into a vector of numbers, its **embedding**. A second encoder does the same for each caption. In real systems the vectors have several hundred numbers. Ours have two, and all of them have length one, so they are points on a circle.

| Pair | Picture vector $u_i$ | Caption vector $w_i$ | Caption |
| --- | --- | --- | --- |
| 1 | (1, 0) | (0.8, 0.6) | a red kayak |
| 2 | (0, 1) | (−0.6, 0.8) | a dog on the beach |
| 3 | (0.8, 0.6) | (0.6, 0.8) | a red car |

For vectors of length one the dot product $u_i^\top w_j$ is the cosine of the angle between them. It is 1 if they point in the same direction, 0 at a right angle and −1 if they are opposite. We call it the **cosine similarity**. Picture 1 and caption 1 have $1\cdot0.8+0\cdot0.6=0.8$. The nine similarities form a table:

| | red kayak | dog | red car |
| --- | --- | --- | --- |
| picture 1 (kayak) | **0.80** | −0.60 | 0.60 |
| picture 2 (dog) | 0.60 | **0.80** | 0.80 |
| picture 3 (car) | 1.00 | 0.00 | **0.96** |

Matching pairs stand on the diagonal. Read the table by rows and ask of each picture which caption fits best. Picture 1 finds its own caption. Picture 2 cannot decide between the dog and the car. Picture 3 prefers the kayak, which is wrong. Now read by columns and ask of each caption which picture fits best. The kayak caption prefers the car. The dog caption and the car caption are right. So the two directions of search are two different questions, and an encoder can be good in one and poor in the other. Training should repair both.

### Two sensors and one wall

A robot stands in front of a wall. Sensor 1, a laser, reads 10 m. Its errors have the variance $1\thinspace\mathrm m^2$. Sensor 2, a camera with a depth network, reads 12 m, with the variance $4\thinspace\mathrm m^2$. What is the best estimate of the distance, and how sure can we be? The answer will be 10.4 m with the variance $0.8\thinspace\mathrm m^2$, *if* the errors of the sensors are independent. Most of the later sections ask what happens if they are not, if one sensor is broken, or if the two readings were taken at different times.

### Five different tasks

The survey of Baltrušaitis, Ahuja and Morency (2017) sorts the field into five challenges, and the words are useful in interviews. **Representation** asks how to describe several modalities by vectors, together or in a shared space. **Translation** turns one modality into another, for example a picture into a caption. **Alignment** finds which part of one input belongs to which part of another, such as a word and an image region. **Fusion** combines several inputs into one prediction. **Co-learning** uses one modality to help with another, for example text to teach a vision model. Contrastive training is about representation and co-learning. The wall is a fusion problem. A vision-language model does all five.

## Contrastive image-text pretraining

### Why image-text pairs supervise so well

A labelled dataset names a fixed set of classes. Somebody chose them, and somebody was paid to label. Captions on the web are different. They describe objects, attributes, actions, styles, text inside the image and the situation, in free words. This is called an **open vocabulary**. They exist for billions of images and cost no extra labelling. A model that learns from them learns pictures and words together, so later a new concept can be expressed by writing it down.

The price is noise. Many captions have little to do with their image ("Latest travel deals for spring"), others are copies, and nearly all are incomplete. ALIGN (Jia et al., 2021) used over one billion pairs without expensive filtering, and its authors report that the scale can make up for the noise. Later work found that careful filtering often pays off more than size alone. We return to this in the section on data.

### The dual-encoder model and the symmetric loss

CLIP (Radford et al., 2021) trains an image encoder $f_I$, a vision Transformer or a ResNet, and a text encoder $f_T$, a Transformer. Each is followed by a linear map into a shared space with $d$ dimensions. Because there are two separate networks that meet only at the end, this is called a **dual encoder** or a two-tower model.

Take a batch of $N$ pairs of image $x_i$ and text $t_i$. Normalize the outputs to length one, $u_i=f_I(x_i)/\Vert f_I(x_i)\Vert$ and $w_j=f_T(t_j)/\Vert f_T(t_j)\Vert$, and compute all scores

```math
S_{ij}=\frac{u_i^\top w_j}{\tau}.
```

The **temperature** $\tau>0$ sets the scale. We write $\kappa=1/\tau$ for its inverse. Row $i$ of $S$ asks which caption belongs to image $i$. To turn the scores in that row into probabilities, take the exponential of each score and divide it by the sum of those exponentials. This is the **softmax**. The target is caption $i$, so the **cross-entropy loss** for that row is the negative logarithm of the probability of caption $i$. Column $j$ repeats the same calculation with captions and pictures exchanged. We average the $N$ row losses and the $N$ column losses with equal weight.

```math
\mathcal L=\frac1{2N}\sum_{i=1}^N\Big[-\log\frac{e^{S_{ii}}}{\sum_je^{S_{ij}}}-\log\frac{e^{S_{ii}}}{\sum_je^{S_{ji}}}\Big].
```

This is the InfoNCE loss of Chapter 25, applied in both directions. If all scores are equal, every candidate gets the probability $1/N$ and the loss is $\log N$, the loss of blind guessing.

**By hand.** Let $\kappa=5$. The first row of the scores is $(4,-3,3)$. The exponentials are 54.6, 0.05 and 20.1 with the sum 74.7. So picture 1 gives its own caption the probability $54.6/74.7=0.731$. Row 2 has the scores $(3,4,4)$ and gives the right caption 0.422, and row 3 with $(5,0,4.8)$ gives 0.449. The row part of the loss is $-\frac13(\log0.731+\log0.422+\log0.449)=0.659$. The column part is 0.635 and the loss is 0.647. Guessing would cost $\log3=1.099$.

**The gradient for the scores.** Let $R_{ij}$ be the softmax probability of entry $(i,j)$ in its row and $C_{ij}$ the one in its column. The row term of picture $i$ is $-S_{ii}+\log\sum_ke^{S_{ik}}$. Its derivative with respect to $S_{ij}$ is $R_{ij}-\mathbf1[i=j]$, where $\mathbf1[i=j]$ is 1 on the diagonal and 0 elsewhere. This is "probability minus target", as for every softmax. The column term gives $C_{ij}-\mathbf1[i=j]$. Add them and divide by $2N$:

```math
\frac{\partial\mathcal L}{\partial S_{ij}}
=\frac{R_{ij}+C_{ij}-2\cdot\mathbf1[i=j]}{2N}.
```

For the wrong pair of picture 3 and the kayak caption we find $R=0.548$ and $C=0.665$, so the derivative is $1.213/6=0.202$. It is the largest entry of all. Training pushes hardest against the most confusing wrong pair.

**The gradient for a vector.** Hold the captions fixed. The score $S_{ij}$ depends on $u_i$ with the derivative $w_j/\tau$, so by the chain rule

```math
\nabla_{u_i}\mathcal L
=\frac1{2N\tau}\Big[\sum_j(R_{ij}+C_{ij})\thinspace w_j-2w_i\Big].
```

The part with $R$ compares the picture with different captions. The part with $C$ measures how often this picture gets in the way when other captions look for theirs. Backpropagation also has to pass through the normalization. Let $z$ be the image vector before normalization, $a=\lVert z\rVert>0$ its length, and $u=z/a$. A small change $dz$ changes the length by $da=z^\top dz/a=u^\top dz$: this follows by differentiating $a^2=z^\top z$. The quotient rule then gives $du=dz/a-z\,da/a^2=(dz-u(u^\top dz))/a$. If $g$ is the gradient of the loss with respect to $u$, then the change in loss is $g^\top du$. Collecting the coefficient of $dz$ gives the gradient with respect to $z$, namely $(g-u(u^\top g))/a$. The subtraction removes the component along $u$, and the division accounts for the original length.

```python
# Three pictures, three captions: the symmetric loss and its gradient.
import numpy as np

pictures = np.array([[1.0, 0.0], [0.0, 1.0], [0.8, 0.6]])
captions = np.array([[0.8, 0.6], [-0.6, 0.8], [0.6, 0.8]])

def softmax(S, axis):
    e = np.exp(S - S.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)

def symmetric_loss(U, W, kappa):
    """Return loss, row probabilities, column probabilities, d loss / d S."""
    S = kappa * U @ W.T
    N = len(S)
    R, C = softmax(S, axis=1), softmax(S, axis=0)
    rows = -np.mean(np.log(np.diag(R)))
    cols = -np.mean(np.log(np.diag(C)))
    G = (R + C - 2 * np.eye(N)) / (2 * N)
    return (rows + cols) / 2, rows, cols, R, C, G

loss, rows, cols, R, C, G = symmetric_loss(pictures, captions, 5.0)
print("cosines\n", np.round(pictures @ captions.T, 2))
print("row probabilities\n", np.round(R, 3))
print("column probabilities\n", np.round(C, 3))
print(f"row part {rows:.3f}, column part {cols:.3f}, loss {loss:.3f}")
print("gradient for the scores\n", np.round(G, 3))

# Gradient for the picture vectors, compared with central differences.
grad = 5.0 * G @ captions
numeric = np.zeros_like(pictures)
for i in range(3):
    for k in range(2):
        shift = np.zeros_like(pictures)
        shift[i, k] = 1e-6
        up = symmetric_loss(pictures + shift, captions, 5.0)[0]
        down = symmetric_loss(pictures - shift, captions, 5.0)[0]
        numeric[i, k] = (up - down) / 2e-6
assert np.allclose(grad, numeric, atol=1e-8)
print("gradient for picture 3:", np.round(grad[2], 3))

# One projected step for the pictures: walk on the circle.
radial = np.sum(grad * pictures, axis=1, keepdims=True) * pictures
moved = pictures - 0.3 * (grad - radial)
moved /= np.linalg.norm(moved, axis=1, keepdims=True)
print(f"loss after one step: {symmetric_loss(moved, captions, 5.0)[0]:.3f}")

# The temperature: derivative for the inverse temperature, and its optimum.
for kappa in (1.0, 5.0, 20.0):
    loss, *_, G = symmetric_loss(pictures, captions, kappa)
    slope = np.sum(G * (pictures @ captions.T))
    print(f"kappa {kappa:4.0f}: loss {loss:.3f}, d loss / d kappa {slope:+.4f}")
```

| Quantity at $\kappa=5$ | Value |
| --- | --- |
| row part, column part, loss | 0.659, 0.635, 0.647 |
| largest derivative (picture 3, kayak caption) | +0.202 |
| derivatives of the three matching pairs | −0.171, −0.099, −0.155 |
| loss after one step of the pictures along the circle | 0.482 |

**Quick exercise.** Suppose a batch has two different pairs and every score in $S$ is zero. What are the loss and the four derivatives?

**Solution.** Each row and each column gives its target the probability $1/2$, so the loss is $\log2$. With $N=2$ the two diagonal derivatives are $(1/2+1/2-2)/4=-1/4$, and the other two are $(1/2+1/2)/4=1/4$. A step against them raises the matching scores and lowers the others. In the real model the scores cannot move independently, because all of them come from the same two encoders.

### What the learned temperature is optimizing

CLIP does not choose $\tau$ by hand. It learns the number $\log\kappa$, starts it at $\log(1/0.07)$, and does not let $\kappa$ rise above 100. The paper calls this limit necessary to prevent unstable training. Learning the logarithm keeps $\kappa$ positive.

In which direction does the loss push $\kappa$? Take one row with the cosines $c_j$ and the matching caption $i$. Its loss is $\ell=-\kappa c_i+\log\sum_je^{\kappa c_j}$, and

```math
\frac{\partial\ell}{\partial\kappa}=\sum_jp_jc_j-c_i ,
```

where $p_j$ are the softmax probabilities. This is the average similarity under the model's own probabilities, minus the similarity of the match. If the derivative is negative, a gradient step raises $\kappa$ and sharpens the row.

An example: the match has the cosine 0.4, and two wrong captions have 0.9 and −0.5. At $\kappa=0$ all weights are $1/3$, and the derivative is $0.8/3-0.4=-0.133$. A little sharpness helps. At $\kappa=10$ the wrong caption with 0.9 has nearly all the probability, and the derivative is $+0.497$. Now sharpness only makes a mistake more confident. If a row ranks its match first, more sharpness always helps, and the loss falls to zero as $\kappa$ grows, even if the embeddings never change. So $\kappa$ is a measure of the confidence that the embeddings have earned. It grows during training as fewer rows contain mistakes. In our example with three pictures the slope is $-0.163$ at $\kappa=1$, nearly zero at 5 and positive at 20, because picture 3 is still wrong.

**What it does to the push against wrong captions.** A small $\tau$ concentrates the push on the few most similar wrong captions. A large $\tau$ spreads it. Chapter 25 gives the numbers and explains why a small temperature also makes false negatives more harmful.

### Large batches

CLIP used batches of 32,768 pairs, so each image had to find its caption among 32,767 wrong ones. A large batch contains rarer and more confusing pairs. We will see below in a small experiment what this can do. But it also contains more **false negatives**, captions that would fit the image although they belong to another one, for instance two photographs of the same landmark. And all devices must exchange their embeddings. How this is done without losing gradients is explained in the section on the distributed implementation.

### The sigmoid loss: one question per pair

SigLIP (Zhai et al., 2023) replaces the softmax by one yes-or-no question for each of the $N^2$ pairs: do these two belong together? Let $y_{ij}=1$ on the diagonal and $-1$ elsewhere, and let $\sigma(z)=1/(1+e^{-z})$ be the logistic function. With a learned scale $\kappa$ and a learned offset $b$, the **bias**, the loss is

```math
\mathcal L=-\frac1N\sum_{i,j}\log\sigma\big(y_{ij}(\kappa\thinspace u_i^\top w_j+b)\big).
```

No sum over all candidates stands inside the logarithm. So the pairs can be handled in blocks on different devices, and the batch size is no longer part of the definition of a "class". The pairs between devices still need both embeddings in one place, so the exchange of embeddings does not disappear. The authors report better results than the softmax for small batches, and little gain beyond 32,000 pairs.

### Initializing SigLIP's bias from the positive rate

At the start the cosines are close to zero, so every pair gets about the same logit $b$. What should $b$ be? A batch has $N$ matches and $N^2-N$ non-matches, so a match has the frequency $\pi=1/N$. The average loss of a model that says $\sigma(b)$ for every pair is $-\pi\log\sigma(b)-(1-\pi)\log(1-\sigma(b))$. Its derivative with respect to $b$ is $\sigma(b)-\pi$, again probability minus target. It is zero when $\sigma(b)=1/N$:

```math
b^\ast=\log\frac{1/N}{1-1/N}=-\log(N-1).
```

For $N=32{,}768$ this is $-10.4$. The paper starts with $b=-10$ and $\kappa=10$, which fits. The same rule is used for the last bias of a classifier when a class is rare.

What happens with $b=0$? Then every pair costs $\log2$. Per picture this is $N\log2$, about 1,420 for $N=2{,}048$, and nearly all of it comes from the non-matches. The first steps then only push everything apart. The program adds up all pairs for random vectors. It also shows a detail that the calculation with constant logits hides.

```python
# The sigmoid loss at the start: how large is it, and who pulls at the bias?
import numpy as np

def start(N, kappa, bias, rng, d=64):
    """Mean cosines are zero for random unit vectors; add up all N^2 pairs."""
    U = rng.normal(size=(N, d))
    W = rng.normal(size=(N, d))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    W /= np.linalg.norm(W, axis=1, keepdims=True)
    y = 2 * np.eye(N) - 1
    logit = kappa * U @ W.T + bias
    loss = np.logaddexp(0, -y * logit)
    # Derivative of each term with respect to its logit.
    g = -y / (1 + np.exp(y * logit))
    positive = -np.trace(g) / N
    negative = (g.sum() - np.trace(g)) / N
    return loss.sum() / N, positive, negative

rng = np.random.default_rng(0)
print("   N   bias   loss per picture   pull of matches   push of non-matches")
for N in (64, 2048):
    for bias in (0.0, -10.0, -np.log(N - 1)):
        loss, pos, neg = start(N, 10.0, bias, rng)
        print(f"{N:5d} {bias:6.2f} {loss:14.3f} {pos:17.3f} {neg:17.3f}")
```

| $N$ | Bias | Loss per picture | Total pull on the match | Total push on the non-matches |
| --- | --- | --- | --- | --- |
| 2,048 | 0 | 1,765 | 0.50 | 1,023 |
| 2,048 | −10 | 10.2 | 1.00 | 0.20 |
| 2,048 | $-\log2047=-7.62$ | 9.8 | 1.00 | 2.15 |

With $b=0$ the push is two thousand times larger than the pull. With $b^\ast$ the two would balance exactly if all cosines were zero. In 64 dimensions, however, random cosines vary by about $1/8$, and $\kappa=10$ turns this into logits that vary by $1.25$. The exponential of a varying number is larger on average than the exponential of its mean, so the push is about twice the pull. The loss at $b=0$ is above $N\log2$ for the same reason. The value $-\log(N-1)$ is therefore a good start and not an exact optimum.

The number that counts is how many pairs are really compared. If eight devices hold 32 pairs each and compare only their own, one of 32 pairs matches and $b^\ast=-\log31=-3.4$. If they exchange embeddings, one of 256 matches, and it is $-\log255=-5.5$.

### Zero-shot classification

How can the trained model classify pictures into classes for which it never saw a label? Write one text per class, for example "a photo of a {class}." The text encoder turns these texts into vectors $w_1,\dots,w_K$. The prediction for a picture $u$ is the class with the largest $u^\top w_k$. This is **zero-shot classification**: no labelled example of the task was used.

It is the same formula as a linear classifier, whose weight vectors are the $w_k$. The text encoder writes the weights. If a new class is needed, one more sentence is encoded, and nothing is trained. The vectors of the classes can be stored, so classification costs one image encoding and $K$ dot products.

In our example let the classes be the three captions. A new picture with $u=(0.96,0.28)$ has the similarities $0.768+0.168=0.936$ with the kayak, $-0.576+0.224=-0.352$ with the dog and $0.576+0.224=0.800$ with the car. It is called a kayak. With $\kappa=5$ the probabilities are 0.663, 0.001 and 0.336.

The authors of CLIP report the accuracy of the original ResNet-50 on ImageNet without any of its 1.28 million labels. They also report that a normal ImageNet model loses much accuracy when the pictures change in a natural way (sketches, other photographers), and that zero-shot CLIP makes this gap up to 75 percent smaller.

**The probabilities depend on the list of classes.** The softmax divides by the sum over the classes that you offered. Suppose we add a fourth class "a red canoe" with the same similarity 0.936 as the kayak. The kayak falls from 0.663 to $0.663/1.663=0.399$, although nothing about the picture changed. So a zero-shot probability of 0.66 does not mean "66 percent sure that this is a kayak". It means "compared with the other names on this list". An object that is on no list still gets a class. If a rejection is needed, set a threshold on validation data that contain such objects.

**Names matter.** Some class names have two meanings, like "crane", the bird and the machine. Classes with names that are frequent on the web tend to have higher similarities. "Dog" and "golden retriever" are both correct for the same picture, so they are not exclusive classes for this model.

Is the success really "zero-shot"? Udandarao et al. (2024) counted how often the test concepts occur in the training data. Over 34 models they found that the accuracy grows only linearly while the number of examples of a concept grows exponentially. A rare concept is therefore not recognized for free. The model has not seen a *label*, but it has seen the thing.

### How much prompt ensembling can help

The wording matters. In the CLIP paper, "A photo of a {label}." was 1.3 points better on ImageNet than the bare name, because a single word rarely stands alone in web captions. Domain templates such as "a satellite photo of {label}." help on special datasets. With 80 templates per class, whose normalized vectors are averaged and normalized again, the paper gained another 3.5 points. This is called a **prompt ensemble**. It costs nothing at query time, because the average is computed once.

Why does it help, and why does the help stop? Suppose template $t$ gives the vector $w_k+\beta_k+\varepsilon_{kt}$. Here $w_k$ is the ideal vector of class $k$. The error $\beta_k$ is common to all templates of the class, for example because its name has a second meaning. The error $\varepsilon_{kt}$ belongs to one template and has mean zero and the expected squared length $s^2$. The mean over $m$ templates is $w_k+\beta_k+\frac1m\sum_t\varepsilon_{kt}$. If the template errors are independent, their mixed terms vanish on average, and

```math
\mathbb E\Big\Vert\frac1m\sum_{t=1}^m\varepsilon_{kt}\Big\Vert^2
=\frac1{m^2}\sum_{t=1}^m\mathbb E\Vert\varepsilon_{kt}\Vert^2=\frac{s^2}m .
```

So the private errors are divided by $m$ and the shared error stays.

```python
# Prompt ensembles: averaging removes private errors, not shared ones.
import numpy as np

def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

def accuracy(shared, templates, rng, K=50, d=64, private=1.2, n=4000):
    """shared: size of the error that all templates of a class have in common."""
    classes = unit(rng.normal(size=(K, d)))
    bias = shared * rng.normal(size=(K, 1, d)) / np.sqrt(d)
    noise = private * rng.normal(size=(K, templates, d)) / np.sqrt(d)
    prompts = unit(classes[:, None] + bias + noise)
    prototype = unit(prompts.mean(axis=1))
    y = rng.integers(K, size=n)
    images = unit(classes[y] + 1.6 * rng.normal(size=(n, d)) / np.sqrt(d))
    return np.mean((images @ prototype.T).argmax(1) == y)

print("templates          1      4     16     80   perfect prototype")
for shared in (0.0, 0.8):
    row = []
    for m in (1, 4, 16, 80):
        row.append(np.mean([accuracy(shared, m, np.random.default_rng(s))
                            for s in range(20)]))
    best = np.mean([accuracy(0.0, 1, np.random.default_rng(s), private=0.0)
                    for s in range(20)])
    print(f"shared error {shared}:", *[f"{a:6.3f}" for a in row], f"{best:8.3f}")
```

| Templates | 1 | 4 | 16 | 80 | Perfect prototype |
| --- | --- | --- | --- | --- | --- |
| private errors only | 0.714 | 0.946 | 0.982 | 0.989 | 0.989 |
| with a shared error per class | 0.597 | 0.806 | 0.867 | 0.884 | 0.989 |

Four templates bring most of the gain. With shared errors, 80 templates still end ten points below the ideal. More templates cannot repair a misleading class name. A better name or a short description can. This is an invented world, so only the shape of the two rows carries over, not the numbers.

### A few labels: prompts, adapters and weight averaging

Often there are a few labelled pictures per class. The options form a ladder, from few to many trained numbers.

A **linear probe** trains a linear classifier on the frozen picture vectors. A good start for its weights is the zero-shot classifier. **Prompt tuning** (CoOp, Zhou et al., 2022) replaces the words of the template by learned vectors and keeps the encoders fixed. The authors report that one or two examples per class suffice to beat hand-written prompts on average over 11 datasets. An **adapter** is a small network behind the frozen encoder. Tip-Adapter (Zhang et al., 2021) needs no training at all: it stores the few labelled pictures and adds to the zero-shot scores a vote of the stored pictures that resemble the new one.

**Full fine-tuning** changes all weights. It is usually best on the pictures of the new task, but it often destroys part of the robustness. WiSE-FT (Wortsman et al., 2022) averages the weights of the zero-shot model $\theta_0$ and of the fine-tuned model $\theta_1$, $\theta=(1-\alpha)\theta_0+\alpha\theta_1$, with $\alpha$ between 0 and 1. The authors report 4 to 6 points more under distribution shift than earlier methods, together with a small gain on ImageNet itself. One must choose $\alpha$ on validation data.

## What contrastive training learns, and what it misses

### What a contrastive image–text model learns

**The optimal logits.** What does the score of a perfect model mean? Let $p(x,y)$ be the probability that image $x$ and text $y$ occur as a pair, and $p(x)$, $p(y)$ how often each occurs at all. If they had nothing to do with each other, they would meet with the probability $p(x)p(y)$. The **pointwise mutual information** compares the two:

```math
\mathrm{PMI}(x,y)=\log\frac{p(x,y)}{p(x)\thinspace p(y)} .
```

It is positive if the two occur together more often than by chance. A tiny case: there are two images and two texts. The matching pairs have the probability 0.4 each and the other two 0.1 each. Every image and every text has the probability 0.5. A match has the PMI $\log(0.4/0.25)=0.470$, and a non-match has $\log(0.1/0.25)=-0.916$.

**Softmax.** With many wrong captions drawn from $p(y)$, the model gives caption $y$ the probability proportional to $p(y)e^{\ell(x,y)}$, where $\ell$ is the score. The best it can do is to match the true $p(y\mid x)$. This holds for $\ell(x,y)=\mathrm{PMI}(x,y)+c(x)$, because $p(y)e^{\mathrm{PMI}(x,y)}=p(y\mid x)$, and the factor $e^{c(x)}$ cancels in the softmax. So one direction fixes the score only up to a constant per image. The other direction allows a constant per text. If one free table of scores must satisfy both, and every pair is possible, then the constants $c(x)$ and $d(y)$ must agree in every cell, so only one number for the whole table is free.

**Sigmoid.** In a batch of $N$, a pair $(x,y)$ appears as a match with the weight $a=p(x,y)$ and as a non-match with the weight $n=(N-1)p(x)p(y)$. The expected loss for this pair is $a\log(1+e^{-\ell})+n\log(1+e^\ell)$. Set the derivative $-a\sigma(-\ell)+n\sigma(\ell)$ to zero. Since $\sigma(\ell)/\sigma(-\ell)=e^\ell$, we get $e^\ell=a/n$, and

```math
\ell^\ast(x,y)=\mathrm{PMI}(x,y)-\log(N-1).
```

Here nothing is free. The second term is the bias of the last section. In the tiny case with $N=16$ the matches should get the logit $0.470-2.708=-2.238$. Even a perfect model says "probably no" to a true pair, because non-matches are so frequent in the batch.

Two consequences are worth remembering. Scores of a softmax model should be compared within one query, and not between queries by a fixed threshold. Scores of a sigmoid model can be compared between queries, as far as the network can represent the optimum. And both learn the PMI *of the training data*. Whoever changes the data changes what the scores mean. The program checks both statements for a random table with six images and six texts. It finds the optimal logits by numerical minimization.

```python
# Optimal logits of the sigmoid and softmax image-text losses on a discrete joint distribution.
def optimal_logit_checks():
    import numpy as np
    from scipy.optimize import minimize, minimize_scalar
    rng = np.random.default_rng(2602)
    P = rng.dirichlet(np.ones(36) * 2.0).reshape(6, 6); px, py = P.sum(1), P.sum(0)
    pmi = np.log(P / np.outer(px, py))
    for N in (16, 1024):                                       # batch size: one positive and N - 1 negatives per anchor
        # per pair, minimise p(x,y)(-log sig(l)) + (N-1) p(x)p(y)(-log sig(-l)); the sum separates over pairs
        a, b = P.ravel(), (N - 1) * np.outer(px, py).ravel()
        l_opt = np.array([minimize_scalar(lambda l: ai * np.logaddexp(0, -l) + bi * np.logaddexp(0, l), bounds=(-30, 30), method='bounded',
                                          options={'xatol': 1e-10}).x for ai, bi in zip(a, b)]).reshape(6, 6)
        print(f"sigmoid loss, batch {N:5d}: max |optimal logit - (PMI - log(N-1))| = {np.abs(l_opt - (pmi - np.log(N - 1))).max():.1e}")
        assert np.abs(l_opt - (pmi - np.log(N - 1))).max() < 1e-3
    # Softmax over candidates y for each x, many negatives from p(y): the population loss is the cross-entropy of
    # softmax_y(l(x, y) + log p(y)) against p(y | x), minimised when l = PMI + c(x): any per-row constant is free.
    def ce(lflat):
        l = lflat.reshape(6, 6); z = l + np.log(py)[None]
        return -(P * (z - np.log(np.exp(z).sum(1, keepdims=True)))).sum()
    l_soft = minimize(ce, rng.normal(size=36), method='BFGS', options={'gtol': 1e-10}).x.reshape(6, 6)
    resid = l_soft - pmi; row_spread = (resid.max(1) - resid.min(1)).max()
    print(f"softmax loss: optimal logits equal PMI up to a per-row constant (largest within-row spread of the residual {row_spread:.1e}; "
          f"row constants {np.round(resid.mean(1), 2).tolist()})")
    assert row_spread < 1e-3
optimal_logit_checks()
```

For the sigmoid loss the largest deviation from the formula is below $10^{-7}$. For the softmax, the found scores differ from the PMI by one constant per row, between 0.11 and 1.05, and within a row by less than $10^{-5}$.

### Canonical correlation analysis from the beginning

There is an old method that also learns two encoders from pairs. It can be solved exactly, and it shows clearly what is learned. **Canonical correlation analysis** (CCA, Hotelling, 1936) looks for one direction $a$ in the space of $x$ and one direction $b$ in the space of $y$, such that the two numbers $a^\top x$ and $b^\top y$ are as strongly correlated as possible over the pairs.

Let both kinds of data have mean zero. Write $\Sigma_{xx}$ and $\Sigma_{yy}$ for their covariance matrices and $\Sigma_{xy}$ for the average of $xy^\top$, the cross-covariance. The number $a^\top x$ has the variance $a^\top\Sigma_{xx}a$, and the covariance of the two numbers is $a^\top\Sigma_{xy}b$. The correlation does not change if we make $a$ or $b$ longer. So we may fix both variances to one:

```math
\max_{a,b}\ a^\top\Sigma_{xy}b\quad\text{subject to}\quad a^\top\Sigma_{xx}a=1,\ \ b^\top\Sigma_{yy}b=1 .
```

Use Lagrange multipliers $\lambda/2$ and $\mu/2$. Setting the derivatives with respect to $a$ and $b$ to zero gives

```math
\Sigma_{xy}b=\lambda\thinspace\Sigma_{xx}a,\qquad \Sigma_{yx}a=\mu\thinspace\Sigma_{yy}b .
```

Multiply the first equation by $a^\top$ and the second by $b^\top$. Both left sides are the correlation, and the right sides are $\lambda$ and $\mu$. So $\lambda=\mu=\rho$, the correlation itself. Solve the second equation for $b=\Sigma_{yy}^{-1}\Sigma_{yx}a/\rho$ and insert it into the first:

```math
\Sigma_{xy}\Sigma_{yy}^{-1}\Sigma_{yx}\thinspace a=\rho^2\thinspace\Sigma_{xx}\thinspace a .
```

This is a **generalized eigenvalue problem**, an equation $Aa=\rho^2Ba$ with two matrices (Chapter 1). The largest eigenvalue is the square of the largest correlation, called the first **canonical correlation**. The next eigenvectors give further directions, each uncorrelated with the earlier ones.

**By hand.** Let a picture be described by its brightness with variance 4 and its redness with variance 1. Let a caption be described by its length with variance 9 and by how strongly it says "red" with variance 1. Brightness and length have the covariance 1.2, redness and "red" have 0.8, and all other covariances are zero. Then the matrices are diagonal, and each pair can be treated alone. Brightness and length: $\rho=1.2/(2\cdot3)=0.2$. Redness and "red": $\rho=0.8/(1\cdot1)=0.8$. CCA chooses redness. The largest *covariance*, 1.2, would have chosen brightness, only because brightness and length vary a lot.

**The second way: whitening.** Replace $x$ by $\Sigma_{xx}^{-1/2}x$. The new vector has the identity as covariance matrix. This is called whitening. Do the same with $y$. The cross-covariance of the whitened data is

```math
C=\Sigma_{xx}^{-1/2}\thinspace\Sigma_{xy}\thinspace\Sigma_{yy}^{-1/2} .
```

With $a=\Sigma_{xx}^{-1/2}p$ and $b=\Sigma_{yy}^{-1/2}q$ the conditions become $\Vert p\Vert=\Vert q\Vert=1$ and the goal becomes $p^\top Cq$. Its maximum is the largest singular value of $C$. So the canonical correlations are the singular values of $C$.

```python
# Canonical correlation analysis in two dimensions, solved in two ways.
import numpy as np
from scipy.linalg import eigh

# Covariances of (brightness, redness) and (length, says "red").
Sxx = np.array([[4.0, 0.0], [0.0, 1.0]])
Syy = np.array([[9.0, 0.0], [0.0, 1.0]])
Sxy = np.array([[1.2, 0.0], [0.0, 0.8]])

# Way 1: the generalized eigenvalue problem  A a = rho^2 Sxx a.
A = Sxy @ np.linalg.solve(Syy, Sxy.T)
rho2, vectors = eigh(A, Sxx)
print("squared correlations:", np.round(rho2[::-1], 4))
print("first direction for x:", np.round(vectors[:, -1], 4))

# Way 2: singular values of the whitened cross-covariance.
def inverse_root(S):
    values, V = np.linalg.eigh(S)
    return V @ np.diag(values ** -0.5) @ V.T

C = inverse_root(Sxx) @ Sxy @ inverse_root(Syy)
print("canonical correlations:", np.round(np.linalg.svd(C)[1], 4))
assert np.allclose(np.linalg.svd(C)[1] ** 2, rho2[::-1])

# The largest covariance prefers another direction than the largest correlation.
print("singular values of Sxy:", np.linalg.svd(Sxy)[1])

# The danger: 50 pairs of pure noise in 30 + 30 dimensions.
rng = np.random.default_rng(0)
def fit(ridge, n=50, d=30):
    X, Y = rng.normal(size=(n, d)), rng.normal(size=(n, d))
    X0, Y0 = rng.normal(size=(5000, d)), rng.normal(size=(5000, d))
    Wx = inverse_root(X.T @ X / n + ridge * np.eye(d))
    Wy = inverse_root(Y.T @ Y / n + ridge * np.eye(d))
    P, s, Qt = np.linalg.svd(Wx @ (X.T @ Y / n) @ Wy)
    a, b = Wx @ P[:, 0], Wy @ Qt[0]
    corr = lambda u, v: np.corrcoef(u, v)[0, 1]
    return corr(X @ a, Y @ b), corr(X0 @ a, Y0 @ b)

for ridge in (1e-9, 1.0):
    pair = fit(ridge)
    print(f"noise, ridge {ridge:g}: training correlation {pair[0]:.3f}, "
          f"new pairs {pair[1]:+.3f}")
```

| Case | Result |
| --- | --- |
| canonical correlations, both ways | 0.8 and 0.2 |
| 50 pairs of pure noise, 30 + 30 dimensions, almost no ridge | 1.000 on the training pairs, −0.004 on new pairs |
| the same with ridge 1 | 0.926 on the training pairs, 0.006 on new pairs |

The last two rows are a warning. With 50 pairs and 60 dimensions there is always some pair of directions that fits perfectly by chance. Adding a constant to the diagonal of the covariances, a **ridge**, reduces the effect but does not remove it here. Always measure the correlation on held-out pairs. The same holds for a large dual encoder on a small dataset.

### What a linear dual encoder learns

**The linear case: contrastive learning is canonical correlation analysis.** Now take two linear encoders $f(x)=Wx$ and $g(y)=Vy$ with $k$ outputs each. The softmax loss has no closed solution. We take a close relative, the spectral contrastive loss of HaoChen et al. (Chapter 25),

```math
\mathcal L=-2\thinspace\mathbb E\big[f(x)^\top g(y)\big]+\mathbb E\big[(f(x)^\top g(y'))^2\big],
```

where $(x,y)$ is a pair and $y'$ is drawn independently. The first term pulls pairs together. The second pushes the scores of independent inputs towards zero.

Only the product $M=W^\top V$ matters, since $f(x)^\top g(y)=x^\top My$. The first expectation is $\mathbb E[x^\top My]=\mathrm{tr}(M^\top\Sigma_{xy})$. For the second, $x$ and $y'$ are independent, so $\mathbb E[x^\top My'y'^\top M^\top x]=\mathbb E[x^\top M\Sigma_{yy}M^\top x]=\mathrm{tr}(M\Sigma_{yy}M^\top\Sigma_{xx})$. Together

```math
\mathcal L(M)=-2\thinspace\mathrm{tr}(M^\top\Sigma_{xy})+\mathrm{tr}(M\Sigma_{yy}M^\top\Sigma_{xx}).
```

Now whiten: write $M=\Sigma_{xx}^{-1/2}\tilde M\Sigma_{yy}^{-1/2}$. The first trace becomes $\mathrm{tr}(\tilde M^\top C)$ and the second $\mathrm{tr}(\tilde M\tilde M^\top)=\Vert\tilde M\Vert_F^2$, the sum of the squared entries. Completing the square gives

```math
\mathcal L=\Vert\tilde M\Vert_F^2-2\thinspace\mathrm{tr}(\tilde M^\top C)=\Vert\tilde M-C\Vert_F^2-\Vert C\Vert_F^2 .
```

So the loss asks for the best approximation of $C$. The matrix $\tilde M$ has at most rank $k$, because it passes through $k$ outputs. The Eckart–Young theorem (Chapter 1) says that the best approximation of rank $k$ keeps the $k$ largest singular values of $C$ and their vectors. These are the $k$ first canonical directions. The encoders keep the directions in which the two modalities are most *correlated*. How much *variance* a direction has does not matter. In our example with $k=1$, the encoder of the pictures keeps redness and forgets brightness.

For the softmax loss this is not a theorem. Nakada et al. (2023) show for linear encoders that each gradient step on a class of losses that includes CLIP's can be seen as a singular value decomposition of a contrastive cross-covariance matrix.

**The laboratory.** Each modality is a random linear mixture of three shared numbers and two private numbers with a much larger variance. We compare three-dimensional embeddings by the share of variance ($R^2$) of the shared and the private numbers that they explain.

```python
# What a linear dual encoder learns: the spectral contrastive loss is solved by CCA; InfoNCE finds the shared subspace, PCA does not.
def linear_clip_checks():
    import numpy as np, torch
    rng = np.random.default_rng(2601); g = torch.Generator().manual_seed(2601)
    n, k, dx, dy = 20000, 3, 12, 10
    s = rng.normal(size=(n, k)) * np.sqrt([3.0, 2.0, 1.0])            # shared content
    px, py = 4.0 * rng.normal(size=(n, 2)), 4.0 * rng.normal(size=(n, 2))   # private, high-variance factors
    A, B = rng.normal(size=(dx, k)), rng.normal(size=(dy, k)); Pa, Pb = rng.normal(size=(dx, 2)), rng.normal(size=(dy, 2))
    X = s @ A.T + px @ Pa.T + 0.5 * rng.normal(size=(n, dx)); Y = s @ B.T + py @ Pb.T + 0.5 * rng.normal(size=(n, dy))
    X -= X.mean(0); Y -= Y.mean(0)
    Sxx, Syy, Sxy = X.T @ X / n, Y.T @ Y / n, X.T @ Y / n
    def inv_sqrt(S): w, U = np.linalg.eigh(S); return U @ np.diag(w ** -0.5) @ U.T
    Ux, sv, Vt = np.linalg.svd(inv_sqrt(Sxx) @ Sxy @ inv_sqrt(Syy))
    W_cca = (inv_sqrt(Sxx) @ Ux[:, :k]).T                            # rank-k CCA projection of x (rows)
    def r2(Wm, F):                                                   # fraction of the variance of factors F explained by X W^T
        E = X @ Wm.T; coef = np.linalg.lstsq(E, F, rcond=None)[0]; return 1 - ((F - E @ coef) ** 2).sum() / (F ** 2).sum()
    # (a) the spectral contrastive loss -2 E[f(x).g(y)] + E_{x, y' independent}[(f(x).g(y'))^2] with linear f, g
    Xt, Yt = torch.tensor(X), torch.tensor(Y)
    W = (0.1 * torch.randn(k, dx, generator=g, dtype=torch.float64)).requires_grad_(); V = (0.1 * torch.randn(k, dy, generator=g, dtype=torch.float64)).requires_grad_()
    opt = torch.optim.Adam([W, V], lr=0.01); Sxx_t, Syy_t = torch.tensor(Sxx), torch.tensor(Syy)
    for step in range(4000):
        M = W.T @ V                                                  # the bilinear critic x^T M y
        loss = -2 * torch.trace(M.T @ torch.tensor(Sxy)) + torch.trace(M @ Syy_t @ M.T @ Sxx_t)
        opt.zero_grad(); loss.backward(); opt.step()
    M_star = W_cca.T @ np.diag(sv[:k]) @ (inv_sqrt(Syy) @ Vt[:k].T).T
    print(f"spectral contrastive loss: learned critic vs rank-{k} CCA solution, relative error {np.linalg.norm(M.detach().numpy() - M_star) / np.linalg.norm(M_star):.1e}")
    # (b) symmetric InfoNCE with a temperature, on unnormalised linear embeddings, minibatches of 256
    W2 = (0.1 * torch.randn(k, dx, generator=g, dtype=torch.float64)).requires_grad_(); V2 = (0.1 * torch.randn(k, dy, generator=g, dtype=torch.float64)).requires_grad_()
    opt = torch.optim.Adam([W2, V2], lr=0.01)
    for step in range(3000):
        idx = torch.randint(0, n, (256,), generator=g); logits = (Xt[idx] @ W2.T) @ (Yt[idx] @ V2.T).T / 4.0
        lab = torch.arange(256); loss = 0.5 * (torch.nn.functional.cross_entropy(logits, lab) + torch.nn.functional.cross_entropy(logits.T, lab))
        opt.zero_grad(); loss.backward(); opt.step()
    W_pca = np.linalg.svd(X, full_matrices=False)[2][:k]            # top-k principal directions of x alone
    for name, Wm in (('rank-3 CCA', W_cca), ('spectral contrastive', W.detach().numpy()), ('InfoNCE', W2.detach().numpy()), ('PCA of x alone', W_pca)):
        print(f"{name:21s}: R^2 of the shared factors from the 3-d embedding {r2(Wm, s):.3f}, of the private factors {r2(Wm, px):.3f}")
    assert r2(W2.detach().numpy(), s) > 0.9 and r2(W_pca, px) > 0.5 and r2(W2.detach().numpy(), px) < 0.1
    print(f"canonical correlations: {np.round(sv[:k + 1], 3).tolist()} (the fourth is noise)")
linear_clip_checks()
```

| Embedding with three numbers | Shared content explained | Private content explained |
| --- | --- | --- |
| CCA | 98.2% | 0.0% |
| spectral contrastive loss | 98.2% | 0.0% |
| symmetric InfoNCE | 97.9% | 0.4% |
| principal components of the pictures alone | 35.9% | 95.9% |

The spectral loss, trained by gradient descent, reaches the CCA solution up to a relative error of 0.019. InfoNCE finds the same subspace. The principal components follow the variance and therefore keep mostly what is private. This is the quantitative form of a sentence that you will use often: *alignment keeps what the modalities share and drops what is private*.

### Identifiability: is it really the shared content?

Real encoders are not linear. Can we still be sure that the shared content is recovered? Daunhawer et al. (2023) assume that image and text are produced from a common block of hidden variables, the **content**, and from further variables that belong to one modality only. Two *different* unknown functions produce the two modalities. This is the difference to Chapter 25, where both views come from the same function, such as two cameras of the same type. Under technical assumptions, among them that the functions are smooth and invertible and that the content is exactly equal in a pair, a contrastive encoder at its optimum recovers the content block up to an invertible map. Dependencies between the hidden variables are allowed.

Read the result carefully. The *block* is identified, not each variable in it. "Up to an invertible map" means that no information about the content is lost, but a single coordinate of the embedding need not have a meaning. And the content must be the same in both. A caption that describes only half of the picture, or another picture, violates the assumption. This is one reason why the quality of the captions matters so much.

### What contrastive alignment learns and misses

The caption decides what the image encoder must keep. If captions rarely mention how many objects there are, where they stand or which exact shade they have, then nothing rewards the encoder for keeping it. The captions play the role that the augmentations play in Chapter 25: they decide what counts as an accident.

**Who has which colour?** Compare "a red cube on a blue sphere" with "a blue cube on a red sphere". The words are the same. A model that only collects the concepts red, blue, cube and sphere gives both the same score. Such a model is called a **bag of words**. Yuksekgonul et al. (2022) found that many vision-language models confuse relations and attributes and are hardly sensitive to word order. Winoground (Thrush et al., 2022) has pairs of images and captions with identical words in different order, and none of the tested models did much better than chance.

Why does the loss not force the model to learn it? Because it is hardly ever asked. In a random batch, a caption with the same words and exchanged roles almost never appears. Let us calculate it for a small world with scenes of two objects, 8 shapes and 8 colours. There are $28$ pairs of shapes and $8\cdot7=56$ ways to colour them, so $1{,}568$ scenes. Only one of the other $1{,}567$ scenes has the same words. With 31 random wrong captions, the dangerous one appears with the probability $31/1567=2.0$ percent, and then a bag of words still wins by a coin flip in half of the cases. So a model that does not know who has which colour can reach a recall of 99 percent. *The usual retrieval test cannot see the defect.*

Is it true, then, that contrastive training produces bags of words? The program trains two small networks in this world. The picture shows clearly which object has which colour, and the caption has a fixed word order. So the model *could* learn everything.

```python
# Does the contrastive loss force a model to learn who has which colour?
import torch
import torch.nn as nn
import torch.nn.functional as F

SHAPES, COLOURS = 8, 8

def scenes(n, rng):
    """Two different shapes with two different colours: (n, 2) each."""
    pick = lambda k: torch.rand(n, k, generator=rng).argsort(1)[:, :2]
    return pick(SHAPES), pick(COLOURS)

def picture(shape, colour):
    """One-hot table shape x colour: the binding is fully visible."""
    table = torch.zeros(len(shape), SHAPES, COLOURS)
    rows = torch.arange(len(shape))[:, None]
    table[rows, shape, colour] = 1.0
    return table.flatten(1)

def caption(shape, colour):
    """Four words in order: colour 1, shape 1, colour 2, shape 2."""
    return torch.cat([F.one_hot(colour[:, 0], COLOURS),
                      F.one_hot(shape[:, 0], SHAPES),
                      F.one_hot(colour[:, 1], COLOURS),
                      F.one_hot(shape[:, 1], SHAPES)], 1).float()

def tower(d_in):
    return nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(), nn.Linear(128, 32))

def train(seed, batch, hard, steps=400):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    f, g = tower(SHAPES * COLOURS), tower(2 * (SHAPES + COLOURS))
    optimizer = torch.optim.Adam([*f.parameters(), *g.parameters()], 1e-3)
    embed = lambda net, x: F.normalize(net(x), dim=1)
    for _ in range(steps):
        s, c = scenes(batch, rng)
        u, w = embed(f, picture(s, c)), embed(g, caption(s, c))
        S = 10 * u @ w.T
        rows = S
        if hard:
            # The same words with exchanged colours, as extra wrong captions.
            swapped = embed(g, caption(s, c.flip(1)))
            rows = torch.cat([S, 10 * u @ swapped.T], 1)
        target = torch.arange(batch)
        loss = F.cross_entropy(rows, target) + F.cross_entropy(S.T, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        s, c = scenes(2000, rng)
        u, w = embed(f, picture(s, c)), embed(g, caption(s, c))
        wrong = embed(g, caption(s, c.flip(1)))
        # Retrieval among 32 random captions, and right against swapped.
        top = [(u[i:i + 32] @ w[i:i + 32].T).argmax(1) == torch.arange(32)
               for i in range(0, 1984, 32)]
        swap = ((u * w).sum(1) > (u * wrong).sum(1)).float().mean()
    return torch.cat(top).float().mean().item(), swap.item()

for batch, hard in ((8, False), (32, False), (256, False), (32, True)):
    r = torch.tensor([train(s, batch, hard) for s in range(5)])
    print(f"batch {batch:3d}, swapped captions {hard!s:5}: "
          f"R@1 of 32 {r[:, 0].mean():.3f}, right against swapped "
          f"{r[:, 1].mean():.3f} (from {r[:, 1].min():.3f} "
          f"to {r[:, 1].max():.3f})")
```

| Batch, extra captions | Recall among 32 | Right against exchanged colours (range over 5 seeds) |
| --- | --- | --- |
| 8 pairs | 0.985 | 0.823 (0.787 to 0.857) |
| 32 pairs | 0.991 | 0.964 (0.948 to 0.974) |
| 256 pairs | 0.990 | 1.000 (0.998 to 1.000) |
| 32 pairs and their exchanged captions | 0.992 | 1.000 (0.999 to 1.000) |

This does not confirm the simple story. The networks learn the binding, and larger batches are enough, because in 256 pairs an exchanged caption appears for about 15 percent of the rows. What the program does confirm is how weak the reward is. The recall is the same in all rows, while the other test moves from 0.82 to 1.00. In real data the world is far larger, so such look-alikes are much rarer in a batch, and the networks may prefer simpler features. Adding exchanged captions on purpose, called **hard negatives**, is the direct remedy, and Yuksekgonul et al. report that it helps.

**Be careful with the tests.** The wrong captions of several benchmarks were made by rules, and they often sound odd. Hsieh et al. (2023) showed that language models that never see the image could beat vision-language models on them. Their benchmark SugarCrepe uses fluent wrong captions. After the change, the reported gains of several methods became much smaller. Chodavarapu (2026) found the same problem in a newer test: some question types could be answered in 66 to 95 percent of the cases without the image, and training on hard negatives helped only for certain relations.

**Dense tasks.** One vector describes the whole picture. Nothing in the loss says which patch belongs to which word. This hurts segmentation and detection. Remedies compare patches with words during training, like FILIP (Yao et al., 2021), or add other losses. SigLIP 2 (Tschannen et al., 2025) adds a captioning loss, self-distillation and masked prediction, and its authors report clear gains in localization. SLIP (Mu et al., 2021) adds a loss between two views of the same image. Its authors report 5.2 points more zero-shot accuracy than with language supervision alone.

**Shared versus private information.** Texture that no caption mentions, or the melody of a voice that a transcript drops, is private. The alignment does not reward it. The last layer may forget it, while earlier layers often still contain it. The study of the Perception Encoder (Bolya et al., 2025) reports that for many tasks the best features of a contrastively trained network lie in intermediate layers. So when a task needs private information, try earlier layers before you train a new encoder.

### The contrastive loss is blind to some geometry

Which changes of the embeddings leave the loss exactly as it was? There are three.

**Rotating both.** If every image vector and every text vector is multiplied by the same rotation $Q$, all dot products stay the same, $(Qu)^\top(Qw)=u^\top Q^\top Qw=u^\top w$. So single coordinates have no fixed meaning. This matters when you replace an encoder: old and new vectors cannot be compared.

**A constant in a row or a column.** Adding a number to all scores of a row changes nothing in the row softmax. If all texts are shifted by the same vector $a$, row $i$ gets the constant $\kappa u_i^\top a$. The image-to-text direction does not see the shift at all. The text-to-image direction sees it only as far as $u_i^\top a$ differs *between* images. If $a$ points in a direction in which the images do not differ, no part of the loss sees it.

**A gap on the sphere.** The last case occurs in reality. Take the circle example and add a third coordinate. All images get 0.6 there and all texts −0.6. The first two coordinates are multiplied by 0.8, so that the length stays one ($0.64+0.36=1$). The cosine of an image and a text at the angle $\theta$ in the old plane is now $0.64\cos\theta-0.36$. Without the gap, with 0.6 for both, it would be $0.64\cos\theta+0.36$. The difference is the constant 0.72. Every softmax is the same, and in the sigmoid loss the bias absorbs it. The loss does not care whether the two modalities live together or in two separate caps of the sphere.

### The modality gap

Liang et al. (2022) found exactly this in trained models. The images and the texts of CLIP lie in two separate regions, and the distance between the two mean vectors is 0.82. They call it the **modality gap**. Their explanation has two parts. Randomly initialized deep networks map all inputs into a narrow cone, and two different networks have two different cones, so the gap exists before training. The contrastive loss then does not remove it, in particular at a low temperature such as the 0.01 at which CLIP's training ended.

**Why does the gap matter?** For ordinary search from image to text it does not. All candidates are texts and carry the same penalty. It matters if images and texts stand on one shelf. In the example with the third coordinate, an image has the cosine $0.64-0.36=0.28$ with its own caption, although they agree perfectly in the plane. Any other *image* has $0.64\cos\theta+0.36$, which is larger than 0.28 as soon as $\cos\theta>-0.125$. So every image within 97 degrees beats the correct caption. As long as the collection contains such images, a mixed search returns them first and the caption far behind.

```python
# The modality gap: does training close an offset that exists at the start?
import torch
import torch.nn.functional as F

def make_pairs(n, basis, rng):
    """Both modalities are different linear views of eight shared numbers."""
    s = torch.randn(n, 8, generator=rng)
    x = s @ basis[0] + 0.3 * torch.randn(n, 24, generator=rng)
    y = s @ basis[1] + 0.3 * torch.randn(n, 24, generator=rng)
    return x, y

def evaluate(u, w):
    gap = (u.mean(0) - w.mean(0)).norm().item()
    n = len(u)
    truth = torch.arange(n)
    recall = ((u @ w.T).argmax(1) == truth).float().mean().item()
    # A mixed shelf: the other pictures and all captions together.
    same = u @ u.T
    same.fill_diagonal_(-2)
    mixed = torch.cat([u @ w.T, same], dim=1).argmax(1)
    in_mixed = (mixed == truth).float().mean().item()
    match = (u * w).sum(1).mean().item()
    neighbour = same.max(1).values.mean().item()
    return gap, recall, in_mixed, match, neighbour

def run(seed, tau, offset, steps=1500):
    rng = torch.Generator().manual_seed(seed)
    basis = torch.randn(2, 8, 24, generator=rng)
    # A linear map and a constant vector per modality.
    A = [(0.1 * torch.randn(24, 16, generator=rng)).requires_grad_()
         for _ in range(2)]
    b = [(offset * F.normalize(torch.randn(16, generator=rng), dim=0))
         .requires_grad_() for _ in range(2)]
    embed = lambda x, m: F.normalize(x @ A[m] + b[m], dim=1)
    optimizer = torch.optim.Adam(A + b, lr=0.003)
    x_test, y_test = make_pairs(1000, basis, rng)
    before = evaluate(embed(x_test, 0), embed(y_test, 1))[0]
    for _ in range(steps):
        x, y = make_pairs(256, basis, rng)
        S = embed(x, 0) @ embed(y, 1).T / tau
        target = torch.arange(256)
        loss = (F.cross_entropy(S, target) + F.cross_entropy(S.T, target)) / 2
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        u, w = embed(x_test, 0), embed(y_test, 1)
        after = evaluate(u, w)
        centred = evaluate(F.normalize(u - u.mean(0), dim=1),
                           F.normalize(w - w.mean(0), dim=1))
    return [before, *after[:3], *centred[2:]]

print("                gap            pictures to captions   after centring")
print(" tau offset before after    R@1   mixed shelf   mixed  match  nearest")
for tau in (0.01, 0.07, 0.5):
    for offset in (0.0, 5.0):
        r = torch.tensor([run(s, tau, offset) for s in range(3)])
        m = r.mean(0).tolist()
        print(f"{tau:4.2f} {offset:5.1f} {m[0]:7.2f} {m[1]:5.2f} {m[2]:7.3f}"
              f" {m[3]:10.3f} {m[4]:10.3f} {m[5]:6.2f} {m[6]:7.2f}")
```

| $\tau$ | Start | Gap before → after | Recall, captions only | Recall, mixed shelf | Mixed, means removed |
| --- | --- | --- | --- | --- | --- |
| 0.01 | together | 0.05 → 0.02 | 0.998 | 0.952 | 0.954 |
| 0.01 | apart | 0.98 → 0.44 | 0.996 | 0.020 | 0.193 |
| 0.07 | apart | 0.98 → 0.08 | 1.000 | 0.999 | 0.999 |
| 0.5 | apart | 0.98 → 0.05 | 1.000 | 0.999 | 0.999 |

All values are means over three random starts. Look at the second row. The ordinary recall is nearly perfect and says nothing about the problem. On the mixed shelf only 2 percent of the pictures find their caption. At $\tau=0.07$ and above the training closes the gap by itself. A popular repair is to subtract from each modality its own mean and normalize again. Here it raises 0.020 only to 0.193. The last two columns of the output explain why. At the low temperature a caption has the cosine 0.82 with its picture after the correction, while the nearest other picture has 0.89. The low temperature makes the softmax so sharp that small differences between the captions are enough, and nothing pulls the pairs fully together. The offset was only a part of the difference.

**Should one close the gap?** Work from 2024 to 2026 does not agree, and the reason is instructive.

| Work | What the authors report |
| --- | --- |
| Schrodi et al. (2024) | captions contain less information than images, and this imbalance drives the gap; closing it may help, but other factors matter more |
| Chowers et al. (2026) | under certain conditions the gap is at a right angle to the embeddings; making it smaller does not change the accuracy, but makes the output more stable under perturbations |
| Mager et al. (2026) | InfoNCE at low temperature creates a gap even with equal starting conditions; adding wrong pairs *within* each modality reduces it |
| Sato et al. (2026) | after a correction the predictions can crowd on few classes, and the zero-shot accuracy falls |
| Liang, C. et al. (2026) | moving the text mean onto the image mean lowers the text-to-image recall at 10 from 50.9 to 41.4 percent over 15 settings |
| Sharma and Saxena (2026) | the effect depends on the use: a class bias in zero-shot classification, a distorted ranking in search, a sorting by modality on a mixed shelf |

The last work gives the best summary. Do not ask whether the gap is bad. Ask what the scores are used for, and measure that use.

### Judging cross-modal search, and hubs

**Recall at $K$** is the share of queries for which a correct item is among the first $K$ results. Report it in both directions. If an image has several correct captions, count a hit when any of them is found, and say so. The size of the collection must be stated too, since finding one of 1,000 items is easier than finding one of a million. The program below begins with two images that have two captions each. The first image ranks its second caption first, which counts as a hit. The second image ranks a caption of the first image first and its own second. So the recall at 1 is 0.5 and the recall at 2 is 1.

**Hubs.** In spaces with many dimensions some items are close to very many queries. They are called hubs. A caption like "a nice photo" may appear among the first results of hundreds of images, while other captions are never found. Hubs lower the recall and make search results look alike.

The remedy uses old queries. A hub is an item that gets high scores from *every* query. So divide its score by how much it attracts in general. Let $q_1,\dots,q_B$ be a bank of earlier queries and $\beta>0$ a sharpness. The corrected score is

```math
s'(q,c)=\beta\thinspace q^\top c-\log\frac1B\sum_{b=1}^Be^{\beta\thinspace q_b^\top c}.
```

This is the **inverted softmax** (Smith et al., 2017). QB-Norm (Bogolin et al., 2021) showed that the bank need not contain the test queries. That is essential. If you normalize with all test queries at once, you use information that a real system does not have. A related correction from word translation, cross-domain similarity local scaling or CSLS (Conneau et al., 2017), subtracts from twice the cosine of a pair the mean cosine of each of the two items to its nearest neighbours on the other side.

```python
# Retrieval: recall with several captions, hubs, and a normalization.
import numpy as np

def recall_at(S, correct, k):
    """S: queries x candidates. correct[i]: set of right candidates."""
    top = np.argsort(-S, axis=1)[:, :k]
    return np.mean([len(correct[i] & set(row)) > 0
                    for i, row in enumerate(top)])

# Two pictures, two captions each. Picture 1 finds only its second caption.
S = np.array([[0.30, 0.90, 0.80, 0.10], [0.20, 0.70, 0.60, 0.50]])
correct = [{0, 1}, {2, 3}]
print("R@1", recall_at(S, correct, 1), " R@2", recall_at(S, correct, 2))

def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)

def world(seed, n=2000, d=64, noise=1.0):
    """Captions share a common direction by different amounts: hubs."""
    rng = np.random.default_rng(seed)
    meaning = rng.normal(size=(2 * n, d))
    common = np.zeros(d)
    common[0] = 4.0
    strength = rng.normal(size=(2 * n, 1))
    pictures = unit(meaning + noise * rng.normal(size=(2 * n, d)) + common)
    captions = unit(meaning + noise * rng.normal(size=(2 * n, d))
                    + strength * common)
    # The second half serves as the bank of old queries.
    return pictures[:n], captions[:n], pictures[n:]

def report(name, S):
    n = len(S)
    first = S.argmax(1)
    counts = np.bincount(first, minlength=n)
    top_share = np.sort(counts)[::-1][:n // 100].sum() / n
    return name, np.mean(first == np.arange(n)), counts.max(), top_share

rows = {}
for seed in range(5):
    Q, C, bank = world(seed)
    S = Q @ C.T
    beta = 20.0
    # Divide by how much each caption attracts the old queries.
    attraction = np.log(np.exp(beta * bank @ C.T).mean(axis=0))
    centred = unit(Q - bank.mean(0)) @ unit(C - C.mean(0)).T
    for r in (report("cosine", S), report("query bank", beta * S - attraction),
              report("means removed", centred)):
        rows.setdefault(r[0], []).append(r[1:])
print("score           R@1    most popular caption   share of top 1 percent")
for name, r in rows.items():
    m = np.mean(r, axis=0)
    print(f"{name:14s} {m[0]:.3f} {m[1]:14.1f} {m[2]:22.3f}")

# Late interaction: every query word looks for its best patch.
words = np.array([[1.0, 0.0], [0.0, 1.0]])
right = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
blurred = np.array([[0.7, 0.7], [0.7, 0.7], [0.7, 0.7]])
for name, patches in (("both objects", right), ("blurred", blurred)):
    late = (words @ patches.T).max(axis=1).sum()
    single = words.mean(0) @ patches.mean(0)
    print(f"{name:13s} late interaction {late:.2f}, mean vectors {single:.2f}")
```

| Score | Recall at 1 | Hits of the most popular caption | Share of all first places for the top 1% of captions |
| --- | --- | --- | --- |
| cosine | 0.487 | 16.0 | 10.0% |
| with a query bank | 0.731 | 5.0 | 3.4% |
| means removed | 0.733 | 4.4 | 3.2% |

In this artificial world the hubs come from one common direction, so removing the means works as well as the query bank. In real models both must be tested.

The last lines of the program belong to the section on late interaction below.

## Data

### From the web to training pairs

Two models with the same architecture and the same loss can differ by many points, only because of their data. CLIP was trained on 400 million pairs that were collected with a large list of search words. LAION-5B is an open collection. DataComp (Gadre et al., 2023) turned the question around: the model and the training program are fixed, and the participants design the *dataset* from a common pool of 12.8 billion pairs. The best baseline of the authors reached 79.2 percent zero-shot accuracy on ImageNet, 3.7 points more than OpenAI's CLIP of the same size with the same training procedure. A smaller, more strictly filtered set often gave the better model.

What happens between the raw web and the training set? The steps are these. First come rules: throw away tiny images, captions that are file names, and forbidden content. Next, remove copies. A photograph that appears 500 times gets 500 times the influence, and two copies in one batch are false negatives for each other. Then ask a trained model how well image and caption agree, usually by the cosine of an existing CLIP, and keep the pairs above a threshold. Finally, balance the concepts.

**The filter has opinions.** A threshold on the CLIP score keeps what CLIP already likes. Maini et al. (2023) found that in nearly 40 percent of LAION's images the caption is largely written *inside* the image. Such pairs have high scores, but they teach reading and not seeing. Their method T-MARS covers the text in the image first and then computes the score. Data filtering networks (Fang et al., 2023) are trained for filtering. The surprising finding is that the best filter is not the model with the best accuracy.

**Better captions.** One can also repair the pairs. A captioning model writes a new text for each image. Nguyen et al. (2023) mixed raw and generated captions and beat the best filter of DataComp at 128 million pairs. They also found that a captioner with good scores on captioning benchmarks does not necessarily write the most useful training texts. LaCLIP (Fan et al., 2023) lets a language model rewrite the captions in several ways and picks one version at random in each epoch. The danger is that all generated captions share the habits of their writer: a small vocabulary, invented objects, few proper names. So it is wise to keep a part of the original captions, as the mixture of Nguyen et al. does.

**Leakage.** A web crawl may contain the test images. Remove near-copies of all test images from the training set before training, not afterwards. If this was not done, report the accuracy separately for test images with and without a near-copy in the training data.

### Data curation as distribution design

The last section showed that a contrastive model learns the PMI of its training data. So the frequency of the concepts is a design decision. On the web it is extremely uneven. MetaCLIP (Xu et al., 2023) uses about 500,000 terms, looks up which captions contain which term, and counts. In a pool of 1.6 billion pairs only 16,000 terms had more than 20,000 matches, but these 3.2 percent of the terms held 94.5 percent of all matches. For 114,000 terms there was no match at all.

The recipe is simple. Let term $e$ have $c_e$ matches, and choose a cap $t$. Keep each match of this term with the probability $\min(1,t/c_e)$. On average $\min(c_e,t)$ matches remain. For $t=20{,}000$, a term with 2 million matches keeps one percent of them, and a term with 3,000 keeps all. (A caption that matches several terms has several chances to be kept.) With the same model and training, the authors report 70.8 percent on ImageNet instead of 68.3 for CLIP's own data. Meta CLIP 2 (Chuang et al., 2025) extends the recipe to many languages.

How do we measure balance? One number is the share of the 100 most frequent terms. Another is the **effective number of concepts**. Let $p_e$ be the share of term $e$ and $H=-\sum_ep_e\log p_e$ the entropy. Then $e^H$ is the number of equally frequent terms that would have the same entropy. For the shares $(0.5,0.25,0.25)$ it is $e^{1.04}=2.83$.

```python
# Concept balancing as in MetaCLIP: cap each concept at t matches; what it does to a Zipf-distributed pool.
def balancing_checks():
    import numpy as np
    ranks = np.arange(1, 500_001)
    counts = np.floor(2e7 / ranks ** 1.1)                               # matches per concept in a raw pool (Zipf, exponent 1.1)
    counts = counts[counts > 0]
    def stats(c):
        p = c / c.sum(); top = np.sort(p)[::-1]
        return c.sum(), top[:100].sum(), np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())
    for t in (None, 200_000, 20_000, 2_000):
        kept = counts if t is None else np.minimum(counts, t)           # sample each match with probability min(1, t / count)
        total, head, eff = stats(kept)
        print(f"cap {'none' if t is None else t:>7}: matches kept {total / counts.sum():.3f} of the pool, share of the top 100 concepts {head:.3f}, "
              f"effective number of concepts exp(H) {eff:,.0f}")
balancing_checks()
```

| Cap | Matches kept | Share of the top 100 terms | Effective number of concepts |
| --- | --- | --- | --- |
| none | 100% | 54.3% | 1,487 |
| 200,000 | 57.5% | 20.4% | 16,208 |
| 20,000 | 40.2% | 3.2% | 50,360 |
| 2,000 | 26.1% | 0.5% | 136,863 |

The counts are invented (a power law with exponent 1.1), the mechanism is that of the paper. A lower cap balances more and throws away more. Whether balance helps depends on the use. If the application really sees mostly the frequent things, a flat distribution is not the right target.

### Distributed implementation

A batch of $N$ pairs is spread over $P$ devices. Each device encodes its own $N/P$ pairs. Then all devices exchange the embeddings with an **all-gather**, so that each has all $N$ of both kinds. Device $r$ computes the scores of its own images against all texts, and of its own texts against all images. It holds two blocks of size $(N/P)\times N$, never the full matrix.

For $N=32{,}768$ and $P=64$ a block has $512\cdot32{,}768=16.8$ million entries, 64 MiB with four bytes each. The embeddings themselves are small. With 512 numbers of four bytes, one has 2 KiB, and all 65,536 vectors of the batch have 128 MiB.

Three errors are common. **The position of the match.** On device $r$ (counted from 0), the match of local row $i$ stands in column $r\cdot N/P+i$. With $N=8$ and $P=2$, row 1 on device 1 has its match in column 5. A program that uses column $i$ on every device runs without a message and trains on wrong targets. **The lost gradient.** An embedding from device A also appears in the denominators on device B. The exchange must send these gradients back. Chapter 25 derives this and shows the size of the error. **The scale.** If each device divides by the global $N$ and the framework averages over the devices as well, the gradient is too small by the factor $P$.

The test is the same for all three. Take a tiny batch, compute loss and gradients in one process, and compare with two simulated devices. The implementation laboratory at the end does this for the loss.

## Beyond dual encoders

### Dual encoders, cross-encoders, and late interaction

A **dual encoder** looks at image and text separately. Its great advantage is that the vectors of a whole collection can be computed once and stored in a search index (Chapter 34). A query then needs one encoding and a nearest-neighbour search. Its weakness is that everything that could matter about an image must fit into one vector *before* the question is known.

A **cross-encoder** reads image and text together and gives one score. Each word can attend to each region. It can check "the man on the left holds a red umbrella". But nothing can be computed in advance. For a million images one query would need a million passes through the network. So it is used to sort a short list again that the dual encoder has found. This is called **reranking**.

**Late interaction** stands in between. It was introduced for text search by ColBERT (Khattab and Zaharia, 2020). Each side keeps one vector per word or patch, $q_1,\dots,q_m$ and $d_1,\dots,d_n$. Every query word looks for its best match, and the results are added:

```math
s(q,d)=\sum_{i=1}^m\max_{1\le j\le n}q_i^\top d_j .
```

Take the query words "kayak" $=(1,0)$ and "dog" $=(0,1)$. Image A has the patches $(1,0)$, $(0,1)$ and $(0,0)$. Image B has three patches $(0.7,0.7)$. Late interaction gives A the score $1+1=2$ and B $0.7+0.7=1.4$. With one mean vector per side, A gets $0.33$ and B gets $0.70$, the wrong order, because the empty patch dilutes the mean of A. (The lines at the end of the last program compute these four numbers. The patches of B are not normalized, to keep the numbers short.)

The price is storage. One vector with 128 numbers of two bytes needs 256 bytes. An image with 1,024 such vectors needs 256 KiB, and a million images 262 GB instead of 256 MB. ColPali (Faysse et al., 2024) applies the idea to pictures of document pages, so that no text recognition is needed before the search.

A strong cross-encoder can also be the teacher of a dual encoder: train the dual encoder to reproduce its scores. The student gets better, but keeps the limit of one vector.

**A latency budget.** An interview about serving an image–text search needs a budget for one request. Suppose the query encoder takes 12 ms, the approximate nearest-neighbour search 6 ms, and a cross-encoder that reranks the candidates 15 ms. These steps run one after the other, so they need 33 ms before overhead. A shorter list for the reranker saves time. But first check whether a correct item is on the list at all, the **candidate recall**. If the dual encoder finds the right image only in 80 percent of the cases, no reranker can bring the final result above 80. Storing the vectors of frequent text queries saves the encoder for those queries. It does not help for a new photograph, which still has to be encoded.

### Fusion models and cross-attention

Answering a question about an image needs joint reasoning, so both inputs must meet inside the network. There are two classical forms. A **single-stream** model puts image patches and words into one sequence and runs one Transformer over it (ViLT, 2021). A **dual-stream** model keeps two networks and connects them by cross-attention layers (ViLBERT, 2019).

In **cross-attention** the queries come from one modality, and the keys and values from the other. Take the word "red" with the query $(1,0)$ and three patches with the keys $(2,0)$, $(0,2)$, $(0,0)$, for a red boat, a dog and water. The scores are 2, 0, 0. The softmax gives $(0.787,0.107,0.107)$. If the values are the colours red $=1$, red $=0$, red $=0$, the word receives 0.787. The word has looked at the boat. In a dual encoder the word has no access to single patches. (The usual division of the scores by the square root of the dimension is left out here.)

Attention between *all* pairs of tokens is expensive for long inputs. The **bottleneck** of Nagrani et al. (2021) lets two modalities exchange information only through a few extra tokens. The authors report better audio-visual classification at a lower cost.

### Generative vision-language models

A **vision-language model**, short VLM, reads images and text and writes text. The common recipe connects two trained networks: a vision encoder and a language model. The part in between is the **connector**.

Let the encoder return $n$ patch vectors $h_1,\dots,h_n$ with $d_v$ numbers each. The language model works with vectors of $d$ numbers. LLaVA uses a small network $g$ with one hidden layer, $z_i=W_2\thinspace\phi(W_1h_i)$, where $\phi$ is a smooth nonlinearity such as GELU, $W_1$ has the size $d\times d_v$ and $W_2$ the size $d\times d$. The $z_i$ are called **visual tokens**. They are placed before the vectors of the text, and the language model attends to them as if they were words. The loss is the usual next-token loss, but only over the answer. For an image with 576 visual tokens, a question of 20 tokens and an answer of 40, the sequence has 636 tokens, and 40 of them enter the loss. Forgetting this mask trains the model to predict placeholders. (Chodavarapu (2026) reports such an error in a published fine-tuning method: it scored mostly the placeholders of the image.)

There are three families of connectors.

**One token per patch.** This is LLaVA's design. LLaVA-1.5 (Liu et al., 2023) replaced one linear layer by the small network above. Every detail that the encoder has found reaches the language model. The number of tokens grows with the number of pixels.

**A fixed number of queries.** Flamingo (Alayrac et al., 2022) uses a **Perceiver resampler** (Chapter 21): 64 learned queries read any number of image or video features by cross-attention and return 64 vectors. The language model does not get them as part of its input. New cross-attention layers between its frozen layers read them. Each new layer is multiplied by $\tanh(\alpha)$ with a learned $\alpha$ that starts at zero. At the start, $\tanh(0)=0$, and the language model behaves exactly as before. BLIP-2 (Li et al., 2023) uses 32 queries in its Q-Former.

**Merging neighbours.** Join the vectors of $2\times2$ neighbouring patches into one long vector and map it with a small network. This divides the number of tokens by four and keeps the order. Qwen2.5-VL (Bai et al., 2025) does this behind an encoder that processes images at their own size and shape.

A fourth idea uses several layers of the language model. DeepStack (Meng et al., 2024) feeds groups of visual tokens into different layers and not all into the first. Qwen3-VL (Bai et al., 2025) uses such a design with features from several depths of the encoder.

**What does a connector lose?** We can test it in miniature. A picture has 4 by 4 coloured cells, and the question asks for the colour of one cell. The top row is the sky. It is blue more often than other cells, 70 percent of the time. The program trains a small decoder with five ways to see the picture, one of them blind.

```python
# A vision-language model in miniature: connector, decoder, blind baseline.
import torch
import torch.nn as nn
import torch.nn.functional as F

SIDE, COLOURS, D = 4, 4, 48
CELLS = SIDE * SIDE

def batch(n, rng, skew=0.6):
    """A 4 x 4 picture of coloured cells and the question 'colour of cell q?'.
    Row 0 is the sky: its cells have colour 0 with probability `skew`."""
    cells = torch.randint(COLOURS, (n, CELLS), generator=rng)
    sky = torch.rand(n, SIDE, generator=rng) < skew
    cells[:, :SIDE][sky] = 0
    q = torch.randint(CELLS, (n,), generator=rng)
    patches = F.one_hot(cells, COLOURS).float()
    patches = patches + 0.3 * torch.randn(patches.shape, generator=rng)
    return patches, q, cells[torch.arange(n), q]

class TinyVLM(nn.Module):
    def __init__(self, connector, queries=0):
        super().__init__()
        self.connector = connector
        self.position = nn.Parameter(0.1 * torch.randn(CELLS, D))
        self.projector = nn.Sequential(nn.Linear(COLOURS, D), nn.GELU(),
                                       nn.Linear(D, D))
        if connector == "resampler":
            self.queries = nn.Parameter(0.1 * torch.randn(queries, D))
            self.read = nn.MultiheadAttention(D, 4, batch_first=True)
        self.question = nn.Embedding(CELLS, D)
        layer = nn.TransformerEncoderLayer(D, 4, 2 * D, 0.0, batch_first=True,
                                           norm_first=True)
        self.decoder = nn.TransformerEncoder(layer, 1,
                                             enable_nested_tensor=False)
        self.head = nn.Linear(D, COLOURS)

    def visual_tokens(self, patches):
        h = self.projector(patches) + self.position
        if self.connector == "mean":
            return h.mean(1, keepdim=True)
        if self.connector == "resampler":
            q = self.queries.expand(len(h), -1, -1)
            return q + self.read(q, h, h, need_weights=False)[0]
        return h

    def forward(self, patches, q, blind=False):
        text = self.question(q)[:, None]
        if blind:
            sequence = text
        else:
            sequence = torch.cat([self.visual_tokens(patches), text], 1)
        length = sequence.shape[1]
        causal = torch.triu(torch.full((length, length), float("-inf")), 1)
        return self.head(self.decoder(sequence, mask=causal)[:, -1])

def train(connector, queries, seed, steps=1500):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    blind = connector == "blind"
    model = TinyVLM(connector, queries)
    optimizer = torch.optim.AdamW(model.parameters(), 3e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for _ in range(steps):
        patches, q, answer = batch(128, rng)
        loss = F.cross_entropy(model(patches, q, blind), answer)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    with torch.no_grad():
        patches, q, answer = batch(8000, rng)
        guess = model(patches, q, blind).argmax(1)
    right = (guess == answer).float()
    sky = q < SIDE
    # Sky cells that are not blue: here the habit gives the wrong answer.
    odd = sky & (answer != 0)
    habit = (guess[odd] == 0).float().mean()
    return [right.mean().item(), right[sky].mean().item(),
            right[~sky].mean().item(), habit.item()]

designs = [("blind", 0), ("mean", 0), ("resampler", 2), ("resampler", 16),
           ("all patches", 0)]
print("connector      tokens  accuracy   sky   other cells   'blue' if not blue")
for name, k in designs:
    r = torch.tensor([train(name, k, s) for s in range(3)]).mean(0).tolist()
    tokens = {"blind": 0, "mean": 1, "resampler": k}.get(name, CELLS)
    print(f"{name:14s} {tokens:5d} {r[0]:9.3f} {r[1]:7.3f} {r[2]:9.3f}"
          f" {r[3]:14.3f}")
```

| Connector | Visual tokens | Accuracy | Sky cells | Other cells | Says "blue" when the sky is not blue |
| --- | --- | --- | --- | --- | --- |
| no picture | 0 | 0.359 | 0.694 | 0.248 | 1.000 |
| mean of all patches | 1 | 0.455 | 0.694 | 0.376 | 1.000 |
| resampler | 2 | 0.541 | 0.723 | 0.480 | 0.852 |
| resampler | 16 | 0.963 | 0.941 | 0.970 | 0.120 |
| all patches | 16 | 0.976 | 0.981 | 0.974 | 0.028 |

This small table contains a large part of the chapter. The blind model reaches 69 percent on sky questions by habit. With the mean vector, nothing changes there, although the picture is present. When the connector is too narrow, the model falls back on the habit and claims a blue sky that does not exist, in 85 to 100 percent of the difficult cases. With enough tokens the habit nearly disappears. So an invented object can be a problem of the *eyes* and not of the language model. (The numbers belong to a fixed short training. An earlier run with a larger model and more steps brought the two queries to 0.75, so a part of the gap is the speed of learning. The training is also not exactly repeatable, because several processor threads add up numbers in a changing order. A second run on the same machine gave 0.547 for two queries. With 16 queries it gave 0.970, and 0.057 in the last column in place of 0.120. The order of the rows was the same.)

### Vision-language architectures in numbers

**Visual tokens dominate the cost.** An encoder with patches of 14 by 14 pixels turns an image of 336 by 336 pixels into $24^2=576$ tokens. At 672 pixels it is $48^2=2{,}304$. Double the side, four times the tokens. A question has perhaps 60 tokens.

Two kinds of cost must be kept apart. The feed-forward layers and the **cache** of keys and values grow in proportion to the number of tokens. The attention compares each token with all earlier ones, so its number of pairs is $L(L+1)/2$ for $L$ tokens in total and grows with the square. The program assumes a language model with 32 layers, 8 key-value heads with 128 numbers each, and two bytes per number. One token then needs $32\cdot2\cdot8\cdot128\cdot2=131{,}072$ bytes of cache, exactly 128 KiB.

```python
# What a connector costs: tokens, parameters and cache memory per picture.
def connectors(side, patch=14, d_vision=1024, d_model=4096):
    """Visual tokens and connector parameters for four common designs."""
    n = (side // patch) ** 2
    mlp = d_vision * d_model + d_model * d_model
    merged = 4 * d_vision * d_model + d_model * d_model
    return {
        "MLP on every patch": (n, mlp),
        "merge 2 x 2, then MLP": (n // 4, merged),
        "64 queries, 2 layers": (64, 2 * 12 * d_vision ** 2
                                 + 64 * d_vision + d_vision * d_model),
        "one mean vector": (1, mlp),
    }

def cache_bytes(tokens, layers=32, kv_heads=8, d_head=128, bytes_each=2):
    """Keys and values of all layers for this many tokens."""
    return tokens * layers * 2 * kv_heads * d_head * bytes_each

TEXT = 60
for side in (336, 672):
    print(f"picture {side} x {side}")
    for name, (tokens, weights) in connectors(side).items():
        pairs = (tokens + TEXT) * (tokens + TEXT + 1) // 2
        print(f"  {name:22s} {tokens:5d} tokens, {weights / 1e6:5.1f} M weights,"
              f" cache {cache_bytes(tokens) / 2**20:6.1f} MiB,"
              f" {pairs / 1e3:7.0f} k attention pairs")
```

| Connector | Tokens at 336 | Cache at 336 | Tokens at 672 | Cache at 672 |
| --- | --- | --- | --- | --- |
| small network on every patch | 576 | 72 MiB | 2,304 | 288 MiB |
| merge 2 × 2 | 144 | 18 MiB | 576 | 72 MiB |
| 64 queries | 64 | 8 MiB | 64 | 8 MiB |

The attention pairs grow from 203 thousand to 2.8 million when the side doubles, a factor of 14 and not 16, because the 60 text tokens do not grow. The weights of the connector, 20 to 34 million, are unimportant next to a language model with billions.

**High resolution.** Small print needs many pixels. **Tiling** cuts a large image into squares of the size that the encoder knows, encodes each alone, and adds a small version of the whole image. Six tiles and the overview at 336 pixels give $7\cdot576=4{,}032$ tokens. A word can be cut at a border. A **native-resolution** encoder accepts any size, with two-dimensional positions (NaViT, Dehghani et al., 2023). Attention inside the encoder can then be limited to windows, as in Qwen2.5-VL. Chapter 158 compares the two with programs and calculates how many pixels a printed letter needs.

**Fewer tokens after training.** FastV (Chen et al., 2024) removes visual tokens after the first layers of the language model, because later layers hardly attend to them. The authors report 45 percent fewer operations for LLaVA-1.5-13B without a loss on their tasks. But the tasks decide. Peng et al. (2026) report that such methods without training lose clearly on images with much text, where simple averaging of neighbouring tokens with some fine-tuning is better. Their own method learns where to cut and keeps 89 percent of the uncompressed quality on text-heavy tests with a quarter of the tokens. Abel and Ullman (2026) spend a fixed number of tokens in the right place: they compute which region influences the answer and look at it more closely. They also report where it fails. If the image already fits into the budget, it does not help, and on one test every crop did harm.

### Training stages

A common order has three steps. First train only the connector on image–caption pairs, with both large networks frozen. A random connector sends noise into the language model, and training everything at once could damage what the model already knows. Next, unfreeze the language model, often only by a small low-rank addition (Chapter 35), and train on instructions: questions, answers and conversations about images. Last, train on preferences, for example to prefer answers without invented objects (Chapter 36).

LLaVA (Liu et al., 2023) generated its conversations with a language model that saw only text about the images, such as captions and object positions. LiT (Zhai et al., 2021) showed for contrastive training that a *locked*, already trained image encoder with a new text encoder works best among the combinations tested. Whether to unfreeze the vision encoder of a VLM depends on the data. With little data it tends to forget. For documents and charts it often needs to learn finer details. Test it, and watch an image-only task to notice forgetting. MM1, Idefics2 and Prismatic VLMs are systematic comparisons of such choices, and Chapter 158 gives a full recipe with numbers.

### Contrastive versus generative objectives

A captioning loss predicts the text word by word, $-\sum_t\log p(y_t\mid y_1,\dots,y_{t-1},x)$. Compare what the two losses demand. The contrastive loss needs only enough detail to tell this caption from the others in the batch. If no other picture shows a kayak, "kayak" is enough, and the colour is free. The captioning loss charges for every word, also for "red", "two" and "left". So it can teach details that the contrastive loss skips.

But it also has a way out. Many words can be guessed from the earlier words. After "a dog on the" the word "beach" is likely even without the picture. For such words the image gets little gradient. And the captioner cannot be used directly for fast search. The CLIP authors compared the two in their setting and found that the contrastive goal reached the same zero-shot accuracy with several times less computation. Later, Tschannen et al. (2023) compared the two with equal data, compute and size. In their study the image encoders from captioning alone were competitive in classification and better on tasks that combine vision and language.

CoCa (Yu et al., 2022) uses both, $\mathcal L=\lambda_1\mathcal L_{\text{con}}+\lambda_2\mathcal L_{\text{cap}}$. The first half of its text decoder does not see the image and gives the text vector for the contrastive loss. The second half attends to the image and writes the caption. One pass serves both losses.

### Unified models that understand and generate

A VLM reads images. An image generator draws them. Can one model do both? The benefit would be a model that uses what it knows about the world to draw, and that can edit an image in a conversation. Text consists of a finite set of tokens. Images are continuous. The designs differ in how they bridge this.

**All tokens.** A tokenizer (Chapter 22) turns an image into, say, 1,024 numbers from a codebook of 8,192 entries. This is $1024\cdot13=13{,}312$ bits. One Transformer then predicts text and image tokens with one loss. Chameleon (2024) and Emu3 (2024) work like this. It is simple. But the codebook limits the quality of the images, and the Chameleon team describes special steps to keep the training stable, among them a normalization of queries and keys.

**Two losses in one Transformer.** Transfusion (Zhou et al., 2024) keeps image patches as continuous vectors. Text is trained with the next-token loss and image patches with a denoising loss (Chapter 24):

```math
\mathcal L=\mathcal L_{\text{text}}+\lambda\thinspace\mathcal L_{\text{denoise}} .
```

The attention mask is causal for the sequence, but patches of the same image see each other in both directions. The number $\lambda$ is needed because the two losses have different units. The authors report much better scaling than with discrete image tokens. Show-o (2024) uses discrete diffusion for the image tokens in a similar design.

**Two pairs of eyes.** Understanding needs meaning, and drawing needs every pixel. Janus (Wu et al., 2024) therefore uses a semantic encoder for reading and a tokenizer for drawing, and shares only the Transformer.

**A language model with a drawing partner.** MetaQueries (Pan et al., 2025) gives a VLM a set of learned query vectors. Their outputs steer a separate diffusion model. The VLM can stay frozen, so it does not get worse at reading.

What is new since then? BAGEL (Deng et al., 2025) was trained on trillions of tokens of mixed text, image, video and web data, and its authors describe abilities such as free image editing that appear with scale. Lance (Fu et al., 2026) shares the context but gives reading and drawing separate experts. Representation Forcing (Wang et al., 2026) removes the separately trained image autoencoder: the model first predicts semantic features of the image and then its pixels. SenseNova-Vision (Han et al., 2026) treats classical vision tasks, such as segmentation and depth, as text or image *outputs* of one unified model. All claims are those of the authors, and data, size and compute differ. The question of Chapter 22 is still open: we found no controlled comparison that decides whether one visual representation can serve both tasks as well as two at the same cost.

### Spurious correlations and shortcuts

"What colour is the banana?" can be answered without looking. A model that learns this from the data has not failed at its training goal. The goal itself allows it. The part of the answer that follows from the question alone is called the **language prior**.

Goyal et al. (2016) built the second version of the VQA dataset against this. For each question they collected two similar images with *different* answers. A model without eyes can then be right on at most one of the two. All tested models lost accuracy on the balanced data.

The rule for every project is: **train and report the blind baseline**. If a text-only model reaches 66 percent and the multimodal one 70, then only four points are evidence for seeing. If the benchmark cannot separate them, it does not test fusion.

### Hallucination: when the answer is not in the picture

A **hallucination** is a statement that the image does not support. The usual case is an object that is not there. How do we count it? Two ways are common.

**CHAIR** (Rohrbach et al., 2018) lets the model write a caption, finds the objects mentioned in it, and compares them with the labelled objects of the image. It reports the share of mentioned objects that are absent, and the share of captions with at least one such object.

**POPE** (Li et al., 2023) asks yes-or-no questions, "Is there a knife in the image?". Half of the objects are present. The absent ones are chosen in three ways: at random, among the most frequent objects of the dataset, or among the objects that usually appear together with those in the image. The third way is the hardest, because the prior says yes. From the answers one computes accuracy, precision, recall, the F1 score and the share of yes answers.

```python
# Two ways to count invented objects, and why the yes-rate must be reported.
def chair(captions, present):
    """Share of mentioned objects that are absent, and of captions with one."""
    wrong = [[o for o in c if o not in p] for c, p in zip(captions, present)]
    mentions = sum(len(c) for c in captions)
    per_mention = sum(len(w) for w in wrong) / mentions
    per_caption = sum(len(w) > 0 for w in wrong) / len(captions)
    return per_mention, per_caption

def poll(answers, truth):
    """Scores for yes/no questions 'Is there a ... in the picture?'."""
    tp = sum(a and t for a, t in zip(answers, truth))
    fp = sum(a and not t for a, t in zip(answers, truth))
    fn = sum(t and not a for a, t in zip(answers, truth))
    n = len(truth)
    precision, recall = tp / (tp + fp), tp / (tp + fn)
    return dict(accuracy=1 - (fp + fn) / n, precision=precision, recall=recall,
                f1=2 * precision * recall / (precision + recall),
                yes_rate=(tp + fp) / n, false_yes=fp / (n - tp - fn))

present = [{"sink", "cup", "kettle"}, {"dog", "ball"}, {"kayak", "river"}]
captions = [["sink", "cup", "toaster"], ["dog", "ball"],
            ["kayak", "river", "paddle", "person"]]
print("CHAIR per mention %.3f, per caption %.3f" % chair(captions, present))

# 50 questions about present and 50 about absent objects.
truth = [True] * 50 + [False] * 50
models = {
    "always yes": [True] * 100,
    "eager": [True] * 48 + [False] * 2 + [True] * 20 + [False] * 30,
    "careful": [True] * 39 + [False] * 11 + [True] * 9 + [False] * 41,
}
for name, answers in models.items():
    print(f"{name:11s}", ", ".join(f"{k} {v:.2f}"
                                   for k, v in poll(answers, truth).items()))
```

| Model, 50 present and 50 absent objects | Accuracy | F1 | Share of yes | Yes to absent objects |
| --- | --- | --- | --- | --- |
| always yes | 0.50 | 0.67 | 1.00 | 1.00 |
| eager | 0.78 | 0.81 | 0.68 | 0.40 |
| careful | 0.80 | 0.80 | 0.48 | 0.18 |

The F1 score prefers the eager model, although it invents objects more than twice as often. A model without eyes that always says yes still has an F1 of 0.67. So never report F1 alone. Look at the answers for the absent objects.

These tests have limits. CHAIR depends on the length of the caption and on a list of known objects. A model that writes "a room" invents nothing and says nothing, so report how many real objects it found as well. POPE takes its truth from the labels of a dataset. RePOPE (Neuhaus and Hein, 2025) labelled the images again, found errors, and saw clear changes in the ranking of the models. And both ask only about objects, not about numbers, positions or text.

**Where does it come from?** The information may be missing in the encoder, it may be lost in the connector, or it may be present and ignored. The third case is real: Rahmanzadehgervi et al. (2024) gave models very simple tasks, such as whether two circles overlap. Four strong models reached 58 percent on average. A linear probe showed that the vision encoder *did* contain the answer. Tong et al. (2024) found the first case: pairs of clearly different images that CLIP places close together, and on which the VLMs built on CLIP fail too. Vo et al. (2025) show the strength of the prior. Asked to count the stripes of a logo with an added stripe, models answered with the usual number, and were right in only 17 percent of the cases on average.

**What reduces it?** Data with negative questions ("Is there a toaster?" "No.") and with pairs of images that need different answers. More pixels, if the object is small. Preference training on corrected answers. **Visual contrastive decoding** (Leng et al., 2023) computes the next word twice, with the real and with a strongly disturbed image, and prefers words whose score rises because of the real image. Chapter 158 calculates an example. Newer detectors ask where the support for a word comes from. VisER (Hasanebrahimi et al., 2026) separates evidence in the image from support by the text already written. BICR (Khanmohammadi et al., 2026) trains a small probe that must be less confident when the image is black.

### A worked investigation: a vision-language model hallucinates objects

An assistant describes a photograph of a kitchen and mentions a toaster. There is none. How do you find the cause?

**Step 1: is it the prior?** Ask the same question without the image, with a grey image and with the photograph of a street. If the model speaks of a toaster in the first two cases as well, the text alone suggests it. Suppose 200 kitchens without a toaster give these shares of "yes, there is a toaster": with the image 0.31, without 0.52, with the street 0.04. The model does look, since the street changes the answer. But it recognizes only "kitchen", and the prior does the rest.

**Step 2: is the information in the encoder?** Train a linear classifier for "toaster present" on the frozen patch features, with kitchens only, half of them with a toaster. Kitchens only is important. Otherwise the probe recognizes kitchens. If it reaches 0.93, the information is there. If it reaches 0.55, the encoder is the problem. Then repeat it with a larger version of the image.

**Step 3: does it survive the connector?** Train the same probe on the visual tokens *behind* the connector. A drop from 0.93 to 0.60 points to the connector, as with the narrow resampler in our experiment.

**Step 4: does the language model use it?** Cover the place where the toaster would be, in pictures that have one. If the answer stays "yes", the model did not use it. Compare with covering another region of the same size, because a covered image is unusual in itself.

**The repair follows from the step that failed.** Missing in the encoder: more pixels, another encoder, or training it further. Lost in the connector: more tokens. Present but ignored: data with counterexamples or preference training. Measure success where the failure lives, on kitchens *without* a toaster. And check kitchens *with* a toaster too. A model that never says "toaster" has a perfect rate of false mentions and is useless. (The shares in this investigation are invented for illustration.)

### Other modality pairs

**Audio and text.** CLAP (Elizalde et al., 2022) applies the CLIP recipe to sounds and their descriptions. A sound is first turned into a **spectrogram**, a picture with time on one axis and frequency on the other, so an image network can read it. Speech has its own chapters (52 and 159). Models such as Qwen3-Omni (2025) read text, images, sound and video in one network and answer with text or speech.

**Video.** Frames are encoded one by one and combined over time. Sound and picture must be aligned in time. A model may fail in surprising ways: Jung et al. (2026) found that three open audio-visual models assigned sentences to speakers simply by order, the first sentence to the face on the left. Training on 400 synthetic videos in which place and order were random reduced this strongly.

**Depth.** A depth image stores a distance per pixel. It can be used as a further input channel, or be aligned with the colour image. Remember that the unit matters: a depth of 2 m and a normalized depth of 0.2 look the same to a network only if the scaling is always the same.

**Touch.** Many touch sensors contain a small camera behind a soft gel. When the gel is pressed against an object, its surface changes, and the camera sees it. So touch arrives as an image, and vision networks apply. Sparsh (Higuera et al., 2024) trains on over 460,000 such images without labels. UniTouch (Yang et al., 2024) aligns touch with the vectors of an image encoder. The difference to other pairs is that touch exists only during contact. Most of the time it says nothing, and at the critical moment, when an object slips, it may be the only signal.

**Actions.** A **vision-language-action model** (VLA) takes camera images and an instruction and returns robot commands. RT-2 writes the actions as tokens, OpenVLA is an open model of this kind, and $\pi_0$ produces continuous commands with flow matching (Chapter 24). The current question is how to add touch. TacFiLM (Morissette et al., 2026) lets touch features scale and shift the visual features instead of adding tokens. SimpleTouch (Yang et al., 2026) adds a small expert for touch and reports 77.5 percent success on six simulated tasks after 50 demonstrations each, without a separate training stage for touch. HapticVLA (Gubernatorov et al., 2026) goes the other way: the model learns to *predict* the touch signal from vision, so that the robot needs no touch sensor later. These are results of the authors on their own robots and tasks.

**One modality as a hub.** Pairs of touch and text are rare, and pairs of touch and image are easy to record. ImageBind (Girdhar et al., 2023) aligns text, audio, depth, heat and motion data each with images only. Audio and text then become comparable without ever having been seen together. LanguageBind (Zhu et al., 2023) uses text as the hub. In the same way, captions in many languages for the same images bring the languages together.

How good is this indirect alignment? On the sphere, angles obey the triangle inequality. If the sound is at the angle $\alpha$ from the image and the text at the angle $\beta$, the angle between sound and text is at most $\alpha+\beta$, so (as long as $\alpha+\beta\le180^\circ$)

```math
\cos(\text{sound},\text{text})\ \ge\ \cos(\alpha+\beta)=\cos\alpha\cos\beta-\sin\alpha\sin\beta .
```

With the cosine 0.9 on both sides the guarantee is $0.81-0.19=0.62$. With 0.6 on both sides it is $0.36-0.64=-0.28$, no guarantee at all. Indirect alignment works well only if both direct ones are tight. In real models matched cosines are often low, so test the indirect pair on data of its own.

## Does the model use all its inputs?

### Why joint multimodal training underuses its inputs

A model with two inputs can always ignore one of them. So the best model with two inputs is at least as good as the best model with one. Yet Wang, Tran and Feiszli (2019) found in their experiments on video, sound and motion that the best network with a *single* input always beat the jointly trained one. There is no contradiction. The first sentence is about the best possible model. The second is about the model that training finds.

They name two reasons. A network with more inputs has more weights and overfits more easily. And different modalities overfit at different speeds, so no single moment is right to stop. Huang et al. (2021) prove the optimistic side: under their assumptions, more modalities give a smaller risk, because the hidden representation is estimated better. Huang et al. (2022) prove the pessimistic side for a certain two-layer network with late fusion: the encoders learn only a subset of the modalities. They call it **modality competition**.

**The mechanism in a formula.** Take labels $y=\pm1$ and a score that adds two parts, $\ell=w_A^\top a+w_B^\top b$. The logistic loss is $\log(1+e^{-y\ell})$. Its derivative with respect to $\ell$ is $-y\thinspace\sigma(-y\ell)$, so

```math
\nabla_{w_B}\mathcal L=-\frac1n\sum_{i=1}^n\sigma(-y_i\ell_i)\thinspace y_ib_i .
```

Each example has the weight $\sigma(-y_i\ell_i)$. The product $y_i\ell_i$ is called the **margin**. It is large if the example is classified correctly with confidence. A wrong or undecided example has a weight of $\frac12$ or more. At the margin 5 the weight is only 0.0067. Now let $A$ be the easy modality. After a short time $A$ alone gives most examples a large margin. Then the weights fall for *all* parts of the model, also for $w_B$, although $B$ has not been learned yet. This is called **gradient starvation**.

How strong is it? The learning of $B$ does not stop completely. For separable data the margins keep growing about like the logarithm of the number of steps. In the laboratory below the length of $w_B$ is 0.51 after 3,000 steps. We also let its function `train` run longer: the length is 0.68 after 30,000 steps and 0.78 after 100,000. This growth is of little use: over the same time the accuracy of $B$ alone falls from 0.736 to 0.702, probably because the late growth fits the few hardest training examples.

**Remedies.** *Modality dropout* removes $A$ from some training examples. These examples then depend on $B$, and their weights stay large. *Extra heads* let each encoder also predict the label alone, so that its gradient does not depend on the other. *Gradient modulation* (OGM-GE, Peng et al., 2022) slows down the encoder that is ahead. *Gradient blending* (Wang et al., 2019) weights the losses by how much each modality generalizes and overfits. And one can train the encoders separately first and fuse them afterwards.

The laboratory has a strong modality $A$, one clean number, and a weak modality $B$, 50 noisy numbers of which one carries a signal.

```python
# Modality competition: when one modality separates the training data, joint training starves the other.
def modality_competition_lab():
    import numpy as np
    rng = np.random.default_rng(2603)
    n, db = 400, 50
    u = np.zeros(db); u[0] = 1.0                                         # the informative direction of modality B
    def make(m):
        y = rng.choice([-1.0, 1.0], m)
        a = 3.0 * y + 0.5 * rng.normal(size=m)                           # modality A: one strong feature (separates the data)
        b = 0.8 * y[:, None] * u + rng.normal(size=(m, db))              # modality B: weak signal in 50 noisy dimensions
        return y, a, b
    ytr, atr, btr = make(n); yte, ate, bte = make(20000)
    ate_bad = 3.0 * yte + 4.0 * rng.normal(size=20000)                  # test-time corruption of modality A (noise 0.5 -> 4)
    def train(use_a, use_b, p_drop_a=0.0, steps=3000, lr=0.1, seed=0):
        r = np.random.default_rng(seed); wa, wb, c = 0.0, np.zeros(db), 0.0
        for _ in range(steps):
            keep = (r.random(n) >= p_drop_a) if p_drop_a > 0 else np.ones(n, bool)   # modality dropout on A
            la = use_a * keep * wa * atr; logit = la + use_b * (btr @ wb) + c
            g = -ytr / (1 + np.exp(ytr * logit))                         # d loss / d logit for the logistic loss
            wa -= lr * use_a * np.mean(g * keep * atr); wb -= lr * use_b * (btr.T @ g) / n; c -= lr * np.mean(g)
        return wa, wb, c
    def acc(wa, wb, c, a=None):
        return np.mean(np.sign((0 if a is None else wa * a) + bte @ wb + c) == yte)
    res = {}
    for name, kw in (('B alone', dict(use_a=0, use_b=1)), ('A and B jointly', dict(use_a=1, use_b=1)),
                     ('jointly, A dropped with p = 0.5', dict(use_a=1, use_b=1, p_drop_a=0.5))):
        wa, wb, c = train(**kw)
        cos = wb @ u / (np.linalg.norm(wb) + 1e-12)
        res[name] = (acc(wa, wb, c, ate), acc(wa, wb, c), acc(wa, wb, c, ate_bad), wa, np.linalg.norm(wb), cos)
        print(f"{name:31s}: accuracy with both {res[name][0]:.3f}, B only {res[name][1]:.3f}, A corrupted {res[name][2]:.3f}; "
              f"w_A {wa:.2f}, |w_B| {res[name][4]:.3f}, cosine(w_B, signal) {cos:.3f}")
    j, d = res['A and B jointly'], res['jointly, A dropped with p = 0.5']
    assert j[4] < 0.5 * d[4] and d[2] > j[2] and d[1] > j[1]
modality_competition_lab()
```

| Training | Both inputs | $B$ only | $A$ corrupted at test time | Length of $w_B$ |
| --- | --- | --- | --- | --- |
| $B$ alone | 0.747 | 0.747 | 0.747 | 1.77 |
| both together | 1.000 | 0.736 | 0.786 | 0.51 |
| together, $A$ dropped in half of the examples | 1.000 | 0.747 | 0.803 | 1.75 |

With both inputs present all is well, and no ordinary test shows a problem. The joint model has only 29 percent of the weight on $B$ that $B$ alone would get. The damage appears when $A$ is corrupted. Even so, it is a matter of a few points here. In this linear model the competition changes mostly the *length* of $w_B$ and little its direction. In deep networks the encoder of $B$ must first learn its features, and more can be lost.

### An honest experiment: two halves of a digit

Does this happen in a small deep network with real data? We cut images of handwritten digits into two halves. The left half is modality $A$. The right half is modality $B$, and we add noise to it, a little in one series and a lot in the other. The training set has only 300 images. Each half has its own encoder, and the outputs are joined for the prediction. We compare four ways of training, each with 20 random splits: separate encoders whose probabilities are multiplied, plain joint training, modality dropout, and extra heads.

The usual story predicts that joint training starves the weak modality, that dropout and extra heads repair this, and that two inputs beat one.

```python
# Two halves of a digit as two "modalities": does joint training use both?
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits

digits = load_digits()
X = torch.tensor(digits.images / 16.0, dtype=torch.float32)
Y = torch.tensor(digits.target)

def split(seed, noise, n_train=300):
    """A: left half, clean. B: right half with noise. 300 training pictures."""
    rng = np.random.default_rng(seed)
    order = torch.tensor(rng.permutation(len(X)))
    a = X[order][:, :, :4].flatten(1)
    b = X[order][:, :, 4:].flatten(1)
    b = b + noise * torch.tensor(rng.normal(size=b.shape), dtype=torch.float32)
    y = Y[order]
    return [t[:n_train] for t in (a, b, y)], [t[n_train:] for t in (a, b, y)]

def tower():
    return nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 32),
                         nn.ReLU())

class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.fa, self.fb = tower(), tower()
        self.head = nn.Linear(64, 10)
        self.head_a, self.head_b = nn.Linear(32, 10), nn.Linear(32, 10)

    def forward(self, a, b, keep_a=1.0, keep_b=1.0):
        ha, hb = self.fa(a), self.fb(b)
        joint = self.head(torch.cat([ha * keep_a, hb * keep_b], 1))
        return joint, self.head_a(ha), self.head_b(hb)

def fit(data, method, seed, epochs=300):
    torch.manual_seed(seed)
    a, b, y = data
    net = Fusion()
    optimizer = torch.optim.Adam(net.parameters(), 2e-3)
    for _ in range(epochs):
        ka = kb = 1.0
        if method == "dropout":
            # One draw per picture: keep both, only A, or only B.
            draw = torch.rand(len(a), 1)
            ka, kb = (draw < 2 / 3).float(), (draw > 1 / 3).float()
        joint, la, lb = net(a, b, ka, kb)
        loss = F.cross_entropy(joint, y)
        if method == "separate":
            loss = F.cross_entropy(la, y) + F.cross_entropy(lb, y)
        if method == "extra heads":
            loss = loss + F.cross_entropy(la, y) + F.cross_entropy(lb, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net

def probe(h_train, y_train, h_test, y_test):
    """Least-squares classifier on frozen features: how good is one tower?"""
    H = torch.cat([h_train, torch.ones(len(h_train), 1)], 1).double()
    T = F.one_hot(y_train, 10).double()
    W = torch.linalg.solve(H.T @ H + 0.1 * torch.eye(H.shape[1]).double(),
                           H.T @ T)
    G = torch.cat([h_test, torch.ones(len(h_test), 1)], 1).double()
    return ((G @ W).argmax(1) == y_test).double().mean().item()

def experiment(seed, noise):
    train, test = split(seed, noise)
    a, b, y = test
    hit = lambda z: (z.argmax(1) == y).float().mean().item()
    out = {}
    for method in ("separate", "joint", "dropout", "extra heads"):
        net = fit(train, method, seed)
        with torch.no_grad():
            joint, la, lb = net(a, b)
            if method == "separate":
                out["A alone"], out["B alone"] = hit(la), hit(lb)
                joint = la.log_softmax(1) + lb.log_softmax(1)
            broken = net(a, b, 0.0, 1.0)[0]
            if method == "separate":
                broken = lb
            out[method] = hit(joint)
            out[method + ", A missing"] = hit(broken)
            for side, f, i in (("A", net.fa, 0), ("B", net.fb, 1)):
                out[f"{method}, tower {side}"] = probe(
                    f(train[i]), train[2], f(test[i]), y)
    return out

for noise in (0.1, 0.6):
    results = [experiment(seed, noise) for seed in range(20)]
    table = {k: np.array([r[k] for r in results]) for k in results[0]}
    best = table["A alone"]
    print(f"noise of B {noise}: A alone {best.mean():.3f}, "
          f"B alone {table['B alone'].mean():.3f}")
    print("method        both   A missing  tower A  tower B   both minus A alone")
    for m in ("separate", "joint", "dropout", "extra heads"):
        d = table[m] - best
        half = 2.093 * d.std(ddof=1) / np.sqrt(len(d))
        print(f"{m:12s} {table[m].mean():.3f}"
              f" {table[m + ', A missing'].mean():9.3f}"
              f" {table[m + ', tower A'].mean():9.3f}"
              f" {table[m + ', tower B'].mean():8.3f}"
              f"   {d.mean():+.3f} +- {half:.3f}")
```

| Training, little noise in $B$ | Both inputs | $A$ missing | Tower $A$ | Tower $B$ | Both minus $A$ alone |
| --- | --- | --- | --- | --- | --- |
| separate, then multiplied | 0.924 | 0.793 | 0.790 | 0.784 | +0.114 ± 0.007 |
| joint | 0.919 | 0.355 | 0.754 | 0.763 | +0.109 ± 0.007 |
| modality dropout | 0.927 | 0.791 | 0.780 | 0.779 | +0.117 ± 0.008 |
| extra heads | 0.924 | 0.507 | 0.786 | 0.776 | +0.114 ± 0.007 |

| Training, much noise in $B$ | Both inputs | $A$ missing | Tower $A$ | Tower $B$ | Both minus $A$ alone |
| --- | --- | --- | --- | --- | --- |
| separate, then multiplied | 0.752 | 0.346 | 0.790 | 0.329 | −0.059 ± 0.010 |
| joint | 0.717 | 0.225 | 0.762 | 0.333 | −0.094 ± 0.012 |
| modality dropout | 0.736 | 0.349 | 0.779 | 0.330 | −0.075 ± 0.011 |
| extra heads | 0.727 | 0.283 | 0.787 | 0.329 | −0.083 ± 0.009 |

"Tower" is the accuracy of a simple linear classifier on the frozen output of one encoder. The last column compares with a network that sees only $A$, which reaches 0.810. The intervals are 95 percent intervals over the 20 splits.

What does the experiment say? With two good halves, fusion helps by 11 points, and the four methods hardly differ as long as nothing is missing. The difference appears when $A$ is missing: plain joint training falls to 0.355, dropout keeps 0.791. This part of the story is confirmed.

With a poor second half the result contradicts the story. **Every fused model is worse than the left half alone**, by 6 to 9 points. And the weak modality is not starved: tower $B$ is equally good in all four rows. The one that suffers is tower $A$, 0.762 after joint training against 0.790. A plausible reading is that the noisy half helps the network to memorize the 300 training images. This would be the first reason of Wang and his coauthors, overfitting. We did not test this explanation separately. No balancing method repairs it, and simply multiplying separate models does best among the four, though still worse than ignoring $B$. The right decision here would be to leave $B$ out, or to give it a small weight chosen on validation data.

What does the experiment not say? The networks are tiny, the data are few, and nothing was tuned per method. It does not refute modality competition in large models. It shows that "the fused model is worse" has several possible causes, and that one must measure the towers to tell them apart.

Recent work points in a similar direction. Kaffeza et al. (2026) tested balancing methods for sentiment analysis from text, sound and video, and found that none reliably beat simple concatenation of the features. They write that a small loss does not mean usefulness, and that a large gradient does not mean importance. Burenko and Vetrov (2026) report that ensembles of single-modality networks beat late-fusion networks of the same size when trained from random weights, and that with strong imbalance and few members it is better to use only the strong modality. Zafar et al. (2026) report the opposite sign on data from truck repairs: fusion with modality dropout gained 3.5 points over text alone. So train the single-modality baselines, always.

### What kinds of cross-modal information exist

When does a second modality help at all? Let the target $Y$ be predicted from $X_1$ and $X_2$. The information about $Y$ can come in four parts, the **partial information decomposition** of Williams and Beer (2010):

| Part | Meaning | Example |
| --- | --- | --- |
| redundancy $R$ | either input alone gives it | a word is both spoken and shown |
| unique information $U_1$, $U_2$ | only this input gives it | the colour is in the image only |
| synergy $S$ | only both together give it | "put it *there*" with a pointing finger |

The mutual information $I$ measures how many bits one variable tells about another (Chapter 3). The parts must satisfy

```math
\begin{aligned}
I(X_1;Y)&=R+U_1,\qquad I(X_2;Y)=R+U_2,\cr
I(X_1,X_2;Y)&=R+U_1+U_2+S .
\end{aligned}
```

These are three equations for four unknowns. So one needs a definition of one part. Williams and Beer define the redundancy. For each value $y$ they ask how much each input says about this value, the **specific information** $I(Y=y;X_i)=\sum_xp(x\mid y)\log_2\frac{p(y\mid x)}{p(y)}$. The smaller of the two counts as redundant, and one averages: $R=\sum_yp(y)\min_iI(Y=y;X_i)$. Other definitions exist and disagree in some cases. The three cases below are clear.

**XOR.** Two fair coins $X_1$, $X_2$, and $Y$ is 1 if they differ. One coin alone tells nothing about $Y$, so $R=U_1=U_2=0$. Both together determine it, so $S=1$ bit. **Copy.** $X_1=X_2=Y$: everything is redundant, $R=1$. **Unique.** $Y=X_1$, and $X_2$ is an independent coin: $U_1=1$.

```python
# Redundancy, uniqueness and synergy (Williams-Beer I_min) for three two-modality tasks, and what alignment can see.
def information_decomposition_checks():
    import itertools, numpy as np
    def mi(pj):                                                    # mutual information (bits) of a 2-D joint table
        pa, pb = pj.sum(1, keepdims=True), pj.sum(0, keepdims=True); m = pj > 0
        return float((pj[m] * np.log2(pj[m] / (pa @ pb)[m])).sum())
    def pid(p):                                                    # p[x1, x2, y]
        py = p.sum((0, 1))
        def specific(axis_keep):                                   # I(Y = y; X_i) for each y
            pxy = p.sum(axis=1 - axis_keep)                          # joint of (x_i, y)
            px = pxy.sum(1, keepdims=True); out = []
            for y in range(p.shape[2]):
                pxgy = pxy[:, y] / py[y]; m = pxgy > 0
                out.append(float((pxgy[m] * np.log2((pxy[m, y] / px[m, 0]) / py[y])).sum()))
            return np.array(out)
        red = float((py * np.minimum(specific(0), specific(1))).sum())
        i1, i2 = mi(p.sum(1)), mi(p.sum(0)); i12 = mi(p.reshape(-1, p.shape[2]))
        return dict(redundant=red, unique1=i1 - red, unique2=i2 - red, synergy=i12 - i1 - i2 + red, I_x1_x2=mi(p.sum(2)))
    tasks = {}
    p = np.zeros((2, 2, 2))
    for a, b in itertools.product([0, 1], repeat=2): p[a, b, a ^ b] = 0.25
    tasks['XOR: y = x1 xor x2'] = p
    p = np.zeros((2, 2, 2))
    for a in (0, 1): p[a, a, a] = 0.5
    tasks['copy: x1 = x2 = y'] = p
    p = np.zeros((2, 2, 2))
    for a, b in itertools.product([0, 1], repeat=2): p[a, b, a] = 0.25
    tasks['unique: y = x1, x2 independent'] = p
    for name, p in tasks.items():
        r = pid(p)
        print(f"{name:31s}: redundancy {r['redundant']:.2f}, unique x1 {r['unique1']:.2f}, unique x2 {r['unique2']:.2f}, "
              f"synergy {r['synergy']:.2f} bits;  I(x1; x2) = {r['I_x1_x2']:.2f}")
    assert abs(pid(tasks['XOR: y = x1 xor x2'])['synergy'] - 1) < 1e-9 and abs(pid(tasks['copy: x1 = x2 = y'])['redundant'] - 1) < 1e-9
information_decomposition_checks()
```

The program confirms the three cases. Its last number is the most important one, the information $I(X_1;X_2)$ *between* the inputs. For the copy it is 1 bit. For XOR it is 0.

**What each architecture can learn.** Contrastive alignment looks for what the two inputs share. It is made for redundancy. For XOR the inputs share nothing, so alignment learns nothing, although the task can be solved perfectly from both. FactorCL (Liang et al., 2023) and CoMM (Dufumier et al., 2024) change the objective so that unique and synergistic parts are kept too, and Shihata (2026) reports a proof within this framework that pure alignment keeps at most the redundant part.

Late fusion that *adds* one score per modality can use redundancy and unique information. It cannot solve XOR. Suppose $\ell=f(X_1)+g(X_2)$, positive for $Y=1$. Then $f(0)+g(1)>0$ and $f(1)+g(0)>0$, but $f(0)+g(0)<0$ and $f(1)+g(1)<0$. The sum of the first two and the sum of the last two are the same four numbers. They cannot be positive and negative at once. So synergy needs a network that combines the *features*, for example by a product, a hidden layer after joining them, or cross-attention.

Liang et al. (2023) estimate the four parts for real datasets and use them to choose a model. For large models that read video and sound, Fang et al. (2026) report that the decisions rest mostly on information unique to one modality, mainly vision, and use little synergy even in tasks made for it.

## Sensor fusion

In robots, cars and medical devices the inputs are present at the same time and describe the same moment. The questions are now: where to combine them, how much to trust each, and how to keep them aligned.

### Where to fuse

**Early fusion** combines raw or simple data. For example, each laser point is projected into the camera image and receives its colour or class. PointPainting (Vora et al., 2019) appends the class scores of an image network to each point. The network can use fine relations between the sensors. But every point must land on the right pixel, so early fusion needs exact calibration and timing. And if the camera fails, the network receives inputs that it has never seen.

**Late fusion** runs one complete model per sensor and combines the results, for example two lists of detected objects. It is easy to build, to test and to explain, and it still works when one sensor fails. But an object that is weak in both sensors is discarded twice before the two hints can be added.

**Intermediate fusion** combines learned features in the middle of the network, by joining them, by attention, or in a common map. It is the usual choice in strong systems. TransFusion (Bai et al., 2022) lets each object candidate from the laser search by attention in the image for what fits. Its authors use this soft connection because hard assignments by the calibration matrix break under bad light and misalignment.

| | Early | Intermediate | Late |
| --- | --- | --- | --- |
| can use weak hints from both | yes | yes | hardly |
| sensitivity to calibration errors | high | medium | low |
| a sensor fails | bad without special training | needs masks and dropout | the other model still works |
| can solve synergistic tasks | yes | yes | only with a joint nonlinear layer |
| separate development and testing | hard | medium | easy |

### Bird's-eye-view fusion

A laser returns points in metres. A camera returns pixels without distance. A common place for both is a map of the ground seen from above, the **bird's-eye view**, BEV. Each cell of the map, for example half a metre wide, holds a feature vector.

Laser points only need to be sorted into cells. For the camera, **Lift, Splat, Shoot** (Philion and Fidler, 2020) lets the network predict for each pixel a probability $p_k$ for each of several distances $r_k$. The feature vector $h$ of the pixel is placed on its ray at every distance with the weight $p_k$ (lift). Then all contributions that fall into the same cell are added (splat). BEVFusion (Liu et al., 2022) builds one such map from the camera and one from the laser, joins them, and continues with an ordinary image network.

**The main error is the distance.** Take a pixel whose ray leaves the camera at 20 degrees from the axis, and an object at 30 m. It stands 28.2 m ahead and 10.3 m to the side. If the predicted distance is 10 percent too large, 33 m, the feature lands at 31.0 m and 11.3 m. That is 3 m away, six cells of half a metre, on an empty piece of road. If the probability is split between 30 and 33 m, half of the feature is in the wrong place. BEVDepth (Li et al., 2022) therefore trains the distances directly with laser measurements. BEVFormer (Li et al., 2022) asks in the other direction: each cell of the map projects itself into the cameras and collects features there. Chapter 51 explains the geometry, Chapter 94 the whole driving system.

One warning belongs here. Several fusion models took their object candidates from the laser and only added image features to them. Without laser points they found nothing at all. Liang, T. et al. (2022) built a fusion model whose camera branch does not depend on the laser. In a benchmark by Yu et al. (2022), most fusion methods failed when the laser data were disturbed.

### Fusing two measurements

**Worked example of reliability weighting.** Back to the wall. Let the true distance be $m$. The readings are $Y_1=m+E_1$ and $Y_2=m+E_2$. The errors have mean zero, are independent, and have the variances $v_1$ and $v_2$. We look for the estimate $\hat m=wY_1+(1-w)Y_2$. The two weights add up to one, so $\hat m$ is right on average, whatever $w$ is. It is **unbiased**. Its error is $wE_1+(1-w)E_2$, with the variance

```math
V(w)=w^2v_1+(1-w)^2v_2 .
```

A mixed term does not appear, because the errors are independent. The derivative $2wv_1-2(1-w)v_2$ is zero for

```math
w=\frac{v_2}{v_1+v_2}=\frac{1/v_1}{1/v_1+1/v_2} .
```

The second derivative $2(v_1+v_2)$ is positive, so this is the minimum. Insert it into $V$:

```math
V_{\min}=\frac{v_2^2v_1+v_1^2v_2}{(v_1+v_2)^2}=\frac{v_1v_2}{v_1+v_2}=\Big(\frac1{v_1}+\frac1{v_2}\Big)^{-1}.
```

The inverse of a variance is called **precision**. The rule in words: *weight by precision, and the precisions add*. For the wall, $w=4/5=0.8$, the estimate is $0.8\cdot10+0.2\cdot12=10.4$ m, and the variance is $4/5=0.8\thinspace\mathrm m^2$. The standard deviation is 0.89 m. The poor sensor has improved the good one, from 1 m to 0.89 m.

For $K$ independent sensors with positive variances $v_k$, let $w_k$ be the weights, with $\sum_k w_k=1$ for an unbiased estimate. Independence gives variance $\sum_k v_k w_k^2$. Introduce a multiplier $\eta$ for the sum constraint and differentiate $\sum_k v_k w_k^2-\eta(\sum_k w_k-1)$ with respect to $w_k$. This gives $2v_k w_k=\eta$, so each weight is proportional to $1/v_k$. If $A=\sum_k 1/v_k$, then the constraint gives $w_k=1/(Av_k)$. Substituting these weights gives variance $\sum_k 1/(A^2v_k)=1/A$. The objective is strictly convex because each $v_k>0$, so this stationary point is the unique minimum.

This proves the result for linear unbiased estimates without specifying the error distributions. For independent Gaussian errors with known variances, the log-likelihood for $m$ is a constant minus $\frac12\sum_k(Y_k-m)^2/v_k$. Its derivative, the **score**, is $U=\sum_k(Y_k-m)/v_k$, and its second derivative is $-A<0$. Setting $U=0$ gives the same weights, so the estimate also maximizes the likelihood.

In this Gaussian model the variance $1/A$ is a lower bound for any unbiased estimator with finite variance. Write that estimator as $T(Y)$, with $\mathbb E_m[T]=m$. Differentiate this identity with respect to $m$. In this fixed-support Gaussian model with finite second moments, differentiation under the integral gives $1=\mathbb E_m[TU]$: the derivative of the density is the density times its score. Since $\mathbb E_m[U]=0$, this is $\operatorname{Cov}_m(T,U)=1$. By independence, $\operatorname{Var}_m(U)=\sum_k v_k/v_k^2=A$. Cauchy–Schwarz now gives $1\le\operatorname{Var}_m(T)A$, which is the claimed bound. The weighted mean reaches it.

A second example shows when fusion is worth the effort. A laser with a standard deviation of 5 cm and a stereo camera with 20 cm give together $(1/25+1/400)^{-1/2}=4.85$ cm. The camera improves the distance by 3 percent. Its value is that it still works when the laser fails, and that it sees colours and signs. The update step of the Kalman filter (Chapter 48) is this formula, applied to a prediction and a new measurement.

**The variance must be right for the present moment.** Suppose the laser always has the variance 1. The camera has 1 by day and 16 at night, and both are equally frequent. Someone calibrates the camera once and finds the average 8.5. The fixed weight of the laser is then $8.5/9.5=0.895$, and the mean error variance is $0.895^2\cdot1+0.105^2\cdot8.5=0.895$. With the correct variance for each condition it is 0.5 by day and $16/17=0.941$ at night, on average 0.721. So a network that predicts its own uncertainty for each input can be worth more than another sensor. But its stated variance must be checked against real errors (Chapter 11).

### Late fusion is a product of experts only under conditional independence

Now the sensors do not measure a number but recognize a class. A camera and a microphone each say with 80 percent, "a siren vehicle is near". What do they say together?

Let $a$ and $b$ be the two observations. Assume that they are **conditionally independent** given the class $y$: if we know whether a siren vehicle is there, the sound tells nothing more about the image. Then $p(a,b\mid y)=p(a\mid y)\thinspace p(b\mid y)$. By Bayes' rule $p(a\mid y)=p(y\mid a)p(a)/p(y)$, and the same for $b$. Therefore

```math
p(y\mid a,b)\propto p(y)\thinspace p(a\mid y)\thinspace p(b\mid y)\propto\frac{p(y\mid a)\thinspace p(y\mid b)}{p(y)} .
```

This is a **product of experts**. The division by the prior is often forgotten. Both posteriors contain the prior, and it may count only once.

With two classes, a prior of 0.5 and 0.8 from each sensor, the result is $0.64/(0.64+0.04)=0.941$. Two independent witnesses are stronger than one. If the prior was already 0.8, neither sensor has added anything, and the formula gives $\frac{0.64}{0.8}:\frac{0.04}{0.2}=0.8:0.2$, that is 0.8. Forgetting the prior would give 0.941.

**Counting the same evidence twice.** What if the two experts are two networks that look at the *same* camera image? In the extreme case they always agree, and the second adds nothing. The right answer is 0.8. The product claims 0.941, and with five such networks 0.999. The predicted class is still the same. Only the confidence is wrong, and a planner that trusts it brakes too late or too hard. Real sensors lie between the two extremes. A camera and a laser are both disturbed by fog.

A practical middle way works with log-odds, $\log\frac p{1-p}$. For equal priors the product adds the log-odds of the experts. Learn a weight for each on held-out data, $\ell=b_0+\beta_1\ell_1+\beta_2\ell_2$. This is a logistic regression with two inputs. For two copies of the same expert it can learn weights that add up to one. Check the calibration of the *fused* probability, not only of the parts.

### Fusing estimates whose errors are correlated

Two estimates have correlated errors when they share something: the same image, the same calibration, the same map or the same motion model. Let the covariance of $E_1$ and $E_2$ be $c$. The variance of the weighted mean has now a mixed term:

```math
V(w)=w^2v_1+(1-w)^2v_2+2w(1-w)\thinspace c .
```

Set the derivative $2wv_1-2(1-w)v_2+2(1-2w)c$ to zero:

```math
w^\ast=\frac{v_2-c}{v_1+v_2-2c} .
```

For $c=0$ this is the old formula. For the wall with the correlation $\rho=0.5$ the covariance is $c=0.5\cdot1\cdot2=1$, and $w^\ast=3/3=1$. The second sensor should be ignored! In general, when $c=v_1$, the poor sensor contains the whole error of the good one plus its own, and adds nothing. For a still larger correlation the best weight is *above* one, and the poor sensor gets a negative weight. Then the difference of the two readings tells us something about the common error, and we subtract a part of it.

```python
# Two readings of one wall: correlation, double counting and a broken sensor.
import numpy as np

def blue(v1, v2, c):
    """Best weight for sensor 1 and the variance of the fused estimate."""
    w = (v2 - c) / (v1 + v2 - 2 * c)
    return w, w * w * v1 + (1 - w)**2 * v2 + 2 * w * (1 - w) * c

print("corr   best weight   true variance   variance with weight 0.8"
      "   claimed")
for rho in (0.0, 0.25, 0.5, 0.75, 0.9):
    c = rho * 1.0 * 2.0
    w, v = blue(1.0, 4.0, c)
    naive = 0.8**2 * 1 + 0.2**2 * 4 + 2 * 0.8 * 0.2 * c
    print(f"{rho:4.2f} {w:10.2f} {v:15.3f} {naive:18.3f} {0.8:18.3f}")

def product(p, q, prior=0.5):
    """Combine two probabilities for one event as independent evidence."""
    yes, no = p * q / prior, (1 - p) * (1 - q) / (1 - prior)
    return yes / (yes + no)

print("product of 0.8 and 0.8, prior 0.5:", round(product(0.8, 0.8), 3))
print("the same with prior 0.8:          ", round(product(0.8, 0.8, 0.8), 3))
print("one sensor counted five times:    ",
      round(1 / (1 + (0.2 / 0.8)**5), 4))

# A wall at 11 m. In 10 percent of the cases sensor 2 sees a reflection.
rng = np.random.default_rng(0)
n = 200_000
y1 = 11 + rng.normal(size=n)
y2 = 11 + 2 * rng.normal(size=n)
broken = rng.random(n) < 0.1
y2[broken] += 15
rmse = lambda e: np.sqrt(np.mean(e**2))
fixed = 0.8 * y1 + 0.2 * y2
# The difference has variance 1 + 4 if both sensors work.
gate = np.abs(y2 - y1) < 3 * np.sqrt(5)
gated = np.where(gate, fixed, y1)
print(f"root mean squared error: sensor 1 {rmse(y1 - 11):.3f}, "
      f"fixed weights {rmse(fixed - 11):.3f}, with a gate {rmse(gated - 11):.3f}")
print(f"gate rejects {np.mean(~gate[broken]):.3f} of the reflections and "
      f"{np.mean(~gate[~broken]):.4f} of the good readings")
```

| Correlation | Best weight of sensor 1 | Best variance | Variance with the weight 0.8 | Claimed by the simple formula |
| --- | --- | --- | --- | --- |
| 0 | 0.80 | 0.800 | 0.800 | 0.800 |
| 0.25 | 0.88 | 0.938 | 0.960 | 0.800 |
| 0.50 | 1.00 | 1.000 | 1.120 | 0.800 |
| 0.75 | 1.25 | 0.875 | 1.280 | 0.800 |
| 0.90 | 1.57 | 0.543 | 1.376 | 0.800 |

The last two columns show the danger. With the usual weights the true variance grows from 0.8 to 1.38, but the formula still claims 0.8. The estimate becomes worse, and more overconfident. A negative weight in turn is only as good as the knowledge of $c$. In practice $c$ is estimated from past errors, and one is careful with such extreme weights.

**Vectors with known correlation.** The estimates are now vectors with error covariances $P_1$ and $P_2$ and the cross-covariance $P_{12}=\mathbb E[e_1e_2^\top]$. Start from the first estimate and correct it in the direction of the difference, $\hat x=\hat x_1+K(\hat x_2-\hat x_1)$. The error is $e_1+K(e_2-e_1)$. Its covariance is smallest when what remains is uncorrelated with the difference $e_2-e_1$, for otherwise a further correction would help. This condition reads $\mathbb E[(e_1+K(e_2-e_1))(e_2-e_1)^\top]=0$, so

```math
K=(P_1-P_{12})\big(P_1+P_2-P_{12}-P_{12}^\top\big)^{-1},\qquad P=P_1-K(P_1-P_{12})^\top .
```

This is the rule of Bar-Shalom and Campo (1986). In one dimension $K=1-w^\ast$. With $P_{12}=0$ it is the weighting by inverse covariances.

**Unknown correlation: covariance intersection.** Often nobody knows $P_{12}$. Two robots exchange estimates, and each may already contain earlier messages of the other. Julier and Uhlmann (1997) give a rule that is safe for every correlation. Choose a number $\omega$ between 0 and 1 and set

```math
P_{\text{CI}}^{-1}=\omega P_1^{-1}+(1-\omega)P_2^{-1},\qquad
\hat x=P_{\text{CI}}\big(\omega P_1^{-1}\hat x_1+(1-\omega)P_2^{-1}\hat x_2\big).
```

Compare it with the independent rule. There both precisions count fully. Here they count with weights that add up to one, so shared information cannot be counted twice. One picks the $\omega$ that makes the trace or the determinant of $P_{\text{CI}}$ smallest.

"Safe" means **consistent**: the claimed covariance is never too small. In symbols, $P_{\text{CI}}-\mathbb E[ee^\top]\succeq0$, where $\succeq0$ says that the matrix has no negative eigenvalue. The proof needs one line of algebra. Write $M_i=P_i^{-1}$ and $z_i=M_ie_i$, so that $\mathbb E[z_iz_i^\top]=M_iP_iM_i=M_i$. The error is $P_{\text{CI}}u$ with $u=\omega z_1+(1-\omega)z_2$. For any two vectors

```math
\omega z_1z_1^\top+(1-\omega)z_2z_2^\top-uu^\top=\omega(1-\omega)(z_1-z_2)(z_1-z_2)^\top .
```

(In one dimension: the mean of the squares minus the square of the mean is a variance.) Take expectations. The left side becomes $P_{\text{CI}}^{-1}-\mathbb E[uu^\top]$, and the right side has no negative eigenvalue. Multiply by $P_{\text{CI}}$ from both sides, and $P_{\text{CI}}-\mathbb E[ee^\top]\succeq0$. The cross-covariance was never used. That is why the result holds for all of them.

The price is caution. In one dimension the rule simply picks the better sensor: $1/P_{\text{CI}}$ is a mean of the two precisions and cannot exceed the larger. In several dimensions it still gains, when each estimate is good in another direction. If a part of the errors is known to be independent, one can treat this part separately. Pedroso et al. (2026) extend the method to such partial knowledge from many sources and solve it by convex optimization.

The laboratory fuses two estimates in the plane. The first is good in $x$ (variances 1 and 4), the second in $y$ (3 and 1). A good summary for the calibration is the **normalized estimation error squared**, NEES $=e^\top P^{-1}e$. Its mean is the number of dimensions, here 2, if the claimed $P$ is right, and larger if $P$ is too small.

```python
# Fusing two estimates whose errors are correlated: naive independent fusion, the known-correlation BLUE, covariance intersection.
def correlated_fusion_checks():
    import numpy as np
    from scipy.optimize import minimize_scalar
    rng = np.random.default_rng(2604)
    P1, P2 = np.array([[1.0, 0.0], [0.0, 4.0]]), np.array([[3.0, 0.0], [0.0, 1.0]])
    for rho in (0.0, 0.5, 0.9):
        P12 = rho * np.diag(np.sqrt(np.diag(P1) * np.diag(P2)))    # cross-covariance of the two errors (unknown to naive and CI)
        J = np.block([[P1, P12], [P12.T, P2]])
        E = rng.multivariate_normal(np.zeros(4), J, size=200000); e1, e2 = E[:, :2], E[:, 2:]
        I1, I2 = np.linalg.inv(P1), np.linalg.inv(P2)
        P_naive = np.linalg.inv(I1 + I2); err_naive = (P_naive @ (I1 @ e1.T + I2 @ e2.T)).T
        w = minimize_scalar(lambda w: np.trace(np.linalg.inv(w * I1 + (1 - w) * I2)), bounds=(0, 1), method='bounded').x
        P_ci = np.linalg.inv(w * I1 + (1 - w) * I2); err_ci = (P_ci @ (w * I1 @ e1.T + (1 - w) * I2 @ e2.T)).T
        K = (P1 - P12) @ np.linalg.inv(P1 + P2 - P12 - P12.T)          # Bar-Shalom-Campo: x1 + K (x2 - x1)
        P_bc = P1 - K @ (P1 - P12).T; err_bc = e1 + (K @ (e2 - e1).T).T
        nees = lambda err, P: np.mean(np.einsum('ni,ij,nj->n', err, np.linalg.inv(P), err))   # expected value 2 if P is right
        print(f"rho={rho}: actual MSE naive {np.mean((err_naive ** 2).sum(1)):.3f} (claimed {np.trace(P_naive):.3f}, NEES {nees(err_naive, P_naive):.2f}); "
              f"CI w={w:.2f} MSE {np.mean((err_ci ** 2).sum(1)):.3f} (claimed {np.trace(P_ci):.3f}, NEES {nees(err_ci, P_ci):.2f}); "
              f"known-correlation BLUE MSE {np.mean((err_bc ** 2).sum(1)):.3f} (claimed {np.trace(P_bc):.3f})")
        assert np.all(np.linalg.eigvalsh(P_ci - np.cov(err_ci.T)) > -0.02)       # CI is consistent: claimed covariance dominates
correlated_fusion_checks()
```

| Correlation | Independent rule: real error, claimed, NEES | Covariance intersection: real error, claimed, NEES | Known correlation: real error, claimed |
| --- | --- | --- | --- |
| 0 | 1.55, 1.55, 2.00 | 1.57, 3.09, 1.02 | 1.55, 1.55 |
| 0.5 | 2.20, 1.55, 2.84 | 2.21, 3.09, 1.43 | 1.99, 1.99 |
| 0.9 | 2.71, 1.55, 3.50 | 2.71, 3.09, 1.75 | 1.19, 1.19 |

The error is the sum of the squared errors in both directions. The independent rule always claims 1.55 and is wrong for correlated errors. Covariance intersection always claims 3.09 and is never exceeded. Its *estimate* is hardly better. What it repairs is the claim.

### Missing and unreliable modalities

A camera can be covered, a microphone can be off, a field of a form can be empty. Three cases must be kept apart, because they need different answers.

**The input is absent, and we know it.** Then tell the model. Replace the missing features by a learned vector, the **null token**, and add a flag, or remove the tokens by an attention mask. Never fill in zeros without a flag. Zero may be a normal value: a black image can be a covered camera or a dark night. Train with modality dropout, so that the model has met every combination that can occur. How often to drop? If two modalities are each dropped with the probability 0.3 independently, both are present in 49 percent of the examples, and both are missing in 9 percent. Exclude the last case or give it the average answer. Ma et al. (2022) found that Transformers are sensitive to missing modalities and that no single way of fusion is most robust on all datasets. Shikada et al. (2026) drop the modality that currently dominates in a robot policy. In their tests with real robots, plain policies fell from 14 to 2 successes in 30 trials when vision was sometimes lost, and theirs reached 15.

**The input is present but wrong.** Rain on the lens, a reflection, a drifted sensor. No flag tells us. For measurements there is a simple check. If both sensors work, the difference $Y_1-Y_2$ has the variance $v_1+v_2$, here 5. If it is larger than three standard deviations, $3\sqrt5=6.7$ m, something is wrong. This check is called a **gate**. In the program above, sensor 2 sees a reflection in 10 percent of the cases and reads 15 m too much. Fixed weights then have the root mean squared error 1.31 m, worse than sensor 1 alone with 1.00. With the gate it is 0.91. The gate knows only *that* the two disagree. Which one is wrong must come from elsewhere: a third sensor, the prediction of a filter, or knowledge about typical faults. SARFusion (Zhao et al., 2026) carries this idea into a detector. It has one branch for the camera, one for the laser and one for both, and chooses a branch for each object.

**The input is useless, but it looks normal.** At night the camera image is fine as a file and contains nothing. This is where a predicted variance or a learned gate helps. It only learns it if such cases occur in training.

Test each case separately. Remove one modality at a time, disturb one at a time, and look at the confidence as well. A model that is wrong *and* sure is the dangerous one.

### Match sensor times before fusing

Suppose a camera delivers a frame every 100 ms and a joint sensor delivers a value every 10 ms. The robot decides at 119 ms. The available camera frames were taken at 0 and 100 ms. The newest joint value was taken at 110 ms. Joining "the newest of each" would combine measurements that are 10 ms apart. Instead, take the joint value at 100 ms, the time of the image.

If there is no value at this time, **interpolate** between the neighbours. With 9 degrees at 90 ms and 11 degrees at 110 ms, the value at 100 ms is 10 degrees. In general, for $t_1\le t\le t_2$, $x(t)=x_1+\frac{t-t_1}{t_2-t_1}(x_2-x_1)$. Angles need care: the middle between 350 and 10 degrees is 0 and not 180. Images cannot be interpolated like this. Keep them and move the other data to their time.

To find the neighbours, search the sorted list of times by bisection. The nearest value is always the one just before or just after the insertion point.

**Three times per measurement.** Store when the measurement was *taken*, when it *arrived*, and when it was *used*. For a decision at 119 ms only measurements count that had *arrived* by then. Training data are often joined afterwards by the time of taking. If a laser scan taken at 100 ms arrives at 140 ms, the training example contains a value that the robot will not have. This is a leak from the future. The model looks better in the test than on the robot.

**An age limit.** Decide how old a measurement may be. If the limit is 80 ms and the last frame is 120 ms old, treat the camera as missing, with the flag from the last section, and test the model on such cases.

### Synchronization and calibration

To put a laser point into an image, we need the time, the relative pose of the two sensors and the camera's own numbers. The relative pose (a rotation and a shift) is the **extrinsic** calibration. The focal length and the centre of the image are the **intrinsic** calibration. How large is the damage if one of them is slightly wrong?

A pinhole camera with the focal length $F$, in pixels, maps a point $X$ metres to the side and $Z$ metres ahead to the column $u=F\thinspace X/Z+u_0$. From this formula all rules of thumb follow.

**A shift of $\delta$ metres** between the sensors moves the image by $F\delta/Z$ pixels. It is large for near objects and vanishes far away. **A rotation error of $\varepsilon$** (in radians) moves a point near the axis by about $F\varepsilon$ pixels, at every distance. In metres, at the depth of the object, this is $Z\varepsilon$, so it grows with the distance. **A time error $\Delta t$** moves an object that crosses with the speed $v$ by $v\Delta t$ metres, that is $Fv\Delta t/Z$ pixels. If the robot itself turns with the rate $\Omega$, all pixels move by $F\Omega\Delta t$.

With $F=1000$: half a degree is 0.0087 radians.

```python
# From calibration and timing errors to pixels and metres.
import numpy as np

F, CX, CY = 1000.0, 960.0, 540.0

def project(P):
    """Pinhole camera: x to the right, y down, z forward, in metres."""
    return np.stack([F * P[..., 0] / P[..., 2] + CX,
                     F * P[..., 1] / P[..., 2] + CY], axis=-1)

def yaw(degrees):
    a = np.radians(degrees)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0],
                     [-np.sin(a), 0, np.cos(a)]])

print("depth   0.5 deg yaw        5 cm offset       50 ms at 5 m/s across")
for z in (5.0, 10.0, 20.0, 50.0):
    p = np.array([0.0, 0.0, z])
    moved = [p @ yaw(0.5).T, p + [0.05, 0, 0], p + [0.05 * 5.0, 0, 0]]
    cells = [f"{abs(project(m)[0] - project(p)[0]):5.1f} px "
             f"{abs(m[0] - p[0]):5.2f} m" for m in moved]
    print(f"{z:4.0f} m  ", "    ".join(cells))

# Find a time offset: both sensors record the same turning of the vehicle.
def estimate_delay(rng, seconds, true_delay=0.035, dt=0.005):
    t = np.arange(0, seconds, dt)
    kernel = np.exp(-0.5 * (np.arange(-60, 61) / 20)**2)
    turn = np.convolve(rng.normal(size=len(t)), kernel, "same")
    turn /= turn.std()
    gyro = turn + 0.3 * rng.normal(size=len(t))
    camera = np.interp(t - true_delay, t, turn)
    camera = camera + 0.5 * rng.normal(size=len(t))
    lags = np.arange(-40, 41)
    inside = slice(50, -50)
    score = [np.corrcoef(np.roll(gyro, k)[inside], camera[inside])[0, 1]
             for k in lags]
    return 1000 * dt * lags[int(np.argmax(score))]

rng = np.random.default_rng(0)
for seconds in (10, 60, 600):
    found = [estimate_delay(rng, seconds) for _ in range(20)]
    print(f"{seconds:4d} s of data: delay {np.mean(found):5.1f} ms, "
          f"standard deviation {np.std(found, ddof=1):.1f} ms (true 35 ms)")
```

| Depth | 0.5° of rotation | 5 cm of shift | 50 ms, object crosses at 5 m/s |
| --- | --- | --- | --- |
| 5 m | 8.7 px = 0.04 m | 10.0 px = 0.05 m | 50.0 px = 0.25 m |
| 10 m | 8.7 px = 0.09 m | 5.0 px = 0.05 m | 25.0 px = 0.25 m |
| 20 m | 8.7 px = 0.17 m | 2.5 px = 0.05 m | 12.5 px = 0.25 m |
| 50 m | 8.7 px = 0.44 m | 1.0 px = 0.05 m | 5.0 px = 0.25 m |

A pedestrian 0.5 m wide at 50 m is $1000\cdot0.5/50=10$ pixels wide. So half a degree is enough to put nearly all laser points of the pedestrian on the background. The table is also a tool for finding faults. An error in pixels that is equal at all distances means rotation. One that is large only near the sensor means shift. One that appears only when something moves means time.

At highway speed, 30 m/s, 33 ms are one metre. Two sensors that run at 10 Hz without a common trigger can be up to 50 ms apart from the nearest partner. Note also that a rotating laser needs 100 ms for one turn, so the points of one scan have different times. **Motion compensation** moves each point by the known movement of the vehicle since its own time. It corrects the own movement, not that of other objects.

**Finding a delay.** Clocks drift, and a camera reports a time that is late by its exposure and transfer. One can estimate a constant delay from the data. Turn the device. The gyroscope measures the turning rate, and the camera sees the image move. Shift one signal against the other, and take the shift with the largest correlation. In the second part of the program a camera is late by 35 ms.

| Length of the recording | Estimated delay, mean of 20 | Standard deviation |
| --- | --- | --- |
| 10 s | 36.8 ms | 6.7 ms |
| 60 s | 34.5 ms | 3.6 ms |
| 600 s | 35.8 ms | 1.8 ms |

Longer recordings help. The turning must also vary. At a constant rate every shift fits equally well, and the delay cannot be seen.

Calibration changes with temperature, vibration and repairs. Watch it during operation: do the edges in the image agree with the edges in the laser data? Methods without a calibration board estimate the pose from ordinary driving data, and several appeared in 2026 (for example Bultmann et al.). Training with slightly disturbed calibrations makes a model more tolerant. It does not replace the repair.

## Evaluation

### Tests that a multimodal model needs

A multimodal model needs more tests than a model with one input, because it can be right for the wrong reason.

**Baselines with one input.** Train one good model per modality, with the same care. Then report the gain of the fusion over the best of them. "Remove one input from the fused model" is a different test. It says what this model needs, not what the modality is worth.

**The blind test.** Give a vision-language model the question without the image. Chen et al. (2024) report that one model reached 42.9 percent on the benchmark MMMU without any image, far above guessing. They name two reasons. Many questions do not need the image. And some questions were probably in the training data. A blind score above that of the language model alone is a sign of the second.

**Questions in pairs.** NaturalBench (Li et al., 2024) asks each question about two images with different answers, and counts a success only if both are right. The program shows why this is a sharp test. A model that ignores the image reaches 50 percent of the single questions and 0 percent of the pairs.

**Changes, and what they prove.** Shuffle the images between the questions and count how many answers change. This proves that the image has an influence, not that the influence is useful. For usefulness, compare the correct answers with and without the image *question by question*. Only the questions whose result changed carry information. Let $g$ be the number of gained and $l$ of lost answers. If the image were useless, gains and losses would be equally likely, like coin flips. This is **McNemar's test**.

```python
# Paired comparisons: with and without the picture, and McNemar's test.
from math import comb
import numpy as np

def mcnemar(gained, lost):
    """Exact two-sided test: are gains and losses equally likely?"""
    n, k = gained + lost, min(gained, lost)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)

print("12 changed answers, 6 gained and 6 lost: p =", mcnemar(6, 6))
print("40 gained, 20 lost: p =", round(mcnemar(40, 20), 4))

# Questions come in pairs: same words, two pictures, two different answers.
rng = np.random.default_rng(0)
pairs = 1000
usual = rng.integers(2, size=pairs)
truth = np.column_stack([usual, 1 - usual])
def scores(answers):
    hit = answers == truth
    return hit.mean(), hit.all(axis=1).mean()

guess = rng.random((pairs, 1)) < 0.5
blind = np.where(guess, usual[:, None], 1 - usual[:, None])
sees = rng.random((pairs, 2)) < 0.6
mixed = np.where(sees, truth, usual[:, None])
for name, answers in (("no picture, always the usual answer",
                       np.repeat(usual[:, None], 2, axis=1)),
                      ("no picture, random but consistent",
                       np.repeat(blind, 2, axis=1)),
                      ("sees 60 percent, else usual answer", mixed)):
    single, both = scores(answers)
    print(f"{name:36s} questions {single:.3f}, both of a pair {both:.3f}")
```

| Case | Result |
| --- | --- |
| 6 gained, 6 lost | $p=1$, no sign of usefulness |
| 40 gained, 20 lost | $p=0.0135$ |
| blind model: single questions, pairs | 0.500, 0.000 |
| a model that sees 60 percent of the cases, else guesses the usual answer | 0.801, 0.602 |

The last line is instructive. The single score of 80 percent hides that the model really sees only 60 percent.

**Leakage.** Images from the web can be in the training set. Questions of a benchmark can be there too, with the answers. For sensors the danger is the split. If frames of the same drive are in training and test, the test measures memory. Split by drive, by place, by patient or by device, and never by single frames.

**Slices.** The mean hides the cases for which the second sensor was bought. Report night, rain, small objects, missing sensors and old calibrations separately. A fused model can be better on average and worse at night. And report the calibration of its confidence in every slice (Chapter 11).

### Typical failures and where to look

| What you see | Likely cause | First check |
| --- | --- | --- |
| loss stays at $\log N$ | embeddings collapsed, or images and texts are shuffled against each other | show ten pairs from the batch as it enters the model |
| good on one device, bad on several | wrong column of the match, or lost gradients | compare with one process on a tiny batch |
| a search over images and texts returns only images | modality gap | mean vectors of both; recall on the mixed shelf |
| the same results for many queries | hubs | count how often each item is first |
| zero-shot accuracy low for a few classes | the class name has two meanings, or is rare | read the nearest captions, rewrite the names |
| answers do not change without the image | language prior | blind baseline, questions in pairs |
| invented objects | prior, too few pixels, narrow connector | the four steps of the investigation above |
| fused model worse than one sensor | overfitting, starved encoder, wrong variances | probe each encoder alone |
| fused confidence too high | the same evidence counted twice | correlation of the errors, NEES |
| errors grow with the distance | rotation between the sensors | project laser points into images |
| errors only during motion | time offset | correlation of the turning rates |

## Laboratories: the losses and the derivations in code

### Implementation laboratory

This program puts the first half of the chapter together. The data are artificial: 20 concepts, and image and caption are two noisy views of a concept, with some numbers added that belong to one modality only. The model has two small encoders and a learned temperature. After training, the program measures search and zero-shot classification, the modality gap, and the loss computed in four parts as on four devices. At the end it checks the weighting by precision with random numbers.

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

# Synthetic paired data: images and captions are noisy views of shared latent concepts.
K, d_lat, N = 20, 32, 4096
concepts = torch.randn(K, d_lat)
def pairs(n):
    c = torch.randint(0, K, (n,))
    img = concepts[c] + 0.5 * torch.randn(n, d_lat)
    txt = concepts[c] + 0.5 * torch.randn(n, d_lat)
    return torch.cat([img, torch.randn(n, 16)], 1), torch.cat([txt.flip(1), torch.randn(n, 8)], 1), c

class CLIP(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.fi = nn.Sequential(nn.Linear(48, 128), nn.GELU(), nn.Linear(128, d))
        self.ft = nn.Sequential(nn.Linear(40, 128), nn.GELU(), nn.Linear(128, d))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
    def forward(self, img, txt):
        u, w = F.normalize(self.fi(img), dim=1), F.normalize(self.ft(txt), dim=1)
        scale = self.logit_scale.exp().clamp(max=100)
        S = scale * u @ w.T
        labels = torch.arange(len(img))
        return (F.cross_entropy(S, labels) + F.cross_entropy(S.T, labels)) / 2, u, w

model = CLIP(); opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.1)
for step in range(1500):
    img, txt, _ = pairs(512)
    loss, _, _ = model(img, txt); opt.zero_grad(); loss.backward(); opt.step()
print("CLIP loss:", round(loss.item(), 3), " learned 1/tau:", round(model.logit_scale.exp().item(), 1))

# Retrieval recall@1 and zero-shot classification with text "prompts" (prototype captions per concept).
with torch.no_grad():
    img, txt, c = pairs(1000)
    _, u, w = model(img, txt)
    r1 = ((u @ w.T).argmax(1) == torch.arange(1000)).float().mean()
    protos = torch.stack([F.normalize(model.ft(torch.cat([(concepts[k] + 0.5 * torch.randn(8, d_lat)).flip(1),
                                                            torch.randn(8, 8)], 1)), dim=1).mean(0) for k in range(K)])
    zs = ((u @ F.normalize(protos, dim=1).T).argmax(1) == c).float().mean()
    print(f"image->text recall@1 {r1:.3f} (pairs of the same concept are indistinguishable), zero-shot accuracy {zs:.3f}")

# Modality gap: distance between the mean image and mean text embedding.
print("modality gap ||mean(u) - mean(w)||:", (u.mean(0) - w.mean(0)).norm().item())

# Sharded loss equals the full loss (simulate 4 devices; each computes its local rows and columns).
def sharded_loss(u, w, scale, P=4):
    N = len(u); n = N // P; total = 0.0
    for r in range(P):
        rows = slice(r * n, (r + 1) * n)
        S_rows = scale * u[rows] @ w.T                         # local images vs all texts
        S_cols = scale * w[rows] @ u.T                         # local texts vs all images
        tgt = torch.arange(r * n, (r + 1) * n)                 # positive is at the global offset
        total = total + F.cross_entropy(S_rows, tgt, reduction="sum") + F.cross_entropy(S_cols, tgt, reduction="sum")
    return total / (2 * N)
with torch.no_grad():
    scale = model.logit_scale.exp()
    full = (F.cross_entropy(scale * u @ w.T, torch.arange(1000)) + F.cross_entropy(scale * w @ u.T, torch.arange(1000))) / 2
    print("full loss", full.item(), " sharded loss", sharded_loss(u, w, scale).item())

# Inverse-variance fusion of two independent noisy estimates.
truth = 3.0; s1, s2 = 1.0, 0.5
e1 = truth + s1 * torch.randn(100000); e2 = truth + s2 * torch.randn(100000)
w1, w2 = 1 / s1 ** 2, 1 / s2 ** 2
fused = (w1 * e1 + w2 * e2) / (w1 + w2)
print("std: sensor1", e1.std().item(), " sensor2", e2.std().item(), " fused", fused.std().item(),
      " theory", (1 / (w1 + w2)) ** 0.5)
```

| Quantity | Result |
| --- | --- |
| loss after 1,500 steps, batch 512 | 3.27 |
| learned $1/\tau$ | 10.3 |
| recall at 1 among 1,000 captions | 0.026 |
| zero-shot accuracy, 20 classes | 1.000 |
| distance between the two mean vectors | 0.044 |
| loss in one piece and in four parts | 3.93892 and 3.93892 |
| standard deviation of the fused estimate, theory | 0.446, 0.447 |

Two results look contradictory: the recall is 2.6 percent, and the classification is perfect. Both are right. The 1,000 captions belong to only 20 concepts, so each image has about 50 equally good captions, and hitting its own is luck, about 1 in 50. For the same reason the loss cannot fall to zero. In a batch of 512, about $512/20=25.6$ captions fit each image, and a model that knows the concept perfectly pays about $\log25.6=3.24$. The loss of 3.27 is thus nearly as good as possible. *Before you call a loss bad, calculate the best loss that the data allow.*

### Executable multimodal checks

These checks belong to the derivations: the derivative for the temperature, the bias of SigLIP, the invariance under a common rotation and under a shift of all texts, the effect of a prompt ensemble, the product of two experts and the fused standard deviation.

```python
# Multimodal derivation checks: temperature gradient, SigLIP bias, invariances, fusion rules.
def multimodal_derivation_checks():
    import numpy as np
    rng = np.random.default_rng(0)
    c = np.array([.6, .2, .1, -.1]); kappa = 10.
    loss = lambda k: -k * c[0] + np.log(np.exp(k * c).sum())
    p = np.exp(kappa * c) / np.exp(kappa * c).sum()
    numeric = (loss(kappa + 1e-6) - loss(kappa - 1e-6)) / 2e-6
    assert np.isclose(numeric, p @ c - c[0]) and numeric < 0
    N = 32768
    b = -np.log(N - 1)
    assert np.isclose(1 / (1 + np.exp(-b)), 1 / N) and -10.5 < b < -10.3
    U = rng.normal(size=(5, 8)); W = rng.normal(size=(5, 8))
    R = np.linalg.qr(rng.normal(size=(8, 8)))[0]
    assert np.allclose(U @ W.T, (U @ R) @ (W @ R).T)
    a = rng.normal(size=8)
    def row_loss(U, W):
        S = U @ W.T; S -= S.max(1, keepdims=True)
        return -np.mean(np.diag(S) - np.log(np.exp(S).sum(1)))
    assert np.isclose(row_loss(U, W), row_loss(U, W + a))        # image-to-text term ignores a text offset
    col = lambda U, W: row_loss(W, U)
    assert not np.isclose(col(U, W), col(U, W + a))              # the other direction does not
    m, d, sigma = 16, 512, 1.
    noise = rng.normal(scale=sigma / np.sqrt(d), size=(2000, m, d))
    single = (noise[:, 0]**2).sum(1).mean(); ens = (noise.mean(1)**2).sum(1).mean()
    assert abs(single / ens - m) < .5
    fused = .8 * .8 / (.8 * .8 + .2 * .2)
    assert np.isclose(fused, .64 / .68)
    s1, s2 = .05, .20
    assert np.isclose(np.sqrt(1 / (1 / s1**2 + 1 / s2**2)), .0485, atol=1e-4)
    print('Multimodal: dlog-loss/dkappa', numeric, 'SigLIP bias', b, 'ensemble variance ratio', single / ens,
          'fused probability', fused)
multimodal_derivation_checks()
```

The invariances hold up to rounding. The gain of the ensemble is a random estimate, 15.96, of a ratio that is exactly 16 under independent template errors.

## Interview questions with model answers

These answers can be spoken in one or two minutes. Say the idea first, then the formula, then a limitation.

**"Write the CLIP loss and explain why it is symmetric."** *(Reported in similar words: ByteDance, PracHub, 2026, and Uber, PracHub, 2026, in our wording.)* Project both encoder outputs into one space and normalize them. Multiply by a learned scale to get an $N\times N$ matrix of scores. Take the cross-entropy over the rows, where the right class of row $i$ is $i$, and over the columns, and average. The rows train "find the caption for this image", the columns "find the image for this caption". Without the second part, one image could be the favourite of all captions, and nothing would punish it. In code: normalize, `S = scale * u @ w.T`, `labels = arange(N)`, two calls of cross-entropy. Store the logarithm of the scale and limit it.

**"How does zero-shot classification work?"** Write one sentence per class and encode it. The vectors of the sentences are the weights of a linear classifier for the normalized image vector. Several templates per class are averaged. New classes need no training. The probabilities depend on the list of classes, and a class name with two meanings gives a bad weight.

**"Dual encoder or cross-encoder for search?"** *(Reported as part of a longer question: Snapchat, PracHub, 2026, in our wording.)* The dual encoder allows vectors to be computed in advance and a fast search, but each item must fit into one vector. The cross-encoder compares word by word with regions, but needs one pass per pair. So the first finds a few hundred candidates and the second sorts them. Late interaction with one vector per token lies in between and costs storage. First measure the recall of the candidates.

**"What can CLIP not do well?"** Who has which property, counting, left and right, and dense tasks. In a random batch, words alone nearly always suffice to find the caption, so the loss hardly rewards more. It also inherits the frequencies and the errors of web captions. Hard negatives, a captioning loss and losses on patches help.

**"How do you handle a missing sensor at deployment?"** Say that it is missing: a learned null token and a flag, never plain zeros. Train with modality dropout, so that every combination has occurred. Keep a branch that works alone. Test with each sensor removed and with each sensor disturbed, which is a different case. Define what the system does if the remaining sensors are not enough.

**"Early versus late fusion?"** Early fusion can combine weak hints, but needs exact calibration and timing, and breaks when an input is missing. Late fusion is modular and robust, but loses objects that are weak everywhere, and adding scores cannot solve tasks like XOR. Intermediate fusion in a common map or by attention is the usual compromise. I would build the single-sensor models first, because they are the baseline and the fallback.

**"What if two captions in a batch fit the same image?"** *(Reported as a follow-up: ByteDance, PracHub, 2026, in our wording.)* The loss punishes one of the two right answers. If the model gives both the same score and all others nothing, each gets the probability one half and the loss is $\log2$, not zero. Remove copies, avoid them within a batch, or give the target probability to both. With the sigmoid loss, mark both pairs as positive.

**"How do you train a LLaVA-style model?"** Take a trained vision encoder, a small network as connector and a trained language model. First train the connector alone on captions. Then train on instructions about images, with the language model unfrozen or with low-rank additions. The loss counts only the tokens of the answer. Report a run without images as a baseline.

**"Your multimodal model beats the text model by one point. Is the image used?"** Perhaps not. I compare question by question, with the right image, with no image and with a wrong image. I count gains and losses and use McNemar's test. I look at the questions that need the image, and at pairs of images with different answers. One point can also come from more parameters or another seed.

**"Two sensors disagree strongly. What do you do?"** Do not average. Compare the difference with its expected standard deviation $\sqrt{v_1+v_2}$. Beyond three of them, assume a fault. Then use a third source, a prediction or the known weaknesses of the sensors to decide which one to drop. Check time stamps and calibration before blaming the sensor.

## Hard interview questions with worked answers

The questions go from the details of contrastive training to vision-language models, and for robotics and driving to the fusion of sensors with different noise and timing.

**Q1 (math). "Two sensors measure the same quantity with independent Gaussian errors of variances $\sigma_1^2$ and $\sigma_2^2$. What is the best linear fusion, and what is its variance?"** An unbiased combination is $wz_1+(1-w)z_2$ with the variance $w^2\sigma_1^2+(1-w)^2\sigma_2^2$. The derivative is zero at $w=\sigma_2^2/(\sigma_1^2+\sigma_2^2)$, so the weights are proportional to the inverse variances. The fused variance is $\sigma_1^2\sigma_2^2/(\sigma_1^2+\sigma_2^2)$. In other words, the precisions $1/\sigma^2$ add. The result is better than the better sensor, as long as both variances are finite. With standard deviations of 1 m and 2 m the weights are 0.8 and 0.2 and the fused standard deviation is 0.89 m. It is also the update of a Kalman filter in one dimension, and the posterior mean of a Gaussian with a Gaussian prior. Two limits belong to the answer. With correlated errors the true gain is different and the claimed variance is wrong; if the correlation is unknown, use covariance intersection. And one gross error, such as a reflection, ruins the average. So add a gate or an error model with heavy tails.

**Q2 (depth). "CLIP's temperature is learned. Why, and why is it clipped?"** The scores are $\kappa\thinspace u^\top v$ with vectors of length one, so they lie between $-\kappa$ and $\kappa$. The scale decides how sharp the softmax can become. With $\kappa=1$ and 32,768 candidates, even a perfect separation, 1 for the match and −1 for all others, leaves the loss at $\log(1+32767e^{-2})=8.4$. So the scale must grow, but at the start a large scale would make random mistakes very expensive. Learning it solves both. The slope is the expected similarity under the softmax minus the similarity of the match, so the scale rises as long as the ranking earns it. CLIP starts at $1/0.07$ and limits the scale to 100, because the authors found this necessary for a stable training. The final value is this limit. SigLIP learns a scale and a bias, since its yes-or-no loss also needs the right base rate.

**Q3 (depth). "What is the modality gap in contrastive vision-language models?"** Images and texts lie in two separate regions of the sphere (Liang et al., 2022). An image is typically closer to other images than to its own caption. Two networks with random weights map their inputs into two different narrow cones, so the gap is there from the start. The loss hardly acts against it: a shift of all texts by a vector $a$ adds the same number to each row, and the columns notice it only if $u_i^\top a$ varies between the images. In the extreme case of opposite third coordinates, the loss is exactly the same with and without the gap. The consequences: a search over a mixed collection returns only one modality, a text vector cannot replace an image vector, and a fixed threshold for the cosine means different things for different pairs of modalities. Removing the mean of each modality sometimes helps. In our experiment it raised the mixed recall only from 0.02 to 0.19. Recent papers report that closing the gap can also harm search, so test it on the task.

**Q4 (math). "How many visual tokens does a LLaVA-style model feed into the language model, and what does that imply?"** With patches of 14 pixels and images of 336 by 336 pixels there are $24^2=576$. A connector maps each into the space of the language model. That is several times the length of a normal question. With 32 layers, 8 key-value heads of 128 numbers and two bytes, the cache for one image needs 72 MiB. Doubling the side gives 2,304 tokens and 288 MiB. The attention work grows with the square of the total length. This is why Flamingo reduces any image to 64 vectors, BLIP-2 to 32, and others merge 2 by 2 neighbours. The price is detail. Small text and exact positions suffer first. In our miniature the narrow connector even *produced* hallucinations, because the model fell back on the prior.

**Q5 (depth). "In a multimodal classifier, one modality dominates and the others are ignored. Why, and how do you fix it?"** First check that it is true and that it is harmful. Compare with single-modality models, probe each encoder alone, and test with each input removed. Then the mechanism: every example's gradient carries the factor $\sigma(-y\ell)$. When the easy modality has made the margin large, the factor is small for all encoders, and the slower one learns little (Wu et al., 2022, call this greedy learning; Huang et al., 2022, modality competition). Remedies are modality dropout, an extra loss per encoder, slowing the leading encoder, or training the encoders separately first. But check also for overfitting. In our experiment with noisy half digits the weak encoder was as good as when trained alone, and the fused model was still worse than the strong half. There the right answer is to use less of the weak input.

**Q6 (depth). "Your camera–lidar fusion model degrades on one vehicle in the fleet but not on others. What do you suspect?"** The model is the same, so I suspect calibration and timing of this vehicle. I project its laser points into its images and look at the edges. The pattern tells the cause. A rotation error of $0.5^\circ$ moves the points by the same number of pixels at all distances, $F\varepsilon=8.7$ pixels for $F=1000$, which is 0.44 m at a depth of 50 m. A shift between the sensors is visible only for near objects. A delay appears only during motion: at 20 m/s and 50 ms it is 1 m, and it grows with the speed. For the delay I correlate the turning rate of the gyroscope with the motion in the image. I also remember that a rotating laser and a rolling-shutter camera measure different parts at different times. Then I compare calibration files, firmware and time source with a healthy vehicle, and ask whether something was repaired. The repair is a new calibration. Training with disturbed calibrations makes the model more tolerant. A monitor for the edge agreement and for the filter's innovations (Chapter 48) finds the next case earlier.

**Q7 (depth). "Explain lift-splat-shoot style camera-to-BEV fusion and its main error source."** For each pixel the network predicts probabilities for a set of distances. The pixel's feature is placed on its ray at each distance, multiplied by the probability. All features that fall into the same ground cell are added. The result is a map that can be joined with a map from the laser. The main error is the distance, which one image determines only through learned cues. At 30 m, ten percent too much puts the feature 3 m further along the ray, into an empty cell. If the probabilities are spread out, the object is smeared along the ray. BEVDepth trains the distances with laser data. Further limits are the size of the cells, the loss of height, and hidden areas, which the method fills with whatever the network believes.

**Q8 (stats). "How do you evaluate cross-modal retrieval, and what is hubness?"** Recall at 1, 5 and 10 in both directions, with the size of the collection and the rule for several correct captions. Add the candidate recall if a reranker follows, and results by category, since the mean hides rare concepts. A hub is an item that is close to very many queries. Count how often each item is ranked first: in our artificial data the top one percent of the captions took 10 percent of all first places. Remedies divide by the average attraction of an item, estimated on *old* queries. With a query bank the recall at 1 rose from 0.49 to 0.73. Normalizing with the whole test set would use information that a real system does not have. Test also with reworded queries.

```python
# Checks for the interview answers of this section.
import numpy as np, torch
rng = np.random.default_rng(0)

# Q1: inverse-variance fusion.
s1, s2 = 1.0, 2.0; w = s2 ** 2 / (s1 ** 2 + s2 ** 2)
z1 = rng.normal(0, s1, 1_000_000); z2 = rng.normal(0, s2, 1_000_000); fused = w * z1 + (1 - w) * z2
print("Q1 weight on sensor 1:", w, " fused sd: empirical", round(fused.std(), 4), " theory", round(np.sqrt(s1 ** 2 * s2 ** 2 / (s1 ** 2 + s2 ** 2)), 4))
for wt in (0.5, 0.9):
    print(f"Q1 weight {wt}: sd {np.std(wt * z1 + (1 - wt) * z2):.4f}")

# Q2: symmetric CLIP loss with a scale clipped at 100.
torch.manual_seed(0); B, d = 8, 32; u = torch.nn.functional.normalize(torch.randn(B, d), dim=-1); v = torch.nn.functional.normalize(u + 0.3 * torch.randn(B, d), dim=-1)
for scale in (1 / 0.07, 100.0):
    logits = scale * u @ v.T; lab = torch.arange(B)
    loss = (torch.nn.functional.cross_entropy(logits, lab) + torch.nn.functional.cross_entropy(logits.T, lab)) / 2
    print(f"Q2 logit scale {scale:.1f}: symmetric loss {loss.item():.4f}")

# Q4: visual tokens.
print("Q4 tokens at 336 px with patch 14:", (336 // 14) ** 2)

# Q6: image displacement from a 0.5 degree extrinsic error at 50 m, and motion in 50 ms at 20 m/s.
print("Q6 lateral error at 50 m:", round(50 * np.tan(np.radians(0.5)), 3), "m;  motion:", 20 * 0.05, "m")
```

**Q9 (math). "What does a CLIP model's similarity estimate, and how do the softmax and sigmoid losses differ in that respect?"** Both estimate the pointwise mutual information $\log\frac{p(x,y)}{p(x)p(y)}$ of the training data. The row softmax is unchanged by a constant per row, so one direction fixes the score only up to a function of the query. Compare scores within a query and not across queries. The sigmoid loss classifies single pairs with one match per $N-1$ non-matches. Its optimum is the PMI minus $\log(N-1)$, without freedom. So its scores can be compared across queries, and the bias depends on the batch. Three reservations: real encoders have limited rank and cannot represent every table of PMI values. The scale is limited. And it is the PMI of the *training* data, which filtering and balancing change.

**Q10 (math). "With linear encoders, what does contrastive learning on paired data compute?"** For the spectral loss, canonical correlation analysis. Only $M=W^\top V$ enters. The loss is $-2\thinspace\mathrm{tr}(M^\top\Sigma_{xy})+\mathrm{tr}(M\Sigma_{yy}M^\top\Sigma_{xx})$. After whitening both sides it is $\Vert\tilde M-C\Vert_F^2$ plus a constant, where $C=\Sigma_{xx}^{-1/2}\Sigma_{xy}\Sigma_{yy}^{-1/2}$. With $k$ outputs, the best $\tilde M$ keeps the $k$ largest singular values of $C$, the canonical correlations. So the encoders keep what is correlated across the modalities, and ignore directions with large variance in only one. In the laboratory three numbers explain 98 percent of the shared and under one percent of the private content; principal components give 36 and 96. For CLIP's softmax loss this is an approximation and not a theorem.

**Q11 (depth). "Your audio–video classifier ignores audio. Explain the mechanism and give two fixes, with their trade-offs."** If video separates the training data quickly, the weights $\sigma(-y\ell)$ of all examples become small, and audio gets hardly any gradient. For separable data its weights still grow, but only about like the logarithm of the steps. In the laboratory the audio-like branch reached 29 percent of the length it has when trained alone. Fix one is modality dropout on video. The examples without video train the audio branch fully. The cost is that the fused model sees fewer complete examples, and that the dropout rate must be tuned. Fix two is an extra audio-only loss. It is simple, but it also pushes audio to learn things that video already provides. A third way is to train separately and fuse later, which loses synergy such as the match between lips and sound. Judge by the test with corrupted video and by the complete input, and compare with the best single model.

**Q12 (math). "Two perception modules on the same camera each output a pedestrian position with covariance $P$. How should you fuse them?"** Not by adding precisions. This would claim $P/2$, although both saw the same pixels. If held-out data give a symmetric cross-covariance $P_{12}$, the best rule is $\hat x_1+K(\hat x_2-\hat x_1)$ with $K=(P-P_{12})(2P-2P_{12})^{-1}=\frac12I$, the plain average. Its covariance is $\frac12(P+P_{12})$. With a correlation of 0.6 this is $0.8P$, a small gain. If the two errors are identical, $P_{12}=P$, the difference is always zero, the inverse does not exist, and the average has the covariance $P$. If the correlation is unknown, covariance intersection gives $(\omega P^{-1}+(1-\omega)P^{-1})^{-1}=P$ for every $\omega$: use the average, but claim no gain. Check the claim with the normalized squared error on real data. A second camera at another place would help more than a second network.

```python
# Checks for Q9-Q12.
import numpy as np
P = np.diag([1.0, 2.0]); P12 = 0.6 * P                                   # equal covariances, correlation 0.6
K = (P - P12) @ np.linalg.inv(2 * P - 2 * P12)
print("Q12 gain", np.round(np.diag(K), 3), " fused covariance", np.round(np.diag(P - K @ (P - P12).T), 3), " = (P + P12)/2:", np.round(np.diag((P + P12) / 2), 3))
print("Q9 sigmoid-loss bias at the optimum for batch sizes 256 and 32768:", [round(-np.log(N - 1), 3) for N in (256, 32768)])
```

**Q13 (math). "A caption model and a contrastive model are trained on the same pairs. Which one is forced to learn the colour of the kayak?"** Let the caption be "a red kayak". The captioner pays $-\log p(\text{red}\mid x,\text{"a"})$ for this word, so it gains from seeing the colour. The contrastive model pays only if the colour is needed to tell this caption from the others. If one kayak in a thousand images appears and the batch has 256, another kayak is present with the probability $1-0.999^{255}=0.23$, and only if it has another colour does "red" help. With a batch of 32,768 there are about 33 kayaks, and the colour matters in nearly every batch. So a large batch or hard negatives give the contrastive model a reason to learn details. The captioner has its own shortcut. For words that follow from the earlier words, it needs no image.

**Q14 (depth). "Your VLM scores 78 percent on a hallucination test. The new version scores 81. Is it better?"** I ask what is behind the two numbers. On a balanced yes-or-no test, I look at the share of yes answers and at the errors on absent objects. In our example a model that says yes too often had the better F1 score and invented objects twice as often. Then the size of the difference. With 500 questions, a share of 0.8 has the standard error $\sqrt{0.8\cdot0.2/500}=1.8$ points, so I compare question by question with McNemar's test. I check the labels, since a re-annotation of POPE changed the ranking of models. And I test free descriptions, because yes-or-no questions measure another behaviour, together with the number of *correct* objects mentioned, so that silence is not rewarded.

**Q15 (math). "Prove that a late-fusion model that adds per-modality scores cannot solve XOR, and name the smallest change that fixes it."** With $\ell=f(x_1)+g(x_2)$ and the sign as the decision, XOR demands $f(0)+g(1)>0$, $f(1)+g(0)>0$, $f(0)+g(0)<0$ and $f(1)+g(1)<0$. The sum of the first two is $f(0)+f(1)+g(0)+g(1)>0$. The sum of the last two is the same expression and negative. This is a contradiction, whatever $f$ and $g$ are, even very deep networks. The smallest change is one product term. With inputs $\pm1$ the score $-x_1x_2$ solves the task. A hidden layer on the joined features or cross-attention can form such a product. In practice: if a task needs "this word refers to that region", adding the scores of a text model and an image model cannot work.

**Q16 (depth). "Design the contrastive training so that a mixed collection of images and texts can be searched."** *(Extends the reported Snapchat question.)* The usual loss never compares an image with an image, so it does not say how such a cosine relates to an image–text cosine. I would include what the product needs in the batch: rows whose candidates are images *and* texts, with several positives. The added pairs within a modality also act on the gap, as Mager et al. (2026) report for their variant. Alternatively, keep the model, use two indexes, one per modality, and merge the ranks instead of the scores. For merging, map each score to its rank or to a calibrated probability of relevance, learned from judged examples. I would measure recall on the mixed collection and the share of each modality in the results. A single number for image-to-text search would not show the problem.

**Q17 (math). "The laser reads 10 m, the camera 12 m, and yesterday's fused estimate was already sent to both modules. What is wrong with fusing them today?"** The errors are no longer independent, because both contain yesterday's estimate. Suppose the prior had the variance 2, the laser 1 and the camera 4 as pure measurements. Each module reports a posterior: the laser module the precision $1+\frac12=1.5$, the camera module $\frac14+\frac12=0.75$. Adding both gives 2.25. The right precision is $1+\frac14+\frac12=1.75$. The prior was counted twice, and the claimed variance is 0.44 instead of 0.57. The remedy is to subtract the shared prior once, $1.5+0.75-0.5=1.75$, just as $p(y)$ is divided out in the product of experts. If nobody knows what was shared, covariance intersection is safe and claims at best the variance $1/1.5=0.67$.

**Q18 (depth). "You add touch to a robot policy that uses vision and language. The success rate does not change. What next?"** First ask when touch could help: only during contact, and mainly when vision is blocked. So I measure success by phases and on tasks such as insertion in the dark. Then I test whether the policy uses touch at all, by exchanging the touch signal between episodes. If nothing changes, the pretrained visual path probably dominates: it is strong from the start, and there are few demonstrations. Options are dropping vision in a part of the training, a separate small module for touch, or an extra goal, such as predicting the next touch signal. I also check the timing. Touch changes within milliseconds, and a policy that decides twice per second reacts too late, however good its features are. Published results of 2026 differ on whether special touch training is needed, so I would run the simple version first.

**Q19 (math). "Sound is aligned with images at cosine 0.8 and text with images at 0.7. What can you say about sound and text?"** The angles are $36.9^\circ$ and $45.6^\circ$. By the triangle inequality on the sphere the angle between sound and text lies between $8.7^\circ$ and $82.5^\circ$, so the cosine lies between 0.13 and 0.99. With the formula: $0.8\cdot0.7\mp0.6\cdot0.714=0.56\mp0.43$. Where it lies depends on whether the two deviations from the image go in the same direction. If they are random in many dimensions, they are nearly perpendicular, and the cosine is close to the product 0.56. The hub works, but it weakens. And what matters for search is not the value but the order against wrong pairs, so I would measure recall on real sound–text pairs.

**Q20 (depth). "How would you train perception on a laser and a camera when only 2 percent of the data have both working at night?"** The mean loss will ignore these cases. I would report night as its own slice and set the target there. For training I use modality dropout, so that each branch learns to work alone: the laser branch does not care about darkness. I raise the share of night data in the batches and note that this changes the calibration of the confidences. Artificial darkening adds examples, but its noise differs from real night images, so I test on real ones only. The fusion should receive a signal of reliability, for instance the brightness or a predicted variance. For the decision to ship I need enough night cases in the test. With 50 independent night scenes and an error rate of 10 percent, the standard error is $\sqrt{0.09/50}=4.2$ points, too large to see a small improvement.

## Exercises

Try each exercise on paper before you read the solution. Exercises 26.1 to 26.8 belong to the central results. The further ones begin with short calculations and become harder.

### Core exercises

**Exercise 26.1.** With a global batch of 32,768 and 64 devices, how large is each device's block of the similarity matrix, and how much memory does it take in fp32?

*Solution.* Each device has $32768/64=512$ images. Its block has $512\cdot32768=16.8$ million entries, 64 MiB with four bytes each. A second block is needed for its texts against all images, so about 128 MiB, plus the intermediate values of the softmax.

**Exercise 26.2.** Show that dividing all logits by a positive temperature does not change zero-shot predictions but changes their probabilities.

*Solution.* If $s_k>s_j$, then $s_k/\tau>s_j/\tau$ for $\tau>0$, so the largest score stays the largest. The ratio of two probabilities is $e^{(s_k-s_j)/\tau}$. It grows when $\tau$ falls. For the scores 0.9 and 0.8 the ratio is 1.1 at $\tau=1$ and 22,026 at $\tau=0.01$. So the temperature decides how confident the model sounds, not which class it names.

**Exercise 26.3.** Two sensors estimate a distance with independent Gaussian errors of standard deviation 1.0 m and 0.5 m. What are the optimal weights and the fused standard deviation?

*Solution.* The precisions are 1 and 4, so the weights are 0.2 and 0.8. The fused precision is 5, the variance 0.2, and the standard deviation $\sqrt{0.2}=0.447$ m. A frequent mistake is to weight by the inverse standard deviations. This gives $1/3$ and $2/3$ and the variance $\frac19+\frac49\cdot\frac14=0.222$, a little worse.

**Exercise 26.4.** A VQA model scores 70% while a question-only model scores 66%. What does this tell you, and what would you do?

*Solution.* Most answers of this benchmark can be guessed from the question. Only four points are evidence for seeing, and it is not certain that they are more than chance. Report both numbers. Look at the questions that the blind model gets wrong. Use pairs of images with different answers to the same question, where a blind model cannot get both right.

**Exercise 26.5.** Derive the optimal logit of the sigmoid image–text loss for a pair $(x,y)$ when each anchor sees one positive and $N-1$ negatives drawn independently from the marginals.

*Solution.* The pair appears as a match with the weight $a=p(x,y)$ and as a non-match with $n=(N-1)p(x)p(y)$. Its expected loss is $a\log(1+e^{-\ell})+n\log(1+e^\ell)$, with the derivative $-a\sigma(-\ell)+n\sigma(\ell)$. It is zero for $\sigma(\ell)/\sigma(-\ell)=e^\ell=a/n$. So $\ell^\ast=\log\frac{p(x,y)}{p(x)p(y)}-\log(N-1)$. The second derivative $(a+n)\sigma(\ell)\sigma(-\ell)$ is positive, so this is a minimum.

**Exercise 26.6.** Show that the minimiser of $\Vert\tilde M-C\Vert_F^2$ over matrices of rank at most $k$ is the truncated SVD of $C$, and conclude that the spectral contrastive loss with linear encoders is solved by CCA.

*Solution.* Expand $\Vert\tilde M-C\Vert_F^2=\Vert\tilde M\Vert_F^2-2\thinspace\mathrm{tr}(\tilde M^\top C)+\Vert C\Vert_F^2$. Let $\tilde M$ have the singular values $m_1\ge\dots\ge m_k$ and $C$ the values $\sigma_1\ge\sigma_2\ge\dots$. Von Neumann's trace inequality says $\mathrm{tr}(\tilde M^\top C)\le\sum_im_i\sigma_i$, with equality if both have the same singular vectors. So the loss is at least $\sum_{i\le k}(m_i-\sigma_i)^2+\sum_{i>k}\sigma_i^2$. The minimum is reached for $m_i=\sigma_i$, which is the truncated SVD. In the text the spectral loss was written as $\Vert\tilde M-C\Vert_F^2$ plus a constant, with $C$ the whitened cross-covariance. Its singular values are the canonical correlations. Mapped back by $\Sigma_{xx}^{-1/2}$ and $\Sigma_{yy}^{-1/2}$, its singular vectors are the canonical directions.

**Exercise 26.7.** Compute the partial information decomposition (with $I_{\min}$) for $Y=X_1\wedge X_2$ (logical AND) with independent uniform bits, and say whether contrastive alignment of $X_1$ and $X_2$ would help predict $Y$.

*Solution.* $Y$ is 1 with probability $\frac14$. So $I(X_1,X_2;Y)=H(Y)=0.811$ bits. For $y=1$ the input must be 1, and $p(y=1\mid x_i=1)=\frac12$. The specific information is $\log_2(0.5/0.25)=1$ bit. For $y=0$ we have $p(x_i=0\mid y=0)=\frac23$ and $p(y=0\mid x_i=0)=1$, further $p(x_i=1\mid y=0)=\frac13$ and $p(y=0\mid x_i=1)=\frac12$. This gives $\frac23\log_2\frac43+\frac13\log_2\frac23=0.082$ bits. Both inputs are equal, so $R=\frac14\cdot1+\frac34\cdot0.082=0.311$ and $U_1=U_2=0$. The synergy is $0.811-0.311=0.5$ bits. The two inputs are independent, $I(X_1;X_2)=0$, so aligning them finds nothing. This shows also that "redundant" information about $Y$ can exist between independent inputs. Half a bit needs a model that combines both.

**Exercise 26.8.** Prove that covariance intersection with $\omega=1$ or $\omega=0$ is consistent, and explain why minimising the trace over $\omega$ never gives a larger claimed covariance than the better of the two inputs.

*Solution.* For $\omega=1$ the result is $\hat x_1$ with the covariance $P_1$, which is right by assumption. The same holds for $\omega=0$ and $P_2$. The minimum of the trace over the whole interval is at most its value at either end, so it is at most the smaller of $\mathrm{tr}\thinspace P_1$ and $\mathrm{tr}\thinspace P_2$. For the values in between, the proof in the text applies. "Larger" refers here to the trace. The matrix itself need not be smaller than $P_1$ in every direction.

### Short calculations

**Exercise 26.9.** Three images have the cosines $(0.9,0.2)$, $(0.4,0.3)$ and $(0.1,0.8)$ with the classes "cat" and "dog". Which classes are predicted, and which prediction is the least certain at $\kappa=10$?

*Solution.* Cat, cat, dog. The differences are 0.7, 0.1 and 0.7. At $\kappa=10$ the probability of the winner is $\sigma(10\cdot0.7)=0.999$ for the first and the third and $\sigma(1)=0.731$ for the second. The second is the least certain.

**Exercise 26.10.** What is the loss of the symmetric loss at the start if all cosines are about equal and $N=1{,}024$? What does it mean if it is still there after 1,000 steps?

*Solution.* $\log1024=6.93$. If it stays, the model has not learned to match at all. Check whether images and texts are still paired in the batch, whether the learning rate is reasonable, whether the embeddings have collapsed to one point, and whether the gradient reaches both encoders.

**Exercise 26.11.** A batch has 8 pairs on 2 devices. Which column is the match of local row 3 on device 1, and what does a program optimize that uses column 3?

*Solution.* $1\cdot4+3=7$. With column 3 the images of device 1 are pulled to texts of device 0. Half of all targets are wrong. The loss can still fall a little, so only a comparison with one process shows the error.

**Exercise 26.12.** A class has 7 templates with independent errors of the squared length 0.14 each, and a shared error of the squared length 0.05. How large is the expected squared error of the averaged vector before normalization? With 1,000 templates?

*Solution.* $0.05+0.14/7=0.07$, if the shared error is uncorrelated with the others. With 1,000 templates it is $0.05014$. The first seven templates remove $0.12$, all further ones together at most $0.02$.

**Exercise 26.13.** An image of $1{,}008\times672$ pixels is encoded with patches of 14 pixels. How many visual tokens are there, and how many after merging $2\times2$? With a language model that needs 128 KiB of cache per token, what does the image cost?

*Solution.* $72\cdot48=3{,}456$ patches, 864 after merging. The cache is 432 MiB without and 108 MiB with merging.

**Exercise 26.14.** For 200 images, a model's captions mention 1,000 objects, of which 120 are absent, in 70 captions. What are the two CHAIR values? A new model mentions 500 objects, 45 of them absent. Is it better?

*Solution.* Per mention $120/1000=12$ percent, per caption $70/200=35$ percent. The new model has 9 percent per mention, but it mentions only 455 correct objects instead of 880. It is more careful and says much less. Whether this is better depends on the use. Report both.

**Exercise 26.15.** A camera looks at an object at 40 m. The focal length is 1,200 pixels. How many pixels and how many metres is the error for a rotation error of 0.2 degrees? For a delay of 30 ms while the object crosses at 10 m/s?

*Solution.* 0.2 degrees are 0.00349 radians. In the image $1200\cdot0.00349=4.2$ pixels, at the object $40\cdot0.00349=0.14$ m. The delay gives $10\cdot0.03=0.3$ m, in the image $1200\cdot0.3/40=9$ pixels.

**Exercise 26.16.** At 219 ms a controller needs a joint angle at the time of the last image, 200 ms. Samples are 30.0 degrees at 195 ms and 31.2 degrees at 207 ms. The second arrived at 221 ms. What do you use?

*Solution.* Afterwards one could interpolate $30.0+\frac5{12}\cdot1.2=30.5$ degrees. But at 219 ms the second sample had not arrived. The controller can use 30.0 degrees, 5 ms old, or extend an earlier trend. Training examples must be built with the same rule, otherwise they contain values from the future.

**Exercise 26.17.** Three independent sensors have the variances 1, 2 and 4. Find the weights and the fused variance. Which sensor can be removed with the least damage?

*Solution.* The precisions are 1, 0.5 and 0.25 with the sum 1.75. The weights are 0.571, 0.286 and 0.143, and the variance is 0.571. Without the third sensor it is $1/1.5=0.667$, without the second 0.8, without the first 1.33. So the third.

**Exercise 26.18.** Two experts give 0.9 and 0.6 for class 1. The prior is 0.5. What does the product of experts give? What if the prior is 0.75 and both experts already include it?

*Solution.* $0.54/(0.54+0.1\cdot0.4)=0.931$. With the prior 0.75: $\frac{0.54}{0.75}=0.72$ against $\frac{0.04}{0.25}=0.16$, so $0.72/0.88=0.818$. The second expert's 0.6 is *below* the prior and is therefore evidence against class 1.

### Medium exercises

**Exercise 26.19.** Show that adding one constant to a whole row changes the column loss in general, and give a case in which it does not.

*Solution.* In column $j$ the entry of row $i$ is multiplied by $e^c$ and the others are not, so its softmax changes. If every row gets the *same* constant, all entries of a column are multiplied by the same factor, and nothing changes. This is the case of the modality gap in a direction in which the images do not vary.

**Exercise 26.20.** For two classes, the prompt vectors are $w_1=(1,0)$ and $w_2=(0.6,0.8)$. For which directions of $u$ is class 1 predicted? A bias of $+0.1$ is added to the score of class 2 in the cosine scale. How does the boundary move?

*Solution.* Class 1 wins if $u^\top(w_1-w_2)>0$, that is $0.4u_x-0.8u_y>0$. The boundary is at $u_y=u_x/2$, the angle 26.6 degrees, half of the 53.1 degrees between the two vectors. With the bias the condition is $0.4\cos\theta-0.8\sin\theta>0.1$. Since $0.4\cos\theta-0.8\sin\theta=0.894\cos(\theta+63.4^\circ)$, the boundary is at $\theta=\arccos(0.112)-63.4^\circ=20.2^\circ$. Class 2 gains about six degrees.

**Exercise 26.21.** Two-dimensional $x$ and one-dimensional $y$ have $`\Sigma_{xx}=\begin{bmatrix}2&1\cr1&2\end{bmatrix}`$, $\Sigma_{yy}=1$ and $\Sigma_{xy}=(0.9,0)^\top$. Find the canonical correlation and direction.

*Solution.* The equation is $\Sigma_{xy}\Sigma_{xy}^\top a=\rho^2\Sigma_{xx}a$. The left side always points along $\Sigma_{xy}$, so $a\propto\Sigma_{xx}^{-1}\Sigma_{xy}$. The inverse is $\frac13$ times the matrix with 2 on the diagonal and −1 beside it. So $a\propto(2,-1)$, and $\rho^2=\Sigma_{xy}^\top\Sigma_{xx}^{-1}\Sigma_{xy}=0.81\cdot\frac23=0.54$, $\rho=0.735$. The second coordinate of $x$ is uncorrelated with $y$, but it gets a weight: it removes noise that it shares with the first. With a one-dimensional $y$, CCA is linear regression.

**Exercise 26.22.** Every caption of a dataset is replaced with probability 0.2 by a random other caption. How does the PMI of the pairs change, and what does this do to rare concepts?

*Solution.* The new joint distribution is $0.8\thinspace p(x,y)+0.2\thinspace p(x)p(y)$. The ratio $r=p(x,y)/(p(x)p(y))$ becomes $0.8r+0.2$. A ratio of 1,000 becomes 800.2, nearly the same logarithm. A ratio of 0, an impossible pair, becomes 0.2, so the score falls only to $\log0.2=-1.6$ instead of $-\infty$. So random noise mostly weakens the certainty about what does *not* fit. The number of correct examples falls by 20 percent for each concept, which hurts rare concepts most.

**Exercise 26.23.** A connector turns 576 patches into 64 queries by cross-attention. Is information necessarily lost? Compare the counts of numbers for $d_v=1024$ and $d=4096$.

*Solution.* The patches have $576\cdot1024=589{,}824$ numbers, the 64 outputs have $64\cdot4096=262{,}144$. Fewer numbers do not prove a loss, since patches are strongly correlated. But the queries are the same for all images and all questions. They must decide what to keep before the question is known. So details that few training questions asked for are at risk.

**Exercise 26.24.** With two modalities, each is dropped independently with the probability $p$, and examples without any input are drawn again. What share of the training examples contains both, and how large is it for $p=0.5$?

*Solution.* Both are present with $(1-p)^2$, and at least one with $1-p^2$. The share is $\frac{(1-p)^2}{1-p^2}=\frac{1-p}{1+p}$. For $p=0.5$ it is $\frac13$. Only a third of the examples can then teach how to combine the inputs, so a smaller $p$ is better if synergy matters.

**Exercise 26.25.** Derive the condition under which the plain average of two *correlated* estimates is worse than the better one alone.

*Solution.* The average has the variance $\frac14(v_1+v_2+2c)$. It is larger than $v_1$ if $v_2+2c>3v_1$. For the wall, $4+2c>3$ always holds for $c\ge0$: the average has $1.25$ even without correlation. With equal variances $v$ the condition is $c>v$, which is impossible, so the average never hurts there.

**Exercise 26.26.** A detector fuses camera and laser. On clean data it has the accuracy 0.90, without the camera 0.85, and without the laser 0.10. The camera model alone reaches 0.70. What do you conclude?

*Solution.* The fused model depends almost completely on the laser. The camera branch alone could reach 0.70, so its information is available but not used when the laser is missing. If the laser fails, the system collapses, although a usable fallback exists. Use modality dropout, or keep the camera model as a second path. The value 0.85 without the camera does not say that the camera is worth only five points.

### Hard exercises

**Exercise 26.27.** Show that for vectors of length one with a common third coordinate $h$ for images and $-h$ for texts, the image–text softmax equals that of a model without a gap, but with a changed temperature. What does the cap on $\kappa$ then do to a large gap?

*Solution.* Write $u=(\sqrt{1-h^2}\thinspace\bar u,h)$ and $w=(\sqrt{1-h^2}\thinspace\bar w,-h)$ with $\bar u,\bar w$ on the unit circle. Then $\kappa u^\top w=\kappa(1-h^2)\thinspace\bar u^\top\bar w-\kappa h^2$. The last term is constant and cancels in every softmax. So the model behaves like one without a gap at the scale $\kappa(1-h^2)$. As long as $\kappa$ can grow, the loss does not notice $h$. If $\kappa$ is limited to 100 and the best effective scale is above $100(1-h^2)$, the loss prefers a smaller $h$. So the cap exerts a weak force against the gap, but only at the end of the range.

**Exercise 26.28.** For the sigmoid loss with $N$ equal logits $\ell_+$ on the diagonal and $\ell_-$ elsewhere, find the best $\ell_+$ and $\ell_-$ if the $N$ embeddings can be arranged freely, and explain what the bias is needed for.

*Solution.* The loss per image is $\log(1+e^{-\ell_+})+(N-1)\log(1+e^{\ell_-})$. It falls with $\ell_+$ and rises with $\ell_-$, so one wants $\ell_+$ large and $\ell_-$ very negative. With $\ell=\kappa c+b$ and matched cosines $c_+=1$, the mean cosine of the non-matches is at least $-1/(N-1)$: from $\Vert\sum_iu_i\Vert^2\ge0$ we get $N+N(N-1)c_-\ge0$. For large $N$ this is nearly 0, so without a bias $\ell_-$ cannot be made negative, and each non-match costs $\log2$. The bias shifts both. For example $\kappa=20$ and $b=-10$ give $\ell_+=10$ and $\ell_-\approx-10$.

**Exercise 26.29.** Images come from two groups of equal size. In group 1 the caption always names the object. In group 2 it is a phrase without relation to the image. A filter keeps the pairs with the highest CLIP score. Its scores are normal with standard deviation 1 and the mean 1.5 in group 1 and 0 in group 2. The threshold is 1. What share of the kept pairs is good? What is lost?

*Solution.* Group 1 passes with $1-\Phi(-0.5)=0.691$, group 2 with $1-\Phi(1)=0.159$. The share of good pairs rises from 50 to $0.691/0.850=81$ percent. But 31 percent of the good pairs are thrown away, and not at random: they are those that the old CLIP scores badly, for example unusual objects and other languages. So the next model inherits the blind spots of the filter.

**Exercise 26.30.** Prove that the best linear unbiased weights for $K$ sensors with the error covariance matrix $\Sigma$ are $w=\Sigma^{-1}\mathbf1/(\mathbf1^\top\Sigma^{-1}\mathbf1)$, and check the formula for two correlated sensors.

*Solution.* Minimize $w^\top\Sigma w$ subject to $w^\top\mathbf1=1$, where $\mathbf1$ is the vector of ones. The Lagrange condition is $2\Sigma w=\lambda\mathbf1$, so $w\propto\Sigma^{-1}\mathbf1$, and the constraint gives the denominator. Since $\Sigma$ is positive definite, this is the minimum. The variance is $1/(\mathbf1^\top\Sigma^{-1}\mathbf1)$. For two sensors $`\Sigma^{-1}\propto\begin{bmatrix}v_2&-c\cr-c&v_1\end{bmatrix}`$, so $w\propto(v_2-c,v_1-c)$. The sum is $v_1+v_2-2c$, as in the text.

**Exercise 26.31.** In one dimension two estimates have the variances 1 and 4 and an unknown correlation. What does covariance intersection give? Is there a consistent rule that claims less than 1?

*Solution.* $1/P_{\text{CI}}=\omega+\frac{1-\omega}4$ is largest at $\omega=1$. So it returns sensor 1 with the variance 1. A linear rule with the weight $w$ has the variance $w^2+4(1-w)^2+4\rho w(1-w)$. At the correlation $\rho=0.5$ the smallest possible value is 1, at $w=1$. Since $\rho=0.5$ cannot be excluded, no linear unbiased rule can guarantee less than 1.

**Exercise 26.32.** A robot turns at 60 degrees per second. The camera is late by 20 ms, and $F=800$. How many pixels is the error in the image? Why can the same delay be invisible in a test on a straight road?

*Solution.* 60 degrees per second are 1.047 radians per second. The error is $800\cdot1.047\cdot0.02=16.8$ pixels at every depth. On a straight road without turning, points far ahead hardly move in the image, and the error is small for distant objects near the axis. So calibrate and test the timing with turning movements.

**Exercise 26.33.** A test has 400 questions. The model is right on 300 with the image and on 280 without. Of the questions, 50 are right only with the image. How many are right only without it? Is the image useful?

*Solution.* Let $l$ be right only without. Then $300-280=50-l$, so $l=30$. McNemar's test compares 50 with 30 out of 80. The expected value is 40 with the standard deviation $\sqrt{80}/2=4.47$, so the difference is 2.2 standard deviations, and the exact two-sided value is $p=0.033$. There is some evidence for a benefit. But 30 questions are answered *worse* with the image, and they deserve a look.

**Exercise 26.34.** *(Programming.)* Write the symmetric loss for a batch in which several texts can fit an image, given by a matrix `match` of zeros and ones. What must the test check?

*Solution.* Divide each row of `match` by its sum to get target probabilities for the rows, and each column by its sum for the columns. Then the loss is `-(rows * S.log_softmax(1)).sum(1).mean()` for one direction, and the same with the transposed matrices for the other. Average the two. Tests: with the identity matrix it must equal the ordinary loss. With two equal texts, both marked and with equal scores, the smallest loss must be $\log2$ for this row, not zero, because the target itself has this entropy. Rows without a match must be excluded, otherwise the program divides by zero.

**Exercise 26.35.** A model with a text part and an image part has the logit $\ell=\ell_T+\ell_V$. Training starts with a good language prior: $\ell_T$ gives the right answer in 80 percent of the cases with margin 3, and in 20 percent the wrong answer with margin −3. By how much is the gradient of the visual part concentrated on the cases in which the prior is wrong?

*Solution.* The weight of an example is $\sigma(-m)$. It is 0.047 for $m=3$ and 0.953 for $m=-3$. The total weight is $0.8\cdot0.047+0.2\cdot0.953=0.038+0.191=0.228$. So 83 percent of the gradient comes from the 20 percent of cases where the prior fails. This is good news for learning to see, as long as such cases exist. In a dataset where the prior is right in 99 percent, the total weight is only $0.047+0.0095=0.056$, and most of it comes from cases that need no image. Balanced pairs raise the share of useful cases.

**Exercise 26.36.** *(Design.)* A hospital wants to predict a complication from an X-ray image, a laboratory table and the doctor's notes. The notes are missing for 40 percent of the patients, and more often for healthy ones. Name three dangers and how you would test for them.

*Solution.* First, the missing notes themselves predict the outcome. A model with a flag will use this, and it fails when the habits of the hospital change. Compare with a model that sees only the flags, and test on data from another period. Second, the notes may already contain the diagnosis or be written after the event. Use only what was written before the time of the prediction. Third, one modality may dominate, and the others are not used. Report the single-modality models and the results with each input removed. Split by patient and by hospital. Check the calibration separately for patients with and without notes.

## Check the hand calculations

This program repeats the small calculations of the text, the answers and the exercises. If you change a number in one of the examples, change it here too and see which statements still hold.

```python
from math import acos, comb, cos, degrees, exp, log, log2, pi, radians, sin, sqrt
from statistics import NormalDist


def near(x, y, tol=0.006):
    x, y = (v if isinstance(v, (list, tuple)) else [v] for v in (x, y))
    return len(x) == len(y) and all(abs(a - b) <= tol * abs(b) + 1e-9
                                    for a, b in zip(x, y))


def softmax(scores):
    top = [exp(s) for s in scores]
    return [t / sum(top) for t in top]


sig = lambda z: 1 / (1 + exp(-z))
phi = NormalDist().cdf
# Three pictures: the first row, the largest derivative, two sensors.
assert near(softmax([4, -3, 3]), [0.731, 0.0007, 0.269], 0.06)
assert near((0.548 + 0.665) / 6, 0.202)
# Temperature: match 0.4, wrong captions 0.9 and -0.5.
for kappa, slope in ((0, -0.133), (10, 0.497)):
    p = softmax([kappa * c for c in (0.4, 0.9, -0.5)])
    assert near(p[0] * 0.4 + p[1] * 0.9 - p[2] * 0.5 - 0.4, slope)
assert near([-log(32767), 2048 * log(2), -log(31), -log(255), log(1024)],
            [-10.4, 1420, -3.4, -5.5, 6.93], 0.011)
# Zero-shot with three classes, then with a fourth.
p = softmax([5 * c for c in (0.936, -0.352, 0.8)])
assert near(p, [0.663, 0.001, 0.336], 0.06)
assert near(softmax([4.68, -1.76, 4.0, 4.68])[0], 0.399)
# PMI of the 2 x 2 table; optimal logit of the sigmoid loss for N = 16.
assert near([log(0.4 / 0.25), log(0.1 / 0.25), log(1.6) - log(15)],
            [0.470, -0.916, -2.238], 1e-3)
# Scenes with two objects; how often does the swapped caption appear?
assert 28 * 56 == 1568
assert near([31 / 1567, 1 - (1 - 1 / 1568)**255], [0.020, 0.15], 0.02)
# The gap on the sphere: 0.28 against 0.64 cos + 0.36.
assert near([0.64 - 0.36, (0.28 - 0.36) / 0.64, degrees(acos(-0.125))],
            [0.28, -0.125, 97], 0.003)
# Data: effective number, block size, storage.
assert near(exp(0.5 * log(2) + 0.5 * log(4)), 2.83)
assert near([512 * 32768 / 1e6, 512 * 32768 * 4 / 2**20, 65536 * 2048 / 2**20],
            [16.8, 64, 128])
assert near([1024 * 256 / 1024, 1024 * 256 * 1e6 / 1e9], [256, 262])
# Late interaction, attention on three patches, tokens, codes, caches.
assert near(softmax([2, 0, 0]), [0.787, 0.107, 0.107])
assert (336 // 14)**2 == 576 and 7 * 576 == 4032 and 1024 * 13 == 13_312
assert 32 * 2 * 8 * 128 * 2 == 128 * 1024
assert near((2364 * 2365) / (636 * 637), 13.8, 0.01)
# Hub: two cosines of 0.9, of 0.6, and 0.8 with 0.7.
hub = lambda a, b: a * b - sqrt((1 - a * a) * (1 - b * b))
assert near([hub(0.9, 0.9), hub(0.6, 0.6), hub(0.8, 0.7)], [0.62, -0.28, 0.13],
            0.02)
assert near([degrees(acos(0.8)), degrees(acos(0.7))], [36.9, 45.6])
# Margins and starvation; bird's-eye view at 20 degrees.
assert near([sig(-5), 0.514 / 1.768], [0.0067, 0.29], 0.01)
assert near([30 * cos(radians(20)), 30 * sin(radians(20)),
             33 * cos(radians(20)), 33 * sin(radians(20))],
            [28.2, 10.3, 31.0, 11.3])
# Fusion: wall, laser and stereo, camera by day and night.
assert near([0.8 * 10 + 0.2 * 12, 4 / 5, sqrt(0.8)], [10.4, 0.8, 0.89])
assert near([(1 / 25 + 1 / 400)**-0.5, 8.5 / 9.5, 16 / 17, (0.5 + 16 / 17) / 2],
            [4.85, 0.895, 0.941, 0.721])
assert near((8.5 / 9.5)**2 + (1 / 9.5)**2 * 8.5, 0.895)
assert near([0.64 / 0.68, 3 * sqrt(5)], [0.941, 6.7])
# Pixels: half a degree, a pedestrian at 50 m, the partner in time.
assert near([1000 * radians(0.5), 50 * radians(0.5), 1000 * 0.5 / 50],
            [8.7, 0.44, 10], 0.01)
# Laboratory: the best possible loss with 20 concepts.
assert near([512 / 20, log(25.6)], [25.6, 3.24])
# Answers.
assert near([log(1 + 32767 * exp(-2)), 1 - 0.999**255], [8.4, 0.225])
assert near([sqrt(0.16 / 500), sqrt(0.09 / 50)], [0.018, 0.0424], 0.01)
assert near([1 / 2.25, 1 / 1.75, 1 / 1.5], [0.44, 0.57, 0.67], 0.011)
# Exercises.
assert near([exp(0.1), exp(10), 1 / 9 + 4 / 9 / 4], [1.1, 22026, 0.222])
h = -0.25 * log2(0.25) - 0.75 * log2(0.75)
s0 = 2 / 3 * log2(4 / 3) + 1 / 3 * log2(2 / 3)
assert near([h, s0, 0.25 + 0.75 * s0, h - 0.25 - 0.75 * s0],
            [0.811, 0.082, 0.311, 0.5])
assert near([sig(7), sig(1), 0.05 + 0.14 / 7], [0.999, 0.731, 0.07])
assert 72 * 48 == 3456 and 3456 // 4 == 864 and 3456 / 8 == 432
assert near([120 / 1000, 70 / 200, 45 / 500], [0.12, 0.35, 0.09])
assert near([1200 * radians(0.2), 40 * radians(0.2), 1200 * 0.3 / 40],
            [4.2, 0.14, 9], 0.01)
assert near([30 + 5 / 12 * 1.2, 1 / 1.75, 1 / 1.5, 1 / 1.25, 1 / 0.75],
            [30.5, 0.571, 0.667, 0.8, 1.33])
assert near([0.54 / 0.58, 0.72 / 0.88], [0.931, 0.818])
assert near([degrees(acos(0.6)) / 2, sqrt(0.4**2 + 0.8**2)], [26.6, 0.894])
shift = degrees(acos(0.1 / sqrt(0.8))) - degrees(acos(0.4 / sqrt(0.8)))
assert near(shift, 20.2)
assert near([0.81 * 2 / 3, sqrt(0.54), log(0.2)], [0.54, 0.735, -1.6], 0.01)
assert 576 * 1024 == 589_824 and 64 * 4096 == 262_144
assert near([0.691 / 0.850, 1 - phi(-0.5), 1 - phi(1)], [0.81, 0.691, 0.159])
assert near(800 * pi / 3 * 0.02, 16.8)
p_value = 2 * sum(comb(80, i) for i in range(31)) / 2**80
assert near([sqrt(80) / 2, 10 / sqrt(20), p_value], [4.47, 2.2, 0.033], 0.02)
wrong, right = 0.2 * sig(3), 0.8 * sig(-3)
assert near([wrong + right, wrong / (wrong + right)], [0.228, 0.83], 0.01)
print("all small examples confirmed")
```

## Fundamentals and follow-up

### Fusion and paired interventions

**Fundamentals.** A classifier's output changes for 12 of 100 examples after their images are shuffled. What fraction changed?

**Follow-up.** Before and after the shuffle, accuracy is 70%. Among the changed predictions, six went from correct to incorrect. How many went from incorrect to correct? What should you test next?

### Worked solutions

**Fundamentals.** The fraction is $12/100=0.12$. It shows that the images influence the predictions on these examples. It does not show that the influence is useful.

**Follow-up.** Each change from correct to incorrect removes one correct answer. The accuracy stayed at 70%, so the six losses were made up by six gains. (All twelve changes are then explained. If there are more than two classes, a change from one wrong answer to another is also possible and leaves the accuracy as it is. Here none is left.) Equal accuracy after shuffling means that the right image brought no measurable benefit here. Next, hold the text fixed and change one decisive thing in the image, on examples that need it. For example, show a red and a blue kayak and ask for the colour. Count how often the answer moves to the new correct answer, and not only how often it moves.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Primary sources: Radford et al., "Learning transferable visual models from natural language supervision" (CLIP, 2021); Jia et al., "ALIGN" (2021); Zhai et al., "Sigmoid loss for language image pre-training" (SigLIP, 2023); Liang et al., "Mind the gap" (2022) on the modality gap; Zhou et al., "CoOp" (2022); Wortsman et al., "Robust fine-tuning of zero-shot models" (WiSE-FT, 2022); Gadre et al., "DataComp" (2023); Yu et al., "CoCa" (2022); Alayrac et al., "Flamingo" (2022); Li et al., "BLIP-2" (2023); Liu et al., "Visual instruction tuning" (LLaVA, 2023); Girdhar et al., "ImageBind" (2023); Khattab and Zaharia, "ColBERT" (2020); Goyal et al. (2017) on balanced VQA; Liu et al., "BEVFusion" (2022) for sensor fusion in driving; Baltrušaitis, Ahuja, and Morency, "Multimodal machine learning: a survey and taxonomy" (2019).

*Added in December 2026.* What was read for this edition, and how far. Links to arXiv lead to the abstract. Each abstract was compared with the sentences of this chapter that use it. Where the list says so, passages of the paper were looked up as well. No experiment of these works was repeated, and all quoted scores are those of the authors. Most works of 2026 are preprints. The search was not exhaustive.

**Contrastive training and its loss.** Abstract and passages: Radford et al., ["Learning transferable visual models from natural language supervision"](https://arxiv.org/abs/2103.00020) (2021), for the temperature, the batch, the prompts and the robustness; Zhai et al., ["Sigmoid loss for language image pre-training"](https://arxiv.org/abs/2303.15343) (2023), for the starting values. Abstracts: Jia et al., [ALIGN](https://arxiv.org/abs/2102.05918) (2021); Zhai et al., [LiT](https://arxiv.org/abs/2111.07991) (2021); Mu et al., [SLIP](https://arxiv.org/abs/2112.12750) (2021); Yao et al., [FILIP](https://arxiv.org/abs/2111.07783) (2021); Tschannen et al., [SigLIP 2](https://arxiv.org/abs/2502.14786) (2025); Bolya et al., ["Perception encoder"](https://arxiv.org/abs/2504.13181) (2025); Lee et al., ["Analysis of using sigmoid loss for contrastive learning"](https://arxiv.org/abs/2402.12613) (2024), a theory of the best embeddings for this loss.

**Zero-shot use and adaptation.** Abstracts: Zhou et al., [CoOp](https://arxiv.org/abs/2109.01134) (2022); Zhang et al., [Tip-Adapter](https://arxiv.org/abs/2111.03930) (2021); Wortsman et al., [WiSE-FT](https://arxiv.org/abs/2109.01903) (2022); Udandarao et al., ["No zero-shot without exponential data"](https://arxiv.org/abs/2404.04125) (2024).

**What alignment learns.** Abstracts: Nakada et al., ["Understanding multimodal contrastive learning and incorporating unpaired data"](https://arxiv.org/abs/2302.06232) (2023); Daunhawer et al., ["Identifiability results for multimodal contrastive learning"](https://arxiv.org/abs/2303.09166) (2023), also the description of the model; Liang et al., ["Factorized contrastive learning"](https://arxiv.org/abs/2306.05268) (2023); Dufumier et al., ["What to align in multimodal contrastive learning?"](https://arxiv.org/abs/2409.07402) (2024); Shihata, ["Asymmetric multimodal learning"](https://arxiv.org/abs/2611.16639) (2026). The paper by Hotelling, "Relations between two sets of variates" (Biometrika, 1936), was not read; CCA is derived here.

**Composition.** Abstracts: Yuksekgonul et al., ["When and why vision-language models behave like bags-of-words"](https://arxiv.org/abs/2210.01936) (2022); Thrush et al., [Winoground](https://arxiv.org/abs/2204.03162) (2022); Hsieh et al., [SugarCrepe](https://arxiv.org/abs/2306.14610) (2023); Chodavarapu, ["What does hard-negative fine-tuning teach multimodal large language models?"](https://arxiv.org/abs/2611.18701) (2026).

**Modality gap and hubs.** Abstract and passages: Liang, W. et al., ["Mind the gap"](https://arxiv.org/abs/2203.02053) (2022). Abstracts: Schrodi et al., ["Two effects, one trigger"](https://arxiv.org/abs/2404.07983) (2024); Chowers et al., ["Is the modality gap a bug or a feature?"](https://arxiv.org/abs/2603.29080) (2026); Mager et al., ["On the modality gap and the contrastive loss"](https://arxiv.org/abs/2607.10698) (2026); Sato et al., ["When modality gap reduction fails"](https://arxiv.org/abs/2609.01103) (2026); Sharma and Saxena, ["One geometry, different outcomes"](https://arxiv.org/abs/2609.36101) (2026); Liang, C. et al., ["Why closing the modality gap hurts cross-modal retrieval"](https://arxiv.org/abs/2612.33336) (2026); Smith et al., [inverted softmax](https://arxiv.org/abs/1702.03859) (2017); Conneau et al., ["Word translation without parallel data"](https://arxiv.org/abs/1710.04087) (2017), also equation 6 for CSLS; Bogolin et al., [querybank normalisation](https://arxiv.org/abs/2112.12777) (2021).

**Data.** Abstract and passages: Xu et al., [MetaCLIP](https://arxiv.org/abs/2309.16671) (2023), for the counts and the cap; Gadre et al., [DataComp](https://arxiv.org/abs/2304.14108) (2023). Abstracts: Schuhmann et al., [LAION-5B](https://arxiv.org/abs/2210.08402) (2022); Chuang et al., ["Meta CLIP 2"](https://arxiv.org/abs/2507.22062) (2025); Fang et al., ["Data filtering networks"](https://arxiv.org/abs/2309.17425) (2023); Maini et al., [T-MARS](https://arxiv.org/abs/2307.03132) (2023); Nguyen et al., ["Improving multimodal datasets with image captioning"](https://arxiv.org/abs/2307.10350) (2023); Fan et al., [LaCLIP](https://arxiv.org/abs/2305.20088) (2023).

**Search and joint models.** Abstracts: Khattab and Zaharia, [ColBERT](https://arxiv.org/abs/2004.12832) (2020); Faysse et al., [ColPali](https://arxiv.org/abs/2407.01449) (2024); Lu et al., [ViLBERT](https://arxiv.org/abs/1908.02265) (2019); Kim et al., [ViLT](https://arxiv.org/abs/2102.03334) (2021); Nagrani et al., ["Attention bottlenecks for multimodal fusion"](https://arxiv.org/abs/2107.00135) (2021); Yu et al., [CoCa](https://arxiv.org/abs/2205.01917) (2022); Tschannen et al., ["Image captioners are scalable vision learners too"](https://arxiv.org/abs/2306.07915) (2023).

**Vision-language models.** Abstracts, and passages for the numbers of tokens: Alayrac et al., [Flamingo](https://arxiv.org/abs/2204.14198) (2022); Li et al., [BLIP-2](https://arxiv.org/abs/2301.12597) (2023); Liu et al., [LLaVA](https://arxiv.org/abs/2304.08485) and [LLaVA-1.5](https://arxiv.org/abs/2310.03744) (2023); Bai et al., [Qwen2.5-VL](https://arxiv.org/abs/2502.13923) (2025). Abstracts: Bai et al., [Qwen3-VL](https://arxiv.org/abs/2511.21631) (2025); Meng et al., [DeepStack](https://arxiv.org/abs/2406.04334) (2024); Dehghani et al., [NaViT](https://arxiv.org/abs/2307.06304) (2023); Chen et al., [FastV](https://arxiv.org/abs/2403.06764) (2024); Peng et al., [variable-length visual tokens](https://arxiv.org/abs/2612.06803) (2026); Abel and Ullman, ["Where to look"](https://arxiv.org/abs/2612.35462) (2026); McKinzie et al., [MM1](https://arxiv.org/abs/2403.09611) (2024); Laurençon et al., ["What matters when building vision-language models?"](https://arxiv.org/abs/2405.02246) (2024), which presents Idefics2; Karamcheti et al., [Prismatic VLMs](https://arxiv.org/abs/2402.07865) (2024).

**Reading and drawing.** Abstract and passages: [Chameleon](https://arxiv.org/abs/2405.09818) (2024); Zhou et al., [Transfusion](https://arxiv.org/abs/2408.11039) (2024). Abstracts: Wang et al., [Emu3](https://arxiv.org/abs/2409.18869) (2024); Xie et al., [Show-o](https://arxiv.org/abs/2408.12528) (2024); Wu et al., [Janus](https://arxiv.org/abs/2410.13848) (2024); Pan et al., [MetaQueries](https://arxiv.org/abs/2504.06256) (2025); Deng et al., [BAGEL](https://arxiv.org/abs/2505.14683) (2025); Fu et al., [Lance](https://arxiv.org/abs/2605.18678) (2026); Wang et al., ["Representation forcing"](https://arxiv.org/abs/2605.31604) (2026); Han et al., ["Vision as unified multimodal generation"](https://arxiv.org/abs/2607.06560) (2026).

**Priors, hallucination and tests.** Abstract and passages: Li et al., [POPE](https://arxiv.org/abs/2305.10355) (2023). Abstracts: Rohrbach et al., ["Object hallucination in image captioning"](https://arxiv.org/abs/1809.02156) (2018); Neuhaus and Hein, [RePOPE](https://arxiv.org/abs/2504.15707) (2025); Goyal et al., ["Making the V in VQA matter"](https://arxiv.org/abs/1612.00837) (2016); Chen et al., ["Are we on the right way for evaluating large vision-language models?"](https://arxiv.org/abs/2403.20330) (2024); Li et al., [NaturalBench](https://arxiv.org/abs/2410.14669) (2024); Rahmanzadehgervi et al., ["Vision language models are blind"](https://arxiv.org/abs/2407.06581) (2024); Tong et al., ["Eyes wide shut?"](https://arxiv.org/abs/2401.06209) (2024); Vo et al., ["Vision language models are biased"](https://arxiv.org/abs/2505.23941) (2025); Leng et al., [visual contrastive decoding](https://arxiv.org/abs/2311.16922) (2023); Hasanebrahimi et al., [VisER](https://arxiv.org/abs/2608.30480) (2026); Khanmohammadi et al., [BICR](https://arxiv.org/abs/2605.10893) (2026).

**Sound, touch, action and hubs.** Abstracts: Girdhar et al., [ImageBind](https://arxiv.org/abs/2305.05665) (2023); Zhu et al., [LanguageBind](https://arxiv.org/abs/2310.01852) (2023); Elizalde et al., [CLAP](https://arxiv.org/abs/2206.04769) (2022); Xu et al., [Qwen3-Omni](https://arxiv.org/abs/2509.17765) (2025); Jung et al., [ordinal-matching bias](https://arxiv.org/abs/2609.34223) (2026); Yang et al., [UniTouch](https://arxiv.org/abs/2401.18084) (2024); Higuera et al., [Sparsh](https://arxiv.org/abs/2410.24090) (2024); Brohan et al., [RT-2](https://arxiv.org/abs/2307.15818) (2023); Kim et al., [OpenVLA](https://arxiv.org/abs/2406.09246) (2024); Black et al., ["A vision-language-action flow model for general robot control"](https://arxiv.org/abs/2410.24164) (2024); Morissette et al., [TacFiLM](https://arxiv.org/abs/2603.14604) (2026); Yang et al., [SimpleTouch](https://arxiv.org/abs/2610.02784) (2026); Gubernatorov et al., [HapticVLA](https://arxiv.org/abs/2603.15257) (2026).

**Joint training and information.** Abstracts: Wang et al., ["What makes training multi-modal classification networks hard?"](https://arxiv.org/abs/1905.12681) (2019); Huang et al., ["What makes multi-modal learning better than single (provably)"](https://arxiv.org/abs/2106.04538) (2021), and ["Modality competition"](https://arxiv.org/abs/2203.12221) (2022); Wu et al., [greedy learning](https://arxiv.org/abs/2202.05306) (2022); Peng et al., [OGM-GE](https://arxiv.org/abs/2203.15332) (2022); Kaffeza et al., ["The illusion of balanced multimodal sentiment analysis"](https://arxiv.org/abs/2609.11247) (2026); Burenko and Vetrov, ["Fusion-free multimodal classification"](https://arxiv.org/abs/2607.05019) (2026); Zafar et al., ["When more modalities hurt"](https://arxiv.org/abs/2608.23161) (2026); Williams and Beer, ["Nonnegative decomposition of multivariate information"](https://arxiv.org/abs/1004.2515) (2010); Liang et al., ["Quantifying and modeling multimodal interactions"](https://arxiv.org/abs/2302.12247) (2023); Fang et al., [modality interaction in language models](https://arxiv.org/abs/2606.00959) (2026); Baltrušaitis et al., ["Multimodal machine learning: a survey and taxonomy"](https://arxiv.org/abs/1705.09406) (2017).

**Fusion of sensors.** Abstracts: Philion and Fidler, ["Lift, splat, shoot"](https://arxiv.org/abs/2008.05711) (2020); Li et al., [BEVDepth](https://arxiv.org/abs/2206.10092) and [BEVFormer](https://arxiv.org/abs/2203.17270) (2022); Liu et al., [BEVFusion](https://arxiv.org/abs/2205.13542) (2022); Liang, T. et al., [a second model named BEVFusion](https://arxiv.org/abs/2205.13790) (2022); Vora et al., [PointPainting](https://arxiv.org/abs/1911.10150) (2019); Bai et al., [TransFusion](https://arxiv.org/abs/2203.11496) (2022); Yu et al., [robustness of laser–camera fusion](https://arxiv.org/abs/2205.14951) (2022); Zhao et al., [SARFusion](https://arxiv.org/abs/2609.29235) (2026); Ma et al., ["Are multimodal transformers robust to missing modality?"](https://arxiv.org/abs/2204.05454) (2022); Shikada et al., ["Targeted modality dropout"](https://arxiv.org/abs/2610.09566) (2026); Pedroso et al., ["Overlapping covariance intersection"](https://arxiv.org/abs/2603.16768) (2026); Bultmann et al., [calibration without a target](https://arxiv.org/abs/2605.23397) (2026). Not read, because they are not freely available: Bar-Shalom and Campo, "The effect of the common process noise on the two-sensor fused-track covariance" (1986), and Julier and Uhlmann, "A non-divergent estimation algorithm in the presence of unknown correlations" (1997). Both rules are derived or proved in the text.

**Reported interview questions.** The pages were read, but nobody has verified that the questions were really asked: [ByteDance, one training step of CLIP](https://prachub.com/interview-questions/how-do-you-train-clip-on-image-and-text-pairs) (December 2026), [ByteDance, pseudocode of the loss](https://prachub.com/interview-questions/write-pseudocode-for-the-clip-contrastive-loss-on-a-batch-of-image-text-pairs) (March 2026), [Uber, implementation of the loss](https://prachub.com/interview-questions/implement-clip-contrastive-loss) (April 2026), [Snapchat, contrastive losses and the limits of retrieval](https://prachub.com/interview-questions/explain-clip-contrastive-losses-and-retrieval-limits) (February 2026).

Chapters 1, 11, 21, 22, 24, 25, 34, 48, 50, 51, 94 and 158 develop related topics.
