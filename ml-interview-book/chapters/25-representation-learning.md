# Representation learning: contrastive, non-contrastive, masked, and predictive

Imagine that you have a million photographs of leaves without labels, and only a few hundred that an expert has marked as healthy or diseased. A network trained on the few hundred alone will overfit. But the million photographs also contain information: which shapes occur, which colours go together, and what stays the same when the light changes. **Self-supervised learning** extracts it. It invents a task whose answer can be read from the photograph itself. For instance, we cut two crops from each photograph and ask the network to notice that they belong together. Or we hide some patches and ask it to predict them. Nobody cares about these tasks for their own sake. Such an invented task is called a **pretext task**. What we want is the **representation**, the vector of numbers that the network has learned to compute on the way. The test is whether this vector makes a later task easier with the labels and the computing power that we really have.

This chapter needs little beforehand. You should know what a classifier, a softmax and a cross-entropy loss are. We begin with four leaves that are described by two numbers each, and we follow them through the whole chapter: through the failure called collapse, through the contrastive loss and its gradient, through the methods without negative examples, and through the evaluation. After the basic ideas come the four families of methods. **Contrastive** methods compare matching with non-matching pairs. **Non-contrastive** methods use matching pairs only. **Masked** methods hide parts of the input and predict them. **Predictive** methods predict the representation of the hidden part instead of its pixels. Then we ask what can be proved about them, how they behave at large scale, and how to test a representation without fooling yourself.

## What makes a good representation

### Four leaves, two numbers each

An **encoder** is a function $f$ that turns an input $x$ into a vector $z=f(x)$. If the vector has $d$ numbers, we write $z\in\mathbb R^d$. The vector is called an **embedding**, a **feature vector** or simply a representation. In a real system $x$ is a photograph and $f$ is a large network. To see what happens, we take the smallest case that still shows the problems.

Each leaf is described by two numbers. The first, $s$, says how spotted it is, on a scale where negative means clean. The second, $l$, is the light in the photograph. There are four leaves, A and B healthy, C and D diseased, with $s=-2,-1,1,2$. We photograph each leaf twice, once in bright light ($l=1$) and once in shade ($l=-1$). Two such versions of the same thing are called two **views**. For leaf A the views are $(-2,1)$ and $(-2,-1)$.

| Leaf | $s$ (spots) | View 1 | View 2 | Label |
| --- | --- | --- | --- | --- |
| A | −2 | (−2, 1) | (−2, −1) | healthy |
| B | −1 | (−1, 1) | (−1, −1) | healthy |
| C | 1 | (1, 1) | (1, −1) | diseased |
| D | 2 | (2, 1) | (2, −1) | diseased |

The learner sees the eight photographs and knows which two belong together. It does not see the labels. A good encoder keeps $s$ and drops $l$, because the light is an accident of the photograph. Can the learner find this out from the pairs alone? Partly, yes. The number $l$ changes within a pair and $s$ does not. So the pairs tell the learner what an accident is. This is the main idea of the chapter, and also its main limit: *the choice of the views decides what counts as an accident*.

### Which changes should the encoder ignore

Let $T$ be a change of the input, for example more light or a shift to the left. If $f(Tx)=f(x)$, the embedding does not react to the change. It is **invariant** to $T$. If the embedding does react, but in a predictable way, so that $f(Tx)=T'f(x)$ for a fixed map $T'$ on the output side, it is **equivariant**. A detector that reports the position of a leaf should be equivariant to shifts: when the leaf moves ten pixels to the left, the reported coordinate should move by ten pixels too. A classifier of diseases should be invariant to the same shift.

Neither property is good in itself. The later task decides. Removing colour helps when the colour depends mostly on the camera. It hurts when colour separates ripe fruit from unripe fruit. In self-supervised learning this decision is hidden in the design of the views. If the two views of a pair have different colours, the encoder is rewarded for ignoring colour. So first list what the later tasks need, and only then choose the changes that you apply to make views. These random changes are called **augmentations**.

### Similarity, length and the unit sphere

Most methods of this chapter compare embeddings. For two vectors $u$ and $v$, the dot product $u^\top v$ is the sum of the products of their entries, and the length, or norm, is $\Vert u\Vert=\sqrt{u^\top u}$. The dot product mixes two things, the angle between the vectors and their lengths. Often one removes the lengths by dividing each vector by its own. The dot product of vectors of length one is the cosine of the angle, called **cosine similarity**. It lies between −1 and 1. Expanding the square gives

```math
\Vert u-v\Vert^2
  = \Vert u\Vert^2+\Vert v\Vert^2-2u^\top v
  = 2-2u^\top v .
```

So for vectors of length one, a larger dot product always means a smaller distance, and both rank a list of candidates in the same order. The largest possible squared distance is 4, for opposite vectors. Vectors of length one lie on the **unit sphere**, in two dimensions a circle.

Normalization throws the length away. Sometimes the length carries information, for example about how sure the network is. Check this before you drop it.

Normalization also changes the gradient, and interviewers like to ask how. Let $z=u/\Vert u\Vert$, where $u$ is the output of the network. How does $z$ change when $u$ changes a little? Entry $i$ of $z$ is $u_i/\Vert u\Vert$. By the quotient rule, and because $\partial\Vert u\Vert/\partial u_j=u_j/\Vert u\Vert=z_j$,

```math
\frac{\partial z_i}{\partial u_j}
=\frac{\mathbf 1[i=j]}{\Vert u\Vert}-\frac{u_i\,z_j}{\Vert u\Vert^2}
=\frac{\mathbf 1[i=j]-z_iz_j}{\Vert u\Vert},
\qquad\text{or}\qquad
\frac{\partial z}{\partial u}
=\frac{I-zz^\top}{\Vert u\Vert }.
```

Here $\mathbf 1[i=j]$ is 1 if $i=j$ and 0 otherwise, and $I$ is the identity matrix. If $g$ is the gradient of the loss for $z$, the gradient for $u$ is $(g-(g^\top z)z)/\Vert u\Vert$. Read it in two parts. The bracket subtracts from $g$ its component along $z$. This makes sense: moving $u$ along its own direction changes only the length, and the length no longer matters. The division by $\Vert u\Vert$ says that a long vector turns slowly. Since the gradient is at a right angle to $u$, a gradient step makes $u$ longer (by Pythagoras), so without weight decay the lengths grow and the effective step size shrinks. In the other direction, a nearly zero $u$ gives a huge gradient. Programs therefore add a small number to the length. Know which variant your program uses, because it changes the derivative near zero: some programs replace the length by a minimum value, others add the small number under the square root.

### What a linear probe can read

How do we notice that a representation is good? The usual first test is the **linear probe**. We freeze the encoder and train only a linear classifier on its output, that is, a weight vector $w$ and a number $b$, with the prediction given by the sign of $w^\top z+b$. For several classes there is one weight vector per class. The probe can only use what lies in the embedding as a weighted sum of its entries. So a high probe accuracy says two things together: the information is *there*, and it is *easy to read*.

The two are different. Suppose the label is "the leaf has spots or holes, but not both". Let $a$ be 1 for spots and −1 for no spots, and $b$ the same for holes. The label is the sign of $-ab$. The pair $(a,b)$ contains the label completely, but no straight line separates the four corners $(\pm1,\pm1)$ in this way. If the embedding also contains the product $ab$, one weight is enough. A network with several layers can compute the product itself, a linear probe cannot.

Two more facts help to read probe results. First, an invertible linear map $z\mapsto Mz$ changes nothing for a probe without penalty, because the weights $M^{-\top}w$ give back the old prediction: $(M^{-\top}w)^\top Mz=w^\top z$. Second, with a penalty on the size of the weights the scale does matter. A feature that is present but a thousand times smaller than the others needs a weight a thousand times larger, and the penalty forbids it. Program 1 shows all of this.

```python
# What a linear probe can read, and what it cannot.
import numpy as np

def ridge_probe(Z, y, strength):
    """Least squares on +1/-1 labels with a penalty on the weights."""
    mean = Z.mean(0)
    A = (Z - mean).T @ (Z - mean) + strength * np.eye(Z.shape[1])
    w = np.linalg.solve(A, (Z - mean).T @ (y - y.mean()))
    return lambda Q: np.sign((Q - mean) @ w + y.mean() + 1e-12)

rng = np.random.default_rng(0)
n = 2000
a = rng.choice([-1.0, 1.0], n)
b = rng.choice([-1.0, 1.0], n)
noise = 0.3 * rng.normal(size=(n, 2))
raw = np.column_stack([a, b]) + noise
y = a * b
train, test = slice(0, 1000), slice(1000, n)

def accuracy(Z, strength=1.0):
    probe = ridge_probe(Z[train], y[train], strength)
    return np.mean(probe(Z[test]) == y[test])

product = np.column_stack([raw, raw[:, 0] * raw[:, 1]])
print("label = sign(a) * sign(b)")
print("two raw numbers:            ", round(accuracy(raw), 3))
print("raw numbers and the product:", round(accuracy(product), 3))

# An invertible map changes nothing for an unregularized probe.
M = rng.normal(size=(3, 3))
print("after an invertible map:    ", round(accuracy(product @ M, 1e-9), 3))

# With a penalty, a feature of tiny scale is hidden although it is present.
hidden = product * np.array([1.0, 1.0, 0.001])
for strength in (1e-6, 1.0):
    print(f"product scaled by 0.001, penalty {strength:g}:",
          round(accuracy(hidden, strength), 3))
```

| Embedding, label is a product of two signs | Test accuracy |
| --- | --- |
| the two raw numbers | 0.462 |
| raw numbers and their product | 1.000 |
| the same after a random invertible map | 1.000 |
| product scaled by 0.001, almost no penalty | 1.000 |
| product scaled by 0.001, penalty 1 | 0.465 |

The third line is the reason why nobody can demand that a certain coordinate has a certain meaning: linear probes do not see coordinates. The last line is a frequent practical mistake. Standardize the features (subtract the mean and divide by the standard deviation, both computed on the training images), and choose the strength of the penalty on validation images. Otherwise you measure the scale of the features and not their content.

### Collapse

Now we let the pairs teach the encoder. The first idea is to demand that the two views of a leaf get similar embeddings. For the views $x_n$ and $x_n'$ of picture $n$ among $N$ pictures, the **alignment loss** is

```math
\mathcal L_{\text{align}}=\frac1N\sum_{n=1}^N\Vert f(x_n)-f(x_n')\Vert^2 .
```

Take a linear encoder with one output, $f(s,l)=w_1s+w_2l$. The two views of a leaf differ only in the light, by 2, so their embeddings differ by $2w_2$ and the loss is $4w_2^2$. The minimum is at $w_2=0$. The learner has found out that light is an accident. But the loss says nothing about $w_1$. The encoder $w_1=1$, $w_2=0$ keeps the spots. The encoder $w_1=w_2=0$ maps every photograph to zero. Both have loss zero.

This is the central problem of the field. A constant encoder is perfectly invariant, and useless. When all embeddings become the same, we speak of **complete collapse**. A milder form is **dimensional collapse**: the embeddings do vary, but only inside a subspace of low dimension, so most of the $d$ numbers are wasted (Jing et al., 2022). A good way to understand each method in this chapter is to ask what stops it from collapsing. The answers are: negative examples in contrastive learning, an asymmetry with a blocked gradient in BYOL and SimSiam, centring and sharpening in DINO, and a direct demand on variances and covariances in VICReg and Barlow Twins. A masked model with a fixed target, such as a hidden word, does not have the problem, because a constant output does not predict the word.

### Effective rank of embeddings and of their covariance

To notice collapse, we need numbers that can be watched during training. Let $Z$ be the matrix with one embedding per row, for $B$ pictures and $d$ columns, and subtract from every column its mean. This centring is important. If all rows equal the same vector, the uncentred matrix has rank one although nothing varies at all.

The first number to watch is the standard deviation of each column. If all of them are near zero, relative to the scale at which the embeddings are used, the collapse is complete.

The second number describes how many directions are in use. The matrix $Z$ has singular values $\sigma_1\ge\sigma_2\ge\dots$, which measure the spread along perpendicular directions. Counting the nonzero ones gives the rank, but in a trained network almost none is exactly zero. A softer count divides the singular values by their sum and takes the exponential of the entropy:

```math
p_i=\frac{\sigma_i}{\sum_j\sigma_j},\qquad
\mathrm{erank}(Z)=\exp\left(-\sum_{i:p_i>0}p_i\log p_i\right).
```

This is the **effective rank**. The $p_i$ are positive and sum to one, so they look like probabilities. If $r$ of them are equal and the rest are zero, the entropy is $\log r$ and the effective rank is exactly $r$. In general it lies between 1 and the number $r$ of positive singular values. The lower limit holds because $-p_i\log p_i$ is never negative. For the upper limit, compare the $p_i$ with the uniform distribution on $r$ values. The Kullback–Leibler divergence between them is $\sum_ip_i\log(rp_i)=\log r+\sum_ip_i\log p_i$. It is never negative, so the entropy is at most $\log r$.

Some reports use the covariance matrix $C=Z^\top Z/(B-1)$ in place of $Z$. This gives a different number, and one should say which one is meant. Write the singular value decomposition $Z=U\Sigma V^\top$, where the columns of $U$ and of $V$ are perpendicular and of length one. Then $U^\top U=I$ and

```math
C = \frac{V\Sigma^\top U^\top U\Sigma V^\top}{B-1}
  = V\,\frac{\Sigma^\top\Sigma}{B-1}\,V^\top .
```

So the eigenvalues of $C$ are $\lambda_i=\sigma_i^2/(B-1)$. Dividing by their sum removes the factor $B-1$, but not the square. For singular values 3 and 1 the first version normalizes to $(3/4,1/4)$ and gives 1.75. The covariance version normalizes 9 and 1 to $(9/10,1/10)$ and gives 1.38. It is smaller because squaring favours the strongest direction. Program 2 computes these numbers for the four leaves.

```python
# Four leaves, two numbers each: spots s and light l. Two views per leaf.
import numpy as np

spots = np.array([-2.0, -1.0, 1.0, 2.0])
label = np.array([0, 0, 1, 1])
view1 = np.column_stack([spots, np.full(4, 1.0)])
view2 = np.column_stack([spots, np.full(4, -1.0)])

def alignment(a, b):
    """Mean squared distance between the two views of each picture."""
    return np.mean(np.sum((a - b) ** 2, axis=1))

def effective_rank(Z, covariance=False):
    """exp(entropy) of the normalized spectrum of the centred rows of Z."""
    s = np.linalg.svd(Z - Z.mean(0), compute_uv=False)
    if covariance:
        s = s ** 2
    if s.sum() < 1e-12:
        return float("nan")
    p = s[s > 1e-12 * s.max()] / s.sum()
    return float(np.exp(-np.sum(p * np.log(p))))

encoders = {
    "copy the input": np.eye(2),
    "spots only": np.diag([1.0, 0.0]),
    "light only": np.diag([0.0, 1.0]),
    "spots, tiny": np.diag([0.001, 0.0]),
    "constant": np.zeros((2, 2)),
}
print("encoder          alignment  std of output 1, 2   effective rank")
for name, W in encoders.items():
    z1, z2 = view1 @ W.T, view2 @ W.T
    both = np.vstack([z1, z2])
    std = both.std(axis=0)
    rank = effective_rank(both)
    print(f"{name:16s} {alignment(z1, z2):8.3f}  {std[0]:8.3f} {std[1]:8.3f}"
          f"   {rank:8.2f}")

# The same spectrum gives two effective ranks: singular values 3 and 1.
Z = np.array([[3.0, 0.0], [-3.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
print("singular-value version:", round(effective_rank(Z), 2),
      " covariance version:", round(effective_rank(Z, covariance=True), 2))
```

| Encoder for the leaves | Alignment loss | Std of output 1 | Std of output 2 | Effective rank |
| --- | --- | --- | --- | --- |
| copy the input | 4.000 | 1.581 | 1.000 | 1.95 |
| spots only | 0.000 | 1.581 | 0.000 | 1.00 |
| light only | 4.000 | 0.000 | 1.000 | 1.00 |
| spots times 0.001 | 0.000 | 0.002 | 0.000 | 1.00 |
| constant | 0.000 | 0.000 | 0.000 | undefined |

Three lessons are in this table. The alignment loss cannot tell the second line from the last two, so a falling loss is no proof of learning. The effective rank is highest for the encoder that copies the light, so a high rank is no proof of usefulness either. And the fourth encoder has the same effective rank as the second although its outputs have almost vanished. The effective rank divides by the total and does not see the scale. *Always report the standard deviation and the effective rank together.* Later in this chapter a completely collapsed network will show an effective rank of 50, because tiny rounding and noise remainders are spread evenly over many directions.

## Contrastive learning

The first remedy against collapse is to add pairs that should *not* be similar. A **positive pair** consists of two inputs that belong together, for instance two views of leaf A. A **negative pair** consists of inputs that should be kept apart, for instance a view of A and a view of C. A constant encoder satisfies the positive pairs and fails on every negative one.

### From pairs and triplets to InfoNCE

**Pairs.** Let $z_1$ and $z_2$ be the embeddings of a pair and $D=\Vert z_1-z_2\Vert$ their distance. Let $y=1$ for a positive and $y=0$ for a negative pair. The oldest contrastive loss (Hadsell, Chopra and LeCun, 2006) is

```math
\ell=yD^2+(1-y)\max(0,m-D)^2 .
```

For a positive pair only the first term is left, and it pulls the two points together. For a negative pair only the second is left. The number $m>0$ is the **margin**: a negative pair is pushed apart until its distance is $m$, and from then on it costs nothing. With $m=1$ and $D=0.4$, a positive pair costs $0.4^2=0.16$ and a negative pair $(1-0.4)^2=0.36$. Why stop at a margin? Without it, the loss could be lowered forever by pushing negatives to infinity, and pairs that are already well separated would keep dominating the gradient.

**Triplets.** What matters in a search is the order: the match should be closer than the others. A **triplet** consists of a reference $a$, called the **anchor**, a positive $p$ and a negative $n$. We want the squared distance to the negative to be larger than the one to the positive by at least $m$:

```math
\ell=\max\big(0,\ \Vert f(a)-f(p)\Vert^2-\Vert f(a)-f(n)\Vert^2+m\big).
```

Take squared distances 0.3 to the positive and 0.6 to the negative, and $m=0.5$. The gap is 0.3 and 0.5 is required, so the loss is 0.2. A negative at 0.9 already fulfils the demand and costs nothing. Negatives are therefore sorted into three kinds. *Easy* ones cost nothing and teach nothing. *Hard* ones are closer than the positive. *Semi-hard* ones are farther away than the positive, but not by the margin, like the one at 0.6. FaceNet (Schroff, Kalenichenko and Philbin, 2015) chose semi-hard negatives inside large batches, because always training on the hardest ones could lead to a collapsed model early in training.

Two follow-up questions are popular. *How large can the margin be for vectors of length one?* Squared distances lie between 0 and 4, so no margin above 4 can ever be fulfilled, and useful margins are far smaller. *The triplet loss stays at exactly the margin. What happened?* If all embeddings are equal, both distances are zero and the loss is $m$. So a loss that sticks at the margin is the sign of collapse.

**InfoNCE: choose the match among many.** Triplets use one negative at a time. It is more efficient to compare the anchor with many candidates at once. Take the embedding $z$ of the anchor, the embedding $z^+$ of its positive and $K$ negatives $z_1^-,\dots,z_K^-$, all of length one. Give each candidate the score $s=z^\top z_{\text{cand}}/\tau$. The constant $\tau>0$ is called the **temperature**. Turn the scores into probabilities with a softmax, and ask for a high probability of the positive:

```math
\mathcal{L}_{\text{InfoNCE}}=-\log\frac{\exp\big(z^\top z^+/\tau\big)}{\exp\big(z^\top z^+/\tau\big)+\sum_{k=1}^{K}\exp\big(z^\top z_k^-/\tau\big)}.
```

This is the ordinary cross-entropy of a classifier. The unusual part is what its classes are: not "leaf" and "flower", but the candidates that happen to be shown with this anchor. The question is "which of these $K+1$ is the other view of my picture?" The name comes from *noise-contrastive estimation*, NCE, in which a model learns a density by telling data from noise (Chapter 22). InfoNCE (van den Oord, Li and Vinyals, 2018) is its version with many candidates and one correct answer.

A small calculation. Let the score of the positive be $\log2$ and let two negatives have score 0. The exponentials are 2, 1 and 1. The positive gets probability $2/4$, and the loss is $\log2\approx0.693$. If all three scores are equal, the loss is $\log3$. In general, equal scores give $\log(K+1)$, the loss of blind guessing. So a **collapsed encoder has the loss $\log(K+1)$ and not zero**. This is how negatives prevent the constant solution. At exactly equal embeddings the gradient is zero, but this point is no minimum: as soon as the embeddings differ a little between the pictures, the loss falls. It is not a proof that the training always finds a good solution.

**Quick exercise.** There are four candidates. The positive has the score $\log 3$ and each negative has the score $0$. What are the probability of the positive and the loss? What changes if all four scores are $0$?

**Solution.** The sum of the exponentials is $3+1+1+1=6$, so the positive has probability $1/2$ and the loss is $\log2$. With equal scores the probability is $1/4$ and the loss is $\log4$, the loss of guessing.

### What the loss wants from the four leaves

Take the four leaves with one candidate per leaf, so the anchor is a view of A and the candidates are the other views of A, B, C and D. Compare two encoders. Both produce vectors of length one, and both ignore the light, so that the positive always has similarity 1.

The first encoder uses one direction only, as with $w_1=1$, $w_2=0$ followed by a normalization. A and B land at $-1$, C and D at $+1$. The similarities of the anchor with (A, B, C, D) are $(1,1,-1,-1)$. The second encoder places the four leaves on a circle, a quarter turn apart, in the order A, B, D, C. The similarities are $(1,0,-1,0)$ for (A, B, D, C).

| Encoder | Loss at $\tau=1$ | Loss at $\tau=0.5$ |
| --- | --- | --- |
| collapse, all similarities equal | 1.386 | 1.386 |
| two clusters, healthy and diseased | 0.820 | 0.711 |
| four leaves spread on a circle | 0.627 | 0.254 |

For instance the first entry of the second row is $-\log\frac{e}{2e+2e^{-1}}=\log2+\log(1+e^{-2})=0.693+0.127$. The loss prefers the circle, although the two clusters are exactly the labels that we want later. Even with $\tau\to0$, two clusters cannot go below $\log2$, because A and B look the same. This is no accident. The loss treats *every* other picture as a negative, also those of the same class. This setting is called **instance discrimination**: each picture is its own class. On the circle healthy and diseased leaves can still be separated by a straight line, since A and B are neighbours. But nothing in this loss demanded that A and B are neighbours. The order A, C, B, D around the circle has the same loss, and no line separates its classes. If similar pictures end up near each other in practice, the reasons are that their views overlap and that the network maps similar inputs to similar outputs. We come back to this in the section on guarantees.

### Gradients and temperature

Let $s_j=z^\top z_j/\tau$ be the score of candidate $j$ and $p_j=e^{s_j}/\sum_ke^{s_k}$ its probability. The loss is $-s_++\log\sum_ke^{s_k}$, where the index $+$ marks the positive. The derivative of the first part with respect to $s_j$ is −1 for the positive and 0 for the others. The derivative of the second part is $e^{s_j}/\sum_ke^{s_k}=p_j$. Together, $\partial\mathcal L/\partial s_j=p_j-\mathbf1[j=+]$, "probability minus target", as for every softmax classifier. Each score depends on the anchor through $\partial s_j/\partial z=z_j/\tau$. By the chain rule,

```math
\frac{\partial\mathcal{L}}{\partial z}=\frac1\tau\Big(\sum_jp_jz_j-z^+\Big)=-\frac{1}{\tau}\Big((1-p_+)z^+-\sum_{j\neq+}p_jz_j\Big).
```

A gradient step moves against this vector. It pulls the anchor towards its positive with the weight $1-p_+$, and pushes it away from each negative with the weight $p_j$. Two things follow. A pair that is already recognized ($p_+\approx1$) moves almost nothing. And a negative that is similar to the anchor has a large $p_j$ and gets the strongest push. So the loss finds the hard negatives by itself, without a mining step.

Let us calculate one case. The anchor is $z=(1,0)$. The candidates are the other view of A at $(0.8,0.6)$, and B, D and C at $(0,1)$, $(-1,0)$ and $(0,-1)$. With $\tau=0.5$ the scores are $1.6,\thinspace 0,\thinspace -2,\thinspace 0$. The exponentials are $4.953,\thinspace 1,\thinspace 0.135,\thinspace 1$ with the sum 7.088, and the probabilities are 0.699, 0.141, 0.019 and 0.141. The loss is $-\log0.699=0.358$. The weighted mean of the candidates is $0.699\thinspace (0.8,0.6)+0.141\thinspace (0,1)+0.019\thinspace (-1,0)+0.141\thinspace (0,-1)=(0.540,0.419)$. Subtract the positive and divide by 0.5: the gradient is $(-0.520,-0.361)$. The anchor has length one, so only the part at a right angle to it counts, $(0,-0.361)$. A step against it turns the anchor upwards, towards its positive.

```python
# InfoNCE for one anchor, by hand, with its gradient.
import numpy as np

def infonce(anchor, candidates, positive, tau):
    """Return the loss, the probabilities and d loss / d anchor."""
    scores = candidates @ anchor / tau
    shifted = scores - scores.max()
    p = np.exp(shifted) / np.exp(shifted).sum()
    loss = -np.log(p[positive])
    gradient = (p @ candidates - candidates[positive]) / tau
    return loss, p, gradient

anchor = np.array([1.0, 0.0])
candidates = np.array([[0.8, 0.6], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
print("tau    loss   p(A)   p(B)   p(C)   p(D)   gradient")
for tau in (1.0, 0.5, 0.1):
    loss, p, g = infonce(anchor, candidates, 0, tau)
    print(tau, np.round(loss, 4), np.round(p, 4), np.round(g, 3))

# Check the gradient with central differences.
loss, p, g = infonce(anchor, candidates, 0, 0.5)
step = 1e-6
numeric = np.zeros(2)
for i in range(2):
    shift = np.zeros(2)
    shift[i] = step
    up = infonce(anchor + shift, candidates, 0, 0.5)[0]
    down = infonce(anchor - shift, candidates, 0, 0.5)[0]
    numeric[i] = (up - down) / (2 * step)
assert np.allclose(g, numeric, atol=1e-8)

# Gradient for the vector u before normalization, z = u / |u|.
def through_normalization(u, tau=0.5):
    length = np.linalg.norm(u)
    z = u / length
    g_z = infonce(z, candidates, 0, tau)[2]
    return (g_z - (g_z @ z) * z) / length

for length in (1.0, 10.0):
    g_u = through_normalization(length * anchor)
    print("length", length, "gradient", np.round(g_u, 4),
          " along u:", round(float(g_u @ anchor), 12))
```

| Temperature | Loss | $p_+$ | $p$ of each neighbour | $p$ of the opposite leaf |
| --- | --- | --- | --- | --- |
| 1.0 | 0.725 | 0.485 | 0.218 | 0.080 |
| 0.5 | 0.358 | 0.699 | 0.141 | 0.019 |
| 0.1 | 0.001 | 0.999 | 0.000 | 0.000 |

Program 3 also confirms the gradient with small finite differences, and shows the effect of the normalization: for a vector that is ten times longer, the gradient is ten times smaller.

**What the temperature does.** Compare two negatives with similarities 0.5 and 0. Their weights have the ratio $e^{0.5/\tau}$. This is 1.6 for $\tau=1$, 12 for $\tau=0.2$ and 22,000 for $\tau=0.05$. A small temperature therefore concentrates the push on the few nearest negatives. The embeddings spread out in fine detail, but a nearest negative is often a picture of the same class, and then the strongest push is wrong. A large temperature pushes against all negatives almost equally and is more tolerant of near-duplicates. Wang and Liu (2021) call this a dilemma between uniformity and tolerance. The factor $1/\tau$ in front also makes the gradient larger for small $\tau$. Usual values lie between 0.05 and 0.2, and CLIP learns the temperature (Chapter 26). In the laboratory at the end of the main text, 100 random negatives in 16 dimensions act like 94.8 equal ones at $\tau=1$, like 10.4 at $\tau=0.1$ and like 1.4 at $\tau=0.02$. The measure is $1/\sum_jp_j^2$, which equals $n$ if $n$ negatives share the weight equally.

The normalization and the temperature belong together. Without normalization the network could multiply all its outputs by a large number and make the softmax as sharp as it likes, that is, choose its own temperature. With normalization, the scores are limited to the range from $-1/\tau$ to $1/\tau$. So for given $K$, the loss cannot be lower than $\log(1+Ke^{-2/\tau})$. For $\tau=1$ and $K=255$ this is 3.57, not far below the 5.55 of guessing. A loss that seems stuck at a high value can simply come from a temperature that is too large.

### SimCLR

SimCLR (Chen et al., 2020) is the plainest complete method, and a good one to be able to write from memory. Take a batch of $N$ pictures. Make two random views of each, by random cropping and resizing, colour distortion and blur. This gives $2N$ views. Send each view through an encoder, a ResNet in the paper, whose output we call $h$. Send $h$ through a small network with one hidden layer, the **projection head**, which gives $z=g(h)$. Normalize $z$. Then apply InfoNCE with every view once as the anchor. Its positive is the other view of the same picture, and its negatives are the remaining $2N-2$ views. The paper calls this loss NT-Xent, "normalized temperature-scaled cross-entropy". After the training, the head $g$ is thrown away and $h$ is used.

**Trace the paired views by index.** Errors in this loss are nearly always index errors, so follow a batch of two pictures A and B. Concatenate the views in the order $(A_1,B_1,A_2,B_2)$ and compute the $4\times4$ matrix of all similarities. The row of $A_1$ must not use column 0, which is $A_1$ itself. Its similarity 1 would always win. Set it to minus infinity before the softmax. The positive of row 0 is column 2, and columns 1 and 3 are negatives. The positives of the rows 1, 2 and 3 are the columns 3, 0 and 1. The rule is: add $N$ to the row number and take the remainder after division by $2N$. A test that costs nothing: with a single picture, $N=1$, the only allowed candidate is the positive, its probability is 1, and the loss must be exactly 0. The laboratory at the end of the main text contains this function together with the test.

**Why throw the head away?** In the paper, linear probes on $h$ were better than on $z$ by more than ten percentage points. The loss acts on $z$ and forces $z$ to be the same for all views. If the views differ in colour, $z$ must forget the colour. The head can do this forgetting, so that $h$ may keep it. A second effect is that much of the dimensional collapse happens in the last layers, close to the loss. The general lesson is that the layer on which a loss acts need not be the best layer for other tasks. Probe several.

**Why does cropping need colour distortion?** Two crops of the same photograph have almost the same distribution of colours. A network can match them by the colour histogram alone, without recognizing anything. Such a solution of the pretext task that teaches nothing useful is called a **shortcut**. Distorting the colours at random removes it. SimCLR found the combination of cropping and colour distortion decisive. Chen, Luo and Li (2021) showed the same danger in controlled data: a few bits of an easy feature that both views share can suppress the learning of all others.

**Batch normalization can leak the answer.** Batch normalization subtracts the mean of the batch and divides by its standard deviation. If the two views of a pair are normalized together with the same small group of other pictures, traces of that group's statistics are in both, and the network can recognize the pair by them. SimCLR therefore computes the statistics over the whole global batch, on all devices. MoCo shuffles the pictures between devices for one of the two views, so that a pair never shares its group.

**How large must the batch be?** More negatives make the task harder and raise the ceiling of the information bound that we derive next. In the paper's table, 100 epochs of training with 256 pictures per batch gave 62.8 percent in a linear evaluation and 8,192 gave 64.8. After 800 epochs the numbers were 66.5 and 69.1 (both with the learning rate scaled by the square root of the batch size). So the batch size helps, but the gap is a few points. A larger batch also contains more pictures of the anchor's own class, and it changes the optimization, so more is not better without limit.

### A complete finite-sample InfoNCE argument

One often hears that InfoNCE "maximizes mutual information". What exactly is true? The **mutual information** $I(X;Y)$ of two variables measures how much one tells about the other (Chapter 3). It is the average of $\log\frac{p(x,y)}{p(x)p(y)}$ over real pairs, and it is zero exactly when the two are independent. Here $X$ and $Y$ are the two views. We now prove a statement for a finite number of candidates, with every assumption visible.

### Turn contrastive learning into index prediction

Consider a game with $N$ candidates. Draw an index $C$ uniformly from $1,\dots,N$. Draw $X$ from $p(x)$, and then the matching candidate $Y_C$ from $p(y\mid X)$. Draw all other candidates $Y_j$ from the overall distribution $p(y)$, independently of $X$ and of each other. The player sees $W=(X,Y_1,\dots,Y_N)$ and has to guess $C$. This is InfoNCE with $K=N-1$ negatives.

What is the best answer? If the index is $i$, the density of the candidates given $x$ is $p(y_i\mid x)\prod_{j\ne i}p(y_j)$. All indices are equally likely beforehand, so Bayes' rule gives this expression divided by its sum over all possible indices. Now divide numerator and denominator by $\prod_jp(y_j)$, the product over all candidates:

```math
P(C=i\mid W)
=\frac{p(y_i\mid x)\prod_{j\ne i}p(y_j)}
{\sum_kp(y_k\mid x)\prod_{j\ne k}p(y_j)}
=\frac{r(x,y_i)}{\sum_kr(x,y_k)},\qquad
r(x,y)=\frac{p(y\mid x)}{p(y)}.
```

The quantity $r$ is a **density ratio**: how much more likely is $y$ when we know $x$? So the best softmax score is $f(x,y)=\log r(x,y)+c(x)$. The added $c(x)$ may be any function of the anchor, because it cancels in the softmax. This answers a favourite question, *what does the score of InfoNCE estimate?* It estimates the logarithm of the density ratio, up to a term that depends on the anchor. It does not estimate the density itself. (We assume that the densities exist and that the ratio is well defined where the samples fall.)

Two applications of this formula appear elsewhere in the book. If the negatives are drawn from another distribution $q(y)$ instead of $p(y)$, repeat the calculation with $q$ in place of the marginal. The best score becomes $\log\frac{p(y\mid x)}{q(y)}+c(x)$. In a recommender system with in-batch negatives, popular items appear as negatives in proportion to their popularity. The correction is to use $s(x,y)-\log q(y)$ in the softmax *during training*. Then $s$ itself learns $\log p(y\mid x)$ up to $c(x)$ (Chapter 54).

Now take any score function $f$, not only the best one. Its softmax gives probabilities $q_f(i\mid W)$, and its loss is the average of $-\log q_f(C\mid W)$. A cross-entropy is always the entropy of the true distribution plus the divergence from it:

```math
L_f=\mathbb{E}[-\log q_f(C\mid W)]
=H(C\mid W)+\mathbb{E}_W\mathrm{KL}\big(P(C\mid W)\,\Vert\, q_f(C\mid W)\big).
```

The divergence is never negative, so $L_f\ge H(C\mid W)$. The index is uniform, so its entropy is $\log N$, and $\log N-H(C\mid W)$ is by definition the mutual information $I(C;W)$ between the index and what the player sees. This gives the first inequality,

```math
\log N-L_f\ \le\ I(C;W).
```

### Compare the index information with the pair information

It remains to compare the information about the index with the information between the views. Take a second game $Q$, in which *all* candidates are drawn from $p(y)$, the one at the index $C$ too. The index is still uniform, but there is no match, so nobody can guess it. For a given index the real game $P$ and the game $Q$ differ in one factor only: $p(y_C\mid x)$ in place of $p(y_C)$. The log-ratio of the two games is therefore $\log r(X,Y_C)$. Its average over the real game is, by definition, the mutual information of a real pair:

```math
\mathrm{KL}(P_{C,W}\Vert Q_{C,W})
=\mathbb{E}_{p(x,y)}\log\frac{p(y\mid x)}{p(y)}=I(X;Y).
```

Now split the same divergence in another way. In $Q$ the index is independent of $W$, so $Q_{C,W}=P_CQ_W$. The log-ratio can be written as the sum of $\log\frac{P_{C,W}}{P_CP_W}$ and $\log\frac{P_W}{Q_W}$. The average of the first is $I(C;W)$, and the average of the second is a divergence. So

```math
\begin{aligned}
I(X;Y)
&=\mathrm{KL}(P_{C,W}\Vert P_CQ_W)\\
&=I(C;W)+\mathrm{KL}(P_W\Vert Q_W)\\
&\ge I(C;W)\ge\log N-L_f.
\end{aligned}
```

This proves $I(X;Y)\ge\log N-L_f$ for *every* score function and every finite $N\ge2$, where $L_f$ is the loss averaged over the whole population. There are two separate gaps. The first is a score function that guesses the index worse than possible. The second is $\mathrm{KL}(P_W\Vert Q_W)$, which remains even for the best one.

Since the loss is never negative, **the bound can never exceed $\log N$**. With 256 candidates it is at most 5.55 nats, however much the views share. For a collapsed encoder $L_f=\log N$, and the bound says only $I\ge0$, which is true and empty.

A tiny case shows the sizes. Let $X$ and $Y$ take two values, with $P(X=0)=0.4$, $P(Y=0\mid X=0)=0.9$ and $P(Y=0\mid X=1)=0.2$. Then $P(Y=0)=0.4\cdot0.9+0.6\cdot0.2=0.48$, and the ratios are $r(0,0)=0.9/0.48=1.875$, $r(0,1)=0.1/0.52=0.192$, $r(1,0)=0.417$ and $r(1,1)=1.538$. The mutual information is 0.262 nats. The next program adds up all possible candidate lists, without random numbers, for the best score function, and checks the bound. It also checks the derivative of the normalization from the first section.

```python
def contrastive_depth_checks():
    import itertools
    import numpy as np
    px = np.array([0.4, 0.6])
    py_given_x = np.array([[0.9, 0.1], [0.2, 0.8]])
    py = px @ py_given_x
    ratio = py_given_x / py
    mi = sum(px[x]*py_given_x[x,y]*np.log(ratio[x,y])
             for x in range(2) for y in range(2))
    for size in (2, 3, 4):
        loss = 0.0
        for x in range(2):
            for c in range(size):
                for ys in itertools.product(range(2), repeat=size):
                    mass = px[x] / size
                    for j,y in enumerate(ys):
                        mass *= py_given_x[x,y] if j == c else py[y]
                    probs = ratio[x, list(ys)]
                    probs = probs / probs.sum()
                    loss -= mass * np.log(probs[c])
        lower = np.log(size) - loss
        assert -1e-12 <= lower <= mi + 1e-12
    u = np.array([1., 2., -1.])
    norm = np.linalg.norm(u)
    z = u / norm
    jac = (np.eye(3) - np.outer(z, z)) / norm
    step = 1e-6
    numerical = np.column_stack([
        ((u + step*np.eye(3)[j])/np.linalg.norm(u + step*np.eye(3)[j])
         - (u - step*np.eye(3)[j])/np.linalg.norm(u - step*np.eye(3)[j]))/(2*step)
        for j in range(3)])
    assert np.allclose(jac, numerical, atol=1e-8)
    assert np.allclose(jac @ u, 0)
    print("contrastive depth: exact finite-candidate bound and normalization passed")
contrastive_depth_checks()
```

| Candidates $N$ | $\log N$ | Loss of the best score | Bound $\log N-L$ | True $I(X;Y)$ |
| --- | --- | --- | --- | --- |
| 2 | 0.693 | 0.563 | 0.130 | 0.262 |
| 3 | 1.099 | 0.922 | 0.176 | 0.262 |
| 4 | 1.386 | 1.187 | 0.199 | 0.262 |
| 8 | 2.079 | 1.848 | 0.232 | 0.262 |

The bound is far from $\log N$ here and still not tight, because of the second gap. It improves with more candidates. (The rows for the table are computed in the check program at the end of the chapter.)

**Which changes break this proof?** The negatives must be independent draws from the marginal $p(y)$. If you choose hard negatives that depend on the anchor, the second game is another one, and the number $\log N-L$ is no longer a bound on $I(X;Y)$. If you remove false negatives by looking at the anchor, the same happens. Repeated pictures in a batch are dependent draws and need their own argument. On the other hand, a negative from the same class that was drawn at random does not harm the *bound*, although it may harm the representation. All these variants can still be good training losses. They only lose this particular guarantee.

**Does a higher bound mean a better representation?** No. Mutual information does not change when an embedding is passed through any invertible map, also a horrible one that no simple classifier can undo. Tschannen et al. (2020) argue from experiments that the success of these methods cannot be explained by mutual information alone, and depends strongly on the architecture of the encoder and on the form of the score. There is also a limit from statistics: McAllester and Stratos (2020) prove that no method can give a distribution-free lower bound with high confidence that is larger than about the logarithm of the sample size. The other bounds, and their large variance, are in Chapter 3.

### The many-negative limit of InfoNCE: alignment and uniformity

What does the loss become when the number of negatives grows? Write $s(x,y)=f(x)^\top f(y)/\tau$ for embeddings of length one, so $\vert s\vert\le1/\tau$. With one positive $y$ and $K$ independent negatives $y_1,\dots,y_K$, the expected loss is

```math
L_K=\mathbb{E}\Big[-s(x,y)+\log\Big(e^{s(x,y)}+\sum_{k=1}^Ke^{s(x,y_k)}\Big)\Big].
```

Subtract $\log K$ and move it inside the logarithm as a division:

```math
L_K-\log K=\mathbb{E}\Big[-s(x,y)+\log\Big(\frac{e^{s(x,y)}}{K}+\frac1K\sum_{k=1}^Ke^{s(x,y_k)}\Big)\Big].
```

Let $K$ grow. The first term in the logarithm goes to zero. The second is an average of independent terms and converges to its expectation, by the law of large numbers. All terms stay between fixed positive limits, since the scores are bounded, so the limit may be taken inside the outer expectation (bounded convergence). The result is

```math
\lim_{K\to\infty}\big(L_K-\log K\big)=-\frac1\tau\mathbb{E}\big[f(x)^\top f(y)\big]+\mathbb{E}_x\log\mathbb{E}_{y^-}\Big[e^{f(x)^\top f(y^-)/\tau}\Big].
```

This is the decomposition of Wang and Isola (2020). The first term is **alignment**. Since $\Vert u-v\Vert^2=2-2u^\top v$, a large similarity of the positives is a small distance. The second term is called **uniformity**. With the same identity, $e^{u^\top v/\tau}=e^{1/\tau}e^{-\Vert u-v\Vert^2/(2\tau)}$. Each point is surrounded by a bell-shaped field, and the term measures how strongly the points sit in each other's fields. It is smallest when the points are spread evenly over the sphere. So with many negatives InfoNCE says two sentences: *keep the pairs together, and use the whole sphere.* When a perfectly aligned and perfectly uniform encoder exists, it is the minimum.

One can measure the two parts separately on held-out pictures: the mean of $\Vert f(x)-f(x^+)\Vert^2$, and $\log\mathbb E\thinspace e^{-t\Vert f(x)-f(y)\Vert^2}$ for independent pairs, usually with $t=2$. For the four leaves on the circle the squared distances from A to the others are 2, 2 and 4, so the uniformity is $\log\frac{2e^{-4}+e^{-8}}3=-4.40$. For the two clusters the squared distances are 0, 4 and 4, and it is $\log\frac{1+2e^{-8}}3=-1.10$. Lower is more uniform. The paper found that both numbers agree well with the accuracy on later tasks. But neither knows the labels, so they are warning lamps and not a goal.

**Two consequences for practice.** First, values of InfoNCE for different batch sizes must not be compared. The comparable number is $L_K-\log K$. In the laboratory at the end of the main text (8 dimensions, $\tau=0.5$), $L_K-\log K$ is −0.921 for $K=16$, −1.080 for $K=256$ and −1.090 for $K=4096$, and the limit is −1.091. Second, the training is not independent of the batch size even after this correction. For finite $K$ the loss and its gradient differ from the limit, and the number of false negatives and the statistics of the batch change too.

### When a batch labels the wrong pair as negative

A **false negative** is a pair that the loss pushes apart although the later task treats it as a match. In instance discrimination leaf B is a negative for leaf A, although both are healthy. How often does this happen? If the anchor's class has the share $q$ of the population and the $K$ negatives are drawn at random, each has the probability $q$ of belonging to the class, so on average there are $Kq$ false negatives. With 20 negatives this is 10 for a class that makes up half of the data and 2 for a class with a share of one tenth. For $C$ classes of equal size about one negative in $C$ is false: 10 percent for CIFAR-10. A larger batch does not change this share, but it raises the number. Report how the batches are formed, and compare the results per class if the classes have different sizes.

There are also plain duplicates. If the same item enters a batch twice, or if a picture has two correct captions, the loss punishes a correct answer.

**Several correct answers: what exactly do you want?** An image has two correct captions and one unrelated one. The exponentials of their scores are 3, 2 and 1, with the sum 6. If only the first caption counts as correct, the loss is $-\log(3/6)=\log2$, and raising the score of the second correct caption makes the loss *worse*. There are two ways to repair this. If it is enough to return *some* correct caption, add the probabilities of the correct ones: the loss is $-\log\frac{3+2}6=\log\frac65=0.182$. If *each* correct caption should be found, average their losses: $-\frac12(\log\frac36+\log\frac26)=0.896$. The first can be small when one correct answer takes all the probability. The second keeps charging for every correct answer that receives little, and becomes infinite if one of them receives none. Choose by the task.

**With labels: supervised contrastive learning.** Khosla et al. (2020) use the second way. For anchor $i$, let $P(i)$ be all other examples of the batch with the same class, $\vert P(i)\vert$ their number, and $A(i)$ all other examples of the batch:

```math
\mathcal{L}_i=-\frac{1}{\vert P(i)\vert}\sum_{p\in P(i)}\log\frac{\exp(z_i^\top z_p/\tau)}{\sum_{a\in A(i)}\exp(z_i^\top z_a/\tau)}.
```

They compared this with the version in which the average over the positives stands inside the logarithm, and found that the outside version trains better. The gradients explain why. Outside, each positive $p$ is pulled with the weight $\frac1{\vert P(i)\vert}-p_{ip}$, where $p_{ip}$ is its softmax probability. So every positive has the same target. Inside, the target is shared out in proportion to the present similarity: positives that are already close are pulled most, and the hard ones little.

**Without labels: the debiased loss.** Without labels we cannot remove the false negatives, but we can correct their average effect. Suppose a negative is drawn from the whole data distribution $p$. With probability $\tau^+$ it comes from the anchor's class, with distribution $p^+$, and with probability $1-\tau^+$ from another class, with distribution $p^-$. So $p=\tau^+p^++(1-\tau^+)p^-$. (The letter $\tau^+$ is the usual name for this share and has nothing to do with the temperature.) The loss should contain the average of $e^s$ over the true negatives only. The average over a mixture is the mixture of the averages, so we can solve for the part we want:

```math
\mathbb{E}_{p^-}\big[e^{s(x,y)}\big]=\frac{\mathbb{E}_{p}\big[e^{s(x,y)}\big]-\tau^+\,\mathbb{E}_{p^+}\big[e^{s(x,y)}\big]}{1-\tau^+}.
```

An example: the average over all negatives is 2, the average over same-class examples is 6, and one tenth of the negatives are of the same class. Then the true negatives have the average $(2-0.6)/0.9=1.56$. The ordinary loss would use 2 and push too hard.

Chuang et al. (2020) replace the two averages on the right by sample averages. The difference of two sample averages can come out negative, so they cut it off below at $e^{-1/\tau}$, the smallest value that $e^s$ can take on the sphere. The examples from $p^+$ are further views of the anchor. This assumes that views of one picture are distributed like other pictures of its class, which is not true in general, and the share $\tau^+$ must be guessed. In the laboratory, with 10 equal classes and real same-class examples for $p^+$, the plain average is too large by 14.3 percent, and the corrected one is off by 0.3 percent.

**Hard negatives, on purpose.** The most informative negatives are the similar ones. One can collect them offline: train a first encoder, build a search index of the training items, and take the highest-ranked items that are not marked as matches. Before using them, check with labels or a stronger model whether they are matches after all, because the similar ones are also the most likely false negatives. Refresh the index as the encoder changes, since otherwise its neighbours belong to an old model. Robinson et al. (2021) do it inside the batch. They give a negative the extra weight $e^{\beta s}$, where a larger $\beta$ prefers more similar negatives, and combine this with the debiasing just derived.

**Class proxies.** With labels one can also compare the example with one learned vector per class, a **proxy**, instead of with other examples. With normalized vectors and a softmax this is an ordinary classifier with cosine scores, whose weight vectors are the proxies. It needs no mining. It describes a class badly if the class consists of several separate groups, because one vector cannot stand in several places.

### MoCo: momentum encoders and queues

SimCLR takes its negatives from the batch, so many negatives need a large batch and much memory. MoCo (He et al., 2020) separates the two. It keeps the embeddings of the last batches in a **queue** and uses them as negatives. The queue in the paper holds 65,536 embeddings, while the batch has a few hundred pictures. Embeddings are small, and no gradient flows into the queue, so this is cheap.

The difficulty is that the encoder changes while the queue fills. Old entries were computed by an old encoder, and comparing them with new ones mixes different "languages". MoCo therefore uses two encoders. The **query encoder** with the weights $\theta_q$ embeds the anchors and learns by gradient descent. The **key encoder** with the weights $\theta_k$ embeds the candidates. It receives no gradient and follows slowly:

```math
\theta_k\leftarrow m\,\theta_k+(1-m)\,\theta_q .
```

Such an average is called an **exponential moving average**, EMA, and $m$ is the momentum, 0.999 by default. In the paper's test, $m=0.999$ gave 59.0 percent in the linear evaluation, $m=0.9$ gave 55.2, and with $m=0$ the training failed. The queue trades a large number of negatives against their age.

### What an EMA teacher remembers

The same average appears later in BYOL, DINO and the JEPA models, so let us see what it contains. Insert the update into itself:

```math
\theta_k^{(t)}=(1-m)\big(\theta_q^{(t)}+m\,\theta_q^{(t-1)}+m^2\theta_q^{(t-2)}+\dots\big)+(\text{a rest of the start, which decays like }m^t).
```

The weights of the student from $a$ steps ago enter with the weight $(1-m)m^a$. These weights sum to one. They form a geometric distribution of the age, and its mean is $m/(1-m)$. The weight falls to one half after $\ln0.5/\ln m$ steps.

| Momentum $m$ | Mean age in steps | Half-life in steps |
| --- | --- | --- |
| 0.99 | 99 | 69 |
| 0.996 | 249 | 173 |
| 0.999 | 999 | 693 |

So the slow encoder is an average of recent weights. This makes it smoother. It is not the same as averaging the *predictions* of the recent networks, because a network is not linear in its weights, and there is no guarantee that it is better. BYOL starts with $m_0=0.996$ and raises it to 1 along a cosine, $m_t=1-(1-m_0)\big(\cos(\pi t/T)+1\big)/2$, where $T$ is the number of training steps. At $t=0$ this is $m_0$, at $t=T$ it is 1, and the target becomes calmer towards the end. Do not confuse this average of *weights* with the momentum of an optimizer, which averages *gradients*. In a program the update must run without gradient tracking, and the buffers of batch normalization need a decision of their own: copy them or average them.

### Distributed contrastive learning

A batch of 4,096 pictures is spread over many devices, but the loss needs every anchor against every candidate. Let there be $R$ devices, called **ranks**, and let each hold $b$ anchors $u_i$ with their positives $v_i$. The scores are $u_i^\top v_j/\tau$ for all $Rb$ candidates $j$. The global loss is the mean over all anchors, $L=\frac1{Rb}\sum_i\ell_i$, with $\ell_i=-\log p_{ii}$ and $p_{ij}=e^{u_i^\top v_j/\tau}/\sum_ke^{u_i^\top v_k/\tau}$.

Which gradient must arrive at one candidate $v_j$? It takes part in the softmax of *every* anchor. From "probability minus target", and because the score of $(i,j)$ depends on $v_j$ through $u_i/\tau$,

```math
\frac{\partial L}{\partial v_j}=\frac{1}{Rb\,\tau}\sum_{i=1}^{Rb}\big(p_{ij}-\mathbf 1[i=j]\big)u_i .
```

The anchors $u_i$ sit on all ranks, but the graph that produced $v_j$ exists on one rank only. In the forward pass every rank collects all candidates, an operation called **all-gather**. In the backward pass the pieces of the gradient for $v_j$ from all ranks must be summed and sent to the rank that owns $v_j$. This is called **reduce-scatter**, and it is the backward operation of a *differentiable* all-gather. Let rank $r$ compute the mean loss $L_r$ of its own $b$ anchors. Then $L=\frac1R\sum_rL_r$. The usual data-parallel wrapper averages the parameter gradients over the $R$ ranks. The sum by the reduce-scatter and this average together give exactly $\partial L/\partial\theta$.

Now the classic mistake. The plain gathering function of PyTorch, `torch.distributed.all_gather`, returns tensors without a gradient path. Then the rank that owns $v_j$ gets the push from its own anchors only. The push from the anchors on the other ranks is lost. The value of the loss is still correct, so nothing looks wrong in the logs. A second loss in the other direction does not repair it. The version in `torch.distributed.nn.functional` has the correct backward pass. In the laboratory, with four simulated ranks of eight pairs, the differentiable version agrees with a single process up to $1.9\times10^{-7}$, and the detached one is wrong by 21.4 percent.

A second trap is the scale. If each rank *sums* over its anchors, or divides by the global batch while the wrapper averages as well, the gradient is wrong by a constant factor such as $R$ or $b$. The remedy for all such errors is the same: compare the gradient of two simulated ranks with the gradient of one process on a small batch.

**Memory of the similarity matrix.** The matrix has $Rb\times Rb$ entries, so its memory grows with the square of the global batch. It can be processed in blocks without changing the result. For one anchor we need $\log\sum_je^{s_j}$. Keep a running maximum $m$ and a running sum $a=\sum e^{s_j-m}$ of the scores seen so far. For a new block $B$ set

```math
m'=\max\big(m,\max_{j\in B}s_j\big),\qquad a'=a\,e^{m-m'}+\sum_{j\in B}e^{s_j-m'},
```

and at the end return $m+\log a$. Check the rule: before the update the true sum is $ae^m$, and after it $a'e^{m'}=ae^m+\sum_{j\in B}e^{s_j}$, as it should be. The factor avoids numbers that are too large for the computer. In the backward pass one recomputes the probabilities of each block from the saved result, as FlashAttention does for attention (Chapter 39). Alternatively each rank keeps only a slice of the candidates. Then the ranks exchange, per anchor, only the maximum, the sum and the score of the positive. Both ways change the cost and not the loss.

### Large batches in small memory: accumulation loses negatives

For ordinary losses one simulates a large batch by **gradient accumulation**: compute the gradients of several small batches one after another and add them (Chapter 40). For a contrastive loss this gives another result. With 64 pairs in 8 parts of 8, each anchor sees 7 negatives and not 63. The loss is not a sum over examples, because every example appears in the denominators of the others.

**Gradient caching** (Gao et al., 2021) gives the exact result with little memory. It uses the chain rule in two stages. First, compute all embeddings part by part without storing the graphs. Second, compute the full loss on these embeddings and its gradient $g_i=\partial L/\partial z_i$ for each of them. This needs only the small matrix of embeddings. Third, encode each part once more, now with its graph, and send the stored $g_i$ backwards into the encoder. The total gradient is $\sum_i(\partial z_i/\partial\theta)^\top g_i$, which is exactly the chain rule for the full batch. The price is a second forward pass.

```python
# Large contrastive batches in small memory: accumulation versus caching.
import torch
import torch.nn as nn
import torch.nn.functional as F

def flat_gradient(model):
    return torch.cat([p.grad.flatten() for p in model.parameters()])

def batch_loss(za, zb, tau=0.1):
    za, zb = F.normalize(za, dim=1), F.normalize(zb, dim=1)
    return F.cross_entropy(za @ zb.T / tau, torch.arange(len(za)))

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(20, 32), nn.Tanh(), nn.Linear(32, 8))
xa = torch.randn(64, 20)
xb = xa + 0.5 * torch.randn(64, 20)

# Reference: all 64 pairs in one graph.
batch_loss(model(xa), model(xb)).backward()
full = flat_gradient(model)

# Plain accumulation: eight small batches, each with 7 negatives.
model.zero_grad()
for a, b in zip(xa.split(8), xb.split(8)):
    (batch_loss(model(a), model(b)) / 8).backward()
accumulated = flat_gradient(model)

# Gradient caching, step 1: embeddings of all pairs without a graph.
with torch.no_grad():
    za = torch.cat([model(a) for a in xa.split(8)])
    zb = torch.cat([model(b) for b in xb.split(8)])
# Step 2: the gradient of the full loss at the embeddings only.
za.requires_grad_()
zb.requires_grad_()
batch_loss(za, zb).backward()
# Step 3: encode again with a graph and pull the stored gradients back.
model.zero_grad()
for x, grad in ((xa, za.grad), (xb, zb.grad)):
    for part, g in zip(x.split(8), grad.split(8)):
        model(part).backward(gradient=g)
cached = flat_gradient(model)

def error(g):
    return ((g - full).norm() / full.norm()).item()

print(f"relative error, plain accumulation: {error(accumulated):.3f}")
print(f"relative error, gradient caching:   {error(cached):.1e}")
assert error(cached) < 1e-5 < error(accumulated)
```

| Method for 64 pairs in 8 parts | Relative error of the gradient |
| --- | --- |
| plain accumulation, 7 negatives per anchor | 0.676 |
| gradient caching, 63 negatives per anchor | $2\times10^{-7}$ |

The method has two conditions. The second pass must reproduce the first, so the random state of dropout has to be saved and restored. And layers that mix the batch, such as batch normalization, see only the small part.

### Other forms of the contrastive loss

**Sigmoid loss.** SigLIP (Zhai et al., 2023) replaces the softmax by one yes-or-no question per pair: do $u_i$ and $v_j$ belong together? With the learned scale $t$ and the learned offset $c$ the loss of a pair is $-\log\sigma\big(y_{ij}(t\thinspace u_i^\top v_j+c)\big)$, where $\sigma$ is the logistic function and $y_{ij}$ is 1 for a match and −1 otherwise. No sum over all candidates is needed, so the pairs can be processed in blocks on different devices. The offset is important because a batch of $N$ pairs has $N$ matches and $N^2-N$ non-matches. The authors report that the benefit of larger batches fades quickly, and that a batch of 32,000 pairs is sufficient. Chapter 26 treats the multimodal use.

**Decoupled loss.** In InfoNCE all gradients of an anchor are multiplied by $1-p_+$. With few negatives the positive is found easily, $p_+$ is near one, and the learning nearly stops. Yeh et al. (2022) remove the positive from the denominator. The loss becomes $-s_++\log\sum_{k}e^{s_k^-}$, and the factor disappears. They report 68.2 percent on ImageNet with batches of 256 and 200 epochs, 6.4 points more than their SimCLR baseline.

**Beyond pictures.** The loss is the same wherever pairs exist. In SimCSE (Gao et al., 2021) the two views of a sentence are the same sentence passed twice through a network with dropout; the authors report that dropout is all the augmentation needed and that removing it leads to collapse. In CURL (Srinivas, Laskin and Abbeel, 2020) the two views are random crops of the pictures that a reinforcement-learning agent sees (Chapter 152). In wav2vec 2.0 (Baevski et al., 2020) parts of a speech signal are masked, and the network must pick the right hidden segment among wrong ones. In retrieval, question and document form a pair (Chapter 34), and in CLIP, image and caption (Chapter 26).

## Non-contrastive methods

Negatives cost memory and are sometimes false. Can we learn from positive pairs alone? The alignment loss by itself collapses. The methods of this section keep only positive pairs and use one of three devices against collapse: an asymmetry between the two branches, a rule that all outputs must be used equally, or a direct penalty on the statistics of the embeddings.

### BYOL and SimSiam: asymmetry and stop-gradient

BYOL, "bootstrap your own latent" (Grill et al., 2020), has two networks. The **online network** with the weights $\theta$ consists of an encoder, a projection head and one more small network $q$, the **predictor**. The **target network** with the weights $\xi$ has an encoder and a projection head, but no predictor. Its weights are an EMA of the online weights. For two views $v$ and $v'$ of a picture, let $z_\theta(v)$ be the online output before the predictor and $z_\xi(v')$ the target output. The online network predicts the target:

```math
\mathcal{L}=\Big\Vert\overline{q(z_\theta(v))}-\overline{z_\xi(v')}\Big\Vert^2=2-2\frac{q(z_\theta(v))^\top z_\xi(v')}{\Vert q(z_\theta(v))\Vert\, \Vert z_\xi(v')\Vert}.
```

The bars mean division by the length. Then the two views change roles and the losses are added. Gradients flow only into the online network. The target is treated as if it were a fixed label. This blocking is called **stop-gradient**, written $\mathrm{sg}(\cdot)$, and in PyTorch it is `.detach()`.

The strange point is that a constant output would have loss zero, and still the training does not go there. SimSiam (Chen and He, 2021) removed as much as possible to find the reason. It has no EMA: both branches use the same weights. With the predictor and the stop-gradient it reached 67.7 percent in the linear evaluation after 100 epochs. Without the stop-gradient it collapsed at once and stayed at 0.1 percent, which is guessing. Without the predictor it failed as well. So the EMA is helpful and not necessary, but the other two are.

For BYOL one suspected that batch normalization in the heads secretly brings in the other pictures of the batch as negatives. Richemond et al. (2020) replaced it by normalizations that do not look at the batch, and reached 73.9 percent against 74.3. So this explanation does not hold.

Two extreme settings in BYOL's ablation are instructive. If the target never changes and is a random network, the online network that learns to predict it reaches 18.8 percent, although the random network itself has only 1.4. Predicting random features already teaches something, and a target that slowly improves can be climbed like a staircase. If the target equals the online network at every step ($m=0$, with a stop-gradient but without retuning the predictor), the result was 0.3 percent.

### Why the stop-gradient prevents collapse: one number per network

A model with one number per network explains all these ablations. The input $x$ is a number with mean 0 and variance 1. The views are $x_1=x+n_1$ and $x_2=x+n_2$ with independent disturbances of variance $v$, which stand for the augmentation. So $\mathbb E[x_1^2]=1+v$ and $\mathbb E[x_1x_2]=1$. The encoder multiplies by $w$ and the predictor by $p$. The loss of SimSiam without normalization is

```math
\mathcal L=\tfrac12\,\mathbb E\big(p\,w\,x_1-\mathrm{sg}(w)\,x_2\big)^2 .
```

**With stop-gradient.** Differentiate for $p$, with $w x_1$ as the input of the predictor: $\partial\mathcal L/\partial p=\mathbb E[(pwx_1-wx_2)\thinspace wx_1]=w^2\big((1+v)p-1\big)$. Differentiate for the $w$ in the first term only, because the second is blocked: $\mathbb E[(pwx_1-wx_2)\thinspace px_1]=pw\big((1+v)p-1\big)$. Gradient descent with a small step size, with weight decay of strength $\eta$ on both numbers, follows

```math
\dot p=w^2\big(1-(1+v)p\big)-\eta p,\qquad
\dot w=p\,w\big(1-(1+v)p\big)-\eta w .
```

The dot means the change per unit of time. First take $\eta=0$. While $p$ is positive and smaller than $\frac1{1+v}$, both $p$ and $w$ *grow*. They stop when $p=\frac1{1+v}$. This is the best linear prediction of one view from the other, and there the encoder is not zero. The point $w=0$ has loss zero too, but nothing pulls the system towards it.

How large does $w$ become? Multiply the first equation by $2p$ and the second by $2w$. The first terms on the right are the same, so $\frac{d}{dt}(p^2-w^2)=-2\eta(p^2-w^2)$. The difference between $p^2$ and $w^2$ is constant without weight decay, and dies out with it. If both start small, $w^2=p^2$ all the time. For $v=0.25$ the end point is $p=1/1.25=0.8$ and $w^2=0.64$.

**Without stop-gradient.** Now the loss is an ordinary function, $\mathcal L=\frac12w^2\big((1+v)(p^2+1)-2p\big)$. The bracket is smallest at $p=\frac1{1+v}$, and there it is $(1+v)-\frac1{1+v}$, which is positive for every $v>0$. So whatever $p$ does, $\dot w=-w\times(\text{a positive number})$. The encoder shrinks to zero. This is collapse, and the predictor cannot stop it.

**Without predictor.** Set $p=1$ and keep the stop-gradient. Then $\dot w=w\big(1-(1+v)\big)=-vw$. The encoder shrinks again. The predictor is needed because the best prediction of a noisy target is *smaller* than the target. Without $p$, the encoder itself has to become smaller to make a good prediction, and the target follows it down, step by step. With $p$, the predictor takes over this shrinking and the encoder is free to grow.

**With weight decay.** Set $w^2=p^2$ in the first equation: $\dot p=p\big[p\big(1-(1+v)p\big)-\eta\big]$. The rest points are $p=0$ and the two solutions of $(1+v)p^2-p+\eta=0$,

```math
p_\pm=\frac{1\pm\sqrt{1-4\eta(1+v)}}{2(1+v)} .
```

Between $p_-$ and $p_+$ the bracket is positive and $p$ grows to $p_+$. Below $p_-$ it is negative and $p$ falls to zero. So collapse *is* a stable end point here, for a start that is too small. And for $\eta>\frac1{4(1+v)}$ there are no solutions, and everything collapses. For $v=0.25$ and $\eta=0.1$ we get $p_-=0.117$ and $p_+=0.683$, and the largest allowed decay is 0.2.

```python
# One-number SimSiam: encoder w, predictor p, augmentation variance v.
import math

def simsiam(p, w, v=0.25, decay=0.0, stop=True, learn_p=True,
            rate=0.01, steps=20000):
    """Gradient descent on 0.5 E (p w x1 - w x2)^2 with E x1 x2 = 1."""
    a = 1 + v
    for _ in range(steps):
        error = p * a - 1
        grad_p = w * w * error + decay * p
        # Pull through the prediction p w x1.
        grad_w = p * w * error + decay * w
        if not stop:
            # Pull through the target w x2.
            grad_w += w * (a - p)
        if learn_p:
            p -= rate * grad_p
        w -= rate * grad_w
    return p, w

a = 1.25
print("best predictor 1/(1+v):", 1 / a)
runs = [
    ("stop-gradient and predictor", dict(p=0.1, w=0.1)),
    ("no stop-gradient", dict(p=0.1, w=0.1, stop=False)),
    ("no predictor (p fixed at 1)", dict(p=1.0, w=0.5, learn_p=False)),
    ("weight decay 0.1, start 0.10", dict(p=0.10, w=0.10, decay=0.1)),
    ("weight decay 0.1, start 0.15", dict(p=0.15, w=0.15, decay=0.1)),
    ("weight decay 0.25, start 1", dict(p=1.0, w=1.0, decay=0.25)),
]
for name, setting in runs:
    p, w = simsiam(**setting)
    print(f"{name:30s} p = {p:.4f}   w^2 = {w * w:.4f}")
root = math.sqrt(1 - 4 * 0.1 * a)
print("fixed points for decay 0.1:", round((1 - root) / (2 * a), 4),
      round((1 + root) / (2 * a), 4), "  largest decay:", 1 / (4 * a))
```

| Setting ($v=0.25$) | Final $p$ | Final $w^2$ |
| --- | --- | --- |
| stop-gradient and predictor | 0.800 | 0.640 |
| no stop-gradient | 0.104 | 0.000 |
| no predictor | 1 (fixed) | 0.000 |
| weight decay 0.1, start at 0.10 | 0.000 | 0.000 |
| weight decay 0.1, start at 0.15 | 0.683 | 0.466 |
| weight decay 0.25, start at 1 | 0.000 | 0.000 |

**From one number to matrices.** Tian, Chen and Ganguli (2021) analyse linear networks with matrices, under symmetry assumptions. They show that the directions of the predictor gradually line up with the main directions of the embeddings. After that, each direction follows its own copy of the equations above. (BYOL adds one more equation for the slow target.) This explains dimensional collapse too: with weight decay, a direction with a strong disturbance $v$ has $\eta>\frac1{4(1+v)}$ and dies, while a direction with little disturbance survives. The weight decay thus acts as a filter for features that are stable between views. Their method DirectPred sets the predictor directly from the statistics of its input, without training it. Chen and He offer another reading: SimSiam alternates between two problems, like the EM algorithm. One step fixes the targets and improves the predictions, the next step renews the targets. Halvagal, Laborieux and Zenke (2023) show that with cosine similarity, too, the predictor works like a hidden regularizer of the variance.

What does this establish? The equations are exact for this small model. For deep networks they are a plausible mechanism that agrees with the ablations, not a proof.

### DINO: self-distillation with centering and sharpening

DINO (Caron et al., 2021) also has a student and an EMA teacher, but compares probability distributions instead of vectors. Each network ends in $K$ outputs, for example 65,536. We can think of them as $K$ groups, called **prototypes**, and of the softmax over them as a soft answer to "which group does this picture belong to?" Nobody says what the groups mean. The student should give the same answer as the teacher on another view:

```math
\mathcal{L}=-\sum_{k=1}^KP_t(x)_k\log P_s(x')_k,\qquad P_t=\mathrm{softmax}\Big(\frac{g_t(x)-c}{\tau_t}\Big),\quad P_s=\mathrm{softmax}\Big(\frac{g_s(x')}{\tau_s}\Big).
```

Here $g_t(x)$ and $g_s(x')$ are the $K$ outputs before the softmax, called logits, of the teacher and of the student. The vector $c$ is the **centre**, a running mean of the teacher's logits. The teacher's temperature $\tau_t$ rises from 0.04 to 0.07 at the start of the training, and the student's is $\tau_s=0.1$. The teacher sees two large crops, the student also several small ones. This is called **multi-crop**, and it forces the student to guess the whole from a part. As before, no gradient flows into the teacher.

### DINO: what centring and sharpening each prevent

The student copies the teacher, so ask what the teacher can do wrong. There are two collapses. It can put *every* picture into the same group. Or it can answer "all groups equally" for every picture. In both cases the answer does not depend on the picture.

Two averages separate these cases. The first is the mean entropy of the single answers, $\bar H=\frac1B\sum_bH(P_t(x_b))$, for a batch of $B$ pictures. It is small when the answers are confident. The second is the entropy $H(\bar P)$ of the mean answer $\bar P=\frac1B\sum_bP_t(x_b)$. It is large when all groups are used. Their difference is the mutual information between the picture and its group, for the pictures in the batch:

```math
I(x;k)=H(\bar P)-\bar H .
```

It is at most $\log K$. If all pictures are in one group, both entropies are 0. If all answers are uniform, both are $\log K$. The information is zero in both collapses. We need a small $\bar H$ and a large $H(\bar P)$.

Take three pictures and three groups, with teacher logits $(2.2,0,0)$, $(2,0.2,0)$ and $(2,0,0.2)$. All three prefer group 1 strongly, but each has a small preference of its own. *Sharpening only*, with $\tau_t=0.1$: all three answers are $(1,0,0)$ up to rounding, and $I=0$. *Centring only*, with temperature 1: subtract the mean $(2.067,0.067,0.067)$. What remains is $0.133$ for the picture's own group and $-0.067$ for the others. The softmax gives 0.379, 0.310 and 0.310, nearly uniform. $\bar H=1.094$, $H(\bar P)=1.099$ and $I=0.005$. *Both*: dividing the same remainders by 0.1 gives 0.787, 0.107 and 0.107. Now $\bar H=0.666$, $H(\bar P)=1.099$ and $I=0.43$. Centring removes what all pictures share, and sharpening enlarges what is left.

The laboratory does the same with 4,096 random logits and 64 groups:

| Teacher | $\bar H$ | $H(\bar P)$ | $I=H(\bar P)-\bar H$ |
| --- | --- | --- | --- |
| sharpening only | 0.04 | 0.53 | 0.49 |
| centring only | 4.04 | 4.16 | 0.12 |
| both | 0.34 | 4.15 | 3.81 |

The largest possible value is $\log64=4.16$. Centring makes a balanced use of the groups likely, but does not enforce it. If one group is chosen by half of the batch with moderate logits and by the other half not at all, subtracting the mean does not make the shares equal. In DINO, $c$ is itself an average over many batches, $c\leftarrow\mu c+(1-\mu)\frac1B\sum_bg_t(x_b)$, so that it depends little on the present batch. Log both entropies during training. They show which of the two collapses is beginning.

DINO is one of the methods that made vision transformers trained without labels popular. The authors report that the attention maps outline the objects in a picture, and that the features work well in a simple nearest-neighbour classifier, with 78.3 percent on ImageNet for a small model.

### Clustering objectives: Sinkhorn equipartition and the KoLeo regulariser

**Balanced assignments.** SwAV (Caron et al., 2020) came before DINO and enforces the balance exactly. It computes the scores $S_{bk}$ between the $B$ embeddings of a batch and $K$ prototypes. For each view it computes an assignment $Q$ of the batch to the prototypes, and the other view must predict it. The assignment is chosen to agree with the scores, under the condition that each prototype receives the same total share of the batch:

```math
\max_{Q\ge0}\ \sum_{b,k}Q_{bk}S_{bk}+\varepsilon H(Q)\quad\text{subject to}\quad \sum_kQ_{bk}=\tfrac1B\ \text{ for all }b,\qquad \sum_bQ_{bk}=\tfrac1K\ \text{ for all }k.
```

$H(Q)=-\sum Q_{bk}\log Q_{bk}$ is an entropy, and $\varepsilon>0$ decides how soft the assignment is. This is a transport problem: the mass $1/B$ of each picture must be carried to prototypes that each take exactly $1/K$. Set the derivative of the Lagrange function to zero (Exercise 25.11), and the solution has the form $Q_{bk}=u_b\thinspace e^{S_{bk}/\varepsilon}\thinspace v_k$. We only need the numbers $u_b$ and $v_k$. The **Sinkhorn–Knopp** method finds them by turns: scale the columns so that each sums to $1/K$, then scale the rows so that each sums to $1/B$, and repeat.

One round by hand. Two pictures, two prototypes, and $e^{S/\varepsilon}$ has the rows $(8,1)$ and $(4,2)$: both prefer prototype 1. The column sums are 12 and 3. Scaling each column to $\frac12$ gives the rows $(0.333,0.167)$ and $(0.167,0.333)$. The row sums are $\frac12$ and $\frac12$, so we are already done. The second picture is assigned mostly to prototype 2, because the first one wants prototype 1 *more*. A softmax would have sent both to prototype 1. DINOv2 and DINOv3 use Sinkhorn steps in place of centring for the teacher.

**KoLeo: keep neighbours apart.** DINOv2 adds a small term that spreads the normalized embeddings of a batch of $n$ pictures:

```math
\mathcal L_{\mathrm{KoLeo}}=-\frac1n\sum_{i=1}^n\log\min_{j\ne i}\Vert z_i-z_j\Vert .
```

Each point is pushed away from its nearest neighbour only. If the distance is halved, the loss of this point grows by $\log2$, so very close pairs feel a strong push. The name points to an estimator of entropy by Kozachenko and Leonenko. The idea behind it is simple. Around point $i$, the nearest of $n-1$ others is at the distance $\rho_i$. So the density there is about $\frac{1}{n\thinspace V_d\thinspace \rho_i^d}$, where $V_d$ is the volume of the unit ball in $d$ dimensions. The entropy is the mean of minus the log-density, about $\log n+\log V_d+\frac dn\sum_i\log\rho_i$. The exact formula replaces $\log n$ by $\psi(n)-\psi(1)$, where $\psi$ is the digamma function, a correction for the randomness of the nearest distance. So minimizing KoLeo maximizes an estimate of the entropy of the embeddings. The term comes from Sablayrolles et al. (2019), who used it to spread vectors for search.

### Redundancy reduction: Barlow Twins and VICReg

The third device writes the wish directly into the loss: *the outputs must vary, and they must not all say the same.*

**Barlow Twins** (Zbontar et al., 2021) takes the embeddings $Z^A$ and $Z^B$ of the two views, for $N$ pictures and $d$ outputs. It standardizes each column over the batch, so that each output has mean 0 and variance 1, and computes the $d\times d$ matrix of correlations between the outputs of the two views, $C_{ij}=\frac1N\sum_nz^A_{n,i}z^B_{n,j}$. The loss asks for the identity matrix:

```math
\mathcal{L}=\sum_i(1-C_{ii})^2+\lambda\sum_{i\neq j}C_{ij}^2.
```

The first sum wants each output to agree between the views. The second wants different outputs to be uncorrelated, so that they carry different information. A constant output has standard deviation zero and cannot be standardized, and an output of pure noise has $C_{ii}\approx0$. Neither reaches the minimum. The second sum has $d(d-1)$ terms and the first only $d$, so $\lambda$ must be small. The paper uses 0.005.

**VICReg** (Bardes, Ponce and LeCun, 2022) writes three separate terms for the embeddings $Z$ and $Z'$ of the two views:

```math
\mathcal{L}=\lambda\underbrace{\frac1N\sum_n\Vert z_n-z'_n\Vert^2}_{\text{invariance}}+\mu\underbrace{\big[v(Z)+v(Z')\big]}_{\text{variance}}+\nu\underbrace{\big[c(Z)+c(Z')\big]}_{\text{covariance}},
```

```math
v(Z)=\frac1d\sum_{j=1}^d\max\Big(0,\gamma-\sqrt{\mathrm{Var}(z_{\cdot j})+\epsilon}\Big),\qquad
c(Z)=\frac1d\sum_{i\neq j}\mathrm{Cov}(Z)_{ij}^2 .
```

The variance term asks that each output $j$ has a standard deviation of at least $\gamma=1$. Above that it is silent. The covariance term asks that different outputs are uncorrelated. The small $\epsilon=10^{-4}$ keeps the root differentiable. The paper uses the weights $\lambda=\mu=25$ and $\nu=1$.

Try it on the leaves with one output $w_1s+w_2l$. The invariance term is $4w_2^2$, so $w_2=0$. Inside one view the light is constant and $s$ has the variance 2.5, so the standard deviation is $1.58\vert w_1\vert$. The variance term is zero as soon as $\vert w_1\vert\ge0.632$. So the loss now rejects the constant encoder, and the leaf's spots survive. With two outputs, both could copy the spots. Then the covariance term objects, because the two outputs are perfectly correlated. There is no second feature to learn here, since the light varies within the pairs.

Both terms are needed. Without the variance term, the covariance is zero for a constant output. Without the covariance term, all outputs can be copies of one feature.

### Redundancy reduction and the spectrum

How do these terms act on dimensional collapse? Suppose the two views agree perfectly and each output is standardized. Then $C$ is the ordinary correlation matrix of the outputs. It is symmetric, its eigenvalues are not negative, and at most $r$ of them, $\lambda_1,\dots,\lambda_r$, are positive, where $r$ is the rank of the embeddings. The diagonal consists of ones, so $\sum_i\lambda_i=d$. The sum of all squared entries of a symmetric matrix equals the sum of its squared eigenvalues. The $d$ ones on the diagonal contribute $d$. Therefore the penalty is $\sum_i\lambda_i^2-d$. For $r$ numbers with a given sum, the sum of squares is smallest when they are equal (this is the Cauchy–Schwarz inequality), and then it is $r(d/r)^2=d^2/r$. So

```math
\sum_{i\neq j}C_{ij}^2\ \ge\ \frac{d^2}{r}-d= d\Big(\frac dr-1\Big).
```

An embedding of rank $r< d$ must pay at least this price, and only fully uncorrelated outputs ($C=I$) pay nothing. In the laboratory with $d=32$, rank 16 pays 66.7 (the bound is 32) and rank 4 pays 278.6 (the bound is 224). A full-rank embedding with random correlations pays 32.8, although its bound is 0. So the penalty also sees unequal eigenvalues.

**A small batch cannot satisfy both VICReg terms.** The rows of a centred batch of $N$ examples sum to zero, so the covariance matrix has rank at most $N-1$. If $d>N-1$, it cannot be a diagonal matrix with positive entries, because such a matrix has rank $d$. For example take two examples with two outputs. The centred rows are $(a,b)$ and $(-a,-b)$. The sample covariance, with the divisor $N-1=1$, has the entries $2a^2$ and $2b^2$ on the diagonal and $2ab$ beside it. If both variances are positive, the covariance is not zero. If the covariance is zero, one output is constant. The two terms work against each other until the batch is large enough. For the same reason, several devices should compute these statistics together.

**Why a hinge on the standard deviation and not on the variance?** Let $V$ be the variance of an output. The derivative of $\sqrt{V+\epsilon}$ for $V$ is $\frac1{2\sqrt{V+\epsilon}}$, which becomes large when the output has nearly collapsed. For a single value $z_n$ the chain rule multiplies this by $2(z_n-\bar z)/(N-1)$. For $V$ clearly larger than $\epsilon$, the product has a size that does not depend on the scale: the push stays constant as the output shrinks. With a hinge on $V$ itself it would fade together with $z_n-\bar z$. At exact collapse $z_n-\bar z=0$ and the gradient is zero in both versions. So the term makes collapse unattractive, but a network that is already exactly constant would not be pushed out of it.

### A unified view

The two families look different. Contrastive losses compare *examples* (rows of $Z$), and the last methods compare *outputs* (columns). But the two are linked. For any matrix, $\Vert ZZ^\top\Vert_F^2=\Vert Z^\top Z\Vert_F^2$, where the squared norm $\Vert\cdot\Vert_F^2$ is the sum of all squared entries, because both are the sum of the fourth powers of the singular values. The left side contains all dot products between examples, which a contrastive loss wants to be small. The right side contains all products between outputs, which a covariance penalty wants to be small. If all rows have length one, the diagonal of $ZZ^\top$ is fixed. So pushing examples apart and decorrelating outputs become nearly the same demand. Garrido et al. (2023) develop this into an equivalence under limited assumptions. They also show in experiments that SimCLR reaches the level of VICReg with careful tuning of the hyperparameters. Balestriero and LeCun (2022) relate both families to classical spectral methods.

### An honest small experiment

What happens in a real training? We take the 1,797 handwritten digits of $8\times8$ pixels that come with scikit-learn. To make the task harder, each digit is placed at a random position on a canvas of $12\times12$ pixels, with random brightness and noise. Two such placements are the two views. The encoder is a small network with two layers. It is trained for 600 steps on 1,000 digits without labels. Then we freeze it and measure: the accuracy of a classifier that lets the 10 nearest training images vote (k-NN), a linear probe with 1,000 labels, and a linear probe with only 50 labels, five per digit. The strength of the probe's penalty is chosen on 300 validation digits, and the accuracy is measured on 497 others. Two baselines are important: the raw pixels, and the same network with random weights. All learned models are repeated with five seeds.

```python
# Self-supervised training on small digit images, five seeds, CPU only.
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits

digits = load_digits()
order = np.random.default_rng(0).permutation(len(digits.images))
images = torch.tensor(digits.images[order] / 16.0, dtype=torch.float32)
labels = digits.target[order]
TRAIN, VAL, TEST = slice(0, 1000), slice(1000, 1300), slice(1300, None)

def random_view(x, g):
    """Put each 8x8 digit at a random place on a 12x12 canvas and add noise."""
    n = len(x)
    brightness = 0.6 + 0.8 * torch.rand(n, 1, 1, generator=g)
    canvas = torch.zeros(n, 12, 12)
    corner = torch.randint(0, 5, (n, 2), generator=g)
    row = corner[:, :1, None] + torch.arange(8)[None, :, None]
    col = corner[:, 1:, None] + torch.arange(8)[None, None, :]
    canvas[torch.arange(n)[:, None, None], row, col] = brightness * x
    return (canvas + 0.1 * torch.randn(n, 12, 12, generator=g)).flatten(1)

def mlp(*sizes):
    layers = []
    for a, b in zip(sizes[:-2], sizes[1:-1]):
        layers += [nn.Linear(a, b), nn.BatchNorm1d(b), nn.ReLU()]
    return nn.Sequential(*layers, nn.Linear(sizes[-2], sizes[-1]))

def contrastive(z1, z2, tau=0.2):
    z1, z2 = F.normalize(z1, dim=1), F.normalize(z2, dim=1)
    target = torch.arange(len(z1))
    scores = z1 @ z2.T / tau
    return (F.cross_entropy(scores, target)
            + F.cross_entropy(scores.T, target)) / 2

def vicreg_loss(z1, z2):
    loss = 25 * F.mse_loss(z1, z2)
    for z in (z1, z2):
        z = z - z.mean(0)
        loss = loss + 25 * F.relu(1 - (z.var(0) + 1e-4).sqrt()).mean()
        cov = z.T @ z / (len(z) - 1)
        off = cov - torch.diag(torch.diag(cov))
        loss = loss + off.pow(2).sum() / z.shape[1]
    return loss

def pretrain(method, seed, steps=600, batch=256):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(1000 + seed)
    encoder = nn.Sequential(mlp(144, 256, 128), nn.BatchNorm1d(128), nn.ReLU())
    head = mlp(128, 128, 64)
    predictor = mlp(64, 32, 64)
    params = [*encoder.parameters(), *head.parameters(),
              *predictor.parameters()]
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-4)
    for _ in range(0 if method == "random" else steps):
        x = images[TRAIN][torch.randint(0, 1000, (batch,), generator=g)]
        z1 = head(encoder(random_view(x, g)))
        z2 = head(encoder(random_view(x, g)))
        if method == "InfoNCE":
            loss = contrastive(z1, z2)
        elif method == "VICReg":
            loss = vicreg_loss(z1, z2)
        else:
            stop = method != "SimSiam, no stop-gradient"
            guess = nn.Identity() if "no predictor" in method else predictor
            t1, t2 = (z1.detach(), z2.detach()) if stop else (z1, z2)
            loss = -(F.cosine_similarity(guess(z1), t2).mean()
                     + F.cosine_similarity(guess(z2), t1).mean()) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
    if method == "random":
        # Set the running statistics of batch normalization, nothing else.
        for _ in range(100):
            head(encoder(random_view(images[TRAIN], g)))
    return encoder.eval(), head.eval()

def knn_accuracy(train, y, test, y_test, k=10):
    s = F.normalize(test, dim=1) @ F.normalize(train, dim=1).T
    votes = torch.tensor(y)[s.topk(k, dim=1).indices]
    return (votes.mode(dim=1).values.numpy() == y_test).mean()

def probe_accuracy(train, y, val, y_val, test, y_test):
    """Linear least squares on one-hot labels with a penalty on the weights.
    The strength of the penalty is chosen on the validation images."""
    mean, std = train.mean(0), train.std(0) + 1e-6
    train, val, test = [((q - mean) / std).double() for q in (train, val, test)]
    onehot = F.one_hot(torch.tensor(y), 10).double()
    centred = onehot - onehot.mean(0)
    best = (-1.0, 0.0)
    for strength in (1.0, 10.0, 100.0, 1000.0, 10000.0):
        A = train.T @ train + strength * torch.eye(train.shape[1]).double()
        W = torch.linalg.solve(A, train.T @ centred)
        def score(q, answer):
            guess = (q @ W + onehot.mean(0)).argmax(1).numpy()
            return (guess == answer).mean()
        result = (score(val, y_val), score(test, y_test))
        best = max(best, result, key=lambda pair: pair[0])
    return best[1]

def spread_and_rank(z):
    z = F.normalize(z, dim=1)
    s = torch.linalg.svdvals(z - z.mean(0))
    p = s / s.sum()
    rank = torch.exp(-(p * torch.log(p + 1e-12)).sum()).item()
    return z.std(0).mean().item(), rank

def evaluate(method, seed):
    g = torch.Generator().manual_seed(77)
    views = random_view(images, g)
    if method == "pixels":
        h = z = views
    else:
        encoder, head = pretrain(method, seed)
        with torch.no_grad():
            h = encoder(views)
            z = head(h)
    few = np.concatenate([np.flatnonzero(labels[TRAIN] == c)[:5]
                          for c in range(10)])
    test = (h[TEST], labels[TEST])
    val = (h[VAL], labels[VAL])
    return [knn_accuracy(h[TRAIN], labels[TRAIN], *test),
            probe_accuracy(h[TRAIN], labels[TRAIN], *val, *test),
            probe_accuracy(h[few], labels[few], *val, *test),
            *spread_and_rank(z[TEST])]

torch.set_num_threads(4)
print("method                     k-NN          probe, 1000   probe, 50"
      "     std of z  rank")
for method in ("pixels", "random", "InfoNCE", "VICReg", "SimSiam",
               "SimSiam, no stop-gradient", "SimSiam, no predictor"):
    seeds = [0] if method == "pixels" else range(5)
    r = np.array([evaluate(method, s) for s in seeds])
    m, s = r.mean(0), r.std(0, ddof=1) if len(r) > 1 else np.zeros(5)
    cells = "  ".join(f"{m[i]:.3f} ± {s[i]:.3f}" for i in range(3))
    print(f"{method:26s} {cells}   {m[3]:.4f}   {m[4]:5.1f}")
```

| Method | k-NN | Probe, 1,000 labels | Probe, 50 labels | Std of $z$ | Effective rank of $z$ |
| --- | --- | --- | --- | --- | --- |
| raw pixels | 0.684 | 0.241 | 0.151 | 0.0622 | 110.6 |
| random network | 0.533 ± 0.020 | 0.309 ± 0.026 | 0.170 ± 0.018 | 0.1022 | 54.3 |
| InfoNCE | 0.729 ± 0.021 | 0.796 ± 0.009 | 0.451 ± 0.033 | 0.1230 | 18.9 |
| VICReg | 0.756 ± 0.020 | 0.823 ± 0.008 | 0.608 ± 0.020 | 0.1018 | 19.6 |
| SimSiam | 0.509 ± 0.095 | 0.555 ± 0.077 | 0.278 ± 0.051 | 0.1001 | 18.4 |
| SimSiam without stop-gradient | 0.296 ± 0.037 | 0.346 ± 0.006 | 0.160 ± 0.016 | 0.0014 | 50.3 |
| SimSiam without predictor | 0.324 ± 0.037 | 0.374 ± 0.013 | 0.173 ± 0.019 | 0.0011 | 56.3 |

The number after ± is the standard deviation over the seeds, which differ in the start weights and in the views. The test digits are the same for all, so the numbers do not contain the uncertainty from choosing other digits. With 497 test images this adds about ±0.02.

What do we see? Contrastive learning and VICReg turn features on which a linear probe almost fails into features on which it works. With only 50 labels the probe rises from 0.17 for the random network to 0.61 for VICReg, which is more than three times as many correct answers. The two broken versions of SimSiam collapse, as the small model predicted: the standard deviation falls by a factor of 70 to 90. *And their effective rank is the highest of all trained models.* Someone who watches only the rank would choose exactly the collapsed networks. The probe on them is still above guessing, because it standardizes the features $h$ before the head, and the first layers have not lost everything.

What do we not see? SimSiam with all its parts does not collapse, but it is worse here than raw pixels under k-NN, and varies much between the seeds. We did not tune it. This does not show that SimSiam is a poor method in general, and the lead of VICReg over InfoNCE proves nothing about large models. Settings such as the learning rate, the temperature and the length of the training were chosen once and not searched for any of the methods. An honest table says so.

## Masked modelling

The methods so far compare two views. Masked modelling needs only one input: hide a part and predict it from the rest. The idea is older than the present networks. A denoising autoencoder (Vincent et al., 2008) receives a damaged input and must restore the original. To fill a gap one must know how the parts of the data depend on each other, and this knowledge is what we want. Which dependencies are learned is decided by the masking pattern. If single pixels are hidden, their neighbours give them away. If half of the picture is hidden, the model has to recognize what is shown.

### Masked language modelling

BERT (Devlin et al., 2019) hides 15 percent of the tokens of a text and trains a transformer to predict them, with a cross-entropy at the hidden positions only. A **token** is a word or a piece of a word. The attention is *bidirectional*: every position sees the whole sentence, to the left and to the right. This is the difference from a causal language model such as GPT, which predicts each token from the earlier ones (Chapter 33).

**The 80–10–10 rule.** Of the chosen positions, 80 percent are replaced by a special token `[MASK]`, 10 percent by a random token, and 10 percent stay as they are. The loss is computed at all of them. Why so complicated? In later use the token `[MASK]` never appears. If the model saw it at every predicted position, it could learn to work hard only there. With random and unchanged tokens among the targets, the model cannot know which of the visible tokens are to be trusted or will be asked for, so it has to form a good representation at *every* position.

**The normalization of the loss.** Average over the masked positions, not over all. If the unmasked positions, which carry the label −100, are counted in the divisor, the loss is about $0.15$ times what it should be, and it depends on the padding. On several devices there is a second trap. Let the first device have 3,734 targets and the second 1,934, because its texts are shorter. The mean of the two device means gives each target on the second device about twice the weight. The right number is the sum of all losses divided by the sum of all targets, so the devices must exchange both sums. Program 7 implements the masking and shows the three numbers.

```python
# BERT-style masking and a loss that is averaged over the masked positions.
import torch
import torch.nn.functional as F

PAD, CLS, SEP, MASK, FIRST_WORD, VOCAB = 0, 1, 2, 3, 4, 1000

def mask_tokens(tokens, g, rate=0.15):
    """Return corrupted input and labels; -100 marks positions without loss."""
    ordinary = tokens >= FIRST_WORD
    chosen = ordinary & (torch.rand(tokens.shape, generator=g) < rate)
    labels = torch.where(chosen, tokens, -100)
    action = torch.rand(tokens.shape, generator=g)
    random_words = torch.randint(FIRST_WORD, VOCAB, tokens.shape, generator=g)
    corrupted = tokens.clone()
    corrupted[chosen & (action < 0.8)] = MASK
    swap = chosen & (action >= 0.8) & (action < 0.9)
    corrupted[swap] = random_words[swap]
    return corrupted, labels

g = torch.Generator().manual_seed(0)
tokens = torch.randint(FIRST_WORD, VOCAB, (400, 128), generator=g)
tokens[:, 0], tokens[:, -1] = CLS, SEP
tokens[200:, 64:] = PAD
corrupted, labels = mask_tokens(tokens, g)
chosen = labels != -100
ordinary = tokens >= FIRST_WORD
print("share of ordinary tokens chosen:",
      round((chosen.sum() / ordinary.sum()).item(), 3))
print("of these: mask", round((corrupted[chosen] == MASK).float().mean().item(), 3),
      " unchanged", round((corrupted == tokens)[chosen].float().mean().item(), 3))
assert not chosen[~ordinary].any()
assert (corrupted == tokens)[~chosen].all()

# Two devices with different numbers of targets: which mean is the right one?
logits = torch.randn(400, 128, VOCAB, generator=g)
logits.scatter_add_(2, tokens[..., None],
                    torch.full((400, 128, 1), 4.0))
logits[200:] *= 0.5
def summed(part):
    return F.cross_entropy(logits[part].flatten(0, 1), labels[part].flatten(),
                           ignore_index=-100, reduction="sum")
parts = [slice(0, 200), slice(200, 400)]
sums = [summed(p).item() for p in parts]
counts = [(labels[p] != -100).sum().item() for p in parts]
print("targets on the two devices:", counts)
print("mean of the device means:", round((sums[0] / counts[0]
                                          + sums[1] / counts[1]) / 2, 3))
print("total loss / total targets:", round(sum(sums) / sum(counts), 3))
print("divided by all positions:  ", round(sum(sums) / labels.numel(), 3))
```

| Way to average the same losses | Value |
| --- | --- |
| mean of the two device means | 4.258 |
| total loss divided by the number of targets | 4.004 |
| divided by all positions, a mistake | 0.443 |

**Variants.** RoBERTa (Liu et al., 2019) found that BERT had been trained far too little. It used more data and longer training, drew a new mask every time a text is seen, and dropped the second task of BERT, guessing whether two sentences follow each other. Whole-word masking hides all pieces of a word together, since otherwise the visible pieces betray the hidden one. SpanBERT (Joshi et al., 2020) hides connected spans. T5 (Raffel et al., 2020) replaces each hidden span by one marker, and a decoder writes the missing spans. ModernBERT (Warner et al., 2024) shows that encoders of this kind are still used: it combines the masked training with recent transformer techniques, two trillion tokens and a context of 8,192 tokens, and is meant for retrieval and classification.

**BERT or GPT for representations?** The bidirectional view gives strong features for reading a complete text, and one pass is enough. But only 15 percent of the positions produce a training signal, while a causal model has a target at every position. And BERT cannot simply write a text. The next section explains the reason.

### What masked prediction can and cannot represent

A masked model learns the conditional distributions $p_\theta(x_i\mid x_{\setminus M})$ of single hidden tokens $x_i$, given the visible tokens $x_{\setminus M}$, where $M$ is the set of hidden positions. With one hidden position at a time, the sum of these log-probabilities is known in statistics as the *pseudo-likelihood*. It has two limits.

**First: the conditionals need not fit together.** Take two variables $a$ and $b$, and suppose the model has learned $p(a\mid b)$ and $p(b\mid a)$ separately. If both come from one joint distribution, then $p(a\mid b)=p(a,b)/p(b)$ and $p(b\mid a)=p(a,b)/p(a)$, and their ratio is

```math
\frac{p(a\mid b)}{p(b\mid a)}=\frac{p(a)}{p(b)} ,
```

a function of $a$ times a function of $b$. Written as a table with rows $a$ and columns $b$, such a product is a matrix of rank one. The converse also holds for positive probabilities: if the table of ratios has rank one, a joint distribution exists (Arnold and Press, 1989). An arbitrary pair of tables fails the test. The laboratory shows a compatible pair with the singular values 2.04 and 0, and an incompatible one with 2.02 and 1.39. A neural network that predicts masked tokens is never forced to pass this test. So it does not define the probability of a whole sentence, and to generate text from it one needs a repair such as repeated re-sampling. Discrete diffusion models train the same kind of network for many masking ratios and turn it into a proper generative model (Chapter 24).

**Second: tokens that are predicted separately lose their connection.** Hide both words of "New York" or "Los Angeles". Given the rest of the sentence $c$, suppose the first word is "New" or "Los" with probability one half each. The model predicts both positions independently, so "New Angeles" gets a good share of the probability. The loss of independent predictions is at best $H(x_1\mid c)+H(x_2\mid c)$. The loss of the best joint prediction is $H(x_1,x_2\mid c)$. The difference is by definition the mutual information $I(x_1;x_2\mid c)$. If the two words agree in 90 percent of the cases, the probabilities of the four combinations are 0.45, 0.05, 0.05 and 0.45. The joint entropy is 1.018 nats, the two separate entropies sum to 1.386, and 0.368 nats are lost.

This also explains why the masking ratio matters. Hiding more gives more targets per text. But the context becomes thinner and more of the hidden tokens depend on each other, so the predictions become worse for a reason that no training can remove. BERT's 15 percent and the 75 percent of the next section reflect how much text and pictures repeat themselves. They are not laws.

### ELECTRA: a target at every position

ELECTRA (Clark et al., 2020) gets a signal from all $n$ positions. A small masked language model, the **generator**, fills the hidden positions with plausible tokens. The main model, the **discriminator** $D$, reads the result $\tilde x$ and says for every position $t$ whether the token is the original one:

```math
\mathcal{L}_{\text{disc}}=-\sum_{t=1}^n\Big(\mathbf 1[\tilde x_t=x_t]\log D(\tilde x,t)+\mathbf 1[\tilde x_t\neq x_t]\log\big(1-D(\tilde x,t)\big)\Big).
```

If the generator happens to guess the original token, the position counts as original. Otherwise the same input would sometimes have one label and sometimes the other. Both networks are trained together, with the total loss $`\mathcal L_{\text{MLM}}+\lambda\mathcal L_{\text{disc}}`$ and $\lambda=50$. The weight is large because the loss of a yes-or-no question is much smaller than that of a choice among 30,000 words. Although this resembles a GAN, the generator is trained by its own prediction loss and not to deceive the discriminator. The authors found generators of one quarter to one half of the discriminator's size best. A weaker one makes mistakes that are too obvious, and a stronger one makes the task too hard. They report the level of RoBERTa with less than a quarter of the computing.

### Masked image modelling and MAE

Pictures repeat themselves far more than text. A missing patch of $16\times16$ pixels can often be guessed by continuing the lines and colours around it, which needs no understanding. The masked autoencoder, MAE (He et al., 2022), therefore hides 75 percent of the patches at random. The encoder, a vision transformer, receives only the visible quarter. A light decoder then receives the encoded visible patches together with a learned placeholder, the **mask token**, for each hidden one. All get their position added, and the decoder predicts the pixels. The loss is the squared error on the hidden patches only. Each target patch is first standardized with its own mean and standard deviation, which removes the brightness and improved the representations in the paper. After the training the decoder is thrown away.

**How much does it save?** For $n$ tokens, the linear layers of a transformer cost in proportion to $n$ and the attention in proportion to $n^2$. A picture of $224\times224$ pixels has $14\times14=196$ patches, of which 49 are visible. The linear layers of the encoder become 4 times cheaper and the attention matrix 16 times. The decoder still sees all 196 positions, so the authors report a total acceleration of three times or more.

**The bookkeeping.** Three points go wrong most often in an implementation. The positions must be added *before* patches are dropped, since otherwise nobody knows where a visible patch came from. The random order must be stored. If `ids_shuffle` lists the patches in the shuffled order, then sorting this list again gives `ids_restore`, the inverse permutation, which puts the visible patches and the mask tokens back in their places. And the loss must use the mask in the original order. The laboratory contains this function with a test.

**What are the features good for?** In a linear probe MAE is clearly weaker than contrastive models, but it is strong after fine-tuning. The loss rewards everything that helps to paint pixels, and nothing asks for features that a linear classifier can read. This is a good example for the first section: present is not the same as easy to read.

**What should be predicted?** Raw pixels force the model to spend effort on every detail. When the hidden part is uncertain, the squared error is smallest for the *average* of all possibilities, which is blurred. Other targets avoid this. BEiT (Bao et al., 2022) predicts the discrete code of the patch from a separately trained tokenizer. iBOT (Zhou et al., 2022) and data2vec (Baevski et al., 2022) predict the features of an EMA teacher that sees the whole input. Such a teacher has already dropped many unpredictable details. But the teacher also passes on its errors, and since it is learned, collapse is possible again. So one has to watch it.

**What does theory say?** Zhang, Wang and Wang (2022) connect MAE with contrastive learning: two different masks of one picture that share a prediction target act like a positive pair. They also point to a dimensional collapse of MAE and propose a uniformity term against it. In a solvable model, Medina Moreira, Bardone and Zdeborová (2026) prove that linear masked prediction can find a hidden feature where unmasked reconstruction, which equals principal component analysis, fails. The model has noise of different strength in different coordinates, and this suggests the intuition: a principal component analysis follows the coordinates with the largest variance, even if it is only noise, but noise cannot help to predict *another* coordinate. They also find that drawing new masks for the same example lowers the number of examples needed.

## Joint-embedding predictive architectures

A joint-embedding predictive architecture, JEPA, predicts the *representation* of the hidden part and not the part itself (LeCun, 2022). It shares the task with the masked models and the place of the comparison with the two-view methods. We first compare the three ideas, then study I-JEPA, a small model that can be solved, the models for video and robots, and a version without teacher and stop-gradient. Interviewers at laboratories that build world models ask less what these models are than why each part is needed.

### Three ways to learn from a pair of views

Split an input into a **context** $x$ and a **target** $y$. These may be two crops of a picture, the visible and the hidden part of a video, or a sentence and its translation into program code. Let $s_x=f_\theta(x)$ and $s_y=f_{\bar\theta}(y)$ be their representations.

| Family | What is compared | What the representation may forget | Examples |
| --- | --- | --- | --- |
| generative | a prediction of $y$ itself with $y$ | nothing that helps to rebuild $y$ | MAE, BERT |
| joint embedding | $s_x$ with $s_y$ | everything that differs between $x$ and $y$ | SimCLR, BYOL, DINO, VICReg |
| joint-embedding predictive | a prediction $g_\phi(s_x,\text{position})$ with $s_y$ | what cannot be predicted from the context | I-JEPA, V-JEPA |

A generative model must account for every detail of $y$, also for the pattern of leaves that nobody can predict. A joint-embedding model becomes invariant to the difference between $x$ and $y$: if they are crops from different places, the position is lost. In the third family a **predictor** $g_\phi$ is told how the target relates to the context, for example its position. So the representation may keep the position, because the predictor can account for the change. And since the target is itself a representation, it may leave out what is unpredictable.

LeCun describes all three with an **energy**, a number that should be low for a pair that fits together and high for one that does not. For a JEPA the energy is the prediction error

```math
E(x,y)=\min_{u}\,D\big(s_y,\,g_\phi(s_x,u)\big),
```

where $D$ is a distance. The optional variable $u$ stands for what the context leaves open, for example which way a car will turn. The minimum says: the pair fits if *some* value of $u$ explains it. Collapse now means that the energy is low for *all* pairs. There are two kinds of remedies. Contrastive methods raise the energy of selected wrong pairs. Regularized methods limit how much of the space can have low energy. They do this openly, with a term such as those of VICReg or SIGReg below, or indirectly, through a predictor, a stop-gradient and a slow teacher. The variable $u$ needs a limit as well. If it could carry arbitrary information, it could simply contain the answer, and every pair would fit. So $u$ is made small, sparse or noisy.

### I-JEPA in detail

I-JEPA (Assran et al., 2023) applies this to single pictures, without augmentations such as colour changes.

**Three networks.** The *context encoder* $f_\theta$ is a vision transformer that sees only the context patches. The *target encoder* $f_{\bar\theta}$ has the same form, sees the whole picture, and is an EMA of the context encoder with a momentum that rises from 0.996 to 1. It receives no gradient. The *predictor* $g_\phi$ is a narrow transformer. For each target patch it receives the encoded context and a mask token with the *position* of this patch. Without the position the task would have no answer, since the same context belongs to many possible targets.

**Masking.** Four target blocks are drawn per picture. Each covers 15 to 20 percent of the patches, with a ratio of height to width between 0.75 and 1.5. The context is one large block that covers 85 to 100 percent, from which all target patches are removed. If they were not removed, the predictor could copy. The targets must be large, because a single patch follows from its neighbours by continuing lines. The context must be large and spread out, because otherwise nothing could be predicted. In the program below, the sampler leaves 46 percent of the patches as context, and the union of the four targets covers 48 percent. Note that the target blocks are cut from the *output* of the target encoder. Each target patch has seen the whole picture and can describe what it is a part of.

**Loss.** With the target blocks $B_1,\dots,B_4$ and $\vert B_k\vert$ patches in block $k$,

```math
\mathcal{L}(\theta,\phi)=\frac14\sum_{k=1}^{4}\frac{1}{\vert B_k\vert}\sum_{i\in B_k}\Big\Vert g_\phi\big(f_\theta(x_C),\,\mathrm{pos}_i\big)-\mathrm{sg}\big(f_{\bar\theta}(x)_i\big)\Big\Vert_2^2 .
```

Here $x_C$ is the context, $`\mathrm{pos}_i`$ the position of patch $i$, and $\mathrm{sg}$ the stop-gradient. (The paper writes the inner sum without the division by $\vert B_k\vert$. This changes only the weight of blocks of different size.)

**Results.** The authors trained a large vision transformer (ViT-H/14) on ImageNet with 16 GPUs in less than 72 hours. They report good linear probes, and on two tasks about the *arrangement* of a scene, counting objects and estimating distance on the CLEVR data, better results than the view-based methods DINO and iBOT. This fits the table above: the representation may keep the position. The masked models MAE and data2vec do well on these two tasks too.

### What representation-space prediction learns: a solvable model

"Predicting representations ignores unpredictable detail." Is this more than a slogan? Littwin et al. (2024) study a model that can be solved, a deep network without nonlinearities. We derive the main steps.

**The data.** Let $x$ and $y$ be two views with several features $i$ that do not interact. For feature $i$ let $\sigma_i^2=\mathbb E[x_i^2]$ be the variance and $\lambda_i=\mathbb E[x_iy_i]$ the covariance between the views. The best linear prediction of $y_i$ from $x_i$ is $\rho_ix_i$ with the regression coefficient

```math
\rho_i=\frac{\lambda_i}{\sigma_i^2}.
```

A feature with a large $\lambda_i$ moves strongly together in both views. A feature with a large $\rho_i$ is *predictable*. The two are different. A noisy feature can have a large covariance simply because it is large, and still be hard to predict: with $\lambda=0.5$, a variance of 0.556 gives $\rho=0.9$, and a variance of 1.667 gives $\rho=0.3$.

**The networks.** The encoder is a product of $L$ matrices, $\bar W=W_L\cdots W_1$, and the predictor is one matrix $V$. The two losses are

```math
\mathcal{L}_{\mathrm{JEPA}}=\tfrac12\,\mathbb{E}\big\Vert V\bar Wx-\mathrm{sg}(\bar W)y\big\Vert^2,\qquad \mathcal{L}_{\mathrm{MAE}}=\tfrac12\,\mathbb{E}\big\Vert V\bar Wx-y\big\Vert^2 .
```

The only difference is the target: the *encoded* view $\bar Wy$ or the view $y$ itself.

**From matrices to one number.** Let all $L+1$ matrices start as the same small multiple of the identity (rotated versions are possible). Then the features stay separate, and for one feature every layer is one number. Let $a$ be the number of each encoder layer and $v$ that of the predictor. The encoder multiplies the feature by $w=a^L$. For JEPA the loss of this feature is $\frac12v^2w^2\sigma^2-v\thinspace w\thinspace \mathrm{sg}(w)\thinspace \lambda$ plus a term without trainable numbers. The derivative for $v$ is $vw^2\sigma^2-w^2\lambda$. The derivative for *one* encoder layer is $(v^2w\sigma^2-vw\lambda)\thinspace a^{L-1}$, since $w=a\cdot a^{L-1}$ and the other layers stay fixed. If $v=a$ at the start, both derivatives are equal, because $a\cdot a^{L-1}=w$. So $v=a$ stays true for all time. Inserting $v=a$ and $w=a^L$ gives $\dot a=\lambda a^{2L}-\sigma^2a^{2L+1}$. Finally $\dot w=La^{L-1}\dot a$. With $a=w^{1/L}$ and $\sigma^2=\lambda/\rho$, and after dividing time by the constant $L$, we get the equation for JEPA. For MAE the target has no factor $w$, so the first term has one power of $w$ less:

```math
\text{JEPA: }\ \dot{w}=\lambda\,w^{3-1/L}-\frac{\lambda}{\rho}\,w^{3},\qquad \text{MAE: }\ \dot{w}=\lambda\,w^{2-1/L}-\frac{\lambda}{\rho}\,w^{3}.
```

**Where do they end?** Set the right side to zero for $w>0$. JEPA: $w^{-1/L}=1/\rho$, so $w_\infty=\rho^L$. MAE: $w^{1+1/L}=\rho$, so $w_\infty=\rho^{L/(L+1)}$. With $L=2$ and $\rho=0.3$ the JEPA encoder keeps the feature with the weight 0.09 and MAE with 0.45. Both prefer predictable features, and JEPA much more strongly, the more so the deeper it is.

**What is learned first?** As long as $w$ is tiny, the second term does not matter. Then $\dot w\approx\lambda w^{q}$ with $q=3-1/L$ for JEPA. Separate the variables: the time to grow from the small start $\varepsilon$ to a fixed size is about $\int_\varepsilon\frac{dw}{\lambda w^q}\approx\frac{1}{\lambda(q-1)\thinspace \varepsilon^{q-1}}$. In this first approximation the time depends on $\lambda$ only, for both methods. For MAE with $L>1$ it is

```math
t^\ast_{\mathrm{MAE}}=\frac{L}{\lambda(L-1)\,\varepsilon^{(L-1)/L}}+\Theta(1).
```

The difference appears in the next term. Write $\dot w=\lambda w^q(1-w^{1/L}/\rho)$ for JEPA and use $\frac1{1-h}=1+h+h^2+\dots$ in the integral. The result is the formula of the paper:

```math
t^\ast_{\mathrm{JEPA}}=\frac1\lambda\sum_{n=1}^{2L-1}\frac{L}{n\,\rho^{2L-n-1}\,\varepsilon^{n/L}}+\Theta(\log\varepsilon).
```

The term $n=2L-1$ is the first approximation. The term $n=2L-2$ contains $1/\rho$ and is smaller by the factor $\varepsilon^{1/L}$ only. For MAE the correction is $1-w^{1+1/L}/\rho$, and its effect stays bounded. ($\Theta(1)$ and $\Theta(\log\varepsilon)$ mean remainders of a constant size and of the size of the logarithm.) So for two features with the *same* covariance and $\rho'>\rho$, the ratio of the JEPA times is

```math
\frac{t^\ast(\rho)}{t^\ast(\rho')}\approx1+\frac{2L-1}{2L-2}\Big(\frac1\rho-\frac1{\rho'}\Big)\varepsilon^{1/L}.
```

The predictable feature is learned first, and the head start grows with the depth. For $L=1$ there is no such term, which agrees with the sum above having only $n=1$. MAE learns both at about the same time. The authors call JEPA's preference a bias towards *influential* features.

**A check.** The first part of the program at the end of this section trains both losses with $L=2$, $\varepsilon=0.01$, $\lambda=0.5$ for two features with $\rho=0.9$ and $\rho=0.3$.

| Quantity | JEPA | MAE |
| --- | --- | --- |
| final weights, trained | 0.81 and 0.09 | 0.932 and 0.448 |
| final weights, formula | 0.81 and 0.09 | 0.932 and 0.448 |
| time to half of the final weight, ratio of the noisy to the predictable feature | 1.36 (formula 1.33) | 0.94 |

MAE's ratio is a little below one because half of a smaller final value is reached earlier.

**What this establishes.** It is a theorem about linear networks, features that do not interact, a small balanced start and very small steps. It does not prove that a large JEPA learns objects before textures. It gives a concrete mechanism that points in this direction, and it predicts a dependence on depth.

### Collapse and the stop-gradient

Remove the stop-gradient in this model. The loss is $\frac12\mathbb E\Vert V\bar Wx-\bar Wy\Vert^2$, and now $\bar W$ also gets a gradient through the target. For $\bar W=0$ the loss is zero, whatever $V$ is, so collapse is a global minimum. The training goes there: both weights fall below 0.001 in the program. With the stop-gradient the updates are no longer the gradient of one fixed function. The target is a constant within each step and moves between the steps. So "the collapsed solution has zero loss" does not say where the training goes. For a small positive $w$ the equation above says $\dot w>0$, since $w^{3-1/L}$ is larger than $w^3/\rho$. The point zero repels, and $\rho^L$ attracts. (In the section on BYOL we saw that weight decay changes this for very small starts.)

The practical rules are the same as for BYOL. The teacher must be slow, the learning rate and weight decay of the predictor matter, and collapse has to be measured. A constant representation can be predicted perfectly, so *a falling JEPA loss is no evidence of learning*. Watch the standard deviation and the effective rank of the target embeddings on many pictures. RankMe (Garrido et al., 2023) reports that the effective rank goes along with the accuracy on later tasks for many trained models, so that it can help to choose settings without labels. Our small experiment showed the necessary condition: check the scale first.

### Video: V-JEPA and V-JEPA 2

In a video most pixels of the next second are unpredictable and unimportant: the leaves of a tree, reflections on water. So the argument for predicting representations is strongest here.

**V-JEPA** (Bardes et al., 2024) hides blocks of a clip and predicts their features from the visible rest. A hidden block covers the same place in *all* frames, since otherwise the answer could be copied from the frame before. The loss is the absolute difference, the $\ell_1$ distance, to the features of the EMA teacher, which the authors found more stable than the squared one. For the evaluation the encoder is frozen, and a small attention layer learns which patches to look at. This is called an **attentive probe**. A linear probe on the mean of all patches would throw away where and when something happens.

**V-JEPA 2** (Assran et al., 2025) enlarges this recipe. The encoder has up to one billion parameters. A patch covers two frames of $16\times16$ pixels. The training data contain about 22 million samples, with more than one million hours of video. Most of the training uses 16 frames at $256\times256$ pixels. Only the last 12,000 steps use 64 frames and a higher resolution. The authors report that this saves a factor of 8.4 in GPU time. They report 77.3 percent on Something-Something v2, a test that requires an understanding of motion, and 39.7 recall-at-5 for predicting the next action in kitchen videos. These are numbers of the developers on benchmarks that they selected, and they depend on the kind of probe.

**V-JEPA 2.1** (Mur-Labadia et al., 2026) works on the features of single patches. In the earlier models only the hidden patches entered the loss. Now the visible ones contribute too, and the loss is applied at several depths of the encoder. The authors report better depth estimation and 20 points more success in grasping with a real robot than with the earlier model.

### Action-conditioned world models and planning in representation space

A **world model** predicts how a situation changes when one acts (Chapter 30). A JEPA can do this in the space of representations. From the present representation $z_k$ and the action $a_k$, a predictor computes $\hat z_{k+1}=P_\phi(z_k,a_k)$.

**V-JEPA 2-AC.** The encoder of V-JEPA 2 is frozen. A new predictor with about 300 million parameters is trained on less than 62 hours of robot video, about 23,000 recordings, without rewards and without names of the tasks. An action consists of seven numbers, the change in position, orientation and gripper of the robot's hand. The loss has two parts. In the first, called *teacher forcing*, the predictor always starts from the true representation. In the second, the *rollout* loss, it continues from its own prediction for one more step. The second part is needed because in planning the predictor receives its own outputs. A model that has seen only true inputs may drift away after one step.

**Planning.** The goal is a picture, encoded as $z_g$. We look for actions whose predicted result is close to it:

```math
\hat a_{1:T}=\arg\min_{a_{1:T}}\Big\Vert P_\phi(a_{1:T};z_k)-z_g\Big\Vert_1 .
```

The search uses the **cross-entropy method**. Draw many action sequences from a Gaussian, keep the best few, fit the Gaussian to them, and repeat. Then execute only the first action, look again, and plan anew. This loop is called model-predictive control. The paper uses 800 samples, of which the best 10 are kept, 10 rounds, and a horizon of one step. Each action is limited to about 13 centimetres. One decision takes 16 seconds. In two laboratories whose robots were not in the training data, pick-and-place succeeded in 80 percent of the trials with a cup and in 65 percent with a box, with ten trials per task and laboratory. For these longer tasks the system received pictures of intermediate goals. The arm came within 4 centimetres of a goal position. A video-generating model that was used for planning in the same way needed 4 minutes per action. In the laboratory where it was tested it reached 80 percent of simple goal positions and none of the pick-and-place goals.

**Why the actions are limited.** The planner searches for the action with the best *predicted* result. If the model is wrong somewhere in a favourable direction, the search finds exactly this place. This is called **model exploitation** (Chapter 30). Small actions keep the search near the data, short horizons keep the errors small, and planning anew after every step corrects them.

**How it differs from other world models.** Dreamer learns a hidden state from which the pictures can be rebuilt, so the state must explain pixels. MuZero trains its state only to predict rewards and values, so it need not describe the scene. A JEPA model lies between them. DINO-WM (Zhou et al., 2025) showed that a separate world model on top of frozen DINOv2 patch features is enough to reach goals given as pictures in several simulated tasks.

**The state of 2026.** LeWorldModel (Maes et al., 2026) trains encoder and predictor together from pixels, with two loss terms: predict the next embedding, and keep the embeddings Gaussian, as explained in the next section. It has about 15 million parameters and trains on one GPU in a few hours. The limits have become clearer too. Alrasheed, Azam and Akhtar (2026) test predictors on five frozen encoders. They find that the model ranks actions reliably only for goals within, or slightly beyond, the imagined trajectory. This remains so if the predictions are perfect: with the real simulator in place of the model, the success falls from 92 to 41 percent when the goal moves from 5 to 20 steps ahead of a rollout of five steps. So the distance to a far goal says little about a good first step. Longer imagined trajectories and near intermediate goals help much. Maheshwari (2026) recommends a simple control: compare each prediction score with the score of a "predictor" that repeats the present. For V-JEPA 2 the real predictor added only 3 to 4 points on his retrieval test, for V-JEPA 2.1 it added 29.

### LeJEPA: replacing heuristics with an explicit distribution target

Teacher, stop-gradient and predictor work, but they have sensitive settings and no loss that tells whether the training goes well. LeJEPA (Balestriero and LeCun, 2025) removes the three and prevents collapse by a direct demand on the distribution of the embeddings.

**Which distribution?** The authors argue for the *isotropic Gaussian*, a cloud with the same spread in all directions, when the later task is unknown. Their results are precise statements. For a linear probe without penalty, with the total variance fixed, the variance of the estimated weights is smallest when all directions have the same variance. To see why, let the embedding have the variances $\lambda_1,\dots,\lambda_d$. The least-squares weight in direction $i$ has the variance $\sigma^2/(n\lambda_i)$ for $n$ examples and label noise $\sigma^2$. The sum of $1/\lambda_i$, with $\sum_i\lambda_i$ fixed, is smallest when all are equal. For a probe with a penalty, an uneven cloud has a larger bias for some task. For nearest neighbours and kernel methods, the Gaussian minimizes the integrated squared bias to leading order, under a constraint on the covariance. "The Gaussian is optimal for all tasks" is a slogan for these results and goes further than they do.

**How to test for a Gaussian in many dimensions.** Comparing distributions in $d$ dimensions is hard, in one dimension it is easy. The theorem of Cramér and Wold says that two distributions are equal if and only if all their projections on lines are equal. So SIGReg, "sketched isotropic Gaussian regularization", draws random unit directions $a$ from a set $\mathbb A$, new ones at every step, projects all embeddings on each, and averages a one-dimensional test statistic $T$:

```math
\mathrm{SIGReg}\big(\mathbb{A},\lbrace z_n\rbrace\big)=\frac{1}{\vert\mathbb{A}\vert}\sum_{a\in\mathbb{A}}T\big(\lbrace a^\top z_n\rbrace_{n=1}^{N}\big).
```

The recommended statistic, by Epps and Pulley, compares *characteristic functions*. The characteristic function of a random number $X$ is $\varphi(t)=\mathbb E[e^{\mathrm itX}]$, the average of a point that runs around the unit circle with the speed $X$. It determines the distribution. For the standard Gaussian it is $e^{-t^2/2}$. For a batch we take the average $\hat\varphi(t)=\frac1N\sum_ne^{\mathrm it\thinspace a^\top z_n}$ and measure the squared difference with a weight that makes large $t$ unimportant:

```math
T=N\int_{-\infty}^{\infty}\big\vert\hat\varphi(t)-e^{-t^2/2}\big\vert^2\,e^{-t^2/\sigma^2}\,dt .
```

The integral is computed on 17 points between −5 and 5. (The program of the paper uses the weight $e^{-t^2/2}$; ours uses $\sigma=1$. The idea is the same.) Why not compare mean, variance and higher moments? A single far-away point has a huge fourth power and a huge gradient. Here each point contributes a number of absolute value one, so no point can dominate. The cost grows linearly with the batch, and only averages have to be exchanged between devices.

**The value for a collapsed batch by hand.** If all embeddings are zero, $\hat\varphi=1$. With $\sigma=1$ the integral is $\int(1-e^{-t^2/2})^2e^{-t^2}dt$. Multiply out and use $\int e^{-ct^2}dt=\sqrt{\pi/c}$: the result is $\sqrt\pi-2\sqrt{\pi/1.5}+\sqrt{\pi/2}=0.131$. So $T=0.131N$, for $N=1024$ about 134.5. For truly Gaussian embeddings $T$ does not go to zero, because $\hat\varphi$ fluctuates. Its expected value is $\sqrt\pi-\sqrt{\pi/2}=0.52$ for every $N$. The program measures 134.48 for a nearly collapsed batch and 0.65 for one Gaussian batch.

**The whole loss.** Each picture has $V$ views, of which $V_g$ are large. Let $\mu_n$ be the mean embedding of the large views of picture $n$. All views are pulled towards it:

```math
\mathcal{L}=\frac{\lambda}{V}\sum_{v=1}^{V}\mathrm{SIGReg}\big(\lbrace z_{n,v}\rbrace_{n}\big)+\frac{1-\lambda}{B}\sum_{n=1}^{B}\frac1V\sum_{v=1}^{V}\Vert\mu_n-z_{n,v}\Vert_2^2 .
```

The authors recommend $\lambda=0.05$, two large and eight small views, and 1,024 directions as a start. They report 79 percent in a linear evaluation on ImageNet with a ViT-H/14, and stable training for more than 60 architectures.

**The relation to VICReg.** VICReg controls the variances and covariances, that is, the first two moments. A batch whose points sit only on the corners $(\pm1,\dots,\pm1)$ of a cube has the identity as covariance. VICReg is satisfied with it, although it is far from Gaussian. SIGReg notices it (Exercise 25.9).

**What the following year added.** One should know the objections. Wu, Balestriero and Levine (2026) point out that the gradient of SIGReg vanishes near collapse. We can see this from the formula: at $z_n=0$ the derivative of $\cos(tz_n)$ is zero, so an exactly collapsed batch has the worst value and no direction to leave it. Their VISReg therefore keeps a variance term for the scale and uses the sketch for the shape. Das and Chaudhari (2026) report that LeJEPA's features are in fact not isotropic, and argue that they should not be, because the alignment term couples the length of an embedding with its direction. Kakati (2026) trained LeJEPA on synthetic pictures whose hidden factors are known. In nine of ten runs a part of this knowledge was suddenly lost, while the loss kept falling and most label-free signals improved. Chen (2026) constructs a process and a task for which *every* minimum of the loss gives a useless code, although no minimum is constant. So "not collapsed" does not mean "contains what you need". On the positive side, LeVJEPA (Kuhn et al., 2026) carries the idea to video and reports the level of V-JEPA 2 with 5.6 to 20.8 times less computing at equal numbers of epochs. Most of these works are preprints of the last months, so treat the numbers as claims of the authors.

### Beyond vision, and choosing a method

**Language.** Language models are trained almost only on the tokens themselves. LLM-JEPA (Huang, LeCun and Balestriero, 2025) adds a second loss for data that exist in two versions, for example a description and the matching regular expression or SQL query. The embedding of the first version, passed through extra predictor tokens, should match the embedding of the second. The authors report better results than ordinary fine-tuning on four data sets and several model families, and less overfitting. This needs natural pairs, which most text does not have.

**When to choose which.** Choose reconstruction when the later task needs fine detail, for example the restoration of images, or when you want to look at the output to find errors. Choose two views when you know which changes are unimportant and can produce them. Choose prediction in representation space when you do not know the right invariances, when position and number matter, when most of the target is unpredictable as in video, or when a planner will use the predictor. Choose contrastive learning when you have natural pairs and the goal is a search. In all cases compare at equal computing effort, since a JEPA epoch is often cheaper, and test with several kinds of probes.

### Executable JEPA checks

The program has four parts: the solvable model, the test statistic, the masks of I-JEPA, and planning with the cross-entropy method in a tiny world of three numbers.

```python
# JEPA checks: implicit bias of linear JEPA vs MAE, collapse without stop-gradient,
# the Epps-Pulley statistic behind SIGReg, multi-block masks, and CEM planning in latent space.
import numpy as np, torch
torch.manual_seed(0); np.random.seed(0)

# 1. Deep linear encoder, two features with equal cross-covariance lambda but different
#    regression coefficients rho = lambda / sigma^2 (Littwin et al., 2024).
lam = torch.tensor([0.5, 0.5]); rho = torch.tensor([0.9, 0.3])     # feature 0 is "influential"
Sxx = torch.diag(lam / rho); Sxy = torch.diag(lam)                   # E[x x^T], E[x y^T]
Syy = torch.diag(lam * rho) + 0.2 * torch.eye(2)                     # E[y y^T]: predictable part plus noise
def train(kind, L=2, eps=0.01, lr=0.05, steps=60000):
    Ws = [(torch.eye(2) * eps ** (1 / L)).requires_grad_() for _ in range(L)]
    V = (torch.eye(2) * eps ** (1 / L)).requires_grad_(); hist = []
    for t in range(steps):
        Wb = Ws[0]
        for W in Ws[1:]: Wb = W @ Wb
        A = V @ Wb
        if kind == 'jepa':      # population loss 1/2 E||A x - sg(Wb) y||^2, constants dropped
            loss = 0.5 * torch.trace(A @ Sxx @ A.T) - torch.trace(A @ Sxy @ Wb.detach().T)
        elif kind == 'mae':     # 1/2 E||A x - y||^2
            loss = 0.5 * torch.trace(A @ Sxx @ A.T) - torch.trace(A @ Sxy)
        else:                   # JEPA with gradients through the target branch
            loss = (0.5 * torch.trace(A @ Sxx @ A.T) - torch.trace(A @ Sxy @ Wb.T)
                    + 0.5 * torch.trace(Wb @ Syy @ Wb.T))
        g = torch.autograd.grad(loss, Ws + [V])
        with torch.no_grad():
            for p, gp in zip(Ws + [V], g): p -= lr * gp
        if t % 10 == 0: hist.append(torch.diagonal(Wb.detach()).clone())
    return torch.stack(hist)
L, eps = 2, 0.01
for kind, target in [('jepa', rho ** L), ('mae', rho ** (L / (L + 1)))]:
    h = train(kind); final = h[-1]
    t_half = [(h[:, i] >= 0.5 * final[i]).nonzero()[0].item() * 10 for i in range(2)]
    ratio = t_half[1] / t_half[0]
    print(f"{kind}: final weights {final.numpy().round(3)}, theory {target.numpy().round(3)}, "
          f"time ratio low-rho / high-rho {ratio:.2f}")
    assert torch.allclose(final, target, atol=0.02)
    if kind == 'jepa':
        first_order = 1 + (2 * L - 1) / (2 * L - 2) * (1 / rho[1] - 1 / rho[0]) * eps ** (1 / L)
        print(f"  first-order prediction {first_order:.2f}")
        assert ratio > 1.25 and abs(ratio - first_order) < 0.1          # influential feature first
    else:
        assert ratio < 1.0                                               # no head start for high rho
h = train('jepa_no_stopgrad')
print("no stop-gradient, final encoder weights:", h[-1].numpy().round(4)); assert h[-1].abs().max() < 1e-3

# 2. Epps-Pulley statistic on random 1D projections (the SIGReg sketch).
def epps_pulley(x, knots=17, lim=5., sigma=1.):
    t = torch.linspace(-lim, lim, knots)
    ecf = torch.exp(1j * t[None, :] * x[:, None]).mean(0)
    w = torch.exp(-t ** 2 / sigma ** 2); phi = torch.exp(-t ** 2 / 2)
    return len(x) * torch.trapezoid((ecf - phi).abs() ** 2 * w, t)
def sigreg(Z, n_dir=256):
    A = torch.randn(Z.shape[1], n_dir); A = A / A.norm(dim=0)
    return torch.stack([epps_pulley(Z @ A[:, j]) for j in range(n_dir)]).mean()
N, d = 1024, 32
cases = {'isotropic': torch.randn(N, d),
         'anisotropic': torch.randn(N, d) * torch.linspace(0.2, 1.8, d),
         'rank-4': torch.randn(N, 4) @ torch.randn(4, d) / 2,
         'collapsed': 0.01 * torch.randn(N, d)}
vals = {k: sigreg(Z).item() for k, Z in cases.items()}
print("SIGReg:", {k: round(v, 2) for k, v in vals.items()})
assert vals['isotropic'] < vals['anisotropic'] < vals['collapsed'] and vals['isotropic'] < vals['rank-4']

# 3. I-JEPA multi-block masking on a 14x14 grid: four target blocks, one context block minus targets.
def block(rng, g, scale, ar):
    s = rng.uniform(*scale) * g * g; a = rng.uniform(*ar)
    h = max(1, min(g, int(round(np.sqrt(s * a))))); w = max(1, min(g, int(round(np.sqrt(s / a)))))
    r, c = rng.integers(0, g - h + 1), rng.integers(0, g - w + 1)
    m = np.zeros((g, g), bool); m[r:r + h, c:c + w] = True; return m
rng = np.random.default_rng(0); g = 14; fr = []
for _ in range(2000):
    tgt = [block(rng, g, (0.15, 0.2), (0.75, 1.5)) for _ in range(4)]
    ctx = block(rng, g, (0.85, 1.0), (1., 1.)) & ~np.any(tgt, 0)
    assert not (ctx & np.any(tgt, 0)).any()                               # no context leakage
    fr.append((ctx.mean(), np.any(tgt, 0).mean()))
fr = np.array(fr); print("context fraction %.2f, union of targets %.2f" % tuple(fr.mean(0)))
assert 0.3 < fr[:, 0].mean() < 0.6

# 4. Planning in latent space with the cross-entropy method: energy = L1 distance to the goal embedding.
B = torch.tensor([[1., 0.3], [0., 1.], [0.5, -0.2]])                   # latent dynamics z' = z + B a
z0, zg = torch.zeros(3), torch.tensor([0.6, 0.5, 0.1])
def energy(a, H):  # a: (n, H, 2)
    z = z0.expand(a.shape[0], 3)
    for k in range(H): z = z + a[:, k] @ B.T
    return (z - zg).abs().sum(-1)
def cem(H=2, n=400, elite=40, iters=10, radius=0.4):
    mu, sd = torch.zeros(H, 2), torch.ones(H, 2) * radius
    for _ in range(iters):
        a = (mu + sd * torch.randn(n, H, 2)).clamp(-radius, radius)   # actions stay in the box
        idx = energy(a, H).argsort()[:elite]
        mu, sd = a[idx].mean(0), a[idx].std(0) + 1e-4
    return mu, energy(mu[None], H).item()
mu, e = cem(); e0 = energy(torch.zeros(1, 2, 2), 2).item()
print("CEM plan", mu.numpy().round(3), "energy", round(e, 4), "from", round(e0, 4))
assert e < 0.25 * e0
```

| Batch of 1,024 embeddings in 32 dimensions | Statistic |
| --- | --- |
| isotropic Gaussian | 0.65 |
| Gaussian with unequal spread, 0.2 to 1.8 | 5.28 |
| rank 4 | 32.59 |
| nearly collapsed, spread 0.01 | 134.48 |

The planner starts at the energy 1.2 and finds two actions with the energy 0.028. Here the model of the world is exact. With a learned model, compare the predicted with the real outcome before you trust such a number.

## Theory in depth: guarantees, learning dynamics and identifiability

Why should a representation that was trained on pairs help with labels that nobody mentioned? This section gives four partial answers. Each holds under assumptions, and in an interview the assumptions are worth as much as the result.

### When does a self-supervised representation support a linear probe?

**Latent classes (Arora et al., 2019).** The first guarantee assumes hidden classes. The two members of a positive pair are independent draws from the *same* class, and a negative is a draw from the whole population. Then the loss of a simple classifier can be bounded by the contrastive loss. The argument in short: let the classifier use the mean embedding $\mu_c$ of each class as its weight vector. If the positive $x^+$ is an independent draw from the class $c$ of the anchor, its embedding has the mean $\mu_c$. The contrastive loss is a convex function $\ell$ of the difference $f(x)^\top f(x^+)-f(x)^\top f(x^-)$. By Jensen's inequality, replacing $f(x^+)$ and $f(x^-)$ by their class means can only lower the expected loss. What remains is the loss of the mean classifier. With the probability $\tau$ (here the chance that the negative comes from the anchor's class, not the temperature) the two means are equal. This costs $\ell(0)$, scaled to 1, and teaches nothing. So

```math
L_{\mathrm{un}}(f)\ \ge\ (1-\tau)\,L_{\mathrm{sup}}(f)+\tau
\qquad\Longrightarrow\qquad
L_{\mathrm{sup}}(f)\le\frac{1}{1-\tau}\big(L_{\mathrm{un}}(f)-\tau\big).
```

A small contrastive loss therefore implies a small loss of the classifier, on average over random pairs of classes. The weak point is the assumption. Two crops of one photograph are not independent draws from the class "leaf". They share the leaf.

**The augmentation graph (HaoChen et al., 2021).** This analysis works with real augmentations. Draw a graph. The nodes are all possible views, of all pictures. The weight $A_{xx'}$ of the edge between two views is the probability that they appear as a positive pair. All weights sum to one. The sum of the weights at a node, $w_x=\sum_{x'}A_{xx'}$, is the probability of the view $x$. Two photographs of different healthy leaves are never a positive pair. But a close crop of the first may look like a close crop of the second, so both are connected through a common view. If the augmentations are strong enough, all healthy leaves form one connected cluster. If they are too strong, healthy and diseased leaves connect as well.

The loss for this analysis is the **spectral contrastive loss**. It replaces the logarithm of InfoNCE by a square:

```math
\mathcal L(f)=-2\,\mathbb E_{(x,x^+)}\big[f(x)^\top f(x^+)\big]+\mathbb E_{x,x'}\big[(f(x)^\top f(x'))^2\big],
```

where $x$ and $x'$ in the second term are independent. This loss has a minimum that one can write down. Put the vectors $F_x=\sqrt{w_x}\thinspace f(x)$ into the rows of a matrix $F$ and define $\bar A_{xx'}=A_{xx'}/\sqrt{w_xw_{x'}}$. The first expectation is $\sum A_{xx'}f(x)^\top f(x')=\sum\bar A_{xx'}F_x^\top F_{x'}$. The second is $\sum w_xw_{x'}(f(x)^\top f(x'))^2=\sum(F_x^\top F_{x'})^2$. So the loss is, entry by entry, the expansion of a square:

```math
\mathcal L=\Vert\bar A-FF^\top\Vert_F^2-\Vert\bar A\Vert_F^2 .
```

The last term does not depend on $F$. The best $FF^\top$ of rank $k$ is therefore the best approximation of $\bar A$ of rank $k$. The theorem of Eckart and Young (Chapter 1) names it: use the $k$ eigenvectors of $\bar A$ with the largest eigenvalues, each multiplied by the root of its eigenvalue. (This needs that these eigenvalues are positive.) Finding clusters of a graph by its leading eigenvectors is called spectral clustering. *Minimizing this contrastive loss is spectral clustering of the graph of views.*

**The guarantee, with proof.** Let $\phi$ be the probability that a positive pair joins two different classes. Let $\lambda_{k+1}$ be the $(k+1)$-th smallest eigenvalue of $I-\bar A$. Then there is a linear classifier on the minimizer $f$ whose squared error on one-hot labels is at most $\phi/\lambda_{k+1}$, and whose share of wrong answers is at most $2\phi/\lambda_{k+1}$. This is Theorem B.3 of the paper for labels that are determined by the view. The proof is short.

Take the class $c$ and the vector $g_c$ with the entries $\sqrt{w_x}$ for views of this class and 0 for the others. For any vector $g$ with entries $\sqrt{w_x}\thinspace u_x$ one can calculate $g^\top(I-\bar A)g=\frac12\sum_{x,x'}A_{xx'}(u_x-u_{x'})^2$. For $g_c$ the square is 1 exactly when one of the two views belongs to $c$ and the other does not. A pair that crosses classes is counted for both of its classes, so summing over $c$ and using the factor $\frac12$ gives

```math
\sum_cg_c^\top(I-\bar A)g_c=\phi .
```

Split each $g_c$ into its part in the span of the $k$ leading eigenvectors and the rest $r_c$. On the rest, $I-\bar A$ stretches by at least $\lambda_{k+1}$. So $\lambda_{k+1}\sum_c\Vert r_c\Vert^2\le\phi$. The part in the span is a linear function of the rows of $F$, that is, of $f$. A linear probe can produce it. The remaining squared error is $\sum_c\Vert r_c\Vert^2\le\phi/\lambda_{k+1}$. Finally, if the probe names a wrong class for a view, some wrong entry is at least as large as the right one. The squared distance to the one-hot label is then at least $\frac12$. (With $q$ for both entries, $(1-q)^2+q^2$ is smallest at $q=\frac12$.) So the share of errors is at most twice the squared error. This completes the proof.

The two numbers say what augmentations must do. They should rarely connect different classes: small $\phi$. They should connect each class well inside, so that the graph has at most $k$ separate clusters: then $\lambda_{k+1}$ is large. If the graph had $k+1$ separate parts, $\lambda_{k+1}$ would be zero and the bound empty. So the embedding needs at least as many dimensions as there are clusters. HaoChen et al. state their main theorem with the connection inside the clusters in place of the eigenvalue, and also treat finite samples.

The program builds a graph with 48 views in 4 classes and minimizes the loss by gradient descent.

```python
# The augmentation graph: the spectral contrastive loss is minimised by the top eigenvectors, and probe error tracks the eigengap.
def augmentation_graph_checks():
    import numpy as np, torch
    rng = np.random.default_rng(2501); g = torch.Generator().manual_seed(2501)
    C, m = 4, 12; N = C * m; cls = np.repeat(np.arange(C), m)
    def graph(alpha):                                               # P(positive pair crosses classes) is about alpha
        A = rng.random((N, N)) * (cls[:, None] == cls[None]) + alpha * rng.random((N, N)) * (cls[:, None] != cls[None])
        A = (A + A.T) / 2; np.fill_diagonal(A, 0); return A / A.sum()   # joint distribution of positive pairs
    def spectral_min(A, k, steps=3000):                              # minimise -2 tr(F^T A F) + ||F^T diag(w) F||_F^2 over F (N x k)
        w = torch.tensor(A.sum(1)); At = torch.tensor(A)
        F = (0.1 * torch.randn(N, k, generator=g, dtype=torch.float64)).requires_grad_(); opt = torch.optim.Adam([F], lr=0.01)
        for _ in range(steps):
            loss = -2 * torch.trace(F.T @ At @ F) + ((F.T @ torch.diag(w) @ F) ** 2).sum()   # = sum_{x,x'} w_x w_x' (f_x . f_x')^2
            opt.zero_grad(); loss.backward(); opt.step()
        return F.detach().numpy()
    def probe_acc(Z):                                                # least-squares linear probe on one-hot labels, train = test
        Y = np.eye(C)[cls]; Zb = np.c_[Z, np.ones(N)]; coef = np.linalg.lstsq(Zb, Y, rcond=None)[0]
        return np.mean((Zb @ coef).argmax(1) == cls)
    for alpha in (0.02, 0.3):
        A = graph(alpha); w = A.sum(1); An = A / np.sqrt(np.outer(w, w))
        lam, U = np.linalg.eigh(An); lam, U = lam[::-1], U[:, ::-1]
        cross = A[cls[:, None] != cls[None]].sum()
        for k in (2, 4):
            F = spectral_min(A, k); Fs = F * np.sqrt(w)[:, None]          # learned embedding in the normalised coordinates
            Q = np.linalg.qr(Fs)[0]; overlap = np.linalg.svd(Q.T @ U[:, :k], compute_uv=False).min()
            gap = 1 - lam[k]                                              # (k+1)-th smallest eigenvalue of the normalised Laplacian
            print(f"cross-class mass {cross:.3f}, k={k}: Laplacian eigenvalue {gap:.3f}, ratio {cross / gap:.3f}; learned span vs top-{k} eigenvectors: "
                  f"smallest principal cosine {overlap:.4f}; linear-probe accuracy {probe_acc(F):.3f}")
            assert overlap > 0.999
augmentation_graph_checks()
```

| Pairs across classes, $\phi$ | Dimensions $k$ | $\lambda_{k+1}$ | Bound on the errors, $2\phi/\lambda_{k+1}$ | Errors of the probe |
| --- | --- | --- | --- | --- |
| 6.4 percent | 2 | 0.083 | 1.53, empty | 25 percent |
| 6.4 percent | 4 | 0.843 | 0.15 | 0 |
| 49.3 percent | 2 | 0.649 | 1.52, empty | 50 percent |
| 49.3 percent | 4 | 0.929 | 1.06, empty | 0 |

In every case the learned embedding spans the $k$ leading eigenvectors, as the theorem demands (smallest principal cosine 1.0000). In the last row the bound promises nothing, and still the probe is perfect. An upper bound that is empty is no prediction of failure.

**What the guarantees leave out.** They speak about the minimum of the loss for the population and for a network that can represent every function. Saunshi et al. (2022) show cases in which such an analysis gives an empty statement although training works: networks with the same augmentations and the same contrastive loss can differ widely on the later task. The inductive bias of the architecture is a part of the explanation. The order A, C, B, D of the four leaves on the circle was an example.

### How the representation develops: stepwise learning

Do all features grow together during training? Simon et al. (2023) solve a simplified Barlow Twins. The embeddings are $z=Wx$, and the loss is $\Vert WGW^\top-I\Vert_F^2$. The matrix $G$ contains the correlations between the inputs of the two views and has the eigenvalues $\lambda_1>\lambda_2>\dots$. Suppose each row of $W$ points along one eigenvector (small random starts lead approximately to this). Then for one direction with the weight $w$ the embedding has the eigenvalue $e=w^2\lambda$, and its loss is $(w^2\lambda-1)^2$. The derivative for $w$ is $4\lambda w(w^2\lambda-1)$. With the learning rate $\eta$, $w$ changes by $-4\eta\lambda w(w^2\lambda-1)$ per step. For $e$ we have $\dot e=2\lambda w\dot w$, so

```math
\dot e=8\eta\lambda\,e\,(1-e)
\qquad\Longrightarrow\qquad
e(t)=\frac{1}{1+\big(\frac1{e_0}-1\big)e^{-8\eta\lambda t}} .
```

This is the logistic curve, known from the growth of populations. Starting from a tiny $e_0$, it stays near zero for a long time, then rises quickly and stops at 1. It passes one half when $e^{8\eta\lambda t}=\frac1{e_0}-1$, at about

```math
t_{1/2}\approx\frac{\log(1/e_0)}{8\eta\lambda} .
```

The time is inversely proportional to the eigenvalue. *The directions are learned one after another, the strongest first, with pauses in between.* A direction with a tenth of the eigenvalue needs ten times as long. Hence the effective rank grows during the training. A model that is stopped early has few directions, and fine details with small eigenvalues come last. The authors observe the same steps when they train ResNets with Barlow Twins, SimCLR and VICReg.

**Dimensional collapse in contrastive learning.** Contrastive methods have negatives, and still their embeddings often use only a part of the dimensions. Jing et al. (2022) name two mechanisms. First, *strong augmentation*: if the views change a feature more than the examples differ in it, the feature is of little use for recognizing the pair, and its weight goes down. Second, *depth*: in a product of several matrices, gradient descent prefers solutions of low rank, even without such features.

The first mechanism can be calculated for the spectral loss. Take one input feature with the variance $a$ between the examples, disturbed by independent noise of variance $b$ in each view, and the embedding $z=wx$. For Gaussian data, $\mathbb E[z z^+]=w^2a$ and $\mathbb E[(zz')^2]=w^4(a+b)^2$ for independent examples. The loss $-2w^2a+w^4(a+b)^2$ is smallest at $w^2=a/(a+b)^2$. The variance of the embedding is then

```math
w^2(a+b)=\frac{a}{a+b}.
```

This is the share of the variance that comes from the example and not from the disturbance. If the signal is 8 times the noise, the direction gets 0.89. If it is an eighth, 0.11. And if the embedding has fewer dimensions than there are features, the directions with the smallest shares are dropped entirely. The program trains InfoNCE on such data, and checks the stepwise growth.

```python
# Learning dynamics: stepwise learning of eigenmodes, and dimensional collapse under strong augmentation.
def ssl_dynamics_checks():
    import numpy as np, torch
    g = torch.Generator().manual_seed(2502)
    # 1. Linearised Barlow Twins, L = ||W G W^T - I||_F^2 with view cross-correlation G; small init; plain gradient descent.
    lam = torch.tensor([4.0, 2.0, 1.0, 0.5], dtype=torch.float64)
    Q = torch.linalg.qr(torch.randn(6, 6, generator=g, dtype=torch.float64))[0]
    G = Q[:, :4] @ torch.diag(lam) @ Q[:, :4].T                           # rank-4 cross-correlation in 6 dimensions
    W = (1e-4 * torch.randn(4, 6, generator=g, dtype=torch.float64)).requires_grad_()
    lr, t_half = 0.005, [None] * 4
    for step in range(6000):
        loss = ((W @ G @ W.T - torch.eye(4, dtype=torch.float64)) ** 2).sum()
        gW, = torch.autograd.grad(loss, W)
        with torch.no_grad():
            W -= lr * gW
            ev = torch.sort(torch.linalg.eigvalsh(W @ G @ W.T), descending=True).values
            for i in range(4):
                if t_half[i] is None and ev[i] > 0.5: t_half[i] = step
    pred = [np.log(0.5 / 1e-8) / (8 * lr * l.item()) for l in lam]       # e_i grows like exp(8 lr lambda_i t) from ~1e-8
    print("time steps at which embedding eigenvalue i passes 0.5:", t_half, " predicted (same order, ratios 1:2:4:8):", [round(p) for p in pred])
    ratios = [t_half[i] / t_half[0] for i in range(4)]
    print("measured ratios to the first mode:", [round(r, 2) for r in ratios])
    assert all(t_half[i] < t_half[i + 1] for i in range(3))
    # 2. Linear InfoNCE with augmentation noise larger than the data variance in some directions.
    rng = np.random.default_rng(2503)
    data_var = np.array([4.0, 3.0, 2.0, 1.0, 0.5, 0.25]); aug_var = np.array([0.5, 0.5, 0.5, 2.0, 2.0, 2.0])
    X = torch.tensor(rng.normal(size=(20000, 6)) * np.sqrt(data_var))
    Wc = (0.1 * torch.randn(6, 6, generator=g, dtype=torch.float64)).requires_grad_(); opt = torch.optim.Adam([Wc], lr=0.01)
    noise = lambda m: torch.tensor(rng.normal(size=(m, 6)) * np.sqrt(aug_var))
    for step in range(2000):
        idx = torch.tensor(rng.integers(0, 20000, 256)); x = X[idx]
        z1, z2 = (x + noise(256)) @ Wc.T, (x + noise(256)) @ Wc.T
        z1 = z1 / z1.norm(dim=1, keepdim=True); z2 = z2 / z2.norm(dim=1, keepdim=True)
        logits = z1 @ z2.T / 0.2; lab = torch.arange(256)
        loss = 0.5 * (torch.nn.functional.cross_entropy(logits, lab) + torch.nn.functional.cross_entropy(logits.T, lab))
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        sens = torch.linalg.norm(Wc, dim=0).numpy()                      # how strongly the embedding reads each input direction
        Z = X @ Wc.T; spec = torch.linalg.svdvals(Z - Z.mean(0)).numpy(); spec = spec / spec.max()
    print("data variance / augmentation variance per input direction:", np.round(data_var / aug_var, 2).tolist())
    print("embedding weight on each input direction (column norms of W):", np.round(sens, 3).tolist())
    print("normalised singular values of the embedding:", np.round(spec, 3).tolist())
    assert sens[:3].min() > 2 * sens[3:].max() and spec.min() < 0.1
ssl_dynamics_checks()
```

| Direction | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| step at which the eigenvalue passes 0.5 | 103 | 233 | 472 | 949 | | |
| predicted | 111 | 222 | 443 | 886 | | |
| signal variance / disturbance | 8 | 6 | 4 | 0.5 | 0.25 | 0.125 |
| weight on the input after InfoNCE | 1.117 | 1.163 | 1.223 | 0.497 | 0.389 | 0.310 |
| singular value of the embedding | 1.000 | 0.907 | 0.768 | 0.222 | 0.122 | 0.069 |

(The first two rows belong to the first experiment with four directions, the others to the second with six.) The disturbed directions are weakened strongly but do not vanish in this shallow model. Jing et al. propose DirectCLR, which applies the loss directly to a part of the encoder's output and needs no trained projection head. On the role of that head, Manna et al. (2026) report that the loss of rank happens mostly in the last layer, which agrees with throwing it away.

### Identifiability: when does a representation recover the generating factors?

Suppose the pictures were produced from hidden variables: spots, light, position. Can a learner find these variables from the pictures alone? Without further assumptions, no. For independent factors one can construct another set of factors, completely mixed, that produces exactly the same distribution of pictures (Locatello et al., 2019; Chapter 22). Pairs of views are such a further assumption, and they help. We say that something is **identifiable** if the data determine it up to a harmless change, such as a rotation.

**Zimmermann et al. (2021)** assume that the hidden variables $u$ are uniform on a unit sphere. The picture $x=g(u)$ is an unknown function that never maps two different $u$ to the same picture. The partner $\tilde u$ in a positive pair is drawn near $u$ with a density proportional to $e^{\kappa u^\top\tilde u}$, the von Mises–Fisher distribution, a kind of Gaussian on the sphere. Then the minimizer of InfoNCE recovers $u$ up to a rotation or reflection. The core of the proof fits into a few lines. Let $h(u)=f(g(u))$ be the embedding as a function of the hidden variables, with $\tau=1/\kappa$. For many negatives, the best score equals the log density ratio up to a function of the anchor, as we derived. The marginal is uniform, so

```math
\kappa\,h(u)^\top h(\tilde u)=\kappa\,u^\top\tilde u+c(u)\quad\text{for all }u,\tilde u .
```

Set $\tilde u=u$. Both dot products are 1, so $c(u)=0$. Hence $h(u)^\top h(\tilde u)=u^\top\tilde u$ for all pairs. A map of the sphere that preserves all dot products is a rotation or a reflection. So the embedding *is* the hidden variable, seen from another side. The assumptions are strong. The authors report that the result holds approximately in experiments that violate them. Rusak et al. (2024) study the most doubtful one, that all hidden variables change by the same amount between the views. In practice cropping changes some a lot and others little. They propose a version of the loss that learns this difference. It recovers more of the information, at a cost in accuracy on the later task.

**Von Kügelgen et al. (2021)** split the hidden variables into *content*, which the augmentation never changes, and *style*, which it may change. The two may depend on each other. Under suitable conditions, learning from pairs identifies the content up to an invertible function. Two readings are important. What is identified is the *block* as a whole, not the single variables in it, so nothing is said about separating them. And what counts as content is decided by the augmentation. This is the precise form of a sentence from the beginning: the choice of the views decides what counts as an accident. With two kinds of data, such as pictures and captions, the content is what both share (Daunhawer et al., 2023; Chapter 26).

LeJEPA belongs to this line too. Zheng et al. (2026) start from its identification of the hidden state up to a linear map, and add a penalty that recovers the single variables, if different variables influence different parts of the observation.

## Scaling self-supervised vision

### DINOv2: curated data and combined losses

DINOv2 (Oquab et al., 2024) showed that vision features without any text can serve many tasks at once, without fine-tuning. It combines what we have derived: the DINO loss on whole pictures, the iBOT loss on hidden patches with the teacher's features as the target, Sinkhorn steps in place of centring, and the KoLeo term. The largest model has about one billion parameters, and smaller ones are distilled from it. The data matter as much. The authors did not use random web pictures. They took several curated data sets, searched a huge collection for similar pictures, removed near-duplicates and obtained 142 million. In their table of ablations the KoLeo term raises the k-NN accuracy from 76.6 to 78.9 percent.

A side effect of large vision transformers is a small number of patches with extremely long feature vectors, mostly in empty background. The network uses them as a scratchpad for global information, and they spoil the map of features. Darcet et al. (2024) give the network a few extra tokens, called **registers**, and the disturbance disappears.

### Language-free scaling

Does a vision model need language to become good? Models such as CLIP, trained on pictures with captions, had been ahead in answering questions about pictures. But they had also been trained on other data. Fan et al. (2025) trained both kinds on the *same* pictures. In this controlled comparison the models without language improved more with data and size, did not saturate up to seven billion parameters, and reached the level of CLIP on a wide range of tasks. This is a good example of a confounded comparison: two causes, language and data, had changed together. In the other direction, Bolya et al. (2025) show that contrastive training with captions alone gives strong features for many tasks too, but in the *middle* layers and not at the output.

### Gram anchoring (DINOv3)

When a large model is trained for very long, something odd happens. The accuracy for whole pictures keeps rising while the features of single patches get worse. If one marks a patch on a cat's ear, at first only similar patches light up. Later the map becomes noisy. Tasks that need one answer per pixel, such as segmentation and depth, suffer. The losses for whole pictures and for patches pull in different directions, and the first one wins.

DINOv3 (Siméoni et al., 2025) trains a model of seven billion parameters on 1.7 billion pictures and repairs this. For one picture with $P$ patches, let $X_S$ be the matrix with the student's patch features in its rows, each of length one. The product $X_SX_S^\top$ is the **Gram matrix**. Its entry $(i,j)$ is the similarity of the patches $i$ and $j$. Let $X_G$ be the same for the *Gram teacher*, an earlier state of the model whose patch features were still good. The additional loss is

```math
\mathcal L_{\mathrm{Gram}}=\big\Vert X_SX_S^\top-X_GX_G^\top\big\Vert_F^2 .
```

Why not simply demand $X_S=X_G$? This would tie the student to the old features and stop its progress. The Gram matrix ties only the *relations* between the patches. Multiply all features by a rotation matrix $R$. Then $X_SR(X_SR)^\top=X_SRR^\top X_S^\top=X_SX_S^\top$, and the loss does not notice. So the features may move and improve as long as the pattern of similarities stays. The loss is added after one million steps, and the paper reports that it repairs even strongly degraded features, with clear gains within the first 10,000 steps.

The program checks this invariance and the two earlier topics, Sinkhorn's balanced assignment and the KoLeo term.

```python
# Clustering-based SSL and DINOv3's regulariser: Sinkhorn equipartition, the KoLeo entropy estimator, Gram-matrix invariances.
def clustering_and_gram_checks():
    import numpy as np
    from scipy.special import gammaln, digamma
    rng = np.random.default_rng(2504)
    # 1. Sinkhorn-Knopp (SwAV, DINOv2 teacher): equal prototype usage; softmax keeps a shared bias.
    B, K, eps = 512, 16, 0.05
    S = rng.normal(0, 0.1, (B, K)); S[:, 0] += 0.15; S[np.arange(B), rng.integers(0, K, B)] += 0.2   # shared bias + per-sample signal
    def two_entropies(Q):
        Q = Q / Q.sum(1, keepdims=True); pbar = Q.mean(0)
        return -(Q * np.log(Q + 1e-12)).sum(1).mean(), -(pbar * np.log(pbar + 1e-12)).sum()
    P_soft = np.exp((S - S.max(1, keepdims=True)) / eps); P_soft /= P_soft.sum(1, keepdims=True)
    Q = np.exp((S - S.max()) / eps)
    for _ in range(50):                                             # alternate: columns sum to 1/K, rows to 1/B
        Q /= Q.sum(0, keepdims=True); Q /= K; Q /= Q.sum(1, keepdims=True); Q /= B
    for name, M in (('softmax', P_soft), ('Sinkhorn', Q * B)):
        h_bar, h_pbar = two_entropies(M)
        print(f"{name:8s}: largest prototype share {(M / M.sum(1, keepdims=True)).mean(0).max():.3f} (uniform {1 / K:.3f}), "
              f"mean per-sample entropy {h_bar:.2f}, entropy of the mean {h_pbar:.2f} (log K = {np.log(K):.2f}), I(x; k) = {h_pbar - h_bar:.2f} nats")
    # 2. KoLeo: the Kozachenko-Leonenko estimator from nearest-neighbour distances recovers a Gaussian's entropy.
    for d in (2, 8):
        X = rng.normal(size=(4000, d)); D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); np.fill_diagonal(D, np.inf)
        rho = D.min(1); logV = d / 2 * np.log(np.pi) - gammaln(d / 2 + 1)
        H_kl = d * np.mean(np.log(rho)) + logV + digamma(4000) - digamma(1)
        print(f"d={d}: Kozachenko-Leonenko entropy {H_kl:.3f} nats, exact {0.5 * d * np.log(2 * np.pi * np.e):.3f}")
    Z = rng.normal(size=(1000, 16)); Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    Zc = Z.copy(); Zc[:500] = Zc[0] + 0.01 * rng.normal(size=(500, 16)); Zc /= np.linalg.norm(Zc, axis=1, keepdims=True)
    def koleo(Z): D = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1)); np.fill_diagonal(D, np.inf); return -np.mean(np.log(D.min(1)))
    print(f"KoLeo loss on the sphere: uniform {koleo(Z):.2f}, half the points in one tight cluster {koleo(Zc):.2f}")
    # 3. Gram anchoring: ||X_s X_s^T - X_g X_g^T||_F^2 on L2-normalised patch features.
    n, d = 196, 64
    Xg = rng.normal(size=(n, d)); Xg /= np.linalg.norm(Xg, axis=1, keepdims=True)
    gram = lambda X: X @ X.T
    loss = lambda Xs: ((gram(Xs) - gram(Xg)) ** 2).sum()
    Rot = np.linalg.qr(rng.normal(size=(d, d)))[0]
    blur = 0.5 * Xg + 0.5 * Xg.mean(0); blur /= np.linalg.norm(blur, axis=1, keepdims=True)
    noisy = Xg + 0.1 * rng.normal(size=(n, d)); noisy /= np.linalg.norm(noisy, axis=1, keepdims=True)
    print(f"Gram loss: rotated features {loss(Xg @ Rot):.1e}; features pulled halfway to the image mean {loss(blur):.1f}; "
          f"independent noise of 0.1 per coordinate {loss(noisy):.1f}")
    assert loss(Xg @ Rot) < 1e-20
clustering_and_gram_checks()
```

| Check | Result |
| --- | --- |
| largest share of one prototype, softmax | 0.276 (balanced would be 0.063) |
| largest share of one prototype, Sinkhorn | 0.063 |
| information between picture and prototype, softmax and Sinkhorn | 1.41 and 1.55 nats |
| entropy estimate in 2 dimensions, and exact value | 2.887 and 2.838 |
| entropy estimate in 8 dimensions, and exact value | 11.223 and 11.352 |
| KoLeo loss, uniform points and half of them in one cluster | 0.29 and 1.88 |
| Gram loss after a rotation | $4\times10^{-28}$, rounding only |
| Gram loss, features pulled halfway to their mean | 12.7 |
| Gram loss, noise of 0.1 per coordinate | 471.7 |

Do not compare the last two numbers with each other. The random features of this test have a mean near zero, so pulling them towards it changes little after the normalization. The noise, on the other hand, has the length 0.8 in 64 dimensions, almost as long as the features themselves.

### What came after DINOv3

The developments of 2026 go in three directions. *Simpler losses.* JEM (Seitzer et al., 2026) derives one objective from information theory: corresponding patches of different views should agree, with terms that preserve information and structure. The authors train it from 300 million to seven billion parameters and report better panoptic segmentation than DINOv3 at the largest size, with 12 times less data and no refinement stage. *Smaller models.* EUPE (Zhu et al., 2026) distils several expert encoders first into one large model and from there into small ones for mobile devices. *Cheaper training.* Mamaghan et al. (2026) start with a shallow network and insert layers during the training. They report 14 to 25 percent less computing for MAE and DINOv3 together with better results.

And which method should one take with modest means? Englert and Dubbelman (2026) compare contrastive, reconstruction, feature-prediction and diffusion objectives for pictures and videos with the same data, architecture and computing. Training in the style of DINOv2 was the most reliable overall. Adding a video objective improved classification and segmentation but harmed tracking and the estimation of the camera position. There is no best representation without a task.

## The geometry of embedding spaces

### Anisotropy and hubness

Embeddings are often compared by their cosine similarity. Two effects can spoil this in many dimensions.

**A common direction.** Suppose all embeddings share a large part $\mu$, so $x=\mu+\varepsilon$, where the entries of $\varepsilon$ are independent with variance $\sigma^2$ in $d$ dimensions. For two unrelated items the expected dot product is $\Vert\mu\Vert^2$, and the squared length is about $\Vert\mu\Vert^2+d\sigma^2$. So their cosine is not near 0 but near

```math
\frac{\Vert\mu\Vert^2}{\Vert\mu\Vert^2+d\sigma^2}.
```

For $\Vert\mu\Vert=8$, $d=256$ and $\sigma=1$ this is $64/320=0.2$. The laboratory measures 0.199, and after subtracting the mean −0.002. Embeddings with such preferred directions are called **anisotropic**. Ethayarajh (2019) found this in all layers of several language models. The useful range of similarities becomes narrow, and a fixed threshold such as "0.8 means similar" is meaningless. The usual remedies are to subtract the mean of a reference collection, and sometimes to remove a few dominant directions.

**Hubs.** Count for every item how often it is among the $k$ nearest neighbours of the others. The average is $k$. In low dimensions the counts stay not far from $k$. In high dimensions a few items appear in very many lists and many items in none (Radovanović, Nanopoulos and Ivanović, 2010). The popular ones are called **hubs**. The reason is the geometry. The squared distance from a random point $q$ to an item $x$ is about $\Vert q\Vert^2+\Vert x\Vert^2$, since random directions are nearly perpendicular. So an item with a small $\Vert x\Vert$, close to the centre, is a little nearer to *all* points at once. In few dimensions the direction matters more than this small advantage. In many dimensions the distances of different items hardly differ, and the small advantage decides.

| Dimension, 3,000 Gaussian points, $k=10$ | Largest count | Skewness of the counts | Points that are nobody's neighbour |
| --- | --- | --- | --- |
| 3 | 19 | −0.31 | 0.2 percent |
| 30 | 164 | 3.60 | 11.5 percent |
| 300 | 894 | 13.24 | 28.2 percent |

(Skewness measures how much longer the tail is on the right side.) In a search system a hub is returned for many unrelated questions.

**Repairs.** Subtracting the mean does not change Euclidean distances, so it cannot remove hubs there. It does change cosines. A direct repair is **CSLS**, cross-domain similarity local scaling (Conneau et al., 2018), which was made for finding translations of words. It lowers the score of items that are close to everything:

```math
\mathrm{CSLS}(x,y)=2\cos(x,y)-r_T(x)-r_S(y).
```

Here $r_T(x)$ is the mean cosine of the query $x$ with its $k$ nearest items, and $r_S(y)$ the mean cosine of the item $y$ with its $k$ nearest queries. A hub has a large $r_S(y)$ and is punished. An example: item 1 has the cosine 0.70 with the query and $r_S=0.65$, item 2 has 0.66 and $r_S=0.40$. The term $r_T$ is the same for both, so it can be left out of the comparison. The scores are $1.40-0.65=0.75$ and $1.32-0.40=0.92$. The second item wins. Program 8 tries both repairs on items that contain different amounts of a common direction.

```python
# Hubs in a retrieval between two spaces, and two repairs.
import torch
import torch.nn.functional as F

def retrieval(shift, seed=0, n=2000, d=50, k=10):
    """Query i should find item i. Items share an offset of length shift."""
    g = torch.Generator().manual_seed(seed)
    core = torch.randn(n, d, generator=g)
    query = core + 1.6 * torch.randn(n, d, generator=g)
    # Items differ in how much of a common direction they contain.
    amount = shift * torch.rand(n, 1, generator=g)
    direction = F.normalize(torch.ones(1, d), dim=1)
    item = core + amount * direction
    query = query + shift * direction

    def report(q, x, name):
        s = F.normalize(q, dim=1) @ F.normalize(x, dim=1).T
        r_q = s.topk(k, dim=1).values.mean(1, keepdim=True)
        r_x = s.topk(k, dim=0).values.mean(0, keepdim=True)
        for kind, score in (("cosine", s), ("CSLS", 2 * s - r_q - r_x)):
            top = score.argmax(1)
            hit = (top == torch.arange(n)).float().mean().item()
            most = torch.bincount(top, minlength=n).max().item()
            print(f"{name:9s} {kind:7s} recall@1 {hit:.3f}"
                  f"   most frequent item returned {most} times")
    report(query, item, "raw")
    report(query - query.mean(0), item - item.mean(0), "centred")

retrieval(shift=12.0)
```

| Similarity | Correct item first | Largest number of times one item is returned |
| --- | --- | --- |
| cosine | 0.437 | 9 |
| CSLS | 0.601 | 6 |
| cosine after centring both sides | 0.612 | 4 |
| CSLS after centring | 0.633 | 4 |

Here the cheap centring does most of the work, because we built the problem from a common direction. In a real system, find out which effect you have. Pachet (2026) found in text retrieval that the hubs lie near the centre of the *questions*, not of the documents, and that removing them did not bring back the lost quality; rewriting the questions in the style of the documents did.

These effects also disturb evaluations. A k-NN classifier reads neighbourhoods and suffers from both. A linear probe does not notice a common direction, because its constant term absorbs it. So two representations can change places between the two tests for reasons of geometry and not of content.

## The information bottleneck

What should a good representation contain, in the language of information? For a later task with the answer $Y$ it should keep what $X$ says about $Y$ and forget the rest. Tishby, Pereira and Bialek (1999) turn this into an optimization, the **information bottleneck**:

```math
\min_{p(z\mid x)}\ I(X;Z)-\beta\, I(Z;Y).
```

The first term is the price for everything that $Z$ remembers about the input. The second is the reward for what it says about the answer. The number $\beta>0$ is the exchange rate. (Some authors write the same trade as maximizing $I(Z;Y)-\beta' I(Z;X)$, with $\beta'=1/\beta$.)

The representation is computed from $X$ alone. So the answer influences $Z$ only through $X$, and the *data-processing inequality* (Chapter 3) says $I(Z;Y)\le I(X;Y)$. No encoder can add information about the answer. If $Z$ reaches $I(Z;Y)=I(X;Y)$ it is called **sufficient**. The sufficient one with the smallest $I(X;Z)$ is called **minimal**.

For the four leaves, let $X$ be one of the four with equal probability, and $Y$ healthy or diseased. A copy, $Z=X$, has $I(X;Z)=\log4=1.386$ and $I(Z;Y)=\log2=0.693$. The encoder "sign of $s$" has $I(X;Z)=0.693$ and $I(Z;Y)=0.693$: sufficient and minimal. The constant encoder has 0 and 0. The value of the objective is $1.386-0.693\beta$ for the copy, $0.693-0.693\beta$ for the sign and 0 for the constant. The sign always beats the copy. It beats the constant as soon as $\beta>1$. For $\beta<1$ the best representation is to forget everything, a collapse by choice.

**Variational information bottleneck.** For pictures these quantities cannot be computed. Alemi et al. (2017) replace them by bounds. A decoder $q(y\mid z)$ gives $I(Z;Y)\ge\mathbb E[\log q(y\mid z)]+H(Y)$, because a wrong decoder can only have a larger cross-entropy. A fixed distribution $r(z)$ gives $`I(X;Z)\le\mathbb E_x[\mathrm{KL}(p(z\mid x)\Vert r(z))]`$, because the best such $r$ would be the true marginal of $z$. Together the loss is the cross-entropy of the labels plus $1/\beta$ times a KL term. It looks like the loss of a variational autoencoder (Chapter 22), with the label in place of the reconstruction. The encoder must add noise, since otherwise the KL term is infinite. The authors report better generalization and more robustness against adversarial changes than with other regularizers.

**A famous claim and its status.** Shwartz-Ziv and Tishby (2017) reported that networks first fit the labels and then, in a longer second phase, compress: $I(X;Z)$ of the hidden layers falls. They saw this compression as the reason why networks generalize. Saxe et al. (2018) contradicted. The compression appeared with activation functions that saturate, such as tanh, and not with the ReLU function, and networks without compression generalized as well. There is also a problem with the measurement. If $X$ is continuous and the network is deterministic, $I(X;Z)$ is infinite in general, or constant. The finite values came from sorting the activations into bins. When a tanh unit saturates, all its values fall into the outer bins, and the number falls. What was measured was the bins. So the bottleneck is a useful objective and a useful way to think, but not an established explanation of generalization. An interviewer who asks about it usually wants this distinction.

**The link to two views.** Self-supervised learning has no $Y$. If one assumes that everything important for later tasks is shared by both views, then the other view can play the role of $Y$: keep what predicts it, and drop what is special to one view. The whole weight rests on the assumption. If the views have different colours and the task needs colour, the "minimal" representation is wrong for this task.

## Evaluating representations

### Why the pretext loss is not enough: the four leaves once more

We saw two arrangements of the leaves on a circle, in the order A, B, D, C and in the order A, C, B, D. Both have exactly the same InfoNCE loss, 0.627 at $\tau=1$. In the first, A and B lie side by side, and a straight line separates healthy from diseased. In the second, the classes alternate like the corners of the "either, but not both" problem, and a linear probe gets at most three of the four right. The two nearest neighbours of A are C and D, so a nearest-neighbour vote is wrong for every leaf. So the loss cannot decide which of the two representations is better. Only a test with labels can.

### Five tests that measure different things

| Test | What is trained | What it measures | Weak point |
| --- | --- | --- | --- |
| k-NN | nothing | whether neighbours have the same label | depends on scale, hubs, normalization |
| linear probe | one linear layer | whether the information is easy to read | does not see information in nonlinear form |
| attentive probe | one attention layer | the same, for sets of patches or frames | more parameters, compare only with itself |
| fine-tuning | the whole network | the quality as a starting point | much data can hide a poor start |
| few labels | a probe or the network, 1 or 10 percent of the labels | what is saved in labels | large variation between label sets |

None is *the* right test. They answer different questions, and they can order the same models differently: masked autoencoders do poorly with a linear probe and well after fine-tuning. Decide first how the representation will be used. A search system needs neighbourhoods. A model on a robot will be frozen with a small head. A medical project may fine-tune with 300 labels.

The usual k-NN test (Wu et al., 2018) lets the $k$ nearest training images vote with the weights $e^{s/T}$, where $s$ is the cosine similarity and $T=0.07$. DINO found $k=20$ best in its setting. For **dense tasks**, such as segmentation and depth, one trains a linear layer on every patch feature and measures the overlap of the regions or the error in depth. The behaviour of DINOv3 before Gram anchoring shows why this is a test of its own: the accuracy for whole pictures rose while the dense results fell.

Besides accuracy one can test the properties directly. *Invariance:* how much does the embedding change under a change that should not matter, compared with the distance between different pictures? *Equivariance:* can a linear map predict the new embedding from the old one and the change? *Shortcuts:* does the accuracy fall when the background is exchanged or a watermark removed?

### Without fooling yourself

**Freeze completely.** In a frozen encoder, the running averages of batch normalization must not change either, and dropout must be off. In PyTorch this is the evaluation mode. Switching off the gradients is not enough.

**Three parts, not two.** The strength of the probe's penalty, the learning rate, the layer and the number $k$ are chosen on validation data. The test data are used once. Suppose 40 probes are all pure guessing, and you report the best on 200 test pictures. The best of them reaches about 57.6 percent.

**Separate what belongs together.** Ten pictures of the same patient, frames of the same video or crops of the same photograph must all go into the same part. Otherwise the encoder needs only to recognize the patient. In the next program the labels are given to the patients by lot, so that *nothing* can be learned. A random split of the pictures still reports 98 percent.

```python
# Two ways to fool an evaluation: shared patients, and choosing on the test set.
import numpy as np

def knn(train, y, test, k):
    d = ((test[:, None] - train[None]) ** 2).sum(-1)
    near = np.argsort(d, axis=1)[:, :k]
    return (y[near].mean(1) > 0.5).astype(int)

def split_study(seed, patients=60, images=10, d=20):
    """Labels are pure chance per patient; features identify the patient."""
    rng = np.random.default_rng(seed)
    y = rng.permutation(np.repeat([0, 1], patients // 2))
    centre = rng.normal(size=(patients, d))
    x = np.repeat(centre, images, 0) + 0.5 * rng.normal(
        size=(patients * images, d))
    who = np.repeat(np.arange(patients), images)
    target = y[who]
    by_image = rng.permutation(len(x)) < len(x) // 2
    by_patient = np.isin(who, rng.permutation(patients)[: patients // 2])
    result = []
    for tr in (by_image, by_patient):
        guess = knn(x[tr], target[tr], x[~tr], 5)
        result.append(np.mean(guess == target[~tr]))
    return result

r = np.array([split_study(s) for s in range(20)])
print("no information about the label, 20 repetitions")
print("random split over images:  ", round(r[:, 0].mean(), 3))
print("split over patients:       ", round(r[:, 1].mean(), 3))

# The best of many useless probes, chosen on the test set itself.
rng = np.random.default_rng(0)
answers = rng.random((2000, 40, 200)) < 0.5
scores = answers.mean(-1)
print("best of 40 chance-level probes on 200 test images:",
      round(scores.max(1).mean(), 3))
```

| Labels by lot, 60 patients with 10 pictures each | Accuracy |
| --- | --- |
| random split over the pictures | 0.980 |
| split over the patients | 0.493 |

**Overlap with the pretraining data.** Using the test pictures without labels during the pretraining is not the same as using their labels. But the encoder has adapted to exactly these pictures, and the result may be better than on new ones. State it, and search for near-duplicates between the pretraining and the test data. With pictures from the web, assume that there are some.

**Equal effort.** Compare models with the same architecture, data, number of steps and amount of tuning, and give the total computing cost. One JEPA step costs less than one step with ten crops. Report several seeds, and show the baselines: raw input, a random network, and a network trained from scratch on the labels.

**The pretext loss is no evaluation.** A model can be excellent at its pretext task and poor afterwards. The collapsed SimSiam had the best possible loss.

### Judging without any labels

During the pretraining one wants to notice problems before a probe is run. The following signals are cheap. The standard deviation per output shows complete collapse. The effective rank shows dimensional collapse, if the scale is healthy. Alignment and uniformity on held-out pictures show which of the two is suffering. For DINO, the two entropies are informative. For contrastive losses, compare the loss with $\log N$.

They are alarms and not grades. A high effective rank can come from noise. In the study of Kakati (2026) mentioned above, the encoders lost part of their knowledge while most label-free signals improved. If you have even a hundred labels, use them for a regular small probe.

### When the numbers are poor: an order of checks

Suppose the loss falls and the probe is poor. Go from the cheap to the expensive. First compare with a random network and raw inputs through the *same* evaluation program. If the random network also gives an unexpected number, the error is in the evaluation. Then look at the standard deviation and the rank. If the scale is near zero, check that the target is detached, that the predictor is really used, that the EMA update runs, and that the learning rate and weight decay of the predictor are reasonable. If the rank is low, probe the features before the head, and look for augmentations that destroy what the task needs. If all statistics are healthy, look at the views themselves. Print 20 pairs. Could you tell that the two belong together, and by what? If by a colour histogram, a border or a time stamp, the network has found it too. Finally look at the nearest neighbours of some pictures. They show at once what the encoder regards as similar.

## Laboratories: the losses and the derivations in code

### Implementation laboratory

This program contains the losses in the form in which one would write them in an interview: NT-Xent with its index rule, the effective rank, VICReg, Barlow Twins, a small SimSiam and the masking of MAE with the inverse permutation.

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

# InfoNCE / NT-Xent for a batch of paired views, and its gradient structure.
def nt_xent(z1, z2, tau=0.1):
    z = F.normalize(torch.cat([z1, z2]), dim=1)          # (2N, d)
    N = z1.shape[0]
    sim = z @ z.T / tau
    sim.fill_diagonal_(float("-inf"))                     # a view is not its own candidate
    targets = (torch.arange(2 * N, device=z.device) + N) % (2 * N)
    return F.cross_entropy(sim, targets)

# One pair has no negatives. Two orthogonal pairs have two logit-zero negatives.
pairs = torch.eye(2)
torch.testing.assert_close(nt_xent(pairs[:1], pairs[:1]), torch.tensor(0.0))
expected_pair_loss = torch.log1p(2 * torch.exp(torch.tensor(-1.0)))
torch.testing.assert_close(nt_xent(pairs, pairs, tau=1.0), expected_pair_loss)

z1 = torch.randn(8, 16, requires_grad=True); z2 = z1.detach() + 0.1 * torch.randn(8, 16)
loss = nt_xent(z1, z2); loss.backward()
print("NT-Xent:", loss.item())

# Temperature sharpens the weighting of negatives.
anchor = F.normalize(torch.randn(16), dim=0)
cands = F.normalize(torch.randn(100, 16), dim=1)
for tau in [1.0, 0.1, 0.02]:
    p = torch.softmax(cands @ anchor / tau, 0)
    print(f"tau={tau}: weight on hardest negative {p.max().item():.3f}, effective number of negatives {1 / (p ** 2).sum().item():.1f}")

# Collapse diagnostics: per-dimension std and effective rank.
def effective_rank(Z):
    s = torch.linalg.svdvals(Z - Z.mean(0)); p = s / s.sum()
    return torch.exp(-(p * torch.log(p + 1e-12)).sum()).item()
healthy = torch.randn(512, 64); dim_collapsed = torch.randn(512, 4) @ torch.randn(4, 64); collapsed = torch.ones(512, 64) + 1e-4 * torch.randn(512, 64)
for name, Z in [("healthy", healthy), ("dimensional collapse", dim_collapsed), ("complete collapse", collapsed)]:
    print(f"{name:22s} mean std {Z.std(0).mean().item():.4f}  effective rank {effective_rank(Z):.1f}")
# For complete collapse the effective rank of the centered residual noise is meaningless: check the std first.

# VICReg terms.
def vicreg(z1, z2, lam=25.0, mu=25.0, nu=1.0, gamma=1.0):
    inv = F.mse_loss(z1, z2)
    def var(z): return F.relu(gamma - torch.sqrt(z.var(0) + 1e-4)).mean()
    def cov(z):
        zc = z - z.mean(0); c = (zc.T @ zc) / (len(z) - 1)
        return (c - torch.diag(torch.diag(c))).pow(2).sum() / z.shape[1]
    return lam * inv + mu * (var(z1) + var(z2)) + nu * (cov(z1) + cov(z2))
print("VICReg collapsed:", vicreg(collapsed, collapsed).item(), " healthy pair:", vicreg(healthy, healthy + 0.1 * torch.randn_like(healthy)).item())

# Barlow Twins loss on standardized embeddings.
def barlow(z1, z2, lam=5e-3):
    z1 = (z1 - z1.mean(0)) / z1.std(0); z2 = (z2 - z2.mean(0)) / z2.std(0)
    c = z1.T @ z2 / len(z1)
    on = (torch.diagonal(c) - 1).pow(2).sum(); off = (c - torch.diag(torch.diagonal(c))).pow(2).sum()
    return on + lam * off
print("Barlow, independent views:", barlow(healthy, torch.randn(512, 64)).item(), " aligned views:", barlow(healthy, healthy + 0.05 * torch.randn_like(healthy)).item())

# A miniature BYOL/SimSiam on 2D data: the stop-gradient matters.
def train_siamese(stop_grad, predictor=True, steps=600):
    torch.manual_seed(0)
    enc = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 16))
    pred = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 16)) if predictor else nn.Identity()
    opt = torch.optim.SGD(list(enc.parameters()) + list(pred.parameters()), lr=0.05, momentum=0.9, weight_decay=1e-4)
    X = torch.randn(1024, 8)
    for _ in range(steps):
        v1, v2 = X + 0.3 * torch.randn_like(X), X + 0.3 * torch.randn_like(X)
        z1, z2 = enc(v1), enc(v2); p1, p2 = pred(z1), pred(z2)
        t1, t2 = (z1.detach(), z2.detach()) if stop_grad else (z1, z2)
        loss = -(F.cosine_similarity(p1, t2).mean() + F.cosine_similarity(p2, t1).mean()) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    Z = F.normalize(enc(X), dim=1)
    return round(loss.item(), 3), round(Z.std(0).mean().item(), 4), round(effective_rank(Z), 2)
print("SimSiam (stop-grad + predictor): loss, std, erank =", train_siamese(True))
print("no stop-gradient:                loss, std, erank =", train_siamese(False))
# Without the stop-gradient the per-dimension std of normalized embeddings drops toward zero: collapse.

# MAE-style random masking with ids_restore.
def random_masking(x, ratio=0.75):
    B, N, D = x.shape; keep = int(N * (1 - ratio))
    noise = torch.rand(B, N); ids_shuffle = noise.argsort(1); ids_restore = ids_shuffle.argsort(1)
    visible = torch.gather(x, 1, ids_shuffle[:, :keep, None].expand(-1, -1, D))
    mask = torch.ones(B, N); mask[:, :keep] = 0; mask = torch.gather(mask, 1, ids_restore)
    return visible, mask, ids_restore
x = torch.arange(2 * 16 * 3, dtype=torch.float).view(2, 16, 3)
vis, mask, ids_restore = random_masking(x)
full = torch.cat([vis, torch.zeros(2, 16 - vis.shape[1], 3)], 1)
restored = torch.gather(full, 1, ids_restore[:, :, None].expand(-1, -1, 3))
assert torch.equal(restored[mask == 0], x[mask == 0])
assert (restored[mask == 1] == 0).all()
assert (mask.sum(1) == 12).all()
print("visible tokens:", vis.shape[1], " restoration puts visible tokens back in place:",
      torch.equal(restored[mask == 0], x[mask == 0]))
```

What to look at: with one pair the loss is exactly 0, and with two perpendicular pairs and $\tau=1$ it is $\log(1+2e^{-1})=0.551$, because the positive has the score 1 and both negatives have the score 0.

| Embeddings | Mean std | Effective rank | VICReg loss |
| --- | --- | --- | --- |
| healthy, 64 dimensions | 0.999 | 62.9 | 1.04 |
| rank 4 | 1.815 | 4.0 | |
| constant plus noise of 0.0001 | 0.0001 | 63.0 | 49.5 |

The third row has the highest rank. The small SimSiam ends at a loss of −0.969 with a standard deviation of 0.135, and without the stop-gradient at the perfect loss −1.000 with 0.008. *The better loss belongs to the useless network.*

### Checks of the derivations

The second program checks the limit of many negatives, the debiased estimate, the gradient of the distributed loss, the block-wise sum, the memory of the EMA, the two entropies of DINO, the bound for Barlow Twins, the two limits of masked prediction, and the geometry. Its numbers have been quoted in the sections above.

```python
# Checks for the derivations of this section.
import numpy as np, torch, torch.nn.functional as F
torch.manual_seed(0); rng = np.random.default_rng(0)

# 1. InfoNCE minus log K approaches the alignment-uniformity limit as K grows.
d, tau = 8, 0.5
x = F.normalize(torch.randn(4000, d), dim=1); y = F.normalize(x + 0.4 * torch.randn(4000, d), dim=1)   # y is uniform on the sphere by symmetry
s_pos = (x * y).sum(1) / tau
big = F.normalize(torch.randn(400000, d), dim=1)
limit = (-s_pos.mean() + torch.log(torch.exp(x[:200] @ big.T / tau).mean(1)).mean()).item()
for K in (16, 256, 4096):
    neg = F.normalize(torch.randn(4000, K, d), dim=2) if K <= 256 else None
    if neg is None:
        losses = []
        for i in range(0, 4000, 250):
            nb = F.normalize(torch.randn(250, K, d), dim=2); sn = torch.einsum('bd,bkd->bk', x[i:i+250], nb) / tau
            losses.append(-s_pos[i:i+250] + torch.logsumexp(torch.cat([s_pos[i:i+250, None], sn], 1), 1))
        L = torch.cat(losses).mean().item()
    else:
        sn = torch.einsum('bd,bkd->bk', x, neg) / tau; L = (-s_pos + torch.logsumexp(torch.cat([s_pos[:, None], sn], 1), 1)).mean().item()
    print(f"1. K={K:5d}: InfoNCE - log K = {L - np.log(K):.4f}   limit (alignment + uniformity) = {limit:.4f}")

# 2. Debiased negatives: the plain average over 'negatives' is biased by same-class samples; the debiased estimator removes it.
C, n_per = 10, 2000; centers = F.normalize(torch.randn(C, 16), dim=1)
lab = torch.arange(C).repeat_interleave(n_per); emb = F.normalize(centers[lab] + 0.5 * torch.randn(C * n_per, 16), dim=1)
t = 0.2; tp = 1 / C; biased, debiased, truth = [], [], []
for trial in range(300):
    a = int(rng.integers(C * n_per)); same = (lab == lab[a]).nonzero().flatten(); diff = (lab != lab[a]).nonzero().flatten()
    negs = emb[torch.from_numpy(rng.integers(0, C * n_per, 256))]; poss = emb[same[torch.from_numpy(rng.integers(0, len(same), 16))]]
    en = torch.exp(emb[a] @ negs.T / t).mean(); ep = torch.exp(emb[a] @ poss.T / t).mean()
    biased.append(en.item()); debiased.append(((en - tp * ep) / (1 - tp)).clamp(min=np.exp(-1 / t)).item())
    truth.append(torch.exp(emb[a] @ emb[diff].T / t).mean().item())
b, db, tr = map(np.array, (biased, debiased, truth))
print(f"2. mean relative error of the negative term: plain {np.mean((b - tr) / tr):+.3f}, debiased {np.mean((db - tr) / tr):+.3f}")

# 3. Distributed InfoNCE: a differentiable gather reproduces the global gradient; a detached gather does not.
R, bsz, din, dout = 4, 8, 12, 6; W = torch.randn(dout, din, requires_grad=True)
xa, xb = torch.randn(R * bsz, din), torch.randn(R * bsz, din)
enc = lambda inp: F.normalize(inp @ W.T, dim=1)
def global_loss():
    u, v = enc(xa), enc(xb); return F.cross_entropy(u @ v.T / 0.1, torch.arange(R * bsz))
g_true, = torch.autograd.grad(global_loss(), W)
def rank_grad(r, detach_others):
    u, v = enc(xa[r*bsz:(r+1)*bsz]), enc(xb)
    if detach_others:
        mask = torch.zeros(R * bsz, 1, dtype=torch.bool); mask[r*bsz:(r+1)*bsz] = True
        v = torch.where(mask, v, v.detach())
    loss = F.cross_entropy(u @ v.T / 0.1, torch.arange(r * bsz, (r + 1) * bsz))
    return torch.autograd.grad(loss, W)[0]
g_diff = sum(rank_grad(r, False) for r in range(R)) / R      # every rank back-propagates into all candidates (reduce-scatter of gradients)
g_det = sum(rank_grad(r, True) for r in range(R)) / R        # gradients reach only a rank's own candidates
rel = lambda g: ((g - g_true).norm() / g_true.norm()).item()
assert rel(g_diff) < 1e-5 and rel(g_det) > 0.01
print(f"3. relative gradient error: differentiable gather {rel(g_diff):.2e}, detached gather {rel(g_det):.3f}")

# 3b. Chunked log-sum-exp with a running maximum equals the full one.
s = torch.randn(3, 10000) * 20; m = torch.full((3,), -float('inf')); acc = torch.zeros(3)
for blk in s.split(1024, dim=1):
    m_new = torch.maximum(m, blk.max(1).values); acc = acc * torch.exp(m - m_new) + torch.exp(blk - m_new[:, None]).sum(1); m = m_new
assert torch.allclose(m + torch.log(acc), torch.logsumexp(s, 1), atol=1e-5)
print("3b. chunked LSE max abs error:", (m + torch.log(acc) - torch.logsumexp(s, 1)).abs().max().item())

# 4. EMA memory: weights (1-m) m^k; mean age m/(1-m), half-life ln 0.5 / ln m.
for mom in (0.99, 0.996, 0.999):
    print(f"4. m={mom}: mean age {mom/(1-mom):.0f} steps, half-life {np.log(0.5)/np.log(mom):.0f} steps")

# 5. DINO: centering and sharpening. Teacher logits with a shared dominant bias toward prototype 0.
B, K = 4096, 64; g = torch.randn(B, K) * 0.5; g[:, 0] += 2.0
H = lambda p: -(p * torch.log(p + 1e-12)).sum(-1)
for name, centre, tt in (("sharpen only", False, 0.04), ("centre only", True, 1.0), ("centre + sharpen", True, 0.04)):
    z = g - g.mean(0) if centre else g; P = torch.softmax(z / tt, 1)
    print(f"5. {name:16s}: mean per-sample entropy {H(P).mean():.2f}, entropy of the batch-mean distribution {H(P.mean(0)):.2f} (log K = {np.log(K):.2f})")

# 6. Barlow Twins: with perfectly invariant but rank-r standardized features, the off-diagonal sum is at least d(d/r - 1).
N, dd = 4096, 32
for r in (32, 16, 4):
    Z = torch.randn(N, r) @ torch.randn(r, dd); Z = (Z - Z.mean(0)) / Z.std(0, unbiased=False)
    Cm = Z.T @ Z / N; off = (Cm ** 2).sum() - (torch.diagonal(Cm) ** 2).sum()
    assert off.item() >= dd * (dd / r - 1) - 1e-3
    print(f"6. rank {r:2d}: off-diagonal sum {off:.1f}, lower bound {dd * (dd / r - 1):.1f}")
Zs = torch.randn(64, 256); print("6b. rank of the covariance of 64 samples in 256 dimensions:", torch.linalg.matrix_rank(torch.cov(Zs.T)).item())

# 7. Masked modelling. (a) Two conditionals are compatible with a joint iff p(a|b)/p(b|a) factorizes (rank 1).
P_joint = torch.tensor([[0.3, 0.1], [0.2, 0.4]])
c1 = P_joint / P_joint.sum(0, keepdim=True); c2 = P_joint / P_joint.sum(1, keepdim=True)   # p(x1|x2), p(x2|x1)
print("7a. singular values of the ratio matrix, compatible:", torch.linalg.svdvals(c1 / c2).round(decimals=4).tolist())
c1_bad = torch.tensor([[0.9, 0.2], [0.1, 0.8]]); c2_bad = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
print("7a. singular values of the ratio matrix, incompatible:", torch.linalg.svdvals(c1_bad / c2_bad).round(decimals=4).tolist())
# (b) Predicting two masked tokens independently loses exactly their mutual information.
J = torch.tensor([[0.45, 0.05], [0.05, 0.45]]); px, py = J.sum(1), J.sum(0)
print(f"7b. joint entropy {H(J.flatten()):.4f} nats, sum of marginal entropies {H(px) + H(py):.4f}, mutual information {(J * torch.log(J / (px[:, None] * py[None]))).sum():.4f}")

# 8. Geometry: a shared mean makes random pairs similar; centering removes it. Hubness grows with dimension.
mu = torch.zeros(256); mu[0] = 8.0; E = mu + torch.randn(5000, 256)
cos = lambda A: (F.normalize(A[:2500], dim=1) * F.normalize(A[2500:], dim=1)).sum(1).mean().item()
print(f"8. mean cosine of random pairs: raw {cos(E):.3f} (predicted {64 / (64 + 256):.3f}), centred {cos(E - E.mean(0)):.3f}")
from scipy.stats import skew
for dim in (3, 30, 300):
    X = torch.randn(3000, dim); D = torch.cdist(X, X); D.fill_diagonal_(float('inf'))
    occ = torch.bincount(D.topk(10, largest=False).indices.flatten(), minlength=3000).float()
    print(f"8b. d={dim:3d}: skewness of 10-occurrence {skew(occ.numpy()):.2f}, max {int(occ.max())}, points never a neighbour {(occ == 0).float().mean():.3f}")
```

| Part | What it shows | Result |
| --- | --- | --- |
| 1 | $L_K-\log K$ for $K=16,256,4096$, limit −1.091 | −0.921, −1.080, −1.090 |
| 2 | error of the negative term, plain and debiased | +14.3 and −0.3 percent |
| 3 | error of the gradient, differentiable and detached gather | $1.9\times10^{-7}$ and 0.214 |
| 6 | penalty for rank 32, 16 and 4, bounds 0, 32 and 224 | 32.8, 66.7, 278.6 |
| 6b | rank of the covariance of 64 examples in 256 dimensions | 63 |
| 7 | entropy lost by independent predictions | 0.368 nats |

## Interview questions with model answers

**"Why does InfoNCE not collapse?"** If all embeddings are equal, all candidates get the same score, and the loss is $\log(K+1)$, the loss of guessing. Any encoder that tells the positive from the negatives does better. In the gradient, each negative pushes the anchor away with a weight equal to its softmax probability. This rules out the constant solution as a minimum. It does not rule out that the embeddings use only a few dimensions.

**"What does the temperature do?"** It divides the similarities before the softmax. A negative with similarity $s$ gets a weight proportional to $e^{s/\tau}$. A small temperature concentrates the push on the nearest negatives and spreads the embeddings finely, but the nearest negatives are often false ones. A large temperature pushes all negatives almost equally and tolerates near-duplicates. For normalized vectors, it also sets how low the loss can go.

**"Why do BYOL and SimSiam avoid collapse without negatives?"** The constant solution exists and has loss zero, but the training does not lead there. With the stop-gradient the encoder is never rewarded for making the target easier. The predictor takes over the shrinking that the best prediction of a noisy target needs, so the encoder can grow. In a model with one number per network one can show that both parts are necessary. With strong weight decay or a tiny start, collapse returns.

**"How do VICReg and Barlow Twins prevent collapse?"** They look at the statistics of the outputs over the batch. VICReg demands a standard deviation of at least one for each output and penalizes the covariance between outputs. Barlow Twins demands that the correlation matrix between the two views is the identity. A constant output violates the first demand of each, copies of one feature violate the second.

**"Why does MAE mask 75 percent of the patches?"** Pictures repeat themselves. With few hidden patches, the model could continue lines and colours from the neighbours. With three quarters hidden it has to recognize the scene. In addition the encoder processes only a quarter of the tokens, so the training is about three times faster.

**"BERT or GPT for representations?"** BERT sees the whole text in both directions and gives strong features in one pass, but only 15 percent of the positions are targets, and its conditional distributions do not define the probability of a sentence. GPT has a target at every position and can write. Large causal models also give excellent features. For retrieval with little latency, bidirectional encoders remain a common choice.

**"What is a JEPA, and why predict in representation space?"** An encoder describes the visible part, and a predictor, which is told where the hidden part lies, predicts the hidden part's representation. The target may leave out what is unpredictable, so no effort goes into the exact pixels of a tree. The price is that collapse becomes possible, because the target is learned. It is prevented by a slow teacher with a stop-gradient, or by a direct penalty such as SIGReg.

**"What is the goal of contrastive learning, and how are the pairs built?"** *(Reported: Reuters, PracHub, 2025, in our wording.)* The goal is an embedding in which inputs that belong together are close and others are far. In vision, two random crops of one photograph with changed colours are a positive pair. In text, a question and its answer, a title and its article, or the same sentence with two dropout masks. Negatives are mostly the other examples of the batch. The choice of the positives decides what the embedding ignores. The method helps where labels are few or similarity itself is the product: search, matching, clustering, classification with few labels.

**"Which contrastive losses do you know, and when do you use them?"** *(Reported: Snapchat, PracHub, 2026, in our wording.)* The pair loss with a margin fits data that come as single labelled pairs. The triplet loss fits comparisons of the kind "a is closer to b than to c". It needs careful choice of negatives. InfoNCE uses all other examples of the batch and is the standard with large batches. The sigmoid loss treats each pair on its own and is easier to distribute. With labels, the supervised contrastive loss counts all examples of the class as positives.

**"What does the margin do, and how large may it be?"** *(Reported for machine-learning engineers, PracHub, 2026, in our wording.)* It says how much farther the negative must be than the positive before the loss is satisfied. Without it a triplet loss is already zero if all points coincide. For vectors of length one the squared distances lie between 0 and 4, so a margin above 4 can never be met. A loss that stays exactly at the margin shows that the embeddings have collapsed.

**"Why does BERT leave some chosen tokens unchanged or replace them by random ones?"** *(Reported for machine-learning engineers, PracHub, 2026, in our wording.)* In later use there is no mask token. If the loss appeared only where the model sees that token, it could treat all other positions carelessly. With unchanged and random tokens among the targets, every position may be asked for, and the model must also judge whether the visible token fits.

## Hard interview questions with worked answers

These questions go deeper. They ask what the objectives estimate, why they do not collapse, and how to judge the result. Practice them aloud and on paper. The programs between them check the numbers.

**Q1 (math). "Show that InfoNCE gives a lower bound on mutual information, and explain why the bound saturates at $`\log N`$."** Let the anchor $x$ have one real partner among $N$ candidates at a uniformly random index $C$, and let the others be independent draws from $p(y)$. InfoNCE is the cross-entropy of a classifier for $C$, so its loss satisfies $L\ge H(C\mid W)$, where $W$ is everything the classifier sees. Hence $\log N-L\le\log N-H(C\mid W)=I(C;W)$. Compare with a game in which all candidates come from $p(y)$. For a given index only the factor $p(y_C\mid x)/p(y_C)$ differs, so the divergence between the games is $I(X;Y)$. By the chain rule it is also $I(C;W)$ plus a term that is not negative. So $I(X;Y)\ge\log N-L$. The best score is $\log\frac{p(y\mid x)}{p(y)}+c(x)$. Since a cross-entropy is not negative, the bound never exceeds $\log N$. For 256 candidates this is 5.5 nats, however much the views share. This is one reason for large batches (SimCLR, CLIP) and queues (MoCo). Two warnings belong to a complete answer. Negatives that are chosen depending on the anchor break the proof. And a tighter bound does not mean a better representation (Tschannen et al., 2020), because mutual information does not notice invertible transformations. The full proof is in "A complete finite-sample InfoNCE argument".

**Q2 (math). "What are alignment and uniformity?"** For many negatives the loss, minus $\log K$, tends to $-\frac1\tau\mathbb E[f(x)^\top f(x^+)]+\mathbb E_x\log\mathbb E_{x^-}[e^{f(x)^\top f(x^-)/\tau}]$. The first term is alignment, up to constants the mean squared distance of positive pairs. The second is uniformity, a repulsion between all points that is smallest for the uniform distribution on the sphere. Alignment alone is satisfied by a constant. Uniformity alone ignores the content. As separate measurements one uses $\mathbb E\Vert f(x)-f(x^+)\Vert^2$ and $\log\mathbb E[e^{-2\Vert f(x)-f(y)\Vert^2}]$. In the program below, a healthy embedding with 128 dimensions has the uniformity −3.94, and one that uses four dimensions has −2.40. A lower temperature makes the repulsion more local.

**Q3 (depth). "Why does SimCLR discard the projection head after training?"** The loss forces the head's output $z=g(h)$ to be equal for all views. What the augmentation changes, such as colour or orientation, must disappear from $z$. Later tasks may need it. The head can remove it while $h$ keeps it. In the paper a linear probe on $h$ was more than ten points better than on $z$. Much of the loss of rank also happens in the last layers. In general, probe several layers, since the layer with the loss is rarely the best.

**Q4 (depth). "How do the augmentations determine what a contrastive model learns?"** The embedding becomes insensitive to everything that differs within a positive pair, and sensitive to what separates the pictures. So the list of augmentations is a list of claims about what is unimportant. In SimCLR, cropping alone left a shortcut, the colour histogram, and only cropping with colour distortion gave good features. The same colour distortion harms a task such as recognizing flowers by colour. In the language of the augmentation graph, views should connect pictures of one class and rarely connect different classes. For new kinds of data this choice is the main work. Masked or predictive methods need fewer such claims, but the masking pattern is a claim too.

**Q5 (debugging). "Your self-supervised model has not collapsed to a constant, but downstream performance is poor. What do you check?"** First the evaluation: does a random network give a plausible number with the same program? Then dimensional collapse: compute the singular values of the centred embeddings, report the effective rank and say whether you used the singular values or the covariance. Check the scale at the same time, since a vanished embedding can have a high rank. Compare the features before and after the head. Look at alignment and uniformity separately. Then the views: print pairs and look for shortcuts, and ask whether an augmentation destroys what the task needs. For BYOL-like methods, check the predictor, the detached target, the EMA rate and the weight decay. Finally the probe itself: standardized features, penalty chosen on validation data.

**Q6 (depth). "How does DINO avoid collapse without negatives?"** Student and teacher give distributions over $K$ prototypes, and the student matches the teacher's on another view. Two collapses are possible: all pictures in one prototype, or a uniform answer for all. Centring subtracts the running mean of the teacher's logits. It removes a preference that all pictures share and thereby works against the first. A low teacher temperature makes the answers confident and works against the second. Each alone favours the other collapse. Measure it with the mean entropy of the answers and the entropy of the mean answer. Their difference is the information between picture and prototype, and it must be clearly above zero. SwAV and DINOv2 reach the balance explicitly with Sinkhorn steps. The small crops for the student add the task to guess the whole from a part.

**Q7 (math). "MAE masks 75% of patches. How much faster is its encoder than an encoder that sees all patches?"** A picture with 196 patches leaves 49 visible. The linear layers cost in proportion to the number of tokens, so 4 times less. The attention scores cost in proportion to its square, 16 times less. The total for the encoder lies between, closer to 4 for usual sizes, because the linear layers dominate. The decoder still processes 196 tokens, but it is small. The authors report a factor of three or more for the whole training. BERT hides only 15 percent, because words repeat each other less, and hiding many makes the hidden words depend on each other.

**Q8 (stats). "Linear probe, $`k`$-NN, or fine-tuning: how should you evaluate a self-supervised representation?"** Each answers another question. The probe tests whether the information can be read by a weighted sum. It is cheap and depends on the scale of the features and on the penalty. k-NN needs no training and tests the neighbourhoods. Fine-tuning tests the starting point and can hide weak frozen features when many labels are available. Report at least two, together with a test with few labels, and a dense task if the application is dense. Choose all settings on validation data, keep patients or videos in one part, repeat with several seeds, and compare at the same computing cost.

**Q9 (depth). "What are false negatives in contrastive learning, and how are they handled?"** Other examples in the batch count as negatives although they have the same meaning. With $C$ equal classes this is a share of about $1/C$, 10 percent for ten classes. Their push is strong, because they are similar to the anchor. Remedies: with labels, treat them as positives (supervised contrastive loss). With an estimate of the class share, subtract their average contribution (debiased loss). Remove or down-weight negatives above a similarity threshold, or ones that a stronger model calls matches. Raise the temperature. Or compare with prototypes and not with single examples. Mining hard negatives makes the problem worse, so it needs one of these corrections.

```python
# Checks for the interview answers of this section.
import numpy as np, torch
torch.manual_seed(0)

# Q1: log N - InfoNCE <= log N, approached as the critic separates pairs; true MI here is large.
def infonce(z1, z2, tau):
    logits = z1 @ z2.T / tau; return torch.nn.functional.cross_entropy(logits, torch.arange(len(z1))).item()
for N in (16, 256, 4096):
    x = torch.nn.functional.normalize(torch.randn(N, 64), dim=-1); y = torch.nn.functional.normalize(x + 0.05 * torch.randn(N, 64), dim=-1)
    L = infonce(x, y, 0.05); print(f"Q1 N={N:>4}: log N - L = {np.log(N) - L:.3f}  (log N = {np.log(N):.3f})")

# Q2 and Q5: alignment, uniformity, and effective rank for healthy vs dimensionally collapsed embeddings.
def metrics(z, zp):
    z = torch.nn.functional.normalize(z, dim=-1); zp = torch.nn.functional.normalize(zp, dim=-1)
    align = (z - zp).pow(2).sum(-1).mean().item(); unif = torch.log(torch.exp(-2 * torch.pdist(z).pow(2)).mean()).item()
    s = torch.linalg.svdvals(z - z.mean(0)); p = s / s.sum(); erank = torch.exp(-(p * torch.log(p)).sum()).item()
    return align, unif, erank
base = torch.randn(2000, 128); collapsed = base[:, :4] @ torch.randn(4, 128)
for name, z in (("healthy", base), ("collapsed to 4 dims", collapsed)):
    a, u, e = metrics(z, z + 0.1 * torch.randn_like(z)); print(f"Q2/Q5 {name}: alignment {a:.3f}, uniformity {u:.3f}, effective rank {e:.1f}")

# Q7: MAE encoder cost ratios for keep ratio 0.25 with 196 patches.
n = 196; r = 0.25; print("Q7 tokens seen:", int(n * r), " linear-cost ratio:", 1 / r, " attention-cost ratio:", 1 / r ** 2)

# Q9: fraction of same-class negatives with C balanced classes.
for C in (10, 100, 1000):
    labels = np.random.default_rng(0).integers(0, C, 4096); same = (labels[:, None] == labels[None, :]).sum() - len(labels)
    print(f"Q9 C={C}: fraction of negatives from the same class {same / (len(labels) * (len(labels) - 1)):.4f}")
```

The bound in the first part reaches 2.773, 5.545 and 8.317 for 16, 256 and 4,096 candidates, practically $\log N$. The views share far more information than that, so the bound measures only the size of the batch.

**Q10 (math). "In a linear JEPA, why does removing the stop-gradient cause collapse, while keeping it does not, even though the collapsed encoder has zero loss in both cases?"** Without it the loss $\frac12\mathbb E\Vert V\bar Wx-\bar Wy\Vert^2$ is an ordinary function with the minimum 0 at $\bar W=0$. If the views are noisy, the loss is positive for every other encoder, and descending it shrinks $\bar W$. With it, the target is a constant in each step and changes between the steps. The update is not the gradient of one fixed function, so the value of the loss at zero does not say where the training goes. The equation for one feature is $\dot w=\lambda w^{3-1/L}-\frac\lambda\rho w^3$. For small $w>0$ the first term is larger, so zero repels. The attracting rest point is $w=\rho^L$. The program confirms 0.216 for $\rho=0.6$ and $L=3$.

**Q11 (depth). "JEPA and MAE both predict masked content. Which features does each learn first, and why does depth matter?"** In the linear model both need, to first order, a time that depends on the covariance $\lambda$ only. For JEPA the next term contains $1/\rho$ and is smaller only by the factor $\varepsilon^{1/L}$. So among features with equal covariance the predictable ones come first, and the advantage grows with the depth $L$. The reason is the target. MAE's target $y$ is fixed. JEPA's target $\bar Wy$ grows with the encoder, so the growth has an extra power of $w$ and takes longer in the region where the limiting term $w^{1/L}/\rho$ already matters. Limits of the result: linear networks, features that do not interact, small start, small steps.

**Q12 (design). "You have a frozen video JEPA encoder and 50 hours of unlabelled robot video with actions. Design a planner and say what will fail first."** Train a predictor on the frozen features that receives the present representation and the action. Use teacher forcing plus a short rollout on its own outputs. Give goals as pictures and use the $\ell_1$ distance between predicted and goal representation as the energy. Search short action sequences with the cross-entropy method, limit each action, execute the first and plan anew. The first failure will be tasks that must move away from the goal at first, such as going around an obstacle: the distance to the goal rises, and the planner refuses. Provide intermediate goals or a longer imagined trajectory. The second is exploitation of errors where the data are thin. The third is a changed camera. Measure success on new goals and scenes, the planning time, the error as a function of the rollout length, and compare with imitation learning on the same data and with a "predictor" that repeats the present.

**Q13 (math). "Why does LeJEPA test Gaussianity on random one-dimensional projections, and why a characteristic-function statistic rather than matching moments?"** By the theorem of Cramér and Wold, two distributions are equal exactly when all one-dimensional projections are. So one can average a simple test over random directions, new at every step, and avoid estimating a density in many dimensions. The Epps–Pulley statistic compares the averages of $e^{\mathrm itx}$, which have absolute value one. No single point can dominate, while fourth moments explode for outliers. The cost is linear in the batch. Moments up to order two, as in VICReg, do not see the difference between a Gaussian and the corners of a cube. A weakness to mention: at exact collapse the gradient of the statistic is zero.

```python
# Checks for Q10-Q13.
import numpy as np, torch

# Q10: scalar JEPA dynamics have an unstable fixed point at 0 and a stable one at rho**L.
lam, rho, L = 0.5, 0.6, 3
f = lambda w: lam * w ** (3 - 1 / L) - lam / rho * w ** 3
w = 0.05
for _ in range(200000): w += 0.05 * f(w)
print("Q10 JEPA fixed point", round(w, 4), "rho**L", rho ** L); assert abs(w - rho ** L) < 1e-3
eps = 1e-3; print("Q10 derivative at w=1e-3 (positive: zero repels small weights):", f(eps) > 0)

# Q11: with equal lambda, MAE dynamics do not depend on rho at leading order; JEPA's do.
def t_half(kind, rho, L=2, eps=0.01, lam=0.5, dt=0.05):
    w, t, target = eps, 0., (rho ** L if kind == 'jepa' else rho ** (L / (L + 1)))
    p = 3 - 1 / L if kind == 'jepa' else 2 - 1 / L
    while w < 0.5 * target: w += dt * (lam * w ** p - lam / rho * w ** 3); t += dt
    return t
for kind in ('jepa', 'mae'):
    print(f"Q11 {kind}: time ratio rho=0.3 vs rho=0.9 = {t_half(kind, 0.3) / t_half(kind, 0.9):.2f}")

# Q13: a clustered batch with identity covariance passes VICReg's moment terms but not a slice test.
rng = np.random.default_rng(0); N, d = 4096, 8
Z = rng.choice([-1., 1.], size=(N, d))              # mean 0, covariance I, far from Gaussian
cov = np.cov(Z.T); print("Q13 max |cov - I|", np.abs(cov - np.eye(d)).max().round(3))
t = np.linspace(-5, 5, 17); w = np.exp(-t ** 2)
def ep(x): return len(x) * np.trapz(np.abs(np.exp(1j * t[None] * x[:, None]).mean(0) - np.exp(-t ** 2 / 2)) ** 2 * w, t)
a = rng.normal(size=d); a /= np.linalg.norm(a); e1 = rng.normal(size=N)
print("Q13 Epps-Pulley, binary batch on a random direction:", round(ep(Z @ a), 2), " Gaussian:", round(ep(e1), 2),
      " binary batch along a coordinate axis:", round(ep(Z[:, 0]), 1))
```

The statistic of the cube corners is 63.6 along a coordinate axis, 2.4 along a random direction and 0.08 for this sample of a Gaussian. One random direction shows little, so many are needed.

**Q14 (math). "Give a contrastive loss whose minimiser you can write down, and say what guarantee it gives."** The spectral contrastive loss $-2\mathbb E[f(x)^\top f(x^+)]+\mathbb E[(f(x)^\top f(x'))^2]$. With $F_x=\sqrt{w_x}f(x)$ it equals $\Vert\bar A-FF^\top\Vert_F^2$ up to a constant, where $\bar A$ is the normalized matrix of the graph whose edges are the positive pairs. The minimizer consists of the $k$ leading eigenvectors, by Eckart and Young. If a pair crosses classes with the probability $\phi$, the share of errors of the best linear probe is at most $2\phi/\lambda_{k+1}$, where $\lambda_{k+1}$ is an eigenvalue of $I-\bar A$. The proof writes the labels as a vector with the energy $\phi$ and notes that the part outside the leading eigenvectors costs at least $\lambda_{k+1}$. The guarantee concerns the perfect minimizer, says nothing about the training, and is empty when the ratio is above one half.

**Q15 (depth). "During SSL training the effective rank of the embedding rises in steps. Why?"** In the linearized model each direction follows $\dot e=8\eta\lambda e(1-e)$, a logistic curve. It stays near zero, then rises quickly at the time $\log(1/e_0)/(8\eta\lambda)$ and stops. The times are inversely proportional to the eigenvalues, so the directions switch on one by one. The same picture was seen in ResNets with three different losses. Consequences: early checkpoints have a low rank, a smaller start makes the plateaus longer, fine features come last. A rank that no longer rises means either that everything is learned or that the rest is too weak for the remaining time.

**Q16 (depth). "What does DINOv3's Gram anchoring constrain, and why not simply distil the earlier checkpoint's features?"** It compares the matrices of similarities between the patches of one picture, for the student and an earlier checkpoint with good patch features. The matrix $XX^\top$ does not change if all features are rotated. So the student may keep changing its features for the whole-picture loss, as long as the pattern of similarities stays clean. Matching the features themselves would hold it at the old state. A limit: the loss cannot give a better pattern than the teacher has. DINOv3 therefore renews the teacher and computes its features on larger pictures.

```python
# Checks for Q14-Q16.
import numpy as np
lam = np.array([4.0, 2.0, 1.0, 0.5]); eta, e0 = 0.005, 1e-8
print("Q15 predicted step times:", np.round(np.log(1 / e0) / (8 * eta * lam)).astype(int).tolist())
rng = np.random.default_rng(2505); X = rng.normal(size=(10, 6)); R = np.linalg.qr(rng.normal(size=(6, 6)))[0]
print("Q16 Gram invariance under rotation:", np.abs(X @ X.T - (X @ R) @ (X @ R).T).max() < 1e-12)
```

**Q17 (coding). "Implement the symmetric CLIP loss for a batch of paired image and text embeddings, and explain every line."** *(Reported: Uber, PracHub, 2026, in our wording.)* Normalize both matrices, multiply, divide by the temperature, and use the cross-entropy twice, over rows and over columns. The labels are $0,\dots,N-1$, because the partner of row $i$ is column $i$.

```python
# The symmetric loss of CLIP for paired embeddings.
import math
import torch
import torch.nn.functional as F

def clip_loss(image, text, log_scale):
    image = F.normalize(image, dim=1)
    text = F.normalize(text, dim=1)
    scale = log_scale.exp().clamp(max=100.0)
    scores = scale * image @ text.T
    target = torch.arange(len(image), device=image.device)
    image_to_text = F.cross_entropy(scores, target)
    text_to_image = F.cross_entropy(scores.T, target)
    return (image_to_text + text_to_image) / 2

log_scale = torch.tensor(math.log(1 / 0.5), requires_grad=True)
# Perpendicular pairs of different lengths: positive score 2, others 0.
image = 3.0 * torch.eye(4)
text = 0.2 * torch.eye(4)
loss = clip_loss(image, text, log_scale)
expected = math.log(1 + 3 * math.exp(-2))
print("loss", round(loss.item(), 4), " by hand", round(expected, 4))
assert abs(loss.item() - expected) < 1e-6
assert clip_loss(image[:1], text[:1], log_scale).abs() < 1e-6
# Swapping two captions must make the loss much larger.
wrong = clip_loss(image, text[[1, 0, 2, 3]], log_scale)
print("two captions exchanged:", round(wrong.item(), 4))
loss.backward()
print("gradient of the log scale:", round(log_scale.grad.item(), 4))
```

Explain: without the normalization the network can lower the loss by longer vectors. The two directions differ, because the first asks which text fits this image and the second which image fits this text. The scale is stored as a logarithm so that it stays positive, and it is limited so that it cannot explode. Tests: identical pairs that are perpendicular to all others, and one pair alone, which must give 0. Then mention what goes wrong in practice: duplicate captions, and gathering without gradients on several devices.

**Q18 (depth). "Why is hard negative mining important, and what can go wrong?"** *(Reported for machine-learning engineers, PracHub, 2026, in our wording.)* A negative contributes to the gradient in proportion to its probability $p_j$. After some training, random negatives have $p_j\approx0$ and teach nothing. Similar ones still do. One finds them with a keyword search such as BM25, or with the present encoder and a search index. Three things go wrong. Many of them are unmarked matches, so filter with a stronger model or a threshold. They come from an old encoder, so refresh the index. And the loss with chosen negatives estimates another quantity: if the negatives are drawn from $q(y\mid x)$, the best score is $\log\frac{p(y\mid x)}{q(y\mid x)}$, so similar documents get lower scores than they deserve unless one corrects for it. Mixing random and hard negatives is the usual compromise.

**Q19 (debugging). "Training with eight GPUs gives worse contrastive embeddings than one GPU with the same global batch, although the loss curves agree. Why?"** The value of the loss is right, so suspect the gradient. The plain gather function returns tensors without a graph. Each candidate then feels only the anchors on its own device, and the push from seven eighths of the anchors is lost. Test it with two simulated ranks and a linear encoder: the averaged gradient must equal the one of a single process. Remedies: the differentiable gather, or inserting the local part with its graph and then checking how the missing sum is replaced. Other candidates are batch normalization with local statistics, different augmentations because all workers have the same seed, and a loss that is summed on each device and averaged by the wrapper.

**Q20 (research). "A colleague claims a new SSL method is better because its effective rank is higher and its loss lower. What do you ask?"** Losses of different methods have different scales and are not comparable, and a collapsed method can have the lowest possible one. The rank ignores the scale and rises with noise. In our digits experiment the collapsed networks had rank 50 and the useful ones 19. So ask for accuracy on several later tasks with frozen features, with few labels, with settings chosen on validation data. Ask whether the baseline got the same tuning, the same number of views and the same computing time. Ask for seeds and for the variation between them. Ask about the overlap of the pretraining data with the tests. Then propose one experiment that could refute the claim, for example the new regularizer inside the old method with all else equal.

**Q21 (math). "Your InfoNCE loss is 5.2 with 256 candidates and temperature 1. Is the model broken?"** Guessing gives $\log256=5.55$. For normalized vectors all scores lie between −1 and 1, so the best possible loss is $\log(1+255e^{-2})=3.57$, and this would need all negatives opposite to the anchor. For many negatives spread evenly over a sphere of high dimension, they have similarity about 0, so the best realistic loss is about $\log(1+255e^{-1})=4.55$. So 5.2 is a weak model, but a good one would not be near zero either. With $\tau=0.1$ the same arrangement would give $\log(1+255e^{-10})=0.012$. The temperature sets the scale of the loss, so judge the similarities and the retrieval accuracy in the batch.

## Exercises

The first twelve exercises repeat the main derivations. The others go from easy to hard. Most of them can be asked and answered in an interview in a few minutes.

**Exercise 25.1.** Show that for a collapsed representation, InfoNCE with $K$ negatives equals $\log(K+1)$.

*Solution.* All similarities are equal, so all $K+1$ exponentials are equal. The softmax gives $\frac1{K+1}$ to the positive, and the loss is $-\log\frac{1}{K+1}=\log(K+1)$. The temperature does not matter.

**Exercise 25.2.** Derive $\partial\mathcal{L}/\partial s_j=p_j-\mathbf 1[j=+]$ for InfoNCE and interpret the size of the push from a negative.

*Solution.* Write the loss as $-s_++\log\sum_ke^{s_k}$. The first term has the derivative −1 for the positive and 0 otherwise. The second has the derivative $e^{s_j}/\sum_ke^{s_k}=p_j$. For a negative the result is $p_j>0$, so a step downhill lowers its score, in proportion to its probability. A negative that is similar to the anchor is pushed most. For the similarity before the division by $\tau$, the chain rule gives $p_j/\tau$.

**Exercise 25.3.** With batch size 128 and embedding dimension 2,048, can VICReg's covariance term reach zero? What is the rank of the batch covariance?

*Solution.* The centred rows sum to zero, so the rank is at most 127. The covariance term *can* be zero, but only if at most 127 outputs vary and the others are constant. Then the variance term complains about the constant ones. Both terms cannot be zero together, because a diagonal matrix with 2,048 positive entries has the rank 2,048. In practice both settle at a compromise, and a larger batch or fewer outputs helps.

**Exercise 25.4.** An MLM is trained with the loss averaged over all positions, including unmasked ones, which are set to label $-100$ but whose count is still used in the denominator. What goes wrong?

*Solution.* The sum of the losses is divided by all tokens in place of the masked ones. With 15 percent masked the loss is about 0.15 of the right value, and so is the gradient. The factor also changes with the amount of padding, so the effective learning rate varies from batch to batch. Divide by the number of masked tokens, summed over all devices.

**Exercise 25.5.** Why does BatchNorm in a contrastive encoder allow a shortcut, and how do SimCLR and MoCo avoid it?

*Solution.* Batch normalization uses the mean and the variance of the pictures that are processed together. If both views of a picture are in the same small group, both carry traces of the same statistics, and the network can match them without looking at the content. SimCLR computes the statistics over the whole global batch, so all pictures carry the same traces. MoCo shuffles the pictures between the devices for the key encoder, so the two views are normalized in different groups.

**Exercise 25.6.** In the linear JEPA model, derive the fixed point $\bar w_\infty=\rho^L$ and the MAE fixed point $\rho^{L/(L+1)}$, and compute both for $L=1,2,4$ with $\rho=0.5$. What happens to the ratio as $L$ grows?

*Solution.* JEPA: $\lambda w^{3-1/L}=\frac\lambda\rho w^3$ gives $w^{-1/L}=\frac1\rho$, so $w=\rho^L$. MAE: $\lambda w^{2-1/L}=\frac\lambda\rho w^3$ gives $w^{1+1/L}=\rho$, so $w=\rho^{L/(L+1)}$. For $\rho=0.5$ JEPA has 0.5, 0.25 and 0.0625, and MAE 0.71, 0.63 and 0.57. The ratio is $\rho^{L-L/(L+1)}=\rho^{L^2/(L+1)}$ and tends to zero. Deep JEPA encoders suppress features that are hard to predict much more than MAE does.

**Exercise 25.7.** I-JEPA removes from the context every patch that belongs to a target block. Describe what the network would learn if this step were omitted, and how a training curve would reveal it.

*Solution.* The context encoder would see the target patches. The predictor could find them by their position and copy their features. The loss would fall quickly, and the encoder would need no understanding of the scene. The loss alone looks excellent. A small probe during the training shows the failure, and so does the loss on validation pictures with the overlap removed.

**Exercise 25.8.** A planner using an action-conditioned JEPA reaches a low energy in simulation but the robot does not reach the goal. Give three causes and a test for each.

*Solution.* First, the planner has found actions for which the predictor is wrongly optimistic. Execute them and compare the predicted with the encoded real outcome. Second, the distance between representations does not measure success, for example because it reacts to the light. Plot the energy against the real distance to the goal on recorded trajectories. Third, errors add up over the horizon. Measure the prediction error as a function of the rollout length, and compare a shorter horizon with new planning after each step.

**Exercise 25.9.** Show that for a batch of embeddings that is exactly isotropic in covariance but takes only the values $\pm1$ in each coordinate, VICReg's variance and covariance terms are zero (with $\gamma=1$), yet the batch is not Gaussian. What does a sliced test detect?

*Solution.* Each coordinate has the variance 1, so the hinge is zero (up to the small $\epsilon$). Different coordinates are uncorrelated, so the covariance term is zero. Along a coordinate axis the projection takes only the values ±1. Its characteristic function is $\cos t$ and not $e^{-t^2/2}$, and the test notices it strongly: 63.6 in the program for Q13. Along a random direction the projection is a weighted sum of many independent signs, and by the central limit theorem close to a Gaussian. There the statistic is only 2.4, against 0.08 for a Gaussian sample. So the test needs many directions, and new ones at every step.

**Exercise 25.10.** Show that the spectral contrastive loss equals $\Vert\bar A-FF^\top\Vert_F^2-\Vert\bar A\Vert_F^2$ with $F_x=\sqrt{w_x}f(x)$ and $\bar A=D^{-1/2}AD^{-1/2}$.

*Solution.* $D$ is the diagonal matrix with the entries $w_x$, so $\bar A_{xx'}=A_{xx'}/\sqrt{w_xw_{x'}}$. For the pairs, $\sum A_{xx'}f(x)^\top f(x')=\sum\bar A_{xx'}F_x^\top F_{x'}$. For the independent draws, $\sum w_xw_{x'}(f(x)^\top f(x'))^2=\sum(F_x^\top F_{x'})^2$. Expand each entry of the square: $(\bar A_{xx'}-F_x^\top F_{x'})^2=\bar A_{xx'}^2-2\bar A_{xx'}F_x^\top F_{x'}+(F_x^\top F_{x'})^2$. Sum over all pairs and subtract $\Vert\bar A\Vert_F^2$.

**Exercise 25.11.** Show that the Sinkhorn–Knopp solution $Q=\mathrm{diag}(u)e^{S/\varepsilon}\mathrm{diag}(v)$ follows from the Lagrangian of the entropy-regularised assignment problem.

*Solution.* Use one multiplier $\alpha_b$ per row and $\beta_k$ per column. For one entry the relevant part is $Q_{bk}S_{bk}-\varepsilon Q_{bk}\log Q_{bk}-\alpha_bQ_{bk}-\beta_kQ_{bk}$. The derivative is $S_{bk}-\varepsilon(\log Q_{bk}+1)-\alpha_b-\beta_k=0$. Solve for $Q_{bk}=e^{-1-\alpha_b/\varepsilon}\thinspace e^{S_{bk}/\varepsilon}\thinspace e^{-\beta_k/\varepsilon}$. The first factor depends on the row only, the last on the column only. They are found by satisfying the row and the column conditions in turns.

**Exercise 25.12.** In the linearised Barlow Twins model, how much later is a mode with eigenvalue $\lambda/10$ learned than one with eigenvalue $\lambda$, and how does halving the initialisation scale change both times?

*Solution.* The time $\log(1/e_0)/(8\eta\lambda)$ is ten times longer for the weaker one, if both start at the same $e_0$. Halving the weights divides $e_0=w^2\lambda$ by 4. This adds $\log4/(8\eta\lambda)$ to each time. For the weaker mode the addition is ten times larger, so relative to its own time it is the same.

**Exercise 25.13 (easy).** Two vectors of length one have the cosine 0.7. What is their squared distance? What cosine belongs to the squared distance 3?

*Solution.* $2-1.4=0.6$. And $3=2-2c$ gives $c=-0.5$.

**Exercise 25.14 (easy).** The gradient of the loss for $z=u/\Vert u\Vert$ is $g=(1,2)$, and $u=(3,4)$. What is the gradient for $u$?

*Solution.* $z=(0.6,0.8)$ and $g^\top z=0.6+1.6=2.2$. The part of $g$ at a right angle to $z$ is $(1,2)-2.2\thinspace (0.6,0.8)=(-0.32,0.24)$. Divide by the length 5: $(-0.064,0.048)$. Check: $3\cdot(-0.064)+4\cdot0.048=0$.

**Exercise 25.15 (easy).** Four singular values are 2, 2, 0 and 0. What is the effective rank? What is it for 1, 1, 1 and 1, and for the singular values 0.001, 0.001, 0.001 and 0.001?

*Solution.* 2, 4 and 4. The last case is a nearly collapsed batch, and the effective rank does not notice.

**Exercise 25.16 (easy).** A triplet has the squared distances 0.2 (positive) and 0.9 (negative), with the margin 0.5. Is there a loss? What kind of negative would a squared distance of 0.1 be, and one of 0.6?

*Solution.* $0.2-0.9+0.5=-0.2$, so the loss is zero and the negative is easy. At 0.1 it is closer than the positive: hard, with the loss 0.6. At 0.6 it is farther than the positive but inside the margin: semi-hard, with the loss 0.1.

**Exercise 25.17 (easy).** A batch has 512 pictures and SimCLR uses two views of each. How many candidates does one anchor have, how many are negatives, and what is the loss of a collapsed encoder?

*Solution.* There are 1,024 views. Without the anchor itself, 1,023 candidates remain: one positive and 1,022 negatives. The collapsed loss is $\log1023=6.93$.

**Exercise 25.18 (easy).** An EMA teacher uses $m=0.99$. After how many steps has the weight of an old student fallen to a tenth?

*Solution.* $0.99^a=0.1$ gives $a=\ln0.1/\ln0.99=229$ steps.

**Exercise 25.19 (medium).** Show that a vector gets longer by a gradient step on a loss that depends only on $u/\Vert u\Vert$. Why does weight decay matter here?

*Solution.* The gradient $g_u$ is at a right angle to $u$. After the step, $\Vert u-\eta g_u\Vert^2=\Vert u\Vert^2+\eta^2\Vert g_u\Vert^2$, which is larger. Longer vectors get smaller gradients, in proportion to $1/\Vert u\Vert$, so the learning slows down by itself. Weight decay shortens the weights again and keeps the effective step size from falling to zero. The same holds for weights in front of a normalization layer.

**Exercise 25.20 (medium).** For the linear encoder $z=w_1s+w_2l$ on the four leaves, the variance term of VICReg is $\max(0,1-\mathrm{std})$ for each view, and the invariance term is the mean squared distance, both with the weight 25. Is the constant encoder a local minimum? What is the loss at $w_1=0.5$, $w_2=0$? Ignore $\epsilon$ and use the population variance.

*Solution.* At $w=0$ the loss is $25\cdot(1+1)=50$. For a small $w_1$ the standard deviation in each view is $1.581\vert w_1\vert$, so the loss is $50(1-1.581\vert w_1\vert)$, which falls at once in both directions. So it is no local minimum, although with $\epsilon>0$ the gradient at exactly zero vanishes. At $w_1=0.5$ the standard deviation is 0.791 and the loss is $50\cdot0.209=10.5$.

**Exercise 25.21 (medium).** Show that with $N=2$ candidates and the best score, $\log2-L$ is zero if and only if the views are independent.

*Solution.* $\log2-L=I(C;W)$ for the best score. If the views are independent, all ratios are 1, the index cannot be guessed, and $L=\log2$. In the other direction, $I(C;W)=0$ means that the posterior is always $\frac12$, so $r(x,y_1)=r(x,y_2)$ for almost all candidates. Then $r(x,\cdot)$ is constant. Its average over $p(y)$ is 1, so it equals 1, and this is independence.

**Exercise 25.22 (medium).** A recommender trains with in-batch negatives. Item A appears in 10 percent of all pairs, item B in 0.1 percent. For a user, both have the same conditional probability $p(y\mid x)$. Which learned score is higher without a correction, and by how much? How do you correct?

*Solution.* The negatives come from the popularity distribution, so the score learns $\log\frac{p(y\mid x)}{q(y)}$. B gets a score higher by $\log\frac{0.1}{0.001}=\log100=4.6$. If the goal is $p(y\mid x)$, subtract $\log q(y)$ from the scores in the training softmax. The model score then learns $\log p(y\mid x)$. In the search use the score without the correction.

**Exercise 25.23 (medium).** In the one-number SimSiam the disturbance has $v=1$ and the weight decay is $\eta=0.1$. Does the feature survive? What if $\eta=0.13$?

*Solution.* The condition is $\eta<\frac1{4(1+v)}=0.125$. For 0.1 there are two rest points, $p_\pm=\frac{1\pm\sqrt{1-0.8}}{4}=0.138$ and 0.362. The feature survives if the start is above 0.138. For 0.13 there is none, and the feature dies from every start.

**Exercise 25.24 (medium).** A DINO run logs $\bar H=5.0$ and $H(\bar P)=5.1$ with $K=256$ prototypes. A second run logs 0.1 and 0.2. What happens in each, and what do you change?

*Solution.* The maximum is $\log256=5.55$. In the first run the answers are nearly uniform and carry 0.1 nats of information: collapse to the uniform answer. Lower the teacher's temperature. In the second run the answers are confident but all the same: collapse to one or few prototypes. Strengthen the centring (check that the centre is updated), or use Sinkhorn steps, and raise the teacher's temperature.

**Exercise 25.25 (medium).** A gather function without gradients is used on $R$ devices. Which part of the gradient for a candidate embedding is still correct? Which gradient is fully correct?

*Solution.* The gradient for an anchor uses the candidates only as constants. For the anchors $u_i$ of the own device it is complete. For a candidate $v_j$ the full gradient is a sum over all $Rb$ anchors, and only the $b$ local terms arrive. For random large batches the missing part is the share $1-\frac1R$ of the repulsion. The attraction to its own positive is local and is kept.

**Exercise 25.26 (medium).** Two hidden tokens are always equal, each value with probability $\frac12$. Compute the loss of independent predictions, of the best joint prediction, and the probability that independent sampling gives an impossible pair.

*Solution.* Independent: $2\log2=1.386$ nats. Joint: $\log2=0.693$. The gap is the mutual information, $\log2$. Independent sampling gives different tokens with probability $\frac12$, and all these pairs are impossible.

**Exercise 25.27 (medium).** Compute the SIGReg statistic per example, $T/N$, for a batch in which all projections are equal to zero, and explain why gradient descent cannot leave this point.

*Solution.* $\hat\varphi=1$, so with the weight $e^{-t^2}$ we get $\int(1-2e^{-t^2/2}+e^{-t^2})e^{-t^2}dt=\sqrt\pi-2\sqrt{2\pi/3}+\sqrt{\pi/2}=0.131$. The integrand depends on the points through $\cos(tz_n)$ and $\sin(tz_n)$. Its real part has the derivative $-t\sin(tz_n)=0$ at zero. The imaginary part is zero, and its square has derivative zero. So the gradient vanishes. A variance term such as VICReg's, or noise, is needed to leave. In practice training starts away from this point.

**Exercise 25.28 (hard).** Show that InfoNCE with the score $\log r(x,y)$, for $N\to\infty$, gives a bound that tends to the true mutual information. Assume that $r$ is bounded.

*Solution.* The bound is $\log N-L=\mathbb E\Big[\log\frac{r(x,y_1)}{\frac1N\sum_jr(x,y_j)}\Big]$, where $y_1$ is the positive. In the denominator, the $N-1$ negatives are independent draws from $p(y)$, for which the average of $r(x,y)=p(y\mid x)/p(y)$ is $\int p(y\mid x)dy=1$. By the law of large numbers the denominator tends to 1, and the single positive divided by $N$ vanishes. So the bound tends to $\mathbb E\log r(x,y_1)=I(X;Y)$. (For the exchange of limit and mean, the logarithm of the denominator must be controlled near zero, which holds for example if $r$ is also bounded below.) For finite $N$ it stays below $\log N$.

**Exercise 25.29 (hard).** The supervised contrastive loss places the average over positives outside the logarithm. Derive the gradient for the scores in both versions and explain the difference for two positives with probabilities 0.6 and 0.1.

*Solution.* Outside: each positive $p$ has the derivative $p_{ip}-\frac1{\vert P\vert}$, here $0.6-0.5=0.1$ and $0.1-0.5=-0.4$. The first is even pushed away a little, and the second is pulled strongly. Inside, the loss is $-\log\frac{1}{\vert P\vert}\sum_pp_{ip}$, and with $S=\sum_pp_{ip}=0.7$ the derivative is $p_{ip}-\frac{p_{ip}}S$. This is $0.6-0.857=-0.257$ and $0.1-0.143=-0.043$. The easy positive is pulled more than the hard one. So the outside version works on the positives that are still far away.

**Exercise 25.30 (hard).** For Gaussian data with signal variances $a=(4,1,0.2)$ and disturbance variance 1 in each direction, the spectral loss trains a linear encoder with $k=2$ outputs. Which directions survive, and what is the variance of the embedding along them? What changes if a stronger augmentation raises the disturbance of the first direction to 100?

*Solution.* The value of each direction is $\frac a{a+b}$: 0.8, 0.5 and 0.167. The best two outputs keep the first two directions, with the variances 0.8 and 0.5. To see that these are the best, note that a used direction lowers the loss by the square of its value. With the disturbance 100 the first value falls to $4/104=0.038$, and the embedding keeps the directions 2 and 3, although direction 1 has the largest signal. The augmentation has declared it unimportant.

**Exercise 25.31 (hard).** An augmentation graph has four classes and the embedding has $k=3$ dimensions. No positive pair crosses classes, and each class is connected. What is $\lambda_{k+1}$? What does the theorem say, and what can go wrong for the probe?

*Solution.* The graph has four separate parts, so $I-\bar A$ has the eigenvalue 0 four times. Hence $\lambda_4=0$, and $\phi=0$. The ratio $\frac00$ says nothing. There are four equally good leading eigenvectors and room for three, so the minimizer may choose any three-dimensional subspace of a four-dimensional space. Some choices map one class to zero or make a class inseparable for a probe without a constant term. With $k=4$, $\lambda_5>0$ and the bound is $0$: a perfect probe exists.

**Exercise 25.32 (design, hard).** A hospital has 200,000 X-ray pictures without labels and 2,000 with labels, from 700 patients. Plan the use of self-supervised learning: views, method, evaluation and the decision whether it was worth it.

*Solution.* Begin with the baselines, a network pretrained on natural images and one trained from scratch, both on the 2,000 labels. Split the labelled data by patient into training, validation and test, remove the test patients from the unlabelled pictures, and search for duplicates. For the views, use moderate crops, small rotations and changes of contrast. Do not flip left and right if the side matters, because the heart is on the left, and do not crop so strongly that a small finding is missing in one view. Two pictures of the same patient on the same day can also be a positive pair. As the method take one that needs no large batches and keeps local detail, for example continued training of a DINO-type model or a masked autoencoder, and compare both. Monitor the standard deviation, the rank and a small probe on validation labels. Evaluate frozen features, fine-tuning and curves for 100, 500 and all training labels, with several seeds and confidence intervals over patients. Test per hospital device, since the device can be a shortcut. It was worth it if the gain over the pretrained baseline is larger than the uncertainty at the label number that you really have, and if it justifies the computing cost.

### Check the hand calculations

This program repeats the small calculations of the text and of the exercises. It stops with an error if one of them is wrong.

```python
import itertools
from math import cos, exp, log, pi, sqrt
import numpy as np

def near(x, y, tol=0.006):
    x, y = (v if isinstance(v, (list, tuple)) else [v] for v in (x, y))
    return len(x) == len(y) and all(abs(a - b) <= tol * abs(b) + 1e-9
                                    for a, b in zip(x, y))

def softmax(s):
    e = np.exp(np.array(s, float) - np.max(s))
    return e / e.sum()

def entropy(p):
    p = np.array(p, float).ravel()
    return float(-(p[p > 0] * np.log(p[p > 0])).sum())

# Leaves: alignment, spread, clusters against the circle.
s = np.array([-2.0, -1, 1, 2])
assert near([s.var(), s.std(), 1 / s.std()], [2.5, 1.581, 0.632])
def nce(sims, tau):
    return -log(softmax(np.array(sims) / tau)[0])
table = [nce(v, t) for v in ([1, 1, 1, 1], [1, 1, -1, -1], [1, 0, -1, 0])
         for t in (1, 0.5)]
assert near(table, [1.386, 1.386, 0.820, 0.711, 0.627, 0.254])
assert near([log(1 + exp(-2)), log(3), log(6 / 5)], [0.127, 1.099, 0.182])
assert near(-(log(3 / 6) + log(2 / 6)) / 2, 0.896)
# InfoNCE by hand.
cand = np.array([[0.8, 0.6], [0, 1], [-1, 0], [0, -1]])
p = softmax(cand[:, 0] / 0.5)
e = np.exp(cand[:, 0] / 0.5)
assert near([*e, e.sum()], [4.953, 1, 0.135, 1, 7.088])
assert near(list(p), [0.699, 0.141, 0.019, 0.141], 0.01)
assert near(list(p @ cand), [0.540, 0.419])
assert near(list((p @ cand - cand[0]) / 0.5), [-0.520, -0.361])
assert near([exp(0.5), exp(2.5), exp(10)], [1.6, 12, 22_000], 0.04)
assert near([log(1 + 255 * exp(-c)) for c in (2, 1, 10)], [3.57, 4.55, 0.0115])
assert near([log(256), log(1023)], [5.55, 6.93])
# Uniformity of the two arrangements with t = 2.
assert near([log((2 * exp(-4) + exp(-8)) / 3), log((1 + 2 * exp(-8)) / 3)],
            [-4.40, -1.10])
# The exact bound for two values and N candidates.
px, table = np.array([0.4, 0.6]), np.array([[0.9, 0.1], [0.2, 0.8]])
py = px @ table
ratio = table / py
info = float((px[:, None] * table * np.log(ratio)).sum())
assert near([*ratio.ravel(), info], [1.875, 0.1923, 0.4167, 1.538, 0.262])
for n, loss, bound in ((2, 0.563, 0.130), (3, 0.922, 0.176),
                       (4, 1.187, 0.199), (8, 1.848, 0.232)):
    total = 0.0
    for x in range(2):
        for ys in itertools.product(range(2), repeat=n):
            mass = px[x] * table[x, ys[0]] * np.prod(py[list(ys[1:])])
            total -= mass * log(ratio[x, ys[0]] / ratio[x, list(ys)].sum())
    assert near([total, log(n) - total], [loss, bound])
# Debiased mean, cosines, EMA.
assert near((2 - 0.1 * 6) / 0.9, 1.56)
assert near([m / (1 - m) for m in (0.99, 0.996, 0.999)], [99, 249, 999])
assert near([log(0.5) / log(m) for m in (0.99, 0.996, 0.999)], [69, 173, 693])
assert near(log(0.1) / log(0.99), 229)
# One-number SimSiam.
def rest(eta, v):
    root = sqrt(1 - 4 * eta * (1 + v))
    return [(1 - root) / (2 * (1 + v)), (1 + root) / (2 * (1 + v))]
assert near(rest(0.1, 0.25), [0.117, 0.683]) and near(rest(0.1, 1), [0.138, 0.362])
# DINO with three pictures.
g = np.array([[2.2, 0, 0], [2, 0.2, 0], [2, 0, 0.2]])
def dino(logits, tau):
    P = np.array([softmax(r / tau) for r in logits])
    return np.mean([entropy(r) for r in P]), entropy(P.mean(0)), P[0]
h, hm, first = dino(g - g.mean(0), 1)
assert near([h, hm, *first], [1.094, 1.099, 0.379, 0.310, 0.310])
assert near(hm - h, 0.005, 0.15)
h, hm, first = dino(g - g.mean(0), 0.1)
assert near([h, hm, hm - h, *first], [0.666, 1.099, 0.43, 0.787, 0.107, 0.107], 0.01)
assert dino(g, 0.1)[1] < 1e-6
# Sinkhorn: one scaling of the columns is enough here.
M = np.array([[8.0, 1], [4, 2]])
M = M / M.sum(0) / 2
assert near(list(M.ravel()), [0.333, 0.167, 0.167, 0.333])
assert near(list(M.sum(1)), [0.5, 0.5])
# Masked prediction.
J = np.array([[0.45, 0.05], [0.05, 0.45]])
assert near([entropy(J), 2 * log(2), 2 * log(2) - entropy(J)], [1.018, 1.386, 0.368])
# Linear JEPA and MAE.
assert near([0.5 / 0.9, 0.5 / 0.3], [0.556, 1.667])
assert near([0.3**2, 0.3 ** (2 / 3), 0.9 ** (2 / 3)], [0.09, 0.448, 0.932])
assert near(1 + 3 / 2 * (1 / 0.3 - 1 / 0.9) * 0.1, 1.333)
assert near([0.5 ** (n / (n + 1)) for n in (1, 2, 4)], [0.71, 0.63, 0.57], 0.01)
assert near(0.6**3, 0.216)
# SIGReg at collapse and its mean for a Gaussian.
value = sqrt(pi) - 2 * sqrt(pi / 1.5) + sqrt(pi / 2)
assert near([value, 1024 * value, sqrt(pi) - sqrt(pi / 2)], [0.131, 134.5, 0.52])
# Bounds for the probe, rank penalties, signal shares.
assert near([2 * r for r in (0.766, 0.076, 0.761, 0.531)], [1.53, 0.152, 1.52, 1.06])
assert [32 * (32 / r - 1) for r in (32, 16, 4)] == [0, 32, 224]
assert near([8 / 9, 1 / 9, 4 / 5, 1 / 2, 0.2 / 1.2, 4 / 104],
            [0.89, 0.11, 0.8, 0.5, 0.167, 0.038], 0.02)
def loss30(w2, a, b):
    return -2 * w2 * a + w2**2 * (a + b) ** 2
assert near(loss30(4 / 25, 4, 1), -(0.8**2))
# Geometry and CSLS.
assert near(64 / 320, 0.2) and near([1.40 - 0.65, 1.32 - 0.40], [0.75, 0.92])
# Exercises.
z = np.array([0.6, 0.8])
grad = (np.array([1, 2]) - 2.2 * z) / 5
assert near(list(grad), [-0.064, 0.048]) and abs(grad @ [3, 4]) < 1e-12
assert near([25 * 2 * (1 - 0.5 * s.std()), log(100)], [10.5, 4.6], 0.01)
assert near([0.6 - 0.6 / 0.7, 0.1 - 0.1 / 0.7], [-0.257, -0.043], 0.01)
assert near(sqrt(0.8 * 0.2 / 497), 0.018)
print("all small calculations of this chapter: passed")
```

## Fundamentals and follow-up

### Representation collapse

**Fundamentals.** An encoder maps every example to the vector $(1,0)$. What is the Euclidean distance between representations of two different examples?

**Follow-up.** A loss rewards only small squared distances between paired encoded views. Explain why a constant encoder is a global minimizer and describe a check that detects complete collapse.

### Worked solutions

**Fundamentals.** The distance is zero, because the two representations are the same vector. So the features say nothing about which example was shown, and no classifier on top of them can separate the examples. Its best answer is the most frequent class for everybody.

**Follow-up.** A squared distance is never negative, so the loss cannot be below zero. The constant encoder reaches zero on every pair. So it is a global minimum. To detect it, take a varied batch that was not used for training and compute the variance of each output over the examples. If all variances are zero, or tiny compared with the scale at which the embeddings are used, the encoder has collapsed on this batch. The reverse does not hold. Outputs that vary may describe the light and not the leaf, so a probe with labels is still needed.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Deep Learning (Fall 2026)](source:C02). *Understanding Deep Learning* ([B01](source:B01)) and *Dive into Deep Learning* ([B02](source:B02)) cover self-supervised learning and BERT; Murphy's advanced-topics book ([B04](source:B04)) treats representation learning and its information-theoretic side. Balestriero et al., ["A cookbook of self-supervised learning"](https://arxiv.org/abs/2304.12210) (2023), is a practical survey.

*Revised in December 2026.* What was read for this edition, and how far. For every arXiv link below the abstract was read and compared with the sentences of this chapter. "In part" means that single passages of the full text were looked up for the numbers quoted here, not that the paper was read completely. No experiment of these papers was repeated. Many works of 2026 are preprints without review.

**Contrastive learning.** Abstract and in part: van den Oord, Li and Vinyals, ["Representation learning with contrastive predictive coding"](https://arxiv.org/abs/1807.03748) (2018), abstract only; Chen et al., ["A simple framework for contrastive learning of visual representations"](https://arxiv.org/abs/2002.05709) (SimCLR, 2020), with the table on batch sizes; He et al., ["Momentum contrast for unsupervised visual representation learning"](https://arxiv.org/abs/1911.05722) (MoCo, 2020), with the momentum test; Khosla et al., ["Supervised contrastive learning"](https://arxiv.org/abs/2004.11362) (2020); Schroff, Kalenichenko and Philbin, ["FaceNet"](https://arxiv.org/abs/1503.03832) (2015), with the passage on semi-hard negatives; Yeh et al., ["Decoupled contrastive learning"](https://arxiv.org/abs/2110.06848) (2022). Abstracts: Wang and Isola, ["Understanding contrastive representation learning through alignment and uniformity on the hypersphere"](https://arxiv.org/abs/2005.10242) (2020); Wang and Liu, ["Understanding the behaviour of contrastive loss"](https://arxiv.org/abs/2012.09740) (2021); Chuang et al., ["Debiased contrastive learning"](https://arxiv.org/abs/2007.00224) (2020); Robinson et al., ["Contrastive learning with hard negative samples"](https://arxiv.org/abs/2010.04592) (2021); Chen, Luo and Li, ["Intriguing properties of contrastive losses"](https://arxiv.org/abs/2011.02803) (2021); Gao et al., ["Scaling deep contrastive learning batch size under memory limited setup"](https://arxiv.org/abs/2101.06983) (gradient caching, 2021); Zhai et al., ["Sigmoid loss for language image pre-training"](https://arxiv.org/abs/2303.15343) (2023); Gao, Yao and Chen, ["SimCSE"](https://arxiv.org/abs/2104.08821) (2021); Srinivas, Laskin and Abbeel, ["CURL"](https://arxiv.org/abs/2004.04136) (2020); Baevski et al., ["wav2vec 2.0"](https://arxiv.org/abs/2006.11477) (2020). The paper of Hadsell, Chopra and LeCun (2006) was not opened again.

**Mutual information.** Abstracts: Poole et al., ["On variational bounds of mutual information"](https://arxiv.org/abs/1905.06922) (2019), the usual source for other bounds; Tschannen et al., ["On mutual information maximization for representation learning"](https://arxiv.org/abs/1907.13625) (2020); McAllester and Stratos, ["Formal limitations on the measurement of mutual information"](https://arxiv.org/abs/1811.04251) (2020). The finite-sample proof in the text is our own arrangement of known steps.

**Methods without negatives.** Abstract and in part: Grill et al., ["Bootstrap your own latent"](https://arxiv.org/abs/2006.07733) (BYOL, 2020), with the table of targets; Chen and He, ["Exploring simple Siamese representation learning"](https://arxiv.org/abs/2011.10566) (SimSiam, 2021); Tian, Chen and Ganguli, ["Understanding self-supervised learning dynamics without contrastive pairs"](https://arxiv.org/abs/2102.06810) (2021), whose equations for one direction agree with ours; Caron et al., ["Emerging properties in self-supervised vision transformers"](https://arxiv.org/abs/2104.14294) (DINO, 2021); Zbontar et al., ["Barlow Twins"](https://arxiv.org/abs/2103.03230) (2021); Bardes, Ponce and LeCun, ["VICReg"](https://arxiv.org/abs/2105.04906) (2022). Abstracts: Richemond et al., ["BYOL works even without batch statistics"](https://arxiv.org/abs/2010.10241) (2020); Halvagal, Laborieux and Zenke, ["Implicit variance regularization in non-contrastive SSL"](https://arxiv.org/abs/2212.04858) (2023); Caron et al., ["Unsupervised learning of visual features by contrasting cluster assignments"](https://arxiv.org/abs/2006.09882) (SwAV, 2020); Sablayrolles et al., ["Spreading vectors for similarity search"](https://arxiv.org/abs/1806.03198) (2019); Garrido et al., ["On the duality between contrastive and non-contrastive self-supervised learning"](https://arxiv.org/abs/2206.02574) (2023); Balestriero and LeCun, ["Contrastive and non-contrastive self-supervised learning recover global and local spectral embedding methods"](https://arxiv.org/abs/2205.11508) (2022).

**Masked models.** Abstract and in part: Clark et al., ["ELECTRA"](https://arxiv.org/abs/2003.10555) (2020), with the generator sizes; He et al., ["Masked autoencoders are scalable vision learners"](https://arxiv.org/abs/2111.06377) (2022). Abstracts: Devlin et al., ["BERT"](https://arxiv.org/abs/1810.04805) (2019); Liu et al., ["RoBERTa"](https://arxiv.org/abs/1907.11692) (2019); Joshi et al., ["SpanBERT"](https://arxiv.org/abs/1907.10529) (2020); Raffel et al., ["Exploring the limits of transfer learning with a unified text-to-text transformer"](https://arxiv.org/abs/1910.10683) (T5, 2020); Warner et al., ["Smarter, better, faster, longer"](https://arxiv.org/abs/2412.13663) (ModernBERT, 2024); Bao et al., ["BEiT"](https://arxiv.org/abs/2106.08254) (2022); Zhou et al., ["iBOT"](https://arxiv.org/abs/2111.07832) (2022); Baevski et al., ["data2vec"](https://arxiv.org/abs/2202.03555) (2022); Zhang, Wang and Wang, ["How mask matters"](https://arxiv.org/abs/2210.08344) (2022); Medina Moreira, Bardone and Zdeborová, ["The hidden advantage of mask resampling"](https://arxiv.org/abs/2610.01578) (2026). The 80–10–10 rule, the masking changes of RoBERTa and the details of T5 are stated from the earlier edition, because the abstracts do not contain them. Vincent et al. (2008) and Arnold and Press (1989) were not opened again.

**Predictive architectures.** Abstract and in part: Assran et al., ["Self-supervised learning from images with a joint-embedding predictive architecture"](https://arxiv.org/abs/2301.08243) (I-JEPA, 2023); Littwin et al., ["How JEPA avoids noisy features"](https://arxiv.org/abs/2407.03475) (2024), whose equations we derived again, up to a constant factor in time; Bardes et al., ["Revisiting feature prediction for learning visual representations from video"](https://arxiv.org/abs/2404.08471) (V-JEPA, 2024); Assran et al., ["V-JEPA 2"](https://arxiv.org/abs/2506.09985) (2025), with the planning settings and tables; Mur-Labadia et al., ["V-JEPA 2.1"](https://arxiv.org/abs/2603.14482) (2026); Balestriero and LeCun, ["LeJEPA"](https://arxiv.org/abs/2511.08544) (2025, version 3), with the statements on the Gaussian, the program and the settings; Huang, LeCun and Balestriero, ["LLM-JEPA"](https://arxiv.org/abs/2509.14252) (2025); Maes et al., ["LeWorldModel"](https://arxiv.org/abs/2603.19312) (2026). Abstracts: Zhou et al., ["DINO-WM"](https://arxiv.org/abs/2411.04983) (2025); Alrasheed, Azam and Akhtar, ["The planning limits of latent world models"](https://arxiv.org/abs/2609.39235) (2026); Maheshwari, ["Prediction or persistence?"](https://arxiv.org/abs/2611.15082) (2026); Wu, Balestriero and Levine, ["VISReg"](https://arxiv.org/abs/2606.02572) (2026); Das and Chaudhari, ["LeJEPA features are not isotropic, and should not be"](https://arxiv.org/abs/2611.31216) (2026); Kakati, ["Improving signals, declining encoder"](https://arxiv.org/abs/2610.35766) (2026); Chen, ["Why JEPA and LeJEPA can fail at every global optimum"](https://arxiv.org/abs/2612.26987) (2026); Kuhn et al., ["LeVJEPA"](https://arxiv.org/abs/2608.27395) (2026). LeCun's position paper "A path towards autonomous machine intelligence" (2022) was not opened again. Further recent works seen as abstracts and not used in the text: Liu et al., ["Scaling laws for end-to-end LeVJEPA pretraining"](https://arxiv.org/abs/2612.06223) (2026); Zhao et al., ["Shared Gaussianization"](https://arxiv.org/abs/2610.10299) (2026), which connects such regularizers with InfoNCE; Demirel et al., ["λ-JEPA"](https://arxiv.org/abs/2609.35288) (2026); Betser et al., ["InfoNCE induces Gaussian distribution"](https://arxiv.org/abs/2602.24012) (2026).

**Theory.** Abstract and in part: HaoChen et al., ["Provable guarantees for self-supervised deep learning with spectral contrastive loss"](https://arxiv.org/abs/2106.04156) (2021), including Theorem B.3; Simon et al., ["On the stepwise nature of self-supervised learning"](https://arxiv.org/abs/2303.15438) (2023); Jing et al., ["Understanding dimensional collapse in contrastive self-supervised learning"](https://arxiv.org/abs/2110.09348) (2022). Abstracts: Arora et al., ["A theoretical analysis of contrastive unsupervised representation learning"](https://arxiv.org/abs/1902.09229) (2019); Saunshi et al., ["Understanding contrastive learning requires incorporating inductive biases"](https://arxiv.org/abs/2202.14037) (2022); Zimmermann et al., ["Contrastive learning inverts the data generating process"](https://arxiv.org/abs/2102.08850) (2021); von Kügelgen et al., ["Self-supervised learning with data augmentations provably isolates content from style"](https://arxiv.org/abs/2106.04619) (2021); Rusak et al., ["InfoNCE: identifying the gap between theory and practice"](https://arxiv.org/abs/2407.00143) (2024); Daunhawer et al., ["Identifiability results for multimodal contrastive learning"](https://arxiv.org/abs/2303.09166) (2023); Locatello et al., ["Challenging common assumptions in the unsupervised learning of disentangled representations"](https://arxiv.org/abs/1811.12359) (2019); Zheng et al., ["DSReg"](https://arxiv.org/abs/2610.09457) (2026); Manna et al., ["On the role of the projector in contrastive self-supervised learning"](https://arxiv.org/abs/2609.26334) (2026); Garrido et al., ["RankMe"](https://arxiv.org/abs/2210.02885) (2023). The short proof for the sphere and the calculation for one noisy direction are ours and cover less than the papers do.

**Large vision models.** Abstract and in part: Oquab et al., ["DINOv2"](https://arxiv.org/abs/2304.07193) (2024), with the ablation table; Siméoni et al., ["DINOv3"](https://arxiv.org/abs/2508.10104) (2025), with the section on Gram anchoring. Abstracts: Darcet et al., ["Vision transformers need registers"](https://arxiv.org/abs/2309.16588) (2024); Fan et al., ["Scaling language-free visual representation learning"](https://arxiv.org/abs/2504.01017) (2025); Bolya et al., ["Perception encoder"](https://arxiv.org/abs/2504.13181) (2025); Seitzer et al., ["Scalable patch-level self-supervised learning"](https://arxiv.org/abs/2610.10013) (JEM, 2026); Zhu et al., ["Efficient universal perception encoder"](https://arxiv.org/abs/2603.22387) (2026); Mamaghan et al., ["Growing to see"](https://arxiv.org/abs/2610.16817) (2026); Englert and Dubbelman, ["A controlled study of self-supervised image and video pretraining under limited resources"](https://arxiv.org/abs/2608.13183) (2026).

**Geometry, bottleneck, evaluation.** Abstracts: Ethayarajh, ["How contextual are contextualized word representations?"](https://arxiv.org/abs/1909.00512) (2019); Conneau et al., ["Word translation without parallel data"](https://arxiv.org/abs/1710.04087) (2018), where CSLS is not mentioned in the abstract, so its formula is stated from the earlier edition; Pachet, ["Casual queries, formal documents"](https://arxiv.org/abs/2612.20045) (2026); Wu et al., ["Unsupervised feature learning via non-parametric instance-level discrimination"](https://arxiv.org/abs/1805.01978) (2018); Tishby, Pereira and Bialek, ["The information bottleneck method"](https://arxiv.org/abs/physics/0004057) (1999); Alemi et al., ["Deep variational information bottleneck"](https://arxiv.org/abs/1612.00410) (2017); Shwartz-Ziv and Tishby, ["Opening the black box of deep neural networks via information"](https://arxiv.org/abs/1703.00810) (2017). Seen as search extracts of the abstract only: Radovanović, Nanopoulos and Ivanović, ["Hubs in space"](https://jmlr.org/papers/v11/radovanovic10a.html) (2010); Saxe et al., ["On the information bottleneck theory of deep learning"](https://openreview.net/forum?id=ry_WPG-A-) (2018).

**Programs.** All programs ran on a CPU with PyTorch 2.8. The digits come from scikit-learn. Nothing was trained on a GPU for this edition, and the digit experiment says nothing about the ranking of the methods at large scale.

**Reported questions.** They come from PracHub: [contrastive learning and overfitting](https://prachub.com/interview-questions/discuss-overfitting-contrastive-learning-transformers) (Reuters), [CLIP and contrastive losses](https://prachub.com/interview-questions/explain-clip-contrastive-losses-and-retrieval-limits) (Snapchat), [implementing the CLIP loss](https://prachub.com/interview-questions/implement-clip-contrastive-loss) (Uber), and, without a company, [the margin](https://prachub.com/interview-questions/what-is-the-purpose-of-the-margin-parameter-in-contrastive-and-triplet-losses), [hard negatives](https://prachub.com/interview-questions/why-is-hard-negative-mining-important-for-contrastive-learning-objectives), [negative pairs and collapse](https://prachub.com/interview-questions/why-are-negative-pairs-critical-to-prevent-representation-collapse-in-contrastive-methods) and [masked prediction](https://prachub.com/interview-questions/what-is-masked-prediction-in-self-supervised-learning). We saw them as summaries of the pages. The wording and the answers are ours. Whether and where these questions were really asked was not verified.
