# Vector search and approximate nearest-neighbour index engineering

Somebody uploads a photo of a chair to a shop and wants to see similar ones. The shop cannot compare photos directly. But a model can turn each picture into a list of numbers, a **vector**, and it was trained so that similar pictures get similar lists (Chapter 36). Finding similar chairs now means finding the stored vectors that are nearest to the vector of the photo.

With a thousand chairs this is trivial: compare the photo with all of them. With a billion, a single search would have to read more than a terabyte of memory. So we make a trade. We accept that sometimes one of the ten best chairs is missing from the answer, and in return we look at only a small part of the collection. This is called **approximate nearest-neighbour search**, abbreviated ANN. The structure that tells us where to look is the **index**.

How can one know where to look without looking everywhere? There are essentially three ideas, and this chapter develops each from a small example. One can divide the space into cells and open only the cells near the query. One can describe each vector with a few bytes, so that reading all of them becomes cheap. And one can connect the vectors to a network and walk from neighbour to neighbour. Real systems combine them.

After that we build a service. New chairs arrive every second, old ones must disappear, some may be seen only by some people, the model that makes the vectors is replaced from time to time, and everything must fit into the memory that we can pay for. In interviews these questions are at least as frequent as those about the index itself.

## Similarity and the cost of exact search

### What does “near” mean?

There are three common measures. The **inner product** multiplies the numbers of two vectors in pairs and adds the results. The **cosine** does the same after both vectors have been scaled to length 1, so it depends only on the direction. The **Euclidean distance** is the length of the straight line between the two points.

They can disagree. Take the query $q=(1,1)$ and two stored vectors $a=(3,0)$ and $b=(1,1)$. The inner products are $1\cdot3+1\cdot0=3$ and $1+1=2$, so $a$ wins. The distances are $\sqrt{2^2+1^2}=\sqrt5$ and 0, so $b$ wins. The cosines are $3/(\sqrt2\cdot3)=0.71$ and 1, so $b$ wins again. Which measure is right? The one with which the model was trained. The model has arranged its vectors so that *this* measure is large for similar things. Any other measure gives wrong neighbours, and there is no error message.

If all vectors have length 1, the question disappears, because then the three agree. To see this, multiply out the squared distance for $\Vert q\Vert=\Vert x\Vert=1$:

```math
\Vert q-x\Vert^2=\Vert q\Vert^2+\Vert x\Vert^2-2q\cdot x=2-2q\cdot x.
```

A larger inner product always means a smaller distance, so the order of the results is the same. For this reason, many systems scale all vectors to length 1 before they store them.

**What if the lengths matter?** Some models use the length on purpose, for example for popularity, and need the inner product. But our index may understand only distances. There is an elegant trick. Add one more number to each stored vector that brings all of them to the same length $M$, the largest one, namely $\sqrt{M^2-\Vert x\Vert^2}$. The query gets a 0 in this place. In our example $M=3$, so $a$ becomes $(3,0,0)$, and $b$ with $\Vert b\Vert^2=2$ becomes $(1,1,\sqrt7)$. The squared distances to the query $(1,1,0)$ are $4+1+0=5$ and $0+0+7=7$. Now $a$ is nearer, as the inner product demands. In general, the squared distance is

```math
\Vert q\Vert^2+M^2-2q\cdot x ,
```

because every stored vector now has the length $M$, and the additional number meets a 0 in the query and does not change the inner product. The first two terms are the same for all stored vectors. So the smallest distance belongs to the largest inner product.

### Comparing with everything

How far do we get without any index? One million vectors with 768 numbers of two bytes are $10^6\cdot1536$ bytes, or 1.5 GB. A search must read all of them once. A processor that reads 100 GB per second needs 15 milliseconds, and an accelerator with 2,000 GB per second needs less than one. For a collection of this size, nothing else is needed. This solution has great advantages: the result is exact, a new vector is found at once, a deleted one is gone at once, and any filter can be applied.

One billion vectors are 1.5 TB, and the same processor needs 15 seconds for each query. This is where the rest of the chapter begins.

Exact search stays important even then. It is right for small collections. It is used for the last step over a few hundred candidates. And it is needed for *measuring*: without the true neighbours, nobody knows how many an index misses.

### The search itself, as an interview task

“Find the $k$ nearest of a stream of vectors that does not fit into memory” is a common programming task. *(Listed as an interview topic.)* Sorting everything would need all distances in memory and a time of the order $N\log N$. But we want only $k$ of them, for example ten.

So keep the ten best seen so far. For each new vector, only one question matters: is it nearer than the *worst* of these ten? If not, forget it. If yes, it replaces the worst. The right structure is therefore a **heap** whose first entry is the worst kept vector (Chapter 111). Reading the first entry is immediate, and replacing it takes about $\log k$ steps. The memory is $k$ entries, no matter how long the stream is.

In Python, one more thing decides about the speed. Comparing one vector after the other in a loop is slow. If we collect 1,024 vectors and calculate all their distances in one matrix operation, the same work is many times faster. Most of them are then discarded by a single comparison with the worst kept distance.

```python
import heapq
import numpy as np
def nearest(stream, q, k, block=1024):
    """The k nearest of an endless stream of (number, vector). Memory: k entries and one block."""
    best, ids, rows = [], [], []                                          # best: heap whose first entry is the WORST kept one
    def work():
        D = ((np.asarray(rows) - q) ** 2).sum(1)
        limit = -best[0][0] if len(best) == k else np.inf
        for j in np.flatnonzero(D < limit) if len(best) == k else range(len(D)):
            item = (-float(D[j]), -ids[j])                                # for equal distances the smaller number wins
            if len(best) < k: heapq.heappush(best, item)
            elif item > best[0]: heapq.heapreplace(best, item)
        ids.clear(); rows.clear()
    for i, x in stream:
        ids.append(i); rows.append(x)
        if len(rows) == block: work()
    if rows: work()
    return [(-i, -d) for d, i in sorted(best, reverse=True)]
r4 = np.random.default_rng(8284); V = r4.normal(size=(20_000, 32)); q4 = r4.normal(size=32)
D4 = ((V - q4) ** 2).sum(1); got = nearest(enumerate(V), q4, 10)
assert [i for i, _ in got] == np.argsort(D4)[:10].tolist() and nearest(enumerate(V[:3]), q4, 10)[0][0] == int(np.argmin(D4[:3]))
assert nearest([], q4, 5) == [] and [i for i, _ in nearest(enumerate(np.zeros((5, 32))), q4, 2)] == [0, 1]
print("the ten nearest of 20,000 streamed vectors agree with a complete sort; short, empty and equal inputs work")
```

The tests are the part that interviewers look at: a comparison with a complete sort, fewer vectors than $k$, an empty stream, and equal distances. For equal distances we decided that the smaller number wins, so that the result does not change from one run to the next.

## Why approximate search works at all

### The problem of many dimensions

Is it obvious that an index can work? No, and it is worth seeing when it cannot.

Choose points at random with $d$ independent numbers each, normally distributed with variance 1. Take two such points and look at one coordinate. The difference of the two numbers has the mean 0 and the variance $1+1=2$, so its square is 2 on average. The variance of this square is 8 (for a normal variable with variance $v$ it is $2v^2$). The squared distance is the sum of $d$ such independent terms. Means and variances add up, so the squared distance has the mean $2d$ and the standard deviation $\sqrt{8d}$.

For $d=4$ this is $8\pm5.7$. Some points are much nearer than others. For $d=1024$ it is $2048\pm91$. All points are about equally far away, with a spread of only 4 percent. The mean grows like $d$ and the spread only like $\sqrt d$, so the relative differences vanish.

Then “nearest” means almost nothing, and no index can help. An index saves work by excluding regions. If all points are nearly equally far from the query, no region can be excluded without looking at it (Beyer et al., 1999). This is one form of what is called the curse of dimensionality.

Why does vector search work in practice nevertheless? Because real vectors are not random. A photo of a chair cannot vary in 768 independent ways. It varies in material, form, colour, light, and perhaps twenty more properties. The number of independent ways is called the **intrinsic dimension**. A crumpled sheet of paper in a room is a surface with two dimensions, although each of its points has three coordinates.

The next program shows how much depends on this. It puts 20,000 points into 128 dimensions but lets them vary in only 4, 16 or 128 directions. The same simple index, which we will explain in a moment, looks at 4 of its 100 cells each time.

```python
import numpy as np
# Distance concentration and intrinsic dimension. 20,000 points in 128 ambient dimensions whose
# coordinates lie in a random subspace of dimension k (plus tiny noise). For each query: the ratio of
# the median distance to the nearest-neighbour distance, and the recall@10 of a simple IVF index
# (k-means with 100 cells, 4 probed).
cd_rng = np.random.default_rng(8201)
cd_N, cd_D, cd_Q = 20_000, 128, 200
def cd_kmeans(X, C, iters=15):
    cent = X[cd_rng.choice(len(X), C, replace=False)].copy()
    for _ in range(iters):
        a = np.argmin(((X**2).sum(1)[:, None] - 2 * X @ cent.T + (cent**2).sum(1)[None]), axis=1)
        for c in range(C):
            m = a == c
            if m.any(): cent[c] = X[m].mean(0)
    return cent, a
for k in [4, 16, 128]:
    basis = np.linalg.qr(cd_rng.standard_normal((cd_D, k)))[0]
    X = cd_rng.standard_normal((cd_N + cd_Q, k)) @ basis.T + 0.01 * cd_rng.standard_normal((cd_N + cd_Q, cd_D))
    X, Q = X[:cd_N], X[cd_N:]
    d2 = (Q**2).sum(1)[:, None] - 2 * Q @ X.T + (X**2).sum(1)[None]
    d = np.sqrt(np.maximum(d2, 0)); ds = np.sort(d, axis=1)
    contrast = np.median(ds[:, cd_N // 2] / ds[:, 0])
    cent, assign = cd_kmeans(X, 100)
    true10 = np.argsort(d, axis=1)[:, :10]
    probe = np.argsort(((Q[:, None, :] - cent[None])**2).sum(-1), axis=1)[:, :4]
    rec = np.mean([np.isin(true10[i], np.flatnonzero(np.isin(assign, probe[i]))).mean() for i in range(cd_Q)])
    print(f"intrinsic dimension {k:3d}: median/nearest distance ratio {contrast:6.2f}; IVF recall@10 probing 4 of 100 cells {rec:.3f}")
```

| Directions in which the points vary | Median distance / nearest distance | Neighbours found |
|---|---|---|
| 4 | 9.5 | 98.5 % |
| 16 | 2.3 | 56.1 % |
| 128 | 1.3 | 16.6 % |

The number of coordinates is 128 in all three rows. Only the hidden dimension differs. So measure your own data before choosing an index. Take some real queries, and divide the distance of a typical point (the median) by the distance of the nearest one. A value close to 1 predicts trouble with *every* index. The cure is then a better model and not a better index.

A related effect is **hubness**. In many dimensions, a few points are among the neighbours of very many others, while many points are neighbours of nobody. A recommender that uses such vectors shows the same few items to everybody. Count how often each item appears among the results of many queries, and you see whether this happens.

### A first index: hashing with random cuts

An old idea shows clearly what an index does. An ordinary hash puts equal things into the same box. We want a hash that puts *similar* things into the same box.

Draw a random line through the origin and write 1 for all vectors on one side and 0 for those on the other. When do two vectors with the angle $\theta$ between them get different bits? Exactly when the line falls between them. A random line has a direction between 0 and 180 degrees, and $\theta$ degrees of these directions separate the two vectors. So the probability of different bits is $\theta/180°$. For an angle of 30 degrees the bits are equal with probability $1-30/180=0.83$, and for 90 degrees, which means unrelated, with 0.5.

One bit hardly separates anything. With ten lines, each vector gets ten bits, and these are the name of its box. A neighbour at 30 degrees lies in the same box with probability $0.83^{10}=0.16$, and an unrelated vector with $0.5^{10}=0.001$. So a box now contains mostly neighbours, 160 times more likely than strangers. But we would miss 84 percent of the neighbours.

To repair this, repeat everything with 20 tables, each with its own ten lines. The neighbour is missed only if it is missed in all 20 tables, which has the probability $(1-0.16)^{20}=0.03$. So we find it with 97 percent. An unrelated vector appears in some box with only $1-(1-0.001)^{20}=2$ percent. Then we compare exactly with the contents of the 20 boxes, about 2 percent of the collection.

```python
import numpy as np
r5 = np.random.default_rng(8285)
# Random cuts. 10 bits per table, 20 tables. Does a neighbour at a certain angle share at least one box with the query?
cuts = r5.normal(size=(20, 10, 64)); trials = 2000
def pair(degrees):                                                        # two unit vectors with exactly this angle
    a = r5.normal(size=64); a /= np.linalg.norm(a); b = r5.normal(size=64); b -= (b @ a) * a; b /= np.linalg.norm(b)
    t = np.radians(degrees); return a, np.cos(t) * a + np.sin(t) * b
for degrees in (15, 30, 45, 60, 90):
    same = np.mean([((cuts @ a > 0) == (cuts @ b > 0)).all(1).any() for a, b in (pair(degrees) for _ in range(trials))])
    print(f"{degrees:2d} degrees: found in {same:.2f} of the cases, formula {1 - (1 - (1 - degrees / 180) ** 10) ** 20:.2f}")
```

The simulation agrees with the formula, also for the angles between. At 45 degrees, 69 percent are found, and at 60 degrees 31. So the index prefers near vectors, without a sharp border.

This is **locality-sensitive hashing** (LSH). It has a clean theory: the error can be calculated for each angle, without knowing the data. But it needs many tables and thus much memory, because the cuts are random and know nothing about where the data lie. The methods below learn from the data and are better in practice. LSH survives for finding near copies of texts (Chapter 71) and for streams, where no time for learning exists.

## Inverted-file indexes

### Cells

Divide the vectors into groups of similar ones with $k$-means (Chapter 10). Each group has a centre and is called a **cell**. For each cell, store the list of its vectors. This structure is called an **inverted file** (IVF), after the lists in the index of a book, which lead from a word to its pages. A search first compares the query with all centres, chooses the nearest few cells, and then compares it with all vectors in these cells.

Why more than one cell? Take a line with two centres at 0 and 10. The border between the cells is at 5. The query lies at 4.9, and its nearest neighbour lies at 5.1. They are only 0.2 apart, and yet they lie in different cells. In many dimensions this is not an exception. A cell has very many borders there, and most points lie close to one of them. So we open several cells. Their number is called $n_{\text{probe}}$. In the first program of the laboratory at the end of this chapter, one cell finds 66 percent of the neighbours, two find 90, and four find 99.8.

### How many cells?

With $N$ vectors in $C$ equal cells, each cell has $N/C$ vectors. A search needs $C$ comparisons with centres and $n_{\text{probe}}N/C$ with vectors:

```math
\text{comparisons}=C+n_{\text{probe}}\frac NC.
```

More cells make the first part larger and the second smaller. Where is the best point? The derivative with respect to $C$ is $1-n_{\text{probe}}N/C^2$. It is zero for

```math
C=\sqrt{N\thinspace n_{\text{probe}}} ,
```

and there both parts are equal. For $N=10^8$ and $n_{\text{probe}}=20$, this gives $\sqrt{2\cdot10^9}$, about 45,000 cells, and 89,000 comparisons instead of 100 million. With 10,000 cells it would be $10{,}000+200{,}000=210{,}000$.

The formula is only a start, because it treats $n_{\text{probe}}$ as given. With smaller cells, a neighbour is more easily in another cell, so we must open more of them for the same quality. On the other hand, the centres themselves can be searched with an index, for example a graph. Then the first part of the sum almost disappears, and many more cells become affordable. In the end, one tries some values and measures.

### Not every query is equally hard

Some queries lie in the middle of a cell, and others at a corner where many cells meet. With a fixed $n_{\text{probe}}$, the easy ones waste work and the hard ones lose neighbours. Could each query decide for itself when to stop?

One rule looks at the centres. Let their distances to the query be 1.0, 1.1, 1.2, 2.5 and 2.6. The first three cells are all possible homes of a neighbour, and the others hardly. So open only the cells whose centre is at most, say, 1.5 times as far as the nearest. For a query with the distances 1.0, 3.0 and 3.1, one cell is enough.

Another rule looks at the results. Open one cell after the other, and stop when several cells in a row have not improved the ten best. This is called **early stopping**. The next program compares it with a fixed number of cells.

```python
import numpy as np
r6 = np.random.default_rng(8286)
def groups(X, C, rounds=8):
    c = X[r6.choice(len(X), C, replace=False)].copy()
    for _ in range(rounds):
        a = ((X ** 2).sum(1)[:, None] - 2 * X @ c.T + (c ** 2).sum(1)).argmin(1)
        for j in np.unique(a): c[j] = X[a == j].mean(0)
    return c, a
W6 = r6.normal(size=(8, 32)); X6 = r6.normal(size=(30_000, 8)) @ W6; Q6 = r6.normal(size=(300, 8)) @ W6
c6, a6 = groups(X6, 150); cells = [np.flatnonzero(a6 == j) for j in range(150)]
true6 = [np.argsort(((X6 - q) ** 2).sum(1))[:10] for q in Q6]
def search(q, probes, patience=None):                                     # stop when `patience` cells in a row have not improved the ten best
    order = np.argsort(((c6 - q) ** 2).sum(1)); best = np.empty(0, int); far = np.inf; idle = opened = read = 0
    for j in order[:probes]:
        both = np.r_[best, cells[j]]; D = ((X6[both] - q) ** 2).sum(1); keep = np.argsort(D)[:10]
        changed = not np.array_equal(both[keep], best); best = both[keep]; opened += 1; read += len(cells[j]); idle = 0 if changed else idle + 1
        if patience and len(best) == 10 and idle >= patience: break
    return best, opened, read
for name, args in (("always 5 cells", (5,)), ("always 10 cells", (10,)), ("always 20 cells", (20,)), ("stop after 3 idle, at most 40", (40, 3)), ("stop after 5 idle, at most 40", (40, 5))):
    R = [search(q, *args) for q in Q6]; rec = np.array([len(set(b) & set(t)) / 10 for (b, _, _), t in zip(R, true6)]); o = np.array([x[1] for x in R])
    print(f"{name:30s} recall {rec.mean():.3f}, queries below 0.8: {np.mean(rec < .8):5.1%}, cells opened {o.mean():4.1f} (from {o.min()} to {o.max()}), vectors read {np.mean([x[2] for x in R]):.0f}")
```

| Rule | Neighbours found | Queries below 80 % | Vectors read |
|---|---|---|---|
| Always 5 cells | 88.9 % | 12.7 % | 1,036 |
| Always 10 cells | 98.3 % | 0.0 % | 2,079 |
| Always 20 cells | 100.0 % | 0.0 % | 4,206 |
| Stop after 3 idle cells | 96.8 % | 1.3 % | 1,728 |
| Stop after 5 idle cells | 98.9 % | 0.3 % | 2,317 |

The rule adapts: with a patience of 3, some queries stop after 4 cells and others go on to 15. But compare honestly. With 10 fixed cells we read 2,079 vectors for 98.3 percent, and with a patience of 5 we read 2,317 for 98.9. On these data the two are about equally good, because all queries are similarly hard. The rule pays when easy and hard queries are mixed, for example with popular and rare subjects. So test it on your real queries before you make the system more complicated. A maximum number of cells protects against very slow queries in any case.

### Changes

IVF needs little memory besides the vectors. A new vector is simply added to the list of its nearest centre. The training of the centres needs only a sample, for example 50 to 250 vectors per cell. These are the reasons for its popularity in large systems.

### The cost of unbalanced cells, and why centroids must be retrained

Our formula assumed equal cells. Real cells are never equal. Suppose that one of two cells holds 900 vectors and the other 100. If queries are distributed like the vectors, 90 percent of them fall into the large cell. A search looks at $0.9\cdot900+0.1\cdot100=820$ vectors on average, instead of 500. The large cell costs twice: it is long, *and* it is visited often.

In general, let cell $i$ hold $n_i$ vectors. A query meets it with probability $n_i/N$ and then reads $n_i$ vectors. So

```math
\text{average}=\sum_i\frac{n_i}N\thinspace n_i=\frac NC\cdot\underbrace{C\sum_i\Big(\frac{n_i}N\Big)^2}_{\text{imbalance factor}}.
```

The first factor is the size of an equal cell. The second says how much worse we are. For equal cells, each $n_i/N$ is $1/C$, and the factor is $C\cdot C\cdot1/C^2=1$. In our example it is $2\cdot(0.81+0.01)=1.64$, and indeed $1.64\cdot500=820$.

The usual cause of imbalance is a change of the data. The centres were calculated in spring. In summer, a new kind of product arrives, and because no centre lies near it, all its vectors fall into the two or three nearest old cells. In the next program, 30 percent of the vectors are new in this way.

```python
import numpy as np
from sklearn.cluster import KMeans
# IVF cost under drift. Data come from 64 Gaussian clusters. Centroids (C = 64) are trained when only
# clusters 0-47 exist; later 30% of the vectors (and queries) come from 16 new clusters. One cell probed.
# Expected vectors scanned = sum_i p_i n_i with p_i ~ n_i / N, i.e. (N/C) * C * sum_i (n_i/N)^2.
ib_rng = np.random.default_rng(8202)
ib_N, ib_d, ib_C = 40_000, 32, 64
centers = 4 * ib_rng.standard_normal((64, ib_d))
def ib_sample(n, new_share):
    lab = np.where(ib_rng.random(n) < new_share, ib_rng.integers(48, 64, n), ib_rng.integers(0, 48, n))
    return centers[lab] + ib_rng.standard_normal((n, ib_d))
old = ib_sample(ib_N, 0.0); X = ib_sample(ib_N, 0.3); Q = ib_sample(2_000, 0.3)
def ib_report(name, cent):
    a = np.argmin((X**2).sum(1)[:, None] - 2 * X @ cent.T + (cent**2).sum(1)[None], axis=1)
    qa = np.argmin((Q**2).sum(1)[:, None] - 2 * Q @ cent.T + (cent**2).sum(1)[None], axis=1)
    n_i = np.bincount(a, minlength=ib_C); scanned = n_i[qa].mean()
    print(f"{name:32s}: largest cell {n_i.max():5d} (balanced {ib_N // ib_C}); scanned per query {scanned:5.0f}; "
          f"imbalance factor measured {scanned / (ib_N / ib_C):.2f}, predicted C*sum(n_i/N)^2 = {ib_C * np.sum((n_i / ib_N)**2):.2f}")
ib_report("centroids trained before drift", KMeans(ib_C, n_init=1, random_state=0).fit(old).cluster_centers_)
ib_report("centroids retrained on current", KMeans(ib_C, n_init=1, random_state=0).fit(X).cluster_centers_)
```

The largest cell grows to 2,667 vectors, where 625 would be normal, and a search reads 916 vectors instead of 625. After new centres are calculated, it is 641. The measured factor of 1.47 agrees with the 1.44 of our formula.

So watch the sizes of the cells. One can also repair locally: divide a cell that has become too large into two, and move only its own vectors and those near its new borders. The system SPFresh does this all the time, so a complete rebuild is rarely necessary.

## Product quantization

### A vector in a few bytes

A vector with 768 numbers of 4 bytes needs 3,072 bytes. A billion of them need 3 TB, which is expensive in memory. We need a short description of each vector that is good enough for finding candidates.

One could make a catalogue of 256 typical vectors and store for each vector only the number of the nearest entry. This takes one byte, and it is much too coarse, because all vectors with the same number become indistinguishable. With 65,536 entries, two bytes would do. For a good description we would like perhaps 8 bytes, but then the catalogue would need $256^8$ entries, more than all the storage in the world can hold.

**Product quantization** (PQ) solves this with a simple thought. It divides the vector into short pieces and makes a small catalogue for each *piece*. Take a vector with four numbers, $x=(1.1,0.2,3.9,2.2)$, in two pieces. The first catalogue contains the entries $(1,0)$ and $(0,1)$, and the second contains $(4,2)$ and $(0,0)$. For the first piece $(1.1,0.2)$, the entry $(1,0)$ is nearest. For the second piece $(3.9,2.2)$, it is $(4,2)$. So we store two small numbers, “first entry, first entry”. When we need the vector again, we look up both entries and get $(1,0,4,2)$, which is close to the original.

With 96 pieces of 8 numbers each and 256 entries per catalogue, a vector needs 96 bytes, 32 times less than before. And these 96 bytes can name $256^{96}$ different vectors, although only $96\cdot256$ short pieces are stored. The number of combinations is a product, which gives the method its name. The catalogues are found with $k$-means, separately for each piece.

### Distances without unpacking

Must we rebuild each stored vector before we can compare it? No. A squared distance is a sum over all coordinates, so it is also a sum over the pieces. And for each piece there are only 256 possible entries. So we calculate once, for each piece of the query, the distance to each entry.

Take the query $q=(1,1,3,2)$. Its first piece is $(1,1)$: the squared distance to $(1,0)$ is 1, and to $(0,1)$ it is 1. Its second piece is $(3,2)$: to $(4,2)$ it is 1, and to $(0,0)$ it is $9+4=13$. These are two small tables. Our stored vector has the code “first, first”, so its distance is one number from each table, $1+1=2$. The true value is $0.1^2+0.8^2+0.9^2+0.2^2=0.01+0.64+0.81+0.04=1.5$. The difference comes from the rounding of the stored vector.

So for each stored vector we need only as many additions as there are pieces, with no multiplication at all. The query itself is not rounded, only the stored vector. This is called **asymmetric distance computation**, and it is more precise than rounding both. In modern programs, the tables are made so small that they fit into the registers of the processor, and 32 vectors are treated at once.

### Making the error smaller

**Residuals.** Together with IVF, we already know the cell of each vector. So we need not describe the vector itself. It is enough to describe its difference to the centre of its cell, the **residual**. These differences are smaller, and they look similar in all cells, so the same catalogues fit better. This combination is called **IVF-PQ**.

One can go on in the same way. The first catalogue describes the whole vector roughly. The second describes what is still missing, the third the rest of that, and so on. This is **residual quantization**. Each catalogue covers the whole vector, so the description is more precise than PQ with the same number of bytes. The price is a slower encoding. The meaningful codes for products in Chapter 73 are made in this way, because its codes go from coarse to fine.

**Rotation.** Suppose that the first piece of all vectors varies strongly and the second hardly. Then the bytes are badly distributed, because the first piece needs more than one byte and the second less. **Optimized PQ** first rotates all vectors so that each piece has about the same variation. A rotation does not change distances, so nothing is lost.

**The right error.** For the inner product, not every error matters equally. Take $x=(1,0)$ and a query in a similar direction, $q=(1,0.2)$. If the code is wrong by 0.1 *along* $x$, so that it says $(1.1,0)$, the product changes from 1 to 1.1. If it is wrong by 0.1 *across*, so that it says $(1,0.1)$, the product changes to 1.02, five times less. And only queries similar to $x$ matter, because for the others $x$ is not among the best anyway. **ScaNN** therefore punishes errors along the vector more strongly when it chooses the entries. Chapter 34 derives the weights.

**Simple rounding.** Before all these methods, try the simplest one. With 8 bits per number, the range from −1 to 1 has 256 steps of 0.008. The memory falls to a quarter of 4-byte numbers, and the neighbours are almost always the same. This is **scalar quantization**. The smaller step from 4 to 2 bytes per number practically never hurts.

### One bit per number

The most extreme rounding keeps only the sign of each number. This sounds hopeless and works surprisingly well with many dimensions. The method **RaBitQ** (Gao and Long, 2024) has another great advantage: it tells how large the error is. We can derive this with school geometry.

First, all vectors are turned by the same random rotation and scaled to length 1. After this, no direction is special. Let $x$ be a stored vector and $c$ its code. Each number of the code is $+1/\sqrt d$ or $-1/\sqrt d$, with the sign of the corresponding number of $x$. The $d$ squares add up to $d\cdot\frac1d=1$, so $c$ has length 1 too. Let $a=c\cdot x$. Since both have length 1, this is the cosine of the angle between the vector and its code. It is about 0.8 for all vectors. (The numbers of a random unit vector are approximately normal with the standard deviation $1/\sqrt d$. The average absolute value of a standard normal variable is $\sqrt{2/\pi}=0.798$, and $a$ is the sum of $d$ absolute values times $1/\sqrt d$.) We store $a$ as one more number.

We want $q\cdot x$ and can quickly calculate only $q\cdot c$. How are they related? Split the code into a part along $x$ and a part across:

```math
c=a\thinspace x+\sqrt{1-a^2}\thinspace u ,
```

where $u$ has length 1 and is perpendicular to $x$. The factor of $u$ follows from Pythagoras, because $c$ has length 1. Now multiply by $q$ and divide by $a$:

```math
q\cdot c=a\thinspace(q\cdot x)+\sqrt{1-a^2}\thinspace(q\cdot u)\quad\Longrightarrow\quad\frac{q\cdot c}{a}=q\cdot x+\frac{\sqrt{1-a^2}}{a}\thinspace(q\cdot u).
```

So we divide the quick product by the known $a$ and get the true value plus an error. How large is $q\cdot u$? Because of the random rotation, $u$ points in a random direction among all those perpendicular to $x$. The inner product of a fixed vector with a random direction in $d-1$ dimensions is zero on average, and its standard deviation is the length of the fixed vector divided by $\sqrt{d-1}$. (The squares of the products with $d-1$ perpendicular directions add up to the squared length, and by symmetry each gets the same share.) Only the part of $q$ that is perpendicular to $x$ counts, and this part has the length $\sqrt{1-(q\cdot x)^2}$. So the error has the standard deviation

```math
s=\frac{\sqrt{1-a^2}}{a}\cdot\frac{\sqrt{1-(q\cdot x)^2}}{\sqrt{d-1}}.
```

With $a=0.8$, the first factor is $0.6/0.8=0.75$. For 256 dimensions the error is at most $0.75/16=0.047$, and for 1,024 dimensions 0.023. So more dimensions make the estimate *better*, against the usual experience that many dimensions are a burden.

Why is a known error so valuable? For each stored vector we now have an estimate and a range of plus and minus three standard deviations. Look at the ten vectors with the best *lower* ends of their ranges. A vector whose *upper* end is below all of these cannot belong to the result. It can be discarded without ever reading the full vector. Only the others are checked exactly.

```python
import numpy as np
bit = np.random.default_rng(8283)
# One bit per dimension. After a random rotation, keep only the signs. The estimate of the angle has a known error.
dims = 256; turn = np.linalg.qr(bit.normal(size=(dims, dims)))[0]; basis = bit.normal(size=(24, dims))
Y = bit.normal(size=(20_000, 24)) @ basis; Y += 0.3 * bit.normal(size=Y.shape); Y /= np.linalg.norm(Y, axis=1, keepdims=True); Y = Y @ turn
Z = bit.normal(size=(100, 24)) @ basis; Z += 0.3 * bit.normal(size=Z.shape); Z /= np.linalg.norm(Z, axis=1, keepdims=True); Z = Z @ turn
code = np.sign(Y) / np.sqrt(dims); own = (code * Y).sum(1)        # own = cosine between a vector and its code, stored as one number
true = Z @ Y.T; est = (Z @ code.T) / own; bound = np.sqrt((1 - own ** 2) / own ** 2 / (dims - 1)); z = (est - true) / (bound * np.sqrt(1 - true ** 2))
print(f"one-bit codes: {dims * 4} bytes become {dims // 8} + 4; cosine with the code {own.mean():.3f}; error / predicted spread has sd {z.std():.2f}, beyond 3: {np.mean(np.abs(z) > 3):.4f}")
hit, read = [], []
for a, b in zip(true, est):
    low, high = b - 3 * bound, b + 3 * bound; limit = np.sort(low)[-10]; check = np.where(high >= limit)[0]
    top = check[np.argsort(-a[check])[:10]]; hit.append(len(set(top) & set(np.argsort(-a)[:10])) / 10); read.append(len(check))
plain = np.mean([len(set(np.argsort(-b)[:10]) & set(np.argsort(-a)[:10])) / 10 for a, b in zip(true, est)])
print(f"best 10 by code alone: recall {plain:.3f}; exact check of all that could belong: recall {np.mean(hit):.3f}, {np.mean(read):.0f} of 20,000 checked")
```

The measured error has the predicted size (the ratio is 0.99), and only 0.23 percent of the errors are larger than three standard deviations. For a normal distribution, one expects 0.27. Of 20,000 vectors, 956 must be checked, and all ten neighbours are found. Without the check, the code alone finds 64 percent. The vectors have shrunk from 1,024 to 36 bytes.

Later versions use some bits more per number and make the range narrower. Such codes are now in many products under various names.

### How deep to re-rank: the error that matters is local

Codes give a rough order. So take the best $R$ by code, fetch their full vectors, and sort them exactly. This is **re-ranking**. How large must $R$ be? If the code comes without a known error, as in PQ, we must find it out, and there is a tempting mistake on the way.

Write the stored code as $\hat x=x+r$ with the rounding error $r$, and multiply out:

```math
\Vert q-\hat x\Vert^2=\Vert(q-x)-r\Vert^2=\Vert q-x\Vert^2+2(x-q)\cdot r+\Vert r\Vert^2.
```

The second term contains the difference $x-q$, so it grows with the distance between $q$ and $x$. Far vectors have large errors. But they do not matter, because they are far away anyway, and even a large error does not bring them among the best. The question is only whether a vector near the tenth place is pushed below place $R$. For this, only the errors of the *near* vectors count, and how many others lie within such an error.

```python
import numpy as np
from sklearn.cluster import KMeans
# Re-ranking depth forced by product quantization. PQ with m sub-vectors of 256 centroids each on
# 20,000 vectors of dimension 64 (intrinsic dimension 16); asymmetric distances (exact query, coded data).
# Recall@10 when the top R by PQ distance are re-ranked exactly, against a prediction from the error band:
# items whose true squared distance lies within z * sd(error) of the 10th neighbour's compete for the top.
rr_rng = np.random.default_rng(8203)
rr_N, rr_D = 20_000, 64
basis = np.linalg.qr(rr_rng.standard_normal((rr_D, 16)))[0]
X = rr_rng.standard_normal((rr_N + 200, 16)) @ basis.T + 0.05 * rr_rng.standard_normal((rr_N + 200, rr_D))
X, Q = X[:rr_N], X[rr_N:]
d_true = (Q**2).sum(1)[:, None] - 2 * Q @ X.T + (X**2).sum(1)[None]
order = np.argsort(d_true, axis=1); top10 = order[:, :10]
for m in [16, 8]:
    sub = rr_D // m; d_pq = np.zeros_like(d_true)
    for j in range(m):
        Xs = X[:, j * sub:(j + 1) * sub]
        km = KMeans(256, n_init=1, max_iter=20, random_state=j).fit(Xs)
        code = km.cluster_centers_[km.labels_]
        Qs = Q[:, j * sub:(j + 1) * sub]
        d_pq += (Qs**2).sum(1)[:, None] - 2 * Qs @ code.T + (code**2).sum(1)[None]
    err = d_pq - d_true; sd = err.std()
    rows = []
    for R in [10, 50, 200, 1000]:
        cand = np.argsort(d_pq, axis=1)[:, :R]
        rows.append(f"R={R}: {np.mean([np.isin(top10[i], cand[i]).mean() for i in range(len(Q))]):.3f}")
    # Model: estimated distance = true distance + independent noise with the error sd among near items.
    near = order[:, :200]                                          # error spread among the 200 nearest
    sd_q = np.take_along_axis(err, near, axis=1).std(axis=1, keepdims=True)
    d_model = d_true + sd_q * rr_rng.standard_normal(d_true.shape)
    mod = []
    for R in [10, 50, 200, 1000]:
        cand = np.argsort(d_model, axis=1)[:, :R]
        mod.append(f"{np.mean([np.isin(top10[i], cand[i]).mean() for i in range(len(Q))]):.3f}")
    d10 = np.take_along_axis(d_true, order[:, 9:10], axis=1)
    print(f"m={m:2d} ({m} bytes/vector): error sd {sd:.2f}, 10th-neighbour squared distance {d10.mean():.2f}; "
          f"local error sd {sd_q.mean():.2f}; recall@10 " + ", ".join(rows) + f"; independent-noise model " + ", ".join(mod))
```

For 20,000 vectors and codes of 16 bytes, the error over all vectors has a standard deviation of 2.44. Among the 200 nearest of each query it is only 0.88. For comparison, the tenth neighbour has a squared distance of 8.8.

| Checked exactly | Found with 16 bytes | Prediction with the local error | Found with 8 bytes |
|---|---|---|---|
| Nothing, the best 10 by code are taken | 72 % | 71 % | 49 % |
| The best 50 | 99.7 % | 99.4 % | 91 % |
| The best 200 | 100 % | 100 % | 100 % |

A simple model that adds independent noise of 0.88 to each true distance predicts the values almost exactly. With the noise of 2.44, we would have expected to need far more candidates, and would have bought memory for nothing.

So the recipe is: take real queries, measure the error of the codes for the true neighbours and their surroundings, and choose $R$ from this. The average error over all vectors, which training programs report, misleads.

## Graph indexes

### Walking from neighbour to neighbour

You are looking for a house in an unknown town, and you may only ask people for the way. Each person knows their neighbours and points to the one who lives nearest to the house. You go there and ask again. When nobody knows a nearer one, you are probably there.

A **graph index** does the same. Each vector is a point and has links to some others. The search starts at some point, calculates the distances from its linked points to the query, and moves to the nearest of them. It stops when no link leads nearer. Notice what is *not* needed: no cells, no centres, and no look at the great majority of the points.

Which links should a point have? Links to near points alone are not enough. Put 101 points on a line, from 0 to 100, and link each with the next. From 0 to 57 we need 57 steps. Now add links between points at a distance of 10. We go 10, 20, 30, 40, 50, 60, and then back 59, 58, 57. These are nine steps. The long links cross the space quickly, and the short ones find the exact place. Kleinberg (2000) showed that such a walk is fast only if the lengths of the links are mixed in the right proportion. If there are too few long ones, we creep. If there are too many, we jump around the goal and do not hit it.

A single walk can end in a dead end, at a point whose neighbours are all farther away although the true nearest point lies elsewhere. So we do not remember one point but the best $ef$ points found so far, for example 40. We always expand the best one that has not been expanded yet, that is, we look at its links. We stop when the best open point is worse than all $ef$ kept ones, because then we do not expect an improvement. This is a **beam search**. With a larger $ef$, more is found and more must be calculated.

### Building HNSW step by step

**HNSW** (Malkov and Yashunin, 2018), short for “hierarchical navigable small world”, is the most used graph. Its long links come from several layers. The bottom layer contains all points. The next one contains about one of $M$ points, the next one of $M^2$, and so on. In a layer with few points, even the nearest neighbours are far away, so its links are long. The search begins at the top, walks to the nearest point there, goes down one layer at the same place, and continues. It is like a motorway, then a main road, and then a street.

A new point is inserted in four steps.

First, draw its highest layer at random. With a random number $u$ between 0 and 1, the layer is $-\ln u/\ln M$, rounded down. Why this formula? The layer is at least 1 if $-\ln u\ge\ln M$, which means $u\le1/M$. This happens with probability $1/M$. It is at least 2 if $u\le1/M^2$, and so on. So we get exactly the shares that we wanted.

Second, walk down from the top to this layer, each time to the nearest point.

Third, in each layer from there to the bottom, find the nearest points with a beam of the width $ef_{\text{build}}$, and choose at most $M$ of them as links. Here comes the important detail. We do not simply take the $M$ nearest. Go through the candidates from near to far, and keep one only if it is *not nearer to an already kept one than to the new point*. If it is nearer to a kept one, we can reach it through that one, and a link of our own would be wasted.

An example: the new point is $(0,0)$, and the candidates are $(1,0)$, $(2,0.2)$ and $(0,1.5)$, sorted by distance as 1, 1.5 and 2.01. The first, $(1,0)$, is kept. The next, $(0,1.5)$, is 1.5 away from us and $\sqrt{1+2.25}=1.80$ from the first. It is kept. The last, $(2,0.2)$, is 2.01 away from us but only 1.02 from the first, so it is dropped. The links now go in different directions. This is what keeps separated groups connected.

Fourth, add the links in the other direction too, from the chosen points to the new one. If a point now has too many links, thin its list by the same rule. The bottom layer allows $2M$ links.

The next program contains a complete HNSW in about 60 lines. `beam` is the search with $ef$ kept points, `choose` is the rule for the links, and `insert` contains the four steps. Try to find each sentence of the description in the code.

```python
# HNSW from nothing: insert and search.
import heapq
import numpy as np
lab = np.random.default_rng(8282)

class HNSW:
    def __init__(self, X, M=8, ef_build=48, seed=0):
        self.X, self.M, self.efb = X, M, ef_build; self.links = []; self.entry = None; self.gone = set(); self.count = 0
        r = np.random.default_rng(seed); self.level = (-np.log(r.random(len(X))) / np.log(M)).astype(int)   # few points reach high levels
        for i in range(len(X)): self.insert(i)

    def dist(self, q, ids): self.count += len(ids); D = self.X[ids] - q; return np.einsum("ij,ij->i", D, D)

    def beam(self, q, starts, ef, layer):                      # keep the ef best points seen; always expand the nearest open one
        seen = set(starts); d = self.dist(q, list(starts)); todo = [(a, i) for a, i in zip(d, starts)]; heapq.heapify(todo)
        best = [(-a, i) for a, i in todo]; heapq.heapify(best)
        while todo:
            a, i = heapq.heappop(todo)
            if len(best) >= ef and a > -best[0][0]: break      # the nearest open point is worse than the worst kept one
            new = [j for j in self.links[layer].get(i, ()) if j not in seen]
            if not new: continue
            seen.update(new)
            for b, j in zip(self.dist(q, new), new):
                if len(best) < ef or b < -best[0][0]:
                    heapq.heappush(todo, (b, j)); heapq.heappush(best, (-b, j))
                    if len(best) > ef: heapq.heappop(best)
        return sorted((-a, i) for a, i in best)

    def choose(self, cand, m):                                 # keep a point only if no kept point is nearer to it than we are
        kept = []
        for d, j in cand:
            if len(kept) == m: break
            if not kept or self.dist(self.X[j], kept).min() > d: kept.append(j)
        return kept

    def insert(self, i):
        top = self.level[i]; start = [self.entry] if self.entry is not None else []
        while len(self.links) <= top: self.links.append({})
        if start:
            for l in range(self.level[self.entry], -1, -1):
                if l > top: start = [self.beam(self.X[i], start, 1, l)[0][1]]; continue
                found = self.beam(self.X[i], start, self.efb, l); m = self.M if l else 2 * self.M
                self.links[l][i] = self.choose(found, self.M); start = [j for _, j in found]
                for j in self.links[l][i]:                     # links go both ways; a full list is thinned out again
                    L = self.links[l][j]; L.append(i)
                    if len(L) > m: ds = self.dist(self.X[j], L); self.links[l][j] = self.choose(sorted(zip(ds, L)), m)
        for l in range(top + 1): self.links[l].setdefault(i, [])
        if self.entry is None or top > self.level[self.entry]: self.entry = i

    def search(self, q, k, ef, layers=True):
        s = [self.entry]
        if layers:
            for l in range(self.level[self.entry], 0, -1): s = [self.beam(q, s, 1, l)[0][1]]
        return [i for _, i in self.beam(q, s, ef, 0) if i not in self.gone][:k]

def nearest_exact(X, Q, k, skip=()):
    D = (Q ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None] - 2 * Q @ X.T
    if len(skip): D[:, list(skip)] = np.inf
    return np.argsort(D, 1)[:, :k]
AH = lab.normal(size=(12, 48)); XH = (lab.normal(size=(4000, 12)) @ AH).astype(np.float32); QH = (lab.normal(size=(100, 12)) @ AH).astype(np.float32)
index = HNSW(XH); TH = nearest_exact(XH, QH, 10); recall = lambda idx, T, **kw: np.mean([len(set(idx.search(q, 10, **kw)) & set(t)) / 10 for q, t in zip(QH, T)])
print("points per layer:", [len(l) for l in index.links])
for ef in (10, 20, 40, 80):
    index.count = 0; r = recall(index, TH, ef=ef); c = index.count / 100; index.count = 0; f = recall(index, TH, ef=ef, layers=False)
    print(f"ef {ef:3d}: recall {r:.3f} with {c:4.0f} distances; bottom layer only: recall {f:.3f} with {index.count / 100:4.0f}")
```

With 4,000 points and $M=8$, the layers have 4,000, 511, 72, 8 and 2 points, each about one eighth of the one below.

| $`ef`$ | Neighbours found | Distances calculated |
|---|---|---|
| 10 | 81.8 % | 152 |
| 20 | 93.4 % | 221 |
| 40 | 98.5 % | 350 |
| 80 | 99.8 % | 567 |

To find 93 percent, we look at 221 of 4,000 points. Look also at the steps between the rows. From 82 to 93 percent costs 45 percent more distances, and from 98.5 to 99.8 costs 62 percent more. The last percents are expensive in every index.

### Parameters and memory

$M$ is the number of links. Common values are 16 to 64. $ef_{\text{build}}$ determines how carefully the graph is made, for example 100 to 500. Both are fixed when the graph is built. $ef$ for the search can be changed for each query. So on a running system, $ef$ is the only quick knob.

How much memory do the links need? The bottom layer has $2M$ links of 4 bytes per point. For $M=16$ this is 128 bytes. The upper layers together hold only $\frac1M+\frac1{M^2}+\dots=\frac1{M-1}$ as many points, 7 percent for $M=16$, and need little. The full vectors must also be in memory, because each step calculates real distances at random places. With 768 numbers of 2 bytes, a vector has 1,536 bytes, so the links are a small part. If the vectors are compressed to 96 bytes, the links are the larger part, and an IVF is often the better choice.

### Are the layers necessary?

In the same program we also searched only in the bottom layer, from the same starting point. The result was the same: 93.4 percent with 218 distances instead of 221. Munyampirwa et al. (2025) report this for 13 larger collections with many dimensions. Their explanation is the hubness from the beginning of the chapter. Some points are neighbours of very many others and are linked to distant regions. So the bottom layer has its own motorways. Without the upper layers, an index needs less memory. In few dimensions, where hubs are rare, the layers help.

### Why greedy search on a graph finds neighbours, and when it cannot

The walk succeeds if from each point some link leads nearer to the goal. Then the graph is called **navigable**. A graph in which each point is linked only to its nearest neighbours is usually *not* navigable. If the data consist of separate groups, all links stay inside the groups. A search that starts in the wrong group never leaves it, however large $ef$ is.

The next program shows this with 4,000 points in 30 separate groups. It builds four graphs. The first links each point to its 16 nearest neighbours. The other three use the rule of the kept links, once with near candidates only, and twice with some distant points among the candidates.

```python
import numpy as np, heapq
# Graph indexes: a k-NN graph versus graphs pruned by the alpha-rule of DiskANN's RobustPrune.
# Candidates for pruning: each node's 48 nearest plus 48 random nodes (standing in for the far nodes that
# DiskANN's construction meets on its search paths). 4,000 points in 30 well-separated clusters
# (dimension 16); greedy beam search (width 32) from node 0.
gi_rng = np.random.default_rng(8204)
gi_N, gi_R = 4_000, 16
cent = 6 * gi_rng.standard_normal((30, 16))
P = cent[gi_rng.integers(0, 30, gi_N + 200)] + gi_rng.standard_normal((gi_N + 200, 16))
P, Q = P[:gi_N], P[gi_N:]
D = np.sqrt(np.maximum((P**2).sum(1)[:, None] - 2 * P @ P.T + (P**2).sum(1)[None], 0))
def gi_prune(p, cand, alpha):
    cand = sorted(set(cand) - {p}, key=lambda c: D[p, c]); out = []
    while cand and len(out) < gi_R:
        s = cand.pop(0); out.append(s)
        cand = [c for c in cand if alpha * D[s, c] > D[p, c]]      # drop c if s already covers it
    return out
def gi_build(alpha, far=True):
    nbr = np.argsort(D, axis=1)[:, 1:49]
    G = [gi_prune(p, list(nbr[p]) + (list(gi_rng.choice(gi_N, 48, replace=False)) if far else []), alpha)
         for p in range(gi_N)]
    for p in range(gi_N):                                            # add reverse edges, re-prune if too many
        for q in list(G[p]):
            if p not in G[q]:
                G[q] = G[q] + [p] if len(G[q]) < gi_R else gi_prune(q, G[q] + [p], alpha)
    return G
def gi_search(G, q, ef=32, k=10):
    dist = lambda i: float(np.linalg.norm(P[i] - q))
    seen = {0}; d0 = dist(0); cand = [(d0, 0)]; best = [(-d0, 0)]; comps = 1; hops = 0
    while cand:
        d, u = heapq.heappop(cand)
        if d > -best[0][0] and len(best) >= ef: break
        hops += 1
        for v in G[u]:
            if v in seen: continue
            seen.add(v); dv = dist(v); comps += 1
            if len(best) < ef or dv < -best[0][0]:
                heapq.heappush(cand, (dv, v)); heapq.heappush(best, (-dv, v))
                if len(best) > ef: heapq.heappop(best)
    return [v for _, v in sorted((-a, b) for a, b in best)][:k], comps, hops
knn = [list(r) for r in np.argsort(D, axis=1)[:, 1:gi_R + 1]]
true10 = np.argsort(np.sqrt(((Q[:, None] - P[None])**2).sum(-1)), axis=1)[:, :10]
gi_graphs = {"k-NN graph (16 nearest)": knn, "pruned, near candidates only": gi_build(1.2, far=False),
             "pruned, alpha = 1.0": gi_build(1.0), "pruned, alpha = 1.2": gi_build(1.2)}
for name, G in gi_graphs.items():
    res = [gi_search(G, Q[i]) for i in range(len(Q))]
    rec = np.mean([np.isin(true10[i], res[i][0]).mean() for i in range(len(Q))])
    deg = np.mean([len(x) for x in G])
    print(f"{name:24s}: mean degree {deg:5.2f}; recall@10 {rec:.3f}; distance computations {np.mean([r[1] for r in res]):6.0f}; "
          f"nodes expanded {np.mean([r[2] for r in res]):5.1f}")
```

| Graph | Neighbours found |
|---|---|
| 16 nearest neighbours | 3.5 % |
| Rule, near candidates only | 3.5 % |
| Rule, also distant candidates | 100 % |

The value of 3.5 percent is about one of 30 groups, the one in which the search starts. The rule alone does not help, because it can only choose from what it is offered. With some distant candidates, the rule keeps a few of them, since no near point covers their direction, and the search finds everything, with *fewer* links than before.

**Vamana**, the graph of DiskANN, uses the rule with a factor $\alpha$. A candidate is dropped only if $\alpha$ times its distance to a kept point is at most its distance to us. Take the kept point $(1,0)$ and the candidate $(1.1,1.0)$. It is $\sqrt{0.01+1}=1.005$ away from the kept one and $\sqrt{1.21+1}=1.487$ from us. With $\alpha=1$ it is dropped, because $1.005\le1.487$. With $\alpha=1.5$ we compare $1.5\cdot1.005=1.51$ with 1.487, and it is kept. So a larger $\alpha$ gives more and longer links. Its use is this: if a candidate was dropped, then some kept point is nearer to it by at least the factor $\alpha$. So each step of a walk towards it shortens the distance by this factor, and the walk is short. In memory, this is hardly noticeable. On a disk, where each step costs a read, it matters.

There is no guarantee for all data. Indyk and Xu (2023) constructed collections in which HNSW and similar graphs must visit a considerable share of all points before they find any of the five nearest. They could prove fast search only for a slowly built version of DiskANN and data with a small intrinsic dimension. So a graph is a very good practical method, and its quality must be measured.

### Graphs on disk

A solid-state disk is about 25 times cheaper per byte than memory, but one read takes about 100 microseconds, a thousand times longer than from memory. An HNSW that lies on a disk would need hundreds of reads one after the other.

**DiskANN** (2019) reduces them with three ideas. Short codes of all vectors stay in memory and tell the way, so that no read is needed just to decide where to go. On the disk, each block contains the full vector of a point *and* its links, so one read brings both. And the search reads the blocks of the best four open points at the same time, because a disk can do many reads in parallel. For 40 expanded points, these are 10 rounds of 100 microseconds, or 1 millisecond. The full vectors that were read on the way are used for the exact order at the end. A billion vectors fit on one machine in this way.

## Choosing an index

| Situation | First choice |
|---|---|
| Up to about 1 million vectors, or a few hundred candidates | Compare with all |
| Up to some 100 million, enough memory, single quick queries | HNSW, with 8-bit numbers |
| Hundreds of millions to billions, little memory | IVF with short codes and re-ranking, or DiskANN |
| Many queries at the same time on accelerators | Compare with all, IVF-PQ, or a graph for GPUs |
| Strong filters | Separate parts, or a scan of the allowed vectors |
| Many small collections that are rarely used | IVF on cheap object storage (below) |
| Constant changes | IVF with divided cells, or a graph with repair |

Three quantities are always exchanged against each other: how much is found, how long it takes, and how much memory is needed. And there is a fourth that is often forgotten, the cost of building and changing. HNSW for a billion vectors can take many hours to build.

How much must be found? This depends on what follows. If a ranking model takes the best 500 and shows 10, then finding 90 percent of the 500 is usually enough, because the missing ones are mostly at the end of the list and would not have been shown. If we look for forbidden pictures, each missed one is a failure. There is a simple test: replace the index by exact search for some users. If the final result does not improve, more recall is not worth its price.

### Tuning by experiment

How does one find the settings? Here is the method with invented numbers. We have 40 million vectors and need a recall of 0.95 at the ten best within 10 milliseconds for 99 percent of the queries.

First we take 2,000 real queries and calculate their true neighbours by comparing with everything. This takes some minutes and is done once per version of the data. Then we build an HNSW with $M=16$ and one with $M=32$ from the same data. For each, we try $ef=20,40,80,160,320$ under the traffic that we expect, and we note recall and the 99th percentile. Suppose that $M=16$ reaches 0.95 at $ef=160$ with 9 milliseconds, and $M=32$ at $ef=80$ with 6 milliseconds. The second needs $16\cdot2\cdot4=128$ more bytes per vector, or 5 GB. If the memory is there, we take it, because 9 of 10 milliseconds leave no reserve.

Then come the hard cases: the same measurement for each language, for queries with strong filters, and with 20 percent of deleted entries that are still in the index. The setting is chosen for these and not for the average. In the end we write down the settings together with the version of the data, because both belong together.

### Queries that look different from the data

Somebody types “red wooden chair” and searches among *pictures*. The model gives texts and pictures vectors in the same space (Chapter 36). But the text vectors usually lie in a region of their own, away from the pictures. For a graph this is unpleasant. Its links were chosen so that one walks well from picture to picture. The true neighbours of a text can be pictures that are far apart from each other, so no short walk connects them. The same index can then find, for example, 99 percent for picture queries and only 80 for text queries.

So test with the kind of queries that will really come. Open more cells or use a larger $ef$ for text queries. Newer graphs are built with a sample of real queries: two pictures that are both near the same query get a link, even if they are far apart from each other.

### Building a very large index

An HNSW is built by one insertion after the other, and each is a search with the width $ef_{\text{build}}$. If one insertion takes 1 millisecond on one processor core, a billion insertions take a million core seconds. On 64 cores that work in parallel without loss, this is $10^6/64/3600=4.3$ hours. In reality it is longer, because memory becomes the limit.

If the data do not fit into memory, they are divided with $k$-means into overlapping parts. Each vector goes into its *two* nearest parts. A graph is built for each part, and then the links that a vector has got in its two graphs are joined. The vectors that belong to two parts connect the graphs like bridges. DiskANN uses this method.

## Filtering

### Four ways

“Similar chairs, but in stock, below 100 euros, and deliverable to Italy.” Almost every real query has such conditions, and interviewers like them because they break the simple solutions. Let $s$ be the share of vectors that fulfil the conditions.

**Search first, filter afterwards** (post-filtering). Take the best $k'$ and remove what is not allowed. On average, $sk'$ remain. For ten results at $s=0.01$, we need at least 1,000 candidates. With $s=0.001$, the best 100 contain 0.1 allowed ones on average. The user sees an empty page, although good results exist.

**Filter first, then compare** (pre-filtering). An ordinary database index gives the list of allowed vectors, and we compare the query with all of them. This is exact. With one million vectors and $s=0.01$, these are 10,000 comparisons, which is nothing. With $s=0.5$ of a billion, it is too much.

**Filter during the search.** An IVF skips forbidden vectors inside the cells. This is simple and robust, and if too few allowed ones are found, it opens more cells. In a graph it is delicate, as we will see.

**Separate parts.** If each query names a customer, each customer gets an index of their own. The filter then costs nothing, and data of different customers never mix.

A good system chooses for each query. It estimates $s$ from statistics. If the allowed set is small, for example below 50,000 vectors, it compares with all of them. If $s$ is large, it searches first and filters afterwards. The choice is made by a **planner**, as in any database. Studies from 2026 of databases with vector functions found that the automatic choice is often wrong: the system uses the approximate index although a complete comparison would be just as fast, and exact.

### When filter and query are related

The calculation with $s$ assumes that the filter has nothing to do with the query. This is often false. Somebody searches for “winter boots” with the filter “colour: red”. Few boots are red, while red dresses are common. So *near the query*, the share of red things is much smaller than $s$, and even a generous $k'$ is not enough. The opposite is helpful: with the filter “category: shoes”, almost all near vectors are allowed.

So measure with real pairs of query and filter. Random filters, as in many benchmarks, look too good.

### Filtering inside a graph: percolation and two-hop expansion

First the numbers for post-filtering, exactly. We said that ten results at $s=0.1$ need 100 candidates *on average*. But then every second query gets fewer than ten. If each candidate is allowed with probability $s$, the number of allowed ones follows a binomial distribution. To have at least 10 with 99 percent certainty, $s=0.1$ needs 183 candidates and not 100, and $s=0.01$ needs 1,874 and not 1,000. So plan almost twice the simple value.

Now the graph. Suppose that we simply do not step on forbidden points. A point with 16 links has on average $16s$ allowed ones. For $s=0.3$ these are 4.8, and the walk goes on. For $s=0.03$ it is 0.5. Most points have no allowed link at all, and the walk ends at once. The allowed points form many small islands.

This change is sudden. Imagine that each point passes a message to its allowed neighbours. If each reaches more than one *new* point on average, the message spreads through everything, like an epidemic. If it is less than one, it dies out. The theory of this threshold is called **percolation**, after water that finds its way through ground coffee or not. For a search, we need clearly more than one, because the walk must not only spread but also find a good way.

**ACORN** (Patel et al., 2024) looks two steps ahead: it jumps over forbidden points to the neighbours of the neighbours. Then there are up to $16\cdot16=256$ candidates, and even with $s=0.03$ about 8 are allowed. The price is more points to check.

The next program uses the good graph from above with random filters.

```python
import numpy as np, heapq
from collections import deque
# Filtered search on the alpha = 1.2 graph. Each node passes the filter with probability s, independently
# of its position. (1) Post-filter: unfiltered beam search, then drop failing nodes. (2) In-graph filter:
# traverse passing nodes only. (3) Two-hop expansion (as in ACORN): from a node, consider passing nodes
# among its neighbours and its neighbours' neighbours. Also: share of passing nodes reachable from the entry
# through passing nodes only.
fs_rng = np.random.default_rng(8205)
G = gi_graphs["pruned, alpha = 1.2"]
def fs_search(q, ok, mode, ef=32, k=10):
    dist = lambda i: float(np.linalg.norm(P[i] - q))
    entry = 0 if mode == "post" else int(np.flatnonzero(ok)[0])
    seen = {entry}; d0 = dist(entry); cand = [(d0, entry)]; best = [(-d0, entry)]; comps = 1
    while cand:
        d, u = heapq.heappop(cand)
        if d > -best[0][0] and len(best) >= ef: break
        nb = G[u] if mode != "two-hop" else list(dict.fromkeys(G[u] + [w for v in G[u] for w in G[v]]))
        for v in nb:
            if v in seen or (mode != "post" and not ok[v]): continue
            seen.add(v); dv = dist(v); comps += 1
            if len(best) < ef or dv < -best[0][0]:
                heapq.heappush(cand, (dv, v)); heapq.heappush(best, (-dv, v))
                if len(best) > ef: heapq.heappop(best)
    res = [v for _, v in sorted((-a, b) for a, b in best)]
    return [v for v in res if ok[v]][:k], comps
for sel in [0.3, 0.1, 0.03]:
    ok = fs_rng.random(gi_N) < sel
    entry = int(np.flatnonzero(ok)[0]); reach = {entry}; dq = deque([entry])
    while dq:
        u = dq.popleft()
        for v in G[u]:
            if ok[v] and v not in reach: reach.add(v); dq.append(v)
    out = []
    for mode in ["post", "in-graph", "two-hop"]:
        rec, comp = [], []
        for i in range(len(Q)):
            dq_ = np.linalg.norm(P - Q[i], axis=1); dq_[~ok] = np.inf
            truth = np.argsort(dq_)[:10]; got, c = fs_search(Q[i], ok, mode)
            rec.append(np.isin(truth, got).mean()); comp.append(c)
        out.append(f"{mode} recall {np.mean(rec):.3f} ({np.mean(comp):.0f} distances)")
    print(f"selectivity {sel:4.2f}: passing nodes reachable through passing nodes {len(reach) / ok.sum():.2f}; " + "; ".join(out))
```

| Share allowed | Filter afterwards (beam of 32) | Only allowed steps | Two steps ahead |
|---|---|---|---|
| 30 % | 84 % found | 73 % | 100 % |
| 10 % | 32 % | 0.4 % | 97 % |
| 3 % | 9 % | 0.9 % | 74 % |

At 30 percent, 97 percent of the allowed points can still be reached from the start. At 10 percent, almost none can, although each point still has 1.6 allowed links on average. Many of these links lead back to points that are already known, so fewer than one *new* point is reached. For this small collection, 3 percent are 120 points, and one should simply compare with all 120.

In a real database, the work of looking up the *filter* can be larger than that of calculating distances. A two-step search checks many thousands of rows for permission, and each may lie on another page of the disk. So keep the filter columns in memory as compact lists of bits, one bit per vector and condition.

### Permission is not a preference

“Only documents that this user may read” looks like any other filter. But a missing red chair is annoying, and a visible salary list is a disaster. So this check must be exact, made for every single result, and based on the *current* rights, not on those from the time when the index was built (Chapter 88). Separate indexes for separate customers are the safest form. Even the *number* of hidden results or a changed waiting time can reveal something, so do not report “3 results hidden”.

## Sharding and replication

If the index does not fit on one machine, it is divided into parts on several machines, called **shards**. The usual way puts each vector on a random shard. A query goes to all shards at the same time, each returns its best, and one machine merges the results.

How many must each shard return? We want the best 100 from 8 shards. To be certain, each must return 100, because by an unlucky chance all of the best could lie on one shard. But how likely is this? Each of the best 100 lies on a certain shard with probability $1/8$. So the number on one shard has the mean $100/8=12.5$ and the standard deviation $\sqrt{100\cdot\frac18\cdot\frac78}=3.3$. If each shard returns 25, almost four standard deviations more than the mean, the probability that some shard should have returned more is about 0.15 percent. So 25 each are almost always enough, and 200 candidates are merged instead of 800.

The query waits for the slowest shard. If each is slow in 1 percent of the cases, then at least one of 8 is slow in $1-0.99^8=7.7$ percent. So dividing an index makes each part quicker and the slow cases more frequent. Send a second request to a copy when the first is late (Chapter 69), or answer without the late shard and note it.

The other way puts whole cells on a shard. Then only some shards are asked. This saves work, but popular regions overload their machine. And if the distribution of queries changes, the vectors must be moved.

Each shard has several copies, called **replicas**, for more queries and for failures. The two are often confused in interviews. More shards make each query do less work per machine, so they help when the data grow or a single query is too slow. More copies allow more queries at the same time, so they help when the traffic grows.

## Freshness and deletion

### Base and delta

A large index is built once per day, because building is expensive. But a chair that arrives now must be found now. So new vectors go into a second, small index, the **delta**. It is so small that a query can be compared with everything in it. A query searches both the large **base** and the delta and merges the results. At night, the delta is worked into a new base, and an empty delta begins.

A *changed* vector is a deletion and an insertion at once. The old version is still in the base, and the new one is in the delta. If both match the query, only the new one may appear. So each item has a version number.

**Deletions** are first only marked, with a **tombstone**. The vector stays in the index, but it is removed from each result. This works at once. Its price appears slowly. If 40 percent of the vectors are marked, a search for ten finds only six living ones on average, and it has done the work for ten. So search for more than you need, and clean up regularly.

### A small vector database

We can now put the pieces together. The next program is a vector database in about 45 lines. It has a base with cells, a delta, deletions, a check of the version of the model, permissions, a filter, and a log from which everything can be restored after a crash.

Three decisions in the code deserve attention. The function `allowed` asks for the *current* state of each item, so a deletion or a changed right works at once, whatever the base still contains. The planner first looks at how many items fulfil the conditions. If there are few, it compares with all of them, and only otherwise it opens cells. And the changes are written to the log *before* anything else happens.

```python
import numpy as np

class VectorStore:
    """A small vector database: a large base in cells, a small delta, deletions, versions, permissions, and a planner for filters."""
    def __init__(self, dim, model): self.dim, self.model, self.rows, self.log = dim, model, {}, []; self.base = self.centres = None; self.delta = set()
    def put(self, key, vector, group, stock, model):
        if model != self.model: raise ValueError(f"vector of model {model}, index of model {self.model}")
        v = np.asarray(vector, float)
        if v.shape != (self.dim,) or not np.isfinite(v).all(): raise ValueError("wrong length or not a number")
        v = v / np.linalg.norm(v); self.log.append(("put", key, v, group, stock)); self.rows[key] = (v, group, stock); self.delta.add(key)
    def delete(self, key): self.log.append(("delete", key)); self.rows.pop(key, None); self.delta.discard(key)
    def build(self, C, rounds=6, seed=0):                                 # work everything into a new base; the delta becomes empty
        keys = np.array(sorted(self.rows)); X = np.stack([self.rows[k][0] for k in keys]); c = X[np.random.default_rng(seed).choice(len(X), C, replace=False)]
        for _ in range(rounds):
            a = (X @ c.T).argmax(1); c = np.stack([X[a == j].sum(0) if (a == j).any() else c[j] for j in range(C)]); c /= np.linalg.norm(c, axis=1, keepdims=True)
        a = (X @ c.T).argmax(1); self.centres, self.base, self.delta = c, [[(k, X[i]) for i, k in zip(np.flatnonzero(a == j), keys[a == j])] for j in range(C)], set()
    def search(self, q, k, user_groups, model, in_stock=False, probes=8, small=2000):
        if model != self.model: raise ValueError("query and index belong to different models")
        q = np.asarray(q, float) / np.linalg.norm(q)
        allowed = lambda key: key in self.rows and self.rows[key][1] in user_groups and (self.rows[key][2] or not in_stock)      # always the CURRENT state
        fits = [key for key in self.rows if allowed(key)]                 # a real system reads this from an ordinary index
        if len(fits) <= small or self.base is None: plan, pool = "all allowed", fits
        else:
            plan, pool = "cells", [key for key in self.delta if allowed(key)]
            for j in np.argsort(-self.centres @ q)[:probes]: pool += [key for key, v in self.base[j] if key not in self.delta and allowed(key)]
        if not pool: return plan, []
        s = np.stack([self.rows[key][0] for key in pool]) @ q; best = np.argsort(-s)[:k]; return plan, [(pool[i], round(float(s[i]), 3)) for i in best]
    @classmethod
    def recover(cls, dim, model, log):                                    # after a crash: play the log again
        new = cls(dim, model)
        for op, key, *rest in log: new.put(key, *rest, model) if op == "put" else new.delete(key)
        return new

r7 = np.random.default_rng(8287); mid = r7.normal(size=(40, 24)) * 2; db = VectorStore(24, "m1")
vec = lambda n: mid[r7.integers(0, 40, n)] + r7.normal(size=(n, 24))
for i, v in enumerate(vec(12_000)): db.put(i, v, "public" if i % 50 else "secret", bool(i % 3), "m1")
db.build(100)
for i, v in enumerate(vec(300)): db.put(12_000 + i, v, "public", True, "m1")  # new items
for i in range(0, 12_000, 7): db.delete(i)                                  # deletions
for i, v in zip(range(1, 12_000, 11), vec(1091)): db.put(i, v, "public", True, "m1")      # changed (or returned) items
def truth(q, k, groups, stock):
    q = q / np.linalg.norm(q); return [key for _, key in sorted(((-float(v @ q), key) for key, (v, g, s) in db.rows.items() if g in groups and (s or not stock)))[:k]]
for name, groups, stock in (("public, in stock", {"public"}, True), ("only the secret group", {"secret"}, False)):
    plans, hits = set(), []
    for q in vec(100):
        plan, found = db.search(q, 10, groups, "m1", stock); plans.add(plan); hits.append(len({k for k, _ in found} & set(truth(q, 10, groups, stock))) / 10)
        assert all(k in db.rows and db.rows[k][1] in groups for k, _ in found)      # nothing deleted, nothing forbidden, in ANY result
    print(f"{name:22s} plan: {plans}, recall {np.mean(hits):.3f}")
again = VectorStore.recover(24, "m1", db.log); assert again.rows.keys() == db.rows.keys(); print("after a crash the log restores", len(again.rows), "items")
```

The test changes many items after the base was built: 300 new ones, 1,700 deleted, 1,100 changed. Then it runs 100 queries for two kinds of users. In the first case the planner uses the cells, and in the second, where only 2 percent of the items are allowed, it compares with all allowed ones. Both find all true neighbours. (The data consist of 40 clear groups, so this is an easy case for the cells. We have seen harder ones.) More important is the assertion inside the loop: not one of the results is deleted or forbidden.

What is missing for a real system? The list of allowed items must come from an ordinary index instead of a loop over everything. The log must lie on several disks. Several users read and write at the same time. And the work of `build` must happen in the background, while the old base continues to answer.

### What deletion does to a graph

In a list, a deleted vector can simply be removed. In a graph, a point is also a bridge for others. If we cut it out, some walks end where they used to go on. How bad is this? We take our HNSW from above, delete 40 percent of its points, and compare three ways with $ef=20$.

```python
# Delete 40% of the points. (a) only mark them, (b) cut them out, (c) cut them out and connect their neighbours.
dead = set(lab.choice(4000, 1600, replace=False).tolist()); live = nearest_exact(XH, QH, 10, dead); base = [dict((i, list(v)) for i, v in l.items()) for l in index.links]
index.gone = dead; print(f"delete 40%, ef 20: marked only, recall {recall(index, live, ef=20):.3f}", end="; ")
bottom = base[0]; alive = [i for i in range(4000) if i not in dead]
def flat(links):                                               # search in the bottom layer from a living point
    index.links = [links]; out = []
    for q, t in zip(QH, live): out.append(len({i for _, i in index.beam(q, [alive[0]], 20, 0)[:10]} & set(t)) / 10)
    return np.mean(out)
cut = {i: [j for j in bottom[i] if j not in dead] for i in alive}; print(f"cut out {flat(cut):.3f}", end="; ")
mend = {}
for i in alive:
    near = set(cut[i])
    for j in bottom[i]:
        if j in dead: near.update(v for v in bottom[j] if v not in dead and v != i)
    near = sorted(near); mend[i] = index.choose(sorted(zip(index.dist(XH[i], near), near)), 16) if near else []
print(f"cut out and mended {flat(mend):.3f}")
```

| Treatment of the deleted points | Living neighbours found |
|---|---|
| (Before the deletion) | 93.4 % |
| Only marked | 90.0 % |
| Cut out | 80.8 % |
| Cut out, and the neighbours connected again | 91.1 % |

If the points are only marked, they still serve as bridges, but the search wastes places of its beam on them. If they are cut out, bridges are missing. In the last row, each point that has lost a neighbour may choose new links among the neighbours of that neighbour, with the same rule as in the construction. The result is the best, and the memory is free again. This **repair** is the idea of FreshDiskANN (2021).

Without repair the damage grows slowly. A study of HNSW with constant replacement found that after 3,000 rounds 3 to 4 percent of the points could no longer be reached from anywhere (2024). A larger $ef$ does not bring them back. So count the unreachable points from time to time: start at the entry, follow all links, and see what is missing.

If something must be deleted for legal reasons, a mark is not enough. The vector must also leave the base, the copies, the caches and the stored versions, and the next build must not bring it back from an old source.

### Practice with a fresh index update

A frequent question tests whether somebody has understood the interplay of base, delta and rights. The base contains A, B and C. Since then, A was deleted, B has got a new vector, and D is new. The user may read B and D. For their query, the scores in the base are A 0.99, B 0.96 and C 0.97. In the delta, the new B has 0.70 and D 0.83.

A naive merge returns A, C and the old B. All three are wrong. A is deleted, the old B is replaced, and C is forbidden. Right is D, then the new B. These are errors of *correctness* and have nothing to do with approximate search.

### Test a compacted index and a rollback against the same answer

After the nightly build, the same query must give the same answer as before, because only the storage has changed and not the content. And if the new base is bad and we go back to the old one, the deletions and rights must *not* go back. The list of deletions and the current rights lie outside the base and are always applied in their newest state.

```python
base = {"A": 0.99, "B": 0.96, "C": 0.97}
delta = {"B": 0.70, "D": 0.83}
deleted, allowed = {"A"}, {"A", "B", "D"}

def eligible_scores(snapshot, updates, hidden, readable):
    merged = snapshot | updates
    return {item: score for item, score in merged.items()
            if item in readable and item not in hidden}

def best_two(scores):
    return sorted(scores, key=lambda item: (-scores[item], item))[:2]

current = eligible_scores(base, delta, deleted, allowed)
assert best_two(current) == ["D", "B"]
compacted = {"B": 0.70, "C": 0.97, "D": 0.83}
assert eligible_scores(compacted, {}, deleted, allowed) == current
older_base = {"A": 1.0, "B": 0.95, "C": 0.98, "retired": 0.92}
assert eligible_scores(older_base, delta, deleted, allowed) == current
assert eligible_scores(base, delta, deleted, {"D"}) == {"D": 0.83}
```

Run such a test with every release. Use cases in which each forbidden entry would win without the check.

### Writing safely

A new vector is first written to a log on several disks. Only then does the service answer “stored”. If the machine fails, the delta is built again from the log. Does the user see their own new document at once? If this is required, the search must wait until the delta has read the log up to this entry, or it searches the newest part of the log directly. Otherwise say honestly that new entries appear within some seconds.

## One query through the whole service

A user of a shop photographs a chair. We follow the request through a service with one billion vectors, IVF with one-bit codes in memory, and full vectors on disk. The times are typical orders of magnitude.

The picture is made small and goes to the model, which returns a vector with 768 numbers, its version and the length 1. This takes 8 milliseconds and is the longest step of all. The service checks that the version fits the index. It reads the filter: in stock, deliverable to Italy, visible for everybody. The statistics say that 30 percent of the items fulfil it. So it will search with the filter inside the cells.

The request goes to four shards at the same time. On each, the vector is rotated and compared with 25,000 centres, and 15 cells are chosen. Their 150,000 codes are read. For each, one bit in a list says whether the item is allowed, and 45,000 remain. Their estimated similarities are calculated, and with the error bound only 90 could still belong to the best 20. The 90 full vectors are read from the disk and compared exactly. The shard returns 20 items with their scores. All this takes 3 milliseconds. The delta with the 200,000 newest items is compared completely at the same time.

The coordinator merges the lists. One chair was deleted a minute ago and is removed by the list of tombstones. One item appears twice, in the old version from the base and in the new one from the delta. The new one stays. Three sellers offer the same chair with the same picture, so their vectors are almost equal. Only one of them is shown, with the note “3 offers”. For the best 100, price and stock are checked again in the main database, because they change every second.

Then a ranking model sorts the 100 by more properties, and the user sees 20 chairs after about 40 milliseconds. A record is written: the version of model and index, the number of opened cells, and the results. One of a thousand such records goes to the audit, which compares it with an exact search at night.

## Encoders, versions, and reindexing

A vector has a meaning only together with the model that made it. The vectors of version 1 and version 2 of a model cannot be compared, even if they have the same length. The search still returns something, and it is nonsense.

So a new model means: calculate all vectors again, build a second index beside the first, keep both up to date, compare the quality, and then switch the model for the queries and the index *at the same moment*. The old pair stays ready for a way back. Each query carries the version of its model, and the index refuses a wrong one.

What does it cost? For 1 billion texts of 200 tokens, and a machine that processes 100,000 tokens per second, this is $2\cdot10^{11}/10^5=2$ million seconds, or 23 days on one machine. With 50 machines it takes 11 hours. Because this is expensive, one often improves only the model for the queries and leaves the stored vectors as they are. Another way trains the new model so that its vectors also fit the old ones (**backward-compatible** training).

Some models are trained so that the first 256 of 1,024 numbers are already a usable vector (**Matryoshka** embeddings, Chapter 34). Then the short part can choose candidates and the full vector can sort them.

### The index as a teacher

A model for vectors learns from pairs: a query, a good item, and some bad ones. If the bad ones are chosen at random, they are too easy. For “light running shoes”, a refrigerator teaches nothing. So one takes the items that the *current* index returns near the top and that are not known as good, **hard negatives**. There is a danger: some of them are good and nobody has marked them. Then the model is punished for being right. So leave out the first few places, or let a stronger model check them. After the training, the index must be built again, and the new index gives new hard examples.

### Vectors are not anonymous

It is tempting to treat vectors as harmless numbers. But a model can be trained to rebuild much of a text from its vector. So a vector of a confidential document needs the same protection as the document: the same rights, encryption, and deletion. This matters when vectors are sent to an outside service.

## Hardware

In vector search, most of the time is spent reading memory and not calculating. Take a query that must read 6.4 MB of codes. With 300 GB per second, this takes 21 microseconds of the whole machine, or at most 47,000 queries per second. So a code of half the size doubles the speed. Only when the codes are very short does the calculation itself become the limit.

**Processors** (CPUs) have much memory and serve single queries quickly. Graphs, with their jumps, suit them. **GPUs** read ten times faster but have less memory. They are best when many queries come together: comparing with everything, IVF-PQ, or building graphs. CAGRA (2023) is a graph made for GPUs. A common mixture builds the graph on a GPU and serves it on CPUs.

### Search on object storage

The cheapest storage is **object storage**, such as S3. Per gigabyte it costs about a hundredth of memory. But one read takes about 100 milliseconds, although many can run at the same time. A graph search with 40 steps one after the other would take 4 seconds. An IVF needs only a few rounds: load the centres, then load all chosen cells at once.

The company turbopuffer has described such a system in detail (2026). It is a good exercise to follow its numbers, because each one shows which part is the bottleneck. Vectors have 1,024 numbers of 2 bytes, which are 2 KB. A cell holds 100 vectors. 100 cells have a common centre, 100 of these again, and so on. So the centres form a tree, and one finds the right cells by going down from the root. A one-bit code of a vector has 128 bytes.

A query opens 500 cells on each level, which are 50,000 vectors. Their codes have $50000\cdot128=6.4$ MB. If the codes lie in memory with 300 GB per second, 47,000 queries per second are possible. The upper levels are so small that they even fit into the cache of the processor. After the codes, less than 1 percent of the vectors are still in question, thanks to the known error of the codes. These 500 full vectors have 1 MB and are read from a local disk with 10 GB per second, so 10,000 queries per second are possible. Without the codes, 100 MB would have to be read from the disk per query, and only 100 queries per second would be possible. In practice they measured about 1,000 to some thousand queries per second, because now the *calculation* is the limit.

If the data are only in object storage, the first query needs three to four rounds, or about 400 milliseconds. After that, the used parts are on the local disk. This fits a product with a million small customers of whom only a few are active.

## Evaluation and operations

### Measuring what is found

**Recall at $k$** is the share of the true $k$ nearest neighbours that the index returns. If six of ten are found, it is 0.6. The truth comes from comparing a sample of real queries with everything.

This says how good the *index* is. It does not say whether the neighbours are useful for the user. The two are often confused, and much time is lost by tuning an index when the vectors are the problem. If the results look bad, first look at the *exact* neighbours. If these are bad too, the model is the problem, and no parameter of the index helps.

Do not look only at the average. An index with an average of 0.95 may find everything for 90 percent of the queries and only half for the others. These others may all come from one country or language. Report the share of queries below 0.8, and report groups separately. Sometimes the missing ones are nearly as close as the found ones. For products this may be harmless, so also compare the distances.

A fair comparison shows a curve: for each setting, recall against queries per second at the same number of threads. A single point can be chosen to please.

### In operation

Every hour, take some queries, compare them with everything in the background, and calculate the recall. It falls slowly when the data change, and nobody notices without this test. Watch in addition the age and size of the delta, the share of tombstones, the sizes of the cells, the unreachable points, the time of each shard, and the distribution of the best scores. If the best score falls suddenly from 0.8 to 0.3, the models of query and index probably do not match.

A new index first answers copies of real queries in the background. Then it gets 1 percent of the users, and then all.

| Observation | First suspicion | Test |
|---|---|---|
| Fewer than ten results | Filter after the search | Share of allowed vectors; exact search with the filter |
| Recall falls over weeks | Data have changed, or many tombstones | Cell sizes; unreachable points |
| Recall bad for one group only | Group is poorly connected or lies in few cells | Recall per group |
| Recall good, results useless | Model or measure | Look at the exact neighbours |
| All scores suddenly low | Two versions mixed | Version of query and index |
| Average fast, 99th percentile slow | One slow shard, or some very large cells | Times per shard; sizes of cells |
| A deleted item appears | Old copy or cache | The test with A, B, C and D |

## Research state, 2023–2026

**Codes with known error.** RaBitQ (2024) and its versions with several bits have replaced PQ in several systems, because the error can be calculated instead of guessed.

**Limits of graphs.** The bad cases of Indyk and Xu (2023) and the finding that the layers of HNSW are often unnecessary (2025) have changed the picture. We still do not have a good theory for real data.

**Filters.** ACORN and its successors walk through allowed points only. Several graphs of 2026 are built for *ranges*, such as “price between 50 and 100” or “from the last week”, and choose their links so that the points of each range stay connected. Studies in real databases (2026) show that the best method depends on the share allowed, on the relation between filter and query, and on the cost of reading rows. A system that chooses reliably does not exist yet.

**Changes.** SPFresh divides cells during operation, and newer versions of DiskANN repair the graph at each deletion. CleanANN (2026) repairs links during the searches themselves, while other queries and changes run at the same time.

**Cheap storage.** Object storage with a tree of centres allows collections with 100 billion vectors.

**Several vectors per document** give better results and need more space. Chapter 34 explains how they are reduced to one.

**Is vector search needed at all?** Agents that search with several keyword queries, one after the other, do without vectors in some tasks, above all in program code. For questions in other words or languages, vectors remain better. Often both are combined.

## Capacity planning

Interviewers like to end with numbers. The task: one billion vectors with 768 numbers, 2,000 queries per second, 99 percent of the answers within 20 milliseconds, and at least 90 percent of the ten nearest found. We compare two designs.

**Everything in memory.** The vectors with 2 bytes per number need 1.54 TB. HNSW with $M=32$ adds 256 bytes per vector, or 0.26 TB. Together 1.8 TB. With 8 bits per number it is 1.02 TB. Machines with 512 GB, of which 400 are used, would be five and three. With two copies, we need ten or six.

**Codes in memory.** One bit per number is 96 bytes. With 8 bytes for the identifier and 8 for two correction values, a vector needs 112 bytes, and all together 112 GB. This fits on one machine. The full vectors lie on its disks, 1.54 TB.

What does a query cost? We take 100,000 cells of 10,000 vectors and open 50. This is an assumption that must be tested. The codes of 500,000 vectors have 56 MB. At 200 GB per second, this takes 0.28 milliseconds of the whole machine, so at most 3,600 queries per second. For the 2,000 that we need, one machine would be at 56 percent. This is too much for steady times, and a failure would stop everything. With three machines, each has a third of the load, about 19 percent, and if one fails, 28.

Then up to 300 full vectors are read from the disk for each query. These are 600,000 reads per second for all, or 200,000 per machine. A good disk can do 500,000 to a million. It works, with two disks per machine for safety.

**Choice.** Three machines with codes and disks instead of six or ten with much more memory. If the time had to be below 2 milliseconds, we would take HNSW in memory.

## Worked design: near-duplicate images and videos

**Task.** “Find copies of images and videos among billions of items, even if they were cut, compressed or marked.” *(Reported: OpenAI, PracHub, 2025. The numbers below are ours.)*

**Clarify.** What happens with a hit? If the upload is blocked, a false alarm is serious. If somebody looks at it, it is less so. We assume 5 billion images, 10 million uploads per day (116 per second, 500 at the peak), and an answer within 200 milliseconds.

**Three levels of similarity.** Identical files are found by a normal hash. Slightly changed ones are found by a **perceptual hash**: make the image very small and grey, and store for each cell whether it is brighter than its neighbour. Two such 64-bit numbers differ in few bits after compression. Cut or turned images need a learned vector, from a model trained to give the same image after changes almost the same vector.

**Index.** A vector has 256 numbers. The one-bit code with corrections and identifier has 48 bytes, so 5 billion need 240 GB. We take four shards of 60 GB, each three times. The full vectors, 512 bytes each, are 2.6 TB on disks. New images go into a delta and are found within seconds, because copies often come in waves.

**The threshold is the heart of the task.** Suppose that the vectors of two *different* images are above the threshold with a probability of only one in a billion. This sounds excellent. But each upload is compared with 5 billion images. So there are 5 false hits per upload on average. A threshold that is good in a test with a million pairs is useless here.

So vectors only choose candidates. The best 50 are checked more precisely: do single points of the two images match, such as corners, in the same geometric arrangement? Suppose that this check passes a false candidate with probability $10^{-5}$. With 50 candidates and 10 million uploads, there are 5,000 false alarms per day. If 2 percent of the uploads are copies and we find 98 percent of them, there are 196,000 true hits. So 97.5 percent of the alarms are right. With $10^{-4}$, it would be only 80 percent.

**Videos.** Take one image per second and look for each. A real copy gives hits in the same video with a constant shift in time: second 10 matches 130, second 11 matches 131. Count hits with the same shift. This is very reliable, because chance does not produce such a line. It also finds a short piece in a long video.

**People who try to escape** mirror the image, add a frame or change the speed. Such changes belong into the training and into the test. Popular templates are the opposite danger: thousands of different jokes on the same picture are not copies. Such centres with very many hits get a stricter check.

**Cost.** For the codes, 12 machines with 128 GB are enough. The vectors must be calculated for 500 images per second at the peak. If one accelerator does 1,000 per second, two are enough, with one as a reserve. The second check with 50 candidates needs $500\cdot50=25{,}000$ comparisons per second at the peak. If one takes 2 milliseconds of a processor core, these are 50 cores. So the whole search is small. The expensive part is the people who look at the appeals.

**Measuring.** Create changed copies of known images and measure how many are found for each kind of change. For false alarms, people check a sample. The two numbers are reported for images, videos and each type of change.

**Appeal.** A blocked person can object, and a person decides. These cases show where the threshold is wrong.

## Implementation laboratory

The programs above appeared where their ideas were explained. This last group works on one common collection of 40,000 vectors in 32 dimensions, so that the methods can be compared directly. The vectors lie in 80 groups, and there are 200 queries with known true neighbours.

### Cells

The first program builds an IVF with 200 cells, with a $k$-means of its own. Opening 1, 2 and 4 cells finds 65.9, 89.5 and 99.8 percent, while 0.7, 1.2 and 2.0 percent of the vectors are read. The steps are large here because the groups are clear. In the example with early stopping, whose data have no groups, 10 of 150 cells were necessary.

```python
import numpy as np
rng = np.random.default_rng(14)

# Synthetic clustered data: 40,000 vectors in 32 dimensions, 200 queries.
N, d, k = 40_000, 32, 10
centers = rng.normal(size=(80, d)) * 3
X = (centers[rng.integers(0, 80, N)] + rng.normal(size=(N, d))).astype(np.float32)
Q = (centers[rng.integers(0, 80, 200)] + rng.normal(size=(200, d))).astype(np.float32)
def exact_topk(Q, X, k):
    dist = (Q ** 2).sum(1)[:, None] - 2 * Q @ X.T + (X ** 2).sum(1)[None]
    return np.argsort(dist, axis=1)[:, :k]
truth = exact_topk(Q, X, k)
def recall(found):
    return np.mean([len(set(f) & set(t)) / k for f, t in zip(found, truth)])

def kmeans(X, C, iters=15):
    cent = X[rng.choice(len(X), C, replace=False)].copy()
    for _ in range(iters):
        assign = np.argmin((X ** 2).sum(1)[:, None] - 2 * X @ cent.T + (cent ** 2).sum(1)[None], axis=1)
        for c in range(C):
            pts = X[assign == c]
            if len(pts): cent[c] = pts.mean(0)
    return cent, assign

# 1. IVF: recall and vectors scanned as a function of nprobe.
C = 200
cent, assign = kmeans(X, C)
lists = [np.where(assign == c)[0] for c in range(C)]
for nprobe in [1, 2, 4, 8, 16]:
    found, scanned = [], 0
    for q in Q:
        cells = np.argsort(((cent - q) ** 2).sum(1))[:nprobe]
        cand = np.concatenate([lists[c] for c in cells]); scanned += len(cand)
        found.append(cand[np.argsort(((X[cand] - q) ** 2).sum(1))[:k]])
    print(f"IVF nprobe={nprobe:2d}: recall@10 {recall(found):.3f}, vectors scanned per query {scanned / len(Q):7.0f} of {N}")
```

### Codes

The second program compresses vectors of 128 bytes to 16, 8 and 4 bytes with product quantization. Look at `pq_search`: the table with the distances of the query pieces is calculated once, and then one addition per piece is enough for each stored vector.

```python
# 2. Product quantization: m sub-vectors x 256 centroids = m bytes per vector; asymmetric distances;
# recall with and without exact re-ranking of the top R candidates.
def train_pq(X, m):
    sub = d // m; books, codes = [], np.empty((len(X), m), np.uint8)
    for j in range(m):
        cb, a = kmeans(X[:, j * sub:(j + 1) * sub], 256, iters=8)
        books.append(cb); codes[:, j] = a
    return books, codes
def pq_search(q, books, codes, m, R):
    sub = d // m
    table = np.stack([((books[j] - q[j * sub:(j + 1) * sub]) ** 2).sum(1) for j in range(m)])   # m x 256
    approx = table[np.arange(m)[None, :], codes].sum(1)
    cand = np.argpartition(approx, R)[:R]
    return cand, approx
for m in [4, 8, 16]:
    books, codes = train_pq(X, m)
    no_rerank, rerank = [], []
    for q in Q:
        cand, approx = pq_search(q, books, codes, m, 100)
        no_rerank.append(cand[np.argsort(approx[cand])[:k]])
        rerank.append(cand[np.argsort(((X[cand] - q) ** 2).sum(1))[:k]])
    print(f"PQ m={m:2d} ({m} bytes vs {d * 4} bytes/vector): recall@10 {recall(no_rerank):.3f}, "
          f"with exact re-ranking of top 100 {recall(rerank):.3f}")
```

| Bytes per vector | Found by the codes alone | After an exact check of the best 100 |
|---|---|---|
| 16 | 69 % | 100 % |
| 8 | 25 % | 81 % |
| 4 | 8 % | 49 % |

If the codes are too short, the true neighbours are not among the 100, and no exact check brings them back. So the length of the code and the number of checked candidates must be chosen together.

### A simple graph

The third program links each vector to its 16 nearest neighbours and to 4 *random* others. The random links do the work of the upper layers of HNSW: they connect the groups. Without them, the search would remain in the group in which it starts, as in our experiment with 30 groups.

```python
# 3. A navigable small-world graph: each node linked to its M nearest neighbours (built exactly here
# for clarity), greedy beam search with width ef from a fixed entry point.
M = 16
sample = 12_000                                   # graph over a subset to keep the build cheap
Xs = X[:sample]
dist2 = lambda a, B: ((B - a) ** 2).sum(1)
neighbours = np.empty((sample, M), int)
for s in range(0, sample, 2000):
    D = (Xs[s:s + 2000] ** 2).sum(1)[:, None] - 2 * Xs[s:s + 2000] @ Xs.T + (Xs ** 2).sum(1)[None]
    neighbours[s:s + 2000] = np.argsort(D, axis=1)[:, 1:M + 1]
long_links = rng.integers(0, sample, (sample, 4))   # a few random long-range links aid navigation
graph = np.hstack([neighbours, long_links])
truth_s = exact_topk(Q, Xs, k)
def beam_search(q, ef, entry=0):
    visited = {entry}; cand = [(float(dist2(q, Xs[[entry]])[0]), entry)]; best = list(cand); evals = 1
    while cand:
        cand.sort(); dcur, cur = cand.pop(0)
        if len(best) >= ef and dcur > sorted(best)[ef - 1][0]: break
        nb = [v for v in graph[cur] if v not in visited]; visited.update(nb); evals += len(nb)
        for dv, v in zip(dist2(q, Xs[nb]), nb):
            cand.append((float(dv), v)); best.append((float(dv), v))
        best = sorted(best)[:max(ef, k)]
    return [v for _, v in sorted(best)[:k]], evals
for ef in [10, 20, 50, 100]:
    res = [beam_search(q, ef) for q in Q]
    rec = np.mean([len(set(f) & set(t)) / k for (f, _), t in zip(res, truth_s)])
    print(f"graph ef={ef:3d}: recall@10 {rec:.3f}, distance evaluations {np.mean([e for _, e in res]):6.0f} of {sample}")
```

### A filter after the search

The fourth program shows why small customers complain. Each of 1,000 customers owns 0.1 percent of the vectors, and we want the ten nearest among the customer's own. Among the best 1,000 of all vectors there is on average only one of theirs. If we compare directly with the about 40 vectors of the customer, all ten are found with a fraction of the work.

```python
# 4. Post-filtering fails for selective filters: each vector belongs to one of T tenants;
# retrieve k' by similarity, then keep the query tenant's items.
T = 1000
tenant = rng.integers(0, T, N)
for over_fetch in [10, 100, 1000]:
    full = np.argsort((X ** 2).sum(1)[None] - 2 * Q[:50] @ X.T, axis=1)[:, :over_fetch]
    q_tenant = rng.integers(0, T, 50)
    returned = [np.sum(tenant[row] == t) for row, t in zip(full, q_tenant)]
    print(f"post-filter with k'={over_fetch:4d}: mean results returned {np.mean(returned):5.2f} of {k} wanted")
# Pre-filtering (search only the tenant's ~40 vectors exactly) always returns min(k, tenant size).
print("pre-filter: mean results returned", np.mean([min(k, np.sum(tenant == t)) for t in rng.integers(0, T, 50)]))
```

## Interview questions with model answers

**“When is exact search the right choice?”** Up to about a million vectors, for the last few hundred candidates, for sets that a filter has already made small, and always for measuring an index.

**“How do you choose between HNSW and IVF-PQ?”** HNSW if everything fits into memory and single queries must be very fast. IVF with short codes if memory is the limit, or if vectors change often. I measure both at the same recall on real queries.

**“How do you add new items to an ANN index every minute?”** They go into a small second index that is searched too. Deleted items are marked at once. In the background, both are worked into the large index.

**“Why do filters break ANN search?”** If we search first, most candidates may be forbidden, and too few remain. If a graph search steps only on allowed points, the allowed points form islands and the search gets stuck. For strong filters, I compare with all allowed vectors.

**“What happens when you upgrade the embedding model?”** Old and new vectors cannot be compared. I calculate all again, build a second index, and switch the query model and the index together.

**“How do you know the index is still working?”** I regularly compare a sample of real queries with exact search, for each important group. In addition I watch tombstones, cell sizes, unreachable points and the best scores.

**“What is the difference between** $ef_{\text{build}}$ **and** $ef_{\text{search}}$**?”** The first is the care with which links are chosen when the graph is built. Changing it means building again. The second is the width of each search and can be changed for each query.

**“Offline recall is good, but users complain about bad results. What do you check?”** Recall compares with the exact neighbours of the *same vectors*. If these are bad, the model is wrong for this task, or the measure, or the versions do not match. I look at some exact results by eye. Then I check whether the test queries resemble the real ones, and whether filters remove the good results.

**“Is a library such as Faiss a vector database?”** No. It is an index in memory. A database adds storage, changes, deletion, filters, rights, copies and recovery after a failure.

## Hard interview questions with worked answers

**Q1 (capacity). “Design ANN serving for 5 billion 256-dimensional item embeddings, 20,000 QPS, p99 10 ms, recall@100 above 0.9.”** Full vectors with 2 bytes per number need 2.56 TB. With codes of 32 bytes plus 8 for the identifier, it is 200 GB. I divide this into 8 random shards of 25 GB. Each query goes to all 8, so each shard sees 20,000 queries per second. If a query reads 0.1 percent of a shard, these are 25 MB, and 20,000 of them are 500 GB per second. This is more than one machine reads, so each shard needs about 4 copies, together 32 machines. This number depends on the share that must be read, so I would measure it first. For the best 100, each shard returns about 30. I sort 500 candidates by vectors with 8 bits per number. For the time of 10 milliseconds, a second request goes to a copy after 5.

**Q2 (recall drift). “Recall of the IVF index, measured by audits, fell from 0.95 to 0.85 over two months without any code change. Why?”** The data have changed and the centres have not. New items lie far from all centres and are spread over a few cells, whose borders cut through dense regions. I compare the sizes of the cells and the recall of old and new items. I also check the share of tombstones and whether the *queries* have changed. As a quick help, I open more cells. The repair is new centres from recent data, or dividing the large cells. Later, the measured recall and not the calendar triggers this.

**Q3 (filters). “An enterprise search product stores all tenants' documents in one HNSW index and post-filters by tenant. Small tenants complain of missing results. Fix it.”** A tenant with 0.01 percent of the documents has 0.01 allowed ones among the best 100. No useful larger number of candidates helps. Since each query names one tenant, I separate the data by tenant. For a small tenant with some ten thousand documents, I compare with all. Large ones get their own graph. This also prevents documents from crossing between tenants. The rights of single users inside the tenant are checked for each result.

**Q4 (encoder migration). “You must move a billion-item index to a new encoder without downtime.”** First I test on a sample whether the new model is better for the users. Then new items are written with both models. In the background, all old items are calculated again, which takes about 2 million machine seconds in our example. I build the new index, compare it with exact search, and send it copies of real queries. Then a small part of the users gets the new pair of query model and index, region after region. The old pair stays for two weeks. Caches of query vectors must contain the version in their key.

**Q5 (graph recall). “Our HNSW index has 0.99 recall on a benchmark but 0.6 on queries from a new market whose embeddings form their own cluster. Why, and what do you do?”** The new vectors are linked mainly with each other. From the entry point, few ways lead there. The benchmark contains only old queries and cannot see this. I count the links into the new group and search once with a starting point inside it. If the recall is then good, the cause is confirmed. As a quick help, each market gets its own entry point or its own small index. Then I build again with more care and with distant candidates, so that some long links survive.

**Q6 (re-ranking budget). “We compress vectors from 1,024 bytes to 32 with PQ, and recall at 10 falls from 0.98 to 0.71. How many candidates must we re-rank to recover it?”** I measure it: for real queries, at which place in the order of the codes do the true ten neighbours stand? If 98 percent of them are among the first 80, then 80 is the answer. Theory says why this works: far vectors have large errors but do not compete. What counts is the error near the tenth place. In our laboratory, 50 candidates were enough. If thousands were necessary, I would use longer codes, because each full vector costs a read.

**Q7 (images). “Find near-duplicate images and videos among billions.”** *(Reported: OpenAI, PracHub, 2025.)* The worked design of this chapter answers it. The main points: a hash for identical files, a perceptual hash and a vector for changed ones, codes in memory and full vectors on disk, and a second, geometric check. The reason for this check is a calculation: with 5 billion images, even one error in a billion comparisons gives five false hits per upload. For videos, hits must lie on a line in time.

**Q8 (map). “Show the best places in the visible part of a map while the user moves it. 95 percent of the answers within 150 ms.”** *(Reported: Snapchat, PracHub, 2025.)* First I ask whether a vector index is needed at all. The visible part is a strong filter. In a city, it contains perhaps some thousand places. So a spatial index comes first: the earth is divided into cells, each cell again into four, and each place is stored under its cells. I load the places of the visible cells and score them all exactly, by quality, distance, opening hours and the similarity with the user’s vector. For a view of a whole country, there would be millions. Then each large cell has a list of its best 100 places, calculated in advance, and I mix these lists. Results of cells are cached. A closed place must vanish within 30 seconds, so this information is not in the cache but is applied at the end. Vector search helps only for free text such as “quiet café for working”, together with the spatial filter.

**Q9 (budget). “800 million vectors, 200 GB of memory. Which index, and how do you win recall back?”** *(Listed as an interview topic.)* There are 250 bytes per vector. With 768 numbers, even one byte per number does not fit, and HNSW links alone take 128 to 256 bytes. So I use codes. One bit per number is 96 bytes. With identifier and corrections it is 112, or 90 GB together. The rest is for centres, the delta and a reserve. The full vectors lie on a disk, 1.2 TB. I win recall back by opening more cells and by checking all candidates exactly that could still belong to the result. The price is reads from the disk.

**Q10 (better recall). “You have recall 0.90 and need 0.97. The embedding model stays. What do you change, and what does it cost?”** *(Listed as an interview topic.)* First I find out *where* neighbours are lost. I search once with exact distances and once with a very wide search. If the wide search finds them, I increase $ef$ or the number of cells. In our HNSW, going from 93 to 98.5 percent costs 58 percent more distances. If even a wide search does not find them, the codes lose them, so I check more candidates exactly or use longer codes. If both do not help, the graph is badly connected, and I build it again with more links, which costs memory. And I look at groups: perhaps one group has 0.5 and all others 0.98.

**Q11 (vector database). “Design a vector database for many customers. Vectors are added, changed and deleted all the time, and each query has filters.”** *(Listed as an interview topic.)* I start with the promises and not with the index: a deleted or forbidden vector never appears, a stored one is not lost, and a new one is found within some seconds. A write goes to a log on several disks and then into a small delta that is searched completely. In the background, the delta is worked into the base. Deletions and rights are checked at the end against the current state, so an old base can never show too much. For the filters, a planner estimates the allowed share: few allowed vectors are compared directly, otherwise the filter works inside the cells. Small customers get a collection of their own, which is only loaded when they are active, and large ones are divided into shards. Then I calculate memory and reads per second for the numbers of the interviewer. At the end I describe the tests: the example with a deleted, a changed and a forbidden item, and an hourly comparison with exact search for each large customer.

**Q12 (stream). “Write a program that returns the** $`k`$ **nearest vectors from a stream. What are time and memory?”** *(Listed as an interview topic.)* I keep a heap with the $k$ best, whose first entry is the worst of them. Each new distance is compared with it. The memory is $k$ entries. The time is the calculation of the $N$ distances, plus $\log k$ for each replacement. Replacements become rare: if the order of the stream is random, the $i$-th vector is among the best $k$ of the first $i$ with probability $k/i$, so there are about $k\ln(N/k)$ replacements after the first $k$. For $k=10$ and a million vectors, these are about 115. So almost all the time goes into the distances, and I calculate them in blocks.

## Exercises

**Exercise 82.1.** An IVF index has $N=10^8$ vectors and $C=10^4$ balanced cells. How many vectors are scanned with $n_{\text{probe}}=20$, and what fraction of exact-search work is that, including centroid comparisons?

*Solution.* A cell has 10,000 vectors, so 20 cells have 200,000. With the 10,000 centres, these are 210,000 comparisons, or 0.21 percent of 100 million.

**Exercise 82.2.** A 1,024-dimensional float32 vector is compressed with PQ using $m=128$ sub-vectors and 256 centroids each. What is the compression ratio, and how large is the distance table per query?

*Solution.* The vector has 4,096 bytes and the code 128, so the ratio is 32. The table has $128\cdot256=32{,}768$ entries, or 131 KB with 4 bytes each. The catalogues need $256\cdot4096$ bytes, about 1 MB, once for the whole index. Identifiers and, if needed, the full vectors come on top.

**Exercise 82.3.** A filter passes 0.5% of items. How many candidates must a post-filtering search retrieve to return 20 results on average?

*Solution.* $20/0.005=4{,}000$ on average. Then it is too few in about half of the cases. For 99 percent certainty, about 6,300 are needed. It is better to compare with all allowed vectors.

**Exercise 82.4.** Show that for unit vectors, ranking by Euclidean distance and by inner product are equivalent.

*Solution.* $\Vert q-x\Vert^2=1+1-2q\cdot x$. If $q\cdot x$ grows, the distance becomes smaller. So both orders are the same.

**Exercise 82.5.** An HNSW index uses $M=32$ with 4-byte neighbour identifiers. Estimate the link memory per vector at the bottom layer and for $10^8$ vectors.

*Solution.* The bottom layer allows 64 links of 4 bytes, so 256 bytes per vector and 25.6 GB together. The upper layers have only $1/31$ as many points with half as many links, about 0.4 GB.

**Exercise 82.6.** An IVF index has 4 cells holding 70%, 10%, 10% and 10% of the vectors, and queries follow the data. By what factor does the cost of probing one cell exceed that of a balanced index?

*Solution.* $4\cdot(0.49+0.01+0.01+0.01)=2.08$.

**Exercise 82.7.** A graph index has degree 32 and a filter passes 2% of items at random. What is the expected number of passing neighbours per node, with and without two-hop expansion, and what does that suggest?

*Solution.* $32\cdot0.02=0.64$. This is less than one, so a search on allowed points only gets stuck. In two steps there are up to $32\cdot32=1024$ points, of which about 20 are allowed. This is enough, but 1,024 rights must be checked for each point. If the allowed 2 percent are only some ten thousand vectors, compare with all of them.

### More practice, from easy to hard

All questions, numbers and solutions below are ours. The label “interview topic” marks subjects that public interview reports or guides name.

**Exercise 82.8 (easy).** Let $q=(2,1)$, $a=(1,3)$ and $b=(3,0)$. Which vector is nearer by inner product, by distance and by cosine?

*Solution.* The inner products are 5 and 6, so $b$. The squared distances are $1+4=5$ and $1+1=2$, so $b$. The cosines are $5/(2.236\cdot3.162)=0.707$ and $6/(2.236\cdot3)=0.894$, so $b$ again. Here all agree.

**Exercise 82.9 (easy).** How much memory do 50 million vectors with 384 numbers need with 4 bytes, 1 byte and 1 bit per number?

*Solution.* 76.8 GB, 19.2 GB and 2.4 GB.

**Exercise 82.10 (easy).** The true ten neighbours are A to J. An index returns A, B, C, D, E, F, G, K, L and M. What is the recall? Must the user notice the loss?

*Solution.* 7 of 10, so 0.7. If K, L and M are almost as near as H, I and J, nobody notices. Compare the distances too.

**Exercise 82.11 (easy).** You have 300,000 vectors with 512 numbers of 4 bytes. Is an index needed?

*Solution.* These are 0.61 GB. At 50 GB per second, one comparison with everything takes 12 milliseconds. For some queries per second this is fine, and it is exact. An index is only needed for much more traffic.

**Exercise 82.12 (easy).** After a change of the model, all best scores are around 0.05 instead of 0.8. What happened?

*Solution.* Probably the queries are calculated with the new model and the index contains vectors of the old one. The versions must be compared before each search.

**Exercise 82.13 (medium).** Two catalogues: $(0,0),(2,2)$ for the first piece and $(1,0),(0,3)$ for the second. Encode $x=(1.8,2.1,0.2,2.5)$. Calculate the approximate and the exact squared distance to $q=(2,1,0,2)$.

*Solution.* The nearest entries are $(2,2)$ and $(0,3)$. The approximate distance is $(0+1)+(0+1)=2$. The exact one is $0.04+1.21+0.04+0.25=1.54$.

**Exercise 82.14 (medium).** Calculate the best number of cells for 10 million vectors and $n_{\text{probe}}=10$ by the simple formula, and the number of comparisons. Compare with 1,000 and 100,000 cells.

*Solution.* $C=\sqrt{10^8}=10{,}000$, and there are $10000+10000=20{,}000$ comparisons. With 1,000 cells: $1000+100000=101{,}000$. With 100,000 cells: $100000+1000=101{,}000$. The curve is symmetric in this sense. In practice, many small cells also need a larger $n_{\text{probe}}$.

**Exercise 82.15 (medium).** Use the rule for links. The new point is $(0,0)$ and the candidates are $(1,0)$, $(0,-1.2)$, $(1.5,0.5)$ and $(-2,0)$. Which are kept?

*Solution.* $(1,0)$ is kept. $(0,-1.2)$ is 1.2 away from us and 1.56 from the first, so it is kept. $(1.5,0.5)$ is 1.58 from us and 0.71 from the first, so it is dropped. $(-2,0)$ is 2 from us, 3 from the first and 2.33 from the second, so it is kept. The three links go right, down and left.

**Exercise 82.16 (medium).** In an HNSW with $M=16$, how many of 10 million points are expected in layers 1, 2 and 3 or higher? With which probability has a point the highest layer 0?

*Solution.* $10^7/16=625{,}000$ in layer 1 or higher, 39,063 in layer 2 or higher, and 2,441 in layer 3 or higher. A point stays only in the bottom layer with probability $15/16=94$ percent.

**Exercise 82.17 (medium).** The one-bit code of a vector with 1,024 numbers has the cosine 0.80 with the vector. The estimated cosine to a query is 0.62. In which range does the true one lie, with three standard deviations? The tenth best vector is known to have at least 0.70. Must this one be checked?

*Solution.* The standard deviation is at most $0.75\cdot\sqrt{1-0.62^2}/\sqrt{1023}=0.75\cdot0.785/31.98=0.0184$. The range is 0.565 to 0.675. This is below 0.70, so no check is needed.

**Exercise 82.18 (medium).** A filter allows 5 percent. How many candidates must be taken so that at least one of them is allowed with 99 percent probability? Which assumption is made?

*Solution.* $0.95^{k}\le0.01$ gives $k\ge\ln0.01/\ln0.95=89.8$, so 90. We assume that the filter is independent of the query. If allowed vectors are rare near the query, many more are needed.

**Exercise 82.19 (medium).** A query opens 40 cells of 5,000 vectors with codes of 64 bytes. How many queries per second can a machine with 200 GB per second answer at most? What changes with 32-byte codes?

*Solution.* $40\cdot5000\cdot64=12.8$ MB, so 15,600 per second. With 32 bytes it is twice as many, if the calculation keeps up. But the codes are less precise, so more full vectors must be read.

**Exercise 82.20 (medium).** An index has 30 percent tombstones. A search with $ef=50$ should return ten. How many living ones are among the 50 on average? What happens with 90 percent tombstones?

*Solution.* 35, which is enough. With 90 percent only 5 remain, so fewer than ten results come back, and the search has wasted most of its work. Long before this, the index should be repaired or built again.

**Exercise 82.21 (medium).** Two vectors have an angle of 45 degrees. With 8 random cuts per table and 10 tables, what is the probability that they share a box at least once?

*Solution.* One bit agrees with probability $1-45/180=0.75$. A whole box: $0.75^8=0.100$. At least once in ten: $1-0.9^{10}=0.65$.

**Exercise 82.22 (medium).** Audits on 1,000 queries with ten neighbours each show 9,300 found. Estimate the recall and its uncertainty. Why is the simple formula for 10,000 yes-or-no values too optimistic?

*Solution.* 0.93. The simple standard error is $\sqrt{0.93\cdot0.07/10000}=0.0026$. But the ten neighbours of one query are found or missed together, for example when a cell is not opened. So calculate the recall for each query and use the spread of these 1,000 values. If it is 0.15, the standard error is 0.0047.

**Exercise 82.23 (hard).** Show that a graph in which each point is linked with its $k$ nearest neighbours can consist of separate parts. Give an example with $k=2$ on a line. What is the smallest repair?

*Solution.* Points at 0, 1, 2 and at 100, 101, 102. The two nearest of each lie in its own group, so no link connects the groups. A search that starts at 0 for the query 101 ends at 2. One link between the groups, in both directions, is enough for this example. The rule with kept links creates it if a far candidate is offered: 100 is nearer to 2 than to any kept neighbour of 2.

**Exercise 82.24 (hard).** You compare each of $n$ new images with $N$ old ones. The probability of a false match per pair is $f$, a share $p$ of the new ones are copies, and each copy is found with probability $h$. Give the share of right alarms. For $N=10^9$, $p=0.01$ and $h=0.95$, how small must $f$ be so that 90 percent of the alarms are right?

*Solution.* Right alarms are $nph$ and false ones about $nNf$. The share is $ph/(ph+Nf)$. We need $Nf\le ph/9=0.00106$, so $f\le1.06\cdot10^{-12}$. No single threshold on a vector reaches this reliably. So a second, independent check is necessary.

**Exercise 82.25 (hard).** Shards: the best 50 are wanted from 10 random shards. Each returns its best 10. Calculate the probability that one certain shard holds more than 10 of the best 50, and estimate it for at least one of the ten.

*Solution.* The number in one shard is binomial with $n=50$ and probability 0.1, with mean 5 and standard deviation 2.1. More than 10 has the probability 0.0094. For ten shards, it is at most ten times as much, about 9 percent. In these cases only one or two results of 50 are lost. With 15 per shard, the probability is below 0.0003 for all together.

**Exercise 82.26 (hard).** Why is an inner product with vectors of different lengths dangerous for a graph index? Use an example, and name two remedies.

*Solution.* A very long vector has a large product with almost every query that has a positive angle to it. Take $(10,0)$ among vectors of length 1. For the query $(0.6,0.8)$, its product is 6, while the perfect direction gives only 1. So long vectors appear in all results, and the graph leads all walks to them. If the length has no meaning, scale all to length 1. If it has a meaning, such as popularity, add the additional number that turns the product into a distance, and build the graph with this distance.

**Exercise 82.27 (hard, interview topic).** One million customers have 1,000 vectors each on average, and one has 50 million. On a day, 2 percent of the customers are active. Design the storage.

*Solution.* Together there are about 1.05 billion vectors. Keeping all in memory wastes money, because 98 percent are not used. Store each customer separately in object storage. For a customer with 1,000 vectors of 2 KB, load the 2 MB at the first query, keep them on a local disk or in memory, and compare with everything. The first query takes about 200 milliseconds and the next ones less than one. The large customer has 100 GB and needs a real index with cells and codes, on fixed machines. Distribute customers over the machines by hash and move the busiest by hand. New vectors are first written to a log in the object storage, so that nothing is lost, and searched exactly until they are sorted in.

**Exercise 82.28 (hard, programming, interview topic).** Write a search for the $k$ nearest of a stream of vectors with little memory. What are time and memory? Which special cases do you test?

*Solution.* Keep a heap with the $k$ best so far, with the *worst* on top. For each new vector, calculate the distance. If the heap has fewer than $k$, insert it. Otherwise, if the distance is smaller than the top, replace the top. The time is $O(Nd+N\log k)$ and the memory $O(kd)$. For speed, calculate the distances for blocks of vectors with one matrix product. Tests: fewer vectors than $k$, $k=0$, equal distances (order by the identifier so that the result is always the same), a vector of zeros with the cosine, and a comparison with full sorting on random data.

**Exercise 82.29 (hard).** An agent asks for “papers that contradict this claim” with a vector search. The results all support the claim. Explain this and repair it.

*Solution.* A statement and its opposite use the same words and topics, so their vectors are near each other. The nearest ones are about the same subject, and nearness does not say on which side they stand. Take the nearest 200 and let a second model read claim and paper together and decide “supports, contradicts, neither”. Also let the agent write what a contradicting result would look like, and search with this text. A better index does not help, because the exact neighbours are the wrong ones.

**Exercise 82.30 (hard, design).** The team wants to replace exact search on a GPU (30 million vectors with 768 numbers of 2 bytes) by HNSW on CPUs “because approximate search is faster”. Which numbers do you ask for?

*Solution.* The vectors have 46 GB and fit on one GPU. At 2,000 GB per second, one pass takes 23 milliseconds, and a pass can serve many queries together, for example 100. This is about 4,000 queries per second, exact, with changes visible at once. So I ask: how many queries per second are there really, how long may one take, how often do vectors change, and how many filters are used? With 50 queries per second and a limit of 5 milliseconds, HNSW is better, because the pass is too slow. With 3,000 per second and a limit of 100, the GPU is good. I would also compare the prices per month and what a failure of the single GPU means.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
# The small hand calculations of this chapter.
import math
import numpy as np
from scipy.stats import binom
near = lambda x, y, tol=6e-3: np.allclose(x, y, atol=tol, rtol=0)
v = lambda *a: np.array(a, float); d2 = lambda a, b: float(((a - b) ** 2).sum()); L = lambda a, b: math.sqrt(d2(a, b)); cos = lambda a, b: a @ b / math.sqrt((a @ a) * (b @ b)); s = math.sqrt
q, a, b = v(1, 1), v(3, 0), v(1, 1); assert [q @ a, q @ b, d2(q, a), d2(q, b)] == [3, 2, 5, 0] and near([cos(q, a), cos(q, b)], [.707, 1])
assert near([d2(v(1, 1, 0), v(3, 0, 0)), d2(v(1, 1, 0), v(1, 1, s(7)))], [5, 7])
q, a, b = v(2, 1), v(1, 3), v(3, 0); assert [q @ a, q @ b, d2(q, a), d2(q, b)] == [5, 6, 5, 2] and near([cos(q, a), cos(q, b)], [.707, .894])
assert near([1e6 * 768 * 2 / 1e9, 1.536 / 100 * 1000, 1e9 * 768 * 2 / 1e11, s(32), s(8 * 1024), s(8 * 1024) / 2048], [1.536, 15.4, 15.4, 5.66, 90.5, .044], .05)
lsh = lambda t, k, n: 1 - (1 - (1 - t / 180) ** k) ** n; assert near([lsh(30, 10, 1), lsh(30, 10, 20), lsh(90, 10, 20), lsh(45, 8, 1), lsh(45, 8, 10)], [.16, .97, .02, .10, .65])
cost = lambda N, C, p: C + p * N / C; assert near([s(2e9), cost(1e8, s(2e9), 20), cost(1e8, 1e4, 20)], [44721, 89443, 210000], 1) and [cost(1e7, c, 10) for c in (1e4, 1e3, 1e5)] == [20000, 101000, 101000]
imb = lambda p: len(p) * sum(x * x for x in p); assert near([imb([.9, .1]), 1000 / 2 * imb([.9, .1]), imb([.7, .1, .1, .1])], [1.64, 820, 2.08])
# Product codes.
def pq(x, q, books):
    out = 0
    for k, B in enumerate(books):
        x_, q_ = x[2 * k:2 * k + 2], q[2 * k:2 * k + 2]; out += d2(q_, min((v(*c) for c in B), key=lambda c: d2(c, x_)))
    return out, d2(x, q)
assert near(pq(v(1.1, .2, 3.9, 2.2), v(1, 1, 3, 2), [[(1, 0), (0, 1)], [(4, 2), (0, 0)]]), [2, 1.5]) and near(pq(v(1.8, 2.1, .2, 2.5), v(2, 1, 0, 2), [[(0, 0), (2, 2)], [(1, 0), (0, 3)]]), [2, 1.54])
assert near([v(.1, 0) @ v(1, .2), v(0, .1) @ v(1, .2), 2 / 255], [.1, .02, .0078]) and near([.75 / s(255), .75 / s(1023)], [.047, .0234], 6e-4)
sd = .75 * s(1 - .62 ** 2) / s(1023); assert near([sd, .62 - 3 * sd, .62 + 3 * sd], [.0184, .565, .675], 6e-4) and near(s(1 - .64) / .8, .75)
# Graphs.
def steps(goal, hops, x=0):
    n = 0
    while x != goal: x = min((x + h for h in hops), key=lambda y: abs(y - goal)); n += 1
    return n
assert [steps(57, (1, -1)), steps(57, (1, -1, 10, -10))] == [57, 9]
def links(cand, alpha=1.0):
    kept = []
    for c in sorted(cand, key=lambda c: L(v(0, 0), v(*c))):
        if all(alpha * L(v(*c), v(*k)) > L(v(0, 0), v(*c)) for k in kept): kept.append(c)
    return kept
assert links([(1, 0), (2, .2), (0, 1.5)]) == [(1, 0), (0, 1.5)] and links([(1, 0), (0, -1.2), (1.5, .5), (-2, 0)]) == [(1, 0), (0, -1.2), (-2, 0)]
assert links([(1, 0), (1.1, 1)]) == [(1, 0)] and links([(1, 0), (1.1, 1)], 1.5) == [(1, 0), (1.1, 1)] and near([L(v(1, 0), v(1.1, 1)), L(v(0, 0), v(1.1, 1))], [1.005, 1.487])
assert near([1e7 / 16, 1e7 / 256, 1e7 / 4096], [625000, 39062.5, 2441.4], .1) and 2 * 16 * 4 == 128 and near([1e8 * 256 / 1e9, 1e8 / 31 * 128 / 1e9], [25.6, .41])
# Filters, shards, storage.
need = lambda p, k: next(n for n in range(k, 20000) if binom.sf(k - 1, n, p) >= .99); assert [need(.1, 10), need(.01, 10), need(.05, 1)] == [183, 1874, 90] and 6200 < need(.005, 20) < 6400
assert near([16 * .3, 16 * .03, 256 * .03, 32 * .02, 1024 * .02], [4.8, .48, 7.68, .64, 20.48]) and near([s(100 * 7 / 64), 8 * binom.sf(25, 100, 1 / 8), 1 - .99 ** 8], [3.31, .0015, .077], 6e-4 * 10) and near(8 * binom.sf(25, 100, 1 / 8), .0015, 1e-4)
assert near([binom.sf(10, 50, .1), 10 * binom.sf(10, 50, .1)], [.0094, .094], 6e-4) and 10 * binom.sf(15, 50, .1) < 3e-4
assert near([5e4 * 128 / 1e6, 300e9 / 6.4e6, 500 * 2048 / 1e6, 10e9 / (5e4 * 2048), 2e11 / 1e5 / 86400, 2e6 / 50 / 3600], [6.4, 46875, 1.02, 97.7, 23.1, 11.1], .06)
assert near([112, 5e5 * 112 / 1e6, 5.6e7 / 200e9 * 1e3, 200e9 / 5.6e7, 2000 * 300], [112, 56, .28, 3571, 6e5], 1) and near([1.536 + .256, 5e9 * 48 / 1e9, 5e9 * 512 / 1e12], [1.79, 240, 2.56])
good = 1e7 * .02 * .98; assert near([good, 1e7 * 50 * 1e-5, good / (good + 5000), good / (good + 50000)], [196000, 5000, .975, .797]) and near(1e7 / 86400, 116, .5) and near(.01 * .95 / 9, .00106, 1e-5)
assert near([5e9 * 40 / 1e9, 25e9 * .001 / 1e6, 2e4 * 25e6 / 1e9, 200e9 / 8e8, 8e8 * 112 / 1e9, 8e8 * 1536 / 1e12], [200, 25, 500, 250, 89.6, 1.23]) and near(350 / 221, 1.58)
assert near([5e7 * 384 * 4 / 1e9, 5e7 * 384 / 8 / 1e9, 3e5 * 2048 / 1e9, .6144 / 50 * 1e3, 200e9 / 12.8e6, 3e7 * 1536 / 1e9, 46.08 / 2000 * 1e3], [76.8, 2.4, .614, 12.3, 15625, 46.08, 23.04], .02)
assert near([s(.93 * .07 / 1e4), .15 / s(1000)], [.0026, .0047], 1e-4) and near(v(10, 0) @ v(.6, .8), 6)
assert near([4e7 * 128 / 1e9, 1e6 / 64 / 3600, 150000 * .3, 500 * 50 * .002], [5.12, 4.34, 45000, 50])
# Geometry of the one-bit code, the split of its error, probabilities of shards and boxes, and the rule for links.
assert near([math.sqrt(2 / math.pi), .6 / .8, 1 - (1 - .5 ** 10) ** 20, (1 - .16) ** 20, 1 / 15], [.798, .75, .02, .03, .067]) and near([math.sqrt(100 / 8 * 7 / 8), 1.64 * 500], [3.31, 820])
assert near([math.hypot(1, 1.5), math.hypot(2, .2), math.hypot(1, .2), math.hypot(.1, 1), math.hypot(1.1, 1)], [1.803, 2.01, 1.02, 1.005, 1.487]) and near([.1 * 1 + 0, .1 * .2], [.1, .02])
x0, r0, q0 = np.array([1.1, .2, 3.9, 2.2]), np.array([-.1, -.2, .1, -.2]), np.array([1, 1, 3, 2.]); assert near(((q0 - x0 - r0) ** 2).sum(), ((q0 - x0) ** 2).sum() + 2 * (x0 - q0) @ r0 + (r0 ** 2).sum()) and near(((q0 - x0 - r0) ** 2).sum(), 2)
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### Approximate nearest-neighbor recall

**Fundamentals.** The exact nearest-neighbor set has ten identifiers. An approximate search returns six of them in its top ten. What is recall at ten?

**Follow-up.** A new index configuration raises average recall but doubles p99 latency. Give a comparison that lets a designer choose an operating point.

### Worked solutions

**Fundamentals.** It is $6/10=0.6$. The ten exact neighbours are the reference, and it does not matter in which order the six appear.

**Follow-up.** For the same queries on the same machine, measure several settings of each configuration: recall, queries per second, median and 99th percentile under the expected load, memory, and time to build. Draw recall against the 99th percentile. If one curve lies above the other everywhere, the choice is clear. If they cross, the required time decides. Look separately at hard groups such as queries with strong filters.

## Further reading

Hervé Jégou, Matthijs Douze and Cordelia Schmid, "Product quantization for nearest neighbor search" (IEEE TPAMI 2011). Yury Malkov and Dmitry Yashunin, "Efficient and robust approximate nearest neighbor search using hierarchical navigable small world graphs" (IEEE TPAMI 2018). Suhas Jayaram Subramanya et al., "DiskANN: fast accurate billion-point nearest neighbor search on a single node" (NeurIPS 2019). Ruiqi Guo et al., "Accelerating large-scale inference with anisotropic vector quantization" (ScaNN, ICML 2020). Jeff Johnson, Matthijs Douze and Hervé Jégou, "Billion-scale similarity search with GPUs" (FAISS, 2017), and Matthijs Douze et al., "The Faiss library" (2024). Anshumali Shrivastava and Ping Li, "Asymmetric LSH for sublinear time maximum inner product search" (NeurIPS 2014), introduces the MIPS-to-L2 transformation. Liana Patel et al., "ACORN: performant and predicate-agnostic search over vector embeddings and structured data" (SIGMOD 2024), addresses filtered search. The ANN-Benchmarks project compares implementations. Chapter 34 introduces the retrieval models whose embeddings these indexes serve. Kevin Beyer et al., "When is 'nearest neighbor' meaningful?" (ICDT 1999); Alexandr Andoni and Piotr Indyk, "Near-optimal hashing algorithms for approximate nearest neighbor in high dimensions" (CACM 2008); Jon Kleinberg, "The small-world phenomenon: an algorithmic perspective" (STOC 2000); Piotr Indyk and Haike Xu, "Worst-case performance of popular approximate nearest neighbor search implementations" (NeurIPS 2023); Jianyang Gao and Cheng Long, "RaBitQ" (SIGMOD 2024); Liana Patel et al., "ACORN" (SIGMOD 2024); Hiroyuki Ootomo et al., "CAGRA" (2023).

**Primary course material (Appendix E).** [D09: Vector search: HNSW and the Faiss library](source:D09).

*Added in December 2026.* Read as full pages or detailed summaries: turbopuffer, [ANN v3](https://turbopuffer.com/blog/ann-v3) (2026) and its [architecture](https://turbopuffer.com/docs/architecture); two studies of filtered search in databases, [Filtered approximate nearest neighbor search in vector databases](https://arxiv.org/abs/2602.11443) and [An in-depth study of filter-agnostic vector search on a PostgreSQL database system](https://arxiv.org/abs/2603.23710) (both 2026). Read as abstracts and search extracts: Munyampirwa, Lakshman and Coleman, [Down with the hierarchy: the “H” in HNSW stands for “hubs”](https://arxiv.org/abs/2412.01940) (2025 version); [Enhancing HNSW index for real-time updates](https://arxiv.org/abs/2407.07871) (2024); Singh et al., [FreshDiskANN](https://arxiv.org/abs/2105.09613) (2021); Xu et al., [In-place updates of a graph index](https://arxiv.org/abs/2502.13826) (2025); Elastic, [RaBitQ binary quantization 101](https://www.elastic.co/search-labs/blog/rabitq-explainer-101). [CleanANN](https://jshun.csail.mit.edu/CleanANN.pdf) (2026); [RNSG](https://arxiv.org/abs/2603.12913) (2026), a graph for ranges. SPFresh is described here as in the turbopuffer pages. The questions marked as reported come from PracHub: [near-duplicate detection](https://prachub.com/interview-questions/design-an-image-video-near-duplicate-detection-system) (OpenAI) and [places on a map](https://prachub.com/interview-questions/design-real-time-top-k-poi-retrieval-on-maps) (Snapchat). Their origin was not verified, and the wording here is ours. The questions listed as interview topics follow a [guide by techinterview.org](https://www.techinterview.org/post/3233476175/vector-database-interview-hnsw-ivf-recall/) that names no companies.

