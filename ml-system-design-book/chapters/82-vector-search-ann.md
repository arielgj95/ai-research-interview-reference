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

In the same program we also searched only in the bottom layer, from the same starting point. The result was the same: 93.4 percent with 218 distances instead of 221. Munyampirwa et al. (2025) report this for 13 larger collections with many dimensions. Their explanation is the hubness from the beginning of the chapter. Some points are neighbours of very many others and are linked to distant regions. So the bottom layer has its own motorways. Without the upper layers, an index needs less memory. In few dimensions, where hubs are rare, the layers help. The authors draw the border at about 32.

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

A solid-state disk is about 25 times cheaper per byte than memory (we will see prices in the section on hardware), but one read takes about 100 microseconds, a thousand times longer than from memory. An HNSW that lies on a disk would need hundreds of reads one after the other.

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

So test with the kind of queries that will really come. Open more cells or use a larger $ef$ for text queries. Newer graphs, such as OOD-DiskANN (2022) and RoarGraph (2024), are built with a sample of real queries: two pictures that are both near the same query get a link, even if they are far apart from each other. The authors of the first report that text queries on an index of pictures can need ten times longer or more than picture queries for the same recall.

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

A good system chooses for each query. It estimates $s$ from statistics. If the allowed set is small, for example below 50,000 vectors, it compares with all of them. If $s$ is large, it searches first and filters afterwards. The choice is made by a **planner**, as in any database. The choice is difficult. A study from 2026 found that the planner of pgvector, the vector extension of the database PostgreSQL, often takes the approximate index although a complete comparison would be just as fast, and exact.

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

A seller adds a chair, and our service answers “stored”. One second later the machine loses its power. The delta was in memory, so the chair is gone, although we have promised the opposite. How can we keep the promise without rebuilding a large index at every write?

We write the *change* to a disk before anything else. The file in which the changes stand one after the other is called a **write-ahead log**. Appending a line at its end is quick, whereas the index itself would have to be changed in many places. The order of the steps is what matters. First the line is written to the logs of several machines. Then the service answers “stored”. Then the delta is updated. If a machine fails after the first step, the line is still there, and the delta can be calculated again by reading the log from the beginning.

Three details are often asked. What if the power fails in the *middle* of a line? Then half a line stands at the end of the file, and reading it as a change would be a mistake. So each line begins with a number that is calculated from its content, a check number. When reading, we calculate it again. If it does not fit, the line was not finished, and nobody has been told “stored” for it, so it may be ignored.

What if the answer “stored” gets lost on the way? Then the seller’s program sends the same change again. This must not create a second chair. If the change says “chair 17 *has* this vector” and not “add a chair”, applying it twice gives the same state as applying it once. Such an operation is called **idempotent**.

And does the log grow forever? No. From time to time, for example when a new base is built, the complete state is saved together with the place in the log up to which it is valid. After a failure, we load this state and apply only the lines behind this place. This also bounds the time of the recovery. With 100 new vectors per second and one saved state per day, up to $100\cdot86400=8.64$ million lines must be read. If one machine applies 50,000 per second, this takes almost three minutes, and with a state saved every hour about seven seconds.

The next program contains such a log. The test is stricter than what one usually does: it lets the machine die after *every* possible number of bytes and checks that exactly the completely written changes come back.

```python
import json, zlib
# A log that survives a crash in the middle of a write. Each line: check number, a space, the change itself.
def line(change): body = json.dumps(change); return f"{zlib.crc32(body.encode()):08x} {body}\n".encode()
def replay(data, rows=(), done=0):
    """Apply all complete lines after position `done`. Stop at the first damaged one."""
    rows = dict(rows)
    for raw in data[done:].splitlines(keepends=True):
        body = raw[9:-1]
        if not raw.endswith(b"\n") or raw[:8] != f"{zlib.crc32(body):08x}".encode(): break
        c = json.loads(body); done += len(raw)
        if c["op"] == "put": rows[c["key"]] = c["vector"]
        else: rows.pop(c["key"], None)
    return rows, done
changes = [{"op": "put", "key": "A", "vector": [1, 0]}, {"op": "put", "key": "B", "vector": [0, 1]}, {"op": "put", "key": "A", "vector": [3, 4]}, {"op": "delete", "key": "B"}]
log, ends, states = b"", [0], [{}]
for c in changes: log += line(c); ends.append(len(log)); states.append(replay(log)[0])
for died in range(len(log) + 1):                                             # the machine dies after ANY number of bytes
    safe = sum(e <= died for e in ends[1:]); assert replay(log[:died])[0] == states[safe]       # exactly the changes that were completely written
saved, place = replay(log[:ends[2]]); assert replay(log, saved, place)[0] == states[-1] == {"A": [3, 4]}   # a saved state plus the rest of the log
again, _ = replay(log + line(changes[2])); assert again == states[-1]       # the same change delivered twice does no harm
broken = bytearray(log); broken[ends[1] + 20] ^= 1; assert replay(bytes(broken))[0] == states[1]               # one wrong bit in the second line: stop before it
print(f"{len(log) + 1} possible moments of a crash tested; state at the end {states[-1]}")
```

All 198 moments of a crash give the right state, a single wrong bit in the second line is noticed, and the same change delivered twice does no harm. Look at the last tests in the program: they are the three details from above.

**Does a user see their own change at once?** Suppose that the write goes to one machine and the next search to another one, which has read the log only up to line 500, while our chair stands in line 507. The search does not find it, and the user believes that the upload has failed. There are two honest solutions. The answer to the write contains the number 507, the next search sends it along, and the machine waits until it has read the log so far. Or we say on the page that new entries appear within some seconds. The same question exists for every copy of a database, and it is called “read your own writes”.

## One query through the whole service

So far we have looked at the parts separately. Now a user of a shop photographs a chair, and we follow this one request through a service with one billion vectors of 768 numbers. It uses IVF with one-bit codes in memory and keeps the full vectors on disks. The vectors are divided at random over four shards, so each shard has 250 million of them, in 25,000 cells of 10,000. All times and speeds in this section are assumptions of a typical size.

**From the picture to the vector.** The picture is made small and goes to the model, which returns 768 numbers. They are scaled to length 1, and the vector carries the version of the model. This takes about 8 milliseconds and is one of the longest steps. The service compares the version with that of the index, because a wrong version would give nonsense without any error message.

**The plan.** The request contains the conditions “in stock” and “deliverable to Italy”. The statistics say that 30 percent of the items fulfil them. This is far too many for comparing with all of them, and enough for a search inside the cells. So the planner chooses the filter during the search.

**On one shard.** The vector is turned by the same rotation as the stored ones. It is compared with the 25,000 centres. If the centres are also stored as one-bit codes of 96 bytes, these are 2.4 MB. The nearest 15 cells contain $15\cdot10{,}000=150{,}000$ vectors, whose codes with their additional numbers have $150{,}000\cdot112=16.8$ MB. One processor core that reads 10 GB per second needs $19.2/10{,}000$ seconds, or 1.9 milliseconds, for both. While reading, it looks up one bit per vector that says whether the item is allowed, and 45,000 remain.

**How many results does the shard need?** The ranking model at the end wants 100 candidates. From the section on shards we know the calculation. The number of the best 100 on one of four shards has the mean 25 and the standard deviation $\sqrt{100\cdot\frac14\cdot\frac34}=4.3$. With 40 per shard, some shard has more than 40 of them only in about 0.13 percent of the requests. So each returns 40.

**The exact check.** Thanks to the known error of the codes, we need to look only at the vectors that could still belong to these 40. Suppose that these are 240. Their full vectors, 1,536 bytes each, are read from the disk. The disk serves 32 reads at the same time and needs 0.1 milliseconds for such a round, so 240 vectors take 8 rounds or 0.8 milliseconds. Together with the 1.9 from above, the shard answers after almost 3 milliseconds.

**The new items.** The delta contains 200,000 items, which is 50,000 per shard. Their codes have 5.6 MB and are compared completely in about half a millisecond, at the same time as the cells.

**Putting the lists together.** One machine, the coordinator, receives $4\cdot40=160$ results from the bases and those from the deltas. Now the rules of the last section are applied. One chair was deleted a minute ago, and the list of deletions removes it. One chair appears twice, with its old vector from the base and with its new one from the delta, and only the new one stays. Three sellers offer the same chair with the same picture, so their vectors are almost equal. Showing all three would waste two places, so only one is shown, with the note “3 offers”. Price and stock of the remaining best 100 are read from the main database, because they change every second and the index is always a little late.

**The last order.** A ranking model sorts the 100 by more properties than the picture: price, reviews, time of delivery. The user sees 20 chairs. At the end, a record is written with the versions of model and index, the number of opened cells, and the results. One of a thousand such records goes to the audit, which compares it at night with an exact search.

How long does all this take? Adding the typical times is easy. But for the slow requests, one must be careful, and here a small simulation helps. It draws a time for each step 200,000 times. In addition, 1 percent of the answers of a shard are disturbed by 5 to 40 milliseconds, for example because the machine is cleaning up its memory.

```python
import numpy as np
r11 = np.random.default_rng(8212); n11 = 200_000
# Times in milliseconds. (median, spread of the logarithm). 1 percent of the shard answers meet a disturbance of 5 to 40 ms.
draw = lambda median, spread, size=n11: median * np.exp(spread * r11.normal(size=size))
def shard(size): return draw(3, 0.25, size) + (r11.random(size) < 0.01) * r11.uniform(5, 40, size)
fixed = {"network and preparation": draw(6, 0.2), "model for the picture": draw(8, 0.15), "price and stock": draw(6, 0.3), "ranking model": draw(12, 0.15), "answer to the phone": draw(5, 0.2)}
first, second = shard((n11, 4)), shard((n11, 4)); limit = np.quantile(first, 0.95)
twice = np.minimum(first, np.where(first > limit, limit + second, np.inf))      # after the 95th percentile, ask a copy too and take the earlier answer
p = lambda x: f"median {np.median(x):5.1f}, 99th percentile {np.quantile(x, .99):5.1f}"
for name, x in fixed.items(): print(f"{name:26s} {p(x)}")
print(f"{'one shard':26s} {p(first[:, 0])}"); print(f"{'slowest of four shards':26s} {p(first.max(1))}"); print(f"{'the same, second request':26s} {p(twice.max(1))}; second requests {np.mean(first > limit):.0%}")
rest = sum(fixed.values()); print(f"{'whole request':26s} {p(rest + first.max(1))}"); print(f"{'the same, second request':26s} {p(rest + twice.max(1))}")
print(f"sum of the six single 99th percentiles, without the second request: {sum(np.quantile(x, .99) for x in fixed.values()) + np.quantile(first.max(1), .99):.1f}")
```

| Part | Typical (median) | 99th percentile |
|---|---|---|
| Network and preparation | 6.0 ms | 9.6 ms |
| Model for the picture | 8.0 ms | 11.3 ms |
| One shard | 3.0 ms | 9.1 ms |
| Slowest of four shards | 3.9 ms | 34.6 ms |
| Price and stock | 6.0 ms | 12.0 ms |
| Ranking model | 12.0 ms | 17.0 ms |
| Answer to the phone | 5.0 ms | 8.0 ms |
| Whole request | 41.7 ms | 72.2 ms |
| Whole request, late shards asked twice | 41.6 ms | 50.8 ms |

Three things are worth seeing. First, the shards look harmless in the first column and are the main cause of the slow requests in the second. The disturbance concerns only 1 percent of the answers of a shard, but a request waits for four shards, so $1-0.99^4=3.9$ percent of the requests meet it. Second, a copy that is asked when a shard is late helps much: the shards receive only 5 percent more requests, and the 99th percentile falls from 72 to 51 milliseconds. Third, the 99th percentiles must not be added. Their sum would be 92.5 milliseconds, but the true value is 72, because it hardly ever happens that all parts are slow in the same request.

## Encoders, versions, and reindexing

### Why two models cannot share an index

A vector has a meaning only together with the model that made it. Take the smallest example. Model 1 gives the word “chair” the vector $(1,0)$ and “lamp” the vector $(0,1)$. Model 2 has learned exactly the same relations, but its axes point elsewhere: “chair” is $(0,1)$ and “lamp” is $(-1,0)$. Both are equally good. Inside each model, chair and lamp have the inner product 0, and each word is nearest to itself. Now somebody searches for “chair” with model 2 in an index that was filled by model 1. The query is $(0,1)$, and the nearest stored vector is the *lamp*.

Why should the axes be different? Because nothing in the training fixes them. The loss contains only inner products between vectors, and these do not change if all vectors are rotated together. So each training ends with its own rotation, chosen by the random start. This holds even if the same data and the same program are used twice, and also if the two models have the same number of dimensions. The search returns ten results as always, and they are nonsense.

### The change to a new model

So a new model means that all stored vectors must be calculated again. With one billion items, this takes days, and during these days items are added, changed and deleted. The order of the steps makes sure that nothing is lost.

First, a sample decides whether the new model is worth it. Some thousand queries with known good answers are tested on some million items with both models, each with *exact* search, so that the index does not disturb the comparison.

Second, from now on every new or changed item is calculated with *both* models and written to both places. This must begin before the next step. Otherwise an item that changes during the days of the calculation would be missing in the new index or stand there with its old content.

Third, all old items are calculated with the new model in the background. This is called a **backfill**. It meets items that were changed in the meantime. So each write carries the version of the item, and a write with an older version never replaces a newer one.

Fourth, the new index is built, and its recall is compared with an exact search. It receives copies of real queries, whose results nobody sees. In this way we learn its speed under real traffic and warm up its caches.

Fifth, 1 percent of the users get the new pair, then 10, then all. *Pair* means that the model for the queries and the index are always switched together, in the same setting and not in two. Each query carries the version of its model, and the index refuses a wrong one.

Sixth, the old pair stays ready for some weeks. As long as both are written, going back takes a minute.

What does it cost? Let one billion texts have 200 tokens each, and let one machine process 100,000 tokens per second. These are $2\cdot10^{11}/10^5=2$ million seconds, or 23 days. With 50 machines, it takes 11 hours. During the change, there are two indexes, so we also need twice the storage.

### Can one avoid calculating everything again?

**Turning the queries.** If two models differed only by a rotation, we could turn each query of the new model back into the space of the old one and keep the old index. In reality they differ by more, but a rotation may still be a good beginning. How do we find it? Take some items for which we have both vectors, and put them into the rows of two matrices, $A$ for the new model and $B$ for the old one. We look for the rotation $W$ for which the turned rows $AW$ are as near as possible to $B$.

Multiply the squared difference out. The sum of the squared entries of a matrix $M$ is the trace of $M^\top M$, where the trace is the sum of the numbers on the diagonal:

```math
\Vert AW-B\Vert^2=\Vert AW\Vert^2+\Vert B\Vert^2-2\thinspace\mathrm{tr}(W^\top A^\top B).
```

A rotation does not change lengths, so $\Vert AW\Vert=\Vert A\Vert$. The first two terms are therefore fixed, and we must make the last trace as large as possible. Write the matrix $A^\top B$ with its singular value decomposition as $USV^\top$ (Chapter 2). $U$ and $V$ are rotations (possibly with a reflection), and $S$ is diagonal with numbers $s_i\ge0$. The order of the factors in a trace may be shifted in a circle, so

```math
\mathrm{tr}(W^\top USV^\top)=\mathrm{tr}(V^\top W^\top U\thinspace S)=\sum_i R_{ii}\thinspace s_i ,\qquad R=V^\top W^\top U.
```

$R$ is a product of rotations and so a rotation itself. Its columns have length 1, so no number in it is larger than 1. The sum is therefore at most $\sum_is_i$, and it reaches this value if $R$ is the identity. This means $V^\top W^\top U=I$, or $W=UV^\top$. This is the solution of the **orthogonal Procrustes problem**, named after a robber in a Greek myth who made his guests fit his bed.

In our small example, the rows of $A$ are $(0,1)$ and $(-1,0)$, and those of $B$ are $(1,0)$ and $(0,1)$. The query $(0,1)$ must become $(1,0)$, and $(-1,0)$ must become $(0,1)$. The matrix with the rows $(0,-1)$ and $(1,0)$ does this, and the formula gives exactly this matrix.

The next program compares the possibilities. Two models see the same 20,000 things. Each has its own axes and its own small errors, and the new one is more precise. A query is a slightly changed description of one of the things, and we count how often this thing is among the ten best.

```python
import numpy as np
r12 = np.random.default_rng(8213); n12, d12 = 20_000, 64
# The same 20,000 things seen by two models. Each model has its own axes; the new one also describes things a little more precisely.
things = r12.normal(size=(n12, 24)); wanted = r12.choice(n12, 500, replace=False); asked = things[wanted] + 0.35 * r12.normal(size=(500, 24))
def model(noise): W = r12.normal(size=(24, d12)); return lambda Z: (lambda x: x / np.linalg.norm(x, axis=1, keepdims=True))(np.tanh(0.4 * Z @ W / 24 ** .5 * 2) + noise * r12.normal(size=(len(Z), d12)))
old_m, new_m = model(0.25), model(0.10); O, N12 = old_m(things), new_m(things); qo, qn = old_m(asked), new_m(asked)
found = lambda Q, X: np.mean([(X @ q > X[w] @ q).sum() < 10 for q, w in zip(Q, wanted)])         # is the wanted thing among the best ten?
print(f"query old, index old {found(qo, O):.3f}; query new, index new {found(qn, N12):.3f}; query new, index old {found(qn, O):.3f}")
def turn(A, B): U, _, Vt = np.linalg.svd(A.T @ B); return U @ Vt                                # the rotation that brings A nearest to B
for pairs in (50, 200, 2000):
    s = r12.choice(n12, pairs, replace=False); T = turn(N12[s], O[s]); print(f"new query turned with {pairs:4d} pairs, index old: {found(qn @ T, O):.3f}")
half = r12.random(n12) < 0.5; mixed = np.where(half[:, None], N12, O); print(f"half of the index already new, query new: {found(qn, mixed):.3f}")
```

| Query calculated by | Index filled by | Right thing among the best 10 |
|---|---|---|
| Old model | Old model | 99.6 % |
| New model | New model | 100 % |
| New model | Old model | 0.0 % |
| New model | Half old, half new | 52.2 % |
| New model, turned with 50 pairs | Old model | 95.0 % |
| New model, turned with 200 pairs | Old model | 99.4 % |

The third row is the mistake that is made most often in practice, and nothing in the system reports an error. The fourth row is what happens if a backfill writes into the *running* index: during the change, every search mixes two languages. The last rows show that a rotation, learned from only 200 pairs, repairs almost everything here. Two real models differ by more than a rotation and some noise, so expect less. Drift-Adapter (2025) reports 95 to 99 percent of the recall of a complete recalculation for such a layer between the queries and the old index, if the two models are related. For two very different models, a rotation kept only 59 percent of the recall in the same paper, and a small network in its place 72. Notice what is lost in any case: the stored vectors do not become better. The repair wins time, and the backfill can then run slowly in the background.

**Training a compatible model.** One can also demand compatibility during the training. An additional loss asks that the vectors of the new model also work with a fixed part of the *old* model, so that new queries fit old items directly. Shen et al. (2020) do this for faces, with the fixed classifier of the old model, and call it **backward-compatible training**. The new model is then a little less free, and the gain can be smaller.

**Changing only one side.** A model for texts often has two parts, one for the queries and one for the documents. If only the part for the queries is trained further while the stored vectors stay as they are, no index has to be built. This is a cheap way for small improvements.

### Vectors that can be cut

Some models are trained so that the first numbers of the vector already form a usable vector. For this, the loss is calculated several times, with the first 64, 128, 256 and so on numbers, and all of these losses are added. The model is thus forced to put the most important information first. Such **Matryoshka** embeddings are named after the Russian dolls that contain smaller ones (Chapter 34).

This allows a search in two steps. One billion vectors with 1,024 numbers of 2 bytes need 2.05 TB. Their first 256 numbers need only 0.51 TB and can stay in memory. They choose some hundred candidates, and the complete vectors of these are read from a disk and sort them.

Two mistakes are common. After cutting, the vector no longer has length 1. The vector $(0.6,0,0.8)$ cut after two numbers is $(0.6,0)$ with length 0.6, so it must be scaled again, otherwise vectors whose beginning happens to be long win. And a vector of an *ordinary* model must not be cut, because its information is spread over all numbers.

### Loading documents: batches, stable names, repeated deliveries

Before a vector can be searched, it must be calculated and stored, and here most of the practical errors happen. The task is also asked as a small programming exercise: write the functions that turn documents into stored vectors and search them with a filter. *(Reported in outline: Nike, PracHub, 2026.)* Five questions decide whether the solution is usable.

*What is the name of a piece?* A long document is cut into pieces, and each gets a vector. If each run invents new names, a repeated run stores everything twice. So the name is calculated from the document and the place, for example “manual/3”.

*What happens if the document becomes shorter?* Then the last pieces of the old version must be deleted. Without this, the search still finds sentences that no longer exist.

*What if messages arrive in the wrong order?* If version 3 is stored and version 2 arrives later, it must be ignored. So the version is stored and compared.

*What does a small change cost?* Calculating vectors is the expensive part. We store a check number of each text, and only pieces whose text has changed are calculated again. The calculation is done in batches, because a model processes 32 texts almost as quickly as one.

*What if the model does not answer?* Then we wait and try again, each time twice as long, plus a random part so that not all programs return at the same moment. And nothing may be changed in the index before *all* vectors of the document are there.

The model in the program is only a stand-in that counts words, and it fails in 30 percent of the calls on purpose.

```python
import zlib
import numpy as np
class Timeout(Exception): pass
def encode(texts, fail=lambda: False, dim=256):                              # stands for the model: words are thrown into 256 boxes
    if fail(): raise Timeout
    out = np.zeros((len(texts), dim))
    for row, text in zip(out, texts):
        for word in text.lower().split(): row[zlib.crc32(word.encode()) % dim] += 1
    return out / np.linalg.norm(out, axis=1, keepdims=True)
class Documents:
    def __init__(self, fail): self.rows, self.version, self.fail, self.calls, self.encoded = {}, {}, fail, 0, 0
    def encode_batches(self, texts, batch=4, tries=6):
        parts = []
        for a in range(0, len(texts), batch):
            for t in range(tries):
                self.calls += 1
                try: parts.append(encode(texts[a:a + batch], self.fail)); self.encoded += len(texts[a:a + batch]); break
                except Timeout:                                              # a real program waits 0.1, 0.2, 0.4, ... seconds plus a random part
                    if t == tries - 1: raise
        return np.concatenate(parts) if parts else np.zeros((0, 256))
    def store(self, doc, version, pieces, **data):
        if version <= self.version.get(doc, -1): return "old or repeated, ignored"
        new = {f"{doc}/{i}": (zlib.crc32(p.encode()), p) for i, p in enumerate(pieces)}
        fresh = [k for k in new if k not in self.rows or self.rows[k]["check"] != new[k][0]]    # only changed pieces cost a calculation
        vectors = self.encode_batches([new[k][1] for k in fresh])            # may fail: until here nothing was changed
        for k, v in zip(fresh, vectors): self.rows[k] = {"check": new[k][0], "text": new[k][1], "vector": v}
        for k in [k for k in self.rows if k.split("/")[0] == doc and k not in new]: del self.rows[k]      # the document became shorter
        for k in new: self.rows[k].update(data)
        self.version[doc] = version; return f"{len(fresh)} of {len(new)} pieces calculated"
    def search(self, text, k, **wanted):
        fits = [key for key, r in self.rows.items() if all(r.get(a) == b for a, b in wanted.items())]
        if not fits or k < 1: return []
        s = np.stack([self.rows[key]["vector"] for key in fits]) @ encode([text])[0]
        return [(fits[i], round(float(s[i]), 2)) for i in np.lexsort((fits, -s))[:k]]                # equal scores: ordered by name
r9 = np.random.default_rng(8209); D9 = Documents(lambda: r9.random() < 0.3)
manual = ["the chair has four legs", "clean the seat with water", "the oak table needs oil", "returns within thirty days", "send the parcel back free"]
print(D9.store("manual", 1, manual, country="IT")); print(D9.store("manual", 1, manual, country="IT"))
print(D9.store("manual", 3, manual[:3] + ["returns within sixty days"], country="IT")); print(D9.store("manual", 2, ["an old text"], country="IT"))
D9.store("invoice", 1, ["returns are free in france"], country="FR")
print(D9.search("returns within how many days", 2, country="IT"), "|", D9.search("returns", 5, country="FR"), "|", D9.search("returns", 5, country="DE"))
assert len(D9.rows) == 5 and D9.encoded == 7; print("calls of the model, failed ones included:", D9.calls)
```

The second delivery of the same version does nothing. Version 3 changes one sentence and drops another, so only one of four pieces is calculated, and the fifth disappears. Version 2 arrives too late and is ignored. The search for “returns within how many days” finds the sentence with the thirty days in its new form with sixty. The query for France finds only the French invoice, and that for Germany returns an empty list and not an error.

Two things are missing for a real system. The rows of one document should be exchanged in one step, so that no search sees half of the old and half of the new version. And `version` and `rows` must lie in the log from the last section.

### The index as a teacher

So far the model has served the index. It also works in the other direction. A model for vectors learns from groups: a query, a good item, and some bad ones. The usual loss turns the similarities into probabilities with a softmax and asks for a high probability of the good one (Chapter 34). Each bad item is then pushed away with a strength equal to *its* probability.

Take a query with the similarity 0.8 to the good item. A random bad one, a refrigerator for the query “light running shoes”, has the similarity 0.1. Another bad one, a pair of hiking boots, has 0.7. The similarities are divided by a temperature of 0.1. The three values are $e^8=2981$, $e^1=2.7$ and $e^7=1097$, with the sum 4,080. So the refrigerator has the probability 0.0007 and the boots 0.27. The refrigerator teaches almost nothing, because the model already knows it. The boots are pushed away 400 times more strongly.

Where do we find such **hard negatives**? In the index. We search with the current model and take items that stand near the top and are not known as good. ANCE (Xiong et al., 2021) does this during the training: while the model learns, a second process calculates the vectors of all documents again and builds a new index, from which the next negatives come. The index must be renewed, because negatives that were hard for an old model may be easy for the present one.

There is a danger. Some of the best results are *right*, and nobody has marked them. A dataset usually knows one good answer per query, while there may be five. If we call these negatives, the model is punished for being right, and strongly so, because the push is largest at the top. There are two remedies. One takes the negatives not from the first places but, for example, from place 30 to 200. Or a slower and more precise model reads query and text together and removes those that it considers good. RocketQA (2021) calls this denoising.

### Vectors are not anonymous

It is tempting to treat vectors as harmless numbers. “We do not store the text, only its embedding.” But the vector of a text was made so that it says what the text means. Morris et al. (2023) trained a model that guesses a text from its vector, calculates the vector of the guess, compares, and corrects the guess, several times. It recovered 92 percent of texts with 32 tokens *exactly*, and it found full names in clinical notes.

Even without such a model, somebody who has a vector and may use the encoder can test guesses. They calculate the vectors of “The salary of Anna is 50,000”, “... 60,000” and so on, and see which one is nearest.

So the vector of a confidential document needs the same protection as the document. It gets the same rights, it is encrypted on the disk, it is deleted together with the document, also in old saved states, and it does not go to an outside service without the same contract as the text. A random rotation of all vectors is no protection, because in our experiment 200 known pairs were enough to find a rotation.

## Hardware

### Reading or calculating?

In vector search, most of the time is often spent reading memory and not calculating. To see which of the two is the limit in a given case, calculate both and take the larger time.

A query must read 6.4 MB of codes. A machine that reads 300 GB per second needs $6.4\cdot10^6/(3\cdot10^{11})=21$ microseconds for this if all its cores work together. So it can answer at most 47,000 queries per second, whatever the processor calculates. A code of half the size doubles this limit.

Now the opposite case. A GPU compares queries with 30 million vectors of 768 numbers with 2 bytes each. These are 46 GB, which it reads in 23 milliseconds at 2,000 GB per second. If 100 queries arrive together, they can share this reading, because each vector is loaded once and multiplied with all 100. Does this give $100/0.023=4{,}300$ queries per second? No. Each query needs one multiplication and one addition per number, or $3\cdot10^7\cdot768\cdot2=4.6\cdot10^{10}$ operations. With $5\cdot10^{13}$ useful operations per second (an assumption for a current accelerator), this is 0.92 milliseconds *per query*. For 100 queries, it is 92 milliseconds, four times longer than the reading. Up to about 25 queries, the reading is the limit, and larger groups help. Beyond this, the calculation is the limit, and no group size gives more than about 1,090 queries per second. Forgetting the second half of this calculation is a frequent mistake in interviews.

### Processors and graphics processors

Two facts decide which machine fits. A normal processor (CPU) has much memory, up to some terabytes, and is good at jumping from place to place. A GPU reads about ten times faster but has less memory, and it is only fast if thousands of its small units do the same thing at the same time.

So graphs, where each step depends on the last one, fit a CPU when single queries arrive. Comparing with everything and reading long lists of codes fit a GPU when many queries arrive together. Building a graph is also such a case, because the neighbours of many points can be searched at the same time. CAGRA (Ootomo et al., 2023) is a graph that was designed for GPUs. All points have the same number of links and there are no layers, so that all units work in the same rhythm. The authors report that it is built 2.2 to 27 times faster than HNSW. Because of this, a common mixture builds the graph on a GPU and serves it on CPUs.

A GPU with little memory can also be one part of the chain. FusionANNS (2024) keeps short codes on one small GPU for choosing candidates, and the full vectors on disks for the last check.

### Search on object storage

The cheapest place for data is **object storage**, such as S3. A provider of vector search, turbopuffer, publishes the following orders of magnitude for its own planning (2026).

| Place | Reads per second | Time of one read | Price per GB and month |
|---|---|---|---|
| Memory | 300 GB | 0.0001 ms | 2 dollars |
| Local disk (NVMe) | 10 GB | 0.1 ms | 0.08 dollars |
| Object storage | below 5 GB | about 100 ms | 0.02 dollars |

One billion vectors of 2 KB cost about 4,100 dollars per month in memory, 164 on a disk and 41 in object storage. The difference of a factor of 100 explains the interest. The problem is the second column of numbers: one read takes a million times longer than in memory. But many reads can run at the same time.

So the question is not how *much* a search reads but how many times it must *wait*. The search in a graph learns only from one read where to go next, so its steps come one after the other. With 40 steps, it takes 4 seconds. An IVF needs few rounds: load the centres, choose the cells, load all these cells at once.

The same company has described its system for 100 billion vectors in detail. It is a good exercise to follow the numbers, because each step shows another bottleneck. The vectors have 1,024 numbers of 2 bytes, or 2 KB. A cell holds 100 vectors. 100 cells have a common centre, 100 of these centres again have one, and so on. The centres thus form a tree, and one finds the right cells by going down from the root.

A query opens 500 cells on each level, which contain 50,000 vectors, or 102 MB. Three levels of centres lie in memory and the vectors themselves on the disk. The memory allows $300/(3\cdot0.102)=977$ queries per second, but the disk only $10/0.102=98$. So the disk is the bottleneck.

Now each vector gets a one-bit code of 128 bytes, 16 times shorter. The codes of one level have 6.4 MB. The upper levels become so small that they fit into the cache of the processor, and only the codes of the vectors must come from the memory, which allows 47,000 queries per second. Because the error of the codes is known, less than 1 percent of the full vectors must be checked. These 500 vectors have 1 MB, and the disk now allows 9,800 queries per second, 100 times more than before.

```python
# Which part limits the number of queries per second? One tree of centres, 500 cells of 100 vectors opened on each level.
def limits(bytes_per_vector, levels_in_memory=1, checked_share=1.0, dim=1024, memory=300e9, disk=10e9):
    vectors = 500 * 100; read = vectors * bytes_per_vector                     # bytes per level
    return {"MB per level": read / 1e6, "memory allows": memory / (levels_in_memory * read), "disk allows": disk / (checked_share * vectors * dim * 2)}
for name, x in (("full vectors: three levels in memory, data on the disk", limits(2048, 3)), ("one-bit codes in memory, 1 percent of the full vectors from the disk", limits(128, 1, 0.01))):
    print(name, {k: round(v, 1) for k, v in x.items()})
for name, rounds in (("graph, 40 steps one after the other", 40), ("graph, 4 points per round", 10), ("tree of cells", 4)):
    print(f"{name:36s} memory {rounds * 1e-4:7.4f} ms, disk {rounds * 0.1:4.1f} ms, object storage {rounds * 100:5.0f} ms")
```

What did the authors measure? About 1,000 queries per second and not 10,000. Now that so little has to be read, the *calculation* with the codes has become the limit. This is a good end for such a discussion in an interview: after each improvement, another part is the slowest, and one looks for it again.

And if the data lie only in object storage, because nobody has used them for a week? Then the first query needs three to four rounds: read the description of the collection, go down the tree, fetch the cells. The company names about 400 milliseconds for the good case and a median of 874 for a collection of 10 million documents. The parts that were read stay on the local disk, and later queries take a median of 14 milliseconds. This fits a product with a million small customers of whom only a few are active at a time. For a shop in which every query must be quick, it does not.

A new vector is written to a log in the object storage first, exactly as in our section on writing. Until it has been sorted into its cell, the end of the log is searched completely.

## Evaluation and operations

### Measuring what is found

**Recall at $k$** is the share of the true $k$ nearest neighbours that the index returns. If six of ten are found, it is 0.6. The truth comes from comparing a sample of queries with everything.

**The truth has a price, but a bearable one.** For 500 queries and one billion vectors of 1,536 bytes, one reads the 1.5 TB *once* and compares each block with all 500 queries. A disk with 10 GB per second needs 154 seconds for this. So the test can run every night. Take *real* queries, chosen at random from the log of the last days, and not stored vectors that play the role of queries. A stored vector finds itself, lies in the middle of its own neighbours, and is easier than a real question.

**Index or model?** Recall says how good the *index* is. It does not say whether the neighbours are useful for the user. Suppose that the model puts 80 percent of the useful items among the exact ten nearest, and the index finds 95 percent of these ten. Then about $0.8\cdot0.95=76$ percent of the useful items arrive (if the index loses useful and useless ones alike). A perfect index would give 80. A better model could give much more. The two are often confused, and much time is lost by tuning an index when the vectors are the problem. So if the results look bad, first look at the *exact* neighbours. If these are bad too, no parameter of the index helps.

**The average hides groups.** An index with an average of 0.95 may find everything for 90 percent of the queries and only half for the others, since $0.9\cdot1+0.1\cdot0.5=0.95$. These others may all come from one country or one language. The next program builds this situation. A shop has a large market with 27,000 items, and the centres of the cells were learned from them. Then a small market with 3,000 items is added. Its vectors look different, and nobody has calculated new centres. Of 1,000 test queries, 50 come from the small market.

```python
import numpy as np
r13 = np.random.default_rng(8215); d13 = 32
# Two markets. The centres of the cells were learned from the large one only.
mid13 = 3 * r13.normal(size=(60, d13)); big = lambda n: mid13[r13.integers(0, 60, n)] + r13.normal(size=(n, d13))
shape = 2.2 * r13.normal(size=(10, d13)); small13 = lambda n: r13.normal(size=(n, 10)) @ shape + r13.normal(size=(n, d13)) * .3
X13 = np.r_[big(27_000), small13(3_000)]; c13 = X13[r13.choice(27_000, 120, replace=False)]
for _ in range(8):
    a = ((X13[:27_000] ** 2).sum(1)[:, None] - 2 * X13[:27_000] @ c13.T + (c13 ** 2).sum(1)).argmin(1); c13 = np.stack([X13[:27_000][a == j].mean(0) if (a == j).any() else c13[j] for j in range(120)])
home = ((X13 ** 2).sum(1)[:, None] - 2 * X13 @ c13.T + (c13 ** 2).sum(1)).argmin(1); cells13 = [np.flatnonzero(home == j) for j in range(120)]
Q13 = np.r_[big(950), small13(50)]; group = np.r_[np.zeros(950, int), np.ones(50, int)]
def one(q, probes=4, k=10):                                                  # share of the true ten found, and how much farther the found ones are
    D = ((X13 - q) ** 2).sum(1); true = np.argsort(D)[:k]; pool = np.concatenate([cells13[j] for j in np.argsort(((c13 - q) ** 2).sum(1))[:probes]]); got = pool[np.argsort(D[pool])[:k]]
    return len(set(true) & set(got)) / k, np.sqrt(D[got]).mean() / np.sqrt(D[true]).mean()
R13, F13 = np.array([one(q) for q in Q13]).T; m = R13.mean()
print(f"recall {m:.3f}; standard error from the 1,000 queries {R13.std(ddof=1) / 1000 ** .5:.4f}, from 10,000 'independent' neighbours {(m * (1 - m) / 1e4) ** .5:.4f}")
for g, name in enumerate(("large market", "small market")):
    r = R13[group == g]; print(f"{name}: {len(r)} queries, recall {r.mean():.3f} +- {1.96 * r.std(ddof=1) / len(r) ** .5:.3f}, below 0.8: {np.mean(r < .8):.1%}, found ones farther by {F13[group == g].mean() - 1:.1%}")
more = np.array([one(q, 24)[0] for q in Q13]); d = more - R13; print(f"24 instead of 4 cells, small market: {more[group == 1].mean():.3f}; gain over all queries {d.mean():.4f} +- {1.96 * d.std(ddof=1) / 1000 ** .5:.4f}")
```

| Queries | Recall | Queries below 0.8 | Found ones farther than the true ones |
|---|---|---|---|
| All 1,000 | 0.977 | | |
| Large market | 0.996 ± 0.002 | 0.3 % | 0.0 % |
| Small market | 0.610 ± 0.070 | 78.0 % | 6.1 % |

The average of 0.977 looks excellent, and the small market is almost unusable. So report the recall for each important group, and the share of queries below a limit.

**How sure is a measured recall?** 1,000 queries with ten neighbours each are 10,000 yes-or-no values. The formula for independent values would give a standard error of $\sqrt{0.977\cdot0.023/10{,}000}=0.0015$. But the ten neighbours of one query are found or missed *together*, for example when their common cell is not opened. So the 10,000 values contain less information than it seems. The right way calculates one recall per query and uses the spread of these 1,000 numbers: the standard deviation divided by $\sqrt{1000}$. This gives 0.0033, more than twice as much. For the small market with only 50 queries, the 95 percent interval goes from 0.54 to 0.68. If a group matters, take as many queries from it as from the large one, and weight the total average afterwards.

**Comparing two settings** needs fewer queries if both answer the *same* ones, because the difference for each query varies less than the values themselves. In the program, 24 instead of 4 cells lift the small market to 0.938. Over all queries, the gain is 0.020 ± 0.006, so it is certainly not chance.

**Not every miss is equally bad.** Suppose that the true tenth neighbour has the distance 1.000, and the index returns one with 1.001 instead. Recall counts this as an error, and no user will ever notice. So also report how much farther away the found items are than the true ones. In the small market these are 6.1 percent, so here the misses are real. One can also count a returned item as right if its distance is at most, say, 1 percent larger than that of the true tenth. Decide this before the experiment and say which definition was used.

**A fair comparison** of two indexes shows curves: for each setting of $ef$ or $n_{\text{probe}}$, the recall against the queries per second, on the same machine, with the same number of threads and the same filter. A single point can be chosen to please. Also state the memory and the time to build, because an index can buy speed with either.

### In operation

An index does not fail with an error message. It becomes worse, and everything looks normal. So it must be measured all the time.

**The hourly audit.** Take some hundred queries of the last hour, compare them with everything in the background, and calculate the recall. How small a fall can one see? Let the recall of single queries have a standard deviation of 0.15. With 500 queries, the standard error is $0.15/\sqrt{500}=0.0067$. A fall from 0.95 to 0.93 is three standard errors and is seen within the hour. For a fall of 0.01 at the same certainty, we need $(3\cdot0.15/0.01)^2=2{,}025$ queries, so we collect four hours. The alarm can use both windows: a large fall is reported at once and a small one after some hours.

**What else to watch.** The recall says *that* something is wrong, and the following values say *what*. The age and size of the delta show whether the nightly build is running. The share of deletions that are only marked says how much work is wasted. The sizes of the cells show a change of the data, as in our experiment with the new products. The times of each single shard show the slow one. And the distribution of the best score is a cheap detector for mixed versions: if it falls suddenly from 0.8 to 0.3, the models of query and index probably do not match.

**Unreachable points in a graph.** With a graph, one can count directly how many points a search can still find. Begin at the entry and follow all links. Whatever is never met cannot be found, however large $ef$ is. The next program does this for our graph after the deletion of 40 percent.

```python
# How many points can the search still reach? Follow all links from the start, for the graphs of the deletion experiment.
def reachable(links, start):
    seen, todo = {start}, [start]
    while todo:
        for j in links[todo.pop()]:
            if j not in seen: seen.add(j); todo.append(j)
    return seen
for name, links, points in (("before", bottom, range(4000)), ("cut out", cut, alive), ("cut out and mended", mend, alive)):
    lost = set(points) - reachable(links, alive[0]); into = np.bincount([j for i in points for j in links[i]], minlength=4000)
    print(f"{name:18s} {len(points)} points, not reachable {len(lost)}, with at most two links leading to them {np.mean(into[list(points)] <= 2):.1%}, links per point {np.mean([len(links[i]) for i in points]):.1f}")
```

| Graph | Not reachable | Reached by at most two links | Links per point |
|---|---|---|---|
| Before the deletion | 1 of 4,000 | 0.7 % | 10.5 |
| Deleted points cut out | 6 of 2,400 | 7.1 % | 6.3 |
| Cut out and mended | 1 of 2,400 | 2.5 % | 7.8 |

Few points are lost completely after one round. But ten times as many as before hang on at most two links, and these are the next to be lost. The mending reduces this. So watch both numbers, because the second is a warning before the damage.

**A new index is introduced in steps**, like a new model. First it answers copies of real queries, and we compare its results and times with the old one. Then it gets 1 percent of the users, then more. The old one stays ready. Deletions and rights are applied to both all the time, so that going back never brings back a deleted item.

When something is wrong, the following table helps to begin at the right place.

| Observation | First suspicion | Test |
|---|---|---|
| Fewer than ten results | Filter after the search | Share of allowed vectors; exact search with the filter |
| Recall falls over weeks | Data have changed, or many tombstones | Cell sizes; unreachable points |
| Recall bad for one group only | Group is poorly connected or lies in few cells | Recall per group |
| Recall good, results useless | Model or measure | Look at the exact neighbours |
| All scores suddenly low | Two versions mixed | Version of query and index |
| Average fast, 99th percentile slow | One slow shard, or some very large cells | Times per shard; sizes of cells |
| A deleted item appears | Old copy or cache | The test with A, B, C and D |

A short example of its use. The recall of one shard is 0.80 and that of the seven others 0.95. The query, the model and the settings are the same for all eight, so none of these is the cause. Something belongs to this shard alone: perhaps it still has the old centres, or it missed a part of the log. Comparing the versions of the base and the place in the log on all shards takes a minute and answers the question. Always ask first for *whom* it is bad and *since when*, and only then why.

## Research state, 2023–2026

**Codes with known error.** For ten years, product quantization was the standard, and its error had to be measured. RaBitQ (Gao and Long, 2024) gives a bound for the error of each estimate, with one bit per number, and the authors report that it is more accurate and faster than PQ on real data, including some sets on which PQ fails badly. A second paper of the group (2024) extends this to several bits per number, for those who want fewer exact checks and have more memory. The system of turbopuffer uses such codes, and Elastic names the paper as an important source of its own one-bit method, which leaves out the random rotation.

**What graphs can and cannot do.** Indyk and Xu (2023) constructed collections in which DiskANN in its quick version, HNSW and a similar graph must look at a number of points proportional to the size of the collection. For the slow version of DiskANN, they proved a fast search if the intrinsic dimension is bounded. Munyampirwa et al. (2025) found no benefit of the layers of HNSW in many dimensions. So the usual pictures of why these graphs work, the layers as motorways and a walk that always comes nearer, are at best a part of the explanation. A theory that predicts the recall on *real* data is still missing.

**Filters.** ACORN (2024) builds a graph with additional links, so that the allowed points still form a good graph for *any* condition. For conditions of the form “price between 50 and 100” or “from the last week”, there are special graphs. A new vector is linked with others that are near in space *and* in the number. For RNSG (2026), the authors prove for the ideal version of their graph that for each range the remaining part is again a graph of the same good kind, so that a single graph serves all ranges. FROG (2026) and other work brings such searches to GPUs, because reading codes and checking conditions both profit from many parallel units.

How well does this work inside a real database? Two studies of 2026 give a sober answer. One finds that the planner of pgvector often chooses the approximate index although reading everything would be exact and equally fast, and that lists of cells are better than graphs if few vectors are allowed. The other one shows in a system compatible with PostgreSQL that graphs with filters need so many checks of the condition, each with an access to a page, that this can cancel their advantage over cells. So the number of distance calculations, which most papers report, is not the time. A planner that chooses reliably is still an open problem.

**Changes.** SPFresh (2023) divides a cell that has become too large and moves only vectors near the new borders. In its test with a billion vectors and 1 percent of changes per day, it needed at its peak 1 percent of the memory and less than 10 percent of the cores of the best system before it. For graphs, FreshDiskANN (2021) collects deletions and repairs the graph in batches. IP-DiskANN (2025) repairs it at each single deletion. CleANN (2025) lets the *searches* do a part of the repair: when a search meets deleted points, it connects their neighbours in passing.

**Cheap storage.** Object storage with a tree of centres allows collections with 100 billion vectors, as we have calculated. The price is the first slow query.

**Several vectors per document.** A model that keeps one vector per *word* finds better, because no detail must be squeezed out, but it needs much more space and a more expensive comparison. MUVERA (Dhulipala et al., 2024) calculates one long vector from all vectors of a text, whose inner product approximates the comparison of the many. Then an ordinary index is enough for choosing candidates (Chapter 34 derives this).

**Is vector search needed at all?** An agent can also search with ordinary text commands, look at the results, and try other words. Two studies of 2026 come to different results. In one, with questions about long conversations, searching for exact words was generally more accurate than vectors, and the program around the model mattered as much as the method. In the other, with questions about program repositories, a vector index answered 65 percent correctly and a helper that searched with text commands 46 percent, at more than twice the price per right answer. So there is no general answer. Exact words win for names, numbers and quotations. Vectors win when question and answer use different words. Many systems offer the agent both.

## Capacity planning

Interviewers like to end with numbers. The task: one billion vectors with 768 numbers, 2,000 queries per second, 99 percent of the answers within 20 milliseconds, and at least 90 percent of the ten nearest found. We compare two designs, first by hand and then with a function that lets us change the assumptions.

**Everything in memory.** The vectors with 2 bytes per number need $10^9\cdot1536$ bytes, or 1.54 TB. HNSW with $M=32$ has up to 64 links of 4 bytes in the bottom layer, which are 256 bytes per vector or 0.26 TB. Together these are 1.79 TB. We take machines with 512 GB, of which we use 400, because the system and the growth need the rest. That makes $1.79/0.4=4.5$, so 5 machines. If one fails, a fifth of the items would be missing, so we need a second copy of each, together 10 machines. With 8 bits per number, the vectors shrink to 0.77 TB, the sum is 1.02 TB, and we need 3 machines, or 6 with copies.

**Codes in memory.** One bit per number is 96 bytes. We add 8 bytes for the identifier and 8 for two correction values, so a vector needs 112 bytes and all together need 112 GB. This fits on *one* machine. The full vectors lie on its disks, 1.54 TB.

What does a query cost there? We take 100,000 cells of 10,000 vectors and open 50 of them. This is an assumption about the data that must be tested. The codes of 500,000 vectors have 56 MB. At 200 GB per second, reading them takes 0.28 milliseconds of the whole machine, so at most 3,571 queries per second are possible.

Have we forgotten something? Before the cells are opened, the query is compared with the *centres*. 100,000 centres of 1,536 bytes are 154 MB, almost three times as much as the codes! The machine would answer only 954 queries per second. In the formula for the number of cells, both parts should be equal, but there we counted comparisons and not bytes. Two remedies are easy. The centres are stored as one-bit codes too, which are 9.6 MB, or they are searched with a small graph of their own. We take the codes and get 65.6 MB per query and 3,050 queries per second.

**How busy may a machine be?** Not 100 percent. If requests arrive at random, waiting lines grow without limit when the load comes near the maximum. A usual target is 60 percent, and it must also hold when one machine has failed. For 2,000 queries per second, we need so many machines that all except one can carry the load: $2000/(0.6\cdot3050)=1.09$, so two, plus one that may fail. That makes three. Each is 22 percent busy, and if one fails, the others are at 33.

**The disks.** Suppose that 300 full vectors are checked per query. These are 600,000 reads per second for all, or 300,000 for each of two remaining machines. A good disk does 500,000 or more. So one disk is enough, at 60 percent, and a second one is there for safety.

```python
from math import ceil
def plan(vectors, dim, qps, *, code_bytes, cells, opened, checked, centre_bytes, memory=400e9, bandwidth=200e9, disk_reads=5e5, busy=0.6):
    """Machines with one-bit codes in memory and full vectors on their own disks. One machine may fail."""
    need = vectors * code_bytes; shards = ceil(need / memory)                       # parts, if one machine cannot hold all codes
    per_query = (opened * vectors / cells * code_bytes + cells * centre_bytes) / shards       # bytes that each machine reads
    by_memory = bandwidth / per_query; by_disk = disk_reads / (checked / shards)
    one = min(by_memory, by_disk); copies = 1 + ceil(qps / (busy * one))            # the +1 is the machine that may fail
    return {"GB of codes": need / 1e9, "MB per query": per_query / 1e6, "ms alone": per_query / bandwidth * 1e3, "queries/s from memory": by_memory, "from disk": by_disk,
            "machines": copies * shards, "busy": qps / (copies * by_memory), "busy after a failure": qps / ((copies - 1) * by_memory)}
task = dict(vectors=1e9, dim=768, qps=2000, code_bytes=112, cells=1e5, opened=50, checked=300)
cases = {"centres with 2 bytes per number": dict(centre_bytes=1536), "centres with one bit per number": dict(centre_bytes=96), "200 cells opened": dict(centre_bytes=96, opened=200),
         "5 billion vectors, cells in proportion": dict(centre_bytes=96, vectors=5e9, cells=5e5), "10,000 queries per second": dict(centre_bytes=96, qps=10_000)}
for name, change in cases.items(): print(f"{name:40s}", {k: float(f"{v:.3g}") for k, v in plan(**(task | change)).items()})
def graph(vectors, dim, bytes_per_number, M=32, copies=2, memory=400e9): need = vectors * (dim * bytes_per_number + 2 * M * 4); return need / 1e12, ceil(need / memory) * copies
for b in (2, 1): print(f"HNSW with {b} byte(s) per number: {graph(1e9, 768, b)[0]:.2f} TB, {graph(1e9, 768, b)[1]} machines")
```

| Case | MB per query | Limit of the memory | Limit of the disk | Machines |
|---|---|---|---|---|
| Centres with 2 bytes per number | 210 | 954 per s | 1,670 per s | 5 |
| Centres as one-bit codes | 65.6 | 3,050 | 1,670 | 3 |
| The same, 200 cells opened | 234 | 856 | 1,670 | 5 |
| The same, 5 billion vectors | 52 per machine | 3,850 | 3,330 | 4 |
| The same, 10,000 queries per second | 65.6 | 3,050 | 1,670 | 11 |

Read the table as answers to “what if”. If the data are harder than assumed and 200 cells must be opened, five machines are needed instead of three. With five times as many vectors, we need two parts, because the codes no longer fit on one machine, and two copies of each. With five times the traffic, the *disk* is the limit. Then one does not buy eleven machines but puts more disks into fewer machines, or uses longer codes so that fewer vectors must be checked. The function finds the bottleneck, and the engineer decides what to do with it.

**What does it cost?** With the prices for storage from the table above, 3.58 TB of memory for the first design (two copies) cost about 7,200 dollars per month. The second needs $3\cdot112$ GB of memory and $3\cdot1.54$ TB of disk, or $672+369=1{,}041$ dollars. This leaves out the processors, but it shows the relation.

**Choice.** Three machines with codes and disks instead of six or ten with much more memory. A single query is not slower in a way that matters: if one core reads 10 GB per second, it needs about 7 milliseconds for the 65.6 MB, and with four cores about 2, far below the limit of 20. If the time had to be below 2 milliseconds, we would take HNSW in memory, because it calculates only some thousand distances.

**What remains to be tested.** Three assumptions carry the design: that 50 cells are enough for a recall of 0.9, that 300 exact checks are enough, and that the machine really reads 200 GB per second. All three can be measured in a day with ten million of the real vectors. Say this in the interview. A calculation without a test plan is only half an answer.

## Worked design: near-duplicate images and videos

**Task.** “Find copies of images and videos among billions of items, even if they were cut, compressed or marked.” *(Reported: OpenAI, PracHub, 2025. The numbers below are ours.)*

**Clarify.** What happens after a hit? If the upload is blocked automatically, a false alarm is serious. If the hit only joins two equal entries in a search result, it is less so. How quickly must the answer come, and which changes count as “the same”? We assume 5 billion images and 10 million uploads per day. These are $10^7/86{,}400=116$ per second on average, and we plan for 500 at the peak. The upload waits for the answer, at most 200 milliseconds. A suspected copy is held back, and the user can object.

**Three levels of similarity.** The cheap methods come first and decide the simple cases.

*Identical files* are found by an ordinary hash of the bytes. It costs almost nothing and is never wrong in practice. But if a single point of the picture changes, the hash is completely different.

*Slightly changed pictures* are found by a **perceptual hash**. Make the picture grey and very small, for example 8 rows with 9 cells. For each cell, store one bit: is it brighter than its right neighbour? These are $8\cdot8=64$ bits. If the picture is compressed or made brighter, few of these comparisons change their result. Two pictures are candidates if their 64 bits differ in only a few places.

*Cut, framed or mirrored pictures* need a learned vector. The model is trained with pairs: a picture and a changed copy of it should get near vectors, and different pictures far ones. SSCD (Pizzi et al., 2022) is a published example of such a model for copies. An ordinary model for the *content* of pictures is not the right one here. It gives two different photos of the same tower near vectors, and these are not copies.

### The design in small

We can try this chain on artificial pictures. Each has $32\times32$ points and consists of 14 random soft spots. Copies are changed in five ways: compressed coarsely with some noise, made brighter, shifted by up to 3 points (as after a cut), covered by a frame, or mirrored.

Our model for the vectors is only a matrix, but it is learned in the same spirit. We ask for directions in which *different* pictures differ much while a picture and its copies differ little. Let $S$ be the average of $xx^\top$ over the pictures $x$ (with mean 0), and $C$ the average of $(x-x')(x-x')^\top$ over pairs of a picture and its copy. For a direction $w$, the pictures vary by $w^\top Sw$ and the copies by $w^\top Cw$. We want the ratio of the two to be large. The best directions are the solutions of $Sw=\lambda Cw$ with the largest $\lambda$, because multiplying from the left with $w^\top$ shows that $\lambda$ is exactly this ratio. (Fisher’s linear discriminant, which separates classes, leads to the same calculation.) So that no direction wins only because the copies happen not to vary there at all, a small number is added to the diagonal of $C$. The 48 best directions give a vector with 48 numbers.

The limits for “near enough” are set in the same way for both methods, so that the comparison is fair: among pairs of different pictures, at most one of 100,000 may count as a match.

There is one more idea in the program. A shifted copy still has a similar vector, but often not similar enough. So we can also search with *changed uploads*: the upload itself, its mirror image, and four slightly moved versions. A copy that was shifted by the user is moved back by one of them. This needs six searches instead of one.

```python
import numpy as np
from scipy.linalg import eigh
r8 = np.random.default_rng(8210); G8 = 32
# Pictures: sums of a few grey spots. Copies are changed in five ways. The vector is learned from pairs (picture, changed copy).
def pictures(n):
    c, w, h = r8.uniform(0, G8, (n, 14, 2)), r8.uniform(2, 6, (n, 14)), r8.normal(size=(n, 14)); g = np.arange(G8)
    ex = np.exp(-(g[None, None] - c[..., :1]) ** 2 / (2 * w[..., None] ** 2)); ey = np.exp(-(g[None, None] - c[..., 1:]) ** 2 / (2 * w[..., None] ** 2))
    return np.einsum("nk,nkx,nky->nxy", h, ex, ey)
def shifted(P, s): return np.stack([np.roll(p, (a, b), (0, 1)) for p, (a, b) in zip(P, r8.integers(-s, s + 1, (len(P), 2)))])
def framed(P): Q = P.copy(); Q[:, :4] = Q[:, -4:] = 1; Q[:, :, :4] = Q[:, :, -4:] = 1; return Q
changes = {"compressed": lambda P: np.round(P * 2) / 2 + 0.1 * r8.normal(size=P.shape), "brighter": lambda P: 1.4 * P + 0.5,
           "shifted by up to 3": lambda P: shifted(P, 3), "frame added": framed, "mirrored": lambda P: P[:, :, ::-1]}
def bits(P):                                                               # perceptual hash: 8 x 9 grey cells, is each brighter than its right neighbour?
    rows = P.reshape(len(P), 8, 4, G8).mean(2); cols = np.stack([rows[:, :, a:a + 4].mean(2) for a in np.linspace(0, G8 - 4, 9).astype(int)], 2)
    return (cols[:, :, :-1] > cols[:, :, 1:]).reshape(len(P), -1)
flat = lambda P: (P - P.mean((1, 2), keepdims=True)).reshape(len(P), -1) / P.std((1, 2))[:, None]
train = pictures(3000); copies = [flat(f(train)) for f in changes.values()]; own8 = flat(train)
inside = sum((c - own8).T @ (c - own8) for c in copies) / (5 * len(train)); across = own8.T @ own8 / len(train)
B8 = eigh(across, inside + 0.05 * np.eye(G8 * G8))[1][:, -48:]             # directions in which pictures differ much and copies little
vector = lambda P: (lambda z: z / np.linalg.norm(z, axis=1, keepdims=True))(flat(P) @ B8)
def best(P, V, several):                                                    # similarity to all old pictures; if wanted, also mirrored and moved uploads
    tries = [P] + ([P[:, :, ::-1]] + [np.roll(P, m, (1, 2)) for m in ((2, 2), (2, -2), (-2, 2), (-2, -2))] if several else [])
    return np.max([vector(t) @ V.T for t in tries], 0)
old, strangers = pictures(20_000), pictures(500); V8, H8 = vector(old), bits(old); one, six = (np.quantile(best(strangers, V8, m), 1 - 1e-5) for m in (False, True))
apart = np.bincount((bits(strangers)[:, None] != H8[None, :4000]).sum(2).ravel(), minlength=65) / (500 * 4000); few = int(np.flatnonzero(np.cumsum(apart) <= 1e-5).max())
print(f"limits for at most one false match in 100,000 pairs: up to {few} different bits, cosine above {one:.3f}, with six tries above {six:.3f}")
me = np.arange(500); right = lambda s: s[me, me]
for name, f in changes.items():
    new = f(old[:500]); s, t = best(new, V8, False), best(new, V8, True); place = (t >= right(t)[:, None]).sum(1)
    print(f"{name:19s} hash {np.mean((bits(new) != H8[:500]).sum(1) <= few):.3f}, vector {np.mean(right(s) > one):.3f}, six tries {np.mean(right(t) > six):.3f}, right picture among the best 10 of 20,000: {np.mean(place <= 10):.3f}")
```

| Change | Perceptual hash | Vector, one search | Vector, six searches |
|---|---|---|---|
| Compressed | 32.6 % | 97.4 % | 95.2 % |
| Brighter | 100 % | 100 % | 100 % |
| Shifted by up to 3 | 8.4 % | 25.0 % | 78.8 % |
| Frame added | 0.6 % | 98.8 % | 97.6 % |
| Mirrored | 0.0 % | 29.0 % | 100 % |

The hash is perfect for brightness, because a comparison of neighbours does not change if everything becomes brighter. It is helpless when things move. (Our compression is coarse. For a milder one, the first value would probably be better.) The vector finds more, and the six searches repair the shift and the mirror image. Look also at the small loss in the first and fourth row: six tries also give *different* pictures six chances to look similar, so the limit had to rise from 0.870 to 0.890.

The last number in the output is the most important one for the design. With six searches, the right picture is *always* among the ten best of 20,000, even for the shifted copies of which only 79 percent pass the limit. So the vector is good at *choosing candidates* and less good at *deciding*. We use it for the first and look for a better judge for the second. (With 5 billion pictures there are 250,000 times as many competitors as in this small test. How many candidates are needed must therefore be measured in a collection of the real size. We will take 50.)

### The threshold and the second check

Why can we not simply choose a stricter limit? Suppose that two different pictures pass it with a probability of only one in a billion. This sounds excellent. But each upload is compared with 5 billion pictures. So there are on average $5\cdot10^9\cdot10^{-9}=5$ false hits *per upload*.

And how would we even know such a small probability? Suppose that we have tested a million pairs of different pictures without a single false hit. If the true probability is $f$, this happens with probability $(1-f)^n\approx e^{-nf}$ for $n=10^6$. It is still 5 percent for $nf=3$. So with 95 percent confidence, we can only say that $f$ is below $3/n=3\cdot10^{-6}$. This is called the **rule of three**. With 5 billion comparisons, it still allows 15,000 false hits per upload. A limit that is “perfect” in the test is no evidence at all here.

So the vectors choose the best 50 candidates, and these are checked more precisely. The idea of the second check is geometric. Cut small patches from the upload, and look for each patch where it fits best in the candidate. In a true copy, all patches have moved by the *same* step. In a different picture, some patches may fit somewhere by chance, but their steps point in all directions. So we count how many patches agree on one step. For real pictures, one uses marked points such as corners instead of a grid of patches, and one also allows turning and scaling, but the principle is the same (Chapter 50).

```python
# Second check: 49 small patches of the upload. Where in the candidate does each fit best? Count how many moved by the same step.
tiles = np.lib.stride_tricks.sliding_window_view
def pieces(p): w = tiles(p, (8, 8)).reshape(-1, 64); w = w - w.mean(1, keepdims=True); return w / (np.linalg.norm(w, axis=1, keepdims=True) + 1e-9)
grid = np.array([(x, y) for x in range(G8 - 7) for y in range(G8 - 7)]); start = np.flatnonzero((grid % 4 == 0).all(1))
move = grid[None] - grid[start][:, None]; allowed = (np.abs(move) <= 5).all(2)          # a patch may have moved by at most 5 points
def votes(a, b, least=0.85):
    fit = np.where(allowed, pieces(a)[start] @ pieces(b).T, -1); j = fit.argmax(1); good = fit.max(1) > least
    return np.unique(move[np.arange(len(start)), j][good], axis=0, return_counts=True)[1].max(initial=0)
check = lambda a, b: max(votes(a, b), votes(a[:, ::-1], b))                           # also as a mirror image
alarm = best(strangers, V8, True); false = np.array([check(strangers[i], old[j]) for i in range(500) for j in np.argsort(-alarm[i])[:5]])
print(f"different pictures, the 5 most similar for each of 500: at most {false.max()} equal steps; 8 or more in {np.mean(false >= 8):.4f}, 12 or more in {np.mean(false >= 12):.4f}")
for name, f in changes.items():
    v9 = np.array([check(a, b) for a, b in zip(f(old[:500]), old)]); print(f"{name:19s} median {np.median(v9):4.1f} equal steps; 8 or more in {np.mean(v9 >= 8):.3f}, 12 or more in {np.mean(v9 >= 12):.3f}")
```

| Pair | Typical number of equal steps (median) | 8 or more | 12 or more |
|---|---|---|---|
| Different pictures, the most similar ones | | 1.6 % | 0 of 2,500 |
| Compressed | 19 | 96.0 % | 84.4 % |
| Brighter | 49 | 100 % | 100 % |
| Shifted by up to 3 | 36 | 100 % | 100 % |
| Frame added | 25 | 100 % | 100 % |
| Mirrored | 49 | 100 % | 100 % |

The shifted copies, the weakest case of the vectors, are now the easy ones, because a common shift is exactly what the check looks for. The compressed ones are harder, because the noise disturbs each small patch. The number of patches that must agree is chosen by the damage of the two errors. And even here, remember the rule of three: no false alarm among 2,500 pairs only shows that the rate is below $3/2{,}500=0.12$ percent.

**How many alarms are right?** Now the calculation for the whole system. Suppose that the second check passes a false candidate with probability $10^{-5}$ (an assumption, which needs a test with at least some hundred thousand candidates). With 50 candidates and 10 million uploads, there are $10^7\cdot50\cdot10^{-5}=5{,}000$ false alarms per day. If 2 percent of the uploads are copies and we find 98 percent of them, there are $10^7\cdot0.02\cdot0.98=196{,}000$ right ones. So $196/(196+5)=97.5$ percent of the alarms are right. If the check passes $10^{-4}$ of the false candidates, there are 50,000 false alarms, and only 80 percent of the alarms are right.

### The index and the machines

A vector of the real model has, say, 256 numbers. The one-bit code with corrections and identifier has 48 bytes, so 5 billion need 240 GB. We divide them at random over four shards of 60 GB, and each shard has three copies. The full vectors, 512 bytes each, need 2.56 TB on disks. The perceptual hashes with 8 bytes each are only 40 GB more.

What must a shard read? It holds 1.25 billion codes in 125,000 cells of 10,000. If we open 100 cells, these are 1 million codes or 48 MB. At the peak there are 500 uploads per second, and each is searched six times. That makes $500\cdot6\cdot48=144{,}000$ MB, or 144 GB per second for one shard. Divided over three copies, it is 48 GB per second for each, and 72 if one fails. A machine that reads 200 GB per second is then 36 percent busy. So the six searches are affordable, and it would be a mistake to propose them without this calculation.

New pictures go into a delta and are found within seconds. This is more important here than in a shop, because copies come in waves: a video that becomes popular is uploaded again thousands of times within an hour. The collection also grows. With 10 million uploads per day, 3.65 billion are added per year, so in the second year the index is almost twice as large. Either old pictures that nobody opens are moved to cheaper storage, or the number of shards grows. Plan this from the beginning.

**The other costs.** At the peak, 500 pictures per second must be turned into vectors, six versions each, together 3,000. If one accelerator does 1,000 per second and should be at most 60 percent busy, we need five, and a sixth as a reserve. The second check needs $500\cdot50=25{,}000$ comparisons per second at the peak. If one takes 2 milliseconds of a processor core, these are 50 cores. So the whole system is rather small. The expensive part is the people who look at the objections.

### Videos

Take one picture per second of the upload, and look for each in the index of all pictures from all videos. This gives many hits, most of them false. Which video is the source?

A real copy has a property that chance does not have. If second 12 of the upload shows second 40 of the original, then second 13 shows second 41, and so on. The difference is always 28. So count the hits not only by video but by *pair of video and shift*.

```python
from collections import Counter
# Videos: one vector per second. An upload contains 25 seconds of video 17, slightly changed, and otherwise its own pictures.
r14 = np.random.default_rng(8218); unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
def film(seconds): return unit(np.cumsum(r14.normal(size=(seconds, 48)), 0) * 0.6 + 3 * r14.normal(size=48) + r14.normal(size=(seconds, 48)))   # neighbouring seconds are similar
library = [film(120) for _ in range(300)]; frames = np.concatenate(library); owner = np.repeat(np.arange(300), 120); second = np.tile(np.arange(120), 300)
upload = film(60); upload[12:37] = unit(library[17][40:65] + 0.09 * r14.normal(size=(25, 48)))
S = upload @ frames.T; near14 = np.argsort(-S, 1)[:, :5]                       # the five most similar seconds of the library for each second of the upload
pairs14 = [(t, owner[j], second[j]) for t in range(60) for j in near14[t]]
print("hits per video:      ", Counter(int(v) for _, v, _ in pairs14).most_common(4))
lines = Counter((int(v), int(s - t)) for t, v, s in pairs14); print("hits with one shift:  ", lines.most_common(3))
print("best line of any other video:", max(c for (v, _), c in lines.items() if v != 17), "hits")
```

The upload contains seconds 40 to 64 of video 17, placed at its second 12. Counting by video already points to number 17, with 125 hits. But video 108 also gets 28 hits, because in this example neighbouring seconds are similar, and one similar scene gives many hits. Counting by shift is much clearer: 23 of the 25 seconds agree on the shift of 28, and no other video has more than 4 hits on one line. The runs with shifts 27 and 29 are the same copy, seen through its similar neighbouring seconds.

This also finds a short piece inside a long video, and it tells *which* piece. If somebody plays the video 10 percent faster, the shift is no longer constant but grows by one second in ten. Then one looks for lines with other slopes as well: for each of some speeds, the seconds are scaled first and counted afterwards. If the pictures are changed but not the sound, the same method works with short pieces of the sound.

**Popular scenes** need care. A black picture, a logo or a famous template for jokes appears in thousands of videos that are not copies of each other. Such vectors have very many near neighbours. Do not count them, or give them a small weight, in the same way as a search engine gives little weight to the word “the”.

### Opponents, measurement, objections

**People who try to escape** mirror the picture, add a frame, change the speed, or put the video into the corner of another one. Each such trick that is found goes into the training of the model and into the test. The answer to the uploader should not say *how* the copy was recognized, because this would help to find the next trick.

**Measuring.** Take some thousand known pictures and videos, change them in every known way and in several strengths, and report the share found for each kind separately, as in our tables. An average over all kinds would hide that mirrored pictures are never found. For the false alarms, people judge a random sample of the alarms. For copies that were *missed*, look at a sample of pairs just below the limit, and at reports of the owners.

**Objections.** A blocked person can object, and a person decides. These cases are the best source for finding out where the threshold is wrong. But they are not a random sample, because many people do not object, so the rate of false alarms must not be calculated from them alone.

**Beginning small.** The first version would contain the file hash, the perceptual hash and the index with a review by people for all other hits. When the second check has shown on some hundred thousand reviewed candidates that it is reliable, it may block automatically. This order is worth saying in an interview, because it shows which part carries the risk.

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

With 8 bytes, the codes alone find only a quarter of the neighbours, and the exact check of 100 candidates lifts this to 81 percent. With 4 bytes, it ends at 49. If the codes are too short, the true neighbours are not among the 100, and no exact check brings them back. So the length of the code and the number of checked candidates must be chosen together.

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

| $`ef`$ | Neighbours found | Distances calculated, of 12,000 |
|---|---|---|
| 10 | 49.5 % | 213 |
| 20 | 71.2 % | 317 |
| 50 | 96.6 % | 527 |
| 100 | 99.3 % | 737 |

The HNSW above found 93 percent with 221 distances. The two values cannot be compared directly, because the data and their number are different. But one weakness of this simple graph is clear from its construction: the 16 near links are not chosen in different directions, so many of them can lead to nearly the same place.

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

**“When is exact search the right choice?”** Whenever reading everything is quick enough. One million vectors of 1.5 KB are 1.5 GB, which a processor reads in about 15 milliseconds. So up to about this size I would not build an index at all. The result is exact, changes are visible at once, and every filter works. Exact search is also right for the last few hundred candidates, for sets that a filter has already made small, and always for measuring an index.

**“How do you choose between HNSW and IVF-PQ?”** I ask for the number of vectors, the memory, the rate of changes and the allowed time. HNSW is my choice if everything fits into memory and single queries must be very fast. It needs the full vectors and the links in memory. IVF with short codes is my choice if memory is the limit, if the vectors change often, or if they lie on disks, because it reads a few long pieces instead of many small ones. Then I measure both at the same recall on real queries, because the data can always surprise.

**“How do you add new items to an ANN index every minute?”** They go into a small second index, the delta, which is searched completely with every query. The change is first written to a log, so that nothing is lost. Deleted items are only marked, and the marks are applied to every result at once. In the background, all of this is worked into the large index. If the same item is in both, the version decides, and only the new one is shown.

**“Why do filters break ANN search?”** Because the index was built without knowing the filter. If I search first and filter afterwards, most candidates may be forbidden, and too few remain: with 1 percent allowed, 100 candidates leave one on average. If a graph search steps only on allowed points, each point has too few allowed links, the allowed points form islands, and the search gets stuck. So for strong filters I compare with all allowed vectors, for weak ones I filter afterwards, and between them I filter inside the cells or look two steps ahead in the graph. I test with real pairs of query and filter, because they are often related.

**“What happens when you upgrade the embedding model?”** Old and new vectors cannot be compared, because each training chooses its own axes. The search would return nonsense without any error. So I write new items with both models from now on, calculate all old ones again in the background, build a second index, and test it with copies of real queries. Then I switch the query model and the index together, and I keep the old pair for going back.

**“How do you know the index is still working?”** Every hour I compare a sample of real queries with an exact search, separately for each important group, because an average of 0.98 can hide a small market with 0.6. In addition I watch the age of the delta, the share of deleted entries, the sizes of the cells, the points of a graph that can no longer be reached, the time of each shard, and the distribution of the best scores.

**“What is the difference between** $ef_{\text{build}}$ **and** $ef_{\text{search}}$**?”** Both are the number of points that a search in the graph keeps. The first is used while the graph is built and decides how carefully the links are chosen. A larger value costs time once, and changing it means building again. The second is used for each query. A larger value finds more and takes longer, and it can be changed at any moment. So $ef_{\text{search}}$ is my quick help, but it cannot repair a badly built graph.

**“Offline recall is good, but users complain about bad results. What do you check?”** Recall compares with the exact neighbours of the *same vectors*, so it says nothing about whether these neighbours are useful. I look at some exact results by eye. If they are bad, the cause is the model, the measure of similarity, or a mixture of versions. If they are good, I check whether the test queries resemble the real ones, whether one group of users is affected, and whether filters or deleted items remove the good results after the search.

**“Is a library such as Faiss a vector database?”** No. It is an index in the memory of one program. A database adds what we built around the index in this chapter: storage that survives a crash, changes and deletions, filters, rights, several machines with copies, and recovery after a failure. For a fixed collection of some million vectors in one program, the library is enough, and a database would only be more to operate.

## Hard interview questions with worked answers

**Q1 (capacity). “Design ANN serving for 5 billion 256-dimensional item embeddings, 20,000 QPS, p99 10 ms, recall@100 above 0.9.”** Full vectors with 2 bytes per number need $5\cdot10^9\cdot512$ bytes, or 2.56 TB. With codes of 32 bytes plus 8 for the identifier, it is 200 GB. I divide this into 8 random shards of 25 GB. Each query goes to all 8, so each shard sees 20,000 queries per second.

How many machines per shard? If a query reads 0.1 percent of a shard, these are 25 MB, and 20,000 of them are 500 GB per second. One machine reads perhaps 200, and I do not want to load it above 60 percent, so I need $500/120$, which is 5 machines, and one more for a failure. Together these are 48 machines. This number depends directly on the 0.1 percent, so I would measure this share first, with ten million real vectors. If it is 0.02 percent, two machines per shard are enough. The codes occupy only a tenth of the memory of such machines, so here the *speed* of the memory and not its size decides, and I would also calculate a design with GPUs.

For the best 100, each shard returns 30: the mean is 12.5 with a standard deviation of 3.3, so 30 are enough almost always. I check some hundred candidates with vectors of 8 bits per number, which are in memory, because the disk would need several of my 10 milliseconds. If a shard has not answered after 5 milliseconds, a second request goes to another copy.

**Q2 (recall drift). “Recall of the IVF index, measured by audits, fell from 0.95 to 0.85 over two months without any code change. Why?”** Nobody changed the program, so the data, the queries or the state of the index have changed. My first suspicion is that the data have moved and the centres have not. New items lie far from all centres and are spread over a few cells, whose borders cut through dense regions. To test this, I compare the sizes of the cells with those of two months ago, and the recall for queries whose neighbours are old with that for queries whose neighbours are new. If only the second is bad, I have found the cause.

If both are bad, I look at the share of deleted entries and at the queries: perhaps a new application sends longer texts. As a quick help, I open more cells, which costs time but can be done now. The real repair is new centres from recent data, or dividing the large cells. For the future, a fall of the measured recall triggers this, and not the calendar.

**Q3 (filters). “An enterprise search product stores all tenants' documents in one HNSW index and post-filters by tenant. Small tenants complain of missing results. Fix it.”** A tenant with 0.01 percent of the documents has 0.01 allowed ones among the best 100. For ten results, one would need 100,000 candidates on average, so no useful larger number helps. Since each query names exactly one tenant, I separate the data by tenant. For a small tenant with some ten thousand documents, I compare with all of them, which takes less than a millisecond. Large ones get their own graph.

This also has a second advantage: documents can no longer cross between tenants because of a mistake in a filter. The rights of single users inside the tenant remain a filter, and they are checked for each result against the current state. I would move the smallest tenants first, because they suffer most and are moved most quickly, and test for each that the same queries now return the same results as an exact search.

**Q4 (encoder migration). “You must move a billion-item index to a new encoder without downtime.”** First I test on a sample, with exact search, whether the new model is better for the users. Then every new or changed item is written with both models. This comes *before* the next step, so that no change is lost. In the background, all old items are calculated again. This takes about 2 million machine seconds in our example, or half a day on 50 machines. A write with an older version never replaces a newer one.

I build the new index, compare it with exact search, and send it copies of real queries. Then 1 percent of the users get the new *pair* of query model and index, then more. The old pair stays for two weeks. Two things are easily forgotten. Caches of query vectors must contain the version of the model in their key. And everything that uses the scores afterwards, such as a limit “at least 0.7” or a ranking model with the score as an input, must be adjusted, because the scores of the new model have another distribution.

**Q5 (graph recall). “Our HNSW index has 0.99 recall on a benchmark but 0.6 on queries from a new market whose embeddings form their own cluster. Why, and what do you do?”** The new vectors are linked mainly with each other. From the entry point, few ways lead there, so the search ends in the old regions. The benchmark contains only old queries and cannot see this. I test the explanation in two ways: I count the links that lead into the new group from outside, and I search once with a starting point inside it. If the recall is then good, the cause is confirmed. If it is still bad, the links inside the group are the problem, or the model describes this market badly.

As a quick help, each market gets its own entry point or its own small index. Then I build again with a larger $ef_{\text{build}}$ and with distant candidates, so that the rule for the links can keep some bridges. And the benchmark gets queries from each market, with a separate result for each.

**Q6 (re-ranking budget). “We compress vectors from 1,024 bytes to 32 with PQ, and recall at 10 falls from 0.98 to 0.71. How many candidates must we re-rank to recover it?”** I measure it instead of guessing. For some hundred real queries, I note at which place in the order of the codes the ten true neighbours stand. If 98 percent of these places are at most 80, then 80 is the answer. This takes one afternoon.

Theory says why the number is usually small: the error of a code grows with the distance between query and vector, so far vectors have large errors, but they do not compete. What counts is the error near the tenth place and how many vectors lie within it. In our laboratory, 16-byte codes found 72 percent alone, and 50 exact checks brought this to 99.7. The average error over all vectors was almost three times larger than the local one and would have suggested far more. If thousands of checks were necessary, I would use longer codes, because each full vector costs a read from the disk.

**Q7 (images). “Find near-duplicate images and videos among billions.”** *(Reported: OpenAI, PracHub, 2025.)* The worked design of this chapter answers it. The order in which I would present it: first what happens after a hit, because this decides how bad a false alarm is. Then three levels, namely a hash for identical files, a perceptual hash for slightly changed ones, and a learned vector for cut and framed ones. Then the central calculation: with 5 billion images, even one error in a billion comparisons gives five false hits per upload, and a test with a million pairs cannot show whether the error is that small. So vectors only choose 50 candidates, and a second, geometric check decides. Codes lie in memory and full vectors on disk. For videos, hits must lie on a line in time. At the end I say how I measure: for each kind of change separately.

**Q8 (map). “Show the best places in the visible part of a map while the user moves it. 95 percent of the answers within 150 ms, and a closed place must disappear within 30 seconds.”** *(Reported: Snapchat, PracHub, 2025.)* First I ask whether a vector index is needed at all. The visible part is a strong filter. In a city, it contains perhaps some thousand places, and scoring all of them takes less than a millisecond. So a spatial index comes first: the earth is divided into cells, each cell again into four, and so on, and each place is stored under its cell. For a rectangle on the screen, I choose the size of cells so that about 10 to 20 cover it. I load the places of these cells, remove those outside the rectangle, and score them all exactly, by quality, distance, category and the similarity with the user’s vector.

For a view of a whole country, there would be millions. Then each large cell has a list of its best 100 places per category, calculated in advance, and I mix these lists. The lists do not depend on the user, so they can be cached near the user, while the personal order of the some hundred candidates is calculated at the end.

Two demands are special for maps. The points must not jump. While the map moves a little, places that were visible get a small bonus, and because the cells are fixed on the earth and not on the screen, a small movement loads only few new cells. And the data have two speeds: reviews may be minutes old, but a closed place must vanish within 30 seconds. So closings are not in the cached lists but in a small separate list that is applied at the end, like our deletions. Vector search helps only for free text such as “quiet café for working”, together with the spatial filter. If few places are visible, I compare with all.

**Q9 (budget). “800 million vectors, 200 GB of memory. Which index, and how do you win recall back?”** *(Listed as an interview topic.)* There are $200/0.8=250$ bytes per vector. With 768 numbers, even one byte per number does not fit, and the links of an HNSW alone take 128 to 256 bytes. So a graph in memory is impossible, and I use codes. One bit per number is 96 bytes. With identifier and corrections it is 112, or 90 GB together. The rest is for centres, the delta and a reserve. The remaining memory could also hold codes with 2 bits per number, 166 GB together, which are more precise, but then little is left for growth.

The full vectors lie on a disk, 1.2 TB. I win recall back in two places. If the right cell was not opened, I open more cells. If the right vector was read but its code was too inexact, I check more candidates, namely all that could still belong to the result according to the known error. To find out which of the two is the problem, I search once in the same cells with exact distances. The price is reads from the disk. For 300 checks and 0.1 milliseconds per round of 32 reads, this is one millisecond per query.

**Q10 (better recall). “You have recall 0.90 and need 0.97. The embedding model stays. What do you change, and what does it cost?”** *(Listed as an interview topic.)* First I find out *where* neighbours are lost, because each place has its own remedy. I search once with a very wide search and once with exact distances instead of codes. If the wide search finds them, I increase $ef$ or the number of cells. In our HNSW, going from 93 to 98.5 percent costs 58 percent more distance calculations. If exact distances find them, the codes lose them, so I check more candidates or use longer codes. This costs reads or memory.

If neither helps, the graph is badly connected, and I build it again with more links. This costs hours and memory: with $M=32$ instead of 16, 128 bytes more per vector. Before all this, I look at groups. Perhaps one group has 0.5 and all others 0.98, and then a repair for this group is cheaper than more work for all. And I ask what the 0.97 is for. If a ranking model follows, I test with some users whether *exact* search improves the final result at all.

**Q11 (vector database). “Design a vector database for many customers. Vectors are added, changed and deleted all the time, and each query has filters.”** *(Listed as an interview topic.)* I start with the promises and not with the index: a deleted or forbidden vector never appears, a stored one is not lost, and a new one is found within some seconds. Each of these leads to a part of the design. Because nothing may be lost, a write goes to a log on several machines before we answer. Because new vectors must be found soon, they go into a small delta that is searched completely. Because deleted ones may never appear, deletions and rights are checked at the end against the current state, so an old base can never show too much.

In the background, the delta is worked into the base, for which I take cells rather than a graph, because they are easier to change and to filter. For the filters, a planner estimates the allowed share: few allowed vectors are compared directly, otherwise the filter works inside the cells. Small customers get a collection of their own, which is only loaded when they are active, and large ones are divided into shards. One customer must not slow down the others, so each gets a limit for queries per second.

Then I calculate memory and reads per second for the numbers of the interviewer. At the end I describe the tests: the example with a deleted, a changed and a forbidden item, a crash at every moment of a write, and an hourly comparison with exact search for each large customer.

**Q12 (stream). “Write a program that returns the** $`k`$ **nearest vectors from a stream. What are time and memory?”** *(Listed as an interview topic.)* I keep a heap with the $k$ best, whose first entry is the worst of them. Each new distance is compared with it. If it is smaller, it replaces the first entry. The memory is $k$ entries, however long the stream is. The time is the calculation of the $N$ distances, plus about $\log k$ steps for each replacement.

Replacements become rare. If the order of the stream is random, the $i$-th vector is among the best $k$ of the first $i$ with probability $k/i$, because each place in the order is equally likely. The sum of $k/i$ from $k+1$ to $N$ is about $k\ln(N/k)$. For $k=10$ and a million vectors, these are about 115 replacements. So almost all the time goes into the distances, and I calculate them in blocks with one matrix operation. Then I name my tests: fewer vectors than $k$, an empty stream, equal distances, and a comparison with a complete sort. The first program of this chapter is the solution.

**Q13 (coding). “In a notebook, find the best documents for a query by cosine similarity. Explain the choice of the measure and how you would evaluate the result.”** *(Reported in outline: Harvey, PracHub, 2026.)* I scale all vectors to length 1 once. Then the cosine is an inner product, all similarities are one matrix product, and the order is the same as for the Euclidean distance. A complete sort of a million values is not needed. A partial sort finds the $k$-th best value in a time proportional to $N$.

There is a trap in equal values. A partial sort chooses arbitrarily among them, so two runs may return different documents. The program therefore takes *all* documents that are at least as good as the $k$-th value and orders these by similarity and then by number. A vector of zeros has no direction, and dividing by its length would give “not a number”, so it gets the similarity 0.

```python
import numpy as np
def best_documents(query, docs, k):
    """Numbers and cosines of the k best rows. Equal values: the smaller number first."""
    query, docs = np.asarray(query, float), np.atleast_2d(np.asarray(docs, float))
    if docs.shape[1] != len(query): raise ValueError("query and documents have different lengths")
    k = min(k, len(docs))
    if k < 1: return []
    size = np.linalg.norm(docs, axis=1) * np.linalg.norm(query)
    s = np.divide(docs @ query, size, out=np.zeros(len(docs)), where=size > 0)   # a vector of zeros gets the similarity 0
    limit = np.partition(s, len(s) - k)[len(s) - k]                            # the k-th best value, without a complete sort
    pool = np.flatnonzero(s >= limit)                                          # may be more than k, if values are equal
    return [(int(i), float(s[i])) for i in pool[np.lexsort((pool, -s[pool]))][:k]]
r15 = np.random.default_rng(8219); D19 = r15.integers(-2, 3, (5000, 6)); q19 = np.array([1, 0, 2, -1, 0, 1])       # small whole numbers: many equal values
norms = np.linalg.norm(D19, axis=1); full = np.where(norms > 0, D19 @ q19 / (np.maximum(norms, 1e-12) * np.linalg.norm(q19)), 0)
for k in (1, 10, 100, 5000): assert [i for i, _ in best_documents(q19, D19, k)] == sorted(range(5000), key=lambda i: (-full[i], i))[:k]
assert best_documents(q19, D19, 0) == [] and best_documents([0, 0], [[1, 2], [3, 4]], 1) == [(0, 0.0)]
print("agrees with a complete sort for k = 1, 10, 100 and 5,000; documents with the best value:", int((full == full.max()).sum()))
```

For the evaluation, I separate two questions. Without an approximate index, there is no recall of an *index* to measure. What matters is whether the documents answer the query. I need some queries with judged documents and calculate, for example, how many of the right ones are among the first ten, and at which place the first right one stands (Chapter 37). For legal texts, a missed document may be expensive, so I would weigh recall more than precision.

**Q14 (consistency). “An existing service stores, changes and deletes documents. Add semantic search with a vector store. Keep it small, but ready for production.”** *(Reported: Credit Genie, PracHub, 2025.)* The interesting part is not the search but that the same document now lives in two places. If the service writes to its database and then to the vector store, a crash between the two leaves them different forever.

So the service writes only to its own database, and in the *same transaction* it adds a line “document 17, version 4, changed” to a table of open tasks. (A transaction is a group of changes that the database stores either all together or not at all.) A background worker reads this table, calculates the vectors, stores them under stable names with the version, and marks the line as done. If the worker dies in the middle, the line is still open and is processed again, which does no harm, because the writes are idempotent. This pattern is called a **transactional outbox**. The search is therefore a few seconds behind. For deletions this is not acceptable, so each result is looked up in the main database before it is returned. This also gives the current rights.

The search returns an object with a list that may be empty but is always present, and each entry has a score and its data. For pages of results, I do not simply search again with a larger $k$, because the order can change between two calls. I take the best 200 once, keep the list for some minutes under a number, and serve pages from it. For errors: a time limit for each call, a few repetitions with growing pauses, and if the vector store does not answer, the ordinary keyword search, with a note that the result is reduced. I would also compare the two places every night and repair differences.

**Q15 (regression). “After last week’s release, the recall of our semantic search fell from 0.93 to 0.81. Find the cause.”** *(Listed as an interview topic.)* I look at each part of the chain with the parts before it held fixed. First I ask which recall fell. If it is the share of the *exact neighbours*, the index is the cause, and I compare its settings, the number of vectors, the age of the centres and each single shard with last week. If it is the share of *useful documents*, I run the same judged queries with exact search. If exact search is also worse, the vectors have changed.

Then I calculate the vectors of 100 fixed texts with the old and the new version of the service. They must be equal. Typical causes are small: another tokenizer, texts that are now cut after 256 tokens instead of 512, a missing scaling to length 1, or a prefix such as “query:” that the model expects and that was lost. If only part of the documents was calculated again, both kinds are now in the index, and the recall falls about by the share of the wrong ones. While I search, users get the old pair of model and index back. After the repair, the test with the 100 fixed texts becomes part of every release.

**Q16 (streaming updates). “Half of our vectors change every week. HNSW or cells?”** I would begin with cells, and I can say why. In a list, a change removes one entry and adds another. In a graph, each point is also a bridge. If half of all points are replaced per week, the links must be repaired all the time, and in our experiment simply cutting out 40 percent of the points lowered the recall from 0.93 to 0.81. A study with constant replacement in HNSW found 3 to 4 percent of unreachable points after 3,000 rounds.

But cells have their own problem: the data move, and the centres stay. So I divide cells that become too large and join those that become too small. If the time per query must be so short that only a graph is fast enough, there are graphs that repair their links at each deletion, and I would test one of them with *our* sequence of changes, and look at the recall after a month of changes and not after the first day.

## Exercises

**Exercise 82.1.** An IVF index has $N=10^8$ vectors and $C=10^4$ balanced cells. How many vectors are scanned with $n_{\text{probe}}=20$, and what fraction of exact-search work is that, including centroid comparisons?

*Solution.* A cell has $10^8/10^4=10{,}000$ vectors, so 20 cells have 200,000. The query is also compared with all 10,000 centres. Together these are 210,000 comparisons. Exact search needs 100 million, so this is $210{,}000/10^8=0.21$ percent. The formula for the best number of cells gives $\sqrt{10^8\cdot20}\approx45{,}000$. With so many cells, only 89,000 comparisons would be needed, if 20 cells were still enough.

**Exercise 82.2.** A 1,024-dimensional float32 vector is compressed with PQ using $m=128$ sub-vectors and 256 centroids each. What is the compression ratio, and how large is the distance table per query?

*Solution.* The vector has $1024\cdot4=4{,}096$ bytes. The code has one byte for each of the 128 pieces, because 256 entries need 8 bits. The ratio is $4096/128=32$. For each query, one distance is calculated for each piece and each entry, so the table has $128\cdot256=32{,}768$ numbers, or 131 KB with 4 bytes each. This fits into a cache of the processor, which is important, because it is read 128 times per stored vector. The catalogues hold 256 entries for each piece. All pieces together have 1,024 numbers of 4 bytes, so these are $256\cdot4096$ bytes, about 1 MB, once for the whole index. Identifiers and, if needed, the full vectors come on top.

**Exercise 82.3.** A filter passes 0.5% of items. How many candidates must a post-filtering search retrieve to return 20 results on average?

*Solution.* Of $n$ candidates, $0.005n$ are allowed on average, so $n=20/0.005=4{,}000$. But this is an average, and then the user gets fewer than 20 in about half of the cases. For 99 percent certainty, the binomial distribution demands about 6,300. This also assumes that the filter has nothing to do with the query. It is better to compare with all allowed vectors, as long as they are not too many: 0.5 percent of 10 million are only 50,000.

**Exercise 82.4.** Show that for unit vectors, ranking by Euclidean distance and by inner product are equivalent.

*Solution.* Write the squared distance as an inner product of the difference with itself and multiply out: $\Vert q-x\Vert^2=(q-x)\cdot(q-x)=q\cdot q-2q\cdot x+x\cdot x$. For unit vectors, $q\cdot q=x\cdot x=1$, so this is $2-2q\cdot x$. If $x$ has a larger inner product with $q$ than $y$, then its squared distance is smaller. Taking the square root does not change an order, because the root grows with its argument. So the best vector of one measure is the best of the other, and the same holds for every place.

**Exercise 82.5.** An HNSW index uses $M=32$ with 4-byte neighbour identifiers. Estimate the link memory per vector at the bottom layer and for $10^8$ vectors.

*Solution.* The bottom layer allows $2M=64$ links of 4 bytes, so 256 bytes per vector and $10^8\cdot256=25.6$ GB together. A point reaches layer 1 with probability $1/32$, layer 2 with $1/32^2$, and so on, and the sum is $1/31$. Each of these entries has at most 32 links, or 128 bytes. So the upper layers need $10^8/31\cdot128=0.4$ GB, less than 2 percent of the bottom layer. For planning, one counts only the bottom layer.

**Exercise 82.6.** An IVF index has 4 cells holding 70%, 10%, 10% and 10% of the vectors, and queries follow the data. By what factor does the cost of probing one cell exceed that of a balanced index?

*Solution.* A query falls into cell $i$ with the probability $p_i$, its share of the vectors, and then reads $p_iN$ vectors. The average is $N\sum_ip_i^2=N(0.49+0.01+0.01+0.01)=0.52N$. A balanced index with 4 cells reads $0.25N$. The factor is $0.52/0.25=2.08$. Almost all of it comes from the one large cell, which one should divide.

**Exercise 82.7.** A graph index has degree 32 and a filter passes 2% of items at random. What is the expected number of passing neighbours per node, with and without two-hop expansion, and what does that suggest?

*Solution.* Without expansion there are $32\cdot0.02=0.64$ allowed neighbours on average. This is less than one, so the walk dies out, and a search on allowed points only gets stuck. In two steps there are up to $32\cdot32=1{,}024$ points, of which $1024\cdot0.02=20$ are allowed. This is enough, but for each step 1,024 conditions must be checked. It pays only if the conditions lie in memory as lists of bits. If the allowed 2 percent are only some ten thousand vectors, it is simpler, exact, and probably faster to compare with all of them.

### More practice, from easy to hard

All questions, numbers and solutions below are ours. The label “interview topic” marks subjects that public interview reports or guides name.

**Exercise 82.8 (easy).** Let $q=(2,1)$, $a=(1,3)$ and $b=(3,0)$. Which vector is nearer by inner product, by distance and by cosine?

*Solution.* The inner products are 5 and 6, so $b$. The squared distances are $1+4=5$ and $1+1=2$, so $b$. The cosines are $5/(2.236\cdot3.162)=0.707$ and $6/(2.236\cdot3)=0.894$, so $b$ again. Here all agree.

**Exercise 82.9 (easy).** How much memory do 50 million vectors with 384 numbers need with 4 bytes, 1 byte and 1 bit per number?

*Solution.* There are $5\cdot10^7\cdot384=1.92\cdot10^{10}$ numbers. With 4 bytes each, these are 76.8 GB. With 1 byte, it is a quarter, 19.2 GB. With 1 bit, it is one thirty-second, 2.4 GB. Add 8 bytes per vector for the identifier, which are only 0.4 GB, but already a sixth of the one-bit codes.

**Exercise 82.10 (easy).** The true ten neighbours are A to J. An index returns A, B, C, D, E, F, G, K, L and M. What is the recall? Must the user notice the loss?

*Solution.* A to G are found, so 7 of 10, or 0.7. Whether the user notices depends on the distances. If K, L and M are almost as near as H, I and J, nobody notices, and only the strict count calls them errors. If they are much farther away, the end of the list looks bad. So report both, the recall and how much farther the found ones are.

**Exercise 82.11 (easy).** You have 300,000 vectors with 512 numbers of 4 bytes. Is an index needed?

*Solution.* They have $300{,}000\cdot512\cdot4=0.61$ GB. At 50 GB per second, one comparison with everything takes 12 milliseconds. For some queries per second this is fine, exact, and always up to date. The machine is fully busy at $1/0.0123=81$ queries per second, if each reads everything for itself. If queries arrive in groups, they can share the reading. Rounding to one byte per number makes it four times quicker. An index becomes useful only for much more traffic.

**Exercise 82.12 (easy).** After a change of the model, all best scores are around 0.05 instead of 0.8. What happened?

*Solution.* Probably the queries are calculated with the new model and the index still contains vectors of the old one. The axes of two models have nothing to do with each other, so all similarities are near zero, as between random directions. The repair is to take the old query model back at once, and to build an index with the new one. So that it cannot happen again, each query and each index carry the version of the model, and the search refuses different ones.

**Exercise 82.13 (medium).** Two catalogues: $(0,0),(2,2)$ for the first piece and $(1,0),(0,3)$ for the second. Encode $x=(1.8,2.1,0.2,2.5)$. Calculate the approximate and the exact squared distance to $q=(2,1,0,2)$.

*Solution.* For the first piece $(1.8,2.1)$, the squared distance to $(0,0)$ is $3.24+4.41=7.65$ and to $(2,2)$ it is $0.04+0.01=0.05$, so the second entry is chosen. For $(0.2,2.5)$, it is $0.64+6.25=6.89$ to $(1,0)$ and $0.04+0.25=0.29$ to $(0,3)$, so again the second. The code is “second, second”, which stands for $(2,2,0,3)$. The approximate distance to $q=(2,1,0,2)$ is $(0+1)+(0+1)=2$. The exact one is $0.2^2+1.1^2+0.2^2+0.5^2=0.04+1.21+0.04+0.25=1.54$.

**Exercise 82.14 (medium).** Calculate the best number of cells for 10 million vectors and $n_{\text{probe}}=10$ by the simple formula, and the number of comparisons. Compare with 1,000 and 100,000 cells.

*Solution.* The best number is $C=\sqrt{N\thinspace n_{\text{probe}}}=\sqrt{10^7\cdot10}=10{,}000$. Each cell then has 1,000 vectors, and there are $10{,}000+10\cdot1{,}000=20{,}000$ comparisons. With 1,000 cells: $1{,}000+10\cdot10{,}000=101{,}000$. With 100,000 cells: $100{,}000+10\cdot100=101{,}000$. A tenth and ten times the best number cost the same, because the two parts of the sum just change their roles. In practice, small cells need a larger $n_{\text{probe}}$ for the same recall, and the centres can be searched with an index of their own, which speaks for more cells.

**Exercise 82.15 (medium).** Use the rule for links. The new point is $(0,0)$ and the candidates are $(1,0)$, $(0,-1.2)$, $(1.5,0.5)$ and $(-2,0)$. Which are kept?

*Solution.* Go through them from near to far: their distances are 1, 1.2, 1.58 and 2. The first, $(1,0)$, is kept. $(0,-1.2)$ is 1.2 away from us and $\sqrt{1+1.44}=1.56$ from the first. We are nearer, so it is kept. $(1.5,0.5)$ is 1.58 from us and only $\sqrt{0.25+0.25}=0.71$ from the first, so it is dropped: one can reach it through $(1,0)$. $(-2,0)$ is 2 from us, 3 from the first and $\sqrt{4+1.44}=2.33$ from the second, so it is kept. The three links go right, down and left. If we had simply taken the three nearest, there would be no link to the left.

**Exercise 82.16 (medium).** In an HNSW with $M=16$, how many of 10 million points are expected in layers 1, 2 and 3 or higher? With which probability has a point the highest layer 0?

*Solution.* A point reaches layer $l$ or higher with probability $1/16^l$. So there are $10^7/16=625{,}000$ points in layer 1 or higher, $10^7/256=39{,}063$ in layer 2 or higher, and $10^7/4096=2{,}441$ in layer 3 or higher. Layer 1 contains all points that reach it, also those that go on, so 625,000 is its size. A point stays only in the bottom layer with probability $1-1/16=94$ percent.

**Exercise 82.17 (medium).** The one-bit code of a vector with 1,024 numbers has the cosine 0.80 with the vector. The estimated cosine to a query is 0.62. In which range does the true one lie, with three standard deviations? The tenth best vector is known to have at least 0.70. Must this one be checked?

*Solution.* The standard deviation is $\frac{\sqrt{1-0.8^2}}{0.8}\cdot\frac{\sqrt{1-0.62^2}}{\sqrt{1023}}=0.75\cdot0.785/31.98=0.0184$, where we have used the estimate 0.62 in place of the unknown true value. Three of them are 0.055, so the range is 0.565 to 0.675. Even the upper end is below 0.70, so this vector cannot reach the best ten (apart from the 0.3 percent of cases in which an error is larger than three standard deviations). It is not read from the disk.

**Exercise 82.18 (medium).** A filter allows 5 percent. How many candidates must be taken so that at least one of them is allowed with 99 percent probability? Which assumption is made?

*Solution.* The probability that none of $k$ candidates is allowed is $0.95^k$. It must be at most 0.01. Taking logarithms gives $k\ln0.95\le\ln0.01$. Dividing by the *negative* number $\ln0.95$ turns the sign around: $k\ge\ln0.01/\ln0.95=(-4.605)/(-0.0513)=89.8$, so 90. We assume that each candidate is allowed independently with 5 percent. If allowed vectors are rare near the query, as red boots among boots, many more are needed.

**Exercise 82.19 (medium).** A query opens 40 cells of 5,000 vectors with codes of 64 bytes. How many queries per second can a machine with 200 GB per second answer at most? What changes with 32-byte codes?

*Solution.* A query reads $40\cdot5{,}000=200{,}000$ codes of 64 bytes, or 12.8 MB. A machine that reads 200,000 MB per second can do this at most $200{,}000/12.8=15{,}600$ times per second. With 32 bytes it would be 31,250 queries, if the calculation keeps up. But shorter codes are less precise, so more full vectors must be read from the disk, and perhaps the disk becomes the limit. So compare the two at the same recall, and load the machine only to about 60 percent.

**Exercise 82.20 (medium).** An index has 30 percent tombstones. A search with $ef=50$ should return ten. How many living ones are among the 50 on average? What happens with 90 percent tombstones?

*Solution.* With 30 percent, $50\cdot0.7=35$ living ones are among the 50 on average. This is enough for ten. With 90 percent only 5 remain, so fewer than ten results come back, and the search has wasted most of its work. One would need $ef=100$ for ten on average and more for certainty. Long before this, for example at 20 percent, the graph should be repaired or built again. If many deletions belong to one group, for example a customer who left, the share *near a query* can already be much higher than the average.

**Exercise 82.21 (medium).** Two vectors have an angle of 45 degrees. With 8 random cuts per table and 10 tables, what is the probability that they share a box at least once?

*Solution.* One random cut separates the two vectors with probability $45/180$, so one bit agrees with probability $1-45/180=0.75$. All 8 bits agree with $0.75^8=0.100$. In all 10 tables, they are separated with $(1-0.100)^{10}=0.35$. So they share at least one box with probability 0.65. For more, take more tables (which costs memory) or fewer bits (which brings more strangers into each box).

**Exercise 82.22 (medium).** Audits on 1,000 queries with ten neighbours each show 9,300 found. Estimate the recall and its uncertainty. Why is the simple formula for 10,000 yes-or-no values too optimistic?

*Solution.* The recall is $9{,}300/10{,}000=0.93$. The formula for independent yes-or-no values gives $\sqrt{0.93\cdot0.07/10{,}000}=0.0026$. But the ten neighbours of one query are found or missed together, for example when a cell is not opened, so there is less information than in 10,000 independent values. Calculate the recall for each query and use the spread of these 1,000 values. If their standard deviation is 0.15, the standard error is $0.15/\sqrt{1000}=0.0047$, and the 95 percent interval is about 0.921 to 0.939. In addition, look at groups, because the average can hide a bad one.

**Exercise 82.23 (hard).** Show that a graph in which each point is linked with its $k$ nearest neighbours can consist of separate parts. Give an example with $k=2$ on a line. What is the smallest repair?

*Solution.* Take points at 0, 1, 2 and at 100, 101, 102. The two nearest of each lie in its own group, so no link connects the groups. A search that starts at 0 for the query 101 goes to 2 and stops there, because all links lead back. It returns 2, although three points are nearer. A larger $ef$ does not help, because all points that can be reached are already known. One link between the groups in both directions is enough for this example. The rule for the links creates it if a far candidate is offered: seen from 2, the point 1 is kept, and 100 is 98 away from 2 but 99 from 1. We are nearer, so 100 is kept too.

**Exercise 82.24 (hard).** You compare each of $n$ new images with $N$ old ones. The probability of a false match per pair is $f$, a share $p$ of the new ones are copies, and each copy is found with probability $h$. Give the share of right alarms. For $N=10^9$, $p=0.01$ and $h=0.95$, how small must $f$ be so that 90 percent of the alarms are right?

*Solution.* Among $n$ uploads, $np$ are copies, and $nph$ of them are found. These are the right alarms. Each upload is compared with $N$ pictures, so there are about $nNf$ false ones. The share of right alarms is $ph/(ph+Nf)$, and $n$ has disappeared. We need $ph/(ph+Nf)\ge0.9$, which means $Nf\le ph/9=0.0095/9=0.00106$, so $f\le1.06\cdot10^{-12}$. To show such a small probability by a test without a single error, one would need about $3/f=3\cdot10^{12}$ pairs. So no single threshold on a vector can be trusted here. A second check of another kind is necessary, for example of the geometry. If its errors are independent of the first, the probabilities multiply.

**Exercise 82.25 (hard).** Shards: the best 50 are wanted from 10 random shards. Each returns its best 10. Calculate the probability that one certain shard holds more than 10 of the best 50, and estimate it for at least one of the ten.

*Solution.* Each of the best 50 lies on a certain shard with probability 0.1. The number there is binomial with the mean 5 and the standard deviation $\sqrt{50\cdot0.1\cdot0.9}=2.1$. More than 10 has the probability 0.0094. The probability that *at least one* of ten shards has more is at most the sum of the ten probabilities, so about 9 percent. In these cases usually only one or two of the 50 are lost. So on average, the recall is hardly touched. With 15 per shard, the probability is below 0.0003 for all together. The ten shards then send 150 results instead of 500.

**Exercise 82.26 (hard).** Why is an inner product with vectors of different lengths dangerous for a graph index? Use an example, and name two remedies.

*Solution.* A very long vector has a large product with almost every query that has a positive angle to it. Take $(10,0)$ among vectors of length 1. For the query $(0.6,0.8)$, its product is 6, while a vector that points in exactly the direction of the query gives only 1. So long vectors appear in all results. In a graph they are neighbours of nearly every point, so all walks lead to them, and the paths to the others are missing. The rule for the links also compares distances, and with inner products a point is not even “nearest” to itself. If the length has no meaning, scale all to length 1. If it has a meaning, such as popularity, add the additional number from the beginning of this chapter that turns the product into a distance, and build the graph with this distance.

**Exercise 82.27 (hard, interview topic).** One million customers have 1,000 vectors each on average, and one has 50 million. On a day, 2 percent of the customers are active. Design the storage.

*Solution.* Together there are about 1.05 billion vectors. Suppose 1,024 numbers of 2 bytes, so 2 KB each, or 2.1 TB. Keeping all in memory wastes money, because 98 percent of the customers are not active. Store each customer separately in object storage, where 2.1 TB cost little.

For a customer with 1,000 vectors, load the 2 MB at the first query, keep them on a local disk or in memory, and compare with everything. No index is needed, any filter works, and nothing can leak between customers. The first query waits for one or two reads of 100 milliseconds, the next ones take less than one. Per day, 20,000 active customers bring only 40 GB, which fit into the memory of one machine.

The large customer has 100 GB and needs a real index with cells and codes, on fixed machines with a copy. Distribute the small customers over the machines by a hash of their name, so that each query of a customer reaches the machine that already holds their data, and move the busiest by hand. New vectors are first written to a log in the object storage, so that nothing is lost, and compared completely until they are sorted in. A customer who grows beyond some hundred thousand vectors gets an index automatically.

**Exercise 82.28 (hard, programming, interview topic).** Write a search for the $k$ nearest of a stream of vectors with little memory. What are time and memory? Which special cases do you test?

*Solution.* Keep a heap with the $k$ best so far, with the *worst* on top. For each new vector, calculate the distance. If the heap has fewer than $k$ entries, insert it. Otherwise, if the distance is smaller than that of the top, replace the top. The time is $O(Nd+N\log k)$ in the worst case. The memory is $O(k)$ for numbers and distances, and $O(kd)$ if the vectors themselves are returned. For speed, calculate the distances for blocks of vectors with one matrix product. Tests: fewer vectors than $k$, $k=0$, an empty stream, equal distances (order by the number, so that the result is always the same), a vector of zeros if the cosine is used, and a comparison with full sorting on random data. The first program of this chapter contains most of them.

**Exercise 82.29 (hard).** An agent asks for “papers that contradict this claim” with a vector search. The results all support the claim. Explain this and repair it.

*Solution.* A statement and its opposite use the same words and topics, so their vectors are near each other. The model was trained to answer “is it about the same?” and not “does it agree?”. So the nearest papers are about the claim, and most papers about a claim support it. Take the nearest 200, and let a second model read claim and paper together and decide “supports, contradicts, neither”. Such a model sees the word “not” in its context. Also let the agent write what a contradicting result would look like, for example “no effect of X on Y was found”, and search with this text. A better index does not help, because the exact neighbours are the wrong ones.

**Exercise 82.30 (hard, design).** The team wants to replace exact search on a GPU (30 million vectors with 768 numbers of 2 bytes) by HNSW on CPUs “because approximate search is faster”. Which numbers do you ask for?

*Solution.* The vectors have $3\cdot10^7\cdot1536=46$ GB and fit on one GPU. At 2,000 GB per second, one pass over them takes 23 milliseconds, and it can serve many queries together. But the calculation also counts: $3\cdot10^7\cdot768\cdot2=4.6\cdot10^{10}$ operations per query, or 0.92 milliseconds at $5\cdot10^{13}$ useful operations per second. So one GPU answers at most about 1,090 queries per second, exactly, and with changes visible at once.

So I ask: how many queries per second are there really, how long may one take, how often do vectors change, and which filters are used? With 50 queries per second and a limit of 5 milliseconds, HNSW is better, because even one pass is too slow. With 500 per second, a limit of 100 milliseconds and constantly changing vectors, the GPU is good. With 3,000 per second, exact search needs five GPUs at 60 percent load, and then I compare the prices per month. One byte per number instead of two would halve the reading. In both cases, I ask what happens when the single machine fails.

**Exercise 82.31 (easy).** A service answers “stored” after a new vector is in memory, and writes it to the disk one second later. What can go wrong, and what is the right order?

*Solution.* If the machine fails within this second, the vector is lost, although the user was told that it is stored. The right order is: write the change to the log, on more than one machine, then answer, then update the index in memory. The user waits some milliseconds longer. To keep this short, many changes are written together.

**Exercise 82.32 (easy).** The vector $(0.6,0,0.8)$ and the vector $(0.5,0.5,0.707)$ come from a Matryoshka model. Cut both after two numbers and compare them with the query $(1,0)$, once without and once with new scaling. What do you notice?

*Solution.* Both have length 1 before the cut. After it, they are $(0.6,0)$ and $(0.5,0.5)$. The products with the query are 0.6 and 0.5. With new scaling, the vectors are $(1,0)$ and $(0.707,0.707)$, and the products are 1 and 0.707. The order is the same here, but only the second pair are cosines: the first vector points exactly in the direction of the query. Without the scaling, a vector such as $(0.7,0.7)$, which points elsewhere, would get 0.7 and win against the first one.

**Exercise 82.33 (medium).** The recall of single queries has a standard deviation of 0.2. You want to notice a fall of the average by 0.02, and it should be three standard errors large. How many queries do you need? How many for a fall of 0.01?

*Solution.* The standard error is $0.2/\sqrt n$. It must be at most $0.02/3$, so $\sqrt n\ge3\cdot0.2/0.02=30$ and $n\ge900$. For half the fall, $\sqrt n$ must be twice as large and $n$ four times, so 3,600. If you compare two settings on the *same* queries, use the standard deviation of the differences, which is usually much smaller.

**Exercise 82.34 (medium).** An index has 400,000 cells for 2 billion vectors of 768 numbers. A query opens 40 cells. The codes with their additional numbers have 112 bytes. What is read per query from the codes and from the centres, if the centres are stored with 4 bytes per number? What do you change?

*Solution.* A cell has $2\cdot10^9/400{,}000=5{,}000$ vectors, so 200,000 codes with 22.4 MB are read. The centres have $400{,}000\cdot3{,}072$ bytes, or 1.23 GB, 55 times more. With one-bit codes of 96 bytes, the centres are 38 MB, still more than the codes. So the centres need an index of their own: a small graph over 400,000 points, or two levels, for example 600 upper centres with about 670 lower ones each.

**Exercise 82.35 (medium).** Two versions of a model give the vectors $(1,0)$ and $(0,1)$ (old) and $(0.6,0.8)$ and $(-0.8,0.6)$ (new) for the same two items. Find the rotation that turns new queries into the old space, and turn the new query $(0,1)$.

*Solution.* With the vectors as rows, we look for $W$ with $(0.6,0.8)\thinspace W=(1,0)$ and $(-0.8,0.6)\thinspace W=(0,1)$. The matrix of the new vectors is a rotation, so its inverse is its transpose, and $W$ is this transpose: its rows are $(0.6,-0.8)$ and $(0.8,0.6)$. Check: $0.6\cdot0.6+0.8\cdot0.8=1$ and $0.6\cdot(-0.8)+0.8\cdot0.6=0$. The query $(0,1)$ becomes the second row, $(0.8,0.6)$. The formula $W=UV^\top$ gives the same, because here $A^\top B=A^\top$ is already a rotation, and all its singular values are 1.

**Exercise 82.36 (medium).** You test a second check on 200,000 pairs of different pictures and find no false match. What can you say about its rate of errors? With 50 candidates for each of 10 million uploads per day, how many false alarms may there still be?

*Solution.* By the rule of three, the rate is below $3/200{,}000=1.5\cdot10^{-5}$ with 95 percent confidence. There are $5\cdot10^8$ checks per day, so up to 7,500 false alarms are still possible. If this is too many, a larger test is needed, and it must contain *hard* pairs, namely those that the vector search really delivers, and not random ones. The check was made for the hard ones, and on random pairs it looks better than it is.

**Exercise 82.37 (hard).** A video is played 25 percent faster in the copy. It shows the seconds 100 to 149 of the original. How do the hits look in the counting by shift, and how do you repair the method?

*Solution.* The copy has $50/1.25=40$ seconds. Its second $t$ shows the original second $100+1.25t$. The shift is $100+0.25t$ and grows from 100 to 110. So the 40 hits are spread over 11 different shifts, about four each, and this no longer stands out from chance. The repair is to test some speeds: for each speed $v$, count the values $s-vt$, rounded, where $s$ is the second in the library. For $v=1.25$, all hits fall on 100. Do this only for videos that already have several hits, because each additional speed is also an additional chance for a false line. Then raise the number of hits that is demanded, and check the winner by comparing the pictures directly.

**Exercise 82.38 (hard, design).** A graph index on one machine has 100 million vectors. Each night, 2 percent are replaced. After two months, the recall has fallen from 0.96 to 0.90, but the time per query is unchanged. Somebody proposes to double $ef$. Discuss this, and propose a plan.

*Solution.* Doubling $ef$ costs almost twice the time and helps only if the lost neighbours can still be reached. First I find out why they are lost. I count the points that cannot be reached and those with one or two incoming links. I calculate the recall separately for old and new vectors. And I search with a very large $ef$: if the recall stays at 0.90, the points are cut off, and no $ef$ brings them back.

After 60 nights, the number of replacements is $60\cdot2=120$ percent of the collection, so on average each vector was replaced once, and the graph now consists mostly of repairs. The plan: at once, a second index is built from the present data, tested against exact search, and put in place of the first. From then on, deletions are repaired by connecting the neighbours of the removed point, as in our program. The share of points with few incoming links is measured every night, and a new index is built when this share or the recall passes a limit. If building takes too long for this machine, cells may be the better structure for these data.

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
# Writing, one request, two models.
assert near([8.64e6 / 5e4, 3.6e5 / 5e4, 4 * 25, s(100 * .25 * .75), 100 * 4 * binom.sf(40, 100, .25), 100 * (1 - .99 ** 4)], [172.8, 7.2, 100, 4.33, .13, 3.94], .01)
assert near([25_000 * 96 / 1e6, 150_000 * 112 / 1e6, 19.2 / 10, 240 / 32 * .1, 50_000 * 112 / 1e6, 1e9 * 2048 / 1e12, 1e9 * 512 / 1e12], [2.4, 16.8, 1.92, .75, 5.6, 2.05, .512], .06)
A2, B2 = np.array([[0, 1.], [-1, 0]]), np.eye(2); U2, _, V2 = np.linalg.svd(A2.T @ B2); assert near(U2 @ V2, [[0, -1], [1, 0]]) and near(v(0, 1) @ (U2 @ V2), [1, 0])
A2 = np.array([[.6, .8], [-.8, .6]]); U2, _, V2 = np.linalg.svd(A2.T); assert near(U2 @ V2, [[.6, -.8], [.8, .6]]) and near(v(0, 1) @ (U2 @ V2), [.8, .6])
e = np.exp([8, 1, 7.]); assert near(e, [2981, 2.7, 1097], .5) and near(e / e.sum(), [.7306, .0007, .2688], 1e-4) and 390 < e[2] / e[1] < 410
# Reading or calculating; prices; measuring.
work = 3e7 * 768 * 2; assert near([3e7 * 1536 / 2e12 * 1e3, work / 5e13 * 1e3, 5e13 / work, 23.04 / .9216, 3000 / (.6 * 5e13 / work)], [23.04, .9216, 1085, 25, 4.61], .1)
assert near([2048 * 2, 2048 * .08, 2048 * .02, 1e9 * 1536 / 1e10, .8 * .95, .9 + .05], [4096, 163.8, 41, 153.6, .76, .95], .1) and near([s(.977 * .023 / 1e4), .15 / s(500), (3 * .15 / .01) ** 2], [.0015, .0067, 2025], 1e-4)
# Capacity and copies.
q1, q2 = .056 + 1e5 * 1536 / 1e9, .056 + 1e5 * 96 / 1e9; assert near([q1 * 1e3, q2 * 1e3, 200 / q1, 200 / q2, 2000 / (.6 * 200 / q2)], [209.6, 65.6, 954, 3049, 1.09], .6)
assert near([2 * 1792 * 2, 3 * 112 * 2 + 3 * 1536 * .08, 6e5 / 2 / 5e5], [7168, 1041, .6], 1)
assert near([.95 ** 0 * math.exp(-3), 3e-6 * 5e9, 3 / 2500, 500 * 6 * 48 / 1e3, 144 / 3 / 200, 144 / 2 / 200, 365 * 1e7 / 1e9, 3000 / 600], [.0498, 15000, .0012, 144, .24, .36, 3.65, 5], 1e-3)
# Answers and new exercises.
assert near([25e9 * .001 * 2e4 / 1e9, 500 / 120, 100 / 120, 200 / .8, 8e8 * 208 / 1e9, 10 * math.log(1e5)], [500, 4.17, .83, 250, 166.4, 115.1], .05) and near([1 / .012288], [81.4], .1)
assert near([(3 * .2 / .02) ** 2, (3 * .2 / .01) ** 2, 2e5 * 112 / 1e6, 4e5 * 3072 / 1e9, 1.2288e9 / 22.4e6, 4e5 * 96 / 1e6, 4e5 / 600], [900, 3600, 22.4, 1.23, 54.9, 38.4, 667], .5)
assert near([3 / 2e5 * 5e8, 50 / 1.25, 100 + .25 * 39, 1.05e9 * 2048 / 1e12, 2e4 * 2.048 / 1e3], [7500, 40, 109.75, 2.15, 41], .1) and near([L(v(0, -1.2), v(1, 0)), L(v(-2, 0), v(0, -1.2)), .52 / .25], [1.56, 2.33, 2.08])
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### Approximate nearest-neighbor recall

**Fundamentals.** The exact nearest-neighbor set has ten identifiers. An approximate search returns six of them in its top ten. What is recall at ten?

**Follow-up.** A new index configuration raises average recall but doubles p99 latency. Give a comparison that lets a designer choose an operating point.

### Worked solutions

**Fundamentals.** It is $6/10=0.6$. The ten exact neighbours are the reference, and it does not matter in which order the six appear. One query says little, so the value is averaged over many queries.

**Follow-up.** For the same queries on the same machine, measure several settings of each configuration: recall, queries per second, median and 99th percentile under the expected load, memory, and time to build. Draw recall against the 99th percentile, one curve per configuration. If one curve lies above the other everywhere, the choice is clear. If they cross, the required time decides: at a limit of 10 milliseconds one may be better and at 30 the other. Look separately at hard groups, such as queries with strong filters. And ask whether the additional recall changes the final result for the user, because otherwise the doubled time buys nothing.

## Further reading

Hervé Jégou, Matthijs Douze and Cordelia Schmid, "Product quantization for nearest neighbor search" (IEEE TPAMI 2011). Yury Malkov and Dmitry Yashunin, "Efficient and robust approximate nearest neighbor search using hierarchical navigable small world graphs" (IEEE TPAMI 2018). Suhas Jayaram Subramanya et al., "DiskANN: fast accurate billion-point nearest neighbor search on a single node" (NeurIPS 2019). Ruiqi Guo et al., "Accelerating large-scale inference with anisotropic vector quantization" (ScaNN, ICML 2020). Jeff Johnson, Matthijs Douze and Hervé Jégou, "Billion-scale similarity search with GPUs" (FAISS, 2017), and Matthijs Douze et al., "The Faiss library" (2024). Anshumali Shrivastava and Ping Li, "Asymmetric LSH for sublinear time maximum inner product search" (NeurIPS 2014), introduces the MIPS-to-L2 transformation. Liana Patel et al., "ACORN: performant and predicate-agnostic search over vector embeddings and structured data" (SIGMOD 2024), addresses filtered search. The ANN-Benchmarks project compares implementations. Chapter 34 introduces the retrieval models whose embeddings these indexes serve. Kevin Beyer et al., "When is 'nearest neighbor' meaningful?" (ICDT 1999); Alexandr Andoni and Piotr Indyk, "Near-optimal hashing algorithms for approximate nearest neighbor in high dimensions" (CACM 2008); Jon Kleinberg, "The small-world phenomenon: an algorithmic perspective" (STOC 2000); Piotr Indyk and Haike Xu, "Worst-case performance of popular approximate nearest neighbor search implementations" (NeurIPS 2023); Jianyang Gao and Cheng Long, "RaBitQ" (SIGMOD 2024); Liana Patel et al., "ACORN" (SIGMOD 2024); Hiroyuki Ootomo et al., "CAGRA" (2023).

**Primary course material (Appendix E).** [D09: Vector search: HNSW and the Faiss library](source:D09).

*Added in December 2026.*

Read as full pages: turbopuffer, [ANN v3](https://turbopuffer.com/blog/ann-v3) (2026) and its [architecture](https://turbopuffer.com/docs/architecture), the source of the bandwidths, times and prices per GB in the section on hardware.

Read as abstracts, in some cases with a search in the full text for the statement that is quoted. *Codes:* Gao and Long, [RaBitQ](https://arxiv.org/abs/2405.12497) (2024), and its [extension to several bits](https://arxiv.org/abs/2409.09913) (2024); Elastic, [RaBitQ binary quantization 101](https://www.elastic.co/search-labs/blog/rabitq-explainer-101). *Graphs:* Indyk and Xu, [Worst-case performance of popular approximate nearest neighbor search implementations](https://arxiv.org/abs/2310.19126) (2023); Munyampirwa, Lakshman and Coleman, [Down with the hierarchy: the “H” in HNSW stands for “hubs”](https://arxiv.org/abs/2412.01940) (2025 version); [OOD-DiskANN](https://arxiv.org/abs/2211.12850) (2022) and [RoarGraph](https://arxiv.org/abs/2408.08933) (2024) for queries that look different from the data. *Changes:* [Enhancing HNSW index for real-time updates](https://arxiv.org/abs/2407.07871) (2024), the source of the 3 to 4 percent of unreachable points; Singh et al., [FreshDiskANN](https://arxiv.org/abs/2105.09613) (2021); Xu et al., [IP-DiskANN](https://arxiv.org/abs/2502.13826) (2025); [CleANN](https://arxiv.org/abs/2507.19802) (2025); Xu et al., [SPFresh](https://arxiv.org/abs/2410.14452) (2023). *Filters:* Patel et al., [ACORN](https://arxiv.org/abs/2403.04871) (2024); [Filtered approximate nearest neighbor search in vector databases](https://arxiv.org/abs/2602.11443), [An in-depth study of filter-agnostic vector search on a PostgreSQL database system](https://arxiv.org/abs/2603.23710), [RNSG](https://arxiv.org/abs/2603.12913) and [FROG](https://arxiv.org/abs/2608.16491) (all 2026). *Graphics processors:* [CAGRA](https://arxiv.org/abs/2308.15136) (2023) and [FusionANNS](https://arxiv.org/abs/2409.16576) (2024). *Models and their change:* [Matryoshka representation learning](https://arxiv.org/abs/2205.13147) (2022); Shen et al., [backward-compatible representation learning](https://arxiv.org/abs/2003.11942) (2020); [Drift-Adapter](https://arxiv.org/abs/2509.23471) (2025); [MUVERA](https://arxiv.org/abs/2405.19504) (2024); Xiong et al., [ANCE](https://arxiv.org/abs/2007.00808) (2021); [RocketQA](https://arxiv.org/abs/2010.08191) (2021); Pizzi et al., [SSCD](https://arxiv.org/abs/2202.10261) (2022). *Privacy:* Morris et al., [Text embeddings reveal (almost) as much as text](https://arxiv.org/abs/2310.06816) (2023). *Search by agents:* [Is grep all you need?](https://arxiv.org/abs/2605.15184) and [Deep agentic search for repository-level code question answering](https://arxiv.org/abs/2608.01507) (both 2026). None of the measurements in these papers was repeated here.

The questions marked as reported come from PracHub: [near-duplicate detection](https://prachub.com/interview-questions/design-an-image-video-near-duplicate-detection-system) (OpenAI), [places on a map](https://prachub.com/interview-questions/design-real-time-top-k-poi-retrieval-on-maps) (Snapchat), [embedding creation and vector search](https://prachub.com/interview-questions/write-pseudocode-for-embedding-creation-and-vector-search) (Nike), [retrieval with cosine similarity in a notebook](https://prachub.com/interview-questions/embedding-retrieval-with-cosine-similarity-in-a-notebook-and-choosing-the-metric) (Harvey) and [a semantic search service with Chroma](https://prachub.com/interview-questions/integrate-chroma-and-design-semantic-search-api) (Credit Genie). For Nike and Harvey, only a summary was visible, which is why they are marked “in outline”. Their origin was not verified, and the wording here is ours. The questions listed as interview topics follow a [guide by techinterview.org](https://www.techinterview.org/post/3233476175/vector-database-interview-hnsw-ivf-recall/) and a [guide by PracHub](https://prachub.com/resources/vector-database-interview-questions-hnsw-ivf-filtering-and-recall-vs-latency) that name no companies for them.

