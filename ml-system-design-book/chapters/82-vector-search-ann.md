# Vector search and approximate nearest-neighbour index engineering

A query vector represents a document or product the user is looking for. Finding its closest matches sounds like a single operation. At catalogue scale, the service must decide how many vectors to examine, what to do when an item changes, and how to check that the returned neighbours are both current and eligible.

Start with an exact answer on a small collection. That gives you a reference when you choose an approximate index, change its tuning or rebuild it. Then measure what the index saves in memory or time and which true neighbours it misses.

## Similarity and the cost of exact search

Three similarity measures are common: **inner product** $q^\top x$ (maximum inner product search, MIPS, used by dot-product two-tower models), **cosine similarity** (inner product of normalized vectors), and **Euclidean distance** $\Vert q-x\Vert$. For unit vectors they are equivalent: $\Vert q-x\Vert^2=2-2q^\top x$. MIPS with unnormalized vectors can be reduced to Euclidean search by augmenting each stored vector with one coordinate, $\tilde x=[x,\sqrt{M^2-\Vert x\Vert^2}]$ with $M=\max\Vert x\Vert$, and the query with a zero, $\tilde q=[q,0]$; then $\Vert\tilde q-\tilde x\Vert^2=\Vert q\Vert^2+M^2-2q^\top x$, which orders items by inner product. Which measure the index uses must match how the embedding model was trained.

**Exact search** computes the similarity to all $N$ vectors of dimension $d$: $Nd$ multiply-adds per query and $N d b$ bytes of memory for $b$ bytes per component. For $N=10^9$, $d=768$ and 16-bit components, that is $7.7\times10^{11}$ operations and 1.5 TB per query, which is impossible at interactive rates. For $N=10^6$, it is $7.7\times10^8$ operations, a millisecond on an accelerator as a matrix–vector product, and entirely reasonable. **Exact search is appropriate** for small collections, for re-ranking a candidate set, for building ground truth for recall measurement, and on accelerators for collections up to tens of millions with batched queries. Approximation is needed beyond that.

## Why approximate search works at all

Nearest-neighbour search in high dimension has a well-known obstacle. If the coordinates of data and query vectors are independent with finite variance, the squared distance $\Vert x-q\Vert^2$ is a sum of $d$ independent terms, so its mean grows like $d$ while its standard deviation grows only like $\sqrt d$; the relative spread of distances shrinks like $1/\sqrt d$, and the ratio of the farthest to the nearest distance tends to one (Beyer et al., 1999). When every point is almost equally far from the query, "nearest" carries little information and no index can find it cheaply: partitioning methods must visit most cells, and graph methods have no gradient to follow. Approximate search works in practice because learned embeddings are not like this. Their **intrinsic dimension**, the number of directions along which the data actually vary, is much smaller than the ambient dimension, so distances in the data behave as they would in that lower dimension. Theory gives the same picture from the other side: locality-sensitive hashing answers a $c$-approximate query in time about $n^{\rho}$ with $\rho\approx1/c^2$ for Euclidean distance (Andoni and Indyk, 2008), and the worst-case guarantees for graph indexes discussed below hold for data of bounded intrinsic (doubling) dimension.

The laboratory embeds 20,000 points in 128 dimensions with intrinsic dimension 4, 16 or 128. The typical ratio of the median distance to the nearest-neighbour distance is 9.49, 2.31 and 1.27, and an IVF index probing 4 of 100 cells reaches a recall at 10 of 0.985, 0.561 and 0.166 on the three data sets, with the same ambient dimension, index and cost. The diagnostic follows: measure the intrinsic dimension or, more directly, the contrast between nearest and typical distances on a sample of real queries; low contrast predicts that every index will need a large search budget, and it is a property of the embedding model, not of the index. A related symptom is **hubness**: in high intrinsic dimension a few points appear in very many neighbour lists, and graph indexes and recommenders built on such embeddings over-retrieve them.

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

## Inverted-file indexes

An **inverted-file (IVF)** index clusters the vectors with $k$-means into $C$ cells and stores each vector in the list of its nearest centroid. A query computes its distance to the $C$ centroids, visits the $n_{\text{probe}}$ nearest cells, and searches their vectors exactly. With balanced cells, the cost per query is about

```math
C\thinspace d+n_{\text{probe}}\thinspace\frac{N}{C}\thinspace d,
```

minimized near $C\approx\sqrt{N\thinspace n_{\text{probe}}}$; common choices are $C$ between $\sqrt N$ and $16\sqrt N$. **Recall** depends on $n_{\text{probe}}$: a query's true neighbours may lie in cells whose centroids are not among the nearest, especially for queries near cell boundaries, so recall rises with $n_{\text{probe}}$ and cost rises linearly. IVF is simple, memory-efficient (no per-vector overhead beyond the list assignment), easy to shard by cell, and supports insertions (assign to the nearest centroid) and deletions. Its weaknesses are the recall loss at boundaries, the cost of retraining centroids when the data distribution drifts (stale clustering degrades recall and balance), and unbalanced cells when data is clustered.

### The cost of unbalanced cells, and why centroids must be retrained

The cost formula above assumes balanced cells. In general, if cell $i$ holds $n_i$ vectors and a query falls into it with probability $p_i$, probing one cell scans $\sum_ip_in_i$ vectors on average. When queries follow the data distribution, $p_i\approx n_i/N$, and

```math
\mathbb E[\text{scanned}]\approx\sum_i\frac{n_i^2}{N}=\frac{N}{C}\cdot C\sum_i\Big(\frac{n_i}{N}\Big)^2,
```

so the **imbalance factor** $C\sum_i(n_i/N)^2$, which equals one for perfectly balanced cells and grows with their spread, multiplies the cost. Large cells cost twice: they hold more vectors and receive more queries. Imbalance arises from data that k-means splits poorly, and above all from **drift**: centroids trained on last month's data leave new regions of the space to a few cells that absorb all the new vectors. The laboratory trains 64 centroids on data from 48 clusters and then adds 16 new clusters holding 30% of the vectors and queries. The largest cell grows to 2,667 vectors against a balanced 625, a query scans 916 vectors instead of 625, and the measured imbalance factor of 1.47 matches the prediction of 1.44; retraining the centroids on current data brings the factor back to 1.03 (641 vectors scanned). This is the mechanism behind the recall drift of Q2 below, and it is why IVF indexes monitor cell sizes and retrain centroids on a schedule rather than only appending to cells.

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

## Product quantization

Memory, not computation, often limits large indexes. **Product quantization (PQ)** compresses vectors by splitting each into $m$ sub-vectors of dimension $d/m$ and quantizing each sub-vector with its own codebook of $K$ centroids (usually $K=256$, one byte per sub-vector). A vector is stored as $m$ bytes, so a 768-dimensional 32-bit vector (3,072 bytes) compressed with $m=96$ takes 96 bytes, a 32-fold reduction. Distances are computed by **asymmetric distance computation**: for a query, precompute a table of the distances between each query sub-vector and each of the $K$ centroids of that sub-space ($m\times K$ entries), then the approximate distance to any stored vector is the sum of $m$ table lookups. This is fast and cache-friendly.

The compression introduces **quantization error**: the approximate distances differ from the true ones, so the top results by approximate distance may differ from the true top results. The standard remedy is **re-ranking**: retrieve a larger candidate set (say 100–1,000) by PQ distance and re-rank it with exact distances computed from full-precision vectors stored elsewhere (in memory, on SSD, or fetched from another tier). **Optimized PQ** learns a rotation that balances variance across sub-spaces, reducing error; **residual quantization** in **IVF-PQ** encodes each vector's residual from its cell centroid rather than the vector itself, which is more accurate because residuals are smaller and more uniform; **anisotropic quantization** (ScaNN) penalizes quantization error parallel to the vector more than orthogonal error, because parallel error changes inner products more, which improves MIPS recall. Scalar quantization (8-bit or 4-bit per dimension) is a simpler alternative with less compression and less error.

### How deep to re-rank: the error that matters is local

The re-ranking depth $R$ can be predicted from the structure of the quantization error. With asymmetric distances, the query is exact and the stored vector $x$ is replaced by its code $\hat x=x+r$, so the estimated squared distance is

```math
\Vert q-\hat x\Vert^2=\Vert q-x\Vert^2+2(x-q)^\top r+\Vert r\Vert^2 .
```

The error has a part that does not depend on the query ($\Vert r\Vert^2$, a per-item bias) and a part proportional to the distance $\Vert x-q\Vert$. Items far from the query therefore have large errors, but they never compete for the top $k$; what decides recall is the error among the items whose true distances are close to that of the $k$-th neighbour. If those errors behave like independent noise with standard deviation $\sigma_{\text{loc}}$, a true neighbour is displaced from the top $R$ only by items whose true distance is within a few $\sigma_{\text{loc}}$ of its own, and the depth needed is roughly the number of such items, which grows with the local density of the data and with $\sigma_{\text{loc}}$.

The laboratory quantizes 20,000 vectors of dimension 64 (intrinsic dimension 16) with 16 or 8 sub-quantizers of 256 centroids each (16 or 8 bytes per vector). With 16 bytes, the error's standard deviation over all items is 2.44 but only 0.88 among each query's 200 nearest items, against a squared distance of 8.80 to the 10th neighbour; recall at 10 is 0.717 without re-ranking beyond the top 10, 0.997 when the top 50 are re-ranked and 1.000 at 200. A model that adds independent noise with the local standard deviation to the true distances predicts 0.707, 0.994 and 1.000. With 8 bytes the local error is 1.48 and recall is 0.493, 0.907 and 1.000 (model 0.531, 0.938 and 1.000). A model using the global error spread would predict far deeper re-ranking than needed. The practical procedure is to measure the error of the codes on the near neighbours of sample queries and choose $R$ from it, rather than from the average reconstruction error, and to remember that the bias term $\Vert r\Vert^2$ can be stored per item and subtracted. Score-aware quantization (ScaNN) and RaBitQ, which make the error small exactly where it changes rankings or bound it with a guarantee, are derived in Chapter 34 of the ML book.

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

## Graph indexes

**Graph-based** indexes connect each vector to some of its near neighbours and answer queries by **greedy search** on the graph: start from an entry point, repeatedly move to the neighbour closest to the query, and stop when no neighbour is closer, keeping a beam of the best candidates found (size $ef$, the search breadth). **HNSW** (hierarchical navigable small world) builds several layers: the top layers are sparse, containing few vectors with long-range links, and the bottom layer contains all vectors with short-range links; a search descends greedily through the layers, using the sparse ones to get close quickly and the dense one to refine. Its parameters are $M$, the number of links per node, $ef_{\text{construction}}$, the beam width during building (higher gives a better graph and slower build), and $ef_{\text{search}}$, the beam width at query time, which trades recall for latency. Empirically, search cost grows roughly logarithmically with $N$ at fixed recall.

Graph indexes give the best recall–latency trade-off for in-memory search on CPUs, with recall above 0.95 at sub-millisecond latency for millions of vectors. Their costs are memory (links take about $2M\times4$ bytes per vector at the bottom layer, plus full vectors unless combined with compression), slow builds, and awkward deletions: removing a node breaks paths through it, so deletions are marked as tombstones that are skipped during search, and the graph is rebuilt or repaired periodically. Insertions are supported natively. **Vamana/DiskANN** builds a graph designed for search on SSD: compressed (PQ) vectors in memory guide the traversal, and full-precision vectors and adjacency lists are read from SSD for the nodes visited, which allows billion-scale indexes on a single machine with a few milliseconds of latency.

### Why greedy search on a graph finds neighbours, and when it cannot

Greedy search moves to whichever neighbour is closer to the query and stops when none is. It succeeds only if the graph is **navigable**: from any start, there is always a neighbour closer to the target, until the target's neighbourhood is reached. A graph that links each point only to its $k$ nearest neighbours is not navigable in general. It is locally accurate but has no edges between separated regions, so search from an entry point in one cluster stalls in a local minimum there, and when the data have well-separated clusters the $k$-NN graph may even be disconnected. Navigability needs a mixture of short edges, for accuracy near the target, and long edges, to cross the space quickly. Kleinberg (2000) made this precise for lattices: when each node has one long-range link to a node at distance $\ell$ with probability proportional to $\ell^{-r}$, greedy routing takes a polylogarithmic number of steps if $r$ equals the dimension and polynomially many otherwise. HNSW supplies long links through its hierarchy, whose upper layers contain exponentially fewer nodes and therefore longer edges, so that search descends from coarse to fine in about $\log N$ layers.

DiskANN (Vamana) and NSG obtain navigability in one layer by **pruning** a candidate list that contains both near and far nodes, with the rule of DiskANN's RobustPrune: process candidates $c$ in increasing distance from $p$; keep $c$ as a neighbour, and discard every remaining candidate $c'$ with $\alpha\thinspace d(c,c')\le d(p,c')$, which $c$ already "covers". With $\alpha=1$ this keeps an edge only in directions not served by a closer neighbour, giving a sparse graph close to the relative neighbourhood graph; with $\alpha>1$ more edges survive, and each greedy step can be shown to reduce the distance to the target by a factor related to $\alpha$, which shortens paths (fewer disk reads in DiskANN). The theory has limits: Indyk and Xu (2023) prove that the slow-preprocessing version of DiskANN answers queries with a constant approximation ratio in polylogarithmic time on data of bounded intrinsic dimension, but construct instances on which HNSW, NSG and the fast-preprocessing DiskANN need a number of steps linear in $N$ before reaching any of the five nearest neighbours (abstract). Graph indexes are therefore well understood heuristics with guarantees only for a slow variant on benign data, which is one reason recall audits against exact search are mandatory.

The laboratory builds four graphs of maximum degree 16 on 4,000 points in 30 well-separated clusters and searches them from a fixed entry point with a beam of 32. The 16-nearest-neighbour graph reaches a recall at 10 of only 0.035, because search never leaves the entry's cluster; pruning a candidate list of near nodes only gives the same 0.035. Pruning candidate lists that also contain random far nodes (standing in for the far nodes DiskANN meets on its construction search paths) gives recall 1.000 with $\alpha=1.0$ (mean degree 9.86, 204 distance computations per query) and with $\alpha=1.2$ (degree 15.91, 232 computations). What makes the graph navigable is the presence of long edges that survive pruning, not the value of $\alpha$; in this in-memory setting the extra edges kept by $\alpha=1.2$ only add computations, while on disk, where each expanded node costs a random read, shorter paths matter more.

For a disk-resident index the cost model is in reads, not distance computations: DiskANN keeps compressed vectors in memory for routing and stores each node's full vector and adjacency list in one disk block, so a query that expands $h$ nodes with a beam of width $W$ issues about $h/W$ rounds of parallel reads. With $h=40$, $W=4$ and 100 µs per read round, that is about 1 ms, plus the exact re-ranking of the final candidates from the full vectors already read.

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

## Choosing an index

The choice depends on the collection size, memory budget, latency target, recall target, update rate, and hardware.

| Situation | Typical choice |
|---|---|
| Up to about $10^6$ vectors, or re-ranking a candidate set | Exact search (on CPU with SIMD, or GPU) |
| $10^6$–$`10^8`$ vectors in memory, low latency, single queries on CPU | HNSW, possibly with scalar quantization |
| $10^8$–$`10^{10}`$ vectors, memory-limited | IVF-PQ with re-ranking, or DiskANN on SSD |
| High throughput with batched queries on accelerators | GPU brute force or GPU IVF-PQ |
| Frequent inserts and deletes | HNSW or IVF with a delta index and periodic rebuilds |
| Many filtered queries with selective filters | Partitioned indexes or filter-aware graph search |

The key trade-offs are recall against latency (controlled at query time by $n_{\text{probe}}$ or $ef_{\text{search}}$), memory against recall (controlled by compression), and build time and update cost against search efficiency. Recall targets should be set from the end-to-end effect: a retriever with 0.95 recall of the exact top 100 may lose nothing measurable downstream if the ranker rarely selects the missed items, while a retriever for exact deduplication needs near-perfect recall.

## Filtering

Most production queries carry **metadata filters**: in stock, in the user's region, in a given category, owned by this tenant, visible to this user, published in the last week. How filters are combined with ANN search matters greatly.

**Post-filtering** retrieves the top $k'$ by similarity and then removes items failing the filter. It is simple, but if the filter passes a fraction $s$ (its selectivity) of items, about $k/s$ candidates are needed to keep $k$, so selective filters (one tenant among thousands, $s=0.001$) make post-filtering fail: it returns too few results or none. **Pre-filtering** first finds the items passing the filter and searches only them, exactly if few, which is efficient for selective filters and wasteful for broad ones. **In-filter search** checks the filter during graph traversal or list scanning, skipping non-matching items while still using them to navigate (filter-aware HNSW variants such as ACORN add links to keep the graph navigable under filters). **Partitioning** by a frequently filtered attribute (a separate index per tenant, per region, or per language) makes the most common filters free and provides isolation, at the cost of many small indexes. Practical systems choose per query based on estimated selectivity, using pre-filtering for selective filters and post-filtering with over-fetching for broad ones. The laboratory demonstrates the post-filtering failure.

**Permission filtering** in enterprise retrieval (only documents the user may see) is a security boundary, not a relevance feature: it must be exact, applied to every result, and checked against a strongly consistent permission source (Chapter 88). Partitioning by tenant is the safest design for tenant isolation.

### Filtering inside a graph: percolation and two-hop expansion

Post-filtering's failure can be stated as a binomial tail: if a filter passes a fraction $s$ of items independently of their position, retrieving $k'$ candidates leaves a number of passing items distributed as $\mathrm{Bin}(k',s)$, and keeping at least $k$ of them with probability 0.99 needs $k'$ with $P(\mathrm{Bin}(k',s)\ge k)\ge0.99$: for $k=10$ that is 183 candidates at $s=0.1$ and 1,874 at $s=0.01$, nearly twice the naive $k/s$. Filtering **inside** a graph search, by refusing to step on nodes that fail the predicate, fails differently. The search can only move through the subgraph induced by passing nodes, and a node of degree $R$ keeps about $Rs$ passing neighbours. A random subgraph has a large connected component only when this expected degree exceeds a threshold of order one (the percolation threshold of a branching process), and navigability needs well above that; graphs built from local neighbourhoods, whose edges cluster, lose connectivity sooner than random graphs of the same degree. Below the threshold the search is trapped in a small component around its entry point. ACORN's remedy is **two-hop expansion**: from a node, consider passing nodes among both its neighbours and its neighbours' neighbours, which raises the effective degree to about $R^2s$ and restores connectivity for much more selective filters, at the cost of more distance computations (and ACORN also builds denser graphs so that the predicate subgraph stays navigable).

The laboratory applies random filters to the pruned graph above ($\alpha=1.2$, degree up to 16). At selectivity 0.3, 97% of passing nodes are reachable from the entry through passing nodes; post-filtering a beam of 32 reaches recall 0.840, in-graph filtering 0.729 and two-hop expansion 1.000 (232, 106 and 309 distance computations). At selectivity 0.1 essentially no passing node is reachable from the entry, and recall is 0.323 for post-filtering, 0.004 in-graph and 0.965 with two hops (128 computations). At selectivity 0.03 the figures are 0.087, 0.009 and 0.742. Together with the regimes described above this gives the design rule: post-filter at high selectivity, use two-hop or predicate-aware graphs at moderate selectivity, and switch to a pre-filtered exact scan, or to a partition built for the attribute, when the passing set is small enough to scan.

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

## Sharding and replication

When an index exceeds a machine's memory or throughput, it is **sharded**. With **random (or hash) sharding**, each shard holds a random subset of vectors and its own index; every query goes to every shard, each returns its local top $k$, and an aggregator merges them. Recall is preserved, load is balanced, and shards are independent, but every query fans out to all shards, with the tail-latency effects of Chapter 69. With **partition-based sharding**, shards hold whole IVF cells or clusters, and a query is routed only to the shards holding its nearest cells; fan-out falls, but popular regions of the space create hot shards, and routing errors lose recall. Most large deployments use random sharding with replication for throughput and fault tolerance, hedging requests to slow replicas and returning partial results under strict deadlines. Within a shard, multiple index replicas serve read traffic, and index updates are applied to all replicas.

## Freshness and deletion

Indexes are built in batch, but new items must be searchable quickly. The standard pattern is **base plus delta**: a large, optimized base index rebuilt periodically (daily or weekly), plus a small delta index of items added since the build, searched in parallel and merged. The delta is small enough for exact search or a quickly updated HNSW. **Deletions** and updates are applied as tombstones (a deleted-ID set checked during search or merge), so that a deleted item disappears immediately even though its vector remains in the base until the next rebuild. **Upserts** (changed embeddings for existing items) delete the old entry and insert the new one into the delta. At each rebuild, the delta and tombstones are folded into the new base. Deletions that matter for privacy or legal reasons (a user's data, a removed document) must also be removed from caches and replicas, and the next rebuild must not reintroduce them from stale sources.

### Practice with a fresh index update

A base snapshot contains items A, B and C. Since the snapshot, A was deleted, B received a new vector in the delta, and a new item D was added. The requesting user may see B and D. C has the closest base vector but is forbidden for this user. The merged eligible set contains the new version of B and D. Deletion suppresses A, the version map suppresses the old B, and authorization removes C before any result is returned. With approximate retrieval, these filters may eliminate all the candidates fetched from a shard. Fetch more candidates or use a filter-aware route when the system has time to do so.

For an integration test, assign scores so each suppressed entry would otherwise appear ahead of D. Verify the merged results against exact search on the authorized items, then compact the index and repeat. Rebuilds can change approximate recall, so the exact eligible set is the reference while the end-to-end acceptance test uses a recall target. Repeat after rolling back to a previous base snapshot. The current deletion and authorization checks still apply to that snapshot.

### Test a compacted index and a rollback against the same answer

Take the preceding base-plus-delta exercise and assign explicit inner products for one query. In the base, A scores 0.99, B scores 0.96 and C scores 0.97. In the delta, the current B scores 0.70 and new item D scores 0.83. A is deleted and C is outside the requesting user's eligible set. The exact top two are D and the new B, in that order. Returning old B or C is a correctness error in the serving state. An approximate search that misses D has a separate retrieval-quality problem.

During compaction, build the new base from live versions. Run the same query before and after the switch, comparing to an exact scan of the current eligible collection. On rollback, an old base still needs the current deletion overlay, current authorization and the updates needed to make it fit the active contract. In the toy check, those overlays never move backward when the base does.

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

The example scans all candidates so the expected answer is exact. A live approximate index may need extra candidates after filtering. Check the returned IDs against eligibility regardless of recall, and measure recall against the eligible exact set. Record the base and delta versions used to interpret failures during a deployment.

## Encoders, versions, and reindexing

An index is valid only with the encoder that produced its vectors. Changing the item encoder requires re-encoding the whole corpus and rebuilding the index, and the query encoder must switch at the same moment (Chapter 73). The migration builds the new index alongside the old one, validates it (recall against exact search with the new encoder, end-to-end retrieval quality, latency), and switches query encoder and index atomically per region, keeping the old pair for rollback. The cost of reindexing (accelerator time to embed billions of items, plus build time) is a real constraint on how often encoders can change, which motivates **query-side-only fine-tuning** (adapting the query encoder while keeping item embeddings fixed) and **backward-compatible embedding** training. Every query and index carries a version identifier, and the service refuses to search an index with a mismatched query encoder.

## Hardware

**CPUs** with SIMD instructions serve graph indexes with low latency for individual queries and handle large memory per machine. **GPUs** excel at batched computation: brute-force search over tens of millions of vectors as a matrix multiplication, and IVF-PQ at high throughput, but they have less memory per device and need batches to be efficient, which suits offline workloads (building candidate sets for all users, deduplication of a corpus, nearest-neighbour graph construction) and high-QPS online services that can batch queries. **SSDs** extend capacity for disk-based indexes at the cost of a few milliseconds per query. Memory bandwidth, not arithmetic, usually bounds ANN search, which is why compression improves speed as well as capacity.

## Evaluation and operations

Index quality is measured by **recall at $k$**: the fraction of the true top $k$ neighbours (by exact search with the same vectors and metric) that the index returns, averaged over a sample of real queries. This isolates search error from the quality of the embeddings, which is measured separately by downstream relevance metrics. Each configuration is characterized by its recall at the target $k$, latency percentiles at the target throughput, memory, build time, and update throughput, and parameters such as $n_{\text{probe}}$ and $ef_{\text{search}}$ are chosen to meet the recall target at the lowest latency.

In production, an **exact-search audit** periodically runs sampled queries against exact search and tracks recall, which can degrade silently as the data distribution drifts away from the IVF centroids or as the graph accumulates tombstones. New indexes are **canaried**: built, audited for recall and result overlap with the current index, and served to a small fraction of traffic before full rollout. Monitoring also tracks the delta index size and age, tombstone ratio, per-shard latency and load, and the distribution of similarity scores of top results (a sudden drop suggests an encoder mismatch).

## Research state, 2023–2026

Four lines of work matter for system designers; the claims are taken from the papers' abstracts (checked 17 November 2026). **Guarantees for quantization**: Gao and Long (2024) observe that product quantization has no error bound and fails badly on some real data sets, and propose RaBitQ, a randomized code of one bit per dimension with a sharp bound on its distance-estimation error, computed with bitwise operations; a bound turns the re-ranking depth from a measured quantity into a computable one. **Worst-case behaviour of graph indexes**: Indyk and Xu (2023) prove polylogarithmic query time for the slow-preprocessing DiskANN on data of bounded intrinsic dimension and linear-time instances for HNSW, NSG and fast DiskANN, the theoretical reason for routine recall audits. **Filtered search**: ACORN (Patel et al., 2024) traverses the subgraph induced by an arbitrary predicate with expanded neighbour lists, as in the two-hop experiment above, and 2026 work such as joint attribute graphs (Xu et al., 2026) builds the attribute into the graph's notion of distance so that one index serves all selectivities and filter types; filtered search is the most active area because production queries almost always carry predicates. **Accelerators**: CAGRA (Ootomo et al., 2023) builds and searches proximity graphs on GPUs, reporting construction 2.2 to 27 times faster than HNSW on CPUs and high throughput for both large and small query batches, which narrows the old division of labour in which GPUs did brute force and IVF while CPUs did graphs.

## Capacity planning

Consider one billion 768-dimensional embeddings at 2,000 queries per second with a p99 of 20 ms and recall at 10 of at least 0.9. Full-precision storage at 16 bits is 1.5 TB; an in-memory HNSW over full vectors would need about 1.8 TB with links, eight or more machines with 256 GB of usable memory per replica set, times replicas for throughput and availability. IVF-PQ with 64-byte codes takes 64 GB per replica for codes, plus centroids and identifiers, fitting on one large machine per replica; re-ranking the top 200 candidates with full vectors fetched from SSD or a memory tier recovers recall. DiskANN would hold PQ codes in memory and the graph and full vectors on SSD. The choice depends on the latency budget (in-memory HNSW is fastest), cost (compressed and disk-based indexes are far cheaper), and update rate. For 2,000 queries per second, a few replicas of the compressed index suffice; the decision is dominated by memory, not computation.

## Implementation laboratory

The laboratory implements an IVF index, product quantization with re-ranking, a navigable-small-world graph search, and shows the post-filtering failure, all on synthetic clustered data with exact search as ground truth.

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

The IVF block shows recall rising with the number of probed cells while the vectors scanned grow linearly: probing 4 of 200 cells scans 2% of the collection and reaches a recall of 0.998 on this clustered data, while a single cell gives only 0.66 because many queries lie near cell boundaries. Product quantization at 8, 16 and 32-fold compression gives recall of 0.69, 0.25 and 0.08 from approximate distances alone; exact re-ranking of the top 100 raises these to 1.00, 0.81 and 0.49, so moderate compression with re-ranking loses nothing while aggressive compression loses neighbours that never enter the candidate set, which is why compressed indexes keep fuller vectors in a second tier and size the re-ranking set from audits. The graph search reaches a recall of 0.97 with a beam of 50 while evaluating 4% of the vectors, and 0.99 with a beam of 100. Post-filtering for a tenant that owns 0.1% of the vectors returns nothing from the top 10, 0.06 results from the top 100, and about one result even from the top 1,000, while pre-filtering returns all ten.

## Interview questions with model answers

**"When is exact search the right choice?"** For collections up to about a million vectors, for re-ranking candidate sets, for ground truth in recall audits, and on accelerators for tens of millions of vectors with batched queries.

**"How do you choose between HNSW and IVF-PQ?"** HNSW for in-memory, low-latency search when memory allows full vectors plus links; IVF-PQ when memory is the binding constraint at hundreds of millions to billions of vectors, with re-ranking to recover recall; DiskANN when the collection must fit on one machine's SSD.

**"How do you add new items to an ANN index every minute?"** A small delta index (exact or HNSW) for recent items searched alongside the base index, tombstones for deletions, and periodic rebuilds that fold the delta into the base.

**"Why do filters break ANN search?"** Post-filtering discards most candidates when the filter is selective, returning too few results; pre-filtering, in-filter traversal, or partitioning by the filter attribute are needed, chosen by the filter's selectivity.

**"What happens when you upgrade the embedding model?"** The whole corpus must be re-encoded and reindexed, and the query encoder switched atomically with the index; otherwise queries and items live in different spaces and retrieval fails silently.

**"How do you know the index is still working?"** Periodic exact-search audits of recall on sampled queries, monitoring of top-result similarity scores, delta size, tombstone ratio and per-shard latency.

## Hard interview questions with worked answers

**Q1 (capacity). "Design ANN serving for 5 billion 256-dimensional item embeddings, 20,000 QPS, p99 10 ms, recall@100 above 0.9."** Full precision at 16 bits is 2.56 TB; with HNSW links, about 3.2 TB, which needs a cluster of memory-heavy machines per replica, and 20,000 QPS needs several replicas. IVF-PQ with 32-byte codes takes 160 GB per replica for codes, plus re-ranking vectors (8-bit scalar-quantized copies, 1.28 TB, on SSD or in a memory tier). A plausible design shards the IVF-PQ index randomly across 8 shards per replica set (20 GB of codes each, fast scans), probes enough cells to reach the recall target measured by audits, re-ranks the top 500 per shard with 8-bit vectors, merges, and replicates the set four times for throughput and failures, with hedged shard requests to protect the p99. The alternative, partition-based routing to fewer shards, reduces fan-out but risks hot shards for popular regions.

**Q2 (recall drift). "Recall of the IVF index, measured by audits, fell from 0.95 to 0.85 over two months without any code change. Why?"** The data distribution drifted: new items cluster in regions where centroids are sparse, so cells became unbalanced (some huge, scanned rarely) and queries near new dense regions miss neighbours in adjacent cells. Tombstoned deletions may also have accumulated. Retrain the centroids on recent data and rebuild, monitor cell-size balance, and schedule rebuilds based on audit recall rather than a fixed calendar.

**Q3 (filters). "An enterprise search product stores all tenants' documents in one HNSW index and post-filters by tenant. Small tenants complain of missing results. Fix it."** Post-filtering fails for selective filters: a tenant with 0.01% of documents rarely has any in the global top few hundred. Partition by tenant (a separate index per large tenant, a shared index with in-filter search or exact search over the tenant's subset for small ones), which also strengthens isolation; choose the strategy by tenant size. Permission checks remain exact and are applied after retrieval as a security boundary.

**Q4 (encoder migration). "You must move a billion-item index to a new encoder without downtime."** Re-encode all items with the new encoder offline (a batch job sized by accelerator throughput), build the new index alongside the old, keep it fresh by dual-writing new and updated items to both indexes during the migration, validate recall and end-to-end quality, then switch the query encoder and index together region by region with the old pair retained for rollback. Afterwards, decommission the old index. If reindexing is too expensive to repeat often, train future encoders to be backward compatible.

**Q5 (graph recall). "Our HNSW index has 0.99 recall on a benchmark but 0.6 on queries from a new market whose embeddings form their own cluster. Why, and what do you do?"** Greedy graph search needs navigability: edges that lead from where the search starts toward the query's region. If the new market's vectors were inserted late and form a separate cluster, they may be linked mostly to each other, with few edges from the rest of the graph, so searches entering from the global entry point stall in local minima before reaching them; the benchmark, drawn from old data, cannot see this. Measure recall against exact search per segment of the query stream, check the number of edges into the new region, and rebuild (or re-insert) with candidate lists that include distant nodes so that pruning keeps long edges; until then, a per-market entry point or a small separate index for the new region with merged results restores recall. The general lesson is that graph indexes have no unconditional guarantee, so recall is a property of the index and the query distribution together.

**Q6 (re-ranking budget). "We compress vectors from 1,024 bytes to 32 with PQ, and recall at 10 falls from 0.98 to 0.71. How many candidates must we re-rank to recover it?"** It depends on the quantization error among the query's near neighbours, not on the average reconstruction error. The estimated distance differs from the true one by a per-item bias and a term proportional to the distance, so far items have large errors but do not compete; measure the error on the 100–200 nearest items of sample queries and the spacing of true distances around the 10th neighbour, then choose the depth at which few true neighbours fall outside. In this chapter's laboratory, 16-byte codes on 64-dimensional data needed a depth of 50 for recall 0.997. Store per-item code bias to subtract it, consider score-aware quantization if the budget is tight, and verify with an exact-search audit.

## Exercises

**Exercise 82.1.** An IVF index has $N=10^8$ vectors and $C=10^4$ balanced cells. How many vectors are scanned with $n_{\text{probe}}=20$, and what fraction of exact-search work is that, including centroid comparisons?

*Solution.* $20\times10^4=2\times10^5$ vectors plus $10^4$ centroids, about $2.1\times10^5$ distance computations, 0.21% of exact search.

**Exercise 82.2.** A 1,024-dimensional float32 vector is compressed with PQ using $m=128$ sub-vectors and 256 centroids each. What is the compression ratio, and how large is the distance table per query?

*Solution.* 4,096 bytes to 128 bytes for the per-vector code, a factor of 32. This excludes identifiers, index metadata, codebooks, and any retained original vectors. The lookup table for one query has $128\times256=32{,}768$ entries.

**Exercise 82.3.** A filter passes 0.5% of items. How many candidates must a post-filtering search retrieve to return 20 results on average?

*Solution.* About $20/0.005=4{,}000$, and more to guarantee 20 with high probability; pre-filtering is better at this selectivity.

**Exercise 82.4.** Show that for unit vectors, ranking by Euclidean distance and by inner product are equivalent.

*Solution.* $\Vert q-x\Vert^2=\Vert q\Vert^2+\Vert x\Vert^2-2q^\top x=2-2q^\top x$, a decreasing function of $q^\top x$.

**Exercise 82.5.** An HNSW index uses $M=32$ with 4-byte neighbour identifiers. Estimate the link memory per vector at the bottom layer and for $10^8$ vectors.

*Solution.* About $2M\times4=256$ bytes per vector at the bottom layer (which allows up to $2M$ links), so about 25.6 GB for $10^8$ vectors, plus smaller upper layers.

**Exercise 82.6.** An IVF index has 4 cells holding 70%, 10%, 10% and 10% of the vectors, and queries follow the data. By what factor does the cost of probing one cell exceed that of a balanced index?

*Solution.* $C\sum_i(n_i/N)^2=4\times(0.49+3\times0.01)=4\times0.52=2.08$; more than twice the balanced cost.

**Exercise 82.7.** A graph index has degree 32 and a filter passes 2% of items at random. What is the expected number of passing neighbours per node, with and without two-hop expansion, and what does that suggest?

*Solution.* $32\times0.02=0.64$ passing neighbours: below one, so the induced subgraph falls apart into small pieces and in-graph filtering will fail. With two hops, about $32^2\times0.02\approx20$ candidates (fewer after overlaps), enough for connectivity; alternatively, scan the 2% exactly if the collection is small enough.

## Fundamentals and follow-up

### Approximate nearest-neighbor recall

**Fundamentals.** The exact nearest-neighbor set has ten identifiers. An approximate search returns six of them in its top ten. What is recall at ten?

**Follow-up.** A new index configuration raises average recall but doubles p99 latency. Give a comparison that lets a designer choose an operating point.

### Worked solutions

**Fundamentals.** It is $6/10=0.6$. The exact baseline determines the relevant set for this diagnostic.

**Follow-up.** For the same queries and hardware, sweep search effort and measure recall against the exact baseline, latency under concurrent load, RAM and build or update cost. Break out difficult slices such as rare-filter queries. Choose a measured configuration that meets the stated latency and coverage targets rather than comparing default settings alone.

## Further reading

Hervé Jégou, Matthijs Douze and Cordelia Schmid, "Product quantization for nearest neighbor search" (IEEE TPAMI 2011). Yury Malkov and Dmitry Yashunin, "Efficient and robust approximate nearest neighbor search using hierarchical navigable small world graphs" (IEEE TPAMI 2018). Suhas Jayaram Subramanya et al., "DiskANN: fast accurate billion-point nearest neighbor search on a single node" (NeurIPS 2019). Ruiqi Guo et al., "Accelerating large-scale inference with anisotropic vector quantization" (ScaNN, ICML 2020). Jeff Johnson, Matthijs Douze and Hervé Jégou, "Billion-scale similarity search with GPUs" (FAISS, 2017), and Matthijs Douze et al., "The Faiss library" (2024). Anshumali Shrivastava and Ping Li, "Asymmetric LSH for sublinear time maximum inner product search" (NeurIPS 2014), introduces the MIPS-to-L2 transformation. Liana Patel et al., "ACORN: performant and predicate-agnostic search over vector embeddings and structured data" (SIGMOD 2024), addresses filtered search. The ANN-Benchmarks project compares implementations. Chapter 34 introduces the retrieval models whose embeddings these indexes serve. Kevin Beyer et al., "When is 'nearest neighbor' meaningful?" (ICDT 1999); Alexandr Andoni and Piotr Indyk, "Near-optimal hashing algorithms for approximate nearest neighbor in high dimensions" (CACM 2008); Jon Kleinberg, "The small-world phenomenon: an algorithmic perspective" (STOC 2000); Piotr Indyk and Haike Xu, "Worst-case performance of popular approximate nearest neighbor search implementations" (NeurIPS 2023); Jianyang Gao and Cheng Long, "RaBitQ" (SIGMOD 2024); Liana Patel et al., "ACORN" (SIGMOD 2024); Hiroyuki Ootomo et al., "CAGRA" (2023).

**Primary course material (Appendix E).** [D09: Vector search: HNSW and the Faiss library](source:D09).
