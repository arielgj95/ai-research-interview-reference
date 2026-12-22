# Clustering, mixture models, EM, and dimensionality reduction

Suppose you plot delivery locations on a map and want three service zones. You can start with three depot locations, assign each delivery to the closest depot, and then move each depot to the middle of the deliveries assigned to it. Repeating those two steps gives a clustering algorithm. The example makes two questions visible right away. Why move each depot to the mean, and what happens if the starting depots are poorly chosen?

Nobody told us the right zone of any delivery. Learning from data without such answers is called **unsupervised learning**. This chapter covers its two main tasks. **Clustering** puts similar points into groups. **Dimensionality reduction** describes each point with fewer numbers while losing as little as possible.

The chapter goes in this order. First come k-means and the ways to choose the number of clusters. Then come Gaussian mixtures, which replace hard groups by probabilities, and the EM algorithm that fits them. Next come principal component analysis and its relatives. After that we look at other clustering methods, at maps of high-dimensional data, at anomaly detection, and at some smaller topics. A theory part then proves the main claims slowly. Code, interview answers and graded practice close the chapter. You need averages, squares, logarithms, the matrix product and eigenvectors. Chapter 1 explains the last two, and each is recalled here when it is first used.

## K-means

### Objective and algorithm

We have $N$ points $x_1,\ldots,x_N$, each a list of $d$ numbers. We choose a number of clusters $K$. Two things are unknown. The first is the **assignment** $z_i$ of each point, a number from 1 to $K$. The second is the **centroid** $\mu_k$ of each cluster, a point that represents it. K-means looks for the values that make this sum as small as possible:

```math
J(z,\mu)=\sum_{i=1}^N\Vert x_i-\mu_{z_i}\Vert^2.
```

The symbol $\Vert\cdot\Vert$ is the ordinary length of a vector. Each term is therefore the squared distance from a point to the centroid of its own cluster. The sum $J$ is called the **within-cluster sum of squares**, or the inertia.

Choosing $z$ and $\mu$ together is hard. Choosing one of them while the other is fixed is easy. **Lloyd's algorithm** uses this fact and repeats two steps until nothing changes:

1. *Assignment step.* Keep the centroids fixed. Give each point to its nearest centroid.
2. *Update step.* Keep the assignments fixed. Move each centroid to the mean of its points.

### One run by hand

Take six points on a line, $1,2,4,8,9,12$, with $K=2$. Start with the bad centroids 1 and 2.

| Round | Centroids | First cluster | Second cluster | $J$ after assignment | New means |
|---|---|---|---|---|---|
| 1 | 1 and 2 | 1 | 2, 4, 8, 9, 12 | 189 | 1 and 7 |
| 2 | 1 and 7 | 1, 2, 4 | 8, 9, 12 | 40 | 2.333 and 9.667 |
| 3 | 2.333 and 9.667 | 1, 2, 4 | 8, 9, 12 | 13.333 | unchanged |

Look at the second round. The point 4 is at distance 3 from both centroids, 1 and 7. It is a tie, and here we sent it to the first cluster. In round 3 the assignments do not change, so the algorithm stops. The value 13.333 is the sum of the two cluster errors, 4.667 and 8.667.

### Why the centroid is the mean

Take one nonempty cluster $S$ with $n_S$ points and mean $m=\frac1{n_S}\sum_{i\in S}x_i$. Let $u$ be any other candidate for the centre. Write the difference in two parts:

```math
x_i-u=(x_i-m)+(m-u).
```

Now square the length of both sides. For two vectors $a$ and $b$, $\Vert a+b\Vert^2=\Vert a\Vert^2+2a^\top b+\Vert b\Vert^2$. Summing over the cluster gives

```math
\sum_{i\in S}\lVert x_i-u\rVert^2
=\sum_{i\in S}\lVert x_i-m\rVert^2+2(m-u)^\top\sum_{i\in S}(x_i-m)+n_S\lVert m-u\rVert^2.
```

The middle term is zero, because deviations from a mean sum to zero: $\sum_{i\in S}(x_i-m)=n_Sm-n_Sm=0$. What remains is

```math
\sum_{i\in S}\lVert x_i-u\rVert^2
=\sum_{i\in S}\lVert x_i-m\rVert^2+n_S\lVert m-u\rVert^2.
```

The first part does not depend on $u$. The second part is zero when $u=m$ and positive otherwise. So the mean is the best centre, and the only best one. For example, the points 0, 1 and 8 have mean 3 and error $9+4+25=38$. With $u=1$ the error is $1+0+49=50$, which is $38+3\cdot2^2$, as the formula says.

An empty cluster has no mean. A program needs a rule for it, such as leaving its centroid where it is or moving it to a point that is badly served.

### Why the algorithm stops

Each step can only lower $J$ or leave it unchanged. The assignment step picks the smallest distance for each point. The update step picks the best centre for each cluster, as we just proved. Since $J$ is never negative, its values go down towards some limit.

Does the algorithm also stop after finitely many rounds? Yes, with two sensible rules. If a point's present cluster is among the nearest ones, keep it there. If a cluster becomes empty, keep its old centroid. The reason has three steps.

First, after an update, the value of $J$ depends only on how the points are divided into clusters, because the centroids are the means. Second, if an assignment then changes, the point moved to a centroid that is strictly nearer, so $J$ becomes strictly smaller, and the next update cannot raise it. Third, $N$ points can be divided into $K$ labelled clusters in at most $K^N$ ways. No division can come back, because its value would have to be smaller than itself. So only finitely many changes are possible.

Stopping does not mean that the best answer was found. It only means that neither step alone can improve the result.

### Bad starting points

Take the points $0,2,10,12,20,22$ and $K=3$. The centroids 1, 11 and 21 give $J=6\cdot1^2=6$, the best possible value. Now start from 0, 2 and 10 instead. The first two centroids keep one point each, and the third gets 10, 12, 20 and 22, whose mean is 16. Nothing changes after that: the point 10 is at distance 6 from 16 and at distance 8 from 2. The algorithm stops at $J=6^2+4^2+4^2+6^2=104$, more than seventeen times the optimum.

The final result is called a **local minimum** of the algorithm. Finding the global minimum is NP-hard in general, even for $K=2$, which means that no fast method is known that always finds it. The usual practice is to run the algorithm from several starting points and to keep the run with the smallest $J$.

### k-means++: a better start

A good start should have its centroids far apart. **k-means++** (Arthur and Vassilvitskii, 2007) does this with a random rule:

1. Choose the first centroid uniformly among the points.
2. For each point, compute $D(x)^2$, the squared distance to the nearest centroid chosen so far.
3. Choose the next centroid among the points, with probability proportional to $D(x)^2$.
4. Repeat steps 2 and 3 until there are $K$ centroids. Then run Lloyd's algorithm.

Continue the example and suppose the first centroid is 0. The squared distances are 0, 4, 100, 144, 400 and 484, with sum 1132. The point 2 is chosen with probability $4/1132$, less than half a percent. The points 20 and 22 together have probability $884/1132=0.781$. So the bad start above becomes unlikely.

Why not simply take the farthest point each time? The farthest point is often an outlier. Random choice still favours far points, but a group of many moderately far points can together have a larger probability than one outlier.

The expected value of $J$ after this seeding, before any Lloyd step, is at most $8(\ln K+2)$ times the optimum. We prove the main part of this result in the theory section.

### Cost and faster versions

One round compares $N$ points with $K$ centroids, and each comparison uses $d$ coordinates. The cost is $O(NKd)$ per round. With a million points, 100 clusters and 50 coordinates, that is $5\cdot10^9$ multiplications per round.

Two changes make it faster. **Mini-batch k-means** uses a small random batch in each round and moves each centroid a little towards its new points, with steps that get smaller over time. It gives a slightly larger $J$ for much less work. **Elkan's algorithm** gives the same result as Lloyd's and skips distances using the triangle inequality. If the distance between centroids $a$ and $b$ is at least twice the distance from $x$ to $a$, then $b$ cannot be closer to $x$ than $a$ is. To see why, note that $\mathrm{dist}(x,b)\ge\mathrm{dist}(a,b)-\mathrm{dist}(x,a)\ge2\thinspace\mathrm{dist}(x,a)-\mathrm{dist}(x,a)=\mathrm{dist}(x,a)$.

### What k-means assumes

**Straight borders.** A point is closer to $\mu_1$ than to $\mu_2$ when it lies on the first side of the line halfway between them. (In more dimensions, read "plane".) Each cluster is therefore cut out by straight borders. Such a region is **convex**: the segment between any two of its points stays inside. Two rings, one inside the other, cannot be separated by two centroids, because one straight border cannot go around the inner ring.

**Similar widths.** The border is halfway between the centroids even if one cluster is much wider. Take a narrow cluster around 0, from $-1$ to $1$, and a wide one around 10, from 2 to 18. The border is at 5, so the wide cluster loses its points between 2 and 5. A Gaussian mixture, introduced below, can move the border.

**No outliers.** Distances are squared, so one point far away has a large effect. It can pull a centroid away, or take a centroid for itself.

**Comparable units.** If one feature is in metres and another in kilometres, the first has much larger numbers and decides everything. Standardise the features, or choose units on purpose.

**Embeddings.** Text and image embeddings are often compared by the angle between them. Divide each vector by its length first. If $x$ and $\mu$ both have length 1, then

```math
\Vert x-\mu\Vert^2=\Vert x\Vert^2-2x^\top\mu+\Vert\mu\Vert^2=2-2x^\top\mu,
```

so the nearest centroid is the one with the largest cosine similarity $x^\top\mu$. The mean of unit vectors is shorter than 1, so **spherical k-means** divides each centroid by its length after every update.

### Change the center when the loss changes

The mean is the right centre for squared distances. Other losses have other centres.

For the observations $0,1,8$, the squared distance gives the mean, 3. For the sum of absolute distances, the **median** is best, here 1. At 1 the absolute loss is $1+0+7=8$, while at 3 it is $3+2+5=10$. To see why the median wins, move the centre a little to the right. Every point on the left gets farther by that amount, and every point on the right gets closer by the same amount. The loss falls as long as more points lie on the right than on the left. With several coordinates and the sum of absolute coordinate differences, the same argument holds for each coordinate, so we use one median per coordinate. This version is called **k-medians**.

If the loss is the ordinary distance, not squared, the best point is the **geometric median**. It has no closed formula and is found by iteration.

Sometimes the centre must be a real example, such as one customer or one photo. Then we choose the **medoid**: the point of the cluster with the smallest total distance to the others. The resulting method is **k-medoids**. Its classic algorithm, PAM (partitioning around medoids), starts with $K$ medoids. It then tries to exchange a medoid with a point that is not one, and keeps an exchange when the total distance falls. K-medoids has two advantages. It needs only a table of distances, so it works for strings or graphs, where a mean makes no sense. It is also less sensitive to outliers. For the points $0,1,2,3,100$ the mean is 21.2, which is near no point, while the medoid is 2. Its weakness is cost, since a full table of distances has $N^2$ entries.

## Choosing the number of clusters and evaluating them

### Why the error alone cannot choose

The best possible $J$ can only go down when $K$ grows, because one more centre can split a cluster or stay unused. With $K=N$, each point is its own centre and $J=0$. So "smallest error" always answers "as many clusters as possible". (A single run can still get worse with a larger $K$, if it stops at a bad local minimum.)

The **elbow plot** draws $J$ against $K$ and looks for the point after which more clusters help little. It is quick, but many curves have no clear elbow, and two people can choose different points.

### The gap statistic

The **gap statistic** (Tibshirani, Walther and Hastie, 2001) makes the elbow precise by asking: how much would $J$ fall if there were no clusters at all? Let $W_K$ be the error with $K$ clusters on the real data. Draw several artificial data sets that have no clusters, for example uniform points in the same box, and cluster them too. Then

```math
\mathrm{Gap}(K)=\mathrm{average}\big(\log W_K^{*}\big)-\log W_K,
```

where the star marks the artificial data. A large gap means that the real data are grouped much more tightly than structureless data. The rule takes the smallest $K$ with $\mathrm{Gap}(K)\ge\mathrm{Gap}(K+1)-s_{K+1}$. Here $s_K$ is the standard deviation of $`\log W_K^{*}`$ multiplied by $\sqrt{1+1/B}$, where $B$ is the number of artificial sets. In words: stop when one more cluster gives no improvement larger than the noise.

The laboratory "Small clustering checks" below draws 60 points from each of three well-separated groups and gives this table with $B=20$.

| $K$ | $\log W_K$ | Reference mean | Gap | $s_K$ |
|---|---|---|---|---|
| 1 | 8.366 | 8.517 | 0.151 | 0.038 |
| 2 | 7.722 | 8.002 | 0.280 | 0.041 |
| 3 | 5.869 | 7.516 | 1.647 | 0.058 |
| 4 | 5.683 | 7.102 | 1.418 | 0.041 |
| 5 | 5.537 | 6.880 | 1.343 | 0.049 |

The first $K$ that satisfies the rule is 3. The plain error keeps falling after 3, but it falls no faster than it does for data without groups. The method can also answer $K=1$, which the silhouette cannot do. Its answer depends on the artificial distribution that we choose.

### Silhouette, Davies–Bouldin and Calinski–Harabasz

These three scores use only the points and the assignments. We compute each on the clusters $\lbrace0,1,2\rbrace$ and $\lbrace6,8\rbrace$.

The **silhouette** scores one point at a time. Let $a$ be its mean distance to the *other* points of its cluster. Compute its mean distance to each other cluster, and let $b$ be the smallest of these. The score is

```math
s=\frac{b-a}{\max(a,b)}.
```

For the point 1, the distances to 0 and 2 are both 1, so $a=1$. The distances to 6 and 8 are 5 and 7, so $b=6$, and $s=5/6$. A score near 1 means well placed, near 0 means on a border, and negative means closer on average to another cluster. A point alone in its cluster gets 0 by convention. Average the scores over all points and compare values of $K$. The score needs at least two clusters.

The **Davies–Bouldin index** compares width with separation. Let $S_k$ be the mean distance of the points of cluster $k$ to its centroid, and let $D_{kl}$ be the distance between two centroids. For each cluster take the worst ratio $(S_k+S_l)/D_{kl}$ over the other clusters $l$, and average over $k$. Small values are good. In the example, the centroids are 1 and 7, the widths are $2/3$ and $1$, and the index is $(2/3+1)/6=0.278$.

The **Calinski–Harabasz index** compares squared distances between clusters with those inside. Let $\bar x$ be the mean of all points, $n_k$ the size of cluster $k$, and

```math
\mathrm{CH}=\frac{\sum_kn_k\Vert\mu_k-\bar x\Vert^2/(K-1)}{J/(N-K)}.
```

Large values are good. Here $\bar x=3.4$, the numerator is $3\cdot2.4^2+2\cdot3.6^2=43.2$, the denominator is $4/3$, and $\mathrm{CH}=32.4$.

All three prefer round, compact clusters, like k-means itself. They can give a low score to two rings that are separated perfectly. Use them to compare results of similar methods, not as proof that clusters exist.

### When true labels are known: ARI and NMI

Sometimes a sample has known classes, and we ask whether the clusters agree with them. Accuracy does not work directly, because cluster "1" need not mean class "1". Two scores ignore the names.

Take six points with true classes A, A, A, B, B, B, and clusters 1, 1, 2, 2, 2, 2. Count how many points fall in each combination.

| | Cluster 1 | Cluster 2 | Total |
|---|---|---|---|
| Class A | 2 | 1 | 3 |
| Class B | 0 | 3 | 3 |
| Total | 2 | 4 | 6 |

The **Rand index** looks at pairs of points. A pair counts as an agreement if both labellings put it together, or both put it apart. There are $\binom62=15$ pairs. Pairs together in both: $\binom22+\binom32=4$. Pairs together in the classes: $3+3=6$. Pairs together in the clusters: $1+6=7$. So the pairs apart in both are $15-6-7+4=6$, and the Rand index is $(4+6)/15=0.667$.

Random clusters also reach a fairly high Rand index. The **adjusted Rand index** (ARI) removes what chance would give. With class sizes and cluster sizes fixed and labels shuffled, the expected number of pairs together in both is $6\cdot7/15=2.8$: each of the 7 cluster pairs is a class pair with probability $6/15$. The largest value one can hope for is taken as the average, $(6+7)/2=6.5$. Then

```math
\mathrm{ARI}=\frac{4-2.8}{6.5-2.8}=0.324.
```

A perfect match gives 1, and random labels give 0 on average. Negative values are possible.

**Normalised mutual information** (NMI) asks how much knowing the cluster tells us about the class. The mutual information is $I=\sum p_{ab}\log\frac{p_{ab}}{p_ap_b}$, where $p_{ab}$ is the share of points in a cell and $p_a$, $p_b$ are the shares of its row and column. (Chapter 3 explains this quantity.) Here

```math
I=\tfrac26\ln\frac{2/6}{\frac12\cdot\frac13}+\tfrac16\ln\frac{1/6}{\frac12\cdot\frac23}+\tfrac36\ln\frac{3/6}{\frac12\cdot\frac23}=0.231-0.116+0.203=0.318.
```

Divide by the average entropy of the two labellings, $(0.693+0.637)/2=0.665$, and get $\mathrm{NMI}=0.479$. NMI is 1 for a perfect match. It is not corrected for chance, and it tends to grow with the number of clusters. If you compare very different values of $K$, prefer ARI or the adjusted version of mutual information.

### What a careful answer includes

No score knows why you are clustering. Three further checks are useful. *Stability*: repeat the clustering on random halves of the data and compare the results with ARI. *Reading*: look at real examples from each cluster and try to name it. *Use*: test whether the clusters improve the decision they were made for, such as which message a customer receives.

## Gaussian mixture models and EM

### The model

K-means gives each point to exactly one cluster. A point halfway between two centres is treated like a point at the centre. A **Gaussian mixture model** (GMM) gives probabilities instead.

It assumes that each point came from one of several Gaussian distributions, but the group identity is hidden. Let $K$ be the number of groups and $z$ the hidden group label of a point $x$. To generate a point, first choose group $k$ with probability $\pi_k$, where $\pi_k\ge0$ and $\sum_k\pi_k=1$. Then draw $x$ from a Gaussian with mean $\mu_k$ and covariance $\Sigma_k$. The mean gives the center, while the covariance describes the spread and how the coordinates vary together. Write $\mathcal N(x\mid\mu_k,\Sigma_k)$ for that Gaussian's density at $x$:

```math
\mathcal N(x\mid\mu,\Sigma)=\frac{1}{\sqrt{(2\pi)^d\det\Sigma}}\exp\Big(-\tfrac12(x-\mu)^\top\Sigma^{-1}(x-\mu)\Big).
```

Sum over the possible group labels to get the density of an observed point:

```math
p(x)=\sum_{k=1}^K\pi_k\mathcal N(x\mid\mu_k,\Sigma_k).
```

For an observed point $x_i$, the product $\pi_k\mathcal N(x_i\mid\mu_k,\Sigma_k)$ is the contribution of group $k$ to that sum. Bayes' rule divides it by the total. The result is the **responsibility**, the probability that group $k$ generated the point once we have seen it:

```math
r_{ik}=p(z_i=k\mid x_i)=
\frac{\pi_k\mathcal N(x_i\mid\mu_k,\Sigma_k)}{\sum_j\pi_j\mathcal N(x_i\mid\mu_j,\Sigma_j)} .
```

Suppose the two groups have weights $1/4$ and $3/4$ and densities at the point of $0.6$ and $0.2$. Their contributions are both $0.15$. The observed density is $0.30$ and each responsibility is $0.15/0.30=1/2$. The density alone would have favored the first group. The mixing weights account for how frequently each group occurs before seeing the point.

### The squared distance that a Gaussian uses

The exponent contains $(x-\mu)^\top\Sigma^{-1}(x-\mu)$. This is the squared **Mahalanobis distance**. It measures distance in units of the group's own spread. Take $\mu=(0,0)$ and a diagonal covariance with variances 9 and 1. The points $(3,0)$ and $(0,3)$ are equally far in ordinary distance. The Mahalanobis values are $9/9=1$ and $9/1=9$. The first point is one standard deviation away and quite normal. The second is three away and unusual. This is how a mixture can describe long and thin clusters, which k-means cannot.

### Why fitting is harder than for one Gaussian

For one Gaussian, the best mean is the average and the best covariance is the empirical covariance. For a mixture, the **log-likelihood** of the data is

```math
\ell(\theta)=\sum_i\log\sum_k\pi_k\mathcal{N}(x_i\mid\mu_k,\Sigma_k),
```

where $\theta$ stands for all parameters. The logarithm stands outside a sum, so it cannot cancel the exponentials inside. Let us see what this does to the derivative for one mean.

Use $\frac{d}{du}\log f=\frac{f'}{f}$, and the derivative of a Gaussian density with respect to its mean, $\nabla_{\mu_k}\mathcal N=\mathcal N\cdot\Sigma_k^{-1}(x_i-\mu_k)$. Then

```math
\nabla_{\mu_k}\ell=\sum_i\frac{\pi_k\mathcal N(x_i\mid\mu_k,\Sigma_k)}{\sum_j\pi_j\mathcal N(x_i\mid\mu_j,\Sigma_j)}\Sigma_k^{-1}(x_i-\mu_k)=\sum_ir_{ik}\Sigma_k^{-1}(x_i-\mu_k).
```

Setting this to zero gives $\mu_k=\sum_ir_{ik}x_i/\sum_ir_{ik}$, a weighted mean. This looks like a solution, but the weights $r_{ik}$ themselves depend on $\mu_k$. So it is an equation, not a formula.

There is a way out. If we knew the labels, each group would be a separate Gaussian and the solution would be immediate. If we knew the parameters, we could compute the probabilities of the labels. The **expectation–maximisation algorithm** (EM) alternates between the two.

### The EM updates

**E-step.** Keep the parameters fixed and compute every responsibility $r_{ik}$. For each point they sum to one.

**M-step.** Keep the responsibilities fixed and update the parameters. Treat point $i$ as if a fraction $r_{ik}$ of it belonged to group $k$. With $N_k=\sum_ir_{ik}$, the effective number of points in group $k$, the updates are

```math
\pi_k=\frac{N_k}{N},\qquad \mu_k=\frac1{N_k}\sum_ir_{ik}x_i,\qquad \Sigma_k=\frac1{N_k}\sum_ir_{ik}(x_i-\mu_k)(x_i-\mu_k)^\top.
```

These are the usual share, mean and covariance, but weighted.

**One full round by hand.** Take the points $0,1,4,5$ and two groups with $\pi_1=\pi_2=1/2$, means 1 and 4, and variance 4 for both. The constants in front of the two densities are equal, so they cancel. The ratio of the second contribution to the first is

```math
\exp\Big(-\frac{(x-4)^2-(x-1)^2}{8}\Big)=\exp\Big(\frac{6x-15}{8}\Big),
```

because $(x-4)^2-(x-1)^2=-6x+15$. If the ratio is $\rho$, the responsibility of group 2 is $\rho/(1+\rho)$.

| $x$ | Ratio | Group 2 | Group 1 |
|---|---|---|---|
| 0 | 0.153 | 0.133 | 0.867 |
| 1 | 0.325 | 0.245 | 0.755 |
| 4 | 3.080 | 0.755 | 0.245 |
| 5 | 6.521 | 0.867 | 0.133 |

Now the M-step for group 2. The effective count is $0.133+0.245+0.755+0.867=2$, so $\pi_2=2/4=1/2$. The mean is $(0\cdot0.133+1\cdot0.245+4\cdot0.755+5\cdot0.867)/2=3.800$. The variance is the weighted mean of $(x-3.800)^2$, which is $2.560$. By symmetry group 1 gets mean $1.200$ and the same variance. The log-likelihood rose from $-8.623$ to $-8.360$. If we continue, the variances keep shrinking and the means move to about 0.5 and 4.5.

**Quick exercise.** In one dimension the two observations are 0 and 4. A component has responsibilities $3/4$ and $1/4$. Find its new mass, mean, and variance when the data set consists of just these two observations.

**Solution.** The count is $N_k=1$, so its new mixing weight is $1/2$. Its mean is $0\cdot3/4+4\cdot1/4=1$. The variance is $(3/4)(0-1)^2+(1/4)(4-1)^2=3$. The divisor is the total responsibility, because the update maximizes the weighted likelihood.

### Where the M-step formulas come from

If the labels were known, point $i$ would contribute $\log\pi_k+\log\mathcal N(x_i\mid\mu_k,\Sigma_k)$ for its own group. We do not know the label, so we take the average with the responsibilities as weights:

```math
Q(\theta)=\sum_i\sum_k r_{ik}\left[
\log\pi_k+\log\mathcal N(x_i\mid\mu_k,\Sigma_k)
\right].
```

Here the logarithm stands directly on each Gaussian. This is why the M-step has a closed form. We maximise over one kind of parameter at a time.

**The weights.** Only $\sum_kN_k\log\pi_k$ contains them, and they must sum to one. Add this condition with a Lagrange multiplier $c$ (Chapter 2) and set the derivative to zero: $N_k/\pi_k=c$, so $\pi_k=N_k/c$. The sum of the weights must be 1, so $c=\sum_kN_k=N$. Hence $\pi_k=N_k/N$.

**The means.** For group $k$ we minimise $\sum_ir_{ik}(x_i-\mu_k)^\top\Sigma_k^{-1}(x_i-\mu_k)$. Its derivative is $2\Sigma_k^{-1}\sum_ir_{ik}(\mu_k-x_i)$. The matrix can be inverted, so the sum itself must be zero, and $\mu_k=\sum_ir_{ik}x_i/N_k$. The answer does not depend on $\Sigma_k$.

**The variance in one dimension.** Let $v$ be the variance and $C=\sum_ir_{ik}(x_i-\mu_k)^2$. Minus twice the weighted log-likelihood is, apart from constants,

```math
g(v)=N_k\ln v+\frac{C}{v}.
```

The first term wants a small variance, the second a large one. The derivative is $N_k/v-C/v^2$. It is zero when $v=C/N_k$, negative before and positive after, so this is the minimum.

**The covariance matrix.** The same function becomes $N_k\ln\det\Sigma+\mathrm{tr}(\Sigma^{-1}C)$ with the matrix $C=\sum_ir_{ik}(x_i-\mu_k)(x_i-\mu_k)^\top$. The trace appears because a number equals its own trace and $\mathrm{tr}(AB)=\mathrm{tr}(BA)$, so $a^\top\Sigma^{-1}a=\mathrm{tr}(\Sigma^{-1}aa^\top)$.

We can reduce the matrix case to the one-dimensional case. Assume that $C$ is positive definite, which means that the weighted points spread in every direction. Set $B=N_k^{-1/2}C^{1/2}$ and write $\Sigma=BMB$ with a new positive definite unknown $M$. Then $\ln\det\Sigma=\ln\det M+\text{constant}$, and $\mathrm{tr}(\Sigma^{-1}C)=\mathrm{tr}(M^{-1}B^{-1}CB^{-1})=N_k\thinspace\mathrm{tr}(M^{-1})$. Let $m_1,\ldots,m_d$ be the eigenvalues of $M$. The function is

```math
N_k\sum_{j=1}^d\Big(\ln m_j+\frac1{m_j}\Big)+\text{constant}.
```

Each term is the one-dimensional function with $C=N_k=1$, whose only minimum is at $m_j=1$. All eigenvalues are 1, so $M=I$ and $\Sigma=B^2=C/N_k$. This proves the formula and shows that the minimum is unique.

If the points of a group do not spread in every direction, $C$ has no inverse and there is no minimum. We return to this problem below.

### Why EM increases the likelihood

The M-step improves $Q$, but we care about $\ell$. Why does $\ell$ also improve? The proof builds a lower bound that touches $\ell$ at the current parameters.

*Step 1.* Take one point $x_i$ and any probabilities $q_i(z)$ over its possible labels. By the product rule, $p(x_i,z\mid\theta)=p(x_i\mid\theta)\thinspace p(z\mid x_i,\theta)$. Take logarithms:

```math
\log p(x_i,z\mid\theta)=\log p(x_i\mid\theta)+\log p(z\mid x_i,\theta).
```

*Step 2.* Subtract $\log q_i(z)$ from both sides and average over $z$ with the weights $q_i(z)$. The term $\log p(x_i\mid\theta)$ does not depend on $z$, so its average is itself:

```math
\sum_z q_i(z)\log\frac{p(x_i,z\mid\theta)}{q_i(z)}
=\log p(x_i\mid\theta)-\sum_zq_i(z)\log\frac{q_i(z)}{p(z\mid x_i,\theta)}.
```

*Step 3.* The last sum is the Kullback–Leibler divergence between $q_i$ and the posterior (Chapter 3). It is never negative, and it is zero exactly when the two distributions are equal. So the left side is a lower bound of $\log p(x_i\mid\theta)$. Call the sum of these bounds over all points $\mathcal F(q,\theta)$. It is known as the **evidence lower bound**, or ELBO.

*Step 4.* The E-step sets $q_i$ to the posterior under the old parameters. The divergence becomes zero, so the bound touches the likelihood: $\mathcal F(q,\theta^{\mathrm{old}})=\ell(\theta^{\mathrm{old}})$.

*Step 5.* The M-step keeps $q$ fixed and raises $\mathcal F$. This is the same as raising $Q$, because the two differ only by terms in $\log q_i(z)$, which are fixed. Putting the steps together:

```math
\ell(\theta^{\mathrm{new}})\ge\mathcal F(q,\theta^{\mathrm{new}})
\ge\mathcal F(q,\theta^{\mathrm{old}})=\ell(\theta^{\mathrm{old}}).
```

The first inequality is step 3, the second is the M-step, and the equality is the E-step.

The proof says that the likelihood never goes down. It does not say that the result is the global maximum, and it does not say how fast EM is. EM can stop at a local maximum, so use several starts, as with k-means. A common start is the result of k-means.

### Why not gradient descent?

Interviewers often ask this. Gradient ascent on $\ell$ is possible, and some libraries use it. EM has three practical advantages for mixtures. It needs no step size. Its updates respect the constraints without extra work: weights sum to one and covariances have no negative eigenvalues. And no valid step lowers the likelihood. Gradient methods can be better when the groups overlap strongly, since EM is then slow, or when the M-step has no closed form, as with neural networks. The two are also related: the gradient of $\ell$ equals the gradient of $Q$ at the current parameters, as the formula for the mean above shows.

### Degeneracies

**The likelihood can become infinite.** Give the first group the mean $\mu_1=x_1$, exactly on one data point, and the covariance $s^2I$. Its density at $x_1$ is $(2\pi s^2)^{-d/2}$. In one dimension this is 0.40 for $s=1$, 40 for $s=0.01$, and 4,000 for $s=0.0001$. The other points are still covered by the second group, so their terms stay above a fixed value. As $s$ goes to 0, the total log-likelihood goes to infinity. The "best" parameters are therefore useless, and the maximum-likelihood estimate does not exist.

In practice EM often ends at a reasonable local maximum, but it can fall into such a collapse, above all with small groups or repeated points. The usual remedy adds a small number $\epsilon$ to the diagonal of each covariance. Other remedies are a prior on the covariances, or simpler covariances: diagonal, spherical, or shared by all groups. All of these change the objective. Detecting a collapsed group and restarting it is a practical trick.

A single Gaussian does not have this problem when the data spread in all directions, since it must cover all points at once. It does have it if all points lie on a line or a plane, because the variance perpendicular to it can go to zero.

**Label switching.** If we exchange the names of two groups, the likelihood stays the same. A solution with $K$ different groups therefore has $K!$ equivalent versions. Never compare "group 1" of two runs without matching the groups first. In Bayesian sampling, averaging the mean of "group 1" over samples can mix different groups.

**K-means as a limit.** Fix equal weights and the same covariance $\sigma^2I$ for all groups. In a point's responsibilities, the ratio between a farther centre and the nearest one is $\exp(-(d_{\mathrm{far}}^2-d_{\mathrm{near}}^2)/(2\sigma^2))$. The difference in the exponent is positive. As $\sigma\to0$, the ratio goes to zero, so the nearest centre gets responsibility one. The M-step then averages the points assigned to each centre. This is k-means. With equal distances the probability is shared among the tied centres, so a tie rule is needed. The limit also explains what k-means assumes in secret: round groups, equal widths and equal weights.

### Choosing the number of groups: AIC and BIC

A mixture has a likelihood, so we can compare models by fit minus a penalty for complexity. Let $p$ be the number of free parameters and $\hat\ell$ the best log-likelihood found. Then

```math
\mathrm{AIC}=-2\hat\ell+2p,\qquad \mathrm{BIC}=-2\hat\ell+p\ln N,
```

and smaller is better. A mixture with full covariances in $d$ dimensions has $p=(K-1)+Kd+Kd(d+1)/2$: the weights (the last one is fixed by the sum), the means, and the symmetric covariances. For $d=2$ this is $6K-1$.

Suppose 200 points give these fits. The penalty per parameter in BIC is $\ln200=5.298$.

| $K$ | $\hat\ell$ | $p$ | AIC | BIC |
|---|---|---|---|---|
| 1 | $-520$ | 5 | 1050 | 1066.5 |
| 2 | $-470$ | 11 | 962 | 998.3 |
| 3 | $-466$ | 17 | 966 | 1022.1 |

The third group improves the log-likelihood by only 4 and costs 6 parameters. Both criteria choose $K=2$. BIC penalises more than AIC as soon as $N\ge8$, because then $\ln N>2$. The usual theory behind both formulas does not fully hold for mixtures, since a group with weight zero makes its other parameters meaningless. Treat them as useful guides, and check the likelihood on held-out data as well.

### EM beyond mixtures

EM works whenever two things are easy: finding the posterior of the hidden quantities given the parameters, and fitting the parameters if the hidden quantities were known. Hidden Markov models use it under the name Baum–Welch (Chapter 48). Factor analysis and probabilistic PCA, below, use it with continuous hidden variables. Learning with missing values uses it too, treating the missing entries as hidden, when the reason for the gap depends only on observed values (Chapter 4).

Three variants have names. **Hard EM** gives each point fully to its most probable group. **Online EM** updates from small batches. **Generalised EM** only improves $\mathcal F$ in the M-step instead of maximising it. The proof above still works, since step 5 needs only an improvement.

## Principal component analysis

### The idea and one example by hand

Suppose each point has two coordinates that rise together, like height and arm length. One number, "size", then describes most of both. **Principal component analysis** (PCA) finds such directions. It rotates the axes so that the first new axis has the largest possible variance, the second has the largest variance among the directions perpendicular to the first, and so on. Then it keeps only the first few.

Take four points: $(5,5)$, $(4,6)$, $(2,2)$ and $(1,3)$. The mean is $(3,4)$. Subtract it and stack the results as rows of a matrix:

```math
X=\begin{pmatrix}2&1\\1&2\\-1&-2\\-2&-1\end{pmatrix}.
```

The **covariance matrix** is $S=X^\top X/N$. Its diagonal entries are the variances, $(4+1+1+4)/4=2.5$ for each coordinate. The other entry is the average product, $(2+2+2+2)/4=2$. So

```math
S=\begin{pmatrix}2.5&2\\2&2.5\end{pmatrix}.
```

An **eigenvector** of $S$ is a direction $v$ with $Sv=\lambda v$: the matrix only stretches it, by the **eigenvalue** $\lambda$. For $v=(1,1)$ we get $Sv=(4.5,4.5)$, so $\lambda_1=4.5$. For $v=(1,-1)$ we get $(0.5,-0.5)$, so $\lambda_2=0.5$. Divided by their length $\sqrt2$, these are the principal directions.

The coordinate of a point along the first direction is its product with $u_1=(1,1)/\sqrt2$. The four values are $3/\sqrt2$, $3/\sqrt2$, $-3/\sqrt2$, $-3/\sqrt2$. Their variance is $9/2=4.5$, the eigenvalue. The first component explains $4.5/(4.5+0.5)=90$ percent of the total variance.

To go back to two coordinates, multiply by the direction and add the mean. The first point has $3/\sqrt2\cdot(1,1)/\sqrt2=(1.5,1.5)$, so it becomes $(4.5,5.5)$ instead of $(5,5)$. The squared error is $0.25+0.25=0.5$. It is the same for all four points and equals $\lambda_2$, the variance we threw away. The next sections show that these agreements are no accident.

The divisor may be $N$ or $N-1$. This changes all variances by the same factor and leaves the directions as they are.

### Derivation 1: maximum variance

From now on the points are centred, so their mean is zero. Choose a direction $u$ of length one. The coordinate of a point along $u$ is $u^\top x_i$. The average of these coordinates is zero, so their variance is the mean of their squares:

```math
\frac1N\sum_i(u^\top x_i)^2=\frac1N\sum_iu^\top x_ix_i^\top u=u^\top Su.
```

Which $u$ makes this largest? The matrix $S$ is symmetric, so it has $d$ perpendicular eigenvectors $v_1,\ldots,v_d$ of length one (Chapter 1). Write $u=\sum_ja_jv_j$. Because the $v_j$ are perpendicular and have length one,

```math
u^\top Su=\sum_ja_j^2\lambda_j,\qquad \sum_ja_j^2=\Vert u\Vert^2=1.
```

The numbers $a_j^2$ are nonnegative and sum to one. So the variance is a weighted average of the eigenvalues. A weighted average is largest when all the weight is on the largest value. Hence $u=v_1$, and the variance is $\lambda_1$.

For the second direction we require $u$ perpendicular to $v_1$, which means $a_1=0$. The same argument on the remaining eigenvalues gives $v_2$, and so on. If two eigenvalues are equal, any rotation inside their plane is equally good, so the directions are not unique.

This also answers a common question: why are the components perpendicular? We ask for it, so that a new direction does not repeat the old one. And the eigenvectors of a symmetric matrix satisfy it for free.

### Derivation 2: smallest reconstruction error

Now use $k$ perpendicular directions of length one as the columns of a matrix $U_k$. The coordinates of $x$ are $U_k^\top x$, and the reconstruction is $\hat x=U_kU_k^\top x$. The lost part $x-\hat x$ is perpendicular to the kept part. By Pythagoras,

```math
\Vert x\Vert^2=\Vert\hat x\Vert^2+\Vert x-\hat x\Vert^2.
```

The left side is fixed by the data. So making the error small is the same as making the kept part large. The average of the kept part is the sum of the variances along the $k$ directions. Therefore minimum error and maximum variance have the same solution.

Are the top $k$ eigenvectors really the best set, or only the best when chosen one at a time? Let $w_j$ be the sum of the squared coefficients on $v_j$ over the $k$ directions. The kept variance is $\sum_jw_j\lambda_j$. The weights $w_j$ sum to $k$. Each is at most 1, because it is the squared length of the projection of the unit vector $v_j$ onto the chosen subspace. To make the sum as large as possible under these limits, put weight 1 on the $k$ largest eigenvalues. So the greedy choice is also the best joint choice. The average squared error is the sum of the remaining eigenvalues, 0.5 in our example.

### Derivation 3: the singular value decomposition

The **singular value decomposition** (SVD) writes any matrix as $X=U\Sigma V^\top$, where the columns of $U$ and of $V$ are perpendicular with length one, and $\Sigma$ is diagonal with entries $\sigma_1\ge\sigma_2\ge\ldots\ge0$ (Chapter 1). Then

```math
S=\frac1NX^\top X=\frac1NV\Sigma^\top U^\top U\Sigma V^\top=V\frac{\Sigma^\top\Sigma}{N}V^\top.
```

So the columns of $V$ are the principal directions, and $\lambda_j=\sigma_j^2/N$. In the example, the singular values are $\sqrt{18}$ and $\sqrt2$, and $18/4=4.5$, $2/4=0.5$.

This is the exact relation between PCA and SVD. SVD is a decomposition of any matrix. PCA is a statistical method, and one way to compute it is the SVD of the *centred* data. Keeping the first $k$ terms of the SVD gives the matrix of rank at most $k$ that is closest to $X$ in the sum of squared entries (the Eckart–Young theorem). So PCA is also the best low-rank approximation of the centred table.

### Derivation 4: a probabilistic model

**Probabilistic PCA** (Tipping and Bishop, 1999) tells a story of how the data arise. A short hidden vector $z$ with $k$ entries is drawn from $\mathcal N(0,I)$. A matrix $W$ turns it into $d$ coordinates, and noise is added:

```math
x=Wz+\mu+\epsilon,\qquad \epsilon\sim\mathcal N(0,\sigma^2I).
```

What is the covariance of $x$? The parts $Wz$ and $\epsilon$ are independent, so their covariances add. The covariance of $Wz$ is $W\thinspace\mathbb E[zz^\top]\thinspace W^\top=WW^\top$. So $x\sim\mathcal N(\mu,WW^\top+\sigma^2I)$.

The maximum-likelihood solution is known in closed form. The noise variance $\sigma^2$ is the average of the discarded eigenvalues, and the columns of $W$ span the top $k$ principal directions, with lengths $\sqrt{\lambda_j-\sigma^2}$. In our example with $k=1$: $\sigma^2=0.5$ and $W=\sqrt{4.5-0.5}\thinspace u_1=(\sqrt2,\sqrt2)$. Then

```math
WW^\top+\sigma^2I=\begin{pmatrix}2&2\\2&2\end{pmatrix}+\begin{pmatrix}0.5&0\\0&0.5\end{pmatrix}=\begin{pmatrix}2.5&2\\2&2.5\end{pmatrix}=S.
```

The model reproduces the covariance exactly here. With more discarded directions of different variance, it replaces them all by their average.

What do we gain? The model has a likelihood, so held-out data can choose $k$. It can handle missing values with EM. And it says how sure it is about $z$. The posterior mean is $\mathbb E[z\mid x]=(W^\top W+\sigma^2I)^{-1}W^\top(x-\mu)$. For the first point, $W^\top(x-\mu)=3\sqrt2$ and $W^\top W+\sigma^2=4.5$, so $z=0.943$. Plain PCA would reconstruct $(1.5,1.5)$. The model gives $Wz=(1.333,1.333)$, a little closer to the mean, because part of the observed value is probably noise. The factor is $4/4.5=0.889$. As $\sigma^2\to0$ it tends to 1 and we get plain PCA.

**Factor analysis** is the same model with a different noise variance for each feature, $\epsilon\sim\mathcal N(0,\Psi)$ with a diagonal $\Psi$. PCA explains as much *variance* as possible. Factor analysis explains the *correlations*, and gives the rest of each feature to its own noise. A noisy feature that is unrelated to all others can dominate PCA, but factor analysis puts it into $\Psi$. There is no closed formula, so EM is used. In both models $W$ is unique only up to a rotation: for a rotation $R$, $(WR)(WR)^\top=WRR^\top W^\top=WW^\top$. Naming the factors is therefore an interpretation, not a finding.

### Computing PCA

The standard way is the SVD of the centred data matrix. Why not form $S$ and take its eigenvectors? Forming $X^\top X$ squares the singular values. If they are 1 and $10^{-9}$, the squares are 1 and $10^{-18}$, and the second is lost in double precision, which keeps about 16 digits. The SVD of $X$ still sees $10^{-9}$. If only the largest components matter and $d$ is small, the covariance route is fine and often faster.

Large data need other methods. For a few components, power iteration, Lanczos or the randomised SVD multiply the matrix by a few vectors, at a cost of about $O(Ndk)$ per pass. When the data do not fit in memory, **incremental PCA** updates the decomposition batch by batch.

If there are far more features than points, use the small $N\times N$ matrix $XX^\top$. If $XX^\top a=\kappa a$, multiply by $X^\top$ from the left: $X^\top X(X^\top a)=\kappa(X^\top a)$. So $X^\top a$, divided by its length, is an eigenvector of $X^\top X$ with the same eigenvalue. A thousand images with a million pixels need a table of a thousand by a thousand.

**How many components?** The **explained variance ratio** of component $j$ is $\lambda_j/\sum_i\lambda_i$. A common rule keeps enough components for, say, 95 percent. A **scree plot** draws the eigenvalues in order and looks for a gap. If the components feed a later model, choose $k$ by the validation score of that model.

**Fit on training data only.** The mean and the directions are learned quantities. Compute them on the training set and apply the same ones to validation and test data. Computing them on all data leaks information.

### Pitfalls and common questions

**Centring, standardising and whitening.** These are three different steps. *Centring* subtracts the mean, and PCA needs it. Without it, the first direction mostly points from the origin to the mean. *Standardising* also divides each feature by its standard deviation. PCA does not do this for you. If one feature is measured in grams instead of kilograms, its variance grows by a factor of a million, and it becomes the first component. Standardise when the units are arbitrary, and do not when the variances are meaningful and in the same unit. *Whitening* comes after PCA: divide the coordinate along component $j$ by $\sqrt{\lambda_j}$, so that every component has variance 1.

**Whitening amplifies noise.** A component with a tiny eigenvalue is often mostly noise. Dividing by its small standard deviation gives this noise the same weight as the main signal. Drop such components first, or divide by $\sqrt{\lambda_j+\epsilon}$.

**Variance is not relevance.** PCA never sees the labels. Suppose two classes differ by 1 unit along $x_2$, while both vary by 10 units along $x_1$. The first component is $x_1$, which says nothing about the class. Keeping one component destroys the information. This is why PCA before a classifier can hurt. Linear discriminant analysis (Chapter 8) and partial least squares use the labels.

**Uncorrelated is not independent.** The principal coordinates are uncorrelated. For Gaussian data they are then also independent. In general they are not. Let $u$ be $-1$, 0 or 1 with equal probability. The mean of $u\cdot u^2=u^3$ is 0, and so is the covariance of $u$ and $u^2$. Yet $u$ determines $u^2$ completely.

**Does PCA preserve distances?** With all components kept, yes, because it is only a shift and a rotation. When components are dropped, each distance can only get smaller, since squared terms are removed. The average squared distance is kept as large as any projection onto $k$ dimensions can keep it, but a particular pair of points can fall on top of each other.

**PCA is not feature selection.** Feature selection keeps some original columns. Each principal component mixes all columns. So you still need to measure all features, and the components are harder to explain. **Sparse PCA** adds a penalty that sets many entries of the directions to zero, and gives up a little variance for a readable result.

**Outliers.** One extreme point has a large square and can turn the first direction towards itself. **Robust PCA** writes the table as a low-rank matrix plus a sparse matrix of large errors, $X=L+E$, and looks for both. It was proposed, for example, to separate a fixed video background from moving objects.

**PCA and autoencoders.** An autoencoder is a network that compresses its input to $k$ numbers and then rebuilds it. If it is linear and trained with squared error, its best solution uses the same subspace as the top $k$ components (Baldi and Hornik, 1989). It need not find the components themselves: any invertible change of the $k$ numbers can be undone by the decoder. With nonlinear layers it can follow curved shapes, which PCA cannot, but it needs more data, more tuning, and has no guarantee of a global optimum (Chapter 22).

### Kernel PCA

PCA finds straight directions. For curved data we can first compute new features $\phi(x)$, such as squares and products, and run PCA on them. There may be very many features, or infinitely many. **Kernel PCA** avoids writing them down. It needs only the inner products $k(x,z)=\phi(x)^\top\phi(z)$, which a kernel function gives directly (Chapter 8).

*Step 1: centre.* PCA needs centred data. Let $m$ be the mean of the training features and $v_i=\phi(x_i)-m$. Put $K_{ij}=k(x_i,x_j)$. Multiplying out,

```math
v_i^\top v_j=K_{ij}-\frac1N\sum_sK_{is}-\frac1N\sum_sK_{sj}+\frac1{N^2}\sum_{s,t}K_{st}.
```

So we subtract the row mean and the column mean and add the total mean. In matrix form this is $\tilde K=HKH$ with $H=I-\mathbf1\mathbf1^\top/N$, where $\mathbf1$ is the column of ones. We never needed $\phi$ itself.

*Step 2: find the directions.* This is the trick from the previous section for more features than points. Every direction with positive variance is a combination $u=\sum_ic_iv_i$ of the training points. Take an eigenvector $a$ of $\tilde K$ with length one and eigenvalue $\kappa>0$, and set $u=\kappa^{-1/2}\sum_ia_iv_i$. Its squared length is $a^\top\tilde Ka/\kappa=1$. Now apply the covariance $C=\frac1N\sum_iv_iv_i^\top$. The product $v_i^\top u$ is $`\kappa^{-1/2}(\tilde Ka)_i=\kappa^{1/2}a_i`$, so

```math
Cu=\frac1N\sum_iv_i(v_i^\top u)=\frac{\kappa^{1/2}}N\sum_ia_iv_i=\frac{\kappa}{N}u.
```

So $u$ is a principal direction and its variance is $\kappa/N$.

*Step 3: project a new point.* The coordinate is $u^\top(\phi(x)-m)=\kappa^{-1/2}\sum_ia_iv_i^\top(\phi(x)-m)$. Multiply out the two differences and again only kernel values remain. Use the *training* mean $m$, not the mean of the test batch.

A small example shows all quantities. Take the points $-1,0,1$ and the kernel $k(x,z)=(xz)^2$, whose feature is $\phi(x)=x^2$. The features are 1, 0, 1, with mean $2/3$, so $v=(1/3,-2/3,1/3)$. The centred matrix is $\tilde K_{ij}=v_iv_j$, and its only positive eigenvalue is $\kappa=\frac19+\frac49+\frac19=\frac23$. The formula gives the variance $\kappa/N=2/9$. The variance of the numbers 1, 0, 1 is indeed $\frac23-\frac49=\frac29$. The new coordinate separates 0 from the two outer points, which no linear direction does on a line.

The price is a matrix with $N^2$ entries and a decomposition that costs $O(N^3)$. Going back from a kernel component to an input is also a separate problem, because most points of the feature space do not come from any input.

## Independent component analysis

Two people speak at the same time and two microphones record them. Each microphone hears a different mixture. Can we recover the two voices? This is the **cocktail-party problem**. **Independent component analysis** (ICA) assumes

```math
x=As,
```

where $s$ holds the unknown sources, which are statistically independent, and $A$ is an unknown mixing matrix. The goal is a matrix $W$ close to $A^{-1}$, so that $Wx$ gives the sources back.

**Why PCA is not enough.** PCA followed by whitening gives coordinates that are uncorrelated and have variance 1. Call them $y$, with covariance $I$. Rotate them by any rotation $R$. The covariance becomes $RIR^\top=RR^\top=I$, the same. So variances and correlations cannot tell which rotation is the right one. One rotation is still missing.

**What decides the rotation.** Take two independent sources that are each $+1$ or $-1$ with probability $1/2$. There are four equally likely pairs. Now rotate by 45 degrees: $y_1=(s_1+s_2)/\sqrt2$ and $y_2=(s_1-s_2)/\sqrt2$. The value of $y_1$ is $\sqrt2$, 0, 0 or $-\sqrt2$. The two new coordinates are still uncorrelated. But they are not independent: when $y_1=0$, $y_2$ is certainly not 0.

The rotated values also look more like a bell curve, with much weight in the middle. A number that measures this is the **excess kurtosis**, $\mathbb E[y^4]-3$ for a variable with mean 0 and variance 1. It is 0 for a Gaussian. For a source it is $1-3=-2$. For $y_1$ it is $\frac12\cdot4-3=-1$, closer to 0. This is a general effect. The central limit theorem says that sums of independent variables tend towards a Gaussian. So mixtures look more Gaussian than the sources, and we should turn the axes until each coordinate is as *non-Gaussian* as possible. FastICA does this, with kurtosis or a more robust measure.

**What cannot be recovered.** If the sources are Gaussian, every rotation of them is again a pair of independent Gaussians. Nothing distinguishes the right one, and ICA fails. At most one source may be Gaussian. Also, the order and the size of the sources stay unknown: we can multiply a source by 2 and divide its column of $A$ by 2 without changing $x$.

**Maximum likelihood.** If we assume a density $p$ for each source, the change-of-variables rule (Chapter 3) gives the log-likelihood of one observation as $\sum_j\log p(w_j^\top x)+\log|\det W|$, where $w_j^\top$ is a row of $W$. The second term stops $W$ from shrinking to zero. The logistic density is a common choice (CS229 notes on ICA, [S12](source:S12)). PCA, in contrast, orders its directions by variance. ICA directions have no natural order and need not be perpendicular.

## Other clustering methods

K-means needs a number of clusters, compact groups and a mean. Each method in this part drops at least one of these requirements. The table gives the overview, and the sections explain each row.

| Method | You choose | Shape of clusters | Marks noise? | Typical cost |
|---|---|---|---|---|
| K-means | $K$ | round, similar width | no | $NKd$ per round |
| Gaussian mixture | $K$, covariance type | ellipses | no, but gives densities | $NKd^2$ per round, plus $Kd^3$ |
| Hierarchical | linkage, cut height | depends on linkage | no | $N^2$ memory |
| DBSCAN | radius, MinPts | any | yes | about $N\log N$ with a good index, up to $N^2$ |
| HDBSCAN | smallest cluster size | any, different densities | yes | similar to DBSCAN, often slower |
| Mean shift | bandwidth | around density peaks | possible | $N^2$ per round |
| Affinity propagation | preference | around real examples | no | $N^2$ per round |
| Spectral | graph, $K$ | any, if well connected | no | eigenvectors of an $N\times N$ matrix |
| Louvain, Leiden | graph, resolution | groups in a network | no | nearly linear in the edges |

### Hierarchical clustering

**Agglomerative clustering** starts with each point in its own cluster and repeatedly merges the closest pair of clusters. A **dendrogram** draws those merges as branches. Cutting the diagram at a chosen distance gives a flat grouping. The rule that assigns a distance to a pair of clusters is called their **linkage**.

In single linkage, compare the closest two points from different clusters. In complete linkage, compare the farthest pair. In average linkage, average the distances over all cross-cluster pairs. For clusters $\lbrace0,2\rbrace$ and $\lbrace5,9\rbrace$ on a line, the four distances are 5, 9, 3 and 7. Single linkage uses 3, complete linkage uses 9, and average linkage uses $(5+9+3+7)/4=6$. Repeated short connections can make single linkage join otherwise separate groups through a chain of points. It gives the same hierarchy as connecting points by a minimum spanning tree and removing edges from longest to shortest, up to tie conventions. (A **minimum spanning tree** connects all points with edges of the smallest possible total length.)

Ward's linkage instead measures how much the combined cluster increases the within-cluster sum of squared distances to the mean. The two separate clusters have means 1 and 7 and errors 2 and 8. The combined mean is 4, with error $16+4+1+25=46$, so Ward's merge increases the error by $46-2-8=36$. A direct formula gives the same number: with sizes $n_a$, $n_b$ and means $\mu_a$, $\mu_b$, the increase is

```math
\frac{n_an_b}{n_a+n_b}\Vert\mu_a-\mu_b\Vert^2=\frac{2\cdot2}{4}\cdot6^2=36.
```

The raw linkage height shown by software can use a rescaled version of that increase.

The simple method scans all remaining pairs after each of the $N-1$ merges, which costs $O(N^3)$. Better bookkeeping reduces this to $O(N^2\log N)$ or $O(N^2)$. The table of distances still has about $N^2/2$ entries. For 100,000 points that is 40 gigabytes at 8 bytes each, so large data sets are first reduced, for example to a few thousand k-means centroids.

### Density-based clustering: DBSCAN

DBSCAN measures density within a radius. Choose a distance metric, a radius $\epsilon$, and a count $m$ called **MinPts**. In the convention used here, the neighborhood counts the point itself and includes points at distance exactly $\epsilon$. A **core point** has at least $m$ neighbors under that convention. Connect core points within $\epsilon$ of each other and use those connections to form cluster cores. A **border point** has too few close neighbors to be core but is within $\epsilon$ of a core point. A point that meets neither condition is **noise**. A border point can touch more than one cluster core. An implementation needs a tie convention, and such a point cannot join the two cores because it is not itself core.

Take one-dimensional points $0,0.2,0.4,0.75,2$, radius $0.4$ and $m=3$, using absolute distance. The first three points are core because each has at least three points within the inclusive radius. The point 0.75 sees itself and 0.4, so it is border. The point 2 sees only itself and is noise.

**Choosing the radius.** For each point, compute the distance to its $m$-th nearest neighbour, sort these values, and plot them. Points inside clusters give small values and noise gives large ones. A sharp bend in the curve suggests a radius.

DBSCAN needs no number of clusters, finds rings and other shapes, and marks noise. Its main weakness is the single radius. If one cluster is dense and another is sparse, a radius that suits one is wrong for the other. In high dimensions the distances also become similar, and no radius separates near from far.

### OPTICS and HDBSCAN: many densities at once

Two methods remove the fixed radius. Both use two definitions.

The **core distance** of a point is the smallest radius at which it would be a core point, that is, the distance to its $m$-th nearest point, counting itself. In the example above with $m=3$, the core distances are $0.4$, $0.2$, $0.35$, $0.55$ and $1.6$.

The **mutual reachability distance** of two points $a$ and $b$ is

```math
\max\big(\mathrm{core}(a),\mathrm{core}(b),d(a,b)\big).
```

This is the smallest radius at which both points are core and directly connected. Points in sparse regions are pushed away from everything, and dense regions stay as they are. For 0 and 0.2 it is $\max(0.4,0.2,0.2)=0.4$. For 0.75 and 2 it is $\max(0.55,1.6,1.25)=1.6$.

**HDBSCAN** (Campello, Moulavi and Sander, 2013) runs single linkage on these distances. The result is a tree that holds the DBSCAN clusters for *all* radii at once. It then walks down the tree from large radius to small. If a split leaves one side with fewer points than the chosen minimum cluster size, we say that the cluster only lost a few points. If both sides are large enough, it is a real split. Finally it keeps the clusters that live longest. With $\lambda=1/\text{radius}$, a cluster's **stability** is the sum over its points of $\lambda$ at the moment the point leaves minus $\lambda$ at the moment the cluster is born. A parent is kept if it is more stable than its chosen descendants together, and otherwise the descendants are kept.

**OPTICS** (Ankerst and others, 1999) visits the points in an order that always goes next to the point that is easiest to reach, and records that reach distance. In a plot of the distances, clusters are valleys: deep ones are dense, shallow ones are sparse.

The laboratory "Small clustering checks" shows the difference. Two dense groups lie close together and a third is wide and sparse. Of 100 radii tried for DBSCAN, the best reaches an ARI of 0.728. HDBSCAN reaches 1.000 without a radius. With radius 0.30, DBSCAN finds the two dense groups and calls the whole sparse group noise. With a radius large enough for the sparse group, the two dense groups merge. (For the score, each noise point counts as its own group. Otherwise a cluster that was rejected as noise would look like a correct cluster.)

### Mean shift: climb to the density peaks

Imagine the density of the data as a landscape with hills. **Mean shift** starts from each point and walks uphill. Points that reach the same top form a cluster.

One step is simple: replace the present position $x$ by the mean of the points near it. "Near" is defined by a **bandwidth**, a radius for the window or a width for weights. Take the points $0,1,2,8,9$ and a window of radius 2. From 0, the window holds 0, 1 and 2, with mean 1. From 1, it holds the same points, so we stay. From 2 we also move to 1. From 8 and 9 we move to 8.5. The result is two clusters with peaks at 1 and 8.5.

Why does the mean go uphill? Use Gaussian weights $w_i=\exp(-\Vert x-x_i\Vert^2/(2h^2))$. The estimated density is proportional to $\sum_iw_i$. The derivative of $w_i$ with respect to $x$ is $w_i(x_i-x)/h^2$. So the gradient of the density is proportional to

```math
\sum_iw_i(x_i-x)=\Big(\sum_iw_i\Big)\left(\frac{\sum_iw_ix_i}{\sum_iw_i}-x\right).
```

The bracket is the step from $x$ to the weighted mean. It points in the direction of the gradient, which is the steepest way up. The factor in front is small where data are sparse, so the steps there are long relative to the gradient.

Mean shift does not need $K$. The bandwidth decides it: a small one gives many peaks, a large one gives a single peak. Each round compares every point with every other, so it suits small data in few dimensions. Image segmentation and object tracking are its classic uses.

### Affinity propagation: points vote for examples

**Affinity propagation** (Frey and Dueck, 2007) chooses some of the data points as **exemplars** and assigns every other point to one of them. It is related to k-medoids, but $K$ is not given.

The input is a similarity $s(i,k)$ for each pair, for example minus the squared distance. The value $s(k,k)$, called the **preference**, says how suitable point $k$ is as an exemplar before looking at the others. The goal is to choose exemplars so that this sum is as large as possible: the similarity of each point to its exemplar, plus the preference of each exemplar.

Take the points $0,1,2,8,9$ and let every preference be $p$. With exemplars 1 and 8, the points 0, 2 and 9 each lose 1, so the sum is $-3+2p$. With only one exemplar, the best choice is 2, with sum $-(4+1+36+49)+p=-90+p$. Two exemplars win when $-3+2p>-90+p$, that is, when $p>-87$. With every point its own exemplar the sum is $5p$, which is better than $-3+2p$ when $p>-1$. So the preference decides the number of clusters: $-0.5$ gives five, $-20$ gives two and $-200$ gives one. The laboratory confirms these three results.

Trying all sets of exemplars is impossible for large data. The algorithm passes two kinds of messages between pairs of points. The *responsibility* $r(i,k)$ says how much better $k$ is for $i$ than the best alternative. The *availability* $a(i,k)$ says how much support $k$ has from other points:

```math
r(i,k)=s(i,k)-\max_{k'\ne k}\big(a(i,k')+s(i,k')\big),\qquad
a(i,k)=\min\Big(0,\;r(k,k)+\sum_{i'\ne i,k}\max(0,r(i',k))\Big)\ \ (i\ne k),
```

and $a(k,k)=\sum_{i'\ne k}\max(0,r(i',k))$. At the end, point $i$ chooses the $k$ with the largest $a(i,k)+r(i,k)$. New messages are averaged with old ones, which is called *damping*, because otherwise they can oscillate. The method is a heuristic: it often finds a good set, without a guarantee. It stores $N^2$ messages, so it is used for up to some thousands of points.

### Spectral clustering

Two rings, one inside the other, defeat k-means. Yet each ring is a chain of close neighbours. **Spectral clustering** uses this. It builds a graph of neighbours, computes new coordinates from the graph, and runs k-means on the new coordinates.

**The graph.** Let $W_{ij}\ge0$ be the similarity of points $i$ and $j$, for example $\exp(-\Vert x_i-x_j\Vert^2/2\sigma^2)$, kept only for near neighbours. The **degree** $d_i=\sum_jW_{ij}$ is the total weight at point $i$. Let $D$ be the diagonal matrix of degrees. The **graph Laplacian** is $L=D-W$.

**What the Laplacian measures.** Give each point a number $f_i$. Then

```math
f^\top Lf=\sum_id_if_i^2-\sum_{i,j}W_{ij}f_if_j=\tfrac12\sum_{i,j}W_{ij}(f_i-f_j)^2.
```

For the second equality, expand the square: the terms $f_i^2$ and $f_j^2$ each give $\frac12\sum_id_if_i^2$, and the middle term gives $-\sum W_{ij}f_if_j$. So $f^\top Lf$ is small when strongly connected points have similar numbers. If the graph has two separate parts, we can give 0 to one part and 1 to the other, and the value is exactly 0. In general, the number of zero eigenvalues of $L$ is the number of connected parts.

**A small example.** Take four points in a row. The first two are connected with weight 1, the last two with weight 1, and the middle pair with weight 0.1. The degrees are 1, 1.1, 1.1 and 1, so

```math
L=\begin{pmatrix}1&-1&0&0\\-1&1.1&-0.1&0\\0&-0.1&1.1&-1\\0&0&-1&1\end{pmatrix}.
```

The smallest eigenvalue is 0, with all entries equal, which says nothing. For the second, try the form $(1,b,-b,-1)$. The first row gives $1-b=\lambda$. The second gives $-1+1.2b=\lambda b$. Put $b=1-\lambda$ into it: $\lambda^2-2.2\lambda+0.2=0$, so $\lambda=1.1-\sqrt{1.01}=0.095$ and $b=0.905$. The vector is $(1,0.905,-0.905,-1)$. The two pairs now sit at opposite ends, and any simple method can split them.

**The general recipe.** Compute the eigenvectors of the $K$ smallest eigenvalues, use the entries of point $i$ in these vectors as its new coordinates, and run k-means there. In practice one uses a **normalised** Laplacian, which divides by the degrees. It prevents the method from cutting off single points with few connections. For two groups this means solving $Lf=\lambda Df$. The theory section shows that this comes from the problem of finding the best cut, made easier by allowing real numbers instead of two labels.

Two choices matter. The graph must connect points inside a cluster and not across clusters, so the number of neighbours or the width $\sigma$ needs care. And the number of clusters can be suggested by the **eigengap**: choose $K$ so that the first $K$ eigenvalues are small and the next is clearly larger. The cost lies in the eigenvectors, which is acceptable for sparse graphs. Chapter 49 develops graph Laplacians further.

### Communities in networks: modularity, Louvain and Leiden

Sometimes the data are already a network: people who write to each other, or papers that cite each other. A **community** is a group with many edges inside and few to the outside. But how many is "many"?

**Modularity** (Newman and Girvan, 2004) compares with chance. Let the graph have $m$ edges, let $L_c$ be the number of edges inside community $c$, and let $d_c$ be the sum of the degrees of its nodes. Cut every edge into two halves and join the halves at random. There are $2m$ halves, and $d_c$ of them belong to $c$. Both ends of a random edge fall into $c$ with probability about $(d_c/2m)^2$. So

```math
Q=\sum_c\left[\frac{L_c}{m}-\Big(\frac{d_c}{2m}\Big)^2\right]
```

is the share of edges inside communities minus the share expected by chance.

Take two triangles joined by one edge. There are $m=7$ edges. Each triangle has $L_c=3$ and degree sum 7. So $Q=2(3/7-(7/14)^2)=0.857-0.5=0.357$. With all six nodes in one community, $Q=1-1=0$.

Finding the best $Q$ is NP-hard. The **Louvain** algorithm (Blondel and others, 2008) is a fast heuristic with two phases:

1. Start with each node alone. Go through the nodes and move each one to the neighbouring community that raises $Q$ most, if any does. Repeat until no move helps.
2. Turn each community into a single node, with the edge weights added up. Return to phase 1 on this smaller graph.

It stops when $Q$ no longer rises. It handles graphs with many millions of edges, because each move needs only the neighbours of a node.

Louvain has a known defect. A node that holds a community together can move away in a later step, and the rest can stay together as one "community" although it is no longer connected. The **Leiden** algorithm (Traag, Waltman and van Eck, 2019) adds a refinement phase between the two: each community is first split into well-connected parts, and these parts become the nodes of the smaller graph. It guarantees connected communities, and it is usually faster too.

Modularity itself has a **resolution limit** (Fortunato and Barthélemy, 2007). In a large network it can prefer to merge small groups that are clearly separate. The standard example is a ring of 30 cliques of 5 nodes each, where neighbours in the ring share one edge. (A **clique** is a group in which every pair is connected.) The natural answer is 30 communities, with $Q=0.8758$. Merging neighbouring cliques in pairs gives a higher value, $0.8879$. In our run, Louvain returned 18 groups. The reason is that $m$ is in the formula: when the whole network grows, the expected number of edges between two small groups falls below one, and then a single real edge looks like strong evidence. A **resolution parameter** in front of the second term, or running the method again inside each large community, helps.

### Laboratory: small clustering checks

This code produces the gap table, the comparison of DBSCAN and HDBSCAN, and the results for mean shift, affinity propagation and modularity quoted above.

```python
def small_clustering_checks():
    import numpy as np, networkx as nx
    from sklearn.cluster import KMeans, DBSCAN, HDBSCAN, AffinityPropagation, MeanShift
    from sklearn.metrics import adjusted_rand_score as ari
    rng = np.random.default_rng(1020)
    # 1. Gap statistic on three separated groups of 60 points.
    X = np.concatenate([rng.normal(c, 1.0, (60, 2)) for c in ([0, 0], [8, 0], [4, 7])])
    log_w = lambda data, k: np.log(KMeans(k, n_init=10, random_state=0).fit(data).inertia_)
    B, box = 20, (X.min(0), X.max(0))
    real, fake = [], []
    for k in range(1, 6):
        real.append(log_w(X, k))
        fake.append([log_w(np.random.default_rng(100 + b).uniform(*box, X.shape), k) for b in range(B)])
    real, fake = np.array(real), np.array(fake)
    gap, s = fake.mean(1) - real, fake.std(1) * np.sqrt(1 + 1 / B)
    chosen = next(k + 1 for k in range(4) if gap[k] >= gap[k + 1] - s[k + 1])
    for k in range(5):
        print(f"K={k+1}: log W {real[k]:.3f}, reference {fake[k].mean():.3f}, gap {gap[k]:.3f}, s {s[k]:.3f}")
    assert chosen == 3
    # 2. Two dense groups and one sparse group: no single DBSCAN radius recovers all three.
    centres, widths = ([0, 0], [.8, 0], [25, 0]), (.1, .1, 4.0)
    Y = np.concatenate([rng.normal(c, w, (150, 2)) for c, w in zip(centres, widths)])
    label = np.repeat([0, 1, 2], 150)
    radii = np.linspace(.05, 5, 100)
    # Give every noise point its own label. Otherwise ARI would reward "all noise" as if it were a cluster.
    alone = lambda z: np.where(z < 0, -1 - np.arange(len(z)), z)
    best = max((ari(label, alone(DBSCAN(eps=e, min_samples=10).fit_predict(Y))), e) for e in radii)
    h = HDBSCAN(min_cluster_size=15, copy=True).fit_predict(Y)
    small = DBSCAN(eps=.3, min_samples=10).fit_predict(Y)
    print(f"DBSCAN radius 0.30: clusters {small.max() + 1}, noise {np.mean(small < 0):.3f}")
    print(f"best DBSCAN radius {best[1]:.2f}: ARI {best[0]:.3f}; HDBSCAN: ARI {ari(label, alone(h)):.3f}, "
          f"clusters {h.max() + 1}, noise {np.mean(h < 0):.3f}")
    # 3. Mean shift and affinity propagation on five points.
    Z = np.array([[0.], [1.], [2.], [8.], [9.]])
    modes = np.sort(MeanShift(bandwidth=2).fit(Z).cluster_centers_.ravel())
    assert np.allclose(modes, [1, 8.5])
    for preference in (-.5, -20, -200):
        ap = AffinityPropagation(preference=preference, damping=.8, max_iter=2000, random_state=0).fit(Z)
        print("affinity propagation, preference", preference, "exemplars", np.sort(Z[ap.cluster_centers_indices_].ravel()))
    # 4. Modularity: two triangles, then a ring of 30 cliques of 5 nodes.
    q = nx.community.modularity
    two = nx.Graph([(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (2, 3)])
    assert np.isclose(q(two, [{0, 1, 2}, {3, 4, 5}]), 6 / 7 - 1 / 2)
    ring = nx.ring_of_cliques(30, 5)
    single = [set(range(5 * i, 5 * i + 5)) for i in range(30)]
    pairs = [single[i] | single[i + 1] for i in range(0, 30, 2)]
    found = nx.community.louvain_communities(ring, seed=1)
    print(f"ring of cliques: Q(single) {q(ring, single):.4f}, Q(pairs) {q(ring, pairs):.4f}, Louvain finds {len(found)} groups")
small_clustering_checks()
```

## Maps of high-dimensional data

### Manifold learning

Imagine a sheet of paper rolled up in space. The points on it need three coordinates, but an ant on the paper needs only two. Such a curved, lower-dimensional surface is called a **manifold**. PCA can only project the roll onto a plane, which puts different layers on top of each other. Three classic methods unroll it using neighbours.

**Isomap** measures distance along the surface. It connects each point to its nearest neighbours and takes the length of the shortest path in this graph as the distance between two points. Then it looks for points in the plane with these distances. This last step is **classical multidimensional scaling**. Given a table of squared distances $D^{(2)}$, compute $B=-\frac12HD^{(2)}H$ with the centring matrix $H=I-\mathbf1\mathbf1^\top/N$. For centred points, $B$ is exactly the table of inner products, so its top eigenvectors, multiplied by the square roots of the eigenvalues, are the coordinates.

A check with three points on a line at $-1$, 0 and 1 shows this. The squared distance between points $i$ and $j$ is $y_i^2+y_j^2-2y_iy_j$. The centring removes the first two terms, because each depends on only one index, and $-\frac12$ turns the last one into $y_iy_j$.

**Locally linear embedding** (LLE) writes each point as a weighted mean of its neighbours, and then finds points in the plane that satisfy the same weights. **Laplacian eigenmaps** use the eigenvectors of the graph Laplacian, exactly as in spectral clustering, as coordinates.

All three depend on the graph. One wrong connection between two layers of the roll, a "short circuit", destroys the result.

### t-SNE

**t-SNE** (van der Maaten and Hinton, 2008) makes a picture in which near neighbours stay near. It turns distances into probabilities, once in the original space and once in the picture, and moves the picture points until the two agree.

**Step 1: probabilities in the original space.** Point $i$ "chooses" point $j$ as neighbour with probability

```math
p_{j\mid i}=\frac{\exp(-\Vert x_i-x_j\Vert^2/2\sigma_i^2)}{\sum_{k\ne i}\exp(-\Vert x_i-x_k\Vert^2/2\sigma_i^2)}.
```

Each point has its own width $\sigma_i$. Points in dense regions get a small one, and points in sparse regions get a large one. How is it set? The user gives one number, the **perplexity**, which works as an effective number of neighbours. It is $2^{H}$, where $H=-\sum_jp_{j\mid i}\log_2p_{j\mid i}$ is the entropy. With four equally likely neighbours, $H=2$ and the perplexity is 4. With probabilities $\frac12,\frac14,\frac14$, $H=1.5$ and it is $2^{1.5}=2.83$: fewer than three, because one neighbour dominates. For each point, a binary search finds the $\sigma_i$ that gives the requested value, typically between 5 and 50.

The two directions are then averaged, $p_{ij}=(p_{j\mid i}+p_{i\mid j})/(2N)$, so that every point has some influence, also an outlier.

**Step 2: probabilities in the picture.** For picture positions $y_i$,

```math
q_{ij}=\frac{(1+\Vert y_i-y_j\Vert^2)^{-1}}{\sum_{k\ne l}(1+\Vert y_k-y_l\Vert^2)^{-1}}.
```

This is not a Gaussian. It is a Student-$`t`$ curve with one degree of freedom, which falls much more slowly.

**Step 3: make them agree.** Gradient descent minimises $D_{\mathrm{KL}}(P\Vert Q)=\sum_{i\ne j}p_{ij}\log(p_{ij}/q_{ij})$.

**Why the slow curve?** A point in 10 dimensions can have many neighbours at the same moderate distance. In the plane there is no room for them, so they would be pushed into the middle. This is the **crowding problem**. Suppose a pair needs a similarity of 0.01. With the Gaussian $e^{-r^2}$, the distance must be 2.15. With $1/(1+r^2)$, it must be 9.95. The slow curve lets moderately similar points move far apart, and free space appears between groups.

**What the picture does not show.** Look at the loss. If a true neighbour ($p_{ij}$ large) is placed far away ($q_{ij}$ small), the term is large. If two unrelated points ($p_{ij}$ almost 0) are placed close together, the term is almost 0. So t-SNE cares about keeping neighbours together and cares little about the rest. Three warnings follow. The distance between two groups in the picture means little. The size of a group means little, because each $\sigma_i$ adapts to the local density. And with a small perplexity, even pure noise can look like clusters. Use several perplexities and seeds, and test a suspected cluster in the original space.

In practice the data are first reduced to about 50 dimensions with PCA. The early steps multiply all $p_{ij}$ by a constant, often 12, so that groups form before the fine arrangement; this is called **early exaggeration**. The simple version compares all pairs. The Barnes–Hut version treats distant groups of points as one and costs $O(N\log N)$ per step.

### UMAP

**UMAP** (McInnes, Healy and Melville, 2018) has the same aim. It builds a graph of the $k$ nearest neighbours. The weight from $i$ to $j$ is $\exp(-(d_{ij}-\rho_i)/\sigma_i)$, where $\rho_i$ is the distance to the nearest neighbour, so that each point is fully connected to at least one other. Two directed weights $a$ and $b$ are joined as $a+b-ab$, the probability that at least one of two independent edges exists. The picture then minimises a cross-entropy between these weights and similar weights in the plane. This loss has two parts: one pulls connected points together, the other pushes unconnected points apart. Only a few random unconnected pairs are used per step, which makes it fast.

UMAP is usually faster than t-SNE on large data and can place new points. People often say that it keeps the global structure better. Part of this difference comes from the starting positions: UMAP starts from a spectral embedding by default. If t-SNE starts from PCA, the difference becomes smaller (Kobak and Linderman, 2021). The three warnings above hold for UMAP too. Do not cluster the picture and report the clusters as facts. Both methods are for looking at data, not for measuring it.

## Random projections

PCA studies the data to find good directions. Can we choose the directions at random instead? The **Johnson–Lindenstrauss lemma** says yes, if we only want to keep distances. Any $N$ points can be mapped to about $\epsilon^{-2}\log N$ dimensions so that every squared distance changes by at most a factor $1\pm\epsilon$.

The map is a matrix $R$ with $k$ rows and $d$ columns, whose entries are independent Gaussians with mean 0 and variance $1/k$. Take a fixed vector $v$. Each entry of $Rv$ is a sum of independent Gaussians, so it is Gaussian with mean 0 and variance $\Vert v\Vert^2/k$. Its expected square is therefore $\Vert v\Vert^2/k$. Adding $k$ of them,

```math
\mathbb E\Vert Rv\Vert^2=k\cdot\frac{\Vert v\Vert^2}{k}=\Vert v\Vert^2.
```

So lengths are right on average. More entries mean more averaging, and the relative error is about $\sqrt{2/k}$. For $k=800$ this is 5 percent.

For all pairs at once we need a small failure probability for each pair. The theory section proves the bound

```math
P\Big(\big|\Vert Rv\Vert^2-\Vert v\Vert^2\big|>\epsilon\Vert v\Vert^2\Big)\le2e^{-k(\epsilon^2/2-\epsilon^3/3)/2}.
```

There are fewer than $N^2/2$ pairs. The probability that any one of them fails is at most the sum, $N^2e^{-k(\epsilon^2/2-\epsilon^3/3)/2}$. For $N=10{,}000$, $\epsilon=0.2$ and a failure probability of 0.01, this asks for $k=2{,}657$. The original dimension $d$ does not appear at all. It can be a million.

The lemma has limits. It protects distances between the given points, not the meaning of features. The $\epsilon^{-2}$ is expensive: one percent accuracy needs a very large $k$, often larger than $d$ itself. Random projections are used for approximate nearest-neighbour search, for sketching large matrices, for the randomised SVD (Chapter 1) and for compressing gradients.

## Matrix factorization

PCA writes a table as a product of a tall and a wide matrix of small rank. Other methods use the same form with other rules.

**Nonnegative matrix factorization** (NMF) approximates a nonnegative matrix as $X\approx WH$ with $W\ge0$ and $H\ge0$. Suppose the rows of $X$ are documents and the columns are word counts. A row of $H$ is then a *topic*, a list of word weights, and a row of $W$ says how much of each topic a document has. Because nothing can be negative, parts are only added and never cancel. PCA components, in contrast, have both signs and are hard to read as parts.

There is no closed formula. A simple method alternates two multiplicative updates (Lee and Seung, 2001), where the products and quotients are taken entry by entry:

```math
H\leftarrow H\odot\frac{W^\top X}{W^\top WH},\qquad W\leftarrow W\odot\frac{XH^\top}{WHH^\top}.
```

If the model predicts too little in some place, the numerator is larger than the denominator and the entry grows. Nonnegative entries stay nonnegative, and the squared error never rises. The problem is nonconvex, so the result depends on the start. The solution is also not unique: we can multiply a topic by 2 and divide its weights by 2.

**Matrix completion** has a table with most entries missing, such as ratings of films by users. It fits $UV^\top$ to the known entries only, with a penalty on large values, and uses the product to predict the rest. If $V$ is fixed, each user's row of $U$ is an ordinary ridge regression. Alternating between the two sides gives *alternating least squares* (Chapter 54). Filling the gaps with zeros and running an SVD is a common mistake, because it teaches the model that unknown means zero.

Low rank also appears inside neural networks: in LoRA adapters (Chapter 35) and in the compression of weight matrices (Chapter 45).

## Self-organizing maps

A **self-organizing map** (SOM; Kohonen, 1982) is k-means with one addition: the centres are arranged on a grid, and grid neighbours are trained to be similar. The result is a small map of the data. Interviewers mainly ask what it is and how it differs from k-means.

### The algorithm

The map has $M$ units. Unit $j$ has a fixed place $r_j$ on the grid and a movable **prototype** $w_j$ in the data space. For an input $x$, the **best-matching unit** $c(x)$ is the one whose prototype is nearest. The update then moves the winner and also its neighbours *on the grid* towards $x$:

```math
w_j\leftarrow w_j+\eta(t)\thinspace h_{c(x),j}(t)\thinspace(x-w_j),\qquad h_{cj}(t)=\exp\left(-\frac{\lVert r_c-r_j\rVert^2}{2\sigma(t)^2}\right).
```

Here $\eta(t)$ is a learning rate and $h$ is a weight that is 1 for the winner and falls with grid distance. The width $\sigma(t)$ of the neighbourhood and the learning rate both shrink during training.

Do one step. Three units sit at places 0, 1, 2 of a line, with prototypes 0, 5 and 10. The input is $x=6$, with $\eta=0.5$ and $\sigma=1$. The nearest prototype is 5, so unit 1 wins and moves to $5+0.5\cdot1\cdot1=5.5$. Its two neighbours have weight $e^{-1/2}=0.607$. They move to $0+0.5\cdot0.607\cdot6=1.820$ and $10-0.5\cdot0.607\cdot4=8.787$. In k-means only the winner would have moved.

The **batch SOM** has no learning rate. It assigns all points to their best units and then sets each prototype to a weighted mean, $w_j=\sum_ih_{c(x_i),j}x_i/\sum_ih_{c(x_i),j}$.

### Relation to k-means

If the neighbourhood width is zero, then $h_{cj}$ is 1 for the winner and 0 for all others, and the batch SOM is exactly Lloyd's algorithm. With a wide neighbourhood, all prototypes move together. During training the width shrinks. At first the whole map unfolds over the data, like a net that is being stretched, and later each unit specialises. The price is a slightly larger distance from points to prototypes. The gain is an ordered map.

### Judging and reading a map

The **quantisation error** is the mean distance from a point to its best prototype. The **topographic error** is the share of points whose best and second-best units are not neighbours on the grid. The first measures accuracy and the second measures order. A **U-matrix** shows for each unit the mean distance between its prototype and those of its grid neighbours. High values form ridges between clusters.

Two cautions. First, the original algorithm has no objective function that it always lowers (Erwin, Obermayer and Schulten, 1992), so the argument that proves that k-means stops does not carry over. A changed rule for the winner, which minimises $\sum_jh_{cj}\lVert x-w_j\rVert^2$, restores one for a fixed width (Heskes, 1999). Second, the number of units in a region is not proportional to the data there. For a one-dimensional map, the density of prototypes grows like $p(x)^{2/3}$, where $p$ is the data density (Ritter and Schulten, 1986). Dense regions receive less than their share, so do not read the map as a density plot.

**Alternatives.** *Neural gas* ranks the prototypes by distance to the input and needs no grid. It fits better and gives no map. The *generative topographic mapping* (Bishop, Svensén and Williams, 1998) is a probabilistic version with a likelihood. T-SNE and UMAP usually keep neighbours better, but they give no prototypes. So the short answer to "SOM or k-means?" is: a SOM is k-means with an ordering constraint, useful when the arrangement of the prototypes is itself what you want.

### Laboratory: unfolding a curved strip

The data lie on three quarters of a cylinder surface in $\mathbb R^3$, a curved strip described by its angle $t$ and its height. A $20\times3$ batch SOM should lay its long axis along $t$. The laboratory compares it with k-means with 60 centres and varies the initial neighbourhood width.

```python
import numpy as np
# Laboratory: a self-organizing map on a curved strip in 3-D, compared with k-means of the same size.
som_rng = np.random.default_rng(1001)
som_t = som_rng.uniform(0, 1.5 * np.pi, 3000)                         # a curved strip (three quarters of a cylinder)
som_X = np.c_[np.cos(som_t), som_rng.uniform(-0.3, 0.3, 3000), np.sin(som_t)]
som_grid = np.array([(i, j) for i in range(20) for j in range(3)], float)   # a 20 x 3 map

def som_train(X, grid, epochs, rng, sigma0=10.0, sigmaT=0.3):
    """Batch SOM: each epoch, assign points to their best-matching unit, then set every prototype to the
    neighbourhood-weighted mean of the data. With sigma -> 0 this is exactly a k-means (Lloyd) step."""
    W = X[rng.choice(len(X), len(grid), replace=False)].copy()
    g2 = ((grid[:, None, :] - grid[None, :, :]) ** 2).sum(-1)        # squared grid distances between units
    for e in range(epochs):
        sigma = sigma0 * (sigmaT / sigma0) ** (e / max(1, epochs - 1))  # exponential shrinking of the neighbourhood
        bmu = ((X[:, None, :] - W[None]) ** 2).sum(-1).argmin(1)
        H = np.exp(-g2[bmu] / (2 * sigma ** 2))                      # n x units neighbourhood weights
        W = (H.T @ X) / H.sum(0)[:, None]
    return W

def som_errors(X, W, grid):
    d = ((X[:, None, :] - W[None]) ** 2).sum(-1)
    order = np.argsort(d, 1)
    qe = np.sqrt(d[np.arange(len(X)), order[:, 0]]).mean()        # quantisation error
    adjacent = np.abs(grid[order[:, 0]] - grid[order[:, 1]]).max(1) <= 1
    return qe, 1 - adjacent.mean()                                    # topographic error: 1st and 2nd BMU not neighbours

def som_kmeans(X, k, rng, iters=100):
    C = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        a = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        C = np.array([X[a == j].mean(0) if np.any(a == j) else C[j] for j in range(k)])
    return C

som_W = som_train(som_X, som_grid, 40, np.random.default_rng(1002))
som_qe, som_te = som_errors(som_X, som_W, som_grid)
km_C = som_kmeans(som_X, len(som_grid), np.random.default_rng(1003))
km_qe, km_te = som_errors(som_X, km_C, som_grid)                     # k-means units have no grid: arbitrary order
print(f"SOM 20x3: quantisation error {som_qe:.3f}, topographic error {som_te:.3f}")
print(f"k-means 60: quantisation error {km_qe:.3f}, topographic error with arbitrary grid {km_te:.3f}")
# Does the map's long axis follow the spiral parameter? Rank correlation between grid column and t.
from scipy.stats import spearmanr
bmu = ((som_X[:, None, :] - som_W[None]) ** 2).sum(-1).argmin(1)
print(f"Spearman correlation of map coordinate with position along the strip: {abs(spearmanr(som_grid[bmu, 0], som_t)[0]):.3f}")
for s0 in (5.0, 0.3):                                                # smaller initial neighbourhoods
    Ws = som_train(som_X, som_grid, 40, np.random.default_rng(1002), sigma0=s0)
    bs = ((som_X[:, None, :] - Ws[None]) ** 2).sum(-1).argmin(1)
    print("initial sigma %.1f: quantisation %.3f, topographic %.3f, rank correlation %.3f" % (
        s0, *som_errors(som_X, Ws, som_grid), abs(spearmanr(som_grid[bs, 0], som_t)[0])))
```

| Method | Quantisation error | Topographic error | Rank correlation with $t$ |
|---|---|---|---|
| SOM, starting width 10 | 0.082 | 0.000 | 0.998 |
| SOM, starting width 5 | 0.083 | 0.028 | 0.411 |
| SOM, starting width 0.3 | 0.085 | 0.936 | 0.123 |
| k-means, 60 centres | 0.081 | 0.938 | not defined |

The first SOM fits the points almost as well as k-means, and its long axis follows the strip. The k-means centres have no grid, so their topographic error is computed against an arbitrary arrangement. It only confirms that order is what the SOM adds.

The starting width decides whether the map unfolds. With width 10, half the length of the map, all units first move together. With width 5 the map folds: different parts organise separately, and the shrinking width then freezes the result. With width 0.3 the method is essentially k-means. The quantisation error hardly distinguishes the three runs, so do not tune the schedule with it. Use the topographic error, and look at the map.

## Anomaly detection: density, isolation, and novelty

### What counts as unusual?

Clustering asks which points belong together. **Anomaly detection** asks which points are unusual. The two are different questions. A small tight cluster can be a legitimate minority, while a point inside no cluster can be harmless.

Settle two things first. In **outlier detection**, the training data may already contain anomalies. In **novelty detection**, the training data are normal, and the model scores later points. And *rare* is not the same as *bad*. A frequent type of fraud is statistically ordinary, and a very good customer is an outlier but no error. An unsupervised detector finds the unusual. Whether the unusual matters needs labels or a person.

### Isolation Forest

Most methods describe the normal points and call the rest anomalies. The **Isolation Forest** (Liu, Ting and Zhou, [Isolation Forest](https://cs.nju.edu.cn/zhouzh/zhouzh.files/publication/icdm08b.pdf), ICDM 2008) isolates points directly. It repeatedly picks a random feature and a random cut between the smallest and the largest value present. A point far from the others is soon alone. A point in a crowd needs many cuts.

Take the points $0,1,2,10$. The first cut is uniform between 0 and 10. With probability $8/10$ it falls between 2 and 10 and isolates the point 10 at once. If it falls elsewhere, more cuts are needed. Averaging over all cases gives an expected path length of 1.211 for the point 10 and 2.889 for the point 1.

To turn a path length into a score, compare it with the average path in a random tree of $m$ points:

```math
c(m)=2H_{m-1}-\frac{2(m-1)}m,\qquad H_{j}=1+\tfrac12+\ldots+\tfrac1j,
```

with $c(2)=1$ and $c(1)=0$. This is a known result about unsuccessful searches in random binary search trees. For four points, $c(4)=2(1+\frac12+\frac13)-\frac{6}{4}=2.167$. The score is

```math
s(x)=2^{-\mathbb{E}[h(x)]/c(\psi)},
```

where $h(x)$ is the path length and $\psi$ the number of points per tree. A path of average length gives $2^{-1}=0.5$. Very short paths give scores near 1. In the example, 10 gets $2^{-1.211/2.167}=0.68$ and 1 gets $2^{-2.889/2.167}=0.40$.

Real forests average about 100 trees, each on a random subsample of, say, 256 rows, and stop at a depth limit. If several points remain in a leaf, $c$ of their number is added to the path. Small samples are not only cheaper. They also reduce **masking**, where many anomalies together form a group that looks normal.

The method is fast and works on wide tables. Its limits are these. Cuts are parallel to the axes, which gives strange regions of low score. Irrelevant features waste cuts. A dense group of anomalies is not easy to isolate. Libraries may turn or shift the score, so check which direction means "abnormal". The *contamination* setting only chooses a threshold. The forest does not discover the true share of anomalies.

### Local outlier factor

A single density threshold fails when normal density varies. A sparse group of legitimate points looks bad everywhere, while a point just outside a very dense group looks fine. The **local outlier factor** (LOF) compares the density at a point with the density at its *neighbours* (Breunig et al., [LOF: Identifying Density-Based Local Outliers](https://sigmodrecord.org/2000/06/07/lof-identifying-density-based-local-outliers/), SIGMOD 2000).

It has three steps. Let $`k\text{-dist}(o)`$ be the distance from $o$ to its $k$-th nearest neighbour, and $N_k(x)$ the $k$ nearest neighbours of $x$.

```math
\mathrm{reach}_k(x,o)=\max\lbrace k\text{-dist}(o),d(x,o)\rbrace ,\qquad
\mathrm{lrd}_k(x)=\left(\frac1{|N_k(x)|}
\sum_{o\in N_k(x)}\mathrm{reach}_k(x,o)\right)^{-1}.
```

The first quantity is the distance, but never less than the neighbour's own $k$-distance. This keeps tiny distances inside a cluster from giving huge densities. The second is the *local reachability density*: one divided by the mean of these distances. Finally, $`\mathrm{LOF}_k(x)`$ is the average density of the neighbours divided by the density at $x$.

Take the points $0,1,2,6$ with $k=2$. The 2-distances are 2, 1, 2 and 5.

| $x$ | Neighbours | Reach distances | Density | LOF |
|---|---|---|---|---|
| 0 | 1, 2 | 1, 2 | 0.667 | 0.875 |
| 1 | 0, 2 | 2, 2 | 0.500 | 1.333 |
| 2 | 1, 0 | 1, 2 | 0.667 | 0.875 |
| 6 | 2, 1 | 4, 5 | 0.222 | 2.625 |

For the point 6, the neighbours have densities 0.667 and 0.5, with mean 0.583, and $0.583/0.222=2.625$. Values near 1 mean "as dense as my neighbours", and values well above 1 mean an outlier. No fixed limit separates the two.

The number $k$ sets what "local" means. If it is too small, the score is noisy. If it is too large, different groups are mixed. Features need comparable scales. Many exact copies of a point give distance zero and need special care. Some libraries score training points and new points in different modes, so choose the novelty mode for new data.

### One-class SVM

A **one-class SVM** learns a region that contains most of the normal data. It maps points to features $\phi(x)$ and looks for a plane that separates the data from the origin with the largest margin. With an RBF kernel, "far from the origin side" means "similar to many training points".

```math
\min_{w,\rho,\xi}\frac12\Vert w\Vert ^2+\frac1{\nu n}\sum_i\xi_i-\rho,
\qquad w^\top\phi(x_i)\ge\rho-\xi_i,\quad\xi_i\ge0.
```

Read it term by term. The score of a point is $w^\top\phi(x)$, and it should be at least the threshold $\rho$. The slack $\xi_i$ says by how much training point $i$ misses it. The objective wants a high threshold, a small $w$ and little slack. The number $\nu$, between 0 and 1, sets the price of slack. A new point is normal if $w^\top\phi(x)-\rho\ge0$.

What does $\nu$ mean? As for the ordinary SVM (Chapter 8), $w=\sum_i\alpha_i\phi(x_i)$ with weights that satisfy $0\le\alpha_i\le1/(\nu n)$ and $\sum_i\alpha_i=1$. Take $n=200$ and $\nu=0.05$. Each weight is at most $1/10$, and they sum to 1, so at least 10 points have a positive weight. These are the *support vectors*. A point outside the region has the full weight $1/10$, so at most 10 points can be outside. In general, $\nu$ is an upper bound on the share of training outliers and a lower bound on the share of support vectors. It is a statement about the training set, not about how many anomalies the future will bring.

The kernel width matters most. A narrow one draws a small bubble around every training point, and a wide one draws a single blob. Scale the features first. Training needs the kernel between all pairs, which limits the sample size. See Schölkopf et al., *Estimating the Support of a High-Dimensional Distribution* (Neural Computation 2001), and their earlier [Support Vector Method for Novelty Detection](https://proceedings.neurips.cc/paper/1999/hash/8725fb777f25776ffa9076e44fcfd776-Abstract.html).

### Reconstruction error and its blind spot

PCA or an autoencoder learns the structure of normal data. A point that it reconstructs badly does not fit this structure, so the **reconstruction error** is a natural score.

It has a blind spot. Suppose normal points lie on the horizontal axis between $-2$ and 2, and PCA keeps this one direction. The point $(20,0)$ is far outside the data, but it lies on the axis, so its error is 0. The point $(0,1)$ has error 1. Neither ranking is wrong in general. The first point is unusual *along* the structure, the second *breaks* the structure. Decide which kind you want to find. To catch both, add a distance along the kept directions, such as the squared coordinate divided by its variance. This is the Mahalanobis distance again.

The Mahalanobis distance has its own trap. Outliers in the training data increase the estimated variance and then look normal. A robust estimate avoids this. In one dimension, use the median and the median absolute deviation instead of the mean and the standard deviation. For the values $1,2,3,4,100$, the mean is 22 and the standard deviation 39.0, so 100 is only 2.0 deviations away. The median is 3 and the deviations from it are 2, 1, 0, 1, 97, with median 1. On that scale, 100 is 97 units away.

### Choose a score, then choose a decision

A detector gives a ranking. An action needs a threshold. With some labels, choose it on validation data for a limit that matters: false alerts per day, precision within a review budget, recall for a known type of incident, or expected cost.

Beware of rare events. Suppose 100 of 100,000 events are anomalies. A detector finds 90 percent of them and raises a false alert for 5 percent of the normal events. That gives 90 true alerts and $0.05\cdot99{,}900=4{,}995$ false ones. Precision is $90/5{,}085=1.8$ percent, although both rates sounded good, and the ROC AUC may be excellent. Report precision and recall at the operating point.

Without labels, evaluation is limited. Injected artificial anomalies test only the kind that you invented. An expert review should include a random sample of *low* scores, since otherwise nobody learns what was missed. One incident often creates many rows, so split by time and count incidents, not rows. For monitoring, report also how long detection takes.

### Laboratory: a subspace detector's blind spot

```python
def anomaly_depth_checks():
    import numpy as np
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.svm import OneClassSVM
    gen = np.random.default_rng(1010)
    normal = np.c_[np.linspace(-2, 2, 201), np.zeros(201)]
    probe = np.array([[20., 0.], [0., 1.]])
    model = PCA(n_components=1).fit(normal)
    error = ((probe-model.inverse_transform(model.transform(probe)))**2).sum(1)
    assert np.allclose(error, [0, 1])
    train = gen.normal(0, 0.3, (200, 2))
    points = np.array([[0., 0.], [6., 6.]])
    forest = IsolationForest(random_state=10).fit(train)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(train)
    support = OneClassSVM(gamma=1., nu=0.05).fit(train)
    for detector in (forest, lof, support):
        # These APIs use larger scores for more normal observations.
        assert detector.score_samples(points)[0] > detector.score_samples(points)[1]
    print("anomaly depth: reconstruction blind spot and three scoring conventions passed")
anomaly_depth_checks()
```

The first part checks the example above: errors 0 and 1. The second part trains the three detectors on a round cloud and confirms that each gives the centre a more normal score than the point $(6,6)$. In these three functions, *larger* means *more normal*.

## Density estimation, association rules and label-efficient learning

Three smaller topics appear regularly in broad interviews. Each has one central calculation.

### Kernel density estimation and the bandwidth trade-off

A histogram jumps at the borders of its bins. A **kernel density estimate** puts a small smooth bump on every observation and adds the bumps. For samples $x_1,\ldots,x_n$, a kernel $K$ (a symmetric density, often the standard Gaussian) and a **bandwidth** $h$,

```math
\hat f_h(x)=\frac1{nh}\sum_{i=1}^nK\Big(\frac{x-x_i}{h}\Big).
```

For the samples 0, 1 and 3 with $h=1$, the estimate at $x=1$ is the mean of three Gaussian values: $(0.242+0.399+0.054)/3=0.232$.

A small $h$ gives a spiky estimate that follows every sample. A large $h$ smooths away real structure. We can compute this trade-off.

**Bias.** The expected estimate at $x$ is an average of the true density $f$ around $x$: $\mathbb E[\hat f_h(x)]=\int K(u)f(x-hu)\thinspace du$, after the substitution $u=(x-t)/h$. Expand $f(x-hu)\approx f(x)-huf'(x)+\frac12h^2u^2f''(x)$. The first term gives $f(x)$. The second gives 0, since $K$ is symmetric. The third gives the bias:

```math
\mathbb E[\hat f_h(x)]-f(x)\approx\frac{h^2}{2}\sigma_K^2f''(x),
```

where $\sigma_K^2=\int u^2K(u)\thinspace du$. At a peak, $f''$ is negative, so peaks come out too low.

**Variance.** The estimate is a mean of $n$ independent terms $\frac1hK(\cdot)$. The mean square of one term is $\frac1{h^2}\int K(\frac{x-t}h)^2f(t)\thinspace dt\approx\frac1hf(x)\int K(u)^2du$. For small $h$ this dominates the square of the mean, so

```math
\mathrm{Var}[\hat f_h(x)]\approx\frac{f(x)}{nh}\int K(u)^2\thinspace du.
```

**Balance.** The total squared error has the form $Ah^4+\frac{B}{nh}$. Its derivative $4Ah^3-\frac{B}{nh^2}$ is zero when $h^5=\frac{B}{4An}$. So the best bandwidth shrinks like $n^{-1/5}$. Put this back: the error falls like $n^{-4/5}$, slower than the $n^{-1}$ of a correct parametric model.

If the true density is Gaussian, the best value is close to $h=1.06\thinspace\hat\sigma n^{-1/5}$, often called Silverman's rule. For a density with several peaks it smooths too much. Then choose $h$ by the log-likelihood of held-out data.

**Many dimensions.** In $d$ dimensions the error falls like $n^{-4/(4+d)}$. To halve it, multiply $n$ by $2^{(4+d)/4}$. That is 2.4 for $d=1$ and 11.3 for $d=10$. The starting error is also much larger in high dimensions. So use this method for a few features, or in a learned space of low dimension.

### Association rules: support, confidence and lift

Which products are bought together? A rule $A\Rightarrow B$ says that baskets with $A$ often contain $B$. Three numbers describe it. **Support** is the share of baskets that contain both, $P(A\cap B)$. **Confidence** is $P(B\mid A)$. **Lift** compares the confidence with the usual frequency of $B$:

```math
\mathrm{lift}(A\Rightarrow B)=\frac{P(B\mid A)}{P(B)}=\frac{P(A\cap B)}{P(A)P(B)}.
```

If 40 of 100 baskets contain bread, 25 contain butter and 20 contain both, the rule bread $\Rightarrow$ butter has support 0.2, confidence $20/40=0.5$ and lift $0.5/0.25=2$. Among baskets with bread, butter is twice as common as usual.

Confidence alone misleads when $B$ is popular. If 90 percent of all baskets contain milk, a rule with confidence 0.9 towards milk has lift 1 and says nothing. And a high lift does not show that one purchase causes the other.

With 1,000 products there are about $2^{1000}$ possible sets, so we cannot count them all. The **Apriori** algorithm uses one fact: a larger set can appear in at most as many baskets as any of its subsets. If {bread, jam} is rare, every set that contains both is rare and need not be counted. So Apriori finds frequent single items, builds pairs only from these, builds triples only from frequent pairs, and so on. **FP-growth** avoids building candidates by storing the baskets in a prefix tree. Today recommendation mostly uses learned embeddings (Chapter 54), but such rules remain a readable baseline.

### Active learning: when choosing labels saves them

Labels cost money. **Active learning** lets the model choose which examples to label next.

One example shows the possible gain. Points lie on the interval from 0 to 1. The label is 0 below an unknown threshold and 1 above it. With random labels, we need about $1/\varepsilon$ of them before some fall within $\varepsilon$ of the threshold. If we may choose, we ask for the middle point, then the middle of the remaining half, and so on. Each label halves the interval, so $\log_2(1/\varepsilon)$ labels are enough. For $\varepsilon=0.001$ this is 10 labels instead of about 1,000. Real problems have noise and no such simple structure, and the gain is usually much smaller.

Three common strategies follow. **Uncertainty sampling** asks for the examples where the model is least sure, such as the smallest gap between its two highest probabilities. **Query by committee** trains several models and asks where they disagree. **Expected change** methods ask for the example that would change the model most, at a higher cost. When a hundred labels are requested at once, the hundred most uncertain examples are often near copies of each other, so choose a varied set, for example one from each cluster of uncertain examples.

Active learning often disappoints for three reasons. The labelled examples are no longer a random sample, so accuracy measured on them is biased. Weighting each example by one over its probability of being chosen corrects the estimate and increases its variance. Next, a model trained on very few labels does not know where it is uncertain, which is called the *cold start*. Finally, with a strong pretrained model, random sampling is already good. Always compare with random sampling at the same labelling cost, on a test set that was drawn independently.

### A worked question: designing a labelling budget

An interviewer asks how to spend 5,000 labels on a new content-moderation classifier, when about 1 percent of the content is harmful.

Random sampling would give about 50 harmful examples. That is too few to train and too few to evaluate. A good plan has four parts.

First, reserve an independent sample for evaluation. To get enough positives, divide the content into groups by a weak signal such as keywords, sample more from the suspicious group, and use weights so that the final estimate is unbiased. Suppose the suspicious group is 5 percent of the traffic. If we label 1,000 items from it and 1,000 from the rest, each labelled item stands for its share: weight $0.05/1000$ in the first group and $0.95/1000$ in the second.

Second, train a first model on a small seed set. Then spend most of the rest on uncertain examples, spread over clusters of the embeddings.

Third, keep perhaps a tenth of the requests random. Only these can reveal areas where the model is confident and wrong.

Fourth, have several people label the same subset and measure how often they agree. If people agree on only 85 percent of the cases, no choice of examples will produce a model that agrees with them 95 percent of the time. Measure progress only on the reserved sample.

### Executable checks

```python
# Density, association-rule and active-learning checks.
def classical_unsupervised_checks():
    import numpy as np
    from scipy.stats import norm
    rng = np.random.default_rng(0)
    n = 2000
    grid = np.linspace(-4, 4, 801)
    def mise(h, reps=30):
        errs = []
        for _ in range(reps):
            x = rng.normal(size=n)
            fhat = norm.pdf((grid[:, None] - x[None, :]) / h).mean(1) / h
            errs.append(np.sum((fhat - norm.pdf(grid))**2) * (grid[1] - grid[0]))
        return np.mean(errs)
    h_silverman = 1.06 * n**(-.2)
    hs = h_silverman * np.array([.25, .5, 1., 2., 4.])
    errors = [mise(h) for h in hs]
    assert int(np.argmin(errors)) == 2                           # Silverman's rule is best on this grid
    assert abs(2**(5 / 4) - 2.38) < .01 and abs(2**(14 / 4) - 11.3) < .05   # data factor to halve error
    support, conf, lift = .20, .20 / .40, (.20 / .40) / .25
    assert np.isclose(support, .2) and np.isclose(conf, .5) and np.isclose(lift, 2)
    threshold = .3141; pool = np.sort(rng.uniform(size=1000))
    lo, hi, queries = 0, len(pool) - 1, 0
    while lo < hi:
        mid = (lo + hi) // 2; queries += 1
        if pool[mid] >= threshold: hi = mid
        else: lo = mid + 1
    assert pool[lo] >= threshold and (lo == 0 or pool[lo - 1] < threshold) and queries <= 10
    print('Unsupervised: MISE by bandwidth multiple', np.round(errors, 6), 'active queries', queries)
classical_unsupervised_checks()
```

The bandwidth comparison repeats a simulation for five multiples of Silverman's value, and the value itself gives the smallest error on this grid. This supports the approximate formula and does not prove it. The last part finds the threshold among 1,000 sorted points with at most 10 questions.

## Theory for unsupervised learning in high dimensions

This section is more advanced than the rest of the chapter. It answers questions that research interviews ask after the basics: what is guaranteed, and what fails when data have many coordinates. Each part starts with the idea, gives a small example where one helps, and then states the result. You can read the parts in any order. For a first pass, "Random matrices" is the most useful, because it says when a principal component is only noise.

### What k-means++ guarantees

**Theorem (Arthur and Vassilvitskii, 2007).** Let $\phi^\ast$ be the lowest possible k-means cost for $k$ clusters. Choose the first seed uniformly, and each later seed with probability proportional to its squared distance from the nearest earlier seed. Before any Lloyd iteration, the expected cost of the seeds is at most $8(\ln k+2)\phi^\ast$.

We prove two of the three steps. In both, $A$ is one cluster of the best solution, with $m$ points and mean $\mu_A$. Its cost in the best solution is $\mathrm{opt}(A)=\sum_{x\in A}\lVert x-\mu_A\rVert^2$.

**Step 1: a uniformly chosen seed costs a factor of 2.** Pick a seed $a$ uniformly from $A$. By the identity proved at the start of the chapter, the cost of $A$ with centre $a$ is

```math
\sum_{x\in A}\lVert x-a\rVert^2=\mathrm{opt}(A)+m\lVert a-\mu_A\rVert^2 .
```

Average this over the $m$ choices of $a$. The first term does not change. The average of the second is $m\cdot\frac1m\sum_{a\in A}\lVert a-\mu_A\rVert^2=\mathrm{opt}(A)$. So the expected cost is exactly $2\thinspace\mathrm{opt}(A)$.

Check it with the points 1, 2 and 6. The mean is 3 and the best cost is $4+1+9=14$. The seeds 1, 2 and 6 give the costs 26, 17 and 41, with average $84/3=28=2\cdot14$.

**Step 2: a later seed in a new cluster costs at most a factor of 8.** Suppose no seed lies in $A$ yet. Let $D(x)$ be the distance from $x$ to the nearest existing seed. If the next seed falls in $A$, it is the point $a$ with probability $D(a)^2/\sum_{x\in A}D(x)^2$. Afterwards a point $x$ pays at most the smaller of $D(x)^2$ and $\lVert x-a\rVert^2$.

The danger is a seed at an extreme point of $A$, since such points have a large $D(a)$. But $D(a)$ cannot be much larger than the $D(x)$ of the other points. The triangle inequality gives $D(a)\le D(x)+\lVert x-a\rVert$. Since $(u+v)^2\le2u^2+2v^2$, we get $D(a)^2\le2D(x)^2+2\lVert x-a\rVert^2$. Average over all $x$ in $A$:

```math
D(a)^2\le\frac2m\sum_{x\in A}D(x)^2+\frac2m\sum_{x\in A}\lVert x-a\rVert^2 .
```

Now insert this bound into the expected cost, which is

```math
\sum_{a\in A}\frac{D(a)^2}{\sum_{x\in A}D(x)^2}\sum_{x\in A}\min\lbrace D(x)^2,\lVert x-a\rVert^2\rbrace .
```

There are two terms. In the first, the sum of $D(x)^2$ cancels. Replace the minimum by $\lVert x-a\rVert^2$, which can only increase it. In the second, replace the minimum by $D(x)^2$, and the sum cancels again. Both terms then become $\frac2m\sum_{a\in A}\sum_{x\in A}\lVert x-a\rVert^2$. By step 1, the average over $a$ of the inner sum is $2\thinspace\mathrm{opt}(A)$, so each term is $4\thinspace\mathrm{opt}(A)$. Together they give $8\thinspace\mathrm{opt}(A)$.

**Step 3: where the logarithm comes from.** Seeds do not always fall in new clusters. We only give the idea here. Clusters without a seed have a large share of the current cost, so they are likely to be chosen. An induction over the number of clusters without a seed adds the small losses, $1+\frac12+\frac13+\ldots+\frac1k$, and this sum grows like $\ln k$. The original paper has the details.

Three remarks belong to a careful answer. The bound is about the seeds. Lloyd's iterations can only lower the cost further. Uniform seeding has no such bound, because two seeds in one distant cluster and none in another can leave an error that Lloyd never repairs. And finding the true optimum is NP-hard even in the plane (Mahajan, Nimbhorkar and Varadarajan, 2009), so we do not expect a fast exact method for all inputs.

```python
import numpy as np, math
from threadpoolctl import threadpool_limits

# k-means++ seeding against uniform seeding: cost of the seeds alone and after Lloyd's algorithm.
def cl_seed(X, K, g, plus):
    C = [X[g.integers(len(X))]]
    for _ in range(K - 1):
        d2 = np.min(((X[:, None, :] - np.array(C)[None]) ** 2).sum(-1), axis=1)
        C.append(X[g.choice(len(X), p=d2 / d2.sum())] if plus else X[g.integers(len(X))])
    return np.array(C)
def cl_lloyd(X, C, iters=100):
    z_old = None
    for _ in range(iters):
        z = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        if z_old is not None and np.array_equal(z, z_old): break
        z_old = z
        C = np.array([X[z == k].mean(0) if np.any(z == k) else C[k] for k in range(len(C))])
    return ((X[:, None, :] - C[None]) ** 2).sum(-1).min(1).sum()
def cl_kmeanspp(seed=1001, K=25, reps=40):
    g = np.random.default_rng(seed)
    centres = g.uniform(-20, 20, (K, 2))
    X = np.concatenate([c + g.standard_normal((80, 2)) for c in centres])
    opt = cl_lloyd(X, centres.copy())                                 # Lloyd started at the true centres
    res = {True: [], False: []}
    for r in range(reps):
        for plus in (True, False):
            C = cl_seed(X, K, g, plus)
            seed_cost = ((X[:, None, :] - C[None]) ** 2).sum(-1).min(1).sum()
            res[plus].append((seed_cost / opt, cl_lloyd(X, C) / opt))
    for plus in (True, False):
        a = np.array(res[plus])
        print(f'{"k-means++" if plus else "uniform  "} seeding, K={K}: seed cost / reference mean {a[:,0].mean():.2f}; '
              f'after Lloyd mean {a[:,1].mean():.3f}, worst {a[:,1].max():.3f}')
    print(f'  8(ln K + 2) = {8*(math.log(K)+2):.1f}')
with threadpool_limits(1):
    cl_kmeanspp()
```

The data are 25 well-separated Gaussian groups in the plane. The reference is Lloyd's algorithm started at the true centres. The table gives costs divided by the reference cost, over 40 runs.

| Seeding | Seeds alone, mean | After Lloyd, mean | After Lloyd, worst |
|---|---|---|---|
| k-means++ | 2.38 | 1.237 | 1.664 |
| Uniform | 6.09 | 1.813 | 3.009 |

The theorem allows a factor of $8(\ln25+2)=41.8$. The measured mean of 2.38 is much better, which is common for worst-case bounds. Even with k-means++, a single run is on average 24 percent above the reference, so use several starts.

### Spectral clustering: the relaxation and Cheeger's inequality

Spectral clustering computes eigenvectors, but we want groups with few edges between them. Why does one give the other?

**What we would like to minimise.** Take a graph with weights $W_{ij}$. The degree $d_i$ is the sum of the weights at vertex $i$. For a set $S$ of vertices, $\mathrm{vol}(S)$ is the sum of its degrees, and $\mathrm{cut}(S)$ is the total weight of the edges that leave $S$. The **conductance** is

```math
\phi(S)=\frac{\mathrm{cut}(S)}{\min\lbrace\mathrm{vol}(S),\mathrm{vol}(\bar S)\rbrace},
```

where $\bar S$ contains the other vertices. It is the share of the smaller side's edge weight that crosses the border. Dividing by the volume avoids the useless answer of cutting off one vertex. Let $\phi_G$ be the smallest conductance over all $S$. Computing it is NP-hard.

As an example, join two triangles by one edge. The degrees are 2, 2, 3 and 3, 2, 2. Each triangle has volume 7, and one edge crosses. The conductance of this cut is $1/7=0.143$.

**What we compute instead.** Give every vertex a number $f_i$. With the Laplacian $L=D-W$, consider

```math
R(f)=\frac{f^\top Lf}{f^\top Df}=\frac{\frac12\sum_{i,j}W_{ij}(f_i-f_j)^2}{\sum_id_if_i^2}.
```

It is small if connected vertices have similar numbers. The constant vector gives 0, which is useless, so we require $\sum_id_if_i=0$. If $f$ may take only two values, one on $S$ and one on $\bar S$, minimising $R$ is a balanced-cut problem and hard. If we allow *any* numbers, which is called a **relaxation**, the minimum is an eigenvalue problem, $Lf=\lambda Df$. The answer is its second-smallest eigenvalue $\lambda_2$. This is also the second eigenvalue of the normalised Laplacian $I-D^{-1/2}WD^{-1/2}$.

**How much do we lose?** Cheeger's inequality says

```math
\frac{\lambda_2}2\le\phi_G\le\sqrt{2\lambda_2}.
```

*Proof of the left side.* Let $S$ be the best set, and set $f_i=1/\mathrm{vol}(S)$ on $S$ and $f_i=-1/\mathrm{vol}(\bar S)$ on $\bar S$.

First, the condition holds: $\sum_id_if_i=\frac{\mathrm{vol}(S)}{\mathrm{vol}(S)}-\frac{\mathrm{vol}(\bar S)}{\mathrm{vol}(\bar S)}=0$.

Second, write $c=\frac1{\mathrm{vol}(S)}+\frac1{\mathrm{vol}(\bar S)}$. Edges inside a side contribute 0 to the numerator of $R$, and each crossing edge contributes its weight times $c^2$. So the numerator is $\mathrm{cut}(S)\thinspace c^2$.

Third, the denominator is $\mathrm{vol}(S)\frac1{\mathrm{vol}(S)^2}+\mathrm{vol}(\bar S)\frac1{\mathrm{vol}(\bar S)^2}=c$. Hence $R(f)=\mathrm{cut}(S)\thinspace c$.

Finally, $c$ is at most two divided by the smaller volume, so $R(f)\le2\phi(S)=2\phi_G$. The number $\lambda_2$ is the minimum of $R$ over all allowed vectors (the Courant–Fischer theorem of Chapter 1), so it is no larger than this one value. $\square$

For the two triangles, $R(f)=1\cdot(\frac17+\frac17)=0.286$, and the true $\lambda_2$ is 0.205. The inequality reads $0.102\le0.143\le0.640$.

The right side is proved by an algorithm, and we only describe it (Chung, *Spectral Graph Theory*). Sort the vertices by the eigenvector, with entries $f_i$. Test the $n-1$ cuts that separate the first vertices from the rest. The best of these **sweep cuts** has conductance at most $\sqrt{2\lambda_2}$.

**How to use this.** If $\lambda_2$ is close to 0, a good cut exists and the sweep finds one. If $\lambda_2$ is large, the left side proves that *no* good cut exists. In between, the square root makes the promise weak. For $k$ groups, look at the gap between $\lambda_k$ and $\lambda_{k+1}$. A large gap means that the eigenvectors change little when the graph changes a little (the Davis–Kahan theorem of Chapter 1). There is also a link to random walks. A walk on a graph with a small $\lambda_2$ stays in one group for a long time (Chapter 3).

```python
# Cheeger's inequality on a two-cluster graph: conductance of the best sweep cut versus lambda_2.
def cl_cheeger(seed=1002, n=150):
    g = np.random.default_rng(seed)
    for bridge in (0.002, 0.02, 0.2):
        P = np.where(np.arange(2 * n)[:, None] // n == np.arange(2 * n)[None] // n, 0.2, bridge)
        A = (g.uniform(size=(2 * n, 2 * n)) < P).astype(float); A = np.triu(A, 1); A = A + A.T
        d = A.sum(1); Dm = 1 / np.sqrt(d)
        Lsym = np.eye(2 * n) - Dm[:, None] * A * Dm[None]
        w, V = np.linalg.eigh(Lsym); lam2 = w[1]; f = Dm * V[:, 1]
        order = np.argsort(f); best = 1.0; vol = d.sum()
        inS = np.zeros(2 * n, bool)
        for k in range(1, 2 * n):
            inS[order[k - 1]] = True
            cut = A[inS][:, ~inS].sum(); vS = d[inS].sum()
            best = min(best, cut / min(vS, vol - vS))
        labels = f > np.median(f); truth = np.arange(2 * n) >= n
        acc = max(np.mean(labels == truth), np.mean(labels != truth))
        print(f'bridge prob {bridge}: lambda_2 {lam2:.4f}; sweep conductance {best:.4f}; '
              f'Cheeger lambda_2/2 <= phi <= sqrt(2 lambda_2): {lam2/2:.4f} <= {best:.4f} <= {math.sqrt(2*lam2):.4f}; split accuracy {acc:.3f}')
with threadpool_limits(1):
    cl_cheeger()
```

The graph has two groups of 150 vertices. Two vertices of the same group are joined with probability 0.2, and two vertices of different groups with the *bridge* probability in the table. Accuracy is that of a split at the median of the eigenvector.

| Bridge probability | $\lambda_2/2$ | Sweep conductance | $\sqrt{2\lambda_2}$ | Accuracy |
|---|---|---|---|---|
| 0.002 | 0.008 | 0.0085 | 0.178 | 1.000 |
| 0.02 | 0.091 | 0.0988 | 0.602 | 1.000 |
| 0.2 | 0.389 | 0.4301 | 1.247 | 0.547 |

In the last row the two probabilities are equal, so there are no groups to find, and the accuracy is close to a random guess.

### Random matrices: what pure noise looks like

You compute PCA on 1,000 rows with 500 features, and the largest eigenvalue is 2.8 times the average. Is this a real direction? With pure noise, you would expect about 2.9. Random-matrix theory gives such reference values.

**The setting.** Let $X$ have $n$ rows and $p$ columns with independent entries of mean 0 and variance 1. The true covariance is the identity, so every true eigenvalue is 1. The sample covariance is $S=X^\top X/n$. The important number is the ratio $\gamma=p/n$, the number of features per row.

**The Marčenko–Pastur law (1967).** If $n$ and $p$ grow with $p/n\to\gamma\le1$, the eigenvalues of $S$ spread over the interval between

```math
\lambda_-=(1-\sqrt\gamma)^2\quad\text{and}\quad\lambda_+=(1+\sqrt\gamma)^2,
```

and their histogram approaches the density

```math
f_\gamma(\lambda)=\frac{\sqrt{(\lambda_+-\lambda)(\lambda-\lambda_-)}}{2\pi\gamma\lambda}.
```

If $\gamma>1$, there are more features than rows. Then $S$ has rank at most $n$, and a share $1-1/\gamma$ of the eigenvalues is exactly zero.

With $n=2000$ and $p=500$, $\gamma=1/4$ and the interval is $[0.25,2.25]$. Every true variance is 1, but the largest sample eigenvalue is more than twice that and the smallest is a quarter of it. This is not a small error. The reason is a selection: PCA searches all directions in 500 dimensions for the one where this sample happens to vary most.

**Why the spread is there: two moments.** We do not prove the full law, but its mean and variance are easy to find. The sum of the eigenvalues is the trace, so the mean eigenvalue is $\frac1p\mathrm{tr}(S)=\frac1{np}\sum_{i,a}X_{ia}^2$, with expectation 1. The mean *squared* eigenvalue is $\frac1p\mathrm{tr}(S^2)$, which is the sum of the squares of all entries of $S$ divided by $p$:

```math
\frac1p\mathbb{E}\thinspace\mathrm{tr}(S^2)=\frac{1}{p}\sum_{a,b=1}^p\mathbb{E}\Big[\Big(\frac1n\sum_{i=1}^nX_{ia}X_{ib}\Big)^2\Big].
```

Treat the two kinds of entries separately. A diagonal entry ($a=b$) is the mean of $n$ squares and is close to 1. There are $p$ of them, so together they give about $\frac1p\cdot p\cdot1=1$. An entry off the diagonal is the mean of $n$ independent products with mean 0 and variance 1, so its expected square is $1/n$. This is tiny, but there are $p(p-1)$ of them. Together they give $\frac1p\cdot p(p-1)\cdot\frac1n\to\gamma$.

So the mean square is $1+\gamma$ and the variance of the eigenvalues is $1+\gamma-1^2=\gamma$. Many tiny errors off the diagonal add up to a large spread.

**Consequences.** The rule "keep components with an eigenvalue above 1" keeps noise. The inverse of a sample covariance is very unreliable, because the small eigenvalues are much too small. *Shrinkage* estimators (Ledoit and Wolf, 2004) pull the eigenvalues back towards their mean. The sample covariance becomes accurate in every direction only if $p/n\to0$.

**Symmetric noise: the semicircle law.** Now take a symmetric $N\times N$ matrix whose entries are independent apart from the symmetry, with mean 0 and variance $1/N$. The eigenvalues fill $[-2,2]$ with the density $\sqrt{4-x^2}/(2\pi)$, a half circle that is scaled so that its area is 1 (Wigner). The proof through moments counts closed walks and finds the Catalan numbers of Chapter 3. In practice this law is one reference for symmetric matrices such as a Hessian. An eigenvalue far outside the reference interval is a hint of structure.

**One real direction in noise.** Now let one direction $v$ have true variance $\ell>1$, while all others have variance 1. This is the **spiked model**. The question is what PCA finds. In the limit, the largest sample eigenvalue $\hat\lambda$ and the squared cosine between the sample direction $\hat v$ and $v$ are:

| | $\hat\lambda$ | $\langle\hat v,v\rangle^2$ |
|---|---|---|
| Weak: $\ell\le1+\sqrt\gamma$ | $(1+\sqrt\gamma)^2$ | $0$ |
| Strong: $\ell>1+\sqrt\gamma$ | $\ell\left(1+\frac{\gamma}{\ell-1}\right)$ | $\frac{1-\gamma/(\ell-1)^2}{1+\gamma/(\ell-1)}$ |

This jump is called the **BBP transition** (Baik, Ben Arous and Péché, 2005, for complex data; Baik and Silverstein, 2006, and Paul, 2007, for real data). Below the threshold, the direction exists but PCA cannot see it: the eigenvalue looks like noise and the direction found is unrelated to $v$. Above it, the eigenvalue is too large and the direction is only partly right.

Take $\gamma=1/4$, which is four rows per feature. The threshold is $1+\frac12=1.5$. For $\ell=3$, the sample eigenvalue is about $3(1+0.25/2)=3.375$. The squared cosine is $(1-0.25/4)/(1+0.25/2)=0.9375/1.125=0.833$, an angle of about 24 degrees. So even a direction with three times the noise variance is found only roughly.

**Finite samples.** For pure noise, the largest eigenvalue differs from $\lambda_+$ by an amount of order $n^{-2/3}$, and its distribution is named after Tracy and Widom (Johnstone, 2001). In practice, a simple check is often better than the formula, because real features have different variances and correlations. Shuffle each column separately, which destroys the relations between columns, and compute PCA again. Keep components whose eigenvalue exceeds what the shuffled data give. This is called *parallel analysis*.

**A research example.** Martin and Mahoney (2021, *JMLR*) found that the weight matrices of trained networks have many more large eigenvalues than the Marčenko–Pastur law predicts, and proposed a quality measure based on this. That the spectra differ from noise is a measurement. What it means for the quality of a model is still discussed. State the reference law, its $\gamma$ and the scale of the initial weights before you claim that a spectrum shows learning.

```python
# Random-matrix laws: Marchenko-Pastur edges and moments, semicircle, BBP spike.
def la_random_matrices(seed=102):
    g = np.random.default_rng(seed)
    n, p = 2000, 500; gam = p / n
    X = g.standard_normal((n, p))
    ev = np.linalg.eigvalsh(X.T @ X / n)
    print(f'MP gamma={gam}: edges predicted {(1-gam**.5)**2:.4f}, {(1+gam**.5)**2:.4f};'
          f' observed {ev.min():.4f}, {ev.max():.4f}')
    print(f'MP moments: mean {ev.mean():.4f} (1), second {np.mean(ev**2):.4f} ({1+gam:.4f})')
    N = 1000
    G = g.standard_normal((N, N)); W = (G + G.T) / np.sqrt(2 * N)
    w = np.linalg.eigvalsh(W)
    pred = (math.sqrt(3) / 2 + math.pi / 3) / math.pi   # semicircle mass on [-1, 1]
    print(f'semicircle: range {w.min():.3f}..{w.max():.3f}; mass in [-1,1] {np.mean(abs(w) <= 1):.4f} vs {pred:.4f}')
    for ell in (1.25, 3.0):
        tops, ovs = [], []
        for r in range(20):
            Z = g.standard_normal((n, p)); Z[:, 0] *= math.sqrt(ell)   # spike along e_1
            vals, vecs = np.linalg.eigh(Z.T @ Z / n)
            tops.append(vals[-1]); ovs.append(vecs[0, -1] ** 2)
        if ell > 1 + gam ** .5:
            pt = ell * (1 + gam / (ell - 1)); po = (1 - gam / (ell - 1) ** 2) / (1 + gam / (ell - 1))
        else:
            pt = (1 + gam ** .5) ** 2; po = 0.0
        print(f'spike ell={ell}: top eig {np.mean(tops):.4f} (pred {pt:.4f}), '
              f'overlap^2 {np.mean(ovs):.4f} (pred {po:.4f}); sd of top eig {np.std(tops):.4f}')
la_random_matrices()
```

| Quantity | Predicted | Measured |
|---|---|---|
| Noise, $\gamma=1/4$: smallest and largest eigenvalue | 0.25 and 2.25 | 0.2573 and 2.2184 |
| Noise: mean and mean square | 1 and 1.25 | 1.0017 and 1.2521 |
| Semicircle: range for $N=1000$ | $-2$ to $2$ | $-1.979$ to $1.992$ |
| Semicircle: share inside $[-1,1]$ | 0.6090 | 0.6090 |
| Weak direction, $\ell=1.25$: eigenvalue, squared cosine | 2.25 and 0 | 2.2303 and 0.0045 |
| Strong direction, $\ell=3$: eigenvalue, squared cosine | 3.375 and 0.8333 | 3.3715 and 0.8321 |

The last two rows are means over 20 data sets. The strong eigenvalue has a standard deviation of 0.0823 between data sets. The limits describe matrices of this size well.

### Randomised numerical linear algebra

Large matrices are expensive. Multiplying by a small random matrix can shrink the problem while keeping what matters. Here are the three results that an expert should be able to explain.

**The Johnson–Lindenstrauss lemma, with proof.** We used this lemma in the section on random projections. For $n$ points and an error $0< \epsilon<1$, choose

```math
k\ge\frac{4\ln n}{\epsilon^2/2-\epsilon^3/3}.
```

Multiply the points by a random $k\times d$ matrix with independent Gaussian entries of variance $1/k$. With probability at least $1/n$, all squared distances change by a factor between $1-\epsilon$ and $1+\epsilon$. This is enough to prove that such a map exists. A slightly larger $k$ makes the probability close to 1.

*Proof (after Dasgupta and Gupta, 2003).*

*Step 1: one distance.* The map is linear, so the image of a difference is the difference of the images. Take one difference vector and scale it to length 1. Call it $x$ and its image $f(x)$. Each coordinate of $\sqrt kf(x)$ is a weighted sum of independent standard Gaussians, with weights $x_1,\ldots,x_d$. Its variance is $\sum_jx_j^2=1$. So $Q=k\lVert f(x)\rVert^2$ is a sum of $k$ independent squared standard Gaussians, a chi-squared variable with mean $k$. We want $Q$ to be close to $k$.

*Step 2: the chance of being too long.* For any $t>0$, Markov's inequality applied to $e^{tQ}$ gives $P(Q\ge(1+\epsilon)k)\le e^{-t(1+\epsilon)k}\thinspace\mathbb E[e^{tQ}]$. This is the Chernoff method of Chapter 3. For one squared Gaussian, $\mathbb E[e^{tz^2}]=(1-2t)^{-1/2}$ when $t<1/2$, so $\mathbb E[e^{tQ}]=(1-2t)^{-k/2}$. Setting the derivative of the logarithm to zero gives $1-2t=\frac1{1+\epsilon}$. Insert it:

```math
P\big(Q\ge(1+\epsilon)k\big)\le\big((1+\epsilon)e^{-\epsilon}\big)^{k/2}\le\exp\Big(-\frac k2\Big(\frac{\epsilon^2}{2}-\frac{\epsilon^3}{3}\Big)\Big).
```

The last step uses $\ln(1+\epsilon)\le\epsilon-\frac{\epsilon^2}2+\frac{\epsilon^3}3$.

*Step 3: the chance of being too short.* The same method gives at most $e^{-k\epsilon^2/4}$, which is smaller.

*Step 4: all pairs.* There are $n(n-1)/2$ pairs with two bad events each. The probability that at least one of them happens is at most the sum of all probabilities, $n(n-1)\exp(-\frac k2(\frac{\epsilon^2}{2}-\frac{\epsilon^3}{3}))$. With the chosen $k$, the exponential is at most $e^{-2\ln n}=1/n^2$. The sum is then at most $(n-1)/n$, which leaves a success probability of at least $1/n$. $\square$

The original dimension $d$ appears nowhere. The dependence on $\ln n$ and $1/\epsilon^2$ cannot be improved in general, even by nonlinear maps (Larsen and Nelson, 2017).

**A low-rank approximation from random products.** The randomised SVD of Chapter 1 multiplies $A$ by a random matrix with $r+q$ columns, where $r$ is the wanted rank and $q$ a few extra columns. The columns of the product point mostly along the strong directions of $A$. Let $Q$ be an orthonormal basis of these columns. For $q\ge2$ (Halko, Martinsson and Tropp, 2011, Theorem 10.5),

```math
\mathbb{E}\lVert A-QQ^\top A\rVert_F\le\sqrt{1+\frac{r}{q-1}}\cdot\Big(\sum_{j>r}\sigma_j^2\Big)^{1/2}.
```

The last factor is the smallest error that any rank-$`r`$ matrix can reach. So the price of randomness is only the square root. For $r=10$ and $q=5$ it is $\sqrt{1+10/4}=1.87$. This explains why 5 to 10 extra columns are usual, and why none is risky. If the singular values fall slowly, multiply a few more times by $AA^\top$. That raises each singular value to a higher power and makes the strong directions stand out.

**Least squares with a random summary.** To solve $\min_x\lVert Ax-b\rVert$ with millions of rows, multiply $A$ and $b$ by a random matrix $S$ with only $m$ rows. There are two uses. *Sketch and solve* solves the small problem and accepts its error. With $m$ of order $d/\epsilon^2$, the residual is within a factor $1+\epsilon$ of the best. *Sketch and precondition* keeps the original problem and only makes it easier. Compute $SA=QR$ and replace $A$ by $AR^{-1}$.

Why does this help? The columns of $AR^{-1}$ are nearly orthonormal, because $R$ makes the *summary* orthonormal and the summary keeps lengths approximately. By the Marčenko–Pastur edges, the ratio of its largest to its smallest singular value is about

```math
\frac{1+\sqrt{d/m}}{1-\sqrt{d/m}}.
```

For $m=4d$ this is $1.5/0.5=3$, no matter how badly conditioned $A$ was. An iterative solver then needs few steps. Blendenpik and LSRN use this idea.

**The trace of a matrix that you can only multiply.** For a large network, we can compute the Hessian times a vector but cannot store the Hessian (Chapter 2). How do we get its trace? Draw a random vector $z$ with $\mathbb E[zz^\top]=I$ and compute $z^\top Az$. Its expectation is the trace: $\mathbb E[z^\top Az]=\sum_{i,j}A_{ij}\mathbb E[z_iz_j]=\sum_iA_{ii}$ (Hutchinson, 1989). Average several such values.

Take the matrix

```math
A=\begin{pmatrix}2&1\\1&3\end{pmatrix}
```

with trace 5, and let each entry of $z$ be $+1$ or $-1$ with equal probability. If the signs agree, $z^\top Az=2+3+2=7$. If they differ, it is $2+3-2=3$. The mean is 5 and the variance is 4.

For a symmetric $A$, the variance depends on the kind of random vector:

```math
\text{Gaussian: }2\sum_{i,j}A_{ij}^2,\qquad\text{signs: }2\sum_{i\ne j}A_{ij}^2 .
```

To see the second formula, note that $z_i^2=1$ for signs. So $z^\top Az=\sum_iA_{ii}+2\sum_{i< j}A_{ij}z_iz_j$, and only the second sum is random. The products $z_iz_j$ of different pairs are uncorrelated, with variance 1. The variance is $4\sum_{i< j}A_{ij}^2=2\sum_{i\ne j}A_{ij}^2$. With Gaussians, $z_i^2$ also varies, with variance 2, and adds $2\sum_iA_{ii}^2$. In the example the values are $2\cdot2=4$ for signs and $2\cdot15=30$ for Gaussians.

With $s$ vectors, the standard error falls like $1/\sqrt s$. Hutch++ (Meyer, Musco, Musco and Woodruff, 2021) first computes the largest eigenvalues with a range finder and estimates only the rest. For positive semidefinite matrices this reduces the number of products from order $1/\epsilon^2$ to order $1/\epsilon$. Combined with the Lanczos method of Chapter 1, random vectors can estimate the whole spectrum of a Hessian (Ghorbani, Krishnan and Xiao, 2019).

```python
# Johnson-Lindenstrauss, range-finder bound, sketch preconditioning, Hutchinson variance.
def la_randnla(seed=103):
    g = np.random.default_rng(seed)
    npts, d, eps = 200, 10000, 0.25
    k = math.ceil(4 * math.log(npts) / (eps**2 / 2 - eps**3 / 3))
    P = g.standard_normal((npts, d))
    Y = P @ (g.standard_normal((d, k)) / math.sqrt(k))
    i, j = np.triu_indices(npts, 1)
    def sqdist(Z):
        G = Z @ Z.T; dg = np.diag(G); return dg[i] + dg[j] - 2 * G[i, j]
    ratio = sqdist(Y) / sqdist(P)
    print(f'JL: k={k} for n={npts}, eps={eps}; squared-distance ratios {ratio.min():.4f}..{ratio.max():.4f}')
    m, n, r, q = 400, 300, 10, 5
    U, _ = np.linalg.qr(g.standard_normal((m, n))); V, _ = np.linalg.qr(g.standard_normal((n, n)))
    sig = 1.0 / np.arange(1, n + 1)
    A = (U * sig) @ V.T
    errs = []
    for t in range(50):
        Q, _ = np.linalg.qr(A @ g.standard_normal((n, r + q)))
        errs.append(np.linalg.norm(A - Q @ (Q.T @ A)))
    tail = math.sqrt((sig[r:] ** 2).sum())
    print(f'range finder: optimal {tail:.4f}, mean error {np.mean(errs):.4f}, max {np.max(errs):.4f}, '
          f'bound on the expected error {math.sqrt(1 + r / (q - 1)) * tail:.4f}')
    nn, dd, mm = 4000, 50, 200
    Aill = g.standard_normal((nn, dd)) @ np.diag(np.logspace(0, -8, dd))
    _, Rs = np.linalg.qr((g.standard_normal((mm, nn)) / math.sqrt(mm)) @ Aill)
    print(f'sketch preconditioning: cond(A) {np.linalg.cond(Aill):.2e}, cond(A R^-1) '
          f'{np.linalg.cond(Aill @ np.linalg.inv(Rs)):.3f}, edge prediction {(1+math.sqrt(dd/mm))/(1-math.sqrt(dd/mm)):.3f}')
    B = g.standard_normal((50, 50)); M = B @ B.T / 50 + np.diag(np.linspace(0, 5, 50))
    fro2 = (M**2).sum(); dg2 = (np.diag(M)**2).sum()
    Zg = g.standard_normal((20000, 50)); Zr = g.choice([-1.0, 1.0], size=(20000, 50))
    eg = np.einsum('ij,jk,ik->i', Zg, M, Zg); er = np.einsum('ij,jk,ik->i', Zr, M, Zr)
    print(f'Hutchinson: trace {np.trace(M):.3f}; Gaussian mean {eg.mean():.3f} var {eg.var():.1f} (pred {2*fro2:.1f}); '
          f'Rademacher mean {er.mean():.3f} var {er.var():.1f} (pred {2*(fro2-dg2):.1f})')
la_randnla()
```

| Check | Predicted | Measured |
|---|---|---|
| 200 points, $\epsilon=0.25$, $k=814$: ratios of squared distances | 0.75 to 1.25 | 0.8271 to 1.2435 |
| Rank 10 plus 5 columns: mean error (best possible 0.3030) | at most 0.5670 | 0.3907, largest 0.4412 |
| Condition number after preconditioning, from $1.03\cdot10^8$ | about 3 | 2.752 |
| Trace, true value 174.207: variance with Gaussian vectors | 1541.2 | 1552.0 |
| Trace: variance with signs | 99.6 | 100.4 |

In this matrix, most of the size is on the diagonal. So signs need about fifteen times fewer products than Gaussians for the same accuracy.

### The gradient of t-SNE

The section on maps described the forces in t-SNE. Here we derive them. Recall the notation. The number $p_{ij}$ is the fixed similarity of the points $i$ and $j$ in the input, and all $p_{ij}$ sum to 1. In the map, point $i$ is at $y_i$. Set

```math
w_{ij}=\frac1{1+\lVert y_i-y_j\rVert^2},\qquad Z=\sum_{k\ne l}w_{kl},\qquad q_{ij}=\frac{w_{ij}}Z .
```

The loss is $\sum_{i\ne j}p_{ij}\log(p_{ij}/q_{ij})$.

*Step 1: simplify.* The part $p_{ij}\log p_{ij}$ does not depend on the map. Use $\log q_{ij}=\log w_{ij}-\log Z$ and the fact that the $p_{ij}$ sum to 1. What remains is $-\sum_{i\ne j}p_{ij}\log w_{ij}+\log Z$.

*Step 2: one derivative.* The derivative of $\lVert y_i-y_j\rVert^2$ with respect to $y_i$ is $2(y_i-y_j)$. By the chain rule, the derivative of $w_{ij}$ is $-2w_{ij}^2(y_i-y_j)$, and that of $\log w_{ij}$ is $-2w_{ij}(y_i-y_j)$.

*Step 3: collect.* Each pair appears twice in the sums, as $(i,j)$ and as $(j,i)$. The first part gives $4\sum_jp_{ij}w_{ij}(y_i-y_j)$. The derivative of $\log Z$ is the derivative of $Z$ divided by $Z$, which gives $-4\sum_j\frac{w_{ij}}Zw_{ij}(y_i-y_j)$. Since $w_{ij}/Z=q_{ij}$, the sum is

```math
\frac{\partial\mathrm{loss}}{\partial y_i}=4\sum_{j\ne i}(p_{ij}-q_{ij})\thinspace w_{ij}\thinspace(y_i-y_j).
```

Read the sign. Gradient descent moves $y_i$ *against* the gradient. If $p_{ij}>q_{ij}$, the pair is too far apart in the map, and $y_i$ moves towards $y_j$. If $p_{ij}< q_{ij}$, it moves away. The factor $w_{ij}$ makes both forces weak for distant pairs. This is why distances between far groups mean little: almost nothing pulls them to a correct value.

There are proofs that t-SNE separates groups that are already well separated in the input (Linderman and Steinerberger, 2019; Arora, Hu and Kothari, 2018). No theorem says that its global arrangement is right.

```python
# The t-SNE gradient, derived in the text, against finite differences.
def cl_tsne_kl(Y, P):
    D = ((Y[:, None] - Y[None]) ** 2).sum(-1); Wt = 1 / (1 + D); np.fill_diagonal(Wt, 0); Q = Wt / Wt.sum()
    m = P > 0
    return np.sum(P[m] * np.log(P[m] / Q[m])), Q, Wt
def cl_tsne_grad(seed=1003, n=30):
    g = np.random.default_rng(seed)
    P = g.uniform(size=(n, n)); P = P + P.T; np.fill_diagonal(P, 0); P /= P.sum()
    Y = g.standard_normal((n, 2))
    _, Q, Wt = cl_tsne_kl(Y, P)
    G = 4 * (((P - Q) * Wt)[:, :, None] * (Y[:, None] - Y[None])).sum(1)
    h = 1e-6; i, j = 7, 1; E = np.zeros_like(Y); E[i, j] = h
    fd = (cl_tsne_kl(Y + E, P)[0] - cl_tsne_kl(Y - E, P)[0]) / (2 * h)
    print(f't-SNE gradient: analytic {G[i, j]:.8f}, finite difference {fd:.8f}')
cl_tsne_grad()
```

For 30 random points, the formula and a finite difference of the loss agree to all printed digits, $-0.00155944$.

### Why ICA is identifiable and PCA is not

"Identifiable" means that the data determine the answer. We saw that PCA and whitening leave an unknown rotation. Here is a small picture of why independence removes it.

Let two independent sources be $+1$ or $-1$ with equal probability. The points $(s_1,s_2)$ are the four corners of a square. The sources have variance 1 and are uncorrelated. Now rotate the square by 45 degrees. The points become $(\pm\sqrt2,0)$ and $(0,\pm\sqrt2)$. Both coordinates still have variance 1 and are still uncorrelated, so PCA sees no difference. But they are not independent: if the first is $\sqrt2$, the second must be 0. Only the original directions, up to order and sign, make the coordinates independent.

With Gaussian sources this fails. Two independent standard Gaussians have the density $\frac1{2\pi}e^{-(s_1^2+s_2^2)/2}$. It depends only on the distance from the origin, so after any rotation it is the same function. No measurement can find the original directions.

**Theorem (Comon, 1994, based on the Darmois–Skitovich theorem).** Let $x=As$ with an invertible $A$ and independent sources, of which at most one is Gaussian. Let $W$ be invertible. If the components of $Wx$ are independent, then $Wx$ equals the sources up to order and scale.

**The algorithm.** After whitening, we look for a direction $w$ of length 1. By the central limit theorem, sums of independent variables look more Gaussian than the variables. So we look for the direction whose projection is *least* Gaussian. FastICA (Hyvärinen and Oja, 2000) measures this with $\mathbb E[G(w^\top x)]$, for example with $G(u)=\log\cosh u$, and repeats

```math
w\leftarrow\mathbb E\big[x\thinspace g(w^\top x)\big]-\mathbb E\big[g'(w^\top x)\big]w,\qquad w\leftarrow\frac{w}{\lVert w\rVert},\qquad g=G'.
```

This is an approximate Newton step for the constrained problem, so it usually needs few iterations.

**Nonlinear mixing.** If the mixing may be any nonlinear function, independence is not enough, and many different answers fit (Hyvärinen and Pajunen, 1999). Extra information, such as time order or an observed label, can restore identifiability (Khemakhem et al., 2020). Remember this when someone claims that an autoencoder has found "the independent factors" of the data.

```python
# ICA: non-Gaussian sources are identifiable; Gaussian ones are not.
from sklearn.decomposition import FastICA
def cl_amari(W, A):
    P = np.abs(W @ A); k = len(P)
    return ((P / P.max(1, keepdims=True)).sum() - k + (P / P.max(0, keepdims=True)).sum() - k) / (2 * k * (k - 1))
def cl_ica(seed=1004, n=20000):
    g = np.random.default_rng(seed)
    A = np.array([[1.0, 0.6], [0.4, 1.0]])
    for name, S in (('uniform + Laplace', np.column_stack([g.uniform(-1.7, 1.7, n), g.laplace(0, 0.7, n)])),
                    ('two Gaussians', g.standard_normal((n, 2)))):
        ica = FastICA(n_components=2, whiten='unit-variance', random_state=0, max_iter=1000).fit(S @ A.T)
        print(f'FastICA on {name:17s}: Amari error of the unmixing {cl_amari(ica.components_, A):.4f} (0 is perfect)')
with threadpool_limits(1):
    cl_ica()
```

The *Amari error* measures how far the recovered unmixing is from the true one, up to order and scale. Zero is perfect. With one uniform and one Laplace source it is 0.0090. With two Gaussian sources it is 0.6379: the algorithm returns some rotation, without any warning.

### Tensor decompositions

A matrix has two indices. A **tensor** can have three or more, such as user × film × month. How much of the theory of matrices survives?

**CP decomposition.** The simplest tensor is an outer product $a\otimes b\otimes c$, whose entry at $(i,j,k)$ is $a_ib_jc_k$. The CP decomposition writes a tensor as a sum of such terms,

```math
\mathcal T=\sum_{r=1}^Ra_r\otimes b_r\otimes c_r .
```

The smallest possible $R$ is the **rank**. Three facts differ from matrices.

*First, the answer is often unique.* A matrix product $UV^\top$ equals $(UM)(M^{-1}V^\top)$ for every invertible $M$, so its factors are never unique. For tensors, Kruskal's theorem (1977) gives uniqueness, up to order and scale, when

```math
k_A+k_B+k_C\ge2R+2 .
```

Here $A$ is the matrix with columns $a_r$, and $k_A$ is the largest number such that *every* choice of $k_A$ columns is linearly independent. If all three factor matrices have $R=2$ independent columns, the condition is $2+2+2\ge6$, so the decomposition is unique. This makes it possible to estimate some latent-variable models, including certain mixtures, from averages of products of three observations, instead of by EM (Anandkumar et al., 2014).

*Second, the rank is hard to compute.* It is NP-hard (Håstad, 1990; Hillar and Lim, 2013).

*Third, a best approximation may not exist.* Take independent vectors $a$ and $b$ and

```math
\mathcal T=a\otimes a\otimes b+a\otimes b\otimes a+b\otimes a\otimes a .
```

This tensor has rank 3. Now consider $\frac1\epsilon[(a+\epsilon b)\otimes(a+\epsilon b)\otimes(a+\epsilon b)-a\otimes a\otimes a]$, which has only two terms. Expand the product. The term $a\otimes a\otimes a$ cancels. The terms with one $b$ have the factor $\epsilon$, which cancels with $\frac1\epsilon$, and give exactly $\mathcal T$. All other terms still have a factor $\epsilon$ and vanish as $\epsilon\to0$. So rank-2 tensors come as close to $\mathcal T$ as we like, and none is the closest (de Silva and Lim, 2008). In a fit, you see this as two components that grow without limit and almost cancel. Limit or penalise the size of the factors.

```python
# Border rank: rank-2 tensors converge to a rank-3 tensor while their factors diverge.
def la_border_rank(seed=106):
    g = np.random.default_rng(seed)
    u, v = g.standard_normal(4), g.standard_normal(4)
    o3 = lambda x, y, z: np.einsum('i,j,k->ijk', x, y, z)
    T = o3(u, u, v) + o3(u, v, u) + o3(v, u, u)
    for e in (1e-1, 1e-2, 1e-3):
        w = u + e * v; Te = (o3(w, w, w) - o3(u, u, u)) / e
        print(f'eps={e:g}: relative error {np.linalg.norm(Te - T) / np.linalg.norm(T):.2e}, '
              f'norm of the first rank-one term {np.linalg.norm(w)**3 / e:.1f}')
la_border_rank()
```

| $\epsilon$ | Relative error with two terms | Size of the first term |
|---|---|---|
| 0.1 | 0.212 | 16.4 |
| 0.01 | 0.0201 | 127.3 |
| 0.001 | 0.00200 | 1244.1 |

Each time $\epsilon$ falls by a factor of ten, the error falls and the size grows by about the same factor.

**Tucker decomposition.** This uses a small *core* tensor and one matrix with orthonormal columns per index. A $64\times64\times64$ tensor has 262,144 entries. With a core of $8\times8\times8$ and three $64\times8$ matrices, we store $512+1536=2048$ numbers. The higher-order SVD finds the matrices by ordinary SVDs of the tensor laid out as a matrix in each of the three ways. Its error is at most $\sqrt3$ times the best for three indices, and $\sqrt N$ times for $N$ (De Lathauwer, De Moor and Vandewalle, 2000). Tucker and tensor-train formats can compress network layers (Chapter 45). The bound is about the entries of the tensor, not about the accuracy of the network.

### Exercises on the theory

**Exercise 10.RMT1.** A team computes the sample covariance of 768-dimensional embeddings from 3,072 examples. The largest eigenvalue is 2.1 times the average. Is this evidence of a dominant direction?

*Solution.* Not by itself. Here $\gamma=768/3072=1/4$. For noise with equal variances, the upper edge is $(1+\frac12)^2=2.25$ times the average, and 2.1 lies below it. A direction becomes visible only if its true variance is more than $1+\sqrt\gamma=1.5$ times that of the noise. Even then the estimated direction is only partly right. Real features have different variances, so standardise them and compare with columns that were shuffled separately.

**Exercise 10.RNLA1.** Why does the trace estimate with random signs have zero variance for a diagonal matrix? What does this suggest for other matrices?

*Solution.* For a diagonal $A$, $z^\top Az=\sum_iA_{ii}z_i^2$, and $z_i^2=1$ for signs. So every draw gives exactly the trace. In general the variance is $2\sum_{i\ne j}A_{ij}^2$. The estimate is good when the entries off the diagonal are small. If a few large eigenvalues dominate and the matrix is not close to diagonal, handle these directions separately first, as Hutch++ does.

**Exercise 10.T1.** A team whitens a recording of brain signals with 64 channels and calls the whitened channels "independent brain sources". What is wrong, and what would identify sources?

*Solution.* Whitened channels are uncorrelated, not independent. Any rotation of them is also white, so the team reports one of infinitely many equally good answers. ICA uses more than correlation. It finds the sources up to order and scale if they are independent, at most one is Gaussian, and the mixing is linear and without delays. These are assumptions about the brain signals and need arguments of their own.

**Exercise 10.T2.** The normalised Laplacian of a similarity graph has $\lambda_2=0.3$. What does Cheeger's inequality say about a good split into two groups?

*Solution.* The best conductance lies between $0.3/2=0.15$ and $\sqrt{0.6}=0.775$. So every split cuts at least 15 percent of the edge weight of its smaller side. Clearly separated groups would give a value near 0. The upper bound is too weak to promise a good split.

### Keep mixture covariances away from zero

We saw that a mixture's likelihood becomes infinite if a variance shrinks to zero. The laboratory below prevents this with a rule: no eigenvalue of a covariance may be below a fixed floor $f$. An eigenvalue is the variance along its eigenvector, so no direction can collapse. What is the best covariance under this rule?

**One direction first.** Let $c$ be the weighted sample variance along a direction, and let $v$ be the variance that we fit. For a Gaussian, minus twice the log-likelihood per point is, apart from constants,

```math
\log v+\frac cv .
```

The first term punishes a wide Gaussian and the second a narrow one. The derivative is $\frac1v-\frac c{v^2}=\frac{v-c}{v^2}$. It is negative for $v< c$ and positive for $v>c$, so the function falls until $v=c$ and then rises. If $c$ is at least $f$, choose $v=c$. If $c$ is below $f$, the allowed values all lie on the rising side, so choose the smallest allowed value, $v=f$. With sample variances 0 and 4 and a floor of 0.1, the fitted variances are 0.1 and 4.

**Several directions.** Use the eigenvectors of the sample covariance $C$ as axes, with eigenvalues $c_1,\ldots,c_d$. Let $P$ be the inverse of the fitted covariance. The function to minimise is $\mathrm{tr}(PC)-\log\det P$. In these axes $C$ is diagonal, so the trace is $\sum_jP_{jj}c_j$ and does not depend on the entries of $P$ off the diagonal. The determinant of a positive definite matrix is at most the product of its diagonal entries (Hadamard's inequality). So setting the other entries to zero can only lower the function. The rule still holds, since "every variance at least $f$" means that no eigenvalue of $P$ exceeds $1/f$, and then neither does a diagonal entry. The problem now splits into one-direction problems with $v_j=1/P_{jj}$, which we have solved.

The answer is therefore simple: keep the eigenvectors and raise the eigenvalues that are below the floor. Adding a constant to *all* eigenvalues is a different update, since it also changes the large ones. If a component has almost no responsibility for any point, its covariance would divide by nearly zero. The laboratory then raises an error. Removing or restarting the component is possible, but it changes the run and should be reported.

## Implementation laboratory

The program implements the main methods of the chapter from scratch: k-means with a bad and a good start, EM for a mixture, PCA, spectral clustering on two rings, and a random projection. While you read it, find the line for each formula above.

```python
import numpy as np
rng = np.random.default_rng(0)

def kmeans(X, K, iters=100, init="++"):
    """Fit centers and return nearest-center labels for the returned centers."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not np.all(np.isfinite(X)):
        raise ValueError("X must be a finite matrix of point coordinates")
    N = len(X)
    if not 1 <= K <= N or iters < 1:
        raise ValueError("require 1 <= K <= N and iters >= 1")

    def distances(centers):
        return ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)

    if init == "++":
        chosen = np.zeros(N, dtype=bool)
        indices = [rng.integers(N)]
        chosen[indices[0]] = True
        for _ in range(K - 1):
            d2 = distances(X[indices]).min(axis=1)
            total = d2.sum()
            if total == 0:
                # The selected centers already cover all distinct locations.
                next_index = rng.choice(np.flatnonzero(~chosen))
            else:
                next_index = rng.choice(N, p=d2 / total)
            indices.append(next_index)
            chosen[next_index] = True
        C = X[indices]
    elif init == "random":
        C = X[rng.choice(N, K, replace=False)]
    else:
        raise ValueError("init must be '++' or 'random'")

    def assign(centers, previous):
        d2 = distances(centers)
        labels = d2.argmin(axis=1)
        if previous is not None:
            rows = np.arange(N)
            tied = d2[rows, previous] == d2[rows, labels]
            labels[tied] = previous[tied]
        return labels

    previous = None
    for _ in range(iters):
        labels = assign(C, previous)
        if previous is not None and np.array_equal(labels, previous):
            break
        C = np.array([
            X[labels == k].mean(axis=0) if np.any(labels == k) else C[k]
            for k in range(K)
        ])
        previous = labels
    labels = assign(C, previous)
    return labels, C, ((X - C[labels]) ** 2).sum()

original_centroid_fixture = np.array([[1.], [2.], [3.], [10.], [11.], [12.]])
source_labels, source_centers, source_error = kmeans(original_centroid_fixture, 2)
assert np.allclose(np.sort(source_centers.ravel()), [2.0, 11.0])
assert np.isclose(source_error, 4.0)
rng = np.random.default_rng(0)  # Keep later demonstrations on the same random stream.

duplicate_points = np.ones((4, 2))
labels, centers, objective = kmeans(duplicate_points, 3)
assert centers.shape == (3, 2) and objective == 0
np.testing.assert_array_equal(labels, np.zeros(4, dtype=int))
short_run = np.array([[0.], [1.], [8.], [11.]])
labels, centers, objective = kmeans(short_run, 2, iters=1)
d2 = (short_run - centers.T) ** 2
np.testing.assert_allclose(d2[np.arange(len(short_run)), labels], d2.min(axis=1))

# The one-dimensional local minimum from the text.
X1 = np.array([[0.0], [2.0], [10.0], [12.0], [20.0], [22.0]])
C = np.array([[0.0], [2.0], [10.0]])
for _ in range(10):
    z = np.abs(X1 - C.T).argmin(1); C = np.array([X1[z == k].mean(0) for k in range(3)])
print("stuck objective:", ((X1 - C[z]) ** 2).sum(), "centroids:", C.ravel())   # 104 at (0, 2, 16); optimum is 6

# EM for a two-dimensional GMM with a fixed lower bound on covariance eigenvalues.
def log_gauss(X, mu, S):
    d = X.shape[1]; L = np.linalg.cholesky(S)
    sol = np.linalg.solve(L, (X - mu).T)
    return -0.5 * (sol ** 2).sum(0) - np.log(np.diag(L)).sum() - 0.5 * d * np.log(2 * np.pi)

def floor_covariance(covariance, floor):
    values, axes = np.linalg.eigh(covariance)
    return (axes * np.maximum(values, floor)) @ axes.T

assert np.allclose(floor_covariance(np.diag([0., 4.]), 0.1), np.diag([0.1, 4.]))

means = np.array([[0, 0], [4, 4], [0, 5]])
X = np.vstack([rng.multivariate_normal(m, np.eye(2) * s, 200) for m, s in zip(means, [0.5, 1.0, 0.3])])
K, (N, d) = 3, X.shape
pi = np.full(K, 1 / K); mu = kmeans(X, K)[1]; Sig = np.array([np.eye(d)] * K)   # k-means++ start
prev = -np.inf
for it in range(500):
    logp = np.stack([np.log(pi[k]) + log_gauss(X, mu[k], Sig[k]) for k in range(K)], 1)
    m = logp.max(1, keepdims=True)
    ll = (m[:, 0] + np.log(np.exp(logp - m).sum(1))).sum()   # log-sum-exp for stability
    assert ll >= prev - 1e-8, "EM decreased the likelihood"
    if ll - prev < 1e-6: break
    prev = ll
    r = np.exp(logp - m); r /= r.sum(1, keepdims=True)        # E-step: responsibilities
    Nk = r.sum(0)                                             # M-step
    if np.any(Nk <= 1e-12):
        raise FloatingPointError("a component has negligible effective membership")
    pi = Nk / N
    mu = (r.T @ X) / Nk[:, None]
    updated_covariances = []
    for k in range(K):
        centered = X - mu[k]
        weighted_covariance = (centered.T @ (r[:, k, None] * centered)) / Nk[k]
        updated_covariances.append(floor_covariance(weighted_covariance, 1e-6))
    Sig = np.array(updated_covariances)
print("EM iterations:", it, " log-likelihood:", round(ll, 2), " means:\n", np.round(mu[np.argsort(mu[:, 0] + mu[:, 1])], 2))

# PCA by SVD; reconstruction error equals the sum of discarded eigenvalues.
A = rng.standard_normal((500, 3)) @ rng.standard_normal((3, 10)) + 0.1 * rng.standard_normal((500, 10))
Ac = A - A.mean(0)
U, s, Vt = np.linalg.svd(Ac, full_matrices=False)
eig = s ** 2 / len(Ac); k = 3
recon = Ac @ Vt[:k].T @ Vt[:k]
print("explained:", np.round(eig[:4] / eig.sum(), 4),
      " recon error per point:", round(((Ac - recon) ** 2).sum() / len(Ac), 5), "= tail eigenvalues:", round(eig[k:].sum(), 5))

# Spectral clustering separates concentric rings that k-means cannot.
t = rng.uniform(0, 2 * np.pi, 400); rad = np.r_[np.ones(200), 3 * np.ones(200)]
R = np.column_stack([rad * np.cos(t), rad * np.sin(t)]) + 0.1 * rng.standard_normal((400, 2))
truth = np.r_[np.zeros(200), np.ones(200)]
D2 = ((R[:, None] - R[None]) ** 2).sum(-1)
W = np.exp(-D2 / (2 * 0.3 ** 2)); np.fill_diagonal(W, 0)
deg = W.sum(1); Lsym = np.eye(400) - W / np.sqrt(deg[:, None] * deg[None])
vals, vecs = np.linalg.eigh(Lsym)
emb = vecs[:, :2] / np.linalg.norm(vecs[:, :2], axis=1, keepdims=True)
zs = kmeans(emb, 2)[0]; zk = kmeans(R, 2)[0]
agree = lambda a, b: max((a == b).mean(), (a != b).mean())
print("spectral accuracy:", agree(zs, truth), " k-means accuracy:", agree(zk, truth))

# Johnson-Lindenstrauss: distortion of pairwise distances after random projection.
P = rng.standard_normal((100, 10_000)); k = 500
Rm = rng.standard_normal((k, 10_000)) / np.sqrt(k)
Q = P @ Rm.T
i, j = np.triu_indices(100, 1)
ratio = np.linalg.norm(Q[i] - Q[j], axis=1) / np.linalg.norm(P[i] - P[j], axis=1)
print("JL distance ratios: min", round(ratio.min(), 3), "max", round(ratio.max(), 3))
```

| Check | Result | What it shows |
|---|---|---|
| k-means from a bad start | stuck at cost 104.0 with centres 0, 2 and 16 | Lloyd finds only a local minimum |
| EM | stops after 9 iterations at log-likelihood $-1952.3$ | the likelihood never falls on the way |
| PCA with 3 components | error 0.07089, equal to the sum of the other eigenvalues | derivation 2 of PCA |
| Two rings: spectral clustering | accuracy 1.0 | the graph follows the rings |
| Two rings: k-means | accuracy 0.5175 | one straight border cannot separate rings |
| Projection from 10,000 to 500 dimensions | distances change by factors from 0.88 to 1.119 | the Johnson–Lindenstrauss lemma |

## Practice comparing two PCA implementations

The next program computes PCA in two ways, from the covariance matrix and from the SVD. Interviewers like this comparison, because small mistakes in it are common.

**Centre with the training mean.** Both versions first subtract the mean of the training rows. For a new input, subtract the *stored training mean*, not the mean of the new data. To reconstruct, multiply the coordinates by the transposed directions and add the same mean.

**Divide by the total variance.** If the total variance is 10 and the largest eigenvalue is 7, one component explains $7/10=70$ percent. A common mistake divides by the sum of the *kept* eigenvalues. Then every fit explains 100 percent. If all rows are equal, the total variance is zero, and this program returns zero by convention.

**Compare the right things.** The two versions may return opposite directions, $v$ and $-v$. The coordinates then have opposite signs, but the reconstructions agree. If two eigenvalues are equal, any rotation inside their plane is also correct, so compare the projection matrices $VV^\top$ instead of the vectors. If the cut falls between two equal eigenvalues, even the subspaces can differ. Then compare the reconstruction errors.

```python
import numpy as np

def pca_small(X, k, method):
    n, d = X.shape
    if n < 2 or not 1 <= k <= min(n, d):
        raise ValueError("use at least two rows and a feasible positive rank")
    mean = X.mean(axis=0)
    centered = X - mean
    if method == "svd":
        _, singular, vectors = np.linalg.svd(centered, full_matrices=False)
        axes = vectors[:k].T
        variances = singular[:k] ** 2 / (n - 1)
    elif method == "covariance":
        values, vectors = np.linalg.eigh(centered.T @ centered / (n - 1))
        order = np.argsort(values)[::-1][:k]
        axes = vectors[:, order]
        variances = np.maximum(values[order], 0)
    else:
        raise ValueError("unknown PCA method")
    total_variance = np.sum(centered ** 2) / (n - 1)
    ratios = variances / total_variance if total_variance > 0 else np.zeros(k)
    return mean, axes, variances, ratios


def pca_coordinates(rows, mean, axes):
    return (rows - mean) @ axes


def pca_reconstruction(coordinates, mean, axes):
    return coordinates @ axes.T + mean


for sample, dimensions in (
    (np.array([[0., 0.], [1., 2.], [2., 4.]]), 1),
    (np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]]), 2),
    (np.ones((3, 2)), 2),
):
    mean_a, axes_a, var_a, ratios_a = pca_small(sample, dimensions, "covariance")
    mean_b, axes_b, var_b, ratios_b = pca_small(sample, dimensions, "svd")
    assert np.allclose(mean_a, mean_b) and np.allclose(var_a, var_b)
    assert np.allclose(axes_a @ axes_a.T, axes_b @ axes_b.T)
    assert np.allclose(ratios_a, ratios_b)
    new = np.array([[2.0, 3.0]])
    rec_a = pca_reconstruction(pca_coordinates(new, mean_a, axes_a), mean_a, axes_a)
    rec_b = pca_reconstruction(pca_coordinates(new, mean_b, axes_b), mean_b, axes_b)
    assert np.allclose(rec_a, rec_b)

shifted = np.array([[4., 7.], [2., 7.], [3., 8.], [3., 6.]])
shifted[:, 0] = 3 + 2 * (shifted[:, 0] - 3)
mean, axes, variances, ratios = pca_small(shifted, 1, "svd")
assert np.allclose(mean, [3, 7])
assert np.allclose(ratios, [0.8])
new_point = np.array([[10., 20.]])
assert np.allclose(pca_reconstruction(pca_coordinates(new_point, mean, axes), mean, axes), [[10., 7.]])
assert np.array_equal(pca_small(np.ones((3, 2)), 2, "covariance")[3], [0., 0.])
```

All comparisons in the program pass, so it prints nothing.

## Interview questions with model answers

**"Explain k-means to me."** We choose $k$ centres. Then we repeat two steps: assign each point to the nearest centre, and move each centre to the mean of its points. Neither step can raise the sum of squared distances. We stop when the assignments no longer change. The result depends on the start, so I use k-means++ and several starts, and I scale the features first.

**"Why does k-means converge, and to what?"** Each step minimises the cost over one group of variables, the assignments or the centres, while the other is fixed. So the cost never rises. There are finitely many ways to divide the points, and a division cannot return once the cost has fallen, so the algorithm stops. It stops at a point that neither step can improve, often not the best solution.

**"When does k-means fail?"** It fails with long or ring-shaped groups, very different sizes or widths, outliers, and features on different scales. In high dimensions, distances also become similar to each other. A Gaussian mixture handles elliptical groups. DBSCAN and spectral clustering handle other shapes.

**"K-means or a Gaussian mixture?"** K-means gives each point one group and assumes round groups of similar width. A mixture gives probabilities and can learn the shape and the weight of each group, but it has more parameters, costs more, and can collapse on a point. K-means is a limit of the mixture, with equal round covariances that shrink to zero. I start with k-means and move to a mixture if I need soft membership, elliptical groups or a density.

**"How is a Gaussian mixture related to naive Bayes?"** Both model a class or group first and then the features within it, and both use Bayes' rule. In naive Bayes, the classes are known in training, so counting is enough. In a mixture they are hidden, so we need EM. A mixture with diagonal covariances is naive Bayes with Gaussian features and unknown labels.

**"Derive EM and show that it increases the likelihood."** For any distribution $q$ over the hidden groups, Jensen's inequality gives a lower bound on the log-likelihood. The gap is the KL divergence from $q$ to the posterior. The E-step sets $q$ to the posterior, so the gap becomes zero. The M-step raises the bound. The likelihood is at least the bound, so it cannot be lower than before.

**"Why can the likelihood of a Gaussian mixture be infinite?"** Put one component exactly on a data point and let its variance go to zero. The density at that point grows without limit, and another component still covers the other points. I use a floor for the variances or a prior on the covariances.

**"Show that maximum variance and minimum reconstruction error give the same PCA."** By Pythagoras, the squared length of a centred point is the squared length of its projection plus its squared error. The sum of the two is fixed by the data. So making one as large as possible makes the other as small as possible. The best directions are the top eigenvectors of the covariance.

**"Should you standardise before PCA?"** Usually yes, if the features have different units. Otherwise a feature measured in grams instead of kilograms dominates only because its numbers are larger. If all features share one unit, such as pixels, the differences in variance can be information, and centring may be enough.

**"Can PCA hurt a classifier?"** Yes. PCA does not see the labels. The direction that separates the classes can have a small variance and be removed. Treat the number of components as a setting, choose it by validation, and fit PCA inside each training fold.

**"How do you read a t-SNE plot?"** Points that are close in the plot are usually similar in the data. The sizes of the groups and the distances between them are not reliable. I check several perplexities and seeds, and test each claim in the original space.

## Hard interview questions with worked answers

Each answer gives the main point first and then the reasons, as in a good spoken answer. The hard versions ask for the derivation behind an algorithm, or for the reason why it fails.

**Q1 (math). "Derive the EM updates for a Gaussian mixture."** The model is $p(x)=\sum_k\pi_k\mathcal N(x;\mu_k,\Sigma_k)$, where $\pi_k$ is the weight of group $k$.

*E-step.* Compute the probability that point $i$ came from group $k$, with Bayes' rule:

```math
r_{ik}=\frac{\pi_k\mathcal N(x_i;\mu_k,\Sigma_k)}{\sum_j\pi_j\mathcal N(x_i;\mu_j,\Sigma_j)} .
```

*M-step.* Hold the $r_{ik}$ fixed and maximise $\sum_{i,k}r_{ik}[\log\pi_k+\log\mathcal N(x_i;\mu_k,\Sigma_k)]$. Write $N_k=\sum_ir_{ik}$, the effective number of points in group $k$.

For the weights, add a multiplier for the condition that they sum to 1. The derivative gives $N_k/\pi_k=\lambda$, so $\pi_k$ is proportional to $N_k$. Since the $N_k$ sum to $n$, $\pi_k=N_k/n$.

For the mean, the derivative is $\Sigma_k^{-1}\sum_ir_{ik}(x_i-\mu_k)=0$, so $\mu_k=\frac1{N_k}\sum_ir_{ik}x_i$. In the same way, $\Sigma_k=\frac1{N_k}\sum_ir_{ik}(x_i-\mu_k)(x_i-\mu_k)^\top$. These are the usual estimates with weights.

*Details that interviewers ask for.* Compute the responsibilities with logarithms and log-sum-exp to avoid dividing zero by zero. Keep the covariances away from zero (Q3). Use several starts, since EM finds only a local maximum. The check below compares one step written by hand with the same step in scikit-learn.

**Q2 (math). "Show that k-means is a limit of EM."** Give all groups the same weight and the covariance $\sigma^2I$. Then $r_{ik}$ is proportional to $\exp(-\lVert x_i-\mu_k\rVert^2/(2\sigma^2))$.

Compare the nearest centre with another one. The ratio of the second to the first is $e^{-\Delta/(2\sigma^2)}$, where $\Delta>0$ is the difference of the squared distances. As $\sigma\to0$ it goes to zero, so the nearest centre gets the full responsibility. The M-step then takes the mean of the assigned points. These are the two steps of Lloyd's algorithm.

In the check below, a point is slightly closer to the first centre. Its responsibilities are 0.525 and 0.475 for $\sigma=1$, then 0.752 and 0.248 for $\sigma=0.3$, and 1 and 0 for $\sigma=0.1$, after rounding. The limit also shows what k-means assumes: round groups, equal widths and equal weights.

**Q3 (depth). "Why is the likelihood of a Gaussian mixture unbounded, and what do you do about it?"** Place one mean on a data point and shrink its width $\sigma$. The density there grows like $1/\sigma^d$. Another component keeps the density of the other points above a fixed value. So the total has no upper limit. In the check below, the log-likelihood goes from $-92.0$ to $-75.9$ and then to $131.3$ as the width shrinks.

There are four usual remedies. Use a floor for the variances, or add a small number to the diagonal. Put a prior on the covariances; with an inverse-Wishart prior, the best covariance stays invertible. Use simpler covariances, shared or diagonal; a shared one cannot collapse because of one group alone. Restart a component that is collapsing. The lesson is that "maximise the likelihood" is not a complete instruction for mixtures.

**Q4 (depth). "How do you choose the number of clusters?"** I first ask what the clusters are for, since the right number depends on the scale we care about. Then I compare several signals.

The elbow method looks for a bend in the k-means cost. The cost itself always falls when $k$ grows, so its minimum is useless. The silhouette compares the distance to the own group with that to the nearest other group. The gap statistic compares the cost with that of data without groups. For a mixture I use the BIC, $-2\log\hat L+p\log n$, where $p$ is the number of free parameters, $n$ the number of points and $\hat L$ the maximised likelihood. I also repeat the clustering on random subsets and check whether the groups return.

Finally the use decides. Customer segments must be stable, large enough and different enough to act on. Clusters that serve as features can be chosen by the validation score of the final model.

**Q5 (breadth). "What does k-means++ do, and why does the start matter?"** Lloyd's algorithm only improves its start. If two centres begin in one true group and none in another, it may never repair this.

K-means++ picks the first centre at random. Each later centre is a data point chosen with probability proportional to its squared distance from the nearest chosen centre. Points in groups without a centre are far away, so they are likely to be chosen. An outlier is likely too, but one outlier usually has less total weight than a whole group. The expected cost of the start is at most $8(\ln k+2)$ times the optimum.

I still use several starts. For very large data, `k-means||` ("k-means parallel") picks many candidates in a few passes, and mini-batch k-means updates the centres from small samples.

**Q6 (math). "How many large eigenvalues do you expect in the sample covariance of pure noise?"** More than people think, if there are many features. For $n$ rows and $d$ independent features with variance 1, set $\gamma=d/n$. The eigenvalues spread between $(1-\sqrt\gamma)^2$ and $(1+\sqrt\gamma)^2$, although every true variance is 1.

With $n=1000$ and $d=500$, the upper edge is $(1+\sqrt{0.5})^2=2.914$ and the lower edge is 0.086. The check measures 2.868 and 0.089. A component below the upper edge cannot be told from noise by its eigenvalue. A real direction becomes visible only if its variance exceeds $1+\sqrt\gamma=1.71$, and even then it is found with an error. In practice I compare with data in which each column has been shuffled separately.

**Q7 (depth). "A linear autoencoder with a bottleneck of $k$ units is trained with squared error. What does it learn?"** At the optimum, it projects the centred data onto the space of the first $k$ principal components.

The reason is that encoder and decoder together form a matrix of rank at most $k$. The best rank-$`k`$ approximation of the data is the truncated SVD (Eckart–Young, Chapter 1), which is PCA.

The hidden units need not be the principal components. For an invertible $M$, the encoder $ME$ and the decoder $DM^{-1}$ give the same output, since $DM^{-1}ME=DE$. So the space is determined and its axes are not. In the check, the distance between the two projections is 0.0, while the cosine between the two learned decoder directions is 0.331. Principal components would be perpendicular, with cosine 0. Baldi and Hornik (1989) showed that this loss has no bad local minima under mild conditions on the data, only saddle points. Nonlinear layers are needed to follow curved shapes.

**Q8 (breadth). "What can you read from a t-SNE or UMAP plot, and what not?"** You can read local neighbourhoods. You cannot read group sizes, distances between groups, or densities.

In t-SNE, the width of each point's kernel adapts to the local density, so dense and sparse groups are drawn at similar sizes. The Student-t kernel lets groups that are moderately far apart move very far apart in the map. With a small perplexity, even random noise shows small groups. The picture also changes with the seed and the start.

UMAP is often faster. Whether it keeps more of the global arrangement depends strongly on the start: with the same kind of start, the difference is much smaller (Kobak and Linderman, 2021). I use PCA first, since its axes have a clear meaning. I do not use a map alone to count the clusters.

**Q9 (math). "Why does spectral clustering work? What do the zero eigenvalues of the Laplacian mean?"** Build a graph with weights $W_{ij}\ge0$ and degrees $d_i$, and set $L=D-W$. For any vector $f$,

```math
f^\top Lf=\frac12\sum_{i,j}W_{ij}(f_i-f_j)^2\ge0 .
```

The value is zero only if $f_i=f_j$ across every edge. Then $f$ is constant on each connected part of the graph. Such vectors are combinations of the indicator vectors of the parts. So the number of zero eigenvalues is the number of connected parts.

If the groups are joined by a few weak edges, the smallest eigenvectors stay close to these combinations. Points of one group get similar rows, and k-means on the rows finds the groups. This also relaxes the normalised-cut problem. In the check, a graph with three separate parts has exactly three zero eigenvalues. On two interleaved half circles, k-means gets an adjusted Rand index of 0.257 and spectral clustering 1.0. The price is building the graph and computing eigenvectors.

**Q10 (breadth). "Compare DBSCAN, hierarchical clustering and k-means."**

| | k-means | Hierarchical | DBSCAN |
|---|---|---|---|
| You must choose | the number of groups | a linkage, and where to cut | a radius and a minimum count |
| Shape of groups | round, similar width | depends on the linkage | any |
| Outliers | pull the centres | often form small groups | marked as noise |
| Cost | linear in $n$ per iteration | at least quadratic in general | near $n\log n$ with a good index, quadratic at worst |
| Typical failure | rings, unequal groups | single linkage joins groups through a thin chain | groups of different density |

I use k-means for large data and a quick first view, a hierarchy when the levels themselves matter, and DBSCAN when shapes are irregular and noise is present. HDBSCAN removes the need for one radius.

**Q11 (math). "Why can ICA separate mixed sources when PCA cannot, and why must the sources be non-Gaussian?"** The model is $x=As$ with independent sources. PCA only makes the coordinates uncorrelated. After whitening, every rotation is still uncorrelated with variance 1, so PCA cannot choose the right one.

ICA asks for independence, which is stronger. By the central limit theorem, mixtures look more Gaussian than the sources. So ICA searches for the least Gaussian projections.

If the sources are Gaussian, this fails. Independent standard Gaussians look exactly the same after any rotation, so the data contain no information about it. At most one source may be Gaussian. Order, sign and scale always remain unknown. In the check, the recovered signals have absolute correlations 1.0 and 0.9999 with the true sources.

**Q12 (statistics). "True labels exist. How do you evaluate a clustering, and why not with accuracy?"** The names of clusters are arbitrary: cluster 1 may be class B. Accuracy needs a matching of clusters to classes first, which the Hungarian algorithm finds.

Purity gives each cluster its most common class and counts the correct points. It is easy to cheat: one cluster per point has purity 1. The adjusted Rand index counts the pairs on which the two divisions agree and corrects for chance. Random labels score about 0 and a perfect result scores 1. In the check, random labels give $-0.0025$, and one cluster per point gives 0.0. Normalised mutual information is also common. Without the adjustment for chance, it rewards many small clusters.

Without labels, use the silhouette or similar measures. They prefer round groups, so they can give a low score to a correct answer with rings.

**Q13 (breadth). "What is a self-organizing map, and how does it differ from k-means?"** It is a set of centres that are placed on a fixed grid, usually in two dimensions. Each input moves the nearest centre towards it, and also moves that centre's neighbours *on the grid* by a smaller amount. The neighbourhood shrinks during training. With no neighbourhood, it is online k-means.

Because of the neighbours, centres that are close on the grid represent similar data. The result is an ordered picture of the data. The price is a slightly larger error than k-means. The original algorithm also has no single cost function that it lowers, and it does not show density correctly. I would use it to explore data, not as a density model.

```python
# Checks for the interview answers of this section.
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.metrics import adjusted_rand_score
from sklearn.decomposition import FastICA
from sklearn.datasets import make_moons
rng = np.random.default_rng(0)

# Q1: one hand-written EM step matches sklearn's update from the same initialization.
X = np.vstack([rng.normal(-2, 0.7, (200, 2)), rng.normal(2, 1.0, (300, 2))])
pi = np.array([0.5, 0.5]); mu = np.array([[-1.0, 0.0], [1.0, 0.0]]); Sig = np.array([np.eye(2), np.eye(2)])
def logN(X, m, S):
    d = X - m; Si = np.linalg.inv(S); return -0.5 * np.einsum('ni,ij,nj->n', d, Si, d) - 0.5 * np.log(np.linalg.det(2 * np.pi * S))
lr = np.stack([np.log(pi[k]) + logN(X, mu[k], Sig[k]) for k in range(2)], 1); r = np.exp(lr - lr.max(1, keepdims=True)); r /= r.sum(1, keepdims=True)
Nk = r.sum(0); mu1 = (r.T @ X) / Nk[:, None]
gm = GaussianMixture(2, covariance_type='full', max_iter=1, init_params='random', means_init=mu, weights_init=pi, precisions_init=np.array([np.eye(2)] * 2), reg_covar=0).fit(X)
print("Q1 manual vs sklearn means after one EM step:", np.abs(np.sort(mu1, 0) - np.sort(gm.means_, 0)).max())

# Q2: responsibilities harden as sigma -> 0.
c = np.array([[0.0], [1.0]]); x = np.array([0.4])
for s in (1.0, 0.3, 0.1, 0.03):
    w = np.exp(-((x - c[:, 0]) ** 2) / (2 * s ** 2)); print(f"Q2 sigma={s}: responsibilities {np.round(w / w.sum(), 4)}")

# Q3: likelihood of a 2-component GMM grows without bound as one variance shrinks on a data point.
data = rng.standard_normal(50)
for s in (1e-3, 1e-10, 1e-100):
    l1 = np.log(0.5) - (data - data[0]) ** 2 / (2 * s ** 2) - np.log(np.sqrt(2 * np.pi) * s)   # component on data[0]
    l2 = np.log(0.5) - data ** 2 / 2 - np.log(np.sqrt(2 * np.pi))                               # broad component
    print(f"Q3 sigma={s:g}: log-likelihood {np.logaddexp(l1, l2).sum():.1f}")

# Q6: Marchenko-Pastur edge for pure noise.
Z = rng.standard_normal((1000, 500)); ev = np.linalg.eigvalsh(Z.T @ Z / 1000)
print("Q6 largest noise eigenvalue:", round(ev.max(), 3), " MP edge:", round((1 + np.sqrt(0.5)) ** 2, 3), " smallest:", round(ev.min(), 3), " lower edge:", round((1 - np.sqrt(0.5)) ** 2, 3))

# Q7: linear autoencoder converges to the top-k principal subspace.
import torch
torch.manual_seed(0); A = torch.randn(6, 6); D = (torch.randn(2000, 6) * torch.tensor([3, 2, 1, 0.5, 0.2, 0.1])) @ A.T; D = D - D.mean(0)
enc = torch.nn.Linear(6, 2, bias=False); dec = torch.nn.Linear(2, 6, bias=False); opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), 1e-2)
for _ in range(4000): opt.zero_grad(); ((dec(enc(D)) - D) ** 2).mean().backward(); opt.step()
U = torch.linalg.svd(D, full_matrices=False).Vh[:2].T; Wd = dec.weight.detach(); Pd = Wd @ torch.linalg.pinv(Wd)
print("Q7 distance between learned and PCA projections:", round((Pd - U @ U.T).norm().item(), 4), " cosine of learned columns:", round((torch.nn.functional.normalize(Wd[:, 0], dim=0) @ torch.nn.functional.normalize(Wd[:, 1], dim=0)).item(), 3))

# Q9: zero eigenvalues of the Laplacian = number of connected components.
Wg = np.zeros((9, 9))
for comp in ([0, 1, 2], [3, 4, 5, 6], [7, 8]):
    for i in comp:
        for j in comp:
            if i != j: Wg[i, j] = 1
Lg = np.diag(Wg.sum(1)) - Wg; print("Q9 eigenvalues near zero:", int(np.sum(np.linalg.eigvalsh(Lg) < 1e-10)))
Xm, ym = make_moons(500, noise=0.05, random_state=0)
print("Q9 ARI on moons, k-means vs spectral:", round(adjusted_rand_score(ym, KMeans(2, n_init=10, random_state=0).fit_predict(Xm)), 3),
      round(adjusted_rand_score(ym, SpectralClustering(2, affinity='nearest_neighbors', random_state=0).fit_predict(Xm)), 3))

# Q11: ICA recovers non-Gaussian sources; Gaussian sources are not identifiable.
t = np.linspace(0, 8, 4000); S = np.column_stack([np.sign(np.sin(3 * t)), rng.uniform(-1, 1, t.size)]); Am = np.array([[1.0, 0.6], [0.4, 1.0]])
Sh = FastICA(2, random_state=0, whiten='unit-variance').fit_transform(S @ Am.T)
corr = np.abs(np.corrcoef(np.column_stack([S, Sh]).T)[:2, 2:]); print("Q11 |corr(true, recovered)|, best match per source:", np.round(corr.max(1), 4))
G = rng.standard_normal((4000, 2)); th = 0.7; R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
print("Q11 rotated Gaussians still have identity covariance:", np.round(np.cov((G @ R.T).T), 2).tolist())

# Q12: ARI of a random labeling is ~0, and of all-singleton clusters (purity 1) is 0.
yt = rng.integers(0, 3, 600); print("Q12 ARI random:", round(adjusted_rand_score(yt, rng.integers(0, 3, 600)), 4), " ARI singletons:", round(adjusted_rand_score(yt, np.arange(600)), 4))
```

## Exercises

**Exercise 10.1.** Let $\bar x$ be the mean of $x_1,\ldots,x_N$. Show that $\sum_i\lVert x_i-\mu\rVert^2=\sum_i\lVert x_i-\bar x\rVert^2+N\lVert\bar x-\mu\rVert^2$ for every $\mu$. Why does this make the mean the best centre?

*Solution.* Write $x_i-\mu=(x_i-\bar x)+(\bar x-\mu)$ and expand the square. The mixed term is $2(\bar x-\mu)^\top\sum_i(x_i-\bar x)$, and the sum of the deviations from the mean is zero. The two squares remain. Only the second depends on $\mu$. It is never negative and is zero exactly at $\mu=\bar x$.

**Exercise 10.2.** A mixture in one dimension has equal weights, means 0 and 4, and both standard deviations equal to 1. Compute the responsibilities at $x=1$.

*Solution.* The weights and the constants of the densities cancel. The distances are 1 and 3, so the exponents are $-\frac12$ and $-\frac92$. The ratio is $e^{-1/2}/e^{-9/2}=e^4=54.6$. The first group gets $54.6/55.6=0.982$ and the second gets $0.018$.

**Exercise 10.3.** A covariance matrix has the eigenvalues 10, 5, 1, 0.5, 0.3 and 0.2. How many components explain at least 90 percent of the variance? What is the mean squared reconstruction error with that many?

*Solution.* The total is 17. One component explains $10/17=58.8$ percent, two explain $15/17=88.2$ percent, and three explain $16/17=94.1$ percent. So we need three. The error is the sum of the eigenvalues that we drop, $0.5+0.3+0.2=1.0$.

**Exercise 10.4.** Why can ICA not separate independent Gaussian sources?

*Solution.* After whitening, only a rotation is unknown. The density of independent standard Gaussians depends only on the distance from the origin, and a rotation does not change this distance. The data therefore have the same distribution for every rotation, and nothing computed from them can show the right one.

**Exercise 10.5.** Show that the graph Laplacian $L=D-W$ is positive semidefinite, and that the indicator vector of a connected part satisfies $Lf=0$.

*Solution.* First, $f^\top Lf=\sum_id_if_i^2-\sum_{i,j}W_{ij}f_if_j$. Since $d_i=\sum_jW_{ij}$ and $W$ is symmetric, $\sum_id_if_i^2=\frac12\sum_{i,j}W_{ij}(f_i^2+f_j^2)$. Together this is $\frac12\sum_{i,j}W_{ij}(f_i-f_j)^2\ge0$.

For the second claim, let $f$ be 1 on the part and 0 elsewhere. Entry $i$ of $Lf$ is $\sum_jW_{ij}(f_i-f_j)$. Whenever $W_{ij}>0$, both vertices lie in the same part or both lie outside it, so $f_i=f_j$. Every term is zero.

**Exercise 10.6.** How many dimensions does the Johnson–Lindenstrauss lemma ask for to keep all squared distances among $10^6$ points within 10 percent?

*Solution.* Use $k=4\ln n/(\epsilon^2/2-\epsilon^3/3)$ with $\epsilon=0.1$. The denominator is $0.005-0.000333=0.004667$. The numerator is $4\cdot13.816=55.26$. So $k$ is about 11,800. It does not depend on the original dimension. The bound covers the worst pair, so practical projections often use far fewer dimensions and accept that some distances change more.

**Exercise 10.7.** In a batch self-organizing map, $c(x_i)$ is the unit nearest to $x_i$, and $h_{cj}$ is the neighbourhood weight between the units $c$ and $j$. (a) Show that with $h_{cj}=1$ for $c=j$ and 0 otherwise, one update is one iteration of Lloyd's algorithm. (b) For fixed assignments, show that

```math
w_j=\frac{\sum_ih_{c(x_i),j}\thinspace x_i}{\sum_ih_{c(x_i),j}}
```

minimises $E=\sum_i\sum_jh_{c(x_i),j}\lVert x_i-w_j\rVert^2$. (c) Why does this not prove that the algorithm lowers $E$ in every iteration?

*Solution.* (a) Only the points assigned to unit $j$ have weight 1, so $w_j$ is their mean. This is Lloyd's update.

(b) Each $w_j$ appears only in its own terms. The derivative is $-2\sum_ih_{c(x_i),j}(x_i-w_j)$. Setting it to zero gives the weighted mean, and $E$ is convex in $w_j$, so this is the minimum.

(c) The assignment step picks the unit with the smallest $\lVert x-w_c\rVert$. To lower $E$, it should pick the unit $c$ with the smallest $\sum_jh_{cj}\lVert x-w_j\rVert^2$, which also counts the neighbours. The two choices can differ. Heskes (1999) proposed the second rule. With it and a fixed neighbourhood, both steps lower $E$ or leave it unchanged, as in k-means.

## Graded practice: from one update to a system decision

These exercises follow the kinds of questions that public interview guides list for unsupervised learning: explaining and coding k-means, choosing the number of clusters, mixtures and EM, PCA, anomaly detection and customer segmentation. We could not confirm which company asked which question, so none is named. Try each one before you read the solution.

### Warm-up

**Exercise 10.8.** The points are $(0,0)$, $(2,0)$, $(6,0)$ and $(6,4)$. The centroids start at $(0,0)$ and $(6,0)$. Do one round of k-means and give the cost after each step.

*Solution.* The first two points go to the first centroid and the last two to the second. The squared distances are 0, 4, 0 and 16, so the cost is 20. The new centroids are the means, $(1,0)$ and $(6,2)$. The squared distances are now 1, 1, 4 and 4, and the cost is 10. The next assignment changes nothing, so the algorithm stops.

**Exercise 10.9.** A point has mean distance 4 to the other points of its cluster and mean distance 2 to the points of the nearest other cluster. What is its silhouette, and what does it tell you?

*Solution.* It is $(2-4)/\max(4,2)=-0.5$. The point is closer, on average, to the other cluster. One such point is no reason to worry. Many of them suggest a wrong number of clusters or a shape that the silhouette does not understand, such as a ring.

**Exercise 10.10.** The points are 0, 2 and 10. Group 1 of a mixture has the responsibilities 1, 0.5 and 0. Do the M-step for group 1.

*Solution.* The effective number of points is $N_1=1.5$. The weight is $1.5/3=0.5$. The mean is $(1\cdot0+0.5\cdot2)/1.5=0.667$. The variance is $(1\cdot0.667^2+0.5\cdot1.333^2)/1.5=(0.444+0.889)/1.5=0.889$. Divide by 1.5, not by 3.

**Exercise 10.11.** How many free parameters has a mixture of 4 Gaussians in 10 dimensions with full, diagonal and spherical covariances?

*Solution.* The weights sum to 1, so they give 3. The means give $4\cdot10=40$. A full covariance is symmetric and has $10\cdot11/2=55$ numbers, so four have 220. The total is 263. Diagonal covariances have 40 numbers, with total 83. Spherical ones have 4, with total 47. This count is the $p$ in the BIC.

**Exercise 10.12.** PCA has the stored mean $(1,2)$ and the first direction $(0.6,0.8)$. Encode and reconstruct $x=(4,2)$. What is the squared error?

*Solution.* Subtract the mean: $(3,0)$. The coordinate is $3\cdot0.6+0\cdot0.8=1.8$. The reconstruction is $(1,2)+1.8\cdot(0.6,0.8)=(2.08,3.44)$. By Pythagoras, the squared error is $3^2-1.8^2=5.76$. Check it directly: $(4-2.08)^2+(2-3.44)^2=3.686+2.074=5.76$.

**Exercise 10.13.** Run DBSCAN by hand on $1,1.5,2,2.5,5,5.4,9$ with radius 0.5 and MinPts 3, counting the point itself. What changes with MinPts 2?

*Solution.* The points 1.5 and 2 see three points each, so they are core. The points 1 and 2.5 see two, but each is within 0.5 of a core point, so they are border points. These four form one cluster. The points 5 and 5.4 see only each other and are noise, and so is 9. With MinPts 2, the points 5 and 5.4 become core and form a second cluster. Only 9 stays noise.

### Interview level

**Exercise 10.14.** You (a) add a constant to a feature, (b) rotate the data, (c) multiply one feature by 10. Which of these change k-means, PCA, and a Gaussian mixture with full covariances?

*Solution.* (a) Nothing changes, since all three depend on differences. PCA must centre the data for this to be true. (b) Rotation keeps all distances. If we also rotate the starting centroids, k-means gives the same groups. PCA finds the rotated directions with the same eigenvalues. The mixture gives rotated covariances and the same responsibilities.

(c) K-means and PCA change, because the feature now dominates distances and variance. The full mixture does not, in principle. If we rescale its means and covariances in the same way, every density is divided by 10, and this factor cancels in the responsibilities. So EM from a rescaled start gives the same groups. In practice, a k-means start or a fixed variance floor breaks this property.

**Exercise 10.15.** Prove that the best possible k-means cost with $K+1$ clusters is strictly below the best cost with $K$ clusters, unless that cost is already zero. What follows for choosing $K$?

*Solution.* Take the best solution with $K$ clusters. If its cost is positive, some point $x$ differs from its centroid. Make $x$ the centroid of a new cluster and leave everything else as it is. The cost of $x$ falls to zero and no other cost rises. So this solution with $K+1$ clusters is better, and the best one is at least as good. The smallest cost therefore always belongs to the largest $K$. The cost alone cannot choose $K$. Note that the proof is about best solutions: one run of Lloyd's algorithm can give a higher cost for a larger $K$.

**Exercise 10.16.** Two coins have unknown probabilities of heads. In each session, someone picks a coin at random, with probability one half each, and tosses it ten times. You see 9 heads in one session and 2 in another, but not which coin was used. Start with $p_A=0.6$ and $p_B=0.5$ and do one EM step.

*Solution.* This is a mixture of binomials, and EM works as before.

*E-step.* For 9 heads, the likelihoods are $0.6^9\cdot0.4=0.00403$ and $0.5^{10}=0.00098$. (The binomial factor is the same for both and cancels.) So coin A has probability $0.00403/0.00501=0.805$. For 2 heads, they are $0.6^2\cdot0.4^8=0.000236$ and $0.00098$, so coin A has probability 0.195.

*M-step.* Count heads and tosses with these weights. Coin A has $0.805\cdot9+0.195\cdot2=7.63$ expected heads in $10\cdot(0.805+0.195)=10.0$ expected tosses, so $p_A=0.764$. Coin B has $0.195\cdot9+0.805\cdot2=3.37$ heads in 10.0 tosses, so $p_B=0.336$.

The two values have moved apart. If we had started with $p_A=p_B$, all responsibilities would be one half, and the coins would stay equal forever. A symmetric start is a common mistake.

**Exercise 10.17.** A table has two copies of the same standardised feature and one other, uncorrelated standardised feature. What does the copy do to k-means and to PCA?

*Solution.* In k-means, the squared difference in the copied feature counts twice, as if the feature were multiplied by $\sqrt2$. In PCA, the correlation matrix has a block of ones for the two copies. Its eigenvalues are 2 and 0, with directions $(1,1)/\sqrt2$ and $(1,-1)/\sqrt2$. The third eigenvalue is 1. So PCA puts the copied feature first and "explains" two thirds of the variance with it. Several nearly equal columns have the same effect. The first component can show what was recorded often, not what is important.

**Exercise 10.18.** Does running k-means on all principal components, instead of the original features, change the result? What if you divide each component by its standard deviation?

*Solution.* All components together are a rotation of the centred data. Distances stay the same, so the result is the same from matching starts. Keeping only the first components drops directions with little variance. This saves time and often changes little, but it can remove a small direction that separates groups. Dividing by the standard deviations is whitening. It makes the weakest directions as important as the strongest, so noise in them can dominate the distances.

**Exercise 10.19.** You have 50 rows and 10,000 features. How many principal components have positive variance, and how do you compute them without a $10{,}000\times10{,}000$ matrix?

*Solution.* At most 49. The centred rows sum to zero, so they span at most 49 dimensions.

Let $X$ be the centred data, and compute the $50\times50$ matrix $XX^\top$. If $XX^\top u=\lambda u$ with $\lambda>0$, multiply by $X^\top$: $X^\top X(X^\top u)=\lambda(X^\top u)$. So $X^\top u$ is an eigenvector of $X^\top X$ with the same eigenvalue. Its squared length is $u^\top XX^\top u=\lambda$, so the direction is $v=X^\top u/\sqrt\lambda$. A thin SVD of $X$ gives the same result and is numerically safer.

**Exercise 10.20.** Customers are described only by categories, such as colour and size. Why is k-means wrong here, and what would you use?

*Solution.* The mean of "red" and "blue" does not exist. Numbering the categories invents distances, for example that blue is between red and green.

**K-modes** (Huang, 1998) keeps the two steps of k-means with other definitions. The distance is the number of features that differ. The centre is the most common value of each feature, because this choice leaves the fewest differences. For (red, S), (red, M) and (blue, S), the centre is (red, S) and the cost is $0+1+1=2$. For mixed data, **k-prototypes** adds the squared distance of the numeric features and a weight times the number of differing categories. The weight must be chosen. K-medoids with a suitable distance is another option, and so is a mixture model with categorical probabilities per group.

**Exercise 10.21.** The silhouette is highest for 2 customer segments. The marketing team wants 6. What do you do?

*Solution.* The silhouette answers a geometric question: which $K$ gives compact and separate groups? The team has another question: which groups can we treat differently? First look at the two groups. They are often just "active" and "inactive", which everybody knew. Then test whether 6 groups are stable: cluster several random subsets and compare the labels of shared customers with the ARI. Check whether the groups differ in things that were *not* used for clustering, such as later purchases. If 6 are stable and useful, use them. Also say openly that they are a convenient division and not six natural kinds of customers. If they change with every subset, report that and offer a smaller number.

**Exercise 10.22.** Each item has a photo and a text description, both as vectors. You want directions that the two share. Why is PCA on the joined vectors not the right tool?

*Solution.* PCA looks for large variance. A strong direction that exists only in the photos, such as brightness, can come first. **Canonical correlation analysis** (CCA) looks for one direction in each view so that the two projections have the largest *correlation*. The size of the variance does not matter. With many features and few items, it can find perfect correlations by chance, so it needs regularisation and a check on held-out pairs. Chapter 26 connects this to modern contrastive training.

### Coding

**Exercise 10.23.** Write k-means with k-means++ seeding, several starts and a rule for empty clusters. Use only NumPy.

*Solution.* The distances use $\lVert x-\mu\rVert^2=\lVert x\rVert^2-2x^\top\mu+\lVert\mu\rVert^2$, so one matrix product does most of the work. Rounding can make a tiny distance negative, so we cut at zero. An empty cluster receives the point that is farthest from its centroid.

```python
import numpy as np

def squared_distances(X, C):
    d = (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None]
    return np.maximum(d, 0.0)

def seed_plus_plus(X, k, rng):
    centres = [X[rng.integers(len(X))]]
    for _ in range(k - 1):
        d = squared_distances(X, np.array(centres)).min(1)
        if d.sum() == 0:
            raise ValueError("fewer distinct points than clusters")
        centres.append(X[rng.choice(len(X), p=d / d.sum())])
    return np.array(centres)

def kmeans_practice(X, k, starts=10, max_rounds=300, seed=0):
    X = np.asarray(X, float)
    if not 1 <= k <= len(X):
        raise ValueError("k must be between 1 and the number of points")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(starts):
        C, z = seed_plus_plus(X, k, rng), None
        for _ in range(max_rounds):
            D = squared_distances(X, C)
            new = D.argmin(1)
            if z is not None and np.array_equal(new, z):
                break
            z = new
            nearest = D[np.arange(len(X)), z].copy()
            for j in range(k):
                if np.any(z == j):
                    C[j] = X[z == j].mean(0)
                else:                       # empty: take the worst-served point
                    far = nearest.argmax()
                    C[j], nearest[far] = X[far], -1.0
        cost = squared_distances(X, C).min(1).sum()
        if best is None or cost < best[0]:
            best = (cost, squared_distances(X, C).argmin(1), C.copy())
    return best

cost, labels, centres = kmeans_practice(np.array([[0.], [2], [10], [12], [20], [22]]), 3)
assert np.isclose(cost, 6) and np.allclose(np.sort(centres.ravel()), [1, 11, 21])
from sklearn.cluster import KMeans
X = np.random.default_rng(3).normal(size=(500, 4)) + 4 * np.random.default_rng(4).integers(0, 2, (500, 4))
ours, theirs = kmeans_practice(X, 5, starts=30)[0], KMeans(5, n_init=30, random_state=0).fit(X).inertia_
assert abs(ours / theirs - 1) < 0.01
print("k-means from scratch checked")
```

One round costs $O(NKd)$. For large data, compute the distances in blocks, because the table alone has $NK$ entries.

**Exercise 10.24.** Write EM for a mixture in one dimension. It must also work for points that are very far from all means.

*Solution.* Far away, both densities are rounded to zero, and the responsibilities become $0/0$. Work with logarithms. Subtract the largest logarithm before taking the exponential, which is the log-sum-exp method. The log-likelihood must never fall, so it is a good test.

```python
import numpy as np

def em_1d(x, mean, var, weight, rounds=200, floor=1e-6, tol=1e-9):
    x, mean, var, weight = (np.array(a, float) for a in (x, mean, var, weight))
    history = []
    for _ in range(rounds):
        logp = np.log(weight) - 0.5 * np.log(2 * np.pi * var) - (x[:, None] - mean) ** 2 / (2 * var)
        top = logp.max(1, keepdims=True)
        row = top + np.log(np.exp(logp - top).sum(1, keepdims=True))
        history.append(row.sum())
        if len(history) > 1 and history[-1] - history[-2] < tol:
            break
        r = np.exp(logp - row)
        n = r.sum(0)
        if n.min() < 1e-8:
            raise RuntimeError("a component has lost all its points")
        weight = n / len(x)
        mean = r.T @ x / n
        var = np.maximum((r * (x[:, None] - mean) ** 2).sum(0) / n, floor)
    return mean, var, weight, np.array(history)

rng = np.random.default_rng(10)
x = np.r_[rng.normal(-2, 1, 3000), rng.normal(3, 0.5, 7000)]
mean, var, weight, history = em_1d(x, [-1, 1], [1, 1], [.5, .5])
assert np.all(np.diff(history) > -1e-6)
assert np.allclose(mean, [-2, 3], atol=.1) and np.allclose(np.sqrt(var), [1, .5], atol=.05)
assert np.allclose(weight, [.3, .7], atol=.02)
far = em_1d([-200., 0., 1., 200.], [0, 1], [1, 1], [.5, .5], rounds=1)
assert np.all(np.isfinite(far[0]))
print("EM from scratch checked")
```

**Exercise 10.25.** The data have a billion rows and 200 features and do not fit into memory. How do you compute an exact PCA?

*Solution.* PCA needs only the mean and the covariance. Both come from sums over rows, so read the data in blocks. Keep the count $n$, the sum $s$ of the rows and the sum $M$ of the products $xx^\top$. At the end, the mean is $s/n$ and the covariance is $M/n-(s/n)(s/n)^\top$. This needs only a $200\times200$ matrix, and machines can add up their parts separately. If the means are large, the subtraction loses precision, so first subtract a rough mean from all rows.

```python
import numpy as np

def pca_from_blocks(blocks, k):
    n, s, M, shift = 0, 0.0, 0.0, None
    for block in blocks:
        shift = block.mean(0) if shift is None else shift     # rough mean from the first block
        Y = block - shift
        n, s, M = n + len(Y), s + Y.sum(0), M + Y.T @ Y
    centre = s / n
    values, vectors = np.linalg.eigh(M / n - np.outer(centre, centre))
    return centre + shift, values[::-1][:k], vectors[:, ::-1][:, :k]

rng = np.random.default_rng(11)
X = rng.normal(size=(5000, 6)) @ rng.normal(size=(6, 6)) + 1e4
mean, values, V = pca_from_blocks(np.array_split(X, 13), 3)
Xc = X - X.mean(0)
_, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
assert np.allclose(mean, X.mean(0)) and np.allclose(values, sv[:3] ** 2 / len(X))
assert np.allclose(V @ V.T, Vt[:3].T @ Vt[:3], atol=1e-6)
print("PCA from blocks checked")
```

If there were 200,000 features instead, the covariance matrix would be too large. Then use the randomised SVD, which needs only products with the data.

### Debugging

**Exercise 10.26.** What is wrong here, and how much does it matter?

```python
# fragment
Z = PCA(20).fit_transform(StandardScaler().fit_transform(X))
score = cross_val_score(LogisticRegression(), Z, y, cv=5).mean()
```

*Solution.* The scaler and PCA were fitted on all rows, including the validation rows of each fold. The score no longer describes new data honestly. No label is used, so the error is often small, but it can matter with few rows and many features. The same mistake with a step that *uses* labels, such as selecting the features most correlated with $y$, can turn pure noise into a high score. Put all steps into one pipeline and give the pipeline to the cross-validation:

```python
# fragment
model = make_pipeline(StandardScaler(), PCA(20), LogisticRegression())
score = cross_val_score(model, X, y, cv=5).mean()
```

**Exercise 10.27.** A service encodes one customer at a time. Every customer gets the code zero. Why?

```python
# fragment
def encode(rows):
    return (rows - rows.mean(axis=0)) @ directions
```

*Solution.* The function subtracts the mean of the rows that it receives. With one row, the mean is the row itself, and the difference is zero. With larger batches the error is harder to see: the code of a customer then depends on who else is in the batch. Store the training mean and use it always. A good test encodes the same row alone and inside a batch and compares.

**Exercise 10.28.** A colleague compares DBSCAN with known labels and reports a perfect adjusted Rand index. You see that DBSCAN marked a whole group as noise. What happened?

*Solution.* Scikit-learn gives all noise points the label $-1$. The score treats $-1$ as an ordinary cluster. If exactly one true group was rejected as noise, it looks like a perfectly found cluster. We met this case ourselves while writing the laboratory of this chapter: the score was 1.000 before the correction and 0.728 after it. Give each noise point its own label. Or score only the clustered points and report the share of noise next to it.

**Exercise 10.29.** This M-step has two errors. Find them. Will a test that the log-likelihood never falls catch both?

```python
# fragment
r = responsibilities(x, mean, var, weight)      # shape (N, K)
n = r.sum(0)
var = (r * (x[:, None] - mean) ** 2).sum(0) / len(x)
mean = r.T @ x / n
weight = n / len(x)
```

*Solution.* The first error is the divisor. The variance of a group must be divided by its own count $N_k$, not by the number of all points. Otherwise a group with weight 0.3 gets only about 0.3 times the correct variance. The log-likelihood then falls in some rounds, so the test catches this error. The next block shows it.

The second error is the *old* mean in the variance. Let $\delta$ be the change of the mean in this round. Then the variance comes out too large by $\delta^2$, by the identity of Exercise 10.1. The test does **not** catch this one. The code first finds the best variance for the old mean, and then the best mean for that variance. Each of these two steps can only raise the bound of EM, so the likelihood never falls. The final answer is also the same, because $\delta$ goes to zero. Only the path is different.

The lesson is that a rising likelihood does not prove that an update is correct. Compare one step with a reference as well, as the check after Q13 does.

```python
import numpy as np

def largest_fall(divide_by_all, old_mean, seed):
    rng = np.random.default_rng(seed)
    x = np.r_[rng.normal(-2, 1, 50), rng.normal(3, .5, 50)]
    mean, var, weight = np.array([-1., 1]), np.ones(2), np.full(2, .5)
    history = []
    for _ in range(40):
        logp = np.log(weight) - .5 * np.log(2 * np.pi * var) - (x[:, None] - mean) ** 2 / (2 * var)
        row = np.logaddexp(logp[:, 0], logp[:, 1])
        history.append(row.sum())
        r = np.exp(logp - row[:, None])
        n = r.sum(0)
        new_mean = r.T @ x / n
        centre = mean if old_mean else new_mean
        var = (r * (x[:, None] - centre) ** 2).sum(0) / (len(x) if divide_by_all else n)
        mean, weight = new_mean, n / len(x)
    return -np.diff(history).min(), mean

for seed in range(20):
    fall_right, mean_right = largest_fall(False, False, seed)
    fall_old, mean_old = largest_fall(False, True, seed)
    assert fall_right < 1e-6 and fall_old < 1e-6
    assert np.allclose(mean_right, mean_old, atol=1e-4)
    assert largest_fall(True, False, seed)[0] > 0.1
print("only the wrong divisor lowers the likelihood")
```

### Design

**Exercise 10.30.** Design a customer segmentation for an online shop with 5 million customers.

*Solution.* *Start with the decision.* Ask what will differ between segments: the e-mail, the offer, the service? If the real goal is to predict who will buy, a supervised model is better than segments.

*Features.* Choose a time window, for example twelve months. Use the time since the last order, the number of orders, the amount spent, the share of returns and the main product categories. Amounts are very skewed, so take logarithms, then standardise. Put customers without orders in a separate group by rule, since they would form a cluster of their own.

*Method.* Begin with k-means for $K$ from 2 to 12, with several starts. Five million rows are no problem, and a sample is enough to choose $K$. Compare with a mixture if soft membership is useful.

*Choose and check.* Look at the silhouette, the stability on subsets, and the size of the groups. Describe each group by its typical customers in original units, not in standardised ones. Then check whether the groups differ in behaviour *after* the window.

*Use.* Freeze the scaler and the centroids, so that a new customer gets a segment at once. Follow the segment sizes over time and refit on a schedule. If you refit, match the new segments to the old ones, or the names will change their meaning. Finally, run an experiment: does treating segments differently bring more than treating everybody alike (Chapter 4)? Check also that segments do not stand for a protected attribute in a way that treats people unfairly.

**Exercise 10.31.** Design an alarm for 2,000 machines with 50 sensors each. There are almost no labelled failures.

*Solution.* *What is normal?* Normal depends on the machine and on its state. Compare a machine with its own past in the same operating state. Otherwise every start-up looks strange.

*Data.* Cut the signals into windows, for example of ten minutes, and compute the mean, the spread and the trend of each sensor. Train on periods without known problems. A few unnoticed problems will remain, so prefer robust methods.

*Methods.* Begin with a robust limit per sensor, which is easy to explain. Add one method that sees relations between sensors, such as the reconstruction error of PCA: temperature and power may each look normal while their combination does not. PCA misses problems that stay inside its directions, so also watch the coordinates (Mahalanobis distance). Isolation Forest is a further option.

*Threshold.* Work backwards from the capacity. With ten-minute windows, 2,000 machines give 288,000 scores per day. If the team can check 20 alarms per day, a rate of false alarms of even 0.1 percent would give 288. So require several high windows in a row, and combine the alarms of one machine into one.

*Evaluation.* Use the known failures only for testing. Split by time. Report how many failures were found, how early, and the number of false alarms per day. Accuracy is useless with such rare events. Collect the answers of the technicians, since after some months they allow a supervised model.

**Exercise 10.32.** You must group 100 million text embeddings with 768 numbers each into about 100,000 clusters. What are the bottlenecks?

*Solution.* *Memory.* In 32-bit floats the data need $10^8\cdot768\cdot4$ bytes, about 307 GB. Projecting to 64 dimensions with PCA reduces this to about 26 GB. Check on a sample that the nearest neighbours stay mostly the same.

*Time.* One round of Lloyd's algorithm costs $N\cdot K\cdot d=10^8\cdot10^5\cdot64=6.4\cdot10^{14}$ multiplications. Use two levels instead. First make 316 large clusters, then split each into about 316, which gives about 100,000 in total. Each point is compared with $316+316$ centroids, which costs $4\cdot10^{12}$ per round, about 158 times less. Alternatively, find the nearest centroid with an approximate index (Chapter 82).

*Quality.* Train the centroids on a sample, for example 10 million points, or 100 per cluster. Normalise the vectors if similarity means the cosine. Remove exact duplicates first, because thousands of copies take centroids for themselves. Two-level clusters are slightly worse near the borders of the large clusters. Measure the cost on held-out points against a flat run on a small part of the data, and read random samples from random clusters.

The next block recomputes the numbers used in the small examples of this chapter.

```python
import math
import numpy as np

def g10_check_examples():
    def near(value, printed, tol=0.006):
        assert abs(value - printed) <= tol, (value, printed)
    sse = lambda *p: sum((v - np.mean(p)) ** 2 for v in p)
    cost = lambda pts, cs: sum(min((p - c) ** 2 for c in cs) for p in pts)
    # K-means: the run by hand, the mean, seeding.
    pts = [1, 2, 4, 8, 9, 12]
    assert cost(pts, [1, 2]) == 189 and cost(pts, [1, 7]) == 40
    near(np.mean(pts[1:]), 7); near(sse(1, 2, 4), 4.667, .001); near(sse(8, 9, 12), 8.667, .001)
    near(cost(pts, [7 / 3, 29 / 3]), 13.333, .001)
    assert sse(0, 1, 8) == 38 and cost([0, 1, 8], [1]) == 50
    six = [0, 2, 10, 12, 20, 22]
    assert cost(six, [1, 11, 21]) == 6 and cost(six, [0, 2, 16]) == 104
    d2 = [v * v for v in six]
    assert sum(d2) == 1132 and d2[4] + d2[5] == 884; near(884 / 1132, .781, .001)
    five = np.array([0, 1, 2, 3, 100])
    near(five.mean(), 21.2); assert five[np.abs(five[:, None] - five).sum(1).argmin()] == 2
    # Scores.
    near((2 / 3 + 1) / 6, .278, .001); near(3 * 2.4 ** 2 + 2 * 3.6 ** 2, 43.2); near(43.2 / (4 / 3), 32.4)
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, rand_score, mutual_info_score
    a, b = [0, 0, 0, 1, 1, 1], [1, 1, 2, 2, 2, 2]
    near(rand_score(a, b), .667, .001); near(adjusted_rand_score(a, b), .324, .001)
    near(mutual_info_score(a, b), .318, .001); near(normalized_mutual_info_score(a, b), .479, .001)
    # Mixtures: the hand-made EM step and the information criteria.
    near(.25 * .6 / (.25 * .6 + .75 * .2), .5, 1e-9)
    x = np.array([0., 1, 4, 5]); ratio = np.exp((6 * x - 15) / 8); r2 = ratio / (1 + ratio)
    assert np.allclose(ratio, [.153, .325, 3.080, 6.521], atol=.001)
    assert np.allclose(r2, [.133, .245, .755, .867], atol=.001)
    m2 = r2 @ x / r2.sum(); v2 = r2 @ (x - m2) ** 2 / r2.sum()
    near(m2, 3.800, .001); near(v2, 2.560, .001)
    pdf = lambda x, m, v: np.exp(-(x - m) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v)
    near(np.log(.5 * pdf(x, 1, 4) + .5 * pdf(x, 4, 4)).sum(), -8.623, .001)
    near(np.log(.5 * pdf(x, 5 - m2, v2) + .5 * pdf(x, m2, v2)).sum(), -8.360, .001)
    near(math.log(200), 5.298, .001)
    for fit, p, aic, bic in ((-520, 5, 1050, 1066.5), (-470, 11, 962, 998.3), (-466, 17, 966, 1022.1)):
        assert -2 * fit + 2 * p == aic; near(-2 * fit + p * math.log(200), bic, .06)
    # PCA: the four points, the probabilistic version and the kernel version.
    P = np.array([[5., 5], [4, 6], [2, 2], [1, 3]]); Xc = P - P.mean(0); S = Xc.T @ Xc / 4
    assert np.allclose(np.linalg.eigvalsh(S), [.5, 4.5])
    u = np.array([1, 1]) / math.sqrt(2); back = P.mean(0) + np.outer(Xc @ u, u)
    assert np.allclose(back[0], [4.5, 5.5]) and np.allclose(((P - back) ** 2).sum(1), .5)
    w = np.full(2, math.sqrt(2)); z = w @ Xc[0] / (w @ w + .5)
    near(z, .943, .001); near(z * w[0], 1.333, .001); near(4 / 4.5, .889, .001)
    H = np.eye(3) - 1 / 3; t = np.array([-1., 0, 1]); K = np.outer(t, t) ** 2
    near(np.linalg.eigvalsh(H @ K @ H)[-1], 2 / 3, 1e-9)
    # Hierarchical clustering and mutual reachability.
    left, right = [0, 2], [5, 9]
    gaps = [abs(p - q) for p in left for q in right]
    assert (min(gaps), max(gaps), np.mean(gaps)) == (3, 9, 6)
    assert sse(0, 2, 5, 9) == 46 and sse(0, 2, 5, 9) - sse(0, 2) - sse(5, 9) == 36
    line = np.array([0, .2, .4, .75, 2]); D = np.abs(line[:, None] - line)
    core = np.sort(D, 1)[:, 2]
    assert np.allclose(core, [.4, .2, .35, .55, 1.6]); near(max(core[3], core[4], D[3, 4]), 1.6)
    # Graphs.
    chain = np.array([[1, -1, 0, 0], [-1, 1.1, -.1, 0], [0, -.1, 1.1, -1], [0, 0, -1, 1]])
    values, vectors = np.linalg.eigh(chain)
    near(values[1], .095, .0005); near(vectors[1, 1] / vectors[0, 1], .905, .0005)
    near(2 * (3 / 7 - .25), .357, .001)
    W = np.zeros((6, 6))
    for i, j in ((0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5), (2, 3)): W[i, j] = W[j, i] = 1
    deg = W.sum(1); lam = np.linalg.eigvalsh(np.eye(6) - W / np.sqrt(np.outer(deg, deg)))[1]
    near(lam, .205, .0005); near(lam / 2, .102, .0005); near(math.sqrt(2 * lam), .640, .0005)
    near(1 / 7, .143, .0005); near(2 / 7, .286, .0005)
    # Isolation Forest, LOF, support, precision.
    c = lambda n: 2 * sum(1 / i for i in range(1, n)) - 2 * (n - 1) / n
    near(c(4), 2.167, .001); near(2 ** (-1.211 / c(4)), .68); near(2 ** (-2.889 / c(4)), .40)
    def depth(target, points):              # expected path length in a full random tree
        if len(points) == 1: return 0
        total = points[-1] - points[0]
        return 1 + sum((hi - lo) / total * depth(target, points[:i + 1] if target <= lo else points[i + 1:])
                       for i, (lo, hi) in enumerate(zip(points, points[1:])))
    near(depth(10, [0, 1, 2, 10]), 1.211, .001); near(depth(1, [0, 1, 2, 10]), 2.889, .001)
    from sklearn.neighbors import LocalOutlierFactor
    lof = LocalOutlierFactor(n_neighbors=2).fit(np.array([[0.], [1], [2], [6]]))
    assert np.allclose(-lof.negative_outlier_factor_, [.875, 1.333, .875, 2.625], atol=.001)
    odd = np.array([1, 2, 3, 4, 100]); near(odd.std(), 39.0, .06); near(78 / odd.std(), 2.0, .01)
    assert np.median(odd) == 3 and np.median(abs(odd - 3)) == 1
    near(90 / 5085, .018, .001); near(math.exp(-.5), .607, .001)
    # Pictures, maps and densities.
    near(2 ** 1.5, 2.83); near(math.sqrt(math.log(100)), 2.15); near(math.sqrt(99), 9.95)
    near(.5 * math.exp(-.5) * 6, 1.820, .001); near(10 - .5 * math.exp(-.5) * 4, 8.787, .001)
    k_jl = 2 * math.log(1e8 / .01) / (.2 ** 2 / 2 - .2 ** 3 / 3); near(math.ceil(k_jl), 2657)
    near(np.mean(pdf(np.array([0., 1, 3]), 1, 1)), .232, .001)
    near(2 ** (5 / 4), 2.4, .03); near(2 ** (14 / 4), 11.3, .02)
    near((20 / 40) / (25 / 100), 2)
    # Theory: seeding, random matrices, projections, trace.
    seeds = [cost([1, 2, 6], [s]) for s in (1, 2, 6)]
    assert seeds == [26, 17, 41] and np.mean(seeds) == 28 == 2 * sse(1, 2, 6)
    near(8 * (math.log(25) + 2), 41.8, .06)
    near(3 * (1 + .25 / 2), 3.375); overlap = (1 - .25 / 4) / (1 + .25 / 2); near(overlap, .833, .001)
    near(math.degrees(math.acos(math.sqrt(overlap))), 24.1, .06)
    near((1 + math.sqrt(.5)) ** 2, 2.914, .001); near((1 - math.sqrt(.5)) ** 2, .086, .001)
    jl = lambda n, e: 4 * math.log(n) / (e ** 2 / 2 - e ** 3 / 3)
    assert math.ceil(jl(200, .25)) == 814; near(jl(1e6, .1), 11842, 1)
    near(math.sqrt(1 + 10 / 4), 1.87)
    A = np.array([[2, 1], [1, 3]]); quad = [np.array(z) @ A @ np.array(z) for z in ((1, 1), (1, -1))]
    assert quad == [7, 3] and np.var(quad) == 4 and 2 * (A ** 2).sum() == 30
    assert 8 ** 3 + 3 * 64 * 8 == 2048 and 64 ** 3 == 262144
    near(4 * (.3 - .1) * .5 * 2, .8)
    near(math.exp(4) / (1 + math.exp(4)), .982, .001)
    # Practice.
    r = np.array([1, .5, 0]); x = np.array([0, 2, 10]); m = r @ x / r.sum()
    near(m, .667, .001); near(r @ (x - m) ** 2 / r.sum(), .889, .001)
    assert [3 + 40 + extra for extra in (4 * 55, 40, 4)] == [263, 83, 47]
    near((4 - 2.08) ** 2 + (2 - 3.44) ** 2, 5.76)
    lik = np.array([[.6 ** h * .4 ** (10 - h), .5 ** 10] for h in (9, 2)]); g = lik / lik.sum(1, keepdims=True)
    near(g[0, 0], .805, .001); near(g[1, 0], .195, .001)
    p = np.array([9, 2]) @ g / (10 * g.sum(0)); near(p[0], .764, .001); near(p[1], .336, .001)
    copy = np.array([[1., 1, 0], [1, 1, 0], [0, 0, 1]])
    assert np.allclose(np.linalg.eigvalsh(copy), [0, 1, 2])
    assert 2000 * 24 * 6 == 288000
    near(1e8 * 768 * 4 / 1e9, 307.2); near(1e8 * 64 * 4 / 1e9, 25.6)
    near(1e8 * 1e5 * 64 / 6.4e14, 1); near(1e8 * 632 * 64 / 1e12, 4.04); near(1e5 / 632, 158, .5)
    print("small examples of Chapter 10 checked")

g10_check_examples()
```

## Fundamentals and follow-up

### Centroid updates

**Fundamentals.** The points 1, 2 and 6 belong to one cluster. Which centre minimises the sum of their squared distances?

**Follow-up.** Let $x_1,\ldots,x_n$ be real numbers with positive weights $w_1,\ldots,w_n$. Prove that the weighted mean minimises $\sum_{i=1}^nw_i(x_i-c)^2$ over the centre $c$.

### Worked solutions

**Fundamentals.** The centre is the mean, $(1+2+6)/3=3$. The deviations are $-2$, $-1$ and $3$, and they sum to zero. The cost is $4+1+9=14$. A centre at 2 would cost $1+0+16=17$.

**Follow-up.** Let $\mu=\sum_iw_ix_i/\sum_iw_i$ and write $x_i-c=(x_i-\mu)+(\mu-c)$. Expand the square and sum with the weights. The mixed term is $2(\mu-c)\sum_iw_i(x_i-\mu)$. The sum is $\sum_iw_ix_i-\mu\sum_iw_i=0$ by the definition of $\mu$. What remains is

```math
\sum_iw_i(x_i-\mu)^2+(\mu-c)^2\sum_iw_i .
```

Only the second term depends on $c$. It is never negative, and it is zero exactly at $c=\mu$. The same fact gives the M-step for the means of a mixture, with the responsibilities as weights.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Self-organizing maps: Kohonen, "Self-organized formation of topologically correct feature maps" (Biological Cybernetics 1982) and *Self-Organizing Maps* (3rd edition, Springer 2001); Ritter and Schulten, "On the stationary state of Kohonen's self-organizing sensory mapping" (Biological Cybernetics 1986) for the magnification exponent; Erwin, Obermayer and Schulten, "Self-organizing maps: ordering, convergence properties and energy functions" (Biological Cybernetics 1992); Heskes, "Energy functions for self-organizing maps" (in *Kohonen Maps*, Elsevier 1999); Martinetz and Schulten, "A 'neural-gas' network learns topologies" (1991); Bishop, Svensén and Williams, "GTM: the generative topographic mapping" (Neural Computation 1998).

The CS229 notes on k-means ([S07](source:S07)), mixtures of Gaussians and EM ([S08](source:S08), [S09](source:S09)), factor analysis ([S10](source:S10)), PCA ([S11](source:S11)), and ICA ([S12](source:S12)), and MIT 6.867 lectures 15 to 18 on mixtures, EM, clustering, and spectral clustering ([M15](source:M15), [M16](source:M16), [M17](source:M17), [M18](source:M18)) cover this chapter in course form. The MIT 18.409 chapter on Gaussian mixture models ([B20](source:B20)) treats provable learning of mixtures, and the MIT 18.650 slides ([B16](source:B16)) include PCA. Von Luxburg, "A tutorial on spectral clustering" (Statistics and Computing, 2007), and Wattenberg, Viégas, and Johnson, "How to use t-SNE effectively" (Distill, 2016), are recommended reading. Dempster, Laird, and Rubin (1977) introduced EM; Neal and Hinton (1998) gave the free-energy view used here.
