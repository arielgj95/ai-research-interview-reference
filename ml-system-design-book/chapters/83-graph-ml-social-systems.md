# Graph machine learning and social systems

A social app wants to suggest people you might know. Two accounts can be close in the graph because they share several friends, or because they both follow a celebrity. Those signals can lead to very different recommendations. Before counting neighbours, decide what an edge represents, when it became known, and who should appear in the candidate list.

A graph also changes the load on the system. One lookup can read a few adjacent accounts or millions of edges. We'll follow those reads through candidate generation and ranking, then look at what happens when the same graph is used to train and evaluate a model.

## Graph semantics come first

Before choosing a model, define the graph. What are the **node types** (users, items, groups, devices) and **edge types** (friendship, follow, like, purchase, shared device)? Are edges **directed** (follows) or **undirected** (friendships)? Are they **weighted** (interaction counts) and **timestamped**? Is the graph **homogeneous** (one node and edge type) or **heterogeneous** (many), and is it **bipartite** (users and items)? How fast does it change, and which edges are created by the system itself (a friendship formed because the system recommended it)? These choices determine the algorithms and the leakage risks. Two structural facts matter almost everywhere. **Degree distributions are heavy-tailed**: most users have a few hundred connections, a few have millions, and algorithms whose cost scales with degree products explode on high-degree nodes. **Homophily and triadic closure**: connected nodes tend to be similar, and two nodes with a common neighbour tend to become connected, which is why mutual-friend counts predict friendships so well.

The main problems are **link prediction** (which edges will form: friend and follow suggestions, product co-purchase, knowledge-graph completion), **node classification** (fraud, bot, spam, topic, demographic inference, the last of which raises privacy concerns), **graph-based recommendation** (items for users through the bipartite engagement graph), **community detection** (groups, rings), and **edge or graph-level prediction** (whether a transaction between two accounts is fraudulent; molecular properties).

## Candidate generation on graphs

Link prediction at social scale has the same funnel as recommendation (Chapter 78): generate a few thousand candidates per user cheaply, rank them with a richer model, compose the final list.

**Neighbourhood heuristics.** For a user $u$, the friends of friends are natural candidates. Their scores can use the number of **common neighbours** $|N(u)\cap N(v)|$, the **Jaccard** coefficient $|N(u)\cap N(v)|/|N(u)\cup N(v)|$, or **Adamic–Adar**, which weights each common neighbour by the inverse logarithm of its degree,

```math
\text{AA}(u,v)=\sum_{w\in N(u)\cap N(v)}\frac{1}{\log|N(w)|},
```

because a mutual friend with few friends is stronger evidence of a real-world connection than a mutual friend who knows everyone. These heuristics are strong baselines. The laboratory compares them on a synthetic social graph; because its degrees are not heavy-tailed, the three perform almost identically there, and Adamic–Adar's advantage, which comes from discounting hubs, appears only on graphs with high-degree nodes, as real social graphs have.

**The cost of friends of friends.** With average degree $\bar k$, a user has about $\bar k^2$ friend-of-friend paths: 90,000 for $\bar k=300$, and far more for users connected to high-degree nodes, since the number of two-hop paths through a node grows with its degree. Enumerating all of them for two billion users daily is expensive, so systems cap the fan-out per intermediate node (sample at most a few hundred of each friend's friends, preferring recent or strong ties), skip or down-weight very high-degree intermediates (celebrities connect everyone), and precompute candidates offline in batch with incremental updates when new edges form.

**Random walks.** A random walk with restart from $u$ (personalized PageRank) visits nodes in proportion to their proximity to $u$ through many paths, capturing multi-hop structure that two-hop counts miss. Monte Carlo simulation of a few thousand short walks per user, run in batch or online on an in-memory graph (as in Pinterest's Pixie), produces candidates for both people and items on bipartite graphs. Walks are biased to prefer fresh edges or certain edge types.

**Graph embeddings.** Node embeddings learned so that nearby nodes have similar vectors (DeepWalk and node2vec from random-walk co-occurrence; graph neural networks such as GraphSAGE and PinSage from neighbourhood aggregation) allow candidates to be retrieved by approximate nearest-neighbour search (Chapter 82), which captures similarity beyond direct paths, for example users with similar tastes who share no friends. Embeddings and neighbourhood heuristics are complementary sources.

**Other sources.** Social products also use contact-book uploads (people whose phone numbers or emails the user has), shared affiliations (schools, workplaces, groups, events), geographic co-location, and interaction signals (users who have messaged or tagged each other). Several of these raise privacy questions discussed below.

### The cost of two-hop candidates on a heavy-tailed graph, derived

The average-degree arithmetic above understates the cost, because degrees are heavy-tailed and two-hop paths concentrate on hubs. Each intermediate node $w$ with degree $d_w$ lies on $d_w(d_w-1)$ ordered two-hop paths, so the total number of two-hop paths is $\sum_wd_w(d_w-1)$ and the average per user is about $N^{-1}\sum_wd_w^2$, a second moment rather than the square of the mean. Equivalently, the friend reached by following a random edge has mean degree $\mathbb E[d^2]/\mathbb E[d]$, larger than the mean degree $\mathbb E[d]$ whenever degrees vary (the friendship paradox, Feld 1991), so "a user's friends' friends" are dominated by the friends of a few very popular friends. For a power-law degree distribution with exponent below three the second moment grows with the size of the graph, and so does the cost.

What makes capping intermediates cheap in quality is the way links actually form. If new links arise by triadic closure, a user meeting someone through a mutual friend $w$ who introduces one of their $d_w$ friends at random, then each two-hop path through $w$ produces a link with probability proportional to $1/d_w$. The evidence a hub provides about any particular candidate is then tiny, which is the logic behind Adamic–Adar's $1/\log d_w$ weighting and, more sharply, behind the **resource-allocation** index $\sum_{w}1/d_w$. The laboratory builds a 20,000-node Chung–Lu graph with mean degree 15.0 and maximum 2,117; a random friend has mean degree 224.8, and the graph averages 3,347 two-hop paths per user (4,092 for the sampled users). Future links form by the triadic process above. Ranking two-hop candidates by Adamic–Adar recovers 38.3% of each user's future links in its top 50; resource-allocation weights recover 44.2%. Capping each intermediate at 200, 50 and 10 randomly sampled neighbours cuts the paths enumerated per user to 1,348, 573 and 179 while recall is 0.413, 0.433 and 0.358: a moderate cap costs nothing, and here even helps, because it removes the hub-heavy noise that Adamic–Adar's weights under-penalize; only a very aggressive cap loses recall. Which weighting is right depends on how links form on the platform, which can be estimated from logged link formation and should be checked before copying a heuristic.

```python
import numpy as np
from collections import defaultdict
# Two-hop candidate generation on a heavy-tailed graph. A Chung-Lu graph with power-law expected degrees;
# future edges form by triadic closure: a random user u, a random friend w of u, a random friend v of w.
# For 300 users: two-hop paths enumerated, and recall@50 of their future edges ranked by Adamic-Adar,
# with and without a cap on how many neighbours of each intermediate are expanded, and with resource-
# allocation weights 1/d_w (RA) in place of Adamic-Adar's 1/log d_w (AA).
th_rng = np.random.default_rng(8301)
th_N = 20_000
wdeg = (th_rng.pareto(1.3, th_N) + 1) * 4.0
wdeg = np.minimum(wdeg, 3_000)
m = int(wdeg.sum() / 2)
a = th_rng.choice(th_N, m, p=wdeg / wdeg.sum()); b = th_rng.choice(th_N, m, p=wdeg / wdeg.sum())
adj = defaultdict(set)
for u, v in zip(a, b):
    if u != v: adj[u].add(v); adj[v].add(u)
deg = np.array([len(adj[i]) for i in range(th_N)])
nbrs = {u: np.fromiter(adj[u], int) for u in adj}
print(f"mean degree {deg.mean():.1f}, max {deg.max()}; mean degree of a random friend {np.sum(deg**2) / np.sum(deg):.1f} "
      f"(friendship paradox E[d^2]/E[d]); two-hop paths per user sum_w d_w(d_w-1)/N = {np.sum(deg * (deg - 1)) / th_N:,.0f}")
users = th_rng.choice(np.flatnonzero(deg >= 3), 300, replace=False)
future = defaultdict(set)
for u in users:
    for _ in range(20):
        w = th_rng.choice(nbrs[u]); v = th_rng.choice(nbrs[w])
        if v != u and v not in adj[u]: future[u].add(v)
for cap, weight in [(None, 'AA'), (None, 'RA'), (200, 'AA'), (50, 'AA'), (10, 'AA')]:
    paths = 0; rec = []
    for u in users:
        score = defaultdict(float)
        for w in nbrs[u]:
            nw = nbrs[w] if cap is None or len(nbrs[w]) <= cap else th_rng.choice(nbrs[w], cap, replace=False)
            paths += len(nw)
            for v in nw:
                if v != u and v not in adj[u]: score[v] += 1 / np.log(max(deg[w], 2)) if weight == 'AA' else 1 / deg[w]
        top = sorted(score, key=score.get, reverse=True)[:50]
        if future[u]: rec.append(len(future[u] & set(top)) / len(future[u]))
    print(f"cap {str(cap):>4s}, {weight}: paths enumerated per user {paths / len(users):9,.0f}; recall@50 of future edges {np.mean(rec):.3f}")
```

### How many random walks personalized PageRank needs

Monte Carlo personalized PageRank has a simple error model. A walk from $u$ that stops with probability $\alpha$ at each step ends at node $v$ with probability exactly $\pi_u(v)$, the personalized PageRank score, so the share of $R$ independent walks ending at $v$ is a binomial proportion with relative standard error

```math
\frac{\mathrm{sd}(\hat\pi_u(v))}{\pi_u(v)}=\sqrt{\frac{1-\pi_u(v)}{R\thinspace\pi_u(v)}}\approx\frac{1}{\sqrt{R\thinspace\pi_u(v)}}.
```

Estimating a score of size $\pi$ to relative error $\epsilon$ therefore needs about $1/(\epsilon^2\pi)$ walks, which is cheap for the few nodes with large scores and hopeless for the many with tiny ones. Ranking needs less than accurate scores but suffers near ties: to order two candidates whose scores differ by $\Delta$ with confidence, $R$ must be of order $\pi/\Delta^2$, so the boundary of a top-$`k`$ list, where gaps are small, is always noisy. Fogaras et al. (2005) introduced the walk-sampling estimator; bidirectional estimators (Lofgren et al., 2015) combine short walks from the source with a local "reverse push" from the target, reducing the cost of estimating a single small score from order $1/\pi$ to about $1/\sqrt\pi$ for a target of typical degree, which matters when scoring given pairs rather than generating candidates.

On the graph above, with $\alpha=0.15$ and 20 sampled users, the laboratory compares walk estimates with power iteration. With 100 walks the mean relative error of the top-10 scores is 0.854 (binomial prediction 0.770) and only 42% of the estimated top 10 are in the true top 10; with 1,000 walks the error is 0.234 (prediction 0.244) and the overlap 77.5%; with 10,000 walks the error is 0.075 (prediction 0.077) and the overlap 86.5%, still not complete because the 10th and 11th scores are close. For candidate generation an overlap of this kind is acceptable, since a ranker re-scores the candidates; the walk budget should be set by the recall of later-accepted links, not by score accuracy, and walks for many users are batched over a shared in-memory graph as in Pixie.

```python
import numpy as np
import scipy.sparse as sp
# Monte Carlo personalized PageRank on the graph above. A walk from u stops with probability 0.15 at each
# step; the share of R walks ending at v estimates pi_u(v), a binomial proportion with relative standard
# error sqrt((1 - pi) / (R pi)). Compared with power iteration.
pp_rng = np.random.default_rng(8302)
pp_alpha = 0.15
rows = np.repeat(np.arange(th_N), deg); cols = np.concatenate([nbrs.get(i, np.array([], int)) for i in range(th_N)])
T = sp.csr_matrix((1.0 / deg[rows], (rows, cols)), shape=(th_N, th_N))      # row-stochastic (deg > 0 rows)
def pp_exact(u, iters=60):
    e = np.zeros(th_N); e[u] = 1; x = e.copy()
    for _ in range(iters): x = pp_alpha * e + (1 - pp_alpha) * (T.T @ x)
    return x
def pp_mc(u, R):
    end = np.empty(R, int)
    for r in range(R):
        v = u
        while pp_rng.random() > pp_alpha: v = nbrs[v][pp_rng.integers(len(nbrs[v]))]
        end[r] = v
    return np.bincount(end, minlength=th_N) / R
pp_users = pp_rng.choice(np.flatnonzero(deg >= 5), 20, replace=False)
exact = {u: pp_exact(u) for u in pp_users}
for R in [100, 1_000, 10_000]:
    prec, rel, pred = [], [], []
    for u in pp_users:
        x = exact[u].copy(); x[u] = 0; est = pp_mc(u, R); est[u] = 0
        top = np.argsort(-x)[:10]; top_est = np.argsort(-est)[:10]
        prec.append(np.isin(top_est, top).mean())
        rel.append(np.mean(np.abs(est[top] - x[top]) / x[top]))
        pred.append(np.mean(np.sqrt((1 - x[top]) / (R * x[top])) * np.sqrt(2 / np.pi)))   # mean |error| of a normal
    print(f"R={R:6d} walks: precision of estimated top 10 {np.mean(prec):.3f}; mean relative error of top-10 scores "
          f"{np.mean(rel):.3f} (binomial prediction {np.mean(pred):.3f})")
```

## Ranking social recommendations

The ranker predicts the outcome that matters. For friend suggestions, sending a request is the proxy, but the request must be **accepted**, and the friendship should be **meaningful** (the two users later interact); sending requests to strangers who ignore or reject them is a negative outcome for both. The objective is therefore something like $P(\text{request})\times P(\text{accept}\mid\text{request})\times\text{value of the connection}$, minus the cost of unwanted requests. Recommendations are **two-sided**: the recipient's experience matters, so the system must avoid flooding popular users with requests and protect users who do not want to be found.

Features combine graph structure (mutual friends, Adamic–Adar, personalized PageRank score, number of shared groups and affiliations, the strength of the ties through which they are connected), profile similarity (location, age band, language, school), interaction history (profile views, messages, tags, co-appearance in photos where permitted), the candidate's popularity and acceptance rate, and recency of the connecting edges (a friend who just joined a new company brings new candidates). Graph neural network embeddings of both users enter as features. Training data comes from logged impressions of suggestions with outcomes, with the usual position and exposure biases (Chapter 72) and the special bias that friendships formed through suggestions make the graph itself depend on the recommender.

**Privacy.** Friend suggestions can reveal information users did not intend to share: suggesting a therapist's other patients to each other, or revealing a contact-book link to someone who never uploaded contacts. Systems restrict sensitive signals (health-related locations, certain contact sources), give users control over discoverability, and avoid explanations that expose private connections.

## Graph neural networks at scale

A graph neural network computes a node's representation by repeatedly aggregating the representations of its neighbours (Chapter 49). After $L$ layers, a node's embedding depends on its $L$-hop neighbourhood, which for heavy-tailed graphs can include millions of nodes, the **neighbourhood explosion** problem. Large-scale training therefore uses **sampling**: GraphSAGE samples a fixed number of neighbours per node per layer (say 25 and 10 for two layers), bounding the computation per node; PinSage samples important neighbours by random-walk visit counts and aggregates with importance weights; Cluster-GCN partitions the graph into clusters and trains on subgraphs; GraphSAINT samples subgraphs with normalization for unbiasedness.

**Training infrastructure** must handle graphs that do not fit on one machine. The graph is partitioned across machines (with partitioning that keeps neighbourhoods together reduces communication, though power-law graphs resist balanced partitioning); node features live in a distributed feature store; sampling workers construct mini-batches of computation graphs on CPUs and feed accelerators; and the embedding tables of node IDs, if used, are sharded as in recommendation training (Chapter 75).

**Inference** is usually **offline**: embeddings for all nodes are computed in batch, layer by layer over the full graph (each layer computed for every node from the previous layer's outputs, which avoids recomputing shared neighbourhoods), and stored for retrieval and as features. Online inference for a single node at request time would need its sampled neighbourhood fetched within the latency budget, which is possible for one or two layers with small samples and is used when freshness matters (a new account's first connections). The cost of offline inference is staleness: a node's embedding reflects the graph as of the last batch. **Inductive** models (which compute embeddings from features and neighbourhoods rather than learning a free vector per node) can embed new nodes without retraining, which is essential for growing graphs.

### Sample a message average without changing its target

A graph layer averages the messages from a node's four neighbours. Three neighbours send 2, 4 and 6. A fourth, a community hub, sends 20. The full message average is $(2+4+6+20)/4=8$. We keep the hub every time and sample one of the other three neighbours uniformly to save reads. If we simply average the two observed messages, the expected result is $(20+(2+4+6)/3)/2=12$. The hub now gets half the weight instead of a quarter.

To estimate the full sum, weight each message by the reciprocal of its inclusion probability. The hub's probability is 1, so it contributes 20. Each other neighbour appears with probability $1/3$, so whichever appears contributes three times its original message. Over repeated samples the expected contribution of the neighbour with value 2 is $(1/3)(3\cdot2)=2$. The same calculation recovers 4 and 6 for the others. Divide the estimated sum by the known full degree, 4. The possible estimates are 6.5, 8 and 9.5, which average to 8. This recovers the mean before a nonlinear activation. Applying the activation to each estimate can still change its expected value.

```python
from fractions import Fraction

possible = [Fraction(20 + 3 * sampled, 4) for sampled in (2, 4, 6)]
assert sum(possible) / len(possible) == 8
assert sum(Fraction(20 + sampled, 2) for sampled in (2, 4, 6)) / 3 == 12
```

If the hub is present in every sampled neighbourhood, caching or replicating its features can remove repeated cross-machine reads. That changes where the message is fetched. It does not change how much the message should count.

## Storage, serving, and hot nodes

Online graph queries (a user's friends, two-hop neighbourhoods for candidate generation, neighbourhoods for GNN inference) are served from adjacency lists stored in a partitioned key–value store or a specialized graph service (such as Facebook's TAO, a cache-backed graph store optimized for reads of associations), keyed by node and sorted by time. **High-degree nodes** create hot keys and huge adjacency lists: a celebrity's follower list is too large to read on a request path, so systems store follower lists for high-degree nodes in paginated or sampled form, cache them, and design algorithms that never enumerate them (fan-out on read, Chapter 71). **Graph updates** arrive as streams of edge additions and deletions, applied to the online store within seconds and to the offline snapshot used for training and batch inference on a schedule. Deletions (unfriending, blocking, account deletion) must take effect immediately in serving, including suppressing blocked users from suggestions.

## Dynamic graphs and leakage

Graphs evolve, and evaluation must respect time. A common mistake in link prediction is to remove random edges from the current graph as test positives and train on the rest: the remaining graph contains edges formed after the test edges, and structural features such as common neighbours computed on it encode information that was not available when the test edges formed. A **temporal split**, training on the graph as of time $t$ and predicting edges formed after $t$, matches deployment. Features must be computed on the graph snapshot as of each example's time, which requires storing edge timestamps and, for deletions, validity intervals. Graphs also create **label leakage through neighbours**: in node classification, a node's neighbours' labels (for example, fraud labels of accounts sharing a device) are powerful features, and must be restricted to labels known before the prediction time (Chapter 81). **Temporal graph networks** model the graph as a stream of timestamped events, maintaining a memory per node updated by each event, which suits interaction graphs where the timing of edges carries information.

### Practice with graph edges that change over time

A link predictor scores user pairs at midnight on Monday and predicts which pairs will connect by the end of Sunday. A friendship formed on Wednesday can supply a positive label, even though the Monday model could only see the Monday graph. Using the Wednesday edge to compute common neighbors for Monday leaks the future. Build both training and evaluation features from the snapshot available at scoring time, and wait until the label window closes before treating a pair as a negative. Report a separate cold-start result for users with no graph history at scoring time. Decide which non-graph features are available for them and compare with a baseline using just those features.

For the graph expansion stage, suppose one vertex has 10,000 neighbors and another has 10. A uniform sample of at most 20 neighbors touches 20 for the first vertex and all 10 for the second. Averaging the uniformly selected messages without replacement is unbiased for the mean over each fixed neighbor set. Estimating the sum instead requires multiplying that sample mean by the full degree. A nonlinear layer after the mean need not have an unbiased output. Report per-shard requests and busiest-shard load separately from the total number of sampled edges. Concentrating the sampled neighbors on one partition can make the service slow even if its total work is small.

## Adversarial graphs

Graphs are attacked. **Fake accounts** (Sybils) form edges with each other and with real users to appear legitimate, then spam, scam or manipulate. Because real users rarely accept requests from fakes, the cut between the fake region and the honest region tends to be sparse, which trust-propagation methods exploit: **SybilRank** runs a short random walk (trust propagation) from known honest seeds and ranks nodes by their landing probability normalized by degree; fakes, connected to the honest region through few edges, receive little trust. Machine-learned classifiers with graph features (the acceptance rate of an account's requests, the clustering of its connections, how quickly it forms edges) complement them. **Request spam** is limited by rate limits and by the model's prediction of acceptance; low acceptance rates are a signal in themselves. Recommendation systems must not amplify fakes: suggestions of accounts with low trust scores should be suppressed.

### Why trust propagation separates Sybils, and when it stops working

SybilRank (Cao et al., 2012) rests on two structural assumptions. Honest users form a **fast-mixing** region: a short random walk from honest seeds spreads its probability over the honest region in about $\log n$ steps. And Sybils, however densely they link to each other, can create only a limited number $g$ of **attack edges** to honest users, because each requires an honest user to accept a stranger. Trust starts on known-honest seeds and is propagated for $O(\log n)$ power-iteration steps, which is long enough to spread over the honest region and too short to reach the stationary distribution, where trust would be proportional to degree everywhere, Sybils included. In each step the trust that crosses into the Sybil region is at most the trust on the honest endpoints of the attack edges, so the total leaked trust grows with $g$ and the number of steps, not with the number of Sybils; ranking by trust divided by degree (so that high-degree honest users are not favoured) then places Sybils low. Cao et al. show that the number of Sybils ranked above honest users is $O(g\log n)$ under these assumptions. The failure conditions are equally clear: when attack edges become cheap (bought, or obtained by compromising real accounts), and when the honest region is not fast-mixing (many small, weakly connected communities, so trust from a few seeds does not reach all of them and isolated honest users look like Sybils), which is why seeds are spread across communities and trust ranking is one feature among behavioural ones rather than a verdict.

The laboratory builds an honest region of 3,000 accounts in ten communities and a dense Sybil region of 600 accounts, propagates trust from 30 seeds for 12 steps, and ranks by degree-normalized trust. With 10 or 100 attack edges the ranking separates the regions perfectly (AUC 1.000) and 0.3% or 2.8% of the trust reaches the Sybils; with 1,000 attack edges (1.67 per Sybil) the AUC is 0.925 and 16.5% of the trust leaks; with 5,000 (8.33 per Sybil) the AUC is 0.518, no better than chance, and the leaked share, 26.3%, approaches the Sybil region's share of all edges, which is where trust settles once the regions mix. The defence therefore degrades gracefully only while each fake account can obtain few accepted links, which makes limiting and auditing friend-request acceptance from new accounts part of the same design.

```python
import numpy as np
import scipy.sparse as sp
# SybilRank-style trust propagation. Honest region: 3,000 accounts in 10 communities (average degree
# about 12); Sybil region: 600 densely connected fake accounts; g attack edges between the regions.
# Trust starts on 30 known-honest seeds, is propagated for ceil(log2 n) power-iteration steps, and nodes
# are ranked by trust divided by degree. AUC: probability that a random honest node outranks a random Sybil.
sy_rng = np.random.default_rng(8303)
def sy_graph(g):
    Nh, Ns = 3_000, 600; edges = []
    comm = sy_rng.integers(0, 10, Nh)
    for _ in range(Nh * 6):                                    # honest: mostly within communities
        u = sy_rng.integers(Nh)
        v = sy_rng.choice(np.flatnonzero(comm == comm[u])) if sy_rng.random() < 0.9 else sy_rng.integers(Nh)
        edges.append((u, v))
    for _ in range(Ns * 8):                                    # Sybils: dense among themselves
        edges.append((Nh + sy_rng.integers(Ns), Nh + sy_rng.integers(Ns)))
    for _ in range(g):                                         # attack edges: honest users fooled into links
        edges.append((sy_rng.integers(Nh), Nh + sy_rng.integers(Ns)))
    e = np.array([x for x in edges if x[0] != x[1]]); n = Nh + Ns
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    return A, Nh, n
def sy_auc(score, Nh):
    h, s = score[:Nh], score[Nh:]
    r = np.argsort(np.argsort(np.r_[h, s]))                    # ranks (ties broken arbitrarily)
    return (r[:Nh].sum() - Nh * (Nh - 1) / 2) / (Nh * len(s))
for g in [10, 100, 1_000, 5_000]:
    A, Nh, n = sy_graph(g)
    d = np.asarray(A.sum(1)).ravel(); P = sp.diags(1 / d) @ A
    t = np.zeros(n); t[sy_rng.choice(Nh, 30, replace=False)] = 1.0
    for _ in range(int(np.ceil(np.log2(n)))): t = P.T @ t
    print(f"attack edges {g:5d} ({g / 600:.2f} per Sybil): AUC honest vs Sybil {sy_auc(t / d, Nh):.3f}; "
          f"share of trust reaching the Sybil region {t[Nh:].sum() / t.sum():.3f}")
```

## Experiments on networks

Network effects break the independence assumption of A/B tests (Chapter 96). A change to friend suggestions shown to treatment users creates friendships with control users, whose experience then changes; a change that increases content creation in treatment changes what control users see. **Graph cluster randomization** assigns whole clusters of the graph (communities found by a partitioning algorithm) to the same arm, so that most of a user's connections share the user's arm, reducing interference at the cost of fewer independent units and higher variance. **Ego-network** designs and two-sided randomization are alternatives. Effects that accumulate through the network (more friendships lead to more content lead to more engagement) take weeks to appear and need long experiments or holdouts.

### What a network experiment estimates

Interference changes the estimand, not only the variance. Suppose each user's outcome responds to their own treatment $z_i$ and to the share $e_i$ of their friends treated, $y_i=\beta+\tau z_i+\gamma e_i+\varepsilon_i$. The policy question is usually the **total effect** of treating everyone against treating no one, $\tau+\gamma$. Under user-level randomization with half the users treated, treated and control users have, on average, the same share of treated friends, so the difference in means estimates $\tau$, the direct effect alone, and misses the spillover entirely. Under cluster randomization, a treated user's friends are treated in proportion to the share $\rho$ of their friendships inside the cluster (plus half of the rest), so the difference in means estimates about $\tau+\gamma\rho$: the closer the clusters are to closed communities, the closer the estimate is to the total effect. The price is variance, since the effective number of units is the number of clusters and outcomes are correlated within them (Ugander et al., 2013, analyse the exposure probabilities and the design; Chapter 96 treats estimators and variance). In the laboratory, with 5,000 users in 100 communities, 90% of friendships inside communities, $\tau=0.10$ and $\gamma=0.20$, user-level randomization estimates 0.100 and community randomization 0.275, against a total effect of 0.30 and the prediction $0.10+0.20\times0.9=0.28$; the standard deviation across replications is 0.0152 for user-level and 0.0249 for community-level randomization, which carries a community effect in the outcome. A user-level test of a feature whose value comes through friends, such as friend suggestions, therefore understates its effect, and a cluster test trades a smaller bias for a larger variance that sets how many clusters are needed.

```python
import numpy as np
import scipy.sparse as sp
# Network interference. 5,000 users in 100 communities (90% of each user's 20 links inside its community).
# Outcome y_i = 1 + c_k + tau * z_i + gamma * (share of i's friends treated) + noise, where c_k ~ N(0, 0.1^2)
# is a community effect redrawn each replication, with tau = 0.10, gamma = 0.20,
# so the effect of treating everyone versus no one is tau + gamma = 0.30. Difference in means under
# (a) user-level randomization and (b) community-level randomization, over 400 replications.
ni_rng = np.random.default_rng(8304)
ni_N, ni_K = 5_000, 100
comm = np.repeat(np.arange(ni_K), ni_N // ni_K)
src = np.repeat(np.arange(ni_N), 10)
inside = ni_rng.random(len(src)) < 0.9
dst = np.where(inside, comm[src] * (ni_N // ni_K) + ni_rng.integers(0, ni_N // ni_K, len(src)), ni_rng.integers(0, ni_N, len(src)))
keep = src != dst
A = sp.coo_matrix((np.ones(keep.sum()), (src[keep], dst[keep])), shape=(ni_N, ni_N)).tocsr()
A = ((A + A.T) > 0).astype(float); W = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
tau, gamma = 0.10, 0.20
for name in ["user-level", "community-level"]:
    est = []
    for _ in range(400):
        z = (ni_rng.random(ni_N) < 0.5) if name == "user-level" else (ni_rng.random(ni_K) < 0.5)[comm]
        c = 0.1 * ni_rng.standard_normal(ni_K)[comm]
        y = 1 + c + tau * z + gamma * (W @ z) + 0.5 * ni_rng.standard_normal(ni_N)
        est.append(y[z].mean() - y[~z].mean())
    est = np.array(est)
    print(f"{name:16s} randomization: mean estimate {est.mean():.3f} (total effect {tau + gamma:.2f}, direct effect {tau:.2f}); "
          f"standard deviation across replications {est.std():.4f}")
```

## Worked design: people you may know at a large social network

*Framing.* Suggest people a user is likely to know and want to connect with, maximizing accepted requests that lead to meaningful interaction, while protecting recipients from unwanted requests and respecting privacy. Guardrails: request acceptance rate, report and block rates for suggestions, recipient request load, and sensitive-signal exclusions.

*Scale.* Two billion users with an average of 300 friends; a few hundred million suggestion requests per day; the graph changes by hundreds of millions of edges per day.

*Candidate generation.* Daily batch jobs compute, per user, friend-of-friend candidates with capped fan-out per intermediate node and down-weighting of high-degree intermediates, scored by Adamic–Adar; personalized PageRank candidates from Monte Carlo walks; embedding neighbours from a GNN trained on the friendship graph with affiliation and interaction features; affiliation-based candidates (shared schools, workplaces, groups); and contact-book matches where permitted. Candidate lists (a few thousand per user) are stored per user. Incremental updates add candidates when a user forms new edges (new friends bring new two-hop neighbours), so a newly joined user receives suggestions within minutes.

*Ranking.* At request time, a multi-task model scores the stored candidates plus fresh ones, predicting request, acceptance given request, and later interaction, and penalizing predicted rejection and reports. Features include graph proximity measures, tie strengths of connecting paths, affiliations, profile similarity, interaction signals, recipient-side features (acceptance rate, current request load), and embeddings. Re-ranking enforces diversity of sources (not all candidates from one group), excludes blocked and low-trust accounts, applies privacy rules, and limits how often a recipient is suggested.

*Learning and evaluation.* Training on logged suggestion impressions with outcomes; temporal splits for offline evaluation (predicting edges formed after the training cut); online experiments with graph cluster randomization and metrics on both senders and recipients, run for weeks.

*Failures and integrity.* Sybil detection with trust propagation and classifiers removes fakes from candidates; recipient protection caps requests to popular users; a privacy review gates new candidate sources.

## Research state, 2023–2026

Two recent results bear directly on design choices; both are taken from the papers' abstracts (checked 17 November 2026). The **Temporal Graph Benchmark** (Huang et al., 2023) evaluates models on large, time-ordered social, trade, transaction and transportation graphs with realistic protocols and finds that performance varies drastically across data sets and that, for dynamic node property prediction, simple methods often beat dedicated temporal graph models; it supports this chapter's insistence on temporal splits and strong heuristic baselines before graph neural networks. **LiGNN** (Borisyuk et al., 2024) reports LinkedIn's deployed graph neural network framework: temporal architectures with long-term losses, cold start by graph densification, ID embeddings and multi-hop sampling, a sevenfold training speed-up from adaptive neighbour sampling and data layout, and online gains of about 1% in job-application response rate, 2% in ads click-through rate and 0.1% in weekly active users from people recommendation. The size of those gains, real but modest, is typical: graph models add value on top of strong feature-based systems, mainly for cold-start entities and multi-hop signals, and their cost is in training infrastructure and freshness of the embeddings. "Graph foundation models" pretrained across graphs are an active research direction, but at the time of writing there is no comparable published evidence of them replacing task-specific graph models in production.

## Implementation laboratory

The laboratory builds a synthetic social graph with communities and triadic closure, splits edges by time, and compares link-prediction heuristics and personalized PageRank.

```python
import numpy as np, networkx as nx
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(15)

# Build a graph over time: community structure plus triadic closure (friends of friends connect).
n, communities = 3_000, 30
comm = rng.integers(0, communities, n)
G = nx.Graph(); G.add_nodes_from(range(n)); events = []
for step in range(60_000):
    u = int(rng.integers(n))
    if G.degree(u) > 0 and rng.random() < 0.6:                       # triadic closure
        w = int(rng.choice(list(G.neighbors(u))))
        nbrs = list(G.neighbors(w))
        v = int(rng.choice(nbrs)) if nbrs else int(rng.integers(n))
    elif rng.random() < 0.85:                                         # within community
        v = int(rng.choice(np.where(comm == comm[u])[0]))
    else:
        v = int(rng.integers(n))
    if u != v and not G.has_edge(u, v):
        G.add_edge(u, v); events.append((u, v))
split = int(0.8 * len(events))
G_train = nx.Graph(); G_train.add_nodes_from(range(n)); G_train.add_edges_from(events[:split])
future = [(u, v) for u, v in events[split:] if G_train.degree(u) > 0 and G_train.degree(v) > 0]
print(f"edges: {len(events)}, train {split}, future test edges {len(future)}, mean degree {2 * split / n:.1f}")

# Negatives: random non-edges (not in the full final graph).
negatives = []
while len(negatives) < len(future):
    u, v = (int(x) for x in rng.integers(n, size=2))
    if u != v and not G.has_edge(u, v): negatives.append((u, v))
pairs = future + negatives; labels = np.r_[np.ones(len(future)), np.zeros(len(negatives))]

def common(u, v): return len(set(G_train[u]) & set(G_train[v]))
def jaccard(u, v):
    a, b = set(G_train[u]), set(G_train[v]); return len(a & b) / max(len(a | b), 1)
def adamic_adar(u, v):
    return sum(1 / np.log(G_train.degree(w)) for w in set(G_train[u]) & set(G_train[v]) if G_train.degree(w) > 1)
for name, f in [("common neighbours", common), ("Jaccard", jaccard), ("Adamic-Adar", adamic_adar)]:
    print(f"{name:18s} AUC {roc_auc_score(labels, [f(u, v) for u, v in pairs]):.3f}")
```

```python
# Personalized PageRank (random walk with restart) by Monte Carlo, scored for the same pairs,
# compared on recall of future edges among each user's top-50 candidates.
def ppr_scores(source, walks=400, restart=0.3):
    counts = {}
    for _ in range(walks):
        node = source
        while True:
            nbrs = list(G_train[node])
            if not nbrs or rng.random() < restart: break
            node = int(rng.choice(nbrs)); counts[node] = counts.get(node, 0) + 1
    return counts
users = rng.choice(list({u for u, _ in future}), 150, replace=False)
future_by_user = {}
for u, v in future:
    future_by_user.setdefault(u, set()).add(v); future_by_user.setdefault(v, set()).add(u)
rec_aa = rec_ppr = 0; total = 0
for u in users:
    friends = set(G_train[u]) | {u}
    fof = {w for f in G_train[u] for w in G_train[f]} - friends
    aa_top = sorted(fof, key=lambda v: -adamic_adar(u, v))[:50]
    ppr = ppr_scores(u); ppr_top = [v for v, _ in sorted(ppr.items(), key=lambda kv: -kv[1]) if v not in friends][:50]
    truth = future_by_user.get(u, set())
    rec_aa += len(truth & set(aa_top)); rec_ppr += len(truth & set(ppr_top)); total += len(truth)
print(f"recall of future edges in top-50: Adamic-Adar over friends-of-friends {rec_aa / total:.3f}, "
      f"personalized PageRank {rec_ppr / total:.3f}")
deg = np.array([d for _, d in G_train.degree()])
print(f"friend-of-friend paths per user: mean {np.mean([sum(deg[list(G_train[u])]) for u in users]):.0f}, "
      f"max degree {deg.max()}")
```

On this graph, all three neighbourhood heuristics predict future edges far better than chance on a temporal split (AUC about 0.88), and they are nearly indistinguishable because the graph has no hubs (its maximum degree is 53). A top-50 candidate list ranked by Adamic–Adar over friends of friends recovers 37% of each sampled user's future edges, against 26% for Monte Carlo personalized PageRank with 400 walks; on this graph, where most new edges close triangles, two-hop structure is the stronger signal, while random walks add value where relevant nodes are further away or reachable through many paths, so production systems use both as sources. The path counts show why friend-of-friend enumeration must be capped at scale: the number of two-hop paths per user is roughly the sum of the friends' degrees, 679 on average even in this small graph, and it grows quickly with high-degree neighbours.

## Interview questions with model answers

**"How do you generate friend suggestions for two billion users?"** Precompute candidates in batch from capped friends-of-friends scored by Adamic–Adar, random walks, graph embeddings with ANN, affiliations and contacts; update incrementally when edges form; rank online with a multi-task model of request, acceptance and later interaction.

**"Why does Adamic–Adar beat common-neighbour counts?"** A mutual friend with few friends is stronger evidence than one who is connected to everyone; weighting by the inverse log degree discounts hubs.

**"How do you train a GNN on a graph with billions of edges?"** Neighbour sampling per layer to bound computation, a partitioned graph with distributed sampling workers, node features in a feature store, and offline layer-wise inference for all nodes, with inductive models for new nodes.

**"How do you split graph data for link prediction?"** By time: build features and train on the graph as of a cut-off and predict edges formed afterwards; random edge removal leaks future structure.

**"How do you detect fake accounts in a social graph?"** Trust propagation from honest seeds (SybilRank), exploiting the sparse cut between fakes and real users, combined with classifiers on behavioural and graph features such as request acceptance rates and edge-formation speed.

**"Why does an A/B test of friend suggestions need special design?"** Friendships connect treatment and control users, so effects spill across arms; randomize by graph clusters and measure both sides over weeks.

## Hard interview questions with worked answers

**Q1 (cost). "Friend-of-friend candidate generation takes 30 hours for the daily batch. Bring it under 6 without losing quality."** Profile where paths come from: most two-hop paths pass through a small number of high-degree intermediates, which contribute weak evidence (Adamic–Adar weights them little). Cap or sample the fan-out per intermediate (keep the strongest or most recent ties), skip intermediates above a degree threshold, compute only for active users daily and others weekly, process incrementally (only users whose neighbourhoods changed), and precompute per-intermediate neighbour samples once rather than per user. Measure the effect on recall of accepted suggestions with a temporal evaluation.

**Q2 (leakage). "A new link-prediction model shows AUC 0.97 offline but no online gain. What would you check first?"** How the evaluation was built: if test edges were removed from the current graph at random, features computed on the remaining graph encode later structure, including triangles closed after the test edge formed. Rebuild the evaluation with a temporal split and features as of the cut-off. Also check that negatives are realistic (random non-edges are too easy; candidates the current system would have shown are the right negatives) and that the online metric (accepted requests) matches the offline label.

**Q3 (two-sided). "Suggestions raised requests sent by 10% but complaints about unwanted requests rose 30%. What do you change?"** The ranker optimized the sender's request probability without the recipient's acceptance and experience. Add acceptance and report predictions to the objective, model recipient fatigue (requests received recently), cap the number of times a recipient is suggested, and evaluate with recipient-side metrics in experiments randomized by graph cluster.

**Q4 (Sybils). "Fake accounts have started buying links from real users, and our trust-propagation scores no longer separate them. What changed, and what do you do?"** Trust propagation works because each Sybil can obtain only a few accepted links (attack edges) from honest users, so trust leaks into the fake region only through a narrow cut and the number of Sybils ranked above honest users grows with the number of attack edges, not with the number of fakes. Buying links removes that scarcity: in this chapter's simulation the ranking is perfect with 0.17 attack edges per Sybil and no better than chance with 8. Restore scarcity (rate-limit and score friend-request acceptance from new accounts, discount links accepted without prior interaction, weight edges by the cost of the evidence behind them, such as messages exchanged or contacts uploaded by both sides) and stop relying on propagation alone: combine it with behavioural features of how links are formed (bursts, reciprocity, acceptance rates of the requester) and with detection of the link sellers themselves, whose acceptance patterns are anomalous.

**Q5 (experiment). "A user-level A/B test of a new friend-suggestion model shows a 1% gain in connections made. Leadership asks what the gain at full launch will be."** The user-level estimate measures the direct effect on treated users while their friends are a mixture of treated and control users; spillovers (new connections accepted by control users, content shared to friends) are counted in neither arm's difference. If the feature works through friends, the full-launch effect is larger, and the share of the spillover captured grows with how closed the randomization units are. Run a cluster-randomized test on graph communities (or regions), estimate how the effect changes with the share of treated friends, and report the total-effect estimate with its wider interval; in this chapter's linear model, user-level randomization recovered one third of the total effect and community randomization about 92% of it.

## Exercises

**Exercise 83.1.** Users $u$ and $v$ share three friends with degrees 5, 50 and 5,000. Compute their common-neighbour count and Adamic–Adar score.

*Solution.* Common neighbours: 3. Adamic–Adar: $1/\ln5+1/\ln50+1/\ln5000\approx0.621+0.256+0.117=0.994$, dominated by the low-degree friend.

**Exercise 83.2.** A user has 300 friends whose degrees average 400. How many two-hop paths start at the user, and how many if fan-out is capped at 100 per friend?

*Solution.* About $300\times400=120{,}000$; with the cap, at most $30{,}000$.

**Exercise 83.3.** A two-layer GraphSAGE model samples 25 neighbours at the first layer and 10 at the second. How many nodes does computing one embedding touch at most?

*Solution.* $1+25+25\times10=276$ nodes.

**Exercise 83.4.** Why must a node classification model for fraud use only neighbours' labels known before the prediction time?

*Solution.* Neighbours' fraud labels often arrive after the event being classified; using them leaks future information and inflates offline performance, and at serving time those labels do not exist yet.

**Exercise 83.5.** In a graph of $10^6$ users, 990,000 have degree 10 and 10,000 have degree 1,000. Compute the mean degree, the mean degree of a random friend, and the average number of two-hop paths per user.

*Solution.* Mean degree $(990{,}000\times10+10{,}000\times1{,}000)/10^6=19.9$. $\mathbb E[d^2]=(990{,}000\times100+10{,}000\times10^6)/10^6\approx10{,}099$, so a random friend has mean degree $10{,}099/19.9\approx507$. Two-hop paths per user are about $\mathbb E[d(d-1)]\approx10{,}079$, of which the 1% of hub users account for about 99%.

**Exercise 83.6.** How many random walks estimate a personalized PageRank score of 0.002 to a relative standard error of 10%?

*Solution.* $R\approx(1-\pi)/(\epsilon^2\pi)=0.998/(0.01\times0.002)\approx49{,}900$ walks.

## Fundamentals and follow-up

### Graph splits and leakage

**Fundamentals.** A graph model predicts links that will be created after January. Can it aggregate those future links when building training-time features?

**Follow-up.** Evaluate a link predictor for brand-new users. What changes from a random edge split?

### Worked solutions

**Fundamentals.** Those links are unavailable at a January prediction time. Use the graph snapshot available when the prediction would have been made.

**Follow-up.** Split by time and hold out the new user identities from training. Construct candidate sets and features as they would be available shortly after signup. Report new-user and established-user results separately. An edge split can put the same node in training and testing, making the test easier than cold-start use.

## Further reading

David Liben-Nowell and Jon Kleinberg, "The link-prediction problem for social networks" (2007), compares neighbourhood heuristics. Lada Adamic and Eytan Adar, "Friends and neighbors on the Web" (2003). Bryan Perozzi et al., "DeepWalk" (KDD 2014); Aditya Grover and Jure Leskovec, "node2vec" (KDD 2016); William Hamilton et al., "Inductive representation learning on large graphs" (NeurIPS 2017); Rex Ying et al., "Graph convolutional neural networks for web-scale recommender systems" (PinSage, KDD 2018); Chantat Eksombatchai et al., "Pixie" (WWW 2018). Nathan Bronson et al., "TAO: Facebook's distributed data store for the social graph" (USENIX ATC 2013). Qiang Cao et al., "Aiding the detection of fake accounts in large scale social online services" (SybilRank, NSDI 2012). Johan Ugander et al., "Graph cluster randomization" (KDD 2013). Emanuele Rossi et al., "Temporal graph networks" (2020). Chapter 49 develops graph neural networks. Scott Feld, "Why your friends have more friends than you do" (American Journal of Sociology, 1991). Tao Zhou, Linyuan Lü and Yi-Cheng Zhang, "Predicting missing links via local information" (2009), introduces the resource-allocation index. Dániel Fogaras et al., "Towards scaling fully personalized PageRank" (Internet Mathematics, 2005); Peter Lofgren et al., "Bidirectional PageRank estimation" (2015). Qiang Cao et al., "Aiding the detection of fake accounts in large scale social online services" (NSDI 2012), introduces SybilRank. Johan Ugander et al., "Graph cluster randomization: network exposure to multiple universes" (KDD 2013). Shenyang Huang et al., "Temporal graph benchmark for machine learning on temporal graphs" (NeurIPS 2023); Fedor Borisyuk et al., "LiGNN: graph neural networks at LinkedIn" (KDD 2024).
