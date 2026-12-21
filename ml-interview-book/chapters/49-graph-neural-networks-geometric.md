# Graph neural networks and geometric deep learning

An atom in a molecule has a set of neighbors, but the order in which you list those neighbors is arbitrary. A model should be able to use the bonds without changing its answer when you renumber the atoms. A node-level output should move with the node, while a molecule-level score should stay the same. We will first write down a matrix that measures variation across edges, then use the same structure to build updates with those properties.

## Graphs and the Laplacian

Let $G=(V,E)$ be an undirected graph with $N$ vertices. Its adjacency matrix $A$ has entry $A_{ij}$ equal to the weight of the edge between vertices $i$ and $j$, or zero if there is no edge. Assume the weights are nonnegative. For an undirected graph, $A_{ij}=A_{ji}$. The degree $d_i=\sum_j A_{ij}$ is the total weight next to vertex $i$, and $D$ is the diagonal matrix with entries $d_i$. Node features can be stored in an $N\times F$ matrix $X$, with one row per vertex and $F$ feature values per row.

Take a single feature vector $f=(f_1,\ldots,f_N)^\top$. Large differences along a heavily weighted edge should count more than differences across a weak edge. Define the graph Laplacian $L=D-A$. Expanding its quadratic form,

```math
\begin{aligned}
f^\top Lf
&=\sum_i d_i f_i^2-\sum_{i,j}A_{ij}f_if_j\\
&=\frac12\sum_{i,j}A_{ij}\big(f_i^2+f_j^2-2f_if_j\big)\\
&=\frac12\sum_{i,j}A_{ij}(f_i-f_j)^2.
\end{aligned}
```

The second equality uses symmetry to make the sums of the two squared terms equal. The factor $1/2$ accounts for counting each undirected edge twice. Every term is nonnegative, so $L$ is positive semidefinite. The sum is zero exactly when $f$ agrees across every edge of positive weight. Such a vector is constant on each connected component, including an isolated vertex as a one-vertex component. Conversely, if $f$ is constant on each component, then $`(Lf)_i=\sum_j A_{ij}(f_i-f_j)=0`$ for every $i$. The dimension of the null space is therefore the number of components. A basis is given by their indicator vectors.

**Quick exercise.** Three vertices form a chain $1$–$`2`$–$`3`$ with unit edge weights. Compute $f^\top Lf$ for $f=(1,3,2)^\top$. How could you make the energy zero?

**Solution.** The edge contributions are $(1-3)^2=4$ and $(3-2)^2=1$, for a total of 5. All three vertices are connected, so the energy is zero precisely for constant feature vectors, such as $(2,2,2)^\top$.

If every vertex has positive degree, the normalized Laplacian is $L_{\mathrm{sym}}=D^{-1/2}LD^{-1/2}$. The diagonal entries of $D^{-1/2}$ are $1/\sqrt{d_i}$. Its quadratic form on $g$ is the edge energy of $f=D^{-1/2}g$, so its eigenvalues are nonnegative. The inequality $(f_i-f_j)^2\le2f_i^2+2f_j^2$ gives $f^\top Lf\le2\sum_i d_i f_i^2=2\Vert g\Vert^2$. Apply this bound to each eigenvector $g$ to see that its eigenvalue is at most 2. When a graph has isolated vertices, either handle those vertices separately or define an explicit convention for the normalization.

Because $L$ is real symmetric, it has an orthonormal eigenbasis. Let $U$ be the matrix of eigenvectors and $\Lambda$ the diagonal matrix of eigenvalues. The coordinates $U^\top f$ describe the feature along these modes. A filter $g$ multiplying the coordinate for eigenvalue $\lambda$ by $g(\lambda)$ has output $Ug(\Lambda)U^\top f$. A polynomial filter $\sum_{k=0}^K \theta_k L^k$ can be applied without forming the eigenvectors. Multiplying by $L$ once uses the vertex's own value and its immediate neighbors, so $L^kf$ at a vertex depends only on vertices at most $k$ hops away. This follows by repeating the one-hop argument $k$ times.

### From a graph filter to a trainable layer

A one-hop spectral filter can be written as $aI+bL_{\mathrm{sym}}$. With $a=2\theta$ and $b=-\theta$, substitute the definition of the Laplacian:

```math
aI+bL_{\mathrm{sym}}
=\theta(2I-L_{\mathrm{sym}})
=\theta(I+D^{-1/2}AD^{-1/2}).
```

This has two contributions: the node's own feature and features from immediate neighbours, scaled by the degrees at both ends of each edge. On a connected graph with positive degrees, $D^{-1/2}AD^{-1/2}$ has maximum eigenvalue 1, so $I+D^{-1/2}AD^{-1/2}$ has maximum eigenvalue 2. Stacking the operator can amplify that mode.

Kipf and Welling used a different normalization for the final layer. Add unit self-loops **before** computing degrees, with $\tilde A=A+I$, $\tilde d_i=\sum_j\tilde A_{ij}$ and $\tilde D=\mathop{\mathrm{diag}}\nolimits (\tilde d_i)$. A self-loop lets a vertex contribute its own features and ensures positive degree. At layer $\ell$, $H^{(\ell)}$ contains one feature row per node, $W^{(\ell)}$ maps each row into the new feature space, and $\sigma$ is an elementwise activation:

```math
H^{(\ell+1)}=\sigma\left(\tilde D^{-1/2}\tilde A\tilde D^{-1/2}
H^{(\ell)}W^{(\ell)}\right).
```

The new normalized adjacency has maximum eigenvalue 1. Adding the loops changes each degree, so the two propagation rules generally have different weights. [Kipf and Welling, Section 2](https://arxiv.org/abs/1609.02907).

**Worked example.** In the unit-weight chain $1$–$`2`$–$`3`$ with self-loops, the degrees are $(2,3,2)$. Before the learnable map, the first node outputs $f_1/2+f_2/\sqrt{6}$. The middle node outputs $f_1/\sqrt{6}+f_2/3+f_3/\sqrt{6}$. The row-normalized alternative $\tilde D^{-1}\tilde A$ would take a plain mean of the receiver and its neighbours, giving $(f_1+f_2)/2$ and $(f_1+f_2+f_3)/3$. Both matrices have the same eigenvalues because multiplying the row-normalized matrix on the left by $\tilde D^{1/2}$ and on the right by $\tilde D^{-1/2}$ gives the symmetric one. Their actions on untransformed features still differ.

## Message passing

### The framework

A **message-passing neural network** (Gilmer et al., 2017) updates each node's state from its neighbours:

```math
m_i^{(\ell)}=\bigoplus_{j\in\mathcal{N}(i)}\phi^{(\ell)}\big(h_i^{(\ell)},h_j^{(\ell)},e_{ij}\big),\qquad h_i^{(\ell+1)}=\gamma^{(\ell)}\big(h_i^{(\ell)},m_i^{(\ell)}\big),
```

Here $h_i^{(\ell)}$ is the hidden vector at node $i$, $e_{ij}$ is the feature of an edge entering $i$ from $j$, and $\mathcal N(i)$ is the set of senders. The learnable functions $\phi$ and $\gamma$ form a message and update the node. The operator $\bigoplus$ reduces a list of messages without depending on their order. Sum, mean and max are examples. Each layer extends the receptive field by at most one hop. For a graph-level prediction, gather all final node states with an order-independent **readout**, such as $h_G=\rho(\sum_i h_i^{(L)})$. A sum can count repeated features. A mean gives the same answer when an entire multiset is duplicated, so it cannot recover its size from the average alone.

### Implement the edge-list update

Represent an edge as a pair `(source, destination)`. A directed edge $j\to i$ sends to row $i$ of the output. If a matrix $A$ encodes this operation, its entry $A_{ij}$ is the weight from source $j$ to destination $i$. An undirected edge typically appears twice, once in each direction. Gather features at the sources, form the individual messages, then add each message to its destination's accumulator. In PyTorch, `index_add_` performs that last reduction when destinations repeat. Parallel edges contribute independently if the graph represents separate relations. If duplicates come from logging errors, deduplicate before constructing the layer.

For a concrete directed example, let node features be $(2,5,11,17)$ and use edges $0\to 1$, $2\to1$, and $1\to2$ with weights $(0.25,0.75,1)$. The output is $(0,0.25\cdot2+0.75\cdot11,5,0)=(0,8.75,5,0)$ without a self-feature term. Node 3 has no incoming edges, so a sum gives zero. Mean aggregation must state what to do with an empty neighbourhood. Common choices are to return zero and use a separate self-feature map, or to add a self-loop to every node.

Attention over incoming edges needs one softmax per destination. Compute each destination's maximum logit, subtract it from each of its incoming edge logits, exponentiate, and divide by the sum of those exponentials for the same destination. A destination with no edges has no softmax entries, and its sum of weighted messages is zero. A global softmax would make existing messages change strength when an unrelated node and its edges are added. The lab tests message orientation, isolated nodes, large attention logits, duplicate edges and gradients against independent references.

**Permutation equivariance.** Let $P$ be a permutation matrix relabelling nodes, so that features become $PX$ and adjacency becomes $PAP^\top$. A layer $f(X,A)$ is permutation-equivariant if $f(PX,PAP^\top)=Pf(X,A)$. For GCN, $\hat A=\tilde D^{-1/2}\tilde A\tilde D^{-1/2}$ transforms to $P\hat AP^\top$, so $\sigma(P\hat AP^\top PXW)=\sigma(P\hat AXW)=P\sigma(\hat AXW)$, using $P^\top P=I$ and the fact that the elementwise $\sigma$ commutes with permutations. Graph-level readouts by sums are invariant. Equivariance is what makes the output independent of the arbitrary order in which nodes are stored.

### Main architectures

**GraphSAGE** (Hamilton et al., 2017) concatenates a node's state with an aggregate of a sampled set of neighbours, $`h_i'=\sigma\big(W[h_i\Vert\mathrm{agg}_{j\in S(i)}h_j]\big)`$. Because it learns functions of features rather than per-node embeddings, it is **inductive**: it applies to unseen nodes and graphs. Neighbour sampling bounds the cost per node. **Graph attention networks** (GAT; Veličković et al., 2018) weight neighbours by learned attention, $e_{ij}=\mathrm{LeakyReLU}\big(a^\top[Wh_i\Vert Wh_j]\big)$ with $`\alpha_{ij}=\mathrm{softmax}_{j\in\mathcal{N}(i)}(e_{ij})`$. The softmax is computed per destination node over a variable number of edges, a segmented softmax that must subtract each segment's maximum for stability. GATv2 applies the nonlinearity before the dot product with $a$, which makes the attention ranking depend on the query node ("dynamic attention"). **Relational GCNs** use a separate weight matrix per edge type for knowledge graphs and heterogeneous graphs, with basis decomposition to limit parameters.

### Expressive power and the Weisfeiler–Lehman test

The 1-dimensional **Weisfeiler–Lehman (WL) test** for graph isomorphism iteratively recolours each node by hashing its colour together with the multiset of its neighbours' colours. If the colour histograms of two graphs ever differ, the graphs are not isomorphic. Use one shared map from refinement signatures to colors for both graphs. If each graph assigns its own color IDs, comparing their numeric histograms can hide different signatures. If the shared color histograms never differ, the test is inconclusive. It fails, for example, on any two $d$-regular graphs of the same size with uniform features, such as a 6-cycle and two disjoint triangles. Xu et al. (2019) proved that message-passing GNNs are at most as powerful as 1-WL at distinguishing graphs, and as powerful as 1-WL if the aggregation and update are injective on multisets. Sum aggregation can be injective on multisets of features from a countable set, while mean and max cannot: mean confuses $`\lbrace a,b\rbrace`$ with $`\lbrace a,a,b,b\rbrace`$, and max confuses $`\lbrace a,b\rbrace`$ with $`\lbrace a,b,b\rbrace`$. The **Graph Isomorphism Network** (GIN) therefore uses $h_i'=\mathrm{MLP}\big((1+\epsilon)h_i+\sum_{j\in\mathcal{N}(i)}h_j\big)$. That bound means plain message passing cannot count triangles or cycles in general, or distinguish many regular graphs. Higher-order GNNs ($k$-WL), subgraph GNNs, and positional or structural encodings (random features, Laplacian eigenvectors, and random-walk statistics) increase expressivity at higher cost. In practice, expressivity is rarely the limiting factor on noisy real-world benchmarks, but it matters for tasks such as counting substructures in chemistry.

### Failure modes

**Over-smoothing.** Repeated application of a normalized averaging operator is a low-pass filter. $\hat A^kX$ converges, as $k\to\infty$, toward the projection onto the operator's top eigenvector (for the symmetric normalization, proportional to $\tilde D^{1/2}\mathbf{1}$ in each component), so all node representations become proportional, and the Dirichlet energy measured with the normalized Laplacian $I-\hat A$ tends to zero (the laboratory measures this decay). Deep GCNs therefore lose discriminative information. Remedies include residual and initial-residual connections (GCNII), normalization layers (PairNorm), jumping-knowledge connections that combine all layers' outputs, and fewer layers.

**Over-squashing.** Information from an exponentially growing receptive field must pass through fixed-size vectors along a few edges. Topping et al. (2022) bounded the sensitivity $\Vert\partial h_i^{(L)}/\partial x_j\Vert$ by powers of the normalized adjacency $`(\hat A^L)_{ij}`$, which is small when $j$ is reachable from $i$ only through bottlenecks (low-curvature edges). Long-range dependencies across bottlenecks are then hard to learn regardless of depth. Remedies include graph rewiring (adding edges based on curvature or diffusion), a virtual node connected to all nodes, and global attention (graph Transformers).

**Heterophily.** GCN-style averaging assumes **homophily**, meaning connected nodes tend to share labels, as in citation networks. In heterophilous graphs (for example, dating networks or amino-acid contact graphs with complementary roles), averaging neighbours mixes in the wrong class, and an MLP that ignores edges can outperform a GCN. Architectures that keep the ego embedding separate from the neighbour aggregate, aggregate from multiple hops separately, or learn signed or high-pass filters handle heterophily better. The edge homophily ratio, the fraction of edges joining same-label nodes, should be measured before choosing a model. Low homophily does not by itself make a graph useless to a GCN. What matters is whether the neighbourhood label distributions differ between classes. In a two-class graph where nearly every edge joins opposite classes, a node's aggregated neighbour features still identify its class (they are those of the other class, a linearly separable signal), and two layers aggregate same-class two-hop neighbours. The laboratory shows a GCN succeeding in exactly this case (Ma et al., 2022, analyse when heterophily hurts). Failures arise when neighbourhoods of different classes look alike, for example under mixed heterophily with many classes.

### Graph Transformers and positional encodings

A Transformer over the nodes of a graph with full attention is permutation-equivariant but ignores the edges unless structure is injected. Graphormer adds attention biases from shortest-path distances and edge features along the paths, and centrality encodings from degrees. GPS (Rampášek et al., 2022) combines a local message-passing layer with global attention in each block. Positional encodings from Laplacian eigenvectors have a sign ambiguity ($u$ and $-u$ are both eigenvectors) and basis ambiguity under repeated eigenvalues, so they are randomly sign-flipped during training or processed with sign-invariant networks (SignNet). Random-walk encodings, the diagonal entries of $(D^{-1}A)^k$ for $k=1,\dots,K$, which give return probabilities, avoid these ambiguities. Full attention costs $O(N^2)$ and suits graphs of hundreds to thousands of nodes, such as molecules.

### Scaling and link prediction

Full-batch propagation on a graph with billions of edges does not fit in GPU memory, and the $L$-hop neighbourhood of a node can cover most of the graph ("neighbourhood explosion"). Remedies include neighbour sampling (GraphSAGE), which bounds fan-out per layer at the cost of a stochastic, higher-variance aggregation that must be rescaled to remain unbiased for sums and means; subgraph sampling (Cluster-GCN partitions the graph and trains on clusters; GraphSAINT samples subgraphs with importance normalization); precomputing feature propagation without nonlinearities (SGC, SIGN), which turns training into an MLP; and distributed training with graph partitioning, which minimizes cut edges.

**Link prediction** scores node pairs, for example $\sigma(z_u^\top z_v)$ or an MLP on $[z_u\odot z_v]$, and trains with observed edges as positives and sampled non-edges as negatives. Evaluation pitfalls are common. Test edges must be removed from the message-passing graph, or the model sees the answer. Negative sampling makes metrics depend on how negatives are drawn (random negatives are easy, and hard negatives are more realistic). Ranking metrics such as MRR and Hits@K against many negatives are more informative than AUC on balanced samples. Pure node-embedding methods also fail to distinguish automorphic nodes, which motivates labelling tricks (SEAL) that mark the target pair.

## Geometric deep learning beyond graphs

### Symmetry, invariance, and equivariance

Let a group $\mathcal{G}$ act on inputs by $\rho_X(g)$ and on outputs by $\rho_Y(g)$. A function is **equivariant** if $f(\rho_X(g)x)=\rho_Y(g)f(x)$ for all $g$, and **invariant** if $\rho_Y$ is trivial. Convolution is translation-equivariant: shifting the input shifts the output (Chapter 14). Message passing is permutation-equivariant. The geometric deep learning blueprint (Bronstein et al., 2021) builds networks from equivariant layers, local pooling, and a final invariant readout. Building in a true symmetry reduces the hypothesis space and so improves sample efficiency, and it guarantees exact behaviour under the symmetry that data augmentation provides only approximately. Building in a false symmetry (rotation invariance when "6" and "9" must be distinguished, or when gravity defines "up") removes needed information.

### Sets

A function on sets must be permutation-invariant. **Deep Sets** (Zaheer et al., 2017) showed that, under conditions (countable domains, or continuity with sufficiently large latent dimension), every permutation-invariant function can be written as $f(X)=\rho\big(\sum_{x\in X}\phi(x)\big)$, and permutation-equivariant layers on sets have the form $h_i'=\sigma(\lambda h_i+\gamma\sum_jh_j)$ (with matrix weights). **PointNet** (Qi et al., 2017) applies a shared MLP to each 3D point and max-pools, an invariant set function. PointNet++ adds hierarchical local grouping. Transformers without positional encodings are permutation-equivariant set models. Attention-based set pooling, as in the Set Transformer and the Perceiver (Chapter 21), handles large sets.

### Euclidean symmetry

Molecules and physical systems are described by positions $x_i\in\mathbb{R}^3$ and features $h_i$, and physical predictions must respect the Euclidean group E(3) of rotations, reflections, and translations. Energies are invariant, while forces and dipoles are equivariant vectors. Two approaches dominate.

**Invariant features.** Build the model only from invariant quantities, namely interatomic distances $\Vert x_i-x_j\Vert$ (and angles), as in SchNet and DimeNet. Predicting an invariant energy $E$ and computing forces as $F_i=-\partial E/\partial x_i$ makes forces automatically equivariant and conservative (curl-free), which is essential for stable molecular dynamics. If $E(Rx+t)=E(x)$, then differentiating gives $R^\top\nabla E(Rx+t)=\nabla E(x)$, so $\nabla E(Rx+t)=R\nabla E(x)$.

**Equivariant message passing.** EGNN (Satorras et al., 2021) updates features with invariant inputs and coordinates with equivariant vector messages:

```math
m_{ij}=\phi_e\big(h_i,h_j,\Vert x_i-x_j\Vert^2\big),\quad x_i'=x_i+C\sum_{j\ne i}(x_i-x_j)\thinspace \phi_x(m_{ij}),\quad h_i'=\phi_h\Big(h_i,\sum_jm_{ij}\Big).
```

*Proof of equivariance.* Under $x\mapsto Rx+t$, the squared distances are unchanged, so $m_{ij}$ and $h_i'$ are unchanged. The differences transform as $(Rx_i+t)-(Rx_j+t)=R(x_i-x_j)$, so the update becomes $Rx_i+t+C\sum_jR(x_i-x_j)\phi_x(m_{ij})=Rx_i'+t$. Higher-order equivariant networks (Tensor Field Networks, NequIP, MACE, and SE(3)-Transformers) represent features as tensors that transform by irreducible representations of the rotation group (scalars, vectors, and higher-order spherical harmonics) and combine them with Clebsch–Gordan tensor products. They are more expressive and data-efficient for interatomic potentials, at higher computational cost. AlphaFold 2's structure module uses invariant point attention with a related idea.

**Meshes and manifolds.** Mesh convolutions must deal with the absence of a canonical orientation for local neighbourhoods: gauge-equivariant CNNs handle the arbitrary choice of tangent frame at each point. Spectral methods on meshes use the Laplace–Beltrami operator, and intrinsic methods use geodesic patches.

**Testing equivariance in code.** Apply a random group element to the input, run the model, and compare with applying the corresponding transformation to the output: $\Vert f(gx)-gf(x)\Vert$ should be at floating-point rounding level in float64. Test permutations, rotations (including reflections if E(3) rather than SE(3) is claimed), and translations separately. Many bugs (an absolute coordinate feature, a non-symmetric normalization, or an order-dependent reduction) are found this way.

## Distinguish expressiveness, information transport, and symmetry

### A counterexample to unlimited message-passing expressiveness

Compare a cycle on six vertices with two disjoint triangles. Give every vertex the same initial feature. Both graphs have six vertices of degree two. At the first message-passing layer, each vertex receives the same multiset of two identical neighbor features, so all updated features remain identical across both graphs. Inductively, this holds at every depth. Any graph readout based only on those node features and a permutation-invariant aggregation produces the same graph representation, although the graphs differ in connectivity and triangle counts.

Increasing width or depth cannot fix this particular structural limitation. Additional structural features, higher-order representations, suitable positional information, or operations beyond the standard local message-passing template can change the conclusion. Conversely, assigning arbitrary node IDs can distinguish training graphs while destroying the intended invariance and failing to generalize. State what information the architecture is allowed to observe.

Sum, mean, and max aggregators also differ. The multisets $`\lbrace 1\rbrace`$ and $`\lbrace 1,1\rbrace`$ have the same mean and maximum but different sums, so mean and max discard multiplicity here. Ordinary scalar summation is not injective on all multisets either: $`\lbrace 1,3\rbrace`$ and $`\lbrace 2,2\rbrace`$ both sum to four. Expressiveness arguments for learned sum-based multiset embeddings rely on the feature map and restrictions on the domain and multiset size; they do not say that summing arbitrary raw features preserves everything.

### Derive a simple oversmoothing limit

Ignore nonlinearities and learned channel maps and repeatedly apply the row-normalized adjacency $P=D^{-1}A$ of a connected undirected graph with self-loops. It is an irreducible aperiodic Markov matrix. Its stationary weights are proportional to degree, and

```math
P^k\longrightarrow\mathbf 1\pi^\top,\qquad
P^kX\longrightarrow\mathbf 1(\pi^\top X).
```

Every node approaches the same degree-weighted average feature. With symmetric normalization, the limit is a projection onto the degree-weighted principal eigenvector instead. The rate depends on the remaining eigenvalues, so topology affects how quickly distinctions disappear. Without self-loops, a bipartite graph can oscillate rather than converge to that limit. Residual paths, normalization, learned weights, and nonlinearities change the dynamics; this linear calculation explains a mechanism, rather than proving that every deep GNN collapses in exactly this way.

**Oversquashing** is a separate limitation. A k-hop neighborhood can contain exponentially many nodes while all their information must pass through a fixed-width message across a narrow graph cut. Signals from distinct sources can become difficult to preserve even before node features look alike. Wider messages, shortcuts or rewiring, global attention, and task-relevant hierarchy can help, but alter cost and inductive bias. Measure whether the failure concerns long-range dependencies, node indistinguishability, optimization, or leakage before recommending a generic architecture change.

### Build an equivariant update from invariant coefficients

Let node positions be $r_i\in\mathbb{R}^3$ and node scalar features be $h_i$. For weights $a_{ij}=\phi(h_i,h_j,\Vert r_i-r_j\Vert ^2)$, define a vector output

```math
v_i=\sum_j a_{ij}(r_j-r_i).
```

A translation cancels in each difference. Under an orthogonal transformation $R$, squared distances and scalar features stay unchanged, while each difference becomes $R(r_j-r_i)$. Therefore $v_i$ becomes $Rv_i$. A position update $r_i'=r_i+v_i$ transforms equivariantly under rotations and translations. If angular information is added through dot products, it remains invariant under reflections as well; cross products instead behave as pseudovectors under reflections. Distinguish SO(3), O(3), and SE(3) when the physical target has handedness or parity structure.

Symmetry is a constraint, not a proof of sufficient capacity. A model using only pairwise distances can lose orientation information relevant to a chiral target. Forces derived as the negative gradient of an invariant energy inherit rotational equivariance and translation-related conservation properties, but a learned force field is not automatically conservative unless that energy construction or another integrability constraint is enforced.

### Laboratory: structural indistinguishability and rotation

```python
def graph_depth_checks():
    import numpy as np
    cycle = np.zeros((6, 6))
    triangles = np.zeros((6, 6))
    for i in range(6):
        cycle[i, (i+1)%6] = cycle[(i+1)%6, i] = 1
    for group in ((0, 1, 2), (3, 4, 5)):
        for i in group:
            for j in group:
                triangles[i, j] = i != j
    x = np.ones((6, 1))
    assert np.allclose(np.linalg.matrix_power(cycle, 5) @ x,
                       np.linalg.matrix_power(triangles, 5) @ x)
    assert np.trace(np.linalg.matrix_power(cycle, 3)) == 0
    assert np.trace(np.linalg.matrix_power(triangles, 3)) == 12
    positions = np.array([[0., 0., 0.], [1., 0., 0.], [0., 2., 0.]])
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    def vector_updates(r):
        d = r[None, :, :]-r[:, None, :]
        weights = np.exp(-(d*d).sum(-1))
        return (weights[:, :, None]*d).sum(1)
    assert np.allclose(vector_updates(positions @ rotation.T+3),
                       vector_updates(positions) @ rotation.T)
    print("graph depth: regular-graph counterexample and equivariant update passed")
graph_depth_checks()
```

## Spectral graph theory in depth

For a smooth node signal, neighbours have similar values, so its Laplacian energy is small. A graph can also have a small-energy signal that takes one value on a large cluster and a different value on another, provided few edges connect them. The Rayleigh quotient makes this comparison independent of the overall scale of the signal. [Spielman, spectral graph theory lectures](https://www.cs.yale.edu/homes/spielman/561/).

### Rayleigh quotients, the Fiedler vector and Cheeger's inequality

For a symmetric matrix the eigenvalues are extremal values of the **Rayleigh quotient** (Courant–Fischer): $\lambda_k=\min_{\dim S=k}\max_{f\in S\setminus0}f^\top Lf/f^\top f$. For the normalised Laplacian $L_{\mathrm{sym}}=I-D^{-1/2}AD^{-1/2}$, substituting $g=D^{1/2}f$ gives

```math
\frac{g^\top L_{\mathrm{sym}}g}{g^\top g}=\frac{\tfrac12\sum_{i,j}A_{ij}(f_i-f_j)^2}{\sum_id_if_i^2}.
```

Since $(f_i-f_j)^2\le2f_i^2+2f_j^2$, the numerator is at most $\sum_{i,j}A_{ij}(f_i^2+f_j^2)=2\sum_id_if_i^2$, so every eigenvalue is at most 2, A nonzero equality vector satisfies $f_i=-f_j$ on every positive-weight edge. Within a connected component it must therefore be identically zero or alternate between two values on a bipartition. Thus an eigenvalue of 2 occurs exactly when at least one positive-degree component is bipartite. The smallest eigenvalue is 0 with $f$ constant. On a connected graph, $\lambda_2$ is the minimum over $f$ with $\sum_i d_i f_i=0$. This removes the constant direction. The remaining minimum measures how well the graph can be split: a vector that is roughly constant on each side of a sparse cut has a small quotient. Its minimiser is the **Fiedler vector**, whose sign pattern is the basis of spectral clustering (Chapter 10).

The quantitative statement is **Cheeger's inequality**. Define the conductance of a vertex set $S$ as $\phi(S)=\mathrm{cut}(S,\bar S)/\min(\mathrm{vol}\thinspace S,\mathrm{vol}\thinspace\bar S)$, where $\mathrm{vol}$ sums degrees, and $h=\min_S\phi(S)$. Then

```math
\frac{\lambda_2}{2}\le h\le\sqrt{2\lambda_2}.
```

The left inequality follows by evaluating the quotient at $f=\mathbf 1_S/\mathrm{vol}\thinspace S-\mathbf 1_{\bar S}/\mathrm{vol}\thinspace\bar S$, which is $D$-orthogonal to the constants: its numerator is $\mathrm{cut}(S,\bar S)(1/\mathrm{vol}\thinspace S+1/\mathrm{vol}\thinspace\bar S)^2$ and its denominator $1/\mathrm{vol}\thinspace S+1/\mathrm{vol}\thinspace\bar S$, so $\lambda_2\le\mathrm{cut}(1/\mathrm{vol}\thinspace S+1/\mathrm{vol}\thinspace\bar S)\le2\phi(S)$ for every $S$. The right inequality is proved by showing that one of the "sweep cuts" $\lbrace i:f_i\le\tau\rbrace$ of the Fiedler vector has conductance at most $\sqrt{2\lambda_2}$; it is the guarantee behind spectral partitioning. A small $\lambda_2$ therefore certifies a bottleneck, and a bottleneck forces a small $\lambda_2$; the next section uses this to explain over-squashing.

### The propagation operator and the renormalisation trick

GCN propagates with $P=D^{-1/2}AD^{-1/2}=I-L_{\mathrm{sym}}$, whose eigenvalues lie in $[-1,1]$; the value $-1$ occurs for bipartite components and corresponds to a signal that flips sign at every step, so repeated propagation oscillates and its gradients do not shrink. Kipf and Welling's **renormalisation trick** propagates with $\tilde P=\tilde D^{-1/2}(A+I)\tilde D^{-1/2}$ instead. For the 6-cycle the eigenvalues of $\tilde P$ are $(1+2\cos\theta)/3$ for $\theta=2\pi k/6$, which lie in $[-1/3,1]$: the self-loop averages each node with itself and pulls the bottom of the spectrum away from $-1$. On a graph with positive degrees and at least one edge between distinct nodes, the largest normalized Laplacian eigenvalue decreases after adding a positive loop at every node. The Rayleigh numerator only compares distinct vertices and therefore stays unchanged. Its denominator grows from $\sum_i d_i f_i^2$ to $\sum_i(d_i+1)f_i^2$ for every nonzero $f$. Maximizing over $f$ shows the decrease. Repeated propagation then damps the nonstationary modes, with the rate determined by the absolute values of their propagation eigenvalues. [Wu et al., Section 2.3](https://proceedings.mlr.press/v97/wu19e.html).

### Filters as frequency responses

Write a signal in the eigenbasis of $\tilde L=I-\tilde P$ with eigenvalues $\lambda\in[0,2)$. A polynomial filter multiplies the component at frequency $\lambda$ by its **frequency response**. A weight-free GCN layer has response $1-\lambda$, and $K$ layers $(1-\lambda)^K$, which tends to zero for every $\lambda>0$: the low-pass behaviour that becomes over-smoothing. SGC (Wu et al., 2019) applies $\tilde P^K$ once and fits a linear classifier on the result, a fixed low-pass filter that is often competitive on homophilous graphs and fast because propagation is precomputed. **Personalised PageRank propagation** (APPNP; Gasteiger et al., 2018) iterates $Z\leftarrow(1-\alpha)\tilde PZ+\alpha X$, whose fixed point is

```math
Z=\alpha\big(I-(1-\alpha)\tilde P\big)^{-1}X,\qquad g(\lambda)=\frac{\alpha}{\alpha+(1-\alpha)\lambda}.
```

The response is at least $\alpha/(\alpha+2(1-\alpha))>0$ at every frequency, so no component of the input is annihilated however many steps are taken; the "teleport" term $\alpha X$ keeps a fixed share of each node's own features. GCNII's initial residual connection (Chen et al., 2020) has the same mechanism inside a deep network. ChebNet's Chebyshev polynomials $T_k$ of the rescaled Laplacian $2L/\lambda_{\max}-I$ satisfy $T_k=2xT_{k-1}-T_{k-2}$, so $K$ terms cost $K$ sparse products and are numerically stable because $\vert T_k\vert\le1$ on $[-1,1]$. Heterophily-oriented models learn responses that are not monotone in $\lambda$, which no fixed low-pass filter can represent.

### Laboratory: spectra, Cheeger and frequency responses

On a barbell (two 6-cliques joined by one edge), the normalised Laplacian's eigenvalues lay in $[0,1.316]$, while for the bipartite 6-cycle they reached exactly 2.0000. The barbell's $\lambda_2$ was 0.0507, giving Cheeger bounds $[0.0253,0.3183]$; the best conductance over all $2^{11}$ cuts was 0.0323, achieved by the Fiedler sweep cut, whose signs separate the two cliques. The 6-cycle's propagation operator had eigenvalues in $[-1,1]$, and $[-0.3333,1]$ after adding self-loops. On a random 60-node graph, the normalised Dirichlet energy of random features fell from 6.854 to 2.8992, 0.0061 and 0.0000 after 2, 10 and 50 GCN propagations, while APPNP with $\alpha=0.1$ gave 3.7926, 3.0498 and 3.0507, converging to its fixed point instead of to the constant subspace. At the highest frequency of that graph, $\lambda=1.424$, the response of ten GCN layers was $1.88\times10^{-4}$ and that of APPNP 0.072.

```python
def chapter49_spectral_lab():
    import itertools
    import numpy as np
    def barbell(m):                                                     # two m-cliques joined by one edge
        A = np.zeros((2 * m, 2 * m))
        A[:m, :m] = 1; A[m:, m:] = 1; np.fill_diagonal(A, 0); A[m - 1, m] = A[m, m - 1] = 1
        return A
    def norm_lap(A):
        d = A.sum(1); return np.eye(len(A)) - A / np.sqrt(np.outer(d, d))
    ring = np.roll(np.eye(6), 1, 1); ring = ring + ring.T
    for name, A in (("barbell(6)", barbell(6)), ("6-cycle (bipartite)", ring)):
        ev = np.linalg.eigvalsh(norm_lap(A))
        print(f"{name}: normalized-Laplacian eigenvalues in [{round(ev.min(), 4) + 0.0:.4f}, {ev.max():.4f}]")
    # Cheeger: lambda_2 / 2 <= conductance <= sqrt(2 lambda_2); Fiedler sweep cut vs brute force.
    A = barbell(6); n = len(A); d = A.sum(1); vol = d.sum()
    lam, U = np.linalg.eigh(norm_lap(A)); lam2 = lam[1]; f = U[:, 1] / np.sqrt(d)
    def conductance(S):
        S = np.array(S, bool); cut = A[S][:, ~S].sum(); return cut / min(d[S].sum(), d[~S].sum())
    order = np.argsort(f)
    sweep = min(conductance(np.isin(np.arange(n), order[:k])) for k in range(1, n))
    brute = min(conductance(np.array(bits + (0,), bool)) for bits in itertools.product((0, 1), repeat=n - 1)
                if 0 < sum(bits) < n)
    print(f"barbell: lambda_2 = {lam2:.4f}; Cheeger bounds [{lam2 / 2:.4f}, {np.sqrt(2 * lam2):.4f}]; "
          f"best conductance {brute:.4f}; Fiedler sweep cut {sweep:.4f}; Fiedler signs split the cliques: "
          f"{len(set(np.sign(f[:6]))) == 1 and len(set(np.sign(f[6:]))) == 1 and np.sign(f[0]) != np.sign(f[-1])}")
    # Renormalization trick: self-loops move the bottom of the propagation spectrum away from -1.
    for name, B in (("D^-1/2 A D^-1/2", ring), ("with self-loops", ring + np.eye(6))):
        dd = B.sum(1); ev = np.linalg.eigvalsh(B / np.sqrt(np.outer(dd, dd)))
        print(f"6-cycle propagation operator {name}: eigenvalues in [{ev.min():.4f}, {ev.max():.4f}]")
    # Frequency responses: K-layer GCN (1-l)^K vs APPNP alpha/(1-(1-alpha)(1-l)); Dirichlet energy after propagation.
    rng = np.random.default_rng(4901)
    Ar = (rng.random((60, 60)) < 0.1).astype(float); Ar = np.triu(Ar, 1); Ar = Ar + Ar.T
    for i in range(60): Ar[i, (i + 1) % 60] = Ar[(i + 1) % 60, i] = 1
    At = Ar + np.eye(60); dt = At.sum(1); P = At / np.sqrt(np.outer(dt, dt)); Lt = np.eye(60) - P
    X = rng.normal(size=(60, 8))
    def energy(Z): Z = Z / np.linalg.norm(Z, axis=0); return np.trace(Z.T @ Lt @ Z)
    for K in (2, 10, 50):
        gcn = np.linalg.matrix_power(P, K) @ X
        alpha = 0.1; Z = X.copy()
        for _ in range(K): Z = (1 - alpha) * P @ Z + alpha * X              # APPNP power iteration
        print(f"K={K:2d}: Dirichlet energy of input {energy(X):.3f}, GCN {energy(gcn):.4f}, APPNP(alpha=0.1) {energy(Z):.4f}")
    lt = np.linalg.eigvalsh(Lt)
    print(f"largest frequency lambda={lt.max():.3f}: GCN response (1-lambda)^10 = {(1 - lt.max()) ** 10:.2e}; "
          f"APPNP response alpha/(1-(1-alpha)(1-lambda)) = {0.1 / (1 - 0.9 * (1 - lt.max())):.3f}")
chapter49_spectral_lab()
```

## Over-smoothing and over-squashing, quantified

### The weighted over-smoothing theorem

The linear limit derived earlier ignores the weights and nonlinearities of a real network. Oono and Suzuki (2020) included them. Let $e=\tilde D^{1/2}\mathbf 1/\Vert\tilde D^{1/2}\mathbf 1\Vert$ be the top eigenvector of $\tilde P$, let $\mathcal M=\lbrace ew^\top:w\in\mathbb R^C\rbrace$ be the feature matrices that carry only degree information, and let $d_{\mathcal M}(X)=\Vert(I-ee^\top)X\Vert_F$ be the distance to it. Let $\lambda<1$ be the largest absolute eigenvalue of $\tilde P$ other than the top one (connected, non-bipartite graph) and $s=\Vert W\Vert_2$. Because $e$ is an eigenvector of the symmetric $\tilde P$, the projector $I-ee^\top$ commutes with $\tilde P$, and $\tilde P$ has operator norm $\lambda$ on the complement of $e$, so

```math
d_{\mathcal M}(\tilde PXW)=\Vert\tilde P(I-ee^\top)XW\Vert_F\le\lambda\thinspace s\thinspace d_{\mathcal M}(X).
```

They also showed that ReLU does not increase $d_{\mathcal M}$ (it uses the positivity of $e$). Hence, if $s_\ell\lambda<1$ in every layer, the representation converges to $\mathcal M$ exponentially, and nodes become distinguishable only by degree and connected component. The theorem is a sufficient condition: when $s\lambda>1$ it says nothing, and features may or may not collapse. Wu et al. (2023) extended the conclusion to attention-based GNNs, including GAT and graph Transformers, by treating them as time-varying, state-dependent products of matrices and using the joint spectral radius; according to their abstract, attention cannot prevent over-smoothing, and expressive power is still lost exponentially. Rusch, Bronstein and Mishra (2023) survey measures and remedies; the remedies with a mechanism are those that break the contraction: initial residuals and PPR teleport (above), normalisations that renormalise the component orthogonal to $e$ (PairNorm), and gradient-gating or graph-coupled oscillator dynamics.

### Sensitivity, commute time and effective resistance

Over-squashing concerns how much node $i$'s output can depend on node $j$'s input. For a linear message-passing network $H^{(\ell+1)}=\tilde PH^{(\ell)}W^{(\ell)}$, the Jacobian is $`\partial h_i^{(L)}/\partial x_j=(\tilde P^L)_{ij}\big(W^{(0)}\cdots W^{(L-1)}\big)^\top`$, so with Lipschitz nonlinearities of constant $c$ and $\Vert W^{(\ell)}\Vert\le w$,

```math
\Big\Vert\frac{\partial h_i^{(L)}}{\partial x_j}\Big\Vert\le(cw)^L\thinspace(\tilde P^L)_{ij}.
```

This is Topping et al.'s (2022) starting point: the topology enters only through $`(\tilde P^L)_{ij}`$, the probability-like mass of $L$-step walks from $j$ to $i$, which is tiny when $j$ is reachable only through a bottleneck. Di Giovanni et al. (2023) analysed the three factors separately and, by their abstract, proved that width (larger $w$) can mitigate over-squashing but makes the whole network more sensitive; that depth cannot help, because adding layers lets over-squashing be dominated by vanishing gradients; and that topology matters most, since over-squashing occurs between nodes at high **commute time**, the expected time for a random walk to go from $i$ to $j$ and back. Commute time equals $2\vert E\vert R_{ij}$, where the **effective resistance** $R_{ij}=(e_i-e_j)^\top L^+(e_i-e_j)$ treats each edge as a unit resistor. This identity assumes a connected unweighted graph. [Chandra et al., 1996](https://homes.cs.washington.edu/~ruzzo/papers/resist.pdf). Resistance is additive in series and sub-additive in parallel, so a single bridge between two dense clusters dominates it. Black et al. (2023) proposed total effective resistance as a bound on the total over-squashing of a graph and a rewiring algorithm that adds the edges that reduce it most. Effective resistance gives the right intuition for rewiring: an added edge helps in proportion to how much it shortcuts the resistance between the clusters it joins, and the cost is a changed inductive bias (the new edge may connect unrelated nodes).

### What the long-range benchmarks show

The Long Range Graph Benchmark (Dwivedi et al., 2022) was built to need long-range interactions and initially showed graph Transformers well ahead of message-passing networks. Tönshoff et al. (2023) re-evaluated it and found, per their abstract, that the gap was overestimated because of suboptimal hyperparameters and vanished entirely on several datasets after basic tuning; they also reported missing feature normalisation on the vision datasets and a faulty implementation of the link-prediction metric. Over-squashing is a real mechanism, but benchmark gaps attributed to it need tuned baselines before they are evidence.

### Laboratory: the weighted contraction and resistance-predicted sensitivity

On a 40-node random graph, weights were scaled so that $s\lambda=0.8$; the distance to $\mathcal M$ shrank by a median factor of 0.171 per ReLU layer (at most 0.383), the bound $d(Y)\le s\lambda\thinspace d(X)$ held at every layer, and after 12 layers the distance was $4.0\times10^{-8}$. With $s\lambda=1.6$ the theorem gives no guarantee; the bound still held empirically and the distance fell to $4.5\times10^{-3}$, because the bound is loose for random weights. On a barbell of two 8-cliques, the effective resistance between nodes in opposite cliques was 1.500 (0.250 within a clique, 1 for the bridge and 0.25 on each side), and the six-layer sensitivity $`\sum_{\ell\le6}(\tilde P^\ell)_{ij}`$ was 0.0151 against 0.726 within a clique. Over all pairs, the Spearman correlation between resistance and $-\log$ sensitivity was 0.81. Adding one edge between the cliques reduced the cross-clique resistance to 0.875 and the total resistance from 106.0 to 65.6, and nearly doubled the cross-clique sensitivity, to 0.0293.

```python
def chapter49_smoothing_squashing_lab():
    import numpy as np
    rng = np.random.default_rng(4902)
    # Oono-Suzuki: distance to the invariant subspace M = span(D^1/2 1) x R^C contracts by s * lambda per layer.
    n = 40
    A = (rng.random((n, n)) < 0.15).astype(float); A = np.triu(A, 1); A = A + A.T
    for i in range(n): A[i, (i + 1) % n] = A[(i + 1) % n, i] = 1
    At = A + np.eye(n); d = At.sum(1); P = At / np.sqrt(np.outer(d, d))
    e = np.sqrt(d) / np.linalg.norm(np.sqrt(d))
    lam = np.sort(np.abs(np.linalg.eigvalsh(P)))[-2]
    dist = lambda X: np.linalg.norm(X - np.outer(e, e @ X))
    for target in (0.8, 1.6):
        W = rng.normal(size=(16, 16)); W *= target / (lam * np.linalg.svd(W, compute_uv=False)[0])  # s * lambda = target
        X = rng.normal(size=(n, 16)); ratios = []; ok = True
        for layer in range(12):
            Y = np.maximum(P @ X @ W, 0.0)
            ratios.append(dist(Y) / dist(X)); ok &= dist(Y) <= target * dist(X) + 1e-12; X = Y
        print(f"s*lambda = {target}: per-layer ratio of distances to M, median {np.median(ratios):.3f}, max {max(ratios):.3f}; "
              f"bound d(Y) <= s*lambda*d(X) held at every layer: {ok}; distance after 12 layers {dist(X):.2e}")
    # Over-squashing: sensitivity sum_l (P^l)_ij versus effective resistance on a barbell, before and after one added edge.
    m = 8
    B = np.zeros((2 * m, 2 * m)); B[:m, :m] = 1; B[m:, m:] = 1; np.fill_diagonal(B, 0); B[m - 1, m] = B[m, m - 1] = 1
    def resistance(G):
        L = np.diag(G.sum(1)) - G; Lp = np.linalg.pinv(L); dg = np.diag(Lp)
        return dg[:, None] + dg[None, :] - 2 * Lp
    def sensitivity(G, L=6):
        Gt = G + np.eye(len(G)); dd = Gt.sum(1); Pn = Gt / np.sqrt(np.outer(dd, dd))
        S = np.zeros_like(G); Q = np.eye(len(G))
        for _ in range(L): Q = Q @ Pn; S += Q
        return S
    for name, G in (("barbell", B), ("barbell + edge (0, 2m-1)", B.copy())):
        if name != "barbell": G[0, 2 * m - 1] = G[2 * m - 1, 0] = 1
        R, S = resistance(G), sensitivity(G)
        i, j = 1, 2 * m - 2                                                # two nodes in opposite cliques
        iu = np.triu_indices(2 * m, 1)
        rank = lambda v: np.argsort(np.argsort(v))
        rho = np.corrcoef(rank(R[iu]), rank(-np.log(S[iu])))[0, 1]
        print(f"{name}: R_eff(1,{j}) = {R[i, j]:.3f} (within a clique {R[1, 2]:.3f}); sensitivity {S[i, j]:.2e} "
              f"(within {S[1, 2]:.3f}); total resistance {R[iu].sum():.1f}; Spearman(R, -log S) over pairs {rho:.2f}")
chapter49_smoothing_squashing_lab()
```

## Expressivity beyond 1-WL, attention, sampling and link prediction

### The Weisfeiler–Leman hierarchy and homomorphism counts

The **$k$-dimensional Weisfeiler–Leman** test colours $k$-tuples of nodes instead of nodes, starting from the isomorphism type of each tuple and refining with the colours of the tuples obtained by replacing one coordinate. Its "folklore" variant $k$-FWL refines the colour of $(u,v)$ (for $k=2$) by the multiset over all $w$ of the pairs of colours $\big(c(u,w),c(w,v)\big)$, which is what makes it see paths of length two between $u$ and $v$; $k$-FWL is as powerful as $(k+1)$-WL. The hierarchy is strict, each level costs $O(n^k)$ memory, and Cai, Fürer and Immerman (1992) constructed, for every $k$, non-isomorphic graphs that $k$-WL cannot distinguish, so no fixed level is a complete isomorphism test. [Cai, Fürer and Immerman, 1992](https://vlsicad.eecs.umich.edu/BK/SAUCY/papers/opt.pdf). Different papers use different tuple-refinement conventions. State the actual refinement rule before comparing the expressiveness of a particular tuple GNN with a WL level. [Morris et al., 2019](https://arxiv.org/abs/1810.02244).

A more practical measure is what a model can **count**. A homomorphism from a pattern $F$ to $G$ is an edge-preserving map of vertices (not necessarily injective), and $\mathrm{hom}(F,G)$ counts them; for example $\mathrm{hom}(P_k,G)=\mathbf 1^\top A^k\mathbf 1$ for the path with $k$ edges and $\mathrm{hom}(C_k,G)=\mathrm{tr}(A^k)$ for the $k$-cycle. Dell, Grohe and Rattan (2018) showed that two graphs are 1-WL-equivalent exactly when they have the same homomorphism counts from every tree, and $k$-WL-equivalent exactly when the counts agree for every pattern of treewidth at most $k$ under the refinement convention in the paper. [Dell, Grohe and Rattan, 2018](https://arxiv.org/abs/1802.08876). Message-passing networks therefore "see" tree-shaped statistics and are blind to cycles beyond what trees reveal. Zhang et al. (2024) made this the basis of a quantitative framework: by their abstract, the **homomorphism expressivity** of an architecture, the set of patterns whose homomorphism counts it can compute, is a complete measure that allows direct comparison between architectures (subgraph GNNs, local and folklore variants) and determines which substructures they can count. Positional and structural encodings add expressivity in the same currency: random-walk encodings $`\big((D^{-1}A)^k\big)_{ii}`$ are normalised closed-walk counts, and Laplacian eigenvectors add spectral information with the sign and basis ambiguities discussed in Q5.

### Static and dynamic attention

In GAT the score is $e_{ij}=\mathrm{LeakyReLU}(a_1^\top Wh_i+a_2^\top Wh_j)$. LeakyReLU is strictly increasing, so for every query $i$ the ranking of keys $j$ is the ranking of $a_2^\top Wh_j$, the same for all queries: GAT computes **static** attention, a single global ordering of neighbours that each node then restricts to its own neighbourhood ([Brody, Alon and Yahav, 2022](https://arxiv.org/abs/2105.14491)). GATv2 moves the nonlinearity inside, $e_{ij}=a^\top\mathrm{LeakyReLU}(W[h_i\Vert h_j])$, which makes the ranking depend on the query; it is a universal approximator of scoring functions in the sense of their paper. The difference matters on tasks where which neighbour is relevant depends on the receiving node.

### What neighbour sampling estimates

Suppose a node has $d$ neighbours with scalar features $x_1,\ldots,x_d$, and we sample exactly $S$ of them uniformly without replacement, with $1\le S\le d$. Write $I_j=1$ if neighbour $j$ is selected and zero otherwise. The estimate of the full mean $\bar x=d^{-1}\sum_jx_j$ is $\widehat x=S^{-1}\sum_j I_jx_j$. Each inclusion probability is $S/d$, so $\mathbb E[\widehat x]=\bar x$. Multiplying the sampled mean by $d$ estimates the full sum.

For $d>1$, let $v_j=x_j-\bar x$ and $\sigma^2=d^{-1}\sum_jv_j^2$. Two distinct neighbours are both included with probability $S(S-1)/(d(d-1))$. Expanding the second moment of $S^{-1}\sum_j I_jv_j$ now gives

```math
\mathop{\mathrm{Var}}\nolimits (\widehat x)
=\frac{1}{S^2}\left[
\frac Sd\sum_j v_j^2+
\frac{S(S-1)}{d(d-1)}\sum_{j\ne k}v_jv_k
\right].
```

The centered features sum to zero, so $\sum_{j\ne k}v_jv_k=-\sum_jv_j^2$. Collecting the coefficients yields $\sigma^2(d-S)/(S(d-1))$. With one neighbour the only possible sample is that neighbour, and the variance is zero.

**Practice.** Two neighbours have features $-1$ and $1$. The full mean is zero, and sampling one uniformly still gives an estimate with mean zero. Now apply ReLU to the result. The full mean followed by ReLU gives zero. The sampled result after ReLU is zero or one with equal probability, giving mean $1/2$. This shows why an unbiased aggregate need not give an unbiased **layer output**, even in the first layer. Later layers can add further sampling and nonlinearities. A fan-out of $(25,10)$ limits the number of visited nodes per seed to at most $1+25+250=276$ before deduplication.

### Link prediction from paths and labels

Classical link-prediction heuristics are path statistics: common neighbours $`(A^2)_{uv}`$; Adamic–Adar $\sum_{w\in N(u)\cap N(v)}1/\log d_w$, which down-weights hubs; and the **Katz index** $`\sum_{\ell\ge1}\beta^\ell(A^\ell)_{uv}=\big[(I-\beta A)^{-1}-I\big]_{uv}`$, convergent for $\beta<1/\rho(A)$. They remain strong baselines. A GNN that embeds nodes independently and scores pairs by $z_u^\top z_v$ cannot represent them in general: nodes that are automorphic (exchanged by a symmetry of the graph) receive identical embeddings from any permutation-equivariant model, so on a hexagon with constant features the pair $(0,1)$, an edge, and the pair $(0,3)$, the opposite node, get the same score. The **labeling trick** (Zhang et al., 2021) marks the two target nodes before message passing, which breaks the symmetry; their theorem states that a node-most-expressive GNN combined with a valid labeling trick is most expressive for links. SEAL, distance encodings and NBFNet are instances. The cost is one message-passing run per query pair or per source node, instead of one run for all nodes.

### Laboratory: beyond 1-WL, static attention, sampling variance and labeling

1-WL failed to distinguish the hexagon from two triangles, while 2-FWL distinguished them. The path homomorphism counts of the two graphs were equal ($(12,12)$, $(24,24)$, $(48,48)$ for paths with 1, 2 and 3 edges), as the tree theorem requires for 1-WL-equivalent graphs, while the cycle counts were $(0,12)$ for $C_3$, $(36,36)$ for $C_4$ and $(0,60)$ for $C_5$. With random parameters, GAT chose the same top-ranked key for all 12 queries; GATv2 chose 6 different keys. Sampling 10 of 50 neighbours 200,000 times gave a bias of $+0.0004$ and a variance of 0.05939 against the formula's 0.05968. On a random graph the Katz index of pair $(0,1)$ was 0.1396 by both the closed form and the truncated series. On the hexagon with constant features, the embeddings of nodes 1 and 3 were identical; after labelling node 0, three propagation steps gave scores 0.2222 for $(0,1)$ and 0.0741 for $(0,3)$.

```python
def chapter49_expressivity_lab():
    import numpy as np
    def cycle_adj(n, off=0, N=None):
        A = np.zeros((N or n, N or n))
        for i in range(n): A[off + i, off + (i + 1) % n] = A[off + (i + 1) % n, off + i] = 1
        return A
    hexagon = cycle_adj(6); triangles = cycle_adj(3, 0, 6) + cycle_adj(3, 3, 6)
    def share_colors(signatures):
        all_signatures = sorted({value for graph in signatures for value in graph.values()})
        labels = {signature: i for i, signature in enumerate(all_signatures)}
        return [{node: labels[value] for node, value in graph.items()} for graph in signatures]

    def wl1_distinguishes(graphs, iterations=6):
        colors = [dict.fromkeys(range(len(graph)), 0) for graph in graphs]
        for _ in range(iterations):
            signatures = [
                {v: (color[v], tuple(sorted(color[u] for u in np.flatnonzero(graph[v]))))
                 for v in range(len(graph))}
                for graph, color in zip(graphs, colors)
            ]
            colors = share_colors(signatures)
            if sorted(colors[0].values()) != sorted(colors[1].values()):
                return True
        return False

    def fwl2_distinguishes(graphs, iterations=6):
        initial = [
            {(u, v): (u == v, bool(graph[u, v])) for u in range(len(graph)) for v in range(len(graph))}
            for graph in graphs
        ]
        colors = share_colors(initial)
        for _ in range(iterations):
            signatures = [
                {(u, v): (color[u, v],
                          tuple(sorted((color[u, w], color[w, v]) for w in range(len(graph)))))
                 for u, v in color}
                for graph, color in zip(graphs, colors)
            ]
            colors = share_colors(signatures)
            if sorted(colors[0].values()) != sorted(colors[1].values()):
                return True
        return False

    pair = (hexagon, triangles)
    assert not wl1_distinguishes(pair)
    assert fwl2_distinguishes(pair)
    assert wl1_distinguishes((hexagon, np.zeros_like(hexagon)))
    relabeling = [3, 5, 0, 4, 1, 2]
    permuted_hexagon = hexagon[np.ix_(relabeling, relabeling)]
    assert not fwl2_distinguishes((hexagon, permuted_hexagon))
    print("1-WL leaves the graph pair unresolved; 2-FWL distinguishes it.")
    # Homomorphism counts: paths (trees) agree, cycles differ.
    one = np.ones(6)
    paths = [(int(one @ np.linalg.matrix_power(hexagon, k) @ one), int(one @ np.linalg.matrix_power(triangles, k) @ one)) for k in (1, 2, 3)]
    cycles = [(int(np.trace(np.linalg.matrix_power(hexagon, k))), int(np.trace(np.linalg.matrix_power(triangles, k)))) for k in (3, 4, 5)]
    print("hom(path with k edges): (hexagon, triangles) for k=1,2,3:", paths, "| hom(C_k) for k=3,4,5:", cycles)

    # GAT ranks keys identically for every query; GATv2 does not.
    rng = np.random.default_rng(4903)
    H = rng.normal(size=(12, 4)); W = rng.normal(size=(4, 6)); a = rng.normal(size=12)
    lrelu = lambda z: np.where(z > 0, z, 0.2 * z)
    Wh = H @ W
    gat = lrelu((Wh @ a[:6])[:, None] + (Wh @ a[6:])[None, :])        # e_ij for query i, key j
    W2 = rng.normal(size=(8, 6)); a2 = rng.normal(size=6)
    gat2 = np.array([[a2 @ lrelu(np.concatenate([H[i], H[j]]) @ W2) for j in range(12)] for i in range(12)])
    print("distinct top-ranked key over 12 queries: GAT", len(set(gat.argmax(1))), "| GATv2", len(set(gat2.argmax(1))))

    # Neighbour sampling: the sampled mean is unbiased with variance (sigma^2 / S) (d - S) / (d - 1).
    d, S = 50, 10; vals = rng.normal(size=d); sig2 = vals.var()
    est = np.array([vals[rng.choice(d, S, replace=False)].mean() for _ in range(200000)])
    print(f"sampled mean of {S} of {d} neighbours: bias {est.mean() - vals.mean():+.4f}, variance {est.var():.5f} "
          f"vs formula {sig2 / S * (d - S) / (d - 1):.5f}")
    print("neighbourhood explosion: fan-outs (25, 10) touch at most", 1 + 25 + 25 * 10, "nodes per seed; (25, 10, 10):", 1 + 25 + 250 + 2500)

    # Link heuristics as path counts; Katz closed form; labeling trick on automorphic nodes.
    G = (rng.random((15, 15)) < 0.25).astype(float); G = np.triu(G, 1); G = G + G.T
    beta = 0.5 / np.abs(np.linalg.eigvalsh(G)).max()
    katz = np.linalg.inv(np.eye(15) - beta * G) - np.eye(15)
    series = sum(beta ** l * np.linalg.matrix_power(G, l) for l in range(1, 60))
    deg = G.sum(1); aa = (G / np.log(np.maximum(deg, 2))[None, :]) @ G
    u, v = 0, 1
    print(f"pair (0,1): common neighbours {int((G @ G)[u, v])}, Adamic-Adar {aa[u, v]:.3f}, Katz {katz[u, v]:.4f} "
          f"(series {series[u, v]:.4f})")
    Pn = (hexagon + np.eye(6)) / 3.0
    plain = np.linalg.matrix_power(Pn, 3) @ np.ones(6)                    # constant features: all nodes identical
    marked = np.linalg.matrix_power(Pn, 3) @ np.eye(6)[0]               # label the source node 0
    print("hexagon, constant features: embeddings of nodes 1 and 3 equal:", np.isclose(plain[1], plain[3]),
          "| with node 0 labelled: score(0,1) =", round(marked[1], 4), "score(0,3) =", round(marked[3], 4))
chapter49_expressivity_lab()
```

## Euclidean equivariance: representations, completeness and conservative forces

### What distances determine

Suppose the rows of $X$ contain labelled points $x_i\in\mathbb R^3$, and we know every squared distance $`D^{(2)}_{ij}=\Vert x_i-x_j\Vert^2`$. Translate the cloud to have mean zero. If $\mathbf 1$ is the column of ones, $J=I-\mathbf 1\mathbf 1^\top/n$ subtracts the mean from each coordinate column, so $X_c=JX$ is the centred point matrix. Write $`a_i=\Vert(X_c)_i\Vert^2`$. Expanding the squared distance gives

```math
D^{(2)}=a\mathbf 1^\top+\mathbf 1a^\top-2X_cX_c^\top.
```

Since $J\mathbf 1=0$ and $JX_c=X_c$, multiplying by $J$ on both sides kills the first two terms. Thus $G=-JD^{(2)}J/2=X_cX_c^\top$ is the Gram matrix of centred dot products. It has at most three positive eigenvalues. Scale its eigenvectors by the square roots of those eigenvalues to recover coordinates, adding zero columns when the points lie in a lower-dimensional space. This is classical multidimensional scaling. Any rotation or reflection leaves the Gram matrix intact, so the distances determine the cloud only up to those transformations and translation.

For example, consider the origin and the three unit coordinate vectors. Reflect their first coordinate. All distances stay the same, but the signed volume of their ordered tetrahedron changes from $1/6$ to $-1/6$. The determinant of the three displacement vectors multiplies by $\det R$, so proper rotations preserve that sign while reflections reverse it. A distance-only representation cannot predict this signed target. It can still predict the unsigned volume.

Message-passing models use distances only inside a cutoff and aggregate them into local multisets, and that is not complete: Pozdnyakov et al. (2020) produced counterexamples to the belief that three-body descriptors (distances and angles of neighbour pairs) uniquely specify an atom's environment: distinct configurations that any model using three- or even four-body features maps to identical results. Summing many atom-centred contributions into a global energy mitigates the deficiency without removing it (from their abstract). This is one argument for higher **body order** and for equivariant features that carry orientation.

### Irreducible representations and tensor products

Equivariant networks for 3D data organise features by how they rotate. The irreducible representations of SO(3) are indexed by the degree $\ell=0,1,2,\dots$ with dimension $2\ell+1$: scalars, vectors, symmetric traceless matrices and so on, and the spherical harmonics $Y_\ell(\hat r)$ of a direction transform by the degree-$`\ell`$ Wigner matrix $D^{(\ell)}(R)$. The product of two features of degrees $\ell_1$ and $\ell_2$ decomposes into degrees $\vert\ell_1-\ell_2\vert,\dots,\ell_1+\ell_2$, with the change of basis given by **Clebsch–Gordan coefficients**; this tensor product is the only bilinear equivariant operation, and it is the core of Tensor Field Networks, NequIP and MACE. The smallest example is two vectors: $u\otimes v$ (9 numbers) splits into $u\cdot v$ ($\ell=0$, invariant), $u\times v$ ($\ell=1$) and the symmetric traceless part of $uv^\top$ ($\ell=2$), and $9=1+3+5$. Under an improper orthogonal map (a reflection), the cross product picks up the determinant's sign: it is a pseudovector, so O(3)-equivariant networks track parity in addition to degree. NequIP (Batzner et al., 2021) builds messages as tensor products of neighbour features with $R(r_{ij})Y_\ell(\hat r_{ij})$ for a learned radial function $R$. MACE (Batatia et al., 2022) forms, at each atom, a basis of single neighbour contributions and takes symmetrised tensor powers of it, which yields many-body correlations of high order inside a single layer rather than through depth. Tensor products cost $O(L^6)$ for maximal degree $L$ in the direct implementation; rotating each edge onto a fixed axis reduces SO(3) convolutions to SO(2) ones of cost $O(L^3)$ [Passaro and Zitnick, 2023](https://proceedings.mlr.press/v202/passaro23a.html), which is what made EquiformerV2's higher degrees affordable.

### Conservative and direct forces

A force field obtained as $F=-\nabla E$ of an invariant energy has a symmetric Jacobian (minus the Hessian of $E$), does zero work around any closed loop in configuration space, and conserves total energy in molecular dynamics up to integration error. A network that predicts forces directly as equivariant outputs saves the backward pass but has none of these properties: equivariance does not imply integrability. Fu et al. (2025) proposed, per their abstract, to test interatomic potentials on their ability to conserve energy in molecular dynamics, observed that lower held-out errors did not always translate into better physical property predictions, found improved correlations for models that pass the test, and built eSEN on these observations. The scale of the field changed in 2025: UMA (Wood et al., 2025) was trained on about half a billion 3D atomic structures across molecules, materials and catalysts, fitted empirical scaling laws, and uses a mixture of linear experts so that a 1.4-billion-parameter model has about 50 million active parameters per structure (from the abstract).

### Laboratory: MDS completeness, the $1\otimes1$ decomposition and non-conservative forces

Classical MDS reconstructed ten random 3D points from their distance matrix (Gram rank 3) with a residual of $1.2\times10^{-15}$ after the best orthogonal alignment, which here happened to be a rotation. For two random vectors, the dot product was invariant, the cross product rotated with an error of $2.8\times10^{-16}$ under a rotation, and under rotation composed with inversion it matched $\det(M)Mc$ to $2.8\times10^{-16}$ but missed $Mc$ by 2.0, the pseudovector sign; the symmetric traceless part matched $MSM^\top$ to $10^{-16}$ in both cases. A force field computed as the gradient of a many-body invariant energy had a relative Jacobian asymmetry of $3.9\times10^{-6}$ (finite-difference error) and did work $-3.4\times10^{-10}$ around a closed loop, while a direct, rotation-equivariant force field with density-dependent weights had asymmetry 0.16 and did work $-0.142$ around the same loop.

```python
def chapter49_euclidean_lab():
    import numpy as np
    rng = np.random.default_rng(4904)
    # 1. The full distance matrix determines a point cloud up to E(3): classical MDS, then Procrustes against the original.
    X = rng.normal(size=(10, 3))
    D2 = ((X[:, None] - X[None]) ** 2).sum(-1)
    J = np.eye(10) - 1 / 10
    Gram = -0.5 * J @ D2 @ J
    w, V = np.linalg.eigh(Gram); Y = V[:, -3:] * np.sqrt(w[-3:])
    Xc = X - X.mean(0); U, _, Vt = np.linalg.svd(Y.T @ Xc); R = U @ Vt          # orthogonal map aligning Y to X
    print(f"MDS from distances: rank of Gram {np.sum(w > 1e-9)}, residual after the best orthogonal map {np.abs(Y @ R - Xc).max():.1e}, "
          f"det of that map {np.linalg.det(R):+.0f}")
    # 2. Tensor product of two vectors = scalar (l=0) + vector (l=1) + symmetric traceless (l=2).
    u, v = rng.normal(size=3), rng.normal(size=3)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    Rot = Q * np.sign(np.linalg.det(Q)); Ref = -Rot                                  # a rotation and an improper map
    def parts(a, b):
        T = np.outer(a, b); sym = (T + T.T) / 2
        return a @ b, np.cross(a, b), sym - np.trace(sym) / 3 * np.eye(3)
    for name, M in (("rotation", Rot), ("rotation x inversion", Ref)):
        s0, s1, s2 = parts(u, v); r0, r1, r2 = parts(M @ u, M @ v)
        print(f"{name}: l=0 invariant {np.isclose(r0, s0)}; l=1 error vs M c {np.abs(r1 - M @ s1).max():.1e}, "
              f"vs det(M) M c {np.abs(r1 - np.linalg.det(M) * M @ s1).max():.1e}; l=2 error vs M S M^T {np.abs(r2 - M @ s2 @ M.T).max():.1e}")
    # 3. Conservative vs direct forces: Jacobian symmetry and work around a closed loop in configuration space.
    n = 5; x0 = rng.normal(size=(n, 3))
    def energy(x):
        r = np.linalg.norm(x[:, None] - x[None], axis=-1) + np.eye(n)
        rho = np.exp(-r).sum(1) - np.exp(-1.0)                                # many-body density term
        return np.sum(np.triu(np.exp(-r) / r, 1)) + 0.3 * np.sum(rho ** 2)
    def grad_force(x, h=1e-6):
        g = np.zeros_like(x)
        for idx in np.ndindex(x.shape):
            e = np.zeros_like(x); e[idx] = h; g[idx] = -(energy(x + e) - energy(x - e)) / (2 * h)
        return g
    def direct_force(x):                                                      # equivariant but not a gradient
        diff = x[:, None] - x[None]; r = np.linalg.norm(diff, axis=-1) + np.eye(n)
        rho = np.exp(-r).sum(1)
        return ((np.exp(-r) * rho[None, :] / r)[:, :, None] * diff).sum(1)
    def jac_asym(F, x, h=1e-5):
        Jm = np.zeros((x.size, x.size))
        for k in range(x.size):
            e = np.zeros(x.size); e[k] = h
            Jm[:, k] = ((F((x.ravel() + e).reshape(x.shape)) - F((x.ravel() - e).reshape(x.shape))) / (2 * h)).ravel()
        return np.abs(Jm - Jm.T).max() / np.abs(Jm).max()
    dirs = rng.normal(size=(2, n, 3))
    def loop_work(F, steps=2000):
        t = np.linspace(0, 2 * np.pi, steps + 1)
        path = x0[None] + 0.3 * (np.cos(t)[:, None, None] * dirs[0] + np.sin(t)[:, None, None] * dirs[1])
        return sum(np.sum(F((path[k] + path[k + 1]) / 2) * (path[k + 1] - path[k])) for k in range(steps))
    for name, F in (("gradient of an invariant energy", grad_force), ("direct equivariant force", direct_force)):
        print(f"{name}: relative Jacobian asymmetry {jac_asym(F, x0):.1e}; work around a closed loop {loop_work(F, 400):+.2e}")
    Qr, _ = np.linalg.qr(rng.normal(size=(3, 3))); t = rng.normal(size=3)
    print("direct force is still rotation-equivariant:", np.allclose(direct_force(x0 @ Qr.T + t), direct_force(x0) @ Qr.T))
chapter49_euclidean_lab()
```

## Research state, 2023–2026

Three corrections to the 2020–2022 picture recur in current interviews. First, benchmarks: the long-range gap between Transformers and message passing largely disappeared under tuned baselines (Tönshoff et al., 2023), and Platonov et al. (2023) found duplicate nodes in the popular heterophilous datasets Squirrel and Chameleon, which leak between training and test sets; on new heterophilous benchmarks, standard GNNs almost always outperformed the specialised architectures (from their abstract). Claims that a new architecture fixes heterophily or over-squashing should be checked against these baselines. Second, expressivity is now measured quantitatively, by homomorphism and substructure counts, rather than only by position in the WL hierarchy. Third, the most consequential applications of geometric deep learning in 2024–2026 are interatomic potentials and biomolecular structure: universal potentials trained on hundreds of millions of structures (UMA), the conservative-force criterion (eSEN), and structure-prediction systems; AlphaFold 3 ([Abramson et al., 2024](https://www.nature.com/articles/s41586-024-07487-w)) replaced AlphaFold 2's equivariant structure module with a diffusion model over raw atom coordinates, relying on data augmentation rather than architectural equivariance, a reminder that built-in symmetry is a design choice weighed against scale. Graph foundation models, pretrained across graphs and transferred to new ones, are argued for by Mao et al. (2024), who frame the central difficulty as positive transfer across very different graphs and propose to build a "graph vocabulary" of transferable units; whether pretrained graph models transfer across domains as reliably as language models do is still open. Systems for training GNNs on industrial graphs are treated in Chapter 83.

### Relabel nodes and carry the edges along

Suppose node 0 has feature 2 and sends it to node 1. Node 2 has feature 11 and sends it to node 1 as well. Swapping the feature rows for nodes 0 and 1 without changing the edge list replaces one of node 1's inputs. That describes a different graph signal. A permutation test should permute the feature rows, both endpoints of every edge, and the expected output rows. As a negative control, keep the old edge list after permuting features. This control should fail on an asymmetric fixture. Testing only identical features can hide the bug.

Adding a self-loop to an isolated vertex gives it degree one. Under symmetric degree normalization its self-message then has weight one. Its feature survives this propagation step. With no self-loop and an empty incoming set, summed propagation returns zero. Both are well-defined conventions. A disconnected graph batch can list its nodes in any order if every edge uses the corresponding node indices and the graph-level reduction groups by graph ID.

For a geometric example, let two points have energy $E=\frac12(\Vert r_1-r_0\Vert-\ell_0)^2$, where $\ell_0$ is their preferred separation. Put them at $(0,0,0)$ and $(2,0,0)$ with $\ell_0=1$. The energy is $1/2$. Moving the second point away increases the energy, so the negative gradient on it points toward the first point. Differentiating gives forces $(1,0,0)$ and $(-1,0,0)$. Translation leaves the force vectors unchanged, while rotation rotates them with the points. Distances also stay fixed after reflection. An oriented quantity such as signed volume can change under reflection. Pick the symmetry group to match the output.

### Laboratory: sparse messages, segmented attention and a reflected cloud

```python
import numpy as np
import torch

source = torch.tensor([0, 2, 1, 0])
destination = torch.tensor([1, 1, 2, 1])
weights = torch.tensor([0.125, 0.75, 1., 0.125], dtype=torch.float64)
features = torch.tensor([[2., 1.], [5., -4.], [11., 3.], [17., 9.]],
                        dtype=torch.float64, requires_grad=True)

def sum_messages(node_features, source, destination, weights):
    messages = weights[:, None] * node_features[source]
    return torch.zeros_like(node_features).index_add(0, destination, messages)

sparse = sum_messages(features, source, destination, weights)
dense_weights = torch.zeros((4, 4), dtype=features.dtype)
for sender, receiver, weight in zip(source, destination, weights):
    dense_weights[receiver, sender] += weight
dense = dense_weights @ features
torch.testing.assert_close(sparse, dense)
torch.testing.assert_close(sparse[:, 0], features.new_tensor([0., 8.75, 5., 0.]))
torch.testing.assert_close(
    torch.autograd.grad(sparse.square().sum(), features)[0],
    torch.autograd.grad(dense.square().sum(), features)[0],
)
order = torch.tensor([3, 0, 2, 1])
relabel = torch.argsort(order)
permuted = sum_messages(features[order], relabel[source], relabel[destination], weights)
torch.testing.assert_close(permuted, sparse[order])
negative_control = sum_messages(features[order], source, destination, weights)
assert not torch.allclose(negative_control, sparse[order])


def attention_messages(node_features, source, destination, logits):
    node_count = len(node_features)
    # The detached shift cancels within each softmax and improves stability.
    maxima = logits.new_full((node_count,), -torch.inf)
    maxima = maxima.scatter_reduce(0, destination, logits.detach(), reduce="amax")
    numerator = (logits - maxima[destination]).exp()
    denominator = logits.new_zeros(node_count).index_add(0, destination, numerator)
    return sum_messages(node_features, source, destination, numerator / denominator[destination])

logits = torch.tensor([1000., 1002., -1000., 1001.],
                      dtype=features.dtype, requires_grad=True)
actual = attention_messages(features, source, destination, logits)
reference = []
for node in range(len(features)):
    edges = destination == node
    if edges.any():
        coefficients = torch.softmax(logits[edges], dim=0)
        reference.append(coefficients @ features[source[edges]])
    else:
        reference.append(torch.zeros_like(features[node]))
reference = torch.stack(reference)
torch.testing.assert_close(actual, reference)
torch.testing.assert_close(
    torch.autograd.grad(actual.square().sum(), logits)[0],
    torch.autograd.grad(reference.square().sum(), logits)[0],
)
torch.testing.assert_close(actual[[0, 3]], torch.zeros_like(actual[[0, 3]]))
extra_nodes = features.new_tensor([[8., 2.], [3., 1.]])
combined = attention_messages(
    torch.cat((features, extra_nodes)),
    torch.cat((source, source.new_tensor([4]))),
    torch.cat((destination, destination.new_tensor([5]))),
    torch.cat((logits, logits.new_tensor([10000.]))),
)
torch.testing.assert_close(combined[:4], actual)
torch.testing.assert_close(combined[5], extra_nodes[0])

positions = np.vstack((np.zeros(3), np.eye(3)))
reflected = positions @ np.diag([-1., 1., 1.])
squared_distances = lambda x: ((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=-1)
d2 = squared_distances(positions)
np.testing.assert_allclose(squared_distances(reflected), d2)
center = np.eye(4) - np.ones((4, 4)) / 4
gram = -0.5 * center @ d2 @ center
eigenvalues, eigenvectors = np.linalg.eigh(gram)
recovered = eigenvectors[:, -3:] * np.sqrt(eigenvalues[-3:])
np.testing.assert_allclose(squared_distances(recovered), d2, atol=1e-14)
volume = lambda x: np.linalg.det(x[1:] - x[0]) / 6
np.testing.assert_allclose([volume(positions), volume(reflected)], [1 / 6, -1 / 6])
points = torch.tensor([[0., 0., 0.], [2., 0., 0.]], dtype=torch.float64, requires_grad=True)

def spring_energy(points):
    distance = torch.linalg.vector_norm(points[1] - points[0])
    return (distance - 1).square() / 2

def spring_force(points):
    return -torch.autograd.grad(spring_energy(points), points)[0]

force = spring_force(points)
torch.testing.assert_close(force, points.new_tensor([[1., 0., 0.], [-1., 0., 0.]]))
R = points.new_tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
torch.testing.assert_close(spring_force(points @ R.T + 7), force @ R.T)
torch.testing.assert_close(spring_force(points + 7), force)
direction = torch.zeros_like(points)
direction[1, 0] = 1
with torch.no_grad():
    numerical = -(spring_energy(points + 1e-5 * direction)
                  - spring_energy(points - 1e-5 * direction)) / (2e-5)
    torch.testing.assert_close(numerical, force[1, 0])
print("Sparse aggregation, segmented attention, gradients and distance reconstruction passed.")
```

## Implementation laboratory

```python
import torch, torch.nn as nn, torch.nn.functional as F, math
torch.manual_seed(0); torch.set_default_dtype(torch.float64)

def gcn_norm(edge_index, N):
    loops = torch.arange(N); ei = torch.cat([edge_index, torch.stack([loops, loops])], 1)
    deg = torch.zeros(N).index_add_(0, ei[1], torch.ones(ei.shape[1]))
    return ei, deg[ei[0]].rsqrt() * deg[ei[1]].rsqrt()
def propagate(x, ei, w):                                   # sum_j w_ij x_j via gather + scatter-add
    return torch.zeros_like(x).index_add_(0, ei[1], x[ei[0]] * w[:, None])
class GCN(nn.Module):
    def __init__(s, fin, hid, out): super().__init__(); s.l1, s.l2 = nn.Linear(fin, hid), nn.Linear(hid, out)
    def forward(s, x, edge_index):
        ei, w = gcn_norm(edge_index, x.shape[0]); return s.l2(propagate(F.relu(s.l1(propagate(x, ei, w))), ei, w))

two_edges = torch.tensor([[0, 1], [1, 0]])
nodes = torch.tensor([[2.], [6.], [10.]])
with_loops, loop_weights = gcn_norm(two_edges, 3)
torch.testing.assert_close(propagate(nodes, with_loops, loop_weights),
                           torch.tensor([[4.], [4.], [10.]]))

# 1. Permutation equivariance of GCN.
N = 10; E = torch.randint(0, N, (2, 30)); E = torch.cat([E, E.flip(0)], 1)          # undirected
X = torch.randn(N, 4); model = GCN(4, 8, 3)
perm = torch.randperm(N); inv = torch.empty_like(perm); inv[perm] = torch.arange(N)
out_p = model(X[perm], inv[E])                                                  # relabel node i -> inv[i]
print("GCN permutation equivariance error:", (out_p - model(X, E)[perm]).abs().max().item())

# 2. Expressivity: 6-cycle vs two triangles (both 2-regular) are indistinguishable by 1-WL / any MPNN;
#    sum vs mean on multisets: {a, b} vs {a, a, b, b}.
def cycle(n, off=0): return [(off + i, off + (i + 1) % n) for i in range(n)]
def to_ei(edges): e = torch.tensor(edges).T; return torch.cat([e, e.flip(0)], 1)
g1, g2 = to_ei(cycle(6)), to_ei(cycle(3) + cycle(3, 3)); X1 = torch.ones(6, 4)
r1, r2 = model(X1, g1).sum(0), model(X1, g2).sum(0)
print("GCN readout, 6-cycle vs two triangles, difference:", (r1 - r2).abs().max().item())
a, b = torch.tensor([1., 0.]), torch.tensor([0., 1.])
print("mean({a,b}) == mean({a,a,b,b}):", torch.equal(torch.stack([a, b]).mean(0), torch.stack([a, a, b, b]).mean(0)),
      "| sum distinguishes:", not torch.equal(torch.stack([a, b]).sum(0), torch.stack([a, a, b, b]).sum(0)))

# 3. Over-smoothing: normalized Dirichlet energy of A_hat^k X decays with k.
N = 200; p_in, p_out = 0.08, 0.01; lab = torch.arange(N) % 2
P = torch.where(lab[:, None] == lab[None, :], p_in, p_out); Adj = (torch.rand(N, N) < P).double().triu(1); Adj = Adj + Adj.T
ei = Adj.nonzero().T; eiN, wN = gcn_norm(ei, N)
Ahat = torch.zeros(N, N); Ahat[eiN[1], eiN[0]] = wN; L = torch.eye(N) - Ahat              # normalized Laplacian with self-loops
Xs = torch.randn(N, 16) + 1.0 * lab[:, None]
for k in (0, 1, 2, 4, 8, 16, 32, 64):
    Z = Xs.clone()
    for _ in range(k): Z = propagate(Z, eiN, wN)
    Zn = Z / Z.norm(dim=0, keepdim=True)
    print(f"k={k:2d}: normalized Dirichlet energy {torch.trace(Zn.T @ L @ Zn).item():9.4f}")

# 4. Homophily vs heterophily: 2-layer GCN vs MLP on a two-block stochastic block model with noisy features.
def train_eval(model_fn, Adj, feats, labels, use_graph, epochs=200):
    ei = Adj.nonzero().T; idx = torch.randperm(len(labels)); tr, te = idx[:len(idx) // 2], idx[len(idx) // 2:]
    m = model_fn(); opt = torch.optim.Adam(m.parameters(), lr=0.01, weight_decay=5e-4)
    for _ in range(epochs):
        out = m(feats, ei) if use_graph else m(feats)
        loss = F.cross_entropy(out[tr], labels[tr]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): out = m(feats, ei) if use_graph else m(feats)
    return (out[te].argmax(1) == labels[te]).double().mean().item()
for name, (pi, po) in (("homophilous", (0.08, 0.01)), ("heterophilous", (0.01, 0.08))):
    torch.manual_seed(1)
    P = torch.where(lab[:, None] == lab[None, :], pi, po); Adj = (torch.rand(N, N) < P).double().triu(1); Adj = Adj + Adj.T
    feats = torch.randn(N, 16) + 0.4 * lab[:, None]
    h = (lab[Adj.nonzero()[:, 0]] == lab[Adj.nonzero()[:, 1]]).double().mean().item()
    acc_g = train_eval(lambda: GCN(16, 32, 2), Adj, feats, lab, True)
    acc_m = train_eval(lambda: nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 2)), Adj, feats, lab, False)
    print(f"{name}: edge homophily {h:.2f}; test accuracy GCN {acc_g:.2f}, MLP {acc_m:.2f}")

# 5. EGNN layer: E(3) equivariance of coordinates, invariance of features; forces from an invariant energy.
class EGNN(nn.Module):
    def __init__(s, f):
        super().__init__(); s.phi_e = nn.Sequential(nn.Linear(2 * f + 1, 32), nn.SiLU(), nn.Linear(32, 16))
        s.phi_x = nn.Linear(16, 1); s.phi_h = nn.Sequential(nn.Linear(f + 16, 32), nn.SiLU(), nn.Linear(32, f))
    def forward(s, h, x):
        n = h.shape[0]; i, j = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij"); msk = i != j; i, j = i[msk], j[msk]
        d2 = ((x[i] - x[j]) ** 2).sum(-1, keepdim=True); m = s.phi_e(torch.cat([h[i], h[j], d2], -1))
        x_new = x.index_add(0, i, (x[i] - x[j]) * s.phi_x(m) / (n - 1))
        return s.phi_h(torch.cat([h, torch.zeros(n, 16).index_add(0, i, m)], -1)), x_new
egnn = EGNN(5); h0, x0 = torch.randn(7, 5), torch.randn(7, 3)
Q, _ = torch.linalg.qr(torch.randn(3, 3)); t = torch.randn(3)                  # random orthogonal (possibly a reflection)
h1, x1 = egnn(h0, x0); h2, x2 = egnn(h0, x0 @ Q.T + t)
print(f"EGNN: feature invariance error {(h1 - h2).abs().max().item():.1e}, coordinate equivariance error {(x2 - (x1 @ Q.T + t)).abs().max().item():.1e}")
def energy(x): h, xx = egnn(h0, x); return h.sum() + 0.1 * ((xx[:, None] - xx[None]) ** 2).sum()
xr = x0.clone().requires_grad_(); F0 = -torch.autograd.grad(energy(xr), xr)[0]
xq = (x0 @ Q.T + t).requires_grad_(); Fq = -torch.autograd.grad(energy(xq), xq)[0]
print(f"forces from invariant energy rotate with the input: error {(Fq - F0 @ Q.T).abs().max().item():.1e}")

# 6. Deep Sets / PointNet: invariant to point order.
phi, rho = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 32)), nn.Linear(32, 4)
pts = torch.randn(50, 3)
print("DeepSets invariance error:", (rho(phi(pts).sum(0)) - rho(phi(pts[torch.randperm(50)]).sum(0))).abs().max().item(),
      "| PointNet (max-pool):", (rho(phi(pts).max(0).values) - rho(phi(pts[torch.randperm(50)]).max(0).values)).abs().max().item())
```

**Measured results.** The GCN's output on permuted inputs equalled the permuted output exactly. Its sum readout was identical for the 6-cycle and the two triangles with constant features, as the 1-WL bound predicts. Mean aggregation confused $`\lbrace a,b\rbrace`$ with $`\lbrace a,a,b,b\rbrace`$, and sum distinguished them. On a 200-node two-block graph, the Dirichlet energy of column-normalized features under the normalized Laplacian $I-\hat A$ fell from 10.0 to 2.97 after one propagation, 0.20 after 8, 0.0002 after 32, and below $10^{-4}$ after 64, which is over-smoothing. With noisy features (class mean shift 0.4 in 16 dimensions), a 2-layer GCN reached test accuracy 1.00 on both the homophilous graph (edge homophily 0.89) and the heterophilous one (0.10), while the MLP reached 0.79 on both. The heterophilous result illustrates the caveat above: with two classes, opposite-class neighbourhoods are informative. The EGNN layer's features were invariant and its coordinates equivariant under a random orthogonal transformation plus translation to $10^{-15}$, and forces from an invariant energy rotated with the input to $1.7\times10^{-15}$. Deep Sets and PointNet outputs were invariant to point order up to rounding.

## Interview questions with model answers

**"Derive the GCN layer from spectral graph convolution."** A spectral filter is a function of the Laplacian. Restricting it to a first-order polynomial gives a one-hop localized filter. Tying the parameters, adding self-loops, and symmetric normalization give $\tilde D^{-1/2}\tilde A\tilde D^{-1/2}HW$.

**"How expressive are message-passing GNNs?"** At most as powerful as the 1-WL isomorphism test, and equal to it with injective (sum-based) aggregation as in GIN. They cannot distinguish, for example, a 6-cycle from two triangles with identical features, or count triangles in general.

**"Why do deep GCNs perform worse?"** Over-smoothing: repeated normalized averaging is a low-pass filter that drives node features toward the same direction, so classes become indistinguishable. Over-squashing also compresses long-range information through bottlenecks.

**"Your GCN underperforms an MLP. Why?"** The graph may be heterophilous in a way that makes neighbourhoods of different classes look alike, so neighbour averaging mixes classes. Heterophily alone is not sufficient: if neighbourhood label distributions still differ by class, a GCN can exploit them. Other possible causes are noisy or irrelevant edges, test edges or labels leaking into training in the wrong direction (check the split), or over-smoothing. Measure homophily, and try ego–neighbour separation or higher-order aggregation.

**"How do you predict forces with a neural network so that they are physically consistent?"** Predict a rotation- and translation-invariant energy and take forces as the negative gradient. Forces are then equivariant and conservative by construction.

**"How would you train a GNN on a graph with a billion edges?"** Use mini-batching with neighbour or subgraph sampling (with variance-correcting normalization), precomputed propagation for simple models, graph partitioning across machines, and feature stores on CPU or SSD with caching of hot nodes.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. GNN questions test symmetry arguments and the expressiveness limits of message passing, and, in applied settings, the leakage traps of graph data.

**Q1 (math). "Show that a message-passing layer with sum aggregation is permutation-equivariant, and explain why sum is more expressive than mean or max."** A layer computes $h_v'=\phi(h_v,\sum_{u\in N(v)}\psi(h_v,h_u))$. Relabelling the nodes by a permutation $\pi$ permutes the node features and the adjacency consistently, and the neighbourhood of $\pi(v)$ in the relabelled graph is $\pi(N(v))$; the sum over a set does not depend on the order of its elements, so $`h'_{\pi(v)}`$ in the relabelled graph equals $`h'_v`$ in the original: the layer commutes with permutations. Expressiveness depends on whether the aggregator is injective on multisets of neighbour features. Mean cannot distinguish $\lbrace a,b\rbrace$ from $\lbrace a,a,b,b\rbrace$, max cannot distinguish $\lbrace a,b\rbrace$ from $\lbrace a,b,b\rbrace$, while a sum of suitably chosen features can distinguish all finite multisets from a countable set (Xu et al., 2019). This is why GIN uses sum aggregation followed by an MLP and matches the power of the 1-WL test (Q2). Mean aggregation is still useful when degree should not matter, for example for normalization across nodes of very different degrees.

**Q2 (depth). "Give two graphs that no message-passing GNN can distinguish."** The 1-dimensional Weisfeiler–Leman (colour-refinement) test repeatedly relabels each node by its colour and the multiset of its neighbours' colours; message-passing GNNs are at most as powerful as this test (Xu et al., 2019; Morris et al., 2019). Two disjoint triangles and a single hexagon are both 2-regular graphs on six nodes: every node has two neighbours, so all nodes get the same colour at every iteration, and the tests, and any message-passing GNN without extra features, produce identical representations, although one graph is connected and the other is not and one contains triangles. Remedies that break the limit are adding structural features (node degrees do not help here, but counts of triangles or cycles do), random or Laplacian positional encodings, higher-order GNNs that pass messages between tuples of nodes, and subgraph-based methods. The laboratory runs colour refinement on both graphs.

**Q3 (math). "Why do deep GCNs over-smooth?"** A GCN layer without nonlinearity multiplies node features by the normalized adjacency $\hat A=D^{-1/2}(A+I)D^{-1/2}$. Its largest eigenvalue is one, with an eigenvector proportional to $D^{1/2}\mathbf{1}$, and the other eigenvalues have magnitude below one for a connected non-bipartite graph. Repeated multiplication therefore converges to the projection onto the top eigenvector: after $k$ layers, features become $\hat A^kX$, whose differences between nodes, other than the degree-dependent scaling, decay like $\vert\lambda_2\vert^k$, where $\lambda_2$ is the second-largest eigenvalue in magnitude. All nodes in a connected component converge to nearly the same representation, which destroys the information needed for node classification. Nonlinearities and weights slow but do not remove this. Remedies are residual connections, jumping knowledge (concatenating representations from all layers), normalization schemes that keep features apart (PairNorm), and fewer layers combined with other ways of reaching distant nodes. Over-smoothing differs from over-squashing, the compression of exponentially growing receptive fields into fixed-size vectors (the short questions above).

**Q4 (debugging). "Your link-prediction GNN has excellent test AUC but fails in production. What leaked?"** In link prediction the model must predict edges it has not seen. If test edges are left in the graph used for message passing, the model sees each test edge through its neighbourhood aggregation and only has to recognize it, which gives near-perfect scores. The correct protocol removes validation and test edges from the message-passing graph (and, for temporal graphs, all edges after the prediction time), uses negative samples that are not trivially easy (random node pairs are mostly far apart; hard negatives within a few hops are more realistic), and, for recommendation-like graphs, splits by time rather than randomly. Feature leakage also occurs when node features were computed using the full graph, for example a degree feature that counts test edges. These are graph-specific versions of the leakage checklist of Chapter 7, Q12.

**Q5 (depth). "Why do Laplacian-eigenvector positional encodings need special handling?"** Eigenvectors of the graph Laplacian give each node coordinates that reflect the graph's large-scale structure, analogous to sinusoidal positions on a path graph, and they break the symmetries that limit message passing (Q2). But eigenvectors are not unique: each is defined only up to sign, and with repeated eigenvalues, up to an arbitrary rotation within the eigenspace. A network that takes them as raw inputs can learn functions that depend on the arbitrary choice, which then fail on a test graph whose solver returned the opposite signs. Remedies are random sign flipping during training (data augmentation), sign-invariant architectures such as SignNet, which apply $\phi(v)+\phi(-v)$, and basis-invariant variants for repeated eigenvalues. Random-walk-based encodings (landing probabilities after $k$ steps) are an alternative without sign ambiguity.

**Q6 (depth). "How do you build a network whose outputs transform correctly under rotations of a molecule?"** Predictions such as energies must be invariant to rotations, translations, and reflections of the coordinates (the group E(3)), and forces must be equivariant: rotating the molecule rotates the forces. Invariant models use only rotation-invariant inputs, such as pairwise distances and angles (SchNet, DimeNet), which guarantees invariance. Equivariant models carry vector or tensor features that rotate with the input: EGNN updates coordinates along relative position vectors $x_i-x_j$ scaled by learned invariant functions, and tensor-field networks and NequIP use spherical harmonics and tensor products to carry higher-order features. Forces are best obtained as the negative gradient of a predicted energy with respect to positions, which guarantees both equivariance and energy conservation (the short questions above). The laboratory checks that a distance-based model is rotation-invariant and that its gradient forces rotate with the input.

**Q7 (math). "Prove that the eigenvalues of the normalised Laplacian lie in $[0,2]$. When is 2 attained, and why does GCN add self-loops?"** With $g=D^{1/2}f$ the Rayleigh quotient is $\tfrac12\sum_{ij}A_{ij}(f_i-f_j)^2/\sum_id_if_i^2$. It is nonnegative, and since $(f_i-f_j)^2\le2f_i^2+2f_j^2$ the numerator is at most $2\sum_id_if_i^2$; equality requires $f_i=-f_j$ on every edge, which is possible exactly on bipartite components. So the propagation operator $I-L_{\mathrm{sym}}$ has eigenvalues in $[-1,1]$ and $-1$ on bipartite graphs, an oscillating mode that repeated propagation does not damp. Adding self-loops averages each node with itself, which moves the bottom of the spectrum away from $-1$ ($[-1/3,1]$ for a 6-cycle in the laboratory) and makes propagation a low-pass filter.

**Q8 (depth). "Why does APPNP not over-smooth while a deep GCN does? Answer with frequency responses."** In the eigenbasis of $\tilde L$, $K$ GCN propagations multiply frequency $\lambda$ by $(1-\lambda)^K$, which vanishes for every $\lambda>0$: only the degree-weighted constant survives. APPNP's fixed point $Z=\alpha(I-(1-\alpha)\tilde P)^{-1}X$ multiplies frequency $\lambda$ by $\alpha/(\alpha+(1-\alpha)\lambda)$, bounded below by a positive constant, because the teleport term re-injects a share $\alpha$ of the input at every step. In the laboratory, the Dirichlet energy after 50 steps was 0.0000 for GCN and 3.05 for APPNP. The cost is a fixed, non-learnable low-pass bias; learnable responses (GPR-GNN, Bernstein or Chebyshev filters) generalise it.

**Q9 (debugging). "A task needs information from distant nodes and adding layers does not help. Is it over-smoothing, over-squashing or something else?"** Separate the mechanisms by measurement. Over-smoothing shows as node representations converging (falling Dirichlet energy or distance to the degree subspace with depth), and it is fixed by residual or teleport terms. Over-squashing shows as small Jacobian sensitivity between the relevant pairs despite enough depth to reach them, concentrated on pairs with high effective resistance; Di Giovanni et al. show that depth does not cure it, width only partly, and topology changes (rewiring guided by resistance or curvature, virtual nodes, global attention) do. Under-reaching (too few layers to connect the pair at all) is checked by hop distance. Before blaming any of them, check the baseline's hyperparameters, as the long-range benchmark reassessment showed that tuned message-passing networks closed most of the reported gap.

**Q10 (math). "Is GAT's attention query-dependent?"** No, in the ranking sense. Its score is a strictly increasing function of $a_1^\top Wh_i+a_2^\top Wh_j$, so for every query the keys are ordered by $a_2^\top Wh_j$ alone; different queries see different subsets of that ordering, restricted to their neighbourhoods, but never a different order. GATv2 applies the nonlinearity before the projection, which makes the ranking depend on $h_i$. In the laboratory, GAT selected one top key for all 12 queries; GATv2 selected six.

**Q11 (depth). "Should an interatomic potential predict forces directly, or as the gradient of an energy?"** A gradient field of an invariant energy is equivariant, has a symmetric Jacobian and does zero work around closed loops, so molecular dynamics with it conserves energy up to integration error. Direct force prediction is cheaper (no backward pass) and can be equivariant by construction, but equivariance does not imply that the field is a gradient; in the laboratory, a direct equivariant field did nonzero work around a closed loop. Fu et al. (2025) proposed energy conservation in MD as a test and reported that models passing it show better correlation between test error and downstream physical properties. Direct heads are still used for pretraining or speed, often followed by conservative fine-tuning.

```python
# Checks for the interview answers of this section.
import numpy as np, torch
rng = np.random.default_rng(0)

# Q1: mean and max aggregation collapse different multisets; sum does not.
a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
for name, agg in (("sum", lambda m: m.sum(0)), ("mean", lambda m: m.mean(0)), ("max", lambda m: m.max(0))):
    m1, m2 = np.array([a, b]), np.array([a, a, b, b]); m3 = np.array([a, b, b])
    print(f"Q1 {name:4s}: {{a,b}} vs {{a,a,b,b}} equal? {np.allclose(agg(m1), agg(m2))};  {{a,b}} vs {{a,b,b}} equal? {np.allclose(agg(m1), agg(m3))}")

# Q2: colour refinement cannot distinguish two triangles from a hexagon.
def wl(adj, iters=4):
    col = [0] * len(adj)
    for _ in range(iters):
        sig = [(col[v], tuple(sorted(col[u] for u in adj[v]))) for v in range(len(adj))]
        lut = {s: i for i, s in enumerate(sorted(set(sig)))}; col = [lut[s] for s in sig]
    return sorted(col)
tri2 = [[1, 2], [0, 2], [0, 1], [4, 5], [3, 5], [3, 4]]; hexa = [[(i - 1) % 6, (i + 1) % 6] for i in range(6)]
print("Q2 WL colour histograms equal:", wl(tri2) == wl(hexa))

# Q3: features converge under repeated normalized-adjacency multiplication.
n = 30; Adj = (rng.random((n, n)) < 0.15).astype(float); Adj = np.triu(Adj, 1); Adj = Adj + Adj.T
for i in range(n): Adj[i, (i + 1) % n] = Adj[(i + 1) % n, i] = 1.0   # a ring makes the graph connected
Adj = Adj + np.eye(n)
d = Adj.sum(1); Ahat = Adj / np.sqrt(np.outer(d, d)); X = rng.standard_normal((n, 4)); top = np.sqrt(d) / np.linalg.norm(np.sqrt(d))
lam = np.sort(np.abs(np.linalg.eigvalsh(Ahat)))[::-1]
for k in (1, 4, 16, 64):
    H = np.linalg.matrix_power(Ahat, k) @ X; resid = H - np.outer(top, top @ H)
    print(f"Q3 k={k:>2}: relative distance from the top-eigenvector subspace {np.linalg.norm(resid) / np.linalg.norm(H):.4f}   (|lambda_2|^k = {lam[1] ** k:.4f})")

# Q6: a distance-based energy is rotation-invariant and its gradient forces rotate with the input.
torch.manual_seed(0); pos = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
def energy(p):
    dists = torch.cdist(p, p) + torch.eye(5, dtype=torch.float64); return (torch.exp(-dists) / dists).triu(1).sum()
Q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
E1 = energy(pos); F1 = -torch.autograd.grad(E1, pos)[0]
pos2 = (pos.detach() @ Q.T).requires_grad_(); E2 = energy(pos2); F2 = -torch.autograd.grad(E2, pos2)[0]
print("Q6 energy change under rotation:", abs(E1.item() - E2.item()), " force equivariance error:", (F2 - F1 @ Q.T).abs().max().item())
```

## Exercises

**Exercise 49.1.** Show that $L=D-A$ is positive semidefinite and that $\mathbf{1}$ is in its null space.

*Solution.* $f^\top Lf=\frac12\sum_{ij}A_{ij}(f_i-f_j)^2\ge0$, and $L\mathbf{1}=D\mathbf{1}-A\mathbf{1}=d-d=0$.

**Exercise 49.2.** Give two non-isomorphic graphs that 1-WL cannot distinguish.

*Solution.* A 6-cycle and two disjoint triangles. Every node has degree 2 and identical features, so all colours remain equal at every iteration.

**Exercise 49.3.** Prove that sum readout of permutation-equivariant node features is permutation-invariant.

*Solution.* $\mathbf{1}^\top(PH)=(P^\top\mathbf{1})^\top H=\mathbf{1}^\top H$, because a permutation matrix maps the all-ones vector to itself.

**Exercise 49.4.** Why must test edges be removed from the message-passing graph when evaluating link prediction?

*Solution.* Otherwise the model aggregates along the very edges it must predict. It can detect that the two nodes are neighbours from their representations, so the evaluation measures memorization of the input graph, not prediction.

**Exercise 49.5.** Prove the easy half of Cheeger's inequality, $\lambda_2\le2h$.

*Solution.* For any $S$, the vector $f=\mathbf 1_S/\mathrm{vol}\thinspace S-\mathbf 1_{\bar S}/\mathrm{vol}\thinspace\bar S$ satisfies $\sum_id_if_i=0$. Its quotient is $\mathrm{cut}(S,\bar S)(1/\mathrm{vol}\thinspace S+1/\mathrm{vol}\thinspace\bar S)\le2\thinspace\mathrm{cut}/\min(\mathrm{vol}\thinspace S,\mathrm{vol}\thinspace\bar S)=2\phi(S)$. Minimising over $S$ and using that $\lambda_2$ is the minimum quotient over such vectors gives $\lambda_2\le2h$.

**Exercise 49.6.** Show that $\sum_{\ell\ge1}\beta^\ell A^\ell=(I-\beta A)^{-1}-I$ and state when the series converges.

*Solution.* $(I-\beta A)\sum_{\ell=0}^m\beta^\ell A^\ell=I-\beta^{m+1}A^{m+1}$, and $\beta^{m+1}A^{m+1}\to0$ exactly when $\beta\rho(A)<1$; then $\sum_{\ell\ge0}\beta^\ell A^\ell=(I-\beta A)^{-1}$, and subtracting the $\ell=0$ term gives the result.

**Exercise 49.7.** A node has 100 neighbours whose features have variance 4. How many must be sampled for the sampled mean to have standard deviation at most 0.2?

*Solution.* Require $(4/S)(100-S)/99\le0.04$, that is, $4(100-S)\le3.96S$, so $S\ge400/7.96\approx50.3$: 51 neighbours. Without the finite-population correction, $4/S\le0.04$ would demand all 100. Sampling without replacement from a small neighbourhood is therefore much more efficient than the naive variance suggests.

**Exercise 49.8.** Decompose the tensor product of a degree-1 and a degree-2 SO(3) feature into irreducible degrees and check the dimension count.

*Solution.* $1\otimes2=1\oplus2\oplus3$, and $3\times5=15=3+5+7$.

**Exercise 49.9.** Your graph attention layer gets the same answer on a graph after permuting its nodes, but adding a disjoint second graph to the batch changes every answer in the first. Assume no shared batch statistics. Which normalization bug could cause this, and what small test would expose it?

*Solution.* A global edge softmax is still insensitive to node ordering, so it can pass the permutation test. When a disjoint component is added, its exponentiated scores enter the same denominator and rescale the first component's messages. Give each component one edge with the same score. Each receiving node should give its sole edge weight 1. A global softmax gives both edges weight $1/2$. Group both the maximum and denominator by receiving node, then compare the first component's logits and gradients before and after batching.

## Fundamentals and follow-up

### Neighborhood aggregation

**Fundamentals.** A node's neighbors have scalar features 2, 4 and 6. Find the mean message.

**Follow-up.** Show why mean aggregation is invariant to reordering neighbors and give two different neighbor multisets it cannot distinguish.

### Worked solutions

**Fundamentals.** The message is $(2+4+6)/3=4$. The mean treats the listed neighbors equally.

**Follow-up.** Both the sum and the count are unchanged by permutation, so their ratio is unchanged. For example, $\lbrace1,3\rbrace$ and $\lbrace2,2\rbrace$ both have mean 2 and count two. Even providing node degree leaves these two multisets indistinguishable by this summary.

## Further reading

Bronstein, Bruna, Cohen, and Veličković, "Geometric deep learning: grids, groups, graphs, geodesics, and gauges" (2021), and the related text ([source B12](source:B12)). Hamilton, *Graph Representation Learning* (2020). Kipf and Welling, "Semi-supervised classification with graph convolutional networks" (ICLR 2017). Hamilton, Ying, and Leskovec, "GraphSAGE" (NeurIPS 2017). Veličković et al., "Graph attention networks" (ICLR 2018). Xu et al., "How powerful are graph neural networks?" (ICLR 2019). Gilmer et al., "Neural message passing for quantum chemistry" (ICML 2017). Topping et al., "Understanding over-squashing and bottlenecks on graphs via curvature" (ICLR 2022). Zhu et al., "Beyond homophily in graph neural networks" (NeurIPS 2020). Ma et al., "Is homophily a necessity for graph neural networks?" (ICLR 2022). Rampášek et al., "Recipe for a general, powerful, scalable graph Transformer" (NeurIPS 2022). Zaheer et al., "Deep Sets" (NeurIPS 2017). Qi et al., "PointNet" (CVPR 2017). Satorras, Hoogeboom, and Welling, "E(n) equivariant graph neural networks" (ICML 2021). Batzner et al., "NequIP" (2022). Batatia et al., "MACE" (2022). Chung, *Spectral Graph Theory* (1997). Wu et al., "Simplifying graph convolutional networks" ([arXiv:1902.07153](https://arxiv.org/abs/1902.07153)). Gasteiger et al., "Predict then propagate" ([arXiv:1810.05997](https://arxiv.org/abs/1810.05997)). Chen et al., GCNII ([arXiv:2007.02133](https://arxiv.org/abs/2007.02133)). Oono and Suzuki ([arXiv:1905.10947](https://arxiv.org/abs/1905.10947)). Wu et al., "Demystifying oversmoothing in attention-based graph neural networks" ([arXiv:2305.16102](https://arxiv.org/abs/2305.16102)). Rusch, Bronstein and Mishra, survey on oversmoothing ([arXiv:2303.10993](https://arxiv.org/abs/2303.10993)). Di Giovanni et al., "On over-squashing in message passing neural networks" ([arXiv:2302.02941](https://arxiv.org/abs/2302.02941)). Black et al., effective resistance ([arXiv:2302.06835](https://arxiv.org/abs/2302.06835)). Dwivedi et al., LRGB ([arXiv:2206.08164](https://arxiv.org/abs/2206.08164)), and Tönshoff et al., "Where did the gap go?" ([arXiv:2309.00367](https://arxiv.org/abs/2309.00367)). Platonov et al. on heterophily benchmarks ([arXiv:2302.11640](https://arxiv.org/abs/2302.11640)). Morris et al., "Weisfeiler and Leman go neural" ([arXiv:1810.02244](https://arxiv.org/abs/1810.02244)). Zhang et al., "Beyond Weisfeiler-Lehman: a quantitative framework for GNN expressiveness" ([arXiv:2401.08514](https://arxiv.org/abs/2401.08514)). Brody, Alon and Yahav, GATv2 ([arXiv:2105.14491](https://arxiv.org/abs/2105.14491)). Zhang et al., labeling trick ([arXiv:2010.16103](https://arxiv.org/abs/2010.16103)). Lim et al., SignNet ([arXiv:2202.13013](https://arxiv.org/abs/2202.13013)). Pozdnyakov et al., completeness of atomic representations ([arXiv:2001.11696](https://arxiv.org/abs/2001.11696)). Liao et al., EquiformerV2 ([arXiv:2306.12059](https://arxiv.org/abs/2306.12059)). Fu et al., eSEN ([arXiv:2502.12147](https://arxiv.org/abs/2502.12147)). Wood et al., UMA ([arXiv:2506.23971](https://arxiv.org/abs/2506.23971)). Mao et al., graph foundation models ([arXiv:2402.02216](https://arxiv.org/abs/2402.02216)).
