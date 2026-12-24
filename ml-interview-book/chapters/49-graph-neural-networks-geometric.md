# Graph neural networks and geometric deep learning

An atom in a molecule has a set of neighbors, but the order in which you list those neighbors is arbitrary. A model should be able to use the bonds without changing its answer when you renumber the atoms. A node-level output should move with the node, while a molecule-level score should stay the same. The same is true for a person in a social network, a paper in a citation graph, a road junction in a traffic map and a protein residue in a contact map. In each case the data are a set of objects together with the relations between them, and the numbering of the objects is a bookkeeping choice, not part of the data.

This chapter builds the models that respect this fact. We first write down a matrix, the graph Laplacian, that measures how much a signal varies across edges, and we use it to explain what "smooth on a graph" means. From a filter built on this matrix we derive the graph convolutional layer, and then generalize it to message passing, the template behind almost every graph neural network in use. We then study what these models cannot do: they cannot distinguish certain graphs, they blur node features when they are made deep, and they struggle to move information through bottlenecks. Each limitation is derived with a small calculation and checked by a program. The second half of the chapter treats symmetry more generally, in particular the rotations and translations of three-dimensional space that matter for molecules and materials, and ends with the state of research in 2024 to 2026.

**A running example.** Most calculations in the chapter use one small graph, so that you can check every number by hand. It has four nodes. Nodes 0, 1 and 2 form a triangle, and node 3 hangs from node 2. Graph theorists call this shape the **paw**. Its edges are $\lbrace0,1\rbrace$, $\lbrace0,2\rbrace$, $\lbrace1,2\rbrace$ and $\lbrace2,3\rbrace$, all with weight 1. We give the nodes one scalar feature each, $f=(1,0,2,3)^\top$. You can think of the paw as a tiny molecule, a three-atom ring with one side group, and of $f$ as some property of each atom.

## Graphs and the Laplacian

Let $G=(V,E)$ be an undirected graph with $N$ vertices (we also say nodes). Its **adjacency matrix** $A$ is an $N\times N$ matrix whose entry $A_{ij}$ is the weight of the edge between vertices $i$ and $j$, or zero if there is no edge. Assume the weights are nonnegative. For an undirected graph the edge from $i$ to $j$ is the same as the edge from $j$ to $i$, so $A_{ij}=A_{ji}$ and $A$ is symmetric. The **degree** $d_i=\sum_j A_{ij}$ is the total weight of the edges at vertex $i$; with unit weights it is simply the number of neighbors. We collect the degrees in the diagonal matrix $D$, whose diagonal entries are $d_1,\ldots,d_N$ and whose other entries are zero. Node features are stored in an $N\times F$ matrix $X$, with one row per vertex and $F$ feature values per row.

For the paw the adjacency matrix and the degrees are

```math
A=\begin{pmatrix}0&1&1&0\cr 1&0&1&0\cr 1&1&0&1\cr 0&0&1&0\end{pmatrix},\qquad d=(2,2,3,1).
```

Node 2 is the busiest vertex, with three neighbors, and node 3 has only one.

### Measuring variation along edges

Take a single feature vector $f=(f_1,\ldots,f_N)^\top$, one number per vertex. We want one number that says how much $f$ changes from a vertex to its neighbors. A natural choice is to add up the squared differences across all edges, and to let a heavily weighted edge count more than a weak one:

```math
\mathcal E(f)=\sum_{\lbrace i,j\rbrace\in E}A_{ij}(f_i-f_j)^2 .
```

This is called the **Dirichlet energy** of $f$ on the graph. It is zero when $f$ takes the same value at the two ends of every edge, and it grows when neighbors disagree. For the paw with $f=(1,0,2,3)$ the four edges contribute $(1-0)^2=1$, $(1-2)^2=1$, $(0-2)^2=4$ and $(2-3)^2=1$, so $\mathcal E(f)=7$.

The useful observation is that this sum is a quadratic form of a matrix. Define the **graph Laplacian**

```math
L=D-A .
```

Its diagonal holds the degrees and its off-diagonal entries are minus the edge weights. To see why $f^\top Lf$ equals the energy, expand it in small steps. First, $f^\top Lf=f^\top Df-f^\top Af=\sum_i d_if_i^2-\sum_{i,j}A_{ij}f_if_j$. Next, write each degree as a sum, $d_i=\sum_jA_{ij}$, so the first term becomes $\sum_{i,j}A_{ij}f_i^2$. Because $A$ is symmetric, swapping the names $i$ and $j$ shows that this also equals $\sum_{i,j}A_{ij}f_j^2$, so it is half of the sum of the two. Putting this together,

```math
\begin{aligned}
f^\top Lf
&=\sum_i d_i f_i^2-\sum_{i,j}A_{ij}f_if_j\\
&=\frac12\sum_{i,j}A_{ij}\big(f_i^2+f_j^2-2f_if_j\big)\\
&=\frac12\sum_{i,j}A_{ij}(f_i-f_j)^2.
\end{aligned}
```

The double sum $\sum_{i,j}$ runs over ordered pairs, so it visits each undirected edge twice, once as $(i,j)$ and once as $(j,i)$. The factor $1/2$ removes this double count, and the last line is exactly $\mathcal E(f)$.

Check this on the paw. The Laplacian is

```math
L=\begin{pmatrix}2&-1&-1&0\cr -1&2&-1&0\cr -1&-1&3&-1\cr 0&0&-1&1\end{pmatrix},
\qquad Lf=\begin{pmatrix}2-0-2\cr -1+0-2\cr -1-0+6-3\cr -2+3\end{pmatrix}=\begin{pmatrix}0\cr -3\cr 2\cr 1\end{pmatrix},
```

and $f^\top Lf=1\cdot0+0\cdot(-3)+2\cdot2+3\cdot1=7$, the same number as the edge sum. Notice also what a single row of $Lf$ says: $`(Lf)_i=d_if_i-\sum_jA_{ij}f_j=\sum_jA_{ij}(f_i-f_j)`$, the total amount by which vertex $i$ exceeds its neighbors. Node 1 has value 0 and neighbors with values 1 and 2, so it is 3 below them, and $`(Lf)_1=-3`$. The Laplacian is the graph version of the second derivative: it compares a value with the values around it.

### What the Laplacian's null space tells us

Every term of $\frac12\sum A_{ij}(f_i-f_j)^2$ is nonnegative, so $f^\top Lf\ge0$ for every $f$. A symmetric matrix with this property is called **positive semidefinite**. The energy is zero exactly when $f$ agrees across every edge of positive weight. If two vertices are joined by a path, the values agree along each step of the path and are therefore equal. So a zero-energy vector is constant on each connected component (a maximal set of vertices joined by paths), including an isolated vertex, which forms a component of its own. Conversely, if $f$ is constant on each component, then $`(Lf)_i=\sum_jA_{ij}(f_i-f_j)=0`$ for every $i$, because every neighbor of $i$ has the same value as $i$.

For a positive semidefinite matrix, $f^\top Lf=0$ is equivalent to $Lf=0$ (write $L=B^\top B$; then $f^\top Lf=\Vert Bf\Vert^2$). So the null space of $L$ consists exactly of vectors that are constant on each component. A basis is given by the indicator vectors of the components, the vectors that are 1 on one component and 0 elsewhere. The dimension of the null space therefore equals the number of connected components. This is the first example of a pattern that runs through the chapter: a linear-algebra fact about $L$ reveals a structural fact about the graph. The paw is connected, and indeed its Laplacian has exactly one zero eigenvalue; its eigenvalues are $0,1,3,4$.

**Quick exercise.** Three vertices form a chain $1$–$`2`$–$`3`$ with unit edge weights. Compute $f^\top Lf$ for $f=(1,3,2)^\top$. How could you make the energy zero?

**Solution.** The edge contributions are $(1-3)^2=4$ and $(3-2)^2=1$, for a total of 5. All three vertices are connected, so the energy is zero precisely for constant feature vectors, such as $(2,2,2)^\top$.

### The normalized Laplacian

The plain Laplacian treats a vertex with a hundred neighbors and a vertex with two neighbors on the same scale, so the busy vertex dominates the energy. Dividing by degrees puts the vertices on a common footing. If every vertex has positive degree, the **normalized Laplacian** is

```math
L_{\mathrm{sym}}=D^{-1/2}LD^{-1/2}=I-D^{-1/2}AD^{-1/2}.
```

Here $D^{-1/2}$ is the diagonal matrix with entries $1/\sqrt{d_i}$, so the $(i,j)$ entry of $D^{-1/2}AD^{-1/2}$ is $A_{ij}/\sqrt{d_id_j}$. The name "sym" says that this version is still symmetric. For the paw, the edge between nodes 2 (degree 3) and 3 (degree 1) gets the off-diagonal entry $-1/\sqrt3\approx-0.577$, while the edge between nodes 0 and 1 (degrees 2 and 2) gets $-1/2$.

Two facts about $L_{\mathrm{sym}}$ are used again and again. The first is that its eigenvalues are nonnegative. To see it, take any vector $g$ and set $f=D^{-1/2}g$, so that $g=D^{1/2}f$. Then $g^\top L_{\mathrm{sym}}g=g^\top D^{-1/2}LD^{-1/2}g=f^\top Lf\ge0$. The second is that its eigenvalues are at most 2. The elementary inequality $(a-b)^2\le2a^2+2b^2$ (it is equivalent to $(a+b)^2\ge0$) gives

```math
f^\top Lf=\tfrac12\sum_{i,j}A_{ij}(f_i-f_j)^2\le\sum_{i,j}A_{ij}(f_i^2+f_j^2)=2\sum_i d_i f_i^2=2\Vert g\Vert^2 .
```

Applied to an eigenvector $g$ with eigenvalue $\lambda$, the left side is $\lambda\Vert g\Vert^2$, so $\lambda\le2$. The paw's normalized Laplacian has eigenvalues $0$, $0.771$, $1.5$ and $1.729$, all inside $[0,2]$. When a graph has isolated vertices, $1/\sqrt{d_i}$ is undefined; either handle those vertices separately or adopt an explicit convention, such as the self-loops introduced below.

### Frequencies on a graph

Because $L$ is real and symmetric, it has an orthonormal basis of eigenvectors $u_1,\ldots,u_N$ with real eigenvalues $\lambda_1\le\cdots\le\lambda_N$. Let $U$ be the matrix with these eigenvectors as columns and $\Lambda$ the diagonal matrix of eigenvalues, so $L=U\Lambda U^\top$. For a unit eigenvector, $u_k^\top Lu_k=\lambda_k$, which is its Dirichlet energy. So an eigenvector with a small eigenvalue changes little across edges, and one with a large eigenvalue changes sign often. This is the same picture as sines and cosines on an interval: the eigenvectors of the second-derivative operator on a circle are the Fourier modes, and their eigenvalues grow with the square of the frequency. On a graph we therefore call $\lambda$ a **frequency** and the coordinates $\hat f=U^\top f$ the **graph Fourier transform** of $f$. The paw's lowest mode is the constant vector (frequency 0), and its highest mode, at frequency 4, is proportional to $(1,1,-3,1)$: it sets the hub, node 2, against all of its neighbors. You can check that $L(1,1,-3,1)^\top=4\thinspace(1,1,-3,1)^\top$ row by row.

A **spectral filter** is a function $g(\lambda)$ that multiplies the coordinate of each frequency by a number. Applied to $f$ it gives

```math
f_{\mathrm{out}}=U\thinspace g(\Lambda)\thinspace U^\top f,
```

where $g(\Lambda)$ is the diagonal matrix with entries $g(\lambda_k)$. Read the formula from right to left: transform to frequencies, scale each one, transform back. A filter with $g(\lambda)$ large at small $\lambda$ and small at large $\lambda$ keeps the smooth part of a signal and removes its rapid variations, a **low-pass** filter. A filter with the opposite shape is **high-pass**.

Computing $U$ costs $O(N^3)$ time, which is impossible for a graph with a million nodes. There is a way around it. Choose $g$ to be a polynomial, $g(\lambda)=\sum_{k=0}^K\theta_k\lambda^k$. Because $L^k=U\Lambda^kU^\top$, the filter becomes

```math
U\thinspace g(\Lambda)\thinspace U^\top=\sum_{k=0}^K \theta_k L^k ,
```

and it can be applied by $K$ repeated multiplications by the sparse matrix $L$, without ever forming eigenvectors. There is a second advantage. Multiplying by $L$ once combines a vertex's own value with those of its immediate neighbors only, because $L_{ij}=0$ unless $i=j$ or $i$ and $j$ are adjacent. Applying it twice reaches neighbors of neighbors, and by repeating the argument $k$ times, $`(L^kf)_i`$ depends only on vertices at most $k$ hops from $i$. A polynomial filter of degree $K$ is therefore **localized** to $K$-hop neighborhoods. This one observation turns spectral graph theory into something a neural network layer can do.

### From a graph filter to a trainable layer

Take the smallest useful polynomial, of degree one, and write it with the normalized Laplacian: $aI+bL_{\mathrm{sym}}$. A filter with two free numbers per layer is already more than needed, so tie them: choose $a=2\theta$ and $b=-\theta$. Substituting $L_{\mathrm{sym}}=I-D^{-1/2}AD^{-1/2}$,

```math
aI+bL_{\mathrm{sym}}
=\theta(2I-L_{\mathrm{sym}})
=\theta(I+D^{-1/2}AD^{-1/2}).
```

The result has two contributions: the node's own feature (the $I$) and the features of its immediate neighbors, each weighted by $1/\sqrt{d_id_j}$, that is, scaled down by the degrees at both ends of the edge. Its frequency response is $\theta(2-\lambda)$, a low-pass shape. There is a problem, though. On a connected graph with positive degrees, $D^{-1/2}AD^{-1/2}=I-L_{\mathrm{sym}}$ has largest eigenvalue 1, so $I+D^{-1/2}AD^{-1/2}$ has largest eigenvalue 2. Stacking ten such layers multiplies that mode by $2^{10}$, and the numbers explode.

Kipf and Welling fixed this with a different normalization, which they called the **renormalization trick**. Add a unit self-loop to every vertex **before** computing degrees: $\tilde A=A+I$, $\tilde d_i=\sum_j\tilde A_{ij}=d_i+1$ and $\tilde D=\mathop{\mathrm{diag}}\nolimits (\tilde d_i)$. A self-loop lets a vertex contribute its own features through the same averaging as its neighbors, and it guarantees positive degree even for an isolated vertex. At layer $\ell$, let $H^{(\ell)}$ contain one feature row per node (with $H^{(0)}=X$), let $W^{(\ell)}$ be a learnable matrix that maps each row into the new feature space, and let $\sigma$ be an elementwise activation such as ReLU. The **graph convolutional network** (GCN) layer is

```math
H^{(\ell+1)}=\sigma\left(\tilde D^{-1/2}\tilde A\tilde D^{-1/2}
H^{(\ell)}W^{(\ell)}\right).
```

The new propagation matrix $\hat A=\tilde D^{-1/2}\tilde A\tilde D^{-1/2}$ has largest eigenvalue exactly 1 (its eigenvector is proportional to $\tilde D^{1/2}\mathbf 1$, as the reader can verify by multiplying), so repeated application no longer blows up. Adding the loops changes each degree, so the two propagation rules generally weight the same edge differently. [Kipf and Welling, Section 2](https://arxiv.org/abs/1609.02907). Note the order of operations: $HW$ mixes the feature channels of each node separately, and $\hat A$ mixes nodes separately for each channel. Because matrix multiplication is associative, the two can be done in either order, and implementations multiply by $W$ first when it reduces the width.

**Worked example on the paw.** With self-loops the degrees become $\tilde d=(3,3,4,2)$. The propagation matrix has entries $1/\sqrt{\tilde d_i\tilde d_j}$ on edges and self-loops:

```math
\hat A=\begin{pmatrix}1/3&1/3&1/\sqrt{12}&0\cr 1/3&1/3&1/\sqrt{12}&0\cr 1/\sqrt{12}&1/\sqrt{12}&1/4&1/\sqrt8\cr 0&0&1/\sqrt8&1/2\end{pmatrix}
\approx\begin{pmatrix}0.333&0.333&0.289&0\cr 0.333&0.333&0.289&0\cr 0.289&0.289&0.25&0.354\cr 0&0&0.354&0.5\end{pmatrix}.
```

Before the learnable map, node 0 outputs $(1+0)/3+2/\sqrt{12}=0.333+0.577=0.911$, node 2 outputs $(1+0)/\sqrt{12}+2/4+3/\sqrt8=0.289+0.5+1.061=1.849$, and the whole vector is $\hat Af\approx(0.911,0.911,1.849,2.207)$. Nodes 0 and 1 now have the same value, although they started at 1 and 0: they have the same neighbors (each other and node 2), and one step of averaging already erased their difference. This is a first glimpse of over-smoothing, which we study in depth later.

The row-normalized alternative $\tilde D^{-1}\tilde A$ takes a plain mean over the receiver and its neighbours. On the paw it gives $(1+0+2)/3=1$ at nodes 0 and 1, $(1+0+2+3)/4=1.5$ at node 2, and $(2+3)/2=2.5$ at node 3. On the chain $1$–$`2`$–$`3`$ with self-loops, the degrees are $(2,3,2)$; the symmetric rule gives the first node $f_1/2+f_2/\sqrt{6}$ and the middle node $f_1/\sqrt{6}+f_2/3+f_3/\sqrt{6}$, while the mean gives $(f_1+f_2)/2$ and $(f_1+f_2+f_3)/3$. Both matrices have the same eigenvalues, because $\tilde D^{1/2}(\tilde D^{-1}\tilde A)\tilde D^{-1/2}=\tilde D^{-1/2}\tilde A\tilde D^{-1/2}$ is a similarity transformation. Their actions on untransformed features still differ: the mean preserves a constant signal exactly, while the symmetric rule preserves the degree-weighted vector $\tilde D^{1/2}\mathbf 1$.

The next program repeats every number of this section, so that you can change the graph or the feature and see what happens.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True)
edges = [(0, 1), (0, 2), (1, 2), (2, 3)]                 # the paw: triangle 0-1-2 plus node 3 on node 2
A = np.zeros((4, 4))
for i, j in edges:
    A[i, j] = A[j, i] = 1.0
d = A.sum(1); L = np.diag(d) - A; f = np.array([1., 0., 2., 3.])
edge_sum = sum((f[i] - f[j]) ** 2 for i, j in edges)
print("degrees", d, "| energy by edges", edge_sum, "| f^T L f", f @ L @ f, "| L f", L @ f)
print("eigenvalues of L", np.linalg.eigvalsh(L), "| L(1,1,-3,1) =", L @ np.array([1, 1, -3, 1.]))
L_sym = np.eye(4) - A / np.sqrt(np.outer(d, d))
print("eigenvalues of L_sym", np.linalg.eigvalsh(L_sym))
At = A + np.eye(4); dt = At.sum(1); A_hat = At / np.sqrt(np.outer(dt, dt))
print("degrees with self-loops", dt, "| A_hat f", A_hat @ f, "| row mean", (At / dt[:, None]) @ f)
print("largest eigenvalue of A_hat", np.linalg.eigvalsh(A_hat).max().round(6),
      "| A_hat sqrt(dt) == sqrt(dt):", np.allclose(A_hat @ np.sqrt(dt), np.sqrt(dt)))
A2 = A.copy(); A2[0, 3] = A2[3, 0] = 1; L2 = np.diag(A2.sum(1)) - A2
print("after adding edge {0,3}: energy", f @ L2 @ f, "| zero eigenvalues", int(np.sum(np.abs(np.linalg.eigvalsh(L2)) < 1e-9)))
assert edge_sum == f @ L @ f == 7 and np.allclose(A_hat @ f, [0.911, 0.911, 1.849, 2.207], atol=1e-3)
```

**Practice.** (a) Add an edge between nodes 0 and 3 of the paw. Without computing, say how the number of zero eigenvalues of $L$ changes, and whether $\mathcal E(f)$ grows or shrinks. (b) Show that $\mathbf 1^\top Lf=0$ for every $f$, and interpret this as "the Laplacian moves value around but does not create it". (c) Why does the GCN layer use $\tilde D^{-1/2}\tilde A\tilde D^{-1/2}$ instead of $\tilde A$ itself?

**Solutions.** (a) The graph stays connected, so there is still one zero eigenvalue. The new edge adds $(1-3)^2=4$, so the energy grows from 7 to 11; adding an edge can never lower the energy, because it only adds a nonnegative term. (b) $\mathbf 1^\top L=(L\mathbf 1)^\top=0$ since each row of $L$ sums to zero; so $`\sum_i(Lf)_i=0`$, and what one vertex gains in a diffusion step $f\leftarrow f-\epsilon Lf$ another loses. (c) Multiplying by $\tilde A$ adds up neighbor features, so a vertex with 500 neighbors gets values about 100 times larger than one with 4; repeated layers then explode at hubs. The normalization keeps the largest eigenvalue at 1 and makes the output scale independent of degree.

## Message passing

### The framework

The GCN layer does three things at each node: it collects the features of the neighbors, combines them with fixed weights, and transforms the result. Many later models keep this shape and change only the details, so it pays to name the shape. A **message-passing neural network** (Gilmer et al., 2017) updates each node's state from its neighbours in two steps:

```math
m_i^{(\ell)}=\bigoplus_{j\in\mathcal{N}(i)}\phi^{(\ell)}\big(h_i^{(\ell)},h_j^{(\ell)},e_{ij}\big),\qquad h_i^{(\ell+1)}=\gamma^{(\ell)}\big(h_i^{(\ell)},m_i^{(\ell)}\big).
```

Here $h_i^{(\ell)}$ is the hidden vector at node $i$ after $\ell$ layers (with $h_i^{(0)}$ the input features), $e_{ij}$ is the feature of the edge entering $i$ from $j$ (a bond type, a distance, a timestamp), and $\mathcal N(i)$ is the set of nodes that send to $i$. The **message function** $\phi$ computes what $j$ tells $i$; the **update function** $\gamma$ combines the old state of $i$ with what it heard. Both are small neural networks whose weights are shared by all nodes and all edges, in the same way that a convolutional filter is shared by all pixel positions. The **aggregation** $\bigoplus$ reduces the list of messages to one vector. It must not depend on the order of the list, since the neighbors of a node have no natural order. Sum, mean and max are the common choices.

The GCN layer is the special case in which $\phi(h_i,h_j)=h_jW/\sqrt{\tilde d_i\tilde d_j}$, the aggregation is a sum over neighbors and the node itself, and $\gamma$ applies the activation. On the paw with scalar features $h=f=(1,0,2,3)$, the three aggregations give different messages at node 2, whose neighbors carry the values 1, 0 and 3: the sum is 4, the mean is $4/3\approx1.33$ and the max is 3. At node 3, whose only neighbor is node 2, all three give 2.

Two consequences follow from the definition. First, each layer extends the **receptive field** by at most one hop: after $\ell$ layers, $h_i^{(\ell)}$ can depend only on nodes within $\ell$ hops of $i$, because information moves one edge per layer. A three-layer network on the paw lets node 3 hear from every node, but a two-layer network on a path of 20 nodes leaves the two ends ignorant of each other. Second, for a prediction about a whole graph (is this molecule toxic?), the final node states must be gathered by an order-independent **readout**, such as $h_G=\rho(\sum_i h_i^{(L)})$ with a small network $\rho$. A sum can count: two copies of a feature contribute twice. A mean gives the same answer when an entire multiset is duplicated, so it cannot recover the size of the graph from the average alone, which matters if the target (a molecule's mass, say) grows with size.

### Implement the edge-list update

Real graphs are stored as edge lists, not as dense matrices, because a graph with a million nodes and ten million edges would need $10^{12}$ entries as a dense matrix but only $2\times10^7$ numbers as an edge list. Represent an edge as a pair `(source, destination)`. A directed edge $j\to i$ sends to row $i$ of the output. If a matrix $A$ encodes this operation, its entry $A_{ij}$ is the weight from source $j$ to destination $i$. An undirected edge typically appears twice, once in each direction. The update has three steps: gather the features at the sources, form the individual messages, then add each message to its destination's accumulator. In PyTorch, `index_add_` performs that last reduction correctly when destinations repeat, which a plain indexed assignment `out[destination] += messages` does not (it keeps only one of the repeated writes). Parallel edges contribute independently if the graph represents separate relations. If duplicates come from logging errors, deduplicate before constructing the layer.

For a concrete directed example, let node features be $(2,5,11,17)$ and use edges $0\to 1$, $2\to1$, and $1\to2$ with weights $(0.25,0.75,1)$. The output is $(0,0.25\cdot2+0.75\cdot11,5,0)=(0,8.75,5,0)$ without a self-feature term. Node 3 has no incoming edges, so a sum gives zero. Mean aggregation must state what to do with an empty neighbourhood, since it would divide by zero. Common choices are to return zero and use a separate self-feature map, or to add a self-loop to every node.

Attention over incoming edges needs one softmax per destination. The weights $\alpha_{ij}$ of the edges entering node $i$ must sum to one over those edges only, not over all edges of the graph. Compute each destination's maximum logit, subtract it from each of its incoming edge logits, exponentiate, and divide by the sum of those exponentials for the same destination. Subtracting the maximum does not change the result (it multiplies numerator and denominator by the same factor) but keeps $e^{x}$ from overflowing when a logit is 1000. A destination with no edges has no softmax entries, and its sum of weighted messages is zero. A global softmax would be a bug: existing messages would change strength whenever an unrelated node and its edges are added to the batch. The laboratory near the end of this chapter tests message orientation, isolated nodes, large attention logits, duplicate edges and gradients against independent references.

The next program writes one message-passing layer from scratch with an edge list and checks it against the dense matrix product on the paw. It also computes the three aggregations, a GraphSAGE layer and one attention head, with the numbers quoted in this section and the next.

```python
import warnings; warnings.filterwarnings("ignore", message="index_reduce")
import torch
torch.set_default_dtype(torch.float64)
# The paw as a directed edge list: every undirected edge appears in both directions.
und = torch.tensor([[0, 1], [0, 2], [1, 2], [2, 3]]).T
src, dst = torch.cat([und[0], und[1]]), torch.cat([und[1], und[0]])
h = torch.tensor([1., 0., 2., 3.])

def aggregate(x, src, dst, how):
    out = torch.zeros(4, *x.shape[1:]).index_reduce_(0, dst, x[src], how, include_self=False)
    return out
print("sum ", torch.zeros(4).index_add_(0, dst, h[src]).tolist())
print("mean", aggregate(h, src, dst, "mean").tolist())
print("max ", aggregate(h, src, dst, "amax").tolist())

# The GCN layer by edge list (with self-loops) equals the dense product A_hat @ h.
loops = torch.arange(4)
s2, d2 = torch.cat([src, loops]), torch.cat([dst, loops])
dt = torch.zeros(4).index_add_(0, d2, torch.ones(len(d2)))
w = dt[s2].rsqrt() * dt[d2].rsqrt()
sparse = torch.zeros(4).index_add_(0, d2, w * h[s2])
A = torch.zeros(4, 4); A[dst, src] = 1; At = A + torch.eye(4)
dense = (At / torch.sqrt(torch.outer(dt, dt))) @ h
torch.testing.assert_close(sparse, dense); print("GCN by edge list", sparse.numpy().round(3))

# GraphSAGE with mean aggregation: concatenate own state and neighbour mean, then a linear map.
sage_in = torch.stack([h, aggregate(h, src, dst, "mean")], 1)
print("GraphSAGE input [h_i || mean]:", sage_in.tolist())

# One GAT head with W = 1, a = (0.5, 1), including self-loops; segmented softmax per destination.
e = torch.nn.functional.leaky_relu(0.5 * h[d2] + h[s2], 0.2)
mx = torch.full((4,), -torch.inf).scatter_reduce(0, d2, e, "amax")
num = (e - mx[d2]).exp(); den = torch.zeros(4).index_add_(0, d2, num)
alpha = num / den[d2]
out = torch.zeros(4).index_add_(0, d2, alpha * h[s2])
for i in (2, 3):
    m = d2 == i
    print(f"node {i}: senders {s2[m].tolist()}, scores {e[m].tolist()}, weights {alpha[m].numpy().round(3)}, output {out[i]:.3f}")
assert abs(out[2] - 2.493) < 1e-3 and abs(out[3] - 2.731) < 1e-3
```

### Permutation equivariance

Let $P$ be a permutation matrix that relabels the nodes, so that row $i$ of $PX$ is the feature of the node that now carries label $i$. The same relabeling turns the adjacency matrix into $PAP^\top$: rows and columns are both reordered. A layer $f(X,A)$ is **permutation-equivariant** if

```math
f(PX,PAP^\top)=Pf(X,A)\quad\text{for every permutation matrix }P,
```

in words: renumbering the input renumbers the output in the same way and changes nothing else. For GCN, check it in three short steps. The degree of a node does not depend on its label, so $\tilde D$ becomes $P\tilde DP^\top$ and $\hat A=\tilde D^{-1/2}\tilde A\tilde D^{-1/2}$ becomes $P\hat AP^\top$. Then $P\hat AP^\top PXW=P\hat AXW$ because $P^\top P=I$. Finally, an elementwise $\sigma$ commutes with reordering rows, so $\sigma(P\hat AXW)=P\sigma(\hat AXW)$. Graph-level readouts by sums are **invariant**, $\mathbf 1^\top PH=\mathbf 1^\top H$, because reordering the terms of a sum does not change it. Equivariance is what makes the output independent of the arbitrary order in which nodes are stored in a file; without it, a model could give a different toxicity to the same molecule depending on how the chemist numbered its atoms.

A classic bug breaks this property silently: feeding the node index (or a one-hot encoding of it) as a feature. The model then can, and often does, learn something tied to the numbering, which fails on a renumbered or new graph. The test is cheap: permute the nodes and the edge endpoints together, run the model, and compare with the permuted output.

### Main architectures

Most named graph networks differ in four choices: the message, the aggregation, the update and the neighborhood. We go through the ones an interviewer expects you to know, with the paw as the example.

**GraphSAGE** (Hamilton et al., 2017) keeps the node's own state separate from its neighbors' aggregate and concatenates the two:

```math
h_i'=\sigma\big(W[h_i\Vert\mathrm{agg}_{j\in S(i)}h_j]\big),
```

where $\Vert$ denotes concatenation, $\mathrm{agg}$ is mean, max-pooling or an LSTM over a random order, and $S(i)$ is a sampled subset of the neighbors. With mean aggregation and the full neighborhood, node 2 of the paw concatenates its own value 2 with the neighbor mean $4/3$. Because the self term has its own weights, the model can learn to rely on a node's own features when its neighbors are uninformative, which helps on graphs where neighbors tend to differ (heterophily, discussed below). Because GraphSAGE learns functions of features rather than one embedding per node, it is **inductive**: it applies to nodes and graphs never seen in training, such as a new user who joined after training. Methods that learn a free vector for each node (DeepWalk, node2vec) are **transductive** and must be retrained or extended for new nodes. Neighbor sampling bounds the cost per node, a point we return to under scaling.

**Graph attention networks** (GAT; Veličković et al., 2018) learn how much each neighbor matters. For a learnable vector $a$ and matrix $W$, the score of the edge $j\to i$ and its weight are

```math
e_{ij}=\mathrm{LeakyReLU}\big(a^\top[Wh_i\Vert Wh_j]\big),\qquad \alpha_{ij}=\frac{\exp(e_{ij})}{\sum_{k\in\mathcal N(i)}\exp(e_{ik})},\qquad h_i'=\sigma\Big(\sum_{j\in\mathcal N(i)}\alpha_{ij}Wh_j\Big).
```

LeakyReLU is $z$ for $z>0$ and $0.2z$ otherwise. The softmax is computed per destination node over a variable number of edges, a **segmented softmax**, exactly as described above, with the maximum subtracted per segment for stability. In practice GAT uses several heads (independent $a$ and $W$) and concatenates or averages them, which stabilizes training in the same way as multi-head attention in Transformers.

Follow one head on the paw with scalar features, $W=1$ and $a=(0.5,1)$, so that $e_{ij}=\mathrm{LeakyReLU}(0.5h_i+h_j)$, and include the self-loop. For node 2 ($h_2=2$) the senders are nodes 0, 1, 3 and itself, with scores $1+1=2$, $1+0=1$, $1+3=4$ and $1+2=3$. The softmax of $(2,1,4,3)$ is $(0.087,0.032,0.644,0.237)$, so node 2 listens mostly to node 3, and its new value is $0.087\cdot1+0.032\cdot0+0.644\cdot3+0.237\cdot2=2.493$. Compare the GCN value 1.849 and the mean 1.5: attention lets the layer emphasize one neighbor. A later section shows a limitation hidden in this formula: since LeakyReLU is increasing, the ranking of senders is the same for every receiver (here, the sender with the largest $h_j$ always wins), which GATv2 removes by applying the nonlinearity before the dot product with $a$, making the ranking depend on the query node ("dynamic attention").

**Relational GCNs** (R-GCN) are for graphs with several edge types, such as knowledge graphs (born in, works for) or heterogeneous graphs (users, items, purchases, views). They use a separate weight matrix $W_r$ for each relation $r$,

```math
h_i'=\sigma\Big(W_0h_i+\sum_r\sum_{j\in\mathcal N_r(i)}\frac{1}{\vert\mathcal N_r(i)\vert}W_rh_j\Big),
```

and, when there are hundreds of relations, write each $W_r=\sum_b c_{rb}V_b$ as a combination of a few shared basis matrices $V_b$ (**basis decomposition**), so the number of parameters grows with the number of bases rather than the number of relations.

**Graph Isomorphism Networks** (GIN; Xu et al., 2019) use a sum and an MLP, $h_i'=\mathrm{MLP}\big((1+\epsilon)h_i+\sum_{j\in\mathcal{N}(i)}h_j\big)$, a choice justified by the expressiveness theory of the next section.

**Practice.** (a) A GraphSAGE model was trained on last month's user graph. Can it score a user who joined yesterday? Can node2vec? (b) Write the GCN layer as a message function and an aggregation. (c) In the attention example, what weight does node 3 give to itself and to node 2?

**Solutions.** (a) GraphSAGE can, provided the new user has features and edges, because the learned functions apply to any node. Node2vec cannot without further training, because it stores one learned vector per training node. (b) Message $\phi(h_i,h_j)=h_jW/\sqrt{\tilde d_i\tilde d_j}$, aggregation sum over $\mathcal N(i)\cup\lbrace i\rbrace$, update $\gamma(h_i,m_i)=\sigma(m_i)$. (c) Node 3 ($h_3=3$) scores node 2 with $1.5+2=3.5$ and itself with $1.5+3=4.5$; the softmax gives 0.269 and 0.731, and its new value is $0.269\cdot2+0.731\cdot3=2.731$.

### Expressive power and the Weisfeiler–Lehman test

How many different graphs can a message-passing network tell apart? The question sounds abstract, but it decides whether a model can, for example, recognize a ring in a molecule. The answer comes from an old algorithm for testing whether two graphs are the same up to renumbering (**isomorphic**).

The 1-dimensional **Weisfeiler–Lehman (WL) test**, also called colour refinement, gives every node a colour and repeatedly recolours each node by a code for the pair (its own colour, the multiset of its neighbours' colours). A **multiset** is a set in which repetitions count, so $\lbrace a,a,b\rbrace$ differs from $\lbrace a,b\rbrace$. Run it on the paw, starting with all nodes in colour 0. In the first round node 0 sees $(0,\lbrace0,0\rbrace)$, node 1 the same, node 2 sees $(0,\lbrace0,0,0\rbrace)$ and node 3 sees $(0,\lbrace0\rbrace)$. Three different signatures appear, so we get three colours, which are just the three degrees: $\lbrace0,1\rbrace$, $\lbrace2\rbrace$ and $\lbrace3\rbrace$. In the second round node 0 sees its own colour together with the multiset formed by the colours of nodes 1 and 2, node 1 sees the same, and nodes 2 and 3 again differ from everything else. No class splits further, so the refinement has converged. Nodes 0 and 1 end with the same colour, and rightly so: swapping them is a symmetry of the paw (an **automorphism**), so no method that respects relabeling could tell them apart.

To compare two graphs, run the refinement on both with one shared table that maps signatures to colours. If the colour histograms (how many nodes have each colour) ever differ, the graphs are certainly not isomorphic. If each graph assigned its own colour numbers, comparing numeric histograms could hide different signatures, so the shared table is essential. If the shared histograms never differ, the test is inconclusive: the graphs may or may not be isomorphic. It fails, for example, on any two $d$-regular graphs (every node has degree $d$) of the same size with uniform features, such as a 6-cycle and two disjoint triangles: every node always sees two neighbours of its own colour, so nothing ever splits.

The connection with neural networks is direct. A message-passing layer computes a node's new state from its old state and the multiset of its neighbours' states, which is the same information that a WL round uses. So if WL gives two nodes the same colour after $\ell$ rounds, any $\ell$-layer message-passing network gives them the same state, whatever its weights. Xu et al. (2019) made this precise: message-passing GNNs are at most as powerful as 1-WL at distinguishing graphs, and exactly as powerful if the aggregation and update are **injective** on multisets (different inputs give different outputs).

Which aggregations are injective? Sum aggregation can be injective on multisets of features from a countable set, if the features are first passed through a suitable map, while mean and max cannot: mean confuses $`\lbrace a,b\rbrace`$ with $`\lbrace a,a,b,b\rbrace`$ (same proportions), and max confuses $`\lbrace a,b\rbrace`$ with $`\lbrace a,b,b\rbrace`$ (same largest element). The idea behind the sum result is a counting trick: if the features are integers $x$, the map $\phi(x)=N^{-x}$ with $N$ larger than any multiplicity turns $\sum\phi(x)$ into a number whose digits in base $N$ are the multiplicities, from which the multiset can be read back. A neural network approximates such a $\phi$. The **Graph Isomorphism Network** (GIN) therefore uses

```math
h_i'=\mathrm{MLP}\big((1+\epsilon)h_i+\textstyle\sum_{j\in\mathcal{N}(i)}h_j\big),
```

where the factor $1+\epsilon$, with a learned or fixed $\epsilon$, keeps the node's own state distinguishable from a neighbour with the same state.

The bound has concrete consequences. Plain message passing cannot count triangles or cycles in general, cannot distinguish many regular graphs, and cannot tell whether two nodes lie on a common ring. Higher-order GNNs ($k$-WL), subgraph GNNs, and positional or structural encodings (random features, Laplacian eigenvectors, and random-walk statistics) increase expressivity at higher cost. In practice, expressivity is rarely the limiting factor on noisy real-world benchmarks, where nodes usually have rich, distinct features that break symmetries anyway, but it matters for tasks such as counting substructures in chemistry, where atoms of the same element have identical features.

The next program runs colour refinement on the paw and computes two structural encodings that the section on graph Transformers uses.

```python
import numpy as np
np.set_printoptions(precision=4, suppress=True)
paw = {0: [1, 2], 1: [0, 2], 2: [0, 1, 3], 3: [2]}

def wl_colors(adj, rounds=3):
    """1-WL colour refinement; returns the colour history (shared colour table across rounds)."""
    col = {v: 0 for v in adj}; history = [dict(col)]
    for _ in range(rounds):
        sig = {v: (col[v], tuple(sorted(col[u] for u in adj[v]))) for v in adj}
        table = {s: k for k, s in enumerate(sorted(set(sig.values())))}
        col = {v: table[sig[v]] for v in adj}; history.append(dict(col))
    return history
for r, c in enumerate(wl_colors(paw)):
    print("round", r, "colours", [c[v] for v in range(4)])

# Random-walk structural encodings: diagonals of (D^-1 A)^k, k = 1..3.
A = np.zeros((4, 4))
for v, nb in paw.items(): A[v, nb] = 1
T = A / A.sum(1, keepdims=True)
rw = np.stack([np.diag(np.linalg.matrix_power(T, k)) for k in (1, 2, 3)], 1)
print("RWSE (k=1,2,3) per node:\n", rw)

# Laplacian eigenvector encodings and their sign ambiguity.
L = np.diag(A.sum(1)) - A
lam, U = np.linalg.eigh(L)
print("eigenvalues", lam, "\nFiedler vector (eigenvalue 1)", U[:, 1], "| -u is also an eigenvector:", np.allclose(L @ -U[:, 1], lam[1] * -U[:, 1]))
assert np.allclose(rw[:, 1], [5 / 12, 5 / 12, 2 / 3, 1 / 3]) and np.allclose(rw[:, 2], [1 / 6, 1 / 6, 1 / 6, 0])
```

The output shows that the random-walk encoding already sees the triangle: the probability of returning to the start after exactly three steps is $1/6$ for the three triangle nodes and 0 for node 3, since a closed walk of length three must go around a triangle. A message-passing network with this extra input feature can therefore count triangles that it could not detect on its own.

### Failure modes

Three failures account for most disappointments with graph networks. Each has a simple mechanism, and each is the subject of a later, quantitative section.

**Over-smoothing.** Repeated application of a normalized averaging operator is a low-pass filter. Look at the paw first. The propagation matrix $\hat A$ has eigenvalues $1$, $0.564$, $0$ and $-0.148$. The eigenvalue 0 belongs to the vector $(1,-1,0,0)$, the difference between the twin nodes 0 and 1, which is why one GCN step already made them equal. The other non-top components shrink by factors $0.564$ and $0.148$ per step. Measured as the Dirichlet energy of the unit-normalized vector $\hat A^kf/\Vert\hat A^kf\Vert$ with respect to $I-\hat A$, the paw's signal goes from 0.198 at $k=0$ to 0.073, 0.026 and 0.0009 at $k=1$, 2 and 5. In general, $\hat A^kX$ converges, as $k\to\infty$, toward the projection onto the operator's top eigenvector (for the symmetric normalization, proportional to $\tilde D^{1/2}\mathbf{1}$ in each component), so all node representations become proportional, and the Dirichlet energy measured with the normalized Laplacian $I-\hat A$ tends to zero (the laboratory measures this decay on larger graphs). Deep GCNs therefore lose discriminative information. Remedies include residual and initial-residual connections (GCNII), normalization layers (PairNorm), jumping-knowledge connections that combine all layers' outputs, and fewer layers.

**Over-squashing.** In many graphs the number of nodes within $k$ hops grows exponentially with $k$; in a tree where every node has three children, it is $3^k$. Information from that whole receptive field must pass through fixed-size vectors along a few edges. Topping et al. (2022) bounded the sensitivity $\Vert\partial h_i^{(L)}/\partial x_j\Vert$, which measures how much a change in the input of node $j$ can move the output of node $i$, by powers of the normalized adjacency $`(\hat A^L)_{ij}`$, which is small when $j$ is reachable from $i$ only through bottlenecks (edges of low curvature, a notion of how many alternative paths pass near an edge). Long-range dependencies across bottlenecks are then hard to learn regardless of depth. Remedies include graph rewiring (adding edges based on curvature or diffusion), a virtual node connected to all nodes, and global attention (graph Transformers).

**Heterophily.** GCN-style averaging assumes **homophily**, meaning connected nodes tend to share labels, as in citation networks where papers cite papers of the same field. In heterophilous graphs (for example, dating networks, fraud rings where fraudsters connect to normal accounts, or amino-acid contact graphs with complementary roles), averaging neighbours mixes in the wrong class, and an MLP that ignores edges can outperform a GCN. Architectures that keep the ego embedding separate from the neighbour aggregate (as GraphSAGE does), aggregate from multiple hops separately, or learn signed or high-pass filters handle heterophily better. The **edge homophily ratio**, the fraction of edges joining same-label nodes, should be measured before choosing a model.

Low homophily does not by itself make a graph useless to a GCN, and this is a frequent interview trap. What matters is whether the neighbourhood label distributions differ between classes. In a two-class graph where nearly every edge joins opposite classes, a node's aggregated neighbour features still identify its class (they are those of the other class, a linearly separable signal), and two layers aggregate same-class two-hop neighbours. The laboratory shows a GCN succeeding in exactly this case (Ma et al., 2022, analyse when heterophily hurts). Failures arise when neighbourhoods of different classes look alike, for example under mixed heterophily with many classes, where every class sees a uniform mixture of the others.

### Graph Transformers and positional encodings

A Transformer over the nodes of a graph with full attention lets every node attend to every other node in one layer, which removes over-squashing at a stroke. But attention over a set is permutation-equivariant and ignores the edges unless structure is injected, so a plain Transformer sees the paw and a set of four disconnected nodes as the same input. Three families of fixes exist. **Attention biases**: Graphormer adds to each attention logit a learned scalar that depends on the shortest-path distance between the two nodes and on the edge features along the path, plus centrality encodings from degrees. **Hybrid layers**: GPS (Rampášek et al., 2022) combines a local message-passing layer with global attention in each block and adds their outputs. **Positional encodings**: extra node features that describe where a node sits in the graph.

The natural analogue of sinusoidal positions in a sequence is the set of low-frequency Laplacian eigenvectors, since on a path graph these are exactly sampled cosines. On the paw the eigenvector for frequency 1 is proportional to $(-1,-1,0,2)$: it places node 3 at one end, the twins at the other and the hub in the middle. These encodings have a **sign ambiguity** ($u$ and $-u$ are both unit eigenvectors, and a numerical solver may return either) and a **basis ambiguity** under repeated eigenvalues (any rotation of a basis of the eigenspace is again a basis), so a network that reads them raw can learn a function of an arbitrary choice. They are therefore randomly sign-flipped during training or processed with sign-invariant networks (SignNet, which applies $`\rho(\phi(u)+\phi(-u))`$). Random-walk encodings, the diagonal entries of $(D^{-1}A)^k$ for $k=1,\dots,K$, which give return probabilities, avoid these ambiguities; on the paw they are $(0,5/12,1/6)$ for nodes 0 and 1, $(0,2/3,1/6)$ for node 2 and $(0,1/3,0)$ for node 3. Full attention costs $O(N^2)$ time and memory and suits graphs of hundreds to thousands of nodes, such as molecules; sparse variants (Exphormer and others) attend along the graph plus a few random or virtual edges.

### Scaling and link prediction

Full-batch propagation on a graph with billions of edges does not fit in GPU memory, and the $L$-hop neighbourhood of a node can cover most of the graph ("neighbourhood explosion"): in a social network where the median user has 200 friends, two hops already reach tens of thousands of users. Remedies include neighbour sampling (GraphSAGE), which bounds fan-out per layer at the cost of a stochastic, higher-variance aggregation that must be rescaled to remain unbiased for sums and means; subgraph sampling (Cluster-GCN partitions the graph and trains on clusters; GraphSAINT samples subgraphs with importance normalization); precomputing feature propagation without nonlinearities (SGC, SIGN), which turns training into an MLP on the columns $X,\hat AX,\hat A^2X,\ldots$ computed once; and distributed training with graph partitioning, which minimizes cut edges so that few messages cross machines. With fan-outs $(25,10)$, a two-layer model touches at most $1+25+250=276$ nodes per seed node, independent of the graph's size.

**Link prediction** scores node pairs, for example $\sigma(z_u^\top z_v)$ or an MLP on $z_u\odot z_v$ (the elementwise product), where $z$ are node embeddings from a GNN, and trains with observed edges as positives and sampled non-edges as negatives. Evaluation pitfalls are common. Test edges must be removed from the message-passing graph, or the model sees the answer. Negative sampling makes metrics depend on how negatives are drawn (random negatives are easy, because two random nodes are usually far apart, and hard negatives near the source are more realistic). Ranking metrics such as **MRR** (mean reciprocal rank of the true edge among candidates) and **Hits@K** (fraction of true edges ranked in the top $K$) against many negatives are more informative than AUC on balanced samples. Pure node-embedding methods also fail to distinguish automorphic nodes, which motivates labelling tricks (SEAL) that mark the target pair; a later section derives this with an example.

**Practice.** (a) Run one WL round by hand on a star with one centre and three leaves, and on a path with four nodes. Does 1-WL distinguish them? (b) A graph has edge homophily 0.05 and two classes. Should you discard the GCN? (c) Why does a Transformer without positional or structural information not see the graph?

**Solutions.** (a) The star's degrees are $(3,1,1,1)$ and the path's are $(1,2,2,1)$; the first round already gives different histograms, so they are distinguished. (b) Not without testing: with two classes, neighbours almost always belong to the other class, which is itself a strong signal that a GCN can exploit, especially with a separate self term. Compare with an MLP on a validation split. (c) Self-attention computes weights from the node features only; if the edges never enter the features or the logits, permuting the edges changes nothing, so the model cannot depend on them.

## Geometric deep learning beyond graphs

### Symmetry, invariance, and equivariance

The permutation argument of the previous section is one case of a general idea. A **group** is a set of transformations that can be composed and undone: all permutations of $N$ labels, all rotations of space, all shifts of an image. Let a group $\mathcal{G}$ act on inputs by $\rho_X(g)$ and on outputs by $\rho_Y(g)$; for permutations of nodes, $\rho_X(g)$ reorders the rows of $X$. A function is **equivariant** if

```math
f(\rho_X(g)x)=\rho_Y(g)f(x)\quad\text{for all }g\in\mathcal G,
```

and **invariant** if $\rho_Y$ is trivial, that is, $f(\rho_X(g)x)=f(x)$. Convolution is translation-equivariant: shifting the input shifts the output (Chapter 14). Message passing is permutation-equivariant. A per-node classifier should be equivariant (renumber the nodes, and the predicted labels are renumbered with them); a whole-graph classifier should be invariant.

The **geometric deep learning blueprint** (Bronstein et al., 2021) builds networks from three pieces: equivariant layers, local pooling that coarsens the domain, and a final invariant readout. CNNs, GNNs, Deep Sets and Transformers are all instances with different groups and domains. Why build symmetry in rather than learn it? Building in a true symmetry reduces the set of functions the model can represent to those that respect it, which improves sample efficiency: the model need not see a molecule in a thousand orientations to learn that orientation does not matter. It also guarantees exact behaviour under the symmetry, which data augmentation (training on transformed copies) provides only approximately. Building in a false symmetry removes needed information: rotation invariance is wrong for digit recognition when "6" and "9" must be distinguished, and wrong for a robot when gravity defines "up". Recent evidence, discussed at the end of the chapter, shows that at large data and compute the advantage of built-in symmetry over augmentation shrinks, so the choice is an engineering trade-off rather than a rule.

### Sets

A set is a graph without edges, and a function on sets must be permutation-invariant: the answer for $\lbrace x_1,x_2,x_3\rbrace$ cannot depend on which element is listed first. **Deep Sets** (Zaheer et al., 2017) showed that, under conditions (countable domains, or continuity with sufficiently large latent dimension), every permutation-invariant function can be written as

```math
f(X)=\rho\Big(\sum_{x\in X}\phi(x)\Big),
```

with a per-element network $\phi$ and a network $\rho$ applied after summing. The direction "this form is invariant" is immediate, since a sum does not depend on order. The converse is the substantial part of the theorem; its proof uses the same counting idea as the injective sum in the WL section, and Wagstaff et al. (2019) showed that for continuous functions on sets of size $n$ the latent dimension must be at least $n$ in general. Permutation-equivariant layers on sets have the form $h_i'=\sigma(\lambda h_i+\gamma\sum_jh_j)$ (with matrix weights): each element is updated from itself and a summary of all elements. This is a message-passing layer on the complete graph.

**PointNet** (Qi et al., 2017) applies a shared MLP to each 3D point of a point cloud and max-pools over points, an invariant set function. Max pooling has a useful interpretation: the output depends only on a few "critical" points that reach the maximum in some channel, which makes the model robust to dropped or added non-critical points. PointNet++ adds hierarchical local grouping, essentially building a nearest-neighbour graph and applying PointNet within neighbourhoods. Transformers without positional encodings are permutation-equivariant set models. Attention-based set pooling, as in the Set Transformer and the Perceiver (Chapter 21), handles large sets by attending from a small number of learned query vectors to all elements.

### Euclidean symmetry

Molecules and physical systems are described by positions $x_i\in\mathbb{R}^3$ and features $h_i$ (the element of each atom, for instance). Physics does not change if the whole system is moved or turned, so physical predictions must respect the **Euclidean group** E(3) of rotations, reflections and translations. A transformation in E(3) maps $x\mapsto Rx+t$, where $R$ is an orthogonal $3\times3$ matrix ($R^\top R=I$; $\det R=+1$ for a rotation, $-1$ for a reflection) and $t$ is a translation vector. Two subgroups also appear: SE(3) keeps only proper rotations and translations, and O(3) or SO(3) keeps only the orthogonal part. Energies are invariant, while forces and dipoles are equivariant vectors: rotate the molecule, and the force on each atom rotates with it. Two approaches dominate.

**Invariant features.** Build the model only from invariant quantities, namely interatomic distances $\Vert x_i-x_j\Vert$ (and angles), as in SchNet and DimeNet. A distance is unchanged by $x\mapsto Rx+t$ because $\Vert Rx_i+t-Rx_j-t\Vert=\Vert R(x_i-x_j)\Vert=\Vert x_i-x_j\Vert$, using that orthogonal matrices preserve lengths. Predicting an invariant energy $E$ and computing forces as $F_i=-\partial E/\partial x_i$ makes forces automatically equivariant and conservative (curl-free), which is essential for stable molecular dynamics. The equivariance follows from the chain rule. If $E(Rx+t)=E(x)$ for all $x$, differentiate both sides with respect to $x$: the left side gives $R^\top\nabla E(Rx+t)$ and the right side $\nabla E(x)$. Multiplying by $R$ and using $RR^\top=I$ gives $\nabla E(Rx+t)=R\nabla E(x)$: the gradient at the moved configuration is the rotated gradient.

A worked example makes this concrete. Let two points have energy $E=\frac12(\Vert r_1-r_0\Vert-\ell_0)^2$, a spring with rest length $\ell_0=1$. Put them at $(0,0,0)$ and $(2,0,0)$. The distance is 2, so the energy is $\frac12(2-1)^2=1/2$. Differentiating, $\partial E/\partial r_1=(\Vert r_1-r_0\Vert-\ell_0)\thinspace(r_1-r_0)/\Vert r_1-r_0\Vert=1\cdot(1,0,0)$, so the force on the second point is $(-1,0,0)$, pulling it back toward the first, and the force on the first point is $(1,0,0)$. Rotate both points by $90°$ about the $z$ axis: they move to $(0,0,0)$ and $(0,2,0)$, the energy is still $1/2$, and the forces become $(0,1,0)$ and $(0,-1,0)$, the rotated forces. Translate both by any vector, and the forces do not change at all.

**Equivariant message passing.** Invariant models discard directions, and recovering angular information from distances alone requires many of them. EGNN (Satorras et al., 2021) instead carries the coordinates through the network and updates them along relative position vectors:

```math
m_{ij}=\phi_e\big(h_i,h_j,\Vert x_i-x_j\Vert^2\big),\quad x_i'=x_i+C\sum_{j\ne i}(x_i-x_j)\thinspace \phi_x(m_{ij}),\quad h_i'=\phi_h\Big(h_i,\sum_jm_{ij}\Big).
```

Here $\phi_e$, $\phi_x$ and $\phi_h$ are small MLPs, $\phi_x$ outputs a scalar, and $C$ is a constant such as $1/(N-1)$. The messages use only invariant inputs, and the coordinate update moves each point along a weighted sum of difference vectors.

*Proof of equivariance.* Under $x\mapsto Rx+t$, the squared distances are unchanged, so $m_{ij}$ and $h_i'$ are unchanged. The differences transform as $(Rx_i+t)-(Rx_j+t)=R(x_i-x_j)$, so the new coordinate is $Rx_i+t+C\sum_jR(x_i-x_j)\phi_x(m_{ij})=R\big(x_i+C\sum_j(x_i-x_j)\phi_x(m_{ij})\big)+t=Rx_i'+t$. The proof never used $\det R=+1$, so EGNN is equivariant to reflections too, which is right for most properties but wrong for chiral ones (below).

Higher-order equivariant networks (Tensor Field Networks, NequIP, MACE, and SE(3)-Transformers) represent features as tensors that transform by irreducible representations of the rotation group (scalars, vectors, and higher-order spherical harmonics) and combine them with Clebsch–Gordan tensor products, explained in a later section. They are more expressive and data-efficient for interatomic potentials, at higher computational cost. AlphaFold 2's structure module uses invariant point attention with a related idea: each residue carries its own local coordinate frame, and attention is computed from quantities that do not change when all frames are moved together.

**Meshes and manifolds.** A triangle mesh of a surface is a graph with extra geometry. Mesh convolutions must deal with the absence of a canonical orientation for local neighbourhoods: on a curved surface there is no global "up", so a filter cannot be rotated consistently. Gauge-equivariant CNNs handle the arbitrary choice of tangent frame at each point by requiring the output to transform correctly when that frame is turned. Spectral methods on meshes use the Laplace–Beltrami operator, the continuous counterpart of the graph Laplacian, and intrinsic methods use geodesic patches, small neighbourhoods measured along the surface.

**Testing equivariance in code.** Apply a random group element to the input, run the model, and compare with applying the corresponding transformation to the output: $\Vert f(gx)-gf(x)\Vert$ should be at floating-point rounding level in float64 (around $10^{-15}$). Test permutations, rotations (including reflections if E(3) rather than SE(3) is claimed), and translations separately, because a model can pass one and fail another. Many bugs are found this way: an absolute coordinate used as a feature (breaks translation), a non-symmetric normalization (breaks permutation), or an order-dependent reduction (breaks permutation only on some inputs, so use asymmetric test fixtures). In float32 the error is around $10^{-6}$ to $10^{-5}$, so a test there needs a tolerance that will not hide a real bug; running the test in float64 avoids the dilemma.

## Distinguish expressiveness, information transport, and symmetry

Interviewers often ask a question of the form "my GNN does not work on task X; what is wrong?". The answer depends on which of three different limitations is at play: the model may be unable to represent the distinction at all (expressiveness), the information may be unable to reach the place where it is needed (transport), or the model may respect a symmetry that the task does not have, or fail to respect one it does. This section treats each with one small, decisive example.

### A counterexample to unlimited message-passing expressiveness

Compare a cycle on six vertices with two disjoint triangles. Give every vertex the same initial feature. Both graphs have six vertices of degree two. At the first message-passing layer, each vertex receives the same multiset of two identical neighbor features, so all updated features remain identical across both graphs. Inductively (if all states are equal after layer $\ell$, the same argument applies at layer $\ell+1$), this holds at every depth. Any graph readout based only on those node features and a permutation-invariant aggregation produces the same graph representation, although the graphs differ in connectivity (one component against two) and triangle counts (zero against two).

Increasing width or depth cannot fix this particular structural limitation, because the argument holds for every choice of weights. Additional structural features, higher-order representations, suitable positional information, or operations beyond the standard local message-passing template can change the conclusion. A triangle count per node, for example, is 0 on the hexagon and 1 on the triangles. Conversely, assigning arbitrary node IDs can distinguish training graphs while destroying the intended invariance and failing to generalize. State what information the architecture is allowed to observe.

The three common aggregators lose different information. Compare the multisets $`\lbrace 1\rbrace`$ and $`\lbrace 1,1\rbrace`$: their means are both 1 and their maxima are both 1, but their sums are 1 and 2. So mean and max discard how many times a value occurs. Summation is not injective on all multisets either: $`\lbrace 1,3\rbrace`$ and $`\lbrace 2,2\rbrace`$ both sum to 4. The expressiveness results for sum aggregation therefore rely on first passing each feature through a learned map $\phi$ and on restrictions on the feature domain and the multiset size, as in the base-$`N`$ digit argument of the WL section; they do not say that summing raw features preserves everything.

### Derive a simple oversmoothing limit

Ignore nonlinearities and learned channel maps and repeatedly apply the row-normalized adjacency $P=D^{-1}A$ of a connected undirected graph with self-loops (here $A$ and $D$ already include the loops). Each row of $P$ is a probability distribution, so $P$ is the transition matrix of a random walk: from node $i$, step to a neighbour (or stay) with probability $A_{ij}/d_i$. On a connected graph with self-loops this walk is **irreducible** (every node can reach every other) and **aperiodic** (the self-loops break any fixed cycle length), so by the standard theorem on Markov chains it has a unique stationary distribution $\pi$ and converges to it from any start. For an undirected graph the stationary weights are proportional to degree, $\pi_i=d_i/\sum_kd_k$: check it by computing $`(\pi^\top P)_j=\sum_i\frac{d_i}{\sum d}\cdot\frac{A_{ij}}{d_i}=\frac{\sum_iA_{ij}}{\sum d}=\frac{d_j}{\sum d}`$, using symmetry. Therefore

```math
P^k\longrightarrow\mathbf 1\pi^\top,\qquad
P^kX\longrightarrow\mathbf 1(\pi^\top X).
```

Every node approaches the same degree-weighted average feature. On the paw with self-loops the degrees are $(3,3,4,2)$, so $\pi=(0.25,0.25,0.333,0.167)$ and every node tends to $\pi^\top f=0.25+0+0.667+0.5=1.417$. The iterates confirm it: after one step the values are $(1,1,1.5,2.5)$, after two $(1.167,1.167,1.5,2)$, after five $(1.372,1.372,1.430,1.523)$, and after twenty all four agree with 1.417 to four digits. With symmetric normalization, the limit is a projection onto the degree-weighted principal eigenvector instead. The rate depends on the remaining eigenvalues, so topology affects how quickly distinctions disappear: a well-connected graph (large spectral gap) smooths in a few steps, a long path in hundreds. Without self-loops, a bipartite graph can oscillate rather than converge to that limit, because the walk alternates between the two sides. Residual paths, normalization, learned weights, and nonlinearities change the dynamics; this linear calculation explains a mechanism, rather than proving that every deep GNN collapses in exactly this way.

**Oversquashing** is a separate limitation. A $k$-hop neighborhood can contain exponentially many nodes while all their information must pass through a fixed-width message across a narrow graph cut. Signals from distinct sources can become difficult to preserve even before node features look alike. Wider messages, shortcuts or rewiring, global attention, and task-relevant hierarchy can help, but alter cost and inductive bias. Measure whether the failure concerns long-range dependencies, node indistinguishability, optimization, or leakage before recommending a generic architecture change.

### Build an equivariant update from invariant coefficients

Let node positions be $r_i\in\mathbb{R}^3$ and node scalar features be $h_i$. For weights $a_{ij}=\phi(h_i,h_j,\Vert r_i-r_j\Vert ^2)$, which are invariant because they depend only on scalars and distances, define a vector output

```math
v_i=\sum_j a_{ij}(r_j-r_i).
```

A translation cancels in each difference. Under an orthogonal transformation $R$, squared distances and scalar features stay unchanged, while each difference becomes $R(r_j-r_i)$. Therefore $v_i$ becomes $Rv_i$. A position update $r_i'=r_i+v_i$ transforms equivariantly under rotations and translations. For a tiny example in the plane, take $r_0=(0,0)$, $r_1=(1,0)$, $r_2=(0,2)$ and $a_{ij}=e^{-\Vert r_i-r_j\Vert^2}$. Then $v_0=e^{-1}(1,0)+e^{-4}(0,2)=(0.368,0.037)$. Rotating all points by $90°$ sends $r_1$ to $(0,1)$ and $r_2$ to $(-2,0)$; the weights are unchanged and $v_0$ becomes $(-0.037,0.368)$, which is the rotated vector.

If angular information is added through dot products, it remains invariant under reflections as well; cross products instead behave as **pseudovectors** under reflections: for a reflection $M$, $(Mu)\times(Mv)=\det(M)\thinspace M(u\times v)=-M(u\times v)$. Distinguish SO(3), O(3), and SE(3) when the physical target has handedness or parity structure.

Symmetry is a constraint, not a proof of sufficient capacity. A model using only pairwise distances can lose orientation information relevant to a chiral target, such as whether a drug molecule is the left- or right-handed version, which can decide whether it works. Forces derived as the negative gradient of an invariant energy inherit rotational equivariance and translation-related conservation properties (the total force sums to zero, so momentum is conserved), but a learned force field is not automatically conservative unless that energy construction or another integrability constraint is enforced.

### Laboratory: structural indistinguishability and rotation

The next program checks the hexagon-and-triangles counterexample with matrix powers. Five rounds of sum propagation from constant features give identical results on both graphs. The trace of $A^3$ counts closed walks of length three, and each triangle contributes six of them (three starting points times two directions), so the trace is 0 for the hexagon and 12 for the two triangles: a global statistic separates the graphs that local message passing cannot. The program also checks that the vector update above rotates with the input.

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

For a smooth node signal, neighbours have similar values, so its Laplacian energy is small. A graph can also have a small-energy signal that takes one value on a large cluster and a different value on another, provided few edges connect them. The energy of such a signal is small not because the graph is smooth but because the graph is nearly cut in two. So the low end of the Laplacian spectrum describes the graph's bottlenecks, and this section makes the statement exact. The **Rayleigh quotient** makes the comparison independent of the overall scale of the signal. [Spielman, spectral graph theory lectures](https://www.cs.yale.edu/homes/spielman/561/).

### Rayleigh quotients, the Fiedler vector and Cheeger's inequality

For a symmetric matrix $M$ and a nonzero vector $f$, the Rayleigh quotient is $f^\top Mf/f^\top f$. If $f$ is an eigenvector with eigenvalue $\lambda$, the quotient equals $\lambda$. In general, write $f$ in the orthonormal eigenbasis as $f=\sum_kc_ku_k$; then the quotient is $\sum_k\lambda_kc_k^2/\sum_kc_k^2$, a weighted average of eigenvalues. So its minimum over all $f$ is the smallest eigenvalue, attained at $u_1$, and its minimum over vectors orthogonal to $u_1$ is the second eigenvalue. Repeating the argument gives the **Courant–Fischer** characterization of all eigenvalues as extremal values of the quotient: $\lambda_k=\min_{\dim S=k}\max_{f\in S\setminus0}f^\top Lf/f^\top f$, where $S$ ranges over subspaces of dimension $k$.

For the normalised Laplacian $L_{\mathrm{sym}}=I-D^{-1/2}AD^{-1/2}$, substituting $g=D^{1/2}f$ turns the quotient into a statement about edges and degrees:

```math
\frac{g^\top L_{\mathrm{sym}}g}{g^\top g}=\frac{\tfrac12\sum_{i,j}A_{ij}(f_i-f_j)^2}{\sum_id_if_i^2}.
```

The numerator is the Dirichlet energy of $f$ and the denominator is a degree-weighted size of $f$. Since $(f_i-f_j)^2\le2f_i^2+2f_j^2$, the numerator is at most $\sum_{i,j}A_{ij}(f_i^2+f_j^2)=2\sum_id_if_i^2$, so every eigenvalue is at most 2. When is 2 attained? Equality in $(f_i-f_j)^2\le2f_i^2+2f_j^2$ means $(f_i+f_j)^2=0$, so a nonzero equality vector satisfies $f_i=-f_j$ on every positive-weight edge. Within a connected component it must therefore be identically zero or alternate between two values $+c$ and $-c$ on a bipartition, with every edge crossing between the two sides. Thus an eigenvalue of 2 occurs exactly when at least one positive-degree component is **bipartite** (its nodes split into two sides with all edges between the sides, as in an even cycle). The paw contains a triangle, an odd cycle, so it is not bipartite, and its largest eigenvalue 1.729 stays below 2.

The smallest eigenvalue is 0 with $f$ constant. On a connected graph, $\lambda_2$ is the minimum over $f$ with $\sum_i d_i f_i=0$, a condition that says $g=D^{1/2}f$ is orthogonal to the first eigenvector $D^{1/2}\mathbf 1$. This removes the constant direction. The remaining minimum measures how well the graph can be split: a vector that is roughly constant on each side of a sparse cut has a small numerator (only the few cut edges contribute) and a reasonable denominator, hence a small quotient. Its minimiser is the **Fiedler vector**, whose sign pattern is the basis of spectral clustering (Chapter 10). For the paw, $\lambda_2=0.771$ and the Fiedler vector, rescaled as $f=D^{-1/2}u_2$, is proportional to $(-0.308,-0.308,0.167,0.732)$ (up to a global sign): it separates the twins 0 and 1 from the hub and the pendant node.

The quantitative statement is **Cheeger's inequality**. Define the **volume** of a vertex set as the sum of its degrees, $\mathrm{vol}\thinspace S=\sum_{i\in S}d_i$, the **cut** $\mathrm{cut}(S,\bar S)$ as the total weight of edges with one end in $S$ and the other in its complement $\bar S$, the **conductance** of $S$ as $\phi(S)=\mathrm{cut}(S,\bar S)/\min(\mathrm{vol}\thinspace S,\mathrm{vol}\thinspace\bar S)$, and the graph's conductance as $h=\min_S\phi(S)$. Conductance is small when a set is large (in volume) but attached to the rest by few edges. Then

```math
\frac{\lambda_2}{2}\le h\le\sqrt{2\lambda_2}.
```

The left inequality follows by evaluating the quotient at a well-chosen vector. Take any $S$ and set $f=\mathbf 1_S/\mathrm{vol}\thinspace S-\mathbf 1_{\bar S}/\mathrm{vol}\thinspace\bar S$, where $\mathbf 1_S$ is 1 on $S$ and 0 elsewhere. It satisfies $\sum_id_if_i=1-1=0$, so it is admissible. Only cut edges contribute to the numerator, each with $(1/\mathrm{vol}\thinspace S+1/\mathrm{vol}\thinspace\bar S)^2$, so the numerator is $\mathrm{cut}(S,\bar S)(1/\mathrm{vol}\thinspace S+1/\mathrm{vol}\thinspace\bar S)^2$. The denominator is $\mathrm{vol}\thinspace S/(\mathrm{vol}\thinspace S)^2+\mathrm{vol}\thinspace\bar S/(\mathrm{vol}\thinspace\bar S)^2=1/\mathrm{vol}\thinspace S+1/\mathrm{vol}\thinspace\bar S$. Dividing, $\lambda_2\le\mathrm{cut}(1/\mathrm{vol}\thinspace S+1/\mathrm{vol}\thinspace\bar S)$. The larger of the two reciprocals is $1/\min(\mathrm{vol}\thinspace S,\mathrm{vol}\thinspace\bar S)$, so the bracket is at most twice it, and $\lambda_2\le2\phi(S)$ for every $S$; taking the best $S$ gives $\lambda_2\le2h$. The right inequality is harder. It is proved by showing that one of the "sweep cuts" $\lbrace i:f_i\le\tau\rbrace$ of the Fiedler vector has conductance at most $\sqrt{2\lambda_2}$; it is the guarantee behind spectral partitioning, since it says that sorting nodes by the Fiedler vector and trying every threshold finds a cut that is not much worse than the best. A small $\lambda_2$ therefore certifies a bottleneck, and a bottleneck forces a small $\lambda_2$; the next section uses this to explain over-squashing.

On the paw, check the inequality by hand. The cut that separates $\lbrace0,1\rbrace$ from $\lbrace2,3\rbrace$ cuts the edges $0$–$`2`$ and $1$–$`2`$; both sides have volume 4, so its conductance is $2/4=0.5$. Cutting off the pendant node, $\lbrace3\rbrace$, cuts one edge but its volume is only 1, giving conductance 1. Trying all seven cuts shows that the best is 0.5, and indeed $0.386\le0.5\le1.242$. The Fiedler sweep finds it: sorting nodes by the Fiedler vector gives the order 0, 1, 2, 3, and the threshold after node 1 is exactly the best cut.

### The propagation operator and the renormalisation trick

GCN propagates with $P=D^{-1/2}AD^{-1/2}=I-L_{\mathrm{sym}}$, whose eigenvalues are $1-\lambda$ and therefore lie in $[-1,1]$. The value $-1$ occurs for bipartite components and corresponds to a signal that flips sign at every step (on an even cycle, the alternating vector $`(1,-1,1,-1,\ldots)`$), so repeated propagation oscillates and its gradients do not shrink. Kipf and Welling's **renormalisation trick** propagates with $\tilde P=\tilde D^{-1/2}(A+I)\tilde D^{-1/2}$ instead. For the 6-cycle every degree becomes 3, so $\tilde P=(A+I)/3$, and since the eigenvalues of the cycle's adjacency are $2\cos\theta$ for $\theta=2\pi k/6$, those of $\tilde P$ are $(1+2\cos\theta)/3$, which lie in $[-1/3,1]$. The self-loop averages each node with itself and pulls the bottom of the spectrum away from $-1$.

The effect holds in general. On a graph with positive degrees and at least one edge between distinct nodes, the largest normalized Laplacian eigenvalue decreases after adding a positive loop at every node. The argument is the Rayleigh quotient again. The numerator $\frac12\sum_{i\ne j}A_{ij}(f_i-f_j)^2$ only compares distinct vertices, so a loop contributes $(f_i-f_i)^2=0$ and the numerator stays unchanged. The denominator grows from $\sum_i d_i f_i^2$ to $\sum_i(d_i+1)f_i^2$ for every nonzero $f$. Every quotient shrinks, and so does their maximum. Repeated propagation then damps the nonstationary modes, with the rate determined by the absolute values of their propagation eigenvalues. [Wu et al., Section 2.3](https://proceedings.mlr.press/v97/wu19e.html).

### Filters as frequency responses

Write a signal in the eigenbasis of $\tilde L=I-\tilde P$ with eigenvalues $\lambda\in[0,2)$. A polynomial filter multiplies the component at frequency $\lambda$ by its **frequency response**. A weight-free GCN layer is multiplication by $\tilde P=I-\tilde L$, so it has response $1-\lambda$, and $K$ layers have $(1-\lambda)^K$. For every $\lambda$ strictly between 0 and 2 the factor $\vert1-\lambda\vert$ is below 1, so the response tends to zero: only the frequency-0 component survives deep propagation. This is the low-pass behaviour that becomes over-smoothing. On the paw the renormalised frequencies are $0$, $0.436$, $1$ and $1.148$, and three GCN layers multiply them by $1$, $0.180$, $0$ and $-0.003$.

SGC (Wu et al., 2019) applies $\tilde P^K$ once and fits a linear classifier on the result, a fixed low-pass filter that is often competitive on homophilous graphs and fast because propagation is precomputed. **Personalised PageRank propagation** (APPNP; Gasteiger et al., 2018) iterates $Z\leftarrow(1-\alpha)\tilde PZ+\alpha X$, in which each step propagates and then mixes back a share $\alpha$ of the original features. Its fixed point solves $Z=(1-\alpha)\tilde PZ+\alpha X$, that is $(I-(1-\alpha)\tilde P)Z=\alpha X$, and in the eigenbasis $\tilde P$ acts as $1-\lambda$, so

```math
Z=\alpha\big(I-(1-\alpha)\tilde P\big)^{-1}X,\qquad g(\lambda)=\frac{\alpha}{1-(1-\alpha)(1-\lambda)}=\frac{\alpha}{\alpha+(1-\alpha)\lambda}.
```

The response is at least $\alpha/(\alpha+2(1-\alpha))>0$ at every frequency, so no component of the input is annihilated however many steps are taken; the "teleport" term $\alpha X$ keeps a fixed share of each node's own features. With $\alpha=0.1$ the paw's frequencies are multiplied by $1$, $0.203$, $0.1$ and $0.088$, compared with the GCN's 0 and $-0.003$ at the top. The name comes from the random-walk picture: a walker that at each step teleports back to its start with probability $\alpha$ visits nodes with the personalised PageRank distribution, and the walk stays near home. GCNII's initial residual connection (Chen et al., 2020) has the same mechanism inside a deep network.

ChebNet uses a general polynomial filter, written in the basis of Chebyshev polynomials $T_k$ of the rescaled Laplacian $x=2L/\lambda_{\max}-I$, whose spectrum lies in $[-1,1]$. They satisfy the recursion $T_0=1$, $T_1=x$, $T_k=2xT_{k-1}-T_{k-2}$, so $K$ terms cost $K$ sparse products, and they are numerically stable because $\vert T_k\vert\le1$ on $[-1,1]$, whereas the monomials $x^k$ become nearly linearly dependent for large $k$. GCN is ChebNet with $K=1$ and tied weights, as derived at the start of the chapter. Heterophily-oriented models learn responses that are not monotone in $\lambda$ (for example, one that amplifies high frequencies to emphasize differences between neighbours), which no fixed low-pass filter can represent.

### Laboratory: spectra, Cheeger and frequency responses

The first program repeats the paw calculations of this section: the Cheeger bounds, the conductance of every cut, the Fiedler vector, and the two frequency responses. It also computes effective resistances and a commute time, which the next section explains.

```python
import itertools
import numpy as np
A = np.zeros((4, 4))
for i, j in [(0, 1), (0, 2), (1, 2), (2, 3)]:
    A[i, j] = A[j, i] = 1
d = A.sum(1); L = np.diag(d) - A
lam, U = np.linalg.eigh(np.eye(4) - A / np.sqrt(np.outer(d, d)))
fied = U[:, 1] / np.sqrt(d)
def phi(S):
    S = np.array(S, bool); return A[S][:, ~S].sum() / min(d[S].sum(), d[~S].sum())
cuts = {tuple(np.flatnonzero(b)): phi(b) for b in itertools.product([0, 1], repeat=4) if 0 < sum(b) < 4 and b[0] == 1}
h = min(cuts.values())
print(f"lambda_2 = {lam[1]:.4f}; Cheeger: {lam[1] / 2:.4f} <= h = {h:.2f} <= {np.sqrt(2 * lam[1]):.4f}")
print("conductance of each cut containing node 0:", {k: round(v, 3) for k, v in cuts.items()})
print("Fiedler vector D^-1/2 u_2:", fied.round(3))
# Effective resistance from the pseudoinverse of L, and commute time 2|E| R.
Lp = np.linalg.pinv(L); R = lambda i, j: Lp[i, i] + Lp[j, j] - 2 * Lp[i, j]
print(f"R(0,1) = {R(0, 1):.4f}, R(2,3) = {R(2, 3):.4f}, R(0,3) = {R(0, 3):.4f}; commute time 0<->3 = {2 * 4 * R(0, 3):.2f}")
# Monte Carlo check of the commute time 0 -> 3 -> 0.
rng = np.random.default_rng(0); nb = [np.flatnonzero(A[v]) for v in range(4)]
def hit(s, t):
    n = 0
    while s != t: s = rng.choice(nb[s]); n += 1
    return n
ct = np.mean([hit(0, 3) + hit(3, 0) for _ in range(20000)])
print(f"simulated commute time 0<->3: {ct:.2f}")
# Frequency responses on the paw's renormalised spectrum.
At = A + np.eye(4); dt = At.sum(1); lt = np.linalg.eigvalsh(np.eye(4) - At / np.sqrt(np.outer(dt, dt)))
print("renormalised frequencies", lt.round(4), "| GCN^3 response", ((1 - lt) ** 3).round(4),
      "| APPNP(0.1) response", (0.1 / (0.1 + 0.9 * lt)).round(4))
assert abs(R(0, 3) - 5 / 3) < 1e-12 and abs(h - 0.5) < 1e-12 and abs(ct - 40 / 3) < 0.3
```

The second program does the same on larger graphs. It builds a **barbell** (two complete graphs of 6 nodes joined by a single edge), the standard example of a bottleneck, and a 6-cycle, which is bipartite. Look at three things: the top of each spectrum, whether the Cheeger bounds bracket the best cut, and how the energy of a signal evolves under GCN and APPNP propagation.

| Quantity | Value | What it confirms |
| --- | --- | --- |
| Largest $L_{\mathrm{sym}}$ eigenvalue, barbell | 1.316 | below 2: the barbell has triangles, so it is not bipartite |
| Largest $L_{\mathrm{sym}}$ eigenvalue, 6-cycle | 2.0000 | exactly 2 for a bipartite graph |
| Barbell $\lambda_2$ | 0.0507 | small: a strong bottleneck |
| Cheeger bounds $[\lambda_2/2,\sqrt{2\lambda_2}]$ | $[0.0253,0.3183]$ | |
| Best conductance over all $2^{11}$ cuts | 0.0323 | inside the bounds, close to the lower one |
| Conductance of the Fiedler sweep cut | 0.0323 | the sweep finds the best cut, which separates the two cliques |
| 6-cycle propagation spectrum, without and with self-loops | $[-1,1]$ and $[-0.3333,1]$ | the loops move the bottom away from $-1$ |

The best cut cuts one edge, and each side has volume $6\times5+1=31$ (five edges inside the clique per node, plus the bridge), so its conductance is $1/31=0.0323$.

On a random 60-node graph the program then propagates random features and measures their normalized Dirichlet energy, which is 6.854 at the start:

| Propagation steps | GCN | APPNP, $\alpha=0.1$ |
| --- | --- | --- |
| 2 | 2.8992 | 3.7926 |
| 10 | 0.0061 | 3.0498 |
| 50 | 0.0000 | 3.0507 |

GCN drives the energy to zero (over-smoothing), while APPNP converges to its fixed point and keeps about 45% of the starting energy. At the graph's highest frequency, $\lambda=1.424$, the response of ten GCN layers is $(1-1.424)^{10}=1.88\times10^{-4}$, and that of APPNP is $0.1/(0.1+0.9\times1.424)=0.072$.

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

The linear limit derived earlier ignores the weights and nonlinearities of a real network. Oono and Suzuki (2020) included them. Let $e=\tilde D^{1/2}\mathbf 1/\Vert\tilde D^{1/2}\mathbf 1\Vert$ be the top eigenvector of $\tilde P$, a unit vector. Let $\mathcal M=\lbrace ew^\top:w\in\mathbb R^C\rbrace$ be the set of feature matrices whose every column is a multiple of $e$; in such a matrix, node $i$'s feature row is $e_iw^\top$, so nodes differ only through the scalar $e_i\propto\sqrt{\tilde d_i}$, that is, only by degree. Let $d_{\mathcal M}(X)=\Vert(I-ee^\top)X\Vert_F$ be the distance of $X$ to this set ($I-ee^\top$ removes the $e$-component of every column, and $\Vert\cdot\Vert_F$ is the Frobenius norm, the square root of the sum of squared entries). Let $\lambda<1$ be the largest absolute eigenvalue of $\tilde P$ other than the top one (connected, non-bipartite graph) and $s=\Vert W\Vert_2$, the largest singular value of the weight matrix. The key computation takes three steps. Because $e$ is an eigenvector of the symmetric $\tilde P$, the projector $I-ee^\top$ commutes with $\tilde P$. On the subspace orthogonal to $e$, $\tilde P$ stretches no vector by more than $\lambda$. Multiplying on the right by $W$ stretches each row by at most $s$. Together,

```math
d_{\mathcal M}(\tilde PXW)=\Vert\tilde P(I-ee^\top)XW\Vert_F\le\lambda\thinspace s\thinspace d_{\mathcal M}(X).
```

They also showed that ReLU does not increase $d_{\mathcal M}$ (it uses the positivity of $e$). Hence, if $s_\ell\lambda<1$ in every layer, the representation converges to $\mathcal M$ exponentially, and nodes become distinguishable only by degree and connected component. On the paw, $\lambda=0.564$, so any weight matrices with $\Vert W\Vert_2<1/0.564=1.77$ guarantee collapse. The theorem is a sufficient condition: when $s\lambda>1$ it says nothing, and features may or may not collapse.

Wu et al. (2023) extended the conclusion to attention-based GNNs, including GAT and graph Transformers, by treating them as time-varying, state-dependent products of matrices and using the joint spectral radius; according to their abstract, attention cannot prevent over-smoothing, and expressive power is still lost exponentially. Rusch, Bronstein and Mishra (2023) survey measures and remedies; the remedies with a mechanism are those that break the contraction: initial residuals and PPR teleport (above), normalisations that renormalise the component orthogonal to $e$ (PairNorm), and gradient-gating or graph-coupled oscillator dynamics.

The importance of over-smoothing in practice is now debated, and an interviewer may test whether you know it. Park et al. (2025), in a position paper titled "The Oversmoothing Fallacy", argue that its role has been overstated. According to them, earlier studies confused it with **vanishing gradients**, which come from the weight matrices and activations and not from averaging over neighbours, and standard remedies such as skip connections and normalization let deep networks train well. (The version of December 2026 has the new title "Stop Blaming Aggregation in Deep GNNs Based on Incomplete Evidence".) Arnaiz-Rodriguez and Errica (2025, ICLR 2026) list nine widely shared beliefs about over-smoothing, over-squashing and heterophily and give counterexamples to their universal forms. These are position papers and we report their claims from their abstracts. The careful position is that the contraction above is a theorem about a model class, that real networks with residuals and normalization may or may not be in that class, and that depth problems in practice should be diagnosed by measurement.

### Sensitivity, commute time and effective resistance

Over-squashing concerns how much node $i$'s output can depend on node $j$'s input. Measure it by the Jacobian $\partial h_i^{(L)}/\partial x_j$, the matrix of partial derivatives of the output at $i$ with respect to the input at $j$. For a linear message-passing network $H^{(\ell+1)}=\tilde PH^{(\ell)}W^{(\ell)}$, unrolling gives $H^{(L)}=\tilde P^LXW^{(0)}\cdots W^{(L-1)}$, so row $i$ depends on row $j$ of $X$ only through the scalar $`(\tilde P^L)_{ij}`$, and the Jacobian is $`\partial h_i^{(L)}/\partial x_j=(\tilde P^L)_{ij}\big(W^{(0)}\cdots W^{(L-1)}\big)^\top`$. With nonlinearities whose slope is at most $c$ (Lipschitz constant $c$) and $\Vert W^{(\ell)}\Vert\le w$, each layer multiplies the bound by at most $cw$, so

```math
\Big\Vert\frac{\partial h_i^{(L)}}{\partial x_j}\Big\Vert\le(cw)^L\thinspace(\tilde P^L)_{ij}.
```

This is Topping et al.'s (2022) starting point: the topology enters only through $`(\tilde P^L)_{ij}`$, the probability-like mass of $L$-step walks from $j$ to $i$, which is tiny when $j$ is reachable only through a bottleneck. Di Giovanni et al. (2023) analysed the three factors separately and, by their abstract, proved that width (larger $w$) can mitigate over-squashing but makes the whole network more sensitive; that depth cannot help, because adding layers lets over-squashing be dominated by vanishing gradients; and that topology matters most, since over-squashing occurs between nodes at high **commute time**, the expected time for a random walk to go from $i$ to $j$ and back.

Commute time has a beautiful formula. Treat each edge as a unit resistor and let $R_{ij}$ be the **effective resistance** between $i$ and $j$, the voltage needed to push one unit of current from $i$ to $j$. In matrix form $R_{ij}=(e_i-e_j)^\top L^+(e_i-e_j)$, where $L^+$ is the pseudoinverse of the Laplacian and $e_i$ the $i$-th unit vector. Then commute time equals $2\vert E\vert R_{ij}$. This identity assumes a connected unweighted graph. [Chandra et al., 1996](https://homes.cs.washington.edu/~ruzzo/papers/resist.pdf). Resistance is additive in series and sub-additive in parallel (two parallel paths of resistance $a$ and $b$ give $`ab/(a+b)`$), so a single bridge between two dense clusters dominates it.

Compute it by hand on the paw. Between nodes 0 and 1 there are two paths: the direct edge (resistance 1) and the path through node 2 (two edges in series, resistance 2). In parallel they give $1\cdot2/(1+2)=2/3$. Between 0 and 2 the same reasoning gives $2/3$. The edge $2$–$`3`$ is a bridge, a single resistor of 1. So from node 0 to node 3 the resistance is $2/3+1=5/3$, and with $\vert E\vert=4$ edges the commute time is $2\cdot4\cdot5/3=13.3$ steps. A simulation of 20,000 random walks in the program above gives 13.3 as well. Node 3 is the hardest node to reach, and in a large graph the analogous nodes behind bridges are exactly where messages get squashed.

Black et al. (2023) proposed total effective resistance as a bound on the total over-squashing of a graph and a rewiring algorithm that adds the edges that reduce it most. Effective resistance gives the right intuition for rewiring: an added edge helps in proportion to how much it shortcuts the resistance between the clusters it joins, and the cost is a changed inductive bias (the new edge may connect unrelated nodes).

### What the long-range benchmarks show

The Long Range Graph Benchmark (Dwivedi et al., 2022) was built to need long-range interactions, for example predicting properties of peptides that depend on atoms far apart along the chain. Its first results showed graph Transformers, which attend across the whole graph in one layer, well ahead of message-passing networks, and this gap was read as evidence of over-squashing.

Tönshoff et al. (2023) re-evaluated it and found, per their abstract, that the gap had been overestimated because the message-passing baselines used suboptimal hyperparameters, and that it vanished entirely on several datasets after basic tuning. They also reported missing feature normalization on the vision datasets and a faulty implementation of the link-prediction metric.

The lesson is about evidence, not about the mechanism. Over-squashing is real and follows from the sensitivity bound above. But a benchmark gap attributed to it is evidence only after the baselines have been tuned with the same effort as the new model.

### Laboratory: the weighted contraction and resistance-predicted sensitivity

The program has two parts. The first tests the Oono–Suzuki bound on a 40-node random graph: it scales random weight matrices so that $s\lambda$ is 0.8 (where the theorem guarantees collapse) or 1.6 (where it says nothing), applies 12 ReLU layers, and records the distance to the degree subspace $\mathcal M$ after each layer. Look at whether the per-layer ratio stays below $s\lambda$.

| $s\lambda$ | Median ratio per layer | Largest ratio | Bound held every layer | Distance after 12 layers |
| --- | --- | --- | --- | --- |
| 0.8 | 0.171 | 0.383 | yes | $4.0\times10^{-8}$ |
| 1.6 | (no guarantee) | | yes | $4.5\times10^{-3}$ |

Even at $s\lambda=1.6$ the features collapsed, because the bound is loose for random weights: the theorem is sufficient, not necessary.

The second part tests the link between effective resistance and sensitivity on a barbell of two 8-cliques. Within a clique, two nodes are joined by many parallel paths, and the resistance is 0.250. Between cliques, the path goes through the bridge: 0.25 on each side plus 1 for the bridge, 1.500 in total. The six-layer sensitivity $`\sum_{\ell\le6}(\tilde P^\ell)_{ij}`$ follows the resistance:

| Pair | Effective resistance | Sensitivity |
| --- | --- | --- |
| Within a clique | 0.250 | 0.726 |
| Across the bridge | 1.500 | 0.0151 |
| Across, after adding one edge between the cliques | 0.875 | 0.0293 |

Over all pairs, the rank correlation between resistance and $-\log$ sensitivity was 0.81. Adding one edge reduced the total resistance from 106.0 to 65.6 and nearly doubled the cross-clique sensitivity: rewiring by resistance works in the direction the theory predicts.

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

1-WL colours single nodes. The **$k$-dimensional Weisfeiler–Leman** test colours $k$-tuples of nodes instead, starting from the isomorphism type of each tuple (for $k=2$: is it a pair of equal nodes, of adjacent nodes, or of non-adjacent nodes?) and refining with the colours of the tuples obtained by replacing one coordinate. Its "folklore" variant $k$-FWL refines the colour of $(u,v)$ (for $k=2$) by the multiset over all $w$ of the pairs of colours $\big(c(u,w),c(w,v)\big)$, which is what makes it see paths of length two between $u$ and $v$. That is enough to see triangles: an edge $(u,v)$ lies on a triangle exactly when some $w$ has both $(u,w)$ and $(w,v)$ coloured "adjacent". So 2-FWL separates the hexagon from the two triangles, which 1-WL cannot. In general $k$-FWL is as powerful as $(k+1)$-WL. The hierarchy is strict, each level costs $O(n^k)$ memory (2-FWL on a graph with 10,000 nodes already stores $10^8$ pair colours), and Cai, Fürer and Immerman (1992) constructed, for every $k$, non-isomorphic graphs that $k$-WL cannot distinguish, so no fixed level is a complete isomorphism test. [Cai, Fürer and Immerman, 1992](https://vlsicad.eecs.umich.edu/BK/SAUCY/papers/opt.pdf). Different papers use different tuple-refinement conventions. State the actual refinement rule before comparing the expressiveness of a particular tuple GNN with a WL level. [Morris et al., 2019](https://arxiv.org/abs/1810.02244).

A more practical measure is what a model can **count**. A **homomorphism** from a pattern graph $F$ to $G$ is a map from the vertices of $F$ to those of $G$ that sends every edge to an edge (it need not be injective, so two pattern vertices may land on the same graph vertex), and $\mathrm{hom}(F,G)$ counts them. Two examples can be computed with matrix powers. A homomorphism from the path with $k$ edges is a walk of length $k$, so $\mathrm{hom}(P_k,G)=\mathbf 1^\top A^k\mathbf 1$. A homomorphism from the $k$-cycle is a closed walk of length $k$, so $\mathrm{hom}(C_k,G)=\mathrm{tr}(A^k)$. On the paw, $\mathrm{hom}(P_1,G)=8$ (each of the 4 edges in two directions), and $\mathrm{hom}(C_3,G)=6$ (one triangle, three starting points, two directions).

Dell, Grohe and Rattan (2018) showed that two graphs are 1-WL-equivalent exactly when they have the same homomorphism counts from every tree, and $k$-WL-equivalent exactly when the counts agree for every pattern of treewidth at most $k$ under the refinement convention in the paper. [Dell, Grohe and Rattan, 2018](https://arxiv.org/abs/1802.08876). Treewidth measures how far a graph is from a tree (trees have treewidth 1, cycles 2). Message-passing networks therefore "see" tree-shaped statistics and are blind to cycles beyond what trees reveal. Zhang et al. (2024) made this the basis of a quantitative framework: by their abstract, the **homomorphism expressivity** of an architecture, the set of patterns whose homomorphism counts it can compute, is a complete measure that allows direct comparison between architectures (subgraph GNNs, local and folklore variants) and determines which substructures they can count. Positional and structural encodings add expressivity in the same currency: random-walk encodings $`\big((D^{-1}A)^k\big)_{ii}`$ are normalised closed-walk counts, and Laplacian eigenvectors add spectral information with the sign and basis ambiguities discussed in Q5.

### Static and dynamic attention

In GAT the score is $e_{ij}=\mathrm{LeakyReLU}(a_1^\top Wh_i+a_2^\top Wh_j)$, where $a=[a_1;a_2]$ is split into the halves that multiply the receiver and the sender. LeakyReLU is strictly increasing, so for a fixed receiver $i$ the first term is a constant shift and the ranking of senders $j$ is the ranking of $a_2^\top Wh_j$, the same for all receivers: GAT computes **static** attention, a single global ordering of nodes that each receiver then restricts to its own neighbourhood ([Brody, Alon and Yahav, 2022](https://arxiv.org/abs/2105.14491)). We saw it on the paw: with $a_2=1$ every node ranks its neighbours by their value, so node 2 preferred node 3 and node 3 preferred itself, the largest values available. GATv2 moves the nonlinearity inside, $e_{ij}=a^\top\mathrm{LeakyReLU}(W[h_i\Vert h_j])$, so the receiver's features pass through the nonlinearity together with the sender's and can change which sender scores highest; it is a universal approximator of scoring functions in the sense of their paper. The difference matters on tasks where which neighbour is relevant depends on the receiving node, such as a dictionary-lookup task in which each receiver must find the neighbour holding its own key.

### What neighbour sampling estimates

Suppose a node has $d$ neighbours with scalar features $x_1,\ldots,x_d$, and we sample exactly $S$ of them uniformly without replacement, with $1\le S\le d$. Write $I_j=1$ if neighbour $j$ is selected and zero otherwise. The estimate of the full mean $\bar x=d^{-1}\sum_jx_j$ is $\widehat x=S^{-1}\sum_j I_jx_j$. Each inclusion probability is $\mathbb E[I_j]=S/d$ (by symmetry every neighbour is equally likely to be among the $S$ chosen), so $\mathbb E[\widehat x]=S^{-1}\sum_j(S/d)x_j=\bar x$. Multiplying the sampled mean by $d$ estimates the full sum.

For the variance, assume $d>1$ and center the features: let $v_j=x_j-\bar x$ and $\sigma^2=d^{-1}\sum_jv_j^2$. Then $\widehat x-\bar x=S^{-1}\sum_jI_jv_j$ (because $\sum_jI_j=S$). Two distinct neighbours are both included with probability $\frac Sd\cdot\frac{S-1}{d-1}$ (pick one, then the other among the rest). Expanding the second moment of $S^{-1}\sum_j I_jv_j$ and using $I_j^2=I_j$ gives

```math
\mathop{\mathrm{Var}}\nolimits (\widehat x)
=\frac{1}{S^2}\left[
\frac Sd\sum_j v_j^2+
\frac{S(S-1)}{d(d-1)}\sum_{j\ne k}v_jv_k
\right].
```

The centered features sum to zero, so $0=(\sum_jv_j)^2=\sum_jv_j^2+\sum_{j\ne k}v_jv_k$, that is, $\sum_{j\ne k}v_jv_k=-\sum_jv_j^2=-d\sigma^2$. Substituting, the bracket is $S\sigma^2-S(S-1)\sigma^2/(d-1)=S\sigma^2(d-S)/(d-1)$, and

```math
\mathop{\mathrm{Var}}\nolimits (\widehat x)=\frac{\sigma^2}{S}\cdot\frac{d-S}{d-1}.
```

The first factor is the familiar variance of a mean of $S$ independent draws; the second, the **finite-population correction**, is below 1 and reaches 0 at $S=d$, when the "sample" is the whole neighbourhood. With one neighbour the only possible sample is that neighbour, and the variance is zero. On the paw, node 2's neighbours have values 1, 0 and 3, with mean $4/3$ and $\sigma^2=10/3-16/9=14/9$. Sampling $S=2$ of them gives the three pair means 0.5, 2 and 1.5, whose average is $4/3$ (unbiased) and whose variance is 0.389, which is $(14/9)/2\cdot1/2$, as the formula says.

**Practice.** Two neighbours have features $-1$ and $1$. The full mean is zero, and sampling one uniformly still gives an estimate with mean zero. Now apply ReLU to the result. The full mean followed by ReLU gives zero. The sampled result after ReLU is zero or one with equal probability, giving mean $1/2$. This shows why an unbiased aggregate need not give an unbiased **layer output**, even in the first layer: a nonlinear function of an unbiased estimate is biased in general (Jensen's inequality for convex functions). Later layers can add further sampling and nonlinearities. A fan-out of $(25,10)$ limits the number of visited nodes per seed to at most $1+25+250=276$ before deduplication.

In code, a sampler builds the computation from the outside in. For a batch of seed nodes, it samples up to $k_1$ neighbours of each seed, then up to $k_2$ neighbours of each of those, and so on; the layers are then evaluated from the outermost hop toward the seeds. The next program implements this with a graph stored in **CSR** form (compressed sparse rows: an array `indptr` such that the neighbours of $v$ are `indices[indptr[v]:indptr[v+1]]`, the format graph libraries use). It checks two things: with a fan-out at least as large as every degree, the sampled computation equals the full-graph computation exactly; and with fan-out 3 it touches a small part of the graph at the price of an error. It ends with the paw example above.

```python
import numpy as np, torch
torch.manual_seed(0); rng = np.random.default_rng(5)
# A random graph in CSR form (indptr, indices): the neighbours of v are indices[indptr[v]:indptr[v+1]].
n = 300; A = (rng.random((n, n)) < 0.03); A = np.triu(A, 1); A = A | A.T
indptr = np.concatenate([[0], np.cumsum(A.sum(1))]); indices = np.concatenate([np.flatnonzero(r) for r in A])
X = torch.randn(n, 8, dtype=torch.float64)

def sample_blocks(seeds, fanouts):
    """Return node sets per hop (outermost first) and, per layer, the sampled (dst, src) pairs."""
    layers, frontier = [], np.unique(seeds)
    for k in fanouts:
        dst, src = [], []
        for v in frontier:
            nb = indices[indptr[v]:indptr[v + 1]]
            pick = nb if len(nb) <= k else rng.choice(nb, k, replace=False)
            dst += [v] * len(pick); src += list(pick)
        layers.append((np.array(dst, int), np.array(src, int)))
        frontier = np.unique(np.concatenate([frontier, src]))
    return layers[::-1]                                   # compute from the outermost hop inwards

def sage_mean(h, dst, src, W_self, W_nb):
    agg = torch.zeros_like(h).index_add_(0, torch.as_tensor(dst), h[torch.as_tensor(src)])
    cnt = torch.zeros(len(h), dtype=h.dtype).index_add_(0, torch.as_tensor(dst), torch.ones(len(dst), dtype=h.dtype))
    return torch.relu(h @ W_self + (agg / cnt.clamp(min=1)[:, None]) @ W_nb)

W = [(torch.randn(8, 8, dtype=torch.float64) / 3, torch.randn(8, 8, dtype=torch.float64) / 3) for _ in range(2)]
full_dst, full_src = np.nonzero(A)                        # every edge, both directions
def full_model(h):
    for Ws, Wn in W: h = sage_mean(h, full_dst, full_src, Ws, Wn)
    return h
seeds = np.array([0, 1, 2, 3])
def sampled_model(fanouts):
    blocks, h = sample_blocks(seeds, fanouts), X
    for (dst, src), (Ws, Wn) in zip(blocks, W): h = sage_mean(h, dst, src, Ws, Wn)
    return h[seeds]
exact = full_model(X)[seeds]
big = sampled_model((n, n))                               # fan-out >= degree: no sampling, exact
torch.testing.assert_close(big, exact)
errs = [(sampled_model((3, 3)) - exact).norm().item() for _ in range(200)]
touched = len(np.unique(np.concatenate([b[1] for b in sample_blocks(seeds, (3, 3))] + [seeds])))
print(f"max degree {A.sum(1).max()}, mean degree {A.sum(1).mean():.1f}")
print(f"fan-out (n, n) equals full-graph output; fan-out (3, 3): mean error {np.mean(errs):.3f} (norm of exact output {exact.norm():.3f}), nodes touched {touched} of {n}")
# Exact variance of the sampled mean for the paw's node 2 (neighbour values 1, 0, 3), sample S = 2 of d = 3.
v = np.array([1., 0., 3.]); means = [v[[i, j]].mean() for i in range(3) for j in range(i + 1, 3)]
sig2 = v.var(); print(f"pair means {means}; mean {np.mean(means):.4f}; variance {np.var(means):.4f}; formula {sig2 * (3 - 2) / (2 * 2):.4f}")
```

### Link prediction from paths and labels

Classical link-prediction heuristics are path statistics: common neighbours $`(A^2)_{uv}`$, the number of length-two paths between $u$ and $v$; Adamic–Adar $\sum_{w\in N(u)\cap N(v)}1/\log d_w$, which down-weights hubs, because sharing a celebrity as a friend says less than sharing an obscure acquaintance; and the **Katz index** $`\sum_{\ell\ge1}\beta^\ell(A^\ell)_{uv}=\big[(I-\beta A)^{-1}-I\big]_{uv}`$, which counts paths of every length with a discount $\beta$ per step, convergent for $\beta<1/\rho(A)$ ($\rho$ is the largest absolute eigenvalue). They remain strong baselines.

A GNN that embeds nodes independently and scores pairs by $z_u^\top z_v$ cannot represent them in general. Nodes that are automorphic (exchanged by a symmetry of the graph) receive identical embeddings from any permutation-equivariant model. On a hexagon with constant features, all six nodes are automorphic, so the pair $(0,1)$, an edge, and the pair $(0,3)$, the opposite node, get the same score, although one pair is adjacent and the other is three hops apart. The **labeling trick** (Zhang et al., 2021) marks the two target nodes before message passing (for example, by an extra feature that is 1 on the targets and 0 elsewhere), which breaks the symmetry: now node 1 "knows" that it is next to a marked node and node 3 does not. Their theorem states that a node-most-expressive GNN combined with a valid labeling trick is most expressive for links. SEAL, distance encodings and NBFNet are instances. The cost is one message-passing run per query pair or per source node, instead of one run for all nodes.

The evaluation protocol matters as much as the model. The next program builds a random geometric graph (nodes are points in the unit square, linked when close), holds out 10% of the edges, and ranks each held-out edge against 1,000 random non-edges, reporting **Hits@50**, the fraction of held-out edges scored above the 50th-best negative. It compares the common-neighbour heuristic with a two-layer GCN encoder and dot-product decoder (a graph autoencoder), trained once correctly and once with the test edges left in the message-passing graph. In our run common neighbours scored 0.99, the correctly trained autoencoder 0.57, and the leaky one 0.87: the leak inflated the score by 30 points, and the honest neural model lost to a one-line heuristic on a graph whose edges are explained by locality. Neither conclusion would be visible without the baseline and the clean split.

```python
import numpy as np, torch, torch.nn.functional as F
torch.manual_seed(0); rng = np.random.default_rng(6)
# Random geometric graph (nodes close in the plane are linked); hold out 10% of edges for testing.
n = 200; pts = rng.random((n, 2))
A = np.triu(((pts[:, None] - pts[None]) ** 2).sum(-1) < 0.12 ** 2, 1); edges = np.argwhere(A)
perm = rng.permutation(len(edges)); n_test = len(edges) // 10
test_pos, train_pos = edges[perm[:n_test]], edges[perm[n_test:]]
def neg_pairs(k):                                          # random non-edges as negatives
    out = []
    while len(out) < k:
        u, v = rng.integers(n, size=2)
        if u != v and not A[min(u, v), max(u, v)]: out.append((u, v))
    return np.array(out)
test_neg = neg_pairs(1000)

def norm_adj(e):
    M = np.zeros((n, n)); M[e[:, 0], e[:, 1]] = M[e[:, 1], e[:, 0]] = 1; M += np.eye(n)
    d = M.sum(1); return torch.tensor(M / np.sqrt(np.outer(d, d)))
def hits_at_k(score, k=50):
    s_pos, s_neg = score(test_pos), score(test_neg)
    kth = np.sort(s_neg)[-k]; return float(np.mean(s_pos > kth))

def train_gae(msg_edges, epochs=200):
    Ah = norm_adj(msg_edges); X = torch.eye(n, dtype=torch.float64)          # featureless: one-hot inputs
    W1 = torch.nn.Linear(n, 32).double(); W2 = torch.nn.Linear(32, 16).double()
    opt = torch.optim.Adam(list(W1.parameters()) + list(W2.parameters()), lr=0.01)
    pos = torch.tensor(train_pos)
    for _ in range(epochs):
        Z = W2(Ah @ torch.relu(W1(Ah @ X)))
        neg = torch.tensor(neg_pairs(len(pos)))
        lp = (Z[pos[:, 0]] * Z[pos[:, 1]]).sum(1); ln = (Z[neg[:, 0]] * Z[neg[:, 1]]).sum(1)
        loss = F.binary_cross_entropy_with_logits(torch.cat([lp, ln]), torch.cat([torch.ones_like(lp), torch.zeros_like(ln)]))
        opt.zero_grad(); loss.backward(); opt.step()
    Z = Z.detach().numpy(); return lambda p: (Z[p[:, 0]] * Z[p[:, 1]]).sum(1)

M = np.zeros((n, n)); M[train_pos[:, 0], train_pos[:, 1]] = M[train_pos[:, 1], train_pos[:, 0]] = 1
cn = M @ M
print(f"edges {len(edges)}, test positives {n_test}, test negatives {len(test_neg)}")
print(f"Hits@50 common neighbours (train graph only): {hits_at_k(lambda p: cn[p[:, 0], p[:, 1]] + 1e-6 * rng.random(len(p))):.2f}")
print(f"Hits@50 GCN autoencoder, test edges removed:   {hits_at_k(train_gae(train_pos)):.2f}")
print(f"Hits@50 GCN autoencoder, test edges LEAKED:    {hits_at_k(train_gae(edges)):.2f}")
```

### Laboratory: beyond 1-WL, static attention, sampling variance and labeling

The program tests five claims of this section. Look at each line of its output against the table.

| Claim | Measurement |
| --- | --- |
| 1-WL cannot separate the hexagon from two triangles; 2-FWL can | 1-WL: not distinguished; 2-FWL: distinguished |
| 1-WL-equivalent graphs have equal tree counts | paths with 1, 2, 3 edges: $(12,12)$, $(24,24)$, $(48,48)$ |
| Cycle counts can differ | $C_3$: $(0,12)$; $C_4$: $(36,36)$; $C_5$: $(0,60)$ |
| GAT ranks keys the same way for every query | top-ranked key: 1 distinct key for 12 queries with GAT, 6 with GATv2 |
| The sampled mean is unbiased with variance $\frac{\sigma^2}{S}\frac{d-S}{d-1}$ | 10 of 50 neighbours, 200,000 draws: bias $+0.0004$, variance 0.05939 against 0.05968 |
| The Katz closed form equals the series | pair $(0,1)$: 0.1396 both ways |
| Labeling breaks the symmetry of automorphic nodes | hexagon: nodes 1 and 3 identical; after labeling node 0, scores 0.2222 for $(0,1)$ and 0.0741 for $(0,3)$ |

The labeled scores can be checked by hand. With self-loops every hexagon node has degree 3, so one propagation step averages a node with its two neighbours. Starting from the indicator of node 0, three steps give node 1 the value $6/27=0.2222$ and node 3, three hops away, only $2/27=0.0741$.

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

Invariant models such as SchNet see a molecule only through its interatomic distances. Is anything lost? For a complete set of distances, the answer is "only the orientation and the handedness", and the proof is a short calculation called classical multidimensional scaling.

Suppose the rows of $X$ contain labelled points $x_i\in\mathbb R^3$, and we know every squared distance $`D^{(2)}_{ij}=\Vert x_i-x_j\Vert^2`$. Distances do not change under translation, so we may translate the cloud to have mean zero. If $\mathbf 1$ is the column of ones, $J=I-\mathbf 1\mathbf 1^\top/n$ subtracts the mean from each coordinate column, so $X_c=JX$ is the centred point matrix. Write $`a_i=\Vert(X_c)_i\Vert^2`$ for the squared length of the $i$-th centred point. Expanding $\Vert x_i-x_j\Vert^2=\Vert x_i\Vert^2+\Vert x_j\Vert^2-2x_i^\top x_j$ for the centred points gives, in matrix form,

```math
D^{(2)}=a\mathbf 1^\top+\mathbf 1a^\top-2X_cX_c^\top.
```

Since $J\mathbf 1=0$ and $JX_c=X_c$, multiplying by $J$ on both sides kills the first two terms ($Ja\mathbf 1^\top J=Ja(J\mathbf 1)^\top=0$, and similarly for the second). Thus $G=-JD^{(2)}J/2=X_cX_c^\top$ is the **Gram matrix** of centred dot products, computed from distances alone. It has at most three positive eigenvalues, since it is a product of matrices with three columns. Write $G=V\Lambda V^\top$ and scale its top eigenvectors by the square roots of those eigenvalues, $Y=V_3\Lambda_3^{1/2}$; then $YY^\top=G=X_cX_c^\top$, so $Y$ has the same dot products, hence the same distances, as the original cloud. Add zero columns when the points lie in a lower-dimensional space. Two point matrices with the same Gram matrix differ by an orthogonal transformation, $Y=X_cQ$ for some orthogonal $Q$. Any rotation or reflection leaves the Gram matrix intact, so the distances determine the cloud exactly up to those transformations and translation, and no further.

For example, consider the origin and the three unit coordinate vectors. Reflect their first coordinate. All distances stay the same, but the signed volume of their ordered tetrahedron, $\det[x_1-x_0,x_2-x_0,x_3-x_0]/6$, changes from $1/6$ to $-1/6$. The determinant of the three displacement vectors multiplies by $\det R$, so proper rotations preserve that sign while reflections reverse it. A distance-only representation cannot predict this signed target. It can still predict the unsigned volume. The same reasoning explains why chirality, the difference between a molecule and its mirror image, is invisible to any model built from distances alone.

Message-passing models use distances only inside a cutoff and aggregate them into local multisets, and that is not complete. Pozdnyakov et al. (2020) produced counterexamples to the belief that three-body descriptors (distances and angles of neighbour pairs) uniquely specify an atom's environment: distinct configurations that any model using three- or even four-body features maps to identical results. Summing many atom-centred contributions into a global energy mitigates the deficiency without removing it (from their abstract). This is one argument for higher **body order** (features that depend jointly on many neighbours, not on pairs or triples separately) and for equivariant features that carry orientation.

### Irreducible representations and tensor products

Equivariant networks for 3D data organise features by how they rotate. A scalar (an energy, a charge) does not change under rotation. A vector (a force, a dipole) is multiplied by the rotation matrix $R$. A matrix-valued quantity such as a stress tensor $S$ transforms as $RSR^\top$. Some of these transformations can be split into smaller pieces that transform independently, and the pieces that cannot be split further are the **irreducible representations**. The irreducible representations of SO(3) are indexed by the degree $\ell=0,1,2,\dots$ with dimension $2\ell+1$: scalars ($\ell=0$, dimension 1), vectors ($\ell=1$, dimension 3), symmetric traceless matrices ($\ell=2$, dimension 5) and so on. The spherical harmonics $Y_\ell(\hat r)$ of a direction $\hat r$ transform by the degree-$`\ell`$ Wigner matrix $D^{(\ell)}(R)$, which is why they are the standard way to turn an interatomic direction into features of each degree.

To combine features equivariantly, networks multiply them. The product of two features of degrees $\ell_1$ and $\ell_2$ decomposes into degrees $\vert\ell_1-\ell_2\vert,\dots,\ell_1+\ell_2$, with the change of basis given by **Clebsch–Gordan coefficients**. This tensor product is the general bilinear equivariant operation (every bilinear equivariant map is a combination of its components), and it is the core of Tensor Field Networks, NequIP and MACE. The smallest example is two vectors, and it is worth doing by hand. The outer product $uv^\top$ has 9 entries. Split it into three parts: the trace $u\cdot v$, the antisymmetric part, whose three independent entries are the components of $u\times v$, and the symmetric part with its trace removed, $\frac12(uv^\top+vu^\top)-\frac13(u\cdot v)I$. Under a rotation $R$, $u\cdot v$ is unchanged ($\ell=0$), $u\times v$ becomes $R(u\times v)$ ($\ell=1$), and the symmetric traceless part becomes $R(\cdot)R^\top$ ($\ell=2$). The dimensions add up: $9=1+3+5$. For $u=(1,0,0)$ and $v=(0,1,0)$, the three parts are $0$, $(0,0,1)$ and a matrix with $1/2$ in the two off-diagonal $xy$ positions. Under an improper orthogonal map (a reflection), the cross product picks up the determinant's sign: it is a pseudovector, so O(3)-equivariant networks track parity in addition to degree.

NequIP (Batzner et al., 2021) builds messages as tensor products of neighbour features with $R(r_{ij})Y_\ell(\hat r_{ij})$ for a learned radial function $R$ of the distance $r_{ij}$. MACE (Batatia et al., 2022) forms, at each atom, a basis of single neighbour contributions and takes symmetrised tensor powers of it, which yields many-body correlations of high order inside a single layer rather than through depth; this is the body-order argument of the previous subsection turned into an architecture. Tensor products cost $O(L^6)$ for maximal degree $L$ in the direct implementation. Rotating each edge onto a fixed axis reduces SO(3) convolutions to SO(2) ones of cost $O(L^3)$ [Passaro and Zitnick, 2023](https://proceedings.mlr.press/v202/passaro23a.html), which is what made EquiformerV2's higher degrees affordable.

### Conservative and direct forces

A force field obtained as $F=-\nabla E$ of an invariant energy has three properties that matter for simulation. Its Jacobian $\partial F/\partial x$ is minus the Hessian of $E$, which is symmetric. It does zero work around any closed loop in configuration space, because the work along a path is the difference of $E$ between the endpoints, and a loop returns to its start. And it conserves total energy in molecular dynamics up to integration error, so a long simulation does not heat up or cool down by itself. A network that predicts forces directly as equivariant outputs saves the backward pass but has none of these properties: equivariance does not imply integrability. A field can rotate correctly with the molecule and still push the system around a loop while gaining energy.

Fu et al. (2025) proposed, per their abstract, to test interatomic potentials on their ability to conserve energy in molecular dynamics, observed that lower held-out errors did not always translate into better physical property predictions, found improved correlations for models that pass the test, and built eSEN on these observations. The scale of the field changed in 2024 and 2025. MACE-MP-0 (Batatia et al., arXiv 2023, journal version 2025) trained a single MACE model on about 150,000 inorganic crystals from the Materials Project and reported, per its abstract, stable molecular dynamics across a wide range of molecules and materials, with fine-tuning on a handful of application-specific data points when ab initio accuracy is needed. UMA (Wood et al., 2025) was trained on about half a billion 3D atomic structures across molecules, materials and catalysts, fitted empirical scaling laws, and uses a mixture of linear experts so that a 1.4-billion-parameter model has about 50 million active parameters per structure (from the abstract). At the same time, the Orb models (Neumann et al., 2024) deliberately dropped architectural equivariance, learning the symmetry from data, and reported, per their abstract, faster inference than other universal potentials and competitive accuracy on the Matbench Discovery benchmark; the Orb-v3 report (2025) states that non-equivariant, non-conservative architectures can model physical properties accurately, including some that depend on higher derivatives of the energy. Both camps exist in 2026, and the evidence on when built-in symmetry pays off at scale is still being collected.

The next program shows the energy-first recipe in its smallest form. It trains a distance-based pair potential (an MLP on a radial basis of each distance, summed over pairs) on the energies of random three-atom Lennard-Jones clusters, then obtains forces by automatic differentiation. Without ever seeing a force, the model predicts them with a relative error of about 12% in our run, and its energy is invariant, its forces equivariant and its net force zero, all to rounding error, by construction rather than by training. Adding a force term to the loss (force matching) is the standard way to cut the force error further.

```python
import torch, math
torch.manual_seed(7); dt = torch.float64
def lj_energy(x):                                         # Lennard-Jones energy of a cluster, sigma = epsilon = 1
    i, j = torch.triu_indices(len(x), len(x), 1); r = (x[i] - x[j]).norm(dim=-1)
    return (4 * (r ** -12 - r ** -6)).sum()
def sample(k):                                            # random 3-atom clusters with distances in a sensible range
    out = []
    while len(out) < k:
        x = torch.randn(3, 3, dtype=dt) * 0.6
        i, j = torch.triu_indices(3, 3, 1); r = (x[i] - x[j]).norm(dim=-1)
        if r.min() > 0.95 and r.max() < 2.2: out.append(x)
    return torch.stack(out)

class PairPotential(torch.nn.Module):                     # E = sum over pairs of MLP(radial basis of distance)
    def __init__(s, nb=16):
        super().__init__(); s.mu = torch.linspace(0.9, 2.3, nb, dtype=dt)
        s.mlp = torch.nn.Sequential(torch.nn.Linear(nb, 32), torch.nn.SiLU(), torch.nn.Linear(32, 1)).double()
    def forward(s, x):
        i, j = torch.triu_indices(x.shape[-2], x.shape[-2], 1)
        r = (x[..., i, :] - x[..., j, :]).norm(dim=-1)
        rbf = torch.exp(-((r[..., None] - s.mu) / 0.1) ** 2)
        return s.mlp(rbf).squeeze(-1).sum(-1)

train, test = sample(400), sample(100)
E_tr = torch.stack([lj_energy(x) for x in train]); E_te = torch.stack([lj_energy(x) for x in test])
model = PairPotential(); opt = torch.optim.Adam(model.parameters(), lr=3e-3)
for step in range(1500):
    loss = ((model(train) - E_tr) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
rmse = ((model(test) - E_te) ** 2).mean().sqrt().item()
# Forces from the learned energy by automatic differentiation, compared with the true forces.
xt = test.clone().requires_grad_(); F_pred = -torch.autograd.grad(model(xt).sum(), xt)[0]
xs = test.clone().requires_grad_(); F_true = -torch.autograd.grad(sum(lj_energy(x) for x in xs), xs)[0]
f_err = ((F_pred - F_true).norm(dim=-1).mean() / F_true.norm(dim=-1).mean()).item()
Q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=dt)); t = torch.randn(3, dtype=dt)
rot = test @ Q.T + t; xr = rot.clone().requires_grad_(); F_rot = -torch.autograd.grad(model(xr).sum(), xr)[0]
print(f"test energy RMSE {rmse:.4f} (energy std {E_te.std():.3f}); relative force error {f_err:.3f}")
print(f"energy invariance error {(model(rot) - model(test)).abs().max():.1e}; force equivariance error {(F_rot - F_pred @ Q.T).abs().max():.1e}")
print(f"net force on each cluster (momentum conservation): {F_pred.sum(1).abs().max():.1e}")
```

### Laboratory: MDS completeness, the $1\otimes1$ decomposition and non-conservative forces

The program checks the three claims of this section. Look at the size of each error: rounding-level numbers ($10^{-15}$ or $10^{-16}$) mean an identity holds exactly; numbers of order 0.1 or 1 mean it fails.

| Claim | Measurement |
| --- | --- |
| Distances determine a cloud up to an orthogonal map | ten random points: Gram rank 3; residual $1.2\times10^{-15}$ after the best orthogonal alignment (a rotation here) |
| $u\cdot v$ is invariant | holds under rotation and under rotation with inversion |
| $u\times v$ rotates as a vector under rotations | error $2.8\times10^{-16}$ |
| $u\times v$ is a pseudovector under reflections | matches $\det(M)Mc$ to $2.8\times10^{-16}$, misses $Mc$ by 2.0 |
| The symmetric traceless part rotates as $MSM^\top$ | error about $10^{-16}$ in both cases |
| A gradient force field is conservative | Jacobian asymmetry $3.9\times10^{-6}$ (finite-difference error); work around a closed loop $-3.4\times10^{-10}$ |
| A direct equivariant force field need not be | Jacobian asymmetry 0.16; work around the same loop $-0.142$ |

The last two lines are the important contrast. Both force fields rotate correctly with the molecule, yet only the gradient field has a symmetric Jacobian and does no net work around a loop, so only it conserves energy in a simulation.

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

Several corrections to the 2020–2022 picture recur in current interviews. First, benchmarks: the long-range gap between Transformers and message passing largely disappeared under tuned baselines (Tönshoff et al., 2023), and Platonov et al. (2023) found duplicate nodes in the popular heterophilous datasets Squirrel and Chameleon, which leak between training and test sets; on new heterophilous benchmarks, standard GNNs almost always outperformed the specialised architectures (from their abstract). Claims that a new architecture fixes heterophily or over-squashing should be checked against these baselines, and the position papers on over-smoothing discussed earlier argue the same for depth. Second, expressivity is now measured quantitatively, by homomorphism and substructure counts, rather than only by position in the WL hierarchy.

Third, the most consequential applications of geometric deep learning in 2024–2026 are interatomic potentials and biomolecular structure: universal potentials trained on hundreds of millions of structures (MACE-MP-0, UMA, Orb), the conservative-force criterion (eSEN), and structure-prediction systems. AlphaFold 3 ([Abramson et al., 2024](https://www.nature.com/articles/s41586-024-07487-w)) replaced AlphaFold 2's equivariant structure module with a diffusion model over raw atom coordinates, relying on data augmentation rather than architectural equivariance, a reminder that built-in symmetry is a design choice weighed against scale. A controlled study by Brehmer et al. ([2024](https://arxiv.org/abs/2410.23179)) on a rigid-body interaction problem found, per its abstract, that equivariance improves data efficiency, that training non-equivariant models with data augmentation closes this gap given enough epochs, and that equivariant models outperformed non-equivariant ones at each compute budget they tested, with a different optimal split of compute between model size and training length. Ngo and Ravanbakhsh ([2025](https://arxiv.org/abs/2510.09768)) reported a similar pattern for neural force fields, with equivariant architectures scaling better than non-equivariant ones in their experiments. Two studies do not settle the question, and the Orb results point the other way in practice, but it gives the interview answer its shape: symmetry buys data efficiency, augmentation buys it back with compute, and which is cheaper depends on the budget.

Fourth, graph foundation models, pretrained across graphs and transferred to new ones, are argued for by Mao et al. (2024), who frame the central difficulty as positive transfer across very different graphs and propose to build a "graph vocabulary" of transferable units; whether pretrained graph models transfer across domains as reliably as language models do is still open. A practical related trend is to combine GNNs with language models on **text-attributed graphs**, where each node carries text (a paper's abstract, a product description): the language model encodes the text into node features and the GNN adds the structure. Systems for training GNNs on industrial graphs are treated in Chapter 83.

### Relabel nodes and carry the edges along

Most graph bugs in interviews and in production are bookkeeping bugs, so it is worth doing one test carefully. Suppose node 0 has feature 2 and sends it to node 1. Node 2 has feature 11 and sends it to node 1 as well. Swapping the feature rows for nodes 0 and 1 without changing the edge list replaces one of node 1's inputs. That describes a different graph signal. A permutation test should permute the feature rows, both endpoints of every edge, and the expected output rows. As a negative control, keep the old edge list after permuting features. This control should fail on an asymmetric fixture. Testing only identical features can hide the bug, because permuting identical rows changes nothing.

How exactly are the edges relabelled? If `order` lists the old node indices in their new order (new node $k$ is old node `order[k]`), the new feature matrix is `X[order]`, and an edge between old nodes $u$ and $v$ must become an edge between their new labels. The inverse permutation `relabel = argsort(order)` maps old labels to new ones, so the new edge list is `(relabel[src], relabel[dst])`. Mixing up `order` and `relabel` is the most common mistake; on an asymmetric fixture the test catches it.

Isolated vertices need a stated convention. With a self-loop added, an isolated vertex has degree one, its symmetric-normalized self-weight is $1/\sqrt{1\cdot1}=1$, and its feature passes through a propagation step unchanged. Without a self-loop, its set of incoming messages is empty, and summed propagation returns zero. Both conventions are well defined; the code must pick one and the tests must check it. Batches of several disconnected graphs follow the same logic: the nodes may be listed in any order, provided every edge uses the corresponding node indices and the graph-level readout groups nodes by their graph identifier.

For a geometric example, return to the spring of the Euclidean-symmetry section: two points at $(0,0,0)$ and $(2,0,0)$ with $E=\frac12(\Vert r_1-r_0\Vert-\ell_0)^2$ and $\ell_0=1$. The energy is $1/2$, and the forces are $(1,0,0)$ and $(-1,0,0)$. Translation leaves the force vectors unchanged, while rotation rotates them with the points. Distances also stay fixed after reflection. An oriented quantity such as signed volume can change under reflection. Pick the symmetry group to match the output.

### Laboratory: sparse messages, segmented attention and a reflected cloud

The next program tests everything this chapter said about bookkeeping: sparse aggregation against a dense reference (with a duplicate edge), gradients, the relabelling rule with its negative control, the per-destination softmax with huge logits and an empty neighbourhood, the independence of a component from an unrelated component added to the batch, distance reconstruction for the reflected tetrahedron, and the spring forces.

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

The last laboratory assembles a two-layer GCN from the gather and scatter operations used above and runs six experiments: permutation equivariance, the 1-WL limit on the hexagon and the triangles, the over-smoothing decay on a 200-node two-block graph, a homophily and heterophily comparison with an MLP, an EGNN layer with forces from an invariant energy, and Deep Sets and PointNet invariance.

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

**Measured results.** Each experiment tests one claim of the chapter.

| Experiment | Result |
| --- | --- |
| GCN on permuted inputs | output equals the permuted output exactly |
| Sum readout, 6-cycle against two triangles, constant features | identical, as the 1-WL bound predicts |
| Mean of $\lbrace a,b\rbrace$ against $\lbrace a,a,b,b\rbrace$ | equal; the sums differ |
| EGNN under a random orthogonal map plus translation | features invariant and coordinates equivariant to $10^{-15}$ |
| Forces from an invariant energy | rotate with the input to $1.7\times10^{-15}$ |
| Deep Sets and PointNet | invariant to point order up to rounding |

The over-smoothing experiment propagates noisy two-class features on a 200-node graph and measures the Dirichlet energy of the column-normalized features under $I-\hat A$:

| Propagation steps | 0 | 1 | 8 | 32 | 64 |
| --- | --- | --- | --- | --- | --- |
| Dirichlet energy | 10.0 | 2.97 | 0.20 | 0.0002 | below $10^{-4}$ |

The homophily experiment compares a 2-layer GCN with an MLP on two-block graphs with noisy features (class mean shift 0.4 in 16 dimensions):

| Graph | Edge homophily | GCN test accuracy | MLP test accuracy |
| --- | --- | --- | --- |
| Homophilous | 0.89 | 1.00 | 0.79 |
| Heterophilous | 0.10 | 1.00 | 0.79 |

The heterophilous row is the caveat of the section on failure modes made concrete: with two classes, a node whose neighbours are almost all of the other class still receives an informative, class-specific average, so the GCN succeeds where intuition says it should fail.

## Interview questions with model answers

**"Derive the GCN layer from spectral graph convolution."** A spectral filter multiplies each graph frequency $\lambda$ (an eigenvalue of the normalized Laplacian) by a function $g(\lambda)$. Choosing $g$ as a polynomial of degree $K$ makes the filter a polynomial in the Laplacian, which needs no eigenvectors and only mixes nodes within $K$ hops. Take $K=1$, $g(\lambda)=a+b\lambda$, and tie the two numbers, $a=2\theta$, $b=-\theta$; the filter becomes $\theta(I+D^{-1/2}AD^{-1/2})$. Its largest eigenvalue is 2, so stacked layers would explode; adding self-loops before normalizing (the renormalization trick) gives $\hat A=\tilde D^{-1/2}\tilde A\tilde D^{-1/2}$ with largest eigenvalue 1. With a weight matrix and an activation, the layer is $\sigma(\hat AHW)$. On the paw graph, one such step maps the feature $(1,0,2,3)$ to $(0.911,0.911,1.849,2.207)$.

**"How expressive are message-passing GNNs?"** At most as powerful as the 1-dimensional Weisfeiler–Lehman test, because a layer sees the same information as one colour-refinement round: a node's state and the multiset of its neighbours' states. With injective aggregation (a sum followed by an MLP, as in GIN) they match it. So they cannot distinguish a 6-cycle from two triangles with identical features, both 2-regular, and cannot count triangles in general; adding structural features such as random-walk return probabilities lifts this limit.

**"Why do deep GCNs perform worse?"** Over-smoothing: repeated normalized averaging is a low-pass filter whose response $(1-\lambda)^K$ vanishes at every nonzero frequency, so node features converge to the degree-weighted constant direction and classes become indistinguishable. On the paw, the energy of the signal drops from 0.198 to 0.0009 in five steps. Over-squashing adds a second problem: information from exponentially many distant nodes must pass through fixed-size vectors across bottlenecks. Residual and teleport terms address the first; rewiring and global attention the second.

**"Your GCN underperforms an MLP. Why?"** First suspect the graph: if it is heterophilous in a way that makes neighbourhoods of different classes look alike, averaging neighbours mixes classes. Heterophily alone is not sufficient, though: with two classes, opposite-class neighbourhoods are still informative, and the laboratory's GCN reached accuracy 1.00 at edge homophily 0.10. Other causes are noisy or irrelevant edges, test labels or edges leaking in the wrong direction (check the split), and over-smoothing. Measure the homophily, compare per-class neighbourhood label distributions, and try a separate self term (GraphSAGE) or multi-hop aggregation.

**"How do you predict forces with a neural network so that they are physically consistent?"** Predict a scalar energy that is invariant to rotations and translations, for example a sum over pairs of a learned function of the distance, and take the forces as its negative gradient with respect to the positions, by automatic differentiation. The forces are then equivariant (they rotate with the molecule), sum to zero (momentum is conserved), and form a conservative field (energy is conserved in simulation), all by construction. The learned-potential laboratory showed these properties to rounding error.

**"How would you train a GNN on a graph with a billion edges?"** Mini-batch training with neighbour or subgraph sampling: a fan-out of $(15,10)$ limits each seed to at most 166 nodes, independent of the graph's size, and sampled means are unbiased with variance reduced by the finite-population factor. For simple models, precompute the propagation once (SGC, SIGN) and train an MLP. Partition the graph across machines to minimize cut edges, keep features in a CPU or SSD feature store with a cache for high-degree nodes, and run full-neighbourhood inference layer by layer at evaluation time.

## Hard interview questions with worked answers

Each question names its type: math, depth, debugging or systems. While preparing this edition we found no reliable public report of interview questions specific to graph networks, so the questions are ours; they cover what interview guides list for the subject: symmetry arguments, the expressiveness limits of message passing, failure modes, scaling, and the leakage traps of graph data.

**Q1 (math). "Show that a message-passing layer with sum aggregation is permutation-equivariant, and explain why sum is more expressive than mean or max."** A layer computes $h_v'=\phi\big(h_v,\sum_{u\in N(v)}\psi(h_v,h_u)\big)$. Relabel the nodes by a permutation $\pi$: features and adjacency are permuted consistently, and the neighbourhood of $\pi(v)$ in the relabelled graph is $\pi(N(v))$, carrying the same features as before. A sum over a set does not depend on the order of its terms, so the new state of $\pi(v)$ equals the old state of $v$: the layer commutes with relabelling.

Expressiveness depends on whether the aggregation is injective on multisets of neighbour features. Mean cannot distinguish $\lbrace a,b\rbrace$ from $\lbrace a,a,b,b\rbrace$ (same proportions), and max cannot distinguish $\lbrace a,b\rbrace$ from $\lbrace a,b,b\rbrace$ (same largest element). A sum of suitably transformed features, $\sum\phi(x)$, can distinguish all finite multisets from a countable set (Xu et al., 2019); the base-$`N`$ digit argument of the WL section shows how. That is why GIN uses sum aggregation followed by an MLP and matches the 1-WL test (Q2). Mean aggregation is still useful when degree should not matter, for example when node degrees range from 2 to 2,000.

**Q2 (depth). "Give two graphs that no message-passing GNN can distinguish."** Colour refinement (1-WL) repeatedly relabels each node by its colour and the multiset of its neighbours' colours, and message-passing GNNs are at most as powerful as this test (Xu et al., 2019; Morris et al., 2019). Two disjoint triangles and a single hexagon are both 2-regular graphs on six nodes: every node has two neighbours of the same colour, so all nodes keep one colour at every round. The test, and any message-passing GNN without extra features, therefore produces identical representations, although one graph is connected and the other is not, and one contains two triangles and the other none.

The remedies add information that local refinement cannot compute: structural features (degrees do not help here, but triangle counts, or the random-walk return probability after three steps, which is $1/4$ for a triangle node and 0 for a hexagon node, do), random or Laplacian positional encodings, higher-order GNNs that pass messages between tuples of nodes, and subgraph methods. The laboratory runs colour refinement on both graphs.

**Q3 (math). "Why do deep GCNs over-smooth?"** Without nonlinearities, a GCN layer multiplies the features by $\hat A=\tilde D^{-1/2}(A+I)\tilde D^{-1/2}$. Its largest eigenvalue is 1, with eigenvector proportional to $\tilde D^{1/2}\mathbf 1$, and for a connected non-bipartite graph all other eigenvalues have magnitude below 1. Write the features in the eigenbasis: after $k$ layers the component along each other eigenvector is multiplied by $\lambda_i^k$, so all of them decay like $\vert\lambda_2\vert^k$ at least, where $\lambda_2$ is the second-largest eigenvalue in magnitude. What remains is the top component, in which node $i$'s feature is proportional to $\sqrt{\tilde d_i}$: all nodes in a component end up with the same representation up to a degree factor, which destroys the information needed for node classification. On the paw, $\vert\lambda_2\vert=0.564$, so differences shrink by about half per layer.

Weights and nonlinearities slow but do not remove this (the Oono–Suzuki theorem makes it precise). The remedies are residual and initial-residual connections, jumping knowledge (combining the representations of all layers), normalization that keeps features apart (PairNorm), and fewer layers combined with other ways of reaching distant nodes. Over-smoothing is different from over-squashing, the compression of exponentially growing receptive fields into fixed-size vectors.

**Q4 (debugging). "Your link-prediction GNN has excellent test AUC but fails in production. What leaked?"** In link prediction the model must predict edges it has not seen. If the test edges are left in the graph used for message passing, each test edge shapes the representations of its own endpoints, and the model only has to recognize it; scores become near-perfect. In the laboratory, leaving the test edges in raised Hits@50 from 0.57 to 0.87.

The correct protocol removes validation and test edges from the message-passing graph (and, for temporal graphs, every edge after the prediction time); uses negatives that are not trivially easy (random node pairs are mostly far apart; negatives within a few hops are more realistic); splits by time rather than randomly for recommendation-like graphs; and reports ranking metrics such as Hits@K or MRR against many negatives. Feature leakage also occurs when node features were computed on the full graph, for example a degree feature that counts test edges. These are graph-specific versions of the leakage checklist of Chapter 7, Q12.

**Q5 (depth). "Why do Laplacian-eigenvector positional encodings need special handling?"** The low-frequency eigenvectors of the graph Laplacian give each node coordinates that reflect the graph's large-scale structure, the analogue of sinusoidal positions on a path, and they break the symmetries that limit message passing (Q2). But eigenvectors are not unique. Each is defined only up to sign: on the paw, $(-1,-1,0,2)$ and $(1,1,0,-2)$ are equally valid. With repeated eigenvalues, any rotation within the eigenspace is also valid. A network that reads them raw can learn a function of the solver's arbitrary choice, which then fails on a test graph for which the solver returned the opposite sign.

The remedies are random sign flipping during training (augmentation), sign-invariant architectures such as SignNet, which apply $\rho(\phi(v)+\phi(-v))$, and basis-invariant variants for repeated eigenvalues. Random-walk encodings (return probabilities after $k$ steps) are an alternative without any ambiguity.

**Q6 (depth). "How do you build a network whose outputs transform correctly under rotations of a molecule?"** Energies must be invariant to rotations, translations and (usually) reflections of the coordinates, the group E(3), and forces must be equivariant: rotating the molecule rotates the forces. Invariant models use only invariant inputs, such as pairwise distances and angles (SchNet, DimeNet), which guarantees invariance. Equivariant models carry vector or tensor features that rotate with the input: EGNN moves coordinates along relative position vectors $x_i-x_j$ scaled by learned invariant functions, and tensor-field networks, NequIP and MACE use spherical harmonics and Clebsch–Gordan tensor products for higher-order features. Forces are best obtained as the negative gradient of a predicted energy, which guarantees both equivariance and energy conservation. The program at the end of this section checks that a distance-based energy is rotation-invariant and that its gradient forces rotate with the input.

**Q7 (math). "Prove that the eigenvalues of the normalized Laplacian lie in $[0,2]$. When is 2 attained, and why does GCN add self-loops?"** With $g=D^{1/2}f$ the Rayleigh quotient is $\tfrac12\sum_{ij}A_{ij}(f_i-f_j)^2/\sum_id_if_i^2$. It is nonnegative. Since $(f_i-f_j)^2\le2f_i^2+2f_j^2$, the numerator is at most $\sum_{ij}A_{ij}(f_i^2+f_j^2)=2\sum_id_if_i^2$, so the quotient is at most 2. Equality needs $(f_i+f_j)^2=0$, that is $f_i=-f_j$, on every edge, which is possible exactly when a component is bipartite.

The propagation operator $I-L_{\mathrm{sym}}$ therefore has eigenvalues in $[-1,1]$, and $-1$ on bipartite graphs: a mode that flips sign at every step and is never damped. Adding self-loops leaves the numerator unchanged (a loop compares a node with itself) and enlarges the denominator, which pulls the bottom of the spectrum away from $-1$: to $-1/3$ for a 6-cycle in the laboratory. Propagation then becomes a proper low-pass filter.

**Q8 (depth). "Why does APPNP not over-smooth while a deep GCN does? Answer with frequency responses."** In the eigenbasis of $\tilde L$, $K$ GCN propagations multiply frequency $\lambda$ by $(1-\lambda)^K$, which vanishes for every $\lambda>0$ as $K$ grows: only the degree-weighted constant survives. APPNP iterates $Z\leftarrow(1-\alpha)\tilde PZ+\alpha X$, whose fixed point $Z=\alpha(I-(1-\alpha)\tilde P)^{-1}X$ multiplies frequency $\lambda$ by $\alpha/(\alpha+(1-\alpha)\lambda)$. This is bounded below by $\alpha/(2-\alpha)$, because the teleport term re-injects a share $\alpha$ of the input at every step. On the paw with $\alpha=0.1$, the highest frequency keeps a factor 0.088 instead of $-0.003$ after three GCN steps. In the 60-node laboratory, the Dirichlet energy after 50 steps was 0.0000 for GCN and 3.05 for APPNP. The cost is a fixed, non-learned low-pass bias; learnable responses (GPR-GNN, Bernstein or Chebyshev filters) generalize it.

**Q9 (debugging). "A task needs information from distant nodes and adding layers does not help. Is it over-smoothing, over-squashing or something else?"** Separate the mechanisms by measurement. **Over-smoothing** shows as node representations converging with depth (falling Dirichlet energy or distance to the degree subspace), and residual or teleport terms fix it. **Over-squashing** shows as small Jacobian sensitivity between the relevant pairs although the depth is enough to connect them, concentrated on pairs with high effective resistance; Di Giovanni et al. show that depth does not cure it, width only partly, and topology changes (rewiring guided by resistance or curvature, virtual nodes, global attention) do. **Under-reaching**, too few layers to connect the pair at all, is checked by the hop distance. Before blaming any of them, tune the baseline's hyperparameters: the long-range benchmark reassessment showed that tuned message-passing networks closed most of the reported gap.

**Q10 (math). "Is GAT's attention query-dependent?"** Not in the ranking sense. Its score is a strictly increasing function (LeakyReLU) of $a_1^\top Wh_i+a_2^\top Wh_j$. For a fixed receiver $i$, the first term is a constant shift, so the senders are ordered by $a_2^\top Wh_j$ alone, the same order for every receiver; receivers see different subsets of this order, restricted to their neighbourhoods, but never a different order. On the paw, with $a_2=1$, every node prefers its neighbour with the largest value. GATv2 applies the nonlinearity before the projection, $a^\top\mathrm{LeakyReLU}(W[h_i\Vert h_j])$, which lets the ranking depend on $h_i$. In the laboratory, GAT selected one top key for all 12 queries; GATv2 selected six.

**Q11 (depth). "Should an interatomic potential predict forces directly, or as the gradient of an energy?"** The gradient field of an invariant energy is equivariant, has a symmetric Jacobian and does zero work around closed loops, so molecular dynamics with it conserves energy up to integration error. Direct force prediction is cheaper (no backward pass) and can be equivariant by construction, but equivariance does not imply that the field is a gradient: in the laboratory, a direct equivariant field had a Jacobian asymmetry of 0.16 and did work $-0.142$ around a closed loop. Fu et al. (2025) proposed energy conservation in simulation as a test and reported that models passing it show better correlation between test error and downstream physical properties. Direct heads are still used for pretraining or speed, often followed by conservative fine-tuning; the Orb-v3 report argues that non-conservative models can be accurate for many properties, so the choice should be validated on the simulations that matter.

**Q12 (systems). "Design training for a GNN on a graph with two billion edges and a few hundred million nodes, for node classification."** Start from the cost. Full-batch training needs every node's hidden state for every layer in memory at once; at 300 million nodes, 256 floats per state and three layers, that is about 900 GB in float32 before gradients, so it does not fit on any single accelerator. Mini-batch training with neighbour sampling bounds the work per seed: with fan-outs $(15,10,5)$ a seed touches at most $1+15+150+750=916$ nodes, independent of graph size. The graph structure (CSR arrays, about 16 GB for two billion 64-bit neighbour indices) and the features live in host memory or on SSD behind a feature store, with a cache for high-degree nodes, which are sampled far more often than others. The training loop overlaps sampling and feature gathering on CPU workers with computation on the GPU. Across machines, partition the graph to minimize cut edges (METIS-style) so that most sampled neighbours are local. For evaluation, run full-neighbourhood inference layer by layer over all nodes (compute layer 1 for every node, store it, then layer 2), which avoids the sampling variance and the exponential recomputation of per-seed inference. Alternatives worth naming are precomputed propagation (SIGN, SGC) when a linear propagation suffices, and Cluster-GCN or GraphSAINT subgraph batches.

**Q13 (depth). "What is the difference between transductive and inductive graph learning, and why does it matter for evaluation?"** In the transductive setting the whole graph, including test nodes and their edges, is available during training, and only test labels are hidden; node2vec and a GCN on a fixed citation graph are typical. In the inductive setting, test nodes or whole test graphs are unseen during training, and the model must generalize from functions of features and structure; GraphSAGE and GIN can do this, embedding tables cannot. Evaluation must match deployment. A recommender that will score brand-new users should be evaluated with those users' nodes and edges absent during training; a transductive split would let messages from test users shape the training representations and overstate the score. For a time-evolving graph the honest split is temporal: train on the graph up to a date, test on nodes and edges that appear later.

**Q14 (depth). "Equivariance or data augmentation for a 3D molecular property model?"** Equivariance builds the symmetry in exactly, so the model needs no examples to learn it, which helps most when data are scarce; it also makes physical constraints such as conservative, equivariant forces hold by construction. Augmentation keeps the architecture free (any Transformer will do) and lets the model learn the symmetry from randomly rotated copies, at the price of more training compute and only approximate symmetry at test time. Evidence from 2024 and 2025 shapes the answer: Brehmer et al. found that augmentation closes the data-efficiency gap given enough epochs, while equivariant models outperformed non-equivariant ones at every compute budget they tested on their problem; AlphaFold 3 and the Orb potentials use non-equivariant networks with augmentation at scale. My default would be an equivariant or invariant-energy model when data are limited or when exact physical constraints matter (molecular dynamics), and a non-equivariant model with augmentation when data and compute are plentiful and inference speed matters, with a test that measures the symmetry error on held-out rotations either way.

**Q15 (debugging). "Your link-prediction model reports AUC 0.98 but Hits@50 of 0.2. Which number do you believe?"** Both are correct measurements of different things. AUC on a balanced sample compares each positive with one random negative; random node pairs in a sparse graph are usually far apart, so almost any model separates them. Hits@50 against many negatives asks whether the true edge beats almost all candidates, which is what a recommender or a knowledge-graph completion system needs. Before trusting either, check that test edges were removed from the message-passing graph, and compare with heuristics: on graphs whose edges are explained by locality, common neighbours or Adamic–Adar can beat a graph autoencoder, as the laboratory showed (0.99 against 0.57 Hits@50), and a learned model that does not beat them is not yet useful.

**Q16 (depth). "How do you handle a heterogeneous graph with users, items and several edge types?"** Use relation-specific transformations: R-GCN gives each relation its own weight matrix, with basis decomposition when relations are many, and heterogeneous attention models (HGT and similar) give each node and edge type its own projections. Features of different node types usually have different dimensions, so a type-specific input layer maps them to a common width. Training data for each relation should be split consistently in time, because a purchase edge often implies a view edge shortly before it, and leaking one through the other inflates offline metrics. Metapath-based features (user, item, user) are a simpler alternative when the schema is small.

**Q17 (math). "Show that the Katz index can be computed from one linear solve per source node, and state its cost."** The Katz scores of all targets $v$ for a fixed source $u$ form the row $s_u^\top=e_u^\top\big[(I-\beta A)^{-1}-I\big]$. Since $A$ is symmetric, $s_u=(I-\beta A)^{-1}e_u-e_u$, which is one sparse linear system $(I-\beta A)y=e_u$ followed by subtracting $e_u$. For $\beta<1/\rho(A)$ the matrix $I-\beta A$ is positive definite, so conjugate gradients converge, and the Neumann iteration $y\leftarrow e_u+\beta Ay$ converges geometrically with rate $\beta\rho(A)$; each iteration costs one sparse product, $O(\vert E\vert)$. With $\beta\rho(A)=0.5$ the error shrinks by half per iteration, so 30 iterations give about nine correct digits ($0.5^{30}\approx9\times10^{-10}$) and 50 reach double precision ($0.5^{50}\approx9\times10^{-16}$). Computing all pairs would require the dense inverse, $O(N^3)$, which is why systems compute Katz only for sources that are queried.

The next program checks the answers to Q1, Q2, Q3 and Q6.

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

*Solution.* Expanding the quadratic form, as in the first section, gives $f^\top Lf=\frac12\sum_{ij}A_{ij}(f_i-f_j)^2$, a sum of nonnegative terms because the weights are nonnegative; so $f^\top Lf\ge0$ for every $f$. For the all-ones vector, $`(L\mathbf1)_i=d_i-\sum_jA_{ij}=0`$ for every $i$, since the degree is exactly the row sum of $A$. On the paw, $L\mathbf1$ has rows $2-1-1$, $2-1-1$, $3-1-1-1$ and $1-1$, all zero.

**Exercise 49.2.** Give two non-isomorphic graphs that 1-WL cannot distinguish.

*Solution.* A 6-cycle and two disjoint triangles. They are not isomorphic (one is connected, the other is not). But every node of both has degree 2 and the same initial colour, so in each round every node sees its own colour and two neighbours of that colour; no class ever splits, and the colour histograms stay identical forever.

**Exercise 49.3.** Prove that sum readout of permutation-equivariant node features is permutation-invariant.

*Solution.* If relabelling the input permutes the node features from $H$ to $PH$, the readout becomes $\mathbf1^\top PH=(P^\top\mathbf1)^\top H$. A permutation matrix has exactly one 1 in each row and column, so $P^\top\mathbf1=\mathbf1$, and the readout equals $\mathbf1^\top H$, unchanged. In words: adding the rows in a different order gives the same sum.

**Exercise 49.4.** Why must test edges be removed from the message-passing graph when evaluating link prediction?

*Solution.* Otherwise the model aggregates along the very edges it must predict. Each test edge carries each endpoint's features into the other's representation, so the model can detect that the two nodes are neighbours from their embeddings, and the evaluation measures memorization of the input graph, not prediction. In the laboratory, this leak raised Hits@50 from 0.57 to 0.87.

**Exercise 49.5.** Prove the easy half of Cheeger's inequality, $\lambda_2\le2h$.

*Solution.* Take any vertex set $S$ and the test vector $f=\mathbf 1_S/\mathrm{vol}\thinspace S-\mathbf 1_{\bar S}/\mathrm{vol}\thinspace\bar S$. It satisfies $\sum_id_if_i=1-1=0$, so it is admissible in the minimization that defines $\lambda_2$. Only cut edges contribute to the numerator, each with $(1/\mathrm{vol}\thinspace S+1/\mathrm{vol}\thinspace\bar S)^2$, and the denominator is $1/\mathrm{vol}\thinspace S+1/\mathrm{vol}\thinspace\bar S$, so the quotient is $\mathrm{cut}(S,\bar S)(1/\mathrm{vol}\thinspace S+1/\mathrm{vol}\thinspace\bar S)$. The bracket is at most $2/\min(\mathrm{vol}\thinspace S,\mathrm{vol}\thinspace\bar S)$, so the quotient is at most $2\phi(S)$. Since $\lambda_2$ is the minimum quotient, $\lambda_2\le2\phi(S)$ for every $S$, and minimizing over $S$ gives $\lambda_2\le2h$. On the paw: $0.771\le2\times0.5$.

**Exercise 49.6.** Show that $\sum_{\ell\ge1}\beta^\ell A^\ell=(I-\beta A)^{-1}-I$ and state when the series converges.

*Solution.* Multiply a partial sum by $I-\beta A$; the terms telescope: $(I-\beta A)\sum_{\ell=0}^m\beta^\ell A^\ell=I-\beta^{m+1}A^{m+1}$. The last term tends to zero exactly when $\beta\rho(A)<1$, where $\rho(A)$ is the largest absolute eigenvalue, because each eigencomponent is multiplied by $(\beta\lambda)^{m+1}$. Then $\sum_{\ell\ge0}\beta^\ell A^\ell=(I-\beta A)^{-1}$, and subtracting the $\ell=0$ term, $I$, gives the result. For the paw, $\rho(A)\approx2.17$, so $\beta$ must be below about 0.46.

**Exercise 49.7.** A node has 100 neighbours whose features have variance 4. How many must be sampled for the sampled mean to have standard deviation at most 0.2?

*Solution.* The variance of the sampled mean is $\frac{\sigma^2}{S}\cdot\frac{d-S}{d-1}=\frac4S\cdot\frac{100-S}{99}$, and we need it at most $0.2^2=0.04$. Multiply out: $4(100-S)\le0.04\times99\times S=3.96S$, so $400\le7.96S$ and $S\ge50.3$: 51 neighbours. Without the finite-population correction, $4/S\le0.04$ would demand all 100. Sampling without replacement from a small neighbourhood is much more efficient than the naive variance suggests.

**Exercise 49.8.** Decompose the tensor product of a degree-1 and a degree-2 SO(3) feature into irreducible degrees and check the dimension count.

*Solution.* The product of degrees $\ell_1$ and $\ell_2$ contains each degree from $\vert\ell_1-\ell_2\vert$ to $\ell_1+\ell_2$ once, so $1\otimes2=1\oplus2\oplus3$. The dimensions agree: $(2\cdot1+1)(2\cdot2+1)=3\times5=15$ on the left, $3+5+7=15$ on the right.

**Exercise 49.9.** Your graph attention layer gets the same answer on a graph after permuting its nodes, but adding a disjoint second graph to the batch changes every answer in the first. Assume no shared batch statistics. Which normalization bug could cause this, and what small test would expose it?

*Solution.* A softmax over all edges of the batch, instead of over each receiving node's incoming edges. Such a global softmax does not depend on node order, so it passes the permutation test, but when a disjoint component is added, its exponentiated scores enter the same denominator and rescale every message of the first component. The test: give each of two components a single edge with the same score. A per-destination softmax gives each receiving node's only edge weight 1; a global softmax gives both edges weight $1/2$. Group both the maximum and the denominator by receiving node, then compare the first component's outputs and gradients before and after batching, as the sparse-message laboratory does.

### More practice, from easy to hard

All questions, numbers and solutions below are ours. They are meant to be answered in a few minutes at a whiteboard; the program at the end of the section checks every number.

**Exercise 49.10 (easy).** A star has one centre and three leaves. Write its Laplacian, give its eigenvalues, and compute the Dirichlet energy of $f$ that is 1 at the centre and 0 at the leaves.

*Solution.* The centre has degree 3 and each leaf degree 1, so $L$ has diagonal $(3,1,1,1)$ and $-1$ in the first row and column off the diagonal. Its eigenvalues are $0,1,1,4$: the constant vector gives 0; any vector that is 0 at the centre and sums to zero over the leaves gives 1 (a two-dimensional space, hence the repeated eigenvalue); and $(3,-1,-1,-1)$ gives 4. The energy is the sum over the three edges of $(1-0)^2$, which is 3.

**Exercise 49.11 (easy).** For the same star with self-loops, compute one weight-free GCN propagation of the signal that is 1 at the centre and 0 at the leaves.

*Solution.* With loops the degrees are 4 at the centre and 2 at each leaf. The centre keeps $1/\sqrt{4\cdot4}=1/4$ of its own value, and each leaf receives $1/\sqrt{4\cdot2}=0.354$. The output is $(0.25,0.354,0.354,0.354)$.

**Exercise 49.12 (easy).** Count the parameters of one layer mapping 64 features to 32 for a GCN layer, a GraphSAGE layer with concatenation, and a single-head GAT layer, all with biases.

*Solution.* GCN: $64\cdot32+32=2{,}080$. GraphSAGE multiplies the concatenation of two 64-vectors: $128\cdot32+32=4{,}128$. GAT: the shared $W$ has $64\cdot32$ entries, the attention vector $a$ has $2\cdot32$, and the bias 32, for $2{,}048+64+32=2{,}144$. None of the counts depends on the number of nodes, which is what makes these models inductive.

**Exercise 49.13 (easy).** A task on a path of 10 nodes needs the label of the first node to depend on the feature of the last. What is the minimum number of message-passing layers?

*Solution.* Nine, because information moves one edge per layer and the two ends are nine edges apart. With fewer layers the model under-reaches, whatever its width.

**Exercise 49.14 (easy).** How many nodes can a three-layer model with fan-outs $(10,5,5)$ touch per seed, before removing duplicates?

*Solution.* $1+10+10\cdot5+10\cdot5\cdot5=1+10+50+250=311$.

**Exercise 49.15 (easy).** The paw's nodes have labels A, A, B, B (nodes 0 to 3). Compute the edge homophily ratio.

*Solution.* The edges are $0$–$`1`$ (A, A: same), $0$–$`2`$ (different), $1$–$`2`$ (different) and $2$–$`3`$ (B, B: same). Two of four edges join equal labels, so the ratio is 0.5.

**Exercise 49.16 (medium).** Two nodes joined by one edge, with self-loops, carry features $X=(1,0)$. Compute the APPNP fixed point for $\alpha=0.5$.

*Solution.* With loops both degrees are 2 and $\tilde P$ has every entry $1/2$. Then $I-(1-\alpha)\tilde P$ has diagonal $0.75$ and off-diagonal $-0.25$; its determinant is $0.75^2-0.25^2=0.5$, so its inverse has diagonal $1.5$ and off-diagonal $0.5$. Multiplying by $\alpha X$ gives $Z=0.5\cdot(1.5,0.5)=(0.75,0.25)$. The two nodes stay different, unlike $\tilde P^kX$, which tends to $(0.5,0.5)$.

**Exercise 49.17 (medium).** In a 4-cycle, compute the effective resistance and the commute time between opposite nodes and between adjacent nodes.

*Solution.* Opposite nodes are joined by two disjoint paths of two unit resistors each; in parallel, $2\cdot2/(2+2)=1$. The commute time is $2\vert E\vert R=2\cdot4\cdot1=8$ steps. Adjacent nodes are joined by the direct edge (1) and the path of three edges (3), giving $3/4$ and a commute time of 6.

**Exercise 49.18 (medium).** Check Cheeger's inequality on the 4-cycle.

*Solution.* Every degree is 2, so $L_{\mathrm{sym}}=I-A/2$. The adjacency eigenvalues of a 4-cycle are $2,0,0,-2$, so those of $L_{\mathrm{sym}}$ are $0,1,1,2$ and $\lambda_2=1$. The best cut splits the cycle into two adjacent pairs: two edges are cut and each side has volume 4, so $h=0.5$. The inequality reads $0.5\le0.5\le\sqrt2$; the left side is tight here.

**Exercise 49.19 (medium).** Compute the random-walk structural encoding for $k=2$ and $k=3$ on the 4-cycle, and explain the zero.

*Solution.* From any node, a two-step walk returns home if the second step reverses the first, which happens with probability $1/2$. A three-step walk can never return, because the 4-cycle is bipartite and every closed walk has even length. The encodings are $1/2$ and 0 at every node. The zero is the encoding's way of saying "no triangle through this node".

**Exercise 49.20 (medium).** Decompose the tensor product of two degree-2 features and check the dimensions.

*Solution.* The degrees run from $\vert2-2\vert=0$ to $2+2=4$: $2\otimes2=0\oplus1\oplus2\oplus3\oplus4$. The dimensions are $5\cdot5=25=1+3+5+7+9$.

**Exercise 49.21 (medium).** Neighbour values 1, 0 and 3 are sampled two at a time with replacement instead of without. What is the variance of the sampled mean, and how does it compare with sampling without replacement?

*Solution.* With replacement the draws are independent, so the variance is $\sigma^2/S=(14/9)/2=0.778$. Without replacement it is $0.778\cdot(3-2)/(3-1)=0.389$, half as large. The finite-population correction matters most when the sample is a large fraction of the neighbourhood, which is common for low-degree nodes.

**Exercise 49.22 (hard).** Prove that the forces of any translation-invariant energy sum to zero, and say what this implies for molecular dynamics.

*Solution.* Translation invariance means $E(x_1+t,\ldots,x_N+t)=E(x_1,\ldots,x_N)$ for every vector $t$. Differentiate both sides with respect to $t$ at $t=0$. The right side does not depend on $t$, so its derivative is 0. By the chain rule the left side gives $\sum_i\partial E/\partial x_i$. Hence $\sum_iF_i=-\sum_i\partial E/\partial x_i=0$. By Newton's second law the total momentum $\sum_im_iv_i$ has derivative $\sum_iF_i=0$, so it is conserved and the simulated molecule does not drift. The learned potential in the laboratory showed a net force of $10^{-14}$, rounding error.

**Exercise 49.23 (hard).** A colleague reports that their GCN gets worse beyond four layers and concludes "over-smoothing". Give a measurement plan that would confirm or refute it.

*Solution.* Record, per layer, the distance of the representation to the degree subspace (or the Dirichlet energy of column-normalized features) on validation graphs. Over-smoothing predicts that it decays geometrically with depth and that accuracy drops together with it. Also record the norm of the representations, since collapse toward zero is a different failure, the size of the gradients in the first layers (Park et al. argue that vanishing gradients are often mistaken for over-smoothing), and the training loss, since a deep model that also fits the training data worse points to optimization rather than representation. Then intervene: add residual or initial-residual connections and normalization. If the energy stops decaying and accuracy recovers, over-smoothing or one of these relatives was the cause, and the recorded norms and gradients tell which; if neither changes, look elsewhere, for example at hyperparameters or under-reaching.

**Exercise 49.24 (hard).** In a binary tree of depth 10, the root must combine information from all leaves through messages of width 64 floats. Why is this a problem for message passing, and what changes would you consider?

*Solution.* The root's receptive field after 10 layers contains $2^{10}=1{,}024$ leaves, and everything about them must pass through the root's two children, each holding one 64-dimensional vector. If the task needs distinct information from many leaves (counting how many leaves have each of 100 colours, say), 64 numbers per path cannot keep it all, which is over-squashing in its purest form. Wider messages help only linearly, against an exponentially growing neighbourhood. Better options are structural: a virtual node connected to all leaves, global attention, or rewiring that adds shortcuts with low effective resistance. Each changes the inductive bias and the cost, so test them against a tuned baseline.

**Exercise 49.25 (hard).** Explain why SignNet's form $\rho(\phi(u)+\phi(-u))$ removes the sign ambiguity of a Laplacian eigenvector, and what it gives up.

*Solution.* Replacing $u$ by $-u$ swaps the two terms of the sum, which does not change it, so the output is the same for both signs: the function is invariant to the arbitrary choice of the eigensolver. What it gives up is any odd part of the information: a function of $u$ that changes sign with $u$ cannot pass through. In practice the network keeps sign-independent information such as $\vert u_i\vert$ and products $u_iu_j$ (which tell whether two nodes are on the same side of the eigenvector), and this is enough to break the symmetries that limit message passing. Repeated eigenvalues need a basis-invariant extension, because there the ambiguity is a full rotation, not only a sign.

**Exercise 49.26 (hard).** The Katz index is computed for one source by the iteration $y\leftarrow e_u+\beta Ay$ with $\beta\rho(A)=0.5$. How many iterations give an error below $10^{-6}$ relative to the first term, and what does one iteration cost?

*Solution.* The error after $t$ iterations shrinks like $(\beta\rho(A))^t=0.5^t$. We need $0.5^t\le10^{-6}$, so $t\ge6\ln10/\ln2=19.9$: twenty iterations. Each costs one sparse matrix–vector product, $O(\vert E\vert)$ operations.

**Exercise 49.27 (hard).** A model is trained only on energies, and its predicted forces have a 12% relative error, as in the learned-potential laboratory. Why can force errors be large when energy errors are small, and what is the remedy?

*Solution.* A small energy error says that the learned function is close to the true one in value, but forces are derivatives, and two functions can be close everywhere while their slopes differ (a small wiggle of height $\epsilon$ and wavelength $\delta$ changes values by $\epsilon$ and slopes by about $\epsilon/\delta$). Training only on energies gives one number per configuration, while forces give $3N$ numbers about the local slope. The remedy is force matching: add $\sum_i\Vert F_i^{\mathrm{pred}}-F_i^{\mathrm{true}}\Vert^2$ to the loss, computing the predicted forces by automatic differentiation of the energy, so that the model stays conservative while learning the slopes.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
# The small hand calculations of this chapter.
import math
import numpy as np
near = lambda x, y, tol=6e-4: np.allclose(x, y, atol=tol, rtol=0)
def graph(n, edges):
    A = np.zeros((n, n))
    for i, j in edges: A[i, j] = A[j, i] = 1
    return A
def lap(A): return np.diag(A.sum(1)) - A
def ahat(A):
    At = A + np.eye(len(A)); d = At.sum(1); return At / np.sqrt(np.outer(d, d))
def reff(A, i, j):
    Lp = np.linalg.pinv(lap(A)); return Lp[i, i] + Lp[j, j] - 2 * Lp[i, j]
paw = graph(4, [(0, 1), (0, 2), (1, 2), (2, 3)]); f = np.array([1., 0, 2, 3])
chain = graph(3, [(0, 1), (1, 2)]); star = graph(4, [(0, 1), (0, 2), (0, 3)]); c4 = graph(4, [(0, 1), (1, 2), (2, 3), (3, 0)])
# Laplacian, energies, spectra.
assert f @ lap(paw) @ f == 7 and np.array([1., 3, 2]) @ lap(chain) @ np.array([1., 3, 2]) == 5
assert near(np.linalg.eigvalsh(lap(paw)), [0, 1, 3, 4]) and near(np.linalg.eigvalsh(np.eye(4) - paw / np.sqrt(np.outer(paw.sum(1), paw.sum(1)))), [0, .7713, 1.5, 1.7287])
assert near(ahat(paw) @ f, [.911, .911, 1.849, 2.207], 6e-4) and near(np.linalg.eigvalsh(ahat(paw)), [-.148, 0, .564, 1], 6e-4)
assert near(((paw + np.eye(4)) / (paw + np.eye(4)).sum(1)[:, None]) @ f, [1, 1, 1.5, 2.5])
# Aggregations and one attention head on the paw.
s = np.exp(np.array([2., 1, 4, 3]) - 4); s /= s.sum(); assert near(s, [.087, .032, .644, .237]) and near(s @ np.array([1., 0, 3, 2]), 2.493)
s3 = np.exp(np.array([3.5, 4.5])); s3 /= s3.sum(); assert near(s3, [.269, .731]) and near(s3 @ np.array([2., 3]), 2.731)
# Random walk to the degree-weighted average.
P = (paw + np.eye(4)) / (paw + np.eye(4)).sum(1)[:, None]; pi = np.array([3, 3, 4, 2]) / 12
assert near(pi @ f, 1.417) and near(np.linalg.matrix_power(P, 2) @ f, [1.167, 1.167, 1.5, 2]) and near(np.linalg.matrix_power(P, 5) @ f, [1.372, 1.372, 1.430, 1.523])
def energy(z): z = z / np.linalg.norm(z); return z @ (np.eye(4) - ahat(paw)) @ z
assert near([energy(np.linalg.matrix_power(ahat(paw), k) @ f) for k in (0, 1, 2, 5)], [.198, .073, .026, .0009], 6e-4)
# Cheeger, resistance, frequency responses, sampling variance.
assert near([reff(paw, 0, 1), reff(paw, 0, 3), 2 * 4 * reff(paw, 0, 3)], [2 / 3, 5 / 3, 13.33], 4e-3)
lt = np.linalg.eigvalsh(np.eye(4) - ahat(paw)); assert near(lt, [0, .436, 1, 1.148]) and near(.1 / (.1 + .9 * lt), [1, .203, .1, .088])
v = np.array([1., 0, 3]); assert near([v.var(), v.var() / 2 * 1 / 2, v.var() / 2], [14 / 9, .389, .778])
assert near([math.sin(0) + math.exp(-1), 2 * math.exp(-4)], [.368, .037])
# Exercises.
assert near(np.linalg.eigvalsh(lap(star)), [0, 1, 1, 4]) and near(ahat(star) @ np.array([1., 0, 0, 0]), [.25, .354, .354, .354])
assert [64 * 32 + 32, 128 * 32 + 32, 64 * 32 + 64 + 32, 1 + 10 + 50 + 250, 1 + 15 + 150 + 750] == [2080, 4128, 2144, 311, 916]
Pt = np.full((2, 2), .5); assert near(.5 * np.linalg.inv(np.eye(2) - .5 * Pt) @ np.array([1., 0]), [.75, .25])
assert near([reff(c4, 0, 2), reff(c4, 0, 1), 8 * reff(c4, 0, 2)], [1, .75, 8]) and near(np.linalg.eigvalsh(np.eye(4) - c4 / 2), [0, 1, 1, 2])
T = c4 / 2; assert near([np.diag(T @ T)[0], np.diag(T @ T @ T)[0]], [.5, 0])
assert near([math.ceil(6 * math.log(10) / math.log(2)), .5 ** 30, .5 ** 50], [20, 9.3e-10, 8.9e-16], 1e-9) and abs(300e6 * 256 * 3 * 4 / 1e9 - 921.6) < 1e-6
# Second pass: laboratory tables and answers.
assert near([1 / 31, 6 / 27, 2 / 27, 3.0507 / 6.854, (1 - 1.424) ** 10 * 1e4, .1 / (.1 + .9 * 1.424), .1 / 1.9, 2 * .5 ** 3], [.0323, .2222, .0741, .445, 1.878, .072, .0526, .25], 6e-4)
assert near([max(abs(np.linalg.eigvalsh(paw))), 1 / max(abs(np.linalg.eigvalsh(paw)))], [2.170, .461]) and 1 + 15 + 150 == 166
print("all small calculations of Chapter 49 agree with the text")
```

## Fundamentals and follow-up

### Neighborhood aggregation

**Fundamentals.** A node's neighbors have scalar features 2, 4 and 6. Find the mean message.

**Follow-up.** Show why mean aggregation is invariant to reordering neighbors and give two different neighbor multisets it cannot distinguish.

### Worked solutions

**Fundamentals.** The message is $(2+4+6)/3=4$. The mean treats the listed neighbors equally.

**Follow-up.** Both the sum and the count are unchanged by permutation, so their ratio is unchanged. For example, $\lbrace1,3\rbrace$ and $\lbrace2,2\rbrace$ both have mean 2 and count two. Even providing node degree leaves these two multisets indistinguishable by this summary.

## Further reading

Bronstein, Bruna, Cohen, and Veličković, "Geometric deep learning: grids, groups, graphs, geodesics, and gauges" (2021), and the related text ([source B12](source:B12)). Hamilton, *Graph Representation Learning* (2020). Kipf and Welling, "Semi-supervised classification with graph convolutional networks" (ICLR 2017). Hamilton, Ying, and Leskovec, "GraphSAGE" (NeurIPS 2017). Veličković et al., "Graph attention networks" (ICLR 2018). Xu et al., "How powerful are graph neural networks?" (ICLR 2019). Gilmer et al., "Neural message passing for quantum chemistry" (ICML 2017). Topping et al., "Understanding over-squashing and bottlenecks on graphs via curvature" (ICLR 2022). Zhu et al., "Beyond homophily in graph neural networks" (NeurIPS 2020). Ma et al., "Is homophily a necessity for graph neural networks?" (ICLR 2022). Rampášek et al., "Recipe for a general, powerful, scalable graph Transformer" (NeurIPS 2022). Zaheer et al., "Deep Sets" (NeurIPS 2017). Qi et al., "PointNet" (CVPR 2017). Satorras, Hoogeboom, and Welling, "E(n) equivariant graph neural networks" (ICML 2021). Batzner et al., "NequIP" (2022). Batatia et al., "MACE" (2022). Chung, *Spectral Graph Theory* (1997). Wu et al., "Simplifying graph convolutional networks" ([arXiv:1902.07153](https://arxiv.org/abs/1902.07153)). Gasteiger et al., "Predict then propagate" ([arXiv:1810.05997](https://arxiv.org/abs/1810.05997)). Chen et al., GCNII ([arXiv:2007.02133](https://arxiv.org/abs/2007.02133)). Oono and Suzuki ([arXiv:1905.10947](https://arxiv.org/abs/1905.10947)). Wu et al., "Demystifying oversmoothing in attention-based graph neural networks" ([arXiv:2305.16102](https://arxiv.org/abs/2305.16102)). Rusch, Bronstein and Mishra, survey on oversmoothing ([arXiv:2303.10993](https://arxiv.org/abs/2303.10993)). Di Giovanni et al., "On over-squashing in message passing neural networks" ([arXiv:2302.02941](https://arxiv.org/abs/2302.02941)). Black et al., effective resistance ([arXiv:2302.06835](https://arxiv.org/abs/2302.06835)). Dwivedi et al., LRGB ([arXiv:2206.08164](https://arxiv.org/abs/2206.08164)), and Tönshoff et al., "Where did the gap go?" ([arXiv:2309.00367](https://arxiv.org/abs/2309.00367)). Platonov et al. on heterophily benchmarks ([arXiv:2302.11640](https://arxiv.org/abs/2302.11640)). Morris et al., "Weisfeiler and Leman go neural" ([arXiv:1810.02244](https://arxiv.org/abs/1810.02244)). Zhang et al., "Beyond Weisfeiler-Lehman: a quantitative framework for GNN expressiveness" ([arXiv:2401.08514](https://arxiv.org/abs/2401.08514)). Brody, Alon and Yahav, GATv2 ([arXiv:2105.14491](https://arxiv.org/abs/2105.14491)). Zhang et al., labeling trick ([arXiv:2010.16103](https://arxiv.org/abs/2010.16103)). Lim et al., SignNet ([arXiv:2202.13013](https://arxiv.org/abs/2202.13013)). Pozdnyakov et al., completeness of atomic representations ([arXiv:2001.11696](https://arxiv.org/abs/2001.11696)). Liao et al., EquiformerV2 ([arXiv:2306.12059](https://arxiv.org/abs/2306.12059)). Fu et al., eSEN ([arXiv:2502.12147](https://arxiv.org/abs/2502.12147)). Wood et al., UMA ([arXiv:2506.23971](https://arxiv.org/abs/2506.23971)). Mao et al., graph foundation models ([arXiv:2402.02216](https://arxiv.org/abs/2402.02216)).

*Added in December 2026.* Read as abstracts and search extracts: Brehmer, Behrends, de Haan and Cohen, [Does equivariance matter at scale?](https://arxiv.org/abs/2410.23179) (2024; TMLR 2025); Ngo and Ravanbakhsh, [Scaling laws and symmetry, evidence from neural force fields](https://arxiv.org/abs/2510.09768) (2025); Batatia et al., [A foundation model for atomistic materials chemistry](https://arxiv.org/abs/2401.00096) (MACE-MP-0, 2023; journal version 2025); Neumann et al., [Orb: a fast, scalable neural network potential](https://arxiv.org/abs/2410.22570) (2024), and the Orb-v3 report ([arXiv:2504.06231](https://arxiv.org/abs/2504.06231), 2025); Park et al., [The oversmoothing fallacy: a misguided narrative in GNN research](https://arxiv.org/abs/2506.04653v1) (2025; second version of December 2026: "Stop blaming aggregation in deep GNNs based on incomplete evidence"); Arnaiz-Rodriguez and Errica, [Oversmoothing, oversquashing, heterophily, long-range, and more: demystifying common beliefs in graph machine learning](https://arxiv.org/abs/2505.15547) (2025; ICLR 2026). Wagstaff et al., "On the limitations of representing functions on sets" (ICML 2019), is cited for the latent-dimension result on Deep Sets.

