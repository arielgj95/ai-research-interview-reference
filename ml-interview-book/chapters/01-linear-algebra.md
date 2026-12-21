# Linear algebra and tensor reasoning

Suppose a model uses two measurements for each house: its floor area in square metres and its number of bedrooms. It assigns 2 points per square metre and 15 points per bedroom. A house with 60 square metres and two bedrooms scores $2\cdot60+15\cdot2=150$. A house with 80 square metres and three bedrooms scores $2\cdot80+15\cdot3=205$. This small calculation gives us something concrete to work with when we turn to model code.

## From one example to a batch

A **scalar** is a single number, such as the score 150. A **vector** is an ordered list of numbers. Write the measurements for the first house as a column vector $x=(60,2)^\top$. The superscript $\top$ means transpose: it turns the displayed row into a column. Write the two weights as the column vector $w=(2,15)^\top$. The **dot product** of $x$ and $w$ multiplies entries at matching positions and adds the products. We write it as $x^\top w$. Here the first product combines the floor area with its own weight, and the second does the same for the bedroom count.

A **matrix** arranges numbers in rows and columns. Put one house in each row and one measurement in each column:

```math
X=\begin{bmatrix}60&2\cr80&3\end{bmatrix}.
```

Then $Xw=(150,205)^\top$. To see why, compute the first output from the first row and the second output from the second row. More generally, if $X$ has $n$ rows and $d$ columns and $w$ has $d$ entries, output $i$ is $\sum_{k=1}^d X_{ik}w_k$. Here $i$ identifies the house and $k$ identifies the measurement. The sizes must agree along the measurement dimension because the sum needs one weight for every measurement. A useful interview check is to ask what each free index names. Here the only free index is $i$, so the answer has one entry per house.

![In this least-squares example, the residual is orthogonal to the allowed model direction.](../diagrams/foundation-projection.pdf)

## Scalars, vectors, matrices, and tensors

We write $\mathbb R$ for the real numbers and $\mathbb R^{m\times n}$ for matrices with $m$ rows and $n$ columns of real entries. For a matrix $A$, $A_{ij}$ is the entry in row $i$, column $j$. A **tensor** in an array library has a fixed number of positions along each axis. A scalar has zero axes, a vector has one, and a matrix has two. The ordered list of axis lengths is its **shape**. A data type tells the library how to interpret each stored value. A stride tells it how far to move in storage when an index increases by one along a particular axis.

Text models often process several sequences together. A **token** is a unit of text represented by the model, such as a word or part of a word. At a given layer the model stores a vector of features for each token. If there are $B$ sequences in the batch, each with $S$ token positions, and each position stores $D$ features, we can write the hidden state as $X\in\mathbb R^{B\times S\times D}$. An entry $X_{bsd}$ is feature $d$ at position $s$ of sequence $b$. Here $X$ names the hidden state for this example.

With $B=8$, $S=1024$, and $D=4096$, there are $8\cdot1024=8192$ token positions across the batch. Each stores $4096$ values, so the array contains $8192\cdot4096=33{,}554{,}432$ values. At 16 bits per value, each uses 2 bytes. The values therefore occupy $67{,}108{,}864$ bytes, or $64$ MiB because one MiB is $2^{20}$ bytes. The example below prints the shape and element count. Its data type may use a different number of bytes per value.

```python
import torch
B, S, D = 8, 1024, 4096
x = torch.randn(B, S, D)
print(x.shape)          # torch.Size([8, 1024, 4096])
print(x.numel())        # 33554432 entries
```

### Shape reasoning as a habit

Suppose a query projection has $W_Q\in\mathbb R^{D\times D}$ and we compute $Q=XW_Q$ for $X\in\mathbb R^{B\times S\times D}$. Matrix multiplication contracts the last axis of $X$ with the first axis of $W_Q$:

```math
(B,S,D)\thinspace (D,D)\enspace \to\enspace (B,S,D).
```

The batch and sequence axes are carried along untouched. In index notation,

```math
Q_{bsj}=\sum_{k=1}^D X_{bsk}(W_Q)_{kj},
```

so the index $k$ is summed and $b$, $s$, $j$ survive. Nothing mixes different tokens or different sequences. The same linear map is applied independently to each of the $B\cdot S$ token vectors. This observation is the starting point for the equivariance argument later in the chapter, and it is why a linear layer's cost grows with $B\cdot S$ while its parameter count does not.

### Linear versus affine layers, and the transpose convention

A map $f$ is linear when $f(\alpha x+\beta y)=\alpha f(x)+\beta f(y)$ for all vectors $x,y$ and scalars $\alpha,\beta$. Matrix multiplication $f(x)=Wx$ is linear. A neural-network "linear layer" $f(x)=Wx+b$ is affine, not linear, because $f(0)=b\neq0$ whenever $b\neq0$. The literature calls it linear anyway, and so does PyTorch.

`torch.nn.Linear(128, 256)` stores `weight` with shape `(256, 128)` and `bias` with shape `(256,)`. It acts on a batch of row vectors $X\in\mathbb R^{B\times128}$ as

```math
Y=XW^\top+b,\qquad (B,128)\thinspace (128,256)\to(B,256).
```

The stored matrix is $W\in\mathbb R^{256\times128}$, so a single column vector $x$ is mapped to $Wx+b$; the transpose appears only because rows are stacked in $X$. Both conventions describe the same function. When you derive a gradient on paper with column vectors and then implement it with row-major batches, transpose every matrix accordingly and check the shapes.

### Why linear layers without activations collapse

Compose two affine layers, $h=W_1x+b_1$ and $y=W_2h+b_2$. Substituting the first into the second,

```math
y=W_2(W_1x+b_1)+b_2=\underbrace{W_2W_1}_W\thinspace x+\underbrace{W_2b_1+b_2}_b.
```

The result is again a single affine map $y=Wx+b$. By induction, any number of affine layers without nonlinearities equals one affine layer. Depth adds no expressive power in that case. It can still change optimization dynamics: a product $W_2W_1$ trained by gradient descent behaves differently from a single matrix $W$ (Chapter 12 discusses this implicit bias), but the set of functions it can represent is the same, or smaller if the inner width is less than the input and output widths, since then $\mathrm{rank}(W_2W_1)$ is at most that width.

A nonlinearity $\sigma$ applied elementwise breaks the collapse: $y=W_2\sigma(W_1x+b_1)+b_2$ cannot in general be written as $Wx+b$. This is the reason networks need activation functions.

### Parameters versus computation

A linear layer $X\in\mathbb R^{B\times S\times D}\mapsto XW$ with $W\in\mathbb R^{D\times D}$ has $D^2$ parameters regardless of $B$ and $S$. Its cost is $B\cdot S$ matrix-vector products of size $D\times D$, each needing $D^2$ multiply-adds, so about $2BSD^2$ floating-point operations (a multiply and an add count as two). Model size is governed by widths, depth, and vocabulary; compute and activation memory additionally scale with batch size and sequence length. This distinction is the bridge from architecture to systems, developed in Chapters 40 to 44.

### Why two affine layers can be folded into one

Take an input column $x$ with $d$ entries. The first layer maps it to $h$ entries using an $h\times d$ matrix $A$ and an $h$-entry bias $a$. The second maps those entries to $m$ outputs using an $m\times h$ matrix $B$ and an $m$-entry bias $b$. There is no activation between the layers. Substituting the first layer's result into the second gives

```math
B(Ax+a)+b=B(Ax)+Ba+b=(BA)x+(Ba+b).
```

The first equality distributes $B$ across the sum. The second uses associativity, which lets us group the matrix products in either order. The combined weight $BA$ has shape $m$ by $d$, and the combined bias $Ba+b$ has $m$ entries. To see the same result one entry at a time, write output $j$ as $\sum_{k=1}^h B_{jk}(\sum_{i=1}^d A_{ki}x_i+a_k)+b_j$. Distribute each $B_{jk}$ and collect the terms that multiply $x_i$. Their total coefficient is $\sum_{k=1}^h B_{jk}A_{ki}$, the $(j,i)$ entry of $BA$. The terms with no $x_i$ form the bias.

**Try it.** A scalar first layer maps $x$ to $2x+3$. The second maps its input $z$ to $4z-1$. Find the combined layer. Now insert $\max(0,z)$ before applying the second layer. Can one affine rule reproduce the new output for every real $x$?

**Solution.** The original output is $4(2x+3)-1=8x+11$. After inserting the activation, $2x+3$ is nonpositive when $x\le -3/2$, so the output is $-1$ on that whole interval. For $x>-3/2$, the activation returns $2x+3$, giving output $8x+11$. An affine rule has one slope everywhere. This function has slope zero on the first open interval and eight on the second, so no single affine rule fits both.

## Products: dot, matrix, elementwise, batched

### The dot product and cosine similarity

For $x,y\in\mathbb R^d$, the dot product is $x^\top y=\sum_{i=1}^d x_iy_i$. Geometrically,

```math
x^\top y=\Vert x\Vert_2\thinspace \Vert y\Vert_2\cos\theta,
```

where $\theta$ is the angle between two nonzero vectors and $\Vert x\Vert_2=\sqrt{x^\top x}$ is their Euclidean length. Dividing by the product of the lengths gives the cosine similarity

```math
\cos(x,y)=\frac{x^\top y}{\Vert x\Vert_2\thinspace \Vert y\Vert_2}\in[-1,1].
```

Cosine similarity is undefined if either vector is zero, because its denominator is then zero. A retrieval system must decide what to do with zero embeddings, for example exclude them from cosine search and count how often they occur. For nonzero embeddings, the dot product includes both direction and length. Cosine divides out the lengths. When a length reflects useful information, such as a score correlated with popularity, that difference can change a ranking. If $x$ and $y$ both have length one, expanding $(x-y)^\top(x-y)$ gives $x^\top x-2x^\top y+y^\top y=2-2x^\top y$. Thus a larger cosine means a smaller Euclidean distance between unit vectors.

### Matrix multiplication is not elementwise multiplication

For $A\in\mathbb R^{m\times n}$ and $B\in\mathbb R^{n\times p}$, the product $C=AB\in\mathbb R^{m\times p}$ has entries

```math
C_{ij}=\sum_{k=1}^n A_{ik}B_{kj}.
```

Entry $C_{ij}$ is the dot product of row $i$ of $A$ with column $j$ of $B$. Equivalently, column $j$ of $C$ is $A$ applied to column $j$ of $B$, and $C$ is the sum of $n$ outer products $\sum_k A_{:,k}B_{k,:}$. Each output column is a combination of the columns of $A$. If the inner dimension is $r$, at most $r$ independent directions are available in the output, even when the output has more than $r$ rows or columns. We will call the number of independent output directions the matrix's rank.

In Python, `A * B` is the elementwise (Hadamard) product, subject to broadcasting, and `A @ B` is matrix multiplication. Many attention bugs come from confusing the two or from broadcasting silently producing a tensor of the wrong shape.

### Batched products and the shape of attention

In attention, each token supplies a **query** vector that is compared with a **key** vector from each possible source token. A head is one group of these comparisons, with its own vectors. Let $B$ be the number of sequences, $H$ the number of heads, $S$ the number of tokens in each sequence, and $d_h$ the number of entries in one head's vectors. Stack the queries and keys in arrays $Q$ and $K$ with shape $(B,H,S,d_h)$. The score for query position $i$ and key position $j$ is their dot product within the same sequence and head. The score tensor is $QK^\top$, with the transpose on the last two axes.

```math
K^\top\in\mathbb R^{B\times H\times d_h\times S},\qquad (B,H,S,d_h)\thinspace (B,H,d_h,S)\to(B,H,S,S).
```

In PyTorch, `scores = q @ k.transpose(-2, -1)`. The leading axes $B$ and $H$ are batch axes: the product is computed independently for each pair $(b,h)$. For $S=4096$, each head of each sequence has $4096^2=16{,}777{,}216$ scores. That count, not a slogan, is the origin of the quadratic memory of naive attention; Chapter 16 derives its full cost and Chapter 39 shows how FlashAttention avoids storing the scores.

### Einstein summation

Index notation is a precise specification language for tensor code. A repeated index that appears on the right but not on the left is summed. Batched matrix multiplication is

```math
C_{bij}=\sum_k A_{bik}B_{bkj},
```

written `torch.einsum("bik,bkj->bij", A, B)`. In attention, call the scaled scores $E$ and the weights obtained from the scores $P$. Each source position has a **value** vector containing the entries a query may use. Call the stack of those vectors $V$ and the output array $O$. In indices the two contractions are

```math
E_{bhij}=\frac{1}{\sqrt{d_h}}\sum_{k=1}^{d_h} Q_{bhik}K_{bhjk},\qquad
O_{bhik}=\sum_{j=1}^S P_{bhij}V_{bhjk}.
```

The scale compensates for the increasing number of terms in the score. If the coordinatewise products are uncorrelated with variance one, their sum has variance $d_h$. Dividing the sum by $\sqrt{d_h}$ gives a score with variance one under those assumptions. For fixed $(b,h,i)$, exponentiate the scores over positions $j$ and divide by their sum. This is **softmax**. Its result $P_{bhij}$ gives nonnegative weights that add to one. Output entry $O_{bhik}$ is the weighted sum of coordinate $k$ of the value vectors. For example, with equal query scores for two positions and scalar values 4 and 10, each receives weight $1/2$ and the output is 7. The score calculation sums over a vector coordinate. The output calculation sums over source positions. `einsum` is not always the fastest kernel, but it is an excellent way to check a derivation.

## Broadcasting

When adding two arrays, a library can reuse one entry along an axis. This rule is called **broadcasting**. Compare the shapes from the right, treating any missing leading axis as size one. If both sizes agree, keep that size. If one size is one, use the other size. Otherwise the arrays are incompatible along that axis. In particular, sizes zero and one broadcast to size zero, because there are no output entries along the empty axis.

The smaller input need not be copied. Think of a length-one axis as repeatedly reading index zero. An expanded view can implement this by giving that axis stride zero. The result of an arithmetic operation can still require a new allocation.

Adding a bias of shape `(768,)` to `x` of shape `(32, 128, 768)` aligns as

```
x:     32  128  768
bias:        1    1  768   (missing axes treated as 1)
out:   32  128  768
```

The same bias vector is added to every token of every sequence. To prevent a query from seeing a future token, build a **causal mask** whose entry $(i,j)$ is zero for $j\le i$ and $-\infty$ for $j>i$. Add it to the scores before softmax, so a future position contributes $e^{-\infty}=0$. A mask with shape $(S,S)$ can be reused across every batch and head in a score array of shape $(B,H,S,S)$.

Broadcasting is also a source of silent errors. A prediction of shape `(B, 1)` minus a target of shape `(B,)` broadcasts to `(B, B)`, and the mean squared error then averages $B^2$ meaningless differences while executing without complaint:

```python
pred = torch.randn(4, 1)
target = torch.randn(4)
print((pred - target).shape)   # torch.Size([4, 4]): almost certainly a bug
```

Assert shapes at the boundaries of every function you write for an interview.

### Strides, views, and contiguity

A strided tensor describes how to reach each entry in storage. If the first logical entry begins at storage offset $o$, then the entry at indices $(i_0,\ldots,i_{k-1})$ has storage offset $o+\sum_{j=0}^{k-1}i_js_j$, where $s_j$ is the stride in elements along axis $j$. For a row-major $2\times 3$ matrix, the strides are $(3,1)$: one row down skips three elements, and one column right skips one. Its transpose has shape $(3,2)$ and strides $(1,3)$. Entry $(2,1)$ in the transpose reads storage offset $2\cdot1+1\cdot3=5$, the same offset as entry $(1,2)$ in the original matrix.

A **contiguous** tensor in the usual row-major layout stores its logical entries in row-major order. Size-one axes have only one index, so their strides can vary without changing that order. In PyTorch, `view` requires a stride pattern compatible with the new shape. `reshape` can copy when a view is impossible. `contiguous()` returns the input if it already has the requested layout and otherwise creates a contiguous copy. This matters when an implementation uses its own offset formula. A kernel that computes row times width plus column must receive a compatible layout or take the strides as inputs.

## Vector spaces, bases, and the four subspaces

### Spans, independence, bases

A vector space is a set closed under addition and scalar multiplication, with the usual algebraic laws. The spaces that matter here are $\mathbb R^d$, spaces of matrices, polynomials, and functions. The span of $v_1,\ldots,v_k$ is the set of all linear combinations,

```math
\mathrm{span}(v_1,\ldots,v_k)=\Big\lbrace \textstyle\sum_{i=1}^k\alpha_iv_i:\alpha_i\in\mathbb R\Big\rbrace,
```

the smallest subspace containing them. The vectors are linearly independent when $\sum_i\alpha_iv_i=0$ forces $\alpha_1=\cdots=\alpha_k=0$; otherwise some vector is a combination of the others and is redundant, which is the algebraic form of a redundant feature. A basis is an independent spanning set. Every vector has unique coordinates in a given basis, but coordinates depend on the basis: rotating an embedding space changes every coordinate while preserving all inner products and distances. This is why individual embedding coordinates usually have no intrinsic meaning.

To see why all finite bases have the same size, start with a spanning list $u_1,\ldots,u_m$ and an independent list $v_1,\ldots,v_k$. Express $v_1$ using the spanning list. At least one coefficient is nonzero, so solve for that $u_j$ and replace it by $v_1$. The new list still spans because it can recover the removed vector. At step $i$, express $v_i$ using the list containing $v_1,\ldots,v_{i-1}$ and the remaining $u$ vectors. Some coefficient of a remaining $u$ must be nonzero, since independence prevents $v_i$ from being a combination of the earlier $v$ vectors. Replace that $u$. Each step consumes one of the $m$ original vectors, so $k\le m$. Apply the same argument with the roles of two bases reversed and their sizes must agree. Their common size is the **dimension**.

### Linear maps, column space, null space, rank-nullity

A linear map $T:V\to W$ between finite-dimensional spaces is represented, once bases are chosen, by a matrix. Think of a matrix as a function first and a table second. For $A\in\mathbb R^{m\times n}$:

The column space (range) $\mathcal C(A)=\lbrace Ax:x\in\mathbb R^n\rbrace\subseteq\mathbb R^m$ is the set of outputs the map can produce. The null space (kernel) $\mathcal N(A)=\lbrace x:Ax=0\rbrace\subseteq\mathbb R^n$ is the set of input directions the map destroys. The row space $\mathcal C(A^\top)\subseteq\mathbb R^n$ and the left null space $\mathcal N(A^\top)\subseteq\mathbb R^m$ complete Strang's four fundamental subspaces.

**Rank-nullity theorem.** $\mathrm{rank}(A)+\dim\mathcal N(A)=n$, where $\mathrm{rank}(A)=\dim\mathcal C(A)$.

*Proof.* Choose a basis $z_1,\ldots,z_k$ of $\mathcal N(A)$ and extend it to a basis $z_1,\ldots,z_k,w_1,\ldots,w_r$ of $\mathbb R^n$, so $k+r=n$. Every $x$ is $\sum\alpha_iz_i+\sum\beta_jw_j$, and $Ax=\sum\beta_jAw_j$, so the vectors $Aw_j$ span $\mathcal C(A)$. They are independent: if $\sum\beta_jAw_j=0$ then $\sum\beta_jw_j\in\mathcal N(A)$, so it is a combination of the $z_i$; independence of the full basis forces every $\beta_j=0$. Hence $\mathrm{rank}(A)=r=n-k$. $\square$

The equation $Ax=0$ says that the dot product of $x$ with every row of $A$ is zero. This condition is equivalent to being orthogonal to every linear combination of rows. Therefore the null space is exactly the orthogonal complement of the row space. Applying the same observation to $A^\top$ shows that its null space is exactly the orthogonal complement of the column space of $A$. In particular, the row space has dimension $n-\dim\mathcal N(A)$, which is also the column-space dimension by rank-nullity.

Rank-nullity has a direct ML reading. A map from a high-dimensional space to a lower-dimensional one must destroy some input directions: a bottleneck layer of width $r< n$ has a null space of dimension at least $n-r$. Distinct inputs differing by a null-space vector produce the same output.

### Equivalent definitions of rank

Rank equals the dimension of the column space, the dimension of the row space (row rank equals column rank), the number of pivots after Gaussian elimination, and the number of nonzero singular values. These views serve different purposes. Elimination is exact arithmetic for symbolic reasoning. Singular values are the right tool numerically: a direction with singular value $10^{-12}$ is technically present and practically destroyed. Two inequalities appear constantly:

```math
\mathrm{rank}(AB)\le\min(\mathrm{rank}A,\mathrm{rank}B),\qquad \mathrm{rank}(A+B)\le\mathrm{rank}A+\mathrm{rank}B.
```

For the product, the output $ABx$ is in the column space of $A$, which gives the first bound by $\mathrm{rank}(A)$. It is also the image under $A$ of the space of possible vectors $Bx$. If that space has a basis of $r$ vectors, their $r$ images span all possible outputs $ABx$. Hence the product has rank at most $r=\mathrm{rank}(B)$. For the sum, each output is $Ax+Bx$, so the union of a basis for each column space spans a space containing every output. The union has at most $\mathrm{rank}(A)+\mathrm{rank}(B)$ vectors.

### Low-rank parameterizations and LoRA

Let $W=BA$, where $A\in\mathbb R^{r\times d}$ and $B\in\mathbb R^{d\times r}$. Multiplying a $d$-entry input by $A$ gives $r$ entries. Multiplying those by $B$ gives $d$ again. The output lies in the span of the $r$ columns of $B$, so putting the width back to $d$ leaves the rank at most $r$. The two factors need $-rd+dr=2dr$ stored numbers. With $d=4096$ and $r=16$, that is $131{,}072$ instead of $16{,}777{,}216$, one part in 128.

Low-Rank Adaptation, or **LoRA**, keeps a learned weight $W_0$ fixed and trains a correction $\Delta W=BA$, giving the new map $W_0+\Delta W$. Optimizer state and parameter gradients are needed only for the factors, while the original weights still need to be stored and applied. Only the correction is restricted to rank at most $r$. The combined layer can still have full rank.

### Linear systems: the four regimes

For $Ax=b$ with $A\in\mathbb R^{m\times n}$, a solution exists if and only if $b\in\mathcal C(A)$. If a solution $x_0$ exists, the full solution set is $x_0+\mathcal N(A)$, so it is unique exactly when $\mathcal N(A)=\lbrace0\rbrace$, that is, when $A$ has full column rank. The familiar cases follow. A square full-rank system has a unique solution. A tall ($m>n$) system is overdetermined; generically $b\notin\mathcal C(A)$ and least squares is the natural replacement. A wide ($m< n$) system is underdetermined; if consistent, it has infinitely many solutions, and one must choose among them (the minimum-norm choice is developed below). A rank-deficient square system can have none or infinitely many.

## Inner products, norms, and orthogonality

### Inner products and Cauchy-Schwarz

The Euclidean inner product $\langle x,y\rangle=x^\top y$ induces the norm $\Vert x\Vert_2=\sqrt{x^\top x}$. Vectors are orthogonal when $x^\top y=0$.

**Cauchy-Schwarz inequality.** $|x^\top y|\le\Vert x\Vert_2\Vert y\Vert_2$, with equality exactly when $x$ and $y$ are linearly dependent.

*Proof.* If $y=0$ both sides are zero. Otherwise, for every real $t$,

```math
0\le\Vert x-ty\Vert_2^2=\Vert x\Vert_2^2-2t\thinspace x^\top y+t^2\Vert y\Vert_2^2.
```

A quadratic $at^2+bt+c$ with $a>0$ is nonnegative for all $t$ exactly when its discriminant $b^2-4ac\le0$. Here $a=\Vert y\Vert^2$, $b=-2x^\top y$, $c=\Vert x\Vert^2$, so $4(x^\top y)^2-4\Vert x\Vert^2\Vert y\Vert^2\le0$, which is the claim. Equality means the discriminant is zero, so the quadratic has a root $t^\ast$ with $\Vert x-t^\ast y\Vert=0$, that is, $x=t^\ast y$. $\square$

An alternative proof chooses the minimizing $t=x^\top y/\Vert y\Vert^2$ directly; substituting it gives $\Vert x\Vert^2-(x^\top y)^2/\Vert y\Vert^2\ge0$.

### Vector norms

The common norms are

```math
\Vert x\Vert_1=\sum_i|x_i|,\qquad \Vert x\Vert_2=\Big(\sum_ix_i^2\Big)^{1/2},\qquad \Vert x\Vert_\infty=\max_i|x_i|,
```

and more generally $\Vert x\Vert_p=(\sum_i|x_i|^p)^{1/p}$ for $p\ge1$. A norm is nonnegative, zero only at zero, absolutely homogeneous ($\Vert\alpha x\Vert=|\alpha|\Vert x\Vert$), and satisfies the triangle inequality. For $0< p<1$ the triangle inequality fails, and the so-called $\ell_0$ norm (the count of nonzeros) is not a norm at all.

All norms on $\mathbb R^d$ are equivalent, but the constants depend on $d$:

```math
\Vert x\Vert_\infty\le\Vert x\Vert_2\le\sqrt d\thinspace \Vert x\Vert_\infty,\qquad \Vert x\Vert_2\le\Vert x\Vert_1\le\sqrt d\thinspace \Vert x\Vert_2.
```

The right-hand inequality of the second pair is Cauchy-Schwarz applied to $|x|$ and the all-ones vector: $\sum|x_i|=\mathbf 1^\top|x|\le\Vert\mathbf 1\Vert_2\Vert x\Vert_2=\sqrt d\Vert x\Vert_2$. The $\sqrt d$ factors matter in high dimension. A perturbation of size $\epsilon$ in every coordinate has $\ell_\infty$ norm $\epsilon$ but $\ell_2$ norm $\epsilon\sqrt d$; for a $224\times224\times3$ image ($d=150{,}528$) and $\epsilon=8/255$, the $\ell_2$ norm is about $12.2$. This is why $\ell_\infty$, $\ell_2$, and $\ell_1$ adversarial threat models (Chapter 57) are qualitatively different.

### Norms in regularization

Adding $\lambda\sum_iw_i^2$ to a loss $\mathcal L$ adds $2\lambda w_i$ to each partial derivative:

```math
\frac{\partial}{\partial w_i}\Big(\mathcal L+\lambda\sum_jw_j^2\Big)=\frac{\partial\mathcal L}{\partial w_i}+2\lambda w_i.
```

A gradient step therefore multiplies each weight by $(1-2\eta\lambda)$ before applying the data gradient: weights decay proportionally to their size, and large weights shrink most in absolute terms. Adding $\lambda\sum_i|w_i|$ instead contributes $\lambda\thinspace \mathrm{sign}(w_i)$ away from zero, a pull of constant size regardless of how small $w_i$ is. A constant pull can drive a weight exactly to zero and hold it there, while a proportional pull only shrinks it. Chapter 7 makes this precise with the soft-thresholding operator and the geometry of the $\ell_1$ ball, whose corners lie on the coordinate axes.

### Matrix norms and the trace

The Frobenius norm treats a matrix as a long vector: $\Vert A\Vert_F=(\sum_{ij}A_{ij}^2)^{1/2}=\sqrt{\mathrm{tr}(A^\top A)}$. The spectral (operator) norm is the largest amplification of any unit vector:

```math
\Vert A\Vert_2=\max_{\Vert x\Vert_2=1}\Vert Ax\Vert_2=\sigma_{\max}(A),
```

the largest singular value (shown below). The two satisfy $\Vert A\Vert_2\le\Vert A\Vert_F\le\sqrt{\mathrm{rank}A}\thinspace \Vert A\Vert_2$. The nuclear norm $\Vert A\Vert_\ast=\sum_i\sigma_i$ is the matrix analogue of $\ell_1$ and promotes low rank in the same way $\ell_1$ promotes sparsity.

The **trace** of a square matrix is the sum of its diagonal entries. It is linear because each entry is added once. A useful fact is that $\mathrm{tr}(AB)=\mathrm{tr}(BA)$ even for rectangular matrices $A\in\mathbb R^{m\times n}$ and $B\in\mathbb R^{n\times m}$. In the first product the diagonal entry at position $i$ is $\sum_{j=1}^n A_{ij}B_{ji}$. Summing over $i$ gives

```math
\mathrm{tr}(AB)=\sum_{i=1}^{m}\sum_{j=1}^{n} A_{ij}B_{ji}
=\sum_{j=1}^{n}\sum_{i=1}^{m} B_{ji}A_{ij}
=\mathrm{tr}(BA).
```

The two product matrices can even have different sizes. Grouping two factors first lets you move one factor from the front to the end of a longer product, which gives $\mathrm{tr}(ABC)=\mathrm{tr}(BCA)$. This move preserves the cyclic order of the factors. For a common use, take two matrices $A$ and $B$ of the same size. Then $\mathrm{tr}(A^\top B)=\sum_{ij}A_{ij}B_{ij}$ is the inner product obtained by treating the entries as one long vector.

If a square matrix is diagonalizable, write $A=S\Lambda S^{-1}$, with eigenvalues on the diagonal of $\Lambda$. Moving $S$ to the end inside the trace gives $\mathrm{tr}(\Lambda S^{-1}S)=\mathrm{tr}(\Lambda)$, the sum of the eigenvalues. The general statement also holds for a matrix that cannot be diagonalized. The coefficient of $t^{n-1}$ in $\det(tI-A)$ is $-\mathrm{tr}(A)$, because a determinant term with $n-1$ factors of $t$ must use only diagonal entries. In the product of the linear factors of that polynomial over the complex numbers, the same coefficient is the negative sum of the roots, counted with their multiplicities.

## Orthogonal projection and least squares

### Projection onto a line

Let $a\neq0$. The point of the line $\lbrace ta\rbrace$ closest to $x$ is $\hat x=t^\ast a$, where $t^\ast$ minimizes $\Vert x-ta\Vert^2$. Setting the derivative $-2a^\top(x-ta)$ to zero gives

```math
t^\ast=\frac{a^\top x}{a^\top a},\qquad \hat x=\frac{aa^\top}{a^\top a}\thinspace x.
```

The residual $x-\hat x$ is orthogonal to $a$: $a^\top(x-\hat x)=a^\top x-t^\ast a^\top a=0$. For example, with $a=(1,1)^\top$ and $x=(3,1)^\top$: $a^\top x=4$, $a^\top a=2$, $t^\ast=2$, $\hat x=(2,2)^\top$, and the residual $(1,-1)^\top$ is indeed orthogonal to $(1,1)^\top$.

### Projection onto a subspace

Let $S$ be a subspace. The closest point $\hat x\in S$ to $x$ is characterized by orthogonality: the residual $r=x-\hat x$ must be orthogonal to every direction in $S$. If it were not, say $u^\top r>0$ for some $u\in S$, then moving from $\hat x$ a small step $\epsilon u$ would reduce the distance, because

```math
\Vert x-(\hat x+\epsilon u)\Vert^2=\Vert r\Vert^2-2\epsilon u^\top r+\epsilon^2\Vert u\Vert^2< \Vert r\Vert^2
```

for small enough $\epsilon>0$.

The reverse implication also matters. Suppose $r=x-\hat x$ is orthogonal to $S$. For any other candidate $y\in S$, the difference $y-\hat x$ is in $S$. Expanding the squared distance gives

```math
\lVert x-y\rVert_2^2
=\lVert r-(y-\hat x)\rVert_2^2
=\lVert r\rVert_2^2+\lVert y-\hat x\rVert_2^2.
```

The cross term vanishes by orthogonality. The second term is positive whenever $y\ne\hat x$, so the closest point is unique. The coefficients that represent that point can still be nonunique if the columns used to describe $S$ are dependent.


If the columns of $Q\in\mathbb R^{d\times k}$ form an orthonormal basis of $S$ ($Q^\top Q=I_k$), then $\hat x=Qc$ and orthogonality $Q^\top(x-Qc)=0$ gives $c=Q^\top x$, so

```math
\hat x=QQ^\top x,\qquad P=QQ^\top.
```

If the basis is the set of columns of a full-column-rank $A$ that are not orthonormal, write $\hat x=Ac$; orthogonality gives $A^\top(x-Ac)=0$, so $c=(A^\top A)^{-1}A^\top x$ and

```math
P=A(A^\top A)^{-1}A^\top.
```

An orthogonal projector satisfies $P^2=P$ (projecting twice changes nothing) and $P^\top=P$ (the residual is orthogonal to the range). An idempotent matrix that is not symmetric is an oblique projector, which projects along a non-orthogonal direction. Since $P^2=P$, any eigenpair $Pv=\lambda v$ satisfies $\lambda^2v=P^2v=Pv=\lambda v$, so $\lambda\in\lbrace0,1\rbrace$. Consequently $\mathrm{rank}(P)=\mathrm{tr}(P)$, because the trace is the sum of eigenvalues and the rank of a diagonalizable matrix is the number of nonzero eigenvalues. For the regression hat matrix this trace counts the fitted parameters, which is the origin of "effective degrees of freedom" for linear smoothers.

### Least squares

Given $A\in\mathbb R^{m\times n}$ with $m\ge n$ and $b\in\mathbb R^m$, least squares solves

```math
\min_x\ \Vert Ax-b\Vert_2^2.
```

*Geometric derivation.* The set $\lbrace Ax\rbrace$ is $\mathcal C(A)$, so the best $Ax$ is the projection of $b$ onto $\mathcal C(A)$, and the residual $b-Ax$ must be orthogonal to every column: $A^\top(b-Ax)=0$.

*Calculus derivation.* Expand $f(x)=(Ax-b)^\top(Ax-b)=x^\top A^\top Ax-2b^\top Ax+b^\top b$. Its gradient is $2A^\top Ax-2A^\top b=2A^\top(Ax-b)$ (using $\nabla_x(x^\top Mx)=2Mx$ for symmetric $M$ and $\nabla_x(c^\top x)=c$). Setting it to zero gives the same equations.

Both routes give the normal equations

```math
A^\top Ax=A^\top b.
```

If $A$ has full column rank, $A^\top A$ is invertible (if $A^\top Az=0$ then $z^\top A^\top Az=\Vert Az\Vert^2=0$, so $Az=0$, so $z=0$), and $x^\ast=(A^\top A)^{-1}A^\top b$. The Hessian $2A^\top A$ is positive semidefinite, so the stationary point is a global minimum.

**Worked example.** Fit $y\approx\beta_0+\beta_1t$ to the points $(t,y)=(0,1),(1,2),(2,2)$. The design matrix and target are

```math
A=\begin{bmatrix}1&0\cr1&1\cr1&2\end{bmatrix},\qquad b=\begin{bmatrix}1\cr2\cr2\end{bmatrix}.
```

Compute $`A^\top A=\begin{bmatrix}3&3\cr3&5\end{bmatrix}`$ (entries: $1+1+1$; $0+1+2$; $0+1+4$) and $A^\top b=(5,6)^\top$ (entries: $1+2+2$; $0+2+4$). The determinant of $A^\top A$ is $3\cdot5-3\cdot3=6$, so

```math
x^\ast=\frac16\begin{bmatrix}5&-3\cr-3&3\end{bmatrix}\begin{bmatrix}5\cr6\end{bmatrix}=\frac16\begin{bmatrix}25-18\cr-15+18\end{bmatrix}=\begin{bmatrix}7/6\cr1/2\end{bmatrix}.
```

The fitted values are $Ax^\ast=(7/6,\thinspace 5/3,\thinspace 13/6)^\top$ and the residual is $r=(-1/6,\thinspace 1/3,\thinspace -1/6)^\top$. Check orthogonality: $\mathbf1^\top r=-1/6+1/3-1/6=0$ and $(0,1,2)\thinspace r=1/3-1/3=0$.

### Why not invert $A^\top A$ numerically

The normal-equation formula is a characterization, not an algorithm. Forming $A^\top A$ squares the condition number: $\kappa_2(A^\top A)=\kappa_2(A)^2$ (proved after the SVD below). If $\kappa_2(A)=10^6$, then $\kappa_2(A^\top A)=10^{12}$, and in double precision (unit roundoff about $1.1\times10^{-16}$) a worst-case relative error scale for solving the formed system is about $10^{12}\cdot 10^{-16}=10^{-4}$, before accounting for errors in forming the matrix. The condition number is a sensitivity bound, so a particular right-hand side can behave much better. In single precision the same estimate does not guarantee any correct digits. Use a QR factorization or SVD instead, and in general prefer a solver to an explicit inverse.

```python
# fragment: a usage pattern, not a standalone script
import numpy as np
x = np.linalg.solve(A, b)                      # square, nonsingular
x_ls, *_ = np.linalg.lstsq(A, b, rcond=None)   # least squares via SVD
# PyTorch: torch.linalg.solve(A, b); torch.linalg.lstsq(A, b).solution
```

### Gram-Schmidt, QR, and Householder

Classical Gram-Schmidt orthonormalizes independent columns $a_1,\ldots,a_n$ by subtracting projections onto the vectors already built:

```math
u_k=a_k-\sum_{j< k}(q_j^\top a_k)\thinspace q_j,\qquad q_k=\frac{u_k}{\Vert u_k\Vert_2}.
```

Collecting the coefficients gives $A=QR$, with $Q\in\mathbb R^{m\times n}$ orthonormal columns and $R\in\mathbb R^{n\times n}$ upper triangular, $R_{jk}=q_j^\top a_k$ for $j< k$ and $R_{kk}=\Vert u_k\Vert$. Least squares then reduces to a triangular system. Write $b=QQ^\top b+(I-QQ^\top)b$; the second part is orthogonal to $\mathcal C(A)$ and cannot be reduced, so

```math
\Vert Ax-b\Vert^2=\Vert Rx-Q^\top b\Vert^2+\Vert(I-QQ^\top)b\Vert^2,
```

minimized by solving $Rx=Q^\top b$ by back-substitution. No product $A^\top A$ is formed, and the error is governed by $\kappa(A)$ rather than $\kappa(A)^2$ (for small residuals).

In floating point, classical Gram-Schmidt loses orthogonality when columns are nearly dependent, because each $q_j^\top a_k$ is computed against the original $a_k$ and rounding errors in earlier $q_j$ are not corrected. Modified Gram-Schmidt subtracts each projection from the progressively updated vector, $u\leftarrow u-(q_j^\top u)q_j$, which is mathematically identical and numerically better. Householder QR, used by LAPACK, applies orthogonal reflections $H=I-2vv^\top/(v^\top v)$ that zero a column below the diagonal; it produces a $Q$ orthogonal to machine precision regardless of conditioning. The lesson generalizes: a correct formula can be a poor algorithm.

## Determinants

For a $2\times 2$ matrix with columns $(a,c)^\top$ and $(b,d)^\top$, the determinant is $ad-bc$. Its absolute value is the area of the parallelogram formed by the two columns. You can derive this formula from how column operations change signed area. Fix the first column and remove from the second any component parallel to the first. If the first column is $(a,c)^\top$ with length $r>0$, then $( -c,a)^\top/r$ is a perpendicular unit vector. The signed height of the second column above the first is its dot product with that perpendicular, or $(ad-bc)/r$. Multiplying by the base length $r$ gives $ad-bc$. If the first column is zero, both the area and the formula give zero.

For example, the matrix $`\begin{bmatrix}2&1\cr0&3\end{bmatrix}`$ sends the unit square to the parallelogram with side vectors $(2,0)^\top$ and $(1,3)^\top$. Its base has length 2 and its perpendicular height is 3, so its area is 6. The determinant gives $2\cdot3-0\cdot1=6$. Reversing the column order keeps the same area and changes the signed determinant to $-6$.

In higher dimensions, the determinant of a square matrix is the signed volume of the parallelepiped spanned by its columns, where the coordinate unit cube has volume one. Composing two linear maps multiplies their volume scales and multiplies their orientation signs. Thus $\det(AB)=\det A\det B$. For an invertible $A$, this gives $\det(A^{-1})=1/\det A$ because $AA^{-1}=I$. Scaling every column by $c$ multiplies the determinant by $c^n$ for $n$ columns. A triangular matrix has determinant equal to the product of its diagonal entries: elimination can remove its off-diagonal entries by adding multiples of rows or columns, which leaves signed volume unchanged. If a diagonal pivot is zero, the same formula follows by continuity from triangular matrices with nonzero diagonal.

Transpose leaves the determinant unchanged. One algebraic way to see this is to expand the determinant as the signed sum of products that choose one entry in each row and each column. Transposing exchanges the role of the row and column selections, replacing each permutation by its inverse, which has the same sign. The definition also explains why dependent columns give zero volume. For eigenvalues, triangularize the matrix over the complex numbers: a complex square matrix has an eigenvector, and extending that vector to a basis puts the first column in triangular form. Repeating on the lower-right block produces a triangular form with the eigenvalues on the diagonal, including multiplicity. A change of basis leaves the determinant unchanged because in $V^{-1}AV$ the scale factors of $V$ and $V^{-1}$ cancel. The determinant is therefore the product of those diagonal eigenvalues.

Probabilistic models need log determinants: the Gaussian log density contains $-\tfrac12\log\det\Sigma$, normalizing flows (Chapter 23) need $\log|\det J|$ of each layer's Jacobian, and Gaussian processes (Chapter 55) need $\log\det(K+\sigma^2I)$. Computing `det` and then `log` overflows or underflows easily: a $1000\times1000$ matrix with eigenvalues near $0.5$ has determinant near $2^{-1000}\approx10^{-301}$, at the edge of double-precision range. For a positive-definite matrix, use the Cholesky factor $A=LL^\top$:

```math
\log\det A=\log(\det L)^2=2\sum_i\log L_{ii}.
```

`torch.linalg.slogdet` returns the sign and $\log|\det A|$ for general matrices via an LU factorization.

## Eigenvalues and eigenvectors

An eigenpair of a square matrix satisfies $Av=\lambda v$ with $v\neq0$: the map scales $v$ without changing its direction (or reverses it when $\lambda<0$). Eigenvalues are the roots of the characteristic polynomial $\det(A-\lambda I)=0$. A general real matrix can have complex eigenvalues (a rotation of the plane by $90^\circ$ has eigenvalues $\pm i$) and need not have a full set of eigenvectors (the shear $`\begin{bmatrix}1&1\cr0&1\end{bmatrix}`$ has only one eigenvector direction). ML derivations usually assume the symmetric case; state the assumption.

### The spectral theorem

**Theorem.** A real symmetric $A\in\mathbb R^{n\times n}$ has real eigenvalues and an orthonormal basis of eigenvectors: $A=Q\Lambda Q^\top$ with $Q^\top Q=I$ and $\Lambda$ diagonal.

Here is a real-variable proof. Among all vectors $v$ with $\lVert v\rVert_2=1$, choose one that maximizes $v^\top Av$. The unit sphere is closed and bounded in finite dimension, so this continuous function attains its maximum there. For any unit vector $w$ perpendicular to $v$, consider
$v(t)=v\cos t+w\sin t$. The vectors $v,w$ are orthonormal, so $v(t)$ stays on the unit sphere. At $t=0$ the derivative of $v(t)^\top Av(t)$ must be zero. Differentiating gives $w^\top Av+v^\top Aw=2w^\top Av$, where symmetry of $A$ gives the last equality. Hence $Av$ has zero component along every direction perpendicular to $v$. It lies on the line through $v$, so $Av=\lambda v$ for the real number $\lambda=v^\top Av$.

The perpendicular space is preserved by $A$: for $x$ perpendicular to $v$, $v^\top Ax=(Av)^\top x=\lambda v^\top x=0$. In an orthonormal basis of that space the restriction of $A$ is still symmetric, because $x^\top Ay=(Ax)^\top y$ for all vectors there. Apply the same argument to the restriction. The dimension decreases by one each time, and in dimension one the only orthonormal direction is already an eigenvector. The result is a full orthonormal eigenbasis, including when some of the eigenvalues are repeated. Put those eigenvectors into the columns of $Q$. The equation $AQ=Q\Lambda$ says that each column is scaled by its own eigenvalue, so multiplying by $Q^\top$ gives the decomposition.

The decomposition makes many facts immediate. Powers are $A^k=Q\Lambda^kQ^\top$, and more generally $f(A)=Qf(\Lambda)Q^\top$ for a function applied to eigenvalues (this defines $\exp(A)$ for any symmetric $A$ and the real symmetric positive semidefinite square root $A^{1/2}$ when $A$ is positive semidefinite). Quadratic forms decouple: with $y=Q^\top x$,

```math
x^\top Ax=y^\top\Lambda y=\sum_i\lambda_iy_i^2.
```

### The Rayleigh quotient

For symmetric $A$, the Rayleigh quotient $R(x)=x^\top Ax/x^\top x$ satisfies $\lambda_{\min}\le R(x)\le\lambda_{\max}$, with the bounds attained at the corresponding eigenvectors. Proof: in the eigenbasis, $R(x)=\sum_i\lambda_iy_i^2/\sum_iy_i^2$ is a weighted average of eigenvalues with weights $y_i^2/\sum_jy_j^2$, and an average lies between the minimum and maximum. Hence

```math
\lambda_{\max}(A)=\max_{x\neq0}\frac{x^\top Ax}{x^\top x}.
```

The Courant-Fischer theorem extends this to every eigenvalue as a min-max over subspaces. PCA (Chapter 10) is exactly this maximization applied to a covariance matrix.

### Curvature, Hessians, and step sizes

Near a minimizer $\theta^\ast$, a twice-differentiable loss is approximately quadratic:

```math
L(\theta)\approx L(\theta^\ast)+\tfrac12(\theta-\theta^\ast)^\top H(\theta-\theta^\ast),\qquad H=\nabla^2L(\theta^\ast).
```

The eigenvalues of the Hessian $H$ are the curvatures along its eigenvectors. Gradient descent on this quadratic is $\theta_{t+1}=\theta_t-\eta H(\theta_t-\theta^\ast)$, so the error $e_t=\theta_t-\theta^\ast$ evolves as $e_{t+1}=(I-\eta H)e_t$. In the eigenbasis, each component evolves independently: $e_{t+1,i}=(1-\eta\lambda_i)e_{t,i}$. Convergence of every component requires $|1-\eta\lambda_i|<1$, that is, $0< \eta<2/\lambda_i$ for every positive $\lambda_i$. The largest curvature sets the limit:

```math
\eta< \frac{2}{\lambda_{\max}}.
```

Meanwhile the flattest direction contracts by $|1-\eta\lambda_{\min}|$ per step. With the best fixed step $\eta=2/(\lambda_{\max}+\lambda_{\min})$, the slowest contraction factor is $(\kappa-1)/(\kappa+1)$ with $\kappa=\lambda_{\max}/\lambda_{\min}$. For $\kappa=100$ that is $99/101\approx0.980$, so roughly 115 steps per factor of 10. One sharp direction forces a small global step and leaves flat directions crawling: on elongated elliptical contours, gradient descent zigzags across the narrow valley and creeps along it. Chapter 5 develops momentum, preconditioning, and adaptive methods as responses to this.

### Power iteration and spectral gaps

Power iteration repeats $x_{t+1}=Ax_t/\Vert Ax_t\Vert$. Expand the start vector in the eigenbasis of a diagonalizable $A$, $x_0=\sum_ic_iv_i$, with $|\lambda_1|>|\lambda_2|\ge\cdots$. Then

```math
A^tx_0=\lambda_1^t\Big(c_1v_1+\sum_{i\ge2}c_i\big(\lambda_i/\lambda_1\big)^tv_i\Big),
```

If $c_1\ne0$, the normalized iterates approach the line spanned by $v_1$. For a positive leading eigenvalue they approach a fixed unit vector on that line, with sign determined by $c_1$. A negative leading eigenvalue flips the sign on every step. The unwanted components inside the parentheses shrink at a rate bounded by a constant times $|\lambda_2/\lambda_1|^t$. The bound comes from taking the largest of the ratios for $i\ge2$. PageRank, the stationary distribution of a Markov chain, and the spectral-norm estimate used in spectral normalization of GAN discriminators (Chapter 23) are all power iterations.

### Non-normal matrices

A matrix is normal when $AA^\top=A^\top A$; real symmetric and real orthogonal matrices are both normal. Symmetric matrices have an orthonormal eigenbasis over the real numbers. Orthogonal matrices may require complex vectors. For example, the real matrix $`\begin{bmatrix}0&-1\cr1&0\end{bmatrix}`$ rotates a vector by 90 degrees, so no nonzero real vector stays on its own line. Its eigenvalues are $i$ and $-i$, the roots of $\lambda^2+1=0$. Over the complex numbers, a normal matrix has an orthonormal eigenbasis for the inner product that conjugates the first factor. Non-normal matrices can have nearly parallel eigenvectors, and their eigenvalues describe only the long-run behaviour. For example, $`A=\begin{bmatrix}0.9&10\cr0&0.9\end{bmatrix}`$ has both eigenvalues $0.9$, so $A^t\to0$, yet $`A^t=\begin{bmatrix}0.9^t&10t\thinspace 0.9^{t-1}\cr0&0.9^t\end{bmatrix}`$, and the off-diagonal entry $10t\thinspace 0.9^{t-1}$ grows to about $38.7$ at $t=9$ and $t=10$ before decaying. Recurrent networks and linear state-space models (Chapters 15 and 19) can show such transient amplification even when all eigenvalues lie inside the unit circle. Singular values, which measure norm amplification directly, are the more informative diagnostic.

## Positive semidefinite matrices

A symmetric $A$ is positive semidefinite (PSD, $A\succeq0$) when $x^\top Ax\ge0$ for all $x$, and positive definite (PD, $A\succ0$) when $x^\top Ax>0$ for all $x\neq0$. By the spectral theorem and $x^\top Ax=\sum\lambda_iy_i^2$, a symmetric matrix is PSD if and only if all its eigenvalues are nonnegative, and PD if and only if all are positive.

Three PSD matrices appear everywhere, and each proof is the statement that a square is nonnegative.

A Gram matrix $G=X^\top X$ is PSD because $z^\top X^\top Xz=\Vert Xz\Vert^2\ge0$.

A covariance matrix $\Sigma=\mathbb E[(x-\mu)(x-\mu)^\top]$ is PSD because

```math
z^\top\Sigma z=\mathbb E\big[z^\top(x-\mu)(x-\mu)^\top z\big]=\mathbb E\big[\big((x-\mu)^\top z\big)^2\big]=\mathrm{Var}(z^\top x)\ge0.
```

The middle step uses that $z^\top(x-\mu)$ is a scalar and equals its transpose $(x-\mu)^\top z$, so the product of the two is a square.

The Hessian of a twice-differentiable convex function is PSD at every point, because convexity forces nonnegative curvature in every direction.

A covariance matrix is singular exactly when some linear combination $z^\top x$ has zero variance, that is, the data lie in a lower-dimensional affine subspace. This happens, for example, when there are fewer samples than dimensions, in which case the sample covariance has rank at most $n-1$.

### Pivoted LU: carry the permutation through the solve

Gaussian elimination removes entries below a pivot. Store each multiplier in a lower-triangular matrix $L$ and the transformed matrix in $U$. Without row exchanges this seeks $A=LU$, but a tiny pivot can create enormous multipliers even when the original system is well conditioned. Partial pivoting selects the largest-magnitude available entry in the current column, exchanges its row into the pivot position, and records a permutation $P$ so that $PA=LU$.

For

```math
A=\begin{bmatrix}\epsilon&1\cr1&1\end{bmatrix},\quad
b=\begin{bmatrix}1\cr2\end{bmatrix},\quad\epsilon=10^{-20},
```

the true solution is close to $(1,1)$. Unpivoted elimination uses multiplier $10^{20}$; rounding makes both the second transformed coefficient and right-hand side approximately $-10^{20}$. Back substitution obtains $x_2=1$ and then $x_1=(1-1)/\epsilon=0$, a large error. Swapping rows first avoids that disastrous small pivot. Pivoting limits multipliers, but does not remove conditioning or guarantee a small growth factor on every matrix. The classical worst-case growth bound for partial pivoting is exponential in dimension; practical stability depends on the actual growth and rounding behavior.

The permutation applies to the right-hand side too: solve $Ly=Pb$ and $Ux=y$. When a later pivot swaps rows, the multipliers already stored in the corresponding *earlier columns* of $L$ must also be swapped. Forgetting that step can pass a two-by-two demonstration and fail a larger factorization. Factorization costs about $2n^3/3$ arithmetic operations in the standard dense model; each additional vector right-hand side then costs $O(n^2)$ in triangular substitutions. Explicitly forming the inverse needs substantially more work for a single solve and introduces unnecessary intermediate rounding and storage. Constants depend on the inversion algorithm; the reliable comparison is one factorization reused across right-hand sides.

The teaching routine below assumes a finite real square nonsingular matrix and uses exact-zero pivot rejection. That is not a numerical-rank policy for arbitrary noisy data. A production solver also needs appropriate scaling, condition/error estimates and a documented tolerance policy. A low residual alone is not a forward-error guarantee for an ill-conditioned system.

```python
import numpy as np

def p1_lu(matrix, pivot=True):
    u = np.asarray(matrix, dtype=float).copy()
    if u.ndim != 2 or u.shape[0] != u.shape[1] or np.any(~np.isfinite(u)):
        raise ValueError('finite real square matrix required')
    n = len(u)
    l, permutation = np.eye(n), np.arange(n)
    for k in range(n):
        selected = k+int(np.argmax(np.abs(u[k:, k]))) if pivot else k
        if u[selected, k] == 0:
            raise np.linalg.LinAlgError('zero pivot')
        if selected != k:
            u[[k, selected], :] = u[[selected, k], :]
            l[[k, selected], :k] = l[[selected, k], :k]
            permutation[[k, selected]] = permutation[[selected, k]]
        for i in range(k+1, n):
            l[i, k] = u[i, k]/u[k, k]
            u[i, k:] -= l[i, k]*u[k, k:]
            u[i, k] = 0.
    return permutation, l, u

def p1_lu_solve(permutation, l, u, b):
    b = np.asarray(b, dtype=float)
    n = len(l)
    y, x = np.zeros(n), np.zeros(n)
    for i in range(n):
        y[i] = b[permutation[i]]-l[i, :i]@y[:i]
    for i in range(n-1, -1, -1):
        x[i] = (y[i]-u[i, i+1:]@x[i+1:])/u[i, i]
    return x

p1_pivot_a = np.array([[1e-20, 1.], [1., 1.]])
p1_pivot_b = np.array([1., 2.])
p1_no_pivot = p1_lu_solve(*p1_lu(p1_pivot_a, pivot=False), p1_pivot_b)
p1_with_pivot = p1_lu_solve(*p1_lu(p1_pivot_a), p1_pivot_b)
assert np.linalg.norm(p1_pivot_a@p1_no_pivot-p1_pivot_b) > .9
assert np.allclose(p1_with_pivot, np.linalg.solve(p1_pivot_a, p1_pivot_b))
p1_factor_rng = np.random.default_rng(1011)
for p1_factor_n in [3, 7]:
    for p1_factor_trial in range(15):
        p1_factor_a = p1_factor_rng.normal(size=(p1_factor_n, p1_factor_n))
        p1_factor_b = p1_factor_rng.normal(size=p1_factor_n)
        p1_permutation, p1_l, p1_u = p1_lu(p1_factor_a)
        assert np.allclose(p1_factor_a[p1_permutation], p1_l@p1_u)
        assert np.allclose(p1_lu_solve(p1_permutation, p1_l, p1_u, p1_factor_b),
                           np.linalg.solve(p1_factor_a, p1_factor_b))
print('Tiny-pivot failure and permuted LU factor/solve checks: pass')
```

**Exercise 1.LU1.** A later row pivot changes rows $k$ and $j$, but an implementation swaps only $U$. Why can $PA=LU$ fail? **Solution.** The multipliers already placed in $L[:, :k]$ describe the earlier transformations of those rows. They must follow the row exchange. Swap the previous columns in the two rows of $L$ and update the permutation applied to every right-hand side.

### Reconstruction error and orthogonality test different obligations

A factorization can reconstruct its input accurately while its purported orthogonal factor is far from orthogonal. This matters when using $Q^\top$ as a projection or replacing a least-squares solve by $R^{-1}Q^\top b$. The matrix

```math
A=\begin{bmatrix}1&1&1\cr\epsilon&0&0\cr0&\epsilon&0\cr0&0&\epsilon\end{bmatrix}
```

has nearly parallel columns when $\epsilon$ is small. In the rounded $\epsilon=10^{-8}$ example, classical Gram–Schmidt can produce second and third directions proportional to $(0,-1,1,0)$ and $(0,-1,0,1)$, whose normalized inner product is one half. Modified Gram–Schmidt subtracts the second projection from the *already updated* third column, producing a direction proportional to $(0,-1,-1,2)$ instead. It is much better here, but it can still lose orthogonality as conditioning worsens. Reorthogonalization or a stable Householder implementation may be required.

The code reports both reconstruction and orthogonality errors. It also implements the elementary Cholesky recurrence for a well-scaled SPD fixture: each diagonal is the square root of its Schur-complement pivot, and each lower off-diagonal entry is a corrected dot product divided by an earlier diagonal. A nonpositive pivot raises an error; taking an absolute value would silently factor a different problem. These kernels illustrate algorithms and failure modes, not replacements for mature linear-algebra libraries.

```python
def p1_gram_schmidt(matrix, modified):
    a = np.asarray(matrix, dtype=float)
    q, r = np.zeros_like(a), np.zeros((a.shape[1], a.shape[1]))
    for j in range(a.shape[1]):
        v = a[:, j].copy()
        if modified:
            for i in range(j):
                r[i, j] = q[:, i]@v
                v -= r[i, j]*q[:, i]
        else:
            r[:j, j] = q[:, :j].T@a[:, j]
            v -= q[:, :j]@r[:j, j]
        r[j, j] = np.linalg.norm(v)
        if r[j, j] == 0:
            raise np.linalg.LinAlgError('dependent column')
        q[:, j] = v/r[j, j]
    return q, r

def p1_cholesky(matrix):
    a = np.asarray(matrix, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not np.allclose(a, a.T):
        raise ValueError('symmetric square matrix required')
    l = np.zeros_like(a)
    for i in range(len(a)):
        for j in range(i+1):
            remainder = a[i, j]-l[i, :j]@l[j, :j]
            if i == j:
                if not remainder > 0:
                    raise np.linalg.LinAlgError('nonpositive Cholesky pivot')
                l[i, j] = np.sqrt(remainder)
            else:
                l[i, j] = remainder/l[j, j]
    return l

p1_lauchli = np.vstack((np.ones(3), 1e-8*np.eye(3)))
p1_orthogonality = {}
for p1_qr_label, p1_qr_result in [
    ('classical', p1_gram_schmidt(p1_lauchli, False)),
    ('modified', p1_gram_schmidt(p1_lauchli, True)),
    ('Householder library', np.linalg.qr(p1_lauchli))]:
    p1_qr_q, p1_qr_r = p1_qr_result
    p1_qr_orth = np.linalg.norm(p1_qr_q.T@p1_qr_q-np.eye(3), 2)
    p1_qr_reconstruction = np.linalg.norm(p1_lauchli-p1_qr_q@p1_qr_r)/np.linalg.norm(p1_lauchli)
    p1_orthogonality[p1_qr_label] = p1_qr_orth
    print(p1_qr_label, 'orthogonality error', p1_qr_orth,
          'relative reconstruction error', p1_qr_reconstruction)
assert p1_orthogonality['classical'] > .1
assert p1_orthogonality['modified'] < 1e-6
assert p1_orthogonality['Householder library'] < 1e-12
p1_spd_seed = p1_factor_rng.normal(size=(8, 8))
p1_spd_matrix = p1_spd_seed@p1_spd_seed.T + np.eye(8)
p1_chol = p1_cholesky(p1_spd_matrix)
assert np.allclose(p1_chol@p1_chol.T, p1_spd_matrix)
assert np.allclose(p1_chol, np.linalg.cholesky(p1_spd_matrix))
try:
    p1_cholesky(np.array([[1., 2.], [2., 1.]]))
except np.linalg.LinAlgError:
    pass
else:
    raise AssertionError('indefinite input must not be silently repaired')
```

**Exercise 1.QR1.** A test verifies only $\Vert A-QR\Vert$ and accepts a classical Gram–Schmidt result on nearly dependent columns. What second test is needed? **Solution.** Check $\Vert Q^\top Q-I\Vert$ separately. A good reconstruction with nonorthogonal columns does not justify projection by $Q^\top$ or the numerical behavior expected from a stable QR factorization.


### Cholesky factorization

A real symmetric matrix $A$ is positive definite if $x^\top A x>0$ for every nonzero $x$. Its Cholesky factorization is $A=LL^\top$, where $L$ is lower triangular with strictly positive diagonal. Consider the first row and column of a square matrix of size at least two:

```math
A=\begin{bmatrix}a&b^\top\cr b&C\end{bmatrix},
\qquad
L=\begin{bmatrix}\ell&0\cr v&L_2\end{bmatrix}.
```

Here $a$ and $\ell$ are scalars, and $b$ and $v$ are columns. Multiplying $LL^\top$ gives top-left entry $\ell^2$, lower-left column $\ell v$, and lower-right block $vv^\top+L_2L_2^\top$. Matching blocks in $A$ forces $\ell=\sqrt a$ and $v=b/\sqrt a$, then leaves

```math
L_2L_2^\top=C-\frac{bb^\top}{a}.
```

Why does the same construction still work on the smaller block? Positive definiteness gives $a>0$ by testing the first coordinate vector. For any nonzero column $y$ of matching length, evaluate the quadratic form of $A$ on the vector with top entry $-b^\top y/a$ and lower block $y$. Expanding gives $y^\top(C-bb^\top/a)y>0$. The remaining block is positive definite. The construction repeats until the scalar case. Each step fixes a positive diagonal and the column below it, so the resulting lower triangular factor is unique.

**Quick exercise.** Factor $`A=\begin{bmatrix}4&2\cr2&5\end{bmatrix}`$ and solve $Ax=(2,6)^\top$.

**Solution.** The first diagonal is $2$ and the entry below it is $2/2=1$. The last diagonal is $\sqrt{5-1^2}=2$, so $`L=\begin{bmatrix}2&0\cr1&2\end{bmatrix}`$. Solve $Ly=(2,6)^\top$ from the top row down. The answer is $y=(1,5/2)^\top$. Now solve $L^\top x=y$ from the bottom row up. This gives $x_2=5/4$ and $x_1=(1-5/4)/2=-1/8$. Substitution gives $4(-1/8)+2(5/4)=2$ and $2(-1/8)+5(5/4)=6$.

If you need to solve for many right-hand sides with the same $A$, you can reuse $L$. Cholesky uses about $n^3/3$ floating-point operations for a dense $n\times n$ matrix, while the two triangular solves scale as $O(n^2)$ per right-hand side. The same factor can generate samples with covariance $A$. For $z\sim\mathcal N(0,I)$, the affine map $x=\mu+Lz$ is jointly Gaussian with mean $\mu$ and covariance $\mathbb E[(Lz)(Lz)^\top]=L\mathbb E[zz^\top]L^\top=LL^\top$. If a covariance factors only after adding $\epsilon I$, each eigenvalue and marginal variance has increased by $\epsilon$. This can be a reasonable model adjustment, especially for nearly singular estimates, and the adjustment belongs in the description of the result.

### Schur complements and block inverses

Let $A$ be a symmetric positive-definite block in the symmetric matrix $`M=\begin{bmatrix}A&B\cr B^\top&C\end{bmatrix}`$. The Schur complement of $A$ is $S=C-B^\top A^{-1}B$. To see why it decides positive definiteness of $M$, split a vector into columns $x$ and $y$ and complete the square:

```math
\begin{aligned}
\begin{bmatrix}x\cr y\end{bmatrix}^\top M\begin{bmatrix}x\cr y\end{bmatrix}
&=x^\top A x+2x^\top By+y^\top C y\cr
&=(x+A^{-1}By)^\top A(x+A^{-1}By)+y^\top S y.
\end{aligned}
```

The first term is nonnegative, and if $S$ is positive definite the sum is positive for any nonzero pair $(x,y)$. Conversely, if $M$ is positive definite, choose $x=-A^{-1}By$ and any $y\ne0$ to isolate the second term. It must be positive. This proves $M\succ0$ if and only if $S\succ0$ under $A\succ0$.

The same calculation appears in a block linear solve. If the right-hand side is $(u,v)$, the first block equation gives $x=A^{-1}(u-By)$. Substitute into $B^\top x+Cy=v$ to get $Sy=v-B^\top A^{-1}u$. If $S$ is invertible, solving for $y$ and back-substituting gives the full solution. In particular $S$ is invertible when $M$ is positive definite. Reading off the coefficients of $u$ and $v$ gives the block inverse,

```math
M^{-1}=
\begin{bmatrix}
A^{-1}+A^{-1}BS^{-1}B^\top A^{-1} & -A^{-1}BS^{-1}\cr
-S^{-1}B^\top A^{-1} & S^{-1}
\end{bmatrix}.
```

The formula is a way to reason about how the two blocks interact. To apply it numerically, you can reuse factors of $A$ and $S$ for the solves.

For a centered jointly Gaussian pair $(X,Y)$ whose covariance blocks are $(A,B,C)$, define $E=Y-B^\top A^{-1}X$. Its covariance with $X$ is $\mathrm{Cov}(X,E)=B-AA^{-1}B=0$. Since $(X,E)$ is jointly Gaussian, this makes $X$ and $E$ independent. Expanding $\mathrm{Cov}(E)$ gives $C-B^\top A^{-1}B=S$. Once $X$ is observed, $Y=B^\top A^{-1}X+E$ is a fixed shift of $E$. So the conditional covariance of $Y$ given $X$ is $S$.

### Sherman-Morrison-Woodbury

Suppose $A$ is $n\times n$ and invertible, $U$ is $n\times k$, $V$ is $k\times n$, and $C$ is an invertible $k\times k$ matrix. To solve $(A+UCV)x=b$, introduce $z=CVx$. The equation becomes $Ax=b-Uz$, hence $x=A^{-1}b-A^{-1}Uz$. Substitute that expression in $C^{-1}z=Vx$ to obtain

```math
(C^{-1}+VA^{-1}U)z=VA^{-1}b.
```

If the coefficient on the left is invertible, this equation and the back-substitution give a unique solution for every $b$. Reading off the map from $b$ to $x$ gives

```math
(A+UCV)^{-1}
=A^{-1}-A^{-1}U(C^{-1}+VA^{-1}U)^{-1}VA^{-1}.
```

The useful case is small $k$ with a factorization of $A$ already available. You then solve systems in $A$ and one small system without factoring the whole updated matrix. Taking $U=u$, $V=v^\top$ and $C=[1]$ makes the small system a scalar and gives the Sherman–Morrison formula, provided $1+v^\top A^{-1}u\ne0$. For ridge regression, the related identity $(X^\top X+\lambda I_d)^{-1}X^\top=X^\top(XX^\top+\lambda I_n)^{-1}$ follows by expanding $(X^\top X+\lambda I_d)X^\top=X^\top(XX^\top+\lambda I_n)$, then multiplying by the two inverses. For $\lambda>0$ both inverses exist. When $X$ has many more columns than rows, the right-hand form uses the smaller system.

## The singular value decomposition

The singular value decomposition (SVD) writes a real $m\times n$ matrix as $A=U\Sigma V^\top$. Here $V$ is an $n\times n$ orthogonal matrix of input directions, $U$ is an $m\times m$ orthogonal matrix of output directions, and $\Sigma$ is an $m\times n$ matrix with nonnegative entries $\sigma_i$ on its diagonal and zeros elsewhere. There are $\min(m,n)$ diagonal positions, including any zero singular values. We usually order the nonzero ones from largest to smallest.

To construct the decomposition, start with the symmetric matrix $A^\top A$. It is positive semidefinite because $x^\top A^\top Ax=\Vert Ax\Vert^2\ge0$. By the spectral theorem it has an orthonormal eigenbasis $v_1,\ldots,v_n$ with nonnegative eigenvalues $\lambda_i$. Put the $r$ positive eigenvalues first and let $\sigma_i=\sqrt{\lambda_i}$ for $1\le i\le r$. For each of those directions define $u_i=Av_i/\sigma_i$. They have unit length and are mutually orthogonal:

```math
u_i^\top u_j
=\frac{v_i^\top A^\top A v_j}{\sigma_i\sigma_j}
=\frac{\lambda_j}{\sigma_i\sigma_j}v_i^\top v_j.
```

If $i=j$, the expression is $\lambda_i/\sigma_i^2=1$. If $i\ne j$, the inner product of the eigenvectors is zero. This also shows that $r\le m$, because there are $r$ orthonormal output directions in $\mathbb R^m$. Complete these $u_i$ to an orthonormal basis of $\mathbb R^m$ to form $U$. For any $i>r$, the vector $Av_i$ has squared norm $v_i^\top A^\top Av_i=0$, so $Av_i=0$. No left singular vector needs to be attached to a zero column of $AV$.

Set the first $r$ diagonal entries of $\Sigma$ to $\sigma_i$ and fill the rest with zeros. The $i$-th column of $U\Sigma$ is $\sigma_i u_i$ for $i\le r$ and zero otherwise. These are exactly the columns of $AV$. Hence $AV=U\Sigma$, and multiplying on the right by $V^\top$ gives the decomposition.

**Worked example.** For the $1\times2$ matrix $A=[3\quad4]$, $A^\top A$ has eigenvalues $25$ and $0$. The unit eigenvector for $25$ is $v_1=(3,4)^\top/5$ and the orthogonal direction is $v_2=(-4,3)^\top/5$. Multiplying $A$ by them gives $5$ and $0$. Therefore $U=[1]$ and $\Sigma=[5\quad0]$. The zero column describes an input direction that the map discards even though the output space has only one basis vector.

The construction also shows the relations

```math
A^\top A=V\Sigma^\top\Sigma V^\top,\qquad AA^\top=U\Sigma\Sigma^\top U^\top:
```

right singular vectors are eigenvectors of $A^\top A$, left singular vectors are eigenvectors of $AA^\top$, and the squared singular values are their common nonzero eigenvalues.

**Geometry.** Read $Ax=U\Sigma V^\top x$ from right to left. $V^\top$ rotates (or reflects) the input so the right singular vectors become coordinate axes; $\Sigma$ stretches axis $i$ by $\sigma_i$ and drops or pads dimensions; $U$ rotates the result into output coordinates. The unit ball is mapped to an ellipsoid with semi-axes $\sigma_iu_i$. When $A$ has a nonzero null space, even points on the input sphere can map to the interior of that ellipsoid measured within the image subspace. Every linear map is therefore a rotation, an axis-aligned scaling, and another rotation.

Several facts follow at once. The spectral norm is $\Vert A\Vert_2=\sigma_1$, because $\Vert Ax\Vert=\Vert\Sigma V^\top x\Vert$ and $V^\top x$ is a unit vector whenever $x$ is. The rank is the number of nonzero singular values. The Frobenius norm is $\Vert A\Vert_F^2=\sum_i\sigma_i^2$, because orthogonal factors do not change it. For square invertible $A$, $A^{-1}=V\Sigma^{-1}U^\top$, so $\Vert A^{-1}\Vert_2=1/\sigma_{\min}$.

For symmetric PSD matrices, the SVD and the eigendecomposition coincide. For symmetric matrices with negative eigenvalues, $\sigma_i=|\lambda_i|$. For non-symmetric matrices they differ in general, and the singular values, not the eigenvalues, describe amplification.

### Eckart-Young: best low-rank approximation

Let $A_k=\sum_{i=1}^k\sigma_iu_iv_i^\top=U_k\Sigma_kV_k^\top$ be the truncated SVD.

**Theorem (Eckart-Young-Mirsky).** Among all matrices of rank at most $k$, $A_k$ minimizes both $\Vert A-B\Vert_2$ and $\Vert A-B\Vert_F$, with

```math
\Vert A-A_k\Vert_2=\sigma_{k+1},\qquad \Vert A-A_k\Vert_F^2=\sum_{i>k}\sigma_i^2.
```

*Proof for the spectral norm.* The error $A-A_k=\sum_{i>k}\sigma_iu_iv_i^\top$ has largest singular value $\sigma_{k+1}$. Now let $B$ have rank at most $k$. Its null space has dimension at least $n-k$, and $\mathrm{span}(v_1,\ldots,v_{k+1})$ has dimension $k+1$; two subspaces of $\mathbb R^n$ whose dimensions add to more than $n$ intersect nontrivially, so there is a unit vector $w=\sum_{i\le k+1}c_iv_i$ with $Bw=0$. Then

```math
\Vert A-B\Vert_2^2\ge\Vert(A-B)w\Vert^2=\Vert Aw\Vert^2=\sum_{i\le k+1}\sigma_i^2c_i^2\ge\sigma_{k+1}^2\sum_ic_i^2=\sigma_{k+1}^2.\qquad\square
```

*Proof for the Frobenius norm.* Let $S$ be the column space of a candidate matrix $B$ of rank at most $k$, and let $P_S$ be its orthogonal projector. For each column $a$ of $A$, the corresponding column of $B$ is in $S$. The closest vector in $S$ is $P_Sa$, so summing the squared column errors gives
$\lVert A-B\rVert_F^2\ge\lVert A-P_SA\rVert_F^2$. The orthogonal split of each column gives
$\lVert A-P_SA\rVert_F^2=\lVert A\rVert_F^2-\lVert P_SA\rVert_F^2$.

Now compute the retained term using the right singular vectors $v_i$ as input coordinates. Squared Frobenius norm is unchanged by an orthogonal change of input basis, so $\lVert P_SA\rVert_F^2=\sum_i\lVert P_SAv_i\rVert_2^2=\sum_i\sigma_i^2\lVert P_Su_i\rVert_2^2$, summing only over nonzero singular values. Each projection weight $\lVert P_Su_i\rVert_2^2$ is between zero and one. Over the complete left singular basis the weights sum to $\dim S\le k$, because the sum of squared coordinates of each orthonormal basis vector of $S$ is one. The largest possible retained sum therefore uses the $k$ largest squared singular values. Subtracting from the total leaves at least $\sum_{i>k}\sigma_i^2$, and projecting onto the first $k$ left singular vectors attains this bound. This proves the claimed Frobenius error.

The theorem gives "approximately low rank" a precise meaning: if the singular values decay quickly, few directions carry most of the action. It underlies PCA, latent semantic analysis, matrix completion, and the low-rank compression of Chapter 45. Note what it optimizes: the reconstruction error of the matrix itself, uniformly over all input directions. A network layer cares about its error on actual activations $X$, $\Vert XW-XB\Vert$, which weights input directions by how often they occur. This is why activation-aware compression methods can beat plain weight SVD at equal rank.

**Practice.** A model compresses the weight matrix $A=\mathrm{diag}(3,1)$ to rank one. Find the best approximation in Frobenius norm. Now suppose every input to the layer is $e_2=(0,1)^\top$. Does that same approximation minimize the squared error of the layer on its actual inputs?

**Solution.** The singular values are 3 and 1, so retaining the first direction gives $B=\mathrm{diag}(3,0)$ and Frobenius error 1. But $Be_2=0$ and $Ae_2=e_2$, so the squared output error on each actual input is 1. The alternative rank-one matrix $C=\mathrm{diag}(0,1)$ gives zero error on those inputs, even though its Frobenius error is 3. The two objectives differ because the layer only uses one of the input directions. A representative activation sample is needed before drawing that conclusion about a real layer.

### Randomized SVD

When only the leading $k$ singular directions of a large matrix are needed, a full SVD spends time finding directions we will discard. Randomized SVD draws a Gaussian test matrix $\Omega\in\mathbb R^{n\times(k+p)}$ with a small oversampling $p$ (5 to 10), forms $Y=A\Omega$, which with high probability captures the dominant column space, and orthonormalizes $Y=QR$. It then computes the SVD of the small matrix $B=Q^\top A\in\mathbb R^{(k+p)\times n}$, $B=\tilde U\Sigma V^\top$, and maps the left directions back by multiplying by $Q$. Here we assume $k+p\le\min(m,n)$ for $A\in\mathbb R^{m\times n}$, and retain the largest $k$ singular values and their vectors. Because $Q$ has orthonormal columns, multiplying the small SVD by $Q$ gives an SVD of $QQ^\top A$, the projection of $A$ onto the sampled subspace. This identifies the approximation the algorithm actually computes.

To see why extra passes can help, write $A=U\Sigma V^\top$ and take $Y=(AA^\top)^q A\Omega$, where $q$ is a nonnegative integer. Each application of $AA^\top$ multiplies the coefficient of left singular vector $u_i$ by $\sigma_i^2$. After $q$ such applications, that coefficient is the original random coordinate from $V^\top\Omega$ times $\sigma_i^{2q+1}$. If $\sigma_1=4$ and $\sigma_2=2$, the relative weight of the two directions changes from $4/2=2$ with $q=0$ to $4^3/2^3=8$ with $q=1$, for equal initial random coordinates. Exact ties remain ties. Reorthogonalize during long power iterations in finite precision so rounding does not erase weaker directions that still belong in the requested subspace.

## The pseudoinverse and minimum-norm solutions

For $A=U\Sigma V^\top$, define the Moore-Penrose pseudoinverse

```math
A^+=V\Sigma^+U^\top,
```

where $\Sigma^+$ transposes $\Sigma$ and inverts its nonzero entries, leaving zeros as zeros.

**Theorem.** $x^+=A^+b$ is the least-squares solution of $\min_x\Vert Ax-b\Vert$ with the smallest Euclidean norm. For a consistent underdetermined system, it is the minimum-norm exact solution.

*Proof.* Change variables $y=V^\top x$ and $c=U^\top b$; orthogonal maps preserve norms, so $\Vert Ax-b\Vert^2=\Vert\Sigma y-c\Vert^2=\sum_{i\le r}(\sigma_iy_i-c_i)^2+\sum_{i>r}c_i^2$, with $r$ the rank. The first sum vanishes exactly when $y_i=c_i/\sigma_i$ for $i\le r$; the coordinates $y_i$ for $i>r$ do not affect the residual. The minimum-norm choice sets them to zero, which is $y=\Sigma^+c$, that is, $x=V\Sigma^+U^\top b$. $\square$

**Example.** For the single equation $x_1+x_2=2$, $A=[1\ 1]$, the solutions form the line $x_1+x_2=2$. The closest point to the origin is $(1,1)$. Indeed $A^+=A^\top(AA^\top)^{-1}=\tfrac12(1,1)^\top$ and $A^+b=(1,1)^\top$.

The fitted vector $Ax$ is unique because it is the closest point in the column space to $b$. The parameter vector can be nonunique. If $z$ is in the null space, meaning $Az=0$, then $A(x+z)=Ax$. Conversely, two vectors with the same fit differ by an element of the null space.

Gradient descent on the squared-error objective can select one of these solutions even when the objective gives them all the same value. Use the loss $L(x)=\tfrac12\lVert Ax-b\rVert_2^2$ and step size $\eta>0$. In the right-singular-vector coordinates $y_i=v_i^\top x$, a direction with $\sigma_i>0$ has loss term $\tfrac12(\sigma_i y_i-c_i)^2$, where $c_i=u_i^\top b$. The derivative in that coordinate is $\sigma_i(\sigma_i y_i-c_i)$. A step therefore updates the error from the minimizing coordinate $y_i^\ast=c_i/\sigma_i$ by

```math
y_i^{(t+1)}-y_i^\ast=(1-\eta\sigma_i^2)(y_i^{(t)}-y_i^\ast).
```

For $0< \eta<2/\sigma_1^2$, every factor here has magnitude less than one, so each nonzero-singular-value coordinate converges. Null-space coordinates have zero derivative and keep their starting values. Starting with $x=0$ therefore selects the solution with all null-space coordinates zero, which is the minimum-norm solution. A different initialization can retain a null-space component. If $A=0$, every point minimizes the loss and the update is zero.


## Conditioning and numerical stability

### Condition number and perturbation bound

For invertible $A$, the 2-norm condition number is

```math
\kappa_2(A)=\Vert A\Vert_2\thinspace \Vert A^{-1}\Vert_2=\frac{\sigma_{\max}}{\sigma_{\min}}.
```

**Perturbation bound.** If $Ax=b$ and $A(x+\delta x)=b+\delta b$, then

```math
\frac{\Vert\delta x\Vert}{\Vert x\Vert}\le\kappa(A)\thinspace \frac{\Vert\delta b\Vert}{\Vert b\Vert}.
```

*Proof.* Subtracting gives $A\thinspace \delta x=\delta b$, so $\Vert\delta x\Vert=\Vert A^{-1}\delta b\Vert\le\Vert A^{-1}\Vert\Vert\delta b\Vert$. Also $\Vert b\Vert=\Vert Ax\Vert\le\Vert A\Vert\Vert x\Vert$, so $1/\Vert x\Vert\le\Vert A\Vert/\Vert b\Vert$. Multiplying the two inequalities gives the result. $\square$

Both relative errors require $b\ne0$, which also implies $x\ne0$ for an invertible matrix. The bound is attained when $b$ lies along the left singular vector for the largest singular value and $\delta b$ lies along the left singular vector for the smallest one. Indeed $A^{-1}$ divides their lengths by $\sigma_{\max}$ and $\sigma_{\min}$ respectively, attaining the factor $\sigma_{\max}/\sigma_{\min}$. This is a worst-case sensitivity. A condition number of $10^k$ can amplify a small relative perturbation by $k$ decimal orders. A stable algorithm can limit numerical error introduced by solving, while the sensitivity to perturbations in the data belongs to the problem itself.

**Why the normal equations square the condition number.** Suppose $A$ has full column rank, so its smallest singular value is positive. From the SVD, $A^\top A=V\Sigma^\top\Sigma V^\top$ multiplies the $i$-th right singular direction by $\sigma_i^2$. Both the largest and smallest factors are thus squared, giving $\kappa_2(A^\top A)=\sigma_{\max}^2/\sigma_{\min}^2=\kappa_2(A)^2$. If column rank is deficient, $A^\top A$ is singular and you cannot use it to obtain a unique coefficient vector.

**Near-collinearity example.** Take $`A=\begin{bmatrix}1&1\cr1&1+\epsilon\end{bmatrix}`$. Then $\det A=\epsilon$, and the two columns are almost parallel. For small $\epsilon$, $\sigma_{\max}\approx2$ and $\sigma_{\min}\approx\epsilon/2$ (because $\sigma_{\max}\sigma_{\min}=|\det A|=\epsilon$), so $\kappa\approx4/\epsilon$. With $\epsilon=10^{-8}$, $\kappa\approx4\times10^8$; the normal equations would have condition number about $1.6\times10^{17}$, large enough that rounding at float64 precision can obscure the smallest direction of the normal equations. In regression, collinear features make coefficients unstable while predictions may remain fine, the same "unique prediction, non-unique parameters" phenomenon in quantitative form.

### Numerical rank

Floating-point routines can return small nonzero values for mathematically zero singular values. Numerical rank uses a tolerance to decide which computed directions are distinguishable from numerical noise. One conventional choice is

```math
\mathrm{tol}=\sigma_{\max}\cdot\max(m,n)\cdot\epsilon_{\text{mach}},
```

where $\epsilon_{\text{mach}}$ is the spacing of floating-point numbers near 1 ($2^{-52}\approx2.2\times10^{-16}$ in float64, $2^{-23}\approx1.2\times10^{-7}$ in float32). The formula is a practical threshold, not a statement that every smaller singular value is mathematically zero. For example, a small direction may be resolvable in float64 yet too sensitive for a regression fitted to noisy observations. A numerical tolerance screens out directions that the computation cannot reliably distinguish. A modeling cutoff may deliberately discard larger directions to reduce prediction error on new data.

### Ridge regularization as spectral filtering

Ridge regression solves $\min_x\Vert Ax-b\Vert^2+\lambda\Vert x\Vert^2$ with $\lambda>0$. Setting the gradient $2A^\top(Ax-b)+2\lambda x$ to zero gives $(A^\top A+\lambda I)x=A^\top b$. The matrix $A^\top A+\lambda I$ has eigenvalues $\sigma_i^2+\lambda\ge\lambda>0$, so it is always invertible, even for rank-deficient $A$. Substituting the SVD,

```math
x_\lambda=\sum_i\frac{\sigma_i}{\sigma_i^2+\lambda}\thinspace (u_i^\top b)\thinspace v_i.
```

Compare with the pseudoinverse solution $\sum_{\sigma_i>0}\sigma_i^{-1}(u_i^\top b)v_i$. Ridge multiplies each component by the filter factor $\sigma_i^2/(\sigma_i^2+\lambda)$, which is close to 1 when $\sigma_i^2\gg\lambda$ and close to $0$ when $\sigma_i^2\ll\lambda$. It suppresses exactly the poorly determined directions where noise would be amplified by $1/\sigma_i$. As $\lambda\to0^+$, $x_\lambda\to A^+b$. The condition number of the regularized system is $(\sigma_{\max}^2+\lambda)/(\sigma_{\min}^2+\lambda)$. Chapter 7 interprets ridge statistically as a Gaussian prior and analyzes its bias-variance trade-off.

## Whitening and principal components

Let a centered random vector $x$ have covariance $\Sigma=Q\Lambda Q^\top$ with positive eigenvalues. The transform

```math
z=\Lambda^{-1/2}Q^\top x
```

whitens $x$: $\mathrm{Cov}(z)=\Lambda^{-1/2}Q^\top\Sigma Q\Lambda^{-1/2}=\Lambda^{-1/2}\Lambda\Lambda^{-1/2}=I$. Whitening removes second-order correlation and equalizes variances. It does not make components independent. Zero correlation implies independence for jointly Gaussian variables, but not in general: if $u$ is uniform on $[-1,1]$, then $u$ and $u^2$ are uncorrelated ($\mathbb E[u^3]=0$) yet completely dependent. Independent component analysis (Chapter 10) looks beyond second moments for that reason. Whitening is not unique: any rotation $Rz$ of a whitened vector is still white. In the positive definite case, ZCA whitening maps the scaled coordinates back using $Q$, giving $Q\Lambda^{-1/2}Q^\top x$. It minimizes the expected squared displacement among linear whitenings. To see why, put $R=WQ\Lambda^{1/2}$ for any whitening matrix $W$. Its covariance condition gives $RR^\top=I$, so $R$ is orthogonal. In the expected squared displacement, the two squared-length terms are fixed and the cross term is $-2\mathbb E[x^\top Wx]$. The latter expectation equals $\mathrm{tr}(W\Sigma)=\mathrm{tr}(Q^\top R\Lambda^{1/2})$. Each diagonal entry of the orthogonal matrix $Q^\top R$ is at most one, so this trace is largest when $R=Q$, the choice that gives ZCA.

If $\Sigma$ has zero eigenvalues, the corresponding projections of $x$ have zero variance. As $x$ is centered, those projections are zero with probability one. Keep only the positive-eigenvalue columns $Q_r$ and their eigenvalues in a diagonal matrix $\Lambda_r$. Then $\Lambda_r^{-1/2}Q_r^\top x$ has identity covariance in $r$ dimensions by the same multiplication as above. Full-dimensional identity covariance is impossible with a linear transform: the rank of the transformed covariance cannot exceed that of $\Sigma$.

A different choice is to divide each coordinate by $\sqrt{\lambda_i+\epsilon}$ for $\epsilon>0$. This controls the scale factor for small $\lambda_i$. The original variance along that coordinate is $\lambda_i$, so its new variance is $\lambda_i/(\lambda_i+\epsilon)$. This regularized transform keeps zero-variance directions at zero and attenuates low-variance directions. For example, if the original covariance is diagonal with entries 4 and 0, exact whitening on the supported line divides its coordinate by 2. Using $\epsilon=1$ gives variances $4/5$ and 0 instead.

Principal component analysis (PCA) represents centered data using a small number of coordinates. Let $Q_k$ be a matrix whose $k$ columns are orthonormal directions. For a centered observation $x$, the coordinates are $z=Q_k^\top x$. Mapping those coordinates back into the original space gives $Q_kz=Px$, where $P=Q_kQ_k^\top$ is the orthogonal projector. The error is $x-Px$, perpendicular to $Px$. Thus $\lVert x\rVert_2^2=\lVert Px\rVert_2^2+\lVert x-Px\rVert_2^2$. The total squared length is fixed, so minimizing the average squared reconstruction error is equivalent to maximizing the average retained squared length.

To see which directions achieve that maximum, let $v_i$ be the orthonormal eigenvectors of the covariance matrix $\Sigma$, ordered by eigenvalue $\lambda_1\ge\cdots\ge\lambda_d\ge0$. Since the data are centered, the variance along a unit vector $q$ is $q^\top\Sigma q=\sum_i\lambda_i(v_i^\top q)^2$. Sum this over the columns $q_j$ of $Q_k$. The retained variance is $\sum_i\lambda_i a_i$, with $a_i=\sum_{j=1}^k(v_i^\top q_j)^2$. Each $a_i$ belongs to $[0,1]$ because it is the squared length of the projection of the unit vector $v_i$. Their sum is $k$ because the coordinates of each unit column $q_j$ in the $v_i$ basis have squared lengths summing to one. Any weight assigned below the top $k$ can be moved to unused capacity among the first $k$ without decreasing the sum. Hence the sum is at most $\sum_{i=1}^k\lambda_i$, and choosing the first $k$ eigenvectors attains the bound. Equal eigenvalues at the cutoff can make the optimal subspace nonunique.

## Matrix calculus

### Gradients, Jacobians, and the shape rule

For a scalar function $f:\mathbb R^n\to\mathbb R$, the gradient $\nabla f(x)\in\mathbb R^n$ collects the partial derivatives and has the same shape as $x$. For a vector function $f:\mathbb R^n\to\mathbb R^m$, the Jacobian $J\in\mathbb R^{m\times n}$ has $J_{ij}=\partial f_i/\partial x_j$. For a scalar function of a matrix, $f:\mathbb R^{m\times n}\to\mathbb R$, the gradient $\nabla_Xf$ is an $m\times n$ matrix with entries $\partial f/\partial X_{ij}$. The shape rule, "the gradient of a scalar loss has the shape of the variable", catches most errors.

### The differential method

Memorizing tables of matrix derivatives is fragile because layouts differ between sources. A safer method writes the differential $df$, the first-order change of $f$ when $X$ changes by $dX$, and rearranges it into the form

```math
df=\mathrm{tr}\big(G^\top dX\big)=\sum_{ij}G_{ij}\thinspace dX_{ij},
```

from which $\nabla_Xf=G$. The rules needed are linearity, the product rule $d(XY)=dX\thinspace Y+X\thinspace dY$, the trace's linearity and cyclicity, and the fact that a scalar equals its own trace.

**Linear and quadratic forms.** For $f(x)=a^\top x$, $df=a^\top dx$, so $\nabla f=a$. For $f(x)=x^\top Ax$, $df=dx^\top Ax+x^\top A\thinspace dx$. The first term is a scalar, so it equals its transpose $x^\top A^\top dx$; hence $df=x^\top(A+A^\top)dx$ and

```math
\nabla_x(x^\top Ax)=(A+A^\top)x,
```

which is $2Ax$ when $A$ is symmetric.

**Least squares again.** For $f(x)=\tfrac12\Vert Ax-b\Vert^2$, let $r=Ax-b$. Then $df=r^\top dr=r^\top A\thinspace dx$, so $\nabla f=A^\top r=A^\top(Ax-b)$. No table was needed.

**Trace forms.** For $f(X)=\mathrm{tr}(A^\top X)$, $df=\mathrm{tr}(A^\top dX)$, so $\nabla_Xf=A$. For $f(X)=\tfrac12\Vert X\Vert_F^2=\tfrac12\mathrm{tr}(X^\top X)$, $df=\tfrac12\mathrm{tr}(dX^\top X+X^\top dX)=\mathrm{tr}(X^\top dX)$, so $\nabla_Xf=X$.

**Log determinant.** Let $X$ be an invertible square matrix, let $E$ be a perturbation of the same shape, and use a scalar $t$ to control its size. Factor $X+tE=X(I+tX^{-1}E)$ inside the determinant. To get the first-order term of the second factor, write $H=X^{-1}E$ and expand $\det(I+tH)$ by multilinearity in its columns. Taking the identity column everywhere gives one. Taking exactly one column from $tH$, at column $j$, gives $tH_{jj}$, because all the other columns are coordinate vectors. Taking two or more such columns gives terms with at least two factors of $t$. Thus

```math
\det(I+tH)=1+t\mathrm{tr}(H)+O(t^2).
```

For sufficiently small $t$, this determinant is positive. Taking $\log|\det(X+tE)|$ and differentiating at zero therefore gives the directional derivative $\mathrm{tr}(X^{-1}E)$. Putting this in the gradient form $\mathrm{tr}(G^\top E)$ yields $G=X^{-\top}$. The formula applies to either sign of $\det X$ as long as $X$ is invertible. In one dimension it reduces to the derivative $1/x$ of $\log|x|$ for $x\ne0$.

For the inverse itself, differentiate $(X+tE)(X+tE)^{-1}=I$ at zero. If $B$ denotes the derivative of the inverse, the product rule gives $EX^{-1}+XB=0$. Multiplying on the left by $X^{-1}$ gives $B=-X^{-1}EX^{-1}$. The order of the factors matters because matrices need not commute.

### The linear layer's backward pass

Let $y=Wx$ with $W\in\mathbb R^{m\times n}$, $x\in\mathbb R^n$, and let $\bar y=\partial L/\partial y\in\mathbb R^m$ be the upstream gradient of a scalar loss. Then $dL=\bar y^\top dy=\bar y^\top(dW\thinspace x+W\thinspace dx)$. The second term gives $\bar y^\top W\thinspace dx$, so

```math
\bar x=W^\top\bar y.
```

The first term is a scalar, so $\bar y^\top dW\thinspace x=\mathrm{tr}(\bar y^\top dW\thinspace x)=\mathrm{tr}(x\bar y^\top dW)=\mathrm{tr}\big((\bar yx^\top)^\top dW\big)$, giving

```math
\bar W=\bar yx^\top.
```

The weight gradient is the outer product of the output error and the input, and it has the shape of $W$ ($m\times1$ times $1\times n$). For a batch with rows $X\in\mathbb R^{B\times n}$ and $Y=XW^\top$, the per-example outer products sum: $\bar W=\bar Y^\top X$ and $\bar X=\bar YW$. Chapter 2 derives these from scratch as the core of backpropagation.

### Kronecker products and vectorization

Let $A$ be $m\times n$ and $B$ be $p\times q$. Their Kronecker product $A\otimes B$ is the $mp\times nq$ block matrix whose block in position $(i,j)$ is $A_{ij}B$. For example, $(2,3)\otimes I_2$ is the $2\times4$ matrix with blocks $2I_2$ and $3I_2$. The product describes a linear map on two indices at once.

Use $\mathrm{vec}(X)$ to mean that we stack the columns of $X$ from left to right. For an $n\times p$ matrix $X$, column $j$ of $AXB$ is $\sum_{k=1}^p B_{kj}AX_{:k}$, where $X_{:k}$ means column $k$ of $X$. If we stack those output columns, the block mapping input column $k$ to output column $j$ is $B_{kj}A$. That is exactly block $(j,k)$ of $B^\top\otimes A$, so

```math
\mathrm{vec}(AXB)=(B^\top\otimes A)\mathrm{vec}(X).
```

Here the output vector has length $mq$ and the input vector has length $np$. This form assumes column stacking. If a library flattens in row-major order, the order of the factors changes.

To multiply compatible Kronecker products, block $(i,j)$ of $(A\otimes B)(C\otimes D)$ is $`\sum_k A_{ik}B C_{kj}D=(AC)_{ij}BD`$, because the entries of $A$ and $C$ are scalars. This proves $(A\otimes B)(C\otimes D)=AC\otimes BD$. In particular, if both factors are square and invertible, multiplying by $A^{-1}\otimes B^{-1}$ returns $I\otimes I$, the identity. You can apply the two smaller inverses as solves instead of building the full Kronecker matrix. Some optimization methods use this structure to model curvature with one factor for input coordinates and one for output coordinates.

**Quick exercise.** Let $A=\mathrm{diag}(2,3)$, $B=\mathrm{diag}(5,7)$, and $`X=\begin{bmatrix}1&2\cr3&4\end{bmatrix}`$. What is $\mathrm{vec}(AXB)$?

**Solution.** $A$ scales the two rows by 2 and 3. $B$ scales the two columns by 5 and 7. The result is $`\begin{bmatrix}10&28\cr45&84\end{bmatrix}`$, so column stacking gives $(10,45,28,84)^\top$. $B^\top\otimes A$ has diagonal entries $10,15,14,21$, which multiply the stacked input $(1,3,2,4)^\top$ to give the same answer.

For square factors, if $Aa=\lambda a$ and $Bb=\mu b$ for nonzero vectors $a,b$, the multiplication rule gives $(A\otimes B)(a\otimes b)=\lambda\mu(a\otimes b)$. When $A$ and $B$ have eigenvector bases, the tensor products of those basis vectors form a basis as well, since the Kronecker product of the two change-of-basis matrices is invertible. In that case this gives the entire spectrum, including multiplicities. More generally the eigenvalues with multiplicity follow from triangularizing each factor over the complex numbers. The Kronecker product of the triangular factors is triangular with the pairwise products on its diagonal.

## Invariance, equivariance, and why Transformers need position

"Is an MLP invariant?" is an incomplete question: invariant to what? A function $f$ is invariant to a transformation $T$ when $f(Tx)=f(x)$. It is equivariant when transforming the input transforms the output correspondingly, $f(Tx)=T'f(x)$, often with $T'=T$. A rotation-invariant classifier gives the same label for a rotated image. A convolution is translation-equivariant: shifting the input shifts the feature map.

### The token-wise MLP is permutation-equivariant

Stack token vectors as rows of $X\in\mathbb R^{S\times D}$ and apply the same MLP $f$ to each row, $F(X)=[f(x_1);\ldots;f(x_S)]$. A permutation matrix $P$ reorders the rows. Since $F$ processes rows independently,

```math
F(PX)=PF(X).
```

The token-wise MLP is permutation-equivariant along the token axis, not invariant, because $F(PX)\neq F(X)$ in general. Following it with a symmetric pooling such as a sum, mean, or max gives an invariant function, $g(X)=\tfrac1S\sum_if(x_i)$, with $g(PX)=g(X)$. This is the Deep Sets architecture for functions of sets. A fully connected MLP on the flattened sequence, by contrast, has different weights for different positions and is generally neither invariant nor equivariant.

### Self-attention is permutation-equivariant

Consider self-attention without positional features or a fixed mask. Let $Q=XW_Q$, $K=XW_K$, $V=XW_V$ and $\mathrm{Attn}(X)=\mathrm{softmax}(QK^\top/\sqrt d)V$, replace $X$ by $PX$. Then $Q'=PQ$, $K'=PK$, $V'=PV$, and

```math
Q'K'^\top=PQK^\top P^\top.
```

Row-wise softmax commutes with permuting rows and permuting columns in the same way: $\mathrm{softmax}(PMP^\top)=P\thinspace \mathrm{softmax}(M)P^\top$, because permuting the entries within each row permutes the exponentials and leaves each row's sum unchanged. Therefore

```math
\mathrm{Attn}(PX)=P\thinspace \mathrm{softmax}(QK^\top/\sqrt d)P^\top PV=P\thinspace \mathrm{Attn}(X),
```

using $P^\top P=I$. Self-attention and the token-wise MLP are both permutation-equivariant, and so is any stack of them. Without positional information, "dog bites man" and "man bites dog" contain the same token vectors in different orders, and the network's outputs are the same vectors in correspondingly different orders. Nothing in the architecture represents "first" or "second". Positional information must therefore enter from outside the symmetric architecture: learned absolute embeddings, sinusoidal encodings, relative biases, RoPE, or ALiBi, each studied in Chapter 17. A causal mask also breaks the symmetry, because the mask is not permuted along with the tokens; this is why decoder-only models without positional encodings can still infer some positional information.

```python
import torch, torch.nn as nn
torch.manual_seed(0)
mlp = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 4))
x = torch.randn(5, 4)
perm = torch.tensor([2, 0, 4, 1, 3])
print(torch.allclose(mlp(x[perm]), mlp(x)[perm], atol=1e-6))  # True: equivariant
print(torch.allclose(mlp(x[perm]).mean(0), mlp(x).mean(0), atol=1e-6))  # True: invariant after pooling
```

**The interview answer.** "A standard Transformer MLP applies the same function to every token, so it is equivariant to permutations of the token axis, $F(PX)=PF(X)$. Pooling with a symmetric operator such as a mean makes the result invariant. A fully connected MLP on a flattened sequence has neither property." For positional encodings: "Self-attention without positions satisfies $\mathrm{Attn}(PX)=P\thinspace \mathrm{Attn}(X)$, derived from $Q'K'^\top=PQK^\top P^\top$, so the model cannot distinguish orderings; positional encodings break the symmetry."

## Iterative solves, implicit bias and spectral stability

### Conjugate gradients: solve using an operator, not an inverse

A large system may expose a function returning $Av$ without storing all of $A$. Examples include a Hessian-vector product, a sparse precision matrix and a kernel operator. For a **fixed symmetric positive-definite** $A$, solving $Ax=b$ is equivalent to minimizing $f(x)=x^\top Ax/2-b^\top x$. Its residual is $r=b-Ax=-\nabla f$. Ordinary steepest descent repeatedly chooses the current residual direction. Conjugate gradients (CG) instead makes each new direction $A$-orthogonal to earlier directions: $p_i^\top A p_j=0$ for $i\ne j$. Progress along one such direction does not undo a previous exact line minimization.

Start with $p_0=r_0$ when the initial residual is nonzero. For a direction $p_k$, expanding the objective at a candidate step $\alpha$ gives

```math
f(x_k+\alpha p_k)-f(x_k)
=-\alpha r_k^\top p_k+\tfrac12\alpha^2p_k^\top Ap_k.
```

The quadratic coefficient is positive because $A$ is positive definite and $p_k$ is nonzero. Setting the derivative with respect to $\alpha$ to zero gives the unique minimizing step, $\alpha_k=(r_k^\top p_k)/(p_k^\top A p_k)$. After moving by this step, the new residual is perpendicular to $p_k$. In the next direction $p_{k+1}=r_{k+1}+\beta_kp_k$, that perpendicularity gives $r_{k+1}^\top p_{k+1}=\lVert r_{k+1}\rVert^2$. The same identity holds for the initial pair because $p_0=r_0$. The updates are

```math
x_{k+1}=x_k+\alpha_kp_k,\qquad
r_{k+1}=r_k-\alpha_kAp_k,\qquad
p_{k+1}=r_{k+1}+\beta_kp_k.
```

Imposing $p_{k+1}^\top A p_k=0$ gives $\beta_k=-r_{k+1}^\top Ap_k/(p_k^\top Ap_k)$. To see where residual orthogonality enters, suppose the earlier directions are pairwise $A$-orthogonal and $r_k$ is perpendicular to all directions used before step $k$. The update $r_{k+1}=r_k-\alpha_kAp_k$ stays perpendicular to each earlier $p_i$, since $p_i^\top Ap_k=0$. The line minimization makes it perpendicular to $p_k$ too. Each previous residual $r_i$ lies in the span of $p_i$ and $p_{i-1}$, so $r_{k+1}$ is perpendicular to those residuals. Use $Ap_i=(r_i-r_{i+1})/\alpha_i$ to see that $r_{k+1}^\top Ap_i=0$ for $i< k$. The only direction still needing an $A$-orthogonality correction is $p_k$.

For that correction, substituting $Ap_k=(r_k-r_{k+1})/\alpha_k$ gives $-r_{k+1}^\top Ap_k=\lVert r_{k+1}\rVert^2/\alpha_k$. Since $\alpha_k p_k^\top Ap_k=\lVert r_k\rVert^2$, the coefficient becomes $\beta_k=\lVert r_{k+1}\rVert^2/\lVert r_k\rVert^2$. The argument starts at $p_0=r_0$ and maintains both orthogonality properties at every exact-arithmetic step with a nonzero residual. That is why one product with $A$ and a few vector operations suffice without keeping all prior directions. Dot products require reductions in a distributed implementation; operator-only storage does not remove synchronization cost.

Let $x_\star$ be the solution. The **$A$-norm** is $\lVert v\rVert_A=\sqrt{v^\top A v}$. Substituting $b=Ax_\star$ into the quadratic gives $f(x)-f(x_\star)=\tfrac12\lVert x-x_\star\rVert_A^2$. After $k$ steps, the residual is perpendicular to the directions used, so $f$ cannot decrease to first order along their span. Its positive curvature makes that iterate the unique minimizer on the affine space $x_0$ plus this span. The span equals the **Krylov space** $\mathcal K_k(A,r_0)$, generated by $r_0,Ar_0,\ldots,A^{k-1}r_0$. Indeed the updates show each new direction is a combination of these powers through its step index. Before convergence the directions are independent, since they are nonzero and $A$-orthogonal, so the two spans have the same dimension. Consequently its error can be bounded using polynomials that equal one at zero. A polynomial with roots at every distinct eigenvalue annihilates the initial error, giving termination in at most the number of distinct eigenvalues in exact arithmetic. A Chebyshev-polynomial choice gives the useful worst-case bound

```math
\Vert x_k-x_\ast \Vert_A\le
2\left(\frac{\sqrt\kappa-1}{\sqrt\kappa+1}\right)^k
\Vert x_0-x_\ast \Vert_A,
\qquad\kappa=\lambda_{\max}(A)/\lambda_{\min}(A).
```

This is a bound, not a prediction of iteration count. Eigenvalue clustering can make convergence much faster. For $\kappa=10^4$, the bound needs 726 iterations for relative $A$-norm error at most $10^{-6}$; best fixed-step gradient descent needs about 69,078 under its corresponding worst-case contraction. The distinct-eigenvalue example below terminates in roughly three numerical iterations despite being 90-dimensional. Floating-point loss of conjugacy means the exact finite-termination statement is not an implementation guarantee.

A fixed SPD preconditioner $M$ approximately solves the hard geometry cheaply. Preconditioned CG is equivalent to CG on $M^{-1/2}AM^{-1/2}$, which is symmetric positive definite; $M^{-1}A$ need not be symmetric in the ordinary Euclidean inner product. The recurrences replace $r^\top r$ by $r^\top z$, where $Mz=r$. A diagonal preconditioner is inexpensive, but its effectiveness depends on the matrix. Factorization-based preconditioners cost more to construct and apply. Evaluate total time, memory and synchronization, not only the iteration count. A changing or nonlinear preconditioner requires an algorithm justified for that change.

For Newton-CG, a nonconvex Hessian need not be positive definite. One may use a suitably damped operator or a trust-region truncated-CG method that handles negative curvature. Do not run the SPD recurrence through $p^\top Hp\le0$ as though its denominator were harmless. Recomputing a Hessian-vector product on a different random minibatch at each inner iteration also changes the fixed-operator problem underlying the proof. For least squares, forming normal equations squares the condition number; matrix-free access does not make that conditioning disappear. Use a method appropriate to the system structure, such as a least-squares Krylov method when that is the intended problem.

The code starts at zero, accepts an operator and optional fixed preconditioner, and checks a true residual before reporting convergence. Its returned iteration count counts CG updates, not extra operator calls used for residual checks. It returns the final relative residual when the iteration limit is reached; callers must inspect it rather than assuming every return means success.

```python
import math
import numpy as np

def p1_cg(matvec, b, precondition=None, tolerance=1e-11, max_iterations=None):
    b = np.asarray(b, dtype=float)
    if b.ndim != 1 or np.any(~np.isfinite(b)) or tolerance <= 0:
        raise ValueError('finite real vector and positive tolerance required')
    x = np.zeros_like(b)
    norm_b = np.linalg.norm(b)
    if norm_b == 0:
        return x, 0, 0.
    limit = 2*len(b) if max_iterations is None else max_iterations
    if limit < 1:
        raise ValueError('positive iteration limit required')
    solve_m = (lambda r: r.copy()) if precondition is None else precondition
    r = b.copy()
    z = np.asarray(solve_m(r), dtype=float).copy()
    p = z.copy()
    rz = float(r@z)
    if not rz > 0:
        raise ValueError('preconditioner must be SPD on the residual')
    for iteration in range(1, limit+1):
        ap = np.asarray(matvec(p), dtype=float)
        curvature = float(p@ap)
        if not np.isfinite(curvature) or curvature <= 0:
            raise ValueError('SPD curvature contract violated')
        alpha = rz/curvature
        x += alpha*p
        r -= alpha*ap
        if np.linalg.norm(r) <= tolerance*norm_b:
            true_r = b-np.asarray(matvec(x))
            relative = np.linalg.norm(true_r)/norm_b
            if relative <= tolerance:
                return x, iteration, relative
            # Recursive residual drifted: restart from the actual residual.
            r = true_r
            z = np.asarray(solve_m(r), dtype=float).copy()
            rz = float(r@z)
            if not rz > 0:
                raise ValueError('preconditioner lost positive definiteness')
            p = z.copy()
            continue
        z = np.asarray(solve_m(r), dtype=float).copy()
        next_rz = float(r@z)
        if not next_rz > 0:
            raise ValueError('preconditioner lost positive definiteness')
        p = z+(next_rz/rz)*p
        rz = next_rz
    return x, limit, np.linalg.norm(b-np.asarray(matvec(x)))/norm_b

p1_iter_rng = np.random.default_rng(1007)
p1_iter_q = np.linalg.qr(p1_iter_rng.normal(size=(90, 90)))[0]
p1_iter_a = (p1_iter_q*np.repeat([1., 4., 9.], 30))@p1_iter_q.T
p1_iter_b = p1_iter_rng.normal(size=90)
p1_iter_x, p1_iter_count, p1_iter_residual = p1_cg(lambda v: p1_iter_a@v, p1_iter_b)
assert p1_iter_count <= 4 and p1_iter_residual < 1e-11
assert np.allclose(p1_iter_x, np.linalg.solve(p1_iter_a, p1_iter_b))
p1_diag = np.geomspace(.1, 1000., 80)
p1_pre_x, p1_pre_count, p1_pre_residual = p1_cg(
    lambda v: p1_diag*v, np.ones(80), precondition=lambda r: r/p1_diag)
assert p1_pre_count == 1 and p1_pre_residual < 1e-11
assert p1_cg(lambda v: v, np.zeros(3))[1] == 0
try:
    p1_cg(lambda v: np.array([v[0], -v[1]]), np.array([0., 1.]))
except ValueError:
    pass
else:
    raise AssertionError('negative curvature must not be accepted as SPD')
p1_kappa = 10000.
p1_cg_bound = math.ceil(math.log(2e6)/math.log((math.sqrt(p1_kappa)+1)/(math.sqrt(p1_kappa)-1)))
p1_gd_bound = math.ceil(math.log(1e-6)/math.log((p1_kappa-1)/(p1_kappa+1)))
print('CG updates', p1_iter_count, 'true relative residual', p1_iter_residual,
      'worst-case iteration bounds', p1_cg_bound, p1_gd_bound)
```

**Exercise 1.CG1.** A million-dimensional SPD operator has only five distinct eigenvalues. Does dimension alone require a million exact CG iterations? **Solution.** No. Its minimal polynomial on the initial residual has degree at most five, so exact CG terminates within five updates. Floating-point arithmetic, imperfect operator products and stopping criteria can change the observed count. Storage and operator cost still depend on dimension.

### Lanczos, MINRES and GMRES: choose the geometry of the solve

CG's short recurrence is a consequence of symmetry and positive definiteness, not a universal template for every operator. Lanczos builds an orthonormal basis for a symmetric operator's Krylov space. Starting with unit $q_1$ and $\beta_0q_0=0$, compute

```math
w=Aq_j-\beta_{j-1}q_{j-1},\qquad
\alpha_j=q_j^\top w,\qquad
w\leftarrow w-\alpha_jq_j,\qquad
\beta_j=\Vert w\Vert,\quad q_{j+1}=w/\beta_j.
```

In exact arithmetic, symmetry makes this three-term process orthogonal to the earlier basis. If $Q_k$ collects its first $k$ vectors and $T_k$ is tridiagonal with diagonal $\alpha_j$ and adjacent entries $\beta_j$, then

```math
AQ_k=Q_kT_k+\beta_kq_{k+1}e_k^\top.
```

An eigenpair $T_kz=\theta z$ gives a Ritz approximation $u=Q_kz$. Its residual norm is $\Vert Au-\theta u\Vert=\beta_k|e_k^\top z|$. This connects a cheap small eigenproblem to a checkable residual in the large space. Ritz values can estimate extreme Hessian eigenvalues without storing the Hessian. They are approximations, not a proof that unseen spectral directions are harmless.

Finite precision can destroy Lanczos orthogonality and create repeated apparent eigenvalues. The prototype below explicitly reorthogonalizes against the retained basis and compares the small-problem residual formula with a true operator residual. That costs additional storage and dot products. Production methods choose among full, selective and partial reorthogonalization according to accuracy and resources. Storing only three active vectors is enough for the recurrence, but recovering arbitrary approximate eigenvectors may require storing the basis or repeating work.

For a symmetric **indefinite** system, MINRES uses the Lanczos relation to minimize residual norm over the growing Krylov space; it does not require CG's positive curvature. A singular or inconsistent system needs particular care about the target solution and attainability of zero residual. Standard preconditioning for MINRES must preserve the appropriate symmetry and positive-definite preconditioner geometry. Calling a nonsymmetric left-preconditioned operator “symmetric enough” does not retain its theorem.

For a general nonsymmetric operator, Arnoldi orthogonalizes $Aq_j$ against all prior basis vectors, producing an upper-Hessenberg matrix $\overline H_k$ with $AQ_k=Q_{k+1}\overline H_k$. With $r_0=b-Ax_0=\beta q_1$, GMRES chooses $x_k=x_0+Q_ky$ by solving the small least-squares problem

```math
\min_y\Vert\beta e_1-\overline H_ky\Vert_2.
```

The exact residual cannot increase as the unrestarted search spaces grow. Storing and orthogonalizing that basis costs memory and communication; GMRES restarted every $m$ steps bounds these costs but discards useful search information. Restarted GMRES can stagnate. Eigenvalues alone need not predict behavior for a nonnormal matrix, connecting this issue to the transient-growth example earlier in the chapter.

A striking two-dimensional example is $`A=\begin{bmatrix}0&1\cr1&0\end{bmatrix}`$ and $b=(1,0)$. At zero initialization, the first Krylov direction is $b$, but $Ab$ is orthogonal to $b$. The best one-dimensional residual fit has coefficient zero, so a one-step restarted method returns to the same state forever. Two unrestarted steps span the solution and solve exactly. This operator is symmetric indefinite: MINRES is a natural structured choice, full GMRES also works, and SPD-CG has no valid positive-curvature argument.

```python
import numpy as np

def p1_lanczos(matvec, start, steps):
    q = np.asarray(start, dtype=float).copy()
    if q.ndim != 1 or np.any(~np.isfinite(q)) or np.linalg.norm(q) == 0 or steps < 1:
        raise ValueError('nonzero finite start vector and positive step count required')
    q /= np.linalg.norm(q)
    basis, diagonal, off_diagonal = [], [], []
    previous = np.zeros_like(q)
    previous_beta = 0.
    for j in range(min(steps, len(q))):
        basis.append(q.copy())
        aq = np.asarray(matvec(q))
        w = aq-previous_beta*previous
        alpha = float(q@w)
        w -= alpha*q
        # Full reorthogonalization makes the numerical basis inspectable.
        for vector in basis:
            w -= vector*(vector@w)
        beta = np.linalg.norm(w)
        diagonal.append(alpha)
        if beta <= 1e-13*max(1., np.linalg.norm(aq)) or j+1 == min(steps, len(q)):
            break
        off_diagonal.append(beta)
        previous, q, previous_beta = q, w/beta, beta
    small = np.diag(diagonal)
    for j, beta in enumerate(off_diagonal):
        small[j, j+1] = small[j+1, j] = beta
    return np.column_stack(basis), small, w

p1_lanczos_q = np.linalg.qr(p1_iter_rng.normal(size=(12, 12)))[0]
p1_lanczos_a = (p1_lanczos_q*np.linspace(-2., 5., 12))@p1_lanczos_q.T
p1_basis, p1_small, p1_tail = p1_lanczos(
    lambda v: p1_lanczos_a@v, p1_iter_rng.normal(size=12), 4)
assert np.allclose(p1_basis.T@p1_basis, np.eye(4), atol=1e-12)
assert np.allclose(p1_basis.T@p1_lanczos_a@p1_basis, p1_small, atol=1e-12)
p1_ritz_values, p1_ritz_vectors = np.linalg.eigh(p1_small)
for p1_ritz_index in range(len(p1_ritz_values)):
    p1_ritz_u = p1_basis@p1_ritz_vectors[:, p1_ritz_index]
    p1_true_ritz_residual = np.linalg.norm(p1_lanczos_a@p1_ritz_u-
                                           p1_ritz_values[p1_ritz_index]*p1_ritz_u)
    p1_small_ritz_residual = np.linalg.norm(p1_tail)*abs(p1_ritz_vectors[-1, p1_ritz_index])
    assert np.isclose(p1_true_ritz_residual, p1_small_ritz_residual, atol=1e-12)

def p1_gmres_from_zero(matvec, b, steps):
    b = np.asarray(b, dtype=float)
    beta = np.linalg.norm(b)
    if beta == 0:
        return np.zeros_like(b)
    count = min(steps, len(b))
    q = np.zeros((len(b), count+1))
    h = np.zeros((count+1, count))
    q[:, 0] = b/beta
    used = 0
    for j in range(count):
        w = np.asarray(matvec(q[:, j]), dtype=float).copy()
        for i in range(j+1):
            h[i, j] = q[:, i]@w
            w -= h[i, j]*q[:, i]
        h[j+1, j] = np.linalg.norm(w)
        used = j+1
        if h[j+1, j] <= 1e-13:
            break
        q[:, j+1] = w/h[j+1, j]
    rhs = np.zeros(used+1)
    rhs[0] = beta
    y = np.linalg.lstsq(h[:used+1, :used], rhs, rcond=None)[0]
    return q[:, :used]@y

p1_swap = np.array([[0., 1.], [1., 0.]])
p1_swap_b = np.array([1., 0.])
p1_one_step = p1_gmres_from_zero(lambda v: p1_swap@v, p1_swap_b, 1)
p1_two_steps = p1_gmres_from_zero(lambda v: p1_swap@v, p1_swap_b, 2)
assert np.allclose(p1_one_step, 0.)
assert np.allclose(p1_swap@p1_two_steps, p1_swap_b)
print('Lanczos Ritz residuals and a restarted-GMRES stagnation example: pass')
```

The prototypes assume finite, well-scaled inputs and the operator contracts stated in the text. Relative breakdown criteria, scaled norms, reorthogonalization and reliable residual checks require more care for production use. Returning from a fixed-step least-squares calculation is not the same as meeting a desired solve tolerance; compute the true residual and assess conditioning. The purpose here is to make the geometry and a failure mode executable.

**Exercise 1.KR1.** A Ritz eigenpair has a small residual. Does it prove that it approximates the largest eigenvalue? **Solution.** No. It shows approximate invariance at that value. Identifying an extreme eigenvalue also requires evidence about the explored spectrum or an appropriate extremal bound. A starting vector orthogonal to an invariant eigenspace can miss it entirely in exact arithmetic.

**Exercise 1.KR2.** Why does restarting the swap-matrix example after one step fail, although the full system is invertible? **Solution.** The best first-step correction is zero, leaving the residual unchanged. Restarting recreates the same one-dimensional search space. Two retained directions solve the problem. Invertibility is not a convergence guarantee for every restarted algorithm.


### Initialization and early stopping choose a spectral solution

For $L(x)=\Vert Ax-b\Vert^2/2$, a gradient update changes $x$ by a vector in the row space of $A$. Its component in the null space is therefore unchanged. With a stable step size and convergence on the nonzero singular directions,

```math
x_\infty=A^+b+(I-A^+A)x_0.
```

The limit is the least-squares minimizer closest to the initialization, not always the minimum-norm minimizer. Zero initialization, or an initialization already in the row space, removes the null-space term. A random initialization generally does not. This distinction matters when using minimum-norm linear models as an analogy for neural-network implicit bias.

From zero, SVD coordinates give

```math
x_t=\sum_{\sigma_i>0}
\big[1-(1-\eta\sigma_i^2)^t\big]
\frac{u_i^\top b}{\sigma_i}v_i.
```

For $0< \eta\le1/\sigma_{\max}^2$, these filters grow from zero to one without oscillation. Directions with small singular values are learned slowly. Stopping early suppresses the directions that would amplify observation noise most strongly. Ridge instead uses filter $\sigma_i^2/(\sigma_i^2+\lambda)$. In the small $\eta t\sigma_i^2$ regime, the gradient filter is approximately $\eta t\sigma_i^2$, matching ridge's small-direction behavior when $\lambda\approx1/(\eta t)$. The entire filters are different; early stopping is not exactly a single ridge penalty at every spectral scale.

For $\eta=.5$, $t=20$ and $\lambda=.1$, a squared singular value .01 gets gradient filter about .0954 and ridge filter .0909. A squared singular value one gets gradient filter almost one, versus ridge's .9091. The approximation is useful for interpreting regularization, not for claiming identical estimators or universally equivalent tuning parameters.

```python
p1_gd_a = p1_iter_rng.normal(size=(5, 12))
p1_gd_b = p1_iter_rng.normal(size=5)
p1_gd_start = p1_iter_rng.normal(size=12)
p1_gd_inverse = np.linalg.pinv(p1_gd_a)
p1_gd_target = p1_gd_inverse@p1_gd_b + (np.eye(12)-p1_gd_inverse@p1_gd_a)@p1_gd_start
p1_gd_x = p1_gd_start.copy()
p1_gd_eta = 1/np.linalg.norm(p1_gd_a, 2)**2
for p1_gd_step in range(10000):
    p1_gd_x -= p1_gd_eta*p1_gd_a.T@(p1_gd_a@p1_gd_x-p1_gd_b)
assert np.allclose(p1_gd_x, p1_gd_target, atol=1e-10)
p1_null = np.eye(12)-p1_gd_inverse@p1_gd_a
assert np.allclose(p1_null@p1_gd_x, p1_null@p1_gd_start, atol=1e-10)
for p1_sigma_squared in [.01, 1.]:
    print('Squared singular value', p1_sigma_squared,
          'early filter', 1-(1-.5*p1_sigma_squared)**20,
          'ridge filter', p1_sigma_squared/(p1_sigma_squared+.1))
```

**Exercise 1.IB1.** An underdetermined problem has a nonzero null-space initialization component. Can additional noiseless training remove it under ordinary gradient descent on squared error? **Solution.** No: the gradient lies in the row space. The null-space component persists unless the algorithm or objective changes, for example through an explicit norm penalty. Prediction agreement on the training rows does not identify the parameter vector.

### Perturbed eigenvalues can be stable while eigenvectors rotate

For symmetric $A$ and perturbation $E$, every unit Rayleigh quotient changes by at most $\epsilon=\Vert E\Vert_2$. Applying the min–max characterization on both sides gives Weyl's bound $|\lambda_i(A+E)-\lambda_i(A)|\le\epsilon$ for consistently ordered eigenvalues. An analogous singular-value bound is $|\sigma_i(A+E)-\sigma_i(A)|\le\Vert E\Vert_2$. This supports a scale-aware numerical-rank tolerance: tiny computed singular values can be indistinguishable from perturbation or rounding at the matrix's scale.

Eigenvectors need a separation assumption. Suppose $\lambda_1>\lambda_2$ with gap $\delta$, and $\epsilon< \delta/2$. Let $\widetilde u_1$ be a unit top eigenvector of $A+E$ and choose its sign relative to $u_1$. Expanding in the eigenbasis of $A$ gives, for $j\ge2$,

```math
(\lambda_j-\widetilde\lambda_1)
\langle u_j,\widetilde u_1\rangle
=-\langle u_j,E\widetilde u_1\rangle.
```

Weyl gives $\widetilde\lambda_1-\lambda_j\ge\delta-\epsilon$. Summing squared off-axis components therefore yields the explicit bound

```math
\sin\theta\le\frac{\epsilon}{\delta-\epsilon}\le\frac{2\epsilon}{\delta}.
```

This is a simple eigenvector form of the Davis–Kahan separation argument, with its constants and conditions visible. A statement “error equals perturbation divided by gap” is only a scale heuristic unless a specific theorem and separation are supplied.

For $A=\mathrm{diag}(1+\delta,1)$ and off-diagonal perturbation $E_{12}=E_{21}=\epsilon$, the top eigenvector rotates by $\theta=\tfrac12\arctan(2\epsilon/\delta)$. With $\delta=10^{-3}$ and $\epsilon=10^{-4}$, the angle is about .099 radians and the small-gap bound is informative. With $\delta=10^{-6}$, the angle approaches 45 degrees and that bound's small-perturbation condition no longer holds. Small eigenvalue changes do not establish stable individual PCA directions.

A cluster's *subspace* can remain stable even when its internal basis rotates. In $\mathrm{diag}(2+\delta,2,0)$, a perturbation confined to the first two coordinates rotates their individual eigenvectors but leaves their two-dimensional span unchanged. General invariant-subspace bounds depend on separation from the rest of the spectrum, not on requiring large gaps inside the retained cluster. Compare projectors or principal angles when a basis is not identifiable; a sign flip or a rotation within a repeated eigenspace need not indicate a changed representation.

```python
for p1_delta in [1e-3, 1e-6]:
    p1_epsilon = 1e-4
    p1_spectral_a = np.diag([1+p1_delta, 1.])
    p1_spectral_e = np.array([[0., p1_epsilon], [p1_epsilon, 0.]])
    p1_old_values, p1_old_vectors = np.linalg.eigh(p1_spectral_a)
    p1_new_values, p1_new_vectors = np.linalg.eigh(p1_spectral_a+p1_spectral_e)
    p1_cosine = abs(p1_old_vectors[:, -1]@p1_new_vectors[:, -1])
    p1_angle = math.acos(np.clip(p1_cosine, -1, 1))
    assert np.max(np.abs(p1_new_values-p1_old_values)) <= p1_epsilon+1e-14
    assert math.isclose(p1_angle, .5*math.atan(2*p1_epsilon/p1_delta), rel_tol=1e-8)
    if p1_epsilon < p1_delta/2:
        assert math.sin(p1_angle) <= p1_epsilon/(p1_delta-p1_epsilon)
    print('Spectral gap', p1_delta, 'eigenvector angle', p1_angle)
p1_cluster = np.diag([2+1e-6, 2., 0.])
p1_cluster[0, 1] = p1_cluster[1, 0] = 1e-4
p1_cluster_vectors = np.linalg.eigh(p1_cluster)[1][:, -2:]
assert np.allclose(p1_cluster_vectors@p1_cluster_vectors.T, np.diag([1., 1., 0.]))
```

**Exercise 1.SP1.** Two leading eigenvalues nearly coincide, but the gap from both to all omitted eigenvalues is large. Which object should a stability analysis emphasize? **Solution.** The retained two-dimensional subspace and its projector. Individual basis vectors can rotate substantially inside it while the representation span remains stable. The external gap controls subspace separation; an internal gap controls identifiability of individual directions.

### A random matrix is not automatically a compressible layer

Low-rank compression benefits from concentrated singular energy, not merely from a large parameter count. A dense isotropic random matrix typically spreads energy across many directions. The following modest CPU example compares best rank-eight approximation of such a matrix with a constructed rank-six matrix plus small noise. It reports the observed errors rather than importing a large-random-matrix asymptotic number as an exact finite-size prediction.

```python
p1_compression_n = 128
p1_random_matrix = p1_iter_rng.normal(size=(p1_compression_n, p1_compression_n))
p1_compression_u = np.linalg.qr(p1_iter_rng.normal(size=(128, 6)))[0]
p1_compression_v = np.linalg.qr(p1_iter_rng.normal(size=(128, 6)))[0]
p1_structured_matrix = (p1_compression_u*np.array([12., 9., 6., 4., 2., 1.]))@p1_compression_v.T
p1_structured_matrix += .001*p1_iter_rng.normal(size=(128, 128))
def p1_best_rank_error(matrix, rank):
    singular = np.linalg.svd(matrix, compute_uv=False)
    return np.sqrt(np.sum(singular[rank:]**2)/np.sum(singular**2))
p1_random_error = p1_best_rank_error(p1_random_matrix, 8)
p1_structured_error = p1_best_rank_error(p1_structured_matrix, 8)
assert p1_random_error > .7 and p1_structured_error < .02
print('Best rank-eight relative Frobenius errors: isotropic', p1_random_error,
      'constructed low rank plus noise', p1_structured_error)
```

This does not establish that every trained weight matrix is low rank, or that a small Frobenius error preserves task quality. Activation-weighted output error and downstream sensitivity can favor different approximations. Examine the intended error measure and data distribution before promising compression quality.


## Spectral theory beyond the first theorems

The sections above prove the spectral theorem, the SVD, Eckart–Young and a first perturbation bound. An expert interview continues from there: what the min–max characterisation implies for every eigenvalue and for the subspace methods of the previous section, and how the orthogonal factor that optimisers such as Muon use is defined and computed. This section develops those results with their assumptions, and each subsection ends with a laboratory that measures the claim. Two further topics of the same kind, the random-matrix laws that say what the spectrum of pure noise looks like (Marčenko–Pastur, the semicircle and the spiked-covariance transition) and randomised sketching with its guarantees (Johnson–Lindenstrauss, the randomised range finder, sketched least squares and trace estimation), are developed in Chapter 10, next to principal component analysis and random projections, which are their main users; so are tensor decompositions, next to the latent-variable models they identify.

### Courant–Fischer and Cauchy interlacing

Let $A\in\mathbb R^{n\times n}$ be symmetric with eigenvalues $\lambda_1\ge\cdots\ge\lambda_n$ and orthonormal eigenvectors $q_1,\ldots,q_n$, and let $R(x)=x^\top Ax/x^\top x$ be its Rayleigh quotient.

**Theorem (Courant–Fischer).** For each $k$,

```math
\lambda_k=\max_{\dim S=k}\ \min_{0\ne x\in S}R(x)=\min_{\dim T=n-k+1}\ \max_{0\ne x\in T}R(x),
```

where $S$ and $T$ range over subspaces of $\mathbb R^n$ of the stated dimensions.

*Proof.* Take $S_k=\mathrm{span}(q_1,\ldots,q_k)$. A vector in $S_k$ has coordinates only on the first $k$ eigenvectors, so $R(x)$ is a weighted average of $\lambda_1,\ldots,\lambda_k$ and is at least $\lambda_k$. Hence the max–min is at least $\lambda_k$. Conversely, let $S$ be any $k$-dimensional subspace and let $T_k=\mathrm{span}(q_k,\ldots,q_n)$, of dimension $n-k+1$. Since $k+(n-k+1)>n$, the two subspaces share a nonzero vector $x$. Because $x\in T_k$, $R(x)$ is a weighted average of $\lambda_k,\ldots,\lambda_n$ and is at most $\lambda_k$, so $\min_{x\in S}R(x)\le\lambda_k$ for every such $S$. The two inequalities give the first equality. For the second, the particular subspace $T_k$ has maximum Rayleigh quotient $\lambda_k$. Every subspace $T$ of dimension $n-k+1$ intersects $S_k$ in at least one nonzero vector, on which the Rayleigh quotient is at least $\lambda_k$. Thus every such $T$ has maximum at least $\lambda_k$, and $T_k$ attains the minimum of those maxima. $\square$

The Rayleigh-quotient bound of the earlier section is the case $k=1$. Weyl's inequality, used in the perturbation section, follows by applying the theorem to $A$ and $A+E$ on the same subspace, since $|R_{A+E}(x)-R_A(x)|\le\Vert E\Vert_2$. A second consequence is used constantly without being named.

**Corollary (Cauchy interlacing).** Let $Q\in\mathbb R^{n\times m}$ have orthonormal columns and $B=Q^\top AQ$, with eigenvalues $\mu_1\ge\cdots\ge\mu_m$. Then

```math
\lambda_k\ge\mu_k\ge\lambda_{k+n-m},\qquad k=1,\ldots,m.
```

*Proof.* Subspaces of $\mathbb R^m$ correspond, through $y\mapsto Qy$, to subspaces of the range of $Q$, and the Rayleigh quotient of $B$ at $y$ equals that of $A$ at $Qy$. The max–min for $\mu_k$ is therefore a max–min of $R_A$ over $k$-dimensional subspaces of a restricted family, so it cannot exceed $\lambda_k$. The min–max form gives the lower bound in the same way: $\mu_k$ is a min over $(m-k+1)$-dimensional subspaces inside $\mathrm{range}(Q)$, and every such subspace has dimension $n-(k+n-m)+1$, so the minimum over that smaller family is at least $\lambda_{k+n-m}$. $\square$

With $m=n-1$ and $Q$ selecting coordinates, $B$ is a principal submatrix and the eigenvalues of the two matrices alternate. Three readings matter in practice. Lanczos and other Rayleigh–Ritz methods (the Krylov section above) compute the eigenvalues of $Q_k^\top AQ_k$, so their largest Ritz value is a lower bound on $\lambda_{\max}$ in exact arithmetic. As the subspaces grow by inclusion, the bound cannot decrease, because every old unit direction is still available. A starting vector with no component in the top eigenspace can miss it throughout the run. Dropping features from a covariance matrix can only lower each ordered variance, so the variance explained by the top principal component of a feature subset never exceeds that of the full set. And restricting a quadratic model to a subspace, as a trust-region or Krylov solver does, can only shrink the range of curvatures it sees.

For singular subspaces the analogue of the Davis–Kahan bound derived earlier is **Wedin's theorem** (see [Wedin’s singular-subspace perturbation paper](https://doi.org/10.1007/BF01932678)). If $\tilde A=A+E$ and $\delta=\sigma_k(\tilde A)-\sigma_{k+1}(A)>0$, then the principal angles between the top $k$ left (or right) singular subspaces of $A$ and $\tilde A$ satisfy $\Vert\sin\Theta\Vert_2\le\max(\Vert E\tilde V_k\Vert_2,\Vert E^\top\tilde U_k\Vert_2)/\delta\le\Vert E\Vert_2/\delta$. It is stated here without proof. The structure is the same as for eigenvectors: a perturbation of size $\Vert E\Vert$ can rotate a singular subspace by an angle of order $\Vert E\Vert/\delta$, so singular vectors separated from the rest of the spectrum by a small gap are not individually stable.

```python
import numpy as np, math

# Courant-Fischer consequence: Cauchy interlacing for a principal submatrix.
def la_interlacing(seed=101):
    g = np.random.default_rng(seed)
    B = g.standard_normal((8, 8)); A = (B + B.T) / 2
    lam = np.linalg.eigvalsh(A)[::-1]          # descending
    mu = np.linalg.eigvalsh(A[:7, :7])[::-1]
    ok = all(lam[i] >= mu[i] >= lam[i + 1] for i in range(7))
    print('interlacing holds:', ok, ' smallest slack:',
          round(min(min(lam[i] - mu[i], mu[i] - lam[i + 1]) for i in range(7)), 4))
la_interlacing()
```

The check prints `interlacing holds: True` with a smallest slack of 0.0112 for this seed: the seven eigenvalues of the leading $7\times7$ block of a random symmetric $8\times8$ matrix sit in the seven gaps between the eight eigenvalues of the full matrix.

### The polar decomposition and Newton–Schulz orthogonalisation

Every $A\in\mathbb R^{m\times n}$ with $m\ge n$ factors as $A=U_pH$, where $U_p=UV^\top$ has orthonormal columns and $H=V\Sigma V^\top$ is symmetric positive semidefinite, read off the thin SVD $A=U\Sigma V^\top$. This is the matrix analogue of writing a complex number as a phase times a modulus.

**Theorem (nearest orthonormal matrix).** $U_p$ minimises $\Vert A-Q\Vert_F$ over all $Q\in\mathbb R^{m\times n}$ with $Q^\top Q=I$, and the minimum is $(\sum_i(\sigma_i-1)^2)^{1/2}$.

*Proof.* Expand $\Vert A-Q\Vert_F^2=\Vert A\Vert_F^2+n-2\thinspace\mathrm{tr}(Q^\top A)$, so it suffices to maximise $\mathrm{tr}(Q^\top A)=\mathrm{tr}(Q^\top U\Sigma V^\top)=\mathrm{tr}(V^\top Q^\top U\Sigma)=\sum_i\sigma_iM_{ii}$ with $M=V^\top Q^\top U$. Each diagonal entry of $M$ is an inner product of two unit vectors ($M_{ii}=(Qv_i)^\top u_i$ with $\Vert Qv_i\Vert=1$), so $M_{ii}\le1$ and $\mathrm{tr}(Q^\top A)\le\sum_i\sigma_i$, with equality when $Qv_i=u_i$ for all $i$, that is, $Q=UV^\top$. Substituting gives the minimum. $\square$

To align two collections of vectors, let $B\in\mathbb R^{n\times r}$ and $C\in\mathbb R^{m\times r}$ have corresponding vectors in their $r$ columns, with $m\ge n$. Seek a norm-preserving map $Q$ by minimizing $\Vert QB-C\Vert_F$. The squared norm of $QB$ equals that of $B$ because $Q^\top Q=I$. Expanding the square leaves $-2\mathrm{tr}(Q^\top CB^\top)$ as the only term involving $Q$. The trace argument above, now applied to $CB^\top$, gives its polar factor as a solution. If $CB^\top$ is rank deficient, the fit does not select a unique orthonormal extension on its null space. In optimisation the polar factor of a gradient matrix $G$ is the steepest-descent direction under the spectral norm (Chapter 5), which is the update of Muon.

**Newton–Schulz iteration.** Computing an SVD at every training step is too slow on accelerators, so the polar factor is approximated with matrix multiplications only. Assume first that $A$ has full column rank. Normalize $X_0=A/\Vert A\Vert_F$. Because $\Vert A\Vert_F^2$ is the sum of the squared singular values and every column direction has a positive singular value, the normalized values lie in $(0,1]$. Iterate

```math
X_{k+1}=\tfrac12X_k\big(3I-X_k^\top X_k\big).
```

If $X_k=U\mathrm{diag}(s)V^\top$, then $X_k^\top X_k=V\mathrm{diag}(s^2)V^\top$ and $X_{k+1}=U\mathrm{diag}(\varphi(s))V^\top$ with $\varphi(s)=(3s-s^3)/2$: the singular vectors are untouched and each singular value evolves under the scalar map $\varphi$. Three facts about $\varphi$ give the convergence theory. First, $\varphi(s)-s=s(1-s^2)/2>0$ on $(0,1)$ and $\varphi$ is increasing there with $\varphi(1)=1$, so every value in $(0,1)$ increases monotonically to 1. Second, on $(1,\sqrt3)$ the map decreases from 1 to 0, so such values land in $(0,1)$ after one step; this gives a positive basin containing $(0,\sqrt3)$. Beyond that interval the scalar map can flip a sign. For example, $s=2$ maps to $-1$ and stays there, so the resulting matrix factor may have the wrong orientation. If $A$ is rank deficient but nonzero, its zero singular values stay zero under the polynomial, and the iteration converges to the partial isometry on the nonzero singular directions. For $A=0$, the initial normalization itself is undefined. Third, with $s=1-e$,

```math
\varphi(1-e)=1-\tfrac32e^2+\tfrac12e^3,
```

so the error is squared at each step near the fixed point: the iteration is quadratically convergent. The cost is set by the smallest singular value: since $\varphi(s)\approx\tfrac32s$ for small $s$, a value $s_{\min}$ needs about $\log(1/s_{\min})/\log1.5$ steps to reach order one before the quadratic phase begins. This is why the cubic iteration needs many steps on ill-conditioned matrices.

The [original Muon implementation](https://kellerjordan.github.io/posts/muon/) replaces $\varphi$ by a quintic $\psi(s)=as+bs^3+cs^5$ with $(a,b,c)=(3.4445,-4.7750,2.0315)$. Its slope at zero is 3.4445 instead of 1.5, so small singular values grow more than twice as fast per step, but $\psi(1)\neq1$ and the iteration no longer converges to the polar factor: after five steps the singular values oscillate in a band around one. The design accepts an approximate orthogonalisation, which the optimiser tolerates, in exchange for a fixed small number of matrix multiplications.

```python
# Polar factor: nearest orthonormal matrix and Newton-Schulz convergence.
def la_polar(seed=104):
    g = np.random.default_rng(seed)
    A = g.standard_normal((64, 32)) @ np.diag(np.logspace(0, -2, 32)) @ np.linalg.qr(g.standard_normal((32, 32)))[0]
    U, s, Vt = np.linalg.svd(A, full_matrices=False); Pol = U @ Vt
    best_random = min(np.linalg.norm(A - np.linalg.qr(g.standard_normal((64, 32)))[0]) for _ in range(200))
    print(f'nearest orthonormal: ||A-UV^T||_F={np.linalg.norm(A-Pol):.4f}, formula {math.sqrt(((s-1)**2).sum()):.4f}, '
          f'best of 200 random orthonormal Q {best_random:.4f}')
    X = A / np.linalg.norm(A); errs = []
    for it in range(30):
        X = 1.5 * X - 0.5 * X @ X.T @ X
        errs.append(np.linalg.norm(X - Pol, 2))
    smin0 = s.min() / np.linalg.norm(A)
    print('cubic Newton-Schulz: smallest normalised singular value %.2e; spectral error after 5,10,15,20 its:' % smin0,
          ' '.join(f'{errs[i]:.1e}' for i in (4, 9, 14, 19)))
    e, steps = 1 - smin0, 0
    while e > 0.5:
        e = 1 - (1.5 * (1 - e) - 0.5 * (1 - e) ** 3); steps += 1
    print('steps the scalar map needs to bring that value above 0.5:', steps,
          '; log(1/s_min)/log(1.5) =', round(math.log(1 / smin0) / math.log(1.5), 1))
    a, b, c = 3.4445, -4.7750, 2.0315
    for lo in (1e-3, 1e-2):
        sv = np.linspace(lo, 1, 2001)
        for it in range(5): sv = a * sv + b * sv**3 + c * sv**5
        print(f'quintic map, 5 steps from [{lo:g}, 1]: singular values in [{sv.min():.3f}, {sv.max():.3f}]')
la_polar()
```

The polar factor's distance to $A$ is 12.2707, equal to the formula, while the best of 200 random orthonormal matrices is at 15.7075. Starting from a smallest normalised singular value of $3.44\times10^{-3}$, the cubic iteration's spectral error is 0.97 after 5 steps, 0.80 after 10, 0.062 after 15 and $1.0\times10^{-14}$ after 20: a long linear phase governed by $s_{\min}$, which the scalar map predicts takes 13 steps to lift that value above 0.5 (the rough estimate $\log(1/s_{\min})/\log1.5$ gives 14.0), followed by a few quadratic steps. Five steps of the quintic map send $[0.01,1]$ into $[0.682,1.134]$ and $[0.001,1]$ into $[0.471,1.201]$: fast growth of small values, but no convergence to one.

**Exercise 1.SP2.** A Lanczos run of 20 steps on a Hessian reports a largest Ritz value of 41.3. What can you conclude about the largest eigenvalue?

**Solution.** In exact arithmetic with orthonormal basis columns $Q$, the report says $\max_{\Vert y\Vert_2=1}y^\top Q^\top HQy=41.3$. Every $Qy$ in this maximum is also a unit vector in the full space. The maximum over all unit vectors can only be larger, so $\lambda_{\max}(H)\ge41.3$. A small Ritz residual can show that 41.3 is close to *some* eigenvalue. For example, if $H=\mathrm{diag}(100,41.3)$ and the search space is the span of $(0,1)$, the residual is exactly zero while the top eigenvalue is 100. In a floating-point implementation, also check how well $Q$ retains its orthogonality before treating the computed value as a numerical bound.

## Implementation laboratory

The following script verifies the main theorems numerically in double precision. It is a template for the habit the chapter teaches: turn each identity into a check.

```python
import numpy as np
rng = np.random.default_rng(0)

# Least squares: normal equations, QR, and the orthogonality condition.
A = rng.standard_normal((100, 20)); b = rng.standard_normal(100)
Q, R = np.linalg.qr(A)                       # reduced QR
x_qr = np.linalg.solve(R, Q.T @ b)           # R is triangular; solve_triangular is faster
x_ref = np.linalg.lstsq(A, b, rcond=None)[0]
print(np.linalg.norm(x_qr - x_ref))          # ~1e-15
print(np.linalg.norm(A.T @ (b - A @ x_qr)))  # residual orthogonal to columns: ~1e-13

# SVD facts: spectral norm, Frobenius norm, Eckart-Young.
U, s, Vt = np.linalg.svd(A, full_matrices=False)
print(np.isclose(np.linalg.norm(A, 2), s[0]), np.isclose(np.linalg.norm(A), np.sqrt((s**2).sum())))
k = 5
A_k = (U[:, :k] * s[:k]) @ Vt[:k]
print(np.isclose(np.linalg.norm(A - A_k, 2), s[k]))
print(np.isclose(np.linalg.norm(A - A_k), np.sqrt((s[k:]**2).sum())))

# Numerical rank with the standard tolerance.
tol = s.max() * max(A.shape) * np.finfo(float).eps
print(int((s > tol).sum()))                  # 20

# Minimum-norm solution of an underdetermined system, and ridge -> pseudoinverse.
W = rng.standard_normal((5, 12)); c = rng.standard_normal(5)
x_pinv = np.linalg.pinv(W) @ c
x_ridge = np.linalg.solve(W.T @ W + 1e-10 * np.eye(12), W.T @ c)
print(np.allclose(W @ x_pinv, c), np.linalg.norm(x_pinv - x_ridge))

# Conditioning: normal equations versus QR on a nearly collinear design.
t = np.linspace(0, 1, 50)
X = np.column_stack([np.ones_like(t), t, t + 1e-7 * rng.standard_normal(50)])
beta = np.array([1.0, 2.0, 3.0]); y = X @ beta
print(np.linalg.cond(X), np.linalg.cond(X.T @ X))   # kappa and kappa^2
b_ne = np.linalg.solve(X.T @ X, X.T @ y)
Qx, Rx = np.linalg.qr(X); b_qr = np.linalg.solve(Rx, Qx.T @ y)
print(np.abs(b_ne - beta).max(), np.abs(b_qr - beta).max())  # QR is far more accurate

# Log-determinant via Cholesky equals slogdet.
M = A.T @ A + np.eye(20)
L = np.linalg.cholesky(M)
print(np.isclose(2 * np.log(np.diag(L)).sum(), np.linalg.slogdet(M)[1]))
```

### Check these identities in PyTorch

A least-squares solver returns coefficients, but the useful test is what those coefficients do. For a tall matrix with independent columns, the reduced QR factorization writes $A=QR$ with as many columns in $Q$ as in $A$. The fitted residual must be orthogonal to each column, so the code checks $A^\top(b-Ax)$. It also compares the coefficients with the built-in least-squares solve. The SVD check uses a matrix with more rows than columns and a known numerical rank. After retaining just one singular value, the reconstruction error should equal the Euclidean length of the discarded singular values.

The last part uses two batches and two attention heads. A two-dimensional attention mask with shape $(2,3)$ can apply to the head axis even when its first dimension was supposed to index the batch. Equal axis lengths let the addition run. Explicit size-one dimensions express which axes should share the same mask.

```python
import torch

def check_linear_algebra_in_torch():
    A = torch.tensor([[1., 0.], [1., 1.], [1., 2.], [1., 3.]],
                     dtype=torch.float64)
    b = torch.tensor([1., 1., 2., 4.], dtype=A.dtype)
    Q, R = torch.linalg.qr(A, mode="reduced")
    projected = (Q.T @ b).unsqueeze(-1)
    x_qr = torch.linalg.solve_triangular(R, projected, upper=True).squeeze(-1)
    x_lstsq = torch.linalg.lstsq(A, b).solution
    torch.testing.assert_close(x_qr, x_lstsq, rtol=0, atol=1e-12)
    residual = b - A @ x_qr
    torch.testing.assert_close(A.T @ residual, torch.zeros_like(x_qr),
                               rtol=0, atol=1e-12)

    U, singular, Vh = torch.linalg.svd(A, full_matrices=False)
    tolerance = singular[0] * max(A.shape) * torch.finfo(A.dtype).eps
    assert (singular > tolerance).sum().item() == 2
    approximation = (U[:, :1] * singular[:1]) @ Vh[:1, :]
    torch.testing.assert_close(torch.linalg.matrix_norm(A - approximation),
                               torch.linalg.vector_norm(singular[1:]))

    batch = torch.arange(24, dtype=A.dtype).reshape(2, 3, 4)
    layer = torch.nn.Linear(4, 5, dtype=A.dtype)
    output = layer(batch)
    assert output.shape == (2, 3, 5)
    torch.testing.assert_close(output, batch @ layer.weight.T + layer.bias)

    scores = torch.zeros(2, 2, 1, 3, dtype=A.dtype)
    # Rows are batches, columns are key positions.
    mask = torch.tensor([[0., 0., -torch.inf],
                         [0., -torch.inf, 0.]], dtype=A.dtype)
    correct = scores + mask[:, None, None, :]
    wrong = scores + mask[:, None, :]
    assert correct.shape == wrong.shape == scores.shape
    assert torch.isneginf(correct[0, 1, 0, 2])
    assert not torch.isneginf(wrong[0, 1, 0, 2])

check_linear_algebra_in_torch()
```

### Check two decompositions against their consequences

Use 100 observations and 20 independently generated features in this fixture. A reduced QR factorization $X=QR$ has an orthonormal-column matrix $Q$ and a square triangular matrix $R$. For this full-column-rank example, solve $Rw=Q^\top y$ and compare it with a least-squares library. The solution uses only the part of $y$ in the column space. The residual is perpendicular to that space, so $X^\top(Xw-y)$ should be close to zero. A rank-deficient input would require a rank-aware solve.

The SVD gives another check. Keep five singular directions and form their contribution to $X$. Since the discarded outer products are orthogonal in the Frobenius inner product, the squared reconstruction error is the sum of the discarded squared singular values. A practical estimate of numerical rank counts singular values above $\sigma_{\max}\max(m,n)\epsilon$, where $\epsilon$ is the machine spacing at one and $m,n$ are the matrix dimensions. This is a relative cutoff convention. Whether a small singular value counts as signal also depends on the noise in the data.

```python
import numpy as np

rng_qr = np.random.default_rng(0)
design = rng_qr.standard_normal((100, 20))
target = rng_qr.standard_normal(100)
Q, R = np.linalg.qr(design, mode="reduced")
weights = np.linalg.solve(R, Q.T @ target)
reference, *_ = np.linalg.lstsq(design, target, rcond=None)
assert np.allclose(weights, reference)
assert np.linalg.norm(design.T @ (design @ weights - target)) < 1e-10

U, singular, Vt = np.linalg.svd(design, full_matrices=False)
cutoff = singular[0] * max(design.shape) * np.finfo(design.dtype).eps
assert (singular > cutoff).sum() == 20
approximation = (U[:, :5] * singular[:5]) @ Vt[:5]
assert np.isclose(np.linalg.norm(design - approximation, "fro") ** 2,
                  np.sum(singular[5:] ** 2))
duplicated = np.column_stack((design, design[:, -1]))
assert np.linalg.matrix_rank(duplicated) == 20
```

## Failure cases to recognize

Computing `inv(A.T @ A) @ A.T @ b` squares the condition number and can lose all accuracy on correlated features; use `lstsq`, QR, or Cholesky on a regularized system. Calling `det` and then `log` overflows or underflows; use `slogdet` or Cholesky. Treating a tiny singular value as zero, or not, changes the solution drastically; choose and report a tolerance. Assuming eigenvalues describe norm growth for non-normal matrices misses transient amplification. Broadcasting `(B,1)` against `(B,)` silently creates `(B,B)`. Writing a kernel or `view` that assumes contiguity fails on transposed or broadcast tensors. Equating "uncorrelated" with "independent" outside the Gaussian case leads to wrong conclusions about whitened or PCA features.

## Hard interview questions with worked answers

The questions in this section are of the kind asked in the mathematics and ML-fundamentals rounds of research-scientist, applied-scientist, and quantitative-research interviews. They are not quotations of any company's questions. Each answer gives the reasoning an interviewer expects, the common wrong answer, and the follow-up that usually comes next. The tags say which round the question resembles: *math* (a derivation at the whiteboard), *depth* (a question that probes whether a method is understood beyond its definition), *breadth* (a quick check across topics), and *debugging* (a failure to diagnose). The numerical claims are checked by the code at the end of the section.

**Q1 (math). "Prove that $A^\top A$ has the same rank as $A$. Why does an ML engineer care?"** Take $A\in\mathbb R^{n\times d}$. If $Ax=0$ then $A^\top Ax=0$, so the null space of $A$ is contained in that of $A^\top A$. Conversely, if $A^\top Ax=0$ then $x^\top A^\top Ax=\Vert Ax\Vert^2=0$, so $Ax=0$. The two null spaces are equal, and by rank–nullity (both matrices have $d$ columns) the ranks are equal. The consequence is that the normal equations $A^\top Aw=A^\top y$ have a unique solution exactly when the columns of $A$ are linearly independent, which requires $n\ge d$. With more features than examples, $A^\top A$ is singular, least squares has infinitely many minimizers, and one must choose among them: the pseudoinverse picks the minimum-norm one, and ridge regression picks a unique regularized one. The follow-up is usually "and numerically?": even when $A^\top A$ is invertible, forming it squares the condition number, $\kappa(A^\top A)=\kappa(A)^2$, so QR or the SVD is preferred for ill-conditioned designs.

**Q2 (math). "What are the eigenvalues of $I+uv^\top$? What is its inverse?"** The matrix $uv^\top$ has rank one. Any vector orthogonal to $v$ is mapped to zero, which gives the eigenvalue $0$ with multiplicity $d-1$, and $u$ itself satisfies $uv^\top u=(v^\top u)u$, so the remaining eigenvalue is $v^\top u$. Adding the identity shifts every eigenvalue by one: $I+uv^\top$ has eigenvalue $1$ with multiplicity $d-1$ and eigenvalue $1+v^\top u$. Its determinant is therefore $1+v^\top u$ (the matrix determinant lemma), and it is invertible exactly when $v^\top u\ne-1$. The inverse is the Sherman–Morrison formula,

```math
(I+uv^\top)^{-1}=I-\frac{uv^\top}{1+v^\top u},
```

which one verifies by multiplying out: $(I+uv^\top)(I-uv^\top/(1+v^\top u))=I+uv^\top-uv^\top(1+v^\top u)/(1+v^\top u)=I$. The general form $(A+uv^\top)^{-1}=A^{-1}-A^{-1}uv^\top A^{-1}/(1+v^\top A^{-1}u)$ updates an inverse in $O(d^2)$ instead of $O(d^3)$. It underlies recursive least squares, online Gaussian-process and Kalman updates, the LinUCB bandit (Chapter 31), and quasi-Newton methods such as BFGS. The common error is to say that a rank-one matrix has "one eigenvalue"; it has $d$ eigenvalues, all but one zero.

**Q3 (math). "Compute $\mathbb E[x^\top Ax]$ for a random vector with mean $\mu$ and covariance $\Sigma$."** A scalar equals its own trace, and the trace is invariant under cyclic permutation, so $x^\top Ax=\mathrm{tr}(Axx^\top)$. Expectation is linear and commutes with the trace, so

```math
\mathbb E[x^\top Ax]=\mathrm{tr}(A\thinspace\mathbb E[xx^\top])=\mathrm{tr}(A(\Sigma+\mu\mu^\top))=\mathrm{tr}(A\Sigma)+\mu^\top A\mu .
```

No Gaussian assumption is needed. Two applications are worth naming. Hutchinson's trace estimator takes $x$ with independent $\pm1$ entries, so $\mu=0$ and $\Sigma=I$, giving $\mathbb E[x^\top Ax]=\mathrm{tr}(A)$, which estimates the trace of a Hessian or Jacobian from matrix–vector products alone (used in continuous normalizing flows, Chapter 19, and in Hessian-trace sharpness measures). The bias–variance decomposition of a linear estimator is the same computation. The follow-up "what is the variance of Hutchinson's estimator with Rademacher vectors?" has the answer $2\sum_{i\ne j}A_{ij}^2$ for symmetric $A$: the diagonal contributes nothing because $x_i^2=1$ exactly, which is why Rademacher probes beat Gaussian ones, whose variance is $2\Vert A\Vert_F^2$.

**Q4 (depth). "A nonzero matrix has all eigenvalues equal to zero. Can repeated multiplication by it make vectors grow?"** Yes, transiently. Take $`N=\begin{pmatrix}0&c\cr0&0\end{pmatrix}`$ with large $c$. Its eigenvalues are both zero and $N^2=0$, yet $\Vert Ne_2\Vert=c$. The spectral radius $\rho(A)$ governs the asymptotic growth rate, $\Vert A^k\Vert^{1/k}\to\rho(A)$ (Gelfand's formula), but for a non-normal matrix the norm can grow by a large factor before decaying. For any induced norm $\rho(A)\le\Vert A\Vert$, with equality for normal matrices in the spectral norm. This matters for recurrent networks and linear recurrences (Chapters 15 and 19): an eigenvalue analysis of the recurrent matrix can predict stable dynamics while gradients still explode over moderate horizons, which is one reason state-space models use diagonal (normal) parametrizations whose behaviour the eigenvalues describe exactly.

**Q5 (math). "Show that the ridge solution can be written in two ways, and say when each is cheaper."** The ridge estimate is $w=(X^\top X+\lambda I_d)^{-1}X^\top y$, with $X\in\mathbb R^{n\times d}$. The push-through identity $(X^\top X+\lambda I_d)^{-1}X^\top=X^\top(XX^\top+\lambda I_n)^{-1}$ follows from $X^\top(XX^\top+\lambda I_n)=(X^\top X+\lambda I_d)X^\top$ by multiplying on the left by $(X^\top X+\lambda I_d)^{-1}$ and on the right by $(XX^\top+\lambda I_n)^{-1}$; both inverses exist for $\lambda>0$ because the matrices are positive definite. The first form solves a $d\times d$ system at cost $O(nd^2+d^3)$, the second an $n\times n$ system at cost $O(n^2d+n^3)$, so one uses the second when $d\gg n$. The second form shows that the solution lies in the row space of $X$, $w=X^\top\alpha$, and that predictions depend on the data only through inner products $XX^\top$. Replacing those by a kernel gives kernel ridge regression (Chapter 8). As $\lambda\to0$ with $d>n$, the second form converges to $X^\top(XX^\top)^{-1}y$, the minimum-norm interpolant, which is the solution gradient descent from zero converges to (Chapter 12).

**Q6 (math). "What are the eigenvalues of an orthogonal projection? What is its trace?"** A projection $P$ satisfies $P^2=P$, so any eigenpair gives $\lambda^2v=\lambda v$ and $\lambda\in\lbrace0,1\rbrace$. An orthogonal projection is also symmetric, so it is diagonalizable with orthonormal eigenvectors, and the eigenvalue $1$ has multiplicity equal to the dimension of the range. Hence $\mathrm{tr}(P)=\mathrm{rank}(P)$. For least squares the hat matrix $H=X(X^\top X)^{-1}X^\top$ has trace $d$; this is why the unbiased noise-variance estimate divides the residual sum of squares by $n-d$ (the residual vector lives in a space of dimension $n-d$). For ridge regression the analogous smoother $X(X^\top X+\lambda I)^{-1}X^\top$ has eigenvalues $s_i^2/(s_i^2+\lambda)$, where $s_i$ are the singular values of $X$, and its trace is the "effective degrees of freedom," which decreases continuously from $d$ to $0$ as $\lambda$ grows. The diagonal entries $H_{ii}$ are leverages, lying in $[0,1]$, and the leave-one-out residual of least squares is $r_i/(1-H_{ii})$, so cross-validation for linear smoothers needs no refitting.

**Q7 (depth). "Draw two random unit vectors in $\mathbb R^d$. What is their inner product, and why does this matter for embeddings and attention?"** By symmetry fix one vector at $e_1$; the inner product is then the first coordinate of a uniform random unit vector. It has mean zero and, because the $d$ squared coordinates are exchangeable and sum to one, variance exactly $1/d$. For large $d$ it is approximately $\mathcal N(0,1/d)$, so two random directions are nearly orthogonal, with typical cosine $1/\sqrt d$. Consequences: a $d$-dimensional space holds exponentially many almost-orthogonal directions (the Johnson–Lindenstrauss phenomenon), which is part of why embeddings can store many features in superposition (Chapter 59). Cosine similarities between unrelated embeddings concentrate near zero, so similarity thresholds must be calibrated for the dimension. And for unnormalized vectors with independent unit-variance coordinates the dot product has variance $d$, not $1$, which is exactly the reason for the $1/\sqrt{d_k}$ factor in attention (Chapter 16).

**Q8 (breadth). "PCA: do you take the eigendecomposition of the covariance matrix or the SVD of the data? Does it matter?"** The two are mathematically equivalent. If the centred data matrix is $X_c=U S V^\top$, then $X_c^\top X_c/(n-1)=V\thinspace S^2/(n-1)\thinspace V^\top$, so the principal directions are the right singular vectors and the explained variances are $s_i^2/(n-1)$. Numerically the SVD is preferred: forming the covariance squares the condition number and loses the small components to rounding first. Three traps are common. Forgetting to centre makes the first "component" point towards the mean. Not standardizing when features have different units lets the largest-unit feature dominate. And for $d\gg n$ one should not form a $d\times d$ covariance at all; the thin SVD, or the eigendecomposition of the $n\times n$ Gram matrix, is enough. For very large matrices, randomized SVD gives the top $k$ components in $O(ndk)$ time.

**Q9 (math). "Give the gradients of $\mathrm{tr}(AX)$, $\log\det X$, and $\Vert Xw-y\Vert^2$."** Use the differential: $d\thinspace\mathrm{tr}(AX)=\mathrm{tr}(A\thinspace dX)$, and identifying $d f=\mathrm{tr}(G^\top dX)$ gives $\nabla_X\mathrm{tr}(AX)=A^\top$. For the log-determinant, Jacobi's formula $d\det X=\det X\thinspace\mathrm{tr}(X^{-1}dX)$ gives $d\log\det X=\mathrm{tr}(X^{-1}dX)$, so $\nabla_X\log\det X=X^{-\top}$, which is $X^{-1}$ for symmetric $X$. For least squares, $d\Vert Xw-y\Vert^2=2(Xw-y)^\top X\thinspace dw$, so the gradient in $w$ is $2X^\top(Xw-y)$, and in $X$ it is $2(Xw-y)w^\top$. The log-determinant gradient appears in the Gaussian maximum-likelihood estimate of a covariance, in normalizing flows (Chapter 23), and in Gaussian-process marginal-likelihood training (Chapter 55). A typical follow-up asks for the Hessian of least squares, $2X^\top X$, and for its condition number, which sets the convergence speed of gradient descent (Chapter 5).

**Q10 (depth). "In which order should you multiply $Q K^\top V$ when there is no softmax?"** For $Q,K\in\mathbb R^{n\times d}$ and $V\in\mathbb R^{n\times d_v}$, computing $(QK^\top)V$ costs about $2n^2d+2n^2d_v$ FLOPs and stores an $n\times n$ matrix; computing $Q(K^\top V)$ costs about $2nd\thinspace d_v+2nd\thinspace d_v=4nd\thinspace d_v$ and stores only a $d\times d_v$ matrix. Without the softmax the second order is linear in sequence length. This associativity is the whole idea of linear attention (Chapter 21): replacing the softmax by a feature map $\phi$ gives $\phi(Q)(\phi(K)^\top V)$, and with a causal mask the $d\times d_v$ state $\sum_{j\le i}\phi(k_j)v_j^\top$ is updated recurrently, which turns the model into a linear RNN. The softmax prevents this rewriting because it normalizes each row of $QK^\top$ nonlinearly. The general lesson, worth stating, is that matrix-chain order can change cost by orders of magnitude while leaving the result unchanged (up to rounding).

**Q11 (debugging). "The Cholesky factorization of your covariance or kernel matrix fails. What is wrong and what do you do?"** Cholesky requires a symmetric positive-definite matrix. Failure means a non-positive pivot appeared, for one of four reasons. The matrix is singular in exact arithmetic: a sample covariance from $n\le d$ points has rank at most $n-1$, and an RBF kernel matrix with duplicate inputs has identical rows. It is positive definite but so ill-conditioned that rounding makes a pivot negative, which is common for smooth kernels with long length scales. It is not exactly symmetric, after accumulation in low precision. Or it is simply not a valid covariance because of a bug, such as a kernel that is not positive definite. Remedies: symmetrize, $(A+A^\top)/2$; add jitter, $A+\epsilon I$, starting from about $10^{-10}$ times the mean diagonal and increasing by factors of ten until the factorization succeeds (the laboratory's 200-point RBF matrix needs $10^{-10}$), and report the value used; compute in float64; or use shrinkage (Ledoit–Wolf) for sample covariances. Adding jitter is not a silent fix: it changes the model, and for a Gaussian process it is equivalent to adding noise variance.

**Q12 (math). "Relate the spectral and Frobenius norms. When are they close?"** With singular values $s_1\ge\dots\ge s_r>0$, $\Vert A\Vert_2=s_1$ and $\Vert A\Vert_F=(\sum_is_i^2)^{1/2}$. Since $s_1^2\le\sum_is_i^2\le rs_1^2$, one has $\Vert A\Vert_2\le\Vert A\Vert_F\le\sqrt r\thinspace\Vert A\Vert_2$. They coincide for rank-one matrices and differ by $\sqrt r$ when all singular values are equal (an orthogonal matrix of size $r$). The ratio $\Vert A\Vert_F^2/\Vert A\Vert_2^2$ is called the stable rank; it is at most the rank and is insensitive to tiny singular values. It appears in generalization bounds for neural networks and is used to describe how low-rank weight updates are. Spectral normalization in GANs divides a weight by its spectral norm, estimated by a few power-iteration steps, to bound the layer's Lipschitz constant (Chapter 23); dividing by the Frobenius norm would over-shrink by up to $\sqrt r$.

**Q13 (depth). "LoRA adds $\Delta W=BA$ with $B\in\mathbb R^{d\times r}$ and $A\in\mathbb R^{r\times k}$. What is the rank of the update, why is $B$ initialized to zero, and what goes wrong if both are zero?"** The rank of $BA$ is at most $r$, since its columns are combinations of the $r$ columns of $B$. The parameter count is $r(d+k)$ instead of $dk$; for $d=k=4096$ and $r=8$ that is $65{,}536$ against $16.8$ million, a factor of 256. Initializing $B=0$ makes $\Delta W=0$, so fine-tuning starts exactly at the pretrained model. If both factors were zero, the gradients would vanish: $\partial L/\partial B=G A^\top$ and $\partial L/\partial A=B^\top G$, where $G=\partial L/\partial\Delta W$, are both zero at $A=B=0$, a saddle point that gradient descent never leaves. With $A$ random and $B=0$, the first step updates $B$ in the direction $GA^\top$, after which both factors move. The common follow-up is the scaling $\alpha/r$ applied to $BA$, which keeps the update size roughly independent of $r$ when $r$ is changed (Chapter 35).

**Q14 (math). "Why are the eigenvalues of a real symmetric matrix real, and its eigenvectors orthogonal?"** Let $Av=\lambda v$ with $v$ possibly complex, and write $v^\ast$ for the conjugate transpose. Then $v^\ast Av=\lambda\Vert v\Vert^2$. Taking the conjugate transpose of the scalar $v^\ast Av$ and using $A^\ast=A$ gives $\overline{v^\ast Av}=v^\ast Av$, so $v^\ast Av$ is real and so is $\lambda$. For orthogonality, let $Av=\lambda v$ and $Aw=\mu w$ with $\lambda\ne\mu$. Then $\lambda w^\top v=w^\top Av=(Aw)^\top v=\mu w^\top v$, so $(\lambda-\mu)w^\top v=0$ and $w^\top v=0$. Within a repeated eigenvalue's eigenspace one can choose an orthonormal basis, which gives the spectral theorem $A=Q\Lambda Q^\top$. This is why Hessians, covariance matrices, and kernel matrices can be analysed by eigenvalues, and why their eigenvalue computations are stable, while general matrices, as Q4 showed, can mislead.

```python
# Checks for the interview answers of this section.
import numpy as np
rng = np.random.default_rng(0)

# Q1: rank(A^T A) = rank(A), and cond(A^T A) = cond(A)^2.
A = rng.standard_normal((50, 8)) @ rng.standard_normal((8, 12))   # rank 8, 12 columns
print("Q1 rank A, rank A^T A:", np.linalg.matrix_rank(A), np.linalg.matrix_rank(A.T @ A))
B = rng.standard_normal((40, 6)); B[:, 5] = B[:, 4] + 1e-4 * rng.standard_normal(40)
print("Q1 cond(B)^2 / cond(B^T B):", np.linalg.cond(B) ** 2 / np.linalg.cond(B.T @ B))

# Q2: eigenvalues of I + u v^T and Sherman-Morrison.
d = 6; u, v = rng.standard_normal(d), rng.standard_normal(d)
M = np.eye(d) + np.outer(u, v)
ev = np.sort_complex(np.linalg.eigvals(M))
print("Q2 eigenvalues:", np.round(ev.real, 6), " 1 + v.u =", round(1 + v @ u, 6))
SM = np.eye(d) - np.outer(u, v) / (1 + v @ u)
print("Q2 Sherman-Morrison error:", np.abs(SM - np.linalg.inv(M)).max())

# Q3: E[x^T A x] = tr(A Sigma) + mu^T A mu; Hutchinson variance, Rademacher vs Gaussian.
S = rng.standard_normal((d, d)); A3 = (S + S.T) / 2
L = rng.standard_normal((d, d)); Sigma = L @ L.T; mu = rng.standard_normal(d)
x = rng.multivariate_normal(mu, Sigma, size=400_000)
print("Q3 Monte Carlo vs formula:", np.mean(np.einsum('ni,ij,nj->n', x, A3, x)), np.trace(A3 @ Sigma) + mu @ A3 @ mu)
z = rng.choice([-1.0, 1.0], size=(400_000, d)); g = rng.standard_normal((400_000, d))
off = (A3 ** 2).sum() - (np.diag(A3) ** 2).sum()
print("Q3 Rademacher var:", np.var(np.einsum('ni,ij,nj->n', z, A3, z)), "theory", 2 * off)
print("Q3 Gaussian var:  ", np.var(np.einsum('ni,ij,nj->n', g, A3, g)), "theory", 2 * (A3 ** 2).sum())

# Q4: nilpotent matrix with large transient growth.
N = np.array([[0.0, 100.0], [0.0, 0.0]])
print("Q4 eigenvalues:", np.linalg.eigvals(N), " ||N e2|| =", np.linalg.norm(N @ [0, 1]), " N^2 =", (N @ N).ravel())

# Q5: push-through identity for ridge.
X = rng.standard_normal((20, 300)); y = rng.standard_normal(20); lam = 0.3
w1 = np.linalg.solve(X.T @ X + lam * np.eye(300), X.T @ y)
w2 = X.T @ np.linalg.solve(X @ X.T + lam * np.eye(20), y)
print("Q5 primal vs dual ridge:", np.abs(w1 - w2).max())

# Q6: trace of the hat matrix and of the ridge smoother; leave-one-out shortcut.
X6 = rng.standard_normal((30, 5)); y6 = X6 @ rng.standard_normal(5) + rng.standard_normal(30)
H = X6 @ np.linalg.solve(X6.T @ X6, X6.T)
s = np.linalg.svd(X6, compute_uv=False)
Hr = X6 @ np.linalg.solve(X6.T @ X6 + 2.0 * np.eye(5), X6.T)
print("Q6 tr(H) =", round(np.trace(H), 6), " ridge df:", round(np.trace(Hr), 6), round((s ** 2 / (s ** 2 + 2.0)).sum(), 6))
r = y6 - H @ y6; loo = r / (1 - np.diag(H))
i = 7; m = np.ones(30, bool); m[i] = False
wi = np.linalg.lstsq(X6[m], y6[m], rcond=None)[0]
print("Q6 LOO residual shortcut vs refit:", loo[i], y6[i] - X6[i] @ wi)

# Q7: inner product of random unit vectors has variance 1/d.
for d7 in (16, 256, 4096):
    a = rng.standard_normal((5000, d7)); a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = rng.standard_normal((5000, d7)); b /= np.linalg.norm(b, axis=1, keepdims=True)
    print(f"Q7 d={d7}: var of cosine {np.var((a * b).sum(1)):.2e}, 1/d = {1 / d7:.2e}")

# Q8: PCA by SVD equals PCA by covariance eigendecomposition.
Z = rng.standard_normal((200, 4)) @ rng.standard_normal((4, 4)) + 5.0
Zc = Z - Z.mean(0)
sv = np.linalg.svd(Zc, compute_uv=False) ** 2 / (len(Z) - 1)
print("Q8 SVD variances vs covariance eigenvalues:", np.allclose(np.sort(sv), np.sort(np.linalg.eigvalsh(np.cov(Z.T)))))

# Q9: gradient of log det by finite differences.
P = rng.standard_normal((4, 4)); P = P @ P.T + 4 * np.eye(4); E = rng.standard_normal((4, 4)); h = 1e-6
fd = (np.linalg.slogdet(P + h * E)[1] - np.linalg.slogdet(P - h * E)[1]) / (2 * h)
print("Q9 d logdet: finite difference", fd, " tr(P^-1 E) =", np.trace(np.linalg.solve(P, E)))

# Q10: (Q K^T) V equals Q (K^T V) without softmax.
n, dk = 512, 32; Q10, K10, V10 = (rng.standard_normal((n, dk)) for _ in range(3))
print("Q10 associativity error:", np.abs((Q10 @ K10.T) @ V10 - Q10 @ (K10.T @ V10)).max())

# Q11: an RBF kernel matrix with a long length scale fails Cholesky until jitter is added.
t = np.linspace(0, 1, 200)[:, None]; Kmat = np.exp(-(t - t.T) ** 2 / (2 * 1.0 ** 2))
for jit in (0.0, 1e-10, 1e-8, 1e-6):
    try:
        np.linalg.cholesky(Kmat + jit * np.eye(200)); print(f"Q11 jitter {jit:g}: Cholesky succeeded"); break
    except np.linalg.LinAlgError:
        print(f"Q11 jitter {jit:g}: Cholesky failed")

# Q12: ||A||_2 <= ||A||_F <= sqrt(rank) ||A||_2.
A12 = rng.standard_normal((30, 7)) @ rng.standard_normal((7, 20))
s12 = np.linalg.svd(A12, compute_uv=False)
print("Q12 spectral, Frobenius, sqrt(r)*spectral:", s12[0], np.linalg.norm(A12), np.sqrt(7) * s12[0])

# Q13: LoRA parameter count and zero gradients when both factors are zero.
print("Q13 parameters full vs LoRA r=8:", 4096 * 4096, 8 * (4096 + 4096), 4096 * 4096 / (8 * 8192))
G = rng.standard_normal((5, 4)); Bz, Az = np.zeros((5, 2)), np.zeros((2, 4))
print("Q13 grads at A=B=0:", np.abs(G @ Az.T).max(), np.abs(Bz.T @ G).max())

# Q14: symmetric matrices have real eigenvalues and orthonormal eigenvectors.
w14, V14 = np.linalg.eigh(A3)
print("Q14 max |V^T V - I|:", np.abs(V14.T @ V14 - np.eye(d)).max())
```

## Exercises

**Exercise 1.1.** Show that $\mathcal N(A^\top A)=\mathcal N(A)$ and conclude that $\mathrm{rank}(A^\top A)=\mathrm{rank}(A)$.

*Solution.* If $Ax=0$ then $A^\top Ax=0$. Conversely, if $A^\top Ax=0$, then $0=x^\top A^\top Ax=\Vert Ax\Vert^2$, so $Ax=0$. The null spaces are equal, both matrices have $n$ columns, and rank-nullity gives equal ranks.

**Exercise 1.2.** For $`A=\begin{bmatrix}3&0\cr4&5\end{bmatrix}`$, compute the singular values, the spectral norm, the Frobenius norm, and the condition number.

*Solution.* $`A^\top A=\begin{bmatrix}9+16&20\cr20&25\end{bmatrix}=\begin{bmatrix}25&20\cr20&25\end{bmatrix}`$, with eigenvalues $25\pm20$, that is $45$ and $5$. So $\sigma_1=\sqrt{45}=3\sqrt5\approx6.708$ and $\sigma_2=\sqrt5\approx2.236$. Check: $\sigma_1\sigma_2=15=|\det A|=|3\cdot5-0\cdot4|$. The spectral norm is $3\sqrt5$, the Frobenius norm is $\sqrt{9+0+16+25}=\sqrt{50}=\sqrt{45+5}$, and $\kappa=3$.

**Exercise 1.3.** Show that the eigenvalues of an orthogonal projector are 0 or 1 and that $I-P$ is also an orthogonal projector. What does it project onto?

*Solution.* Shown in the text for eigenvalues. $(I-P)^2=I-2P+P^2=I-P$ and $(I-P)^\top=I-P$. It projects onto the orthogonal complement of $\mathcal C(P)$, the space of residuals; in regression it is the "residual maker" $M=I-H$, and $HM=0$ says fitted values and residuals are orthogonal.

**Exercise 1.4.** A linear layer maps $\mathbb R^{4096}\to\mathbb R^{4096}$. A LoRA adapter of rank 8 is attached. How many trainable parameters does the adapter have, and how many FLOPs does it add per token in the forward pass compared with the frozen layer?

*Solution.* The adapter stores $A\in\mathbb R^{8\times4096}$ and $B\in\mathbb R^{4096\times8}$: $2\cdot8\cdot4096=65{,}536$ parameters, versus $4096^2=16{,}777{,}216$ for the layer. Computing $B(Ax)$ costs about $2\cdot8\cdot4096+2\cdot4096\cdot8=131{,}072$ FLOPs per token, versus $2\cdot4096^2\approx3.36\times10^7$, an overhead of about 0.4%. Merging $W_0+BA$ after training removes the overhead entirely. Computing $(BA)x$ by first forming $BA$ would cost $2\cdot4096^2\cdot8$ FLOPs once, which is why the factored order matters during training.

**Exercise 1.5.** Show that gradient descent on $\tfrac12\Vert Ax-b\Vert^2$ started at $x_0=0$ with a stable step converges to $A^+b$ when $A$ is wide and has full row rank.

*Solution.* Every gradient $A^\top(Ax-b)$ lies in $\mathcal C(A^\top)$, so by induction every iterate does. The limit is a minimizer; since the system is consistent, it satisfies $Ax=b$. The only solution of $Ax=b$ in $\mathcal C(A^\top)$ is the minimum-norm one: any solution is $x^++z$ with $z\in\mathcal N(A)$, and $\mathcal N(A)\perp\mathcal C(A^\top)$, so membership in $\mathcal C(A^\top)$ forces $z=0$. Convergence holds for $0< \eta<2/\sigma_{\max}^2$ by the eigenvalue argument applied within the row space.

**Exercise 1.6.** Prove $\Vert A\Vert_2\le\Vert A\Vert_F\le\sqrt r\thinspace \Vert A\Vert_2$, where $r=\mathrm{rank}A$.

*Solution.* $\Vert A\Vert_F^2=\sum_{i\le r}\sigma_i^2$. This is at least $\sigma_1^2$ and at most $r\sigma_1^2$.

**Exercise 1.7.** Derive $\nabla_W\thinspace \tfrac12\Vert XW-Y\Vert_F^2$ for $X\in\mathbb R^{n\times d}$, $W\in\mathbb R^{d\times k}$, $Y\in\mathbb R^{n\times k}$.

*Solution.* Let $E=XW-Y$. Then $df=\mathrm{tr}(E^\top dE)=\mathrm{tr}(E^\top X\thinspace dW)=\mathrm{tr}\big((X^\top E)^\top dW\big)$, so $\nabla_Wf=X^\top(XW-Y)$, of shape $d\times k$ as required.

**Exercise 1.8.** Show that for $u$ uniform on $[-1,1]$, the vector $(u,u^2)$ has diagonal covariance but its components are dependent. Why does this matter for PCA?

*Solution.* $\mathrm{Cov}(u,u^2)=\mathbb E[u^3]-\mathbb E[u]\mathbb E[u^2]=0-0=0$ by symmetry. They are dependent because $u^2$ is a function of $u$. PCA decorrelates but leaves such nonlinear dependence intact; principal components are not independent factors unless the data are Gaussian.

**Exercise 1.9.** In a Transformer with $H$ heads of width $d_h$, $B=4$, $S=2048$, how many attention scores are stored in fp16 for one layer if the score matrix is materialized, and how much memory is that with $H=32$?

*Solution.* $B\cdot H\cdot S^2=4\cdot32\cdot2048^2=536{,}870{,}912$ scores, at 2 bytes each, $1{,}073{,}741{,}824$ bytes $=1$ GiB per layer, before the softmax output (another 1 GiB if stored for backward). FlashAttention (Chapter 39) avoids storing either.

**Exercise 1.10.** Use Woodbury to show $(X^\top X+\lambda I_d)^{-1}X^\top=X^\top(XX^\top+\lambda I_n)^{-1}$, and state when each side is cheaper to compute.

*Solution.* Simplest: $X^\top(XX^\top+\lambda I)=(X^\top X+\lambda I)X^\top$, since both equal $X^\top XX^\top+\lambda X^\top$. Multiply on the left by $(X^\top X+\lambda I)^{-1}$ and on the right by $(XX^\top+\lambda I)^{-1}$. The left side inverts a $d\times d$ matrix (cheaper when $d< n$); the right side an $n\times n$ matrix (cheaper when $n< d$, and the form that generalizes to kernels).

## Fundamentals and follow-up

### Column spaces and orthogonal projection

**Fundamentals.** The vector $x=(3,4)$ has Euclidean norm $\lVert x\rVert_2=\sqrt{x_1^2+x_2^2}$. What is the unit vector in its direction?

**Follow-up.** Project $b=(2,0)$ onto the span of $a=(1,1)$. Write the residual and show why the projection minimizes squared distance.

### Worked solutions

**Fundamentals.** $\lVert x\rVert_2=5$, so the unit vector is $x/5=(3/5,4/5)$. Dividing both components by five leaves their ratio unchanged and brings the squared length to $(9+16)/25=1$.

**Follow-up.** A point on the line has form $ta=(t,t)$ for a real number $t$. Its squared distance to $b$ is $(2-t)^2+t^2=2(t-1)^2+2$, minimized at $t=1$. The projection is $(1,1)$ and the residual $b-a=(1,-1)$ has dot product zero with $a$. Moving along the line adds an orthogonal displacement, so the squared distance grows by its squared length.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

For a complete first course in the subject, Strang's MIT 18.06 lectures remain the standard; for rigorous proofs see Axler's *Linear Algebra Done Right* in the appendix library ([B23](source:B23)). The Stanford CS229 linear-algebra review ([S14](source:S14)) is a compact reference for notation. The MIT 18.S096 notes on matrix calculus ([B16](source:B16)) develop the differential method of this chapter further, including Jacobians of matrix functions. Trefethen and Bau's *Numerical Linear Algebra* (SIAM, 1997) is the classic treatment of QR, conditioning, and stability; Halko, Martinsson and Tropp, "Finding structure with randomness" (SIAM Review, 2011), analyzes randomized SVD. Hu et al., "LoRA: Low-rank adaptation of large language models" (ICLR 2022), introduced the adapter discussed above.

Iterative-solver details and alternatives are developed by the authors of [Templates for the Solution of Linear Systems](https://www.netlib.org/templates/templates.html). A statistical invariant-subspace treatment is [Yu, Wang and Samworth, A useful variant of the Davis–Kahan theorem](https://arxiv.org/abs/1405.0680).
