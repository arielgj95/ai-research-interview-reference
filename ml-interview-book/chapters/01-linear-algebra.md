# Linear algebra and tensor reasoning

Suppose a model uses two measurements for each house: its floor area in square metres and its number of bedrooms. It assigns 2 points per square metre and 15 points per bedroom. A house with 60 square metres and two bedrooms scores $2\cdot60+15\cdot2=150$. A house with 80 square metres and three bedrooms scores $2\cdot80+15\cdot3=205$. This small calculation gives us something concrete to work with when we turn to model code.

## From one example to a batch

A **scalar** is a single number, such as the score 150. A **vector** is an ordered list of numbers. Write the measurements for the first house as a column vector $x=(60,2)^\top$. The superscript $\top$ means transpose: it turns the displayed row into a column. Write the two weights as the column vector $w=(2,15)^\top$. The **dot product** of $x$ and $w$ multiplies entries at matching positions and adds the products. We write it as $x^\top w$. Here the first product combines the floor area with its own weight, and the second does the same for the bedroom count.

A **matrix** arranges numbers in rows and columns. Put one house in each row and one measurement in each column:

```math
X=\begin{bmatrix}60&2\cr80&3\end{bmatrix}.
```

Then $Xw=(150,205)^\top$. To see why, compute the first output from the first row and the second output from the second row. More generally, if $X$ has $n$ rows and $d$ columns and $w$ has $d$ entries, output $i$ is $\sum_{k=1}^d X_{ik}w_k$. Here $i$ identifies the house and $k$ identifies the measurement. The sizes must agree along the measurement dimension because the sum needs one weight for every measurement. A useful interview check is to ask what each free index names. Here the only free index is $i$, so the answer has one entry per house.

![In this least-squares example, the residual is orthogonal to the allowed model direction.](../diagrams/foundation-projection.svg)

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

### Following the shapes through a layer

The most useful habit in tensor code is to follow the shape of an array through every operation. Start with one small batch. Let $X$ hold $B=2$ sequences of $S=3$ tokens, with $D=4$ features per token. Its shape is $(2,3,4)$. A layer multiplies it by a $4\times4$ matrix $W_Q$, and we call the result $Q=XW_Q$.

A library treats the last two axes as ordinary matrices and every earlier axis as a list of separate problems. Here it sees two matrices of shape $3\times4$, one per sequence, and multiplies each by $W_Q$. A $3\times4$ matrix times a $4\times4$ matrix gives a $3\times4$ matrix, so $Q$ has shape $(2,3,4)$. In general,

```math
(B,S,D)\ \text{times}\ (D,D)\quad\text{gives}\quad(B,S,D).
```

The two touching sizes, the last $D$ of $X$ and the first $D$ of $W_Q$, must be equal. They disappear from the result, and we say that this axis is **contracted**. The remaining sizes are copied in order.

Written for a single entry, the same rule is

```math
Q_{bsj}=\sum_{k=1}^{D}X_{bsk}(W_Q)_{kj}.
```

Read it as follows. To get feature $j$ of token $s$ in sequence $b$, walk over the old features $k$ of that same token, multiply each by a weight, and add. The letter $k$ appears only inside the sum, so it is gone from the answer. The letters $b$, $s$ and $j$ appear on the left, so they are the three axes of the answer.

The formula also shows what does *not* happen. The values $b$ and $s$ are the same on both sides, so no token ever reads another token or another sequence. The layer applies one and the same rule to each of the $B\cdot S=6$ token vectors. That has two consequences used later. The work grows with the number of tokens, while the number of weights stays at $D^2=16$. And if the tokens are put in a different order, the outputs simply come out in that same new order.

### Linear and affine layers

Take the rule $f(x)=2x$. Doubling the input doubles the output, and adding two inputs adds the outputs: $f(1+3)=8=f(1)+f(3)$. A function $f$ is **linear** when it always behaves this way, that is, when for all vectors $x,y$ and all numbers $\alpha,\beta$

```math
f(\alpha x+\beta y)=\alpha f(x)+\beta f(y).
```

Multiplying by a matrix, $f(x)=Wx$, has this property, because each output entry is a weighted sum. The converse is also true, and it explains why matrices matter: *every* linear function from $n$ numbers to $m$ numbers is multiplication by some matrix. Let $e_j$ be the vector with a 1 in position $j$ and 0 elsewhere. Any input is $x=x_1e_1+\cdots+x_ne_n$. Linearity gives $f(x)=x_1f(e_1)+\cdots+x_nf(e_n)$. So $f$ is fixed completely by the $n$ vectors $f(e_1),\ldots,f(e_n)$, and placing them side by side as columns gives the matrix. For example, turning the plane by $90^\circ$ counterclockwise sends $(1,0)$ to $(0,1)$ and $(0,1)$ to $(-1,0)$. Its matrix therefore has these two results as columns:

```math
\begin{bmatrix}0&-1\cr1&0\end{bmatrix},\qquad
\begin{bmatrix}0&-1\cr1&0\end{bmatrix}\begin{bmatrix}3\cr1\end{bmatrix}=\begin{bmatrix}-1\cr3\end{bmatrix}.
```

Now take $g(x)=2x+3$. Here $g(1)+g(3)=5+9=14$, but $g(1+3)=11$. The added constant breaks the rule. A linear function must send 0 to 0, since $f(0\cdot x)=0\cdot f(x)$, while $g(0)=3$. A function of the form $Wx+b$ is called **affine**. The vector $b$ is the **bias**. Neural-network libraries call this a linear layer even though, strictly, it is affine.

**Rows or columns.** On paper one usually writes an input as a column $x$ and the layer as $Wx+b$. In code a batch is stored with one example per row. If the rows of $X$ are $x_1^\top,\ldots,x_B^\top$, then the rows of the output are $(Wx_i+b)^\top=x_i^\top W^\top+b^\top$, using the rule $(Wx)^\top=x^\top W^\top$. Stacking them gives

```math
Y=XW^\top+b^\top .
```

This is why `torch.nn.Linear(128, 256)` stores `weight` with shape `(256, 128)`. The stored matrix is the $W$ of the column formula, with one row per output. A batch of shape $(B,128)$ is multiplied by $W^\top$ of shape $(128,256)$ and becomes $(B,256)$. The two formulas describe the same function. When a gradient derived on paper does not fit the code, this transpose is the first thing to check.

The rule $(AB)^\top=B^\top A^\top$, with the order reversed, will be used all through the chapter. Entry $(i,j)$ of $(AB)^\top$ is entry $(j,i)$ of $AB$, which is $\sum_kA_{jk}B_{ki}$. Entry $(i,j)$ of $B^\top A^\top$ is $`\sum_k(B^\top)_{ik}(A^\top)_{kj}=\sum_kB_{ki}A_{jk}`$, the same sum.

### Why layers without an activation fold into one

Suppose a first layer maps a number $x$ to $2x+3$, and a second maps its input $z$ to $4z-1$. Doing one after the other gives $4(2x+3)-1=8x+11$. This is one affine rule again. Two layers have bought nothing that one layer could not do.

The same happens with vectors. Let the first layer take an input $x$ with $d$ entries to $W_1x+b_1$ with $h$ entries. Let the second take that to $m$ outputs with $W_2$ and $b_2$. Substitute the first into the second:

```math
\begin{aligned}
y&=W_2(W_1x+b_1)+b_2\cr
&=W_2(W_1x)+W_2b_1+b_2\cr
&=(W_2W_1)x+(W_2b_1+b_2).
\end{aligned}
```

The second line distributes $W_2$ over the sum. The third uses the fact that matrix products can be grouped either way, $W_2(W_1x)=(W_2W_1)x$. The result is a single affine layer with weight $W_2W_1$, of shape $m\times d$, and bias $W_2b_1+b_2$, with $m$ entries. Folding a third layer into this one works the same way, so any number of affine layers in a row equals one.

An **activation function** placed between the layers prevents this. In the number example, insert $\max(0,z)$ after the first layer.

**Try it.** Can one affine rule reproduce the output of the two layers with $\max(0,z)$ between them, for every real $x$?

**Solution.** When $x\le-3/2$, the first layer gives $2x+3\le0$, the activation returns 0, and the output is $-1$. When $x>-3/2$, the activation changes nothing and the output is $8x+11$. The slope is 0 on the left and 8 on the right. An affine rule has one slope everywhere, so no single affine rule fits both parts.

Stacking plain affine layers can still matter in two ways. If the middle width $h$ is smaller than both $d$ and $m$, the product $W_2W_1$ cannot be an arbitrary matrix, as the section on rank explains. And gradient descent on the two factors follows a different path from gradient descent on one matrix. That second effect is part of the subject called implicit bias in Chapter 12.

### Parameters versus computation

Two different counts describe the size of a layer, and interviews often ask for both. Take the layer $X\mapsto XW$ with $W$ of size $D\times D$ and $D=4096$. It has $D^2=16{,}777{,}216$ parameters, whether the batch holds one token or a million.

Computing one output number takes $D$ multiplications and about $D$ additions, because it is a sum of $D$ products. One token has $D$ outputs, so it costs about $2D^2$ floating-point operations. A batch has $B\cdot S$ tokens, so the total is about $2BSD^2$. With $B=8$ and $S=1024$ this is $2\cdot8192\cdot16{,}777{,}216\approx2.7\times10^{11}$ operations. Halving the batch halves the computation and leaves the parameter count unchanged. Chapters 40 to 44 build on this difference when they plan memory and hardware.

## Products: dot, matrix, elementwise, batched

### The dot product and cosine similarity

For $x,y\in\mathbb R^d$, the dot product is $x^\top y=\sum_{i=1}^dx_iy_i$. The **length** of a vector, also called its Euclidean norm, is $\Vert x\Vert_2=\sqrt{x_1^2+\cdots+x_d^2}=\sqrt{x^\top x}$. This is Pythagoras' rule: the vector $(3,4)$ has length $\sqrt{9+16}=5$.

The dot product also has a geometric meaning. If $\theta$ is the angle between two nonzero vectors, then

```math
x^\top y=\Vert x\Vert_2\thinspace\Vert y\Vert_2\cos\theta .
```

To see why, look at the triangle with sides $x$, $y$ and $x-y$. Multiplying out,

```math
\Vert x-y\Vert_2^2=(x-y)^\top(x-y)=\Vert x\Vert_2^2-2x^\top y+\Vert y\Vert_2^2 .
```

The law of cosines from school geometry says that the same side satisfies $\Vert x-y\Vert_2^2=\Vert x\Vert_2^2+\Vert y\Vert_2^2-2\Vert x\Vert_2\Vert y\Vert_2\cos\theta$. Comparing the two gives the formula. The sign now has a plain reading. A positive dot product means that the vectors point roughly the same way, zero means that they are perpendicular, and a negative one means that they point roughly opposite ways.

Dividing by the lengths leaves only the angle. This is the **cosine similarity**

```math
\cos(x,y)=\frac{x^\top y}{\Vert x\Vert_2\thinspace\Vert y\Vert_2},
```

which always lies between $-1$ and $1$. Take a query $q=(1,1)$ and two items $a=(1,1)$ and $c=(4,1)$. The dot products are $q^\top a=2$ and $q^\top c=5$, so $c$ wins. The cosines are $1$ and $5/(\sqrt2\sqrt{17})\approx0.857$, so $a$ wins. The dot product rewards long vectors, and the cosine ignores length. Neither is always right. If length carries useful information, such as the popularity of an item, dividing it out loses that information.

If both vectors already have length one, the expansion above becomes $\Vert x-y\Vert_2^2=2-2x^\top y$. A larger dot product then means a smaller distance, so ranking by dot product, by cosine and by distance all give the same order. The cosine is undefined when either vector is zero. A retrieval system has to decide what to do with zero vectors, for example leave them out and count them.

### Matrix multiplication in four readings

For $A$ of size $m\times n$ and $B$ of size $n\times p$, the product $C=AB$ has size $m\times p$ and entries

```math
C_{ij}=\sum_{k=1}^{n}A_{ik}B_{kj}.
```

We will use one small example for four ways of reading this formula:

```math
A=\begin{bmatrix}1&2\cr3&4\end{bmatrix},\qquad
B=\begin{bmatrix}5&6\cr7&8\end{bmatrix},\qquad
AB=\begin{bmatrix}19&22\cr43&50\end{bmatrix}.
```

**Entries.** Entry $(i,j)$ is the dot product of row $i$ of $A$ with column $j$ of $B$. The top left entry is $1\cdot5+2\cdot7=19$.

**Columns.** Column $j$ of $AB$ is $A$ applied to column $j$ of $B$, and that is a weighted sum of the columns of $A$. The first column of $AB$ is $5\cdot(1,3)^\top+7\cdot(2,4)^\top=(19,43)^\top$. So every column of $AB$ is built out of the columns of $A$.

**Rows.** In the same way, every row of $AB$ is a weighted sum of the rows of $B$. The first row is $1\cdot(5,6)+2\cdot(7,8)=(19,22)$.

**Outer products.** A column times a row, $uv^\top$, is a full matrix whose entry $(i,j)$ is $u_iv_j$. It is called an **outer product**. The product $AB$ is the sum over $k$ of column $k$ of $A$ times row $k$ of $B$:

```math
\begin{bmatrix}1\cr3\end{bmatrix}\begin{bmatrix}5&6\end{bmatrix}
+\begin{bmatrix}2\cr4\end{bmatrix}\begin{bmatrix}7&8\end{bmatrix}
=\begin{bmatrix}5&6\cr15&18\end{bmatrix}+\begin{bmatrix}14&16\cr28&32\end{bmatrix}
=\begin{bmatrix}19&22\cr43&50\end{bmatrix}.
```

Outer products appear in machine learning whenever two vectors meet to make a matrix. The gradient of a linear layer for one example is an outer product, and so is each term of a covariance matrix.

The order of the factors matters. Here $BA$ has first row $5\cdot(1,2)+6\cdot(3,4)=(23,34)$, which is not the first row of $AB$. Matrix multiplication can be regrouped, $(AB)C=A(BC)$, but in general it cannot be reordered. Regrouping can change the cost a great deal. If $u,v,x$ are vectors with $n$ entries, computing $(uv^\top)x$ first builds $n^2$ numbers, while $u(v^\top x)$ needs one dot product and one scaling, about $3n$ operations. Efficient forms of attention use exactly this trick.

The **elementwise** product, also called the Hadamard product, multiplies matching entries and is a different operation. In Python, `A * B` is the elementwise product and `A @ B` is the matrix product. For the example, `A * B` has entries 5, 12, 21, 32. Mixing up the two raises no error when the shapes happen to fit.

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

### Strides, views and copies

Memory is one long line of numbered positions. A matrix has two axes, so the library needs a rule that turns a row and a column into one position. Store the matrix

```math
M=\begin{bmatrix}10&11&12\cr20&21&22\end{bmatrix}
```

row after row. Memory then holds 10, 11, 12, 20, 21, 22 at positions 0 to 5. Counting rows and columns from 0, as code does, entry $(i,j)$ sits at position $3i+j$. Moving down one row skips 3 positions, and moving right one column skips 1. These two skips, $(3,1)$, are the **strides**.

A transpose can now be made without moving any number. Give the same memory the shape $(3,2)$ and swap the strides to $(1,3)$. Entry $(2,1)$ of the transpose is read at position $2\cdot1+1\cdot3=5$, where the value 22 is stored. That is entry $(1,2)$ of the original, as it should be. An array that reuses another array's memory in this way is called a **view**.

For any number of axes, if the first entry sits at position $o$ and axis $j$ has stride $s_j$, then the entry with indices $(i_0,\ldots,i_{k-1})$ sits at

```math
o+i_0s_0+i_1s_1+\cdots+i_{k-1}s_{k-1}.
```

An array is **contiguous** when walking through it row by row visits the memory positions in order without jumps. The matrix $M$ is contiguous. Its transpose is not, because reading it row by row visits positions 0, 3, 1, 4, 2, 5.

This explains some familiar errors in PyTorch. The function `view` only reinterprets memory, so it fails when no strides can describe the new shape, for example when a transposed matrix is flattened. The function `reshape` copies the data when it has to. The function `contiguous()` returns the same tensor if the layout is already in order and a reordered copy otherwise. It also explains two silent errors. Changing a view changes the original, because the memory is shared. And low-level code that assumes position "row times width plus column" reads wrong values if it is handed a transposed view.

## Vector spaces, bases, and the four subspaces

### Combinations, span and independence

A **linear combination** of vectors multiplies each by a number and adds the results. From $v_1=(1,0,1)$ and $v_2=(0,1,1)$ we can make $2v_1+3v_2=(2,3,5)$. The set of everything that can be made this way is the **span** of the vectors:

```math
\mathrm{span}(v_1,\ldots,v_k)=\lbrace\alpha_1v_1+\cdots+\alpha_kv_k:\ \alpha_1,\ldots,\alpha_k\in\mathbb R\rbrace .
```

The span of these two vectors is the set of all $(a,b,a+b)$. It is a flat sheet through the origin inside three-dimensional space. The vector $(1,1,0)$ is not in it, since its third entry is not the sum of the first two.

A **subspace** is a set of vectors that contains 0 and that you cannot leave by adding its members or multiplying them by numbers. Every span is a subspace. A line or plane that misses the origin is not one, because multiplying a member by 0 leaves the set. More generally a **vector space** is any collection of objects that can be added and scaled by the usual rules of arithmetic. Lists of $d$ numbers form one, called $\mathbb R^d$. So do the matrices of a fixed shape and the functions on an interval, and the ideas below apply to all of them.

Now add a third vector $v_3=(2,3,5)$. It is already $2v_1+3v_2$, so it adds nothing to the span. We call the three vectors **linearly dependent**. Moving everything to one side, $2v_1+3v_2-v_3=0$. Vectors are **linearly independent** when this is impossible, that is, when

```math
\alpha_1v_1+\cdots+\alpha_kv_k=0\quad\text{only if}\quad\alpha_1=\cdots=\alpha_k=0 .
```

The two descriptions agree. If some $\alpha_j$ is not zero, we can divide by it and write $v_j$ using the others, so $v_j$ is redundant. In a data set the same thing appears as a redundant feature, for example a price in euros next to the same price in cents.

### Bases, dimension and coordinates

A **basis** of a space is an independent list of vectors whose span is the whole space. It has no gaps and nothing to spare. The vectors $(1,0)$ and $(0,1)$ form the standard basis of the plane. So do $b_1=(1,1)$ and $b_2=(1,-1)$. Three vectors in the plane are never a basis, since one is redundant, and one vector spans only a line.

Every vector can be written in a basis in exactly one way. If there were two ways, $\sum_i\alpha_ib_i=\sum_i\beta_ib_i$, then $\sum_i(\alpha_i-\beta_i)b_i=0$, and independence forces $\alpha_i=\beta_i$ for every $i$. These numbers are the **coordinates** of the vector in that basis.

**All bases of a space have the same number of vectors.** This number is the **dimension**. The proof shows that an independent list can never be longer than a list that spans. Let $u_1,\ldots,u_m$ span the space and let $v_1,\ldots,v_k$ be independent. We exchange the $u$ vectors for the $v$ vectors one at a time, always keeping a list that spans.

First, write $v_1$ using the $u$ vectors. Not all coefficients are zero, because $v_1\ne0$. Say that $u_1$ has a nonzero coefficient. Then we can solve that equation for $u_1$ and write it with $v_1$ and the other $u$ vectors. So $v_1,u_2,\ldots,u_m$ still spans.

Next, write $v_2$ using this new list. At least one of the remaining $u$ vectors must have a nonzero coefficient. Otherwise $v_2$ would be a multiple of $v_1$, which independence forbids. Exchange that $u$ for $v_2$. Continue in the same way. Each of the $k$ steps uses up one of the $m$ original vectors, and the step can never fail, so there must be at least as many $u$ vectors as $v$ vectors: $k\le m$.

If we have two bases, each is independent and each spans. Applying the result both ways gives $k\le m$ and $m\le k$, so $k=m$. $\square$

A useful consequence answers a common interview question. The span of $n$ vectors in $\mathbb R^d$ has dimension at most $\min(n,d)$, and it is smaller when some of the vectors are redundant.

### Changing the basis

Coordinates depend on the basis, although the vector does not. Take $x=(3,1)$. In the basis $b_1=(1,1)$, $b_2=(1,-1)$ we have $x=2b_1+1b_2$, so its new coordinates are $(2,1)$. Put the basis vectors in the columns of a matrix $P$. Then $x=Pc$, where $c$ holds the new coordinates, and so $c=P^{-1}x$:

```math
P=\begin{bmatrix}1&1\cr1&-1\end{bmatrix},\qquad
P\begin{bmatrix}2\cr1\end{bmatrix}=\begin{bmatrix}3\cr1\end{bmatrix}.
```

The matrix $P^{-1}$ is the **inverse** of $P$, the matrix that undoes it: $P^{-1}P=PP^{-1}=I$. Here $I$ is the identity matrix, with ones on the diagonal and zeros elsewhere, so that $Ix=x$.

A matrix that describes a function also changes when the basis changes. Consider

```math
A=\begin{bmatrix}2&1\cr1&2\end{bmatrix}.
```

It sends $b_1$ to $(3,3)=3b_1$ and $b_2$ to $(1,-1)=b_2$. In the new coordinates the function is therefore very simple: multiply the first coordinate by 3 and keep the second. Check it on $x$. The coordinates $(2,1)$ become $(6,1)$, which is $6b_1+b_2=(7,5)$, and directly $Ax=(2\cdot3+1,3+2\cdot1)=(7,5)$.

In general, to apply $A$ in new coordinates, translate back to the old ones with $P$, apply $A$, and translate forward with $P^{-1}$. The matrix in the new basis is

```math
P^{-1}AP .
```

Two matrices related in this way are called **similar**. They describe the same function in different coordinates. Much of this chapter is a search for the basis in which a matrix becomes diagonal, as it did here.

There is a lesson for learned representations. Let $R$ be a rotation, so $R^\top R=I$. If every embedding $x$ is replaced by $Rx$, all its coordinates change, but $(Rx)^\top(Ry)=x^\top R^\top Ry=x^\top y$. All dot products, lengths and distances stay the same. A model that uses embeddings only through dot products cannot tell the two versions apart. So a single embedding coordinate usually has no meaning of its own.

### Column space and null space

A matrix is a function, so we can ask two questions about it. What outputs can it produce? Which inputs does it lose? Take

```math
A=\begin{bmatrix}1&2&3\cr2&4&6\end{bmatrix},\qquad
Ax=x_1\begin{bmatrix}1\cr2\end{bmatrix}+x_2\begin{bmatrix}2\cr4\end{bmatrix}+x_3\begin{bmatrix}3\cr6\end{bmatrix}.
```

The outputs are combinations of the columns. All three columns are multiples of $(1,2)$, so every output lies on that one line, although the outputs have two entries. The set of all outputs is the **column space** $\mathcal C(A)$. Its dimension is the **rank** of $A$, which is 1 here.

The inputs with $Ax=0$ form the **null space** $\mathcal N(A)$. Both rows give the same condition, $x_1+2x_2+3x_3=0$. We may choose $x_2$ and $x_3$ freely, and then $x_1=-2x_2-3x_3$. Choosing $(x_2,x_3)=(1,0)$ and then $(0,1)$ gives the basis $(-2,1,0)$ and $(-3,0,1)$. The null space has dimension 2.

The input has 3 dimensions. One survives in the output, two are lost, and $1+2=3$. This always holds.

**Rank–nullity theorem.** If $A$ has $n$ columns, then $\mathrm{rank}(A)+\dim\mathcal N(A)=n$.

**Proof.** Let $z_1,\ldots,z_k$ be a basis of the null space. Add vectors $w_1,\ldots,w_r$ until we have a basis of the whole input space $\mathbb R^n$, so $k+r=n$. We must show that the rank is $r$. We do this by showing that $Aw_1,\ldots,Aw_r$ is a basis of the column space.

They span it. Any input is $x=\sum_i\alpha_iz_i+\sum_j\beta_jw_j$. Applying $A$ removes the first sum, because $Az_i=0$. What is left is $Ax=\sum_j\beta_jAw_j$.

They are independent. Suppose $\sum_j\beta_jAw_j=0$. Then $A(\sum_j\beta_jw_j)=0$, so $\sum_j\beta_jw_j$ lies in the null space and can be written with the $z_i$. That gives a combination of the full basis equal to zero, so every coefficient is zero, in particular every $\beta_j$. $\square$

In a network, this says what a bottleneck costs. A layer from $n=100$ inputs to $r=10$ outputs has a null space of dimension at least 90. Two inputs that differ by a null-space vector produce exactly the same output, and nothing after this layer can tell them apart.

### The four subspaces

Transposing gives two more subspaces. The **row space** is the span of the rows, $\mathcal C(A^\top)$, and the **left null space** is $\mathcal N(A^\top)$. In the example the row space is the line through $(1,2,3)$, and the left null space is the line through $(2,-1)$, since $`2\cdot\text{row}_1-\text{row}_2=0`$.

The equation $Ax=0$ says that the dot product of $x$ with every row is zero. Then its dot product with every combination of rows is zero too. So the null space consists of exactly the vectors perpendicular to the whole row space. Check: $(-2,1,0)\cdot(1,2,3)=-2+2+0=0$. We say that the two subspaces are **orthogonal complements** in the input space. Applying the same argument to $A^\top$, the left null space is the orthogonal complement of the column space in the output space. That fact will give us least squares.

### Rank from several sides

The dimension of the row space always equals the dimension of the column space, so "row rank equals column rank". Here is a short proof. Let the column rank be $r$. Put a basis of the column space into the columns of an $m\times r$ matrix $C$. Every column of $A$ is a combination of these, so $A=CR$ for some $r\times n$ matrix $R$. Now read the same product by rows: every row of $A$ is a combination of the $r$ rows of $R$. So the row space has dimension at most $r$. Applying this to $A^\top$ gives the inequality in the other direction, and the two are equal. For the example,

```math
\begin{bmatrix}1&2&3\cr2&4&6\end{bmatrix}=\begin{bmatrix}1\cr2\end{bmatrix}\begin{bmatrix}1&2&3\end{bmatrix}.
```

This also shows what low rank means in practice. A matrix of rank $r$ is one that can be stored as an $m\times r$ factor times an $r\times n$ factor.

Later sections add two ways to compute the rank. It is the number of nonzero pivots after elimination, and it is the number of nonzero singular values. The second is the one to use with measured or rounded numbers. Change the last entry of the example from 6 to 6.000001. The exact rank jumps from 1 to 2, although nothing of importance happened. The singular values show it plainly: one is large and the other is almost zero.

Two inequalities appear constantly:

```math
\mathrm{rank}(AB)\le\min(\mathrm{rank}A,\mathrm{rank}B),\qquad
\mathrm{rank}(A+B)\le\mathrm{rank}A+\mathrm{rank}B .
```

For the product, the columns of $AB$ are combinations of the columns of $A$, so the rank is at most $\mathrm{rank}A$. The rows of $AB$ are combinations of the rows of $B$, so it is also at most $\mathrm{rank}B$. For the sum, every column of $A+B$ is made from a basis of $\mathcal C(A)$ together with a basis of $\mathcal C(B)$, and these contain $\mathrm{rank}A+\mathrm{rank}B$ vectors in total. The sum rule gives a useful corollary: one outer product $uv^\top$ has rank at most 1, so a sum of $k$ of them has rank at most $k$. A covariance matrix estimated from 50 centred examples has rank at most 49, however many features there are.

### Low-rank corrections and LoRA

Suppose a layer has a weight matrix of size $4096\times4096$, about 16.8 million numbers, and we want to adapt it to a new task cheaply. Low-Rank Adaptation, or **LoRA**, keeps the learned weight $W_0$ fixed and trains only a correction of the form

```math
\Delta W=BA,\qquad B\in\mathbb R^{d\times r},\quad A\in\mathbb R^{r\times d}.
```

The factor $A$ squeezes a $d$-entry input to $r$ entries, and $B$ expands these to $d$ entries again. The correction has rank at most $r$, because every output is a combination of the $r$ columns of $B$. It needs $rd+dr=2dr$ numbers. With $d=4096$ and $r=16$ that is $131{,}072$, which is 128 times fewer than $16{,}777{,}216$.

Gradients and optimizer state are needed only for the two factors. The original weights must still be stored and applied. Only the *correction* has low rank. The adapted layer $W_0+BA$ can have full rank.

### When does a linear system have a solution?

The system $Ax=b$ asks which combination of the columns of $A$ gives $b$. That view answers both basic questions at once. A solution exists exactly when $b$ lies in the column space. If $x_0$ is one solution, then $x_0+z$ is another for every $z$ in the null space, because $A(x_0+z)=b+0$. Conversely, two solutions differ by a null-space vector, because $A(x-x_0)=b-b=0$. So the solution is unique exactly when the null space contains only 0, which means that the columns are independent.

Small systems show each case. The equations $x+2y=5$ and $3x+4y=11$ have one solution, $(1,2)$. The equations $x+2y=3$ and $2x+4y=6$ say the same thing twice, so there are infinitely many solutions, $(3,0)+t(-2,1)$. The equations $x+2y=3$ and $2x+4y=7$ contradict each other, so there are none.

The shape of $A$ tells us what to expect. With as many equations as unknowns and full rank, there is exactly one solution for every $b$. With more equations than unknowns ($m>n$, a **tall** matrix), the column space is smaller than the output space. Typical data then has no exact solution, and we look for the closest one, which is least squares. With fewer equations than unknowns ($m< n$, a **wide** matrix), the null space has dimension at least $n-m$. If there is a solution at all, there are infinitely many, and we need a rule for choosing one. A common rule takes the shortest, as the section on the pseudoinverse shows. This is also the situation of a model with more parameters than training examples.

## Solving a system by elimination

### Elimination by hand

School algebra solves a system by subtracting multiples of one equation from another until one unknown is left. Computers do the same, and the method is called **Gaussian elimination**. Take

```math
\begin{bmatrix}2&1&1\cr4&3&3\cr8&7&9\end{bmatrix}\begin{bmatrix}x_1\cr x_2\cr x_3\end{bmatrix}=\begin{bmatrix}4\cr10\cr24\end{bmatrix}.
```

First remove $x_1$ from rows 2 and 3. Subtract 2 times row 1 from row 2, since $4/2=2$. Subtract 4 times row 1 from row 3, since $8/2=4$. The new rows are $(0,1,1)$ with right-hand side $10-2\cdot4=2$, and $(0,3,5)$ with right-hand side $24-4\cdot4=8$. Then remove $x_2$ from row 3 by subtracting 3 times the new row 2. This leaves $(0,0,2)$ with right-hand side $8-3\cdot2=2$. The system is now

```math
\begin{bmatrix}2&1&1\cr0&1&1\cr0&0&2\end{bmatrix}\begin{bmatrix}x_1\cr x_2\cr x_3\end{bmatrix}=\begin{bmatrix}4\cr2\cr2\end{bmatrix}.
```

A matrix with zeros below the diagonal is **upper triangular**, and such a system is solved from the bottom up. The last row gives $x_3=1$. The second gives $x_2=2-1=1$. The first gives $2x_1=4-1-1$, so $x_1=1$. This is **back substitution**.

The diagonal entries we divided by, here 2, 1 and 2, are the **pivots**. If a pivot position holds zero, we exchange its row with a lower one. If every entry available in that column is zero, the column gives no pivot. The number of nonzero pivots is the rank, because each step only replaces rows by combinations of rows that can be undone, and that leaves the row space unchanged.

### The LU factorization

Elimination can be recorded so that it never has to be repeated. Write the multipliers 2, 4 and 3 below the diagonal of a matrix $L$ with ones on the diagonal, and call the final triangular matrix $U$. Then $A=LU$:

```math
\begin{bmatrix}1&0&0\cr2&1&0\cr4&3&1\end{bmatrix}
\begin{bmatrix}2&1&1\cr0&1&1\cr0&0&2\end{bmatrix}
=\begin{bmatrix}2&1&1\cr4&3&3\cr8&7&9\end{bmatrix}.
```

To see why, read the product by rows. Row 3 of the product is 4 times row 1 of $U$, plus 3 times row 2 of $U$, plus row 3 of $U$. That adds back exactly what elimination subtracted.

For a new right-hand side $b$, solve $Ly=b$ from the top down and then $Ux=y$ from the bottom up. With $b=(4,10,24)$ the first step gives $y=(4,2,2)$, the right-hand side we found by hand. The factorization of an $n\times n$ matrix costs about $2n^3/3$ operations. Each extra right-hand side costs about $2n^2$, because each of the two triangular solves needs about $n^2$. So one factors once and reuses the factors.

**What about the inverse?** A square matrix $A$ has an **inverse** $A^{-1}$, with $A^{-1}A=AA^{-1}=I$, exactly when it has full rank. Only one matrix can play this role: if $B$ and $C$ are both inverses, then $B=B(AC)=(BA)C=C$. For a $2\times2$ matrix,

```math
\begin{bmatrix}a&b\cr c&d\end{bmatrix}^{-1}=\frac{1}{ad-bc}\begin{bmatrix}d&-b\cr-c&a\end{bmatrix}\qquad\text{if }ad-bc\ne0,
```

which you can check by multiplying. For larger matrices, column $j$ of the inverse is the solution of $Ax=e_j$, so computing the inverse means solving $n$ systems. If you want the solution of one system, this is wasted work and it adds rounding error. The habit to show in an interview is to write $A^{-1}b$ on the board and call a solver in the code. Two rules are used often: $(AB)^{-1}=B^{-1}A^{-1}$ and $(A^\top)^{-1}=(A^{-1})^\top$. For the first, multiply: $B^{-1}A^{-1}AB=B^{-1}B=I$.

### Small pivots and row exchanges

A computer rounds every number to a fixed number of digits, about 16 in the usual double precision. This makes a very small pivot dangerous even though it is not zero. Take

```math
A=\begin{bmatrix}\epsilon&1\cr1&1\end{bmatrix},\qquad b=\begin{bmatrix}1\cr2\end{bmatrix},\qquad\epsilon=10^{-20}.
```

The true solution is extremely close to $(1,1)$. Elimination with the pivot $\epsilon$ uses the multiplier $1/\epsilon=10^{20}$. The second row becomes $(0,\ 1-10^{20})$ with right-hand side $2-10^{20}$. After rounding, both numbers are $-10^{20}$: the 1 and the 2 are lost. Back substitution then gives $x_2=1$ and $x_1=(1-1)/\epsilon=0$, which is completely wrong.

Now exchange the two rows first. The pivot is 1 and the multiplier is $10^{-20}$. The second row becomes $(0,\ 1-10^{-20})$ with right-hand side $1-2\cdot10^{-20}$, and both round to 1. So $x_2=1$ and $x_1=2-1=1$, which is correct.

**Partial pivoting** does this at every step. It looks down the current column and moves the entry of largest absolute value into the pivot position. Every multiplier then has size at most 1. The row exchanges are recorded in a **permutation matrix** $P$, which is the identity matrix with its rows reordered, and the result is $PA=LU$. To solve $Ax=b$, reorder the right-hand side in the same way: solve $Ly=Pb$, then $Ux=y$. One detail is often forgotten. When a later step exchanges two rows, the multipliers already stored in those rows of $L$ must be exchanged too.

Pivoting controls the error of the *method*. It cannot repair a system whose answer is itself very sensitive to small changes in the data. That is a property of the problem, called conditioning, and it has its own section below. There are also artificial matrices for which the entries grow a lot even with partial pivoting, although this is rarely seen in practice.

The routine below is for teaching. It accepts a square matrix of finite real numbers and stops only when a pivot is exactly zero. It does not decide whether a nearly singular matrix from noisy data should be trusted.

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

The first check confirms the failure without pivoting and the correct answer with it. The random checks compare our factors with the original matrix and our solutions with NumPy's.

**Exercise 1.LU1.** A later pivot exchanges rows $k$ and $j$, but an implementation exchanges them only in $U$. Why can $PA=LU$ fail?

**Solution.** The multipliers already stored in $L$ describe what was subtracted from each of those rows. If the rows trade places in $U$ and the multipliers stay behind, each row is rebuilt with the other row's multipliers. Exchange the earlier columns of the two rows of $L$ as well, and update the permutation used for every right-hand side.

## Inner products, norms, and orthogonality

### The Cauchy–Schwarz inequality

Two vectors are **orthogonal**, or perpendicular, when $x^\top y=0$. The dot product is also called the Euclidean **inner product**. The most used inequality about it says that a dot product can never exceed the product of the lengths.

**Cauchy–Schwarz inequality.** For all vectors, $|x^\top y|\le\Vert x\Vert_2\Vert y\Vert_2$. Equality holds exactly when one vector is a multiple of the other.

For $x=(1,2)$ and $y=(3,1)$, the left side is 5 and the right side is $\sqrt5\sqrt{10}\approx7.07$.

**Proof.** If $y=0$, both sides are 0. Otherwise use the fact that a squared length is never negative. For every number $t$,

```math
0\le\Vert x-ty\Vert_2^2=\Vert x\Vert_2^2-2t\thinspace x^\top y+t^2\Vert y\Vert_2^2 .
```

Choose the $t$ that makes the right side smallest. Its derivative in $t$ is $-2x^\top y+2t\Vert y\Vert_2^2$, which is zero at $t=x^\top y/\Vert y\Vert_2^2$. Put this value in. The second term becomes $-2(x^\top y)^2/\Vert y\Vert_2^2$ and the third becomes $+(x^\top y)^2/\Vert y\Vert_2^2$, so

```math
0\le\Vert x\Vert_2^2-\frac{(x^\top y)^2}{\Vert y\Vert_2^2}.
```

Multiply by $\Vert y\Vert_2^2$, move the last term to the left, and take square roots. Equality means that $\Vert x-ty\Vert_2=0$ for that $t$, so $x=ty$. $\square$

This inequality is why a cosine similarity never leaves $[-1,1]$. It also answers a standard question: which unit vector $u$ has the largest dot product with a given $x\ne0$? No unit vector can exceed $\Vert x\Vert_2$, and $u=x/\Vert x\Vert_2$ reaches it. So the best choice points along $x$. The same argument shows that the gradient is the direction of steepest ascent.

### Vector norms

A **norm** measures the size of a vector. Take $x=(3,-4)$. Adding the absolute values gives $\Vert x\Vert_1=7$. The ordinary length is $\Vert x\Vert_2=5$. The largest absolute value is $\Vert x\Vert_\infty=4$. In general

```math
\Vert x\Vert_1=\sum_i|x_i|,\qquad\Vert x\Vert_2=\sqrt{\sum_ix_i^2},\qquad\Vert x\Vert_\infty=\max_i|x_i| .
```

These are the cases $p=1$, $p=2$ and $p\to\infty$ of $\Vert x\Vert_p=(\sum_i|x_i|^p)^{1/p}$ with $p\ge1$. To be called a norm, a measure of size must satisfy three rules. It is positive except for the zero vector. Scaling a vector by $\alpha$ scales its size by $|\alpha|$. And the **triangle inequality** holds: $\Vert x+y\Vert\le\Vert x\Vert+\Vert y\Vert$, so a detour is never shorter than the direct way.

For the Euclidean norm the triangle inequality follows from Cauchy–Schwarz:

```math
\Vert x+y\Vert_2^2=\Vert x\Vert_2^2+2x^\top y+\Vert y\Vert_2^2\le\Vert x\Vert_2^2+2\Vert x\Vert_2\Vert y\Vert_2+\Vert y\Vert_2^2=(\Vert x\Vert_2+\Vert y\Vert_2)^2 .
```

The so-called $\ell_0$ norm, which counts the nonzero entries, is not a norm. Doubling a vector does not double the count.

A **metric** measures the distance between two points. Every norm gives one, $\Vert x-y\Vert$. The reverse is not true. The rule "distance 1 between any two different points" is a valid metric, but doubling both points does not double their distance, so no norm produces it.

The three norms never disagree by more than a factor that depends on the number of entries $d$:

```math
\Vert x\Vert_\infty\le\Vert x\Vert_2\le\sqrt d\thinspace\Vert x\Vert_\infty,\qquad
\Vert x\Vert_2\le\Vert x\Vert_1\le\sqrt d\thinspace\Vert x\Vert_2 .
```

Take them one at a time. The largest square is at most the sum of all squares, and that sum is at most $d$ times the largest square. This is the first pair. Squaring $\Vert x\Vert_1$ gives all the squares plus nonnegative cross terms, so $\Vert x\Vert_1\ge\Vert x\Vert_2$. The last inequality is Cauchy–Schwarz for the vector of absolute values and the vector of ones, whose length is $\sqrt d$.

The factor $\sqrt d$ is large for images. Change every value of a $224\times224\times3$ image by $\epsilon=8/255\approx0.031$. The largest change is only 0.031. But there are $d=150{,}528$ values, so the Euclidean length of the change is $0.031\cdot\sqrt{150{,}528}\approx12.2$. A limit on one norm therefore allows very different attacks from a limit on another (Chapter 57).

### Why the choice of norm matters in regularization

Regularization adds a penalty on the size of the weights to the loss. Follow one weight, $w=0.5$, with learning rate $\eta=0.1$ and penalty strength $\lambda=1$, and ignore the data for a moment.

With the penalty $\lambda w^2$, the derivative is $2\lambda w$, and each step multiplies the weight by $1-2\eta\lambda=0.8$. The values are 0.5, 0.4, 0.32, 0.256 and so on. The pull weakens as the weight shrinks, so it never reaches zero.

With the penalty $\lambda|w|$, the derivative for $w>0$ is the constant $\lambda$, and each step subtracts $\eta\lambda=0.1$. The values are 0.5, 0.4, 0.3, 0.2, 0.1, 0. The pull is as strong for a small weight as for a large one, so it can reach zero. At zero the derivative does not exist. A small push from the data, less than $\lambda$ in size, is then not enough to move the weight away again.

So the $\ell_1$ penalty can remove features entirely, while the squared $\ell_2$ penalty shrinks all of them. Chapter 7 gives the exact update, called soft thresholding, and the geometric picture.

### The size of a matrix

There are two natural ways to measure a matrix. One treats it as a long list of numbers. The other asks how much it can stretch a vector. Take

```math
A=\begin{bmatrix}2&1\cr1&2\end{bmatrix}.
```

The **Frobenius norm** is the Euclidean length of the list of entries, $\Vert A\Vert_F=\sqrt{4+1+1+4}=\sqrt{10}\approx3.16$.

The **spectral norm** is the largest stretch:

```math
\Vert A\Vert_2=\max_{\Vert x\Vert_2=1}\Vert Ax\Vert_2 .
```

The unit vector $(1,0)$ goes to $(2,1)$, of length 2.24. The unit vector $(1,1)/\sqrt2$ goes to $(3,3)/\sqrt2$, of length 3. This is the largest possible stretch, so $\Vert A\Vert_2=3$. By definition $\Vert Ax\Vert_2\le\Vert A\Vert_2\Vert x\Vert_2$ for every $x$. Applying this twice gives $\Vert AB\Vert_2\le\Vert A\Vert_2\Vert B\Vert_2$, which is how one bounds the output of several layers.

Later we will see that every matrix has a list of nonnegative **singular values** $\sigma_1\ge\sigma_2\ge\cdots$, the stretches along a set of perpendicular input directions. For this $A$ they are 3 and 1. All the common matrix norms can be read from them. The spectral norm is the largest, 3. The Frobenius norm is $\sqrt{\sum_i\sigma_i^2}=\sqrt{9+1}$. The **nuclear norm** is their sum, $\Vert A\Vert_\ast=4$. From this follows

```math
\Vert A\Vert_2\le\Vert A\Vert_F\le\sqrt{\mathrm{rank}A}\thinspace\Vert A\Vert_2,
```

because the sum of squares contains the largest square and has only $\mathrm{rank}A$ nonzero terms. Penalizing the nuclear norm pushes singular values to exactly zero, for the same reason that the $\ell_1$ norm pushes weights to zero. It therefore favours matrices of low rank.

### The trace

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

A line is the simplest case. In general we have a subspace $S$ and want the point $\hat x$ of $S$ that is closest to $x$. The rule is the same as for the line.

**The closest point is the one whose residual $r=x-\hat x$ is perpendicular to all of $S$.**

First suppose that $r$ is perpendicular to $S$, and compare with any other point $y$ in $S$. The step $y-\hat x$ stays inside $S$, so it is perpendicular to $r$. Pythagoras' rule applies to the right triangle with these two sides:

```math
\Vert x-y\Vert_2^2=\Vert r-(y-\hat x)\Vert_2^2=\Vert r\Vert_2^2+\Vert y-\hat x\Vert_2^2 .
```

The distance grows by the last term, which is positive unless $y=\hat x$. So $\hat x$ is the closest point, and there is only one.

Conversely, suppose that $r$ is not perpendicular to $S$. Then some direction $u$ in $S$ has $u^\top r>0$. Take a small step $\epsilon u$ from $\hat x$. The new squared distance is $\Vert r\Vert^2-2\epsilon u^\top r+\epsilon^2\Vert u\Vert^2$. For small $\epsilon$ the middle term is larger than the last one, so the distance has become smaller. Then $\hat x$ was not the closest point.

**A formula with perpendicular unit vectors.** Vectors are **orthonormal** when each has length one and any two are perpendicular. Put an orthonormal basis of $S$ in the columns of a matrix $Q$. The entries of $Q^\top Q$ are the dot products of the columns, so $Q^\top Q=I$. The closest point is $Qc$ for some coefficients $c$. Its residual must be perpendicular to every column: $Q^\top(x-Qc)=0$. This gives $c=Q^\top x$ and

```math
\hat x=QQ^\top x .
```

In words: measure $x$ along each basis direction with a dot product, then add up those pieces. As an example, project $x=(1,2,2)$ onto the plane with orthonormal basis $q_1=(1,1,1)/\sqrt3$ and $q_2=(-1,0,1)/\sqrt2$. The dot products are $5/\sqrt3$ and $1/\sqrt2$. So

```math
\hat x=\tfrac{5}{3}(1,1,1)+\tfrac12(-1,0,1)=\left(\tfrac76,\ \tfrac53,\ \tfrac{13}6\right).
```

The residual is $(-\tfrac16,\tfrac13,-\tfrac16)$. Its dot product with $(1,1,1)$ is 0, and with $(-1,0,1)$ it is also 0.

**A formula with any basis.** If the columns of $A$ form a basis of $S$ that is not orthonormal, write $\hat x=Ac$. The condition $A^\top(x-Ac)=0$ becomes $A^\top Ac=A^\top x$, so

```math
\hat x=Px,\qquad P=A(A^\top A)^{-1}A^\top .
```

The same plane is spanned by $(1,1,1)$ and $(0,1,2)$, since $(-1,0,1)=(0,1,2)-(1,1,1)$. Both formulas give the same matrix,

```math
P=\frac16\begin{bmatrix}5&2&-1\cr2&2&2\cr-1&2&5\end{bmatrix}.
```

**Properties of $P$.** Projecting a second time changes nothing, because the point is already in $S$, so $P^2=P$. A matrix with this property is called **idempotent**. The formula also shows $P^\top=P$. Both are needed. The matrix $`\begin{bmatrix}1&1\cr0&0\end{bmatrix}`$ is idempotent but not symmetric. It sends $(x_1,x_2)$ to $(x_1+x_2,0)$. The result lies on the horizontal axis, but the movement is slanted, not perpendicular to the axis. This is an **oblique** projection.

The trace of $P$ equals the dimension of $S$, because $\mathrm{tr}(QQ^\top)=\mathrm{tr}(Q^\top Q)=\mathrm{tr}(I_k)=k$. In the example the diagonal adds to $(5+2+5)/6=2$. In linear regression, the matrix that turns the targets into the fitted values is such a projection, and its trace counts the fitted parameters. The phrase "effective degrees of freedom" extends this count to other smoothing methods.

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

### Why software does not invert $A^\top A$

The formula $x^\ast=(A^\top A)^{-1}A^\top b$ describes the answer. It is not a good way to compute it. The reason is that forming $A^\top A$ squares the difficulty of the problem.

Take a matrix with two columns that are almost parallel,

```math
A=\begin{bmatrix}1&1\cr\delta&0\cr0&\delta\end{bmatrix},\qquad
A^\top A=\begin{bmatrix}1+\delta^2&1\cr1&1+\delta^2\end{bmatrix},\qquad\delta=10^{-9}.
```

The columns are independent, and the computer stores $\delta$ without trouble. But $\delta^2=10^{-18}$, and in double precision $1+10^{-18}$ rounds to 1. The computed $A^\top A$ is a matrix of four ones. It is singular, and the information that separated the two columns has been lost before the solver even starts.

The **condition number** $\kappa(A)$, defined below, measures this sensitivity. Roughly, a condition number of $10^k$ can cost $k$ digits. We will prove that $\kappa(A^\top A)=\kappa(A)^2$. With $\kappa(A)=10^6$, a method that works on $A$ may lose about 6 of the 16 digits, while one that works on $A^\top A$ may lose about 12. These are worst cases. Many right-hand sides do better. Methods that work on $A$ itself are the QR factorization, described next, and the singular value decomposition. Library functions use them for you:

```python
# fragment: a usage pattern, not a standalone script
import numpy as np
x = np.linalg.solve(A, b)                      # square, nonsingular
x_ls, *_ = np.linalg.lstsq(A, b, rcond=None)   # least squares via SVD
# PyTorch: torch.linalg.solve(A, b); torch.linalg.lstsq(A, b).solution
```

### Gram–Schmidt and the QR factorization

The projection formula was simplest with orthonormal columns. **Gram–Schmidt** turns any independent columns into orthonormal ones with the same span. It takes the columns in order. From each, it subtracts the parts that lie along the directions already found, and scales what is left to length one.

Use the least-squares matrix, with columns $a_1=(1,1,1)$ and $a_2=(0,1,2)$. The first has length $\sqrt3$, so $q_1=(1,1,1)/\sqrt3$. The part of $a_2$ along $q_1$ has size $q_1^\top a_2=3/\sqrt3=\sqrt3$. Subtract it: $u_2=(0,1,2)-\sqrt3\thinspace q_1=(-1,0,1)$. Its length is $\sqrt2$, so $q_2=(-1,0,1)/\sqrt2$. This is the basis we used in the projection example.

Going backwards, $a_1=\sqrt3\thinspace q_1$ and $a_2=\sqrt3\thinspace q_1+\sqrt2\thinspace q_2$. In matrix form this is $A=QR$:

```math
\begin{bmatrix}1&0\cr1&1\cr1&2\end{bmatrix}
=\begin{bmatrix}1/\sqrt3&-1/\sqrt2\cr1/\sqrt3&0\cr1/\sqrt3&1/\sqrt2\end{bmatrix}
\begin{bmatrix}\sqrt3&\sqrt3\cr0&\sqrt2\end{bmatrix}.
```

The matrix $R$ is upper triangular, because column $k$ uses only the directions $q_1,\ldots,q_k$. In general

```math
u_k=a_k-\sum_{j< k}(q_j^\top a_k)q_j,\qquad q_k=\frac{u_k}{\Vert u_k\Vert_2},\qquad
R_{jk}=q_j^\top a_k\ (j< k),\quad R_{kk}=\Vert u_k\Vert_2 .
```

**Least squares with QR.** The normal equations $A^\top Ax=A^\top b$ become $R^\top Q^\top QRx=R^\top Q^\top b$. Since $Q^\top Q=I$ and $R^\top$ can be cancelled, this is

```math
Rx=Q^\top b .
```

Only a triangular solve is left, and $A^\top A$ is never formed. In the example with $b=(1,2,2)$ we have $Q^\top b=(5/\sqrt3,\ 1/\sqrt2)$. The second row gives $\sqrt2\thinspace x_2=1/\sqrt2$, so $x_2=1/2$. The first gives $\sqrt3\thinspace x_1+\sqrt3/2=5/\sqrt3$, so $x_1=5/3-1/2=7/6$. These are the values found before.

**In finite precision.** The version above, called classical Gram–Schmidt, measures every projection against the original column $a_k$. When the columns are nearly parallel, rounding errors leave the computed $q_k$ far from perpendicular. **Modified Gram–Schmidt** subtracts one projection at a time and measures the next one on what is left. On paper the two are the same. On a computer the second is clearly better.

Libraries use a third method, based on mirrors. A **Householder reflection** is the matrix

```math
H=I-\frac{2vv^\top}{v^\top v}.
```

It reflects every vector in the plane perpendicular to $v$. It keeps lengths and is its own inverse. By choosing $v$ well we can send a whole column onto one axis. For the column $(3,4)$, take $v=(3,4)+5\cdot(1,0)=(8,4)$. Then

```math
H=\begin{bmatrix}-3/5&-4/5\cr-4/5&3/5\end{bmatrix},\qquad H\begin{bmatrix}3\cr4\end{bmatrix}=\begin{bmatrix}-5\cr0\end{bmatrix}.
```

Adding the length 5 instead of subtracting it avoids subtracting two nearly equal numbers. One reflection per column makes the matrix triangular. A product of reflections keeps its columns orthonormal to machine precision, however difficult $A$ is. The general lesson is that a correct formula can still be a poor algorithm. The section on Cholesky factorization below measures these three methods in code.

## Determinants

### Area and orientation

For a $2\times 2$ matrix with columns $(a,c)^\top$ and $(b,d)^\top$, the determinant is $ad-bc$. Its absolute value is the area of the parallelogram formed by the two columns. You can derive this formula from how column operations change signed area. Fix the first column and remove from the second any component parallel to the first. If the first column is $(a,c)^\top$ with length $r>0$, then $( -c,a)^\top/r$ is a perpendicular unit vector. The signed height of the second column above the first is its dot product with that perpendicular, or $(ad-bc)/r$. Multiplying by the base length $r$ gives $ad-bc$. If the first column is zero, both the area and the formula give zero.

For example, the matrix $`\begin{bmatrix}2&1\cr0&3\end{bmatrix}`$ sends the unit square to the parallelogram with side vectors $(2,0)^\top$ and $(1,3)^\top$. Its base has length 2 and its perpendicular height is 3, so its area is 6. The determinant gives $2\cdot3-0\cdot1=6$. Reversing the column order keeps the same area and changes the signed determinant to $-6$.

### Any number of dimensions

For an $n\times n$ matrix, the determinant is the signed volume of the box spanned by its columns. The box of the identity matrix is the unit cube, with volume 1. The rules follow from this picture, and most interview questions need only the rules.

A matrix multiplies *every* volume by the factor $|\det A|$. Applying $B$ and then $A$ multiplies by both factors, so $\det(AB)=\det A\cdot\det B$. Since $AA^{-1}=I$ has determinant 1, it follows that $\det(A^{-1})=1/\det A$. A change of basis leaves the determinant alone, because $\det(P^{-1}AP)=\frac1{\det P}\det A\det P$. Transposing leaves it alone too, $\det A^\top=\det A$, so every statement about columns also holds for rows.

Multiplying one row by $c$ stretches one side of the box and multiplies the determinant by $c$. Multiplying the whole matrix by $c$ stretches all $n$ sides, so $\det(cA)=c^n\det A$. This is a common trap. Exchanging two rows flips the sign. Adding a multiple of one row to another slides the box sideways, as when a stack of cards is pushed. The base and the height do not change, so the volume stays the same.

If the columns are dependent, the box is flat and the determinant is 0. So $\det A\ne0$ exactly when $A$ has full rank, and exactly when $A$ has an inverse.

These rules also show how a determinant is computed. The steps of elimination that subtract rows do not change it. The determinant of a triangular matrix is the product of its diagonal entries, because the off-diagonal entries can be cleared by further sliding steps. That leaves a box with perpendicular sides. For the $3\times3$ matrix we eliminated earlier, the pivots were 2, 1 and 2 and no rows were exchanged. Its determinant is therefore $2\cdot1\cdot2=4$.

### Log-determinants

Determinants appear in probability because probability density has to be spread out when space is stretched. If $y=Ax$ and $A$ stretches volumes by 4, the density of $y$ is a quarter of the density of $x$ at the matching point. This is why $\log\det\Sigma$ appears in the Gaussian density, and why normalizing flows (Chapter 23) and Gaussian processes (Chapter 55) need logarithms of determinants.

Never compute the determinant first and take its logarithm afterwards. A diagonal $1100\times1100$ matrix with entries 0.5 has determinant $2^{-1100}$, about $10^{-331}$. That is below the smallest positive number in double precision, so it becomes 0, and its logarithm becomes minus infinity. The correct answer is only $1100\log0.5\approx-762$. Add logarithms instead. For a positive definite matrix with Cholesky factor $A=LL^\top$ (explained below),

```math
\log\det A=\log(\det L)^2=2\sum_i\log L_{ii}.
```

For a general matrix, `torch.linalg.slogdet` returns the sign and the logarithm of the absolute value, computed from the pivots of an LU factorization.

## Eigenvalues and eigenvectors

### Directions that a matrix does not turn

Most vectors change direction when a matrix is applied to them. A few may only be stretched. We met an example when changing the basis: $`A=\begin{bmatrix}2&1\cr1&2\end{bmatrix}`$ sends $(1,1)$ to $(3,3)$ and leaves $(1,-1)$ as it is. A nonzero vector $v$ with

```math
Av=\lambda v
```

is an **eigenvector** of $A$, and the number $\lambda$ is its **eigenvalue**. Any nonzero multiple of $v$ is also an eigenvector with the same eigenvalue, so what matters is the line. A negative eigenvalue flips the vector, and the eigenvalue 0 means that $v$ is in the null space.

**Finding them by hand.** Rewrite the equation as $(A-\lambda I)v=0$. We need a nonzero $v$, so $A-\lambda I$ must have a null space, and its determinant must be zero. For a $2\times2$ matrix with rows $(a,b)$ and $(c,d)$,

```math
\det\begin{bmatrix}a-\lambda&b\cr c&d-\lambda\end{bmatrix}=(a-\lambda)(d-\lambda)-bc=\lambda^2-(a+d)\lambda+(ad-bc)=0 .
```

This is called the **characteristic equation**. Let us solve it for

```math
M=\begin{bmatrix}4&1\cr2&3\end{bmatrix}.
```

The equation is $\lambda^2-7\lambda+10=0$, or $(\lambda-5)(\lambda-2)=0$. For $\lambda=5$, the system $(M-5I)v=0$ has first row $-v_1+v_2=0$, so $v=(1,1)$. For $\lambda=2$, the first row is $2v_1+v_2=0$, so $v=(1,-2)$. Check the second: $M(1,-2)=(4-2,\ 2-6)=(2,-4)=2\cdot(1,-2)$.

### Trace, determinant and the sum and product of eigenvalues

In the example the eigenvalues add up to $7=4+3$, the trace, and multiply to $10=4\cdot3-1\cdot2$, the determinant. This holds in general:

```math
\sum_i\lambda_i=\mathrm{tr}A,\qquad\prod_i\lambda_i=\det A .
```

For the product, note that $\det(A-\lambda I)$ is a polynomial in $\lambda$ whose roots are the eigenvalues, so it factors as $(\lambda_1-\lambda)\cdots(\lambda_n-\lambda)$. Setting $\lambda=0$ gives $\det A$ on one side and the product on the other. The sum was derived in the section on the trace. An eigenvalue that is a repeated root must be counted as many times as it repeats, and complex roots must be included.

These two facts solve many small interview questions without any computation. A $2\times2$ matrix with trace 5 and determinant 6 has eigenvalues 2 and 3.

### Diagonalization

Put the eigenvectors in the columns of $S$ and the eigenvalues on the diagonal of $\Lambda$. The equations $Av_i=\lambda_iv_i$, side by side, read $AS=S\Lambda$. If the eigenvectors are independent, $S$ has an inverse and

```math
A=S\Lambda S^{-1}.
```

This is the change of basis from earlier: in the basis of eigenvectors the matrix is diagonal. It makes powers easy, because the inner factors cancel: $A^2=S\Lambda S^{-1}S\Lambda S^{-1}=S\Lambda^2S^{-1}$, and in the same way $A^k=S\Lambda^kS^{-1}$. So eigenvalues tell us what happens when a matrix is applied again and again. Components with $|\lambda|>1$ grow, and components with $|\lambda|<1$ die out.

Two things can go wrong for a general matrix. The eigenvalues can be complex. The $90^\circ$ rotation $`\begin{bmatrix}0&-1\cr1&0\end{bmatrix}`$ has the equation $\lambda^2+1=0$, with roots $i$ and $-i$, and indeed it turns every real vector. And there may be too few eigenvectors. The matrix $`\begin{bmatrix}1&1\cr0&1\end{bmatrix}`$ has the double eigenvalue 1, but $(A-I)v=0$ gives only $v_2=0$, one line. It cannot be diagonalized. If all $n$ eigenvalues are different, this second problem cannot occur, because eigenvectors with different eigenvalues are independent. For two of them: if $v_2=cv_1$, applying $A$ gives $\lambda_2v_2=c\lambda_1v_1=\lambda_1v_2$, so the eigenvalues would be equal.

An invertible matrix need not be diagonalizable, and a diagonalizable matrix need not be invertible. The first property says that 0 is not an eigenvalue. The second says that there are enough eigenvectors.

### Symmetric matrices: the spectral theorem

For **symmetric** matrices, those with $A^\top=A$, nothing goes wrong. Covariance matrices, Hessians and Gram matrices are all symmetric, so this is the case that machine learning uses most.

**Spectral theorem.** A real symmetric matrix has real eigenvalues and an orthonormal basis of eigenvectors. With these vectors in the columns of $Q$,

```math
A=Q\Lambda Q^\top,\qquad Q^\top Q=I .
```

For our example, dividing the eigenvectors by their lengths gives

```math
\begin{bmatrix}2&1\cr1&2\end{bmatrix}
=\frac1{\sqrt2}\begin{bmatrix}1&1\cr1&-1\end{bmatrix}
\begin{bmatrix}3&0\cr0&1\end{bmatrix}
\frac1{\sqrt2}\begin{bmatrix}1&1\cr1&-1\end{bmatrix}.
```

It is quick to see why eigenvectors with different eigenvalues are perpendicular. Compute $u^\top Av$ in two ways, where $Au=\lambda u$ and $Av=\mu v$. Acting on the right gives $\mu u^\top v$. Acting on the left, using symmetry, gives $(Au)^\top v=\lambda u^\top v$. So $(\lambda-\mu)u^\top v=0$, and $\lambda\ne\mu$ forces $u^\top v=0$.

**Proof of the theorem.** The full statement also covers repeated eigenvalues. The idea is to find one eigenvector by maximizing, and then to repeat in the space perpendicular to it.

*Step 1: choose a candidate.* Among all unit vectors, let $v$ be one that makes $v^\top Av$ as large as possible. Such a vector exists, because a continuous function on a closed and bounded set reaches its maximum.

*Step 2: it is an eigenvector.* Take any unit vector $w$ perpendicular to $v$, and turn $v$ a little toward it: $v(t)=v\cos t+w\sin t$. This is still a unit vector, so $v(t)^\top Av(t)$ has its maximum at $t=0$ and its derivative there is zero. At $t=0$ the derivative of $v(t)$ is $w$, so the product rule gives $w^\top Av+v^\top Aw=0$. By symmetry the two terms are equal, so $w^\top Av=0$. This holds for every $w$ perpendicular to $v$. So $Av$ has no part perpendicular to $v$, which means that $Av=\lambda v$ for some real number $\lambda$.

*Step 3: the perpendicular space takes care of itself.* If $x$ is perpendicular to $v$, then so is $Ax$, because $v^\top Ax=(Av)^\top x=\lambda v^\top x=0$. So $A$ also acts as a symmetric map on this smaller space, which has one dimension less. Repeat steps 1 and 2 there. After $n$ rounds we have $n$ perpendicular unit eigenvectors.

*Step 4: assemble.* In matrix form $AQ=Q\Lambda$. A square matrix with orthonormal columns satisfies $Q^{-1}=Q^\top$, so multiplying by $Q^\top$ on the right gives the result. $\square$

A useful way to write the result is as a sum of simple pieces, by the outer-product reading of the matrix product:

```math
A=\lambda_1q_1q_1^\top+\cdots+\lambda_nq_nq_n^\top .
```

Each $q_iq_i^\top$ is the projection onto one line. So a symmetric matrix measures $x$ along perpendicular directions, multiplies each measurement by its eigenvalue, and adds the results.

**Functions of a symmetric matrix.** Powers are $A^k=Q\Lambda^kQ^\top$. In the same way we define $f(A)=Q\thinspace f(\Lambda)\thinspace Q^\top$, applying $f$ to each eigenvalue. This gives the matrix exponential $e^A$, and the square root $A^{1/2}$ when no eigenvalue is negative. For the example, $`A^{1/2}`$ has eigenvalues $\sqrt3$ and $1$ with the same eigenvectors.

### Quadratic forms and the Rayleigh quotient

For a symmetric matrix the number $x^\top Ax$ is called a **quadratic form**. For the example it is $2x_1^2+2x_1x_2+2x_2^2$. The mixed term makes it hard to read. In eigenvector coordinates it disappears. Let $y=Q^\top x$. Then

```math
x^\top Ax=x^\top Q\Lambda Q^\top x=y^\top\Lambda y=\sum_i\lambda_iy_i^2 .
```

Here $y_1=(x_1+x_2)/\sqrt2$ and $y_2=(x_1-x_2)/\sqrt2$, and the form is $3y_1^2+1y_2^2$. You can expand this to check it. The curve $x^\top Ax=1$ is an ellipse whose axes are the eigenvectors. The half-axis along $q_i$ has length $1/\sqrt{\lambda_i}$, so it is *short* in the direction of the *large* eigenvalue.

The **Rayleigh quotient** divides by the squared length, so that only the direction counts:

```math
R(x)=\frac{x^\top Ax}{x^\top x}=\frac{\sum_i\lambda_iy_i^2}{\sum_iy_i^2}.
```

This is an average of the eigenvalues with weights $y_i^2$. An average lies between the smallest and the largest value, so $\lambda_{\min}\le R(x)\le\lambda_{\max}$. Each end is reached at the matching eigenvector. For the example, $R(1,0)=2$ lies between 1 and 3, $R(1,1)=3$, and $R(1,-1)=1$. Therefore

```math
\lambda_{\max}(A)=\max_{x\ne0}\frac{x^\top Ax}{x^\top x}.
```

PCA (Chapter 10) is exactly this maximization. There $A$ is the covariance matrix and $x^\top Ax$ is the variance of the data along the unit vector $x$.

### Curvature and the learning rate

Eigenvalues explain why gradient descent can explode or crawl. Take the loss $L(\theta)=\tfrac12(10\theta_1^2+\theta_2^2)$, a valley that is steep in the first direction and flat in the second. Its gradient is $(10\theta_1,\theta_2)$. A step with learning rate $\eta$ gives

```math
\theta_1\leftarrow(1-10\eta)\theta_1,\qquad\theta_2\leftarrow(1-\eta)\theta_2 .
```

Each coordinate is multiplied by its own factor at every step. With $\eta=0.25$ the first factor is $-1.5$, so $\theta_1$ goes $1,-1.5,2.25,\ldots$ and explodes, although the second coordinate behaves well. With $\eta=0.1$ the first factor is 0 and the second is 0.9. Now the second coordinate is slow. The steep direction sets the largest allowed step, and the flat direction pays for it.

The general case is the same after a change of basis. Near a minimum $\theta^\ast$, a smooth loss is approximately

```math
L(\theta)\approx L(\theta^\ast)+\tfrac12(\theta-\theta^\ast)^\top H(\theta-\theta^\ast),
```

where $H$, the **Hessian**, is the symmetric matrix of second derivatives. There is no first-order term, because the gradient is zero at the minimum. Let $e_t=\theta_t-\theta^\ast$ be the error. The gradient is $He_t$, so $e_{t+1}=(I-\eta H)e_t$. Along eigenvector $i$ of $H$ the error is multiplied by $1-\eta\lambda_i$ at every step. It shrinks when $|1-\eta\lambda_i|<1$, that is, when $0<\eta<2/\lambda_i$. All directions shrink only if

```math
\eta< \frac{2}{\lambda_{\max}}.
```

The best fixed step makes the steepest and the flattest direction shrink equally fast. This requires $\eta\lambda_{\max}-1=1-\eta\lambda_{\min}$, so $\eta=2/(\lambda_{\max}+\lambda_{\min})$. The common factor is then

```math
1-\frac{2\lambda_{\min}}{\lambda_{\max}+\lambda_{\min}}=\frac{\kappa-1}{\kappa+1},\qquad\kappa=\frac{\lambda_{\max}}{\lambda_{\min}}.
```

In the example, $\eta=2/11$ and both directions shrink by the factor $9/11\approx0.82$. With $\kappa=100$ the factor is $99/101\approx0.980$, and reducing the error ten times takes about 115 steps. Chapter 5 shows how momentum, preconditioning and adaptive methods improve on this.

### Power iteration

How can the largest eigenvalue of a huge matrix be found, when even writing the determinant is out of the question? Multiply by the matrix repeatedly. With the example matrix and the start $(1,0)$,

```math
\begin{bmatrix}1\cr0\end{bmatrix}\to\begin{bmatrix}2\cr1\end{bmatrix}\to\begin{bmatrix}5\cr4\end{bmatrix}\to\begin{bmatrix}14\cr13\end{bmatrix}\to\begin{bmatrix}41\cr40\end{bmatrix}.
```

The direction approaches $(1,1)$, the eigenvector of the largest eigenvalue. The Rayleigh quotients of the second, third and fourth vectors are $2.8$, $2.976$ and $2.997$, and they approach 3.

To see why, write the start in the basis of eigenvectors, $x_0=c_1v_1+\cdots+c_nv_n$, and order the eigenvalues so that $|\lambda_1|>|\lambda_2|\ge\cdots$. After $t$ multiplications,

```math
A^tx_0=\lambda_1^t\Big(c_1v_1+\sum_{i\ge2}c_i\Big(\frac{\lambda_i}{\lambda_1}\Big)^{t}v_i\Big).
```

All ratios in the sum are smaller than 1 in size, so their powers go to zero and only the direction $v_1$ is left. The slowest term shrinks like $|\lambda_2/\lambda_1|^t$, here $(1/3)^t$. In practice one divides by the length after every step, so that the numbers do not overflow.

The method has three conditions, and interviewers ask about them. The start must have some part along $v_1$, so $c_1\ne0$. A random start satisfies this. The largest eigenvalue must be separated from the others in absolute value. If $|\lambda_2|$ is close to $|\lambda_1|$, progress is slow, and if $\lambda_2=-\lambda_1$ the iteration need not settle at all. And the matrix must have a basis of eigenvectors for this simple argument. The method needs only products $Ax$, never the matrix itself. PageRank, the long-run distribution of a Markov chain, and the spectral-norm estimate used for GAN discriminators (Chapter 23) are all computed this way.

The smallest eigenvalue can be found in the same way. For a symmetric matrix with eigenvalues between $\lambda_{\min}$ and $\lambda_{\max}$, pick a number $c\ge\lambda_{\max}$ and run power iteration on $cI-A$. Its eigenvalues are $c-\lambda_i$, all nonnegative, and the largest belongs to $\lambda_{\min}$.

### When eigenvalues mislead

Eigenvalues describe what happens after very many steps. What happens before that can be quite different. Take

```math
A=\begin{bmatrix}0.9&10\cr0&0.9\end{bmatrix},\qquad
A^t=\begin{bmatrix}0.9^t&10t\thinspace0.9^{t-1}\cr0&0.9^t\end{bmatrix}.
```

Both eigenvalues are 0.9, so $A^t$ goes to zero. But the entry in the corner first grows: it is 10 at $t=1$, 18 at $t=2$, and about 38.7 at $t=9$ and $t=10$. Only then does it decay. A signal can be amplified almost forty times by a system that every eigenvalue calls stable.

This cannot happen for symmetric matrices. More generally it cannot happen for **normal** matrices, those with $AA^\top=A^\top A$, which have an orthonormal basis of eigenvectors, possibly with complex entries. In such a basis lengths are preserved, and each component simply shrinks. A non-normal matrix has eigenvectors that are not perpendicular, sometimes nearly parallel, and combinations of them can grow for a while. Recurrent networks and state-space models (Chapters 15 and 19) can show this effect. The tool that measures stretching directly is the singular value, introduced below.

## Positive semidefinite matrices

### Definition and tests

Consider a symmetric matrix $A$ and the bowl-shaped or saddle-shaped surface $x^\top Ax$. The matrix is **positive semidefinite** (PSD) when $x^\top Ax\ge0$ for every $x$. It is **positive definite** (PD) when $x^\top Ax>0$ for every $x\ne0$. The first is written $A\succeq0$ and the second $A\succ0$.

Large positive entries do not guarantee this. The matrix $`\begin{bmatrix}1&2\cr2&1\end{bmatrix}`$ has only positive entries, but $x=(1,-1)$ gives $1-2-2+1=-2$. A negative entry does not prevent it either: $`\begin{bmatrix}2&-1\cr-1&2\end{bmatrix}`$ gives $2x_1^2-2x_1x_2+2x_2^2=x_1^2+x_2^2+(x_1-x_2)^2\ge0$.

The formula $x^\top Ax=\sum_i\lambda_iy_i^2$ gives the main test. A symmetric matrix is PSD exactly when all its eigenvalues are nonnegative, and PD exactly when all are positive. For a $2\times2$ matrix with rows $(a,b)$ and $(b,c)$ this becomes easy to check by hand. It is PD exactly when $a>0$ and $ac-b^2>0$. The determinant $ac-b^2$ is the product of the eigenvalues, so when it is positive they have the same sign, and $a=R(e_1)>0$ makes that sign positive.

For larger matrices the matching rule is **Sylvester's criterion**: the determinants of the top-left $1\times1$, $2\times2$, …, $n\times n$ blocks must all be positive. In code, one simply attempts a Cholesky factorization, described below, and sees whether it succeeds. Be careful with the semidefinite case. Requiring those determinants only to be nonnegative is not enough. The matrix with diagonal $(0,-1)$ has top-left determinants 0 and 0 but is not PSD.

### Where they come from

Most PSD matrices in machine learning arise because some quantity is a square.

A **Gram matrix** $G=X^\top X$ contains the dot products of the columns of $X$. It is PSD because $z^\top X^\top Xz=\Vert Xz\Vert_2^2\ge0$.

A **covariance matrix** is $\Sigma=\mathbb E[(x-\mu)(x-\mu)^\top]$, where $\mu$ is the mean of the random vector $x$. For any fixed vector $z$,

```math
z^\top\Sigma z=\mathbb E\big[z^\top(x-\mu)\thinspace(x-\mu)^\top z\big]=\mathbb E\big[\big(z^\top(x-\mu)\big)^2\big]=\mathrm{Var}(z^\top x)\ge0 .
```

The middle step uses that $z^\top(x-\mu)$ is a single number, so it equals its transpose. The result also says something useful in itself: $z^\top\Sigma z$ is the variance of the combination $z^\top x$. A covariance matrix is therefore singular exactly when some combination of the features never varies. That happens when one feature is computed from others, or when there are fewer examples than features.

The two are close relatives. If the rows of a centred data matrix $X$ are $n$ examples, then $X^\top X$ divided by $n$ (or $n-1$) is the sample covariance of the features. The matrix $XX^\top$ is the Gram matrix of the examples, with one entry for every pair of examples.

The **Hessian** of a smooth convex function is PSD at every point, since a convex function curves upward or stays flat in every direction.

### Bounding eigenvalues at a glance: Gershgorin circles

Sometimes we only need to know roughly where the eigenvalues are. Look at

```math
A=\begin{bmatrix}4&1&0\cr1&5&1\cr0&1&3\end{bmatrix}.
```

For each row, take the diagonal entry as a centre and the sum of the absolute values of the other entries as a radius. This gives the intervals $4\pm1$, $5\pm2$ and $3\pm1$.

**Gershgorin's theorem.** Every eigenvalue lies in at least one of these intervals. For matrices with complex eigenvalues, the intervals become discs in the complex plane.

**Proof.** Let $Av=\lambda v$, and let $v_i$ be the entry of $v$ with the largest absolute value. Row $i$ says $\sum_jA_{ij}v_j=\lambda v_i$. Move the diagonal term across: $(\lambda-A_{ii})v_i=\sum_{j\ne i}A_{ij}v_j$. Take absolute values and divide by $|v_i|$. Since $|v_j|/|v_i|\le1$,

```math
|\lambda-A_{ii}|\le\sum_{j\ne i}|A_{ij}| .
```

So $\lambda$ lies in the interval of row $i$. $\square$

In the example every eigenvalue is between 2 and 7, so the matrix is positive definite, and we did not have to compute any eigenvalue. (They are about 2.47, 3.65 and 5.88.) A symmetric matrix whose diagonal entries exceed the sum of the absolute values of the others in their row is called strictly **diagonally dominant**. With a positive diagonal, it is always positive definite. This also explains why adding $\lambda I$ to a matrix eventually makes it positive definite: it moves every interval to the right.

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

### Checking a factorization in code

A factorization $A=QR$ makes two promises. The product must give back $A$, and the columns of $Q$ must be orthonormal. A program can keep the first and break the second. Consider

```math
A=\begin{bmatrix}1&1&1\cr\epsilon&0&0\cr0&\epsilon&0\cr0&0&\epsilon\end{bmatrix},\qquad\epsilon=10^{-8}.
```

The three columns are almost parallel. The number $1+\epsilon^2$ rounds to 1. Classical Gram–Schmidt then finds second and third directions proportional to $(0,-1,1,0)$ and $(0,-1,0,1)$. Their dot product is 1 and each has length $\sqrt2$, so the cosine between them is $1/2$. They should be perpendicular, but the angle is $60^\circ$. Modified Gram–Schmidt subtracts the second direction from the column that was already updated, and gets a third direction proportional to $(0,-1,-1,2)$, which is perpendicular to the second.

The code measures both promises for the three methods. It also contains the Cholesky recurrence from the previous section: each diagonal entry is the square root of what is left after subtracting earlier squares, and each entry below it is a corrected dot product divided by the diagonal. If the number under the square root is not positive, the matrix is not positive definite and the code raises an error. Replacing it by its absolute value would silently factor a different matrix.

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

| Method | orthogonality error | relative error of $QR$ |
|---|---|---|
| classical Gram–Schmidt | 0.50 | 8.3e-26 |
| modified Gram–Schmidt | 8.2e-9 | 1.4e-25 |
| Householder (library) | 2.4e-16 | 3.2e-24 |

All three rebuild $A$ almost perfectly. Only the orthogonality test separates them. An error of 0.5 in a dot product of unit vectors means an angle of 60 degrees where 90 was intended. The last digits depend on the machine, but the order of the methods does not.

**Exercise 1.QR1.** A test checks only $\Vert A-QR\Vert$ and accepts the classical Gram–Schmidt result on nearly dependent columns. What second test is needed?

**Solution.** Check $\Vert Q^\top Q-I\Vert$ separately. Using $Q^\top$ as a projection, or solving least squares with $Rx=Q^\top b$, relies on this second property. A good reconstruction does not guarantee it.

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

### Sherman–Morrison–Woodbury

Suppose we have already solved systems with a matrix $A$, and then $A$ changes by a small correction, such as one new data point. It would be wasteful to start again. The following identity reuses the old work.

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

Here is a check with numbers. Let $A=2I$ be $2\times2$ and $u=v=(1,1)^\top$. The updated matrix is $`\begin{bmatrix}3&1\cr1&3\end{bmatrix}`$. The formula gives $A^{-1}-A^{-1}uu^\top A^{-1}/(1+u^\top A^{-1}u)$, which is $\tfrac12I$ minus $\tfrac14/(1+1)=\tfrac18$ times the matrix of ones. The result has $\tfrac38$ on the diagonal and $-\tfrac18$ elsewhere. The $2\times2$ inverse formula gives the same: $`\frac18\begin{bmatrix}3&-1\cr-1&3\end{bmatrix}`$.

### The generalized eigenvalue problem

Some problems compare two quadratic forms. In classification we may want the direction $v$ that makes the spread between classes $v^\top Av$ large *relative to* the spread within classes $v^\top Bv$. We then maximize

```math
\frac{v^\top Av}{v^\top Bv},\qquad A\text{ symmetric},\ B\text{ positive definite}.
```

At the best direction the gradient of this ratio is zero. By the quotient rule this means $Av\thinspace(v^\top Bv)=Bv\thinspace(v^\top Av)$. Calling the ratio $\lambda$, we get the **generalized eigenvalue problem**

```math
Av=\lambda Bv .
```

One could multiply by $B^{-1}$, but $B^{-1}A$ is usually not symmetric, and the good properties of symmetric matrices would be lost. Cholesky keeps them. Write $B=LL^\top$ and $y=L^\top v$. Then $v=L^{-\top}y$, where $L^{-\top}$ means $(L^\top)^{-1}$, and multiplying the equation by $L^{-1}$ from the left gives

```math
(L^{-1}AL^{-\top})\thinspace y=\lambda y .
```

This is an ordinary symmetric eigenproblem. Its eigenvectors $y$ are perpendicular, so the directions satisfy $v_i^\top Bv_j=y_i^\top y_j=0$ for $i\ne j$. They are perpendicular when lengths and angles are measured with $B$.

For example, let

```math
A=\begin{bmatrix}2&2\cr2&8\end{bmatrix},\qquad B=\begin{bmatrix}1&0\cr0&4\end{bmatrix},\qquad L=\begin{bmatrix}1&0\cr0&2\end{bmatrix}.
```

Then $L^{-1}AL^{-\top}$ divides the second row and the second column by 2 and gives $`\begin{bmatrix}2&1\cr1&2\end{bmatrix}`$, with eigenvalues 3 and 1. For $\lambda=3$ we have $y=(1,1)$ and $v=(1,\tfrac12)$. Check: $Av=(3,6)$ and $Bv=(1,2)$, so indeed $Av=3Bv$. Linear discriminant analysis and canonical correlation analysis (Chapter 26) lead to problems of this form. In code, `scipy.linalg.eigh(A, B)` solves them.

## The singular value decomposition

### Every matrix has perpendicular input and output directions

Eigenvectors need a square matrix, and only symmetric matrices promise perpendicular ones. A layer matrix is usually neither symmetric nor square. The singular value decomposition repairs both problems by allowing two different sets of directions, one for the input and one for the output.

Take

```math
A=\begin{bmatrix}3&0\cr4&5\end{bmatrix},\qquad v_1=\frac{1}{\sqrt2}\begin{bmatrix}1\cr1\end{bmatrix},\qquad v_2=\frac1{\sqrt2}\begin{bmatrix}1\cr-1\end{bmatrix}.
```

The two inputs are perpendicular unit vectors. Their outputs are $Av_1=(3,9)/\sqrt2$ and $Av_2=(3,-1)/\sqrt2$. The dot product of the outputs is $(9-9)/2=0$, so the outputs are perpendicular too. Their lengths are $\sqrt{90/2}=3\sqrt5\approx6.71$ and $\sqrt{10/2}=\sqrt5\approx2.24$. Dividing by the lengths gives output directions $u_1=(1,3)/\sqrt{10}$ and $u_2=(3,-1)/\sqrt{10}$. In short,

```math
Av_1=\sigma_1u_1,\qquad Av_2=\sigma_2u_2,\qquad\sigma_1=3\sqrt5,\ \sigma_2=\sqrt5 .
```

The numbers $\sigma_i\ge0$ are the **singular values**. The $v_i$ are the **right singular vectors**, and the $u_i$ are the **left singular vectors**. If the $v_i$ are the columns of $V$ and the $u_i$ are the columns of $U$, the equations read $AV=U\Sigma$, where $\Sigma$ has the singular values on its diagonal. Since $V$ has orthonormal columns and is square, multiplying by $V^\top$ from the right gives

```math
A=U\Sigma V^\top .
```

**Theorem (SVD).** Every real $m\times n$ matrix can be written this way, with $U$ an $m\times m$ matrix and $V$ an $n\times n$ matrix, both with orthonormal columns, and $\Sigma$ an $m\times n$ matrix that is zero except for nonnegative entries on its diagonal, ordered from largest to smallest.

### Why it always works

How did we find $v_1$ and $v_2$? They are the eigenvectors of $A^\top A$. The proof shows that this always succeeds.

*Step 1: input directions.* The matrix $A^\top A$ is symmetric, and it is positive semidefinite because $x^\top A^\top Ax=\Vert Ax\Vert^2\ge0$. By the spectral theorem it has orthonormal eigenvectors $v_1,\ldots,v_n$ with eigenvalues $\lambda_i\ge0$. Order them from largest to smallest, and let $r$ be the number of positive ones. In the example, $`A^\top A=\begin{bmatrix}25&20\cr20&25\end{bmatrix}`$, with eigenvalues $45$ and $5$.

*Step 2: singular values.* Set $\sigma_i=\sqrt{\lambda_i}$. This is the length of $Av_i$, because $\Vert Av_i\Vert^2=v_i^\top A^\top Av_i=\lambda_i$.

*Step 3: output directions.* For $i\le r$ define $u_i=Av_i/\sigma_i$. These have length one. For $i\ne j$ they are perpendicular:

```math
u_i^\top u_j=\frac{v_i^\top A^\top Av_j}{\sigma_i\sigma_j}=\frac{\lambda_j}{\sigma_i\sigma_j}v_i^\top v_j=0 .
```

*Step 4: fill the gaps.* If $r< m$, add any unit vectors that complete $u_1,\ldots,u_r$ to an orthonormal basis of the output space. For $i>r$ we have $\Vert Av_i\Vert^2=0$, so $Av_i=0$. These $v_i$ need no output direction. All columns of $AV=U\Sigma$ are now accounted for. $\square$

**A rectangular example.** For the $1\times2$ matrix $A=[3\quad4]$, $A^\top A$ has the eigenvalues 25 and 0. The unit eigenvectors are $v_1=(3,4)/5$ and $v_2=(-4,3)/5$. Multiplying gives $Av_1=5$ and $Av_2=0$. So $U=[1]$ and $\Sigma=[5\quad0]$. The zero column stands for an input direction that the map throws away.

**Relation to eigenvectors.** From $A=U\Sigma V^\top$ we get

```math
A^\top A=V(\Sigma^\top\Sigma)V^\top,\qquad AA^\top=U(\Sigma\Sigma^\top)U^\top .
```

So right singular vectors are eigenvectors of $A^\top A$, left singular vectors are eigenvectors of $AA^\top$, and the squared singular values are the nonzero eigenvalues of both. For a symmetric PSD matrix, the SVD and the eigendecomposition agree. For a symmetric matrix with negative eigenvalues, $\sigma_i=|\lambda_i|$ and the sign moves into $u_i$. For other square matrices the two can be very different. The matrix $`\begin{bmatrix}0&100\cr0&0\end{bmatrix}`$ has only the eigenvalue 0, but its largest singular value is 100.

**When is it unique?** The singular values are unique. A pair $(u_i,v_i)$ can always change sign together, because the two minus signs cancel. If two singular values are equal, their directions can also be rotated among themselves. Two correct programs may therefore return different vectors, and a test should compare the products $\sigma_iu_iv_i^\top$, not the vectors.

### What the SVD tells us

Read $Ax=U\Sigma V^\top x$ from right to left. The product $V^\top x$ measures $x$ along the input directions. The matrix $\Sigma$ stretches each measurement by $\sigma_i$, dropping some or adding zeros when the sizes differ. The matrix $U$ builds the output from the output directions. So every linear map is a rotation or reflection, then a stretch along the axes, then another rotation or reflection. It turns the unit sphere into an ellipsoid, possibly flattened, whose half-axes are $\sigma_iu_i$.

Several facts follow quickly. The largest stretch is $\Vert A\Vert_2=\sigma_1$. Indeed, $U$ does not change lengths, $V^\top x$ is a unit vector whenever $x$ is one, and $\Sigma$ stretches no direction by more than $\sigma_1$. The rank is the number of nonzero singular values. The Frobenius norm satisfies $\Vert A\Vert_F^2=\mathrm{tr}(A^\top A)=\sum_i\sigma_i^2$, because the trace is the sum of the eigenvalues. In the example, $9+16+25=50=45+5$. For a square matrix, $|\det A|=\prod_i\sigma_i$, here $3\sqrt5\cdot\sqrt5=15$. If $A$ is invertible then $A^{-1}=V\Sigma^{-1}U^\top$, so $\Vert A^{-1}\Vert_2=1/\sigma_{\min}$.

The SVD also gives orthonormal bases of the four subspaces. The first $r$ left vectors span the column space and the others span the left null space. The first $r$ right vectors span the row space and the others span the null space.

By the outer-product reading, the SVD writes a matrix as a sum of rank-one pieces, in order of importance:

```math
A=\sigma_1u_1v_1^\top+\sigma_2u_2v_2^\top+\cdots+\sigma_ru_rv_r^\top .
```

When $m>n$, the last $m-n$ columns of $U$ are multiplied by zeros. The **thin SVD** omits them. In NumPy and PyTorch this is `full_matrices=False`, and for tall data matrices it saves a great deal of memory.

### Best low-rank approximation

Keep only the first $k$ pieces of this sum and call the result $A_k$. In the example,

```math
A_1=\sigma_1u_1v_1^\top=\begin{bmatrix}1.5&1.5\cr4.5&4.5\end{bmatrix},\qquad
A-A_1=\begin{bmatrix}1.5&-1.5\cr-0.5&0.5\end{bmatrix}.
```

The squared Frobenius error is $2.25+2.25+0.25+0.25=5$, exactly $\sigma_2^2$. The theorem says that no other matrix of rank one does better.

**Theorem (Eckart–Young–Mirsky).** Among all matrices $B$ of rank at most $k$, the truncated SVD $A_k$ has the smallest error, both in the spectral norm and in the Frobenius norm, and

```math
\Vert A-A_k\Vert_2=\sigma_{k+1},\qquad\Vert A-A_k\Vert_F^2=\sum_{i>k}\sigma_i^2 .
```

The errors of $A_k$ itself are easy: $A-A_k=\sum_{i>k}\sigma_iu_iv_i^\top$ is already an SVD, so its norms can be read off. What must be proved is that no $B$ does better.

**Proof for the spectral norm.** The idea is to find an input that $B$ sends to zero but $A$ stretches by at least $\sigma_{k+1}$. The null space of $B$ has dimension at least $n-k$. The span of $v_1,\ldots,v_{k+1}$ has dimension $k+1$. These dimensions add to $n+1$, more than the whole space has, so the two subspaces share a unit vector $w=\sum_{i\le k+1}c_iv_i$. For it,

```math
\Vert A-B\Vert_2^2\ge\Vert(A-B)w\Vert^2=\Vert Aw\Vert^2=\sum_{i\le k+1}\sigma_i^2c_i^2\ge\sigma_{k+1}^2\sum_{i\le k+1}c_i^2=\sigma_{k+1}^2 .
```

The second step uses $Bw=0$, the third uses $Av_i=\sigma_iu_i$ with perpendicular $u_i$, and the last uses that $w$ has length one. $\square$

**Proof for the Frobenius norm.** The squared Frobenius error is the sum of the squared errors of the columns, so we can use projections.

*Step 1: the best $`B`$ with a given column space is a projection.* Let $S$ be the column space of $B$, of dimension at most $k$, and let $P$ be the projection onto $S$. Each column of $B$ lies in $S$, and the point of $S$ closest to a column $a$ of $A$ is $Pa$. So $\Vert A-B\Vert_F^2\ge\Vert A-PA\Vert_F^2$.

*Step 2: error equals total minus retained.* By Pythagoras' rule for each column, $\Vert A-PA\Vert_F^2=\Vert A\Vert_F^2-\Vert PA\Vert_F^2$. To make the error small, the retained part $\Vert PA\Vert_F^2$ must be large.

*Step 3: write the retained part with singular values.* Since $PA=\sum_i\sigma_i(Pu_i)v_i^\top$ and the $v_i$ are orthonormal,

```math
\Vert PA\Vert_F^2=\sum_i\sigma_i^2w_i,\qquad w_i=\Vert Pu_i\Vert_2^2 .
```

*Step 4: a limited budget.* A projection never makes a vector longer, so each weight $w_i$ lies between 0 and 1. The weights add up to at most $k$: since $w_i=u_i^\top Pu_i$, summing over a full orthonormal basis gives $\mathrm{tr}(P)=\dim S\le k$. With a budget of $k$ and at most 1 per item, the best use is weight 1 on the $k$ largest $\sigma_i^2$. So at most $\sum_{i\le k}\sigma_i^2$ can be retained, and the error is at least $\sum_{i>k}\sigma_i^2$. The matrix $A_k$ reaches this value. $\square$

If the singular values fall quickly, a few directions carry most of the matrix. For a $1000\times1000$ matrix kept at rank 10, we store $10(1000+1000+1)=20{,}010$ numbers instead of a million. This idea is behind PCA, latent semantic analysis, recommender systems, and the low-rank compression of Chapter 45.

The theorem is about the error of the matrix, with all input directions counted equally. A network layer cares about the error on the inputs that actually occur, $\Vert XW-XB\Vert$, where the rows of $X$ are real activations. That is why compression methods that look at activations can beat the plain SVD of the weights at the same rank.

**Practice.** A model compresses the weight matrix $A=\mathrm{diag}(3,1)$ to rank one. Find the best approximation in Frobenius norm. Now suppose every input to the layer is $e_2=(0,1)^\top$. Does that same approximation minimize the squared error of the layer on its actual inputs?

**Solution.** The singular values are 3 and 1, so retaining the first direction gives $B=\mathrm{diag}(3,0)$ and Frobenius error 1. But $Be_2=0$ and $Ae_2=e_2$, so the squared output error on each actual input is 1. The alternative rank-one matrix $C=\mathrm{diag}(0,1)$ gives zero error on those inputs, even though its Frobenius error is 3. The two objectives differ because the layer only uses one of the input directions. A representative activation sample is needed before drawing that conclusion about a real layer.

### Randomized SVD

A full SVD of an $m\times n$ matrix with $m\ge n$ costs on the order of $mn^2$ operations. If we want only the top $k$ directions of a huge matrix, most of this work produces directions we will discard. **Randomized SVD** first finds a small subspace that contains almost all of the action, and then does an exact SVD inside it.

*Step 1.* Draw a random Gaussian matrix $\Omega$ with $n$ rows and $k+p$ columns, where $p$ is a small number of extra columns, say 5 to 10.

*Step 2.* Compute $Y=A\Omega$. Each column of $Y$ is a random combination of the columns of $A$. Directions with large singular values dominate these combinations, so the columns of $Y$ very likely span nearly the same space as the top left singular vectors.

*Step 3.* Make the columns orthonormal with a QR factorization, $Y=QR$.

*Step 4.* Compute the small matrix $C=Q^\top A$, with only $k+p$ rows, and its SVD $`C=\tilde U\Sigma V^\top`$. The approximation is $`A\approx QQ^\top A=(Q\tilde U)\Sigma V^\top`$. Keep the first $k$ directions.

The result is the exact SVD of the projection of $A$ onto the sampled subspace. All the error comes from the part of $A$ outside that subspace.

If the singular values fall slowly, the unwanted directions also contribute a lot to $Y$. A few power iterations help. Use $Y=(AA^\top)^qA\Omega$ instead. In the basis of the $u_i$, the coefficient of direction $i$ is then multiplied by $\sigma_i^{2q+1}$ instead of $\sigma_i$. For singular values 4 and 2 the ratio is 2 with $q=0$ and $4^3/2^3=8$ with $q=1$. In practice, orthonormalize between the multiplications, or rounding erases the weaker directions. Each extra $q$ costs two more passes over $A$. Chapter 10 discusses the guarantees.

## The pseudoinverse and minimum-norm solutions

### An inverse for matrices that have none

A matrix may have no inverse because it is not square or because it loses rank. The **Moore–Penrose pseudoinverse** inverts what can be inverted and leaves the rest at zero:

```math
A^+=V\Sigma^+U^\top,
```

where $\Sigma^+$ is $\Sigma$ transposed, with every nonzero $\sigma_i$ replaced by $1/\sigma_i$. For example, the matrix with diagonal $(2,0)$ has the pseudoinverse with diagonal $(\tfrac12,0)$.

If $A$ is square and invertible, $A^+=A^{-1}$. If $A$ has independent columns, $A^+=(A^\top A)^{-1}A^\top$, the least-squares formula. If $A$ has independent rows, $A^+=A^\top(AA^\top)^{-1}$. You can check each by inserting the SVD.

**Theorem.** The vector $x^+=A^+b$ minimizes $\Vert Ax-b\Vert$, and among all minimizers it is the shortest.

**Proof.** Work in singular coordinates: $y=V^\top x$ and $c=U^\top b$. Multiplying by $U^\top$ and $V^\top$ does not change lengths. So $\Vert Ax-b\Vert^2=\Vert\Sigma y-c\Vert^2$, and with $r$ the rank,

```math
\Vert Ax-b\Vert^2=\sum_{i\le r}(\sigma_iy_i-c_i)^2+\sum_{i>r}c_i^2 .
```

The second sum cannot be changed by any choice of $x$. The first is zero exactly when $y_i=c_i/\sigma_i$ for $i\le r$. The remaining $y_i$ with $i>r$ do not appear, so they are free. The length of $x$ equals the length of $y$, so the shortest choice sets the free ones to zero. This is $y=\Sigma^+c$, that is $x=V\Sigma^+U^\top b$. $\square$

**Example.** The single equation $x_1+x_2=2$ has $A=[1\ \ 1]$ and infinitely many solutions, all on a line. The formula for independent rows gives $A^+=\tfrac12(1,1)^\top$, so $x^+=(1,1)$. This is the point of the line closest to the origin.

The fitted vector $Ax$ is always unique, because it is the projection of $b$ onto the column space. The parameters need not be. If $Az=0$, then $x$ and $x+z$ give the same fit.

### Gradient descent also makes a choice

When many parameter vectors fit the data equally well, the training algorithm decides which one we get. Take $L(x)=\tfrac12\Vert Ax-b\Vert_2^2$. In the coordinates of the proof, the loss is $\tfrac12\sum_{i\le r}(\sigma_iy_i-c_i)^2$ plus a constant. The derivative with respect to $y_i$ is $\sigma_i(\sigma_iy_i-c_i)$ for $i\le r$ and zero for $i>r$. Let $y_i^\ast=c_i/\sigma_i$ be the best value of coordinate $i\le r$. A gradient step with learning rate $\eta$ gives

```math
y_i^{(t+1)}-y_i^\ast=(1-\eta\sigma_i^2)\big(y_i^{(t)}-y_i^\ast\big).
```

For $0<\eta<2/\sigma_1^2$ all these factors are smaller than one in size, so each such coordinate converges to its best value. The coordinates with $i>r$ never move. If we start at $x=0$ they stay at zero, and gradient descent ends at the shortest solution $A^+b$. Starting elsewhere, it keeps the null-space part of the starting point. For $x_1+x_2=2$ and the start $(3,0)$, every gradient points along $(1,1)$, and the limit is $(2.5,-0.5)$, not $(1,1)$. We return to this preference, called **implicit bias**, in the section on iterative methods.

## Conditioning and numerical stability

### How much can a small error grow?

Look at the system $Ax=b$ with

```math
A=\begin{bmatrix}1&0\cr0&0.01\end{bmatrix},\qquad b=\begin{bmatrix}1\cr0\end{bmatrix}.
```

The solution is $(1,0)$. Now suppose $b$ was measured with an error of 1%, and its true value is $(1,0.01)$. The solution of the changed system is $(1,1)$. The answer has changed by 100% of its length. No program is at fault. The problem itself amplifies errors, here by a factor of 100.

The **condition number** is the largest such amplification. For an invertible matrix,

```math
\kappa(A)=\Vert A\Vert_2\thinspace\Vert A^{-1}\Vert_2=\frac{\sigma_{\max}}{\sigma_{\min}}.
```

In the example it is $1/0.01=100$. It is always at least 1, and it equals 1 for matrices with orthonormal columns.

**Perturbation bound.** If $Ax=b$ with $b\ne0$, and $A(x+\delta x)=b+\delta b$, then

```math
\frac{\Vert\delta x\Vert}{\Vert x\Vert}\le\kappa(A)\frac{\Vert\delta b\Vert}{\Vert b\Vert}.
```

**Proof.** Subtract the two systems: $A\thinspace\delta x=\delta b$, so $\delta x=A^{-1}\delta b$ and $\Vert\delta x\Vert\le\Vert A^{-1}\Vert\Vert\delta b\Vert$. Also $\Vert b\Vert=\Vert Ax\Vert\le\Vert A\Vert\Vert x\Vert$, so $1/\Vert x\Vert\le\Vert A\Vert/\Vert b\Vert$. Multiply the two inequalities. $\square$

The bound is reached when $b$ lies along the output direction that is stretched most and $\delta b$ along the one stretched least, as in our example. It describes the worst case.

As a rule of thumb, a condition number of $10^k$ can cost $k$ decimal digits. Double precision has about 16 digits and single precision about 7. With $\kappa=10^8$, a good solver in double precision may still give 8 correct digits, while in single precision there may be none.

Keep two ideas apart. **Conditioning** belongs to the problem: how sensitive is the true answer to the data? **Stability** belongs to the algorithm: does it add errors much larger than small changes of the data would cause? Pivoting and Householder reflections make an algorithm stable. They cannot make an ill-conditioned problem well-conditioned.

**Why the normal equations are worse.** If $A$ has independent columns, $A^\top A=V(\Sigma^\top\Sigma)V^\top$ has the eigenvalues $\sigma_i^2$. Both the largest and the smallest value are squared, so $\kappa(A^\top A)=\sigma_{\max}^2/\sigma_{\min}^2=\kappa(A)^2$. This is the claim we used in the section on least squares.

**Nearly parallel features.** Let $`A=\begin{bmatrix}1&1\cr1&1.001\end{bmatrix}`$. With $b=(2,2.001)$ the solution is $(1,1)$. With $b=(2,2.002)$ it is $(0,2)$. A change in the fourth digit of one target has moved both coefficients by 1. Yet on inputs similar to the rows of $A$, where the two features are almost equal, the predictions hardly differ, because both solutions have the same sum. This is what happens in a regression with **collinear** features. The coefficients are unreliable while the predictions may be fine. If the last entry is $1+\epsilon$, the determinant is $\epsilon$ and $\sigma_{\max}\approx2$, so $\sigma_{\min}\approx\epsilon/2$ and $\kappa\approx4/\epsilon$, here about 4000.

### Numerical rank

A matrix that has rank 2 on paper may show a third singular value of $10^{-16}$ on a computer, because of rounding. Counting nonzero values would then give the wrong rank. Libraries count the singular values above a tolerance, usually

```math
\mathrm{tol}=\sigma_{\max}\cdot\max(m,n)\cdot\epsilon_{\text{mach}} .
```

Here $\epsilon_{\text{mach}}$ is the gap between 1 and the next larger number the computer can store, $2^{-52}\approx2.2\times10^{-16}$ in double precision and $2^{-23}\approx1.2\times10^{-7}$ in single precision. The tolerance is relative to $\sigma_{\max}$, because rounding errors are proportional to the size of the numbers.

This rule only removes rounding noise. If the data themselves were measured to three digits, singular values far above the tolerance may still be pure noise. Deciding how many directions to keep is then a modelling question, to be answered with held-out data.

### Ridge regression as a filter

Ridge regression adds a penalty on the length of the solution:

```math
\min_x\Vert Ax-b\Vert^2+\lambda\Vert x\Vert^2,\qquad\lambda>0 .
```

The gradient $2A^\top(Ax-b)+2\lambda x$ is zero when $(A^\top A+\lambda I)x=A^\top b$. The matrix on the left has the eigenvalues $\sigma_i^2+\lambda>0$, so a unique solution always exists, even when $A$ has dependent columns.

To see what the penalty does, use singular coordinates again. Along each direction the equation is $(\sigma_i^2+\lambda)y_i=\sigma_ic_i$, so

```math
y_i=\frac{\sigma_i}{\sigma_i^2+\lambda}c_i=\underbrace{\frac{\sigma_i^2}{\sigma_i^2+\lambda}}_{\text{filter}}\cdot\frac{c_i}{\sigma_i}.
```

The last factor is the least-squares value. Ridge multiplies it by a number between 0 and 1. With $\lambda=0.1$, a direction with $\sigma_i^2=1$ is multiplied by $1/1.1\approx0.91$ and is almost untouched. A direction with $\sigma_i^2=0.01$ is multiplied by $0.01/0.11\approx0.09$ and nearly removed. The weak directions are precisely those in which dividing by $\sigma_i$ would amplify noise. As $\lambda$ goes to zero, the solution tends to $A^+b$. The condition number of the system improves to $(\sigma_{\max}^2+\lambda)/(\sigma_{\min}^2+\lambda)$. In the two-direction example it falls from 100 to $1.1/0.11=10$. Chapter 7 explains ridge as a Gaussian prior and studies its bias and variance.

### Which solver should I use?

The structure of the matrix decides. For a triangular matrix, substitute directly, in about $n^2$ operations. For a symmetric positive definite matrix, use Cholesky, about $n^3/3$. For a general square matrix, use LU with partial pivoting, about $2n^3/3$. For a tall least-squares problem with independent columns, use QR. If the columns may be dependent, or you need to see how close to dependent they are, use the SVD, which costs more but shows the singular values. If the matrix is so large that you can only multiply by it, use an iterative method, described later in this chapter. In every case, finish by computing the residual $b-Ax$. A small residual shows that the system is solved. It does not show that $x$ is accurate, because by the bound above the error in $x$ can be $\kappa(A)$ times larger.

## Whitening and principal components

### Whitening

Many methods work better when the features have the same variance and are uncorrelated. **Whitening** is a linear map that achieves this: it gives the data the covariance $I$.

Let $x$ be a random vector with mean zero and covariance $\Sigma=Q\Lambda Q^\top$, with all eigenvalues positive. If we transform $z=Wx$, the covariance becomes $\mathbb E[Wxx^\top W^\top]=W\Sigma W^\top$. Rotate to the eigenvectors and divide each coordinate by its standard deviation:

```math
z=\Lambda^{-1/2}Q^\top x,\qquad
\mathrm{Cov}(z)=\Lambda^{-1/2}Q^\top(Q\Lambda Q^\top)Q\Lambda^{-1/2}=\Lambda^{-1/2}\Lambda\Lambda^{-1/2}=I .
```

For $`\Sigma=\begin{bmatrix}2&1\cr1&2\end{bmatrix}`$ this means $z_1=(x_1+x_2)/\sqrt{2\cdot3}$ and $z_2=(x_1-x_2)/\sqrt2$. As a check, $\mathrm{Var}(x_1+x_2)=2+2+2\cdot1=6$ and $\mathrm{Var}(x_1-x_2)=2+2-2\cdot1=2$, so both have variance 1.

**Whitening is not unique.** If $z$ is white and $R$ is a rotation, then $Rz$ has covariance $RIR^\top=I$ and is white too. A common choice is **ZCA whitening**, which rotates back to the original axes with $R=Q$:

```math
z=Q\Lambda^{-1/2}Q^\top x=\Sigma^{-1/2}x .
```

For the example, $`\Sigma^{-1/2}\approx\begin{bmatrix}0.789&-0.211\cr-0.211&0.789\end{bmatrix}`$. The first output is mostly the first input, so whitened images still look like images.

Among all whitenings, ZCA moves the data least on average. To see it, expand $\mathbb E\Vert x-Wx\Vert^2=\mathbb E\Vert x\Vert^2-2\mathbb E[x^\top Wx]+\mathbb E\Vert Wx\Vert^2$. The first term is fixed, and the last is always $\mathrm{tr}(I)$. So we want $\mathbb E[x^\top Wx]=\mathrm{tr}(W\Sigma)$ to be as large as possible. Every whitening has the form $W=R\Lambda^{-1/2}Q^\top$ with $RR^\top=I$. Then $\mathrm{tr}(W\Sigma)=\mathrm{tr}(R\Lambda^{1/2}Q^\top)=\mathrm{tr}(Q^\top R\Lambda^{1/2})$. The matrix $Q^\top R$ has orthonormal columns, so none of its diagonal entries exceeds 1. The trace is largest when they are all 1, which means $R=Q$.

**White does not mean independent.** Whitening removes linear relations only. If $u$ is uniform on $[-1,1]$, then $u$ and $u^2$ have covariance $\mathbb E[u^3]-\mathbb E[u]\mathbb E[u^2]=0$, although the second is completely determined by the first. Uncorrelated variables are guaranteed to be independent when they are jointly Gaussian, but not in general. Independent component analysis (Chapter 10) goes further for this reason.

**Small eigenvalues.** If an eigenvalue is zero, that direction has no variance and cannot be scaled to variance one. Keep only the directions with positive eigenvalues. If an eigenvalue is tiny, dividing by its square root amplifies noise. A common remedy divides by $\sqrt{\lambda_i+\epsilon}$, so that the new variance is $\lambda_i/(\lambda_i+\epsilon)$. For eigenvalues 4 and 0 and $\epsilon=1$, the new variances are 0.8 and 0.

### Principal component analysis

PCA looks for the $k$ directions that keep as much of the data as possible. Chapter 10 treats it as a method. Here we show how it follows from this chapter.

Let the columns of $Q_k$ be $k$ orthonormal directions and $P=Q_kQ_k^\top$ the projection onto their span. For a centred vector $x$, Pythagoras' rule says

```math
\Vert x\Vert^2=\Vert Px\Vert^2+\Vert x-Px\Vert^2 .
```

The left side does not depend on our choice. Making the average reconstruction error $\Vert x-Px\Vert^2$ small is therefore the same as making the average kept part $\Vert Px\Vert^2$ large. "Least error" and "most variance" are one problem.

For one direction $q$ the kept variance is $q^\top\Sigma q$, a Rayleigh quotient. It is largest for the top eigenvector, where it equals $\lambda_1$. For $k$ directions, the budget argument from the Eckart–Young proof applies. The kept variance is $\mathrm{tr}(P\Sigma)=\sum_i\lambda_iw_i$ with $w_i=\Vert Pv_i\Vert^2$, where $v_i$ are the eigenvectors of $\Sigma$. Each weight is between 0 and 1 and they add up to $k$. The best choice puts weight 1 on the $k$ largest eigenvalues. So the answer is the span of the first $k$ eigenvectors, and it keeps the variance $\lambda_1+\cdots+\lambda_k$. If $\lambda_k=\lambda_{k+1}$, several choices are equally good.

For $`\Sigma=\begin{bmatrix}2&1\cr1&2\end{bmatrix}`$ the first component is $(1,1)/\sqrt2$, and it keeps the share $3/(3+1)=0.75$ of the variance.

PCA depends on units. If a length is changed from metres to millimetres, its variance grows by a factor of a million and that feature becomes the first component. When features have different units or very different ranges, divide each by its standard deviation first.

## Matrix calculus

### Gradients, Jacobians and shapes

Start with a function of two variables, $f(x)=x_1^2+3x_1x_2$. Its **partial derivatives** are $2x_1+3x_2$ and $3x_1$. The **gradient** collects them in a vector with the same shape as $x$. At $x=(1,2)$ it is $(8,3)$. For a small change $dx$, the function changes by about $df=8\thinspace dx_1+3\thinspace dx_2=\nabla f^\top dx$.

If the variable is a matrix $X$, the gradient $\nabla_Xf$ is a matrix of the same shape, with $\partial f/\partial X_{ij}$ in position $(i,j)$. The rule "the gradient of a scalar has the shape of the variable" catches most mistakes.

If the output is a vector, $f:\mathbb R^n\to\mathbb R^m$, there is one gradient per output. Stacking them as rows gives the **Jacobian** $J$, an $m\times n$ matrix with $J_{ij}=\partial f_i/\partial x_j$. It is the matrix of the best linear approximation: $f(x+dx)\approx f(x)+J\thinspace dx$. For $f(x)=Ax$ the Jacobian is simply $A$. When $m=1$, the Jacobian is the gradient written as a row.

**The chain rule is a matrix product.** If $y=f(x)$ and $z=g(y)$, then $dz=J_g\thinspace dy=J_gJ_f\thinspace dx$, so the Jacobian of the composition is $J_gJ_f$.

### Why backpropagation never builds a Jacobian

A network ends in one number, the loss. For three layers its derivative is $\bar y^\top J_3J_2J_1$, where the row vector $\bar y^\top$ is the derivative of the loss with respect to the last output. Suppose each $J$ is $n\times n$. From left to right, every step is a row vector times a matrix, about $2n^2$ operations. From right to left, we would first multiply matrices, about $2n^3$ each. Backpropagation goes from left to right.

A product $\bar y^\top J$ is a **vector–Jacobian product**, or VJP. It asks how the loss depends on the input of a layer, given how it depends on the output. A product $J\thinspace dx$ is a **Jacobian–vector product**, or JVP. It asks how the output changes when the input moves along $dx$. One VJP per layer gives the gradient of one output with respect to all inputs, which is called reverse mode. One JVP per layer gives the derivative of all outputs along one input direction, which is forward mode. Training has one output and millions of inputs, so it uses reverse mode.

Layers provide the products without ever storing the Jacobian. For an elementwise function such as ReLU, the Jacobian is diagonal, and the VJP is an elementwise multiplication. For a mini-batch layer $Y=XW^\top$ with batch size 32, 1000 inputs and 500 outputs, the full Jacobian of $Y$ with respect to $W$ has $(32\cdot500)\times(500\cdot1000)$ entries, that is $8\times10^9$. The gradient we need has only $500\times1000$ entries.

**The Jacobian of the softmax.** Let $p_i=e^{z_i}/\sum_ke^{z_k}$. Taking logarithms, $\log p_i=z_i-\log\sum_ke^{z_k}$. Differentiate with respect to $z_j$. The first term gives $\delta_{ij}$, which is 1 if $i=j$ and 0 otherwise. The second gives $-e^{z_j}/\sum_ke^{z_k}=-p_j$. The left side gives $(\partial p_i/\partial z_j)/p_i$. So

```math
\frac{\partial p_i}{\partial z_j}=p_i(\delta_{ij}-p_j),\qquad J=\mathrm{diag}(p)-pp^\top .
```

For $p=(0.5,0.3,0.2)$ the first row is $(0.25,-0.15,-0.10)$. It adds to zero, because raising all inputs by the same amount changes nothing. With the cross-entropy loss $L=-\log p_c$ for the correct class $c$, the logarithm formula gives $\partial L/\partial z_j=p_j-\delta_{cj}$ directly: prediction minus target.

### The differential method

Tables of matrix derivatives are hard to remember, and books use different conventions. It is safer to compute the small change $df$ caused by a small change $dX$ and bring it to the form

```math
df=\mathrm{tr}(G^\top dX)=\sum_{ij}G_{ij}\thinspace dX_{ij}.
```

The matrix $G$ is then the gradient, by the definition of partial derivatives. For vectors the form is $df=g^\top dx$. We need only four rules: differentials are linear, the product rule is $d(XY)=dX\thinspace Y+X\thinspace dY$ with the order kept, a number equals its own transpose and its own trace, and $\mathrm{tr}(ABC)=\mathrm{tr}(CAB)$.

**Linear form.** For $f(x)=a^\top x$ we have $df=a^\top dx$, so $\nabla f=a$.

**Quadratic form.** For $f(x)=x^\top Ax$ the product rule gives $df=dx^\top Ax+x^\top A\thinspace dx$. The first term is a number, so it equals its transpose $x^\top A^\top dx$. Together $df=x^\top(A+A^\top)dx$, so

```math
\nabla_x(x^\top Ax)=(A+A^\top)x,
```

which is $2Ax$ when $A$ is symmetric. Compare with the first example of this section: $x_1^2+3x_1x_2$ has $`A=\begin{bmatrix}1&3\cr0&0\end{bmatrix}`$, so $`A+A^\top=\begin{bmatrix}2&3\cr3&0\end{bmatrix}`$. At $(1,2)$ this gives $(8,3)$, as before.

**Least squares.** For $f(x)=\tfrac12\Vert Ax-b\Vert^2$ put $r=Ax-b$. Then $dr=A\thinspace dx$ and $df=r^\top dr=r^\top A\thinspace dx$. So $\nabla f=A^\top r=A^\top(Ax-b)$.

**Traces.** For $f(X)=\mathrm{tr}(A^\top X)$, $df=\mathrm{tr}(A^\top dX)$, so the gradient is $A$. For $f(X)=\tfrac12\Vert X\Vert_F^2$, $df=\mathrm{tr}(X^\top dX)$, so the gradient is $X$.

**The inverse.** Differentiate $XX^{-1}=I$. The right side is constant, so $dX\thinspace X^{-1}+X\thinspace d(X^{-1})=0$. Multiply from the left by $X^{-1}$:

```math
d(X^{-1})=-X^{-1}\thinspace dX\thinspace X^{-1}.
```

For $1\times1$ matrices this is the familiar $d(1/x)=-dx/x^2$. For larger ones, the two factors must stay on their own sides.

**The log-determinant.** Suppose $X$ is invertible, and write $X+dX=X(I+H)$ with $H=X^{-1}dX$. The product rule for determinants gives $\det(X+dX)=\det X\cdot\det(I+H)$. For a $2\times2$ matrix, $\det(I+H)=(1+H_{11})(1+H_{22})-H_{12}H_{21}$. To first order in the small entries this is $1+H_{11}+H_{22}=1+\mathrm{tr}H$. The same holds in any size, because every other term of the determinant contains at least two off-diagonal entries or two diagonal entries of $H$. Since $\log(1+t)\approx t$,

```math
d\log|\det X|=\mathrm{tr}(X^{-1}dX),\qquad\nabla_X\log|\det X|=X^{-\top}.
```

Here $X^{-\top}$ is the transposed inverse. For $1\times1$ matrices this is the derivative $1/x$ of $\log|x|$. As a check, take the matrix with diagonal $(2,4)$. Its determinant is 8. Changing the first entry to 2.01 changes the log-determinant by $\log(8.04/8)\approx0.00499$, and the formula predicts $0.01/2=0.005$.

**Always test a gradient numerically.** For a small $h$ such as $10^{-5}$ and a random direction $D$ of the same shape as $X$, compare

```math
\frac{f(X+hD)-f(X-hD)}{2h}\qquad\text{with}\qquad\mathrm{tr}(G^\top D).
```

In double precision the two should agree to many digits. If $h$ is too large, the approximation is poor. If it is too small, the subtraction loses the digits. One test of a random direction checks all entries of $G$ at once, although an unlucky direction could hide an error, so repeat it a few times.

### The linear layer's backward pass

Let $y=Wx$ with

```math
W=\begin{bmatrix}1&2\cr3&4\cr5&6\end{bmatrix},\qquad x=\begin{bmatrix}1\cr-1\end{bmatrix},\qquad\bar y=\begin{bmatrix}1\cr0\cr2\end{bmatrix}.
```

The bar means "derivative of the loss with respect to", so $\bar y$ arrives from the layer above. We want $\bar x$ and $\bar W$. A small change gives

```math
dL=\bar y^\top dy=\bar y^\top(dW\thinspace x+W\thinspace dx).
```

The second term is $(W^\top\bar y)^\top dx$, so $\bar x=W^\top\bar y$. The first term is a number, equal to its trace: $\bar y^\top dW\thinspace x=\mathrm{tr}(x\bar y^\top dW)=\mathrm{tr}((\bar yx^\top)^\top dW)$. So

```math
\bar x=W^\top\bar y,\qquad\bar W=\bar yx^\top .
```

With the numbers, $\bar x=(1+10,\ 2+12)=(11,14)$, and

```math
\bar W=\begin{bmatrix}1\cr0\cr2\end{bmatrix}\begin{bmatrix}1&-1\end{bmatrix}=\begin{bmatrix}1&-1\cr0&0\cr2&-2\end{bmatrix}.
```

The weight gradient is an outer product of the output error and the input. Its shape is that of $W$. Its rank is one for a single example. For a batch with inputs in the rows of $X$ and $Y=XW^\top$, the outer products of the examples add up: $\bar W=\bar Y^\top X$ and $\bar X=\bar YW$. Chapter 2 builds backpropagation from these formulas.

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

"Is an MLP invariant?" cannot be answered as asked. Invariant to what? A function $f$ is **invariant** to a transformation $T$ if transforming the input changes nothing: $f(Tx)=f(x)$. It is **equivariant** if transforming the input transforms the output in a corresponding way: $f(Tx)=T'f(x)$, where often $T'=T$. A classifier that gives the same label to a rotated image is rotation-invariant. A convolution is translation-equivariant, apart from effects at the border: if the input is shifted, the feature map is shifted.

The transformation that matters for sequences is a change of order. Suppose three tokens are the rows of $X$, and we want the order (third, first, second). A **permutation matrix** does it:

```math
P=\begin{bmatrix}0&0&1\cr1&0&0\cr0&1&0\end{bmatrix},\qquad
P\begin{bmatrix}1&2\cr3&4\cr5&6\end{bmatrix}=\begin{bmatrix}5&6\cr1&2\cr3&4\end{bmatrix}.
```

Each row and each column of $P$ contains one 1. Its rows are perpendicular unit vectors, so $PP^\top=P^\top P=I$. Multiplying by $P$ from the left reorders rows. Multiplying by $P^\top$ from the right reorders columns in the same way.

### The token-wise MLP is permutation-equivariant

A Transformer applies the same MLP $f$ to each row of $X$ separately. If the rows are reordered first, the same outputs appear in the new order. Writing $F(X)$ for the matrix with the rows $f(x_1),\ldots,f(x_S)$,

```math
F(PX)=PF(X).
```

So the MLP is equivariant to permutations of the tokens. It is not invariant, because the output rows do move. Averaging the rows afterwards gives an invariant result, since an average does not depend on the order. The same holds for a sum or a maximum. A network of the form "same function on each element, then a symmetric pooling" is called **Deep Sets** and is a standard choice for sets.

An MLP on the flattened sequence is different. It has separate weights for every position, so in general it is neither invariant nor equivariant.

### Self-attention is permutation-equivariant

Take self-attention without position information and without a mask:

```math
Q=XW_Q,\quad K=XW_K,\quad V=XW_V,\qquad\mathrm{Attn}(X)=\mathrm{softmax}(QK^\top/\sqrt d)V .
```

*Step 1.* Replace $X$ by $PX$. The projections act on each row, so the new matrices are $PQ$, $PK$ and $PV$.

*Step 2.* The new scores are $(PQ)(PK)^\top=P(QK^\top)P^\top$. The score table has its rows and its columns reordered in the same way.

*Step 3.* The softmax acts on each row. Reordering whole rows just moves the results. Reordering the entries inside a row does not change the sum of the exponentials, so the probabilities are reordered in the same way. Hence $\mathrm{softmax}(PMP^\top)=P\thinspace\mathrm{softmax}(M)P^\top$ for any score table $M$.

*Step 4.* Multiply by the new values and use $P^\top P=I$:

```math
\mathrm{Attn}(PX)=P\thinspace\mathrm{softmax}(QK^\top/\sqrt d)\thinspace P^\top PV=P\thinspace\mathrm{Attn}(X).
```

A stack of equivariant layers is equivariant. So without position information, "dog bites man" and "man bites dog" produce the same output vector for "dog". Nothing in the network represents "first" or "second". Position must be added: by learned or sinusoidal embeddings, relative biases, RoPE or ALiBi, which are the subject of Chapter 17.

A causal mask also breaks the symmetry, because the mask is not reordered together with the tokens. The first token sees one token, the second sees two, and so on. This is why decoder-only models without position encodings can still learn something about position.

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

## Iterative methods for large systems

### Conjugate gradients

Sometimes a matrix is too large to store, but we can compute $Av$ for any vector $v$. The Hessian of a network is one example, and a huge sparse matrix is another. **Conjugate gradients** (CG) solves $Ax=b$ using only such products. It requires $A$ to be symmetric positive definite.

**Turn the system into a minimization.** Consider $f(x)=\tfrac12x^\top Ax-b^\top x$. Its gradient is $Ax-b$, which is zero exactly at the solution. Since $A$ is positive definite, $f$ is a bowl with this single minimum. The **residual** $r=b-Ax$ is the negative gradient, the direction of steepest descent.

Steepest descent always moves along the current residual. In a long, narrow valley it zigzags, and each step partly undoes the previous ones. CG avoids this by choosing directions that do not disturb one another. Two directions are **$A$-orthogonal**, or conjugate, if $p_i^\top Ap_j=0$. After minimizing along $p_i$, moving along a conjugate direction $p_j$ does not spoil the result: the slope along $p_i$, which is $-p_i^\top r$, changes by a multiple of $p_i^\top Ap_j=0$.

**The algorithm.** Start with $r_0=b-Ax_0$ and $p_0=r_0$. Then repeat:

```math
\alpha_k=\frac{r_k^\top r_k}{p_k^\top Ap_k},\qquad x_{k+1}=x_k+\alpha_kp_k,\qquad r_{k+1}=r_k-\alpha_kAp_k,
```

```math
\beta_k=\frac{r_{k+1}^\top r_{k+1}}{r_k^\top r_k},\qquad p_{k+1}=r_{k+1}+\beta_kp_k .
```

In words: walk along $p_k$ to the lowest point, update the residual, then take the new residual as a direction after correcting it with a multiple of the old direction.

**By hand.** Let $`A=\begin{bmatrix}2&1\cr1&2\end{bmatrix}`$, $b=(3,0)$ and $x_0=0$. Then $r_0=p_0=(3,0)$ and $Ap_0=(6,3)$. The step is $\alpha_0=9/18=0.5$. So $x_1=(1.5,0)$ and $r_1=(3,0)-0.5(6,3)=(0,-1.5)$. The correction is $\beta_0=2.25/9=0.25$, which gives $p_1=(0,-1.5)+0.25(3,0)=(0.75,-1.5)$. Then $Ap_1=(0,-2.25)$. The first direction $(3,0)$ is indeed perpendicular to it. The second step is $\alpha_1=2.25/3.375=2/3$, and $x_2=(1.5+0.5,\ -1)=(2,-1)$. Checking, $Ax_2=(3,0)=b$. Two steps solve a system with two unknowns.

**Where the step length comes from.** Along $p_k$ the objective changes by

```math
f(x_k+\alpha p_k)-f(x_k)=-\alpha r_k^\top p_k+\tfrac12\alpha^2p_k^\top Ap_k .
```

This is a parabola in $\alpha$ that opens upward. Its derivative is zero at $\alpha=r_k^\top p_k/p_k^\top Ap_k$. After this step the new residual is perpendicular to $p_k$, because the slope along $p_k$ is zero. The same was true one step earlier, so $r_k^\top p_{k-1}=0$, and $r_k^\top p_k=r_k^\top(r_k+\beta_{k-1}p_{k-1})=r_k^\top r_k$. This gives the formula for $\alpha_k$.

**Where the correction comes from.** We want $p_{k+1}^\top Ap_k=0$. Inserting $p_{k+1}=r_{k+1}+\beta_kp_k$ gives $\beta_k=-r_{k+1}^\top Ap_k/p_k^\top Ap_k$. To simplify, use $Ap_k=(r_k-r_{k+1})/\alpha_k$. The residuals are perpendicular to each other (shown next), so $-r_{k+1}^\top Ap_k=r_{k+1}^\top r_{k+1}/\alpha_k$. Since $\alpha_kp_k^\top Ap_k=r_k^\top r_k$, the formula for $\beta_k$ follows.

**Why one correction is enough.** We forced $p_{k+1}$ to be conjugate only to $p_k$. Why is it also conjugate to all earlier directions? Argue by induction: suppose that $p_0,\ldots,p_k$ are conjugate, and that $r_k$ is perpendicular to $p_0,\ldots,p_{k-1}$.

First, $r_{k+1}=r_k-\alpha_kAp_k$ is perpendicular to every earlier $p_i$, because both terms are, and to $p_k$ by the choice of the step. Second, each residual is a combination of directions, $r_i=p_i-\beta_{i-1}p_{i-1}$, so $r_{k+1}$ is perpendicular to all earlier residuals too. Third, for $i< k$ the vector $Ap_i=(r_i-r_{i+1})/\alpha_i$ is a combination of earlier residuals, so $r_{k+1}^\top Ap_i=0$. Therefore $p_{k+1}^\top Ap_i=r_{k+1}^\top Ap_i+\beta_kp_k^\top Ap_i=0$. $\square$

This is why CG is cheap. It stores four vectors and needs one product with $A$ per step, yet it behaves as if it remembered all earlier directions.

### How fast does CG converge?

After $k$ steps CG has explored the span of $r_0,Ar_0,\ldots,A^{k-1}r_0$. This is called a **Krylov space**. Within $x_0$ plus this space, $x_k$ is the exact minimizer of $f$: the slope is zero along every direction used, and $f$ is a bowl.

To measure the error, use the **$A$-norm** $\Vert v\Vert_A=\sqrt{v^\top Av}$. If $x_\ast$ is the solution, inserting $b=Ax_\ast$ gives $f(x)-f(x_\ast)=\tfrac12\Vert x-x_\ast\Vert_A^2$. So CG makes this error as small as the space allows.

What can the space achieve? Every candidate is $x_0$ plus a combination of powers of $A$ applied to $r_0=A(x_\ast-x_0)$. Its error therefore has the form $p(A)(x_\ast-x_0)$, where $p$ is a polynomial of degree at most $k$ with $p(0)=1$. Along an eigenvector with eigenvalue $\lambda_i$, the error is multiplied by $p(\lambda_i)$. CG picks the best such polynomial automatically.

If $A$ has only $m$ distinct eigenvalues, a polynomial of degree $m$ can be zero at all of them. For the eigenvalues 1 and 3, $p(\lambda)=(1-\lambda)(1-\lambda/3)$ works. So in exact arithmetic CG finishes in at most $m$ steps, whatever the size of the matrix.

For eigenvalues spread between $\lambda_{\min}$ and $\lambda_{\max}$, choosing Chebyshev polynomials, which stay as small as possible on an interval, gives the standard bound. We state it without the polynomial calculation:

```math
\Vert x_k-x_\ast\Vert_A\le2\left(\frac{\sqrt\kappa-1}{\sqrt\kappa+1}\right)^k\Vert x_0-x_\ast\Vert_A,\qquad\kappa=\frac{\lambda_{\max}}{\lambda_{\min}} .
```

For gradient descent with the best fixed step, the corresponding factor is $(\kappa-1)/(\kappa+1)$, without the square roots. With $\kappa=10^4$ and a target of $10^{-6}$, the CG bound asks for 726 steps and the gradient-descent bound for about 69,078. Both are worst cases. When the eigenvalues form a few clusters, CG is much faster than its bound.

On a computer, rounding slowly destroys the conjugacy. The statement about finishing in $m$ steps is then only approximately true, and a program should verify the true residual $b-Ax$ before it stops.

### Preconditioning and cautions

If $\kappa$ is large, change the problem. A **preconditioner** is a symmetric positive definite matrix $M$ that resembles $A$ but is easy to solve with. Preconditioned CG solves $Mz=r$ in every step and uses $z$ in place of $r$ for the directions, and $r^\top z$ in place of $r^\top r$. This is equivalent to CG on $M^{-1/2}AM^{-1/2}$, which is symmetric positive definite and, if $M$ is well chosen, has a small condition number. The simplest choice is the diagonal of $A$. For $A=\mathrm{diag}(1,100)$ it is perfect: the transformed matrix is the identity and one step is enough. More elaborate choices reduce the number of steps but cost more per step, so compare total time.

Three assumptions are easy to break in machine learning. The matrix must be positive definite. The Hessian of a network often has negative eigenvalues, and then $p^\top Ap$ can be negative, $f$ has no minimum along $p$, and the step formula walks to a maximum. Add damping, $H+\lambda I$ with $\lambda$ large enough, or use a trust-region version of CG that stops at the boundary when it meets negative curvature. The matrix must also stay fixed. If every Hessian product uses a new mini-batch, the directions are no longer conjugate for any single matrix. The same is true of a preconditioner that changes between steps. Finally, running CG on the normal equations squares the condition number, even if $A^\top A$ is never formed. The method LSQR is a more stable arrangement for least squares.

The code below takes a function for $Av$, checks for negative curvature, and accepts a result only after computing the true residual. If it reaches the step limit, it returns the residual it has, so the caller must look at it.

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

**Exercise 1.CG1.** A symmetric positive definite matrix has a million rows but only five distinct eigenvalues. Does CG need a million steps?

**Solution.** No. A polynomial of degree five with $p(0)=1$ can be zero at all five eigenvalues, so in exact arithmetic CG finishes in at most five steps. Rounding may add a few. The dimension still determines the memory and the cost of each product.

### Lanczos: eigenvalues from matrix–vector products

Suppose you can multiply by a huge symmetric matrix and want its largest eigenvalue. Power iteration keeps only the latest vector and throws away the rest. The **Lanczos method** keeps the whole Krylov space and looks for the best answer inside it.

It builds an orthonormal basis $q_1,q_2,\ldots$ by Gram–Schmidt: multiply the latest vector by $A$ and subtract its components along the earlier vectors. Because $A$ is symmetric, most of these components are already zero. For $i< j-1$ we have $q_i^\top Aq_j=(Aq_i)^\top q_j=0$, since $Aq_i$ lies in the span of $q_1,\ldots,q_{i+1}$. Only the last two vectors need to be subtracted. With $\beta_0q_0=0$,

```math
w=Aq_j-\alpha_jq_j-\beta_{j-1}q_{j-1},\qquad\alpha_j=q_j^\top Aq_j,\qquad\beta_j=\Vert w\Vert,\qquad q_{j+1}=w/\beta_j .
```

Collect the vectors as the columns of $Q_k$. Then $T_k=Q_k^\top AQ_k$ is a small $k\times k$ matrix with the $\alpha_j$ on its diagonal and the $\beta_j$ next to it. Its eigenvalues are called **Ritz values**, and they approximate eigenvalues of $A$. If $T_kz=\theta z$ with $\Vert z\Vert=1$, the approximate eigenvector is $u=Q_kz$, and its residual can be read off cheaply:

```math
\Vert Au-\theta u\Vert=\beta_k|z_k|,
```

where $z_k$ is the last entry of $z$. The reason is the relation $AQ_k=Q_kT_k+\beta_kq_{k+1}e_k^\top$, which only collects the recurrences in one line. Here $e_k^\top=(0,\ldots,0,1)$.

**By hand.** Take $`A=\begin{bmatrix}2&1\cr1&2\end{bmatrix}`$ and $q_1=(1,0)$. Then $Aq_1=(2,1)$, so $\alpha_1=2$, $w=(0,1)$ and $\beta_1=1$. After one step the Ritz value is 2, with residual 1. The true eigenvalues are 3 and 1, both at distance 1 from 2. After a second step, $T_2=A$ and the answer is exact.

**What a residual proves.** For a symmetric matrix and a unit vector $u$, some eigenvalue lies within $\Vert Au-\theta u\Vert$ of $\theta$. To see it, write $u=\sum_ic_iv_i$ in eigenvectors. Then $\Vert Au-\theta u\Vert^2=\sum_i(\lambda_i-\theta)^2c_i^2$ is a weighted average of the squared distances, so the smallest distance cannot exceed the residual. This says *some* eigenvalue, not the largest one.

Rounding damages the method in a peculiar way: the basis loses its orthogonality once a Ritz value has converged, and copies of the same eigenvalue appear. The code below therefore subtracts the components along all stored vectors, which costs more memory and time. Libraries do this selectively.

### MINRES and GMRES: when CG does not apply

CG needs positive definiteness. For other matrices, one can still search the Krylov space, but for the vector with the **smallest residual** $\Vert b-Ax\Vert$.

If $A$ is symmetric but has negative eigenvalues, the Lanczos basis can be used. The method is called **MINRES**, and it also needs only a few stored vectors. If $A$ is not symmetric, the short recurrence is lost, and each new vector must be made orthogonal to all earlier ones. This longer process is called **Arnoldi**, and the method built on it is **GMRES**. Arnoldi gives $AQ_k=Q_{k+1}\overline H_k$, where $\overline H_k$ is a small $(k+1)\times k$ matrix. If $x_0=0$, then $b=\beta q_1$ with $\beta=\Vert b\Vert$. For $x=Q_ky$ the residual is $Q_{k+1}(\beta e_1-\overline H_ky)$. Since $Q_{k+1}$ preserves lengths, only a small least-squares problem has to be solved:

```math
\min_y\Vert\beta e_1-\overline H_ky\Vert .
```

The residual never grows as the space grows. But memory grows with every step, so practical codes restart after a fixed number of steps and discard the basis. A restart can destroy convergence.

**An example of failure.** Let $`A=\begin{bmatrix}0&1\cr1&0\end{bmatrix}`$, which swaps two coordinates, and $b=(1,0)$. The first Krylov direction is $b$ itself. A candidate $x=tb=(t,0)$ gives $Ax=(0,t)$ and the residual $(1,-t)$, which is shortest for $t=0$. So the first step makes no progress. If we restart now, the same thing happens forever. With two directions, $b$ and $Ab=(0,1)$, the solution $x=(0,1)$ is found at once. CG is not allowed here at all, because the eigenvalues of $A$ are $1$ and $-1$ and $b^\top Ab=0$.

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

These short programs assume well-scaled inputs. For real work use a tested library, and always compute the true residual at the end.

**Exercise 1.KR1.** A Ritz value has a tiny residual. Does this prove that it approximates the largest eigenvalue?

**Solution.** No. It proves that some eigenvalue is close by. If the starting vector has no component along the top eigenvector, the whole Krylov space misses it. For $A=\mathrm{diag}(100,1)$ and the start $(0,1)$, the residual is zero and the Ritz value is 1. A random start makes this unlikely, but the residual alone does not exclude it.

**Exercise 1.KR2.** In the swap example the matrix is invertible. Why does GMRES restarted after one step still fail?

**Solution.** The best correction within one direction is zero, so the residual after the step is again $b$. The restart rebuilds the same one-dimensional space. Invertibility guarantees that a solution exists, not that a restarted method finds it.

### Where gradient descent ends, and what early stopping does

Return to $L(x)=\tfrac12\Vert Ax-b\Vert^2$. Every gradient is $A^\top(Ax-b)$, a combination of the rows of $A$. So gradient descent moves only inside the row space and never touches the null-space part of the starting point. If the step size is stable, the limit is

```math
x_\infty=A^+b+(I-A^+A)x_0 .
```

The matrix $A^+A=\sum_{i\le r}v_iv_i^\top$ projects onto the row space, so $I-A^+A$ projects onto the null space. For the equation $x_1+x_2=2$ and the start $(3,0)$, the null-space part is $(1.5,-1.5)$, and the limit is $(1,1)+(1.5,-1.5)=(2.5,-0.5)$, as we found before. The limit is the solution closest to the starting point. It is the shortest solution only if the start has no null-space part, for example $x_0=0$. This is worth remembering when linear models are used as an analogy for the implicit bias of networks.

What if we stop early? Starting from zero, the error of coordinate $i$ shrinks by the factor $1-\eta\sigma_i^2$ per step. After $t$ steps,

```math
y_i^{(t)}=\underbrace{\big[1-(1-\eta\sigma_i^2)^t\big]}_{\text{filter}}\cdot\frac{c_i}{\sigma_i},\qquad c_i=u_i^\top b .
```

The filter grows from 0 to 1. Directions with large singular values are learned first, and weak directions last. The weak directions are the ones in which noise is amplified most, so stopping early acts as a regularizer, much like ridge.

How close is the analogy? Compare the two filters for $\eta=0.5$, $t=20$ and $\lambda=1/(\eta t)=0.1$.

| $\sigma_i^2$ | early stopping, $1-(1-\eta\sigma_i^2)^t$ | ridge, $\sigma_i^2/(\sigma_i^2+\lambda)$ |
|---|---|---|
| 0.01 | 0.0954 | 0.0909 |
| 1 | 1.0000 | 0.9091 |

For weak directions both filters are close to $\eta t\sigma_i^2=\sigma_i^2/\lambda$, which is why the choice $\lambda=1/(\eta t)$ matches them. For strong directions they differ. Early stopping resembles ridge, but it is not ridge with some hidden penalty.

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

**Exercise 1.IB1.** A model has more parameters than equations and was started with a nonzero null-space component. Can longer training with plain gradient descent on the squared error remove it?

**Solution.** No. Every gradient lies in the row space, so the null-space component never changes. An explicit penalty such as weight decay would shrink it. The training predictions alone cannot reveal it, because the null space does not affect them.

## How spectra react to perturbations

### Eigenvalues are stable, eigenvectors may not be

A covariance matrix estimated from data differs from the true one by some error matrix $E$. How far can the eigenvalues and eigenvectors move? Let $A$ and $E$ be symmetric and $\epsilon=\Vert E\Vert_2$.

**Eigenvalues.** For every unit vector $x$, $|x^\top(A+E)x-x^\top Ax|=|x^\top Ex|\le\epsilon$. If a function changes by at most $\epsilon$ at every point, its maximum also changes by at most $\epsilon$. So the largest eigenvalue moves by at most $\epsilon$. **Weyl's inequality** says that the same is true for every eigenvalue, when both lists are sorted:

```math
|\lambda_i(A+E)-\lambda_i(A)|\le\Vert E\Vert_2 .
```

The next section proves the general case. Singular values obey the same bound.

**Eigenvectors.** Here the *gap* between eigenvalues matters. Take

```math
A=\begin{bmatrix}1+\delta&0\cr0&1\end{bmatrix},\qquad E=\begin{bmatrix}0&\epsilon\cr\epsilon&0\end{bmatrix}.
```

The top eigenvector of $A$ is $(1,0)$. For $A+E$ it is rotated by an angle $\theta$ with $\tan2\theta=2\epsilon/\delta$. (Insert $(\cos\theta,\sin\theta)$ into the Rayleigh quotient, which becomes $1+\delta\cos^2\theta+\epsilon\sin2\theta$, and set the derivative $-\delta\sin2\theta+2\epsilon\cos2\theta$ to zero.) With $\epsilon=10^{-4}$ and a gap of $\delta=10^{-3}$, the angle is 0.099 radians, or 5.7 degrees. With a gap of $\delta=10^{-6}$ it is 0.783 radians, almost 45 degrees. The perturbation is the same tiny matrix. When two eigenvalues are nearly equal, a tiny change decides which mixture of the two directions counts as "first".

**The general bound.** Suppose the top eigenvalue of $A$ is separated from the others by the gap $\delta=\lambda_1-\lambda_2$, and $\epsilon<\delta/2$. Let $`\tilde u`$ be the unit top eigenvector of $A+E$, with eigenvalue $`\tilde\lambda`$, and let $\theta$ be its angle to $u_1$.

*Step 1.* Take the inner product of $`(A+E)\tilde u=\tilde\lambda\tilde u`$ with another eigenvector $u_j$ of $A$, where $j\ge2$. Since $`u_j^\top A\tilde u=\lambda_ju_j^\top\tilde u`$, we get

```math
(\tilde\lambda-\lambda_j)\thinspace u_j^\top\tilde u=u_j^\top E\tilde u .
```

*Step 2.* By Weyl, $`\tilde\lambda\ge\lambda_1-\epsilon`$, so $`\tilde\lambda-\lambda_j\ge\delta-\epsilon>0`$.

*Step 3.* Divide, square, and add over $j\ge2$. The sum of $`(u_j^\top\tilde u)^2`$ over $j\ge2$ is the squared length of the part of $`\tilde u`$ perpendicular to $u_1$, which is $\sin^2\theta$. The sum of $`(u_j^\top E\tilde u)^2`$ is at most $`\Vert E\tilde u\Vert^2\le\epsilon^2`$. So

```math
\sin\theta\le\frac{\epsilon}{\delta-\epsilon}\le\frac{2\epsilon}{\delta}.
```

This is a simple form of the **Davis–Kahan theorem**. The error is about the perturbation divided by the gap. $\square$

**A group of eigenvectors can be stable when its members are not.** In $\mathrm{diag}(2+\delta,2,0)$, a perturbation that mixes the first two coordinates rotates the first two eigenvectors, but the plane they span stays the same. In general, a subspace is stable if there is a large gap between its eigenvalues and the remaining ones. Gaps inside the group do not matter. So when comparing the principal components of two datasets, compare the projections $QQ^\top$, not the individual vectors. A flipped sign or a rotation inside a nearly equal pair is not a real change.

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

**Exercise 1.SP1.** The first two eigenvalues are almost equal, and both are far from the rest. What should a stability analysis of PCA look at?

**Solution.** The two-dimensional subspace, for example through its projection matrix. The large outer gap keeps the plane stable. The small inner gap means that the two directions within the plane can rotate freely.

### Is a large matrix automatically compressible?

No. Low-rank compression works when a few singular values carry most of the energy. The entries of a random Gaussian matrix are independent, and its energy is spread over all directions. The next experiment keeps rank 8 of two $128\times128$ matrices. The first is random. The second is built with rank six plus a little noise.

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

The relative error is 0.889 for the random matrix and 0.0071 for the structured one. Trained weight matrices usually lie somewhere between, so look at the singular values before promising a compression ratio. Remember also that a small error in the weights does not guarantee a small loss of quality on the task.

## Spectral theory beyond the first theorems

This section goes one level deeper. It proves Weyl's inequality for all eigenvalues, explains how the eigenvalues of a part of a matrix relate to those of the whole, and studies the nearest orthogonal matrix, which the optimizer Muon uses. Two related topics are in Chapter 10: the spectrum of pure noise (the Marčenko–Pastur law) and random projections (the Johnson–Lindenstrauss lemma). Tensor decompositions are there as well.

### Courant–Fischer: every eigenvalue is an optimum

The largest eigenvalue is the maximum of the Rayleigh quotient $R(x)=x^\top Ax/x^\top x$. What about the second largest? We could maximize over vectors perpendicular to $q_1$, but that needs $q_1$. The following description uses no eigenvectors.

Think of a game. You choose a subspace $S$ of dimension $k$. An opponent then picks the vector in $S$ with the smallest Rayleigh quotient. You want this smallest value to be as large as possible.

**Theorem (Courant–Fischer).** For a symmetric $n\times n$ matrix with eigenvalues $\lambda_1\ge\cdots\ge\lambda_n$, the value of this game is $\lambda_k$:

```math
\lambda_k=\max_{\dim S=k}\ \min_{x\in S,\ x\ne0}R(x).
```

**Proof.** Let $q_1,\ldots,q_n$ be orthonormal eigenvectors.

*You can secure $`\lambda_k`$.* Choose the span of $q_1,\ldots,q_k$. For any $x$ in it, $R(x)$ is a weighted average of $\lambda_1,\ldots,\lambda_k$, so it is at least $\lambda_k$.

*You cannot get more.* Let $S$ be any subspace of dimension $k$, and let $T$ be the span of $q_k,\ldots,q_n$, which has dimension $n-k+1$. The dimensions add to $n+1$, so $S$ and $T$ share a nonzero vector $x$. Since $x\in T$, $R(x)$ is a weighted average of $\lambda_k,\ldots,\lambda_n$, so it is at most $\lambda_k$. The opponent can pick this $x$. $\square$

Applying the theorem to $-A$ gives the mirror image, $\lambda_k=\min_{\dim T=n-k+1}\max_{x\in T,\ x\ne0}R(x)$.

**Weyl's inequality follows.** Replacing $A$ by $A+E$ changes $R(x)$ by at most $\Vert E\Vert_2$ for every $x$. Therefore every inner minimum changes by at most this amount, and so does the maximum over $S$.

### Interlacing: the eigenvalues of a part

Remove the last row and column of $`\begin{bmatrix}2&1\cr1&2\end{bmatrix}`$. What remains is the number 2, which lies between the eigenvalues 3 and 1 of the whole. This always happens.

**Corollary (Cauchy interlacing).** Let $Q$ be an $n\times m$ matrix with orthonormal columns, and let $\mu_1\ge\cdots\ge\mu_m$ be the eigenvalues of $B=Q^\top AQ$. Then

```math
\lambda_k\ge\mu_k\ge\lambda_{k+n-m},\qquad k=1,\ldots,m .
```

If $Q$ consists of columns of the identity, $B$ is $A$ with some rows and the matching columns removed. If one is removed, $m=n-1$, and each $\mu_k$ lies between $\lambda_k$ and $\lambda_{k+1}$.

**Proof.** *Upper bound.* For $y\in\mathbb R^m$ and $x=Qy$, we have $y^\top By=x^\top Ax$ and $\Vert y\Vert=\Vert x\Vert$. So the Rayleigh quotient of $B$ at $y$ equals that of $A$ at $x$. The game for $\mu_k$ is therefore the game for $\lambda_k$, except that you may only choose subspaces inside the range of $Q$. With fewer choices you cannot do better, so $\mu_k\le\lambda_k$.

*Lower bound.* Apply the upper bound to $-A$ and $-B$. Sorting reverses the order: the $j$-th largest eigenvalue of $-A$ is $-\lambda_{n-j+1}$, and that of $-B$ is $-\mu_{m-j+1}$. So $\mu_{m-j+1}\ge\lambda_{n-j+1}$. With $k=m-j+1$ this is $\mu_k\ge\lambda_{k+n-m}$. $\square$

Three uses. The largest Ritz value of Lanczos is the largest eigenvalue of $Q_k^\top AQ_k$, so in exact arithmetic it never exceeds $\lambda_{\max}$, and it can only grow as the space grows. If you drop features from a dataset, the variance of the first principal component cannot increase. And a principal submatrix of a positive semidefinite matrix is positive semidefinite, since its smallest eigenvalue is at least $\lambda_n\ge0$.

**Singular subspaces.** For singular vectors, the counterpart of Davis–Kahan is **Wedin's theorem** ([Wedin, 1972](https://doi.org/10.1007/BF01932678)), stated here without proof. Let $`\tilde A=A+E`$ and suppose $`\delta=\sigma_k(\tilde A)-\sigma_{k+1}(A)>0`$. Then the largest angle $\theta$ between the subspaces spanned by the first $k$ singular vectors of the two matrices, on the left or on the right, satisfies $\sin\theta\le\Vert E\Vert_2/\delta$. The message is the same: perturbation divided by gap.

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

For this random $8\times8$ matrix, all seven eigenvalues of the smaller block fall into the seven gaps. The closest call is a distance of 0.0112.

### The polar decomposition: the nearest orthogonal matrix

A complex number can be written as a length times a rotation. Matrices have a similar factorization. From the thin SVD of a matrix with $m\ge n$,

```math
A=U\Sigma V^\top=\underbrace{(UV^\top)}_{U_p}\underbrace{(V\Sigma V^\top)}_{H},
```

because $V^\top V=I$. The factor $H$ is symmetric positive semidefinite: it stretches along perpendicular axes. The factor $U_p$ has orthonormal columns: it only turns. For the matrix $`\begin{bmatrix}3&0\cr4&5\end{bmatrix}`$ from the SVD section, adding $u_1v_1^\top$ and $u_2v_2^\top$ gives $`U_p=\frac1{\sqrt5}\begin{bmatrix}2&-1\cr1&2\end{bmatrix}`$, a rotation by about 26.6 degrees.

**Theorem.** Among all $m\times n$ matrices $Q$ with orthonormal columns, $U_p$ is closest to $A$ in the Frobenius norm. The distance is $\sqrt{\sum_i(\sigma_i-1)^2}$.

**Proof.** *Step 1.* Expand the square, using $\Vert Q\Vert_F^2=\mathrm{tr}(Q^\top Q)=n$:

```math
\Vert A-Q\Vert_F^2=\Vert A\Vert_F^2+n-2\thinspace\mathrm{tr}(Q^\top A).
```

So the closest $Q$ is the one with the largest $\mathrm{tr}(Q^\top A)$.

*Step 2.* Insert $A=\sum_i\sigma_iu_iv_i^\top$. Since $\mathrm{tr}(Q^\top u_iv_i^\top)=v_i^\top Q^\top u_i=(Qv_i)^\top u_i$, we get $\mathrm{tr}(Q^\top A)=\sum_i\sigma_i(Qv_i)^\top u_i$.

*Step 3.* Both $Qv_i$ and $u_i$ are unit vectors, so each inner product is at most 1, and the trace is at most $\sum_i\sigma_i$. Equality holds if $Qv_i=u_i$ for all $i$, that is, for $Q=UV^\top$.

*Step 4.* The smallest squared distance is $\sum_i\sigma_i^2+n-2\sum_i\sigma_i=\sum_i(\sigma_i-1)^2$. $\square$

**Aligning two sets of vectors.** Suppose the columns of $B$ and $C$ are matching points, for instance the word vectors of the same words in two languages. Which rotation or reflection $Q$ brings $B$ closest to $C$? In $\Vert QB-C\Vert_F^2$ only the term $-2\thinspace\mathrm{tr}(Q^\top CB^\top)$ depends on $Q$. By the same proof, the answer is the polar factor of $CB^\top$. This is the **orthogonal Procrustes problem**. If $CB^\top$ has a zero singular value, the best $Q$ is not unique.

In optimization, the polar factor of a gradient matrix is the direction of steepest descent when the step is measured in the spectral norm. Muon is based on this fact (Chapter 5).

### Newton–Schulz: the polar factor without an SVD

An SVD at every training step is slow on accelerators, which are built for matrix products. **Newton–Schulz** uses only products. Assume that $A$ has independent columns. Start with $X_0=A/\Vert A\Vert_F$ and repeat

```math
X_{k+1}=\tfrac12X_k(3I-X_k^\top X_k).
```

*What a step does.* Write $X_k=U\thinspace\mathrm{diag}(s)V^\top$. Then $X_k^\top X_k=V\thinspace\mathrm{diag}(s^2)V^\top$, and

```math
X_{k+1}=U\thinspace\mathrm{diag}(\varphi(s))V^\top,\qquad\varphi(s)=\tfrac12(3s-s^3).
```

The singular vectors stay the same, and each singular value goes through the scalar function $\varphi$ separately. For example, starting from $s=0.5$ we get $0.6875$, then $0.869$, then $0.975$, then $0.999$. If all values reach 1, the matrix has become $UV^\top=U_p$.

*Why all values reach 1.* Dividing by the Frobenius norm puts all singular values in $(0,1]$. For $0< s<1$ we have $\varphi(s)-s=\tfrac12s(1-s^2)>0$, so the value grows. The derivative $\tfrac32(1-s^2)$ is positive there, so $\varphi$ is increasing, and the value never passes $\varphi(1)=1$. A growing sequence with an upper bound converges, and its limit must satisfy $\varphi(s)=s$, which leaves only $s=1$.

*How fast.* Near 1, put $s=1-e$. Expanding gives $\varphi(1-e)=1-\tfrac32e^2+\tfrac12e^3$, so an error $e$ becomes about $\tfrac32e^2$: 0.01 becomes 0.00015. Near 0, however, $\varphi(s)\approx1.5s$, so a small value grows only by a factor of 1.5 per step. A value $s_{\min}$ needs about $\log(1/s_{\min})/\log1.5$ steps to become of order one. Badly conditioned matrices therefore take many steps.

*When it fails.* A zero singular value stays zero, so for dependent columns the result is not orthonormal. If the start is not scaled properly, a value can be too large. The value $s=2$ goes to $\varphi(2)=-1$ and stays there, which gives a factor with a flipped direction. Values below $\sqrt3$ are safe.

The [original Muon implementation](https://kellerjordan.github.io/posts/muon/) uses a polynomial of degree five instead, $\psi(s)=as+bs^3+cs^5$ with $(a,b,c)=(3.4445,-4.7750,2.0315)$. Small values grow by a factor of 3.4 per step instead of 1.5. The price is that $\psi(1)=0.701$ is not 1, so the values do not converge to 1 but end up in a band around it. The optimizer tolerates this, and a fixed small number of steps, usually five, is enough.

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

The distance of the polar factor from $A$ is 12.2707, as the formula predicts. The best of 200 random orthonormal matrices is at 15.7075. The smallest singular value after scaling is $3.44\times10^{-3}$, and the error of the cubic iteration shows the two phases:

| steps | 5 | 10 | 15 | 20 |
|---|---|---|---|---|
| spectral error | 0.97 | 0.80 | 0.062 | $10^{-14}$ |

The scalar function predicts 13 steps to lift the smallest value above 0.5, and the rough formula gives 14.0. After that a few steps reach machine precision. Five steps of the degree-five polynomial send all starting values between 0.01 and 1 into the band from 0.682 to 1.134, and those between 0.001 and 1 into the band from 0.471 to 1.201.

**Exercise 1.SP2.** A Lanczos run of 20 steps on a Hessian reports a largest Ritz value of 41.3. What can you conclude about the largest eigenvalue?

**Solution.** By interlacing it is at least 41.3, in exact arithmetic. It may be much larger. If $H=\mathrm{diag}(100,41.3)$ and the search space is the span of $(0,1)$, the residual is exactly zero and the top eigenvalue is still 100. So report the value as a lower bound, repeat with other random starting vectors, and watch whether it still grows with more steps. On a computer, also check that the basis has stayed orthogonal, because the bound relies on it.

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

Most of these mistakes run without an error message, which is why they are worth memorizing.

| What was written | What goes wrong | What to do |
|---|---|---|
| `inv(A.T @ A) @ A.T @ b` | the condition number is squared, and correlated features lose all accuracy | `lstsq`, QR, or Cholesky on a regularized system |
| `log(det(A))` | the determinant overflows or underflows before the logarithm is taken | `slogdet`, or the diagonal of the Cholesky factor |
| a tiny singular value kept, or dropped, without a rule | the solution changes drastically | choose a tolerance and report it |
| "all eigenvalues are below one, so nothing can grow" | true in the long run only; a non-normal matrix can first amplify | look at singular values, or at the norm of the powers |
| a tensor of shape `(B,1)` minus one of shape `(B,)` | broadcasting silently makes a `(B,B)` table | compare shapes before a loss |
| a kernel or `view` that assumes contiguous memory | wrong or refused on transposed and broadcast tensors | check the strides, or make a copy |
| "the features are uncorrelated, so they are independent" | false outside the jointly Gaussian case | whitening and PCA remove correlation only |

## Hard interview questions with worked answers

The questions in this section are of the kind asked in the mathematics and ML-fundamentals rounds of research-scientist, applied-scientist, and quantitative-research interviews. They are not quotations of any company's questions. Each answer gives the reasoning an interviewer expects, and often the common wrong answer and the follow-up that usually comes next. The tags say which round the question resembles: *math* (a derivation at the whiteboard), *depth* (a question that probes whether a method is understood beyond its definition), *breadth* (a quick check across topics), and *debugging* (a failure to diagnose). The numerical claims are checked by the code at the end of the section.

**Q1 (math). "Prove that $A^\top A$ has the same rank as $A$. Why does an ML engineer care?"** Take $A\in\mathbb R^{n\times d}$. We show that the two matrices send exactly the same vectors to zero.

If $Ax=0$, then $A^\top Ax=A^\top0=0$. In the other direction, suppose $A^\top Ax=0$. Multiply by $x^\top$ on the left: $0=x^\top A^\top Ax=(Ax)^\top(Ax)=\Vert Ax\Vert^2$. Only the zero vector has length zero, so $Ax=0$. The null spaces are equal. Both matrices have $d$ columns, and rank–nullity says that the rank is $d$ minus the dimension of the null space. So the ranks are equal.

This matters because the normal equations $A^\top Aw=A^\top y$ have a unique solution exactly when $A^\top A$ is invertible, that is, when the columns of $A$ are linearly independent. That requires $n\ge d$. With more features than examples, least squares has infinitely many minimizers and something must choose among them. The pseudoinverse picks the shortest one. Ridge regression changes the problem so that only one is left.

The follow-up is usually "and numerically?" Even when $A^\top A$ is invertible, forming it squares the condition number, $\kappa(A^\top A)=\kappa(A)^2$. QR or the SVD is preferred when the columns are nearly dependent.

**Q2 (math). "What are the eigenvalues of $I+uv^\top$? What is its inverse?"** Start with $uv^\top$ alone. It sends $x$ to $u(v^\top x)$, a multiple of $u$. Every vector perpendicular to $v$ is sent to zero, and these vectors fill $d-1$ dimensions. That gives the eigenvalue 0 at least $d-1$ times. The eigenvalues add up to the trace, $\mathrm{tr}(uv^\top)=v^\top u$, so the last one is $v^\top u$. Its eigenvector is $u$, because $(uv^\top)u=(v^\top u)u$.

Adding the identity adds 1 to every eigenvalue. So $I+uv^\top$ has the eigenvalue 1 repeated $d-1$ times and the eigenvalue $1+v^\top u$ once. The determinant is their product, $1+v^\top u$. This is the **matrix determinant lemma**. The matrix is invertible exactly when $v^\top u\ne-1$.

For the inverse, guess the form $I-c\thinspace uv^\top$ with an unknown number $c$ and multiply out. Write $s=v^\top u$ and use $uv^\top uv^\top=s\thinspace uv^\top$:

```math
(I+uv^\top)(I-c\,uv^\top)=I+uv^\top-c\,uv^\top-cs\,uv^\top=I+\big(1-c(1+s)\big)uv^\top .
```

This is the identity when $c=1/(1+s)$. So

```math
(I+uv^\top)^{-1}=I-\frac{uv^\top}{1+v^\top u}.
```

This is the Sherman–Morrison formula for the identity. The general form, derived earlier in the chapter, updates a known inverse in $O(d^2)$ operations instead of $O(d^3)$. It is used in recursive least squares, in Kalman filters, in the LinUCB bandit (Chapter 31), and in quasi-Newton methods such as BFGS. A common error is to say that a rank-one matrix "has one eigenvalue". It has $d$ of them, and at most one is not zero.

**Q3 (math). "Compute $\mathbb E[x^\top Ax]$ for a random vector with mean $\mu$ and covariance $\Sigma$."** The trick is to turn the number into a trace. A number is a $1\times1$ matrix and equals its own trace, and a trace does not change when the factors are rotated: $x^\top Ax=\mathrm{tr}(x^\top Ax)=\mathrm{tr}(Axx^\top)$. The trace is a sum, so the expectation can move inside it. Finally, the definition $\Sigma=\mathbb E[xx^\top]-\mu\mu^\top$ gives $\mathbb E[xx^\top]=\Sigma+\mu\mu^\top$. Together:

```math
\mathbb E[x^\top Ax]=\mathrm{tr}\big(A\,\mathbb E[xx^\top]\big)=\mathrm{tr}\big(A(\Sigma+\mu\mu^\top)\big)=\mathrm{tr}(A\Sigma)+\mu^\top A\mu .
```

No Gaussian assumption is needed. In one dimension the formula says $\mathbb E[ax^2]=a\sigma^2+a\mu^2$, which is familiar.

An application is **Hutchinson's trace estimator**. Let the entries of $x$ be independent and equal to $+1$ or $-1$ with equal probability (**Rademacher** entries). Then $\mu=0$ and $\Sigma=I$, so $\mathbb E[x^\top Ax]=\mathrm{tr}(A)$. The trace of a Hessian or Jacobian can be estimated from products $Ax$ alone, without ever forming the matrix. Continuous normalizing flows use this (Chapter 23).

The follow-up is the variance, for a symmetric $A$. Because $x_i^2=1$ always, the diagonal part of $x^\top Ax$ is exactly $\mathrm{tr}(A)$ and does not vary:

```math
x^\top Ax=\mathrm{tr}(A)+2\sum_{i< j}A_{ij}x_ix_j .
```

Each product $x_ix_j$ has mean 0 and variance 1, and two different products are uncorrelated. So the variance is $\sum_{i< j}4A_{ij}^2$, which equals $2\sum_{i\ne j}A_{ij}^2$ because each pair is then counted twice. With standard Gaussian entries, $x_i^2$ does vary, with variance 2. This adds $2\sum_iA_{ii}^2$, for a total of $2\Vert A\Vert_F^2$. Random signs are therefore never worse than Gaussian numbers here.

**Q4 (depth). "A nonzero matrix has all eigenvalues equal to zero. Can repeated multiplication by it make vectors grow?"** Yes, for a while. Take $`N=\begin{pmatrix}0&c\cr0&0\end{pmatrix}`$ with a large $c$. Both eigenvalues are zero and $N^2=0$. Yet $Ne_2=(c,0)$, so a unit vector became $c$ times longer in one step before everything vanished.

The largest absolute eigenvalue, the **spectral radius** $\rho(A)$, describes only the long run. **Gelfand's formula** says that $\Vert A^k\Vert^{1/k}\to\rho(A)$ as $k$ grows. The first steps are governed by the norm, and $\rho(A)\le\Vert A\Vert_2$ always. For normal matrices, which have perpendicular eigenvectors, the two are equal and there is no surprise. For other matrices the norm can be far larger.

This matters for recurrent networks and linear recurrences (Chapters 15 and 19). The eigenvalues of the recurrent matrix may promise stability while signals and gradients still grow over a moderate number of steps. One attraction of state-space models with a diagonal matrix is that the eigenvalues then describe the powers exactly.

**Q5 (math). "Show that the ridge solution can be written in two ways, and say when each is cheaper."** With $X\in\mathbb R^{n\times d}$, the ridge estimate is $w=(X^\top X+\lambda I_d)^{-1}X^\top y$. To find the second form, start from a product that can be read in two ways:

```math
(X^\top X+\lambda I_d)X^\top=X^\top XX^\top+\lambda X^\top=X^\top(XX^\top+\lambda I_n).
```

For $\lambda>0$ both matrices in brackets are positive definite, hence invertible. Multiply on the left by the inverse of the first and on the right by the inverse of the second:

```math
X^\top(XX^\top+\lambda I_n)^{-1}=(X^\top X+\lambda I_d)^{-1}X^\top .
```

This is the **push-through identity**. So also $w=X^\top(XX^\top+\lambda I_n)^{-1}y$. The first form solves a $d\times d$ system at cost $O(nd^2+d^3)$. The second solves an $n\times n$ system at cost $O(n^2d+n^3)$. Use the second when there are many more features than examples.

The second form also teaches something. It says $w=X^\top\alpha$ with $\alpha=(XX^\top+\lambda I_n)^{-1}y$, so the solution is a combination of the training examples. A prediction $x^\top w=\sum_i\alpha_i\thinspace x^\top x_i$ uses the data only through dot products. Replacing the dot products by a kernel function gives kernel ridge regression (Chapter 8). If the rows of $X$ are independent and $\lambda\to0$, the second form tends to $X^\top(XX^\top)^{-1}y$, the shortest $w$ that fits the data exactly. Gradient descent on least squares started from zero reaches the same solution (Chapter 12).

**Q6 (math). "What are the eigenvalues of an orthogonal projection? What is its trace?"** Projecting twice is the same as projecting once, $P^2=P$. If $Pv=\lambda v$ with $v\ne0$, then $\lambda v=Pv=P^2v=\lambda^2v$, so $\lambda=\lambda^2$ and $\lambda$ is 0 or 1. An orthogonal projection is symmetric, so it has a full set of perpendicular eigenvectors. Those with eigenvalue 1 span the space onto which it projects. The trace is the sum of the eigenvalues, which counts the ones. Hence $\mathrm{tr}(P)=\mathrm{rank}(P)$.

In least squares with $d$ independent features, the **hat matrix** $H=X(X^\top X)^{-1}X^\top$ turns the observed $y$ into the fitted values, and its trace is $d$. The residual lives in the remaining $n-d$ dimensions. This is why the unbiased estimate of the noise variance divides the residual sum of squares by $n-d$.

For ridge regression the matrix $X(X^\top X+\lambda I)^{-1}X^\top$ plays the same role. Its nonzero eigenvalues are $s_i^2/(s_i^2+\lambda)$, where $s_i$ are the nonzero singular values of $X$. Its trace is called the **effective degrees of freedom**. It falls smoothly from $d$ towards 0 as $\lambda$ grows.

A frequent follow-up is leave-one-out validation without refitting. Let $\hat y$ be the prediction for example $i$ by the model trained without it. Now replace the observed $y_i$ by $\hat y$ and fit all $n$ examples. The model that left out example $i$ is still optimal: it has the smallest error on the others and zero error on this one. So the full fit to the changed data also predicts $\hat y$ at $i$. The fitted value is linear in the data, and changing entry $i$ from $y_i$ to $\hat y$ changes it by $H_{ii}(\hat y-y_i)$. Therefore

```math
\hat y=(Hy)_i+H_{ii}(\hat y-y_i).
```

Subtract both sides from $y_i$ and write $`r_i=y_i-(Hy)_i`$ for the ordinary residual. This gives $y_i-\hat y=r_i+H_{ii}(y_i-\hat y)$, and so

```math
y_i-\hat y=\frac{r_i}{1-H_{ii}} .
```

The number $H_{ii}$ lies between 0 and 1 and is called the **leverage**. An example with leverage near 1 pulls the fit onto itself, so its small residual is misleading.

**Q7 (depth). "Draw two random unit vectors in $\mathbb R^d$. What is their inner product, and why does this matter for embeddings and attention?"** All directions are equally likely, so we may turn the space until the first vector is $e_1=(1,0,\ldots,0)$. The inner product is then the first coordinate $u_1$ of a random unit vector $u$. Its mean is 0, because $u$ and $-u$ are equally likely. For the variance, note that $u_1^2+\cdots+u_d^2=1$ and that all $d$ terms have the same mean by symmetry. So $\mathbb E[u_1^2]=1/d$, and the typical cosine is about $1/\sqrt d$. In 1,024 dimensions this is about 0.03. Two random directions are nearly perpendicular. For large $d$ the distribution is close to $\mathcal N(0,1/d)$.

Three consequences are worth giving. First, a high-dimensional space has room for far more than $d$ nearly perpendicular directions, which is part of the explanation of how embeddings can store many features at once (**superposition**, Chapter 59). Second, a cosine of 0.2 means little in 10 dimensions and is far from chance in 1,000, so similarity thresholds do not transfer between dimensions. Real embeddings are not uniformly distributed either, so measure the cosine of unrelated pairs. Third, if the vectors are not normalized and have independent coordinates with mean 0 and variance 1, the dot product adds $d$ terms of variance 1 and has variance $d$. Dividing by $\sqrt{d_k}$ in attention brings it back to 1 (Chapter 16).

**Q8 (breadth). "PCA: do you take the eigendecomposition of the covariance matrix or the SVD of the data? Does it matter?"** In exact arithmetic they agree. Let $X_c=USV^\top$ be the SVD of the centred data. Since $U^\top U=I$,

```math
\frac{1}{n-1}X_c^\top X_c=\frac{1}{n-1}VSU^\top USV^\top=V\,\frac{S^2}{n-1}\,V^\top .
```

This is an eigendecomposition of the covariance matrix. The principal directions are the right singular vectors, and the explained variances are $s_i^2/(n-1)$. On a computer the SVD is more accurate, because forming the covariance squares the condition number and the smallest components are lost to rounding first.

Three mistakes are common. Without centring, the first component mostly points towards the mean. If features have different units and are not standardized, the one with the largest numbers dominates. And when there are many more features than examples, the $d\times d$ covariance is wasteful. Use the reduced SVD or the $n\times n$ Gram matrix. For very large matrices, randomized SVD finds the first $k$ components in about $O(ndk)$ operations.

**Q9 (math). "Give the gradients of $\mathrm{tr}(AX)$, $\log\det X$, and $\Vert Xw-y\Vert^2$."** Use the differential method of this chapter. Change $X$ by a small $dX$, write the change of the function as $df=\mathrm{tr}(G^\top dX)$, and read off the gradient $G$.

For the first, $df=\mathrm{tr}(A\thinspace dX)$, so $G^\top=A$ and the gradient is $A^\top$.

For the second, $X$ must be invertible with a positive determinant. Write $X+dX=X(I+X^{-1}dX)$. Then $\log\det(X+dX)=\log\det X+\log\det(I+X^{-1}dX)$. The eigenvalues of $I+X^{-1}dX$ are $1+\epsilon_i$ with small $\epsilon_i$, and $\sum_i\log(1+\epsilon_i)\approx\sum_i\epsilon_i=\mathrm{tr}(X^{-1}dX)$. So $df=\mathrm{tr}(X^{-1}dX)$ and the gradient is $X^{-\top}$, the transposed inverse. For a symmetric $X$ this is $X^{-1}$.

For the third, let $e=Xw-y$. Then $df=2e^\top de$. When $w$ changes, $de=X\thinspace dw$, and the gradient is $2X^\top e$. When $X$ changes, $de=dX\thinspace w$, and $df=2e^\top dX\thinspace w=\mathrm{tr}(2we^\top dX)$, so the gradient is $2ew^\top$.

The log-determinant gradient appears when a covariance matrix is fitted by maximum likelihood, in normalizing flows (Chapter 23), and in the training of Gaussian processes (Chapter 55). A typical follow-up asks for the second derivative of least squares in $w$. It is $2X^\top X$, and its condition number sets the speed of gradient descent (Chapter 5).

**Q10 (depth). "In which order should you multiply $Q K^\top V$ when there is no softmax?"** Let $Q,K\in\mathbb R^{n\times d}$ and $V\in\mathbb R^{n\times d_v}$, with $n$ tokens. Multiplying an $a\times b$ matrix by a $b\times c$ matrix costs about $2abc$ operations.

| Order | Cost | Intermediate result |
|---|---|---|
| $(QK^\top)V$ | $2n^2d+2n^2d_v$ | $n\times n$ |
| $Q(K^\top V)$ | $2nd\thinspace d_v+2nd\thinspace d_v=4nd\thinspace d_v$ | $d\times d_v$ |

The results are equal up to rounding, but the first cost grows with the square of the length and the second only linearly. This is the idea of **linear attention** (Chapter 21). It replaces the softmax by a feature map $\phi$ applied to queries and keys separately, so the output can be computed as $\phi(Q)(\phi(K)^\top V)$, followed by a normalization. In a causal model the small matrix $\sum_{j\le i}\phi(k_j)v_j^\top$ is updated token by token, like the state of a recurrent network.

With the ordinary softmax this is impossible. The softmax is a nonlinear function of each full row of $QK^\top$, so that matrix must be available before $V$ is multiplied.

**Q11 (debugging). "The Cholesky factorization of your covariance or kernel matrix fails. What is wrong and what do you do?"** Cholesky needs a symmetric positive definite matrix. It fails when the number under a square root is not positive. There are four usual reasons.

The matrix may be truly singular. A sample covariance from $n\le d$ points has rank at most $n-1$, and a kernel matrix with a repeated input has two equal rows. It may be positive definite but so badly conditioned that rounding makes a pivot negative. This is common for smooth kernels with a long length scale, where neighbouring rows are almost equal. It may have lost its symmetry through rounding. Or it may never have been a valid covariance, because of a bug or a similarity function that is not a kernel.

Find out which one it is before repairing it. Compare the matrix with its transpose, and look at the smallest eigenvalue. A value near $-10^{-16}$ times the largest one is rounding. A value of $-0.3$ times the largest is a bug.

For rounding problems, symmetrize with $(A+A^\top)/2$, use double precision, and add **jitter**, $A+\epsilon I$. Start with $\epsilon$ about $10^{-10}$ times the mean of the diagonal and multiply by ten until the factorization works. The 200-point kernel matrix in the code needs $10^{-10}$. For a sample covariance with too few examples, use shrinkage towards a simple matrix; the **Ledoit–Wolf** estimator chooses its strength from the data. Report what was added. Jitter changes the model: in a Gaussian process it is the same as assuming extra observation noise.

**Q12 (math). "Relate the spectral and Frobenius norms. When are they close?"** Let $s_1\ge\dots\ge s_r>0$ be the nonzero singular values. Then $\Vert A\Vert_2=s_1$ and $\Vert A\Vert_F^2=\sum_is_i^2$. The sum contains $s_1^2$ and has $r$ terms, none larger than $s_1^2$. So $s_1^2\le\Vert A\Vert_F^2\le rs_1^2$, and taking roots,

```math
\Vert A\Vert_2\le\Vert A\Vert_F\le\sqrt r\,\Vert A\Vert_2 .
```

The norms are equal for a rank-one matrix. They differ by the full factor $\sqrt r$ when all singular values are equal, as in an orthogonal matrix.

The ratio $\Vert A\Vert_F^2/\Vert A\Vert_2^2$ is the **stable rank**. It is at most the rank, and tiny singular values hardly change it. For the singular values $10,1,0.01$ the rank is 3 and the stable rank is about 1.01. It is used to describe how close a weight update is to low rank.

In GANs, **spectral normalization** divides a weight matrix by its spectral norm, estimated with a few steps of power iteration, so that the layer stretches no vector (Chapter 23). Dividing by the Frobenius norm would also guarantee this, but it could shrink the weights by a further factor of up to $\sqrt r$.

**Q13 (depth). "LoRA adds $\Delta W=BA$ with $B\in\mathbb R^{d\times r}$ and $A\in\mathbb R^{r\times k}$. What is the rank of the update, why is $B$ initialized to zero, and what goes wrong if both are zero?"** Every column of $BA$ is a combination of the $r$ columns of $B$, so the rank is at most $r$. The adapter has $r(d+k)$ parameters instead of $dk$. For $d=k=4096$ and $r=8$ that is 65,536 instead of 16.8 million, a factor of 256.

With $B=0$ the update $BA$ is zero, so training starts exactly from the pretrained model. To see why $A$ must not be zero as well, compute the gradients. Let $G=\partial L/\partial\Delta W$. A small change gives $d(\Delta W)=dB\thinspace A+B\thinspace dA$, and from this

```math
\frac{\partial L}{\partial B}=GA^\top,\qquad\frac{\partial L}{\partial A}=B^\top G .
```

If both factors are zero, both gradients are zero whatever the data say, and gradient descent never moves. If $A$ is random and $B=0$, the gradient of $A$ is zero in the first step, but that of $B$ is not. After one step $B$ is nonzero, and both factors learn.

A common follow-up is the factor $\alpha/r$ in front of $BA$. It is meant to keep the size of the update similar when $r$ is changed, so that the learning rate need not be tuned again (Chapter 35).

**Q14 (math). "Why are the eigenvalues of a real symmetric matrix real, and its eigenvectors orthogonal?"** For the first part, allow complex numbers and show that none is needed. Let $Av=\lambda v$ with $v\ne0$ possibly complex. Write $v^\ast$ for the transpose of $v$ with every entry replaced by its complex conjugate. Then $v^\ast v=\sum_i|v_i|^2=\Vert v\Vert^2>0$ and $v^\ast Av=\lambda\Vert v\Vert^2$.

The number $v^\ast Av$ equals its own conjugate. For a number, taking the conjugate is the same as applying the operation $\ast$, which reverses the order of a product, and $A^\ast=A$ because $A$ is real and symmetric. So $(v^\ast Av)^\ast=v^\ast A^\ast v=v^\ast Av$. A number that equals its conjugate is real, and therefore $\lambda=v^\ast Av/\Vert v\Vert^2$ is real.

For the second part, let $Av=\lambda v$ and $Aw=\mu w$ with $\lambda\ne\mu$. Compute $w^\top Av$ in two ways. Acting on the right it is $\lambda w^\top v$. Acting on the left it is $(Aw)^\top v=\mu w^\top v$. So $(\lambda-\mu)w^\top v=0$. The first factor is not zero, hence $w^\top v=0$.

If an eigenvalue is repeated, its eigenvectors fill a whole subspace, and we may choose a perpendicular basis inside it. That such a basis always completes to all $d$ dimensions is the spectral theorem, $A=Q\Lambda Q^\top$, discussed earlier in the chapter. Hessians, covariance matrices and kernel matrices are symmetric, so their eigenvalues tell the whole story. For general matrices, as Q4 showed, they do not.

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

## More practice, from easy to hard

These exercises are modelled on questions that interviewers are reported to ask, for example in Chip Huyen's lists on [vectors](https://huyenchip.com/ml-interviews-book/contents/5.1.1-vectors.html), [matrices](https://huyenchip.com/ml-interviews-book/contents/5.1.2-matrices.html) and [dimensionality reduction](https://huyenchip.com/ml-interviews-book/contents/5.1.3-dimensionality-reduction.html), and in a collection of [linear algebra questions for quantitative interviews](https://www.techinterview.org/post/3233474574/linear-algebra-quant-interviews/). The wording and the numbers here are our own. Try each one on paper before reading the solution.

### Warm-up

**Exercise 1.11.** What does the dot product mean geometrically? Compute it for $a=(3,4)$ and $b=(2,1)$, find the angle, and project $a$ onto the line through $b$.

*Solution.* The dot product is $a^\top b=\Vert a\Vert\Vert b\Vert\cos\theta$: the length of one vector times the signed length of the other's shadow on it. Here it is $6+4=10$. The lengths are 5 and $\sqrt5$, so $\cos\theta=10/(5\sqrt5)=0.894$ and $\theta\approx26.6$ degrees. The projection is $\frac{a^\top b}{b^\top b}b=\frac{10}{5}(2,1)=(4,2)$. Check: the remainder $(3,4)-(4,2)=(-1,2)$ has the dot product $-2+2=0$ with $b$.

**Exercise 1.12.** Compute the outer product of $a=(3,2,1)$ and $b=(-1,0,1)$. What is its rank? Name a use in machine learning.

*Solution.* Entry $(i,j)$ is $a_ib_j$:

```math
ab^\top=\begin{bmatrix}-3&0&3\cr-2&0&2\cr-1&0&1\end{bmatrix}.
```

Every row is a multiple of $b$, so the rank is 1. The gradient of a linear layer for one example is an outer product, a covariance matrix is an average of outer products, and LoRA adds a sum of $r$ of them.

**Exercise 1.13.** Do $\lbrace(1,0,1),(0,1,1)\rbrace$ and $\lbrace(1,1,2),(1,-1,0)\rbrace$ span the same space? How would you test this in general?

*Solution.* Yes. The vectors of the second set are the sum and the difference of the vectors of the first set, so the second span lies inside the first. Both sets are independent, so both spans have dimension 2. A plane inside a plane is the same plane. In general, put the vectors of each set in the columns of $A$ and $B$. The spans are equal exactly when $A$, $B$ and the combined matrix $[A\ \ B]$ all have the same rank.

**Exercise 1.14.** You have $n$ vectors in $\mathbb R^d$. What is the largest possible dimension of their span? What is it for $(1,2,3)$, $(4,5,6)$ and $(7,8,9)$?

*Solution.* At most $\min(n,d)$. For the three vectors it is 2. The first two are not multiples of each other, and the third equals twice the second minus the first: $2(4,5,6)-(1,2,3)=(7,8,9)$.

**Exercise 1.15.** Compute the $L_0$, $L_1$, $L_2$ and $L_\infty$ sizes of $x=(3,0,-4)$. Which one is not a norm, and why?

*Solution.* They are 2 (nonzero entries), $3+4=7$, $\sqrt{9+16}=5$ and 4. $L_0$ is not a norm. A norm must double when the vector is doubled, but $2x$ still has two nonzero entries.

**Exercise 1.16.** A $4\times4$ matrix has determinant 5. What is the determinant after multiplying one row by 3? After multiplying the whole matrix by 3? After replacing the second column by a copy of the first?

*Solution.* The absolute determinant is a volume. Stretching one edge by 3 gives 15. Stretching all four gives $3^4\cdot5=405$. With two equal columns the box is flat, so the determinant is 0.

**Exercise 1.17.** A $4\times4$ matrix has the eigenvalues $3,2,1,-1$. What are its trace and determinant? Is it invertible? What are the eigenvalues of $A^{-1}$ and of $A^2+I$?

*Solution.* The trace is the sum, 5. The determinant is the product, $-6$. It is not zero, so $A$ is invertible. If $Av=\lambda v$, then $A^{-1}v=v/\lambda$, so $A^{-1}$ has the eigenvalues $1/3,1/2,1,-1$. Also $(A^2+I)v=(\lambda^2+1)v$, which gives $10,5,2,2$.

### Standard interview level

**Exercise 1.18.** For the centred data matrix with the rows $(1,0)$, $(0,1)$ and $(-1,-1)$, compute $X^\top X$ and the Gram matrix $XX^\top$. How are their eigenvalues related, and when would you use which?

*Solution.*

```math
X^\top X=\begin{bmatrix}2&1\cr1&2\end{bmatrix},\qquad
XX^\top=\begin{bmatrix}1&0&-1\cr0&1&-1\cr-1&-1&2\end{bmatrix}.
```

The first compares features with features, and divided by $n-1$ it is the covariance matrix. The second compares examples with examples. The eigenvalues are 3 and 1 for the first and 3, 1 and 0 for the second. The nonzero ones agree because both are the squared singular values of $X$. Use the smaller matrix: $X^\top X$ when there are few features, $XX^\top$ when there are few examples.

**Exercise 1.19.** Find all solutions of $x_1+x_2=1$, $x_2+x_3=2$, and the shortest one. Why does a system with more unknowns than equations never have exactly one solution?

*Solution.* Let $x_2=t$. Then $x=(1-t,\ t,\ 2-t)$ for any $t$. The squared length is $(1-t)^2+t^2+(2-t)^2$, with derivative $6t-6$. So $t=1$ and the shortest solution is $(0,1,1)$. The pseudoinverse gives the same. We have $`AA^\top=\begin{bmatrix}2&1\cr1&2\end{bmatrix}`$, and solving $AA^\top z=(1,2)$ gives $z=(0,1)$, so $x=A^\top z=(0,1,1)$.

If there are more columns than rows, the rank is at most the number of rows. By rank–nullity there is a nonzero null-space vector $z$. If $x$ is a solution, so is $x+cz$ for every number $c$. Hence there are either no solutions or infinitely many.

**Exercise 1.20.** Compute the distance from $x=(5,5)$ to the line $w^\top x+b=0$ with $w=(3,4)$ and $b=-5$, and find the closest point.

*Solution.* The vector $w$ is perpendicular to the line: if $p$ and $q$ lie on it, $w^\top(p-q)=0$. So we move from $x$ along $w$. With $x-tw$ on the line, $w^\top x-t\Vert w\Vert^2+b=0$, which gives $t=(w^\top x+b)/\Vert w\Vert^2=30/25=1.2$. The distance is $t\Vert w\Vert=6$, and in general $|w^\top x+b|/\Vert w\Vert$. The closest point is $(5,5)-1.2(3,4)=(1.4,0.2)$. Check: $3\cdot1.4+4\cdot0.2-5=0$. The margin of a support vector machine is this distance.

**Exercise 1.21.** All pairs of $n$ random variables have the same correlation $\rho$. Find the eigenvalues of the correlation matrix. Which values of $\rho$ are possible?

*Solution.* The matrix is $(1-\rho)I+\rho\mathbf 1\mathbf 1^\top$, where $\mathbf 1$ is the vector of ones. The matrix $\mathbf 1\mathbf 1^\top$ has rank one, with eigenvalue $n$ for $\mathbf 1$ and 0 for every vector perpendicular to $\mathbf 1$. So the eigenvalues are $1+(n-1)\rho$ once and $1-\rho$ repeated $n-1$ times. A correlation matrix is positive semidefinite, so $-1/(n-1)\le\rho\le1$. For three variables, $\rho\ge-0.5$. Three variables cannot all be strongly negatively correlated with each other.

**Exercise 1.22.** The correlation of $X$ and $Y$ is 0.9, and that of $Y$ and $Z$ is 0.9. What are the possible correlations $r$ of $X$ and $Z$?

*Solution.* The $3\times3$ correlation matrix must be positive semidefinite. Its $2\times2$ principal minors are nonnegative for $|r|\le1$, so the remaining condition is on the determinant:

```math
1+2(0.9)(0.9)r-0.81-0.81-r^2\ge0,\qquad\text{that is}\qquad r^2-1.62r+0.62\le0 .
```

The roots are $0.81\pm0.19$, so $0.62\le r\le1$. Correlation is not transitive in general, but two very strong correlations do force a third. Another view: standardized variables behave like unit vectors whose cosines are the correlations. An angle of 25.8 degrees twice allows a total angle between 0 and 51.7 degrees, and $\cos51.7^\circ=0.62$.

**Exercise 1.23.** A symmetric matrix $A$ is too large to store, but you can compute $Av$. Find a unit vector that minimizes $x^\top Ax$.

*Solution.* The minimizer is an eigenvector of the smallest eigenvalue. Power iteration finds the eigenvalue of largest absolute value, so shift the matrix. Choose $c\ge\lambda_{\max}$ and iterate with $cI-A$, computing $cv-Av$ each time. Its eigenvalues $c-\lambda_i$ are nonnegative and the largest belongs to $\lambda_{\min}$. For the eigenvalues $5,2,-1$ and $c=5$, the shifted ones are $0,3,6$, and the error halves in every step. If no bound $c$ is known, run power iteration on $A$ first: it gives $`|\lambda|_{\max}`$, which is large enough. Lanczos usually needs far fewer products.

**Exercise 1.24.** Does every square matrix have an eigendecomposition? Does every matrix have an SVD? Use the rotation by 90 degrees and $`S=\begin{bmatrix}1&1\cr0&1\end{bmatrix}`$.

*Solution.* Every matrix has an SVD, but not every square matrix has an eigendecomposition. The rotation $`\begin{bmatrix}0&-1\cr1&0\end{bmatrix}`$ turns every real vector, so it has no real eigenvector. Its eigenvalues are $i$ and $-i$, and it can be diagonalized only with complex numbers. The matrix $S$ has only the eigenvalue 1, and $(S-I)v=0$ forces $v_2=0$, so there is only one direction of eigenvectors. It cannot be diagonalized even with complex numbers. The SVD has no trouble. The rotation has the singular values 1 and 1. For $S$ they are 1.618 and 0.618, with product $\det S=1$.

**Exercise 1.25.** A two-layer linear network computes $y=W_2W_1x$, with loss $L=\tfrac12(y-t)^2$. Take $x=(1,2)$, $W_1=I$, $W_2=[1\ \ {-1}]$ and $t=1$. Compute both gradients.

*Solution.* Forward: $h=W_1x=(1,2)$ and $y=1-2=-1$. The error is $e=y-t=-2$. Backward, using the linear-layer rule twice: $\bar W_2=eh^\top=[-2\ \ {-4}]$. The error passed to the first layer is $\bar h=W_2^\top e=(-2,2)$. Then

```math
\bar W_1=\bar hx^\top=\begin{bmatrix}-2\cr2\end{bmatrix}\begin{bmatrix}1&2\end{bmatrix}=\begin{bmatrix}-2&-4\cr2&4\end{bmatrix}.
```

Each gradient has the shape of its matrix.

### Harder questions

**Exercise 1.26.** Show that $AB$ and $BA$ have the same nonzero eigenvalues. Why is this useful for a $10^6\times100$ matrix $X$?

*Solution.* Let $ABv=\lambda v$ with $\lambda\ne0$ and $v\ne0$. Multiply by $B$: $BA(Bv)=\lambda(Bv)$. The vector $Bv$ is not zero, because otherwise $\lambda v=A(Bv)$ would be zero. So $\lambda$ is an eigenvalue of $BA$. Exchange the roles of $A$ and $B$ for the converse. With $A=X$ and $B=X^\top$, the nonzero eigenvalues of the $10^6\times10^6$ matrix $XX^\top$ are those of the $100\times100$ matrix $X^\top X$. If $X^\top Xv=\lambda v$ with $\Vert v\Vert=1$, the unit eigenvector of the large matrix is $Xv/\sqrt\lambda$. The large matrix is never formed.

**Exercise 1.27.** Prove that $|\det A|$ is at most the product of the lengths of the columns. When does equality hold?

*Solution.* If the columns are dependent, the determinant is zero and there is nothing to prove. Otherwise write $A=QR$. Then $|\det Q|=1$, so $|\det A|=\prod_j|R_{jj}|$. Column $j$ of $A$ is $Q$ times column $j$ of $R$, and $Q$ preserves lengths, so $\Vert a_j\Vert$ is the length of column $j$ of $R$. This is at least $|R_{jj}|$. Multiply over all $j$. Equality needs every column of $R$ to have only its diagonal entry, which means that the columns of $A$ are perpendicular. Geometrically, of all boxes with given edge lengths, the rectangular one has the largest volume. This is **Hadamard's inequality**.

**Exercise 1.28.** Show that the entrywise product of two positive semidefinite matrices is positive semidefinite. What does this say about kernels?

*Solution.* By the spectral theorem $B=\sum_k\mu_kq_kq_k^\top$ with $\mu_k\ge0$. Put $w_k=\sqrt{\mu_k}q_k$, so that $B_{ij}=\sum_kw_{ki}w_{kj}$. Then

```math
\sum_{ij}x_iA_{ij}B_{ij}x_j=\sum_k\sum_{ij}(x_iw_{ki})A_{ij}(w_{kj}x_j)=\sum_kz_k^\top Az_k\ge0,
```

where $z_k$ has the entries $x_iw_{ki}$. So the product of two kernels is a kernel (Chapter 8). The ordinary matrix product does not have this property: it need not even be symmetric.

**Exercise 1.29.** A feature is accidentally included twice in a regression. What happens to ordinary least squares and to ridge? Then the copy is removed. What changes in the ridge prediction?

*Solution.* Let $x$ be the column of the feature, $s=x^\top x$ and $c=x^\top y$. With two copies the prediction is $(w_1+w_2)x$, so only the sum matters. Least squares fixes $w_1+w_2=c/s$ and leaves the rest open. Infinitely many solutions exist, and $X^\top X$ is singular.

Ridge minimizes $\Vert y-(w_1+w_2)x\Vert^2+\lambda(w_1^2+w_2^2)$. For a given sum, the penalty is smallest when the weights are equal, $w_1=w_2=w$. Setting the derivative of $s(2w)^2-2c(2w)+2\lambda w^2$ to zero gives $w=c/(2s+\lambda)$. The effective coefficient is $2w=c/(s+\lambda/2)$.

With one copy it is $c/(s+\lambda)$. So the duplicated feature is shrunk half as much. For $s=1$, $c=1$ and $\lambda=1$, the coefficients are $2/3$ and $1/2$. Duplicating a feature changes the ridge model, although it adds no information.

**Exercise 1.30.** You estimate a $100\times100$ covariance matrix from 50 examples and need its inverse. What is wrong, and what can you do?

*Solution.* The centred data matrix has 50 rows that add to zero, so its rank is at most 49. The sample covariance has the same rank, and at least 51 of its eigenvalues are zero. It has no inverse. A computer may still return one, because rounding turns the zeros into tiny numbers, and the "inverse" is then full of huge meaningless entries. The sample claims that the data do not vary at all in 51 directions, which is an effect of the small sample. Remedies are to shrink towards a simple matrix, $(1-\gamma)S+\gamma\tau I$ with $\tau=\mathrm{tr}(S)/100$ and $0<\gamma\le1$, whose smallest eigenvalue is at least $\gamma\tau$; to assume a structure such as a diagonal or a low-rank-plus-diagonal matrix; or to reduce the dimension first.

**Exercise 1.31.** A regression solved by the normal equations gives good results in double precision and nonsense in single precision. The design matrix has condition number $10^4$. Explain, and give two fixes.

*Solution.* The normal equations have the condition number $10^8$. Single precision has a relative accuracy of about $10^{-7}$, and $10^8\cdot10^{-7}=10$, so an error of more than 100% is possible. Double precision has about $10^{-16}$, which leaves about 8 digits. Solving by QR on $A$ avoids the squaring. In single precision the error is then of the order of $10^4\cdot10^{-7}=10^{-3}$ when the residual is small. The second fix is to improve the problem: scale the features to similar sizes, remove nearly duplicate features, or add a ridge penalty. The last one changes the answer and must be reported.

## Check the hand calculations

The small examples in this chapter are meant to be done on paper. This script recomputes them. If you change a number in an example, change it here too and see whether your new answer survives.

```python
def check_hand_examples():
    import numpy as np
    from numpy.linalg import norm, eigvalsh, eigvals, det, inv, pinv, svd, matrix_rank as rank
    M = lambda *rows: np.array(rows, float)
    def same(a, b, tol=6e-3):
        assert np.allclose(a, b, rtol=0, atol=tol), (a, b)
    T = M([2, 1], [1, 2])

    # Shapes, products and subspaces.
    assert 8 * 1024 * 4096 == 33_554_432 and 4096 ** 2 == 16_777_216 and 16 * 8192 == 131_072
    same(M([1, 1]) @ M([4], [1]) / (2 * 17) ** 0.5, 0.857)
    A, B = M([1, 2], [3, 4]), M([5, 6], [7, 8])
    same(A @ B, [[19, 22], [43, 50]]); same((B @ A)[0], [23, 34]); same(A * B, [[5, 12], [21, 32]])
    same(M([0, -1], [1, 0]) @ [3, 1], [-1, 3])
    P = M([1, 1], [1, -1]); same(inv(P) @ T @ P, np.diag([3, 1])); same(T @ [3, 1], [7, 5])
    assert rank(M([1, 2, 3], [2, 4, 6])) == 1 and rank(M([1, 2, 3], [2, 4, 6.000001])) == 2

    # Norms, penalties and projection.
    same([norm([3, -4], 1), norm([3, -4]), norm([3, -4], np.inf)], [7, 5, 4])
    same(norm(np.full(224 * 224 * 3, 8 / 255)), 12.17); same(0.5 * 0.8 ** np.arange(4), [.5, .4, .32, .256])
    same([norm(T), norm(T, 2), norm(T, 'nuc')], [10 ** 0.5, 3, 4])
    A, b = M([1, 0], [1, 1], [1, 2]), np.array([1., 2, 2])
    Pr = A @ inv(A.T @ A) @ A.T
    same(6 * Pr, [[5, 2, -1], [2, 2, 2], [-1, 2, 5]]); same(Pr @ b, [7/6, 5/3, 13/6])
    same(b - Pr @ b, [-1/6, 1/3, -1/6]); same(pinv(A) @ b, [7/6, 1/2]); same(det(A.T @ A), 6)
    Q = A / 3 ** 0.5; Q[:, 1] = np.array([-1, 0, 1]) / 2 ** 0.5
    same(Q.T @ A, [[3 ** 0.5, 3 ** 0.5], [0, 2 ** 0.5]]); same(Q.T @ b, [5 / 3 ** 0.5, 0.5 ** 0.5])
    assert 0.5 ** 1100 == 0.0; same(1100 * np.log(0.5), -762, 0.5)

    # Eigenvalues.
    same(np.sort(eigvals(M([4, 1], [2, 3]))), [2, 5])
    assert np.ceil(np.log(10) / np.log(101 / 99)) == 116 and round(np.log(10) / np.log(101 / 99)) == 115
    x, quotients = np.array([1., 0]), []
    for _ in range(4):
        x = T @ x; quotients.append(x @ T @ x / (x @ x))
    same(x, [41, 40]); same(quotients[:3], [2.8, 2.976, 2.997], 6e-4)
    J = M([0.9, 10], [0, 0.9])
    same([np.linalg.matrix_power(J, t)[0, 1] for t in (1, 2, 9, 10)], [10, 18, 38.74, 38.74])
    same(eigvalsh(M([4, 1, 0], [1, 5, 1], [0, 1, 3])), [2.47, 3.65, 5.88])
    same(np.linalg.cholesky(M([4, 2], [2, 5])), [[2, 0], [1, 2]])
    same(np.linalg.solve(M([4, 2], [2, 5]), [2, 6]), [-1/8, 5/4])
    same(8 * inv(2 * np.eye(2) + 1), [[3, -1], [-1, 3]])
    same(M([2, 2], [2, 8]) @ [1, 0.5], 3 * np.diag([1, 4]) @ [1, 0.5])

    # SVD, conditioning, ridge and whitening.
    A = M([3, 0], [4, 5]); U, s, Vt = svd(A)
    same(s, [6.71, 2.24]); A1 = s[0] * np.outer(U[:, 0], Vt[0])
    same(A1, [[1.5, 1.5], [4.5, 4.5]]); same(norm(A - A1) ** 2, 5)
    same(U @ Vt, M([2, -1], [1, 2]) / 5 ** 0.5); same(np.degrees(np.arctan(0.5)), 26.6, 0.05)
    one = M([1, 1]); same(pinv(one) @ [2], [1, 1])
    same(pinv(one) @ [2] + (np.eye(2) - pinv(one) @ one) @ [3, 0], [2.5, -0.5])
    C = M([1, 1], [1, 1.001]); same(np.linalg.solve(C, [2, 2.002]), [0, 2])
    assert 3900 < np.linalg.cond(C) < 4100
    same([1 / 1.1, .01 / .11, 1.1 / .11], [.91, .09, 10])
    w, V = np.linalg.eigh(T); same(V / w ** 0.5 @ V.T, [[.789, -.211], [-.211, .789]])

    # Matrix calculus.
    same(np.log(8.04 / 8), .00499, 1e-5)
    W, x, ybar = M([1, 2], [3, 4], [5, 6]), np.array([1, -1]), np.array([1, 0, 2])
    same(W.T @ ybar, [11, 14]); same(np.outer(ybar, x), [[1, -1], [0, 0], [2, -2]])
    X = np.diag([2, 3]) @ M([1, 2], [3, 4]) @ np.diag([5, 7]); same(X.T.ravel(), [10, 45, 28, 84])

    # Iterative methods and perturbations.
    root = 1e4 ** 0.5
    assert np.ceil(np.log(2e6) / np.log((root + 1) / (root - 1))) == 726
    assert np.ceil(np.log(1e6) / np.log((1e4 + 1) / (1e4 - 1))) == 69_078
    same([1 - .995 ** 20, .01 / .11, 1 / 1.1], [.0954, .0909, .9091], 6e-5)
    same([np.arctan(2e-4 / d) / 2 for d in (1e-3, 1e-6)], [.099, .783], 6e-4)
    phi = lambda s: (3 * s - s ** 3) / 2
    s = 0.5; path = []
    for _ in range(4):
        s = phi(s); path.append(s)
    same(path, [.6875, .869, .975, .999], 6e-4); same([phi(2), 1 - phi(.99)], [-1, .00015], 1e-5)
    same(3.4445 - 4.7750 + 2.0315, .701, 1e-6)

    # Exercises 1.11 to 1.31 and the interview answers.
    same(np.degrees(np.arccos(10 / 125 ** 0.5)), 26.6, 0.05)
    same(M([4, 5, 6], [7, 8, 9])[1], 2 * np.array([4, 5, 6]) - [1, 2, 3])
    X = M([1, 0], [0, 1], [-1, -1]); same(eigvalsh(X.T @ X), [1, 3]); same(eigvalsh(X @ X.T), [0, 1, 3])
    same(pinv(M([1, 1, 0], [0, 1, 1])) @ [1, 2], [0, 1, 1])
    same(np.array([5, 5]) - 30 / 25 * np.array([3, 4]), [1.4, 0.2])
    same(eigvalsh(np.full((3, 3), -0.5) + 1.5 * np.eye(3)), [0, 1.5, 1.5])
    same(np.sort(np.roots([1, -1.62, 0.62])), [0.62, 1]); same(np.degrees(np.arccos([.9, .62])), [25.8, 51.7], 0.06)
    same(svd(M([1, 1], [0, 1]))[1], [1.618, 0.618], 6e-4)
    same(np.outer(M([1, -1]).T @ [-2], [1, 2]), [[-2, -4], [2, 4]])
    for copies, value in ((1, 1 / 2), (2, 2 / 3)):
        F = np.ones((1, copies)); same((np.linalg.solve(F.T @ F + np.eye(copies), F.T @ [1])).sum(), value)
    same((100 + 1 + 1e-4) / 100, 1.01, 1e-5)
    print('all hand calculations agree')

check_hand_examples()
```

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
