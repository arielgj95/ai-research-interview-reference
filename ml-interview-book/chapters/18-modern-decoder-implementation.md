# The modern decoder block, implemented

A model has read “The station closes at” and must predict the next token. Suppose that it predicts “midnight”. In the next step “midnight” belongs to the text that the model can read. The new prediction may use the word “station”. But the computation for “station” could never look at “midnight”, because each token looks only backward. So the numbers computed for “station” stay the same when the text gets longer, and we can store them instead of computing them again.

Most of this chapter follows from two questions. What does one layer of the model do to a token? And what must we store so that the next step is cheap? We first go through the parts of a layer. Then we count parameters, work and memory. After that we derive the gradients, look at newer variants, and build and test the whole model in code.

## The block and its notation

A **decoder** is a stack of $L$ layers with the same structure. Each layer is also called a **block**. The input of a block is a table of numbers $x$ with three axes: $B$ sequences in the batch, $S$ token positions in each sequence, and $D$ numbers for each token. We write its shape as $(B,S,D)$. $D$ is called the **width** of the model. For $B=2$, $S=3$ and $D=4$ the table holds $2\cdot3\cdot4=24$ numbers.

A common block has two steps. Let $x_l$ be the input of block $l$:

```math
u_l=x_l+\mathrm{Attn}\big(\mathrm{RMSNorm}(x_l)\big),\qquad x_{l+1}=u_l+\mathrm{SwiGLU}\big(\mathrm{RMSNorm}(u_l)\big).
```

The first step is attention. Here a token collects information from other positions. The second step is a small network, the MLP, which works on every token separately. Before each step the numbers are normalized, that is, brought to a standard size. After each step the result is *added* to what was there. The next sections explain these parts one by one.

### The residual stream

Look at one token. Its vector is not replaced by each layer. Each layer adds something to it. Take $D=2$ and a token vector $(3,4)$. Attention produces $(1,-1)$, so the vector becomes $(4,3)$. The MLP then produces $(0.5,0)$, so it becomes $(4.5,3)$. This running sum is called the **residual stream**. A part that reads from the stream and writes a result back is called a **sublayer**.

This has three consequences. First, every sublayer must write exactly $D$ numbers, because we can only add vectors of the same length. This fixes the last matrix of attention and of the MLP. Second, old information stays available unless a later layer writes something that cancels it. Third, the gradient has a direct path. If $y=x+F(x)$, then a small change of $x$ changes $y$ once directly and once through $F$. In one dimension $\frac{dy}{dx}=1+F'(x)$. The 1 is there even if $F'(x)$ is zero.

Research on what models compute often describes a feature as a direction in this stream, which one layer writes and a later one reads (Chapter 59).

### Where the normalization goes

There are two natural places. In **pre-norm**, the normalization $N$ sits inside the branch: $x_{l+1}=x_l+F(N(x_l))$. In **post-norm**, it comes after the addition: $x_{l+1}=N(x_l+F(x_l))$.

The difference shows in the derivative. For vectors the derivative is a matrix, the **Jacobian**: entry $(i,j)$ tells how output $i$ reacts to input $j$. Write $J_F$ and $J_N$ for the Jacobians of $F$ and $N$, and $I$ for the identity matrix. By the chain rule (Chapter 2), pre-norm has $I+J_FJ_N$ and post-norm has $J_N(I+J_F)$. In pre-norm the direct path $I$ is untouched. In post-norm even the direct path passes through $J_N$, and it does so again in every layer. Deep pre-norm models are usually easier to train: they accept larger learning rates and need less warm-up. This is an observation about training and not a consequence of the formula alone.

Pre-norm has a known drawback. The stream is a sum, so it tends to grow. Suppose that the embedding and each update have variance 1 per coordinate and are uncorrelated. Then the variances add. After 64 updates the variance is $1+64=65$, and the typical size of a coordinate is $\sqrt{65}\approx8.1$. A new update of size 1 now changes the stream by only about 12 percent, while the first update was as large as the stream itself. Late layers can thus have a small relative effect. Later in this chapter we meet ways to change this path: hyper-connections and attention residuals. Other designs, such as sandwich normalization, also normalize the output of each branch before adding it.

Since the stream itself is never normalized inside a pre-norm stack, one last normalization stands before the output layer. We call it the final norm.

### RMSNorm

RMSNorm divides a token's vector by its typical size. The **root mean square** (RMS) of a vector is found by squaring all coordinates, taking the mean, and taking the root. For $(3,4)$ the mean of the squares is $(9+16)/2=12.5$, and the RMS is $\sqrt{12.5}=3.536$. Dividing gives $(0.849,1.131)$. The RMS of the result is 1.

The full definition contains two further things:

```math
\mathrm{RMSNorm}(x)=\gamma\odot\frac{x}{r},\qquad r=\sqrt{\frac1D\sum_{j=1}^{D}x_j^2+\epsilon}.
```

The number $\epsilon$ is small and positive. It prevents a division by zero. The vector $\gamma$ holds one learned scale for each of the $D$ channels, and $\odot$ means multiplication coordinate by coordinate. Because of $\gamma$ the final RMS need not be 1.

If $\epsilon=0$, multiplying $x$ by a positive number changes nothing: $(3,4)$ and $(6,8)$ give the same output. With $\epsilon>0$ this holds only approximately, and it fails for vectors near zero.

How does it differ from LayerNorm? LayerNorm first subtracts the mean of the coordinates and then divides by the standard deviation. For $(3,4)$ the mean is $3.5$, the standard deviation is $0.5$, and the result is $(-1,1)$. RMSNorm leaves out the subtraction, so it needs one average instead of two. It often works about as well, but this has to be tested for each model. In code the mean of squares is computed in float32 even if the model uses bfloat16, because sums of many squares lose precision in bfloat16 (Chapter 6).

### The gated MLP

After attention has collected information, the MLP transforms each token by itself. A classical MLP has two matrices: one goes from $D$ to a larger width, then a nonlinear function acts, and the second matrix goes back to $D$.

A **gated** MLP uses two parallel branches instead of one. One branch carries values. The other branch decides, for each coordinate, how much of the value passes. The product of the two goes back to width $D$. The common version is called SwiGLU ([Shazeer, 2020](https://arxiv.org/abs/2002.05202)):

```math
\mathrm{SwiGLU}(x)=W_{\text{down}}\big(\mathrm{SiLU}(W_{\text{gate}}x)\odot W_{\text{up}}x\big),\qquad \mathrm{SiLU}(z)=\frac{z}{1+e^{-z}}.
```

Let $F$ be the inner width. Then $`W_{\text{gate}}`$ and $`W_{\text{up}}`$ have shape $F\times D$, and $`W_{\text{down}}`$ has shape $D\times F$. For large positive $z$, SiLU is nearly $z$. For large negative $z$ it is nearly 0. So the gate can be almost closed or wide open.

*A small example.* Let $x=(1,2)$ and

```math
W_{\text{gate}}=\begin{pmatrix}1&0\\0&-\frac12\end{pmatrix},\quad W_{\text{up}}=\begin{pmatrix}0&1\\1&1\end{pmatrix},\quad W_{\text{down}}=\begin{pmatrix}1&0\\1&1\end{pmatrix}.
```

The gate branch gives $(1,-1)$, and SiLU turns this into $(0.731,-0.269)$. The value branch gives $(2,3)$. The product, coordinate by coordinate, is $(1.462,-0.807)$. The last matrix gives $(1.462,\ 1.462-0.807)=(1.462,0.655)$.

*Which inner width is fair?* The classical MLP usually has inner width $4D$. Its two matrices have $4D^2$ weights each, together $8D^2$. SwiGLU has three matrices with $DF$ weights each, together $3DF$. For the same number of weights we set $3DF=8D^2$ and divide by $3D$. This gives $F=8D/3$. For $D=4{,}096$ this is $10{,}922\tfrac23$. Rounded up to a multiple of 256 it is $11{,}008$, the width of Llama 2 7B.

*Cost.* A matrix with $DF$ weights needs $DF$ multiplications and about as many additions. Such operations are called FLOPs, for floating-point operations. The three matrices cost about $6DF$ FLOPs per token.

## Attention with a key-value cache

### What a decoding step needs

Chapter 16 explains attention. Here is what we need from it. A token at position $t$ forms three vectors from its present state. The **query** says what the token looks for. The **key** says what the token offers to others. The **value** is the content that it passes on. The query of $t$ is compared with the keys of all positions up to $t$ by dot products. A softmax turns the scores into weights that sum to 1. The output is the weighted average of the values.

Now the model generates one token after the other. The new token has a new query. It needs the keys and values of all earlier positions. It does not need their queries, because each query is used only by its own position. So we store the old keys and values. This store is the **key-value cache**, or KV cache.

*What it saves.* Take a prompt of 3 tokens, and let the model produce 4 more. It runs once on the prompt and then after each of the first three new tokens. Without a cache the four runs process $3+4+5+6=18$ positions. With a cache they process $3+1+1+1=6$. In general, $T$ generated tokens cost a number of processed positions that grows like $T^2$ without a cache and like $T$ with one. The comparisons between queries and keys are not saved. The new query must still be compared with all earlier keys, so their total number still grows like $T^2$.

*Why are the old values still correct?* We go through the layers from the bottom. At the input, the vectors of the old tokens have not changed. In the first layer, an old token looks only at old tokens, because the causal mask hides later ones. So its result is the same as before. The normalization and the MLP work on each token alone, so they also give the same result. Then the second layer has the same inputs as before, and the argument repeats. We prove this again more formally below and list the conditions.

One condition concerns positions. With standard rotary position encoding, RoPE (Chapter 17), a key at position 5 is always rotated by the angle for position 5. So we can rotate it once and store the rotated key. If a method changes old rotations when the text becomes longer, the stored keys are no longer right.

### How large is the cache?

For each token, each layer stores one key and one value for each key-value head. Let $n_{kv}$ be the number of these heads and $d_h$ the length of a key. For one sequence of $S$ tokens the cache needs

```math
2\times L\times S\times n_{kv}\times d_h\times\text{bytes per number}.
```

The 2 stands for key and value. Take a model of the 7B class: $L=32$ layers, 32 heads of length 128, and numbers of two bytes (bf16). One token needs $2\cdot32\cdot32\cdot128\cdot2=524{,}288$ bytes, that is 512 KiB. A sequence of 4,096 tokens needs 2 GiB. A batch of 32 such sequences needs 64 GiB. The weights of seven billion parameters need only about 14 GB. So the cache can be larger than the model.

The size grows in proportion to the length, not to its square: every new token adds one key and one value per head and layer.

### Prefill and decode are different workloads

Serving has two phases. In **prefill** the model reads the prompt. All prompt tokens are processed at once. In **decode** it produces one token at a time.

A chip must do two things: load numbers from memory and compute with them. Which one takes longer depends on how often each loaded number is used. In prefill, one weight is loaded and used for hundreds of tokens. The computation is then usually the limit, and we say that prefill is **compute-bound**. In decode with one sequence, each weight is loaded for a single multiplication and addition.

*Numbers for one sequence.* Take $6.74$ billion weights of two bytes, which is $13.5$ GB. Suppose that the chip loads 2 TB per second and computes $10^{15}$ operations per second. Loading takes $13.5\cdot10^{9}/(2\cdot10^{12})=0.0067$ seconds, or $6.7$ ms. Computing two operations per weight takes $13.5\cdot10^{9}/10^{15}$ seconds, which is about $0.013$ ms. The chip waits for memory almost all the time. Decode with a small batch is **memory-bound**.

If 100 sequences decode together, one loaded weight serves all 100, and the work per loaded weight becomes 100 times larger. This does not help the cache. Every sequence has its own cache and must load it itself. With long texts and large batches, loading the caches therefore becomes the main cost. Chapter 44 turns this into a general model.

### Fewer key-value heads: MQA and GQA

The formula for the cache shows where we can save: use fewer key-value heads. The number of query heads can stay the same.

In **multi-head attention** (MHA) each of the $H$ query heads has its own key head and value head. In **multi-query attention** (MQA; [Shazeer, 2019](https://arxiv.org/abs/1911.02150)) all query heads share one. In **grouped-query attention** (GQA; [Ainslie et al., 2023](https://arxiv.org/abs/2305.13245)) each group of $H/n_{kv}$ query heads shares one. MHA is the case $n_{kv}=H$ and MQA is the case $n_{kv}=1$.

With $H=32$ and $n_{kv}=8$ our cache shrinks by the factor 4. A sequence of 4,096 tokens needs 512 MiB instead of 2 GiB.

What do we lose? Two query heads in one group can still ask different questions. Let both read the keys $(1,0)$ and $(-1,0)$. A head with query $(1,0)$ has the scores $(1,-1)$ and prefers the first token. A head with query $(-1,0)$ has the scores $(-1,1)$ and prefers the second. But both choose among the same keys and receive the same values. With too few key-value heads the layer can describe a token in fewer ways. In published comparisons GQA stays close to MHA, and MQA is often slightly worse.

A trained MHA model can be turned into a GQA model. One averages the key matrices in each group, does the same for the values, and trains for a short time longer.

GQA helps mainly in decode, because less cache must be stored and read. Training costs change little. The key and value matrices become smaller, but the scores are still computed for each of the $H$ query heads.

In shapes: $W_Q$ maps $D$ numbers to $Hd_h$, and $W_K$ and $W_V$ map $D$ to $n_{kv}d_h$. The output matrix $W_O$ maps $Hd_h$ back to $D$. Together they have $2D\cdot Hd_h+2D\cdot n_{kv}d_h$ weights.

### Other ways to a smaller cache

Multi-head latent attention stores one short vector from which all keys and values can be computed. We derive it below. One can also store the numbers with 8 or 4 bits, drop tokens that seem unimportant, or let some layers see only a recent window (Chapters 21 and 44). Some layers can be replaced by recurrent ones with a state of fixed size (Chapter 19). Storing fewer bits changes the numbers a little. The later options change what the model can see. So each needs a quality test.

## From tokens to logits and back

### Embeddings and the output layer

Tokens are integers. The **embedding** matrix $E$ has one row of $D$ numbers for each of the $V$ tokens of the vocabulary. Token 17 becomes row 17. No multiplication is needed.

At the end the model needs one score, a **logit**, for every token of the vocabulary. The output matrix $`W_{\text{lm}}`$ also has shape $V\times D$. The logit of token $j$ is the dot product of row $j$ with the final state $h$.

With $V=128{,}000$ and $D=4{,}096$ each of the two matrices has 524 million parameters. **Weight tying** uses the same matrix for both jobs. This saves one of them. Small models often do this. In a very large model the saving matters less, and the two jobs are often kept separate.

The gradients of the two uses differ. In the input use, only rows of tokens that occur in the batch receive a gradient. In the output use, every row does, because each token has a probability. We derive this below.

The logits of a whole batch are large. For 16 sequences of 1,024 tokens and $V=128{,}000$ there are $16\cdot1{,}024\cdot128{,}000\approx2.1$ billion numbers, about $7.8$ GiB in float32. Training code therefore often computes the loss in pieces and never stores all logits together.

### Targets are shifted by one

The output at position $t$ predicts the token at position $t+1$. Take the text “the cat sat down”. The model reads all four tokens. The output at “the” is compared with “cat”, the output at “cat” with “sat”, and the output at “sat” with “down”. The output at “down” has no target. So $S$ tokens give $S-1$ predictions, all in one forward pass. This works because the causal mask stops each position from seeing its target.

Mistakes in this shift are common. If a position can see its own target, the loss becomes suspiciously small very quickly.

A simple check helps. At the start the logits are near zero, so each of the $V$ tokens has a probability near $1/V$. The loss is then about $-\ln(1/V)=\ln V$. This is $11.76$ for $V=128{,}000$ and $10.82$ for $V=50{,}257$. A clearly different first loss points to a mistake in the initialization, the shift or the loss.

### Smaller choices

Many models leave out the bias vectors in linear layers. They are few parameters, and code becomes simpler. Dropout is usually off in pretraining (Chapter 13). Some models add devices that keep attention scores or logits small: normalized queries and keys, a soft cap, or a penalty on the logits. We explain them below, after we have seen why scores grow.

### Practice: follow the shapes

A layer receives 8 sequences with 2,048 tokens and width 4,096. It has 32 query heads and 8 key-value heads of length 128, and $F=11{,}008$. Write the shape after each step before you read on.

The input is $(8,2048,4096)$. The query matrix gives $32\cdot128=4{,}096$ numbers per token. We split them into heads and move the head axis forward: $(8,32,2048,128)$. Keys and values have $8\cdot128=1{,}024$ numbers per token, so their shape is $(8,8,2048,128)$. Every query head compares each of 2,048 queries with 2,048 keys. The scores would have shape $(8,32,2048,2048)$ if we stored them. Each head returns $(8,32,2048,128)$. Joining the heads gives $32\cdot128=4{,}096$ numbers per token. The output matrix keeps $(8,2048,4096)$, and this can be added to the input. In the MLP both branches and their product have shape $(8,2048,11008)$. The last matrix returns $(8,2048,4096)$.

*Which head reads what?* With 48 query heads and 8 key-value heads each group has 6 query heads. Counting from 0, query heads 0 to 5 read key-value head 0, heads 6 to 11 read head 1, and so on. Query head $h$ reads head $\lfloor h/6\rfloor$, where $\lfloor\cdot\rfloor$ means rounding down.

## Counting parameters, work and memory

### Parameters

We add the parts of one block and multiply by $L$. Let $d_h=D/H$, so that the query heads together have width $D$.

The query matrix has $D\cdot D$ weights, and so has the output matrix. The key and the value matrix have $D\cdot n_{kv}d_h$ each. SwiGLU has $3DF$. Two RMSNorms have $D$ scales each. Outside the blocks we have the embedding with $VD$, the output matrix with $VD$ if it is not tied, and the final norm with $D$:

```math
L\big(\underbrace{2D^2+2Dn_{kv}d_h}_{\text{attention}}+\underbrace{3DF}_{\text{MLP}}+\underbrace{2D}_{\text{norms}}\big)+\underbrace{VD}_{\text{embedding}}+\underbrace{VD}_{\text{output, if untied}}+\underbrace{D}_{\text{final norm}}.
```

*Example.* Llama 2 7B has $L=32$, $D=4{,}096$, $H=n_{kv}=32$, $F=11{,}008$ and $V=32{,}000$. In one block, attention has $4\cdot4{,}096^2=67{,}108{,}864$ weights. The MLP has $3\cdot4{,}096\cdot11{,}008=135{,}266{,}304$. The norms have $8{,}192$. The sum is $202{,}383{,}360$. Times 32 this is $6{,}476{,}267{,}520$. Each vocabulary matrix has $32{,}000\cdot4{,}096=131{,}072{,}000$. With both of them and the final norm we get $6{,}738{,}415{,}616$, or $6.74$ billion. With a tied output it would be about $6.61$ billion.

Two thirds of each block are in the MLP. This is a useful fact for quick estimates.

### Work

In the forward pass each weight is used for one multiplication and one addition per token, so 2 FLOPs. The backward pass must compute two things for each matrix: the gradient for the weights and the gradient for the input. Each costs about as much as the forward pass. So training costs about 6 FLOPs per weight and token. For $6.74$ billion weights this is about 40 billion FLOPs per token.

The products between queries and keys are extra. They involve no weights and grow with the length of the text. The embedding lookup costs almost nothing, although the embedding has many parameters.

### Memory in training

A common setup stores for each parameter: the weight in bf16 (2 bytes), its gradient in bf16 (2 bytes), a precise copy of the weight in fp32 (4 bytes), and two fp32 averages of the Adam optimizer (8 bytes). Together these are 16 bytes. For $6.74$ billion parameters this is about 108 GB, before we store any intermediate result.

The intermediate results, called activations, are needed for the backward pass. They grow with batch, length, width and depth. **Activation checkpointing** stores only the input of each block and computes the rest again in the backward pass (Chapter 40).

### Deeper or wider?

A deeper model can do more steps one after the other. A wider model can hold more information per token, and its large matrices use hardware well. Layers must be computed in sequence, so depth adds waiting time. [Kaplan et al. (2020)](https://arxiv.org/abs/2001.08361) found that within a broad range of shapes the loss depends mostly on the total number of parameters. So hardware and stable training often decide. The length $d_h$ of a head limits how many different directions its keys can use. Heads that are too short are weak. A length of 128 is common, but some models use 64 or 256.

## The gradients of the block

A drawing of the block is not yet a program. A program must also fix the shapes, the precision of the numbers, and what exactly the loss averages. And it needs gradients. A library computes them for us, but an interviewer may ask for them by hand, and we need them to test our own fast versions.

### RMSNorm

Leave out the learned scale $\gamma$ at first. We have $y_i=x_i/r$ with $r=\sqrt{\frac1D\sum_jx_j^2+\epsilon}$. How does $y_i$ react to a change of $x_j$?

*Step 1: how the root mean square reacts.* Square both sides: $r^2=\frac1D\sum_jx_j^2+\epsilon$. Take the derivative for $x_j$ on both sides: $2r\frac{\partial r}{\partial x_j}=\frac{2x_j}{D}$. So $\frac{\partial r}{\partial x_j}=\frac{x_j}{Dr}$.

*Step 2: the quotient.* The numerator $x_i$ reacts only if $i=j$. We write this with $\delta_{ij}$, which is 1 for $i=j$ and 0 otherwise. The quotient rule gives $\frac{\delta_{ij}}{r}-\frac{x_i}{r^2}\frac{\partial r}{\partial x_j}$. We insert step 1:

```math
\frac{\partial y_i}{\partial x_j}=\frac{\delta_{ij}}{r}-\frac{x_ix_j}{Dr^3}.
```

*Step 3: the backward pass.* There we receive the gradient $g$ of the loss for $y$, and we want the gradient for $x$. We write it $\bar x$. A bar always means "gradient of the loss for this quantity". By the chain rule $\bar x_j=\sum_ig_i\frac{\partial y_i}{\partial x_j}$, so

```math
\bar x=\frac{g}{r}-\frac{x\thinspace(x^\top g)}{Dr^3}.
```

With the learned scale, $y=\gamma\odot x/r$. Then replace $g$ by $g\odot\gamma$ in this formula. The gradient for the scale is $\bar\gamma=g\odot x/r$, summed over all tokens, because all tokens share $\gamma$.

*What does the matrix do?* Take a direction $v$ at a right angle to $x$, so $x^\top v=0$. The second term vanishes, and $v$ is only divided by $r$. Now take the direction $x$ itself. The matrix gives

```math
\frac{x}{r}-\frac{x\thinspace(x^\top x)}{Dr^3}=\frac{x}{r^3}\Big(r^2-\frac{x^\top x}{D}\Big)=\frac{\epsilon}{r^3}\thinspace x.
```

The last step uses the definition of $r^2$. For $\epsilon=0$ the result is zero: making $x$ longer does not change the output. For $\epsilon>0$ a small part remains.

*Numbers.* Take $x=(3,4)$ and a large $\epsilon=0.5$, so that we can see its effect. Then $r=\sqrt{12.5+0.5}=\sqrt{13}$. The output has squared length $25/13\approx1.92$. With $\epsilon=0$ it would be $25/12.5=2$. At $x=0$ the matrix is $I/\sqrt\epsilon$, so near zero the choice of $\epsilon$ matters very much. If you convert a model from one library to another, $\epsilon$ must be the same.

### What pre-norm promises and what it does not

For $y=x+F(N(x))$ the Jacobian is $I+J_FJ_N$. The part $I$ is a direct path. But the second part can work against it. In one dimension, if $J_FJ_N=-1$, the sum is 0. If it is 3, the sum is 4, and 10 such layers multiply a gradient by $4^{10}\approx1$ million. So pre-norm helps, but it does not prove that gradients remain healthy.

A rough model follows the variance. If the stream has variance $v$ and an *uncorrelated* update has variance $u$, the sum has variance $v+u$. If they are correlated, twice the covariance is added. One can make the last matrix of each branch smaller at the start, for example by $1/\sqrt{2L}$, because there are $2L$ updates. Then all updates together add about as much variance as a single full update would. During training this may change. It is therefore useful to log, for each layer, the size of the stream and the size of the update divided by the size of the stream.

The final norm is also necessary. The norms inside the blocks normalize only what a branch reads. They do not change the stream. Without the final norm the output layer would receive vectors of a size that depends on depth.

### SwiGLU has two paths

Here we write a token as a row vector, as code does. Let

```math
a=xW_g,\qquad b=xW_u,\qquad h=\mathrm{SiLU}(a)\odot b,\qquad y=hW_d.
```

*The slope of SiLU.* With $\sigma(a)=1/(1+e^{-a})$ we have $\mathrm{SiLU}(a)=a\thinspace\sigma(a)$. The product rule and $\sigma'=\sigma(1-\sigma)$ give

```math
\mathrm{SiLU}'(a)=\sigma(a)+a\thinspace\sigma(a)(1-\sigma(a)).
```

*Backward, one step at a time.* We know $\bar y$. The matrix $W_d$ gives $\bar h=\bar yW_d^\top$. The product $h$ depends on both $a$ and $b$. For $b$ the factor is $\mathrm{SiLU}(a)$. For $a$ the factor is $b\odot\mathrm{SiLU}'(a)$. Finally, $x$ was used twice, once in each branch, so the two contributions add:

```math
\bar a=\bar h\odot b\odot\mathrm{SiLU}'(a),\qquad
\bar b=\bar h\odot\mathrm{SiLU}(a),\qquad
\bar x=\bar aW_g^\top+\bar bW_u^\top.
```

*Numbers.* Take width 1, all three weights equal to 1, and $x=1$. Then $a=b=1$, $\mathrm{SiLU}(1)=0.731$, and the slope is $0.731+0.731\cdot0.269=0.928$. With $\bar y=1$ we get $\bar a=0.928$ and $\bar b=0.731$, so $\bar x=1.659$. *Check:* here $y=x^2\sigma(x)$. For $x=1.001$ this gives $0.73272$, and for $x=1$ it gives $0.73106$. The difference divided by $0.001$ is $1.66$.

A frequent mistake is to forget one of the two paths. Another is to exchange the two branches when loading a checkpoint. The shapes agree, but the function differs, because SiLU acts on only one of them.

The gradient of a weight matrix is an outer product. For $W_d$ it is $h^\top\bar y$, summed over all tokens.

### A tied embedding is one matrix with two uses

Let $E$ have shape $V\times D$. It is used to look up inputs and to compute the logits $z=Eh$. Let $p$ be the softmax of $z$ and $t$ the correct token. The gradient of the cross-entropy for the logits is $p-e_t$, where $e_t$ has a 1 at position $t$ and 0 elsewhere (Chapter 3). Therefore the output use contributes

```math
\bar E_{\text{out}}=(p-e_t)\thinspace h^\top.
```

*Example.* Three tokens, $p=(0.2,0.3,0.5)$, target 1 (counted from 0), and $h=(1,-2)$. Then $p-e_t=(0.2,-0.7,0.5)$. The rows of the gradient are $(0.2,-0.4)$, $(-0.7,1.4)$ and $(0.5,-1)$. So row 2 gets a gradient although token 2 may not occur in the batch at all.

The input use adds its gradient only to rows of tokens that were read. Both contributions go into the same matrix. This has two practical consequences. The gradient of a tied matrix is not sparse. And the two uses must really share one parameter. If the program makes a copy for the output layer, the two matrices are equal at the start and then drift apart.

### The loss without storing all logits

For one position the loss is $\log\sum_je^{z_j}-z_t$. We can compute it in pieces of the vocabulary. Suppose that the logits come in two pieces, $(1,3)$ and $(2,0)$, and the target is the token with logit 2.

Raising $e$ to a large number overflows, so we keep two running values: the largest logit so far, $m$, and the sum $s=\sum_je^{z_j-m}$. After the first piece $m=3$ and $s=e^{-2}+1=1.135$. The second piece has the maximum 2, so $m$ stays 3. We add $e^{-1}+e^{-3}=0.418$ and get $s=1.553$. The sum of exponentials is $e^3\cdot1.553$, so its logarithm is $3+\ln1.553=3.440$. The loss is $3.440-2=1.440$. If a later piece had a larger maximum $m'$, we would first multiply $s$ by $e^{m-m'}$.

The backward pass needs $p_j$ for *every* token and not only for the target. A program that keeps only the largest logits optimizes a different loss.

A related trap is **padding of the vocabulary**. Programs often add unused rows so that $V$ becomes a round number. These rows take part in the sum. With two real logits 0 and 0 the loss is $\ln2$. With two padding logits 0 in addition it is $\ln4$. That the padding tokens are never targets does not help. Their logits must be set to minus infinity if the loss is to remain unchanged.

## Which prediction counts how much?

A document has tokens $x_0,\ldots,x_T$. The inputs $x_0,\ldots,x_{T-1}$ predict $x_1,\ldots,x_T$. Often not every prediction should count. In instruction tuning we may want to train only on the answer and not on the question. We use a **loss mask** $m_t$, which is 1 if the prediction counts and 0 otherwise:

```math
\mathcal L=\frac{\sum_tm_t\big[-\log p(x_{t+1}\mid x_0,\ldots,x_t)\big]}{\sum_tm_t}.
```

The loss mask is not the attention mask. The answer tokens may still read the question. The loss mask only says which predictions are scored.

If several short documents are packed into one row, we need a third thing: the attention mask must stop a document from reading the previous one, if the documents are meant to be independent.

**Practice.** A batch has two sequences. The first has three scored predictions with losses 1, 2 and 3. The second has one, with loss 6. What is the average if every token counts equally? What if every sequence counts equally?

**Solution.** For tokens, the sum is $1+2+3+6=12$ and the count is 4, so the loss is 3. For sequences, the means are 2 and 6, and their mean is 4. Now suppose that the two sequences are on different GPUs. If each GPU computes its mean and we average the means, we get 4. To get the token average, we must add the sums and the counts of both GPUs and then divide (Chapter 43).

A batch may also contain no scored prediction at all. Then the formula divides by zero. Adding a tiny number to the denominator hides the problem. Decide what should happen, for example a contribution of zero. In training with several GPUs all of them must do the same. If one GPU skips a communication step and the others wait for it, the program hangs.

So a loss value has a meaning only together with its denominator. State it in the training code and not somewhere in the data loader.

## Why the cache gives the same result

### The argument and its conditions

**Claim.** In a causal decoder with fixed weights, appending a token does not change the states of the earlier tokens in any layer.

*Proof by induction over the layers.* *Start:* the embedding of an old token does not depend on later tokens. *Step:* suppose that all old states at the input of layer $l$ are unchanged. The attention of an old token uses only old queries, keys and values, because the causal mask excludes the new token. So its output is unchanged. The norms and the MLP use one token at a time, so they are unchanged too. Hence the old states at the input of layer $l+1$ are unchanged. By induction this holds for all layers. The keys and values are computed from these states, so the stored ones are correct.

The argument needs its conditions. The weights must not change between steps. Dropout must be off. The position encoding of an old token must not change. And no key may be deleted. If we drop old keys to save memory, the attention weights of the new token change. This can be a good approximation, but it is no longer the same computation.

On a computer "the same" means "up to rounding". A long and a short matrix product may add numbers in a different order and so give slightly different results.

### Repeat each head, not the whole list

With GQA, the reference code copies each key-value head for its group of query heads. Take two key-value heads A and B and four query heads. The right order is A, A, B, B. Repeating the whole list gives A, B, A, B. Both have the same shape, so a test of shapes does not find the mistake. The laboratory below therefore gives the heads recognizable values.

Copying is good for clarity, but it uses the memory that GQA wanted to save. A fast version reads the shared keys directly.

### Appending several tokens at once

A test that appends only one token is weak. If we append several tokens, the new tokens must also not see each other's future.

*Example.* The cache holds 3 tokens, at positions 0, 1 and 2. We append two, at positions 3 and 4. The first new token may read keys 0 to 3, and the second keys 0 to 4. As rows with 1 for "allowed" these are $[1,1,1,1,0]$ and $[1,1,1,1,1]$. In general, with $P$ stored tokens, new token $i$ (from 0) has position $P+i$ and may read key $j$ if $j\le P+i$. A common mistake forgets $P$. Then the first new token sees only key 0.

*How large is this cache?* Let the batch have 2 sequences, 3 layers and 2 key-value heads of length 4. After the append each key tensor has shape $(2,2,5,4)$, which is 80 numbers. Each layer has two such tensors. With two bytes per number the total is $3\cdot2\cdot80\cdot2=960$ bytes.

A good test compares the full computation with a computation in pieces, for several splits, including an empty cache at the start. The code below assumes that all sequences in the batch have the same length. If they differ, each row needs its own mask and, in general, its own positions. An exercise at the end builds this.

## How to find mistakes

*The loss is too low from the start.* First suspect that the model sees its targets. Feed random tokens: the loss should be near $\ln V$. Change a token near the end of the input and check that earlier outputs stay the same. Print a few input-target pairs as text and read them.

*Training looks fine but generated text is bad.* Do not compare sampled texts, since they differ by chance. Take one fixed text. Compute its logits once with the full computation and once step by step with the cache. If they differ, compare layer by layer: embeddings, positions, rotated keys, cache lengths, attention outputs. The first difference shows where the mistake is. Test the sampling only when the logits agree.

*Gradients are suspect.* Compare them with finite differences on tiny float64 tensors. Then train on one small batch until the loss is nearly zero. This shows that the optimization works. It does not show that the model generalizes or that the masks are right. Each test answers one question, so keep them all.

### Check the derivations in code

The program compares the RMSNorm Jacobian with finite differences. It also shows the gradient of an unused vocabulary row and the effect of unmasked padding.

```python
# LLM-core derivation checks: nonzero-epsilon RMSNorm and vocabulary support.
def decoder_derivation_checks():
    import numpy as np
    x = np.array([3., 4.]); eps = .5; D = x.size
    r = np.sqrt(x@x/D+eps)
    J = np.eye(D)/r - np.outer(x,x)/(D*r**3)
    def norm(v): return v/np.sqrt(v@v/D+eps)
    h = 1e-5
    numerical = np.column_stack([(norm(x+h*e)-norm(x-h*e))/(2*h) for e in np.eye(D)])
    assert np.max(np.abs(J-numerical)) < 1e-10
    assert np.allclose(J@x, eps*x/r**3)
    assert not np.allclose(norm(x), norm(2*x))
    p = np.array([.2, .3, .5]); hidden = np.array([1., -2.])
    output_grad = np.outer(p-np.array([0.,1.,0.]), hidden)
    assert np.linalg.norm(output_grad[2]) > 0  # no input lookup is needed for this path
    z = np.array([0., 0.]); padded = np.r_[z, np.zeros(2)]
    loss = lambda a: np.log(np.exp(a-a.max()).sum())+a.max()-a[0]
    assert np.isclose(loss(padded)-loss(z), np.log(2))
    print('Decoder: RMSNorm Jacobian error', np.max(np.abs(J-numerical)),
          'unmasked vocabulary-padding loss increase', loss(padded)-loss(z))
decoder_derivation_checks()
```

## Multi-head latent attention, derived

GQA saves cache by letting query heads share keys and values. Multi-head latent attention (MLA) goes a different way. It stores one short vector for each token and *computes* the keys and values of all heads from it. MLA was introduced in [DeepSeek-V2](https://arxiv.org/abs/2405.04434) and is used in DeepSeek-V3 and Kimi K2. It is a main alternative to GQA, so its algebra is worth knowing for interviews on pretraining or inference.

### The idea and the layer

Leave out positions at first. Token $t$ has the state $h_t$ with $d$ numbers. A matrix compresses it into a **latent** vector $c_t$ with only $d_c$ numbers:

```math
c_t=W^{DKV}h_t.
```

The letters DKV stand for "down, for key and value". Each head $i$ has two matrices that expand the latent again. They give the key $`k_{t,i}=W^{UK}_ic_t`$ and the value $`v_{t,i}=W^{UV}_ic_t`$. The letter U stands for "up". We store only $c_t$. All heads can compute their keys and values from it. The queries also go through a latent vector, $`c^Q_t=W^{DQ}h_t`$ with $`d'_c`$ numbers and $`q_{t,i}=W^{UQ}_ic^Q_t`$. This saves parameters. It does not affect the cache, because queries are not stored.

### Attention directly on the latent

If we had to expand every stored latent into the keys of all heads in each step, we would save storage but compute a lot. We do not have to. For head $i$ the score between the query of $t$ and the key of $j$ is

```math
q_{t,i}^\top k_{j,i}=q_{t,i}^\top\big(W^{UK}_ic_j\big)=\big((W^{UK}_i)^\top q_{t,i}\big)^\top c_j.
```

We only moved the matrix from the key to the query. The new query $`\tilde q_{t,i}=(W^{UK}_i)^\top q_{t,i}`$ is computed once per step and then compared with all stored latents. This step is called **absorption**.

*Numbers.* Let $c_j=(1,2)$, let the query be $(2,1)$, and let

```math
W^{UK}_i=\begin{pmatrix}1&0\\1&1\end{pmatrix}.
```

The long way: the key is $(1,3)$ and the score is $2\cdot1+1\cdot3=5$. The short way: the moved query is $(2+1,\ 1)=(3,1)$, and $3\cdot1+1\cdot2=5$.

The same works for values. Let $p_{tj,i}$ be the attention weights. The output of head $i$ is $`\sum_jp_{tj,i}W^{UV}_ic_j=W^{UV}_i\sum_jp_{tj,i}c_j`$. So we first average the latents and expand only once at the end.

In decode, MLA is therefore like multi-query attention: all heads read the same stored vector as key and as value. But each head has its own matrices, so the heads can still see different keys.

### Why positions need a separate part

Now add RoPE. It rotates the query of token $t$ by a matrix $R_t$ and the key of token $j$ by $R_j$. The score depends on the difference of the positions:

```math
(R_tq_{t,i})^\top R_jW^{UK}_ic_j=q_{t,i}^\top R_{j-t}W^{UK}_ic_j.
```

There is now a rotation between the query and $`W^{UK}_i`$. It is different for each $j$. So there is no longer *one* moved query that serves all stored tokens. In our example a rotation by 90 degrees turns the key $(1,3)$ into $(-3,1)$, and the score becomes $-6+1=-5$. The absorbed form without the rotation still says 5.

Could we store the rotated keys instead? Yes, but then we would store the keys of all heads, and the saving would be lost.

MLA solves this by splitting the key into two parts. The **content part** is the one above, without any rotation. The **rotary part** is a second short key, $`k^R_j=\mathrm{RoPE}_j(W^{KR}h_j)`$, with only $d^R_h$ numbers. All heads share it. Each head has its own rotary query $`q^R_{t,i}=\mathrm{RoPE}_t(W^{QR}_ic^Q_t)`$. The two scores are added:

```math
s_{tj,i}=\frac{(q^C_{t,i})^\top k^C_{j,i}+(q^R_{t,i})^\top k^R_j}{\sqrt{d_h+d^R_h}}.
```

The letters C and R mark content and rotary. Absorption is exact for the content part. The rotary key is stored in its rotated form. The price is that positions act only through a small part of the key.

### How much does it save?

For each token and layer the cache holds $d_c+d^R_h$ numbers. DeepSeek-V3 has 128 heads with $d_h=128$, $d_c=512$, $`d'_c=1{,}536`$ and $d^R_h=64$. So it stores $512+64=576$ numbers. Full multi-head attention with these heads would store $2\cdot128\cdot128=32{,}768$, which is 57 times more. A GQA layer with $g$ key-value heads stores $2\cdot128\cdot g=256g$. Setting $256g=576$ gives $g=2.25$. So the cache of MLA is as small as that of GQA with about two key-value heads.

*Work per byte.* In absorbed form each head compares its query with 576 numbers and averages 512 numbers. With one multiplication and one addition each, 128 heads need $2\cdot128\cdot(576+512)=278{,}528$ FLOPs per stored token. The token occupies $2\cdot576=1{,}152$ bytes. The ratio is about 242 FLOPs per byte. For full multi-head attention each stored number is used by one head for one multiplication and one addition, which gives 1 FLOP per byte. For GQA with 8 query heads per key-value head it is 8. So a chip that waits for memory in ordinary attention may be limited by computation in MLA. This is only a count. The real speed depends on whether the program really reads the latent once for all heads.

In training and prefill, programs usually form the full keys and values. There each key is used by many queries. A comparison in 128 dimensions is then cheaper than one in 576.

### Is MLA more general than GQA?

Leave positions out again. Every GQA layer can be written as an MLA layer with the same cache. Take as latent the list of all grouped keys and values. The up-matrix of a head then simply selects the block of its group. The reverse is not true. In GQA two heads of the same group have the same key. In MLA they can have different ones.

[Meng et al. (2025)](https://arxiv.org/abs/2502.07864) prove this and convert trained GQA models into MLA form. For a model of the Llama-2-7B family they report 93 percent less cache, a speed-up of 10.6 times at 8K tokens, and the old benchmark results after further training on 6 billion tokens. "More general" does not mean "better after the same training". This must be measured.

## Why attention scores grow, and what limits them

### The mechanism

In long training runs of large models, attention scores sometimes grow until training fails. Why should they grow at all?

Look at a row of attention with one right key. Suppose that the loss is small when the weight on this key is near 1. Let the right score be larger than one competitor by $g$. The weight on the right key is $1/(1+e^{-g})$, and the loss is $\ln(1+e^{-g})$. For $g=2$ it is $0.127$, for $g=4$ it is $0.018$, and for $g=6$ it is $0.0025$. A larger gap always gives a smaller loss. There is no value at which the model is finished, so training keeps pushing.

How can the score grow? It is $q^\top k=x_i^\top W_Q^\top W_Kx_j$. The inputs are normalized, so their length is limited. The largest factor by which a matrix can stretch a vector is its spectral norm $\Vert W\Vert$ (Chapter 1). Thus

```math
|q_i^\top k_j|\le\Vert x_i\Vert\thinspace\Vert x_j\Vert\thinspace\Vert W_Q\Vert\thinspace\Vert W_K\Vert.
```

The scores can become very large only if the matrices do. With plain gradient descent the growth slows down, since the gradient becomes small. Adam divides the gradient by its recent size. Its steps therefore remain about as large as the learning rate, even when the gradient is small.

What is bad about large scores? The softmax puts nearly all weight on one key. Its slope is then almost zero, so the row hardly learns. Where two large scores are nearly equal, a small change moves the weight from one key to the other. And in bf16, large numbers have large gaps between them: between 512 and 1,024 two neighbouring numbers are 4 apart, and between 1,024 and 2,048 they are 8 apart.

[Dehghani et al. (2023)](https://arxiv.org/abs/2302.05442) saw training fail in this way in a vision Transformer with 22 billion parameters. [Wortsman et al. (2023)](https://arxiv.org/abs/2309.14322) reproduced it in small models with a high learning rate. The [Kimi K2 report](https://arxiv.org/abs/2507.20534) saw it more often with the optimizer Muon than with AdamW. Muon makes all directions of an update equally large (Chapter 5). The authors suspect that this lets the norms of $W_Q$ and $W_K$ grow faster. This is their hypothesis.

### Five devices

Each device limits something different. This is what an interviewer wants to hear.

**Weight decay** makes the weights a little smaller in every step. Growth and shrinking can then reach a balance. It slows the growth but gives no fixed limit.

**QK-norm** normalizes the query and the key of each head before the dot product. After RMSNorm a vector with $d_h$ coordinates has length $\sqrt{d_h}$ times its learned scale. Two such vectors have a dot product of at most $d_h$ times the two scales. After the usual division by $\sqrt{d_h}$ the score is at most $\sqrt{d_h}$ times the two scales. For $d_h=128$ and scales 1 this is $11.3$. The scales can still grow, but they are few and easy to watch. Qwen3, OLMo 2 and Gemma 3 use QK-norm. It does not fit with the absorbed form of MLA: the keys of the heads would have to be normalized, but they are never formed.

**A soft cap** replaces a score $s$ by $c\tanh(s/c)$. For small $s$ this is almost $s$. For large $s$ it approaches $c$. Gemma 2 used $c=50$ for attention scores and $c=30$ for the final logits. With $c=50$ a score of 40 becomes $33.2$, and 500 becomes 50. The softmax is safe. But the score *before* the cap may still grow, and there the slope of $\tanh$ is almost zero, so the row learns nothing more.

**QK-Clip**, from Kimi K2, changes the weights. After each step it takes the largest score $`S_{\max}`$ of each head. If this exceeds a limit $\tau$, it computes $`\gamma=\tau/S_{\max}`$ and multiplies the query matrix by $\gamma^{\alpha}$ and the key matrix by $\gamma^{1-\alpha}$. The product of the two factors is $\gamma$, so all scores of this head shrink by $\gamma$. For example, with $`S_{\max}=25`$ and $\tau=10$ we have $\gamma=0.4$, and for $\alpha=1/2$ both matrices are multiplied by $0.632$. In MLA the content query and content key of a head each get $\sqrt\gamma$. The rotary key is shared by all heads, so it must not be changed for one head. Therefore the rotary query of this head gets the whole factor $\gamma$. The model that is used later has no extra operation.

**The z-loss** acts on the output logits and not on attention. If we add the same number to all logits, the softmax does not change. So nothing stops the logits from drifting together. The z-loss adds the penalty $10^{-4}(\log Z)^2$ with $Z=\sum_je^{z_j}$. It pulls $\log Z$ toward 0, that is, $Z$ toward 1. For the logits $(1,1)$ we have $\log Z=\ln(2e)=1.693$. Subtracting $1.693$ from both leaves the probabilities at one half each and makes the penalty zero. PaLM used the factor $10^{-4}$, and OLMo 2 used $10^{-5}$.

### What our small experiment shows

The laboratory trains one attention head with a learning rate that is far too high. Without any device the largest score reaches about 1,360. With QK-norm it stays at 33. With QK-Clip and $\tau=10$ the largest measured value is $11.6$, a little above 10, because the measurement happens before each correction. With a soft cap at 15 the score before the cap reaches 21. With weight decay $0.1$ the plain head stays at $11.4$.

So in this small problem weight decay alone was enough. The experiment shows what each device limits. It does not show which one a large model needs.

## Multi-token prediction

### The idea

Usually each position is trained to predict one token. **Multi-token prediction** (MTP) also asks it to help with later tokens. The hope is that the state then contains more about what comes next.

[Gloeckle et al. (2024)](https://arxiv.org/abs/2404.19737) used several output heads on one model, which predict the next few tokens independently. DeepSeek-V3 uses a chain instead. Take the text “the cat sat down”. At “the” the main model predicts “cat”. A small extra module then takes the state at “the” together with the embedding of the *true* token “cat”, and it predicts “sat”. In training the true token is known. So the module does not have to guess two tokens at once.

### The formula

Let $h^0_i$ be the output of the main model at position $i$. Module $k$ joins the state $`h^{k-1}_i`$ and the embedding of token $t_{i+k}$ into one vector of length $2d$. A matrix $M_k$ of shape $d\times2d$ brings it back to length $d$. Then follows one Transformer block:

```math
\tilde h^{k}_i=M_k\big[\mathrm{RMSNorm}(h^{k-1}_i);\ \mathrm{RMSNorm}(\mathrm{Emb}(t_{i+k}))\big],\qquad h^k=\mathrm{Block}_k(\tilde h^k).
```

From $h^k_i$ the shared output layer predicts token $t_{i+k+1}$. For $k=1$ and position 0, “the”, the module reads token 1, “cat”, and predicts token 2, “sat”. The embedding and the output layer are those of the main model.

With $K$ modules the training loss is

```math
\mathcal L=\mathcal L_{\text{main}}+\frac{\lambda}{K}\sum_{k=1}^{K}\mathcal L^{(k)}.
```

DeepSeek-V3 used one module, $K=1$, with $\lambda=0.3$ for the first 10 trillion tokens and $0.1$ for the last $4.8$ trillion.

### What must be checked, and what it is good for

The prediction of module $k$ at position $i$ may use tokens up to $i+k$ and nothing later. Token $i+k+1$ is its target. The laboratory tests this for $k=1$. When we change later tokens, the output stays the same up to rounding. When we change token $i+1$, the logits change by up to $4.7$.

After training there are two choices. One can remove the modules and has an ordinary decoder. Or one can use them to propose the next token cheaply. The main model then checks the proposal. This is speculative decoding (Chapter 44). DeepSeek-V3 reports that 85 to 90 percent of the proposals for the second token were accepted, and a speed of about $1.8$ times. This fits a simple estimate: one step always gives one token and with probability $0.85$ a second one, so $1.85$ tokens per step, minus the cost of the module.

Whether MTP makes the main model better is a result of experiments at certain sizes and not a general law.

## Newer ideas for the path between layers

For years most decoders kept the simple rule "new state = old state + update". Work from 2024 to 2026 questions this rule. The two ideas below are recent. They have been tested mainly by the groups that proposed them. An interviewer who asks about recent architectures wants to hear which problem they solve, how they work, and what the evidence is.

### Hyper-connections: several streams

In a residual network the information between layers must fit into one stream of width $D$. A wider stream would make all matrices larger. **Hyper-connections** ([Zhu et al., 2024](https://arxiv.org/abs/2409.19606)) keep $n$ streams side by side, for example $n=4$, but each layer still works with width $D$.

Write the streams as the rows of a matrix $X$ with shape $n\times D$. A layer does three things. It mixes the streams into one input with $n$ weights $a$. It applies the usual sublayer $F$. And it adds the result to the streams with $n$ other weights $b$, while the old streams are also mixed among each other by an $n\times n$ matrix $H$:

```math
X_{l+1}=HX_l+b\thinspace F(a^\top X_l).
```

Here $a$ and $b$ are column vectors with $n$ entries, and $F$ returns a row with $D$ numbers. For $n=1$ and $H=a=b=1$ this is the ordinary residual connection.

*Example.* Two streams with $D=1$ hold 2 and 6. With $a=(\frac12,\frac12)$ the layer reads 4. Let it return 1. With $b=(1,0)$ only the first stream receives it. With $H=I$ the new streams are 3 and 6. The second stream kept its content for later layers.

The extra cost is small. The expensive matrices inside $F$ have the old size. Only the few mixing weights and the larger state are new.

### Why the mixing must be controlled

The ordinary residual connection has the matrix $I$ on the direct path. Now the direct path through many layers is the product $H_LH_{L-1}\cdots H_1$. If each matrix makes numbers a little larger, the product makes them very large. A growth of 10 percent per layer gives $1.1^{60}\approx304$ after 60 layers.

DeepSeek measured this in a model with 27 billion parameters. With free hyper-connections the gain of the whole path rose to about 3,000. (The gain is the largest row sum of absolute values of the product matrix.)

Their repair is called **manifold-constrained hyper-connections**, or mHC ([Xie et al., 2025](https://arxiv.org/abs/2512.24880)). The matrix $H$ must be **doubly stochastic**: no entry is negative, each row sums to 1, and each column sums to 1. Why does this help?

*Rows.* If a row sums to 1, the new stream is a weighted average of the old streams. An average is never larger than the largest of its parts.

*Columns.* If the columns sum to 1, the sum over all streams does not change. We can check this: the sum of the new streams is $\sum_i\sum_jH_{ij}x_j=\sum_jx_j\sum_iH_{ij}=\sum_jx_j$.

*Products.* The product of two such matrices again has these properties. The two arguments can be applied one after the other. So the direct path cannot explode, however deep the model is.

The word "manifold" only means that the matrices are restricted to this set.

*How do we get such a matrix?* Training produces any numbers. We first take the exponential, so that all entries are positive. Then we divide each row by its sum, then each column by its sum, and repeat. This is the **Sinkhorn–Knopp** method. mHC uses 20 rounds.

*Example.* Start with

```math
\begin{pmatrix}1&3\\1&1\end{pmatrix}.
```

Dividing the rows by 4 and 2 gives rows $(0.25,0.75)$ and $(0.5,0.5)$. The columns now sum to $0.75$ and $1.25$. Dividing by these gives rows $(0.333,0.6)$ and $(0.667,0.4)$. The rows sum to $0.933$ and $1.067$, which is already near 1. If we continue, we reach

```math
\begin{pmatrix}0.366&0.634\\0.634&0.366\end{pmatrix}.
```

In the paper's largest comparison the gain stayed near $1.6$ instead of 3,000. It is not exactly 1, because 20 rounds only come close.

| Model of 27B parameters | Ordinary residual | Hyper-connections | mHC |
|---|---:|---:|---:|
| BBH | 43.8 | 48.9 | 51.0 |
| DROP | 47.0 | 51.6 | 53.9 |
| GSM8K | 46.7 | 53.2 | 53.8 |
| MATH | 22.0 | 26.4 | 26.0 |
| MMLU | 59.0 | 63.0 | 63.4 |

The values are accuracies or scores in percent, as reported by the authors. Most of the gain comes from the several streams. The restriction adds a smaller gain in four of the five tests and makes training stable. The authors report $6.7$ percent more training time for $n=4$. DeepSeek-V4 uses mHC with $n=4$.

A limit follows from the mathematics. Averaging makes numbers more alike. If we multiply many doubly stochastic matrices whose entries are all positive, the product approaches the matrix in which every entry is $1/n$. The streams on the direct path then all carry the same mean. Mixing matrices near $I$ avoid this. This remark is ours. The paper does not discuss it as a failure in the parts we read.

### Attention residuals: choose among earlier layers

The second idea starts from the growth of the stream. In a plain residual network the state before layer $l$ is the sum of the embedding and all earlier updates, each with weight 1. A layer cannot say that it wants more of layer 3 and less of layer 7.

**Attention residuals** (AttnRes; [Kimi Team, 2026](https://arxiv.org/abs/2603.15031)) replace the sum by a weighted average, and each layer has its own weights. Number the sublayers $1,2,\ldots$. Let $v_0$ be the embedding of a token and $v_i$ the output of sublayer $i$. Then the input of sublayer $l$ is

```math
h_l=\sum_{i=0}^{l-1}\alpha_iv_i,\qquad \alpha_i=\frac{e^{s_i}}{\sum_{j=0}^{l-1}e^{s_j}},\qquad s_i=w_l^\top\mathrm{RMSNorm}(v_i).
```

This is attention, but over depth and not over positions. The vector $w_l$ is a learned query, one for each sublayer. The outputs $v_i$ serve as keys and values. The weights still depend on the token, because the $v_i$ do.

*Example.* A token has $v_0=(2,0)$, $v_1=(0,1)$ and $v_2=(4,0)$. At the start of training $w_l=0$. All scores are 0, all weights are $1/3$, and $h=(2,0.333)$. Now let $w_l=(0.490,0)$. RMSNorm turns the three vectors into $(1.414,0)$, $(0,1.414)$ and $(1.414,0)$. The scores are $0.693$, 0 and $0.693$. Since $e^{0.693}=2$, the weights are $2/5$, $1/5$ and $2/5$. The result is $h=(0.4\cdot2+0.4\cdot4,\ 0.2)=(2.4,0.2)$.

There is no growth with depth, because the weights sum to 1.

*Cost.* We must keep the outputs of all earlier sublayers. For $L$ sublayers this is $L$ vectors per token instead of one. The authors therefore form groups. **Block AttnRes** adds the outputs inside a group as usual and applies the attention only to the sums of the groups, the unfinished present group and the embedding. With about 8 groups the memory grows with 8 and not with $L$.

*Evidence.* At their largest scaling point the loss was $1.692$ instead of $1.714$. By their estimate the ordinary model needs $1.25$ times the computation to reach the same loss. In a mixture-of-experts model with 48 billion parameters, of which 3 billion are active per token, the score rose from $73.5$ to $74.6$ on MMLU and from $36.9$ to $44.4$ on GPQA-Diamond. On MMLU-Pro it stayed at $52.2$. The authors report less than 2 percent extra inference time.

### How to judge such a proposal

Four questions help in an interview. Is the baseline tuned as carefully as the new model? Is the comparison made at equal parameters, equal FLOPs, or equal time? Does the gain remain at several sizes, or only at one? Has another group repeated it? For the two methods above, public results come mostly from their authors. So the fair statement is "promising and already used in some large models", not "the new standard".

## Conditional memory: look facts up

### The idea

A mixture-of-experts model saves computation: it has many parameters but uses only some for each token (Chapter 20). [Engram](https://arxiv.org/abs/2601.07372) (Cheng et al., 2026) applies this idea to memory. To recognize a fixed phrase, an ordinary Transformer uses several layers of attention and MLPs. But for a phrase that never changes, a table would do. Engram adds such a table.

### How a lookup works

*Step 1: form the address.* At each position take the last 2 tokens and the last 3 tokens. For the text “the Eiffel Tower” at “Tower” these are “Eiffel Tower” and “the Eiffel Tower”. Such a sequence of $n$ tokens is called an **n-gram**.

*Step 2: hash.* There are far too many possible n-grams for one row each. A hash function turns the n-gram into a row number between 0 and $M-1$. Different n-grams can get the same row by accident. This is a **collision**. Engram uses 8 separate tables with different hash functions. If the hash functions behave like independent random choices, two given n-grams share a row in one table with probability $1/M$, and in all 8 with probability $1/M^8$. For a small table with $M=1{,}000$ this is $10^{-24}$. So the joined vector of all 8 rows is almost always different, although single parts collide.

*Step 3: a gate.* The table does not know the context. “Apple” may be a fruit or a company. The model therefore compares the retrieved vector $e$ with the present state $h$:

```math
\alpha=\sigma\Big(\frac{\mathrm{RMSNorm}(h)^\top\mathrm{RMSNorm}(W_Ke)}{\sqrt D}\Big),\qquad v=W_Ve.
```

The number $\alpha$ lies between 0 and 1. If memory and context fit, it is large.

*Step 4: add.* The gated value $\alpha v$ passes through a short convolution over earlier positions and is added to the residual stream. In the paper this happens before two layers of the model, one at the beginning and one in the middle.

Reading takes the same time for a small and for a very large table. And the addresses depend only on the tokens, so they are known before the layer is computed. The table can therefore lie in the ordinary memory of the computer and be loaded in advance. With a table of 100 billion parameters outside the GPU, the authors measured $2$ to $3$ percent less throughput.

### What was found

With a fixed number of parameters outside the dense part, the best split was about 75 to 80 percent for experts and the rest for the table. For models with 27 billion parameters, the table raised BBH from $50.9$ to $55.9$ and GSM8K from $58.4$ to $60.6$. A search for several facts in a long text rose from $84.2$ to $97.0$ percent.

Do not confuse this with retrieval-augmented generation (Chapter 34). RAG fetches readable documents that one can change at any time. Engram fetches learned vectors, which are trained with the model. A new fact needs new training, and no source can be shown to the user.

## Decoder configurations of 2024–2026

### The cache of real models

The table compares the part of the cache that grows with the text, in bf16. The last column multiplies the size per token by 131,072 tokens. This makes the models comparable. It does not say that every model supports this length. Fixed parts, such as sliding windows and the states of recurrent layers, must be added separately.

| Model | Layers | Attention | KV cache per token | Payload at 131,072 tokens |
|---|---:|---|---:|---:|
| Llama 3 405B | 126 | GQA, 128 query and 8 KV heads of 128 | 504 KiB | 63 GiB |
| Qwen3-235B-A22B | 94 | GQA, 64 query and 4 KV heads of 128, QK-norm | 188 KiB | 23.5 GiB |
| DeepSeek-V3, Kimi K2 | 61 | MLA, $d_c=512$, rotary 64 (128 and 64 heads) | 68.6 KiB | 8.6 GiB |
| gpt-oss-120b | 36 | GQA, 64 query and 8 KV heads of 64, alternating dense and 128-token banded layers, learned sinks | 36 KiB | 4.5 GiB |
| Qwen3-Next-80B-A3B | 48 | 12 gated-attention layers (16 query and 2 KV heads of 256) among 36 Gated DeltaNet layers | 24 KiB | 3.0 GiB |

*Compute one row yourself.* Qwen3-235B-A22B has 94 layers with 4 key-value heads of length 128. Key and value, two bytes each: $2\cdot2\cdot128\cdot4\cdot94=192{,}512$ bytes, or 188 KiB per token. For 131,072 tokens this is $23.5$ GiB.

*And one with two kinds of layers.* In gpt-oss-120b only half of the 36 layers keep the whole text. So we count 18 layers: $2\cdot2\cdot64\cdot8\cdot18=36{,}864$ bytes, or 36 KiB. The other 18 layers keep at most 128 tokens.

What do these models share? Pre-norm with RMSNorm, gated MLPs and RoPE appear in all of them. They differ in how they make the cache small: fewer key-value heads, a latent vector, or fewer layers with full attention. Small choices differ too. For example, gpt-oss uses biases in attention.

The sources are the [Llama 3 technical report](https://arxiv.org/html/2407.21783) and the released [Qwen3 configuration](https://huggingface.co/Qwen/Qwen3-235B-A22B/blob/d0aa57e/config.json), [DeepSeek-V3 configuration](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json), [Kimi K2 configuration](https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/22bf139/config.json), [gpt-oss configuration](https://huggingface.co/openai/gpt-oss-120b/blob/main/config.json), and [Qwen3-Next configuration](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/1f3f9fc/config.json).

Kimi K2 uses 64 attention heads where DeepSeek-V3 has 128. In their tests, twice as many heads improved the validation loss by only about $0.5$ to $1.2$ percent but made inference on long texts more expensive. This is a good form for an argument about architecture: a measured gain on one side and a measured cost on the other.

### An example from 2026: DeepSeek-V4

The [report on DeepSeek-V4](https://arxiv.org/abs/2606.19348) describes a preview of two models. The larger one has $1.6$ trillion parameters, of which 49 billion are active per token, 61 layers and width 7,168. The smaller one has 284 billion with 13 billion active, 43 layers and width 4,096. They combine many parts of this chapter.

*Attention with two kinds of compression.* The goal is a text of one million tokens. Some layers join each group of 4 tokens into one key-value entry. For $2^{20}=1{,}048{,}576$ tokens this leaves 262,144 entries. From these a cheap score selects the best 1,024 in the large model, and only they are read. Other layers join groups of 128 tokens. This leaves 8,192 entries, and all of them are read. The first kind can find an exact detail. The second gives a rough view of everything. In addition, the last 128 tokens are kept without compression, so that the nearby text stays exact. The report calls the two kinds compressed sparse attention and heavily compressed attention.

*Other choices.* All query heads share one key-value head, as in multi-query attention. Queries and compressed keys are normalized before the dot product, so the clipping of weights is not needed. The residual path is mHC with 4 streams. There is one MTP module, with weight $0.3$ and later $0.1$. Muon trains most matrices, and AdamW trains the embeddings, the output layer and the norms.

*Reported effect.* At one million tokens the large model needs 27 percent of the FLOPs per token and 10 percent of the cache of its predecessor V3.2.

Many other models of 2026 also mix a few layers of full attention with cheaper layers. Raschka gives an [overview of this development](https://sebastianraschka.com/blog/2026/full-to-hybrid-attention.html). Chapter 19 explains the recurrent layers and Chapter 21 the sparse ones. For an interview you need not learn the numbers by heart. You should be able to take a configuration file and derive the cache, the parameter count and the likely bottleneck.

## A complete implementation

The next program is a whole decoder with the parts of this chapter: RMSNorm, rotary positions, grouped-query attention with a cache, SwiGLU, and one matrix for embedding and output. It can compute the training loss and generate text. Before you read it, look at five places where mistakes are common.

*Positions.* If the caller gives no positions, the model takes them from the cache. With 16 stored tokens the next one gets position 16. This is right for texts that start at position 0 and have no gaps.

*The order of rotation and storage.* `apply_rope` acts on the new keys, and only then are they joined with the cache. Stored keys are never rotated a second time.

*The mask.* `S` is the number of new tokens and `T` the number of all tokens, so `T - S` tokens were in the cache. The call `tril(T - S)` allows new token $i$ to read the keys $0,\ldots,T-S+i$. This is the offset rule from above.

*The initial size of the updates.* The two matrices that write into the residual stream start smaller than the others by the factor $1/\sqrt{2L}$.

*Sampling.* Top-$`k`$ keeps the $k$ most likely tokens. Top-$`p`$ sorts the tokens by probability and keeps the shortest list whose probabilities sum to at least $p$. For each token the code computes the mass of all tokens *before* it. If this mass has already reached $p$, the token is not needed and is dropped. For the probabilities $0.5,0.3,0.15,0.05$ and $p=0.75$, the masses before are $0$, $0.5$, $0.8$ and $0.95$. So the first two tokens remain.

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
from dataclasses import dataclass

@dataclass
class Config:
    vocab: int = 512; D: int = 128; L: int = 4; H: int = 8; n_kv: int = 2
    F: int = 344; max_seq: int = 256; rope_base: float = 10000.0; eps: float = 1e-6

class RMSNorm(nn.Module):
    def __init__(self, D, eps):
        super().__init__(); self.g = nn.Parameter(torch.ones(D)); self.eps = eps
    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.g

def rope_tables(cfg, device):
    dh = cfg.D // cfg.H
    inv = cfg.rope_base ** (-torch.arange(0, dh, 2, device=device).float() / dh)
    ang = torch.arange(cfg.max_seq, device=device).float()[:, None] * inv[None]
    return torch.cat([ang.cos(), ang.cos()], -1), torch.cat([ang.sin(), ang.sin()], -1)   # (max_seq, dh)

def apply_rope(x, cos, sin, pos):                    # x: (B, h, S, dh); pos: (B, S)
    c, s = cos[pos][:, None], sin[pos][:, None]       # (B, 1, S, dh)
    d = x.shape[-1]
    rot = torch.cat([-x[..., d // 2:], x[..., :d // 2]], -1)
    return x * c + rot * s

class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.H, self.n_kv, self.dh = cfg.H, cfg.n_kv, cfg.D // cfg.H
        self.wq = nn.Linear(cfg.D, cfg.H * self.dh, bias=False)
        self.wkv = nn.Linear(cfg.D, 2 * cfg.n_kv * self.dh, bias=False)
        self.wo = nn.Linear(cfg.H * self.dh, cfg.D, bias=False)
    def forward(self, x, cos, sin, pos, cache=None):
        B, S, _ = x.shape
        q = self.wq(x).view(B, S, self.H, self.dh).transpose(1, 2)
        k, v = self.wkv(x).view(B, S, 2, self.n_kv, self.dh).permute(2, 0, 3, 1, 4)   # each (B, n_kv, S, dh)
        q, k = apply_rope(q, cos, sin, pos), apply_rope(k, cos, sin, pos)            # rotate before caching
        if cache is not None:                          # cache: dict with 'k', 'v' of shape (B, n_kv, T, dh)
            if "k" in cache:
                k = torch.cat([cache["k"], k], 2); v = torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        T = k.shape[2]
        rep = self.H // self.n_kv                      # repeat each KV head for its query group
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dh)                         # (B, H, S, T)
        # Query at absolute position T-S+i may see keys 0..T-S+i.
        allowed = torch.ones(S, T, dtype=torch.bool, device=x.device).tril(T - S)
        scores = scores.masked_fill(~allowed, float("-inf"))
        out = torch.softmax(scores.float(), -1).to(q.dtype) @ v
        return self.wo(out.transpose(1, 2).reshape(B, S, -1))

class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_up = nn.Linear(cfg.D, 2 * cfg.F, bias=False); self.down = nn.Linear(cfg.F, cfg.D, bias=False)
    def forward(self, x):
        g, u = self.gate_up(x).chunk(2, -1)
        return self.down(F.silu(g) * u)

class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n1, self.attn = RMSNorm(cfg.D, cfg.eps), Attention(cfg)
        self.n2, self.mlp = RMSNorm(cfg.D, cfg.eps), SwiGLU(cfg)
    def forward(self, x, cos, sin, pos, cache=None):
        x = x + self.attn(self.n1(x), cos, sin, pos, cache)
        return x + self.mlp(self.n2(x))

class Decoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab, cfg.D)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.L))
        self.norm = RMSNorm(cfg.D, cfg.eps)
        self.apply(self._init)
        for b in self.blocks:                          # scale residual-branch outputs by 1/sqrt(2L)
            nn.init.normal_(b.attn.wo.weight, std=0.02 / math.sqrt(2 * cfg.L))
            nn.init.normal_(b.mlp.down.weight, std=0.02 / math.sqrt(2 * cfg.L))
        cos, sin = rope_tables(cfg, "cpu")
        self.register_buffer("cos", cos, persistent=False); self.register_buffer("sin", sin, persistent=False)
    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)): nn.init.normal_(m.weight, std=0.02)
    def forward(self, ids, pos=None, caches=None):
        B, S = ids.shape
        if pos is None:
            prefix_len = 0
            if caches and "k" in caches[0]:
                prefix_len = caches[0]["k"].shape[2]
            pos = torch.arange(prefix_len, prefix_len + S, device=ids.device).expand(B, S)
        x = self.emb(ids)
        for i, blk in enumerate(self.blocks):
            x = blk(x, self.cos, self.sin, pos, None if caches is None else caches[i])
        return self.norm(x) @ self.emb.weight.T        # tied language-model head

    def loss(self, ids):
        logits = self(ids[:, :-1])                     # predict token t+1 from tokens <= t
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))

    @torch.no_grad()
    def generate(self, prompt, n_new, temperature=1.0, top_k=None, top_p=None, generator=None):
        if n_new < 0:
            raise ValueError("n_new must be nonnegative")
        if n_new == 0:
            return prompt
        prompt_len = prompt.shape[1]
        if prompt_len == 0 or prompt_len + n_new - 1 > self.cfg.max_seq:
            raise ValueError("the prompt and processed tokens must fit the position table")
        caches = [dict() for _ in self.blocks]
        logits = self(prompt, caches=caches)[:, -1]    # prefill
        out = [prompt]
        for t in range(n_new):
            nxt = sample(logits, temperature, top_k, top_p, generator)
            out.append(nxt)
            if t + 1 < n_new:
                logits = self(nxt, caches=caches)[:, -1]  # predict the next token
        return torch.cat(out, 1)

def sample(logits, temperature=1.0, top_k=None, top_p=None, generator=None):
    if temperature < 0: raise ValueError("temperature must be nonnegative")
    if top_p is not None and not 0 < top_p <= 1: raise ValueError("top_p must be in (0, 1]")
    if temperature == 0: return logits.argmax(-1, keepdim=True)          # greedy
    logits = logits / temperature
    if top_k is not None:
        if not 1 <= top_k <= logits.shape[-1]:
            raise ValueError("top_k must be between 1 and the vocabulary size")
        values, idx = logits.topk(top_k, -1)
        logits = torch.full_like(logits, float("-inf")).scatter(-1, idx, values)
    if top_p is not None:                              # smallest set with cumulative probability >= top_p
        sorted_logits, idx = logits.sort(-1, descending=True)
        probs = sorted_logits.softmax(-1)
        mass_before = torch.cat([torch.zeros_like(probs[:, :1]), probs.cumsum(-1)[:, :-1]], dim=-1)
        drop = mass_before >= top_p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, idx, sorted_logits)
    return torch.multinomial(logits.softmax(-1), 1, generator=generator)
```

### Tests that catch the usual bugs

The program below contains eight tests. Each one looks for a different kind of mistake.

*Test 1* compares the first loss with $\ln V$, here $\ln512\approx6.24$. *Test 2* changes a late token. Earlier outputs must stay the same, and later ones must change. The second half is important: a model that ignores its input would pass the first half. *Test 3* compares the computation with a cache to the full one, first token by token and then with several cuts. *Test 4* compares the number of parameters with the formula. It would find a matrix that is present twice although it should be shared.

*Test 5* trains on one small batch until the loss is almost zero, so gradients and optimizer work together. *Test 6* lets the trained model continue a text that it has memorized. It also checks the limit of the position table: with 8 positions and a prompt of 7 tokens we can still generate 2 tokens, because the last generated token is never read by the model. *Test 7* checks sampling, also when the probabilities reach $p$ exactly. *Test 8* only prints the parameter count of a 7B model.

```python
torch.manual_seed(0)
cfg = Config()
model = Decoder(cfg)
ids = torch.randint(0, cfg.vocab, (2, 32))

# 1. Initial loss is close to ln V.
initial_loss = model.loss(ids).item()
assert abs(initial_loss - math.log(cfg.vocab)) < .2
print("initial loss", initial_loss, "ln V", math.log(cfg.vocab))

# 2. Causality: changing a future token must not change earlier logits.
ids2 = ids.clone(); ids2[:, 20] = (ids2[:, 20] + 1) % cfg.vocab
l1, l2 = model(ids), model(ids2)
assert torch.allclose(l1[:, :20], l2[:, :20], atol=1e-5)
assert not torch.allclose(l1[:, 20:], l2[:, 20:])
print("no leakage and future-token perturbation checks passed")

# 3. Cached decoding equals full recomputation.
caches = [dict() for _ in model.blocks]
step_logits = [model(ids[:, :16], caches=caches)[:, -1]]
for t in range(16, 32):
    step_logits.append(model(ids[:, t:t + 1], pos=torch.full((2, 1), t), caches=caches)[:, -1])
full = model(ids)
assert torch.allclose(torch.stack(step_logits[:-1], 1), full[:, 15:31], atol=1e-4)
for cut in [0, 1, 7, 16]:
    cache_chunk = [dict() for _ in model.blocks]
    if cut: model(ids[:, :cut], caches=cache_chunk)
    pos_chunk = torch.arange(cut, 32).expand(2, -1)
    chunk_logits = model(ids[:, cut:], pos=pos_chunk, caches=cache_chunk)
    assert torch.allclose(chunk_logits, full[:, cut:], atol=1e-4)
    implicit_cache = [dict() for _ in model.blocks]
    if cut:
        model(ids[:, :cut], caches=implicit_cache)
    implicit_logits = model(ids[:, cut:], caches=implicit_cache)
    torch.testing.assert_close(implicit_logits, full[:, cut:], atol=1e-4, rtol=1e-5)
    assert all(c["k"].shape == (2, cfg.n_kv, 32, cfg.D // cfg.H) for c in implicit_cache)
print("one-token and multi-token cached decoding checks passed")

# 4. Parameter count matches the formula (tied head; no biases).
D, L, H, nkv, Fh, V = cfg.D, cfg.L, cfg.H, cfg.n_kv, cfg.F, cfg.vocab
dh = D // H
formula = L * (2 * D * H * dh + 2 * D * nkv * dh + 3 * D * Fh + 2 * D) + V * D + D
assert sum(p.numel() for p in model.parameters()) == formula
print("params", sum(p.numel() for p in model.parameters()), "formula", formula)

# 5. The model can overfit one small batch (the optimization path works end to end).
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
for step in range(300):
    loss = model.loss(ids); opt.zero_grad(); loss.backward(); opt.step()
assert loss.item() < .05
print("loss after overfitting one batch:", loss.item())

# 6. Greedy generation reproduces the memorized continuation.
gen = model.generate(ids[:1, :8], 24, temperature=0)
assert torch.equal(gen[0], ids[0])
print("memorized continuation recovered:", torch.equal(gen[0], ids[0]))
last_pos_model = Decoder(Config(max_seq=8))
prompt = ids[:1, :7]
assert torch.equal(last_pos_model.generate(prompt, 0), prompt)
assert last_pos_model.generate(prompt, 2, temperature=0).shape == (1, 9)

# 7. Top-p keeps the smallest prefix of mass >= p.
lg = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
kept = [sample(lg, top_p=0.75, generator=torch.Generator().manual_seed(i)).item() for i in range(500)]
assert set(kept) == {0, 1}
exact_boundary = torch.log(torch.tensor([[.5, .25, .25]]))
assert all(sample(exact_boundary, top_p=.5).item() == 0 for _ in range(50))
print("top-p support:", sorted(set(kept)))           # tokens 0 and 1 only
tied = torch.zeros(1, 4)
chosen = {sample(tied, top_k=1, generator=torch.Generator().manual_seed(i)).item()
          for i in range(32)}
assert len(chosen) == 1

# 8. Full-model parameter count for a Llama-2-7B-like configuration.
D, L, H, Fh, V = 4096, 32, 32, 11008, 32000
print("7B-class params (untied):", (L * (4 * D * D + 3 * D * Fh + 2 * D) + 2 * V * D + D) / 1e9)
```

Two further tests are worth adding in a real project. If a trusted implementation exists, load the same weights into both and compare the logits. And if several documents are packed into one row, change a token in the first document and check that the outputs in the second stay the same. A token that marks the end of a document does not stop attention. Only the mask does.

### Laboratory: latent attention, logit growth and multi-token prediction

This program checks the claims of the theory sections. Part A builds latent attention in two ways, with full keys and in absorbed form, and compares the outputs. It also shows the error that appears if the content keys are rotated. Part B trains one attention head with a very high learning rate and measures how large the scores become with each device. Part C changes tokens and observes which ones an MTP module can see. Part D computes the cache sizes in the table. The program takes about 10 seconds on a CPU.

```python
# Decoder theory checks: MLA absorption with decoupled RoPE, attention-logit growth and its
# controls, multi-token-prediction causality, and KV-cache arithmetic for 2024-25 configurations.
import math
import numpy as np
import torch


def p18_rope(x, pos, base=10000.0):
    # rotate-half RoPE on the last dimension; x: (..., T, d), pos: (T,)
    d = x.shape[-1]; half = d // 2
    freqs = base ** (-np.arange(half) * 2.0 / d)
    ang = np.asarray(pos)[:, None] * freqs[None, :]
    cos, sin = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


def p18_lab_mla():
    rng = np.random.default_rng(1801)
    d, nh, dh, dc, dcq, dr, T = 64, 4, 16, 24, 32, 8, 10
    h = rng.normal(size=(T, d)); pos = np.arange(T) + 5
    W_dkv, W_dq = rng.normal(size=(dc, d)) / 8, rng.normal(size=(dcq, d)) / 8
    W_uk, W_uv = rng.normal(size=(nh, dh, dc)) / 5, rng.normal(size=(nh, dh, dc)) / 5
    W_uq, W_qr = rng.normal(size=(nh, dh, dcq)) / 5, rng.normal(size=(nh, dr, dcq)) / 5
    W_kr, W_o = rng.normal(size=(dr, d)) / 8, rng.normal(size=(d, nh * dh)) / 8
    c, cq = h @ W_dkv.T, h @ W_dq.T                             # cached latent (T, dc), query latent
    k_r = p18_rope(h @ W_kr.T, pos)                            # shared rotary key (T, dr), cached
    mask = np.tril(np.ones((T, T), bool)); scale = 1 / math.sqrt(dh + dr)
    def softmax(s):
        s = np.where(mask, s, -np.inf); s = s - s.max(-1, keepdims=True); e = np.exp(s); return e / e.sum(-1, keepdims=True)
    heads = []                                                 # naive: materialise per-head keys and values
    for i in range(nh):
        q = np.concatenate([cq @ W_uq[i].T, p18_rope(cq @ W_qr[i].T, pos)], -1)
        k = np.concatenate([c @ W_uk[i].T, k_r], -1); v = c @ W_uv[i].T
        heads.append(softmax(q @ k.T * scale) @ v)
    naive = np.concatenate(heads, -1) @ W_o.T
    absorbed = np.zeros_like(naive)                            # absorbed: attend to the latent itself
    for i in range(nh):
        q_lat = (cq @ W_uq[i].T) @ W_uk[i]                     # W_uk^T q^C, shape (T, dc)
        q_rot = p18_rope(cq @ W_qr[i].T, pos)
        p = softmax((q_lat @ c.T + q_rot @ k_r.T) * scale)
        absorbed += (p @ c) @ (W_o[:, i * dh:(i + 1) * dh] @ W_uv[i]).T   # W_o,i W_uv,i absorbed
    err = np.abs(naive - absorbed).max()
    # RoPE on the content key breaks absorption: the rotation sits between W_uq and W_uk.
    i = 0; qc = cq @ W_uq[i].T
    s_true = p18_rope(qc, pos) @ p18_rope(c @ W_uk[i].T, pos).T
    s_absorbed = (qc @ W_uk[i]) @ c.T
    print(f"A MLA naive vs absorbed: max difference {err:.1e}; RoPE on content keys, absorbed-score error "
          f"{np.abs(s_true - s_absorbed).max():.2f}")
    assert err < 1e-12
    n_h, d_h, d_c, d_r = 128, 128, 512, 64                      # DeepSeek-V3 attention dimensions
    mha, mla = 2 * n_h * d_h, d_c + d_r
    print(f"A cache per token per layer (elements): MHA {mha}, MLA {mla}, ratio {mha / mla:.1f}, "
          f"equivalent GQA groups {mla / (2 * d_h):.2f}")
    flop_mla = n_h * 2 * (d_c + d_r + d_c); bytes_mla = 2 * mla
    flop_gqa = 64 * 2 * (128 + 128); bytes_gqa = 2 * 2 * 8 * 128
    flop_mha = 2 * (128 + 128); bytes_mha = 2 * 2 * 128
    print(f"A decode attention FLOPs per cached byte: MHA {flop_mha / bytes_mha:.1f}, "
          f"GQA 64q/8kv {flop_gqa / bytes_gqa:.1f}, MLA absorbed {flop_mla / bytes_mla:.0f}")


def p18_lab_logit_growth():
    # One attention head must find the key matching a noisy copy in the query; the optimum is
    # infinitely sharp, so the logits grow under a high learning rate unless something bounds them.
    torch.manual_seed(1802)
    gen = torch.Generator().manual_seed(1802)
    d, n, B, steps = 32, 32, 64, 600
    def batch():
        x = torch.randn(B, n, d, generator=gen); x = x / x.pow(2).mean(-1, keepdim=True).sqrt()
        tgt = torch.randint(0, n, (B,), generator=gen)
        q = x[torch.arange(B), tgt] + 0.5 * torch.randn(B, d, generator=gen)
        q = q / q.pow(2).mean(-1, keepdim=True).sqrt()
        return x, q, tgt
    def run(kind, wd, lr=1e-1):
        g = torch.Generator().manual_seed(7)
        Wq = (torch.randn(d, d, generator=g) / math.sqrt(d)).requires_grad_()
        Wk = (torch.randn(d, d, generator=g) / math.sqrt(d)).requires_grad_()
        gq = torch.ones(d, requires_grad=True); gk = torch.ones(d, requires_grad=True)
        params = [Wq, Wk] + ([gq, gk] if kind == "qk-norm" else [])
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
        tau, cap = 10.0, 15.0
        for step in range(steps):
            x, qin, tgt = batch()
            q, k = qin @ Wq, x @ Wk
            if kind == "qk-norm":
                q = gq * q / q.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
                k = gk * k / k.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
            s = torch.einsum('bd,bnd->bn', q, k) / math.sqrt(d)
            raw_max = s.abs().max().item()
            if kind == "soft-cap":
                s = cap * torch.tanh(s / cap)
            loss = torch.nn.functional.cross_entropy(s, tgt)
            opt.zero_grad(); loss.backward(); opt.step()
            if kind == "qk-clip" and raw_max > tau:            # rescale both projections by sqrt(gamma)
                with torch.no_grad():
                    gamma = tau / raw_max; Wq.mul_(gamma ** 0.5); Wk.mul_(gamma ** 0.5)
        with torch.no_grad():
            x, qin, tgt = batch(); q, k = qin @ Wq, x @ Wk
            if kind == "qk-norm":
                q = gq * q / q.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
                k = gk * k / k.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
            s = torch.einsum('bd,bnd->bn', q, k) / math.sqrt(d)
            acc = (s.argmax(-1) == tgt).float().mean().item()
        return raw_max, loss.item(), acc, torch.linalg.matrix_norm(Wq, 2).item() * torch.linalg.matrix_norm(Wk, 2).item()
    for wd in (0.0, 0.1):
        for kind in ("plain", "qk-norm", "qk-clip", "soft-cap"):
            m, l, a, sn = run(kind, wd)
            print(f"B weight decay {wd}, {kind:8s}: final max |logit| {m:7.1f}, loss {l:.3f}, "
                  f"retrieval accuracy {a:.2f}, ||Wq||*||Wk|| {sn:6.1f}")


def p18_lab_mtp():
    # DeepSeek-V3-style MTP with depth 1: h'_i = M [RMSNorm(h_i); RMSNorm(Emb(t_{i+1}))], a causal
    # block over positions 1..T-1, shared head predicting t_{i+2}. Check what each prediction may see.
    rng = np.random.default_rng(1803)
    V, d, T = 50, 16, 12
    Emb = rng.normal(size=(V, d)); M = rng.normal(size=(d, 2 * d)) / 4; Head = rng.normal(size=(d, V)) / 4
    Wa = rng.normal(size=(d, d)) / 4
    rms = lambda z: z / np.sqrt((z ** 2).mean(-1, keepdims=True) + 1e-6)
    def main_model(t):                                         # causal: prefix means of embeddings
        e = Emb[t]; return np.cumsum(e, 0) / np.arange(1, len(t) + 1)[:, None]
    def causal_block(z):
        s = z @ Wa @ z.T; s = np.where(np.tril(np.ones(s.shape, bool)), s, -np.inf)
        p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); return z + p @ z
    def mtp_logits(t):
        h = main_model(t)
        hp = np.concatenate([rms(h[:-1]), rms(Emb[t[1:]])], -1) @ M.T   # positions 0..T-2 use t_{i+1}
        return causal_block(hp) @ Head                                    # predicts t_{i+2}
    t = rng.integers(0, V, size=T); base = mtp_logits(t)
    worst_future = 0.
    for i in range(T - 1):
        t2 = t.copy(); t2[i + 2:] = rng.integers(0, V, size=max(0, T - i - 2))
        worst_future = max(worst_future, np.abs(mtp_logits(t2)[i] - base[i]).max())
    t3 = t.copy(); t3[4] = (t3[4] + 1) % V                     # change t_{i+1} for i = 3
    used_next = np.abs(mtp_logits(t3)[3] - base[3]).max()
    print(f"C MTP depth 1: change from tokens after i+1 {worst_future:.1e}; change from token i+1 {used_next:.2f}; "
          f"{base.shape[0]} positions for T = {T}, of which {T - 2} have targets inside the sequence")
    assert worst_future < 1e-12 and used_next > 1e-3


def p18_lab_kv_table():
    cfg = {  # name: (layers with a growing cache, cached elements per token per such layer)
        "Llama 3 405B (GQA 8x128)": (126, 2 * 8 * 128),
        "Qwen3-235B-A22B (GQA 4x128)": (94, 2 * 4 * 128),
        "DeepSeek-V3 / Kimi K2 (MLA 512+64)": (61, 512 + 64),
        "gpt-oss-120b (18 full layers, GQA 8x64)": (18, 2 * 8 * 64),
        "Qwen3-Next-80B (12 attention layers, GQA 2x256)": (12, 2 * 2 * 256),
    }
    for name, (layers, elems) in cfg.items():
        kib = layers * elems * 2 / 1024
        print(f"D {name:48s}: {kib:7.1f} KiB per token in bf16, {kib * 131072 / 2 ** 20:6.2f} GiB at 128K tokens")


for p18_lab in (p18_lab_mla, p18_lab_logit_growth, p18_lab_mtp, p18_lab_kv_table):
    p18_lab()
```

## Interview questions with model answers

These are short answers of the length that fits a first question in an interview. The longer questions follow below.

**"Walk me through a modern decoder block."** A token state has $D$ numbers. The block normalizes it with RMSNorm, applies causal attention with rotary positions, and adds the result to the state. Then it normalizes again, applies a gated MLP, and adds again. After the last block come a final norm and the output layer. In attention, several query heads usually share one key-value head. Attention has $2D^2+2Dn_{kv}d_h$ weights and the MLP about $8D^2$. In training all positions are predicted at once. In generation, keys and values are stored.

**"Why is the update added and not used as a replacement?"** The addition gives information and gradients a direct path through all layers. For $y=x+F(x)$ the derivative contains the identity. A layer that has nothing useful to do can output almost zero.

**"Pre-norm or post-norm?"** In pre-norm the direct path contains no normalization, which makes deep models easier to train. The price is that the stream grows with depth, so late updates become relatively small. A final norm is needed before the output layer.

**"What is the difference between RMSNorm and LayerNorm?"** LayerNorm subtracts the mean and divides by the standard deviation. RMSNorm only divides by the root mean square. It is simpler and often works equally well.

**"Why is the inner width of SwiGLU often $8D/3$?"** SwiGLU has three matrices and the classical MLP has two. With inner width $4D$ the classical one has $8D^2$ weights. Setting $3DF=8D^2$ gives $F=8D/3$.

**"What is in the KV cache, and why not the queries?"** The keys and values of all earlier tokens, for each layer. A later token compares its own query with old keys and averages old values. It never uses an old query.

**"How large is the cache?"** Two times layers, tokens, key-value heads, head length and bytes per number. For 32 layers, 8 key-value heads of 128 and two bytes, one token needs 128 KiB, and 8,192 tokens need 1 GiB.

**"Why does GQA help decode more than prefill?"** Decode often waits for memory, and the cache is a large part of what it reads. GQA makes this part smaller. In prefill the computation is the limit, and the scores are still computed for all query heads.

**"Why do some models normalize queries and keys?"** The softmax loss rewards ever larger scores, and very large scores make training unstable. With normalized queries and keys the score is limited by $\sqrt{d_h}$ times the learned scales.

**"What does weight tying do?"** The embedding and the output layer use the same matrix. This saves $VD$ parameters. The matrix then receives gradients from both uses.

**"What should the first loss be?"** About $\ln V$, because the untrained model gives all tokens nearly the same probability. A much smaller value means that the model can probably see its targets.

**"Does a cached model give exactly the same output?"** Mathematically yes, if weights and positions are fixed, dropout is off and no key is removed. On a computer the values can differ by rounding.

## Hard interview questions with worked answers

Each answer gives the main idea first and then the steps that a second question would ask for. For question 16 we found a public report of a real interview, which we name there. The other questions are ours.

**Q1 (counting). "Verify that Llama 2 7B has 6.74 billion parameters. What about the 70B model?"**

*7B.* We need $L=32$, $D=4{,}096$, $n_{kv}=H=32$, $F=11{,}008$ and $V=32{,}000$. Attention has four matrices of $D^2$ weights, together 67.1 million. The MLP has $3DF=135.3$ million. The two norms add 8,192 weights. One layer has 202.4 million, and 32 layers have 6.476 billion. The embedding and the output layer have $2VD=262$ million. The final norm has 4,096. The total is 6.738 billion.

*70B.* Here $L=80$, $D=8{,}192$, $F=28{,}672$, with 64 query heads and 8 key-value heads of length 128. The query and the output matrix have $2D^2=134.2$ million weights. Key and value have $2\cdot8{,}192\cdot1{,}024=16.8$ million. The MLP has 704.6 million. One layer has 855.7 million and 80 layers have 68.45 billion. With $2VD=0.52$ billion the total is about 69.0 billion.

*A check without a calculator.* A layer without grouping has about $4D^2+8D^2=12D^2$ weights. For the 7B model $12\cdot4{,}096^2\cdot32=6.44$ billion.

**Q2 (debugging). "You load pretrained weights into your own RoPE code. All shapes match, but the model writes nonsense. What do you suspect?"**

First the order of the coordinates. RoPE rotates *pairs* of coordinates, and there are two common ways to form the pairs. The first joins neighbours: coordinates 0 and 1, 2 and 3, and so on. The second, often called rotate-half, joins coordinate $i$ with coordinate $i+d_h/2$. For $d_h=4$ the first pairs $(0,1)$ and $(2,3)$, and the second pairs $(0,2)$ and $(1,3)$. Both are valid. But weights that were trained with one order give wrong scores with the other. The repair is a fixed reordering of the rows of $W_Q$ and $W_K$ within each head.

Other candidates are a different base of the rotation, a rotation of the values, a wrong $\epsilon$ in RMSNorm, exchanged gate and value branches, and a transposed square matrix. No check of shapes finds these.

The reliable way is a comparison with a trusted implementation on the same input, layer by layer. The first layer that differs contains the mistake.

**Q3 (debugging). "To expand 8 key heads to 64, someone writes `k.repeat(1, 8, 1, 1)`. Is this right?"**

Usually not. In the common convention, query heads 0 to 7 share key-value head 0, heads 8 to 15 share head 1, and so on. The call `repeat` copies the whole list: $0,1,\ldots,7,0,1,\ldots,7$. Then query head 1 reads key-value head 1 instead of 0. The right call is `repeat_interleave(8, dim=1)`, which gives eight times 0, then eight times 1, and so on.

It is even better not to copy. Give the queries the shape $(B,8,8,S,d_h)$ and the keys $(B,8,1,S,d_h)$. The library then uses each key head for its eight query heads.

If a model is trained from the start with the wrong order, nothing goes wrong, because the model learns with this assignment. The mistake appears only when weights from another program are loaded.

**Q4 (cache and positions). "When is RoPE applied if there is a cache, and what can go wrong when a prompt is read in pieces?"**

Each key is rotated once, with the position of its own token, *before* it is stored. A new query is rotated with its own position. If counting starts at 0, this position equals the number of tokens already stored. The score depends only on the difference of the two positions, so we get the same result as in the full computation.

Two typical mistakes are to rotate stored keys again in each step, and to give every new token position 0.

A long prompt is often read in pieces, so that other users need not wait. Let $P$ tokens be stored. New token $i$ of the piece may read keys 0 to $P+i$. If one uses an ordinary square mask, the earlier pieces are forgotten or the wrong keys are read. With only one new token no mask is needed, since it may read everything. For this reason a test with single tokens does not find a wrong mask.

**Q5 (bias and initialization). "Why do many decoders have no bias vectors, and how are the weights initialized?"**

A bias adds the same vector to every token. With normalization and wide matrices this gives little extra ability. The [PaLM report](https://arxiv.org/abs/2204.02311) found that training large models was more stable without biases. It is a choice and not a law. For example, gpt-oss uses biases in attention.

The weights are usually drawn from a normal distribution with a small standard deviation. GPT-2 used 0.02. The matrices that write into the residual stream get an additional factor $1/\sqrt{2L}$. *Why this number?* There are $2L$ updates. If each has variance $u$ and they are uncorrelated, the sum has variance $2Lu$. The factor $1/\sqrt{2L}$ divides each variance by $2L$, so the sum has variance $u$, whatever the depth. For $L=32$ the factor is $1/8$.

How initialization and learning rate should change with width is the subject of μP (Chapter 12).

**Q6 (latent attention). "What is multi-head latent attention, and how does it make the cache smaller?"**

It stores one short vector $c$ per token instead of the keys and values of all heads. In DeepSeek-V2 and V3 this vector has 512 numbers. Each head has its own matrices that compute its key and its value from $c$.

These matrices need not be applied to all stored tokens in each step. In $q^\top(Wc)=(W^\top q)^\top c$ the matrix moves to the query. So each head computes one new query and compares it with the stored vectors directly.

Rotary positions would stand between $q$ and $W$ and would be different for each token. Therefore a second short key with 64 numbers carries the positions. All heads share it. The cache holds $512+64=576$ numbers per token and layer. With 128 heads of length 128, full attention would hold 32,768.

**Q7 (memory in training). "Estimate the activation memory of one layer during training."**

[Korthikanti et al. (2022)](https://arxiv.org/abs/2205.05198) count what a standard layer must keep for the backward pass, with two bytes per number. Let $s$ be the number of tokens, $b$ the batch size, $h$ the width and $a$ the number of heads. The result is about

```math
34\thinspace sbh+5\thinspace as^2b\quad\text{bytes}.
```

The first part contains the inputs of the matrices and of the norms, the intermediate results of the MLP, and dropout masks. The second part contains the tables with $s\times s$ entries for each head: scores, weights and their dropout mask.

*Numbers.* Take $s=h=4{,}096$, $b=1$ and $a=32$. The first part is $34\cdot4{,}096^2=0.57$ GB. The second is $5\cdot32\cdot4{,}096^2=2.68$ GB. For 32 layers we get about 104 GB.

*What helps?* FlashAttention never stores the $s\times s$ tables, so most of the second part disappears (Chapter 16). Checkpointing stores less and computes some results again (Chapter 40). The first part can also be split across several GPUs. The numbers 34 and 5 belong to a classical block with dropout. For another block one must count again.

**Q8 (serving). "Why do prefill and decode behave so differently?"**

Compare how often a loaded weight is used. In prefill with $S$ prompt tokens each weight is used $S$ times. In decode with $B$ sequences it is used $B$ times. One use costs 2 FLOPs, and a bf16 weight has 2 bytes. So the work per loaded byte is about $S$ FLOPs in prefill and $B$ FLOPs in decode.

A chip with $10^{15}$ FLOP/s and $2\cdot10^{12}$ byte/s can do 500 FLOPs in the time of loading one byte. A prompt of 2,048 tokens lies above this number, so the computation is the limit. A batch of 16 sequences lies far below, so memory is the limit. A model with 13.5 GB of weights then needs at least 6.7 ms per step, for one sequence or for sixteen. Therefore larger batches help at first.

The caches must be read too, one for each sequence. This part does not become cheaper with larger batches. Real systems respond with continuous batching, separate machines for the two phases, speculative decoding and quantization (Chapter 44).

**Q9 (padding). "In a batch, the shorter prompts give different answers than they do alone. What do you check?"**

*Side.* Short prompts must be padded on the left. New tokens are added at the right end, and there should be no gap between the prompt and the answer.

*Mask.* No real token may read a padding token.

*Positions.* With absolute position vectors, the first real token must get position 0. With plain RoPE a common shift of all positions of one sequence does not matter, because only differences enter the scores. If the first token has position 3 instead of 0, all differences stay the same. But a *gap* does matter. If a prompt is padded on the right and the answer continues after the padding, the distance between prompt and answer is wrong.

*Rounding.* Even a correct program can add numbers in another order for another batch size. If two tokens have almost the same logit, this can change the greedy choice, and then the texts differ from there on. So compare the logits of the first new token. A difference near the rounding error is harmless. A clear difference points to the mask or the positions.

**Q10 (parallel blocks). "GPT-J and PaLM compute attention and MLP in parallel. What does this mean?"**

The usual block first adds the attention result, and the MLP then reads the new state. The parallel block gives both the same input: $x+\mathrm{Attn}(N(x))+\mathrm{MLP}(N(x))$.

The advantage is speed. The first matrices of both parts can be joined into one large multiplication. If the layer is spread over several chips, the chips need to exchange results once instead of twice. PaLM reports about 15 percent faster training. The disadvantage is that the MLP cannot use what attention has just found in the same layer. PaLM saw a small loss in quality at 8 billion parameters and none at 62 billion.

The program checks the numbers and claims of questions 1, 2, 3, 4, 7 and 8.

```python
# Checks for the interview answers of this section.
import torch, math
torch.manual_seed(0)

# Q1: Llama 2 7B and 70B parameter counts.
def count(L, D, H, nkv, F, V):
    dh = D // H; per = 2 * D * D + 2 * D * nkv * dh + 3 * D * F + 2 * D
    return L * per + 2 * V * D + D
print(f"Q1 7B: {count(32, 4096, 32, 32, 11008, 32000):,}   70B: {count(80, 8192, 64, 8, 28672, 32000):,}   8D/3 = {8 * 4096 / 3:.0f}")

# Q2: interleaved and rotate-half RoPE agree after permuting coordinates within a head.
dh, S = 8, 5; pos = torch.arange(S, dtype=torch.float32)[:, None]; theta = 10000 ** (-torch.arange(0, dh, 2) / dh); ang = pos * theta
def rope_interleaved(x):
    x1, x2 = x[..., 0::2], x[..., 1::2]; c, s = ang.cos(), ang.sin()
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)
def rope_half(x):
    x1, x2 = x[..., :dh // 2], x[..., dh // 2:]; c, s = ang.cos(), ang.sin()
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1)
perm = torch.cat([torch.arange(0, dh, 2), torch.arange(1, dh, 2)])   # interleaved -> half layout
q, k = torch.randn(S, dh), torch.randn(S, dh)
s_int = rope_interleaved(q) @ rope_interleaved(k).T; s_half = rope_half(q[:, perm]) @ rope_half(k[:, perm]).T; s_wrong = rope_half(q) @ rope_half(k).T
print("Q2 scores, interleaved vs permuted rotate-half:", (s_int - s_half).abs().max().item(), " without the permutation:", round((s_int - s_wrong).abs().max().item(), 3))

# Q3: repeat vs repeat_interleave for GQA.
kv = torch.arange(8).view(1, 8, 1, 1).float()
print("Q3 KV head used by query heads 0..9 with repeat:", kv.repeat(1, 8, 1, 1)[0, :10, 0, 0].int().tolist(), " with repeat_interleave:", kv.repeat_interleave(8, 1)[0, :10, 0, 0].int().tolist())

# Q4: a tiny RoPE + GQA decoder: incremental decoding with a KV cache reproduces the full forward pass.
class Tiny(torch.nn.Module):
    def __init__(s, V=50, D=32, H=4, nkv=2, L=2):
        super().__init__(); s.H, s.nkv, s.dh = H, nkv, D // H; s.emb = torch.nn.Embedding(V, D)
        s.layers = torch.nn.ModuleList([torch.nn.ModuleDict(dict(q=torch.nn.Linear(D, D, bias=False), k=torch.nn.Linear(D, nkv * s.dh, bias=False),
                     v=torch.nn.Linear(D, nkv * s.dh, bias=False), o=torch.nn.Linear(D, D, bias=False), up=torch.nn.Linear(D, 2 * D, bias=False), down=torch.nn.Linear(D, D, bias=False))) for _ in range(L)])
        s.head = torch.nn.Linear(D, V, bias=False)
    def rope(s, x, start):
        T = x.shape[-2]; p = torch.arange(start, start + T, dtype=torch.float32)[:, None]; th = 10000 ** (-torch.arange(0, s.dh, 2) / s.dh); a = p * th
        x1, x2 = x[..., 0::2], x[..., 1::2]; return torch.stack([x1 * a.cos() - x2 * a.sin(), x1 * a.sin() + x2 * a.cos()], -1).flatten(-2)
    def forward(s, ids, cache=None):
        B, T = ids.shape; h = s.emb(ids); start = 0 if cache is None or cache[0] is None else cache[0][0].shape[-2]
        new = []
        for i, lyr in enumerate(s.layers):
            x = torch.nn.functional.rms_norm(h, (h.shape[-1],)) if hasattr(torch.nn.functional, 'rms_norm') else h / h.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
            q = s.rope(lyr['q'](x).view(B, T, s.H, s.dh).transpose(1, 2), start)
            k = s.rope(lyr['k'](x).view(B, T, s.nkv, s.dh).transpose(1, 2), start); v = lyr['v'](x).view(B, T, s.nkv, s.dh).transpose(1, 2)
            if cache is not None and cache[i] is not None: k = torch.cat([cache[i][0], k], 2); v = torch.cat([cache[i][1], v], 2)
            new.append((k, v)); kk, vv = k.repeat_interleave(s.H // s.nkv, 1), v.repeat_interleave(s.H // s.nkv, 1)
            Sk = kk.shape[-2]; mask = torch.ones(T, Sk, dtype=torch.bool).tril(Sk - T)   # offset causal mask
            att = torch.softmax((q @ kk.transpose(-1, -2) / math.sqrt(s.dh)).masked_fill(~mask, float('-inf')), -1)
            h = h + lyr['o']((att @ vv).transpose(1, 2).reshape(B, T, -1))
            x = h / h.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt(); a, b = lyr['up'](x).chunk(2, -1); h = h + lyr['down'](torch.nn.functional.silu(a) * b)
        return s.head(h), new
m = Tiny().eval(); ids = torch.randint(0, 50, (1, 12))
with torch.no_grad():
    full, _ = m(ids)
    logits, cache = m(ids[:, :5], [None, None])            # prefill 5 tokens
    outs = [logits]
    logits, cache = m(ids[:, 5:9], cache); outs.append(logits)   # chunked prefill of 4 tokens
    for t in range(9, 12):
        logits, cache = m(ids[:, t:t + 1], cache); outs.append(logits)   # single-token decoding
print("Q4 max |incremental - full| logits:", (torch.cat(outs, 1) - full).abs().max().item())

# Q7: Korthikanti activation estimate.
s, b, h, a = 4096, 1, 4096, 32
lin, quad = 34 * s * b * h, 5 * a * s * s * b
print(f"Q7 per layer: linear term {lin / 1e9:.2f} GB, attention term {quad / 1e9:.2f} GB, 32 layers {32 * (lin + quad) / 1e9:.0f} GB")

# Q8: memory-bound decode time lower bound for a 7B bf16 model at 2 TB/s.
print(f"Q8 weight bytes {6.74e9 * 2 / 1e9:.1f} GB, minimum step time {6.74e9 * 2 / 2e12 * 1e3:.1f} ms")
```

**Q11 (derivation). "Show on the board how MLA avoids forming the keys in decode. Then explain why RoPE is a problem."**

Write the key as $k_j=Wc_j$ for one head. The score is $q^\top k_j=q^\top Wc_j=(W^\top q)^\top c_j$. The vector $\tilde q=W^\top q$ depends only on the new token. We compute it once and take its dot product with each stored $c_j$.

For values, the head returns $\sum_jp_jW'c_j=W'\sum_jp_jc_j$. We average first and multiply once.

With RoPE the score becomes $q^\top R_{j-t}Wc_j$. We can still move the matrices to the left, $(W^\top R_{j-t}^\top q)^\top c_j$. But now the moved query depends on $j$. We would need a new one for each stored token, and the saving in computation is gone. So the content part has no rotation, and a small extra key carries the position.

**Q12 (bottlenecks). "Why does decode with MLA wait less for memory than with GQA?"**

Count the FLOPs for each stored byte. In full multi-head attention each stored number is used by one head: one multiplication and one addition for two bytes, so 1 FLOP per byte. With GQA and 8 query heads per key-value head it is used by 8 heads: 8 FLOPs per byte. In absorbed MLA all 128 heads read the same 576 numbers. This gives $2\cdot128\cdot(576+512)=278{,}528$ FLOPs for 1,152 bytes, or about 242.

So MLA loads little and computes much with it. This is good on chips that have more computing power than memory speed. But the total work for a stored token is also larger than for GQA. With 64 query heads and 8 key-value heads of length 128, GQA needs $64\cdot2\cdot(128+128)=32{,}768$ FLOPs. MLA is not free: it exchanges memory traffic for computation.

**Q13 (instability). "Late in pretraining the loss shows sudden spikes. In a few heads the largest attention score has reached several hundred. What do you do?"**

*Check the cause first.* I plot the largest score of each head, the norms of $W_Q$ and $W_K$, and the loss on one time axis. If the scores grow before each spike, they are a likely cause. If they grow after it, I look elsewhere, for example at the data or the learning rate.

*Then choose a remedy.* A lower learning rate or more weight decay for these matrices is the smallest change. QK-norm limits the score directly, but it changes the model, so old weights need further training. In MLA the keys are never formed in decode, so per-head QK-Clip fits better: it changes only the weights of the heads that exceed the limit. A soft cap protects the softmax, but the score before the cap can continue to grow.

*Then test.* I restart from a checkpoint *before* the spike, once with and once without the change, with the same data. If I only changed the run after the spike, I could not tell the effect of the remedy from a natural recovery.

**Q14 (experiment). "What does multi-token prediction add, and how would you show that it helps?"**

An extra module predicts the token after the next one. It reads the main model's state and the true next token. Its loss is added with a small weight, for example 0.3. The hope is that the main model's states then contain more about the future. The cost is one additional block during training.

For the test I train pairs of models that differ only in the module. I use at least two sizes, and several seeds at the small size. I compare the *main* model: its loss on held-out text and its results on tasks. That the module itself predicts well is not the claim. I also compare at equal training time, because the module needs time that the plain model could use for more tokens.

The use for faster decoding is a separate claim. There I measure the share of accepted proposals and the real speed.

**Q15 (history). "What has changed in the decoder block since Llama 2?"**

*Attention.* Fewer key-value heads are now common, for example 4 in Qwen3-235B. DeepSeek-V3 and Kimi K2 store a latent vector. Other models let only some layers see the whole text: gpt-oss and Gemma 3 mix in layers with a short window, and Qwen3-Next mixes in recurrent layers. DeepSeek-V4 compresses groups of tokens.

*Stability.* Normalized queries and keys are common, for example in Qwen3, OLMo 2 and Gemma 3. Kimi K2 clips the weights.

*MLP.* In many large models a mixture of experts replaces the single gated MLP (Chapter 20). The experts then hold most of the parameters.

*Training goal.* Some models add multi-token prediction.

*Between the layers.* Hyper-connections and attention residuals change the plain sum. This is the newest part, and there are few independent tests.

What stayed? Pre-norm with RMSNorm, gated MLPs and rotary positions are still found in most of these models.

**Q16 (coding, reported). "Implement causal multi-head attention. Then add a KV cache. Then change it to grouped-query attention."**

A [public question bank](https://prachub.com/interview-questions/implement-multi-head-attention-with-a-kv-cache-and-cached-grouped-query-attention) describes this task as part of an on-site interview for a machine learning engineer at Amazon, reported in January 2026. We cannot verify the report. The task is good practice in any case.

*Before writing,* state the shapes: input $(B,S,D)$, queries $(B,H,S,d_h)$, keys and values $(B,n_{kv},T,d_h)$, scores $(B,H,S,T)$. Ask whether $D$ is divisible by $H$, and check that $H$ is divisible by $n_{kv}$.

*Part 1.* Project, split into heads, compute the scores, divide by $\sqrt{d_h}$, mask, apply the softmax, average the values, join the heads, project.

*Part 2.* Join new keys and values with the stored ones. Take the number of stored tokens as the position of the first new token, and shift the mask by it. The test: a prompt and then single tokens give the same outputs as one full pass.

*Part 3.* Make only the key and value matrices smaller, and let each key-value head serve its group. The test: with $n_{kv}=H$ the result equals that of part 2 for the same weights.

*Edge cases that the interviewer may raise:* an empty cache, a prompt longer than the reserved cache, and prompts of different length. Exercise 18.30 contains a complete solution.

**Q17 (sliding window). "The cache may hold only the last 4,096 tokens. How do you build it, and must the stored keys be rotated again?"**

Use an array with 4,096 places. The token at position $t$ goes to place $t\bmod4{,}096$ and overwrites the oldest token.

The keys need no new rotation. They were rotated with their *true* position $t$, and we continue to count. The new query at position $t'$ then has the right distance $t'-t$ to each stored key.

The places are no longer in the order of the text. This does not matter for attention: it computes a sum over all stored tokens, and a sum does not depend on the order. Only while the array is still being filled must the empty places be masked. If several new tokens are added at once, each may see only its own last 4,096 tokens. So the old entries must not be overwritten before all queries of the piece have used them.

The result equals that of a model with a sliding window. It does not equal that of a model with full attention, since old tokens are forgotten. A model trained with full attention may become worse.

**Q18 (hyper-connections). "Why did DeepSeek restrict the mixing matrices of hyper-connections, and what does doubly stochastic give you?"**

Hyper-connections carry several residual streams and mix them in each layer by a matrix $H$. On the direct path these matrices are multiplied. If each increases numbers by 10 percent, 60 layers give a factor of about 304. In their 27B model the gain rose to about 3,000.

If the entries are not negative and each row sums to 1, every new stream is an average of old streams, so no value can exceed the largest old one. If each column also sums to 1, the sum over the streams is preserved. Both properties hold for products. So depth cannot cause an explosion on this path.

The matrix is produced by the Sinkhorn–Knopp method: take exponentials, then divide rows and columns by their sums in turn.

*What does it not give?* The path through the sublayers is not limited by this. And too much averaging makes the streams equal. For two streams that exchange a share $a$ in each layer, the difference is multiplied by $1-2a$ each time. With $a=0.1$ and 60 layers $0.8^{60}\approx1.5\cdot10^{-6}$ remains. With $a=0.01$ it is $0.98^{60}\approx0.30$.

**Q19 (attention residuals). "A layer could attend to the outputs of all earlier layers. What problem does this solve, and what does it cost?"**

In a plain residual stream every earlier output has weight 1. The sum grows with depth, and a layer cannot prefer one earlier output. Attention residuals give each sublayer a learned query. A softmax over the earlier outputs yields weights that sum to 1. So the input does not grow, and each layer can choose.

*Cost.* Without further measures, all earlier outputs must be stored for each token. With 100 sublayers that are 100 vectors instead of one. With groups, one stores only one sum per group. Eight groups need about ten vectors: the embedding, the sums, and the unfinished group.

*Evidence.* The authors report lower loss at several sizes and estimate that the ordinary model needs 1.25 times the computation for the same loss. I would ask for a repetition by another group and for a comparison at equal training time.

**Q20 (memory). "What is the difference between a mixture of experts, Engram and retrieval-augmented generation?"**

All three avoid using everything for each token. They differ in what is selected and how.

A *mixture of experts* selects networks. A learned router looks at the present state. The selected experts compute something.

*Engram* selects rows of a table. The address is a hash of the last two or three tokens, so it does not depend on the state. The rows are learned vectors. A gate decides how much of them is used. Reading needs almost no computation.

*RAG* selects documents outside the model. They are readable, can be replaced at any time, and can be shown as a source.

*Consequence.* For the name of a city that appears often in the training data, a table is efficient. For yesterday's price I need RAG, because a table changes only through training.

**Q21 (design). "Design the attention for a text of one million tokens."**

*Start with the problem.* Take 60 layers with 8 key-value heads of 128 and two bytes. One token needs $2\cdot60\cdot8\cdot128\cdot2=245{,}760$ bytes, that is 240 KiB. For $2^{20}$ tokens this is 240 GiB for one user.

*Reduce in two ways.* First, use one key-value head per layer. One entry then has $2\cdot128\cdot2=512$ bytes. Second, join tokens into groups. Suppose that 30 layers join 4 tokens and 30 layers join 128 tokens. The first kind stores 262,144 entries of 512 bytes, which is 128 MiB per layer and 3.75 GiB for 30 layers. The second stores 8,192 entries, 4 MiB per layer and about 0.12 GiB in total. Together this is about 3.9 GiB, or 1.6 percent of the start.

*Limit the work.* Even 262,144 entries are too many to average for each new token. So a cheap score selects about a thousand of them. This selection has its own small cache, which we did not count.

*Protect quality.* The last 128 tokens stay uncompressed. This is the plan of DeepSeek-V4 in simple form, and our numbers are only an estimate with round assumptions.

*Test it.* I would test the search for exact details, for example a number that occurs once, separately from summaries. Compression by 128 can keep the topic and lose the number. I would also place the detail at different depths and ask for several details at once.

**Q22 (reading a configuration). "Here is a configuration: 36 layers, width 4,096, 32 query heads, 8 key-value heads, inner width 12,288, vocabulary 151,936, output not tied. What can you tell me without running it?"**

*Head length:* $4{,}096/32=128$, if the file gives no other value.

*Parameters:* attention has $2\cdot4{,}096^2+2\cdot4{,}096\cdot1{,}024=41.9$ million weights, and the MLP $3\cdot4{,}096\cdot12{,}288=151.0$ million. With the norms a layer has 192.9 million, and 36 layers have 6.95 billion. The two vocabulary matrices add 1.24 billion. The total is 8.19 billion, or 16.4 GB in bf16.

*Cache:* $2\cdot36\cdot8\cdot128\cdot2=147{,}456$ bytes, or 144 KiB per token. A text of 32,768 tokens needs 4.5 GiB.

*Bottleneck:* at 2 TB per second the weights take 8.2 ms per step. The cache of one such text takes 2.4 ms more. With four such texts in the batch the caches already take longer to read than the weights. So for long texts I would work on the cache first.

*What the file does not tell:* the quality of the model, and whether the program uses the hardware well.

## Exercises

**Exercise 18.1.** For a model with 80 layers, $D=8192$, 64 query heads, 8 KV heads ($d_h=128$), compute the KV cache per token and for a 32,768-token sequence in bf16.

*Solution.* *One token.* We store keys and values (factor 2), for 80 layers, 8 key-value heads and 128 numbers per head, with 2 bytes each: $2\cdot80\cdot8\cdot128\cdot2=327{,}680$ bytes. Divided by 1,024 this is 320 KiB.

*The whole sequence.* $32{,}768\cdot320$ KiB $=10{,}485{,}760$ KiB. Dividing twice by 1,024 gives 10 GiB.

*Without sharing.* With 64 key-value heads everything is eight times larger: 80 GiB for a single sequence.

**Exercise 18.2.** Derive $F=\frac83D$ for SwiGLU to match a 4× GELU MLP, and compute $F$ for $D=5120$ rounded up to a multiple of 256.

*Solution.* *The rule.* The classical MLP has one matrix from $D$ to $4D$ and one back. Together they have $8D^2$ weights. SwiGLU has three matrices between $D$ and $F$, so $3DF$ weights. We set $3DF=8D^2$ and divide by $3D$. This gives $F=\frac83D$.

*The number.* $8\cdot5{,}120/3=13{,}653.3$. Divided by 256 this is $53.3$. We round up to 54 and get $54\cdot256=13{,}824$.

**Exercise 18.3.** Why is decode memory-bound even at batch size 64, while prefill of a 2,048-token prompt is compute-bound?

*Solution.* We count how many FLOPs the chip can do for each byte that it must load.

*Prefill.* Each weight is loaded once and used for 2,048 tokens. One use is a multiplication and an addition, so 2 FLOPs, and a bf16 weight has 2 bytes. This gives 2,048 FLOPs per byte.

*Decode with batch 64.* Each weight is used once for each sequence. This gives 64 FLOPs per byte. The cache is worse, because each sequence has its own. A cached number is used by one query head, or by 8 with GQA in groups of 8. This gives only 1 to 8 FLOPs per byte.

*The chip.* With $10^{15}$ FLOP/s and $2\cdot10^{12}$ byte/s it can do 500 FLOPs while one byte arrives. In prefill there is more work than this, so the computation is the limit. In decode there is less, and the chip waits for memory.

**Exercise 18.4.** A model's initial loss is 0.3 with a vocabulary of 50,000. What bugs would you suspect?

*Solution.* An untrained model should have a loss of about $\ln50{,}000\approx10.8$. A loss of $0.3$ means that the right token has an average probability of about $e^{-0.3}=0.74$. Without training this is only possible if the task is much too easy.

*Most likely:* the model sees the answer. Perhaps the targets are not shifted, so that each token must predict itself. This is easy for a model with tied embeddings. Perhaps the causal mask is missing. That alone rarely gives a small loss *before* training, but it makes the loss fall quickly to almost zero.

*Also possible:* the loss is averaged wrongly. If the sum over a few real tokens is divided by the number of all tokens including the padding, the result is too small. Or old weights were loaded by accident.

*Tests.* Change a later token and check that earlier logits stay the same. Print a few inputs with their targets. Count how many tokens enter the average.

**Exercise 18.5.** Show that top-$`p`$ with the rule "sort the tokens by probability, and drop a token if the tokens before it have already reached the mass $p$" keeps the smallest set with mass at least $p$.

*Solution.* Let the sorted probabilities be $p_1\ge p_2\ge\cdots$. Token $k$ is the last one that we keep.

*The kept mass is large enough.* The next token $k+1$ was dropped. By the rule, the tokens before it have reached the mass $p$. These are exactly the tokens $1$ to $k$. (If no token was dropped, the mass is 1.)

*No smaller set is enough.* Token $k$ was kept. So the tokens before it, $1$ to $k-1$, have a mass smaller than $p$. These are the $k-1$ most probable tokens. Any other set with $k-1$ tokens has at most this mass, and so it is too small as well.

*A detail about the wording.* If one drops a token only when the earlier mass *exceeds* $p$, one token too many is kept when the mass is exactly $p$. With the probabilities $0.5,0.3,0.2$ and $p=0.5$, one token is enough, but that rule would keep two.

**Exercise 18.6.** Show that any GQA layer with $g$ key–value heads of dimension $d_h$ can be written as an MLA layer with $d_c=2gd_h$ and no rotary component, ignoring RoPE.

*Solution.* The idea is simple: the latent vector can just *contain* the keys and values.

*Step 1.* For token $j$, write the keys and values of all $g$ groups one below the other. This gives a vector $c_j$ with $g d_h+g d_h=2gd_h$ numbers. Each part is a matrix times $h_j$, so $c_j=W^{DKV}h_j$, where $W^{DKV}$ consists of $W_K$ and $W_V$ on top of each other.

*Step 2.* Query head $i$ belongs to one group. Its matrix $W_i^{UK}$ must return the key of this group from $c_j$. This is a matrix with zeros and ones that copies the right $d_h$ coordinates. $W_i^{UV}$ copies the value in the same way.

*Result.* Every head sees the same keys and values as before. So scores and outputs are equal, and the cache has the same size.

*Small example.* With $g=2$ and $d_h=1$ we have $c_j=(k_1,k_2,v_1,v_2)$. A head of group 2 uses $W^{UK}=(0,1,0,0)$ and $W^{UV}=(0,0,0,1)$.

**Exercise 18.7.** With QK-Clip and $\alpha=\frac12$, a head's maximum logit in a batch is 150 and $\tau=100$. By what factors are $W_Q$ and $W_K$ multiplied, and what is the new maximum logit on the same batch?

*Solution.* *Factor for the score.* We want 100 instead of 150, so $\gamma=100/150=2/3$.

*Factor for the matrices.* A score is a product of a query and a key. With $\alpha=\frac12$ both matrices get the factor $\gamma^{1/2}=\sqrt{2/3}\approx0.816$. The score then gets $0.816\cdot0.816=2/3$.

*New maximum.* All scores of this head are multiplied by the same positive number. So the largest remains the largest, and it becomes $150\cdot2/3=100$. On another batch the maximum can still be above 100, because the rule only looked at this one.

**Exercise 18.8.** Compute the bf16 KV cache per token of a 61-layer MLA model with $d_c=512$ and $d_h^R=64$, and the GQA configuration with $d_h=128$ and the same number of layers that would match it.

*Solution.* *MLA.* One token has $512+64=576$ numbers per layer. For 61 layers and 2 bytes: $61\cdot576\cdot2=70{,}272$ bytes, or $68.6$ KiB.

*GQA.* With $g$ key-value heads one layer stores $2\cdot g\cdot128=256g$ numbers. We set $256g=576$ and get $g=2.25$.

This is not a whole number. With 2 heads the cache has $61\cdot512\cdot2$ bytes $=61$ KiB, and with 3 heads $91.5$ KiB. So this MLA model stores about as much as a model with only two or three key-value heads, although all of its 128 query heads can compute their own keys.

**Exercise 18.9.** In sequential MTP with depth $D=2$ and an input of $T$ tokens, which tokens can the depth-2 prediction at position $i$ depend on, and what does it predict?

*Solution.* We go through the modules one after the other. The main model at position $i$ has seen the tokens $t_0$ to $t_i$ and predicts $t_{i+1}$.

*Module 1* takes this state and adds the embedding of $t_{i+1}$. So it knows the tokens up to $t_{i+1}$, and it predicts $t_{i+2}$.

*Module 2* takes the state of module 1 and adds the embedding of $t_{i+2}$. Its own block looks only at positions up to $i$, and the states there know no later token than $t_{i+2}$. So it knows the tokens up to $t_{i+2}$, and it predicts $t_{i+3}$.

In training the tokens come from the text. The right answer $t_{i+3}$ is never part of the input. In generation $t_{i+1}$ and $t_{i+2}$ are not yet known, and the proposals of the model take their place.

### More practice, from easy to hard

All questions, numbers and solutions below are ours. Tables of measurements inside an exercise are invented for the exercise. The label "interview topic" marks subjects that public interview guides name, not questions reported from a particular company.

**Exercise 18.10 (easy).** A layer has $D=512$, 8 query heads and 2 key-value heads. How long is a head? How many weights does attention have? How many would it have with 8 key-value heads?

*Solution.* The head length is $512/8=64$. The query matrix has $512\cdot512=262{,}144$ weights, and so has the output matrix. The key matrix goes from 512 to $2\cdot64=128$ numbers, so it has $512\cdot128=65{,}536$ weights. The value matrix has the same number.

Together: $2\cdot262{,}144+2\cdot65{,}536=655{,}360$. With 8 key-value heads all four matrices are square, and we get $4\cdot262{,}144=1{,}048{,}576$.

**Exercise 18.11 (easy).** Apply RMSNorm without scale and with $\epsilon=0$ to $(6,8)$ and to $(0,0,0,10)$. What is the largest value that one coordinate can have after RMSNorm with $D$ coordinates?

*Solution.* For $(6,8)$ the mean of the squares is $(36+64)/2=50$. The root is 7.071, and the result is $(0.849,1.131)$. This is the same as for $(3,4)$ in the text, because only the length changed.

For $(0,0,0,10)$ the mean is $100/4=25$ and the root is 5. The result is $(0,0,0,2)$.

In general the squares after RMSNorm sum to $D$. One coordinate can take the whole sum, so the largest possible value is $\sqrt D$. For $D=4$ this is 2, as in the example.

**Exercise 18.12 (easy, interview topic).** A prompt has 1,000 tokens and the model generates 200. How many token positions are processed without a cache, and how many with one?

*Solution.* The model runs 200 times. The first run reads the prompt, and each later run reads one token more. The last generated token is never read.

*Without a cache:* the runs read $1{,}000,\ 1{,}001,\ldots,1{,}199$ tokens. That is $200\cdot1{,}000+(0+1+\cdots+199)=200{,}000+19{,}900=219{,}900$.

*With a cache:* $1{,}000+199=1{,}199$. This is about 183 times less.

**Exercise 18.13 (easy, interview topic).** A new model with $V=32{,}000$ starts training. What first loss do you expect? What would you think of a first loss of 25?

*Solution.* We expect $\ln32{,}000\approx10.37$.

A loss of 25 is much worse than guessing evenly. The model is very sure and wrong: the average log-probability of the right token is $-25$. This happens when the logits are large at the start. Possible causes are a missing final norm, or an embedding with standard deviation 1 that is also used as the output layer without a rescaling. Print the size of the logits first.

**Exercise 18.14 (easy).** A layer has 24 query heads and 6 key-value heads. Which key-value head does query head 13 read? Which one would it read if somebody used `repeat` instead of `repeat_interleave`?

*Solution.* Each group has $24/6=4$ query heads. Rounding down $13/4=3.25$ gives head 3. We can check it: group 3 contains the query heads 12, 13, 14 and 15.

With `repeat` the list $0,1,2,3,4,5$ is repeated. At place 13 we find $13-2\cdot6=1$. So it would read head 1.

**Exercise 18.15 (medium, interview topic).** A model with 36 layers and 8 key-value heads of length 128 stores its cache in bf16. After loading the weights, 60 GiB are free. How many conversations with 8,192 tokens fit? How many with 2 key-value heads? Is this the number of users you can serve?

*Solution.* One token needs $2\cdot36\cdot8\cdot128\cdot2=147{,}456$ bytes, or 144 KiB. A conversation needs $8{,}192\cdot144$ KiB, which is 1.125 GiB. So $60/1.125=53.3$, and 53 conversations fit.

With 2 key-value heads one conversation needs a quarter, 0.281 GiB, and 213 fit.

It is not yet the number of users. The program needs some memory for intermediate results. All caches in a batch must be read in each step, so the speed for each user falls. On the other hand, not every conversation has the full length. A good system therefore gives memory in small pieces as the text grows (Chapter 44).

**Exercise 18.16 (medium).** The embedding has variance 1 per coordinate. Each of 48 updates has variance 0.25, and all are uncorrelated. How large is a typical coordinate at the end? How large is the last update compared with the stream that it is added to?

*Solution.* The variances add: $1+48\cdot0.25=13$. The typical size is $\sqrt{13}\approx3.61$.

Before the last update the variance is $1+47\cdot0.25=12.75$, so the stream has size 3.57. The update has size $\sqrt{0.25}=0.5$. The ratio is $0.5/3.57=0.14$. For the first update the ratio was $0.5/1=0.5$.

If the updates were correlated, the calculation would be wrong. In the extreme case of equal updates, the sizes add and not the variances.

**Exercise 18.17 (medium).** Compute the gradient $\bar x$ of RMSNorm for $x=(3,4)$, $\epsilon=0$, scale 1 and $g=(1,0)$. Check that it stands at a right angle to $x$, and explain why it must.

*Solution.* We use $\bar x=\frac gr-\frac{x\thinspace(x^\top g)}{Dr^3}$.

*Step 1.* $r=\sqrt{12.5}=3.5355$ and $r^3=44.194$.

*Step 2.* $g/r=(0.2828,0)$.

*Step 3.* $x^\top g=3$, so the second term is $(9,12)/(2\cdot44.194)=(0.1018,0.1358)$.

*Step 4.* $\bar x=(0.1810,-0.1358)$.

*Check.* $3\cdot0.1810-4\cdot0.1358=0.543-0.543=0$.

*Why?* For $\epsilon=0$ the output does not change when $x$ becomes longer. So the loss does not change in the direction of $x$ either, and the gradient has no part in this direction.

**Exercise 18.18 (medium).** A tied model has three tokens. For one position $p=(0.5,0.25,0.25)$, the target is token 2 (counted from 0), and $h=(2,1)$. The input was token 0, and the gradient for its input vector is $(0.1,0.3)$. Compute the whole gradient of $E$.

*Solution.* *Output use.* $p-e_t=(0.5,0.25,-0.75)$. Each entry times $h$ gives the rows $(1,0.5)$, $(0.5,0.25)$ and $(-1.5,-0.75)$.

*Input use.* Only row 0 gets $(0.1,0.3)$.

*Sum.* The rows are $(1.1,0.8)$, $(0.5,0.25)$ and $(-1.5,-0.75)$.

Token 1 was neither input nor target, and still its row changes: the model gave it too much probability.

**Exercise 18.19 (medium).** Compute the loss in pieces for the logits $(0,1)$ and then $(4,2)$. The target has logit 1. Here the second piece has the larger maximum.

*Solution.* *First piece:* $m=1$ and $s=e^{-1}+1=1.3679$.

*New maximum:* $m'=4$. We rescale the old sum: $1.3679\cdot e^{1-4}=0.0681$.

*Second piece:* add $1+e^{-2}=1.1353$. Now $s=1.2034$.

*Loss:* $4+\ln1.2034-1=4+0.1852-1=3.1852$.

*Check in one step:* $e^0+e^1+e^4+e^2=1+2.718+54.598+7.389=65.705$, and $\ln65.705=4.1852$.

**Exercise 18.20 (medium, interview topic).** Four tokens have the probabilities 0.4, 0.3, 0.2 and 0.1. Which tokens does top-$`p`$ keep for $p=0.7$ and for $p=0.71$? Why should a test program not use $p=0.7$?

*Solution.* The masses before the tokens are 0, 0.4, 0.7 and 0.9. A token is dropped if this mass is at least $p$.

For $p=0.7$ the first two tokens remain, and their sum is exactly 0.7. For $p=0.71$ the third token is needed too, so three remain.

On a computer $0.4+0.3$ is not exactly 0.7. It may be a little smaller or larger, and then the third token is kept or dropped by chance. A test should use values away from such a border, or numbers like 0.5 and 0.25, which binary numbers represent exactly.

**Exercise 18.21 (medium, interview topic).** Llama 2 7B is changed from 32 to 8 key-value heads. By how many percent do the weights of a block fall, and by how many percent does the cache fall?

*Solution.* *Weights.* Query and output matrix remain, with $2\cdot4{,}096^2=33.55$ million. Key and value have $2\cdot4{,}096\cdot1{,}024=8.39$ million instead of 33.55 million. The block loses 25.17 million of 202.38 million weights, or 12.4 percent.

*Cache.* It is proportional to the number of key-value heads, so it falls by 75 percent.

This is the reason why GQA is mainly a method for inference. If the saved weights are used for a wider MLP, the number of parameters stays the same and only the cache falls.

**Exercise 18.22 (medium, interview topic).** Your cached model passes the test with single tokens. If you append four tokens at once, the outputs are wrong. In a model with one layer the *last* of the four tokens is right and the other three are wrong. In a model with several layers all four are wrong. What is the mistake?

*Solution.* Look at who may see what. The last new token may read everything, so it is right even if there is *no* mask. The other three should not see the tokens after them. So the mask among the new tokens is missing.

With one new token the mistake cannot appear, because there is no later token.

*Why are all four wrong with several layers?* In the first layer the states of the first three tokens are wrong. In the second layer the last token reads their keys and values and becomes wrong too.

If the mask existed but had no offset, new token 0 would see only the key at position 0, and the last token would see only the keys 0 to 3. Then the last token would be wrong even with one layer.

**Exercise 18.23 (hard).** An MLA head has content query $(2,1)$ and content key $(1,3)$. The rotary part has $d^R_h=2$ and turns by 90 degrees per position. The unrotated rotary query is $(0,1)$ at position 2, and the unrotated rotary key is $(1,0)$ at position 1. Compute the complete score. Check the rotary part through the difference of the positions.

*Solution.* *Content:* $2\cdot1+1\cdot3=5$.

*Rotary.* A turn by 90 degrees sends $(a,b)$ to $(-b,a)$. The query turns twice: $(0,1)\to(-1,0)\to(0,-1)$. The key turns once: $(1,0)\to(0,1)$. The dot product is $-1$.

*Together:* $d_h=2$ and $d^R_h=2$, so we divide by $\sqrt4=2$. The score is $(5-1)/2=2$.

*Check.* The difference is $j-t=1-2=-1$. Turn the key back by 90 degrees: $(1,0)\to(0,-1)$. With the unrotated query $(0,1)$ the dot product is $-1$. This agrees.

**Exercise 18.24 (hard).** In an attention row with 1,024 keys, one key is right. All 1,023 others have the same score, and the right one is larger by $g$. The loss is $-\ln$ of the weight on the right key. Which $g$ gives the loss 0.01? Can a head with QK-norm and scales 1 reach it for $d_h=128$? And for $d_h=32$?

*Solution.* *Weight.* We divide by $e^g$: the weight is $1/(1+1{,}023e^{-g})$. The loss is $\ln(1+1{,}023e^{-g})$.

*Solving.* From $1+1{,}023e^{-g}=e^{0.01}=1.01005$ we get $e^{-g}=0.01005/1{,}023=9.82\cdot10^{-6}$. So $g=11.53$.

*Limit.* The score of each key lies between $-\sqrt{d_h}$ and $\sqrt{d_h}$. The gap is at most $2\sqrt{d_h}$. For $d_h=128$ this is 22.6, so 11.53 is allowed. For $d_h=32$ it is 11.31, which is too small.

So a head that is too short with fixed scales cannot attend sharply in a long row. The learned scales solve this. They must grow a little above 1, and we can watch them.

**Exercise 18.25 (hard, interview topic).** Two MTP modules propose tokens. The first proposal is accepted with probability 0.85. If it was accepted, the second is accepted with probability 0.7. Each module costs 10 percent of a main step. Compare the speed with no, one and two modules.

*Solution.* A main step always yields one token.

*One module:* $1+0.85=1.85$ tokens at the cost 1.1. The speed is $1.85/1.1=1.68$.

*Two modules:* the second proposal counts only if both are accepted, with probability $0.85\cdot0.7=0.595$. We get $1+0.85+0.595=2.445$ tokens at the cost 1.2. The speed is 2.04.

*Assumption.* The main model checks two or three tokens in about the same time as one. This holds while decode waits for memory. With a large batch the extra computation matters, and the gain becomes smaller.

**Exercise 18.26 (hard).** Two streams are mixed in each layer by a matrix with the rows $(1-a,a)$ and $(a,1-a)$, with $0\le a\le\frac12$. What happens to the sum and to the difference of the streams after $L$ layers? Compute the remaining difference for $L=60$ with $a=0.01$ and $a=0.1$.

*Solution.* Let the streams be $x$ and $y$. After one layer they are $(1-a)x+ay$ and $ax+(1-a)y$.

*Sum:* $(1-a+a)x+(a+1-a)y=x+y$. It never changes.

*Difference:* $(1-a-a)x-(1-a-a)y=(1-2a)(x-y)$. After $L$ layers it is $(1-2a)^L(x-y)$.

For $a=0.01$ we get $0.98^{60}=0.298$. For $a=0.1$ we get $0.8^{60}=1.5\cdot10^{-6}$. In the second case the two streams on the direct path are practically equal. So the restriction prevents growth but does not guarantee that the streams stay different. The updates of the sublayers can make them different again.

**Exercise 18.27 (hard, interview topic).** A model with 13.5 GB of weights runs on a chip with 2 TB/s and $10^{15}$ FLOP/s. Each sequence has a cache of 1 GB. Ignore the work of attention, and count 2 FLOPs per weight of two bytes and sequence. How long does a decode step take for batches of 1, 16 and 64, if loading and computing overlap? How many tokens per second does the chip give in total?

*Solution.* *Loading:* $(13.5+B)/2{,}000$ seconds, with $B$ GB of caches. *Computing:* $13.5\cdot10^9\cdot B/10^{15}$ seconds, or $0.0135B$ ms. The longer one decides.

| Batch | Loading | Computing | Tokens per second in total |
|---:|---:|---:|---:|
| 1 | 7.25 ms | 0.014 ms | 138 |
| 16 | 14.75 ms | 0.22 ms | 1,085 |
| 64 | 38.75 ms | 0.86 ms | 1,652 |

Loading decides in all three cases. The total grows with the batch, but more and more slowly. For very large batches almost all loading is cache, and the limit is one sequence per GB: 2,000 tokens per second. Only a smaller cache can raise this limit. Each single user, however, waits longer: 39 ms per token instead of 7.

**Exercise 18.28 (hard, coding).** Write the Sinkhorn–Knopp method. Check the example of the text. Then multiply 60 matrices near the identity, once without restriction and once after Sinkhorn–Knopp, and compare the gains.

*Solution.* The function takes exponentials and then divides rows and columns in turn. Subtracting the largest number first avoids an overflow, and it does not change the result, because it multiplies all entries by the same factor.

```python
# Sinkhorn-Knopp and the gain of the direct path through many layers.
import numpy as np

def sinkhorn(raw, rounds=20):
    M = np.exp(raw - raw.max())                    # all entries positive
    for _ in range(rounds):
        M = M / M.sum(1, keepdims=True)            # rows sum to 1
        M = M / M.sum(0, keepdims=True)            # columns sum to 1
    return M

gain = lambda M: np.abs(M).sum(1).max()            # largest absolute row sum
two = sinkhorn(np.log(np.array([[1., 3.], [1., 1.]])), 200)
assert np.allclose(two, [[.3660, .6340], [.6340, .3660]], atol=1e-4)

rng = np.random.default_rng(0)
free, constrained = np.eye(4), np.eye(4)
for layer in range(60):
    noise = rng.normal(0, .1, (4, 4))
    free = (np.eye(4) + noise) @ free              # near the identity, but not restricted
    constrained = sinkhorn(4 * np.eye(4) + noise) @ constrained
print("gain after 60 layers: free", round(gain(free), 1), " doubly stochastic", round(gain(constrained), 4))
print("spread between streams of the constrained path:", round(np.ptp(constrained, axis=0).max(), 3))
assert gain(free) > 3 and abs(gain(constrained) - 1) < 1e-2
x = rng.normal(size=(4, 8))
assert np.allclose((constrained @ x).sum(0), x.sum(0), atol=1e-2)   # the total is preserved
```

In our run the gain of the free product is about 14, and that of the restricted product is 1.00. The last line of output also shows the averaging: the rows of the restricted product differ by only about 0.01. The four streams on the direct path have become almost equal. The raw diagonal was 4, so each layer mixes about 5 percent from the other streams.

**Exercise 18.29 (hard, coding).** Implement attention residuals. Check the example of the text. Then build the version with groups and count how many vectors per token are stored for 12 sublayers.

*Solution.* The function `attn_res` stacks the earlier outputs, normalizes them for the scores, and returns the weighted average. In the class, `finished` holds the embedding and the sums of complete groups, and `partial` holds the sum of the present group.

```python
# Attention residuals: weighted average over earlier outputs, and the block form.
import torch

def rms(v, eps=1e-6):
    return v / (v.pow(2).mean(-1, keepdim=True) + eps).sqrt()

def attn_res(outputs, w):                           # outputs: list of (B, S, D); w: (D,)
    V = torch.stack(outputs, 0)                      # (sources, B, S, D)
    alpha = (rms(V) @ w).softmax(0)                  # weights over the sources, for each token
    return (alpha[..., None] * V).sum(0), alpha

v = [torch.tensor([[[2., 0.]]]), torch.tensor([[[0., 1.]]]), torch.tensor([[[4., 0.]]])]
h, a = attn_res(v, torch.zeros(2))
assert torch.allclose(h, torch.tensor([2., 1 / 3]))  # zero query: plain average
h, a = attn_res(v, torch.tensor([0.4901, 0.]))
assert torch.allclose(a.flatten(), torch.tensor([.4, .2, .4]), atol=1e-3)
assert torch.allclose(h, torch.tensor([2.4, .2]), atol=2e-3)

class DepthNet(torch.nn.Module):
    def __init__(self, D=16, L=12, group=4):
        super().__init__()
        self.f = torch.nn.ModuleList(torch.nn.Sequential(torch.nn.Linear(D, D), torch.nn.Tanh()) for _ in range(L))
        self.w = torch.nn.Parameter(torch.zeros(L + 1, D)); self.group = group
    def forward(self, x):
        finished, partial, stored = [x], None, 1
        for l, f in enumerate(self.f):
            h, _ = attn_res(finished + ([partial] if partial is not None else []), self.w[l])
            out = f(rms(h)); partial = out if partial is None else partial + out
            if (l + 1) % self.group == 0:
                finished.append(partial); partial = None
            stored = max(stored, len(finished) + (partial is not None))
        h, _ = attn_res(finished + ([partial] if partial is not None else []), self.w[-1])
        return h, stored
torch.manual_seed(0)
for group in (1, 4):
    net = DepthNet(group=group); y, stored = net(torch.randn(2, 5, 16)); y.pow(2).mean().backward()
    assert net.w.grad.abs().sum(1)[1:].min() > 0     # every later query learns
    print("group size", group, "-> at most", stored, "stored vectors per token")
    assert stored == {1: 13, 4: 4}[group]
```

With groups of size 1 we store the embedding and 12 outputs, together 13 vectors. With groups of 4 we store the embedding and 3 sums, together 4. The test also checks that every query receives a gradient. The query of the very first sublayer is an exception: it has only one vector to choose from, so its weight is always 1.

**Exercise 18.30 (hard, coding, interview topic).** Write causal attention with a cache and shared key-value heads for a batch in which the prompts have different lengths. Show that each sequence gives the same outputs as it does alone. Test both ways of counting positions: from the first real token, and simply by column.

*Solution.* Short sequences are padded on the left. The cache stores a third thing besides keys and values: which places contain real tokens. A query may read a key if the key is not in its future *and* belongs to a real token.

```python
# Attention from scratch, then a cache, then shared KV heads, for prompts of different length.
import math, torch

def rotate(x, pos):                                  # x: (B, heads, S, dh); pos: (B, S), one row per sequence
    half = x.shape[-1] // 2
    ang = pos[:, None, :, None] * 10000. ** (-torch.arange(half, dtype=x.dtype) / half)
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * ang.cos() - b * ang.sin(), a * ang.sin() + b * ang.cos()], -1)

class CachedGQA(torch.nn.Module):
    def __init__(self, D, H, n_kv):
        super().__init__()
        if D % H or H % n_kv: raise ValueError("need H | D and n_kv | H")
        self.H, self.n_kv, self.dh = H, n_kv, D // H
        self.q = torch.nn.Linear(D, D, bias=False); self.o = torch.nn.Linear(D, D, bias=False)
        self.k = torch.nn.Linear(D, n_kv * self.dh, bias=False); self.v = torch.nn.Linear(D, n_kv * self.dh, bias=False)
    def forward(self, x, valid, pos, cache=None):    # x: (B, S, D); valid: (B, S), False for padding
        B, S, _ = x.shape
        q = rotate(self.q(x).view(B, S, self.H, self.dh).transpose(1, 2), pos)
        k = rotate(self.k(x).view(B, S, self.n_kv, self.dh).transpose(1, 2), pos)
        v = self.v(x).view(B, S, self.n_kv, self.dh).transpose(1, 2)
        if cache is not None:
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
            valid = torch.cat([cache[2], valid], 1)
        cache, T, G = (k, v, valid), k.shape[2], self.H // self.n_kv
        q = q.view(B, self.n_kv, G, S, self.dh)      # group the queries; share k and v without a copy
        score = q @ k[:, :, None].transpose(-1, -2) / math.sqrt(self.dh)
        causal = torch.ones(S, T, dtype=torch.bool).tril(T - S)
        allowed = causal[None] & valid[:, None, :]    # (B, S, T)
        score = score.masked_fill(~allowed[:, None, None], -1e9)   # finite: a padding row stays free of NaN
        out = (score.softmax(-1) @ v[:, :, None]).reshape(B, self.H, S, self.dh)
        return self.o(out.transpose(1, 2).reshape(B, S, -1)), cache

torch.manual_seed(0)
yes = lambda n: torch.ones(1, n, dtype=torch.bool)
for n_kv in (8, 2, 1):                               # MHA, GQA, MQA
    layer = CachedGQA(32, 8, n_kv).double()
    a, b = torch.randn(1, 9, 32).double(), torch.randn(1, 6, 32).double()   # total lengths 9 and 6
    ya, _ = layer(a, yes(9), torch.arange(9)[None]); yb, _ = layer(b, yes(6), torch.arange(6)[None])
    x = torch.cat([a, torch.cat([torch.zeros(1, 3, 32).double(), b], 1)])    # pad the short one on the left
    ok = torch.ones(2, 9, dtype=torch.bool); ok[1, :3] = False
    own = (ok.cumsum(1) - 1).clamp(min=0)                                    # first real token has position 0
    columns = torch.arange(9).expand(2, 9)                                   # simply the column number
    for pos in (own, columns):
        y, cache = layer(x[:, :5], ok[:, :5], pos[:, :5]); parts = [y]       # prefill with 5 columns
        for t in range(5, 9):
            y, cache = layer(x[:, t:t + 1], ok[:, t:t + 1], pos[:, t:t + 1], cache); parts.append(y)
        y = torch.cat(parts, 1)
        assert torch.allclose(y[:1], ya, atol=1e-10) and torch.allclose(y[1:, 3:], yb, atol=1e-10)
    print("KV heads", n_kv, "cache numbers per token:", 2 * cache[0][0, :, 0].numel())
```

Both ways of counting give the same outputs. With RoPE only the differences of positions matter, and padding on the left shifts all real tokens of a sequence by the same amount. With learned position vectors the second way would be wrong. One more detail: a padding token has no key that it may read. With minus infinity its softmax would be $0/0$. The large negative number avoids this, and nobody reads its output.

**Exercise 18.31 (hard, coding).** Build a small hashed table for pairs of tokens, with 8 tables of about 1,000 rows. Insert 5,000 pairs. How many rows are used by more than one pair? How many pairs have the same address in all 8 tables?

*Solution.* On average each row is used by about 5 pairs, so almost every row is shared. But two pairs must share all 8 rows to be indistinguishable.

```python
# A hashed n-gram memory: how often do two different n-grams share rows?
import numpy as np
rng = np.random.default_rng(1)
heads, pairs = 8, rng.integers(0, 30000, (5000, 2))
pairs = np.unique(pairs, axis=0)                    # different 2-grams
primes = np.array([1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049])
mult = rng.integers(1, 2**31, (heads, 2)) | 1       # odd multipliers, one pair for each table

def rows(grams):                                    # (n, 2) token pairs -> (n, heads) row numbers
    h = np.zeros((len(grams), heads), dtype=np.uint64)
    for i in range(2):
        h ^= grams[:, i, None].astype(np.uint64) * mult[None, :, i].astype(np.uint64)
    return (h % primes.astype(np.uint64)).astype(int)

r = rows(pairs); n = len(pairs)
single = np.mean([np.sum(np.bincount(r[:, k], minlength=primes[k]) > 1) / primes[k] for k in range(heads)])
full = n - len(np.unique(r, axis=0))
print(n, "n-grams; share of rows used by more than one:", round(single, 3), "; repeated full addresses:", full)
assert single > .9 and full == 0
table = [rng.normal(size=(p, 4)) for p in primes]
e = np.concatenate([table[k][r[:, k]] for k in range(heads)], 1)
assert e.shape == (n, 32) and len(np.unique(e, axis=0)) == n
```

About 96 percent of the rows are used by more than one pair, and no two pairs have the same full address. This agrees with the estimate. There are about $5{,}000^2/2=12.5$ million pairs of pairs, and each has a chance of about $10^{-24}$. Shared rows still have a cost: training on one pair also changes parts of the vectors of others.

**Exercise 18.32 (hard, research).** A paper reports that a new residual connection lowers the loss from 1.714 to 1.692 at the largest of five sizes. Plan a small study that could show that the method does *not* help in your setting.

*Solution.* *Claim.* State it precisely: "At equal training time, the new connection lowers the loss on held-out text."

*Baselines.* Use the ordinary residual model with its own tuned learning rate and warm-up. Without this, the new method may win only because the shared settings suit it. Add a second baseline that is cheaper than the new method, for example a pre-norm model with an additional norm on each branch. If this gives the same gain, the attention over depth is not the reason.

*Sizes and seeds.* Take three sizes. At the smallest use five seeds, so that you know the random variation. A difference of 0.022 means little if two seeds differ by 0.02.

*Ablations.* Replace the learned weights by equal weights. If the loss stays the same, the choice among the layers does not matter, only the averaging. Also vary the size of the groups.

*Costs.* Report parameters, FLOPs, memory and measured time per step.

*What would count against the method?* The gain disappears at equal time, or it is smaller than the variation between seeds, or it shrinks as the models grow. Write these rules down before the runs. A small study cannot disprove the paper at its own scale. It can only say whether the gain exists in your setting.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
# The small hand calculations of this chapter.
import numpy as np
near = lambda x, y, tol=6e-4: np.allclose(x, y, atol=tol, rtol=0)
silu = lambda z: z / (1 + np.exp(-z)); sig = lambda z: 1 / (1 + np.exp(-z)); lse = lambda z: np.log(np.sum(np.exp(z)))

# The block: growth of the stream, RMSNorm, LayerNorm, SwiGLU, inner width.
assert near(np.sqrt(65), 8.1, .05) and near(1 / 8.0623, .124)
v = np.array([3., 4.]); r = np.sqrt((v ** 2).mean())
assert near(r, 3.536) and near(v / r, [.849, 1.131]) and near((v - v.mean()) / v.std(), [-1, 1])
x = np.array([1., 2.]); g, u = np.array([[1, 0], [0, -.5]]) @ x, np.array([[0, 1], [1, 1]]) @ x
h = silu(g) * u; assert near(silu(g), [.731, -.269]) and near(h, [1.462, -.807]) and near(np.array([[1, 0], [1, 1]]) @ h, [1.462, .655])
up256 = lambda f: int(np.ceil(f / 256) * 256); assert up256(8 * 4096 / 3) == 11008 and up256(8 * 5120 / 3) == 13824

# Cache, prefill and decode, logits.
cache = lambda L, kv, dh=128: 2 * L * kv * dh * 2
assert cache(32, 32) == 512 * 1024 and cache(32, 32) * 4096 == 2 * 2 ** 30 and cache(32, 32) * 4096 * 32 == 64 * 2 ** 30
assert cache(32, 8) * 4096 == 512 * 2 ** 20 and cache(32, 8) * 8192 == 2 ** 30
assert near(13.5e9 / 2e12 * 1e3, 6.75, .01) and near(13.5e9 / 1e15 * 1e3, .0135)
assert near(16 * 1024 * 128000 * 4 / 2 ** 30, 7.8, .05) and near([np.log(128000), np.log(50257), np.log(32000), np.log(50000)], [11.76, 10.82, 10.37, 10.82], .006)

# Parameters.
def count(L, D, kv, F, V, dh=128, tied=False):
    return L * (2 * D * D + 2 * D * kv * dh + 3 * D * F + 2 * D) + (1 if tied else 2) * V * D + D
assert count(32, 4096, 32, 11008, 32000) == 6738415616 and near(count(32, 4096, 32, 11008, 32000, tied=True) / 1e9, 6.61, .005)
assert near(count(80, 8192, 8, 28672, 32000) / 1e9, 69.0, .05) and near(12 * 4096 ** 2 * 32 / 1e9, 6.44, .005)
assert near(count(36, 4096, 8, 12288, 151936) / 1e9, 8.19, .005) and cache(36, 8) == 144 * 1024 and cache(36, 8) * 32768 == 4.5 * 2 ** 30
assert near([8.19 * 2 / 2, 4.5 * 2 ** 30 / 2e12 * 1e3], [8.2, 2.4], .02)

# Gradients.
assert near(np.exp(10 * np.log(4)) / 1e6, 1.05, .01) and near(25 / 13, 1.92, .004)
s1 = sig(1.); slope = s1 + s1 * (1 - s1); assert near([slope, s1, slope + s1], [.928, .731, 1.659]) and near([1.001 ** 2 * sig(1.001), s1], [.73272, .73106], 1e-5)
assert near(np.outer(np.array([.2, .3, .5]) - [0, 1, 0], [1, -2]), [[.2, -.4], [-.7, 1.4], [.5, -1]])
assert near([np.exp(-2) + 1, np.exp(-1) + np.exp(-3), lse([1, 3, 2, 0]), lse([1, 3, 2, 0]) - 2], [1.135, .418, 3.440, 1.440])
assert 3 * 2 * (2 * 2 * 5 * 4) * 2 == 960

# Latent attention.
W = np.array([[1, 0], [1, 1]]); c, q = np.array([1, 2]), np.array([2, 1]); k = W @ c
assert q @ k == 5 and (W.T @ q) @ c == 5 and q @ np.array([-k[1], k[0]]) == -5
assert 576 / 256 == 2.25 and 2 * 128 * (576 + 512) == 278528 and near(278528 / 1152, 242, .5) and near(32768 / 576, 57, .2) and 64 * 2 * 256 == 32768

# Large scores and their limits; multi-token prediction.
assert near(np.log1p(np.exp(-np.array([2, 4, 6.]))), [.127, .018, .0025]) and near(np.sqrt(128), 11.3, .05)
assert near([50 * np.tanh(.8), 50 * np.tanh(10)], [33.2, 50], .01) and near(np.sqrt(.4), .632) and near(lse([1, 1]), 1.693)
assert np.spacing(np.float32(600)) * 2 ** 16 == 4 and np.spacing(np.float32(1500)) * 2 ** 16 == 8

# Hyper-connections, attention residuals, Engram, long texts.
assert near(1.1 ** 60, 304, .6) and near([.98 ** 60, .8 ** 60 * 1e6], [.298, 1.5], .04)
M = np.array([[1., 3], [1, 1]]); R = M / M.sum(1, keepdims=True); C = R / R.sum(0)
assert near(R.sum(0), [.75, 1.25]) and near(C, [[.333, .6], [.667, .4]]) and near(C.sum(1), [.933, 1.067])
V = np.array([[2., 0], [0, 1], [4, 0]]); s = V / np.sqrt((V ** 2).mean(1, keepdims=True)) @ [.4901, 0]; a = np.exp(s) / np.exp(s).sum()
assert near(s, [.693, 0, .693]) and near(a, [.4, .2, .4]) and near(a @ V, [2.4, .2])
assert near(1000. ** -8 * 1e24, 1) and 2 ** 20 // 4 == 262144 and 2 ** 20 // 128 == 8192
long = 60 * 8 * 512 * 2 ** 20 / 2 ** 30; short = (30 * 262144 + 30 * 8192) * 512 / 2 ** 30
assert long == 240 and near([short, short / long * 100], [3.87, 1.6], .02)

# Cache of real models, in KiB per token.
assert [L * n * 2 / 1024 for L, n in ((126, 2048), (94, 1024), (18, 1024), (12, 1024))] == [504, 188, 36, 24] and near(61 * 576 * 2 / 1024, 68.6, .03)

# Question 7 and the exercises.
assert near([34 * 4096 ** 2 / 1e9, 5 * 32 * 4096 ** 2 / 1e9, 32 * (34 + 160) * 4096 ** 2 / 1e9], [.57, 2.68, 104], .2)
assert cache(80, 8) == 320 * 1024 and cache(80, 8) * 32768 == 10 * 2 ** 30 and near(np.sqrt(2 / 3), .816)
assert 2 * 512 * 512 + 2 * 512 * 128 == 655360 and sum(range(1000, 1200)) == 219900 and near(219900 / 1199, 183, .5)
assert int(60 / (cache(36, 8) * 8192 / 2 ** 30)) == 53 and int(60 / (cache(36, 2) * 8192 / 2 ** 30)) == 213
assert near([np.sqrt(13), np.sqrt(12.75), .5 / np.sqrt(12.75)], [3.61, 3.57, .14], .005)
gr = np.array([1., 0]); assert near(gr / r - v * (v @ gr) / (2 * r ** 3), [.1810, -.1358], 1e-4)
assert near(lse([0, 1, 4, 2]) - 1, 3.1852) and near(1.3679 * np.exp(-3), .0681)
assert near([25.17 / 202.38 * 100, -np.log((np.exp(.01) - 1) / 1023), 2 * np.sqrt(128), 2 * np.sqrt(32)], [12.4, 11.53, 22.6, 11.31], .05)
assert near([1.85 / 1.1, 2.445 / 1.2], [1.68, 2.04], .005)
B = np.array([1, 16, 64]); load, comp = (13.5 + B) / 2, .0135 * B
assert near(load, [7.25, 14.75, 38.75]) and near(comp, [.014, .22, .86], .005) and near(B / load * 1e3, [138, 1085, 1652], .5)
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### Residual dimensions in a decoder

**Fundamentals.** A batch contains 2 sequences of 5 tokens, and each token state has 4 features. What shape must the decoder branch return for a plain elementwise residual addition?

**Follow-up.** An MLP branch uses two bias-free matrices, one from width 4 to width 12 and one back to width 4. Count its weight parameters and explain the purpose of the second projection.

### Worked solutions

**Fundamentals.** The shape is $(2,5,4)$: 2 sequences, 5 tokens, 4 features. The branch result is added to the input number by number, so both must have the same shape. Inside the branch other shapes are allowed.

**Follow-up.** The first matrix connects 4 inputs with 12 outputs and has $4\cdot12=48$ weights. The second connects 12 with 4 and has 48 too. Together there are 96.

The second matrix has two purposes. It returns to the width 4, so that the addition is possible. And it combines the 12 intermediate features into an update for each of the four state features.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

*Foundations of Large Language Models* ([B09](source:B09)) covers decoder architectures, KV caching, and inference. Primary sources: Shazeer, "GLU variants improve Transformer" (2020); Zhang and Sennrich (2019) for RMSNorm; Shazeer, "Fast transformer decoding: one write-head is all you need" (2019) for MQA; Ainslie et al., "GQA" (2023); Touvron et al., "Llama 2" (2023) for a complete public configuration; DeepSeek-AI, "DeepSeek-V2" (2024) for multi-head latent attention; Xiong et al., "On layer normalization in the Transformer architecture" (2020) for pre-norm; Wortsman et al., "Small-scale proxies for large-scale Transformer training instabilities" (2023) for QK-norm and z-loss. Karpathy's nanoGPT and the Llama reference implementation are useful readable codebases. For the 2024–2026 sections: DeepSeek-AI, "DeepSeek-V2" (2024) and "DeepSeek-V3 technical report" (2024) for MLA, decoupled RoPE and multi-token prediction; Meng et al., "TransMLA" (2025); Gloeckle et al., "Better & faster large language models via multi-token prediction" (2024); Dehghani et al., "Scaling vision transformers to 22 billion parameters" (2023) and Wortsman et al., "Small-scale proxies for large-scale Transformer training instabilities" (2023) on logit growth; Kimi Team, "Kimi K2" (2025) for MuonClip and QK-Clip; Gemma Team, "Gemma 2" (2024) for soft-capping; Team OLMo, "2 OLMo 2 Furious" (2024); Grattafiori et al., "The Llama 3 herd of models" (2024); Qwen Team, "Qwen3 technical report" (2025); OpenAI, "gpt-oss-120b and gpt-oss-20b model card" (2025); the Qwen3-Next model card (2025).

*Added in December 2026.* On the path between layers: Zhu et al., [hyper-connections](https://arxiv.org/abs/2409.19606) (2024); Xie et al., [manifold-constrained hyper-connections](https://arxiv.org/abs/2512.24880) (2025); Kimi Team, [attention residuals](https://arxiv.org/abs/2603.15031) (2026). On memory: Cheng et al., [conditional memory via scalable lookup](https://arxiv.org/abs/2601.07372) (2026). On long texts: DeepSeek-AI, [DeepSeek-V4](https://arxiv.org/abs/2606.19348) (2026). On training: Korthikanti et al., [reducing activation recomputation](https://arxiv.org/abs/2205.05198) (2022); Chowdhery et al., [PaLM](https://arxiv.org/abs/2204.02311) (2022) for parallel blocks and models without biases. Sebastian Raschka's [comparison of open models](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison) and his [overview of early 2026](https://magazine.sebastianraschka.com/p/a-dream-of-spring-for-open-weight) show many configurations side by side.

