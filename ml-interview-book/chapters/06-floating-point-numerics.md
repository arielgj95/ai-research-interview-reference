# Floating point and numerical computing

Suppose a model adds a small update to a weight, but the stored weight stays the same. The update may have reached the right line of code and still disappeared when the result was rounded. To diagnose this, we need to know which numbers the format can store near the current weight. Those numbers are farther apart at some magnitudes than at others.

## Representation

### Normalized binary floating point

A binary floating-point number stores a sign bit $s$, an exponent field $E$ of $e$ bits, and a fraction field $F$ of $f$ bits. For a normal number its value is

```math
x=(-1)^s\times\Big(1+\frac{F}{2^f}\Big)\times2^{E-\text{bias}},\qquad\text{bias}=2^{e-1}-1.
```

The leading 1 of the significand is implicit, so a format with $f$ stored fraction bits has $p=f+1$ bits of precision. The exponent sets the scale (dynamic range); the significand sets the relative precision within each scale. Within one binade, the interval $[2^k,2^{k+1})$, representable numbers are equally spaced with spacing $2^{k-f}$; the spacing doubles in each successive binade. Floating point therefore has roughly constant relative resolution and highly non-uniform absolute resolution: numbers are dense near zero and sparse at large magnitude.

The all-ones exponent is reserved for infinities (fraction zero) and NaNs (nonzero fraction). The all-zeros exponent encodes zero (with a sign, so $+0$ and $-0$ exist and compare equal) and subnormal numbers $(-1)^s\times\frac{F}{2^f}\times2^{1-\text{bias}}$, which drop the implicit 1 and fill the gap between zero and the smallest normal number with evenly spaced values at reduced precision. Without subnormals, $x-y$ could be zero for $x\neq y$; with them, underflow is gradual.

### Machine epsilon and unit roundoff

The next representable number **above** 1 is $1+2^{-f}$, where $f$ is the number of stored fraction bits. The gap $2^{-f}$ is often called **machine epsilon**. The next number **below** 1 lies in the preceding interval $[1/2,1)$, where the spacing is half as large. At such a boundary, the distance you need to move to round away from a stored value depends on the direction.

For a real exact result $x$ in $[2^k,2^{k+1})$ in the normal finite range, the spacing between successive representable values in that interval is $2^{k-f}$. Rounding to nearest incurs absolute error at most $2^{k-f-1}$. Since $x\ge 2^k$, dividing the bound by $x$ gives relative error at most $2^{-f-1}=2^{-p}$, where $p=f+1$. This bound is called the **unit roundoff**, $u$. The same argument applies to negative results using absolute values. Near zero, subnormal numbers use a fixed absolute spacing and this relative bound can fail.

**Worked example.** In bfloat16, $f=7$. The first value above 1 is $1+2^{-7}=1.0078125$. The midpoint is $1.00390625$. If an exact real result is $1.003$, it rounds to 1. If it is $1.004$, it rounds up to $1.0078125$. Below 1 the previous value is $1-2^{-8}=0.99609375$ and the midpoint is $0.998046875$. The exact result $0.997$ rounds down to $0.99609375$. These examples round the final exact sum once. An implementation may round the operands as well.

Every integer up to $2^p$ is representable because the spacing below that boundary is at most one. Above it the spacing becomes two, so only every other integer in the next interval can be stored. In float16, $p=11$ and 2049 is halfway between 2048 and 2050. Round-to-nearest-even chooses 2048 because its last stored significand bit is zero. In bfloat16 the same thing happens at 257. This is how a counter stored in low precision can stop incrementing even though the arithmetic keeps adding one.

### The formats used in machine learning

| Format | Exponent, fraction bits | Precision $p$ | $\epsilon_{\text{mach}}$ | Largest finite | Smallest normal |
|---|---|---|---|---|---|
| FP64 | 11, 52 | 53 | $2.2\times10^{-16}$ | $1.8\times10^{308}$ | $2.2\times10^{-308}$ |
| FP32 | 8, 23 | 24 | $1.19\times10^{-7}$ | $3.4\times10^{38}$ | $1.18\times10^{-38}$ |
| TF32 (compute only) | 8, 10 | 11 | $9.8\times10^{-4}$ | $3.4\times10^{38}$ | $1.18\times10^{-38}$ |
| FP16 | 5, 10 | 11 | $9.8\times10^{-4}$ | $65{,}504$ | $6.1\times10^{-5}$ |
| BF16 | 8, 7 | 8 | $7.8\times10^{-3}$ | $3.39\times10^{38}$ | $1.18\times10^{-38}$ |
| FP8 E4M3 | 4, 3 | 4 | $0.125$ | $448$ | $1.56\times10^{-2}$ |
| FP8 E5M2 | 5, 2 | 3 | $0.25$ | $57{,}344$ | $6.1\times10^{-5}$ |

FP16 has three more fraction bits than BF16 but a far smaller range. Its largest finite value is 65,504, so an exact $e^z$ rounded to FP16 with ties to even first overflows at $z=\ln65520\approx11.09$, a squared activation of 256 overflows, and the smallest positive subnormal is $2^{-24}\approx5.96\times10^{-8}$; magnitudes below half that value round to zero under ideal round-to-nearest, while device-specific flush-to-zero paths can discard a wider subnormal range. BF16 and FP32 both use an 8-bit exponent with the same bias, so they share the minimum positive normal value $2^{-126}$. The shorter BF16 significand makes its maximum finite value slightly smaller and its smallest positive subnormal $2^{-133}$, versus $2^{-149}$ for FP32. For training, range failures are catastrophic and sudden while precision losses are gradual and often tolerable, which is why BF16 has largely replaced FP16 for training on hardware that supports it. Converting FP32 to BF16 is simply dropping the low 16 bits (with rounding), which makes conversion cheap.

TF32 is a compute mode of NVIDIA tensor cores since Ampere: FP32 inputs are rounded to 10 fraction bits inside the matrix unit and products are accumulated in FP32. It gives large speedups for FP32 code at FP16-like precision. In PyTorch, `torch.backends.cuda.matmul.allow_tf32` (or `torch.set_float32_matmul_precision("high")`) controls it; results of "FP32" matrix multiplications therefore depend on a flag, which matters when comparing numerics across machines.

The two FP8 formats trade differently. E4M3 has more precision and a maximum of 448, and is typically used for weights and activations in the forward pass; its "fn" variant has no infinities and reserves the maximal-mantissa pattern at the maximal exponent for NaN to extend the range. E5M2 has more range and is typically used for gradients. Because both ranges are tiny, FP8 is never used without scaling: each tensor, or each block of a tensor, carries a higher-precision scale factor chosen so that its values fill the representable range (Chapter 40).

Block-scaled formats push this further. The OCP microscaling (MX) formats store blocks of 32 elements in FP8, FP6, FP4, or INT8 with one shared 8-bit power-of-two scale; NVIDIA's NVFP4 uses 16-element blocks of FP4 (E2M1, representing $0,\pm0.5,\pm1,\pm1.5,\pm2,\pm3,\pm4,\pm6$) with an FP8 scale per block and an FP32 scale per tensor. A shared scale per small block captures local magnitude, so the few elements per block can spend their bits on relative precision.

```python
import torch
for dt in [torch.float32, torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2]:
    f = torch.finfo(dt)
    print(f"{str(dt):22s} eps={f.eps:.3g} max={f.max:.4g} smallest_normal={f.smallest_normal:.3g}")
print(torch.tensor(2049., dtype=torch.float16), torch.tensor(257., dtype=torch.bfloat16))  # 2048, 256
one = torch.tensor(1.0, dtype=torch.bfloat16)
print(one + 0.003, one + 0.004)                    # 1.0 and 1.0078
print(torch.tensor(65520., dtype=torch.float16))   # inf: beyond 65504 rounds to infinity
```

## Rounding error and its propagation

### The standard model

IEEE 754 requires that the basic operations $+,-,\times,\div$, and $\sqrt{}$ be correctly rounded: the result is the exact result rounded to the format. With round-to-nearest-even (the default) and no overflow or underflow,

```math
\mathrm{fl}(x\circ y)=(x\circ y)(1+\delta),\qquad|\delta|\le u.
```

Transcendental functions such as `exp` and `log` are usually accurate to within one or two units in the last place but not necessarily correctly rounded, and GPU fast-math intrinsics (such as `__expf`) are less accurate still. Different libraries can therefore return different last bits for the same input.

Round-to-nearest-even breaks ties toward the value with an even last bit, avoiding the systematic upward bias of always rounding halves up. Stochastic rounding chooses between neighbours $a\le x\le b$ with $a< b$. The probability of choosing $b$ is $(x-a)/(b-a)$ and the probability of choosing $a$ is what remains. The expected rounded result is $a+(b-a)(x-a)/(b-a)=x$; repeated tiny updates that round-to-nearest would discard entirely survive on average, which is why stochastic rounding enables low-precision weight updates (Chapter 5).

### Forward error, backward error, and conditioning

For a computed result $\hat y$ approximating $y=f(x)$, the forward error is $|\hat y-y|$, or its relative version. The backward error is the size of the smallest perturbation $\Delta x$ such that $\hat y=f(x+\Delta x)$ exactly. An algorithm is backward stable if its backward error is $O(u)$: it computes the exact answer to a nearby problem. To connect the two, suppose $x$ and $f(x)$ are nonzero and $f$ is differentiable near $x$. To first order, changing the input by $\Delta x$ changes the output by $f'(x)\Delta x$. Divide by $|f(x)|$ to measure relative output error, then write $|\Delta x|=|x|\cdot|\Delta x/x|$ to expose the relative input error. The factor connecting them is the local **condition number**,

```math
\text{relative forward error}\lesssim\kappa_f(x)\times\text{relative backward error},\qquad\kappa_f(x)=\Big|\frac{xf'(x)}{f(x)}\Big|.
```

An ill-conditioned problem can amplify a small backward error into a large forward error. The condition number bounds the worst local amplification. A particular perturbation may be much less damaging. Chapter 1 gave the linear-system version, $\kappa(A)=\sigma_{\max}/\sigma_{\min}$. For least squares, forming normal equations replaces $A$ by $A^\top A$. If a full-column-rank matrix $A$ has singular values $\sigma_i$, the eigenvalues of $A^\top A$ are $\sigma_i^2$, making its condition number $\kappa(A)^2$. Cholesky can solve the resulting positive-definite system stably with respect to that system. Stability there alone does not ensure a small perturbation of the original least-squares data. Householder QR avoids forming the more sensitive system.

### Catastrophic cancellation

Subtracting two nearly equal computed numbers cancels their shared leading digits, leaving a result whose relative error can be enormous. For positive floating-point operands within a factor of two, subtraction itself is exact when the format supports the resulting value (Sterbenz's lemma); the damage comes from errors already present in the operands, which the subtraction exposes. If $a$ and $b$ each carry relative error $u$ and $a-b$ is a factor $10^k$ smaller than $a$, the result carries relative error of order $10^ku$.

**Variance.** The formula $\mathop{\mathrm{Var}}\nolimits (X)=\mathbb E[X^2]-\mathbb E[X]^2$ is exact on paper. In floating-point arithmetic the two terms can round independently. For observations close to $10^4$ with standard deviation about one, the terms are both close to $10^8$. In float32, adjacent values near $10^8$ are 8 apart, so a true difference near 1 can be hidden by rounding. Subtracting the two computed terms can even give a negative variance.

A two-pass calculation first estimates the mean and then averages squared deviations from it. To compute the same quantities in one pass, keep the current number of observations $n$, mean $\mu_n$ and sum of squared deviations $M_n=\sum_{i=1}^n(x_i-\mu_n)^2$. Begin with $\mu_1=x_1$ and $M_1=0$. On receiving observation $x_n$ with $n\ge2$, write $\delta=x_n-\mu_{n-1}$. The new mean is $\mu_n=\mu_{n-1}+\delta/n$ because the sum of the first $n-1$ observations is $(n-1)\mu_{n-1}$.

For the old observations, the change in mean shifts every deviation by $-(\mu_n-\mu_{n-1})$. When we square and sum the shifted deviations, the cross term vanishes because the old deviations sum to zero. The first $n-1$ points therefore contribute $M_{n-1}+(n-1)(\delta/n)^2$. The new point contributes $(x_n-\mu_n)^2=\delta^2(1-1/n)^2$. Adding and simplifying gives

```math
M_n=M_{n-1}+\delta^2(1-1/n)
=M_{n-1}+(x_n-\mu_{n-1})(x_n-\mu_n).
```

This is Welford's update. The variance with divisor $n$ is $M_n/n$. To estimate the population variance from independent observations with a common distribution, the usual unbiased sample estimate uses $M_n/(n-1)$ for $n\ge2$.

To merge two nonempty batches, let their counts be $n_a,n_b$, means $\mu_a,\mu_b$, and sums of squared deviations $M_a,M_b$. Their common mean is $\mu=(n_a\mu_a+n_b\mu_b)/(n_a+n_b)$. Shifting each batch's deviations to the common mean again cancels the cross terms, giving $M=M_a+M_b+n_a(\mu_a-\mu)^2+n_b(\mu_b-\mu)^2$. Let $\Delta=\mu_b-\mu_a$ and $n=n_a+n_b$. The merged mean is $\mu_a+(n_b/n)\Delta$. It therefore differs from $\mu_a$ by $(n_b/n)\Delta$ and from $\mu_b$ by $-(n_a/n)\Delta$. Insert these differences into the correction:

```math
n_a(\mu_a-\mu)^2+n_b(\mu_b-\mu)^2
=\Delta^2\frac{n_a n_b^2+n_b n_a^2}{n^2}
=\Delta^2\frac{n_a n_b}{n}.
```

The merge computes the same statistic in exact arithmetic. A tree of merges can differ in low bits from a serial update. An empty batch contributes no counts or squared deviations and leaves a nonempty batch's summary unchanged.

**Worked example.** Split $(2,4,8)$ into $(2,4)$ and $(8)$. The first batch has $\mu_a=3$ and $M_a=2$. The second has $\mu_b=8$ and $M_b=0$. The merged mean is $14/3$. The merged sum is $2+0+(8-3)^2\cdot2\cdot1/3=56/3$. Thus the mean squared deviation is $56/9$ and the sample variance with divisor two is $28/3$.

**The quadratic formula.** For $x^2+bx+c=0$ with $b^2\gg|c|$, the root $\frac{-b+\sqrt{b^2-4c}}{2}$ subtracts nearly equal quantities. Computing the larger-magnitude root $x_1=\frac{-b-\mathrm{sign}(b)\sqrt{b^2-4c}}{2}$ and then $x_2=c/x_1$ (from $x_1x_2=c$) avoids the cancellation. The general lesson: when a formula subtracts nearly equal quantities, look for an algebraically equivalent form that does not.

### Non-associativity and reproducibility

Real addition is associative; floating-point addition is not. In float32, $(10^8+1)-10^8=0$ because $10^8+1$ rounds to $10^8$ (the spacing at $10^8$ is 8), while $10^8+(1-10^8)$ returns 0 as well, but $(10^8-10^8)+1=1$. The order of a sum changes its result. Parallel reductions add in an order determined by the number of threads, blocks, or devices, and by the reduction algorithm. Consequences follow directly. The same model can produce results differing in the last bits on 8 versus 16 GPUs. Atomic floating-point additions on GPUs, used in some scatter and backward kernels, accumulate in a nondeterministic order. cuBLAS and cuDNN may choose different algorithms on different runs or hardware. Small differences then grow chaotically through nonlinear training, so two runs that differ only in reduction order can end with visibly different losses.

Setting a random seed controls pseudorandom numbers, not these effects. PyTorch's `torch.use_deterministic_algorithms(True)`, together with `CUBLAS_WORKSPACE_CONFIG=:4096:8` and disabling cuDNN benchmarking, selects deterministic kernels (or raises an error when none exists), usually at a speed cost. Bitwise reproducibility across different numbers of devices additionally requires fixed reduction orders, which most training stacks do not provide. For scientific comparisons, the practical answer is to report variation across seeds (Chapter 4) rather than rely on bitwise reproducibility.

### Summation algorithms

Summing $n$ numbers left to right has a worst-case error bound of about $(n-1)u\sum_i|x_i|$; the error grows linearly with $n$ in the worst case and like $\sqrt n$ for random rounding errors. A float32 accumulator summing $10^8$ values of 1 stops at $2^{24}=16{,}777{,}216$, because adding 1 to $2^{24}$ rounds back down. Pairwise (tree) summation splits the array in half recursively, and its error bound grows like $u\log_2n$; it is also exactly the shape of a parallel reduction, so GPU reductions are usually more accurate than a naive serial loop. Kahan's compensated summation carries a correction term holding the low-order bits lost at each addition:

```python
def kahan_sum(values):
    s, c = 0.0, 0.0
    for x in values:
        y = x - c          # subtract the error carried from the previous step
        t = s + y          # low-order bits of y are lost here...
        c = (t - s) - y    # ...and recovered algebraically
        s = t
    return s
```

Its standard leading-order absolute error bound is $\bigl(2u+O(nu^2)\bigr)\sum_i|x_i|$ under the usual rounding model, at the cost of four operations per element and a serial dependency; on GPUs a wider accumulator is usually the cheaper fix. Compilers with fast-math optimizations may "simplify" `(t - s) - y` to zero and silently destroy the algorithm.

## Stable formulas for the functions ML uses

**Log-sum-exp and softmax.** Logits are the raw scores produced by a model before normalizing them to probabilities. The softmax probability at position $i$ is $e^{z_i}/\sum_j e^{z_j}$. Calculating the exponentials as written can overflow when the logits are large. Subtract the largest logit $m=\max_j z_j$ first. The subtraction multiplies all exponentials by the same factor $e^{-m}$, so it leaves the probability unchanged. The largest shifted exponential is 1, and all others lie between 0 and 1. Use an accumulator that can hold their sum, which is at most the number of unmasked logits.

A mask excludes some positions from normalization. A common representation gives those positions logit $-\infty$. When any allowed logit is finite, excluded positions contribute $e^{-\infty}=0$. If all positions are excluded, log-sum-exp has the value $-\infty$ because the sum of exponentials is zero. There is no softmax distribution over an empty set. A general softmax can report an error. A masked attention implementation may instead return a vector of zero weights and a zero output if that is its stated contract. Check this case separately before subtracting the maximum, which would otherwise compute $-\infty-(-\infty)$.

**Cross-entropy from logits.** Let $y$ be the index of the correct class. Its loss is the negative log of its softmax probability. Write the probability using the shifted scores and take the logarithm algebraically:

```math
-\log\frac{e^{z_y-m}}{\sum_j e^{z_j-m}}
=\log\sum_j e^{z_j-m}-(z_y-m).
```

This avoids forming a tiny probability that could round to zero. It also avoids adding $m$ to the log normalizer and then subtracting $z_y$, which could cancel a small loss. The target must be an allowed class with a finite score for this calculation to return a finite loss under ordinary input ranges.

**Binary cross-entropy from logits.** The naive $-y\log\sigma(z)-(1-y)\log(1-\sigma(z))$ fails for large $|z|$: $\sigma(40)$ rounds to exactly 1 in float32, so $\log(1-\sigma(z))=-\infty$. Using $\log\sigma(z)=-\log(1+e^{-z})$ and $\log(1-\sigma(z))=-z-\log(1+e^{-z})$, the loss simplifies to $(1-y)z+\log(1+e^{-z})$, which in turn should be evaluated as

```math
\ell(z,y)=\max(z,0)-zy+\log\big(1+e^{-|z|}\big),
```

where the exponent $-|z|$ is never positive. This is what `binary_cross_entropy_with_logits` computes, and it is why the framework's "with logits" losses should be preferred to applying a sigmoid and then a probability loss.

**log1p, expm1, softplus.** For small $x$, $1+x$ loses the low digits of $x$ before the logarithm sees them; `log1p(x)` computes $\log(1+x)$ accurately, and `expm1(x)` computes $e^x-1$. The softplus $\log(1+e^z)$ is evaluated as $\max(z,0)+\mathrm{log1p}(e^{-|z|})$. Log-sigmoid is $-\mathrm{softplus}(-z)$. A sigmoid maps the logit $z$ to $1/(1+e^{-z})$. For $z\ge0$, its exponential already has a nonpositive argument. For $z<0$, multiply numerator and denominator by $e^z$ before computing either one. This produces $e^z/(1+e^z)$, again with a nonpositive argument. In array code, evaluate each branch only on the entries that use it. Passing two complete arrays into a selection function can evaluate a dangerous exponential before the selection applies its mask.

**Norms.** $\sqrt{\sum_ix_i^2}$ overflows if any $|x_i|$ exceeds about $\sqrt{\text{max}}$, which is only 256 in float16, and underflows for tiny inputs. For finite inputs let $m=\max_i|x_i|$. If $m=0$, return zero. Otherwise compute $m\sqrt{\sum_i(x_i/m)^2}$ with an adequate accumulator. The squared terms are now at most one, though the final norm can still exceed the output format. Gradient-norm computations for clipping should accumulate in float32 regardless of the gradient dtype.

**Normalization layers.** Layer normalization divides centered features by the square root of their centered variance plus $\epsilon$. RMS normalization divides the original features by the square root of their mean square plus $\epsilon$. In both cases $\epsilon>0$ keeps the denominator at least $\sqrt\epsilon$. Their statistics should be computed in float32 even when inputs are bfloat16, which is what fused implementations do.

**Logarithms of probabilities.** Multiply probabilities by adding their logarithms; a product of 1,000 per-token probabilities of 0.1 is $10^{-1000}$, below the float64 range, while its logarithm, $-2302.6$, is unremarkable. HMM forward recursions, CRFs, beam search, and sequence likelihoods all work in log space, combining with log-sum-exp where probabilities would be added.

**Division and square roots near zero.** $\sqrt{x}$ has an infinite derivative at 0; $x/\Vert x\Vert$ is undefined at 0. Add $\epsilon$ inside the root or clamp the denominator, and remember that `torch.where` evaluates the gradients of both branches (Chapter 2), so clamp the input of the branch that is not selected.

### Work through a shift before writing softmax

To form the log-sum-exp, choose $m=\max_i z_i$ and factor $e^m$ out of the sum: $\sum_i e^{z_i}=e^m\sum_i e^{z_i-m}$. Taking logs gives $m+\log\sum_i e^{z_i-m}$. To obtain the softmax, factor out the same quantity from the numerator and denominator. For logits 1000 and 999 the shifted logits are zero and $-1$, and the first probability is $1/(1+e^{-1})\approx0.731$. For log loss, subtract the target's **shifted** logit from the shifted log normalizer. This avoids rounding away the small difference between two large terms, such as when every logit is $10^{20}$ and the correct negative log probability is $\log 2$ for two classes.

## Integer arithmetic and indexing

A signed 32-bit integer can represent values from $-2^{31}$ through $2^{31}-1$. Consider an array with 8,192 rows and 262,144 columns. Its entry count is exactly $2^{31}$. The valid zero-based flat indices still fit because the last index is $2^{31}-1$. The entry count itself, the exclusive upper bound, and many byte offsets already need a wider type. With 8,193 rows, the final row starts at index $8192\cdot262144=2^{31}$, so even some valid flat indices exceed the signed 32-bit limit.

Widen the operands before evaluating an expression such as `row * width + col`. Casting the result after multiplication cannot recover a value already computed outside the smaller type's range. For a strided array, apply the same check to the sum of index-times-stride terms and to any conversion from element offsets to bytes.

In an INT8 dot product, the largest absolute product can be $128^2$ because $-128$ is a valid operand. With 4,096 terms the worst-case absolute sum is bounded by $4096\cdot128^2=2^{26}$, which fits in signed 32-bit accumulation. If the dot product subtracts a zero point from either operand, bound those centered operands separately before reusing this calculation.

## Mixed-precision computation

### Storage, multiply, accumulate, output

Every operation in a mixed-precision program involves four separate dtype choices: the storage format of inputs, the format in which products are formed, the format of the accumulator, and the format of the output. Tensor cores multiply FP16, BF16, or FP8 inputs and accumulate in FP32 (FP16 accumulation is available on some hardware and is faster but much less accurate). A matrix multiplication with BF16 inputs and FP32 accumulation has an error dominated by input rounding, about $u_{\text{bf16}}=2^{-8}$ relative per input, rather than by the accumulation over the inner dimension. Reductions such as sums, norms, means, variances, and softmax denominators are more sensitive than individual products and are kept in FP32.

### Automatic mixed precision in PyTorch

`torch.autocast` runs selected operations (matrix multiplications, convolutions) in a lower precision and keeps numerically sensitive ones (softmax, log, normalization, losses, reductions) in float32. Parameters remain float32: the optimizer updates float32 master weights, which avoids the update-underflow problem of Chapter 5.

With BF16, loss scaling is usually unnecessary in this setup:

```python
# fragment: a usage pattern, not a standalone script
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    loss = model(batch)
loss.backward()
optimizer.step(); optimizer.zero_grad(set_to_none=True)
```

With FP16, loss scaling often helps preserve small gradients. When scaling is used, the order of operations matters:

```python
# fragment: a usage pattern, not a standalone script
scaler = torch.amp.GradScaler("cuda")
with torch.autocast(device_type="cuda", dtype=torch.float16):
    loss = model(batch)
scaler.scale(loss).backward()       # 1-2: backward through scale * loss
scaler.unscale_(optimizer)          # 3: divide gradients by the scale (in place)
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 4: clip the true gradients
scaler.step(optimizer)              # 5: skips the step if any gradient is inf/NaN
scaler.update()                     # 6: halve the scale after an overflow, grow it after clean steps
optimizer.zero_grad(set_to_none=True)
```

Clipping before unscaling would compare the scaled gradient norm, $s\Vert g\Vert$, with the threshold, making the effective threshold $c/s$ and changing training. When an overflow occurs, the scaler skips the step entirely and reduces the scale, so occasional skipped steps early in FP16 training are normal; frequent skips indicate a real overflow problem.

### Low-precision training at scale

Large-model training typically keeps BF16 parameters for computation, FP32 master weights, FP32 optimizer moments, and FP32 gradient reductions (or BF16 gradients with FP32 accumulation in the all-reduce). FP8 training (for example with NVIDIA Transformer Engine) runs the large matrix multiplications in FP8 with per-tensor scales. Scales may be computed from the current tensor's absolute maximum ("current scaling", accurate but requiring an extra pass) or from a history of recent maxima ("delayed scaling", cheaper but vulnerable to sudden outliers). Recent recipes use finer granularity: per-block scales for 128-element tiles, or the MX block formats. Activation outliers, a few channels with values tens of times larger than the rest, are the main obstacle, because one per-tensor scale must accommodate them and crushes everything else toward zero; Chapter 45 discusses the same issue for quantized inference.

## Debugging NaNs and infinities

A NaN at the loss is the end of a chain. The goal is to find its first link.

First, establish where it starts. Check whether the inputs and targets of the failing batch are finite. Register forward hooks that assert finiteness of each module's output, or run with `torch.autograd.detect_anomaly()` (slow) to report the backward operation that first produced a NaN. Bisect over steps by reloading the last good checkpoint and replaying.

Then classify the failing operation. An overflow to infinity (exponential of a large logit, FP16 matmul output above 65,504, sum of squares) followed by $\infty-\infty$, $0\cdot\infty$, or $\infty/\infty$ produces NaN. Division by zero or by a tiny variance produces infinity, then NaN. Logarithm or square root of a negative number produced by cancellation (a variance computed as $\mathbb{E}[X^2]-\mathbb{E}[X]^2$) produces NaN directly. Gradients through `sqrt` at zero, or through `where` branches, produce infinities. In optimizer state, an inf in a gradient poisons Adam's $m$ and $v$ permanently, so a single bad step corrupts all later ones even after the data are fine.

Finally, choose the narrowest fix that restores the violated assumption: a stable formula (log-sum-exp, with-logits losses, Welford), float32 for one sensitive reduction, an $\epsilon$ or a clamp, gradient clipping, a smaller learning rate, or a scaling fix such as QK-normalization when attention logits grow. "Switch everything to FP32" hides the cause and costs throughput.

## Differentiate the solved problem, not an imagined exact computation

ML pipelines increasingly include linear solves, optimization layers, equilibrium models and differential-equation solvers. The derivative of a mathematical solution map and the derivative of a particular finite algorithm are related but distinct. A converged solver can approximate the former; an unrolled finite solver computes the latter. Conditioning controls how close they are and how numerical errors propagate.

### A linear solve has an adjoint solve

Suppose $A(\theta)x(\theta)=b(\theta)$, where $A$ is square and nonsingular. Differentiate the equation rather than an explicit inverse:

```math
(dA)x+A\thinspace dx=db,\qquad dx=A^{-1}(db-(dA)x).
```

For a scalar loss $L(x)$ with upstream derivative $g=\nabla_xL$, solve $A^\top\lambda=g$. Then

```math
dL=g^\top dx=\lambda^\top db-\lambda^\top(dA)x.
```

The cotangent for $b$ is $\lambda$, and the cotangent for a free matrix $A$ is $-\lambda x^\top$. This requires one transpose solve after the forward solve, not a stored $d\times d$ inverse and not one solve per parameter. If $A$ is parameterized symmetrically or sparsely, propagate that free-matrix cotangent through the parameterization. A shared off-diagonal symmetric parameter affects two matrix entries, so using only one of their derivatives loses a term.

A residual check matters in both directions. If the forward solution has residual $r=b-A\widehat x$, then $x-\widehat x=A^{-1}r$. A small absolute residual is not a relative forward-error guarantee when $A$ is ill-conditioned or the scale is poorly chosen. The adjoint can also amplify errors. Test forward and adjoint residuals, inspect a conditioning estimate and use a perturbation check on the actual loss. An optimizer receiving a noisy gradient from a loose solver can behave differently even when forward predictions seem accurate.

### Implicit differentiation of an optimizer

Let $x^\star(\theta)$ minimize a twice differentiable objective $F(x,\theta)$, and suppose it is an isolated local solution with nonsingular Hessian $H=\nabla_{xx}^2F$ at the point. The stationarity equation is $\nabla_xF(x^\star,\theta)=0$. Differentiating gives

```math
H\frac{dx^\star}{d\theta}+\nabla_{x\theta}^2F=0.
```

For a scalar outer loss, an adjoint linear solve computes the vector-Jacobian product without forming the full solution Jacobian. Hessian-vector products can support an iterative solve. Constraints require the appropriate KKT system and active-set/regularity assumptions. At a nonsmooth active-set transition or nonisolated optimum, the ordinary implicit-function argument may fail or need a generalized derivative. A nearly singular Hessian is both a numerical warning and a signal that the solution map can be highly sensitive.

The finite iteration $x_{k+1}=G(x_k,\theta)$ instead has a derivative that propagates through each executed update. If the algorithm stops based on a data-dependent threshold, differentiating through the executed path typically does not include a derivative of the discrete stopping decision. That can be a useful computational choice, but should be described as such. Backpropagating through a fixed number of gradient steps, differentiating an exact equilibrium, and stopping the gradient through the inner solver are three different estimators.

### Gradient checks need a range of step sizes

![An illustrative central-difference error model separates truncation from rounding amplification; the constants are not measurements.](../diagrams/publication-gradient-step.svg)

A central directional difference is $[f(x+hv)-f(x-hv)]/(2h)$. For a sufficiently smooth scalar function, truncation error is typically $O(h^2)$, while floating-point subtraction contributes an error growing approximately as $O(u/h)$ at a fixed scale. Making $h$ arbitrarily small therefore makes the check worse. Sweep several logarithmically spaced steps and look for a region of agreement. Scale directions and parameters sensibly, use float64 when supported, and avoid nondifferentiable boundaries unless the test explicitly studies their convention.

For stochastic code, holding randomness fixed compares two evaluations of one random computation; redrawing randomness adds Monte Carlo noise that can overwhelm the finite difference. Which check is appropriate depends on whether the claimed derivative is pathwise or of an expectation. For iterative solves, tighten tolerances enough that solver error is below the finite-difference signal, or deliberately study that error. A failed check can come from a bad derivative, inappropriate step, unstable primal solve, randomness or an invalid smoothness assumption.

Complex-step differentiation avoids a subtraction cancellation for suitable analytic functions by using an imaginary perturbation. It is not a universal substitute: absolute values, comparisons, conjugation and code paths that discard imaginary components can invalidate the analytic argument. The differentiation method has assumptions just as the model does.

### A worked ill-conditioning diagnosis

Let $A=\mathrm{diag}(1,10^{-8})$. Perturbing the second right-hand-side component by $10^{-8}$ changes the corresponding solution component by one. The residual looks tiny on an absolute scale, but the sensitivity in that direction is large. Replacing the solve by an explicit inverse does not fix the problem. A numerically stable algorithm can solve a nearby problem accurately while that nearby problem has a meaningfully different solution.

Regularization changes the problem: solving $(A+\lambda I)x=b$ can reduce sensitivity, but biases the solution according to a different objective. Report the trade-off and choose regularization through the model's intended statistical or numerical criterion. “Use a larger epsilon” is not a derivation of why the changed solution remains appropriate.

### Laboratory: independent perturbations of a solve

```python
import numpy as np

p6_a = np.array([[3., .4], [.4, 2.]], dtype=float)
p6_b = np.array([1., -2.])
p6_x = np.linalg.solve(p6_a, p6_b)
p6_upstream = np.array([.7, -.2])
p6_adjoint = np.linalg.solve(p6_a.T, p6_upstream)
p6_a_bar = -np.outer(p6_adjoint, p6_x)
p6_da = np.array([[.2, -.3], [.1, .4]])
p6_db = np.array([-.1, .5])
p6_expected_direction = np.sum(p6_a_bar*p6_da)+p6_adjoint@p6_db

def p6_loss_at(step):
    return p6_upstream@np.linalg.solve(p6_a+step*p6_da, p6_b+step*p6_db)

p6_errors = []
for p6_h in [1e-2, 1e-3, 1e-4, 1e-5]:
    p6_fd = (p6_loss_at(p6_h)-p6_loss_at(-p6_h))/(2*p6_h)
    p6_errors.append(abs(p6_fd-p6_expected_direction))
assert min(p6_errors) < 1e-9
assert np.linalg.norm(p6_a@p6_x-p6_b) < 1e-12
assert np.linalg.norm(p6_a.T@p6_adjoint-p6_upstream) < 1e-12
p6_sensitive = np.diag([1., 1e-8])
p6_perturbation = np.array([0., 1e-8])
assert np.allclose(np.linalg.solve(p6_sensitive, p6_perturbation), [0., 1.])
print('Implicit solve gradient, primal/adjoint residuals and conditioning counterexample: pass')
```

**Exercise 6.P1 (symmetric parameters).** A parameter $a$ appears in both $A_{12}$ and $A_{21}$. Given the free-matrix cotangent $\overline A$, what derivative belongs to $a$? **Solution.** $\overline A_{12}+\overline A_{21}$, by the chain rule through the shared parameterization. Extracting a single matrix entry is insufficient.

**Exercise 6.P2 (tiny residual).** Does $\lVert b-A\widehat x\rVert<10^{-10}$ establish a tiny parameter gradient error? **Solution.** No. The scale, inverse conditioning, adjoint solve and loss sensitivity all matter. Bound or estimate the relevant amplification, and compare a directional derivative at a solver tolerance appropriate to the signal.

**Exercise 6.P3 (truncated optimization).** A neural layer performs exactly five gradient steps. Must its unrolled derivative equal implicit differentiation at the minimizer? **Solution.** No. The layer computes the five-step map, which can remain far from the optimum and retain dependence on initialization. Equivalence requires additional convergence and regularity arguments; changing derivative methods changes the training algorithm otherwise.


## Rounding-error analysis, proved and measured

The summation section quotes error bounds that grow like $nu$, $u\log_2n$ and $2u$ and a rule of thumb that random errors grow like $\sqrt n$; the rounding section says stochastic rounding is unbiased. An expert interview asks where those statements come from and when they hold, because low-precision training and quantised inference are designed with them. This section proves the standard bounds, states the probabilistic analysis with its assumptions, analyses stochastic rounding, and derives the error of block (microscaled) formats, with a laboratory after each.

### The $\gamma_n$ lemma and the error of sums, dot products and matrix products

**A bound for several rounding steps.** Suppose each operation introduces a relative factor $1+\delta_i$, with $|\delta_i|\le u$, and that multiplying or dividing introduces the factor itself or its reciprocal. Either kind of factor lies between $1-u$ and $(1-u)^{-1}$. This follows from $1+u\le(1-u)^{-1}$ and $1/(1+u)\ge 1-u$. For $n$ factors their product $P$ therefore satisfies $(1-u)^n\le P\le(1-u)^{-n}$. The inequality $(1-u)^n\ge1-nu$ follows by induction: multiply the previous bound by $1-u$ and keep the nonnegative cross term. If $nu<1$, taking reciprocals gives $1-nu\le P\le(1-nu)^{-1}$. On subtracting 1, the upward error is at most $nu/(1-nu)$, and the downward error has magnitude at most $nu$. Thus we can write $P=1+\theta_n$ with $|\theta_n|\le\gamma_n$, where $\gamma_n=nu/(1-nu)$. This argument works whether each particular operation multiplies or divides. (Higham 2002, Lemma 3.1.)

Summing $x_1,\ldots,x_n$ left to right, every partial sum is rounded, so by the standard model

```math
\hat s=x_1\prod_{j=2}^n(1+\delta_j)+\sum_{i=2}^nx_i\prod_{j=i}^n(1+\delta_j),
```

and the lemma gives $|\hat s-s|\le\gamma_{n-1}\sum_i|x_i|$. The bound is a **backward** error statement: the computed sum is the exact sum of the inputs perturbed by relative amounts of at most $\gamma_{n-1}$. The relative **forward** error is therefore bounded by $\gamma_{n-1}$ times the condition number of the sum, $\sum_i|x_i|/|\sum_ix_i|$, which is 1 for positive data and arbitrarily large under cancellation. Two refinements follow from the same expansion. A term's error factor has one $(1+\delta_j)$ per addition it passes through, so pairwise summation, in which each term passes through $\lceil\log_2n\rceil$ additions, has bound $\gamma_{\lceil\log_2n\rceil}$; blocked summation with block size $b$, the scheme of BLAS kernels and GPU reductions, has bound $\gamma_{b+n/b-2}$, minimised near $b=\sqrt n$. A dot product of length $n$ adds one rounding per multiplication, giving $|\mathrm{fl}(x^\top y)-x^\top y|\le\gamma_n|x|^\top|y|$, and applying it to every entry of a matrix product gives the componentwise bound

```math
|\hat C-C|\le\gamma_n|A||B|,
```

with absolute values taken elementwise. The bound shows why matrix products are accurate when $|A||B|$ is comparable with $|AB|$ (positive data) and lose accuracy when large terms cancel, and why the inner dimension $n$, not the output size, governs the error.

**Kahan's compensated summation** keeps a correction term. Each step computes $y=x_i-c$, $t=s+y$, $c=(t-s)-y$ and $s=t$. When $|s|\ge|y|$, the quantity $(t-s)-y$ is computed exactly and equals the rounding error of $s+y$ (the Fast2Sum property, a consequence of Sterbenz's lemma), so the error of each addition is carried into the next. The resulting bound is $|\hat s-s|\le(2u+O(nu^2))\sum_i|x_i|$, independent of $n$ to first order (Higham 2002, Section 4.3). It costs four operations per term and a serial dependency; on accelerators a wider accumulator achieves the same effect more cheaply, which is why FP8 and FP16 tensor-core products accumulate in FP32, and why limited-width accumulation is a known accuracy hazard for FP8 training (Chapter 40 discusses DeepSeek-V3's periodic promotion of partial sums to FP32).

```python
import numpy as np, math

# Summation error in float32 against the deterministic and probabilistic bounds.
def fp_sum_bounds(seed=601):
    g = np.random.default_rng(seed)
    u = 2.0 ** -24
    for n in (10**3, 10**4, 10**5, 10**6):
        x = g.uniform(0, 1, n).astype(np.float32)
        exact = math.fsum(x.astype(np.float64))
        rec = np.cumsum(x, dtype=np.float32)[-1]                    # recursive (sequential) summation
        def pairwise(v):
            while len(v) > 1:
                if len(v) % 2: v = np.concatenate([v, np.zeros(1, np.float32)])
                v = (v[0::2] + v[1::2]).astype(np.float32)
            return v[0]
        pw = pairwise(x.copy())
        S = float(np.abs(x.astype(np.float64)).sum())
        print(f'n={n:8d}: recursive rel. error {abs(rec-exact)/exact:.2e}, pairwise {abs(pw-exact)/exact:.2e}; '
              f'bounds gamma_(n-1) {(n-1)*u/(1-(n-1)*u):.2e}, sqrt(n)u {math.sqrt(n)*u:.2e}, pairwise gamma_log2n {math.ceil(math.log2(n))*u:.2e}')
    n = 10**6; c = np.full(n, 0.1, np.float32)
    rec = np.cumsum(c, dtype=np.float32)[-1]
    ex = n * float(np.float32(0.1))
    print(f'constant 0.1 summed 1e6 times in float32: relative error {abs(float(rec) - ex)/ex:.2e} '
          f'(errors are not mean zero, so the sqrt(n) rule does not apply)')
fp_sum_bounds()
```

For $n$ uniform values summed in float32 ($u=2^{-24}$), the relative errors of recursive summation are $1.07\times10^{-7}$, $1.19\times10^{-7}$, $1.98\times10^{-7}$ and $1.12\times10^{-5}$ at $n=10^3$ to $10^6$, far inside the worst-case bound $\gamma_{n-1}$ ($5.95\times10^{-5}$ to $6.34\times10^{-2}$) and, at $n=10^6$, inside the probabilistic scale $\sqrt nu=5.96\times10^{-5}$. Pairwise summation stays between $1.40\times10^{-8}$ and $3.52\times10^{-8}$, inside its bound $\gamma_{\lceil\log_2n\rceil}$ of $5.96\times10^{-7}$ to $1.19\times10^{-6}$. Summing the constant 0.1 a million times gives relative error $9.58\times10^{-3}$, more than 150 times the $\sqrt nu$ scale, because every rounding error has the same sign.

### Probabilistic error analysis: when $\sqrt n$ is justified

The worst-case constant $nu$ is attained only if every rounding error has its maximal size and the same sign. Higham and Mary (2019, *SIAM J. Sci. Comput.* 41(5), [MIMS EPrint 2018.33](https://eprints.maths.manchester.ac.uk/2673/)) replace it under two assumptions: the $\delta_i$ are independent and have mean zero. Then for any $\lambda>0$, with probability at least $1-2\exp(-\lambda^2(1-u)^2/2)$,

```math
|\theta_n|\le\tilde\gamma_n(\lambda)=\exp\Big(\lambda\sqrt nu+\frac{nu^2}{1-u}\Big)-1=\lambda\sqrt nu+O(u^2).
```

*Proof idea.* Write $\log\prod(1+\delta_i)=\sum\log(1+\delta_i)$, a sum of independent bounded terms whose means are $O(u^2)$, and apply Hoeffding's inequality (Chapter 3) to the sum. $\square$ Every bound of the previous subsection inherits this: sums, dot products and matrix products have error constants of order $\lambda\sqrt n$ with high probability. With $\lambda=6$ the failure probability is about $3\times10^{-8}$, so a float32 dot product of length $10^6$ is expected to lose at most about $6\times10^3u\approx3.6\times10^{-4}$ in relative backward error, not $n u\approx6\times10^{-2}$.

The assumptions are not automatic. Round-to-nearest errors are deterministic functions of the data, and they are neither independent nor mean zero in two common situations: summing values of the same sign and magnitude, where each addition loses the same low bits (the constant-0.1 example above), and **stagnation**, where an accumulator becomes so large that the addends are below half its spacing and every addition rounds to no change (the float32 counter that stops at $2^{24}$). In both the error grows linearly with $n$. The probabilistic bound is the right model for well-mixed data and the wrong one for accumulating many small updates, which is the case that matters for low-precision optimiser states.

### Stochastic rounding

Stochastic rounding maps $x$ between consecutive representable numbers $a< x< b$ to $b$ with probability $(x-a)/(b-a)$ and to $a$ otherwise. Its error $\delta=\mathrm{fl}(x)-x$ has $\mathbb E\delta=0$ exactly, and $\mathbb E\delta^2=(b-x)(x-a)\le(b-a)^2/4$, so its standard deviation is at most half a spacing, about $u|x|$; a single error can be as large as a full spacing, twice round-to-nearest's maximum, but there is no bias. Connolly, Higham and Mary (2021, *SIAM J. Sci. Comput.*) show that the rounding errors of a computation under stochastic rounding form a martingale-difference sequence, so the Azuma–Hoeffding inequality gives the $\lambda\sqrt nu$ bounds of the previous subsection **without** assuming independence: stochastic rounding makes the probabilistic analysis a theorem rather than a model. In particular it cannot stagnate in expectation. An update $w\leftarrow w+\Delta$ with $|\Delta|$ below half the spacing at $w$ is lost entirely by round-to-nearest, but under stochastic rounding it moves $w$ to the next representable value with probability $|\Delta|/\mathrm{spacing}$, so the expected change is exactly $\Delta$ and many small updates accumulate correctly on average. This is why stochastic rounding allows weights and optimiser states to be stored in bfloat16 or lower precision without an FP32 master copy (Gupta et al. 2015 for fixed point; current FP8 and FP4 training recipes use it for gradients, Chapter 45). The cost is a random-number draw per rounding and a variance that does not vanish, so stochastic rounding is applied to updates and gradients, not to forward activations.

```python
# Kahan summation, and stochastic rounding against stagnation, both simulated in float16.
def fp_round16_stochastic(x, g):
    """Round float64 values to float16 stochastically: up with probability equal to the fractional distance."""
    lo = x.astype(np.float16)
    lo = np.where(lo.astype(np.float64) > x, np.nextafter(lo, np.float16(-np.inf)), lo)
    hi = np.nextafter(lo, np.float16(np.inf))
    span = hi.astype(np.float64) - lo.astype(np.float64)
    p = np.where(span > 0, (x - lo.astype(np.float64)) / span, 0.0)
    return np.where(g.uniform(size=np.shape(x)) < p, hi, lo)
def fp_kahan_and_sr(seed=602):
    g = np.random.default_rng(seed)
    x = g.uniform(0, 1, 20000).astype(np.float16); exact = math.fsum(x.astype(np.float64))
    s = np.float16(0)
    for v in x: s = np.float16(s + v)
    s_k = np.float16(0); comp = np.float16(0)
    for v in x:
        y = np.float16(v - comp); t = np.float16(s_k + y); comp = np.float16(np.float16(t - s_k) - y); s_k = t
    print(f'float16 sum of 20000 uniforms: recursive rel. error {abs(float(s)-exact)/exact:.2e}, '
          f'Kahan {abs(float(s_k)-exact)/exact:.2e}; float16 unit roundoff {2.0**-11:.2e}')
    # many small updates to a weight of size 1: round-to-nearest stagnates, stochastic rounding does not
    w_rn = np.float16(1.0); w_sr = np.ones(200, np.float16); upd = 1e-4
    for t in range(10000):
        w_rn = np.float16(w_rn + np.float16(upd))
        w_sr = fp_round16_stochastic(w_sr.astype(np.float64) + upd, g)
    print(f'1 + 10000 updates of 1e-4 (exact 2.0): round-to-nearest {float(w_rn):.4f}; stochastic rounding '
          f'mean {w_sr.astype(np.float64).mean():.4f}, sd {w_sr.astype(np.float64).std():.4f} over 200 runs')
fp_kahan_and_sr()
```

In float16 ($u=2^{-11}\approx4.88\times10^{-4}$), recursive summation of 20,000 uniform values has relative error 0.794: the sum stagnates at 2,048, where the spacing is 2 and every addend below 1 rounds away. Kahan summation in the same format has relative error $7.99\times10^{-6}$. A weight of 1 receiving 10,000 updates of $10^{-4}$, below half the float16 spacing of $9.8\times10^{-4}$ at 1, stays at exactly 1.0000 under round-to-nearest; under stochastic rounding, 200 independent runs end with mean 2.0042 and standard deviation 0.0303 against the exact 2.

### Block floating point and microscaled formats

A low-precision format with few exponent bits has a narrow dynamic range, so tensors are stored as small integers or minifloats times a scale. With one scale per tensor, a single outlier fixes the scale for every element. **Block floating point** shares one scale across a block of $b$ consecutive elements. The OCP Microscaling (MX) specification (2023) fixes $b=32$, a scale that is a power of two stored in 8 bits (E8M0), and element formats FP8, FP6 or FP4 (E2M1, whose magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4 and 6). The scale is $2^{\lfloor\log_2\max_{\mathrm{block}}|x|\rfloor-e}$, with $e$ the largest exponent of the element format ($e=2$ for E2M1), so the block maximum maps into the top binade of the element format. NVIDIA's NVFP4 uses blocks of 16 with an FP8 (E4M3) scale and a second per-tensor scale, trading one more scale per 16 elements for a scale that is not restricted to powers of two.

The error analysis follows from the scale. An element $x$ in a block with maximum $M$ is represented on a grid whose spacing near $|x|$ is that of the element format at $|x|/\mathrm{scale}$; for E2M1, elements below a quarter of the scale (half the smallest nonzero element value 0.5) are flushed to zero, which happens to every element more than 16 to 32 times smaller than the block maximum, and an element $2^{-k}M$ keeps only the mantissa bits that remain after the shift. With $m$ mantissa bits, the relative error of the block maximum is at most $2^{-m-1}$ up to the rounding of the scale, while an element $k$ binades below it has relative error up to $2^{k-m-1}$ or is lost. The total error is therefore governed by the **dynamic range within each block**, and smaller blocks reduce it because an outlier spoils only its own block. The costs are the scale storage (8 bits per 32 elements is 0.25 bit per element for MX) and the requirement that hardware apply the scales inside the matrix-multiply pipeline. Rotations that spread outliers across channels before quantisation (Chapter 45) attack the same dynamic-range problem from the other side.

```python
# Block (microscaled) FP4 quantisation: shared power-of-two scales per block versus per tensor.
FP4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6.0])
def fp_quant_fp4(x, block):
    xb = x.reshape(-1, block)
    amax = np.abs(xb).max(axis=1, keepdims=True)
    scale = 2.0 ** (np.floor(np.log2(np.maximum(amax, 1e-30))) - 2)       # MX rule: shared exponent minus emax(E2M1)=2
    y = np.clip(np.abs(xb) / scale, 0, 6.0)
    q = FP4[np.abs(y[..., None] - FP4).argmin(-1)] * np.sign(xb)            # round to nearest representable
    return (q * scale).reshape(x.shape)
def fp_block_quant(seed=603):
    g = np.random.default_rng(seed)
    x = g.standard_normal(4096 * 32)
    x[::997] *= 30                                                         # sparse outliers, as in activations
    for block in (len(x), 1024, 32, 16):
        xq = fp_quant_fp4(x, block)
        rel = np.linalg.norm(xq - x) / np.linalg.norm(x)
        zero = np.mean((xq == 0) & (x != 0))
        name = 'per tensor' if block == len(x) else f'block {block}'
        print(f'FP4 E2M1, {name:10s}: relative error {rel:.4f}; fraction flushed to zero {zero:.4f}')
fp_block_quant()
```

For 131,072 Gaussian values with one element in 997 multiplied by 30, FP4 (E2M1) with a single per-tensor scale has relative error 0.7444 and flushes 99.91 percent of the nonzero values to zero; blocks of 1,024 give 0.4637 (58.97 percent flushed), blocks of 32 give 0.1461 (10.27 percent) and blocks of 16 give 0.1360 (8.18 percent).

**Exercise 6.E1.** A reduction over $n=2^{20}$ float32 values is implemented as 1,024 blocks of 1,024 sequential additions followed by a sequential sum of the block results. What is its worst-case error constant, and how does it compare with sequential and pairwise summation? **Solution.** Each term passes through at most $1023+1023$ additions, so the bound is $\gamma_{2046}\approx2046u\approx1.2\times10^{-4}$, against $\gamma_{2^{20}-1}\approx6.3\times10^{-2}$ for sequential summation and $\gamma_{20}\approx1.2\times10^{-6}$ for pairwise. Under the probabilistic model all three shrink to roughly the square root of their counts times $u$.

**Exercise 6.E2.** An optimiser keeps the Adam second-moment estimate in bfloat16 and updates it with $\beta_2=0.999$. Late in training the estimate stops changing. Why, and what are two fixes? **Solution.** The update adds $(1-\beta_2)(g^2-v)$, a relative change of order $10^{-3}$, while bfloat16's spacing is $2^{-7}\approx7.8\times10^{-3}$ relative, so round-to-nearest discards the update: stagnation. Keeping the state in FP32, or updating it with stochastic rounding (which preserves the expected change), fixes it; a third option is Kahan-style compensation with a second bfloat16 buffer.

**Exercise 6.E3.** Why do MX formats use power-of-two scales, and what accuracy does that cost? **Solution.** A power-of-two scale is applied by adding to the exponent, which is exact and cheap in hardware, and it is stored in 8 bits. The cost is that the block maximum lands anywhere in the top binade of the element format, so up to one bit of the element format's range is wasted on average compared with a scale that maps the maximum exactly to the largest element value; NVFP4's FP8 scale recovers most of that bit at the price of a non-trivial multiply.

## Implementation laboratory

```python
import numpy as np, torch
rng = np.random.default_rng(0)

# Cancellation in the one-pass variance formula, and Welford's algorithm.
x = (1e4 + rng.standard_normal(100_000)).astype(np.float32)
naive = np.mean(x * x, dtype=np.float32) - np.mean(x, dtype=np.float32) ** 2
def welford(values):
    n, mean, m2 = 0, 0.0, 0.0
    for v in values:
        n += 1; d = v - mean; mean += d / n; m2 += d * (v - mean)
    return m2 / n
print("naive float32:", naive, " welford:", welford(x.astype(np.float64)), " true:", x.astype(np.float64).var())

# Summation: a float32 accumulator stalls at 2**24.
s = np.float32(2 ** 24); print(s + np.float32(1.0) == s)   # True: 16777217 is not representable

# Stable binary cross-entropy from logits.
z = torch.tensor([-100.0, -40.0, 0.0, 40.0, 100.0]); y = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0])
naive_bce = -(y * torch.log(torch.sigmoid(z)) + (1 - y) * torch.log(1 - torch.sigmoid(z)))
stable = torch.clamp(z, min=0) - z * y + torch.log1p(torch.exp(-z.abs()))
print(naive_bce, stable, torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none"))

# Evaluate each sigmoid branch only where its exponent is safe.
def stable_sigmoid(values):
    values = np.asarray(values, dtype=np.float64)
    result = np.empty_like(values)
    nonnegative = values >= 0
    result[nonnegative] = 1 / (1 + np.exp(-values[nonnegative]))
    negative_exp = np.exp(values[~nonnegative])
    result[~nonnegative] = negative_exp / (1 + negative_exp)
    return result

with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
    sigmoid_check = stable_sigmoid([-1000, -40, 0, 40, 1000])
assert np.array_equal(sigmoid_check[[0, 2, 4]], [0.0, 0.5, 1.0])
assert np.isclose(sigmoid_check[1], np.exp(-40), rtol=1e-14, atol=0)

# Keep the masked-row policy explicit for attention-style output.
def masked_weights(logits, allowed):
    if not np.any(allowed):
        return np.zeros_like(logits, dtype=np.float64)
    result = np.zeros_like(logits, dtype=np.float64)
    active = np.asarray(logits, dtype=np.float64)[allowed]
    shifted = np.exp(active - active.max())
    result[allowed] = shifted / shifted.sum()
    return result

assert np.array_equal(masked_weights([3, 5], np.array([False, False])), [0, 0])
assert np.array_equal(masked_weights([3, 5], np.array([True, False])), [1, 0])
assert np.allclose(masked_weights([1000, 999], np.array([True, True])),
                   np.array([1.0, np.exp(-1)]) / (1 + np.exp(-1)))

# Softmax overflow in float16 and the max-shift fix.
logits = torch.tensor([10.0, 12.0, 20.0], dtype=torch.float16)
print(torch.exp(logits))                        # exp(12) and exp(20) overflow float16 (max 65504)
shifted = logits - logits.max()
print(torch.exp(shifted) / torch.exp(shifted).sum())

# The quadratic formula: cancellation and its fix.
b, c = 1e8, 1.0
naive_root = (-b + np.sqrt(b * b - 4 * c)) / 2
x1 = (-b - np.sqrt(b * b - 4 * c)) / 2; stable_root = c / x1
print(naive_root, stable_root)                  # the naive root is badly wrong; true ~ -1e-8

# Non-associativity changes reductions.
v = torch.randn(1_000_000, dtype=torch.float32)
print((v.sum() - v[torch.randperm(len(v))].sum()).item())   # usually a nonzero last-bits difference
```

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Numerical questions appear in research-engineer, ML-systems, and quantitative-developer interviews; the best answers give the specific numbers (bits, ranges, thresholds) and then the remedy.

**Q1 (breadth). "Compare float32, float16, bfloat16, and the two FP8 formats. Why did bfloat16 win for training?"** The formats differ in how they split bits between exponent (range) and mantissa (precision). Float32 has 8 exponent bits and 23 explicit mantissa bits: machine epsilon $2^{-23}\approx1.2\times10^{-7}$, maximum about $3.4\times10^{38}$. Float16 has 5 and 10: epsilon $2^{-10}\approx9.8\times10^{-4}$, maximum $65{,}504$, smallest normal $6.1\times10^{-5}$, smallest subnormal $6.0\times10^{-8}$. Bfloat16 has 8 and 7: the same exponent width and minimum positive normal as float32, but a shorter significand and epsilon $2^{-7}\approx7.8\times10^{-3}$, about two to three significant decimal digits. FP8 E4M3 has maximum $448$ and E5M2 has maximum $57{,}344$. Bfloat16 won because training failures come mostly from range (overflowing activations, underflowing gradients), not from precision: its exponent range usually lets training omit loss scaling. Conversion from float32 commonly rounds to the nearest supported value. Its low precision is tolerable because matrix multiplications accumulate in float32 and master weights and optimizer states stay in float32 (Chapter 40). FP8 training uses E4M3 for weights and activations in the forward pass and often E5M2 for gradients, which need range more than precision, with per-tensor or per-block scaling factors.

**Q2 (depth). "In float32, start at zero and add 1.0 a hundred million times. What do you get?"** You get $16{,}777{,}216=2^{24}$. Float32 has 24 significant bits (23 stored plus the implicit leading one), so integers are exact up to $2^{24}$; at that point the spacing between representable numbers is $2$, and $2^{24}+1$ is exactly halfway between two neighbours and rounds to the one with an even mantissa, which is $2^{24}$ itself. Every further addition does nothing. The general lesson is that the absolute rounding error of a running sum grows with the magnitude of the sum, so naive accumulation of many small terms loses them: summing ten million copies of $0.1$ sequentially in float32 gives $1{,}087{,}937$ instead of $10^6$, while NumPy's pairwise summation gives $999{,}989$. Remedies: pairwise (tree) summation, whose error grows like $O(\log n)$ instead of $O(n)$, which is what NumPy and GPU reductions effectively do; Kahan compensated summation, which carries the lost low-order bits in a correction term; or accumulation in a wider type. The same mechanism explains why a tiny learning-rate update applied to a bfloat16 weight can vanish entirely: an update smaller than half the weight's spacing, $2^{-8}\vert w\vert$, rounds to no change, which is why master weights are kept in float32 or updated with stochastic rounding.

**Q3 (math). "Write a numerically stable binary cross-entropy that takes a logit."** For label $y\in\lbrace0,1\rbrace$ and logit $z$, $L=-y\log\sigma(z)-(1-y)\log(1-\sigma(z))$. Using $\log\sigma(z)=-\log(1+e^{-z})$ and $\log(1-\sigma(z))=-z-\log(1+e^{-z})$, $L=(1-y)z+\log(1+e^{-z})$. For large negative $z$ the exponential overflows, so rewrite with $\log(1+e^{-z})=\max(-z,0)+\log(1+e^{-\vert z\vert})$, giving

```math
L=\max(z,0)-zy+\log\left(1+e^{-\vert z\vert}\right),
```

where the last term is computed with `log1p`. This form never overflows and keeps full precision for confident predictions. Computing $\sigma(z)$ first and then the logarithm fails twice: for $z=-100$, $\sigma(z)$ underflows in float32 and the loss becomes infinite, and for $z=40$, $1-\sigma(z)$ rounds to exactly $0$ in float32. This is why frameworks provide `binary_cross_entropy_with_logits` and why models should output logits, not probabilities.

**Q4 (depth). "Why can the same PyTorch training run give different results on the same GPU, and what can you do about it?"** Floating-point addition is not associative: $(a+b)+c$ can differ from $a+(b+c)$ in the last bits, and much more under cancellation. Parallel reductions on GPUs (atomic additions in scatter operations, split-K matrix multiplication, some cuDNN convolution algorithms, `index_add`, embedding backward) sum in an order that depends on thread scheduling, so results differ from run to run. Different batch sizes or kernel choices change the order deterministically. These tiny differences are amplified by the chaotic dynamics of training, so two runs from the same seed diverge visibly after some thousands of steps. Remedies are `torch.use_deterministic_algorithms(True)`, which makes PyTorch use deterministic kernels or raise an error where none exists; setting `CUBLAS_WORKSPACE_CONFIG`; disabling cuDNN benchmarking; and fixing seeds for every random generator, including data-loader workers. Determinism has a speed cost, and it does not make results identical across hardware or library versions. For scientific claims, the right response to nondeterminism is several seeds and a reported spread (Chapter 62), not bitwise reproducibility.

**Q5 (math). "Why is $\mathbb{E}[x^2]-\mathbb{E}[x]^2$ a bad way to compute a variance, and what is better?"** When the mean is large relative to the standard deviation, the two terms are nearly equal and their difference suffers catastrophic cancellation: the relative error of the result is about $\epsilon_{\text{mach}}\thinspace\mathbb{E}[x^2]/\mathrm{Var}(x)$. For data with mean $10^4$ and standard deviation $1$ in float32, the ratio is $10^8$ and the computed variance can be wrong in every digit, or even negative. The two-pass algorithm (compute the mean, then average squared deviations) avoids this, and Welford's one-pass algorithm updates the mean and the sum of squared deviations incrementally with good stability: $\delta=x-\bar x$, $\bar x\leftarrow\bar x+\delta/n$, $M_2\leftarrow M_2+\delta(x-\bar x)$. Welford's method, and its parallel merge formula for combining partial results, is what LayerNorm and BatchNorm kernels use to compute statistics in one pass over memory.

**Q6 (depth). "What is loss scaling, and why is it needed for float16 but not bfloat16?"** In float16 the smallest positive subnormal is about $6\times10^{-8}$, and many gradient values in deep networks are smaller than that, so they flush to zero; mixed-precision studies found a large fraction of activation gradients below float16's normal range. Multiplying the loss by a factor $S$ (for example $2^{16}$) before the backward pass multiplies every gradient by $S$ through the chain rule, shifting them into the representable range; the gradients are divided by $S$ in float32 before the optimizer step. Dynamic loss scaling increases $S$ periodically and halves it and skips the step whenever an overflow (infinity or NaN) is detected. Bfloat16's exponent range equals float32's, so small gradients remain representable (with reduced precision) and no scaling is required. The interview follow-up often concerns gradient clipping in mixed precision: the gradient must be unscaled before clipping by norm, otherwise the threshold is applied to scaled values.

**Q7 (debugging). "Your loss becomes NaN at step 12,000. How do you find the cause?"** First, find the first operation that produces a non-finite value. Check the loss, then gradient norms per parameter, logged every step before the spike; enable `torch.autograd.detect_anomaly()` on a reproduction to get the backward operation that created the NaN; and add hooks that assert finiteness of activations per layer. Common sources are $\log(0)$ from computing probabilities and then their logarithm; division by a variance or norm that is zero (an all-padding sequence, an empty mask, a LayerNorm over a constant vector without $\epsilon$); $\sqrt{0}$ in a backward pass (infinite derivative times zero); overflow of exponentials in float16 (anything above about $11.1$ overflows $e^x$ in float16); attention rows that are entirely masked, so the softmax computes $0/0$; and a learning-rate or data problem that makes weights diverge first. Note that `x != x` is true exactly for NaN, that a single NaN propagates through every reduction, and that with dynamic loss scaling occasional skipped steps are normal while persistent ones indicate a real problem.

**Q8 (depth). "Is $x+1=x$ possible in floating point? For which $x$?"** Yes. In float32 it happens when the spacing between representable numbers at $x$ is at least $2$, which first occurs at $x=2^{24}=16{,}777{,}216$ ($2^{24}+1$ rounds back to $2^{24}$ by round-half-to-even). In float64 the threshold is $2^{53}\approx9\times10^{15}$, in bfloat16 it is $2^8=256$, and in float16 it is $2^{11}=2048$. This matters in practice for counters and indices stored in floating point (a float32 step counter stops increasing after 16.8 million steps), for position indices in rotary embeddings computed in bfloat16, where positions above 256 cannot all be distinguished (a known source of long-context bugs, which is why positions and angles are computed in float32), and for token counts accumulated in low precision.

**Q9 (breadth). "What do `log1p`, `expm1`, and `logaddexp` buy you?"** For small $x$, $\log(1+x)$ computed literally first rounds $1+x$, losing all digits of $x$ below $\epsilon_{\text{mach}}$: in float32, $\log(1+10^{-8})$ computes $\log(1)=0$, while `log1p` returns $10^{-8}$. Similarly $e^x-1$ for small $x$ cancels, and `expm1` keeps full relative precision. `logaddexp(a, b)` computes $\log(e^a+e^b)=\max(a,b)+\mathrm{log1p}(e^{-\vert a-b\vert})$ without overflow and is the building block of log-space dynamic programming: the forward algorithm for HMMs and CTC (Chapters 48 and 52), log-domain Sinkhorn iterations, and accumulating log-probabilities in beam search. These functions turn formulas that are correct on paper into ones that are correct on the machine.

**Q10 (depth). "A tensor has three billion elements and your custom kernel produces garbage for the last part of it. What is a likely cause?"** Integer overflow in index arithmetic. A signed 32-bit integer holds values up to $2^{31}-1\approx2.147\times10^9$, so a linear index computed as `blockIdx.x * blockDim.x + threadIdx.x` in `int`, or a byte offset computed in 32 bits, wraps around for large tensors and reads or writes the wrong memory. PyTorch kernels switch to 64-bit indexing above this size for that reason, and Triton kernels need explicit `tl.int64` casts in offset computations for very large tensors. Related integer pitfalls are the product of dimensions overflowing when computing sizes, and data loaders that store token offsets in int32 for corpora above two billion tokens. The diagnostic is that the failure starts at a size boundary and not at a random place.

**Q11 (depth). "How do you compare two floating-point results in a test?"** Never with equality, except for operations that are exact by design. Use a combined tolerance, $\vert a-b\vert\le\mathrm{atol}+\mathrm{rtol}\thinspace\vert b\vert$, where the relative part handles large values and the absolute part handles values near zero, for which relative error is meaningless. The tolerance should reflect the computation: a dot product of length $n$ in float32 has worst-case relative error of order $n\epsilon_{\text{mach}}$ and typical error of order $\sqrt n\epsilon_{\text{mach}}$ (with random-sign rounding errors), so comparing a bfloat16 GPU kernel against a float64 reference needs a tolerance of a few times $10^{-2}$ in relative terms, while a float32 kernel against float64 needs around $10^{-5}$ to $10^{-6}$. In the laboratory, sequential float32 dot products of length $10^3$ to $10^7$ have errors of only $3\times10^{-8}$ to $10^{-7}$ relative to $\sum_i\vert u_iv_i\vert$, far below the worst-case bound. For kernels, the best reference is a higher-precision computation of the same mathematical result, and the test should report the maximum error and where it occurs, not just pass or fail (Chapter 38).

```python
# Checks for the interview answers of this section.
import numpy as np, torch

# Q1: format properties.
for dt in (torch.float32, torch.float16, torch.bfloat16):
    fi = torch.finfo(dt); print(f"Q1 {str(dt):15s} eps {fi.eps:.3g}  max {fi.max:.4g}  smallest normal {fi.tiny:.3g}")
print("Q1 float16 smallest subnormal:", float(torch.tensor(2.0 ** -24, dtype=torch.float16)))
for name in ('float8_e4m3fn', 'float8_e5m2'):
    if hasattr(torch, name): print(f"Q1 {name} max {torch.finfo(getattr(torch, name)).max}")

# Q2: adding 1.0 repeatedly in float32 stalls at 2^24; pairwise and Kahan do not.
s = np.float32(2 ** 24 - 3)
for _ in range(10): s = np.float32(s + np.float32(1))
print("Q2 running sum from 2^24-3 after 10 additions:", int(s), " 2^24 =", 2 ** 24)
vals = np.full(10_000_000, 0.1, dtype=np.float32)
acc = np.cumsum(vals, dtype=np.float32)[-1]
print("Q2 sequential float32 sum of 1e7 x 0.1:", acc, " pairwise (np.sum):", vals.sum(), " exact:", 1e6)
w = torch.tensor(1.0, dtype=torch.bfloat16); print("Q2 bfloat16 1.0 + 1e-3 =", (w + 1e-3).item(), " spacing at 1:", 2 ** -7)

# Q3: stable BCE with logits.
def bce_stable(z, y): return np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))
with np.errstate(all='ignore'):
    z = np.float32(-100.0); naive = -np.log(np.float32(1) / (np.float32(1) + np.exp(-z)))
    z2 = np.float32(40.0); naive2 = -np.log(np.float32(1) - np.float32(1) / (np.float32(1) + np.exp(-z2)))
print("Q3 naive vs stable, z=-100,y=1:", naive, bce_stable(-100.0, 1), "  z=40,y=0:", naive2, bce_stable(40.0, 0))

# Q4: non-associativity.
a, b, c = np.float32(1e8), np.float32(-1e8), np.float32(1.0)
print("Q4 (a+b)+c =", (a + b) + c, " a+(b+c) =", a + (b + c))

# Q5: naive variance vs Welford in float32.
rng = np.random.default_rng(0); x = (1e4 + rng.standard_normal(100_000)).astype(np.float32)
naive_var = np.mean(x * x, dtype=np.float32) - np.mean(x, dtype=np.float32) ** 2
mean, M2 = np.float32(0), np.float32(0)
for i, xi in enumerate(x[:20000], 1):
    d = xi - mean; mean = np.float32(mean + d / i); M2 = np.float32(M2 + d * (xi - mean))
print("Q5 naive float32 variance:", naive_var, " Welford (first 20k):", M2 / 20000, " float64 reference:", x[:20000].astype(np.float64).var())

# Q6: small gradients flush to zero in float16 but survive with loss scaling or bfloat16.
g = torch.tensor(1e-8)
print("Q6 float16(1e-8):", g.half().item(), " float16(1e-8 * 2^16)/2^16:", (g * 2 ** 16).half().float().item() / 2 ** 16, " bfloat16(1e-8):", g.bfloat16().item())

# Q7: exp overflow threshold in float16; fully masked softmax row gives NaN.
print("Q7 exp(11.08), exp(11.1) in float16:", torch.exp(torch.tensor(11.08, dtype=torch.float16)).item(), torch.exp(torch.tensor(11.1, dtype=torch.float16)).item())
print("Q7 softmax of an all -inf row:", torch.softmax(torch.full((3,), float('-inf')), 0).tolist())

# Q8: x + 1 == x thresholds.
for dt, thr in ((np.float32, 2 ** 24), (np.float64, 2 ** 53), (np.float16, 2 ** 11)):
    print(f"Q8 {dt.__name__}: x+1==x at 2^k-1? {dt(thr - 1) + dt(1) == dt(thr - 1)}; at 2^k? {dt(thr) + dt(1) == dt(thr)}")
print("Q8 bfloat16: 255+1 == 255?", (torch.tensor(255., dtype=torch.bfloat16) + 1).item() == 255, " 256+1 == 256?", (torch.tensor(256., dtype=torch.bfloat16) + 1).item() == 256)

# Q9: log1p.
print("Q9 float32 log(1+1e-8):", np.log(np.float32(1) + np.float32(1e-8)), " log1p:", np.log1p(np.float32(1e-8)))

# Q10: int32 overflow of a linear index.
print("Q10 int32 3e9 index wraps to:", np.array([3_000_000_000], dtype=np.int64).astype(np.int32)[0])

# Q11: float32 dot-product error grows with length (relative to the sum of |terms|).
for n in (10 ** 3, 10 ** 5, 10 ** 7):
    u = rng.standard_normal(n); v = rng.standard_normal(n)
    exact = np.dot(u, v); f32 = np.cumsum((u.astype(np.float32) * v.astype(np.float32)), dtype=np.float32)[-1]
    print(f"Q11 n={n:>8}: sequential float32 error / sum|u_i v_i| = {abs(f32 - exact) / np.sum(np.abs(u * v)):.1e}")
```

## Exercises

**Exercise 6.1.** What is the smallest positive integer that cannot be represented exactly in float16, in bfloat16, and in float32?

*Solution.* With $p$ bits of precision, all integers up to $2^p$ are exact and $2^p+1$ is not. Float16: $2^{11}+1=2049$. Bfloat16: $2^8+1=257$. Float32: $2^{24}+1=16{,}777{,}217$.

**Exercise 6.2.** An attention score is computed as $q^\top k/\sqrt{d}$ in float16 with $d=128$, and every entry of $q$ and $k$ is about 30. Does anything overflow?

*Solution.* The dot product is about $128\cdot900=115{,}200$, which overflows float16 (maximum 65,504) before the division by $\sqrt{128}\approx11.3$. Scaling $q$ by $1/\sqrt d$ before the product, or accumulating in float32 (as tensor cores do), avoids it. Growth of $q$ and $k$ norms during training is a known instability that QK-normalization addresses.

**Exercise 6.3.** Show that $\max(z,0)-zy+\log(1+e^{-|z|})$ equals the binary cross-entropy $-y\log\sigma(z)-(1-y)\log(1-\sigma(z))$.

*Solution.* The binary cross-entropy simplifies to $(1-y)z+\log(1+e^{-z})$. For $z\ge0$ this is the stated form. For $z<0$, use $\log(1+e^{-z})=-z+\log(1+e^{z})=-z+\log(1+e^{-|z|})$, giving $-zy+\log(1+e^{-|z|})$, which is again the stated form since $\max(z,0)=0$.

**Exercise 6.4.** A model is trained in bfloat16 with no master weights. A weight of magnitude 1 receives Adam updates of magnitude $10^{-3}$. What happens, and what is the fix?

*Solution.* The bfloat16 spacing at 1 is $2^{-7}\approx0.0078$, so updates below about $0.0039$ round to zero and the weight never changes. Keep float32 master weights, use stochastic rounding, or use Kahan-compensated updates in the optimizer.

**Exercise 6.5.** Why can the same training script give slightly different losses when run on 8 GPUs versus 16, with the same seed and global batch?

*Solution.* Gradient all-reduces sum in a different order, and different per-device batch shapes can select different kernels, so floating-point sums differ in their last bits; the nonlinear training dynamics amplify these differences. Data ordering across ranks may also differ unless the sampler is designed to produce the same global batches.

**Exercise 6.6.** Merge two Welford summaries: $(n_a,\mu_a,M_a)=(3,2,2)$ for the data $\lbrace1,2,3\rbrace$ and $(n_b,\mu_b,M_b)=(2,10,2)$ for $\lbrace9,11\rbrace$. Verify against the direct computation.

*Solution.* $n=5$, $\delta=8$, $\mu=2+8\cdot\frac25=5.2$, $M=2+2+64\cdot\frac{6}{5}=80.8$, variance $80.8/5=16.16$. Directly: the mean of $\lbrace1,2,3,9,11\rbrace$ is $26/5=5.2$, and the sum of squared deviations is $17.64+10.24+4.84+14.44+33.64=80.8$.

## Fundamentals and follow-up

### Floating-point evaluation and cancellation

**Fundamentals.** The sum of two positive floating-point numbers should be positive in ordinary finite arithmetic. Why can $10^{16}+1$ nevertheless equal $10^{16}$ in binary64?

**Follow-up.** Derive an overflow-resistant expression for $\log(e^a+e^b)$ for finite real inputs $a$ and $b$. Evaluate it approximately at $a=1000$, $b=999$.

### Worked solutions

**Fundamentals.** Representable numbers are spaced two units apart around $10^{16}$. The exact sum is halfway between two representable values. Round-to-nearest, ties-to-even selects $10^{16}$ in this case, so the increment disappears.

**Follow-up.** Let $m=\max(a,b)$. Factoring out $e^m$ on paper gives $m+\log(e^{a-m}+e^{b-m})$. In code the shifted exponentials are at most one, and one is exactly one. For the given inputs, compute $1000+\log(1+e^{-1})\approx1000.3133$. A stable implementation can use $m+\mathop{\mathrm{log1p}}\nolimits (e^{-|a-b|})$ over this finite-input domain.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Goldberg, "What every computer scientist should know about floating-point arithmetic" (ACM Computing Surveys, 1991), is the classic introduction; Higham, *Accuracy and Stability of Numerical Algorithms*, is the reference for error analysis, summation, and the variance algorithms. Micikevicius et al., "Mixed precision training" (ICLR 2018), introduced FP16 training with loss scaling and master weights; Micikevicius et al., "FP8 formats for deep learning" (2022), define E4M3 and E5M2; the OCP Microscaling Formats specification (2023) defines the MX formats. The PyTorch documentation on automatic mixed precision and on reproducibility gives current API details.
