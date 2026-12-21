# Model compression: distillation, quantization, pruning, and low rank

A model that fits on one accelerator may still need too much time to read its weights for each generated token. Another model may be fast enough but too large to download to a phone. Both can benefit from compression, but those goals lead to different choices. We will compare training a smaller student, using fewer bits per value, removing parameters, and replacing a weight matrix with smaller factors. In each case we will ask what changes in the model's outputs and what changes in the runtime cost.

## The deployment cost model

Compression targets a cost. That cost may be memory capacity (does the model fit on the device?), memory bandwidth (bandwidth-bound decoding reads every weight per step; Chapter 44), compute (compute-bound prefill or large batches), energy, or download size. Different methods address different costs. Weight-only INT4 quantization cuts memory and bandwidth by about four, with no change in FLOPs. Pruning 50% of weights without hardware support for the sparsity pattern changes nothing at run time. Distillation into a smaller architecture reduces everything. The first questions are therefore which resource is binding and what hardware and kernels will run the result. Quality must be measured on the deployment distribution: long-context retrieval, reasoning, multilingual text, and calibration, not only average perplexity, can degrade while perplexity barely moves.

## Knowledge distillation

### Soft targets and temperature

Consider an image labelled 3 that also resembles an 8. The hard label says which answer is correct. A teacher that gives 3 and 8 high scores and 7 a much lower score supplies additional information about this particular input. A *logit* is one of those unnormalized scores. Let $z_i^T$ and $z_i^S$ be the teacher's and student's logits for class $i$, and let $V$ be the number of classes. At temperature $\tau>0$, divide the logits by $\tau$, exponentiate and normalize:

```math
p_i^T=\frac{e^{z_i^T/\tau}}{\sum_j e^{z_j^T/\tau}},
\qquad
p_i^S=\frac{e^{z_i^S/\tau}}{\sum_j e^{z_j^S/\tau}}.
```

Larger $\tau$ moves the probabilities toward uniform. The relative scores remain, but the wrong classes receive enough probability to influence the student's update. In the distillation term, the teacher is fixed. With true class $y$ and mixture weight $\lambda\in[0,1]$, one objective combines the ordinary hard-label loss $`-\log\mathrm{softmax}(z^S)_y`$ with the temperature-scaled divergence from teacher to student:

```math
\mathcal L=(1-\lambda)\big[-\log\mathrm{softmax}(z^S)_y\big]
   +\lambda\tau^2\sum_i p_i^T\log\frac{p_i^T}{p_i^S}.
```

The hard-label term uses temperature one. The second term uses the softened probabilities on both sides. A teacher can also be wrong about which classes are plausible. The mixture weight controls how much those errors and the extra information enter the training objective. [Hinton, Vinyals and Dean, §2](https://arxiv.org/abs/1503.02531).

**Where the temperature factor comes from.** Expand the logarithm in the student distribution. Then $\log p_j^S=z_j^S/\tau-\log\sum_k e^{z_k^S/\tau}$. The first term contributes $1/\tau$ when differentiating with respect to the same logit, and zero otherwise. The derivative of the logarithm of the sum is $p_i^S/\tau$. The teacher probabilities sum to one, so differentiating the divergence gives

```math
\begin{aligned}
\frac{\partial}{\partial z_i^S}\sum_j p_j^T\log\frac{p_j^T}{p_j^S}
&=-\sum_jp_j^T\frac{\mathbf 1_{j=i}-p_i^S}{\tau}\\
&=\frac{p_i^S-p_i^T}{\tau}.
\end{aligned}
```

There is another factor of $1/\tau$ at large temperature. To see it, subtract the mean logit $\bar z=V^{-1}\sum_i z_i$ before applying the softmax. This common shift cancels between numerator and denominator. For fixed logits and large $\tau$, $e^{(z_i-\bar z)/\tau}=1+(z_i-\bar z)/\tau+O(\tau^{-2})$. The linear terms sum to zero, so the denominator is $V+O(\tau^{-2})$ and $p_i=1/V+(z_i-\bar z)/(V\tau)+O(\tau^{-2})$. Therefore

```math
\tau^2\frac{\partial\mathrm{KL}}{\partial z_i^S}
\longrightarrow
\frac{(z_i^S-\bar z^S)-(z_i^T-\bar z^T)}{V}.
```

This is the gradient of half the mean squared difference between the two centered logit vectors. The derivative through the student's mean makes no extra term because those centered differences sum to zero. The $\tau^2$ factor compensates for the high-temperature decay. The balance between the two losses can still vary at finite temperature.

For a concrete case, take two classes with teacher logits $(2,0)$ and student logits $(0,0)$. At temperature one, the teacher puts about 0.881 on the first class, the student puts 0.5 there, and the divergence gradient for the student's first logit is about $-0.381$. At temperature two the teacher probability falls to about 0.731, so the raw gradient is $(0.5-0.731)/2\approx-0.116$. Multiplying by $2^2$ gives about $-0.462$. As temperature rises it tends to $-0.5$, the value given by the centered logits.

### Variants

**Feature distillation** matches intermediate representations through a learned projection (FitNets), and attention or relation distillation matches attention maps or pairwise similarity structure (TinyBERT, MiniLM). **Sequence-level distillation** for generation trains the student on the teacher's beam-search or sampled outputs instead of per-token distributions (Kim and Rush, 2016). This is what most "distillation from a stronger model" into a chat model means: supervised fine-tuning on teacher generations. **Top-$`k`$ logit distillation** stores only the teacher's top-$`k`$ probabilities per position to cut storage when distilling large vocabularies offline. **On-policy distillation** (GKD; Agarwal et al., 2024) evaluates the divergence on sequences sampled from the student itself, correcting the train–test mismatch that arises when the student only ever sees teacher-generated prefixes. It can use reverse KL, which is mode-seeking, instead of forward KL, which is mass-covering (Chapter 3), to keep a small student from spreading probability over outputs it cannot model well.

**What happens to teacher mass outside the cached classes?** Suppose the teacher's top two probabilities are 0.6 and 0.25. The other classes carry 0.15. Renormalizing the two stored probabilities to $(0.6/0.85,0.25/0.85)$ changes the training target to the distribution conditional on those two classes. If the student is instead meant to match the total mass on the rest, keep a third “other” bucket with mass 0.15. Give the student bucket the sum of its probabilities across omitted classes. The bucket target constrains overall outside mass. It discards the teacher's relative preferences within that bucket. A teacher ensemble has another choice to make: averaging normalized probabilities gives the expected distribution of a uniformly sampled teacher, whereas averaging logits and then applying softmax gives a renormalized geometric mean of the teacher probabilities at the same temperature. State which target the student learns.

**Other teacher signals.** A policy can be distilled by matching the teacher's action probabilities in states the student visits. A planner can supply a chosen move, a distribution over moves from search, or an estimate of their values. These teach different functions, so define the target before choosing a loss. With self-distillation, a teacher of the same architecture or a saved earlier checkpoint can still supply smoother targets. To test its benefit, compare with continuing training for the same number of updates under the original loss.

**When distillation is the wrong tool.** If the student lacks the capacity to represent the teacher's function, distillation cannot close the gap. If the teacher is miscalibrated or wrong on the deployment distribution, the student inherits its errors. Generating teacher outputs can dominate the cost. Report the student trained on hard labels alone with the same compute as a baseline, because part of a reported gain may come from more training rather than from the teacher.

## Quantization

### Uniform affine quantization

A uniform affine quantizer chooses a fixed grid of real numbers and stores the index of the nearest grid value. Let $q_{\min}$ and $q_{\max}$ be the smallest and largest available integer codes. Let $s>0$ be their spacing in real units and $z$ an integer zero point, the code that decodes to zero. Encoding and decoding are

```math
q=\mathop{\mathrm{clip}}\nolimits \big(\mathop{\mathrm{round}}\nolimits (x/s)+z,\ q_{\min},q_{\max}\big),
\qquad \hat x=s(q-z).
```

The round operation chooses the nearest integer using a stated rule for ties. Clipping replaces a code below $q_{\min}$ by $q_{\min}$ and one above $q_{\max}$ by $q_{\max}$. Dividing by $s$ expresses the input in grid steps, and adding $z$ moves the zero of the grid to the stored code.

To set a target interval $[\alpha,\beta]$ with $\alpha< \beta$, expand it to include zero if the observed calibration values are all positive or all negative. For that expanded interval, choose $s=(\beta-\alpha)/(q_{\max}-q_{\min})$. If all $2^b$ codes are used, the denominator is $2^b-1$. Making $\alpha$ land exactly at $q_{\min}$ would require $z=q_{\min}-\alpha/s$. To make zero exactly representable, we round $z$ to an integer and keep it inside the allowed code range. When calibration includes zero and rounding does not move the ideal $z$ out of that range, the represented endpoints may shift by up to half a step. For symmetric signed quantization, a common choice is $z=0$ and code range $[-Q,Q]$ with $Q=2^{b-1}-1$, so $s=\beta/Q$ for a range $[-\beta,\beta]$. This uses one fewer code than the full signed integer range and avoids an extra negative level.

**Quick exercise.** With unsigned two-bit codes $0,1,2,3$ and desired range $[-1,2]$, find $s$ and $z$. What do $0.6$ and $2.8$ become after encoding and decoding?

**Solution.** The range covers three units and there are three steps, so $s=1$. The zero point is $0-(-1)/1=1$. For $0.6$, rounding gives one and adding the zero point gives code $2$, which decodes to $1$. For $2.8$, rounding gives three and adding the zero point gives four. Clipping to code $3$ makes it decode to $2$. The first error is ordinary rounding. The second includes saturation at the top of the grid.

**Granularity.** One scale may cover a whole tensor (per-tensor), each output channel (per-channel, the standard for weights), each token (per-token, natural for activations whose rows vary in magnitude), or each group of $g$ consecutive elements along the reduction dimension (per-group, for example $g=128$, standard for 4-bit weights). Finer granularity reduces error and costs storage for scales and more complex kernels: per-group scales must be applied inside the reduction loop. Scales of per-channel weights and per-token activations factor out of the dot product and are applied in the epilogue.

### Turning integer codes into a dot product

The calibration policy and the deployed rounding rule are part of the representation. For an all-zero calibration tensor the observed interval has zero width. The scale formula would return zero and make $x/s$ undefined. An implementation can choose any positive fallback scale and a valid code for zero, then encode the zeros exactly. A constant positive tensor, such as a channel containing only 2, can use the interval $[0,2]$ instead. For unsigned two-bit codes, $s=2/3$ and $z=0$, so both zero and the constant decode exactly. A negative constant can use the interval from that value to zero.

Under round-to-nearest with ties going to the even integer, adding an odd zero point before rounding can change the code at a half step. With $s=0.5$, $z=1$ and $x=0.25$, the encoding in this chapter rounds $x/s=0.5$ to 0 and then adds 1. Rounding $x/s+z=1.5$ instead gives 2. Agree on the order with the runtime and test boundary values. [Jacob et al., §2.2–2.3](https://arxiv.org/abs/1712.05877).

Now let $q^x_j$ and $q^w_j$ be the integer codes of activation $x_j$ and weight $w_j$. If the activation vector and weight row have respective scales $s_x,s_w$ and zero points $z_x,z_w$, then the dot product between their decoded values is

```math
s_xs_w\sum_{j=1}^d(q_j^x-z_x)(q_j^w-z_w).
```

For a quantized activation $(2,0)$ with scale $0.5$ and zero point $1$, the decoded values are $(0.5,-0.5)$. For weight codes $(3,2)$ with scale $0.25$ and zero point $2$, the decoded row is $(0.25,0)$. The centered integer products sum to $1\cdot1+(-1)\cdot0=1$, and the scale product is $0.125$, which matches the decoded dot product. Multiplying the raw codes would give $2\cdot3+0\cdot2=6$. The zero-point subtraction accounts for the translation of each grid.

If the scales are constant over the entire dot product, accumulate the centered code products first and apply $s_xs_w$ once at the end. With different scales on groups along the reduction dimension, compute and scale each group's sum before combining the groups. Accumulator width also matters. Signed 8-bit codes with zero point zero can produce products as large as $128^2$. A 4,096-term sum can reach $67{,}108{,}864$, beyond signed 16-bit range but within a signed 32-bit accumulator. For unsigned codes with nonzero zero points, work out the bound using the largest centered code. The exact rounding and saturation at the final output depend on the target representation.

### Quantization noise and SQNR

When no clipping is needed, rounding to the nearest grid point gives an error $e=\hat x-x$ no greater than $s/2$ in magnitude. A common model takes this error to be uniformly spread across the interval $[-s/2,s/2]$. It is a useful approximation when the input density varies little across an individual grid cell and many cells contribute. A tensor concentrated on a few grid points can have a very different error distribution.

The uniform error has mean zero by symmetry. Its variance is its second moment, and its density on the interval is $1/s$. Thus

```math
\mathop{\mathrm{Var}}\nolimits (e)=\frac1s\int_{-s/2}^{s/2}u^2\,du
=\frac1s\cdot\frac{2(s/2)^3}{3}=\frac{s^2}{12}.
```

Now assume a centered signal with variance $\sigma_x^2$ and a symmetric range $[-\beta,\beta]$ with a number of intervals close to $2^b$. For many levels, $s\approx2\beta 2^{-b}$. Ignoring clipping, the signal-to-quantization-noise ratio and its value in decibels are

```math
\mathrm{SQNR}=\frac{\sigma_x^2}{s^2/12}
\approx\frac{3\sigma_x^2}{\beta^2}\,2^{2b},
\qquad
10\log_{10}\mathrm{SQNR}\approx6.02b+10\log_{10}\frac{3\sigma_x^2}{\beta^2}.
```

One extra bit approximately halves the step at the same range and quarters the modeled error variance, giving $10\log_{10}4\approx6.02$ dB. Increasing $\beta$ makes the roundoff coarser, while reducing the number of inputs that fall outside the grid. In practice the calibration objective measures the consequences of both roundoff and clipping.

**Propagation through a layer.** For $y=Wx$ with independent zero-mean weight errors of variance $\sigma_e^2$, the output error $\Delta y=\Delta Wx$ has variance $\sigma_e^2\Vert x\Vert^2$ per output. The output error therefore depends on the activations, not only on the weights. Large-magnitude input channels amplify the weight errors in the columns they multiply. That observation motivates every data-aware method below: the cost of a weight error is measured by its effect on the layer's outputs on real inputs, $\Vert(W-\hat W)X\Vert_F^2$.

### Post-training quantization of LLM weights

**GPTQ.** For one layer with calibration inputs $X\in\mathbb{R}^{d\times n}$ (columns are tokens), minimizing $\Vert WX-\hat WX\Vert_F^2$ over quantized $\hat W$ decomposes over the rows of $W$, each a quadratic with Hessian $H=2XX^\top$. The Optimal Brain Surgeon framework (Hassibi and Stork, 1993) gives the optimal compensation when one coordinate $q$ of a row $w$ is forced to the value $\mathrm{quant}(w_q)$. Minimizing $\frac12\delta^\top H\delta$ subject to $e_q^\top\delta=\mathrm{quant}(w_q)-w_q$ with a Lagrange multiplier gives

```math
\delta=-\frac{w_q-\mathrm{quant}(w_q)}{[H^{-1}]_{qq}}\thinspace H^{-1}e_q,\qquad\Delta\text{loss}=\frac{\big(w_q-\mathrm{quant}(w_q)\big)^2}{2[H^{-1}]_{qq}}.
```

The remaining unquantized weights absorb the error of the quantized one, in proportion to their correlation through $H^{-1}$. GPTQ (Frantar et al., 2023) quantizes columns in a fixed order for all rows at once, which shares $H^{-1}$ across rows. It updates the inverse Hessian of the remaining columns by Gaussian elimination, which is equivalent to reading rows of the upper Cholesky factor of $H^{-1}$, processes columns in blocks for memory efficiency, and adds a small dampening $\lambda I$ to $H$ for numerical stability. It quantizes a 175B model to 3 or 4 bits in a few GPU hours. The laboratory implements the column loop.

**AWQ.** Activation-aware weight quantization (Lin et al., 2024) observes that a small fraction of weight channels, those multiplying large activations, matter most. It scales those input channels of $W$ up by a factor $s_j$ before quantization (and divides the activations by $s_j$, folding the division into the previous operation), which reduces their relative rounding error. A grid search chooses $s_j=\bar a_j^\alpha$ from the mean activation magnitudes to minimize output error. No weights are updated by optimization, which makes it fast and robust to overfitting the calibration set.

**Why 4-bit is not 4× faster.** Weight-only INT4 reduces weight traffic by about four relative to FP16. However, unpacking, applying scales, and converting to the tensor-core input format add instructions, and at large batch sizes the GEMM is compute-bound, so the benefit disappears or reverses (Chapter 39). Speedups must be measured with the actual kernels, batch sizes, and sequence lengths.

### Activation quantization and outliers

Quantizing activations to INT8 or FP8 as well (W8A8) speeds up compute-bound GEMMs. LLM activations, however, contain **outlier channels**: a few hidden dimensions with magnitudes 10 to 100 times larger than the rest, consistently across tokens, emerging at scale (Dettmers et al., 2022). With per-tensor scaling, the outliers set the range, and every other channel is quantized with a step far larger than its values, so most of the signal is lost. Per-channel activation scales would fix this, but they do not factor out of the GEMM's reduction dimension. Remedies include LLM.int8()'s mixed-precision decomposition (outlier channels in FP16, the rest in INT8) and **SmoothQuant** (Xiao et al., 2023). SmoothQuant uses the identity $XW=(X\thinspace \mathrm{diag}(s)^{-1})(\mathrm{diag}(s)W)$ to migrate difficulty from activations to weights, choosing per-input-channel factors

```math
s_j=\frac{\max|X_{:,j}|^\alpha}{\max|W_{j,:}|^{1-\alpha}},
```

with $\alpha\approx0.5$, so that activation outliers shrink and the corresponding weight rows grow. Both become easy to quantize per tensor or per channel. The division of activations is folded into the preceding layer norm's parameters, so it costs nothing at run time. Rotation-based methods (QuaRot, SpinQuant) multiply activations and weights by orthogonal matrices (for example Hadamard transforms), which spreads outliers across all channels while leaving the product unchanged. This is the same "incoherence processing" idea used by FP8 attention (Chapter 39).

**Sensitive components.** Embeddings, the output projection, layer norms, softmax, and the first and last layers are usually kept in higher precision. Residual connections accumulate errors across layers, so per-layer errors that look small can compound. The KV cache can be quantized separately (Chapter 44).

**When a scale is fitted.** A static activation scale is calculated from a calibration sample and reused at inference. The cost of learning the range is paid before deployment; a test distribution with larger values can cause clipping. Dynamic scaling re-estimates the range for a tensor, token or group at runtime. It can adapt to varying magnitude, while adding a reduction and scale calculation to the execution path. Test both on the same captured activations, including an outlier token and an all-zero row. If most errors in a layer shift its outputs in one direction, a simple calibration correction can add back their estimated mean. With $e(x)=Wx-\hat W x$, adding $\mathbb E_{\mathrm{cal}}[e(x)]$ to the compressed layer's bias cancels the average calibration error. It leaves variation between inputs and need not cancel the deployment mean when input statistics change.

### Quantization-aware training

Quantization-aware training (QAT) inserts fake quantization (quantize then dequantize) in the forward pass so that the network learns weights robust to rounding. Rounding has zero derivative almost everywhere, so the backward pass uses the **straight-through estimator**: it treats $\partial\hat x/\partial x$ as 1 inside the clipping range and 0 outside. That is biased, but it works in practice. Learned step sizes (LSQ) make the scale a trainable parameter with its own STE-based gradient. QAT recovers most of the accuracy lost at 4 bits and below, at the cost of a training run. For LLMs, short QAT or distillation-based recovery after PTQ is common.

### QLoRA

QLoRA (Dettmers et al., 2023) fine-tunes a frozen 4-bit base model by training LoRA adapters (Chapter 35) in BF16. Gradients flow through the dequantized base weights. Three ingredients make it work. **NF4** is a 4-bit data type whose 16 levels are quantiles of a standard normal, which is information-theoretically suited to normally distributed weights with per-block absolute-max scaling (blocks of 64). **Double quantization** quantizes the per-block FP32 scales themselves to 8 bits, saving about 0.37 bits per parameter. **Paged optimizers** move optimizer states to CPU memory under pressure. A 65B model can then be fine-tuned on one 48 GB GPU.

## Pruning

### Criteria

**Magnitude pruning** removes the weights with the smallest $|w|$, layer-wise or globally. Global thresholds can remove whole layers when weight scales differ between them, so layer-wise pruning is safer for Transformers. **Curvature-based pruning** estimates the loss increase from removing weight $q$ with a second-order Taylor expansion. Optimal Brain Damage (LeCun et al., 1990) assumes a diagonal Hessian, $\Delta\mathcal{L}\approx\frac12H_{qq}w_q^2$. Optimal Brain Surgeon uses the full inverse Hessian, $`\Delta\mathcal{L}=w_q^2/(2[H^{-1}]_{qq})`$, and updates the remaining weights to compensate, which is the same formula as GPTQ with the target value 0. **SparseGPT** (Frantar and Alistarh, 2023) applies this column by column at scale, pruning LLMs to 50% unstructured sparsity in one shot with little perplexity increase. **Wanda** (Sun et al., 2024) uses the score $|W_{ij}|\cdot\Vert X_{j,:}\Vert_2$, the weight magnitude times the norm of the input feature it multiplies, compared within each output row. That is the diagonal approximation to the layer-output criterion, it needs no weight update, and it captures the outlier-feature effect that pure magnitude pruning misses. Movement pruning (Sanh et al., 2020) scores weights by $-w\thinspace \partial\mathcal{L}/\partial w$ during fine-tuning, keeping weights that move away from zero.

### Structure and speed

Unstructured sparsity gives the best quality at a given sparsity, but sparse kernels beat dense ones only at very high sparsity (often above 90%), because of indexing overhead and irregular memory access, and storing indices costs memory. **Semi-structured 2:4 sparsity** (two nonzeros in every group of four along the reduction dimension) is accelerated by sparse tensor cores since Ampere, giving up to 2× GEMM throughput, at a quality cost larger than unstructured 50%. **Structured pruning** removes whole neurons, attention heads, channels, or layers and produces a smaller dense model that runs fast everywhere. Its quality loss is larger, and it needs recovery fine-tuning or distillation (Sheared-LLaMA and Minitron prune width and depth and then distill). Dependencies must be respected: removing an MLP neuron removes a column of the first projection and a row of the second, and removing a head removes slices of $Q$, $K$, $V$, and the output projection, which must remain consistent with GQA groups. Depth pruning, which removes whole layers, is attractive because later layers of LLMs are often redundant by similarity measures, and it gives proportional latency savings.

Two masks with the same sparsity can lead to different kernels. Consider a row of eight weights, divided into adjacent groups of four along the input reduction. The mask $(1,1,0,0\mid1,0,1,0)$ keeps two weights in each group. The mask $(1,1,1,1\mid0,0,0,0)$ also keeps four weights but violates that 2:4 pattern. Only the first is a candidate for a kernel requiring exactly two nonzeros per group. It still needs the required dtype, shape alignment and hardware support. The compressed representation must also store enough metadata to recover which two positions remain. Check the packed bytes and actual executed operator before promising capacity or speed savings.

**The lottery ticket hypothesis** (Frankle and Carbin, 2019) observed that dense networks contain sparse subnetworks that, trained from their original initialization, match the dense network's accuracy. Finding them requires training first, and at scale "rewinding" to an early checkpoint rather than to initialization is needed. It is a scientific finding about trainability rather than a practical compression method.

## Low-rank factorization and weight sharing

By the Eckart–Young–Mirsky theorem, the best rank-$`r`$ approximation of $W=U\Sigma V^\top$ in the Frobenius and spectral norms is the truncated SVD $W_r=U_r\Sigma_rV_r^\top$, with Frobenius error $\big(\sum_{i>r}\sigma_i^2\big)^{1/2}$ (Chapter 1). Replacing an $m\times n$ matrix by $U_r\Sigma_r\in\mathbb{R}^{m\times r}$ and $V_r^\top\in\mathbb{R}^{r\times n}$ reduces parameters and FLOPs when $r< mn/(m+n)$. Trained weight matrices of LLMs are often close to full rank, so plain SVD compression degrades quality quickly. Activation-aware variants minimize $\Vert(W-\hat W)X\Vert$ instead, using the SVD of $WX$ or whitened inputs, which works better because activations occupy a low-dimensional subspace. Low rank is more effective as a fine-tuning parameterization (LoRA) than as compression of pretrained weights. **Weight sharing** clusters weights into $k$ centroids and stores indices (Deep Compression). That compresses storage but needs lookup kernels. **Embedding compression** factors the large embedding matrix (ALBERT) or hashes vocabulary entries into a smaller table.

## Combining and evaluating methods

Order matters. Distillation and structured pruning change the architecture and need training, so they come first. Quantization comes last, applied to the final weights and calibrated on deployment-like data. Pruning before quantization lets quantization ranges adapt to the remaining weights. Quality recovery by fine-tuning or distillation after aggressive compression is standard. Report the compression ratio and the measured speedup separately, with the hardware, kernels, batch sizes, and sequence lengths, and report quality on tasks that stress the capabilities at risk (long context, reasoning, code, multilingual) with confidence intervals (Chapter 11). Quantized models should also be checked for changes in safety behaviour and calibration, which average metrics can miss.

## Mechanisms in depth: worked numbers for compression decisions

The formulas above become interview answers when they are turned into numbers: how wide the clipping range should be, how many bits a "4-bit" model really uses, how fast decoding can possibly get, and how much error compensation saves. This section works through those calculations and the conditions under which they hold.

### Choosing the clipping range for a Gaussian

For a signal $x\sim\mathcal N(0,1)$ quantized symmetrically on $[-\beta,\beta]$ with $b$ bits, the mean-squared error has two parts. Inside the range, rounding contributes about $s^2/12$ with $s=2\beta/(2^b-1)$, weighted by the probability of falling inside. Outside, clipping contributes $2\int_\beta^\infty(x-\beta)^2\varphi(x)\thinspace dx$. The first term grows like $\beta^2$; the second falls quickly as $\beta$ grows. Minimizing numerically gives an optimal $\beta$ near $2.5\sigma$ at 4 bits and near $4\sigma$ at 8 bits (the executable check below computes both). At 4 bits, using the range $\pm4\sigma$ instead of the optimum roughly doubles the error, because the step size is so large that rounding error dominates; at 8 bits the steps are fine enough that the cost of a generous range is small.

Two lessons follow. Lower bit widths call for more aggressive clipping, so calibration matters more at 4 bits than at 8. And the optimal range depends on the tails: for heavy-tailed weights or activations, the maximum is a poor range estimate, and percentile or MSE-based calibration typically clips far inside it. The uniform-noise model itself assumes the signal varies over many steps; at 2 or 3 bits, or for nearly constant inputs, the rounding error is correlated with the signal and the $s^2/12$ formula is only a rough guide.

### Stochastic rounding is unbiased but noisier

Round-to-nearest maps $x$ between grid points $k s$ and $(k+1)s$ deterministically. Stochastic rounding rounds up with probability $f=x/s-k$, the fractional position, so

```math
\mathbb E[\hat x]=(1-f)ks+f(k+1)s=x,\qquad
\mathrm{Var}[\hat x]=f(1-f)s^2.
```

Averaged over a uniform fractional position, the variance is $s^2/6$, twice the $s^2/12$ mean-squared error of round-to-nearest. Stochastic rounding is therefore worse for storing a fixed weight, but it matters when many small updates are accumulated in low precision. If an update is smaller than half a step, round-to-nearest discards it every time, and the parameter never moves; stochastic rounding preserves its expected effect. This is why low-precision optimizer states and some FP8 training recipes use stochastic rounding or keep a higher-precision master copy (Chapter 40).

### Integer and floating-point formats spend precision differently

An INT8 grid has uniform absolute spacing, so its *relative* error is large for small values and small for values near the range limit. A floating-point format has roughly uniform relative spacing: with $m$ mantissa bits, every value in its normal range has relative rounding error at most $2^{-(m+1)}$. FP8 E4M3 has three mantissa bits, so a relative error of at most $1/16$ across a dynamic range of about $2^{17}$; E5M2 has two mantissa bits, a relative error up to $1/8$, and a much wider range, which is why it is preferred for gradients. For a Gaussian-like weight distribution concentrated near zero, INT8 with a well-chosen scale usually has lower mean-squared error than E4M3; for distributions spanning several orders of magnitude, floating point degrades more gracefully. NF4 takes a third approach: its sixteen levels are placed at quantiles of a normal distribution, so each level is used about equally often for Gaussian weights.

### Counting the real bits per weight

A group-wise 4-bit format stores, for each group of $g$ weights, a scale and possibly a zero point. With an FP16 scale and $g=128$, the cost is $4+16/128=4.125$ bits per weight; adding a 4-bit zero point per group adds about $0.03$. With $g=32$, the scale alone costs $0.5$ bits, so the format is effectively 4.5-bit. QLoRA's double quantization makes the same calculation for NF4 with blocks of 64: an FP32 scale per block costs $32/64=0.5$ bits per weight, while quantizing those scales to 8 bits in groups of 256 costs $8/64+32/(64\cdot256)\approx0.127$ bits, a saving of about $0.373$ bits per weight. On a 65-billion-parameter model that saving is about 3 GB. Embedding and output layers kept at 16 bits must be added separately; for a model with a large vocabulary they can be several percent of the total.

### An upper bound on decode speed from bandwidth

At batch size one, decoding reads every weight once per generated token, so the time per token is at least the weight bytes divided by memory bandwidth. For a 7-billion-parameter model in FP16 (14 GB) on a device with 1 TB/s of usable bandwidth, the bound is 14 ms per token, about 71 tokens per second. At 4.125 bits per weight the weights occupy about 3.6 GB, giving a bound of about 280 tokens per second. These are ceilings: KV-cache reads grow with context length and are not reduced by weight quantization, dequantization adds instructions, and kernels rarely reach peak bandwidth. At large batch sizes the same weights serve many tokens, the GEMMs become compute-bound, and the advantage of weight-only quantization shrinks (Chapter 44).

### Error compensation on two weights

Consider a row with two weights $w=(0.30,0.25)$ and inputs whose covariance gives the Hessian $`H=\begin{pmatrix}2&1.8\cr 1.8&2\end{pmatrix}`$, so the two input features are strongly correlated. Quantize to a grid of step $0.5$, rounding halves up. Round-to-nearest maps both weights independently: $0.30\to0.5$ and $0.25\to0.5$, with error $\delta=(0.20,0.25)$ and loss $\frac12\delta^\top H\delta=0.1925$. The OBS procedure quantizes the first weight to $0.5$, then compensates the second through $H^{-1}$. Because the features are correlated, increasing the first weight is partly cancelled by decreasing the second: the optimal update sets the second weight to $0.25-0.2\times1.8/2=0.07$, which then rounds to $0$, and the final error $(0.20,-0.25)$ has loss $0.0125$. Exploiting the correlation reduced the output error by more than an order of magnitude on this example. When the inputs are uncorrelated, $H$ is diagonal, compensation has nothing to work with, and GPTQ reduces to round-to-nearest.

### Spreading an outlier with a Hadamard rotation

Let an activation vector in dimension 64 have one outlier of magnitude 100 and all other entries zero. Its maximum is 100 and its root-mean-square value is $100/8=12.5$, so a per-tensor scale must cover a range eight times larger than the typical magnitude. Multiply by the normalized Hadamard matrix $H_{64}/8$, which is orthogonal. Every entry of the result has magnitude exactly $12.5$, so the ratio of maximum to RMS falls from 8 to 1. Because $(xR)(R^\top W)=xW$ for orthogonal $R$, the layer's output is unchanged if the weights are rotated by $R^\top$. The effect depends on orientation. A constant vector of 64 ones has maximum-to-RMS ratio 1. The same normalized deterministic Hadamard matrix maps it to a vector with one entry of magnitude 8 and all others zero, giving ratio 8. Randomizing the input signs before the Hadamard rotation gives a high-probability bound for a fixed input vector, as derived later. A learned rotation can also target the activation distribution seen in calibration.

SmoothQuant moves magnitude instead of spreading it. If one channel's activations reach 100 while the corresponding weight row has maximum $0.1$, and another channel's activations reach 1 with weight maximum $0.1$, then $\alpha=0.5$ gives factors $s_1=\sqrt{100}/\sqrt{0.1}\approx31.6$ and $s_2=1/\sqrt{0.1}\approx3.16$. After scaling, the activation maxima become about $3.16$ and $0.32$, and the weight maxima about $3.16$ and $0.32$: the activation range ratio fell from 100 to 10, at the cost of an equal ratio appearing in the weights. The method works because weights are quantized per output channel and tolerate this better than per-tensor activations.

### The straight-through estimator is a biased gradient

Fake quantization computes $\hat x=s\lfloor x/s\rceil$, whose true derivative is zero almost everywhere. The straight-through estimator uses derivative one inside the clipping range. For a loss $L(\hat x)$, the STE gradient $L'(\hat x)$ differs from the derivative of the smoothed loss $\mathbb E_u[L(x+u)]$ that a noisy-training interpretation would suggest, and it ignores that small changes of $x$ do not change $\hat x$ at all. It nevertheless works because the latent full-precision weights accumulate the small gradient steps until a weight crosses a rounding boundary, much like stochastic rounding in reverse. The known failure is oscillation: weights near a boundary flip back and forth between grid points, which harms batch-norm statistics and final accuracy; freezing oscillating weights or annealing toward the quantized values addresses it.

### A worked investigation: the 4-bit model is slower

After weight-only INT4 quantization, a team finds that throughput at batch size 64 fell by 15 percent, although latency at batch size one improved by a factor of 2.5. The interviewer asks why both can be true. At batch size one the GEMMs are matrix-vector products limited by weight bandwidth, and reading four times fewer bytes helps directly. At batch size 64 the same weights are reused across 64 tokens, the operation becomes compute-bound, and the quantized kernel must dequantize each weight tile before the tensor-core multiply, adding instructions and register pressure without reducing arithmetic. A measurement plan follows: profile achieved bandwidth and arithmetic throughput of the GEMM at both batch sizes, compare with an FP16 kernel of the same shape, and test a W8A8 or FP8 path, which reduces arithmetic cost as well as bytes and can win at large batch sizes. The deployment decision may be to route small-batch, latency-sensitive traffic to the INT4 model and large batches to an FP8 model, if quality on both meets the target.

### Executable compression checks

```python
# Compression derivation checks: optimal clipping, stochastic rounding, bit counts, OBS, Hadamard.
def compression_derivation_checks():
    import numpy as np
    from scipy.integrate import quad
    from scipy.optimize import minimize_scalar
    from scipy.stats import norm
    def mse(beta, bits):
        s = 2 * beta / (2**bits - 1)
        inside = (norm.cdf(beta) - norm.cdf(-beta)) * s * s / 12
        clip = 2 * quad(lambda x: (x - beta)**2 * norm.pdf(x), beta, np.inf)[0]
        return inside + clip
    b4 = minimize_scalar(lambda b: mse(b, 4), bounds=(.5, 6), method='bounded').x
    b8 = minimize_scalar(lambda b: mse(b, 8), bounds=(1, 8), method='bounded').x
    assert 2.2 < b4 < 2.9 and 3.5 < b8 < 4.6
    assert mse(4, 4) / mse(b4, 4) > 1.8
    f = np.linspace(0, 1, 100001)
    assert np.isclose(np.mean(f * (1 - f)), 1 / 6, atol=1e-6)        # average SR variance / s^2
    assert np.isclose(4 + 16 / 128, 4.125)
    assert np.isclose(32 / 64 - (8 / 64 + 32 / (64 * 256)), 0.373, atol=1e-3)
    assert np.isclose(1e12 / 14e9, 71.4, atol=.1)
    H = np.array([[2, 1.8], [1.8, 2]]); w = np.array([.30, .25])
    q = lambda v: .5 * np.floor(v / .5 + .5)                     # round half up, as in the text
    loss = lambda d: .5 * d @ H @ d
    rtn = loss(q(w) - w)
    w2 = w.copy(); w2[0] = q(w[0])
    w2[1] = w[1] - (w2[0] - w[0]) * H[0, 1] / H[1, 1]          # OBS compensation: 0.07
    assert np.isclose(w2[1], .07)
    obs = loss(np.array([w2[0], q(w2[1])]) - w)
    assert np.isclose(rtn, .1925) and np.isclose(obs, .0125) and obs < rtn / 10
    from scipy.linalg import hadamard
    x = np.zeros(64); x[5] = 100.
    y = x @ hadamard(64) / 8
    assert np.allclose(np.abs(y), 12.5)
    s1, s2 = np.sqrt(100) / np.sqrt(.1), np.sqrt(1) / np.sqrt(.1)
    assert np.isclose((100 / s1) / (1 / s2), 10)
    print('Compression: optimal clip 4/8 bits', b4, b8, 'RTN vs OBS loss', rtn, obs)
compression_derivation_checks()
```

The clipping optimum is computed under the uniform-rounding approximation stated above; at very low bit widths the exact quantizer error differs somewhat. The two-weight and Hadamard examples are exact.

## Theory in depth: why distillation works, optimal quantizers, and what current methods compute

The worked numbers above apply formulas to examples. An expert is also expected to explain why a teacher's probabilities help a student at all, why teacher-forced distillation of a generative model degrades over a long output, what the optimal quantizer for a given distribution is and how far scalar quantization is from the information-theoretic limit, what GPTQ actually computes and how large its error can be, why AWQ's scaling and rotation methods work and when they cannot, how the 2024–2025 microscaling and FP4 formats spend their bits, and how pruning and low-rank methods relate to the same second-order model. This section derives each result and tests it.

### Why soft targets help: a variance argument

Let $p^\ast(y\mid x)$ be the Bayes class probabilities and $\ell(y,f(x))$ the student's loss. Training on one-hot labels minimizes the empirical risk $\frac1n\sum_i\ell(y_i,f(x_i))$, whose expectation is the population risk $R(f)=\mathbb E_x\sum_yp^\ast(y\mid x)\ell(y,f(x))$. Replacing each label by the Bayes probabilities gives the objective $\frac1n\sum_i\sum_yp^\ast(y\mid x_i)\ell(y,f(x_i))$, which has the same expectation, because it is the conditional expectation of the one-hot term given $x_i$. By the law of total variance,

```math
\mathrm{Var}\big[\ell(Y,f(X))\big]=\mathbb E_X\mathrm{Var}\big[\ell(Y,f(X))\mid X\big]+\mathrm{Var}_X\Big[\textstyle\sum_yp^\ast(y\mid X)\ell(y,f(X))\Big],
```

so the soft-label objective removes the first term entirely. It is an unbiased estimate of the same risk with lower variance for every $f$ (a Rao–Blackwellization), and minimizing a less noisy estimate of the risk generalizes better from the same $n$ examples. Menon et al. (2020, abstract) make this precise: a teacher is useful to the extent that it estimates the Bayes probabilities, and with an imperfect teacher $\tilde p$ the student's objective has a bias, from $\tilde p\ne p^\ast$, traded against the variance reduction. The argument explains why calibrated teachers help and why a temperature that sharpens or flattens the teacher should be chosen to make $\tilde p$ close to $p^\ast$, not for its own sake.

The argument does not say that a student will *match* its teacher. Stanton et al. (2021, abstract) find a large gap between the teacher's and student's predictive distributions even when the student has the capacity to match exactly, attribute it mainly to optimization difficulty, and find that closer agreement does not always generalize better. When the student's capacity is much smaller than the teacher's (the capacity gap), a stronger teacher can be worse than a weaker one, because the student cannot represent the stronger teacher's function and fits its errors on the training distribution. Busbridge et al. (2025, abstract) fit a distillation scaling law in student size, teacher size and data, and conclude that distillation beats supervised training up to a compute level that grows with student size when a teacher already exists or many students are distilled, while supervised training is usually preferable when the teacher must be trained for a single student.

### On-policy distillation and compounding error

Teacher-forced distillation of an autoregressive model trains the student on prefixes drawn from the teacher (or the data). At generation time the student conditions on its own prefixes. If it deviates from the teacher's prefix distribution with probability $\epsilon$ per step, and once off that distribution its errors are uncorrected, the probability of having left by step $t$ is about $1-(1-\epsilon)^t\approx\epsilon t$, and the expected number of erroneous steps over a horizon $T$ is of order $\sum_t\epsilon t\approx\epsilon T^2/2$. A student trained on its *own* prefixes, labelled by the teacher, has error $\epsilon$ per step on the distribution it actually visits, so its total is of order $\epsilon T$. This is the imitation-learning argument of Ross and Bagnell's reduction and the [DAgger analysis (Ross, Gordon and Bagnell, 2011, §2)](https://proceedings.mlr.press/v15/ross11a.html). The quadratic is a worst case for a system that cannot recover, and a chain that mixes back to the teacher's states shows growth to a plateau instead. On-policy distillation (GKD, Agarwal et al., 2023) and MiniLLM (Gu et al., 2023) apply this to language models: the student samples, the teacher scores every position of the student's samples, and the loss is a divergence between the two next-token distributions at those positions. Reverse KL, $\mathrm{KL}(q_{\mathrm{student}}\Vert p_{\mathrm{teacher}})$, penalizes student mass on tokens that the teacher assigns very small probability, and is infinite if the student places positive mass where the teacher probability is exactly zero. The choice of divergence is separate from the choice of prefixes. It is the on-policy sampling that exposes the student to states it actually visits.

### Laboratory: distillation statistics and compounding error

The first part trains a softmax regression student, from the same model class as the data-generating process, on 200 examples with one-hot labels, with noisy teacher probabilities (the Bayes logits plus Gaussian noise of standard deviation 0.5) and with the Bayes probabilities themselves, and measures excess test risk over 30 seeds. The second part uses a 60-state bigram teacher concentrated on 12 states. The teacher-forced student receives the teacher's distribution at every context the teacher visits in 200 sequences of 64 tokens, copied imperfectly (3% of mass spread uniformly, a stand-in for limited capacity), and a uniform distribution elsewhere; the on-policy student starts from the same contexts and adds those it reaches in five rounds of its own sampling.

```python
# Distillation theory: soft labels reduce the variance of the empirical risk, and
# on-policy distillation avoids the compounding error of teacher-forced training.
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

# 1. Well-specified softmax regression: one-hot labels vs noisy teacher vs Bayes probabilities.
s45_d, s45_k = 10, 5
s45_rng0 = np.random.default_rng(4500)
s45_Wstar = s45_rng0.normal(size=(s45_d, s45_k)) * 0.8
s45_Xtest = s45_rng0.normal(size=(20000, s45_d)); s45_Ptest = softmax(s45_Xtest @ s45_Wstar, axis=1)
s45_bayes_ce = -np.mean(np.sum(s45_Ptest * np.log(s45_Ptest), 1))
def s45_fit(X, T, l2=1e-3):
    def f(wf):
        W = wf.reshape(s45_d, s45_k); Z = X @ W; lse = logsumexp(Z, axis=1)
        loss = -np.mean(np.sum(T * (Z - lse[:, None]), 1)) + 0.5 * l2 * np.sum(W ** 2)
        G = X.T @ (softmax(Z, axis=1) - T) / len(X) + l2 * W
        return loss, G.ravel()
    return minimize(f, np.zeros(s45_d * s45_k), jac=True, method="L-BFGS-B").x.reshape(s45_d, s45_k)
def s45_excess(W):
    Q = softmax(s45_Xtest @ W, axis=1)
    return -np.mean(np.sum(s45_Ptest * np.log(Q), 1)) - s45_bayes_ce   # = mean KL(p* || q)
s45_results = {"one-hot labels": [], "noisy teacher": [], "Bayes probabilities": []}
for s45_seed in range(30):
    rng = np.random.default_rng(4510 + s45_seed)
    X = rng.normal(size=(200, s45_d)); P = softmax(X @ s45_Wstar, axis=1)
    Y = np.eye(s45_k)[[rng.choice(s45_k, p=p) for p in P]]
    Pn = softmax(np.log(P) + 0.5 * rng.normal(size=P.shape), axis=1)     # teacher with logit noise
    for name, T in (("one-hot labels", Y), ("noisy teacher", Pn), ("Bayes probabilities", P)):
        s45_results[name].append(s45_excess(s45_fit(X, T)))
for name, v in s45_results.items():
    v = np.array(v); print(f"student trained on {name:19s}: excess test risk {v.mean():.4f} +/- {v.std(ddof=1) / np.sqrt(len(v)):.4f} (30 seeds, n=200)")
assert np.mean(s45_results["Bayes probabilities"]) < np.mean(s45_results["noisy teacher"]) < np.mean(s45_results["one-hot labels"])
# The variance identity behind it: Var[l(Y, f(x))] = E_x Var_Y[.|x] + Var_x E_Y[.|x] >= Var_x E_Y[.|x].
s45_q = softmax(s45_Xtest[:2000] @ (s45_Wstar * 0.7), axis=1)                   # any fixed student
s45_rngv = np.random.default_rng(4501)
s45_ys = np.array([s45_rngv.choice(s45_k, p=p) for p in s45_Ptest[:2000]])
s45_hard = -np.log(s45_q[np.arange(2000), s45_ys]); s45_soft = -np.sum(s45_Ptest[:2000] * np.log(s45_q), 1)
print(f"per-example loss: one-hot mean {s45_hard.mean():.3f} var {s45_hard.var():.3f}; soft-label mean {s45_soft.mean():.3f} var {s45_soft.var():.3f}")

# 2. Compounding error: a bigram "language model" teacher, a student distilled on teacher-visited
#    contexts (offline, teacher forcing) or on its own contexts (on-policy), same query budget.
s45_V = 60
s45_rng2 = np.random.default_rng(4520)
s45_PT = np.full((s45_V, s45_V), 1e-4)
s45_core = np.arange(12)                                               # the teacher lives on 12 states
for s in range(s45_V):
    nxt = s45_rng2.choice(s45_core, 3, replace=False); s45_PT[s, nxt] += s45_rng2.dirichlet(np.ones(3))
s45_PT /= s45_PT.sum(1, keepdims=True)
def s45_rollout(P, T, n, rng, start=0):
    x = np.full(n, start); seqs = [x]
    cum = np.cumsum(P, 1)
    for _ in range(T - 1):
        u = rng.random(n); x = (u[:, None] > cum[x]).sum(1); x = np.minimum(x, s45_V - 1); seqs.append(x)
    return np.stack(seqs, 1)
def s45_position_kl(PS, T, rng):
    seq = s45_rollout(PS, T, 4000, rng)
    prev, nxt = seq[:, :-1], seq[:, 1:]
    return np.mean(np.log(PS[prev, nxt]) - np.log(s45_PT[prev, nxt]), 0)     # KL(student || teacher) by position
def s45_student(visited, eps=0.03):
    PS = np.full((s45_V, s45_V), 1 / s45_V)                                    # unvisited rows: uniform
    for s in visited: PS[s] = (1 - eps) * s45_PT[s] + eps / s45_V              # imperfect copy (capacity limit)
    return PS
s45_offline_visit = np.unique(s45_rollout(s45_PT, 64, 200, np.random.default_rng(4521)))
s45_PS_off = s45_student(s45_offline_visit)
s45_visited = set(s45_offline_visit.tolist()); s45_PS_on = s45_student(s45_visited)
for _ in range(5):                                                             # on-policy rounds
    seen = np.unique(s45_rollout(s45_PS_on, 64, 200, np.random.default_rng(4522 + _)))
    s45_visited |= set(seen.tolist()); s45_PS_on = s45_student(s45_visited)
s45_off_pos = s45_position_kl(s45_PS_off, 513, np.random.default_rng(4530))
s45_on_pos = s45_position_kl(s45_PS_on, 513, np.random.default_rng(4531))
for s45_lo, s45_hi in ((0, 4), (28, 32), (124, 128), (508, 512)):
    print(f"positions {s45_lo + 1:3d}-{s45_hi:3d}: per-token reverse KL, teacher-forced student {s45_off_pos[s45_lo:s45_hi].mean():.3f}, "
          f"on-policy student {s45_on_pos[s45_lo:s45_hi].mean():.3f}")
s45_offmass = np.mean(~np.isin(s45_rollout(s45_PS_off, 512, 4000, np.random.default_rng(4532))[:, -1], s45_offline_visit))
print(f"teacher-forced student: fraction of sequences in a context it never received a teacher distribution for, at position 512: {s45_offmass:.3f}")
print(f"contexts with teacher distributions: offline {len(s45_offline_visit)}, on-policy {len(s45_visited)} of {s45_V}")
```

**Measured results.** With 200 training examples, the excess test risk (mean KL from the Bayes probabilities) was $0.1370\pm0.0072$ for one-hot labels, $0.0084\pm0.0002$ for the noisy teacher and $0.0007\pm0.0000$ for the Bayes probabilities (means and standard errors over 30 seeds). For a fixed student, the per-example loss had mean 0.863 and variance 0.433 with sampled labels, and mean 0.860 and variance 0.138 with soft labels: the same expected risk with a third of the variance, as the identity requires. In the bigram experiment the teacher visited 46 of the 60 contexts; the on-policy student had teacher distributions for all 60 after five rounds. The teacher-forced student's per-token reverse KL rose from 0.060 at positions 1–4 to 0.087 at 29–32 and stayed near that level (0.085 and 0.080 at positions 125–128 and 509–512), while the on-policy student stayed between 0.032 and 0.036. At position 512 only 1.1% of the teacher-forced student's sequences were in an uncovered context, but each such step costs a large KL, which is enough to more than double the average. The chain mixes back to covered states, so the growth plateaus; the quadratic regime of the theory needs states from which the student cannot recover.

### Optimal scalar quantizers: Lloyd–Max and NF4

A uniform grid puts the same number of reconstruction levels in a dense part of the distribution as in a sparse part of the same width. An adaptive scalar quantizer can move both its thresholds and its levels. Let $f(x)$ be the source density and assign values in cell $(t_{k-1},t_k]$ to level $c_k$. The mean squared error is

```math
\sum_k\int_{t_{k-1}}^{t_k}(x-c_k)^2f(x)\,dx.
```

Fix the levels first. Moving the boundary $t_k$ to the right transfers probability mass from level $c_{k+1}$ to $c_k$. The derivative of the error with respect to $t_k$ is $[(t_k-c_k)^2-(t_k-c_{k+1})^2]f(t_k)$. Where the density is positive and the levels are distinct, this vanishes at the midpoint. This is also the location where the nearest level changes.

Now fix the thresholds. For a cell with positive probability, the derivative with respect to its level is $2\int_{t_{k-1}}^{t_k}(c_k-x)f(x)\thinspace dx$. It vanishes when $c_k$ is the cell's conditional mean. Each of the two operations reduces or preserves the error for the other part of the quantizer fixed. Alternating them is the Lloyd–Max method. In practice, the result can depend on initialization and empty cells need their own policy. [Lloyd, §III](https://doi.org/10.1109/TIT.1982.1056489) · [Max, 1960](https://doi.org/10.1109/TIT.1960.1057548).

For a standard normal, write $\varphi$ and $\Phi$ for its density and distribution function. Since $\varphi'(x)=-x\varphi(x)$, the integral of $xf(x)$ over the cell is $\varphi(t_{k-1})-\varphi(t_k)$, while the cell probability is $\Phi(t_k)-\Phi(t_{k-1})$. A symmetric two-level quantizer has threshold zero, levels $\pm\sqrt{2/\pi}$ and error $1-2/\pi$. The error follows by expanding the square on each side and using that each level is the conditional mean. A uniform-grid design, a minimum squared-error design and a quantile-based codebook solve different calibration problems.

NF4 (QLoRA) places its 16 levels at quantiles of a normal distribution, normalized to $[-1,1]$ and applied after scaling each block of 64 weights by its absolute maximum, with an exact zero. Equal-probability levels are optimal for entropy (each code used equally often), not for mean-squared error; Lloyd–Max levels are spaced more evenly in the tails. Two further details matter in practice. The absmax scale makes the block maximum a level, so the effective distribution inside a block is the Gaussian conditioned on the block's largest value; and a format's levels must be decoded by a lookup table inside the matrix-multiplication kernel, which costs instructions that integer grids avoid.

### Vector and lattice quantization

Scalar quantization rounds each coordinate independently. The rate–distortion function of a Gaussian source with variance $\sigma^2$ is $D(R)=\sigma^22^{-2R}$ at $R$ bits per sample, achievable only by coding long blocks jointly. At high rate, the best scalar quantizer loses two things relative to this limit. Its cells are intervals, whose normalized second moment $1/12$ exceeds that of a $d$-dimensional sphere; the limit of this *space-filling* loss as $d\to\infty$ is a factor $\pi e/6$, or 1.53 dB, equivalent to 0.254 bits per dimension. And its cells are not shaped to the density (the *shaping* loss), which entropy coding or density-adapted codebooks recover. At 2 bits per weight these losses are a large fraction of the budget, which is why the best 2-bit methods quantize vectors: QuIP# rounds groups of eight weights to a lattice codebook (built from the $E_8$ lattice using the [E8P codebook in QuIP#, §3](https://arxiv.org/abs/2402.04396)), whose densest packing in eight dimensions gives a large part of the space-filling gain, after making the weights approximately Gaussian by random Hadamard rotations; AQLM represents each group as a sum of codewords from several learned codebooks (additive quantization); and QTIP uses trellis-coded quantization, a stateful decoder whose effective dimension is large while its codebook stays small (abstracts). The cost is decoding: a lookup or a small computation per group inside the kernel, which limits these formats to weight-only, bandwidth-bound use.

### GPTQ as Babai's nearest-plane algorithm

For one output row $w\in\mathbb R^d$ of a layer with input Hessian $H=XX^\top/n$, GPTQ minimizes $(w-q)^\top H(w-q)$ over grid points $q\in s\mathbb Z^d$. Write $H=R^\top R$ with $R$ upper triangular (a Cholesky factorization). Then $(w-q)^\top H(w-q)=\Vert R w-Rq\Vert^2$, so the problem is to find the point of the lattice generated by the columns of $sR$ closest to the target $Rw$: a closest-vector problem, NP-hard in general. Babai's nearest-plane algorithm (1986) processes the basis vectors from last to first. Because $R$ is upper triangular, the Gram–Schmidt vectors of its columns are $R_{ii}e_i$, and the algorithm sets

```math
c_i=\mathrm{round}\Big(\frac{(Rw)_i-\sum_{j>i}R_{ij}\thinspace s\thinspace c_j}{sR_{ii}}\Big),\qquad i=d,d-1,\dots,1,
```

which is rounding the $i$-th weight after adding $\sum_{j>i}(R_{ij}/R_{ii})(w_j-sc_j)$, a compensation for the rounding errors already made on the later coordinates. That compensation is exactly the OBS update of the unquantized coordinates: with the later coordinates fixed, the rows of $R$ above $i$ can be zeroed by back-substitution, which gives the same correction. GPTQ with its column order reversed is therefore Babai's algorithm, as Chen et al. (2025, abstract) show; the derivation here is the short form for an upper-triangular factor. Two consequences follow. First, if no weight is clipped, the error decomposes along the Gram–Schmidt directions as

```math
(w-q)^\top H(w-q)=s^2\sum_iR_{ii}^2f_i^2\le\frac{s^2}{4}\sum_iR_{ii}^2,
```

where $f_i\in[-\frac12,\frac12]$ is the rounding residual at step $i$. Under the heuristic that residuals are uniform, the expected error is $\frac{s^2}{12}\sum_iR_{ii}^2$, against $\frac{s^2}{12}\mathrm{tr}H=\frac{s^2}{12}\sum_{i\le j}R_{ij}^2$ for round-to-nearest. The ratio $\sum_iR_{ii}^2/\mathrm{tr}H$ predicts GPTQ's gain from the input correlations alone; it is one when $H$ is diagonal. Second, $\prod_iR_{ii}^2=\det H$ does not depend on the order of the columns but $\sum_iR_{ii}^2$ does, which is why the processing order (GPTQ's "act-order", quantizing columns with large $H_{ii}$ first) changes the error.

### AWQ: why scaling salient channels helps

Consider a group of weights quantized with step $\Delta=\max_j|w_j|/q_{\max}$. Multiplying weight $j$ by $s>1$ and dividing its input $x_j$ by $s$ leaves the product unchanged. If $sw_j$ does not become the group maximum, the step is unchanged, the rounding error of $sw_j$ is still of size $\Delta$, and its contribution to the output, $x_j/s$ times that error, falls by $s$. If $sw_j$ becomes the maximum, the step grows and every other weight in the group is quantized more coarsely. The best scales therefore enlarge the weights that multiply large activations, but only moderately. AWQ (Lin et al., 2023) parameterizes $s_j=\bar a_j^\alpha$ with $\bar a_j$ the mean input magnitude of channel $j$ and searches $\alpha\in[0,1]$ on calibration data, folding $1/s_j$ into the preceding operation. Unlike GPTQ it changes no weight by optimization, so it has few degrees of freedom to overfit the calibration set.

### Rotations and incoherence

An orthogonal matrix $Q$ leaves a product unchanged when applied to both sides, $xW=(xQ)(Q^\top W)$, and can make $xQ$ easier to quantize. Take $Q=DH_n/\sqrt n$ with $D$ a diagonal matrix of independent random signs and $H_n$ a Hadamard matrix. Each coordinate of $y=xQ$ is $`\sum_jD_jx_j(H_n)_{jk}/\sqrt n`$, a sum of independent terms of magnitude $|x_j|/\sqrt n$ with random signs, so Hoeffding's inequality gives $P(|y_k|>t)\le2\exp(-nt^2/(2\Vert x\Vert^2))$. A union bound over the $n$ coordinates shows that with probability at least $1-\delta$,

```math
\max_k|y_k|\le\Vert x\Vert\sqrt{\frac{2\ln(2n/\delta)}{n}},\qquad\text{so}\qquad\frac{\max_k|y_k|}{\mathrm{RMS}(y)}\le\sqrt{2\ln(2n/\delta)}.
```

For a fixed $x$ chosen independently of the random signs, the peak-to-RMS bound is about 5.2 at $n=4096$ and $\delta=0.01$. This is a probability statement over draws of $Q$. It does not say one draw flattens every input: for a fixed orthogonal $Q$ the row $x=e_1^\top Q^\top$ satisfies $xQ=e_1^\top$, which has peak-to-RMS ratio $\sqrt n$. This is the incoherence processing of QuIP (Chee et al., 2023), which also proves error bounds for adaptive rounding of incoherent weights and Hessians, and it is the basis of QuaRot and SpinQuant for activations, KV caches and weights.

A single linear product can always absorb an adjacent pair of inverse rotations. Keeping the whole residual stream rotated also requires the intervening operations to respect that change of basis. For a row vector $x$, unscaled RMSNorm divides $x$ by a scalar that depends only on its squared norm and a fixed stabilizing constant. An orthogonal $Q$ preserves the squared norm, so doing RMSNorm before or after multiplying by $Q$ yields the same rotated row. In a suitable layout, the learned per-coordinate scale can be folded into the matrix that follows.

LayerNorm also subtracts the mean. Write $P=I-\mathbf 1\mathbf 1^\top/n$ for the matrix that removes the mean, where $\mathbf 1$ has $n$ entries equal to one. Mean removal then commutes with a rotation precisely when $PQ=QP$, which holds for orthogonal matrices that preserve the all-ones line. An arbitrary rotation need not do that. For $x=(1,1)$, mean removal gives zero. The normalized two-dimensional Hadamard maps that input to $(\sqrt{2},0)$, whose centered vector is nonzero. SliceGPT rearranges mean removal and the affine normalization parameters for the architectures it transforms, so it can then use an equivalent RMSNorm representation. Simply replacing LayerNorm with RMSNorm changes the function.

QuaRot folds residual-stream rotations into compatible weights offline. It also uses fast Walsh–Hadamard transforms where a change of basis remains online, including before the down projection and in the matching attention/cache operations. The cost of the online rotations has to be included in the latency benchmark. QuaRot reports an increase of at most 0.47 in WikiText-2 perplexity for its 4-bit Llama 2 70B result. SpinQuant learns rotations after finding that different random rotations can give substantially different accuracy. A rotation can distribute a peak over several coordinates. It does not change overall energy or supply additional code levels. [SliceGPT, §3 and Appendix A](https://arxiv.org/abs/2401.15024) · [QuaRot, §3](https://arxiv.org/abs/2404.00456) · [SpinQuant](https://arxiv.org/abs/2405.16406).

### Microscaling and FP4 formats

Block-scaled formats store a small block of low-precision elements with one shared scale (Chapter 6 defines the formats). MXFP4 (OCP microscaling, Rouhani et al., 2023) uses FP4 E2M1 elements, whose magnitudes are $\lbrace0,0.5,1,1.5,2,3,4,6\rbrace$, in blocks of 32 with an E8M0 scale, a pure power of two. Under the conversion example in the [OCP MX v1.0 specification, §6.3](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf), choose $2^{\lfloor\log_2a_{\max}\rfloor-2}$ as the scale for positive block maximum $a_{\max}$. Then the block maximum divided by the scale lies in $[4,8)$, so maxima above 6 are clipped, and the power-of-two constraint wastes up to a factor of two of the grid. NVFP4 uses blocks of 16 with an FP8 E4M3 scale, which can represent $a_{\max}/6$ to within about 6%, plus a per-tensor FP32 scale that keeps the block scales in E4M3's range. The bits per element are $4+8/32=4.25$ for MXFP4, $4+8/16=4.5$ for NVFP4, and $4+16/128=4.125$ for INT4 with an FP16 scale per 128 elements. Floating-point elements have roughly constant relative precision, which suits heavy-tailed data better than a uniform grid; small blocks with finer scales adapt to local magnitude.

Training in FP4 is harder than inference, because gradients have wide dynamic range and rounding bias accumulates over steps. The NVIDIA NVFP4 pretraining study (2025, abstract) trains a 12B model on 10 trillion tokens using random Hadamard transforms to bound block outliers, a two-dimensional scaling scheme so that forward and backward passes see consistent quantized weights, stochastic rounding of gradients for unbiasedness (derived earlier in this chapter), and a few layers kept in higher precision. Quartet (Castro et al., 2025, abstract) proposes a fully FP4 scheme for linear layers and fits a low-precision scaling law. Chapter 40 covers FP8 training.

### Precision scaling laws

Kumar et al. (2024, abstract) fit scaling laws that include precision. Training in lower precision acts like reducing the model's effective parameter count; and the degradation caused by post-training quantization *increases* with the number of pretraining tokens, to the point that more pretraining data can make the quantized model worse. A plausible mechanism, not established by the fit, is that longer training packs more information into each weight, so the same rounding destroys more of it. The fits were made on models up to 1.7B parameters and 26B tokens, so extrapolation to frontier models is uncertain, but the result warns against assuming that a recipe validated on an under-trained model transfers to the heavily over-trained models used for deployment (Chapter 46).

### Laboratory: quantizers, GPTQ geometry, rotations and FP4 formats

```python
# Quantization theory: Lloyd-Max and NF4, vector quantization, GPTQ as Babai's nearest plane,
# AWQ's scale search, Hadamard incoherence and computational invariance, MX/NV FP4 formats.
import numpy as np
from scipy import stats
from scipy.linalg import hadamard

s45b_rng = np.random.default_rng(4540)

# 1. Lloyd-Max for N(0,1) at 4 bits vs the best uniform quantizer; NF4 vs INT4 with absmax blocks of 64.
def s45b_lloyd_max(levels, iters=500):
    c = stats.norm.ppf((np.arange(levels) + 0.5) / levels)
    for _ in range(iters):
        t = np.r_[-np.inf, (c[1:] + c[:-1]) / 2, np.inf]               # nearest-neighbour thresholds
        pa, pb = stats.norm.cdf(t[:-1]), stats.norm.cdf(t[1:])
        c = (stats.norm.pdf(t[:-1]) - stats.norm.pdf(t[1:])) / (pb - pa)  # centroids E[X | cell]
    t = np.r_[-np.inf, (c[1:] + c[:-1]) / 2, np.inf]
    return c, t
s45b_c4, _ = s45b_lloyd_max(16)
s45b_x = s45b_rng.normal(size=2_000_000)
def s45b_nearest(x, levels):
    idx = np.clip(np.searchsorted((levels[1:] + levels[:-1]) / 2, x), 0, len(levels) - 1); return levels[idx]
s45b_mse_lm = np.mean((s45b_x - s45b_nearest(s45b_x, s45b_c4)) ** 2)
s45b_best_uni = min(np.mean((s45b_x - s45b_nearest(s45b_x, np.linspace(-b, b, 16))) ** 2) for b in np.linspace(2, 3.5, 61))
print(f"N(0,1), 16 levels: Lloyd-Max MSE {s45b_mse_lm:.5f} (SQNR {10 * np.log10(1 / s45b_mse_lm):.2f} dB), best uniform {s45b_best_uni:.5f} "
      f"({10 * np.log10(1 / s45b_best_uni):.2f} dB)")
s45b_nf4 = np.r_[-stats.norm.ppf(np.linspace(0.9677083, 0.5, 8)[:-1]), 0.0, stats.norm.ppf(np.linspace(0.9677083, 0.5, 9)[:-1])]
s45b_nf4 = np.sort(s45b_nf4) / np.abs(s45b_nf4).max()                    # NF4 construction (bitsandbytes), in [-1, 1]
s45b_int4 = np.arange(-7, 8) / 7.0                                       # symmetric absmax INT4 (15 levels)
s45b_blocks = s45b_x[:2_000_000 // 64 * 64].reshape(-1, 64)
s45b_amax = np.abs(s45b_blocks).max(1, keepdims=True)
for s45b_name, s45b_lv in (("NF4", s45b_nf4), ("INT4 absmax", s45b_int4), ("Lloyd-Max levels / max", s45b_c4 / np.abs(s45b_c4).max())):
    q = s45b_nearest(s45b_blocks / s45b_amax, s45b_lv) * s45b_amax
    print(f"blocks of 64 with absmax scale, {s45b_name:22s}: MSE {np.mean((q - s45b_blocks) ** 2):.5f}")

# 2. Vector quantization at 2 bits per dimension: k-means codebooks in 1, 2 and 4 dimensions.
def s45b_kmeans(data, k, iters, rng):
    cent = data[rng.choice(len(data), k, replace=False)].copy()
    for _ in range(iters):
        d2 = (data ** 2).sum(1)[:, None] - 2 * data @ cent.T + (cent ** 2).sum(1)[None]
        lab = d2.argmin(1)
        for j in range(k):
            m = lab == j
            if m.any(): cent[j] = data[m].mean(0)
    d2 = (data ** 2).sum(1)[:, None] - 2 * data @ cent.T + (cent ** 2).sum(1)[None]
    return cent, d2.min(1).mean() / data.shape[1]
for s45b_dim in (1, 2, 4):
    train = s45b_rng.normal(size=(60_000, s45b_dim))
    cent, _ = s45b_kmeans(train, 4 ** s45b_dim, 40, s45b_rng)
    test = s45b_rng.normal(size=(60_000, s45b_dim))
    d2 = (test ** 2).sum(1)[:, None] - 2 * test @ cent.T + (cent ** 2).sum(1)[None]
    print(f"2 bits/dim, {s45b_dim}-D codebook of {4 ** s45b_dim:3d} vectors: MSE per dim {d2.min(1).mean() / s45b_dim:.4f}")
print(f"Lloyd-Max scalar 2-bit MSE {np.mean((s45b_x - s45b_nearest(s45b_x, s45b_lloyd_max(4)[0])) ** 2):.4f}; rate-distortion bound 2^(-2R) = {2 ** -4:.4f}")

# 3. GPTQ processed back to front is Babai's nearest-plane algorithm; its error bound.
s45b_d = 64
s45b_A = s45b_rng.normal(size=(s45b_d, s45b_d)) / np.sqrt(s45b_d)
s45b_X = (s45b_A @ s45b_rng.normal(size=(s45b_d, 4096))) * np.linspace(0.3, 3, s45b_d)[:, None]
s45b_H = s45b_X @ s45b_X.T / 4096
s45b_R = np.linalg.cholesky(s45b_H).T                                    # H = R^T R, R upper triangular
s45b_step = 0.05
def s45b_gptq_back(w, H, s):
    w = w.copy(); q = np.zeros_like(w); d = len(w)
    for i in range(d - 1, -1, -1):                                       # quantize the last coordinate first
        q[i] = s * np.round(w[i] / s)
        if i > 0:                                                        # OBS: re-optimize w[:i] given q[i:]
            Hs = H[:i, :i]; w[:i] += np.linalg.solve(Hs, H[:i, i:i + 1] @ np.array([w[i] - q[i]]))
    return q
def s45b_babai(target, B):
    """Nearest-plane: basis columns B (upper triangular), Gram-Schmidt lengths on the diagonal."""
    t = target.copy(); c = np.zeros(B.shape[1])
    for i in range(B.shape[1] - 1, -1, -1):
        c[i] = np.round(t[i] / B[i, i]); t -= c[i] * B[:, i]
    return c
s45b_same = 0; s45b_err_g = []; s45b_err_r = []; s45b_bound = s45b_step ** 2 / 4 * np.sum(np.diag(s45b_R) ** 2)
for _ in range(200):
    w = s45b_rng.normal(size=s45b_d) * 0.3
    qg = s45b_gptq_back(w, s45b_H, s45b_step)
    qb = s45b_step * s45b_babai(s45b_R @ w, s45b_R * s45b_step)
    s45b_same += np.allclose(qg, qb)
    e = w - qg; s45b_err_g.append(e @ s45b_H @ e)
    er = w - s45b_step * np.round(w / s45b_step); s45b_err_r.append(er @ s45b_H @ er)
assert s45b_same == 200 and max(s45b_err_g) <= s45b_bound
print(f"GPTQ (back to front) equals Babai on {s45b_same}/200 rows; H-weighted error: GPTQ {np.mean(s45b_err_g):.5f} "
      f"(predicted s^2/12 sum R_ii^2 = {s45b_step ** 2 / 12 * np.sum(np.diag(s45b_R) ** 2):.5f}, worst-case bound {s45b_bound:.5f}), "
      f"RTN {np.mean(s45b_err_r):.5f} (predicted s^2/12 tr H = {s45b_step ** 2 / 12 * np.trace(s45b_H):.5f})")

# 4. AWQ: scaling input channel j of W by s_j (and dividing x_j by s_j) before group quantization.
s45b_din, s45b_dout = 256, 128
s45b_mag = np.ones(s45b_din); s45b_mag[s45b_rng.choice(s45b_din, 4, replace=False)] = 20.0   # salient channels
s45b_Xa = s45b_rng.normal(size=(2048, s45b_din)) * s45b_mag
s45b_W = s45b_rng.normal(size=(s45b_dout, s45b_din)) / np.sqrt(s45b_din)
def s45b_qgroup(W, bits=3, g=128):
    Wg = W.reshape(W.shape[0], -1, g); sc = np.abs(Wg).max(2, keepdims=True) / (2 ** (bits - 1) - 1)
    return (np.clip(np.round(Wg / sc), -(2 ** (bits - 1)), 2 ** (bits - 1) - 1) * sc).reshape(W.shape)
s45b_ref = s45b_Xa @ s45b_W.T
s45b_abar = np.abs(s45b_Xa).mean(0)
for s45b_al in (0.0, 0.25, 0.5, 0.75, 1.0):
    sj = s45b_abar ** s45b_al; sj /= np.sqrt(sj.max() * sj.min())
    Wq = s45b_qgroup(s45b_W * sj[None, :]) / sj[None, :]
    print(f"AWQ alpha={s45b_al:.2f}: 3-bit group-128 relative output error {np.linalg.norm(s45b_Xa @ Wq.T - s45b_ref) / np.linalg.norm(s45b_ref):.4f}")

# 5. Incoherence: a random-sign Hadamard rotation spreads outliers; RMSNorm commutes with it, LayerNorm does not.
s45b_n = 4096
s45b_Hn = hadamard(s45b_n) / np.sqrt(s45b_n); s45b_D = s45b_rng.choice([-1.0, 1.0], s45b_n)
s45b_act = s45b_rng.standard_t(3, size=(256, s45b_n)); s45b_act[:, :6] *= 40.0              # heavy tails + outlier channels
s45b_rot = (s45b_act * s45b_D) @ s45b_Hn
def s45b_peak(Z): return np.mean(np.abs(Z).max(1) / np.sqrt((Z ** 2).mean(1)))
print(f"max/RMS per token: before {s45b_peak(s45b_act):.1f}, after rotation {s45b_peak(s45b_rot):.2f}; "
      f"concentration bound sqrt(2 ln(2n/0.01)) = {np.sqrt(2 * np.log(2 * s45b_n / 0.01)):.2f}")
def s45b_q4_token(Z):
    sc = np.abs(Z).max(1, keepdims=True) / 7; return np.clip(np.round(Z / sc), -8, 7) * sc
s45b_Wr = s45b_rng.normal(size=(s45b_n, 256)) / np.sqrt(s45b_n)
s45b_y = s45b_act @ s45b_Wr
s45b_y0 = s45b_q4_token(s45b_act) @ s45b_Wr
s45b_y1 = s45b_q4_token(s45b_rot) @ (s45b_Hn.T @ (s45b_D[:, None] * s45b_Wr))    # weights rotated by the inverse
print(f"4-bit per-token activations: relative output error {np.linalg.norm(s45b_y0 - s45b_y) / np.linalg.norm(s45b_y):.4f} unrotated, "
      f"{np.linalg.norm(s45b_y1 - s45b_y) / np.linalg.norm(s45b_y):.4f} rotated")
s45b_Q, _ = np.linalg.qr(s45b_rng.normal(size=(64, 64)))
s45b_v = s45b_rng.normal(size=(8, 64)) + 2.0
s45b_rms = lambda z: z / np.sqrt((z ** 2).mean(1, keepdims=True))
s45b_ln = lambda z: (z - z.mean(1, keepdims=True)) / z.std(1, keepdims=True)
print(f"RMSNorm(xQ) - RMSNorm(x)Q: {np.abs(s45b_rms(s45b_v @ s45b_Q) - s45b_rms(s45b_v) @ s45b_Q).max():.1e}; "
      f"LayerNorm(xQ) - LayerNorm(x)Q: {np.abs(s45b_ln(s45b_v @ s45b_Q) - s45b_ln(s45b_v) @ s45b_Q).max():.2f}")

# 6. Microscaling FP4 formats against INT4 with group scales, on Gaussian and Student-t(3) data.
s45b_e2m1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6.0]); s45b_e2m1 = np.r_[-s45b_e2m1[::-1], s45b_e2m1[1:]]
def s45b_round_e4m3(v):
    v = np.asarray(v, float); out = np.zeros_like(v); nz = v > 0
    e = np.clip(np.floor(np.log2(v[nz])), -6, 8); m = np.round(v[nz] / 2.0 ** e * 8) / 8
    out[nz] = np.minimum(m * 2.0 ** e, 448.0); return out
def s45b_mxfp4(x):
    b = x.reshape(-1, 32); amax = np.abs(b).max(1, keepdims=True)
    X = 2.0 ** (np.floor(np.log2(amax)) - 2)                              # E8M0 scale, emax(E2M1) = 2
    return (s45b_nearest(np.clip(b / X, -6, 6), s45b_e2m1) * X).ravel()
def s45b_nvfp4(x):
    gs = np.abs(x).max() / (448 * 6)                                      # FP32 tensor scale
    b = x.reshape(-1, 16) / gs; sc = s45b_round_e4m3(np.abs(b).max(1, keepdims=True) / 6)
    return (s45b_nearest(np.clip(b / sc, -6, 6), s45b_e2m1) * sc * gs).ravel()
def s45b_int4g(x, g=128):
    b = x.reshape(-1, g); sc = (np.abs(b).max(1, keepdims=True) / 7).astype(np.float16).astype(float)
    return (np.clip(np.round(b / sc), -8, 7) * sc).ravel()
for s45b_dist, s45b_data in (("Gaussian", s45b_rng.normal(size=2 ** 20)), ("Student-t(3)", s45b_rng.standard_t(3, size=2 ** 20))):
    row = []
    for s45b_fmt, s45b_f, s45b_bits in (("INT4 g128 fp16 scale", s45b_int4g, 4 + 16 / 128), ("MXFP4", s45b_mxfp4, 4 + 8 / 32), ("NVFP4", s45b_nvfp4, 4 + 8 / 16)):
        e = s45b_f(s45b_data) - s45b_data
        row.append(f"{s45b_fmt} ({s45b_bits:.3f} b) SQNR {10 * np.log10(np.mean(s45b_data ** 2) / np.mean(e ** 2)):.2f} dB")
    print(f"{s45b_dist:12s}: " + "; ".join(row))
s45b_ratio = np.abs(s45b_rng.normal(size=(100000, 32))).max(1)
s45b_ratio = s45b_ratio / 2.0 ** (np.floor(np.log2(s45b_ratio)) - 2)
print(f"MXFP4: block max / scale lies in [4, 8); fraction of Gaussian blocks whose max exceeds 6 and is clipped: {np.mean(s45b_ratio > 6):.3f}")
```

**Measured results.** *Scalar quantizers.* For a standard Gaussian with 16 levels, Lloyd–Max reached MSE 0.00950 (20.22 dB) and the best uniform grid 0.01155 (19.37 dB). In blocks of 64 with absmax scaling, NF4 gave MSE 0.00846, symmetric INT4 0.01161 and Lloyd–Max levels rescaled to the block maximum 0.00791: NF4 is much better than an integer grid but is not the MSE-optimal choice. *Vector quantization.* At 2 bits per dimension, $k$-means codebooks reached MSE per dimension 0.1182 in one dimension (Lloyd–Max theory 0.1176), 0.1107 in two and 0.0983 in four, approaching the rate–distortion bound 0.0625 slowly; the remaining gap is what lattice and trellis codes in eight or more dimensions pursue. *GPTQ.* On 200 rows with correlated inputs, GPTQ processed back to front and Babai's algorithm returned identical grids in all 200 cases. The mean $H$-weighted error was 0.01269, against $\frac{s^2}{12}\sum_iR_{ii}^2=0.01284$, and never exceeded the worst-case bound 0.03852; round-to-nearest gave 0.04343, against $\frac{s^2}{12}\mathrm{tr}H=0.04335$. *AWQ.* With four input channels twenty times larger than the rest, the 3-bit group-128 relative output error was 0.2690 without scaling ($\alpha=0$), 0.1736 at $\alpha=0.25$, 0.2138 at 0.5, 0.3012 at 0.75 and 0.3530 at 1: moderate scaling helps and aggressive scaling hurts, as derived. *Rotation.* For heavy-tailed activations with six outlier channels in dimension 4,096, the mean ratio of maximum to RMS per token fell from 37.3 to 3.27 after a random-sign Hadamard rotation (bound 5.22), and the relative output error of 4-bit per-token activation quantization fell from 0.4859 to 0.1253. RMSNorm commuted with a random rotation to $1.8\times10^{-15}$, while LayerNorm differed by 3.20. *FP4 formats.* On Gaussian data, INT4 with FP16 scales per 128 (4.125 bits) reached 18.62 dB, MXFP4 (4.25 bits) 18.79 dB and NVFP4 (4.5 bits) 20.44 dB; on Student-$`t(3)`$ data the figures were 12.95, 16.98 and 20.81 dB. With the power-of-two scale rule, 29.8% of Gaussian blocks of 32 had their maximum clipped. The comparison is at unequal bit budgets and on synthetic data; it shows where each format's error comes from, not which format a given model should use.

### Pruning as second-order compression

Pruning weight $j$ of a row sets $w_j$ to zero, so the layer-output loss $\Vert(W-\hat W)X\Vert_F^2$ is again a quadratic with Hessian $2XX^\top$ per row. Optimal Brain Damage keeps only the diagonal of the Hessian, which gives saliency $\frac12H_{jj}w_j^2=\Vert X_{j,:}\Vert^2w_j^2$ for this loss, the square of Wanda's score $|w_j|\Vert X_{j,:}\Vert$. Wanda is therefore exactly diagonal OBD on the layer-output objective, compared within each output row, without any weight update. SparseGPT is the full OBS version: it chooses the mask in blocks of columns by the saliency $`w_j^2/[H_F^{-1}]_{jj}`$ over the remaining columns $F$, and after each column is pruned it updates the later columns with the same Cholesky-row compensation as GPTQ. The update can recover most of the error that a fixed mask causes, but the mask is chosen with saliencies computed before the block's own updates and with a fixed sparsity per block, so its advantage over Wanda depends on the block size and on how correlated the inputs are. For semi-structured 2:4 patterns, where each group of four can keep only two weights, compensation through the other columns matters most.

Structured pruning removes neurons, heads or whole layers and needs recovery training. Minitron (Muralidharan et al., 2024, abstract) combines depth, width, attention and MLP pruning of Nemotron-4 15B with distillation-based retraining on less than 3% of the original data, reporting 8B and 4B models that needed up to 40 times fewer training tokens than training from scratch. Gromov et al. (2024, abstract) remove up to about half of the layers of open-weight models, choosing contiguous blocks by the similarity of representations across layers and healing with QLoRA, with little loss on question-answering benchmarks until a large fraction is removed. Both are evidence that deep layers of current models are partly redundant on those benchmarks, not that the removed layers carry no knowledge needed elsewhere.

### Activation-aware low rank by whitening

The truncated SVD of $W$ minimizes $\Vert W-\hat W\Vert_F$ over rank-$`r`$ matrices, but the quantity that matters is the output error $\Vert(W-\hat W)X\Vert_F$. Let $XX^\top/n=LL^\top$ be a Cholesky factorization of the input covariance. Then $\Vert(W-\hat W)X\Vert_F^2=n\Vert(W-\hat W)L\Vert_F^2$, and the substitution $Z=WL$, $\hat Z=\hat WL$ turns the problem into an ordinary low-rank approximation of $Z$. By Eckart–Young the optimum is $\hat Z=Z_r$, the truncated SVD, so

```math
\hat W=(WL)_r\thinspace L^{-1},\qquad\Vert(W-\hat W)L\Vert_F^2=\sum_{i>r}\sigma_i(WL)^2.
```

Each discarded singular value now equals the output error it causes, which is the "truncation-aware data whitening" of SVD-LLM (Wang et al., 2024, abstract). The result needs a well-conditioned covariance (add a small ridge to $XX^\top$) and calibration data representative of deployment; with anisotropic inputs it can differ greatly from plain SVD.

### Laboratory: SparseGPT, Wanda and whitened low rank

```python
# Pruning with second-order compensation (SparseGPT) vs Wanda vs magnitude, and
# activation-aware low rank by whitening.
import numpy as np

s45c_rng = np.random.default_rng(4560)
s45c_din, s45c_dout, s45c_n = 256, 128, 4096
s45c_A = s45c_rng.normal(size=(s45c_din, s45c_din)) / np.sqrt(s45c_din)
def s45c_inputs(n, rng):
    X = (s45c_A @ rng.normal(size=(s45c_din, n))) * np.linspace(0.3, 2, s45c_din)[:, None]
    X[:8] *= 8.0                                                         # a few outlier features
    return X
s45c_X = s45c_inputs(s45c_n, s45c_rng); s45c_Xt = s45c_inputs(s45c_n, s45c_rng)
s45c_W = s45c_rng.normal(size=(s45c_dout, s45c_din)) / np.sqrt(s45c_din)
s45c_H = s45c_X @ s45c_X.T; s45c_H += 0.01 * np.mean(np.diag(s45c_H)) * np.eye(s45c_din)
def s45c_err(Wp): return np.linalg.norm((s45c_W - Wp) @ s45c_Xt) / np.linalg.norm(s45c_W @ s45c_Xt)
def s45c_mask_from_score(score, pattern):
    M = np.ones_like(score, bool)
    if pattern == "50%":
        idx = np.argsort(score, 1)[:, : score.shape[1] // 2]; np.put_along_axis(M, idx, False, 1)
    else:                                                                # 2:4 along the input dimension
        g = score.reshape(score.shape[0], -1, 4); idx = np.argsort(g, 2)[:, :, :2]
        Mg = np.ones_like(g, bool); np.put_along_axis(Mg, idx, False, 2); M = Mg.reshape(score.shape)
    return M
def s45c_sparsegpt(W, H, pattern, block=32):
    U = np.linalg.cholesky(np.linalg.inv(H)).T                           # H^{-1} = U^T U, U upper triangular
    W = W.copy(); d = W.shape[1]; M = np.ones_like(W, bool)
    for b0 in range(0, d, block):
        b1 = min(d, b0 + block)
        sal = W[:, b0:b1] ** 2 / np.diag(U)[b0:b1][None, :] ** 2          # OBS saliency with current updates
        M[:, b0:b1] = s45c_mask_from_score(sal, pattern)
        for j in range(b0, b1):
            e = np.where(M[:, j], 0.0, W[:, j]) / U[j, j]
            W[:, j:] -= e[:, None] * U[j, j:][None, :]                     # compensate later columns
            W[~M[:, j], j] = 0.0
    return W
for s45c_pat, s45c_blocks in (("50%", (128, 256)), ("2:4", (32, 128))):
    mag = s45c_W * s45c_mask_from_score(np.abs(s45c_W), s45c_pat)
    wanda = s45c_W * s45c_mask_from_score(np.abs(s45c_W) * np.linalg.norm(s45c_X, axis=1)[None, :], s45c_pat)
    sg = []
    for s45c_b in s45c_blocks:
        sgpt = s45c_sparsegpt(s45c_W, s45c_H, s45c_pat, block=s45c_b)
        assert np.isclose((sgpt == 0).mean(), 0.5, atol=1e-9); sg.append(f"SparseGPT (mask blocks of {s45c_b}) {s45c_err(sgpt):.4f}")
    print(f"{s45c_pat:3s} sparsity, held-out relative output error: magnitude {s45c_err(mag):.4f}, Wanda {s45c_err(wanda):.4f}, " + ", ".join(sg))
# Wanda's score squared is the diagonal (OBD) saliency of the layer-output loss.
s45c_obd = 0.5 * np.diag(2 * s45c_X @ s45c_X.T)[None, :] * s45c_W ** 2
assert np.allclose(s45c_obd, (np.abs(s45c_W) * np.linalg.norm(s45c_X, axis=1)[None, :]) ** 2)

# Low rank: plain truncated SVD of W vs truncated SVD of W L with X X^T = L L^T (whitening).
s45c_Wl = s45c_rng.normal(size=(s45c_dout, s45c_din)) / np.sqrt(s45c_din)
s45c_C = s45c_X @ s45c_X.T / s45c_n
s45c_L = np.linalg.cholesky(s45c_C)
for s45c_r in (16, 32, 64):
    U, S, Vt = np.linalg.svd(s45c_Wl, full_matrices=False); plain = (U[:, :s45c_r] * S[:s45c_r]) @ Vt[:s45c_r]
    U2, S2, Vt2 = np.linalg.svd(s45c_Wl @ s45c_L, full_matrices=False)
    white = ((U2[:, :s45c_r] * S2[:s45c_r]) @ Vt2[:s45c_r]) @ np.linalg.inv(s45c_L)
    e_plain = np.linalg.norm((s45c_Wl - plain) @ s45c_Xt) / np.linalg.norm(s45c_Wl @ s45c_Xt)
    e_white = np.linalg.norm((s45c_Wl - white) @ s45c_Xt) / np.linalg.norm(s45c_Wl @ s45c_Xt)
    calib = np.linalg.norm((s45c_Wl - white) @ s45c_L); tail = np.sqrt(np.sum(S2[s45c_r:] ** 2))
    assert np.isclose(calib, tail)
    print(f"rank {s45c_r:3d}: held-out relative output error, plain SVD {e_plain:.4f}, whitened SVD {e_white:.4f}")
```

**Measured results.** On a 128×256 layer with correlated inputs and eight outlier features, 50% unstructured pruning gave held-out relative output errors of 0.2707 for magnitude, 0.2037 for Wanda, 0.2167 for SparseGPT with masks chosen in blocks of 128 columns and 0.1797 with the whole row as one block. For 2:4 sparsity the errors were 0.3588 for magnitude, 0.3579 for Wanda, and 0.3075 and 0.3211 for SparseGPT with blocks of 32 and 128. Wanda's squared score equalled the diagonal OBD saliency exactly. The SparseGPT result shows both claims of the theory: compensation helps most under the 2:4 constraint, and with the per-block sparsity constraint and stale saliencies, the unstructured mask can be slightly worse than Wanda's on a single layer. For low rank, the whitened SVD reduced the held-out relative output error from 0.8384 to 0.7535 at rank 16, from 0.6994 to 0.5724 at rank 32 and from 0.4502 to 0.3133 at rank 64, and its calibration error equalled the norm of the discarded singular values of $WL$.

### Research state, 2024–2026

The current frontier of post-training quantization combines three ideas derived above: rotations that make weights and activations incoherent (QuIP, QuaRot, SpinQuant), error-compensating rounding with a geometric interpretation and bounds (GPTQ as Babai's algorithm, with Chen et al. using the bound to design methods that avoid clipping), and vector or trellis codebooks that approach the rate–distortion limit at 2 bits (QuIP#, AQLM, QTIP). Hardware formats moved to small blocks with shared scales (MXFP4 and NVFP4), and FP4 training at scale has been reported with Hadamard transforms and stochastic rounding. Distillation is now usually on-policy for generative models and is studied with scaling laws; structured pruning plus distillation produces families of smaller models from one large one. Open questions include the interaction of quantization with long-context and reasoning behaviour, which perplexity does not measure, and whether precision scaling laws fitted at small scale hold for heavily over-trained models.

## Implementation laboratory

```python
import torch, torch.nn.functional as F, math
torch.manual_seed(0); torch.set_default_dtype(torch.float64)

# 1. Distillation gradient: d KL(p_T || p_S) / d z_S = (p_S - p_T) / tau, and its magnitude scales as 1/tau^2.
zT, zS = torch.randn(10) * 3, (torch.randn(10) * 3).requires_grad_()
for tau in (1.0, 4.0, 16.0):
    kl = F.kl_div(F.log_softmax(zS / tau, -1), F.softmax(zT / tau, -1), reduction="sum")
    g, = torch.autograd.grad(kl, zS)
    analytic = (F.softmax(zS / tau, -1) - F.softmax(zT / tau, -1)) / tau
    print(f"tau={tau:4.0f}: autograd vs analytic {(g - analytic).abs().max().item():.1e}; |grad| * tau^2 = {g.norm().item() * tau ** 2:.3f}")

# Finite differences on the temperature-scaled objective and shift invariance.
def soft_loss(student, teacher, temperature):
    return temperature**2 * F.kl_div(F.log_softmax(student / temperature, -1),
                                      F.softmax(teacher / temperature, -1),
                                      reduction="sum")

direction = torch.linspace(-1, 1, len(zS))
step = 1e-5
for tau in (1.0, 4.0, 16.0):
    loss = soft_loss(zS, zT, tau)
    grad, = torch.autograd.grad(loss, zS)
    difference = (soft_loss(zS + step * direction, zT, tau)
                  - soft_loss(zS - step * direction, zT, tau)) / (2 * step)
    torch.testing.assert_close(difference, grad @ direction, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(soft_loss(zS + 7, zT - 13, tau), loss)

# Fit one affine range in float64 using the tie rule stated in the chapter.
def encode_u2(calibration, inputs):
    lo = min(0.0, calibration.min().item())
    hi = max(0.0, calibration.max().item())
    scale = (hi - lo) / 3 if hi != lo else 1.0
    zero_point = round(-lo / scale)
    codes = ((inputs / scale).round() + zero_point).clamp(0, 3).to(torch.int64)
    return codes, scale, zero_point

zeros = torch.zeros(4)
codes, scale, zero_point = encode_u2(zeros, zeros)
torch.testing.assert_close((codes - zero_point) * scale, zeros)
constant = torch.full((4,), 2.)
codes, scale, zero_point = encode_u2(constant, torch.tensor([0., 2.]))
torch.testing.assert_close((codes - zero_point) * scale, torch.tensor([0., 2.]))
codes, scale, zero_point = encode_u2(torch.tensor([-.5, 1.]),
                                      torch.tensor([-3., -.25, 0., .25, .75, 4.]))
assert codes.tolist() == [0, 1, 1, 1, 3, 3]
assert (scale, zero_point) == (.5, 1)
activation = torch.tensor([2, 0]) - 1
weight = torch.tensor([3, 2]) - 2
assert .5 * .25 * (activation @ weight).item() == .125
print("Distillation finite differences and affine quantization boundary cases passed.")

# 2. SQNR of a Gaussian vs bits: measured with MSE-optimal clipping vs 6.02 b + 10 log10(3 sigma^2 / beta^2).
x = torch.randn(1_000_000)
def quant_sym(x, beta, b):
    # This even-level grid uses both endpoints; zero is halfway between two levels.
    max_code = 2 ** b - 1
    step = 2 * beta / max_code
    code = ((x + beta) / step).round().clamp(0, max_code)
    return code * step - beta


fixture = torch.tensor([-4.0, -3.0, -2.0, 0.0, 3.0, 4.0], dtype=torch.float64)
torch.testing.assert_close(quant_sym(fixture, beta=3.0, b=2),
                           torch.tensor([-3.0, -3.0, -3.0, 1.0, 3.0, 3.0], dtype=fixture.dtype))

for b in (4, 6, 8):
    best = min((((x - quant_sym(x, beta, b)) ** 2).mean().item(), beta) for beta in torch.linspace(1.5, 6, 46).tolist())
    mse, beta = best
    print(f"b={b}: best range +/-{beta:.2f} sigma, SQNR {10 * math.log10(1 / mse):.2f} dB; "
          f"uniform-noise formula at that range {6.02 * b + 10 * math.log10(3 / beta ** 2):.2f} dB")

# 3. GPTQ vs round-to-nearest (RTN), 3-bit per-row symmetric weights, correlated calibration inputs.
d_in, d_out, n = 256, 128, 4096
A = torch.randn(d_in, d_in) / math.sqrt(d_in); Xcal = (A @ torch.randn(d_in, n)) * torch.linspace(0.2, 3, d_in)[:, None]
Xtest = (A @ torch.randn(d_in, n)) * torch.linspace(0.2, 3, d_in)[:, None]
W = torch.randn(d_out, d_in) / math.sqrt(d_in)
bits = 3; qmax = 2 ** (bits - 1) - 1
def positive_scale(amax, max_code):
    return torch.where(amax > 0, amax / max_code, torch.ones_like(amax))


scale = positive_scale(W.abs().amax(dim=1, keepdim=True), qmax)
rtn = lambda w, s: (w / s).round().clamp(-qmax, qmax) * s
W_rtn = rtn(W, scale)
def gptq(W, X, scale, damp=0.01):
    H = X @ X.T; H += damp * H.diag().mean() * torch.eye(H.shape[0])
    U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)  # rows of chol(H^-1)
    W = W.clone(); Q = torch.zeros_like(W)
    for i in range(W.shape[1]):
        q = rtn(W[:, i:i + 1], scale)[:, 0]; Q[:, i] = q
        err = (W[:, i] - q) / U[i, i]
        W[:, i:] -= err[:, None] * U[i, i:][None, :]          # OBS compensation of the not-yet-quantized columns
    return Q
W_gptq = gptq(W, Xcal, scale)
rel = lambda Wq, X: ((W - Wq) @ X).norm().item() / (W @ X).norm().item()
print(f"3-bit relative output error on held-out inputs: RTN {rel(W_rtn, Xtest):.4f}, GPTQ {rel(W_gptq, Xtest):.4f}")

# 4. Activation outliers: per-tensor INT8 activations with and without SmoothQuant.
T = 512
Xa = torch.randn(T, d_in); Xa[:, :4] *= 60                                   # four outlier channels
Wl = torch.randn(d_in, d_out) / math.sqrt(d_in)
def q8_tensor(t):
    scale = positive_scale(t.abs().amax(), 127)
    return (t / scale).round().clamp(-127, 127) * scale


def q8_cols(t):
    scale = positive_scale(t.abs().amax(dim=0, keepdim=True), 127)
    return (t / scale).round().clamp(-127, 127) * scale


zeros = torch.zeros(3, 2)
torch.testing.assert_close(q8_tensor(zeros), zeros)
zero_and_constant = torch.tensor([[0.0, 2.0], [0.0, 2.0], [0.0, 2.0]])
torch.testing.assert_close(q8_cols(zero_and_constant), zero_and_constant)

ref = Xa @ Wl
naive = q8_tensor(Xa) @ q8_cols(Wl)
sm = Xa.abs().max(0).values ** 0.5 / Wl.abs().max(1).values ** 0.5            # alpha = 0.5
smooth = q8_tensor(Xa / sm) @ q8_cols(Wl * sm[:, None])
err = lambda Y: ((Y - ref).norm() / ref.norm()).item()
print(f"W8A8 relative error: per-tensor activations {err(naive):.4f}, with SmoothQuant {err(smooth):.4f}")

# 5. 50% pruning: magnitude vs Wanda (|W| * ||x_j||) on inputs with outlier features.
Xp = torch.randn(n, d_in); Xp[:, :8] *= 20
Wp = torch.randn(d_out, d_in) / math.sqrt(d_in)
def prune(score):
    k = d_in // 2; idx = score.argsort(1)[:, :k]; M = torch.ones_like(Wp); M.scatter_(1, idx, 0.); return Wp * M
for name, score in (("magnitude", Wp.abs()), ("Wanda", Wp.abs() * Xp.norm(dim=0)[None, :])):
    Wq = prune(score); print(f"{name:9s} 50% pruning: relative output error {((Xp @ (Wp - Wq).T).norm() / (Xp @ Wp.T).norm()).item():.4f}")

# 6. Eckart-Young: truncated SVD error equals the tail singular values.
M_ = torch.randn(200, 150); U, S, Vh = torch.linalg.svd(M_, full_matrices=False); r = 40
print(f"rank-{r} SVD error {(M_ - U[:, :r] @ torch.diag(S[:r]) @ Vh[:r]).norm():.6f} vs sqrt(sum tail sigma^2) {S[r:].pow(2).sum().sqrt():.6f}")
```

**Measured results.** The autograd and analytic distillation gradients agreed to $10^{-16}$. The product $\Vert\nabla\Vert\tau^2$ was 1.115, 1.112, and 1.026 for $\tau=1,4,16$, nearly constant, which confirms the $1/\tau^2$ scaling that the $\tau^2$ factor compensates. For a Gaussian, the MSE-optimal clipping range widened with the bit width ($\pm2.4\sigma$ at 4 bits, $\pm3.2\sigma$ at 6, and $\pm3.9\sigma$ at 8). The measured SQNR was 19.8, 29.9, and 40.6 dB, against 21.3, 30.8, and 41.1 dB from the uniform-noise formula at the same range. The formula omits clipping error and uses $2^b$ in place of $2^b-1$ levels, so it is optimistic, most noticeably at 4 bits, and each 2 extra bits gained about 10 dB rather than 12, because the optimal range also widens. With 3-bit per-row weights and correlated, unevenly scaled calibration inputs, GPTQ reduced the held-out relative output error from 0.293 (round-to-nearest) to 0.256, a 13% reduction in this synthetic setting. The gain depends on how correlated the inputs are, and published LLM results show much larger perplexity differences at 3 bits. With four activation channels scaled by 60, W8A8 with a per-tensor activation scale had relative error 0.066, and SmoothQuant ($\alpha=0.5$) reduced it to 0.012. With eight outlier input features, 50% magnitude pruning had relative output error 0.261, and Wanda 0.074. The truncated SVD error equalled the norm of the tail singular values to six decimals.

### Measure a distillation gradient at several temperatures

Let $z$ be the student logits, $t$ the teacher logits and $T$ a positive temperature. Write $q=\mathrm{softmax}(z/T)$ and $p=\mathrm{softmax}(t/T)$. Consider the soft loss $T^2\sum_i p_i\log(p_i/q_i)$. The teacher probabilities are fixed when taking this gradient. Only the $-\sum_i p_i\log q_i$ part depends on $z$. With scaled logits $u=z/T$, its derivative with respect to $u_j$ is $q_j-p_j$ because the derivative of $\log\sum_i e^{u_i}$ gives $q_j$ and $\sum_i p_i=1$. Differentiating $u_j=z_j/T$ contributes another factor of $1/T$. The gradient of the full scaled loss is therefore $T(q-p)$.

With teacher logits $(2,0)$ and student logits $(0,0)$ at $T=1$, the student gives $(1/2,1/2)$ and the teacher gives approximately $(0.881,0.119)$. The gradient points in direction $(-0.381,0.381)$, so a descent step increases the student's first logit relative to its second. At $T=2$, the teacher gives about $(0.731,0.269)$ and the scaled gradient becomes $(-0.462,0.462)$. Adding the same constant to every teacher or student logit cancels in its softmax denominator. A centered finite difference tests this gradient without relying on the same differentiation code.

```python
import numpy as np

def log_distribution(logits, temperature):
    scaled = logits / temperature
    scaled -= scaled.max()
    return scaled - np.log(np.exp(scaled).sum())

def soft_loss(student, teacher, temperature):
    p_log = log_distribution(teacher, temperature)
    q_log = log_distribution(student, temperature)
    return temperature**2 * (np.exp(p_log) @ (p_log - q_log))

teacher, student = np.array([2., 0.]), np.zeros(2)
step = 1e-5
for temperature in (0.5, 1, 2, 8):
    q = np.exp(log_distribution(student, temperature))
    p = np.exp(log_distribution(teacher, temperature))
    estimated = np.array([(soft_loss(student + d, teacher, temperature)
                           - soft_loss(student - d, teacher, temperature)) / (2 * step)
                          for d in np.eye(2) * step])
    np.testing.assert_allclose(estimated, temperature * (q - p), atol=1e-8)
    np.testing.assert_allclose(soft_loss(student + 20, teacher - 12, temperature),
                               soft_loss(student, teacher, temperature), atol=1e-12)

# Unsigned two-bit examples with additive zero point and nearest-even rounding.
for values, scale, zero, expected in [
    ([0., 0.], 1., 0, [0, 0]),
    ([2., 2.], 2/3, 0, [3, 3]),
    ([-2., -2.], 2/3, 3, [0, 0]),
    ([-2., .25, .75, 4.], .5, 1, [0, 1, 3, 3]),
]:
    actual = np.clip(np.rint(np.asarray(values) / scale) + zero, 0, 3)
    np.testing.assert_array_equal(actual, expected)
```

## Interview questions with model answers

**"Why multiply the distillation loss by $\tau^2$?"** The gradient of the softened KL with respect to student logits is $(p^S-p^T)/\tau$, which scales as $1/\tau^2$ for large $\tau$. Multiplying by $\tau^2$ keeps its magnitude independent of temperature relative to the hard-label term.

**"Derive the GPTQ/OBS update."** Minimize $\frac12\delta^\top H\delta$ subject to fixing one coordinate's change to the rounding error $e$. A Lagrange multiplier gives $`\delta=-\frac{e}{[H^{-1}]_{qq}}H^{-1}e_q`$, with loss increase $`e^2/(2[H^{-1}]_{qq})`$. Here $H=2XX^\top$ from calibration inputs.

**"Why are LLM activations hard to quantize, and what does SmoothQuant do?"** A few channels carry huge outliers, so a per-tensor scale wastes the range for every other channel. SmoothQuant divides activation channels by $s_j$ and multiplies the corresponding weight rows by $s_j$, an exact identity that moves the range problem into the weights, where per-channel quantization handles it.

**"Is a 4-bit model four times faster?"** No. It reads four times fewer weight bytes, which helps bandwidth-bound decoding at small batches, but dequantization costs instructions, and compute-bound regimes see little or negative gain. Measure with the real kernels.

**"Magnitude pruning versus Wanda?"** Magnitude ignores the scale of the inputs. Wanda multiplies by the input feature norm, so weights that multiply large (outlier) features are kept. It approximates the layer-output error without any weight updates.

**"When is 50% unstructured sparsity faster?"** Almost never on GPUs, unless the pattern is 2:4 with sparse tensor cores (up to 2× in the GEMM) or the sparsity is very high and served by specialized kernels. It still saves memory if stored compactly.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Compression questions combine numerical analysis (quantization error), optimization (what the compressed model should match), and hardware (which savings become speedups).

**Q1 (math). "What is the error of uniform $b$-bit quantization, and how does it scale with $b$?"** A uniform quantizer with step $\Delta$ maps each value to the nearest grid point. If the value is spread over many steps, the rounding error is approximately uniform on $[-\Delta/2,\Delta/2]$, with mean zero and variance $\Delta^2/12$. For a range $[-R,R]$ covered by $2^b$ levels, $\Delta=2R/2^b$, so each extra bit halves $\Delta$ and quarters the error variance, which in signal-to-noise terms is the classic $6.02$ dB per bit. The range is the crux: for Gaussian weights, clipping the range at a few standard deviations reduces $\Delta$ for most values at the cost of large errors for the few clipped ones, and the optimal clipping point depends on $b$ (around $2.5\sigma$ to $4\sigma$ for 4 to 8 bits). A single outlier that forces $R$ to be large inflates the error for every other value in the group, which is why the granularity of scales (Q2) matters so much.

**Q2 (depth). "Per-tensor, per-channel, or per-group scales: what is the trade-off?"** With one scale per tensor, the largest magnitude in the whole tensor sets the step for all values. Per-channel scales (one per output row of a weight matrix) adapt to rows of different magnitudes and cost one scale per row; for weights they are almost free in compute, because the scale can be applied to the output of the matrix multiplication. Per-group scales (one per block of, for example, 128 consecutive values within a row) limit the influence of outliers further and are standard for 4-bit weight quantization (GPTQ and AWQ formats), at a storage cost of about $16/128=0.125$ extra bits per weight for 16-bit scales. In the laboratory's $64\times512$ Gaussian matrix with one row scaled by 20 and a few entries of 40, 4-bit quantization with one scale per tensor rounds almost every ordinary weight to zero (RMS error $1.00$, the weights' own scale), while per-row scales give $0.18$ and per-group scales of 128 give $0.17$. Activations are harder: per-token scales are cheap and dynamic, but outliers in LLM activations concentrate in a few channels, which per-token scaling does not isolate, and per-channel activation scales cannot be factored out of the matrix multiplication directly. This motivates the equivalence transforms of Q3.

**Q3 (math). "Explain the equivalence transform behind SmoothQuant and AWQ."** For a linear layer $Y=XW$, scaling input channel $j$ of $X$ by $1/s_j$ and row $j$ of $W$ by $s_j$ leaves the product unchanged: $Y=(X\mathrm{diag}(s)^{-1})(\mathrm{diag}(s)W)$. SmoothQuant chooses $s_j=\max\vert X_j\vert^\alpha/\max\vert W_j\vert^{1-\alpha}$, with $\alpha\approx0.5$, which migrates the difficulty of activation outliers into the weights, making both quantizable to 8 bits. AWQ uses the same transform for weight-only quantization: it identifies the small fraction of weight channels that multiply large activations, which matter most for the output, and scales them up before quantization so they are represented with relatively finer resolution, searching $s$ to minimize the output error on calibration data. The division of $X$ by $s$ is folded into the preceding layer (for example the normalization's scale), so inference cost is unchanged. The laboratory verifies that the transform is exact before quantization; with one activation channel 50 times larger than the others, the relative error of 8-bit weight-and-activation quantization falls from $`5.2\%`$ to $`1.2\%`$ with smoothing.

**Q4 (depth). "How does quantization-aware training learn through rounding, and when is it worth the cost?"** QAT inserts fake quantization (quantize then dequantize) in the forward pass and uses the straight-through estimator, treating rounding as the identity in the backward pass (Chapter 2, Q11), so the weights learn to be robust to quantization. Learned step size quantization (LSQ, Esser et al., 2020) also learns the scale by gradient descent, with a gradient that accounts for how rounding error changes with the step. QAT recovers most of the accuracy lost by post-training quantization at very low bit widths (2 to 4 bits) and for small or sensitive models, but requires a training pipeline, data, and compute comparable to fine-tuning. For large language models at 4 or 8 bits, post-training methods such as GPTQ and AWQ, with a few hundred calibration samples, are usually good enough, which is why they dominate; QAT is used when the target is lower precision or when post-training error is unacceptable.

**Q5 (depth). "Distilling a large language model into a small one: forward KL, reverse KL, or on-policy distillation?"** Word-level distillation minimizes, at each position of teacher-forced training text, the forward KL from the teacher's next-token distribution to the student's, which is mass-covering: the student must spread probability over everything the teacher considers plausible, which a small student may do badly, producing samples that mix modes. Reverse KL, $\mathrm{KL}(q_{\text{student}}\Vert p_{\text{teacher}})$, evaluated on the student's own samples, is mode-seeking and was found to give better generation quality (MiniLLM, Gu et al., 2024). On-policy (generalized) distillation trains on sequences sampled from the student, scored by the teacher's token distributions, which removes the train–test mismatch of teacher forcing, since the student learns to recover from its own errors (Agarwal et al., 2024). Sequence-level distillation, fine-tuning on the teacher's generated outputs, is simplest and is what "distilled" reasoning models use (Chapter 36, Q7). The choice of divergence is the same one as in variational inference (Chapter 3, Q2).

**Q6 (depth). "What does 2:4 structured sparsity buy on GPUs, and why does unstructured sparsity usually not?"** Ampere and later GPUs' sparse tensor cores accept matrices in which every group of four consecutive weights has at most two nonzeros, storing the two values and a 2-bit index for each. This halves the multiply-accumulate work and the weight storage, and NVIDIA reports up to about twice the matrix-multiplication throughput, with end-to-end speedups typically lower (often 1.3 to 1.5 times) because other operations are unaffected. Unstructured sparsity at 50% has irregular memory access and indexing overhead that cancels the savings on GPUs; it pays off only at very high sparsity (above roughly 90%) with specialized kernels, or on CPUs and specialized hardware. Pruning to 2:4 patterns loses more accuracy than unstructured pruning at the same density, so it is usually followed by fine-tuning or performed with second-order methods (SparseGPT) or activation-aware criteria (Wanda, discussed in the short questions above).

**Q7 (breadth). "What is the lottery ticket hypothesis, and what has held up?"** Frankle and Carbin (2019) found that dense networks contain sparse subnetworks that, trained in isolation from the same initialization, reach the accuracy of the full network: train, prune the smallest-magnitude weights, rewind the remaining weights to their initial values, and retrain. Resetting to a new random initialization instead fails, so the initialization matters. For larger networks, rewinding to the initialization fails, but rewinding to weights from early in training (a few hundred to a few thousand steps) works (Frankle et al., 2020), linked to the point after which training becomes stable to SGD noise (linear mode connectivity). The practical impact has been limited, because finding the ticket requires training the dense network first, so it does not save training compute; its scientific value is the evidence that overparameterization helps optimization, by containing many trainable subnetworks, more than it helps representation.

**Q8 (stats). "How much calibration data does post-training quantization need, and does its domain matter?"** GPTQ and AWQ typically use about 128 sequences of 2,048 tokens. The calibration data are used to estimate second-order statistics of each layer's inputs (the Hessian $XX^\top$ in GPTQ, activation magnitudes in AWQ), and these statistics converge with fairly few tokens, since each sequence contributes thousands of token vectors. Domain matters more than size: calibrating on generic web text and evaluating on code or another language can lose noticeably more accuracy than calibrating in-domain, because the important channels differ, and very small or unrepresentative calibration sets lead to overfitting of the quantization to those samples, which AWQ's search over a few scale parameters is less prone to than GPTQ's per-weight updates. Evaluate the quantized model on the target tasks, not only on perplexity, since perplexity on generic text can hide losses in specific capabilities such as arithmetic or long-context retrieval.


**Q9 (math). "What does GPTQ compute, geometrically, and how large can its error be?"** For one row, GPTQ minimizes $(w-q)^\top H(w-q)$ over grid points, with $H$ the input second-moment matrix. Writing $H=R^\top R$ with $R$ upper triangular turns this into finding the lattice point $sRc$ closest to $Rw$. Processing coordinates from last to first, rounding each after compensating for the errors already made, is Babai's nearest-plane algorithm on that lattice, and the compensation is the OBS update. Without clipping, the error is $s^2\sum_iR_{ii}^2f_i^2\le\frac{s^2}{4}\sum_iR_{ii}^2$ with rounding residuals $f_i$, and about $\frac{s^2}{12}\sum_iR_{ii}^2$ if the residuals are uniform, against $\frac{s^2}{12}\mathrm{tr}H$ for round-to-nearest. In the laboratory the two algorithms agreed on 200 of 200 rows, the measured errors were 0.01269 and 0.04343 against predictions of 0.01284 and 0.04335, and the bound was never exceeded. The ratio $\sum_iR_{ii}^2/\mathrm{tr}H$ is the quantity to compute before expecting GPTQ to beat round-to-nearest; it depends on the column order, which is why act-order matters.

**Q10 (depth). "Why do rotation methods make 4-bit activations possible, and what must hold for them to be exact?"** For any fixed input chosen independently of the signs, a random-sign Hadamard rotation bounds the largest coordinate with high probability: by Hoeffding's inequality and a union bound, the ratio of maximum to RMS is at most $\sqrt{2\ln(2n/\delta)}$, about 5.2 for $n=4096$, however concentrated the vector was. In the laboratory it fell from 37.3 to 3.27 and the 4-bit per-token error fell from 0.486 to 0.125. Exactness needs computational invariance: the rotation applied to activations must be undone in the weights ($`xW=(xQ)(Q^\top W)`$), and every nonlinearity in between must commute with it. RMSNorm without its scale does, because rotations preserve norms; LayerNorm's mean subtraction does not, so it is first rewritten in RMSNorm form. Rotations that cannot be folded into weights are applied online with a fast Hadamard transform. Learned rotations (SpinQuant) are used because random ones vary in quality.

**Q11 (stats). "Why does distilling from a teacher's probabilities help even when the student has the same architecture as the teacher?"** Because the soft-label objective is the conditional expectation of the one-hot objective given the input, it estimates the same risk with less variance: the law of total variance removes the label-noise term. In the laboratory, a well-specified student trained on 200 examples had excess risk 0.1370 with one-hot labels, 0.0084 with a noisy teacher and 0.0007 with the Bayes probabilities, and the per-example loss variance fell from 0.433 to 0.138 at equal mean. The benefit depends on the teacher approximating the Bayes probabilities (Menon et al.); students often do not match their teachers closely even when they could (Stanton et al.), and with a large capacity gap a weaker teacher can be the better one.

```python
# Checks for the interview answers of this section.
import numpy as np
rng = np.random.default_rng(0)

# Q1: uniform quantization error variance and 6 dB per bit.
x = rng.uniform(-1, 1, 1_000_000)
for b in (4, 6, 8):
    D = 2 / 2 ** b; xq = np.clip(np.round(x / D) * D, -1, 1); err = xq - x
    print(f"Q1 b={b}: error variance {err.var():.3e}, Delta^2/12 {D ** 2 / 12:.3e}, SQNR {10 * np.log10(x.var() / err.var()):.2f} dB")

# Q2: per-tensor vs per-row vs per-group 4-bit quantization of a matrix with an outlier row and outlier entries.
W = rng.standard_normal((64, 512)); W[3] *= 20; W[10, ::97] = 40
def quant(M, axis_groups):
    out = np.empty_like(M)
    for idx in axis_groups(M):
        amax = np.abs(M[idx]).max()
        scale = amax / 7 if amax > 0 else 1.0
        out[idx] = np.clip(np.round(M[idx] / scale), -7, 7) * scale
    return out
per_tensor = lambda M: [np.s_[:, :]]
per_row = lambda M: [np.s_[i, :] for i in range(M.shape[0])]
per_group = lambda M: [np.s_[i, j:j + 128] for i in range(M.shape[0]) for j in range(0, M.shape[1], 128)]
normal = np.ones(W.shape, bool); normal[3] = False; normal[10, ::97] = False
for name, g in (("per-tensor", per_tensor), ("per-row", per_row), ("per-group-128", per_group)):
    e = quant(W, g) - W; print(f"Q2 {name:14s}: RMS error on ordinary weights {np.sqrt((e[normal] ** 2).mean()):.4f}")

# Q3: the scaling transform is exact; with activation outliers it reduces 8-bit quantization error.
X = rng.standard_normal((256, 64)); X[:, 5] *= 50; Wl = rng.standard_normal((64, 32)); Y = X @ Wl
def q8(M):
    s = np.abs(M).max() / 127; return np.round(M / s) * s
alpha = 0.5; s = np.abs(X).max(0) ** alpha / np.abs(Wl).max(1) ** (1 - alpha)
Xs, Ws = X / s, Wl * s[:, None]
print("Q3 transform exactness:", np.abs(Xs @ Ws - Y).max(), " W8A8 relative error without / with smoothing:",
      round(np.linalg.norm(q8(X) @ q8(Wl) - Y) / np.linalg.norm(Y), 4), round(np.linalg.norm(q8(Xs) @ q8(Ws) - Y) / np.linalg.norm(Y), 4))

# Q6: a 2:4 mask keeps the two largest of every four weights.
w = rng.standard_normal(16); groups = w.reshape(-1, 4); mask = np.zeros_like(groups, bool)
np.put_along_axis(mask, np.argsort(-np.abs(groups), 1)[:, :2], True, 1)
print("Q6 nonzeros per group of four:", mask.sum(1).tolist(), " kept fraction of squared magnitude:", round((groups[mask] ** 2).sum() / (groups ** 2).sum(), 3))
```

## Exercises

**Exercise 45.1.** Compute the SQNR in dB for 8-bit uniform quantization of a signal uniformly distributed over the full range.

*Solution.* For uniform $x$ on $[-\beta,\beta]$, $\sigma_x^2=\beta^2/3$, so the second term is $10\log_{10}1=0$ and $\mathrm{SQNR}\approx6.02\cdot8=48.2$ dB.

**Exercise 45.2.** Show that with $H=I$ (uncorrelated inputs of unit variance), GPTQ reduces to round-to-nearest.

*Solution.* $H^{-1}=I$ has zero off-diagonal entries, so the compensation $\delta$ for the other coordinates vanishes, and each weight is simply rounded.

**Exercise 45.3.** A linear layer receives inputs whose first channel has standard deviation 50 and the rest 1. With weights i.i.d., which weights does Wanda keep that magnitude pruning may remove?

*Solution.* Weights in column 1, which multiply the outlier channel. Their contribution to the output is scaled by 50, so even small-magnitude weights there matter more than large ones elsewhere.

**Exercise 45.4.** When does a rank-$`r`$ factorization of an $m\times n$ layer reduce FLOPs?

*Solution.* It reduces FLOPs when $r(m+n)< mn$, that is, $r< mn/(m+n)$. For a $4096\times4096$ layer, the threshold is $r<2048$.


**Exercise 45.5.** Show that Wanda's score is the Optimal Brain Damage saliency of the layer-output loss with a diagonal Hessian.

*Solution.* For one row, $\Vert(w-\hat w)^\top X\Vert^2$ has Hessian $2XX^\top$. Its diagonal entry for input $j$ is $2\Vert X_{j,:}\Vert^2$, so OBD's saliency $\frac12H_{jj}w_j^2=\Vert X_{j,:}\Vert^2w_j^2=(|w_j|\Vert X_{j,:}\Vert)^2$, the square of Wanda's score. Ranking by either gives the same mask.

**Exercise 45.6.** Derive the optimal rank-$`r`$ approximation of $W$ under the output loss $\Vert(W-\hat W)X\Vert_F$.

*Solution.* With $XX^\top=LL^\top$, the loss equals $\Vert(W-\hat W)L\Vert_F$. Since $L$ is invertible, $\hat W\mapsto\hat WL$ is a bijection on rank-$`r`$ matrices, so the optimum is $`\hat WL=(WL)_r`$ by Eckart–Young, $`\hat W=(WL)_rL^{-1}`$, with loss $\big(\sum_{i>r}\sigma_i(WL)^2\big)^{1/2}$.

**Exercise 45.7.** How many bits per element does a block-scaled format with $b$-bit elements, block size $g$ and $k$-bit scales use, and what are the values for MXFP4, NVFP4 and INT4 with FP16 scales per 128?

*Solution.* $b+k/g$: $4+8/32=4.25$, $4+8/16=4.5$ (plus a negligible per-tensor FP32 scale) and $4+16/128=4.125$.

**Exercise 45.8.** A kernel groups a row of 130 weights into groups of 64. Each weight uses four packed bits and each group has one 16-bit scale. The runtime can either pack just the valid weights or pad the final group to 64. How many bytes are needed by either layout, and what compression factor do they give relative to BF16? A larger layer uses many such rows. What else do you need to predict the latency?

*Solution.* There are three groups because $\lceil130/64\rceil=3$. Their scales use six bytes. The unpadded codes occupy $130/2=65$ bytes, giving 71 bytes. With padding, the last group uses 64 codes even though only two are live. There are $3\cdot64=192$ stored codes, or 96 bytes, giving 102 bytes in all. BF16 would use 260 bytes, so the two ratios are $260/71\approx3.66$ and $260/102\approx2.55$, before alignment, headers or a zero point. To estimate latency, check which layout can use the fused kernel, how it loads codes and scales, and whether the serving workload is constrained by weight reads, arithmetic, or another resource. A padded layout can still run faster if it permits more efficient memory accesses and dispatch. Compare actual operators on the target shape and require comparable model quality.

## Fundamentals and follow-up

### Quantization error

**Fundamentals.** A quantizer rounds to the nearest multiple of 0.25, with no clipping for the given values. Quantize 0.62 and give its absolute error.

**Follow-up.** For a uniform grid with positive spacing $\Delta$, prove the usual $\Delta/2$ absolute error bound in the interior. Say when it fails.

### Worked solutions

**Fundamentals.** The neighboring grid values are 0.50 and 0.75. Since 0.62 is 0.12 from the first and 0.13 from the second, it rounds to 0.50 and has error 0.12.

**Follow-up.** Between two neighboring grid points the two distances add to $\Delta$. The smaller must be at most half that sum. Nearest rounding therefore stays within $\Delta/2$ in cells bounded by valid values. Clipping a number far outside the grid range can produce arbitrarily larger error.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Deep Learning (Fall 2026)](source:C02); [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

For the theory sections: Menon et al., "Why distillation helps: a statistical perspective" ([arXiv:2005.10419](https://arxiv.org/abs/2005.10419)); Stanton et al., "Does knowledge distillation really work?" ([2106.05945](https://arxiv.org/abs/2106.05945)); Busbridge et al., "Distillation scaling laws" ([2502.08606](https://arxiv.org/abs/2502.08606)); Gu et al., "MiniLLM" ([2306.08543](https://arxiv.org/abs/2306.08543)); Ross, Gordon and Bagnell, "A reduction of imitation learning and structured prediction to no-regret online learning" (AISTATS 2011); Gersho and Gray, *Vector Quantization and Signal Compression* (1992); Chen et al., "The geometry of LLM quantization: GPTQ as Babai's nearest plane algorithm" ([2507.18553](https://arxiv.org/abs/2507.18553)); Chee et al., "QuIP" ([2307.13304](https://arxiv.org/abs/2307.13304)); Tseng et al., "QuIP#" and "QTIP" ([2402.04396](https://arxiv.org/abs/2402.04396), [2406.11235](https://arxiv.org/abs/2406.11235)); Egiazarian et al., "AQLM" ([2401.06118](https://arxiv.org/abs/2401.06118)); Liu et al., "SpinQuant" ([2405.16406](https://arxiv.org/abs/2405.16406)); Rouhani et al., "Microscaling data formats" ([2310.10537](https://arxiv.org/abs/2310.10537)); NVIDIA, "Pretraining large language models with NVFP4" ([2509.25149](https://arxiv.org/abs/2509.25149)); Castro et al., "Quartet" ([2505.14669](https://arxiv.org/abs/2505.14669)); Kumar et al., "Scaling laws for precision" ([2411.04330](https://arxiv.org/abs/2411.04330)); Muralidharan et al., "Minitron" ([2407.14679](https://arxiv.org/abs/2407.14679)); Gromov et al. ([2403.17887](https://arxiv.org/abs/2403.17887)); Wang et al., "SVD-LLM" ([2403.07378](https://arxiv.org/abs/2403.07378)).

Hinton, Vinyals, and Dean, "Distilling the knowledge in a neural network" (2015). Kim and Rush, "Sequence-level knowledge distillation" (2016). Agarwal et al., "On-policy distillation of language models" (ICLR 2024). Jacob et al. (CVPR 2018) on integer arithmetic. Nagel et al., "A white paper on neural network quantization" (2021). Frantar et al., "GPTQ" (ICLR 2023). Lin et al., "AWQ" (MLSys 2024). Xiao et al., "SmoothQuant" (ICML 2023). Dettmers et al., "LLM.int8()" (NeurIPS 2022) and "QLoRA" (NeurIPS 2023). Ashkboos et al., "QuaRot" (2024). LeCun et al., "Optimal brain damage" (1990), and Hassibi and Stork, "Optimal brain surgeon" (1993). Frantar and Alistarh, "SparseGPT" (ICML 2023). Sun et al., "Wanda" (ICLR 2024). Frankle and Carbin, "The lottery ticket hypothesis" (ICLR 2019). Han et al., "Deep compression" (ICLR 2016). The quantization chapter of [D2L](source:B02) and the efficient-ML material in [MIT 6.7960](source:B03) give background.
