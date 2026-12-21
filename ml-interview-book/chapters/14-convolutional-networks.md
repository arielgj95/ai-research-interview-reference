# Convolutional networks

To detect a change in brightness along a row of pixels, compare neighbors. If their intensities are $2,2,7,7$, applying the two weights $(-1,1)$ to each neighboring pair gives $2-2=0$, $7-2=5$, and $7-7=0$. The large response marks the boundary. The same two weights find the same kind of change wherever it occurs.

A convolutional layer uses this idea in two dimensions and across channels, such as the red, green, and blue values at each pixel. Instead of choosing a separate detector for each location, it learns small sets of weights and reuses them across the image. We can count the weights, calculate the output size, and predict what happens when the input moves by following where those weights are applied.

## From a dense layer to a convolution

A dense layer on a $224\times224\times3$ image flattened to $150{,}528$ inputs, with 1,000 hidden units, needs about 150 million weights for its first layer alone, and it treats a pixel in the top-left corner and its neighbour as unrelated inputs whose relation must be learned from data. Two restrictions turn it into a convolution.

**Local connectivity.** Each output unit connects only to a small spatial neighbourhood of the input, for example $3\times3$ pixels across all input channels. Images have local structure: edges, textures, and parts are spatially compact.

**Weight sharing.** The same local weights are used at every spatial position. A feature detector useful in one place is useful everywhere.

With both, a layer mapping $C_{\text{in}}$ channels to $C_{\text{out}}$ channels with $k\times k$ kernels has $C_{\text{out}}C_{\text{in}}k^2+C_{\text{out}}$ parameters, independent of image size: for 3 input channels, 64 output channels, and $3\times3$ kernels, that is $64\cdot3\cdot9+64=1{,}792$ parameters.

### What deep-learning libraries call convolution

For input $x\in\mathbb{R}^{C_{\text{in}}\times H\times W}$ and kernel $w\in\mathbb{R}^{C_{\text{out}}\times C_{\text{in}}\times k\times k}$, a convolution layer computes

```math
y_{o,i,j}=b_o+\sum_{c=1}^{C_{\text{in}}}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1}w_{o,c,u,v}\thinspace x_{c,\thinspace is+u-p,\thinspace js+v-p},
```

with stride $s$, padding $p$, and zero values outside the input. Mathematically this is cross-correlation; true convolution flips the kernel, $x_{i-u}$ instead of $x_{i+u}$. Since kernels are learned, the distinction is immaterial for learning (a learned kernel can absorb the flip), but it matters when porting signal-processing code or interpreting filters. Each output channel sums over all input channels: a filter is a 3D block spanning the full channel depth.

### Output size

For input size $n$ (height or width), kernel size $k$, padding $p$, stride $s$, and dilation $d$, the effective kernel extent is $d(k-1)+1$ and the output size is

```math
n_{\text{out}}=\Big\lfloor\frac{n+2p-d(k-1)-1}{s}\Big\rfloor+1.
```

To see why, the padded input has $n+2p$ positions; the kernel's first tap can start at positions $0,s,2s,\ldots$ as long as its last tap, $d(k-1)$ positions later, stays inside, so the starting position $t$ satisfies $t\le n+2p-1-d(k-1)$; counting multiples of $s$ in that range gives the formula. If $n+2p< d(k-1)+1$, there is no position where the full dilated kernel fits. With no padding and stride one, the output loses $d(k-1)$ positions when the kernel fits. For ordinary dilation $d=1$, this is $k-1$. To preserve size with stride one and symmetric padding, we need $2p=d(k-1)$. Such an integer $p$ exists when the effective kernel size $d(k-1)+1$ is odd. If it is even, preserving the size requires asymmetric padding. For a $224$ input with a $7\times7$ kernel, stride 2, padding 3 (the ResNet stem), $\lfloor(224+6-6-1)/2\rfloor+1=112$.

Padding exists so that layers do not shrink the map, and so that border pixels contribute to as many outputs as interior ones; zero padding nevertheless gives networks a cue about absolute position near borders, a point that matters for equivariance below. Downsampling by stride or pooling reduces spatial resolution, increases the receptive field, and reduces computation, at the cost of discarding fine spatial information that tasks such as segmentation must recover.

## Equivariance and invariance

### Translation equivariance

Let $T_\delta$ shift an image by $\delta$ pixels, $`(T_\delta x)_i=x_{i-\delta}`$, and consider a stride-1 convolution on an infinite (or circular) domain. Then

```math
(w\ast T_\delta x)_i=\sum_uw_u(T_\delta x)_{i+u}=\sum_uw_ux_{i+u-\delta}=(w\ast x)_{i-\delta}=(T_\delta(w\ast x))_i.
```

Convolution commutes with translation: shifting the input shifts the output by the same amount. Elementwise nonlinearities also commute with translation, so a stack of stride-1 convolutions and pointwise activations is translation-equivariant. Conversely, every linear, translation-equivariant map on signals is a convolution: equivariance plus linearity forces weight sharing.

**Why real CNNs are only approximately equivariant.** Strided convolutions and pooling are equivariant only to shifts by multiples of the stride; a one-pixel shift of the input can change a strided network's output substantially, an effect of aliasing, since subsampling without low-pass filtering folds high frequencies into low ones (Zhang, 2019, added blur before downsampling to reduce it). Zero padding lets networks infer absolute position near borders, so features can depend on location. Finite images have edges, so shifting moves content out of the frame. Measured accuracy of standard CNNs can change under shifts of a few pixels.

### From equivariance to invariance

Classification should be invariant: the label should not change when the object moves. A CNN obtains approximate invariance by stacking equivariant feature extractors and then pooling globally. Global average pooling over the final feature map, $\frac{1}{HW}\sum_{i,j}y_{c,i,j}$, is invariant to permutations, and hence to translations, of spatial positions; it also removes the dense layer's dependence on input size and drastically reduces parameters compared with flattening. Local max pooling provides small amounts of invariance to local jitter. Invariance to rotation, scale, or viewpoint is not built into standard convolution and must come from data augmentation, group-equivariant convolutions (which share weights across rotations as well as translations), or learned transformations (spatial transformer networks, deformable convolutions). Coordinate channels (CoordConv) deliberately add position information when the task depends on absolute location.

## Receptive fields

The receptive field of a unit is the region of the input that can influence it. For a stack of layers with kernel sizes $k_l$ and strides $s_l$, the receptive field $r_l$ and the "jump" $j_l$ (the distance in input pixels between adjacent units of layer $l$) follow

```math
j_l=j_{l-1}s_l,\qquad r_l=r_{l-1}+(k_l-1)\thinspace j_{l-1},\qquad r_0=1,\ j_0=1.
```

Each new layer extends the field by $k_l-1$ steps of the previous layer's spacing. For $L$ stride-1 $3\times3$ layers, $r=1+2L$: two stacked $3\times3$ convolutions see $5\times5$, and three see $7\times7$. VGG's argument for small kernels follows: three $3\times3$ layers cover the same $7\times7$ field as one $7\times7$ layer with $3\cdot9C^2=27C^2$ weights instead of $49C^2$, and with three nonlinearities instead of one. Strides multiply the jump and make later layers grow the field quickly; dilation inserts $d-1$ gaps between kernel taps, multiplying a layer's contribution by $d$, so stacks with exponentially increasing dilation ($1,2,4,8,\ldots$) cover a field exponentially large in depth without downsampling, as in WaveNet and DeepLab.

The theoretical receptive field overstates what a unit actually uses. The effective receptive field, measured by the magnitude of the gradient of a unit with respect to each input pixel, is roughly Gaussian and concentrated at the centre, growing like $\sqrt L$ rather than $L$ with depth (Luo et al., 2016), because the many paths through the network overlap most at the centre. A network can therefore need far more depth or downsampling than the theoretical field suggests to integrate global context, one motivation for attention.

## Cost and efficient variants

### Parameters and FLOPs

A convolution with $C_{\text{in}}$ inputs, $C_{\text{out}}$ outputs, a $k\times k$ kernel, and an $H_{\text{out}}\times W_{\text{out}}$ output performs

```math
\text{FLOPs}\approx2\thinspace C_{\text{in}}C_{\text{out}}k^2H_{\text{out}}W_{\text{out}}
```

per image, the factor 2 counting a multiply and an add. A $3\times3$ convolution with 256 input and 256 output channels on a $56\times56$ map costs $2\cdot256\cdot256\cdot9\cdot3136\approx3.7$ GFLOPs. A $1\times1$ convolution is a dense layer applied at every pixel independently: exactly a token-wise MLP over spatial positions, the same structure as a Transformer's feed-forward sublayer. The ResNet bottleneck block exploits this: a $1\times1$ layer reduces 256 channels to 64, a $3\times3$ layer operates at 64 channels, and a $1\times1$ layer expands back to 256. Its weights number $256\cdot64+9\cdot64\cdot64+64\cdot256=69{,}632$, against $2\cdot9\cdot256^2\approx1.18$ million for two $3\times3$ layers at 256 channels.

### Grouped and depthwise-separable convolutions

A grouped convolution splits the channels into $g$ groups and convolves each group separately, dividing parameters and FLOPs by $g$; ResNeXt uses many groups as "cardinality". Groups prevent information exchange between groups within the layer, which can limit expressivity; ShuffleNet shuffles channels between groups across layers to restore mixing.

A depthwise convolution uses as many groups as there are input channels. Each group can produce several outputs from its one input channel. The number of filters per input channel is the **channel multiplier**. For 3 input channels and multiplier 2, the layer has 6 distinct filters, so a $3\times3$ depthwise layer has $6\cdot9=54$ weights before bias. Each of its 6 outputs still depends on only one input channel. A following pointwise layer with 4 outputs uses $6\cdot4=24$ weights and mixes all 6 features at each position. The resulting block has 78 weights, compared with $3\cdot4\cdot9=108$ for a dense $3\times3$ convolution. For larger channel counts the savings can be much larger, and the factorized layer restricts the filters it can represent.

The standard depthwise-separable block uses multiplier 1. Its depthwise stage has one filter per input channel, and its $1\times1$ pointwise stage mixes those channels. Its cost relative to a standard convolution is

```math
\frac{Ck^2HW+C\thinspace C_{\text{out}}HW}{C\thinspace C_{\text{out}}k^2HW}=\frac{1}{C_{\text{out}}}+\frac{1}{k^2},
```

about $1/9$ for $3\times3$ kernels and many channels. MobileNets, Xception, and EfficientNet are built from such blocks. Fewer FLOPs do not translate proportionally into speed: depthwise convolutions have very low arithmetic intensity (each weight is used across few channels, each input element participates in few multiply-adds), so they are memory-bound on GPUs, and a network with 9 times fewer FLOPs may be only 2 to 3 times faster, or slower than a well-optimized dense convolution. Measured latency on target hardware, not FLOPs, should guide efficiency decisions (Chapter 46).

**Separable filters** factor a $k\times k$ kernel into a $k\times1$ and a $1\times k$ kernel, reducing cost from $k^2$ to $2k$ per output; exact for rank-one kernels such as the Gaussian blur, an approximation otherwise (Inception v3 used factorized $7\times1$ and $1\times7$ convolutions).

### Transposed convolution and upsampling

Decoders in segmentation and generative models must increase spatial resolution. A transposed convolution (sometimes misnamed "deconvolution") is the gradient of a strided convolution with respect to its input: it scatters each input value, weighted by the kernel, into a larger output. When the kernel size is not divisible by the stride, output pixels receive contributions from unequal numbers of input positions, producing checkerboard artifacts (Odena et al., 2016); nearest-neighbour or bilinear upsampling followed by a regular convolution, or kernel sizes divisible by the stride, avoid them. Pixel shuffle (sub-pixel convolution) computes $r^2$ times more channels at low resolution and rearranges them into an $r$-times larger map.

### Pooling versus strided convolution

Max pooling takes the maximum over windows, providing local invariance and keeping the strongest response; average pooling smooths. Strided convolutions downsample with learned weights, and many modern architectures use them instead of pooling. Global average pooling at the end of the network remains standard.

### Sample a displaced point between pixels

A regular convolution always samples the same grid of offsets around each output position. A **deformable convolution** predicts a displacement for each sampling point from the features at that image location. The filter weights can stay shared across positions while the point locations adjust to a curved edge or a joint in an articulated object.

A predicted point may lie between pixels. In one dimension, to sample a signal $x$ at position $i+a$ with integer $i$ and $0\le a\le1$, linearly interpolate as $(1-a)x_i+a x_{i+1}$. In two dimensions, let $a$ be the fractional row coordinate and $b$ the fractional column coordinate. Interpolate horizontally in the two neighbouring rows, then interpolate those intermediate results vertically. This yields weights $(1-a)(1-b)$, $(1-a)b$, $a(1-b)$ and $ab$ on the four corners, in row order.

Take the patch with top row $(0,4)$ and bottom row $(8,12)$. Sample a quarter of the way down and halfway across. The horizontal samples are $(0+4)/2=2$ and $(8+12)/2=10$. The vertical interpolation gives $(3/4)2+(1/4)10=4$. A tap of weight 3 sends $3\cdot4=12$ to the sum. Within that pixel square, the sampled value also changes with the offset. The derivative in the row direction is $10-2=8$, so gradients can train the offset predictor. At image boundaries, the sampling rule still needs a defined padding convention. Setting every offset to zero recovers ordinary convolution if the two operators use the same padding and grid.

## Classic architectures

**LeNet-5** (LeCun et al., 1998) established the pattern of alternating convolution and subsampling followed by dense layers, for digit recognition. **AlexNet** (2012) scaled it with ReLU, dropout, data augmentation, and GPU training, winning ImageNet by a large margin. **VGG** (2014) showed that depth with uniform $3\times3$ convolutions works. **GoogLeNet/Inception** (2014) used parallel branches of different kernel sizes and $1\times1$ reductions. **ResNet** (He et al., 2016) introduced residual connections, enabling 50 to 152 layers and beyond; where a block changes the number of channels or the resolution, the skip connection uses a $1\times1$ strided convolution (projection shortcut) instead of the identity. **DenseNet** concatenated features from all previous layers. **MobileNet** and **EfficientNet** optimized accuracy per FLOP with depthwise-separable blocks and, for EfficientNet, compound scaling of depth, width, and resolution together. **ConvNeXt** (2022) modernized ResNet with design choices borrowed from Transformers, namely large $7\times7$ depthwise kernels, inverted bottlenecks, LayerNorm, GELU, fewer activations, and patchified stems, and matched Swin Transformers on ImageNet, showing that much of the Transformer advantage came from training recipes and macro design rather than attention itself.

## Convolution and attention

A Vision Transformer (ViT; Dosovitskiy et al., 2021) splits an image into non-overlapping $16\times16$ patches, linearly embeds each (a patch embedding is exactly a convolution with kernel size and stride 16), adds position embeddings, and processes the patch tokens with a standard Transformer. Self-attention is global from the first layer and its mixing weights depend on the input, whereas convolution mixes a fixed local neighbourhood with static weights. Convolution therefore has stronger inductive biases (locality and translation equivariance), and ViTs trained from scratch on ImageNet-1k underperform CNNs unless heavily regularized and augmented, while with large pretraining data they match or exceed CNNs. Attention cost grows quadratically with the number of patches, which is why high-resolution vision models use hierarchical designs with local windows (Swin) or downsampling stages. Dynamic convolutions and large-kernel convolutions narrow the gap from the convolutional side. Chapter 50 compares them further.

## Implementing convolution

**Direct convolution** loops over output positions, channels, and kernel taps. **im2col** copies every $k\times k\times C_{\text{in}}$ input patch into a column of a matrix of shape $(C_{\text{in}}k^2)\times(H_{\text{out}}W_{\text{out}})$, so that the convolution becomes a single matrix multiplication with the $C_{\text{out}}\times C_{\text{in}}k^2$ weight matrix. This reuses highly optimized GEMM kernels at the cost of $k^2$-fold memory duplication; implicit-GEMM algorithms (used by cuDNN and CUTLASS) perform the same computation while gathering patches on the fly into on-chip memory, avoiding the duplicate buffer. **FFT convolution** transforms input and kernel, multiplies pointwise, and transforms back, costing $O(n\log n)$ per channel pair; it wins for large kernels, rarely for $3\times3$. **Winograd** algorithms reduce the multiplications of small convolutions; $F(2\times2,3\times3)$ computes a $2\times2$ output tile with 16 multiplications instead of 36, trading multiplications for additions and some numerical accuracy, which is acceptable in FP32 and delicate in low precision.

**Convolution as a structured matrix.** In one dimension, convolution with a kernel is multiplication by a Toeplitz matrix (constant along diagonals), circulant with circular padding; circulant matrices are diagonalized by the discrete Fourier transform, which is why convolution becomes pointwise multiplication in the frequency domain. Convolution is still a linear map before the activation, just a sparse, weight-shared one.

**Backward pass.** The gradient of a convolution with respect to its input is a convolution of the upstream gradient with the flipped kernel (a transposed convolution), and the gradient with respect to the kernel is a correlation between the input and the upstream gradient, summed over positions and the batch. Both are again convolutions, so the same optimized kernels serve the forward and backward passes.

**Memory layout.** NCHW stores each channel's map contiguously; NHWC (channels-last) stores all channels of a pixel together, which matches how tensor cores consume data in implicit GEMM, and is usually faster for mixed-precision training on modern GPUs (`model.to(memory_format=torch.channels_last)`). Activation memory dominates CNN training at high resolution: early layers with large spatial maps store large activations, while late layers with many channels hold most of the parameters.

**Distributed training with BatchNorm.** In data-parallel training each GPU normalizes over its local batch; with few images per GPU the statistics are noisy, and synchronized BatchNorm all-reduces the statistics at a communication cost per layer. Data loading (JPEG decoding and augmentation) frequently bottlenecks CNN training and should be moved to GPU (NVIDIA DALI) or parallelized across workers.

## What filters learn, and what CNNs exploit

First-layer filters of networks trained on natural images typically resemble oriented edge detectors, colour blobs, and Gabor-like patterns, similar to receptive fields in early visual cortex, because these are efficient bases for natural image statistics. Deeper layers respond to textures, parts, and objects (Zeiler and Fergus, 2014). Convolution alone does not make a model robust: CNNs trained on ImageNet rely heavily on texture rather than shape (Geirhos et al., 2019), they can exploit spurious cues such as backgrounds or watermarks (shortcut learning), and they are vulnerable to small adversarial perturbations (Chapter 57). Occlusion sensitivity (sliding a grey patch and recording the drop in the class score) and gradient-based saliency maps (Chapter 59) reveal what a model uses. Data augmentation is the main tool for encoding desired invariances: random crops and flips, colour jitter, and modern recipes such as RandAugment, Mixup, and CutMix, which must preserve the label (a vertical flip is label-preserving for satellite images, not for digits).

## Mechanisms in depth: derivations behind the convolution layer

Convolution questions in interviews rarely stop at the output-size formula. They ask why a one-pixel shift changes a prediction, how the backward pass is indexed, where checkerboard artefacts come from, how BatchNorm disappears at inference, and why a model trained at one resolution degrades at another. This section answers each with an exact small example.

### Subsampling breaks equivariance: an exact counterexample

Take the one-dimensional signal $x=(1,0,1,0,1,0,\ldots)$ and subsample with stride 2, keeping even positions. The output is all ones. Shift the input by one position, $(0,1,0,1,\ldots)$, and the output becomes all zeros. A one-pixel shift changed the output completely, not by a shift. In signal-processing terms, the alternating component is $\tfrac12(-1)^j$, with angular frequency $\pi$ radians per original sample. After keeping every other sample, the new Nyquist frequency is $\pi/2$ in those same units. At the retained positions $j=2m$, the factor $(-1)^{2m}$ is always one, so the high-frequency component appears as a constant. Starting from the odd positions instead gives the opposite constant contribution.

Blurring before subsampling fixes this example. Convolving with the low-pass kernel $(\frac14,\frac12,\frac14)$ maps both the signal and its shift to the constant $\frac12$ in the interior, so both subsampled outputs equal $\frac12$. The blur removes the frequency that subsampling would alias. This is the anti-aliased downsampling of Zhang (2019), which makes strided CNNs much more stable under small shifts at a small accuracy cost or gain. It does not make the network exactly shift-invariant, because the blur attenuates rather than eliminates high frequencies and the nonlinearities create new ones; it reduces the magnitude of the effect.

### The backward pass, index by index

For a one-dimensional stride-1 cross-correlation without padding, $y_i=\sum_{u=0}^{k-1}w_ux_{i+u}$ for $i=0,\ldots,n-k$. Given upstream gradients $g_i=\partial L/\partial y_i$:

```math
\frac{\partial L}{\partial w_u}=\sum_ig_ix_{i+u},\qquad
\frac{\partial L}{\partial x_j}=\sum_{u}g_{j-u}w_u,
```

where terms with $j-u$ outside the output range are zero. The weight gradient is a cross-correlation of the input with the upstream gradient. The input gradient is a *full* convolution of the upstream gradient with the kernel, equivalently a cross-correlation of the zero-padded upstream gradient with the flipped kernel, which is why it is implemented as a transposed convolution. With stride $s$, the input gradient first places upstream gradients on a dilated grid (inserting $s-1$ zeros between them) before the same operation; with dilation $d$, the kernel taps are spaced by $d$ in both formulas. Writing these indices correctly is a common whiteboard task, and a finite-difference check on a tiny example, as in the executable section, catches off-by-one errors.

### Add overlapping patches back to the input

To make the backward calculation useful for more than one sample or channel, store each input patch as a row. Write $X_{\mathrm{patch}}$ for the matrix of flattened patches, in batch order and then output row and column order. Its columns enumerate input channel, kernel row, and kernel column. Write $W_{\mathrm{flat}}$ for the matrix with one flattened filter per **output channel**. The forward output, before restoring its spatial axes, is $X_{\mathrm{patch}}W_{\mathrm{flat}}^\top+b$. Let $G$ have the same shape as this intermediate output and hold its incoming derivatives.

Changing a coefficient at feature $j$ in output filter $o$ affects row $i$ in proportion to $X_{\mathrm{patch},ij}$. Sum over $i$ and the filter derivatives are $G^\top X_{\mathrm{patch}}$. The bias affects every row for its channel, so sum the rows of $G$. Similarly, changing one patch value affects every output channel in proportion to that channel's corresponding coefficient. The patch derivatives are $G W_{\mathrm{flat}}$. To return to the input grid, add each patch derivative to the source pixel from which the patch was read. Stride changes the distance between patch origins. Dilation changes the distance between taps within a patch. Add into the padded grid first, then remove the padding because those zeros were constants.

For the length-three input $(1,2,3)$ and two taps $(5,7)$, the stride-one patches are $(1,2)$ and $(2,3)$. If the incoming derivatives are $(10,20)$, the patch derivatives are $(50,70)$ and $(100,140)$. The centre pixel appeared in both patches, so its gradient is $70+100=170$. The input gradient is $(50,170,140)$, the filter gradient is $(10\cdot1+20\cdot2,10\cdot2+20\cdot3)=(50,80)$, and the bias gradient is $10+20=30$. Assigning instead of adding loses one contribution to the centre.

### Where checkerboard artefacts come from

A transposed convolution with stride $s$ and kernel size $k$ writes each input value into $k$ consecutive output positions starting at multiples of $s$. Count how many input positions contribute to each interior output position. With $k=3$ and $s=2$, outputs alternately receive contributions from one and two inputs, a pattern $1,2,1,2,\ldots$. Even with constant inputs and kernel, the output oscillates, and in two dimensions the pattern becomes a checkerboard (Odena, Dumoulin, and Olah, 2016). With $k=4$ and $s=2$ every interior position receives exactly two contributions, because the kernel size is divisible by the stride. The network can learn weights that cancel uneven overlap, but it starts with the artefact and often retains traces of it. Resize-then-convolve (nearest or bilinear upsampling followed by a stride-1 convolution) avoids the uneven overlap by construction, as does sub-pixel convolution (pixel shuffle) when initialized appropriately.

### Folding BatchNorm into the preceding convolution

At inference, BatchNorm with running mean $\mu_o$, variance $\sigma_o^2$, scale $\gamma_o$ and shift $\beta_o$ applies the affine map $\gamma_o(y_o-\mu_o)/\sqrt{\sigma_o^2+\epsilon}+\beta_o$ to each output channel $y_o=w_o\ast x+b_o$. Because convolution is linear, the composition is a single convolution with

```math
w'_o=\frac{\gamma_o}{\sqrt{\sigma_o^2+\epsilon}}\thinspace w_o,\qquad
b'_o=\frac{\gamma_o(b_o-\mu_o)}{\sqrt{\sigma_o^2+\epsilon}}+\beta_o.
```

The folded network is exactly equivalent in real arithmetic and saves a memory pass per layer. Folding is valid only with frozen statistics; during training BatchNorm normalizes by batch statistics, which depend on the other examples in the batch. A frequent bug in deployment is folding with statistics from a model still in training mode, or exporting a model whose running statistics were estimated on differently preprocessed data; compare the folded output with the original model in evaluation mode on the same inputs to verify the fold. If both use the same stale statistics, that comparison can still pass. To check for stale statistics, compare channel means and variances from representative deployment inputs with the saved values, and measure accuracy with the deployment preprocessing. Quantization adds a further reason to fold: the folded weights are what will be quantized, and per-channel scales absorb the differing $\gamma_o/\sigma_o$.

### Winograd: trading multiplications for additions

Computing two outputs of a three-tap one-dimensional filter directly takes six multiplications. The Winograd algorithm $F(2,3)$ computes them with four, using transformed inputs and filters:

```math
m_1=(x_0-x_2)w_0,\quad m_2=(x_1+x_2)\frac{w_0+w_1+w_2}{2},\quad m_3=(x_2-x_1)\frac{w_0-w_1+w_2}{2},\quad m_4=(x_1-x_3)w_2,
```

with $y_0=m_1+m_2+m_3$ and $y_1=m_2-m_3-m_4$. The filter transforms are computed once per filter. Nesting the construction in two dimensions, $F(2\times2,3\times3)$ uses 16 multiplications instead of 36 for a $2\times2$ output tile, a 2.25-fold reduction. Larger tiles reduce multiplications further but amplify rounding error, because the transform matrices contain larger and less well conditioned entries; this limits Winograd's use in low precision. Libraries choose between direct, implicit-GEMM, FFT and Winograd algorithms per layer shape, which is why `cudnn.benchmark` autotuning can change speed noticeably.

### Why the effective receptive field grows like the square root of depth

Consider $L$ stacked one-dimensional convolutions, each averaging three neighbours with weights $\frac13$, and no nonlinearities. The influence of input position $i$ on the central output is the $L$-fold convolution of the kernel with itself, which is the distribution of a sum of $L$ independent variables uniform on $\lbrace-1,0,1\rbrace$. Its variance is $L\cdot\frac23$, so its standard deviation is $\sqrt{2L/3}$, while the theoretical receptive field has half-width $L$. By the central limit theorem the influence profile approaches a Gaussian. For $L=20$, the theoretical half-width is 20 positions, but the influence standard deviation is only about 3.7 positions. Nonlinearities, skip connections and learned kernels change the constants, which is why Luo et al. (2016) measured effective receptive fields empirically, but the square-root behaviour of this linear model explains why deep CNNs can be strongly local in practice and why dilations, downsampling or attention are used to enlarge the region a unit actually uses.

### The arithmetic intensity of depthwise convolution

For a standard $3\times3$ convolution with 256 input and output channels on a $56\times56$ map in FP16, the arithmetic is about 3.7 GFLOPs, while the input and output maps occupy about 1.6 MB each and the weights about 1.2 MB. The ratio exceeds 800 FLOPs per byte, so the layer is compute-bound on modern GPUs. A depthwise $3\times3$ convolution on the same map performs only $2\cdot256\cdot9\cdot3136\approx14.5$ MFLOPs while still reading and writing the full maps, about 4.5 FLOPs per byte. It is therefore limited by memory bandwidth, and its run time is close to that of an elementwise operation on the same tensors. Replacing a standard convolution by a depthwise-separable block can thus cut FLOPs by eight to nine times while cutting latency by much less; fusing the depthwise and pointwise operations, or measuring latency directly in architecture search, addresses the discrepancy.

### A worked investigation: accuracy changes with test resolution

A classifier trained at $224\times224$ with random-resized-crop augmentation achieves higher accuracy when evaluated at $288\times288$ than at $224$, and lower accuracy at $160$. The interviewer asks why resolution matters for a convolutional network that has no fixed input size.

Random-resized-crop enlarges objects during training: a crop covering a fraction of the image is resized to 224 pixels, so objects appear larger in training than in a standard centre crop at the same resolution. Testing at a higher resolution makes apparent object sizes match training better, which explains the gain at 288 (Touvron et al., 2019, "FixRes"). A second mechanism is the distribution of activations before global average pooling: at a different resolution, the pooled statistics change, which shifts the input to the classifier and BatchNorm layers. Fine-tuning the classifier and BatchNorm statistics at the test resolution corrects much of this. At 160 pixels, small objects fall below the resolution at which early filters can detect them, and the network's downsampling leaves very small final maps.

A measurement plan separates the explanations: evaluate with crops of matched apparent object size at several resolutions, recalibrate BatchNorm statistics at each test resolution and see how much of the gap closes, and plot accuracy by object size. The answer should end with a deployment choice: train and evaluate at the deployment resolution, or fine-tune briefly at that resolution, rather than assuming that convolution makes the model resolution-agnostic.

### Executable convolution checks

```python
# Convolution derivation checks: aliasing, backward indices, transposed overlap, BN folding.
def convolution_derivation_checks():
    import numpy as np
    x = np.tile([1., 0.], 8); shifted = np.roll(x, 1)
    assert np.all(x[::2] == 1) and np.all(shifted[::2] == 0)
    blur = np.array([.25, .5, .25])
    bx = np.convolve(x, blur, 'valid'); bs = np.convolve(shifted, blur, 'valid')
    assert np.allclose(bx[::2], .5) and np.allclose(bs[::2], .5)
    rng = np.random.default_rng(0)
    xin, w = rng.normal(size=9), rng.normal(size=3)
    corr = lambda a, k: np.array([k @ a[i:i + len(k)] for i in range(len(a) - len(k) + 1)])
    g = rng.normal(size=7)
    L = lambda a, k: g @ corr(a, k)
    dx_full = np.convolve(g, w, 'full')               # sum_u g_{j-u} w_u
    h = 1e-6
    num = np.array([(L(xin + h * e, w) - L(xin - h * e, w)) / (2 * h) for e in np.eye(9)])
    assert np.allclose(num, dx_full, atol=1e-7)
    dw = np.array([g @ xin[u:u + 7] for u in range(3)])
    numw = np.array([(L(xin, w + h * e) - L(xin, w - h * e)) / (2 * h) for e in np.eye(3)])
    assert np.allclose(numw, dw, atol=1e-7)
    def overlap(k, s, n=8):
        counts = np.zeros(s * (n - 1) + k)
        for i in range(n): counts[i * s:i * s + k] += 1
        return counts[k:-k]
    assert set(overlap(3, 2)) == {1., 2.} and set(overlap(4, 2)) == {2.}
    W, b = rng.normal(size=(2, 3)), rng.normal(size=2)
    mu, var, gam, beta, eps = rng.normal(size=2), rng.uniform(.5, 2, 2), rng.normal(size=2), rng.normal(size=2), 1e-5
    v = rng.normal(size=3)
    bn = gam * ((W @ v + b) - mu) / np.sqrt(var + eps) + beta
    scale = gam / np.sqrt(var + eps)
    assert np.allclose(bn, (scale[:, None] * W) @ v + scale * (b - mu) + beta)
    x4, w3 = rng.normal(size=4), rng.normal(size=3)
    m1 = (x4[0] - x4[2]) * w3[0]; m2 = (x4[1] + x4[2]) * w3.sum() / 2
    m3 = (x4[2] - x4[1]) * (w3[0] - w3[1] + w3[2]) / 2; m4 = (x4[1] - x4[3]) * w3[2]
    assert np.allclose([m1 + m2 + m3, m2 - m3 - m4], corr(x4, w3))
    k = np.ones(3) / 3; prof = np.array([1.])
    for _ in range(20): prof = np.convolve(prof, k)
    pos = np.arange(len(prof)) - (len(prof) - 1) / 2
    assert np.isclose(np.sqrt(prof @ pos**2), np.sqrt(2 * 20 / 3))
    print('Convolution: backward error', np.abs(num - dx_full).max(), 'ERF std for L=20', np.sqrt(prof @ pos**2))
convolution_derivation_checks()
```

The checks confirm the derivations on these instances; the effective-receptive-field calculation applies to the linear averaging model stated in the text, not to a trained network.

## Why linearity and translation equivariance force convolution

The chapter stated that every linear, translation-equivariant map is a convolution. The proof is short and worth knowing, because the same argument generalises to other symmetry groups below. Work on a periodic signal $x\in\mathbb{R}^n$ (indices modulo $n$) and let $T$ be the cyclic shift, $`(Tx)_i=x_{i-1}`$. Suppose $L$ is linear and commutes with shifts, $LT=TL$. Write $e_j$ for the $j$-th basis vector, so that $e_j=T^je_0$, and let $w=Le_0$ be the response to an impulse at the origin. Then

```math
Le_j=LT^je_0=T^jLe_0=T^jw,\qquad (Lx)_i=\sum_jx_j(T^jw)_i=\sum_jx_jw_{i-j},
```

a circular convolution with kernel $w$. Every column of $L$ is a shifted copy of the first: $L$ is a **circulant** matrix, and the space of such maps has dimension $n$, one parameter per kernel tap, instead of $n^2$. Equivariance alone forces the weight sharing; locality (a short kernel) is a separate assumption that further reduces the parameters to $k$.

### The Fourier view and aliasing

The complex exponentials $`f_k=(e^{2\pi ikj/n})_j`$ satisfy $Tf_k=e^{-2\pi ik/n}f_k$, so they are eigenvectors of every shift, and hence of every circulant matrix: the discrete Fourier transform diagonalises all convolutions at once, with eigenvalues equal to the DFT of the kernel. This is the convolution theorem, $\widehat{w\ast x}=\hat w\odot\hat x$, and it explains both the FFT algorithm for large kernels and the frequency-domain reading of filters. It also makes aliasing exact. Subsampling by two, $y_m=x_{2m}$ for a signal of even length $n$, gives

```math
\hat y_k=\tfrac12\big(\hat x_k+\hat x_{k+n/2}\big),\qquad k=0,\ldots,n/2-1,
```

using an unnormalized DFT. To see the factor $1/2$, first form a length-$`n`$ sequence $z_j=\tfrac12(1+(-1)^j)x_j$. This keeps the even samples and sets the odd ones to zero. Multiplying by $(-1)^j=e^{2\pi i(n/2)j/n}$ shifts the DFT by $n/2$, so $\hat z_k=(\hat x_k+\hat x_{k+n/2})/2$, with indices taken modulo $n$. The only terms left in the DFT sum for $\hat z_k$ have $j=2m$. Their exponent is $-2\pi ikm/(n/2)$, which is exactly the exponent in the length-$`n/2`$ transform of $y$. Frequencies $k$ and $k+n/2$ become indistinguishable after subsampling; a strided layer therefore folds high frequencies onto low ones unless they were removed first, which is the frequency-domain reason the one-pixel-shift counterexample earlier in this chapter works and why a low-pass blur before subsampling helps. The laboratory solves $LT=TL$ numerically on $`\mathbb{Z}_8`$ and finds an eight-dimensional solution space, checks that the DFT diagonalises a random circulant with eigenvalues equal to the kernel's DFT, and verifies the aliasing identity to machine precision.

## Group-equivariant convolutions

Translation is one symmetry of images; rotations and reflections are others that matter for aerial, medical, microscopy and molecular data, where orientation carries no meaning. Data augmentation teaches approximate invariance at a cost in data and capacity. Group-equivariant convolutional networks (G-CNNs; Cohen and Welling, 2016) build it in exactly.

### Lifting and group convolution

Take the group $p4$ of translations combined with rotations by multiples of $90^\circ$; its elements $g=(t,r)$ act on pixel coordinates by rotating by $r\cdot90^\circ$ and then translating by $t$. A first, **lifting** layer correlates the input image $f$ with every rotated copy of each filter $\psi$,

```math
(f\star\psi)(t,r)=\sum_xf(x)\thinspace\psi\big(R_r^{-1}(x-t)\big),
```

producing a feature map indexed by position *and* rotation. Later layers are **group convolutions** on such maps, which sum over both input positions and input rotations with filters that are themselves transformed by the output's group element:

```math
(F\star\phi)(g)=\sum_{h\in p4}F(h)\thinspace\phi(g^{-1}h).
```

For $p4$ this means: to compute output rotation $r$, rotate each filter's spatial taps by $r$ and cyclically shift its rotation index by $r$, then correlate over space and sum over the input rotations. Equivariance follows from a change of variables. If the input is transformed by $u$, $F'(h)=F(u^{-1}h)$, then $(F'\star\phi)(g)=\sum_hF(u^{-1}h)\phi(g^{-1}h)=\sum_{h'}F(h')\phi((u^{-1}g)^{-1}h')=(F\star\phi)(u^{-1}g)$, so the output is transformed by the same $u$. Rotating the input image by $90^\circ$ therefore rotates every output map spatially and shifts the rotation axis by one step. Pooling over the rotation axis (and over space) at the end gives exact invariance. The laboratory implements a lifting layer, a ReLU and a $p4$ group convolution with periodic boundaries and confirms both statements to $10^{-14}$.

The cost is a factor of four in feature-map size (eight for $p4m$, which adds reflections), with the same number of free filter parameters per output map, so G-CNNs use their parameters more efficiently but their activations less. Continuous rotations cannot be enumerated this way; **steerable** CNNs (Cohen and Welling, 2017) and E(2)-equivariant CNNs (Weiler and Cesa, 2019) instead constrain filters to transform under irreducible representations of the group, which handles arbitrary rotation angles with a fixed basis of steerable filters. Kondor and Trivedi (2018) proved the general converse of the theorem above: for the action of a compact group, under natural conditions, a feed-forward network layer is equivariant if and only if it is a generalised convolution over that group. Equivariant layers are therefore not one design among many; they are the only linear option once the symmetry is fixed. Chapter 49 continues the story for graphs and point clouds, whose symmetry groups are permutations and Euclidean motions.

## Why convolution is sample-efficient: a separation theorem

The usual explanation, "convolution has the right inductive bias", is incomplete, because a fully connected network can represent any convolutional network. Li, Zhang and Arora (2021) located the difference in the *training algorithm*. Gradient descent on a fully connected network from a rotationally symmetric Gaussian initialisation is **orthogonally equivariant**: if every training and test input is multiplied by the same orthogonal matrix, the learned predictions do not change, so the algorithm cannot prefer functions that exploit which pixels are adjacent. They constructed a natural distribution on $\mathbb{R}^d$ for which any orthogonally equivariant algorithm needs $\Omega(d^2)$ samples to generalise, whereas a convolutional architecture needs $O(1)$; similar gaps hold for regression and for adaptive optimisers such as Adam, which are equivariant only to permutations and sign flips, with correspondingly different bounds. Weight sharing and locality are thus not just a smaller hypothesis space; they break a symmetry of the learning algorithm that otherwise forces it to treat the input as an unstructured vector.

The laboratory illustrates the gap on a task with translation structure: detect whether a five-sample motif appears anywhere in a noisy signal of length 64. With 50, 200 and 1,000 training examples, a convolutional model with eight filters and global max pooling reaches test accuracies of 0.93, 0.94 and 0.95, while a one-hidden-layer MLP of comparable training budget reaches 0.50, 0.53 and 0.62. The experiment is an illustration with one architecture pair and one optimiser setting, not a test of the theorem's rates.

## Structural re-parameterisation and large kernels

Two 2021–2023 ideas changed how convolutional networks are designed for speed and receptive field.

**Train with branches, infer with one convolution.** RepVGG (Ding et al., 2021) trains each block as three parallel branches, a $3\times3$ convolution with BatchNorm, a $1\times1$ convolution with BatchNorm and an identity with BatchNorm, whose sum gives the optimisation benefits of residual networks. At inference all three are affine once the BatchNorm statistics are frozen, so they collapse into one $3\times3$ convolution: fold each BatchNorm into its branch as earlier in this chapter, pad the $1\times1$ kernel to $3\times3$ with zeros around the centre, write the identity as a $3\times3$ kernel with a one at the centre of each channel's own filter, and add kernels and biases. The deployed network is a plain stack of $3\times3$ convolutions and ReLUs, which runs fast on hardware tuned for dense $3\times3$ kernels; the authors report over 80 percent ImageNet top-1 for a plain model and 83 percent higher speed than ResNet-50 on their GPU. The laboratory folds the three branches and matches the multi-branch output to $10^{-6}$ in float32.

**Large kernels.** RepLKNet (Ding et al., 2022) used depthwise kernels up to $31\times31$, re-parameterised during training with a small parallel kernel to ease optimisation, and argued that a few large kernels enlarge the effective receptive field far more efficiently than deep stacks of small ones, whose effective field grows only like the square root of depth (the derivation earlier in this chapter). ConvNeXt V2 (Woo et al., 2023) co-designed the architecture with fully convolutional masked-autoencoder pretraining and found that pretrained ConvNeXt V1 models suffered from *feature collapse*, many channels dead or saturated; their **global response normalisation** computes each channel's spatial $L_2$ norm $\Vert X_i\Vert$, divides it by the norms' average over channels, and rescales the channel by the result, $X_i\leftarrow\gamma\odot X_i\odot N_i+\beta+X_i$, which makes channels compete and restores feature diversity, with gains in their ablations.

## Convolutional networks versus vision transformers at scale

The belief that convolutional networks fall behind Vision Transformers once data is plentiful was tested directly by Smith et al. (2023), who pretrained NFNets (normaliser-free ResNets, Chapter 13) on the JFT-4B dataset with compute budgets from 0.4 thousand to 110 thousand TPU-v4 core hours. Held-out loss followed a log-log scaling law in compute, and after fine-tuning on ImageNet the NFNets matched the reported performance of ViTs with comparable compute, the largest reaching 90.4 percent top-1. The evidence therefore points to compute, data and training recipe, rather than the token mixer, as the main determinants of image-classification quality at scale, consistent with ConvNeXt's earlier finding. MambaOut (Yu and Wang, 2024) made the complementary argument for state-space token mixers: Mamba suits long, autoregressive sequences, which image classification is not, and a model built from Mamba-style gated convolutional blocks with the state-space mixer removed outperformed all visual Mamba models on ImageNet classification, while the authors left open a role for state-space mixers in detection and segmentation, where sequences are long. For an interview, the defensible position is that convolution, attention and linear recurrences are interchangeable token mixers within broad limits on classification, and that the choice is decided by resolution, sequence length, latency on the target hardware and the availability of pretraining data.

## Implementation laboratory

```python
import torch, torch.nn.functional as F
torch.manual_seed(0)

# Convolution from loops and from im2col, checked against F.conv2d.
def conv2d_loops(x, w, b, stride=1, pad=0):
    N, C, H, W = x.shape; O, _, k, _ = w.shape
    x = F.pad(x, (pad, pad, pad, pad))
    Ho, Wo = (H + 2 * pad - k) // stride + 1, (W + 2 * pad - k) // stride + 1
    y = torch.zeros(N, O, Ho, Wo, dtype=x.dtype)
    for i in range(Ho):
        for j in range(Wo):
            patch = x[:, :, i * stride:i * stride + k, j * stride:j * stride + k]   # N, C, k, k
            y[:, :, i, j] = torch.einsum("nckl,ockl->no", patch, w) + b
    return y

def conv2d_im2col(x, w, b, stride=1, pad=0):
    N, C, H, W = x.shape; O, _, k, _ = w.shape
    cols = F.unfold(x, k, padding=pad, stride=stride)                  # N, C*k*k, L
    Ho, Wo = (H + 2 * pad - k) // stride + 1, (W + 2 * pad - k) // stride + 1
    return (w.view(O, -1) @ cols + b[:, None]).view(N, O, Ho, Wo)

x = torch.randn(2, 3, 9, 9, dtype=torch.float64); w = torch.randn(4, 3, 3, 3, dtype=torch.float64); b = torch.randn(4, dtype=torch.float64)
ref = F.conv2d(x, w, b, stride=2, padding=1)
print(ref.shape, torch.allclose(conv2d_loops(x, w, b, 2, 1), ref), torch.allclose(conv2d_im2col(x, w, b, 2, 1), ref))

# Translation equivariance holds exactly for stride 1 with circular padding, and breaks with stride 2.
xc = torch.randn(1, 1, 32, 32); wc = torch.randn(1, 1, 3, 3)
conv_circ = lambda t: F.conv2d(F.pad(t, (1, 1, 1, 1), mode="circular"), wc)
shift = lambda t, s: torch.roll(t, shifts=(s, s), dims=(2, 3))
print("stride 1 equivariant:", torch.allclose(conv_circ(shift(xc, 3)), shift(conv_circ(xc), 3), atol=1e-6))
conv_s2 = lambda t: F.conv2d(F.pad(t, (1, 1, 1, 1), mode="circular"), wc, stride=2)
print("stride 2, shift by 1 commutes:", torch.allclose(conv_s2(shift(xc, 1)), conv_s2(xc), atol=1e-6))

# Receptive field recurrence for a ResNet-like stem and stages.
layers = [(7, 2), (3, 2), (3, 1), (3, 1), (3, 2), (3, 1)]     # (kernel, stride)
r, j = 1, 1
for k, s in layers:
    r += (k - 1) * j; j *= s
    print(f"k={k} s={s}: receptive field {r}, jump {j}")

# Depthwise-separable versus standard convolution: parameters.
C, Cout, k = 256, 256, 3
std = torch.nn.Conv2d(C, Cout, k, padding=1, bias=False)
sep = torch.nn.Sequential(torch.nn.Conv2d(C, C, k, padding=1, groups=C, bias=False), torch.nn.Conv2d(C, Cout, 1, bias=False))
n_std = sum(p.numel() for p in std.parameters()); n_sep = sum(p.numel() for p in sep.parameters())
print(n_std, n_sep, n_sep / n_std, 1 / Cout + 1 / k**2)

# Gradient of convolution w.r.t. its input is a transposed convolution with the same kernel.
xg = torch.randn(1, 3, 8, 8, requires_grad=True); wg = torch.randn(5, 3, 3, 3)
yg = F.conv2d(xg, wg, stride=2, padding=1); g = torch.randn_like(yg)
yg.backward(g)
print(torch.allclose(xg.grad, F.conv_transpose2d(g, wg, stride=2, padding=1, output_padding=1), atol=1e-5))
```

### Check asymmetric padding and dilation in the backward pass

This fixture uses a rectangular filter, two input channels, multiple images and output channels, and padding that differs on all four sides. The reference forms patches and scatters their derivatives explicitly. Autograd through a library convolution supplies an independent answer.

```python
import numpy as np
import torch
import torch.nn.functional as F

rng = np.random.default_rng(1401)
source = rng.normal(size=(2, 2, 5, 6))
filters = rng.normal(size=(3, 2, 2, 3))
bias = rng.normal(size=3)
top, bottom, left, right = 1, 2, 1, 3
stride_h, stride_w = 2, 1
dilation_h, dilation_w = 2, 2
padded = np.pad(source, ((0, 0), (0, 0), (top, bottom), (left, right)))
batch, _, height, width = padded.shape
outputs, _, kh, kw = filters.shape
oh = 1 + (height - (1 + dilation_h * (kh - 1))) // stride_h
ow = 1 + (width - (1 + dilation_w * (kw - 1))) // stride_w
origins = [(n, y * stride_h, x * stride_w)
           for n in range(batch) for y in range(oh) for x in range(ow)]

def window(row, col):
    return (slice(row, row + kh * dilation_h, dilation_h),
            slice(col, col + kw * dilation_w, dilation_w))

patches = []
for n, row, col in origins:
    rows, cols = window(row, col)
    patches.append(padded[n, :, rows, cols].reshape(-1))
patches = np.stack(patches)
weights = filters.reshape(outputs, -1)
forward = patches @ weights.T + bias

incoming = rng.normal(size=forward.shape)
dweight = (incoming.T @ patches).reshape(filters.shape)
dbias = incoming.sum(axis=0)
dpatch = incoming @ weights
dinput_padded = np.zeros_like(padded)

for patch_gradient, (n, row, col) in zip(dpatch, origins):
    rows, cols = window(row, col)
    dinput_padded[n, :, rows, cols] += patch_gradient.reshape(-1, kh, kw)
dinput = dinput_padded[:, :, top:height-bottom, left:width-right]

tx = torch.tensor(source, requires_grad=True)
tw = torch.tensor(filters, requires_grad=True)
tb = torch.tensor(bias, requires_grad=True)
actual = F.conv2d(F.pad(tx, (left, right, top, bottom)), tw, tb,
                  stride=(stride_h, stride_w), dilation=(dilation_h, dilation_w))
actual_flat = actual.movedim(1, -1).reshape(-1, outputs)
torch.testing.assert_close(actual_flat, torch.tensor(forward))
actual_flat.backward(torch.tensor(incoming))
for calculated, expected in ((dinput, tx.grad), (dweight, tw.grad), (dbias, tb.grad)):
    torch.testing.assert_close(torch.tensor(calculated), expected)
print("Asymmetric dilated convolution forward and all three backward arrays agree.")
```

### Laboratory: equivariance, aliasing, sample efficiency and re-parameterisation

The block below solves for the translation-equivariant linear maps on a cyclic group and checks their diagonalisation by the DFT and the aliasing identity; verifies the exact rotation equivariance of a $p4$ lifting layer followed by a group convolution; compares a convolutional model and an MLP on a motif-detection task at three training-set sizes; and folds a RepVGG block into one convolution. Every number quoted in the sections above is printed here. Each check uses its own seed; the block takes about 5 seconds on a CPU.

```python
# Convolution theory checks: translation-equivariant linear maps are circulant and diagonalised by
# the DFT; aliasing under subsampling; exact rotation equivariance of a p4 group convolution;
# sample efficiency of weight sharing; and RepVGG structural re-parameterisation.
import math
import numpy as np
import torch


def p14_lab_circulant():
    n = 8
    T = np.roll(np.eye(n), 1, axis=0)                           # cyclic shift (T x)_i = x_{i-1}
    A = np.kron(np.eye(n), T) - np.kron(T.T, np.eye(n))         # vec(T L - L T) = 0, column-major vec
    dim = n * n - np.linalg.matrix_rank(A)
    rng = np.random.default_rng(1401)
    w = rng.normal(size=n)
    C = np.stack([np.roll(w, j) for j in range(n)], axis=1)     # circulant: column j is w shifted by j
    F = np.exp(-2j * np.pi * np.outer(np.arange(n), np.arange(n)) / n)
    D = F @ C @ np.linalg.inv(F)
    off = np.abs(D - np.diag(np.diag(D))).max()
    x = rng.normal(size=n)
    y = x[::2]                                                  # subsample by 2
    lhs = np.fft.fft(y); xh = np.fft.fft(x)
    rhs = 0.5 * (xh[:n // 2] + xh[n // 2:])
    print(f"A equivariant linear maps on Z_{n}: dimension {dim}; DFT diagonalises a circulant "
          f"(largest off-diagonal {off:.1e}, diagonal equals fft(w): {np.allclose(np.diag(D), np.fft.fft(w))}); "
          f"aliasing identity error {np.abs(lhs - rhs).max():.1e}")
    assert dim == n and off < 1e-10 and np.allclose(lhs, rhs)


def p14_lab_p4():
    rng = np.random.default_rng(1402)
    from scipy.signal import correlate2d
    H, k, c_mid = 9, 3, 2
    psi = rng.normal(size=(c_mid, k, k))                        # lifting filters
    phi = rng.normal(size=(c_mid, 4, k, k))                     # group filters: over (channel, rotation)
    def lift(f):                                                # output [c, r, x, y]
        return np.stack([np.stack([correlate2d(f, np.rot90(psi[c], r), mode='same', boundary='wrap')
                                   for r in range(4)]) for c in range(c_mid)])
    def gconv(F):                                               # p4 -> p4, one output channel
        out = np.zeros((4, H, H))
        for r in range(4):                                      # output rotation r
            for c in range(c_mid):
                for s in range(4):                              # input rotation s, filter rotated and re-indexed
                    out[r] += correlate2d(F[c, s], np.rot90(phi[c, (s - r) % 4], r), mode='same', boundary='wrap')
        return out
    f = rng.normal(size=(H, H))
    out = gconv(np.maximum(lift(f), 0))
    out_rot = gconv(np.maximum(lift(np.rot90(f)), 0))
    expected = np.stack([np.rot90(out[(r - 1) % 4]) for r in range(4)])   # rotate space, shift rotation axis
    err = np.abs(out_rot - expected).max()
    inv = np.abs(out_rot.max(axis=(0, 1, 2)) - out.max(axis=(0, 1, 2)))
    print(f"B p4 group convolution: rotating the input by 90 degrees rotates the output and shifts its rotation "
          f"axis, max error {err:.1e}; pooled over rotations and space, invariant to {inv:.1e}")
    assert err < 1e-10


def p14_lab_sample_efficiency():
    # A motif of width 5 present anywhere in a length-64 signal: label 1 if present.
    gen = torch.Generator().manual_seed(1403)
    torch.manual_seed(1403)
    L, wdt = 64, 5
    motif = torch.tensor([1., -1., 1., 1., -1.])
    def data(n):
        x = 0.7 * torch.randn(n, L, generator=gen); yv = torch.randint(0, 2, (n,), generator=gen)
        pos = torch.randint(0, L - wdt, (n,), generator=gen)
        for i in range(n):
            if yv[i]:
                x[i, pos[i]:pos[i] + wdt] += 1.5 * motif
        return x, yv.float()
    xt, yt = data(2000)
    for n_train in (50, 200, 1000):
        x, yv = data(n_train)
        accs = {}
        for name in ("conv + global max pool", "MLP"):
            g = torch.Generator().manual_seed(7)
            if name == "MLP":
                net = torch.nn.Sequential(torch.nn.Linear(L, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
            else:
                net = torch.nn.Sequential(torch.nn.Unflatten(1, (1, L)), torch.nn.Conv1d(1, 8, wdt), torch.nn.ReLU(),
                                          torch.nn.AdaptiveMaxPool1d(1), torch.nn.Flatten(), torch.nn.Linear(8, 1))
            for p in net.parameters():
                with torch.no_grad():
                    p.copy_(torch.randn(p.shape, generator=g) * (0.3 if p.dim() > 1 else 0.0))
            opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-4)
            for _ in range(400):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x).squeeze(1), yv)
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                accs[name] = ((net(xt).squeeze(1) > 0).float() == yt).float().mean().item()
        params = {k: v for k, v in accs.items()}
        print(f"C {n_train:4d} training examples: test accuracy conv {params['conv + global max pool']:.3f}, MLP {params['MLP']:.3f}")


def p14_lab_repvgg():
    torch.manual_seed(1404)
    C = 4
    x = torch.randn(2, C, 7, 7)
    conv3 = torch.nn.Conv2d(C, C, 3, padding=1, bias=False); conv1 = torch.nn.Conv2d(C, C, 1, bias=False)
    bns = [torch.nn.BatchNorm2d(C) for _ in range(3)]
    for bn in bns:                                              # non-trivial eval statistics and affine terms
        bn.running_mean.uniform_(-1, 1); bn.running_var.uniform_(0.5, 2); bn.weight.data.uniform_(0.5, 1.5); bn.bias.data.uniform_(-1, 1)
        bn.eval()
    with torch.no_grad():
        y = bns[0](conv3(x)) + bns[1](conv1(x)) + bns[2](x)
        def fold(kernel, bn):
            std = (bn.running_var + bn.eps).sqrt(); s = bn.weight / std
            return kernel * s[:, None, None, None], bn.bias - bn.running_mean * s
        k3, b3 = fold(conv3.weight, bns[0])
        k1, b1 = fold(torch.nn.functional.pad(conv1.weight, (1, 1, 1, 1)), bns[1])   # 1x1 -> centre of 3x3
        ident = torch.zeros(C, C, 3, 3); ident[range(C), range(C), 1, 1] = 1.0       # identity as a 3x3 kernel
        kI, bI = fold(ident, bns[2])
        y_fused = torch.nn.functional.conv2d(x, k3 + k1 + kI, b3 + b1 + bI, padding=1)
    print(f"D RepVGG: three branches folded into one 3x3 convolution, max difference {(y - y_fused).abs().max().item():.1e}")
    assert torch.allclose(y, y_fused, atol=1e-5)


for p14_lab in (p14_lab_circulant, p14_lab_p4, p14_lab_sample_efficiency, p14_lab_repvgg):
    p14_lab()
```

## Interview questions with model answers

**"Why use convolutions instead of a dense layer for images?"** Locality and weight sharing match image statistics: the parameter count becomes independent of image size, and the layer is translation-equivariant, so a feature learned at one location is recognized at every location, which improves sample efficiency and generalization.

**"Compute the output size and parameter count of a layer."** Use $\lfloor(n+2p-d(k-1)-1)/s\rfloor+1$ and $C_{\text{out}}(C_{\text{in}}k^2+1)$.

**"Is a CNN translation invariant?"** Convolutions are equivariant, not invariant; invariance comes from global pooling. In practice strided layers and pooling alias, and padding leaks absolute position, so equivariance is only approximate.

**"Why do depthwise-separable convolutions save compute, and why might they not be faster?"** They factor spatial and channel mixing, reducing cost by about $1/C_{\text{out}}+1/k^2$; but depthwise layers have low arithmetic intensity and are memory-bound, so wall-clock savings are smaller than FLOP savings.

**"How does the receptive field grow?"** By $k_l-1$ times the cumulative stride at each layer; stride and dilation grow it quickly, and the effective receptive field is much smaller and concentrated at the centre.

**"ViT versus CNN?"** ViTs have weaker inductive biases and global, input-dependent mixing; they need more data or stronger regularization but scale well. CNNs are more data-efficient and cheaper at high resolution. Modern designs borrow from both.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Convolution questions in interviews have moved from "what is a convolution" to cost calculations, symmetry arguments, and the reasons particular design choices survived into modern vision models.

**Q1 (math). "How many FLOPs does a convolution layer cost? Compute it for a $3\times3$ convolution from 256 to 256 channels on a $56\times56$ feature map."** Each output element is a dot product over $C_{\text{in}}k^2$ inputs, which costs $2C_{\text{in}}k^2$ FLOPs (a multiply and an add each). There are $H_{\text{out}}W_{\text{out}}C_{\text{out}}$ outputs, so the cost is $2H_{\text{out}}W_{\text{out}}C_{\text{in}}C_{\text{out}}k^2$ per image. Here that is $2\times56\times56\times256\times256\times9\approx3.7\times10^9$ FLOPs, while the layer has only $256\times256\times9\approx590{,}000$ weights. The ratio, about 6,300 FLOPs per weight, is the spatial reuse of each weight, which is why convolutions have high arithmetic intensity at large resolutions and why their cost is dominated by early, high-resolution layers even though most parameters sit in late layers. A follow-up asks for the activation memory: the output alone is $56\times56\times256$ values, $3.2$ MB in float32 per image, which at batch size 256 is about 0.8 GB for this one tensor.

**Q2 (math). "Derive the gradient of a convolution with respect to its input."** Write the (cross-correlation) convolution in one dimension as $y_i=\sum_jw_jx_{i+j}$. Then $\partial L/\partial x_m=\sum_i(\partial L/\partial y_i)\thinspace w_{m-i}$, summing over the output positions that used $x_m$. This is a convolution of the upstream gradient with the flipped kernel, with full padding. The weight gradient is $\partial L/\partial w_j=\sum_i(\partial L/\partial y_i)x_{i+j}$, a correlation of the input with the upstream gradient. So the backward pass of a convolution consists of two convolutions of the same cost as the forward pass, the same factor-of-three rule as for linear layers. For a strided convolution, the input gradient is a transposed convolution, which is why transposed convolutions are sometimes called "deconvolutions," a name that is misleading because they are not inverses.

**Q3 (depth). "Is a CNN exactly translation-equivariant? Can a CNN know where in the image something is?"** A convolution with circular padding and stride one commutes with circular shifts exactly. In practice three things break equivariance. Zero padding treats the border differently from the interior, and Islam et al. (2020) showed that CNNs use this to encode absolute position, which deeper layers can read off. Striding and pooling are equivariant only to shifts by multiples of the stride: shifting the input by one pixel can change the output of a strided network considerably, which is aliasing; Zhang (2019) showed that classification outputs of standard CNNs fluctuate under one-pixel shifts and proposed blurring before subsampling. Finally, a classifier ends with global pooling, which makes it approximately invariant, not equivariant. So the answer is "approximately, and less than commonly assumed," which matters for tasks such as detection where the position must be predicted.

**Q4 (breadth). "What are $1\times1$ convolutions for?"** A $1\times1$ convolution is a linear map applied independently at each spatial position: an MLP layer over channels with weights shared across positions. It changes the number of channels cheaply, which makes bottleneck blocks possible: ResNet's $1\times1$–$`3\times3`$–$`1\times1`$ block reduces 256 channels to 64, applies the expensive $3\times3$ at 64 channels, and expands back, costing about $(256\cdot64+9\cdot64\cdot64+64\cdot256)=69{,}632$ multiply-adds per position against $9\cdot256\cdot256=589{,}824$ for a single $3\times3$ convolution at 256 channels, a factor of 8.5. It also mixes channels after a depthwise convolution in separable designs (MobileNet, ConvNeXt), and adds a nonlinear channel-mixing layer when followed by an activation (the "network in network" idea). In a Vision Transformer, the MLP sublayer is exactly a $1\times1$ convolution over patch tokens.

**Q5 (math). "Compute the receptive field of three stacked $3\times3$ convolutions, then with dilation 1, 2, 4. What is the effective receptive field?"** With stride one, each layer adds $k-1$ to the receptive field, so three $3\times3$ layers see $1+2+2+2=7$ pixels in each direction, the same as one $7\times7$ convolution, with $3\times9C^2=27C^2$ weights against $49C^2$ and two extra nonlinearities, the argument of the VGG paper. With dilations 1, 2, and 4 the added extents are $2$, $4$, and $8$, so the receptive field is $15$: dilation grows it exponentially with depth at constant cost, which is used in WaveNet and in segmentation networks. The theoretical receptive field overstates what is used: Luo et al. (2016) showed that the influence of input pixels on an output, measured by gradients, is roughly Gaussian and concentrated near the centre, with an effective size that grows like $\sqrt n$ in the number of layers rather than linearly. Downsampling and large kernels enlarge the effective receptive field more efficiently.

**Q6 (depth). "Why do transposed convolutions produce checkerboard artifacts, and what is the fix?"** A transposed convolution with stride $s$ inserts $s-1$ zeros between input elements and then convolves. When the kernel size is not divisible by the stride, output positions receive contributions from different numbers of input elements, so even with uniform input and weights the output alternates between two levels, a checkerboard pattern in two dimensions (Odena et al., 2016). Learning can reduce but rarely removes it. The standard fix is resize-convolution: upsample with nearest-neighbour or bilinear interpolation, then apply an ordinary convolution, so every output position has the same number of contributions. Choosing the kernel size as a multiple of the stride (for example kernel 4 with stride 2) also gives uniform overlap. The same effect appears in the gradients of strided convolutions, which can imprint checkerboards on the input gradients used for visualization.

**Q7 (breadth). "Global average pooling or flattening before the classifier?"** Flattening a $7\times7\times2048$ feature map and applying a dense layer to 1,000 classes needs about $100$ million weights; global average pooling first reduces it to $2048$ values, needing about two million. Average pooling also makes the network accept any input resolution, since the classifier sees only channel averages, and it makes the network approximately translation-invariant. Its cost is that spatial arrangement is discarded at the end, which is acceptable for classification and wrong for localization. Class activation maps exploit the structure: with global average pooling followed by a linear classifier, the class score is a spatial average of a weighted sum of feature maps, so that weighted sum, before averaging, shows where the evidence for the class lies.

**Q8 (depth). "ConvNeXt matched Vision Transformers with a pure CNN. Which design choices mattered?"** Liu et al. (2022) started from a ResNet-50 and applied changes one at a time, measuring ImageNet accuracy at matched compute. The training recipe from ViTs (longer training, AdamW, strong augmentation with mixup and CutMix, stochastic depth, label smoothing) accounted for a large part of the gain before any architectural change. Architectural steps then included changing the stage compute ratio, a "patchify" stem ($4\times4$ stride-4 convolution), depthwise convolutions with wider channels (as in ResNeXt), an inverted bottleneck, larger kernels ($7\times7$ depthwise), fewer activations and normalizations, LayerNorm instead of BatchNorm, GELU instead of ReLU, and separate downsampling layers. The lesson that interviewers want is methodological: a large part of the reported advantage of a new architecture can come from its training recipe, so comparisons must use matched recipes and compute (Chapter 62).

**Q9 (depth). "How are convolutions actually computed on a GPU?"** Several algorithms are used, and the library picks among them by benchmarking. The im2col approach copies each receptive-field patch into a column of a matrix, turning the convolution into a single large matrix multiplication that runs on tensor cores; it costs memory proportional to $k^2$ times the input size, and implicit-GEMM kernels avoid materializing the matrix. Winograd's minimal filtering algorithms reduce the multiplications for small kernels (for example $F(2\times2,3\times3)$ needs 16 multiplications instead of 36 per $2\times2$ output tile) at the cost of numerical precision, which limits them in low precision. FFT-based convolution has cost independent of kernel size, which pays off for large kernels. Depthwise convolutions have low arithmetic intensity, since each input channel is used by one filter only, so they are memory-bound and often slower than their FLOP count suggests (Chapter 14's main text discusses the gap).

**Q10 (stats). "Does test-time augmentation help, and what does it cost?"** Averaging predictions over transformed copies of the input, such as flips, crops, or scales, usually improves accuracy and calibration slightly, because it approximates averaging over the invariances the model was trained with and reduces variance like a small ensemble. The cost is linear in the number of augmentations. Gains are largest for models trained with the same augmentations, and the transformations must preserve the label: horizontal flips are safe for natural images but not for text in images or for some medical images in which laterality matters. For segmentation or detection, predictions must be transformed back before averaging. A good answer also mentions that test-time augmentation can hide a weakness, for instance a lack of shift robustness (Q3), rather than fix it.

```python
# Checks for the interview answers of this section.
import numpy as np, torch
torch.manual_seed(0)

# Q1: FLOPs and parameters of a 3x3, 256->256 conv on 56x56, counted with a hook-free formula and checked by timing-free shapes.
H = W = 56; Cin = Cout = 256; k = 3
flops = 2 * H * W * Cin * Cout * k * k; params = Cin * Cout * k * k
print(f"Q1 FLOPs {flops:.3e}, weights {params}, FLOPs per weight {flops / params:.0f}, output MB {H * W * Cout * 4 / 1e6:.2f}")

# Q2: input gradient of a 1-D correlation equals a full convolution of the upstream gradient with the flipped kernel.
x = torch.randn(1, 1, 20, requires_grad=True); w = torch.randn(1, 1, 5)
y = torch.nn.functional.conv1d(x, w); g = torch.randn_like(y); y.backward(g)
manual = torch.nn.functional.conv1d(torch.nn.functional.pad(g, (4, 4)), w.flip(-1))
print("Q2 input-gradient error:", (x.grad - manual).abs().max().item())

# Q3: circular-padded stride-1 conv is shift-equivariant; zero padding is not at the border; stride breaks it.
img = torch.randn(1, 1, 32, 32); conv = torch.nn.Conv2d(1, 4, 3, padding=1, padding_mode='circular', bias=False)
shift = lambda t, s: torch.roll(t, s, dims=-1)
print("Q3 circular conv equivariance error:", (conv(shift(img, 3)) - shift(conv(img), 3)).abs().max().item())
convz = torch.nn.Conv2d(1, 4, 3, padding=1, bias=False); convz.weight.data = conv.weight.data.clone()
print("Q3 zero-padding error (border columns):", round((convz(shift(img, 3)) - shift(convz(img), 3)).abs().max().item(), 3))
convs = torch.nn.Conv2d(1, 4, 3, stride=2, padding=1, padding_mode='circular', bias=False)
o1, o2 = convs(img), convs(shift(img, 1))
print("Q3 stride-2 output change under a 1-pixel shift (relative):", round(((o2 - o1).norm() / o1.norm()).item(), 3), " under a 2-pixel shift vs shifted output:", (convs(shift(img, 2)) - shift(o1, 1)).abs().max().item())

# Q4: bottleneck cost ratio.
print("Q4 bottleneck vs 3x3 at 256:", 256 * 64 + 9 * 64 * 64 + 64 * 256, 9 * 256 * 256, round(9 * 256 * 256 / (256 * 64 + 9 * 64 * 64 + 64 * 256), 2))

# Q5: receptive fields measured by gradients.
def rf(dilations):
    layers = [torch.nn.Conv1d(1, 1, 3, dilation=d, padding=d, bias=False) for d in dilations]
    for l in layers: torch.nn.init.constant_(l.weight, 1.0)
    x = torch.zeros(1, 1, 101, requires_grad=True); h = x
    for l in layers: h = l(h)
    h[0, 0, 50].backward(); return int((x.grad[0, 0] != 0).sum())
print("Q5 receptive field, 3 x (3x3) dil 1:", rf([1, 1, 1]), " dilations 1,2,4:", rf([1, 2, 4]))

# Q6: transposed conv with kernel 3, stride 2 on a constant input gives uneven output; kernel 4 stride 2 is even in the interior.
for ks in (3, 4):
    tc = torch.nn.ConvTranspose1d(1, 1, ks, stride=2, bias=False); torch.nn.init.constant_(tc.weight, 1.0)
    out = tc(torch.ones(1, 1, 10))[0, 0, ks:-ks]
    print(f"Q6 kernel {ks}, stride 2: interior output values {sorted(set(out.tolist()))}")

# Q7: parameters of a flatten head vs global-average-pooling head.
print("Q7 flatten head:", 7 * 7 * 2048 * 1000, " GAP head:", 2048 * 1000)
```


### Worked chains on convolution theory

**Q11 (math). "Prove that a linear, shift-equivariant map on periodic signals is a convolution, and say what the Fourier transform does to it."** With $T$ the cyclic shift and $w=Le_0$, equivariance gives $Le_j=LT^je_0=T^jw$, so $`(Lx)_i=\sum_jx_jw_{i-j}`$: the matrix is circulant with $n$ free parameters. Complex exponentials are eigenvectors of $T$ and therefore of every circulant, so the DFT diagonalises all convolutions with eigenvalues $\hat w$ (the convolution theorem). The follow-up on striding: subsampling by two gives $\hat y_k=\frac12(\hat x_k+\hat x_{k+n/2})$, so frequencies above the new Nyquist limit fold onto low ones unless blurred away first.

**Q12 (design). "Satellite images have no preferred orientation. How do you build rotation invariance into a CNN, and what does it cost?"** Use a group-equivariant network: a lifting layer correlates the image with rotated copies of each filter, group-convolution layers sum over positions and rotations with filters transformed by the output's group element, and the head pools over the rotation axis. For $p4$, rotating the input by $90^\circ$ rotates each output map and shifts the rotation axis by one step (verified exactly in the laboratory), so pooling gives exact invariance to those rotations. Costs: four times the activations for $p4$ (eight for $p4m$), the same parameters per map; continuous angles need steerable or E(2)-equivariant filters. Compare against a standard CNN with rotation augmentation at equal compute, and evaluate at arbitrary angles, not only multiples of $90^\circ$.

**Q13 (depth). "An MLP can represent any CNN. Why does it need so much more data?"** Because its training algorithm is symmetric in a way that ignores pixel layout: gradient descent on a fully connected net from a Gaussian initialisation is equivariant to orthogonal transformations of the input, so it cannot favour functions that use adjacency. Li, Zhang and Arora (2021) built a distribution where any such algorithm needs $\Omega(d^2)$ samples and a CNN needs $O(1)$. In the laboratory's motif-detection task, 50 examples give 0.93 test accuracy for a convolution with max pooling and chance for an MLP. The gap is about weight sharing and locality interacting with the algorithm, not about representational power.

**Q14 (math). "How does RepVGG turn a three-branch block into a single convolution, and when is that valid?"** In evaluation mode every branch is affine: fold each BatchNorm into its convolution ($w'=\gamma w/\sqrt{\sigma^2+\epsilon}$, $b'=\beta-\gamma\mu/\sqrt{\sigma^2+\epsilon}$), embed the $1\times1$ kernel at the centre of a $3\times3$ kernel, write the identity as a $3\times3$ kernel with a one at each channel's centre tap, and sum kernels and biases. It is valid only with frozen statistics and when nothing nonlinear sits inside the branches; in training mode BatchNorm depends on the batch and the branches are not foldable. The laboratory matches the folded and multi-branch outputs to $10^{-6}$.

**Q15 (breadth). "Have Vision Transformers made convolutional networks obsolete?"** The evidence says no for classification at scale: compute-matched NFNets pretrained on JFT-4B followed a log-log scaling law and matched ViTs after fine-tuning, reaching 90.4 percent ImageNet top-1 (Smith et al., 2023), and ConvNeXt matched Swin with Transformer-era training recipes. Convolutions keep advantages in small-data regimes, at high resolution (linear cost in pixels) and on hardware tuned for them; attention keeps advantages in multimodal models that share token interfaces with language and in tasks that need global, input-dependent interactions. MambaOut's ablation shows the same for state-space mixers on classification. The choice is about data, resolution and deployment hardware rather than about a universally better mixer.

## Exercises

**Exercise 14.1.** An input of $32\times32\times3$ passes through conv($5\times5$, 6 channels, stride 1, no padding), max-pool($2\times2$, stride 2), conv($5\times5$, 16 channels), max-pool($2\times2$). Give each output shape and the convolution parameter counts.

*Solution.* $28\times28\times6$ (456 parameters), $14\times14\times6$, $10\times10\times16$ ($16\cdot(6\cdot25+1)=2416$ parameters), $5\times5\times16$. This is LeNet-5's feature extractor.

**Exercise 14.2.** What is the receptive field after four $3\times3$ convolutions with dilations 1, 2, 4, 8 (stride 1)?

*Solution.* Each layer adds $d(k-1)=2d$: $1+2+4+8+16=31$.

**Exercise 14.3.** Show that the FLOP ratio of a depthwise-separable to a standard convolution is $1/C_{\text{out}}+1/k^2$.

*Solution.* Depthwise: $Ck^2HW$; pointwise: $CC_{\text{out}}HW$; standard: $CC_{\text{out}}k^2HW$. Divide.

**Exercise 14.4.** A transposed convolution with kernel 3 and stride 2 produces checkerboard artifacts. Explain why and give two fixes.

*Solution.* With kernel size not divisible by stride, alternate output positions receive contributions from one or two kernel taps, so uniform input produces a periodic output pattern. Use kernel size 4 with stride 2, or upsample by interpolation and then apply a stride-1 convolution.

**Exercise 14.5.** Show that a $1\times1$ convolution equals a linear layer applied independently at each spatial position.

*Solution.* With $k=1$, $y_{o,i,j}=b_o+\sum_cw_{o,c}x_{c,i,j}$, which is the same matrix applied to the channel vector at each $(i,j)$.


**Exercise 14.6.** Show that the complex exponential $`f_k=(e^{2\pi ikj/n})_j`$ is an eigenvector of the cyclic shift and find its eigenvalue.

*Solution.* $`(Tf_k)_j=(f_k)_{j-1}=e^{2\pi ik(j-1)/n}=e^{-2\pi ik/n}(f_k)_j`$, so the eigenvalue is $e^{-2\pi ik/n}$.

**Exercise 14.7.** A signal of length 8 is $x_j=\cos(2\pi\cdot3j/8)$. After subsampling by two, which frequency does it appear at?

*Solution.* Its spectrum has energy at $k=3$ and $k=5$. After subsampling to length 4, frequencies are taken modulo 4, so $k=3$ maps to 3 and $k=5$ to 1: the subsampled signal $\cos(2\pi\cdot3m/4)$ is the same as $\cos(2\pi m/4)$, a lower frequency, which is aliasing.

**Exercise 14.8.** A $p4$ G-CNN layer has 64 input and 64 output channels with $3\times3$ filters. How many parameters and how many activations per pixel does it have, compared with an ordinary convolution with the same channel counts?

*Solution.* Each filter spans 64 channels by 4 rotations by $3\times3$: $64\cdot64\cdot4\cdot9=147{,}456$ parameters, four times the ordinary layer's 36,864, while each output map has 4 rotation copies, so 256 activations per pixel instead of 64. Matching activation memory instead requires 16 channels per rotation.

**Exercise 14.9.** Write the identity map on 3 channels as a $3\times3$ convolution kernel.

*Solution.* $K[o,c,u,v]=1$ if $o=c$ and $(u,v)=(1,1)$, and 0 otherwise; with padding 1 and stride 1, every output channel copies its own input channel.

## Fundamentals and follow-up

### Convolution shapes and coverage

**Fundamentals.** A valid one-dimensional convolution visits every length-three slice of an input of length five at stride one. How many outputs are there?

**Follow-up.** If an input has length $n$, total padding $p$, kernel length $k$, and positive stride $s$, derive the output length assuming $n+p\ge k$.

### Worked solutions

**Fundamentals.** The three windows start at positions 0, 1 and 2. A start at 3 would extend past the last input position, 4.

**Follow-up.** There are $n+p$ positions after padding and the last permissible start is $n+p-k$. With zero-based indexing, starts are $js$ for integers $j\ge0$ satisfying $js\le n+p-k$. The largest $j$ is $\lfloor(n+p-k)/s\rfloor$, and including start zero gives one more output.

### Two backward-pass checks

**Overlapping patches.** A one-dimensional convolution with kernel $(2,-1)$, stride one and no padding reads the pairs $(x_0,x_1)$ and $(x_1,x_2)$. The two output gradients are $3$ and $5$. What input gradient should the backward pass return?

**Solution.** The two outputs are $y_0=2x_0-x_1$ and $y_1=2x_1-x_2$. Multiply each output gradient by its local partial derivatives. The first pair contributes $(6,-3)$ and the second $(10,-5)$. Add the two contributions at $x_1$, giving $(6,7,-5)$. In an implementation that materializes the two input patches as rows, the reverse operation scatters each row’s gradient back to its input indices and **adds** at overlaps. Overwriting the middle entry loses one contribution.

**A max-pool tie.** A pooling window sees $(4,4,1)$ and receives upstream gradient $2$. What should backward return?

**Solution.** The maximum switches branches at a tie, so a unique derivative does not exist there. A first-index rule returns $(2,0,0)$ and an equal-split rule returns $(1,1,0)$. Both use a valid subgradient. An implementation with a first-index rule saves the forward winner and scatters the entire upstream gradient to it. A regression test should include a tie and check the chosen convention.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Deep Learning (Fall 2026)](source:C02). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

*Understanding Deep Learning*, chapter 10 ([B01](source:B01)), and *Dive into Deep Learning*, chapters on convolutional networks and modern CNNs ([B02](source:B02)), develop this material with figures and code; the MIT 6.7960 lecture on architectures for grids ([B03](source:B03)) gives a symmetry-based view, and *Mathematical Foundations of Geometric Deep Learning* ([B12](source:B12)) generalizes it. Primary sources: LeCun et al. (1998); Krizhevsky, Sutskever, and Hinton (2012); Simonyan and Zisserman (2014); He et al. (2016); Howard et al. (2017) for MobileNets; Tan and Le (2019) for EfficientNet; Liu et al. (2022) for ConvNeXt; Dosovitskiy et al. (2021) for ViT; Luo et al. (2016) on effective receptive fields; Zhang (2019) on aliasing; Odena, Dumoulin, and Olah (2016) on checkerboard artifacts; Lavin and Gray (2016) for Winograd convolution. For the later sections: Cohen and Welling, "Group equivariant convolutional networks" (2016) and "Steerable CNNs" (2017); Weiler and Cesa, "General E(2)-equivariant steerable CNNs" (2019); Kondor and Trivedi, "On the generalization of equivariance and convolution in neural networks to the action of compact groups" (2018); Li, Zhang and Arora, "Why are convolutional nets more sample-efficient than fully-connected nets?" (2021); Ding et al., "RepVGG" (2021) and "Scaling up your kernels to 31x31" (2022); Woo et al., "ConvNeXt V2" (2023); Smith et al., "ConvNets match vision transformers at scale" (2023); Yu and Wang, "MambaOut" (2024).
