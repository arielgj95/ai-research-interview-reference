# Video and 3D generation, world models and real-time view synthesis

A generated clip can look convincing one frame at a time and still fail when an object moves behind another, when the camera turns, or when a viewer returns to an earlier view. A model that generates a plausible sequence has a different test from a model that must hold a scene steady while someone moves through it. A telepresence system adds a further demand. It must do this with a deadline for every view.

We start with the video representation and count how much work a short clip creates. We then compare three ways of generating or updating a scene. A video model predicts a sequence of images. A three-dimensional representation lets a renderer produce several views of the same scene. A world model predicts changes in response to actions and can be evaluated by whether those predictions support decisions. Diffusion transformers, multi-view generation, Gaussian splatting and action-conditioned simulators all appear in the chapter, but the useful comparison is what each representation lets us check.

```python
import math
import numpy as np
from scipy.linalg import sqrtm
rng = np.random.default_rng(157)
```

## Video diffusion transformers

### Latent video and its compression

A **video autoencoder** learns to encode a clip into a smaller tensor, its *latent representation*, and decode that tensor back into pixels. A temporal stride of four means that most output positions are four input frames apart. A spatial stride of eight means that each output row or column represents a step of eight pixels along the corresponding input axis. The latent record at a given location has several channels, which store different learned features. The generator learns to model these latents and decodes once it has generated them. If fast motion or small type cannot be recovered even when encoding a real clip, a generator using the same codec has limited ability to preserve it.

A temporal convolution is **causal** when a latent at time index $k$ sees only frames from that time or earlier. With a kernel three frames wide, pad two positions before the beginning so the output at input time zero sees the first frame and its left padding. A stride-four convolution then produces outputs aligned to frame indices $0,4,8,\ldots$ as long as those indices are within the input. This separates two questions that the word “compression” can hide. How many latent frames did the codec produce, and did the last output position cover the last real input frame? The planner below answers the first under a stated padding policy. The second depends on the codec's receptive field and endpoint treatment.

**Inside a video autoencoder.** The encoder is a stack of 3D convolutional residual blocks with downsampling, and the decoder mirrors it. The causal padding lets an image enter the same codec as a one-frame video. The training loss combines a pixel reconstruction term (L1), a perceptual term (LPIPS), an adversarial term from a patch discriminator (which restores sharp texture that L1 and LPIPS blur), and either a small KL penalty towards a unit Gaussian (a continuous VAE) or a quantisation loss (a discrete tokenizer for autoregressive generators). Long videos are encoded and decoded in overlapping *temporal and spatial tiles* whose overlaps are blended, because the activations of a full-resolution minute of video do not fit in memory; the blending hides seams only if the tiles overlap by more than the decoder's receptive field. The latents are finally **normalised** to roughly unit variance by a fixed scale and shift computed on training data (Stable Diffusion's $0.18215$ is such a factor), and this matters more than it looks: the noise schedule is defined relative to unit-variance data, and the laboratory below shows that latents with standard deviation $0.5$ seen at time $t=0.5$ have the signal-to-noise ratio of unit latents at $t=0.667$, so a mis-scaled latent space silently shifts the whole schedule.

**Reconstruction versus generation.** More latent channels per token reconstruct better (Stable Diffusion 3 moved from 4 to 16 channels for this reason), but a higher-dimensional latent is harder for the diffusion model to learn: the generator must model more nearly incompressible detail, and training converges more slowly. Yao et al. (CVPR 2025) called this the reconstruction–generation dilemma and showed that aligning the autoencoder's latents with the features of a pretrained vision foundation model during autoencoder training (their VA-VAE) makes high-dimensional latents much easier to generate from; the general lesson is that a latent space should be judged by the quality of the generator trained on it, not by reconstruction alone ("diffusability").

### The diffusion transformer

A **diffusion transformer** (DiT; Peebles and Xie, 2023) replaces the convolutional U-Net with a transformer over latent patches. The latent video is cut into patches (typically 1 frame by 2 by 2), linearly embedded, and processed by transformer blocks; the noise level and conditioning enter through **adaptive layer normalisation** (scales and shifts predicted from the timestep embedding) and text through cross-attention to a text encoder's tokens or by concatenating text and visual tokens in a joint attention ("multimodal DiT", as in Stable Diffusion 3; Esser et al., 2024). Positions use three-dimensional rotary embeddings (time, height, width). Training uses **flow matching** or rectified flow (Chapter 24): sample $t$, form $x_t=(1-t)x_0+t\epsilon$ along the straight path between data and noise, and regress the velocity $\epsilon-x_0$; the distribution of $t$ is shifted toward higher noise for larger resolutions and longer videos, because more tokens make the signal survive more noise. Sampling integrates the learned velocity field with an ODE solver in tens of steps, with classifier-free guidance; distillation reduces the step count (Chapter 24).

Full attention over all spatiotemporal tokens is what gives these models coherent motion, and its cost dominates. With the compression above and 2 by 2 patches, five seconds of 480 by 832 video at 24 frames per second is 30 latent frames and 46,800 tokens; at 720 by 1,280 it is 108,000 tokens; ten seconds doubles that to 216,000. For an illustrative model of width 3,072 and 40 layers, the attention mixing alone costs about $10^{15}$ to $2\times10^{16}$ floating-point operations per denoising step, and generation takes tens of steps (times two with classifier-free guidance). Training therefore uses sequence or context parallelism across GPUs (Chapter 42), activation checkpointing, and mixed precision, and inference uses step distillation, caching of features across steps, and sparse or windowed attention. Open models in this family include CogVideoX, HunyuanVideo and Wan; FLUX is a rectified-flow transformer for images in the same architectural family.

```python
def video_dit_grid(frames, h, w, t_down=4, s_down=8, patch=2):
    if min(frames, h, w, t_down, s_down, patch) <= 0:
        raise ValueError("frame count, dimensions and strides must be positive")
    spatial_stride = s_down * patch
    if h % spatial_stride or w % spatial_stride:
        raise ValueError("explicitly crop or pad height and width to the combined stride")
    lat_t = 1 + (frames - 1) // t_down
    return lat_t * (h // spatial_stride) * (w // spatial_stride), lat_t

def video_dit_tokens(seconds, fps, h, w, t_down=4, s_down=8, patch=2):
    return video_dit_grid(int(seconds * fps), h, w, t_down, s_down, patch)

assert video_dit_tokens(5, 24, 480, 832) == (46800, 30)
assert video_dit_grid(66, 480, 832) == (26_520, 17)
assert video_dit_grid(69, 496, 832) == (29_016, 18)
try:
    video_dit_tokens(5, 24, 481, 832)
except ValueError:
    pass
else:
    raise AssertionError("unaligned spatial dimension")
for (s, fps, h, w) in ((5, 24, 480, 832), (5, 24, 720, 1280), (10, 24, 720, 1280)):
    n, lt = video_dit_tokens(s, fps, h, w)
    flops = 4 * n * n * 3072 * 40                     # QK^T and AV only, width 3072, 40 layers, one forward pass
    print("%2d s %4dx%4d: %3d latent frames, %7d tokens, full-attention mixing %.1e FLOPs per denoising step"
          % (s, h, w, lt, n, flops))
```

For the first clip, five seconds at 24 frames per second gives 120 frames. The causal temporal stride of four in this planner keeps $1+\lfloor(120-1)/4\rfloor=30$ latent frame positions. With a spatial VAE stride of eight and a patch width of two, each spatial token covers a stride of 16 input pixels along each axis. The token lattice is $30\times(480/16)\times(832/16)=30\times30\times52=46{,}800$. The calculation uses an idealized planner with an integer frame count rounded down from duration times frame rate. A real container's timestamps determine its decoded frame count. If the spatial dimensions are not multiples of 16, decide whether to crop or pad before estimating the token count. [Peebles and Xie, Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748).

### Budget patches when the last frame matters

A clip has 66 decoded frames at 481 by 832 pixels. The codec uses the stride-four temporal anchors above. Its last prediction must be able to depend on frame 65, the final real frame, and the product cannot crop a pixel row that may contain a subtitle. What input shape and token budget would you choose?

**Worked answer.** Use right padding to the next valid spatial multiple, 496 rows; the width of 832 already aligns to 16. The latent patch grid then has $496/16=31$ rows and $832/16=52$ columns. An unpadded clip would have temporal anchors up to index 64, so it would omit frame 65 from the inputs to those causal output positions. Repeat the final frame three times to supply positions 66 through 68 and make room for a final anchor at 68. Verify that the codec's actual receptive field at that anchor includes frame 65. Under this policy there are $1+68/4=18$ anchors, for $18\cdot31\cdot52=29{,}016$ video tokens. Record the original bounds to trim output padding. For a full attention layer that visits every token pair, that grid has about $(29{,}016/26{,}520)^2\approx1.20$ as many pairs as the alternative that crops to 480 rows and leaves the time axis unpadded. The added cost buys coverage of the edge and endpoint.

### Inside the DiT block

The **patchify** layer is a strided convolution (or a linear map on flattened $1\times2\times2$ patches) from latent channels to the model width, and an inverse linear layer unpatchifies the output. Each block applies self-attention and an MLP, both wrapped by **adaptive layer normalisation**: a small network maps the timestep embedding (plus pooled text in some models) to per-channel scale $\gamma$, shift $\beta$ and gate $g$ for each sub-layer, and the block computes $h\leftarrow h+g\odot F(\gamma\odot\mathrm{LN}(h)+\beta)$. **adaLN-Zero** initialises the network producing $g$ to output zero, so every block is the identity at initialisation, the whole DiT initially passes its input through unchanged, and the identity path carries gradients to earlier blocks. The zero gate initially blocks gradients to the weights inside that residual branch, while the gate can receive a gradient and subsequently enable the branch. Peebles and Xie found it trained better than cross-attention or in-context conditioning for the timestep. Text enters in one of two ways. *Cross-attention* layers attend from video tokens to text-encoder tokens. *Joint attention* (MMDiT, Stable Diffusion 3) concatenates text and video tokens into one sequence for self-attention while giving each modality its own projection and MLP weights, so text tokens are updated by the video as well; it costs attention over the combined sequence, a small increase when video tokens dominate. Positions are three-dimensional rotary embeddings (time, height, width; Chapter 153 derives their index rules and the trade-offs in assigning frequencies to time).

**Full or factorised attention.** Early video models alternated spatial attention within frames and temporal attention across frames, whose cost is $TN_s(N_s+T)$ pairs against $(TN_s)^2$ for full attention. Full 3D attention won in the current generation of models because moving objects must be related across both space and time in one layer, and because its cost is spent where quality comes from; it is made affordable by the latent compression above and by the parallelism and sparsity discussed below.

### Flow matching for video: timestep sampling and the resolution shift

Chapter 24 derives flow matching: with data $x_0$, noise $\epsilon$, and the path $x_t=(1-t)x_0+t\epsilon$, a network regresses the velocity $\epsilon-x_0$, and sampling integrates the learned ODE from $t=1$ to $0$. Two choices specific to large images and videos determine how training effort is distributed over $t$. **Timestep sampling**: uniform $t$ wastes effort near $t=0$ and $t=1$, where the velocity target is either nearly determined or nearly unpredictable; Stable Diffusion 3 found that sampling $t$ from a logit-normal distribution, which concentrates on intermediate times, trained better. **Resolution shift**: at a fixed $t$, an image with more pixels retains more information about its content, because noise is independent per pixel while content is correlated across pixels. The argument of Esser et al. (2024) makes this exact for the simplest case, a constant image of value $c$ with $n$ pixels: averaging the $n$ noisy pixels and rescaling gives an estimate of $c$ with standard deviation $\sigma(t,n)=t/((1-t)\sqrt n)$. Requiring the same uncertainty at $m$ pixels as at $n$ means $t_m/(1-t_m)=\sqrt{m/n}\cdot t_n/(1-t_n)$, that is,

```math
t_m=\frac{\sqrt{\alpha}t_n}{1+(\sqrt{\alpha}-1)t_n},\qquad\alpha=\frac mn .
```

Larger inputs must be trained and sampled at noisier times to see the same difficulty. The laboratory checks the derivation by simulation: at $t=0.5$, the content of a 64-pixel image is estimated with a standard deviation of 0.126 and that of a 1,024-pixel image with 0.031 at the same $t$, but 0.125 at the shifted $t=0.800$; at $t=0.8$ the figures are 0.492, 0.125 and 0.502. For 4 times as many pixels the shift maps $t=0.5$ to 0.667 and $t=0.2$ to 0.333; for 16 times, to 0.800 and 0.500. Video models apply the shift with $\alpha$ set by the total number of latent tokens, and treat it as a hyperparameter tuned per resolution and duration, since real content is neither constant nor independent across pixels.

```python
def shift(t, alpha):                     # SD3: t_m = sqrt(a) t / (1 + (sqrt(a) - 1) t), a = m / n
    s = math.sqrt(alpha); return s * t / (1 + (s - 1) * t)
ra = np.random.default_rng(1571)
def posterior_sd_of_mean(n_pix, t, trials=4000):
    # x_t = (1 - t) c + t eps per pixel for a constant image c; estimate c from the n noisy pixels
    c = ra.normal(size=trials); eps = ra.normal(size=(trials, n_pix))
    xt = (1 - t) * c[:, None] + t * eps
    c_hat = xt.mean(1) / (1 - t)
    return np.std(c_hat - c)
for t in (0.5, 0.8):
    s_small = posterior_sd_of_mean(64, t)
    s_big_same_t = posterior_sd_of_mean(1024, t)
    s_big_shifted = posterior_sd_of_mean(1024, shift(t, 1024 / 64))
    print("t=%.1f: 64-pixel image sd %.3f; 1024-pixel image at the same t %.3f, at shifted t=%.3f %.3f"
          % (t, s_small, s_big_same_t, shift(t, 1024 / 64), s_big_shifted))
for a in (4.0, 16.0):
    print("shift for %2.0fx more pixels: t=0.5 -> %.3f, t=0.2 -> %.3f" % (a, shift(0.5, a), shift(0.2, a)))
# latent scale is a shift too: latents with standard deviation k behave like unit latents at a shifted time
for k in (0.5, 2.0):
    t = 0.5; t_eq = (t / k) / ((1 - t) + t / k)          # (1-t) k z + t eps  ==  scaled version of (1-t') z + t' eps
    print("latents with std %.1f at t=0.5 have the signal-to-noise ratio of unit latents at t=%.3f" % (k, t_eq))
```

### Guidance

Classifier-free guidance (derived in Chapter 24) combines conditional and unconditional predictions, $\hat v=v_\varnothing+w(v_c-v_\varnothing)$, which for $w>1$ samples approximately from $p(x)p(c\mid x)^w$: higher prompt adherence, less diversity, and, at large $w$, samples pushed beyond the data distribution, visible in images and video as oversaturated colours, excessive contrast and exaggerated motion. The laboratory trains a small conditional flow model on three two-dimensional clusters, one of them elongated (centred at $x=2$, standard deviations 0.90 and 0.25), with the label dropped 15 percent of the time. Unguided ($w=0$, the unconditional model) only 31.8 percent of samples land nearest the requested cluster; at $w=1$, the plain conditional model, 98.1 percent, with spreads of 0.94 and 0.23 close to the target; at $w=3$ all samples are in the cluster but its spread shrinks (0.81 and 0.19) and its centre moves away from the other clusters to $x=3.34$; at $w=7$ the centre is at $x=5.97$, far outside the data, and the spread grows again (1.15 and 0.44) as the extrapolated field becomes inaccurate. This is the two-dimensional picture of oversaturation: guidance does not only sharpen, it extrapolates.

Several refinements are standard. **Multiple conditions** (text and a reference image, or text and a camera path) get separate scales, $\hat v=v_\varnothing+w_1(v_{c_1}-v_\varnothing)+w_2(v_{c_1,c_2}-v_{c_1})$, which requires training with each condition dropped independently. **Guidance intervals** apply guidance only at intermediate noise levels; Kynkäänniemi et al. (2024) found that guidance at the highest noise levels mostly reduces diversity and at the lowest levels does little, and that limiting it to an interval improves quality and distribution coverage together. **Rescaling** the guided prediction so that its standard deviation matches the conditional prediction's (Lin et al., 2024), or projecting out the component of the guidance update parallel to the conditional prediction (adaptive projected guidance; Sadat et al., 2025), reduces oversaturation at high scales. **Guidance distillation** trains a student that takes $w$ as an input and reproduces the guided output in one forward pass (Meng et al., 2023), halving inference cost; distributed models such as FLUX.1-dev are guidance-distilled in this sense, which is why they expose a guidance value but no negative prompt.

### Few-step sampling and causal distillation

Chapter 24 develops consistency models and progressive distillation. Two further families dominate video. **Distribution matching distillation** (DMD; Yin et al., CVPR 2024) trains a one- or few-step generator $G$ so that the distribution of its outputs matches the teacher's, using the fact that the gradient of the KL divergence between the generator's distribution and the data distribution, after noising both, is the difference of their scores: $\nabla_\theta D_\mathrm{KL}\approx\mathbb E[(s_\text{fake}(x_t)-s_\text{real}(x_t))\partial x_t/\partial\theta]$, where $s_\text{real}$ is the frozen teacher and $s_\text{fake}$ a second diffusion model trained online on the generator's outputs. This is variational score distillation (above) applied to a generator instead of a 3D scene; DMD2 removed the need for a regression loss on precomputed teacher samples and added an adversarial loss. **Adversarial distillation** (ADD and LADD; Sauer et al., 2023–2024) trains the few-step student with a discriminator on the teacher's features. For **streaming video**, CausVid (Yin et al., CVPR 2025) converts a bidirectional video diffusion transformer into a causal, autoregressive one that generates chunk by chunk with a key–value cache, distilling the bidirectional teacher into a four-step causal student with DMD; its authors report about 1.3 s of initial latency and about 9 frames per second on one GPU. Self Forcing (2025) addresses the remaining train–test mismatch, discussed next, by rolling the model out autoregressively during training so that each chunk is conditioned on the model's own previous outputs rather than on ground truth (both from the papers' abstracts).

### Efficient attention and caching

At 100,000 or more tokens, attention dominates both training and inference, and three ideas reduce it. **Locality**: in most videos a token needs fine detail only from nearby tokens in space and time; windowed attention restricted to $w_t$ neighbouring latent frames costs a fraction $w_t/T$ of full temporal attention, 0.27 of the pairs for 8 of 30 latent frames and 0.13 for 4, as the training-cost laboratory below counts, and sparse patterns learned or chosen per head (a few heads global, most local) recover long-range consistency. **Caching across steps**: features of adjacent denoising steps are similar, so methods that reuse the outputs of some blocks from the previous step, recomputing them only when a cheap indicator says they have changed enough, save a large fraction of inference compute at a small quality cost; how much is safe depends on the solver step size. **Parallelism**: sequence or context parallelism (ring attention or all-to-all head sharding, Chapter 42) spreads the sequence over GPUs for both training and inference, and is what makes a single long video fit at all.

```python
import torch
torch.set_num_threads(4)
def flow_lab():
    torch.manual_seed(1572); rb = np.random.default_rng(1572)
    centres = torch.tensor([[-2.0, 0.0], [2.0, 0.0], [0.0, 2.5]])
    def sample_data(n):
        y = torch.tensor(rb.integers(0, 3, n)); x = centres[y] + 0.35 * torch.randn(n, 2)
        x[y == 1] = centres[1] + torch.randn(int((y == 1).sum()), 2) * torch.tensor([0.9, 0.25])   # class 1 is elongated
        return x, y
    net = torch.nn.Sequential(torch.nn.Linear(2 + 1 + 4, 128), torch.nn.SiLU(), torch.nn.Linear(128, 128), torch.nn.SiLU(), torch.nn.Linear(128, 2))
    def v(x, t, y):                                       # y = 3 is the null (unconditional) label
        return net(torch.cat([x, t[:, None], torch.nn.functional.one_hot(y, 4).float()], 1))
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    for step in range(3000):
        x1, y = sample_data(512); x0 = torch.randn(512, 2); t = torch.rand(512)
        y = torch.where(torch.rand(512) < 0.15, torch.full_like(y, 3), y)              # condition dropout
        xt = (1 - t[:, None]) * x0 + t[:, None] * x1                                   # noise at t=0, data at t=1
        loss = ((v(xt, t, y) - (x1 - x0)) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    @torch.no_grad()
    def generate(label, w, n=4000, steps=50):
        x = torch.randn(n, 2); yl = torch.full((n,), label); yn = torch.full((n,), 3)
        for i in range(steps):
            t = torch.full((n,), i / steps)
            vc, vu = v(x, t, yl), v(x, t, yn)
            x = x + (vu + w * (vc - vu)) / steps
        return x
    xr, yr = sample_data(20000); real1 = xr[yr == 1]
    print("class 1 target: mean x %.2f, sd along x %.2f, sd along y %.2f" % (real1[:, 0].mean(), real1[:, 0].std(), real1[:, 1].std()))
    for w in (0.0, 1.0, 3.0, 7.0):
        g = generate(1, w)
        d = torch.cdist(g, centres).argmin(1)
        print("guidance w=%.0f: samples nearest class 1 %.3f; sd along x %.2f, along y %.2f; mean x %.2f"
              % (w, (d == 1).float().mean(), g[:, 0].std(), g[:, 1].std(), g[:, 0].mean()))
flow_lab()
```

### Longer videos and control

Generating beyond the training length requires extension: autoregressive generation of chunks conditioned on previous ones, which accumulates error and drifts; **diffusion forcing** (Chen et al., 2024), which trains each frame with an independent noise level so the model can denoise future frames while past ones are clean; and memory mechanisms that retrieve earlier frames to keep scenes consistent when the camera returns. Control signals include camera trajectories (encoded per pixel as Plücker rays, below), depth or edge maps, motion trajectories, and reference images for identity.

**Diffusion forcing, derived.** Standard video diffusion uses one noise level for all frames. Diffusion forcing (Chen et al., 2024) samples an independent noise level $t_k$ for each frame (or chunk) $k$ and trains a causal model to denoise every frame given the noisy versions of the frames before it: $`\mathcal L=\mathbb E\sum_k\lVert v_\theta(x^{(1:k)}_{t_{1:k}},t_{1:k})_k-(\epsilon_k-x_{0,k})\rVert^2`$. Because every combination of noise levels is seen in training, the same model can be sampled with any schedule over frames: all frames together (ordinary video diffusion), one frame at a time from clean context (autoregression), or a *pyramid* in which nearer frames are less noisy than farther ones, so future frames are planned coarsely while near ones are finalised. Treating the context as possibly noisy is the important part, for the reason the next paragraph quantifies.

**Exposure bias.** An autoregressive generator trained on clean context is tested on its own generated context, which contains errors it never saw in training; each step adds error, and a model that trusts its context passes it on. The laboratory models this with a "generator" that must keep a static scene unchanged, scenes that vary mostly in an 8-dimensional subspace of 64 dimensions, and a generation error of 0.05 per dimension added at every step. Trained on clean context, the learned map is the identity, so errors accumulate as a random walk: the deviation from the true scene is 0.40 after one frame, 1.26 after 10 and 4.06 after 100. Trained with noise of 0.1 added to the context, the map learns to shrink the low-variance directions where noise dominates (a Wiener filter), at the cost of a slightly larger one-step error (0.55), and the deviation stays at 2.21 after 100 frames; with noise 0.3 the map over-shrinks real content (0.83 after one frame, 2.99 after 100). Noise augmentation of the context, diffusion forcing's noisy-context training and Self Forcing's training on self-generated context are three ways of making the train and test distributions of the context agree, and the amount of augmentation is a trade-off between short-term fidelity and long-term stability.

**Control adapters.** ControlNet (Zhang et al., ICCV 2023) adds spatial control (edges, depth, pose) to a frozen pretrained model by training a copy of its encoder blocks that receives the control signal and adds its outputs to the frozen model's features through **zero-initialised** convolutions. At initialisation the zero convolutions output nothing, so the combined model is exactly the pretrained one and training cannot damage it early; their weights still receive gradients, because the gradient of a zero-initialised linear layer with respect to its weights is its input, which is not zero. Image prompts for identity or style are added by IP-Adapter's decoupled cross-attention, a second cross-attention over image-encoder tokens whose output is added to the text cross-attention's. Camera control conditions every token on its Plücker ray (below), through an adapter or by adding ray embeddings to the patch embeddings, and is trained on videos with estimated camera trajectories.

```python
rc = np.random.default_rng(1573)
D = 64; basis = np.linalg.qr(rc.normal(size=(D, D)))[0]
var = np.r_[np.ones(8), np.full(D - 8, 0.01)]                          # scenes vary mostly in an 8-dim subspace
def scenes(n): return (rc.normal(size=(n, D)) * np.sqrt(var)) @ basis.T
X = scenes(20000)
def fit(noise):                                                          # learn next frame = f(context): here a static scene
    Xin = X + noise * rc.normal(size=X.shape)
    return np.linalg.lstsq(Xin, X, rcond=None)[0]
for noise in (0.0, 0.1, 0.3):
    Wm = fit(noise); x0 = scenes(200); x = x0.copy(); errs = []
    for step in range(1, 101):
        x = x @ Wm + 0.05 * rc.normal(size=x.shape)                         # each generated frame adds error 0.05
        if step in (1, 10, 100): errs.append(np.sqrt(((x - x0) ** 2).sum(1).mean()))
    print("context noise %.1f in training: rollout error after 1 / 10 / 100 frames %.2f / %.2f / %.2f" % ((noise,) + tuple(errs)))
```

### Evaluating video generation

Fréchet Video Distance (FVD) compares distributions of features of real and generated videos under a Gaussian approximation, $\lVert\mu_1-\mu_2\rVert^2+\mathrm{tr}(\Sigma_1+\Sigma_2-2(\Sigma_1\Sigma_2)^{1/2})$. Like FID, it is biased upward at finite sample sizes: in the laboratory, two samples drawn from the same 64-dimensional distribution give a Fréchet distance of 10.5 with 200 samples each, 2.2 with 1,000 and 0.45 with 5,000, so comparisons must use the same, large sample sizes (Chong and Forsyth, 2020, propose extrapolating to infinite samples). FVD also depends on the feature network and weights appearance over motion. Benchmark suites such as VBench (Huang et al., 2024) decompose quality into dimensions (subject consistency, motion smoothness, dynamic degree, aesthetic quality, prompt alignment), and human preference studies remain the final arbiter. For world models and 3D generation, geometric consistency is measured directly, as below.

```python
def frechet(a, b):
    m1, m2 = a.mean(0), b.mean(0); c1, c2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = sqrtm(c1 @ c2).real
    return float(((m1 - m2) ** 2).sum() + np.trace(c1 + c2 - 2 * covmean))
dim = 64
for n in (200, 1000, 5000):
    same = frechet(rng.normal(size=(n, dim)), rng.normal(size=(n, dim)))
    print("Frechet distance between two samples of the SAME distribution, n=%5d: %.2f" % (n, same))
```

**Physics and consistency suites.** Distribution metrics cannot tell whether a ball falls correctly. Physics-IQ (Motamed et al., 2025) gives models the first seconds of 396 real videos covering 66 physical scenarios (solid mechanics, fluids, optics, thermodynamics, magnetism) and scores how well the generated continuation matches the real one in where, when and how much motion occurs; its authors report that the physical understanding of the tested models is severely limited and unrelated to their visual realism (from the abstract). Other suites check semantic physical plausibility of text-to-video outputs with human or model judges. For world models and camera-controlled generation, geometric consistency is measured directly by the epipolar and reconstruction metrics of the next section, and persistence by returning the camera to an earlier view and comparing the frames.

## From 2D priors to 3D: score distillation and multi-view diffusion

### Score distillation sampling

Large image diffusion models know what objects look like from many views but generate only images. **Score distillation sampling** (SDS; DreamFusion, Poole et al., 2023) optimises a 3D representation with parameters $\theta$ (a NeRF or Gaussians) so that its renders $x=g(\theta,c)$ from random cameras $c$ look like samples of a text-conditioned image diffusion model. Its gradient is

```math
\nabla_\theta\mathcal L_{\mathrm{SDS}}=\mathbb E_{t,\epsilon}\left[w(t)\left(\hat\epsilon_\phi(x_t;y,t)-\epsilon\right)\frac{\partial x}{\partial\theta}\right],\qquad x_t=\alpha_tx+\sigma_t\epsilon,
```

which pushes each render in the direction the denoiser predicts, omitting the expensive and unstable Jacobian of the denoiser. Because the residual $\hat\epsilon-\epsilon$ is proportional to the negative score of the noised data distribution, SDS performs gradient ascent on (noise-smoothed) log-density: it is **mode-seeking**, not sampling. The laboratory demonstrates this with a one-dimensional "renderer" $x=\theta$ and an exact denoiser for a two-component Gaussian mixture with weights 0.3 and 0.7 at $-2$ and $2$: from 40 random starts, $\theta$ converges to one of two points near the modes (about $-1.7$ and $1.9$, pulled inward because the gradient averages over noise levels at which the modes blur together), and which mode is reached depends on the starting point, not on the mode's probability (47 percent of runs end at the minor mode, where a sampler would give 30 percent). In 3D generation, mode seeking appears as over-saturated colours and over-smooth geometry (worse at the high guidance scales SDS needs), low diversity across seeds, and the **Janus problem** (multiple faces), because each view independently seeks the most likely front view. Variational score distillation (ProlificDreamer; Wang et al., 2023) treats the 3D scene as a distribution and learns a second, particle-specific denoiser to correct the bias.

```python
means, sd, wts = np.array([-2.0, 2.0]), 0.5, np.array([0.3, 0.7])
def eps_hat(x_t, t):
    """Exact noise prediction for a Gaussian-mixture data distribution under x_t = a x0 + s eps."""
    a, s = np.sqrt(1 - t)[:, None], np.sqrt(t)[:, None]
    var = a ** 2 * sd ** 2 + s ** 2
    logp = -0.5 * (x_t[:, None] - a * means) ** 2 / var - 0.5 * np.log(var) + np.log(wts)
    post = np.exp(logp - logp.max(1, keepdims=True)); post /= post.sum(1, keepdims=True)
    score = (post * (a * means - x_t[:, None]) / var).sum(1)
    return -s[:, 0] * score
def sds(theta0, steps=3000, lr=0.02, batch=64):
    theta = theta0
    for _ in range(steps):
        t = rng.uniform(0.02, 0.98, batch); eps = rng.normal(size=batch)
        x_t = np.sqrt(1 - t) * theta + np.sqrt(t) * eps          # render x = theta, then noise it
        grad = np.mean((eps_hat(x_t, t) - eps) * np.sqrt(1 - t))  # SDS: (eps_hat - eps) dx_t/dtheta, w(t) = 1
        theta -= lr * grad
    return theta
finals = np.array([sds(th0) for th0 in rng.uniform(-4, 4, 40)])
print("SDS from 40 random starts: final values cluster at %s; share near the 0.3-weight mode %.2f (a sampler would give 0.30)"
      % (np.round(np.unique(np.round(finals, 1)), 1), np.mean(finals < 0)))
```

### Multi-view diffusion and camera conditioning

The more efficient route generates consistent multi-view images directly and reconstructs 3D from them. Zero-1-to-3 (Liu et al., 2023) fine-tuned an image diffusion model to generate a novel view of an object given an input image and a relative camera pose; MVDream (Shi et al., 2024) generates several views jointly with attention across views; CAT3D (Gao et al., 2024) generates many consistent views of scenes conditioned on one or a few input views and reconstructs them with NeRF; and video diffusion models fine-tuned on orbit videos (SV3D; Voleti et al., 2024) exploit their temporal consistency as multi-view consistency. Cameras are commonly given to the network as **Plücker ray embeddings**: for each pixel, the ray's unit direction $d$ and moment $m=C\times d$ (with $C$ the camera centre), a six-dimensional vector that identifies the ray independently of the point chosen on it, which the laboratory verifies, and that varies smoothly across the image, so convolutional or transformer layers can use it like an image channel (CameraCtrl and related work use it for video camera control).

```python
def plucker(K, R, t, uv):
    C = -R.T @ t                                         # camera centre in world frame
    d = (R.T @ np.linalg.solve(K, np.r_[uv, 1.0])); d /= np.linalg.norm(d)
    return np.r_[d, np.cross(C, d)], C, d
K = np.array([[500, 0, 256], [0, 500, 256], [0, 0, 1.0]])
Rc = np.eye(3); tc = np.array([0.1, -0.2, 2.0])
emb, C, d = plucker(K, Rc, tc, np.array([300.0, 180.0]))
for lam in (0.5, 3.0):                                   # any point P = C + lam d on the ray gives the same moment
    assert np.allclose(np.cross(C + lam * d, d), emb[3:])
print("Plucker embedding of a pixel:", np.round(emb, 3))
```

**Architecture and data of multi-view generators.** Most multi-view diffusion models start from a pretrained image or video diffusion model and make its attention span views: the tokens of all $V$ views are concatenated into one sequence for self-attention (a "3D self-attention"), so each view can copy and align content from the others, at a cost quadratic in $V$; some restrict attention to tokens near each pixel's epipolar line in the other views, which is cheaper and builds geometry into the architecture. The camera of each view enters as Plücker rays or as relative-pose embeddings, and the training data are renders of 3D assets from many cameras (Objaverse-scale collections) for objects, and multi-view captures with cameras estimated by structure from motion (RealEstate10K, DL3DV, CO3D) for scenes. Object renders are clean and exactly consistent but synthetic; real captures are realistic but carry camera-estimation errors that teach the model inconsistency, so filtering by reconstruction quality is part of the data pipeline.

**Consistency** is the critical property: generated views that disagree about geometry produce blurry or broken reconstructions. It can be measured with epipolar geometry. For two views with known cameras, corresponding points must satisfy $x_2^\top Fx_1=0$ with the fundamental matrix $`F=K_2^{-\top}[t]_\times RK_1^{-1}`$; the distance of a matched point from its epipolar line measures inconsistency. In the laboratory, exact projections have zero epipolar error; perturbing the second view's points by 3 pixels gives a mean error of 2.57 pixels; and generating the second view from geometry with 5 cm depth errors gives 0.64 pixels. Practical metrics match features between generated views, estimate or use the cameras, and report epipolar or reprojection errors, alongside reconstruction quality (render the reconstruction from held-out views and compare with generated or real images using PSNR, SSIM and LPIPS).

```python
def fundamental(K1, R1, t1, K2, R2, t2):
    R = R2 @ R1.T; t = t2 - R @ t1
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    return np.linalg.inv(K2).T @ tx @ R @ np.linalg.inv(K1)
def rot_y(a): return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
R1, t1 = np.eye(3), np.array([0, 0, 4.0]); R2 = rot_y(0.3); t2 = np.array([0, 0, 4.0])
Fm = fundamental(K, R1, t1, K, R2, t2)
X = rng.uniform(-1, 1, (200, 3))
def proj(Rm, tm, X): u = (X @ Rm.T + tm) @ K.T; return u[:, :2] / u[:, 2:]
x1, x2 = proj(R1, t1, X), proj(R2, t2, X)
def epi_err(x1, x2):
    h1, h2 = np.c_[x1, np.ones(len(x1))], np.c_[x2, np.ones(len(x2))]
    l = h1 @ Fm.T
    return np.abs((h2 * l).sum(1)) / np.hypot(l[:, 0], l[:, 1])
print("epipolar error: consistent views %.2e px; second view with 3 px drift %.2f px; with geometry hallucinated (5 cm depth error) %.2f px"
      % (epi_err(x1, x2).mean(), epi_err(x1, x2 + rng.normal(0, 3, x2.shape)).mean(),
         epi_err(x1, proj(R2, t2, X + np.c_[np.zeros((200, 2)), rng.normal(0, 0.05, 200)])).mean()))
```

## Native 3D generation and feed-forward reconstruction

**Feed-forward reconstruction** predicts 3D from images in one pass instead of per-scene optimisation. The Large Reconstruction Model (LRM; Hong et al., 2024) maps an image to a triplane NeRF with a transformer; LGM and GS-LRM predict pixel-aligned 3D Gaussians from a few views; DUSt3R (Wang et al., 2024) and its successors predict **pointmaps** (a 3D point per pixel, in a common frame for a pair of images) without known cameras, from which cameras, depth and correspondences follow, and VGGT (Wang et al., 2025) predicts cameras, depth and point tracks for many views at once. These models turn multi-view generation into 3D in seconds and are increasingly used as components of generation pipelines.

**The pointmap loss.** DUSt3R regresses, for two images, a 3D point $X_i$ for every pixel of both, in the first camera's frame, together with a confidence $C_i>0$. Because one image pair does not determine scale, predicted and true pointmaps are each divided by their mean distance from the origin before comparison, and the per-pixel regression error $\ell_i=\lVert X_i/\bar z-\hat X_i/\bar{\hat z}\rVert$ is weighted by confidence,

```math
\mathcal L=\sum_iC_i\ell_i-\alpha\log C_i .
```

Minimising over $C_i$ for a fixed error gives $C_i=\alpha/\ell_i$: the network learns to report confidence inversely proportional to its expected error, and pixels it cannot predict (sky, reflections, moving objects) contribute little to the loss. The laboratory confirms the minimiser numerically (confidences 4.000, 0.400 and 0.100 for errors 0.05, 0.5 and 2.0 with $\alpha=0.2$) and shows the role of scale normalisation: a prediction with the right shape but 2.7 times the true scale has a raw error of 8.875 but a normalised error of 0.0057. For more than two images, DUSt3R aligns all pairwise pointmaps into one frame by a *global alignment* optimisation over per-pair similarity transforms and per-image pointmaps, weighted by confidence; VGGT (Wang et al., CVPR 2025) instead predicts cameras, depth maps, pointmaps and tracks for many views in one forward pass of a large transformer, with alternating frame-wise and global attention, which removes the optimisation. Evaluation aligns predictions to ground truth with a similarity transform (Umeyama; Chapter 155) before measuring depth or point errors, since scale and frame are arbitrary.

```python
rd = np.random.default_rng(1574)
alpha = 0.2
for err in (0.05, 0.5, 2.0):
    Cs = np.linspace(0.01, 10, 100000); Lc = Cs * err - alpha * np.log(Cs)
    print("pixel error %.2f: best confidence %.3f (alpha/error = %.3f), loss at optimum %.3f" % (err, Cs[np.argmin(Lc)], alpha / err, Lc.min()))
pts = rd.normal(size=(500, 3)) + np.array([0, 0, 5.0]); pred = 2.7 * pts + rd.normal(0, 0.05, pts.shape)   # right shape, wrong scale
def norm_scale(p): return p / np.linalg.norm(p, axis=1).mean()
print("unnormalised regression error %.3f; scale-normalised (divide each by its mean distance) %.4f"
      % (np.linalg.norm(pred - pts, axis=1).mean(), np.linalg.norm(norm_scale(pred) - norm_scale(pts), axis=1).mean()))
```

**Native 3D diffusion** generates 3D representations directly: point clouds (Point-E), implicit functions decoded from latents (Shap-E), sets of latent vectors that decode to occupancy or signed distance fields (3DShape2VecSet and systems built on it), and structured latents that decode to meshes, radiance fields or Gaussians (TRELLIS). They require 3D training data, which is far scarcer than images (Objaverse and its extension provide millions of artist-made objects of uneven quality), and their outputs are consistent by construction, which is their main advantage over multi-view pipelines. A recurring design question is therefore which prior to rely on: 2D and video models trained on billions of images (rich appearance, weak consistency) or 3D models trained on millions of objects (consistent, less diverse); many systems combine them, generating geometry natively and texture from image models.

**Decoding native 3D representations.** A *latent set* (3DShape2VecSet) represents a shape as a set of a few hundred to a few thousand latent vectors; to evaluate occupancy or signed distance at a query point, the decoder cross-attends from the point's positional embedding to the set, so the shape can be queried at any resolution. A *structured latent* (TRELLIS) attaches feature vectors to the active voxels of a sparse grid, which localises detail and can be decoded into different output formats (meshes, radiance fields or Gaussians) by separate decoders. Diffusion or flow models are then trained on these latents as on image latents. A **mesh** is extracted from an implicit function by evaluating it on a grid and running **marching cubes**: in each grid cell, the signs of the function at the eight corners select one of 256 configurations (15 up to symmetry), and triangle vertices are placed on the cell edges where the sign changes, by linear interpolation of the function values. The laboratory extracts a unit sphere from its exact signed distance at increasing resolution: 1,436 triangles at $16^3$ with a surface area of 12.465 against the true $4\pi=12.566$, and 105,644 triangles at $128^3$ with area 12.565. The vertices lie almost exactly on the surface even at low resolution (largest radial error 0.0024) because they are interpolated from exact distances; the error is in the flat facets between them, which is why area and normal accuracy, not vertex error, measure extraction quality. Marching cubes cannot represent sharp edges inside a cell and depends on the grid's alignment, so differentiable alternatives that place one vertex per cell by optimisation (dual contouring, and FlexiCubes, which makes the extraction's parameters learnable so the mesh can be optimised end to end) are used when meshes must be sharp or trained through. Textures are added by generating multi-view images of the untextured shape with a depth- or normal-conditioned image model and baking them into a UV map, with inpainting for regions no view sees.

```python
from skimage.measure import marching_cubes
for res in (16, 32, 64, 128):
    g = np.linspace(-1.2, 1.2, res); Xg, Yg, Zg = np.meshgrid(g, g, g, indexing='ij')
    sdf = np.sqrt(Xg ** 2 + Yg ** 2 + Zg ** 2) - 1.0
    verts, faces, _, _ = marching_cubes(sdf, 0.0, spacing=(g[1] - g[0],) * 3)
    verts -= 1.2
    r_err = np.abs(np.linalg.norm(verts, axis=1) - 1.0)
    tri = verts[faces]; area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
    print("grid %3d^3: %6d triangles, max vertex error %.4f, area %.4f (sphere %.4f)" % (res, len(faces), r_err.max(), area, 4 * math.pi))
```

## Gaussian splatting at scale and rendering

3D Gaussian splatting (Chapter 51; Kerbl et al., 2023) represents a scene as millions of anisotropic Gaussians, each with a position, scale, rotation, opacity and view-dependent colour stored as spherical-harmonic coefficients (48 numbers at degree 3), 59 floating-point numbers in all. A million Gaussians take 0.2 GB in 32-bit precision; a city-scale scene with 50 million takes 11.8 GB, beyond a single consumer GPU's comfortable training budget once gradients and optimiser state (several times more) are added. CULTURE3D (Zheng et al., ICCV 2025) provides 20 large culturally significant scenes captured with 41,006 high-resolution drone images and about ten billion points, and its benchmark of Gaussian-based methods found that several ran out of memory or failed on the largest scenes, while methods designed for city scale were more robust. Scaling techniques partition the scene into blocks trained in parallel and merged, use levels of detail that render distant regions with fewer, larger Gaussians, prune low-contribution Gaussians, and compress attributes (quantisation, codebooks, lower spherical-harmonic degrees), which also matters for streaming scenes to devices.

```python
floats = 3 + 3 + 4 + 1 + 3 * 16                          # position, scale, rotation, opacity, SH degree 3
for n in (1e6, 5e7):
    print("%5.0e Gaussians x %d floats: %.1f GB in fp32" % (n, floats, n * floats * 4 / 1e9))
```

A **splat** contributes to the pixels covered by its projected Gaussian. At one pixel, write $\alpha_i$ for the opacity of splat $i$, between zero and one, and $c_i$ for its colour. Process the splats from nearest to farthest. Before the first splat all light behind it is potentially visible, so the **transmittance** starts at $T_1=1$. At step $i$ the visible colour increases by $T_i\alpha_i c_i$, and only the fraction $1-\alpha_i$ of the remaining light can come from farther away. Therefore

```math
T_{i+1}=T_i(1-\alpha_i),\qquad C=\sum_i T_i\alpha_i c_i+T_{n+1}b,
```

where $b$ is the background colour and $n$ is the number of splats. This recurrence explains early termination. If each channel of all colours and the background lies in $[0,1]$, everything still unprocessed can change a colour channel by at most the surviving transmittance. In the laboratory, a threshold of $10^{-4}$ stops after 17 of 40 splats, with a colour difference of about $7\times10^{-5}$ relative to the full composite. Tile-based rasterisation projects, sorts and composites the splats that overlap each screen tile. [Kerbl et al., 3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://arxiv.org/abs/2308.04079)

```python
alphas = rng.uniform(0.05, 0.6, 40); colors = rng.uniform(0, 1, (40, 3))
c_ftb, T = np.zeros(3), 1.0
used = 0
for a, c in zip(alphas, colors):
    c_ftb += T * a * c; T *= 1 - a; used += 1
    if T < 1e-4: break
c_btf = np.zeros(3)
for a, c in zip(alphas[::-1], colors[::-1]): c_btf = a * c + (1 - a) * c_btf
print("front-to-back stopped after %d of 40 splats; difference from full back-to-front %.1e" % (used, np.abs(c_ftb - c_btf).max()))
```

**Projection and its limits.** In camera coordinates $(x,y,z)$ with positive depth, a pinhole camera with focal length $f$ pixels (and principal point taken as zero) maps a point to $(fx/z,fy/z)$. Moving the point by a small displacement $\Delta$ in 3D moves its pixel position by approximately $J\Delta$. Each row of $J$ is the vector of partial derivatives of the corresponding output coordinate:

```math
J=\begin{bmatrix}f/z&0&-fx/z^2\\0&f/z&-fy/z^2\end{bmatrix}.
```

The covariance $\Sigma=\mathbb E[\Delta\Delta^\top]$ measures the size and direction of a Gaussian around its mean. Apply the same linear map $J$ to both factors of its displacement covariance. The image covariance is approximately $\mathbb E[(J\Delta)(J\Delta)^\top]=J\Sigma J^\top$. This is an ellipse in the image. It is a first-order estimate, so the approximation worsens for a large Gaussian close to the camera, where $1/z$ changes markedly across the points being projected. The laboratory below compares the linear estimate with 200,000 projected samples, first for a small distant Gaussian and then for a large nearby one. Large errors in the close case are one reason to split large Gaussians or evaluate contributions along camera rays.

**Differentiable rasterisation and adaptive density control.** Training needs gradients of the rendered image with respect to every Gaussian's parameters. Each pixel's colour is the front-to-back composite $C=\sum_ic_i\alpha_iT_i$ with $\alpha_i=o_i\exp(-\frac12d_i^\top\Sigma_i'^{-1}d_i)$ for the offset $d_i$ from the projected centre, so $\partial C/\partial c_i=\alpha_i T_i$. For the opacity derivative, let $B_i$ be the composite of all layers behind $i$, including the background, computed as if the ray started just behind splat $i$. The colour contribution at or behind $i$ is $T_i[\alpha_i c_i+(1-\alpha_i)B_i]$. The terms in front do not depend on $\alpha_i$, so $\partial C/\partial\alpha_i=T_i(c_i-B_i)$. A backward traversal accumulates the suffix colour $B_i$. This expression stays finite for an opaque splat, where rewriting the suffix via a quotient by $1-\alpha_i$ would be singular. The laboratory implements a small 2D splat renderer in PyTorch with covariances built from rotation and scale, $\Sigma=RSS^\top R^\top$ as in 3D, and checks the autograd gradient with respect to one splat's position against a finite difference: $2.008373\times10^{-4}$ against $2.008376\times10^{-4}$. **Adaptive density control** adds Gaussians where the reconstruction is poor: every few hundred iterations, Gaussians whose view-space positional gradient, averaged over views, exceeds a threshold are *cloned* if small (under-reconstructed detail) or *split* into smaller ones if large (one Gaussian covering too much), and nearly transparent ones are pruned. In the laboratory, 24 splats fitted for 300 steps reach 18.2 dB PSNR on a test pattern; cloning the 24 splats with the largest position gradients and training 300 more steps reaches 23.4 dB, close to the 23.8 dB of 48 randomly initialised splats trained for 600 steps, so densification guided by gradients recovers most of the benefit of the larger model without knowing in advance where it is needed. Two later variants matter for interviews. **2D Gaussian splatting** (Huang et al., SIGGRAPH 2024) uses flat elliptical disks with well-defined normals and ray–disk intersection, which gives accurate surfaces and meshes where 3D Gaussians give fuzzy geometry. **Anti-aliasing**: Mip-Splatting bounds each Gaussian's frequency content by the sampling rate of the training views with a 3D smoothing filter and replaces the fixed 2D dilation with a 2D mip filter, which removes the artefacts that appear when zooming out or in beyond the training scales.

```python
re_ = np.random.default_rng(1575); fpx = 500.0
def ewa_vs_mc(mu, Sigma, n=200000):
    x, y, z = mu
    J = np.array([[fpx / z, 0, -fpx * x / z ** 2], [0, fpx / z, -fpx * y / z ** 2]])
    S2 = J @ Sigma @ J.T
    P = re_.multivariate_normal(mu, Sigma, n); P = P[P[:, 2] > 0.05]
    uv = fpx * P[:, :2] / P[:, 2:]
    Smc = np.cov(uv.T)
    return np.linalg.norm(S2 - Smc) / np.linalg.norm(Smc), np.abs(uv.mean(0) - fpx * mu[:2] / mu[2]).max()
for name, mu, s in (("small, far (sd 2 cm at 3 m)", np.array([0.3, 0.1, 3.0]), 0.02), ("large, near (sd 30 cm at 1 m)", np.array([0.3, 0.1, 1.0]), 0.3)):
    rel, mshift = ewa_vs_mc(mu, np.diag([s, s, s]) ** 2)
    print("%-30s EWA covariance relative error %.3f, mean shift %.2f px" % (name, rel, mshift))
```

```python
def splat_lab():
    torch.manual_seed(1576); H = W = 32
    ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float64), torch.arange(W, dtype=torch.float64), indexing='ij')
    pix = torch.stack([xs, ys], -1).reshape(-1, 2)
    target = ((torch.sin(xs / 3) * torch.cos(ys / 5) > 0.2).double() * 0.8 + 0.1).reshape(-1)
    def render(mu, log_s, theta, logit_o, col):
        c, s = torch.cos(theta), torch.sin(theta)
        R = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)
        S = torch.diag_embed(torch.exp(log_s))
        Sig = R @ S @ S @ R.transpose(-1, -2)                                   # covariance from rotation and scale
        d = pix[:, None, :] - mu[None]
        m = torch.einsum('pni,nij,pnj->pn', d, torch.linalg.inv(Sig), d)
        a = torch.sigmoid(logit_o)[None] * torch.exp(-0.5 * m)                 # alpha of each splat at each pixel
        # composite in a fixed order (splats are at equal depth here): C = sum c_i a_i prod_{j<i} (1 - a_j)
        T = torch.cumprod(torch.cat([torch.ones(len(pix), 1, dtype=a.dtype), 1 - a[:, :-1]], 1), 1)
        return (T * a * col[None]).sum(1)
    def init(n):
        g = torch.Generator().manual_seed(1577)
        return [torch.rand(n, 2, generator=g, dtype=torch.float64) * 32, torch.full((n, 2), 1.2, dtype=torch.float64),
                torch.rand(n, generator=g, dtype=torch.float64) * 3, torch.zeros(n, dtype=torch.float64), torch.full((n,), 0.5, dtype=torch.float64)]
    params = [p.requires_grad_() for p in init(6)]
    loss = ((render(*params) - target) ** 2).mean(); loss.backward()
    k, j = 0, 3; eps = 1e-6
    with torch.no_grad():
        p2 = [p.clone() for p in params]; p2[k][j, 0] += eps
        fd = (((render(*p2) - target) ** 2).mean() - loss) / eps
    print("splat renderer: d loss / d mu_x autograd %.6e, finite difference %.6e" % (params[k].grad[j, 0], fd))
    def train(params, iters):
        opt = torch.optim.Adam(params, 0.05)
        for _ in range(iters):
            opt.zero_grad(); l = ((render(*params) - target) ** 2).mean(); l.backward(); opt.step()
        return l.item()
    def psnr(mse): return 10 * math.log10(1 / mse)
    params = [p.detach().requires_grad_() for p in init(24)]
    l1 = train(params, 300)
    # densify: clone the splats with the largest accumulated position gradients, offset slightly
    opt_l = ((render(*params) - target) ** 2).mean(); grads = torch.autograd.grad(opt_l, params[0])[0].norm(dim=1)
    top = grads.argsort(descending=True)[:24]
    new = [torch.cat([p.detach(), p.detach()[top] + (torch.randn_like(p.detach()[top]) * 0.5 if i == 0 else 0)]) for i, p in enumerate(params)]
    new = [p.requires_grad_() for p in new]
    l2 = train(new, 300)
    base = [p.detach().requires_grad_() for p in init(48)]
    l3 = train(base, 600)
    print("24 splats, 300 steps: PSNR %.1f dB; densified to 48 by cloning high-gradient splats, +300 steps: %.1f dB; 48 random splats, 600 steps: %.1f dB"
          % (psnr(l1), psnr(l2), psnr(l3)))
splat_lab()
```

### Check an opaque layer and an anisotropic Gaussian

A rendering test has two parts. First, put an opaque red splat in front of an opaque blue one with a black background. Repeat with both splats transparent. Then project a point cloud with Gaussian mean $(1,0,2)$ metres and diagonal covariance $(0.04,0.01,0.09)$ $\text{m}^2$ through a focal length of 100 pixels. Find its first-order image variances.

**Worked answer.** The red splat consumes the full transmittance, so the rear contributes nothing and the pixel is red. With both opacities zero, the background remains fully visible. At the Gaussian's mean, the first row of $J$ is $(50,0,-25)$ pixels per metre and the second row is $(0,50,0)$. Depth affects the horizontal projection because the centre is off-axis. The horizontal variance is $50^2(0.04)+25^2(0.09)=156.25$ $\text{px}^2$ and the vertical variance is $50^2(0.01)=25$ $\text{px}^2$. The covariance is zero here, since the nonzero columns of the two Jacobian rows do not overlap and the input axes are independent. Compare those numbers directly before comparing images. A render can look plausible while the projected ellipse hides a camera convention or derivative error.

```python
def composite_pixel(opacities, colours, background):
    colour = np.zeros_like(background)
    transmittance = 1.0
    for opacity, layer_colour in zip(opacities, colours):
        colour += transmittance * opacity * layer_colour
        transmittance *= 1 - opacity
    return colour + transmittance * background

rgb = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
black = np.zeros(3)
np.testing.assert_equal(composite_pixel([1, 1], rgb, black), rgb[0])
np.testing.assert_equal(composite_pixel([0, 0], rgb, black), black)
projection_jacobian = np.array([[50.0, 0.0, -25.0], [0.0, 50.0, 0.0]])
projected_covariance = projection_jacobian @ np.diag([0.04, 0.01, 0.09]) @ projection_jacobian.T
np.testing.assert_allclose(projected_covariance, np.diag([156.25, 25.0]))

def projected_centre(yaw):
    # Camera-to-world yaw about +y; world points use the inverse rotation.
    x = math.cos(yaw) - 2 * math.sin(yaw)
    z = math.sin(yaw) + 2 * math.cos(yaw)
    return 100 * x / z

step = 1e-5
numerical = (projected_centre(step) - projected_centre(-step)) / (2 * step)
analytic = projection_jacobian[0] @ np.array([-2.0, 0.0, 1.0])
assert math.isclose(numerical, analytic, rel_tol=1e-9)
```

## World models: generating scenes that persist and respond

A **world model** in the generative sense predicts future observations of a scene given past observations and actions. Interactive video models trained on games learned to simulate them frame by frame from actions (GameNGen, Valevski et al., 2025, simulated a classic first-person game; Genie, Bruce et al., 2024, learned latent actions from unlabelled videos), and large video models conditioned on camera motion behave as explorable scene generators. Three properties separate a world model from a video generator. **Persistence**: when the camera returns to a place, it should look the same, which requires memory of what was generated (explicit 3D representations, retrieval of past frames, or long context). **Spatial consistency**: geometry should obey multi-view constraints, measurable with the epipolar and reconstruction metrics above. **Physical plausibility**: objects should fall, collide and deform according to physics; video models often violate conservation and contact, and evaluation suites probe these with targeted scenarios. Approaches to physical grounding include training on simulation data, coupling generation with explicit 3D representations that can be simulated (for example, physics simulation applied to Gaussians, as in PhysGaussian; Xie et al., 2024), and using physics-based losses or simulators as verifiers. Chapter 152 discusses world models learned for control; generative world models are increasingly used as simulators for training and evaluating embodied agents, which raises the question of whether policies trained in them transfer.

**Latent action models.** Most video has no action labels. Genie (Bruce et al., 2024) learned controllable environments from unlabelled gameplay video by inferring *latent actions*: an encoder sees frames $x_t$ and $x_{t+1}$ and outputs a code from a very small discrete codebook (eight codes), and a dynamics model must predict $x_{t+1}$ from $x_t$ and the code. The bottleneck forces the code to carry the information about $x_{t+1}$ that $x_t$ does not contain, which in a game is mostly the player's input. Whether the codes become *consistent* actions, the same code meaning "move left" everywhere, is not guaranteed by this objective, and the laboratory shows why. On an 8 by 8 toroidal grid with five true actions and eight codes, a model whose decoder is an unconstrained network of state and code reconstructs transitions well (cross-entropy 0.36, against 1.61 for a model that knows nothing about the action) but its codes are inconsistent: a code's most frequent action accounts for only 24.7 percent of its uses, and applying an action's most frequent code to new states reproduces that action only 13 to 19 percent of the time; adding a code-usage bonus does not help (24.0 percent). The code means different things in different states, which a state-dependent decoder can decode perfectly well. Restricting the decoder so that a code can only select a state-independent displacement makes consistent codes the only useful ones, but without a usage bonus the encoder collapses onto two codes and learns only two moves; with both the restriction and the usage bonus, every code is pure (purity 1.000) and each action's code reproduces it on new states every time, with reconstruction loss 0.03. Real latent-action models rely on analogous inductive biases (convolutional or spatially local dynamics, small codebooks, codebook-usage terms) and are evaluated by exactly this test: whether fixing a code produces the same kind of change everywhere.

**Action-conditioned generation and memory.** Given actions, labelled or latent, a world model generates the next frames autoregressively, with a context window of past frames and actions; GameNGen (Valevski et al., 2025) trained a diffusion model on frames and actions from reinforcement-learning agents playing a first-person game and ran it in real time, using noise augmentation of the context frames to limit drift, the mechanism quantified above. Persistence beyond the context window needs memory: retrieval of past frames by camera pose (generate the view at a revisited place conditioned on the frames previously generated there), an explicit 3D representation updated as the world is generated, or very long context with compression. Genie 3 (DeepMind, August 2025) was described as generating interactive environments at 720p and 24 frames per second with consistency over several minutes, available as a research preview; its architecture has not been published in detail, so these figures are the developer's (reported in news coverage of its announcement).

**Evaluating world models as simulators.** For use in training or evaluating agents, the question is not how realistic a world model's videos look but whether decisions made in it transfer. Closed-loop evaluation runs policies in the world model and in the real environment or a trusted simulator, then compares their success rates and rankings. Hold the initial observation fixed and try two action sequences that should lead to different outcomes. Check whether the imagined and reference outcomes separate in the same direction. Repeat at several horizons, including a return to a previously seen position. Open-loop frame metrics such as FVD can describe visual fidelity on recorded trajectories. This paired test measures whether the model preserves the consequences of changing an action. Failure modes specific to simulators are exploitable errors (a policy finds actions for which the model hallucinates success), compounding drift over long horizons, and missing rare events that matter for safety. V-JEPA 2-AC (Chapter 153) takes the alternative of predicting in representation space rather than pixels, which avoids generating detail irrelevant to control.

```python
def lam(structured, reg, K=8, steps=2000, seed=1578):
    torch.manual_seed(seed); rh = np.random.default_rng(seed); G = 8
    moves = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])          # stay, up, down, left, right on a torus
    def img(p): return torch.nn.functional.one_hot(torch.tensor(p[:, 0] * G + p[:, 1]), G * G).float()
    def batch(n):
        pos = rh.integers(0, G, (n, 2)); act = rh.integers(0, 5, n); nxt = (pos + moves[act]) % G
        return img(pos), img(nxt), act
    enc = torch.nn.Sequential(torch.nn.Linear(2 * G * G, 128), torch.nn.ReLU(), torch.nn.Linear(128, K))
    if structured:      # the code selects a displacement kernel, so its effect cannot depend on the state
        kern = torch.nn.Linear(K, 9, bias=False)
        def decode(x, z):
            k = torch.softmax(kern(z), 1).view(-1, 1, 3, 3)
            xi = torch.nn.functional.pad(x.view(1, -1, G, G), (1, 1, 1, 1), mode='circular')
            return torch.log(torch.nn.functional.conv2d(xi, k.flip(-1, -2), groups=x.shape[0]).view(-1, G * G) + 1e-6)
        params = list(enc.parameters()) + list(kern.parameters())
    else:               # an unconstrained decoder sees the state and the code
        dec = torch.nn.Sequential(torch.nn.Linear(G * G + K, 256), torch.nn.ReLU(), torch.nn.Linear(256, G * G))
        def decode(x, z): return dec(torch.cat([x, z], 1))
        params = list(enc.parameters()) + list(dec.parameters())
    opt = torch.optim.Adam(params, 3e-3)
    for step in range(steps):
        x, xn, _ = batch(256)
        logits = enc(torch.cat([x, xn], 1))
        z = torch.nn.functional.gumbel_softmax(logits, tau=1.0, hard=True)   # a discrete latent action
        usage = torch.softmax(logits, 1).mean(0)                            # batch-level code usage
        recon = torch.nn.functional.cross_entropy(decode(x, z), xn.argmax(1))
        loss = recon + reg * (usage * torch.log(usage + 1e-9)).sum()       # reg > 0 rewards using many codes
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        x, xn, act = batch(5000); code = enc(torch.cat([x, xn], 1)).argmax(1).numpy()
        M = np.zeros((5, K))
        for a_, c_ in zip(act, code): M[a_, c_] += 1
        purity = M.max(0).sum() / M.sum()
        x2, _, _ = batch(2000); pos2 = x2.argmax(1).numpy(); ok = []
        for a_ in range(5):            # apply each action's most frequent code to new states: does the model move that way?
            c_ = int(M[a_].argmax()); zc = torch.nn.functional.one_hot(torch.full((2000,), c_), K).float()
            pred = decode(x2, zc).argmax(1).numpy()
            want = (np.c_[pos2 // G, pos2 % G] + moves[a_]) % G; ok.append((pred == want[:, 0] * G + want[:, 1]).mean())
    return purity, recon.item(), np.array(ok)
for structured, reg in ((False, 0.0), (False, 0.5), (True, 0.0), (True, 0.5)):
    p, r, ok = lam(structured, reg)
    print("decoder %-13s usage bonus %.1f: reconstruction loss %.2f, code purity %.3f, controllability per action %s"
          % ("state-free" if structured else "unconstrained", reg, r, p, np.round(ok, 2)))
```

## Real-time photorealistic view synthesis for telepresence

Telepresence systems such as Google's Project Starline, now Google Beam, capture a person with several cameras and display them on a light-field display that shows each of the viewer's eyes the correct view, in real time. The research problem is view synthesis from a few, sparse camera inputs, at display rate, with latency low enough for natural conversation, from data compressed enough to send over ordinary networks. Classical pipelines estimate depth from stereo pairs, fuse a coloured mesh or volume, and render; learned approaches predict depth, blend input views with learned weights, or predict a compact 3D representation (for example Gaussians or feature volumes) per frame, then render novel views. The constraints shape the research: inference must fit within a few milliseconds per frame on available hardware; fewer cameras reduce hardware complexity but make occlusions and fine structures (hair, glasses, hands) harder; transmitted representations must be small; artefacts on faces are far more objectionable than elsewhere, so evaluation weights faces and uses human studies; and robustness to lighting, motion and unusual appearance is essential. The engineering methods of Chapter 156 (latency budgets, synchronised capture, GPU pipelines) apply directly.

**Concrete constraints.** A telepresence call keeps total latency from capture to display near 100–150 ms for natural conversation, of which network transit takes a share that the system does not control, so capture, reconstruction, encoding, decoding and rendering together get a few tens of milliseconds, and rendering for a tracked viewer must run at the display rate. Bandwidth decides the representation. The laboratory's arithmetic: three RGB-D streams at 1280 by 720 and 30 frames per second, coded at about 0.1 bit per pixel, need about 66 Mb/s; sending instead a per-frame set of 100,000 Gaussians with 14 attributes at 8 bits each, uncompressed, needs 336 Mb/s, so a Gaussian representation is attractive only with strong compression (quantisation, entropy coding, and sending only changes between frames) or with far fewer primitives. The choice between sending images (and synthesising views at the receiver) and sending a 3D representation (and rendering it) trades sender compute, bandwidth and receiver compute, and is decided by measurements against these budgets.

## Training at scale

Data are the main lever. Video generation trains on hundreds of millions of clips filtered for quality (aesthetics, motion, absence of watermarks and text), deduplicated, cut at scene boundaries, and captioned in detail by vision-language models (recaptioning, Chapter 158); camera-controlled and 3D-aware models need camera poses, estimated by structure from motion or learned estimators on datasets such as RealEstate10K and DL3DV, with failures filtered. Training proceeds from images to short low-resolution videos to longer and higher-resolution ones, because short, small inputs are cheaper and teach appearance first. Infrastructure combines fully sharded data parallelism with sequence parallelism for long token sequences (Chapters 41–42), and data loading of decoded video is a frequent bottleneck. Evaluation during training uses fixed prompt sets, automatic metrics with fixed sample sizes, and regular human review. **Test-time optimisation**, refining a generated asset per input (for example optimising Gaussians against generated views, or a few steps of guidance-based correction), trades latency for quality and is common in 3D pipelines.

**What training costs, approximately.** A worked estimate with stated assumptions shows where the cost goes. Take a DiT with 10 billion parameters, clips of 46,800 tokens (five seconds at 480p), and 100 million training clips. The weight FLOPs are about $6PN$ per clip ($2PN$ forward and $4PN$ backward), $2.8\times10^{23}$ in total, and full attention adds about $3\times4N^2dL$ per clip with width $d=3{,}072$ and $L=40$ layers, $3.2\times10^{23}$, for $6.0\times10^{23}$ FLOPs: at a sustained 400 TFLOP/s per GPU, about 419 thousand GPU-hours, before data loading, failed runs and ablations. Attention is half of it at this length and dominates for longer or higher-resolution clips. Progressive training is the main lever: if 70 percent of the clips are trained at half resolution (a quarter of the tokens), the cost falls to 0.40 of the all-full-resolution cost, because both terms shrink and attention shrinks quadratically. The assumptions (model size, data size, utilisation) vary widely between systems; the structure of the estimate does not.

```python
P_params, n_tok, d_model, n_layers = 10e9, 46_800, 3072, 40
dense = 6 * P_params * n_tok; attn = 3 * 4 * n_tok ** 2 * d_model * n_layers                  # forward + backward, per 5 s 480p clip
clips = 1e8
print("training on 1e8 clips of 46,800 tokens: weights %.1e + attention %.1e FLOPs = %.1e; at 400 TFLOP/s sustained %.0f thousand GPU-hours"
      % (dense * clips, attn * clips, (dense + attn) * clips, (dense + attn) * clips / 4e14 / 3600 / 1e3))
for frac_low in (0.0, 0.7):
    low = 46_800 // 4                                                        # quarter the tokens at half resolution
    cost = (1 - frac_low) * (6 * P_params * n_tok + 12 * n_tok ** 2 * d_model * n_layers) + frac_low * (6 * P_params * low + 12 * low ** 2 * d_model * n_layers)
    print("  with %.0f%% of clips at half resolution: %.2f of the full-resolution cost" % (100 * frac_low, cost / (6 * P_params * n_tok + 12 * n_tok ** 2 * d_model * n_layers)))
T_lat, HW = 30, 46_800 // 30
for win_t in (30, 8, 4):
    pairs = T_lat * HW * min(win_t, T_lat) * HW
    print("temporal window of %2d latent frames: attention pairs %.2e (%.2f of full)" % (win_t, pairs, pairs / (T_lat * HW) ** 2))
rgbd = 3 * 1280 * 720 * 30 * 0.1 * 8 / 1e6                                # three RGB-D streams, ~0.1 bit/px after video coding
gauss = 100_000 * 14 * 1 * 30 * 8 / 1e6                                     # 100k Gaussians x 14 attributes x 8 bits, 30 fps, uncompressed
print("telepresence bandwidth: 3 coded RGB-D streams about %.0f Mb/s; 100k Gaussians per frame at 8 bits/attribute uncompressed %.0f Mb/s"
      % (rgbd, gauss))
```

## Worked design: image-to-3D scene generation

**Goal.** From one photo of a room, produce an explorable, metrically plausible 3D scene that can be viewed in real time.

**Pipeline.** Estimate depth, cameras and intrinsics from the image with a feed-forward geometry model; generate novel views along camera paths with a camera-conditioned multi-view or video diffusion model (Plücker conditioning), conditioning on the input image and rendered partial geometry to keep consistency; check consistency with epipolar and reprojection errors and regenerate inconsistent views; reconstruct Gaussians with a feed-forward model followed by short test-time optimisation; and compress the Gaussians for streaming.

**Evaluation.** Held-out real multi-view captures of rooms: render the reconstruction at the real views and report PSNR, SSIM and LPIPS; geometric accuracy against measured depth; consistency metrics; human preference studies for plausibility; and runtime. Failure analysis by scene type (clutter, reflections, large open spaces).

**Risks.** Hallucinated geometry behind occluders that looks plausible but is wrong (acceptable for entertainment, not for robotics or measurement); scale errors; and drift along long camera paths. Communicate these limits with the product's use.

## Interview questions with model answers

**"Why do video diffusion models use latent spaces and transformers?"** Pixels are too many; a video VAE compresses space and time by large factors. Transformers with full spatiotemporal attention capture long-range motion and scale predictably with compute; their cost grows with the square of the token count, which drives the design of compression, patching and parallelism.

**"What does SDS optimise, and what are its failure modes?"** It moves renders toward high density under the diffusion model, ascending a smoothed log-density, so it is mode-seeking: over-saturation, over-smoothing, low diversity and multi-face artefacts, worsened by the large guidance it needs. Variational score distillation and multi-view generation followed by reconstruction mitigate these.

**"How do you condition a diffusion model on camera pose?"** Encode each pixel's ray as a Plücker embedding (direction and moment) concatenated as channels or added to tokens, which gives a dense, smooth and translation-consistent description; alternatives are relative pose embeddings or epipolar attention.

**"How do you measure multi-view consistency of generated images?"** Match features across views, compute epipolar or reprojection errors with known or estimated cameras, and reconstruct 3D and measure how well renders reproduce held-out views; consistent views reconstruct sharply.

**"Why is FVD hard to compare across papers?"** It depends on the feature extractor, the number of samples (finite-sample bias), the resolution and frame sampling, and preprocessing; numbers are comparable only under identical protocols.

**"What limits Gaussian splatting at city scale?"** Memory for tens of millions of Gaussians plus gradients and optimiser state, training time, and rendering of distant regions; partitioning, level of detail, pruning and compression address them.

## Hard interview questions with worked answers

**Q1 (consistency). "Your multi-view diffusion model produces sharp individual views, but reconstructions are blurry. Diagnose and fix."** The views are individually plausible but mutually inconsistent, so reconstruction averages them. Measure epipolar errors to confirm; strengthen cross-view attention or train with more views jointly; condition on cameras more precisely (Plücker rays, correct intrinsics); add reconstruction-based losses or a consistency verifier that rejects inconsistent sets; and reduce guidance, which increases mode-seeking differences between views.

**Q2 (compute). "You must double the length of generated videos with the same training budget. Options?"** Higher temporal compression in the VAE (at a quality cost); windowed or sparse attention for distant frames; autoregressive chunked generation with overlapping context or diffusion forcing; train mostly on short clips with brief long-clip fine-tuning; and sequence parallelism to fit memory. Evaluate temporal consistency, not only per-frame quality.

**Q3 (physics). "Generated videos show objects passing through each other. How would you improve and evaluate physical plausibility?"** Evaluate with targeted prompts and scenario suites (collisions, falling, containment) scored by humans or physics-aware detectors; add training data with clear physical interactions (including simulation renders); condition on or co-generate depth and 3D structure; and use reinforcement or preference fine-tuning with physics-aware rewards, checking that diversity and visual quality do not collapse.

**Q4 (telepresence). "Reduce the number of cameras in a telepresence capture rig from six to two without losing quality on hands and hair."** Use learned priors: a feed-forward model trained on many people that predicts a 3D representation from two views, with temporal fusion of past frames to fill occlusions; a person-specific prior from an enrolment capture; and an evaluation focused on faces, hands and hair with human studies and latency measured end to end. Quantify the failure cases (hands crossing, fast motion) and fall back gracefully.

**Q5 (evaluation). "A paper claims better 3D generation by CLIP score. What else do you need?"** Geometric quality (multi-view consistency, normal and depth plausibility), reconstruction fidelity on held-out views, diversity across seeds, human preference with confidence intervals, runtime, and failure rates; CLIP score measures text–image alignment of renders and can be gamed by over-saturated textures.

**Q6 (resolution shift). "We fine-tuned our 256-pixel flow model to 1024 pixels with the same timestep distribution, and samples have good textures but incoherent global layout. Why?"** At a fixed $t$, a 16-times larger image retains about four times less relative uncertainty about its low-frequency content (the shift derivation: $`\sigma\propto t/((1-t)\sqrt n)`$), so the noisy inputs at the times where layout is decided are much easier than at 256 pixels, and the model spends little training on genuinely uncertain layout. Shift the timestep distribution (and the sampling schedule) towards higher noise by the factor for $\alpha=16$, which maps $t=0.5$ to 0.8, and tune it on validation samples; check that the latents' scale was not also changed, which would shift the schedule again.

**Q7 (guidance). "At guidance 7 our videos are vivid but oversaturated and motion is exaggerated; at 3 they follow prompts poorly. Options?"** Guidance extrapolates beyond the conditional distribution (the laboratory's cluster centre moves from 2.0 to 6.0 at $w=7$). Apply guidance only on an interval of intermediate noise levels; rescale the guided prediction's norm to the conditional prediction's or project out its parallel component (APG); use separate, smaller scales for secondary conditions; improve the conditional model itself (better captions, more data) so that less guidance is needed; and if inference cost matters, distil the chosen guidance into the model. Evaluate with prompt adherence and diversity metrics together, since each fix trades one for the other.

**Q8 (long video). "Our autoregressive video model is good for 10 seconds and then colours drift and objects melt. Explain and fix."** Exposure bias: trained on clean ground-truth context, at inference it conditions on its own outputs, whose errors it never saw, and with a context map close to the identity errors accumulate like a random walk (the laboratory's error grows from 0.40 to 4.06 over 100 steps). Train with noisy context (noise augmentation or diffusion forcing's per-frame noise levels), or roll the model out during training as Self Forcing does; add a memory of earlier frames for persistence; and re-anchor periodically on a keyframe. Measure drift by metrics computed on frames late in the video, not averages over the clip.

**Q9 (Gaussian splatting). "Our splatting reconstructions are sharp from training views but show floaters and blur from new views close to the scene. What is happening?"** Floaters are Gaussians placed in free space to explain view-dependent effects or noise in a few training views; near the camera, large Gaussians also violate the first-order EWA projection (the laboratory's 30 cm Gaussian at 1 m is off by 45 percent in covariance and 20 pixels in centre). Regularise with depth or normal priors, use opacity resets and pruning, cap Gaussian size relative to distance, densify by splitting large Gaussians, add training views of the region, and render with anti-aliasing filters when the viewing scale differs from training.

**Q10 (latent actions). "Our latent action model reconstructs next frames well, but a fixed code moves the character left in some rooms and right in others. Why, and what would you change?"** The reconstruction objective only requires the code to carry the missing information about the next frame; a decoder that sees the state can interpret the same code differently in different states, so inconsistent codes are as good as consistent ones (the laboratory's unconstrained decoder reconstructs well with 25 percent code purity). Make consistency the only good solution: restrict the dynamics so a code's effect is local and state-independent where possible (convolutional, translation-equivariant dynamics), keep the codebook small, add a codebook-usage term against collapse, and test controllability directly by applying fixed codes in held-out states.

**Q11 (meshes). "Meshes extracted from our 3D generator look faceted and lose thin parts. Where in the pipeline is the problem?"** Check the extraction before the model: marching cubes at a coarse grid places exact vertices but flat facets (the laboratory's sphere at $16^3$ loses 0.8 percent of its area) and cannot represent features thinner than a cell or sharp edges inside one. Raise the grid resolution where the surface is (adaptive or sparse grids), use an extraction that optimises vertex positions (dual contouring, FlexiCubes), and check whether the generator's implicit function itself is smooth there; if thin parts are missing at high resolution too, the latent representation lacks them and the fix is in the model or its training data.

**Q12 (world model as simulator). "You propose to evaluate warehouse-robot policies in a learned world model instead of on the floor. How do you validate that?"** Run a set of policies of varying quality both in the world model and in reality (or a trusted simulator) and measure the correlation of success rates and of rankings; check calibration over horizons, since drift grows with time; probe for exploitable errors by optimising a policy against the model and testing it for real; cover rare, safety-relevant events explicitly; and accept the model only for the decisions where its rankings agree with reality, revalidating when the environment or the model changes.

## Exercises

**Exercise 157.1.** A video VAE compresses time by 4 and space by 8 with a causal first frame, and the DiT uses 1 by 2 by 2 patches. How many tokens does a 4-second 512 by 512 video at 16 fps produce?

*Solution.* 64 frames give $1+63/4\to1+15=16$ latent frames; each latent frame is 64 by 64, patched to 32 by 32 = 1,024 tokens; total 16,384 tokens.

**Exercise 157.2.** Under Gaussian corruption, derive the score written in terms of an exact denoiser's predicted noise. Then explain which expectation removes the sampled noise from the score distillation gradient.

*Solution.* Let clean data be $X$, let independent Gaussian noise be $E$, and let $Y=\alpha_t X+\sigma_t E$ for a fixed time with $\sigma_t>0$. For fixed $X=x$, the log-density of $Y$ has gradient $-(y-\alpha_t x)/\sigma_t^2$ at $y$. Differentiate the marginal density under the integral over $x$ and divide by the marginal density. The result is the conditional expectation of that gradient given $Y=y$. This equals $-\mathbb E[E\mid Y=y]/\sigma_t$. An exact denoiser predicts $\hat\epsilon(y)=\mathbb E[E\mid Y=y]$, so it gives the score of the noisy data distribution after multiplication by $-1/\sigma_t$.

In score distillation, first fix a rendered image $x$ and then draw fresh noise $\epsilon$ to form $x_t=\alpha_t x+\sigma_t\epsilon$. The expectation of the *sampled* term $-\epsilon$ over these noise draws is zero. The predicted term contributes the noisy data score averaged over the noisy renders. A gradient step follows that averaged score towards high-density renders. This optimizes a particular 3D scene, so different starts can settle at different modes without reproducing the probabilities of a sampler.

**Exercise 157.3.** Prove that the Plücker moment $m=P\times d$ is the same for every point $P$ on the ray.

*Solution.* $P=C+\lambda d$ gives $P\times d=C\times d+\lambda d\times d=C\times d$.

**Exercise 157.4.** Estimate training memory for 30 million Gaussians with Adam in 32-bit precision.

*Solution.* Parameters $30\times10^6\cdot59\cdot4\approx7.1$ GB; gradients the same; two Adam moments twice that; total about 28 GB before rendering buffers, so a 24 GB GPU cannot hold it without partitioning or compression.

**Exercise 157.5.** Why does front-to-back compositing allow early termination but back-to-front does not?

*Solution.* Front to back, the transmittance of everything behind the current splat is known and only decreases; once it is negligible, remaining splats cannot change the colour. Back to front, the final colour depends on splats yet to be processed in front, so no splat can be skipped.

**Exercise 157.6.** Derive the resolution-dependent timestep shift from the requirement that a constant image's content be equally uncertain at $n$ and $m$ pixels.

*Solution.* With $x_t=(1-t)c+t\epsilon$ per pixel and independent noise, the average of $n$ pixels divided by $1-t$ estimates $c$ with standard deviation $t/((1-t)\sqrt n)$. Equal uncertainty requires $\frac{t_m}{(1-t_m)\sqrt m}=\frac{t_n}{(1-t_n)\sqrt n}$, so $\frac{t_m}{1-t_m}=\sqrt\alpha\frac{t_n}{1-t_n}$ with $\alpha=m/n$, which solves to $t_m=\sqrt\alpha t_n/(1+(\sqrt\alpha-1)t_n)$.

**Exercise 157.7.** Show that adaLN-Zero makes each DiT block the identity at initialisation, and explain why that helps training.

*Solution.* Each sub-layer computes $h+g\odot F(\cdot)$ with the gate $g$ produced by a linear layer initialised to zero, so $g=0$ and the output is $h$. The whole network is then the identity on its token embeddings (followed by the output layer), so early gradients reach every block without passing through randomly initialised transformations, and blocks learn residual corrections; the gate's weights receive gradient $F(\cdot)$ times the upstream gradient, which is non-zero.

**Exercise 157.8.** For the confidence-weighted loss $C\ell-\alpha\log C$, find the optimal confidence and the loss at the optimum, and explain what happens if $\alpha$ is too small.

*Solution.* The derivative $\ell-\alpha/C$ vanishes at $C=\alpha/\ell$; the loss there is $\alpha-\alpha\log(\alpha/\ell)=\alpha(1+\log\ell-\log\alpha)$, which grows only logarithmically with the error, so hard pixels are downweighted. If $\alpha$ is small, the network can lower its loss by reporting low confidence almost everywhere and the regression term loses its weight, so $\alpha$ sets how much the model must try on difficult pixels.

**Exercise 157.9.** Derive $\partial C/\partial\alpha_i$ for front-to-back compositing and explain the sign of each term.

*Solution.* $C=\sum_jc_j\alpha_jT_j$ with $T_j=\prod_{k< j}(1-\alpha_k)$. Let $B_i$ be the suffix composite computed from just behind splat $i$, using unit incoming transmittance and the actual background. The terms at and behind $i$ contribute $T_i[\alpha_i c_i+(1-\alpha_i)B_i]$. Their derivative is $T_i(c_i-B_i)$, which scales the difference between the splat's own colour and the colour it obscures. This also covers $\alpha_i=1$.

**Exercise 157.10.** Two conditions $c_1$ (text) and $c_2$ (reference image) are to be guided with separate scales. Write the guided prediction and state what the training procedure must provide.

*Solution.* $\hat v=v_\varnothing+w_1(v_{c_1}-v_\varnothing)+w_2(v_{c_1,c_2}-v_{c_1})$, which corresponds to sampling approximately from $p(x)p(c_1\mid x)^{w_1}p(c_2\mid x,c_1)^{w_2}$. The model must be able to evaluate $v_\varnothing$, $v_{c_1}$ and $v_{c_1,c_2}$, so training must drop $c_2$ alone and both conditions together with some probability; inference needs three forward passes per step unless distilled.

**Exercise 157.11.** A video DiT processes 30 latent frames of 1,560 tokens each. What fraction of full-attention pairs does a temporal window of $\pm2$ latent frames (5 frames) keep, and what does it lose?

*Solution.* Each token attends to $5\times1{,}560$ tokens instead of $30\times1{,}560$, a fraction $5/30\approx0.17$ (ignoring the edges, where fewer frames are available). It loses direct interaction between distant frames, so consistency over the whole clip must propagate through layers (a window of $\pm2$ frames reaches $\pm2L$ frames after $L$ layers) or be restored by a few global heads or tokens.

## Fundamentals and follow-up

### Multi-view generation

**Fundamentals.** A generator produces two crisp views of one object, but a detail appears on opposite physical sides between views. What property failed?

**Follow-up.** Propose a small evaluation for geometric consistency separate from per-frame visual quality.

### Worked solutions

**Fundamentals.** The generated views disagree about the same object's geometry or appearance under the expected camera motion.

**Follow-up.** Use known camera poses, identifiable landmarks or synthetic ground truth, and a matched set of rendered views. Measure reprojection agreement or correspondence consistency across viewpoints while clearly defining visibility. Report per-frame quality separately so sharp images with inconsistent geometry are distinguishable from blurry but consistent sequences.

## Further reading

William Peebles and Saining Xie, "Scalable diffusion models with transformers" (ICCV 2023); Patrick Esser et al., "Scaling rectified flow transformers for high-resolution image synthesis" (ICML 2024); Andreas Blattmann et al., "Stable video diffusion" (2023); Zhuoyi Yang et al., "CogVideoX" (ICLR 2025); Weijie Kong et al., "HunyuanVideo" (2024); Wan Team, "Wan: open and advanced large-scale video generative models" (2025); Boyuan Chen et al., "Diffusion forcing" (NeurIPS 2024); Thomas Unterthiner et al., "Towards accurate generative models of video" (FVD, 2018); Min Jin Chong and David Forsyth, "Effectively unbiased FID and Inception score and where to find them" (CVPR 2020); Ziqi Huang et al., "VBench" (CVPR 2024); Ben Poole et al., "DreamFusion" (ICLR 2023); Zhengyi Wang et al., "ProlificDreamer" (NeurIPS 2023); Ruoshi Liu et al., "Zero-1-to-3" (ICCV 2023); Yichun Shi et al., "MVDream" (ICLR 2024); Ruiqi Gao et al., "CAT3D" (NeurIPS 2024); Vikram Voleti et al., "SV3D" (ECCV 2024); Hao He et al., "CameraCtrl" (2024); Yicong Hong et al., "LRM" (ICLR 2024); Jiaxiang Tang et al., "LGM" (ECCV 2024); Kai Zhang et al., "GS-LRM" (ECCV 2024); Shuzhe Wang et al., "DUSt3R" (CVPR 2024); Jianyuan Wang et al., "VGGT" (CVPR 2025); Alex Nichol et al., "Point-E" (2022); Heewoo Jun and Alex Nichol, "Shap-E" (2023); Biao Zhang et al., "3DShape2VecSet" (SIGGRAPH 2023); Jianfeng Xiang et al., "Structured 3D latents" (TRELLIS, CVPR 2025); Matt Deitke et al., "Objaverse" (CVPR 2023); Bernhard Kerbl et al., "3D Gaussian splatting for real-time radiance field rendering" (SIGGRAPH 2023); Zehao Yu et al., "Mip-Splatting" (CVPR 2024); Yang Liu et al., "CityGaussian" (ECCV 2024); the CULTURE3D dataset paper (ICCV 2025); Tianyi Xie et al., "PhysGaussian" (CVPR 2024); Jake Bruce et al., "Genie" (ICML 2024); Dani Valevski et al., "Diffusion models are real-time game engines" (ICLR 2025); Jason Lawrence et al., "Project Starline: a high-fidelity telepresence system" (SIGGRAPH Asia 2021); Tinghui Zhou et al., "Stereo magnification" (RealEstate10K, SIGGRAPH 2018); Lu Ling et al., "DL3DV-10K" (CVPR 2024). On autoencoders and training: Jingfeng Yao, Bin Yang and Xinggang Wang, "Reconstruction vs. generation: taming optimization dilemma in latent diffusion models" (VA-VAE, CVPR 2025). On guidance: Tuomas Kynkäänniemi et al., "Applying guidance in a limited interval improves sample and distribution quality in diffusion models" (NeurIPS 2024); Shanchuan Lin et al., "Common diffusion noise schedules and sample steps are flawed" (WACV 2024); Seyedmorteza Sadat et al., "Eliminating oversaturation and artifacts of high guidance scales in diffusion models" (ICLR 2025); Chenlin Meng et al., "On distillation of guided diffusion models" (CVPR 2023). On few-step and causal generation: Tianwei Yin et al., "One-step diffusion with distribution matching distillation" (CVPR 2024), "Improved distribution matching distillation for fast image synthesis" (DMD2, NeurIPS 2024) and "From slow bidirectional to fast autoregressive video diffusion models" (CausVid, arXiv:2412.07772, CVPR 2025); "Self Forcing: bridging the train-test gap in autoregressive video diffusion" (arXiv:2506.08009, 2025; from the abstract); Axel Sauer et al., "Adversarial diffusion distillation" (2023). On control: Lvmin Zhang, Anyi Rao and Maneesh Agrawala, "Adding conditional control to text-to-image diffusion models" (ControlNet, ICCV 2023); Hu Ye et al., "IP-Adapter" (2023). On physics evaluation: Saman Motamed et al., "Do generative video models understand physical principles?" (Physics-IQ, arXiv:2501.09038, 2025). On 3D decoding: William Lorensen and Harvey Cline, "Marching cubes" (SIGGRAPH 1987); Tianchang Shen et al., "Flexible isosurface extraction for gradient-based mesh optimization" (FlexiCubes, SIGGRAPH 2023); Binbin Huang et al., "2D Gaussian splatting for geometrically accurate radiance fields" (SIGGRAPH 2024); Matthias Zwicker et al., "EWA splatting" (IEEE TVCG 2002). On world models: Google DeepMind, "Genie 3: a new frontier for world models" (August 2025 announcement; figures as reported). Chapters 24, 25, 42, 51, 93, 153, 155 and 156 develop related topics.
