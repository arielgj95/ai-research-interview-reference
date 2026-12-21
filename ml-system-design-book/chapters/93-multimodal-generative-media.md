# Multimodal and generative media systems

A user asks for an image and then requests a small edit. The service has to decide whether it can reuse the original image as input, how much work the new request will take, and how to tell whether the edit preserved everything else. A video request raises the same questions across many frames.

Start with what the user wants changed and what should stay consistent. Then count the work the model actually performs and choose an evaluation that can distinguish a successful edit from a plausible-looking result.

## Products and requirements

Generation products differ in latency expectations and volume. **Interactive image generation** returns a few candidate images in seconds and supports iterative refinement; users typically request several variants and pick one. **Image editing** (inpainting, outpainting, background replacement, style changes) operates on user images, which raises privacy and consent questions. **Video generation** produces seconds to minutes of video and takes tens of seconds to minutes per request, served as asynchronous jobs. **Audio and music generation** and **voice synthesis** (Chapter 86) have their own latency classes. **Multimodal understanding** (asking about an image, extracting data from a document, describing a screen for an agent, Chapter 92) behaves like language-model serving with expensive inputs. Requirements always include **safety** (what may be generated, about whom), **provenance** (marking content as AI-generated), and **cost per output**, which determines pricing and free-tier limits.

## The cost and latency of diffusion generation

Diffusion and flow-matching models generate by iteratively transforming noise into an image or video, each step a full forward pass of a large network (a U-Net or, increasingly, a diffusion transformer) over a latent representation. The cost of one image is approximately

```math
C_{\text{image}}\approx S\times g\times C_{\text{step}},
```

with $S$ denoising steps, a factor $g=2$ when **classifier-free guidance** runs the network on both the conditioned and the unconditioned input at each step (doubling cost to sharpen prompt adherence), and $C_{\text{step}}$ the cost of one forward pass. For a diffusion transformer with $P$ parameters over $N$ latent tokens, $C_{\text{step}}\approx2PN$ plus attention: a 2-billion-parameter model on a $1024\times1024$ image encoded by a variational autoencoder into a $128\times128$ latent with $2\times2$ patches has $N=4{,}096$ tokens, so about $1.6\times10^{13}$ floating-point operations per step, and with 30 steps and guidance about $10^{15}$ per image: about 2.5 seconds on an accelerator sustaining $4\times10^{14}$ FLOP/s. Attention cost grows quadratically with $N$, so resolution increases are expensive. **Video** multiplies tokens by the number of latent frames, reaching hundreds of thousands of tokens per clip, and makes attention the dominant cost, which is why video generation is slow and expensive and uses factorized or sparse attention.

The levers are clear from the formula. **Fewer steps**: better samplers (higher-order ODE solvers for flow and diffusion models) reduce steps from hundreds to tens; **distillation** into few-step models (progressive distillation, consistency models, adversarial distillation, rectified-flow straightening) produces models that generate in one to four steps with modest quality loss. **No guidance pass**: guidance distillation trains a model whose single pass imitates the guided output. **Smaller latent or cascaded resolution**: generate at low resolution and upsample with a cheaper super-resolution model. **Efficient kernels and precision**: fused attention, FP8 or INT8 inference, compiled graphs. **Caching**: reusing features across adjacent denoising steps, whose activations change little in some layers, and caching text-encoder outputs for repeated prompts. **Batching** requests of the same resolution and step count on accelerators, with dynamic batching by shape (Chapter 76). The laboratory sizes a fleet under these choices.

Latency for interactive use is improved by **progressive previews** (decoding intermediate latents for a low-quality preview while the final image completes) and by fast distilled models for drafts with the full model for finals. Video generation is served asynchronously with queues, priorities and notifications, since minutes-long jobs cannot hold a connection.

## The per-step cost of a diffusion transformer, attention included

The formula $C_{\text{step}}\approx2PN$ counts the matrix multiplications with the weights. A diffusion transformer also attends over all $N$ latent tokens in every layer, bidirectionally (every token attends to every other, unlike causal decoding), at a cost of $2N^2d$ for the scores and $2N^2d$ for the weighted values in each of $L$ layers of width $d$. Per forward pass,

```math
C_{\text{step}}\approx2PN+4LN^2d,\qquad\frac{4LN^2d}{2PN}=\frac{2LNd}{P}\approx\frac{N}{6d}\ \ \text{when}\ P\approx12Ld^2 .
```

Attention therefore equals the linear layers at $N\approx6d$ tokens and dominates beyond. The token count is set by the autoencoder and the patching: an image of $H\times W$ pixels with spatial compression $s$ and patch size $p$ gives $(H/sp)(W/sp)$ tokens, and a video of $F$ frames with temporal compression $t$ (keeping the first frame, as causal video autoencoders do) multiplies this by $1+(F-1)/t$. For a 2-billion-parameter image model of width 2,048, a $1024\times1024$ image ($s=8$, $p=2$) has 4,096 tokens and attention adds about a third to the linear cost; at $2048\times2048$ it has 16,384 tokens and attention costs more than the linear layers. A five-second 720p clip at 24 frames per second with $4\times8\times8$ compression and $2\times2$ patches has 111,600 tokens, and for a 13-billion-parameter model of width 4,608 attention is about four times the linear cost; doubling the duration doubles $N$ and roughly doubles the attention ratio, so cost grows nearly quadratically with duration. This is why video models use compressed latents, factorized (spatial then temporal) or windowed attention, sparse attention, and sequence parallelism across devices (xDiT and PipeFusion parallelize a single generation across GPUs), and why long videos are generated in segments.

The fleet-sizing laboratory later in this chapter assumes an attention overhead of 15% at 4,096 tokens. The derivation gives about a third for a model of width 2,048 (the exact figure depends on the width and on the text tokens that also enter attention), so that estimate of the peak fleet is low by roughly 16%; the conclusion that distillation cuts it by an order of magnitude is unaffected.

```python
import numpy as np

# Lab 93.A: FLOPs per denoising step of a diffusion transformer, linear layers versus attention.
def r93a_tokens(frames, height, width, t_comp=4, s_comp=8, patch=2):
    lat_frames = 1 if frames == 1 else 1 + (frames - 1)//t_comp      # causal video VAE keeps the first frame
    return lat_frames*(height//s_comp//patch)*(width//s_comp//patch)

def r93a_step_flops(P, L, d, N):
    linear = 2*P*N                    # every parameter used once per token (forward)
    attention = 4*L*N*N*d             # QK^T and AV over N tokens, bidirectional
    return linear, attention

R93A_RATE = 4e14                      # effective FLOP/s of one accelerator
r93a_models = {'2B image DiT (L=40, d=2048)': (2e9, 40, 2048), '13B video DiT (L=48, d=4608)': (1.3e10, 48, 4608)}
r93a_cases = [('image 1024x1024', '2B image DiT (L=40, d=2048)', 1, 1024, 1024),
              ('image 2048x2048', '2B image DiT (L=40, d=2048)', 1, 2048, 2048),
              ('video 5 s 480p 24 fps', '13B video DiT (L=48, d=4608)', 121, 480, 848),
              ('video 5 s 720p 24 fps', '13B video DiT (L=48, d=4608)', 121, 720, 1280),
              ('video 10 s 720p 24 fps', '13B video DiT (L=48, d=4608)', 241, 720, 1280)]
for r93a_name, r93a_model, r93a_f, r93a_h, r93a_w in r93a_cases:
    r93a_P, r93a_L, r93a_d = r93a_models[r93a_model]
    r93a_N = r93a_tokens(r93a_f, r93a_h, r93a_w)
    r93a_lin, r93a_att = r93a_step_flops(r93a_P, r93a_L, r93a_d, r93a_N)
    r93a_job = 50*2*(r93a_lin + r93a_att)                 # 50 steps with classifier-free guidance
    print(f"{r93a_name:23s} N = {r93a_N:7d}: attention/linear {r93a_att/r93a_lin:6.2f} (N/(6d) {r93a_N/(6*r93a_d):6.2f} if P=12Ld^2), "
          f"step {(r93a_lin + r93a_att)/R93A_RATE:7.2f} s, 50 steps with guidance {r93a_job/R93A_RATE/60:6.1f} accelerator-minutes")
```

With these assumed architectures and an effective 400 TFLOP/s per accelerator, a 1024-pixel image takes 0.05 s per step, and a 50-step generation with guidance about 0.1 accelerator-minutes; a five-second 720p clip takes 34.80 s per step and 58 accelerator-minutes; a ten-second clip 201.6 accelerator-minutes, 3.5 times the five-second clip for twice the duration. The ratio column shows how closely $N/(6d)$ tracks the exact ratio when $P\approx12Ld^2$ holds approximately (0.34 against 0.33 for the image model).

## Batching iterative generation

A diffusion request is a fixed number of identical steps, which makes it easier to schedule than language-model decoding: its remaining work is known exactly. Three policies are possible on one accelerator. **No batching** runs one request's $S$ steps at a time. **Request-level batching** waits until $b$ requests are queued (or a timeout passes) and runs their $S$ steps together, so a request may wait for the batch to fill and then for every other member. **Step-level batching**, the analogue of continuous batching, forms the batch anew at every step boundary: a request that arrives joins the running batch at the next step, and leaves when its own steps are done; requests at different steps can share a batch because each carries its own timestep (and, with classifier-free guidance, its conditioned and unconditioned halves), as long as they share the latent shape.

Whether batching helps throughput depends on where the step sits on the roofline. If one step costs $t(b)=t_0+t_1b$ for a batch of $b$, the service rate in requests per second is $b/(S\thinspace t(b))$, which grows with $b$ only to the extent that the fixed part $t_0$ (kernel launches, weight reads, small-shape inefficiency) is significant. A large DiT at 4,096 tokens is compute-bound already for one image, $t_0\ll t_1$, and batching adds little capacity; a few-step distilled model on small latents, or any model on small images, is dominated by $t_0$, and batching multiplies capacity. Shape matters as much: requests at different resolutions or durations cannot share a batch without padding, so schedulers keep queues per shape bucket, and very large video jobs are given whole devices (or groups of devices) rather than batched.

**Laboratory.** Two regimes on one accelerator with batches of up to eight: a 30-step model with $t_0=10$ ms and $t_1=50$ ms per image (compute-bound), and a 4-step distilled model with $t_0=60$ ms and $t_1=10$ ms (overhead-bound). Request-level batching waits up to one second to fill a batch.

```python
# Lab 93.B: batching denoising steps on one accelerator: none, request-level batches, step-level admission.
def r93b_sim(policy, lam, steps, t0, t1, bmax=8, wait=1.0, horizon=4000.0, seed=9311):
    rng = np.random.default_rng(seed)
    arrivals = list(np.cumsum(rng.exponential(1/lam, int(lam*horizon*1.2))))
    t, queue, running, lat = 0.0, [], [], []
    i = 0
    while t < horizon:
        while i < len(arrivals) and arrivals[i] <= t:
            queue.append(arrivals[i]); i += 1
        if policy == 'step-level':
            while queue and len(running) < bmax:            # admit at every step boundary
                running.append([queue.pop(0), steps])
        elif not running:
            cap = 1 if policy == 'no batching' else bmax
            if policy == 'request-level' and len(queue) < cap and queue and t < queue[0] + wait:
                t = min(queue[0] + wait, arrivals[i] if i < len(arrivals) else t + wait); continue
            while queue and len(running) < cap:
                running.append([queue.pop(0), steps])
        if not running:
            t = arrivals[i] if i < len(arrivals) else horizon; continue
        t += t0 + t1*len(running)                           # one batched denoising step
        for r in running: r[1] -= 1
        lat += [t - r[0] for r in running if r[1] == 0]
        running = [r for r in running if r[1] > 0]
    lat = np.array(lat)
    return len(lat)/horizon, np.median(lat), np.quantile(lat, .95)

for r93b_regime, r93b_steps, r93b_t0, r93b_t1, r93b_loads in (
        ('30-step model, compute-bound (t0 10 ms, 50 ms per image)', 30, 0.010, 0.050, (0.4, 0.6)),
        ('4-step distilled, overhead-bound (t0 60 ms, 10 ms per image)', 4, 0.060, 0.010, (2.0, 6.0))):
    print(r93b_regime)
    for r93b_lam in r93b_loads:
        for r93b_pol in ('no batching', 'request-level', 'step-level'):
            r93b_thr, r93b_p50, r93b_p95 = r93b_sim(r93b_pol, r93b_lam, r93b_steps, r93b_t0, r93b_t1)
            print(f"  load {r93b_lam:3.1f}/s {r93b_pol:13s}: served {r93b_thr:5.2f}/s, p50 {r93b_p50:6.2f} s, p95 {r93b_p95:7.2f} s")
```

In the compute-bound regime at 0.4 requests per second all policies keep up, and request-level batching has the worst median (4.30 s against 2.89 s unbatched and 3.27 s step-level) because requests wait to fill batches; at 0.6 per second the unbatched server is overloaded (capacity $1/(30\times0.06)\approx0.56$ per second, median latency 69 s and growing), while either form of batching raises capacity just enough to keep up. In the overhead-bound regime batching is decisive: at 6 requests per second the unbatched server collapses (capacity 3.57 per second, median 802 s), request-level batching serves the load with a 0.99 s median, and step-level batching with 0.40 s and a 0.53 s p95, because no request waits for a batch to form. The model ignores that a larger batch needs more activation memory and that a shape-bucketed queue splits the traffic.

### Count wasted work when jobs finish at different steps

An image service runs a repeated denoising step that gradually turns noise into an image. It can process two images per call. Four requests need 4, 4, 10 and 10 steps. Assume one call takes 20 ms whether it processes one image or two, all four requests are ready, and there is no other work or switching cost.

If each batch pairs a short request with a long one, both batches make ten calls. That is $2\cdot10=20$ calls, or 400 ms on a single worker. Each batch fills both positions for four steps, then uses only one of them for the remaining six. Across the two batches, 12 of the 40 available positions go idle. The images themselves account for $4+4+10+10=28$ useful step positions.

If you pair the two short jobs and the two long jobs, the worker makes $4+10=14$ calls, or 280 ms. All 28 step positions do useful work. This result depends on knowing step counts in advance and being able to wait for the other job of the same kind. With live arrivals, waiting for a matching request can increase time to completion. A scheduler that refills a freed position between steps can use late arrivals, provided the model supports running requests at different denoising steps in one call. Measure arrival-to-completion latency alongside the count of useful step positions.

```python
def fixed_batch_calls(batches):
    return sum(max(batch) for batch in batches)

assert fixed_batch_calls([(4, 10), (4, 10)]) == 20
assert fixed_batch_calls([(4, 4), (10, 10)]) == 14
assert 2 * 20 - sum((4, 4, 10, 10)) == 12
```

## The generation pipeline

A production text-to-image or text-to-video service is a pipeline around the model (Figure 93.1). **Prompt processing** normalizes the request and runs **input safety checks** (policy classifiers for disallowed content, detection of requests depicting real people or minors, of trademarked or copyrighted characters where restricted). Many services **rewrite prompts** with a language model, expanding a terse request into a detailed description that the image model follows better, and sometimes diversifying the depiction of people when the prompt is unspecific; rewriting changes outputs substantially and must be evaluated and disclosed where it matters. **Generation** produces several candidates in a batch. **Output safety checks** classify the images or frames (sexual content, violence, likeness of real people, minors, hateful symbols) and block or blur; video is checked on sampled frames and audio tracks. **Provenance** is attached: visible labels where required, invisible **watermarks** robust to common edits (such as SynthID-style signal embedding), and signed **content credentials** metadata (C2PA) describing how the content was produced. **Delivery** stores outputs in object storage behind a content delivery network with access controls and retention policies.

![Figure 93.1. A media-generation service. Prompts are checked and rewritten; the model generates candidates on accelerators; outputs pass safety classifiers and receive provenance marks before delivery. User selections feed preference data.](../diagrams/sd-media-generation.pdf)

**User feedback** is unusually rich: users generate several variants and choose, download, edit or regenerate. These choices are implicit preference data for fine-tuning models toward what users prefer (with privacy governance and awareness that user preferences may reward eye-catching over faithful outputs).

## Watermark detection as a hypothesis test

An invisible watermark is useful only if its detector has a known false-positive rate, since the cost of falsely labelling a real photograph as generated is high. The standard construction makes this rate independent of the content. The embedder adds a secret pseudo-random pattern $k\in\lbrace-1,+1\rbrace^n$, scaled by a strength $\varepsilon$, to $n$ coefficients of a representation of the content (pixels, frequency coefficients, the initial noise of the diffusion sampler as in Tree-Ring watermarks, or token choices for text as in the green-list scheme of Kirchenbauer et al.). The detector computes the normalized correlation

```math
z=\frac{\langle y,k\rangle}{\hat\sigma_y\sqrt n}.
```

If the content is unmarked, $y$ is independent of the key, so $\langle y,k\rangle$ is a sum of $n$ terms with random signs and $z$ is approximately standard normal whatever the content is: the false-positive rate at threshold $\tau$ is $1-\Phi(\tau)$, fixed by the threshold alone (for one key; testing $m$ keys multiplies it by up to $m$). If the content is marked, $z$ has mean $\varepsilon\sqrt n/\sigma_y$. An edit that replaces a fraction $\rho$ of the marked coefficients by unrelated content (cropping, inpainting, regeneration) and adds noise of variance $\sigma_e^2$ to the rest lowers the mean to about $\varepsilon(1-\rho)\sqrt n/\sqrt{\sigma_h^2+(1-\rho)\sigma_e^2+\varepsilon^2}$. Detection power therefore grows with $\sqrt n$ and falls linearly in the destroyed fraction: robustness is bought with more coefficients or more strength, and strength costs visual quality. This analysis assumes an edit that does not know the key. An adversary who can query the detector, or who knows the scheme, can estimate and remove the pattern or forge it; published attacks on specific schemes (for example on Tree-Ring watermarks) show that robustness to benign edits is not security against a determined remover. **Provenance metadata** (C2PA content credentials) is a different mechanism: a signed manifest stating how content was made, verifiable by a certificate chain, which proves origin when present but is removed by stripping the metadata, so its absence proves nothing. Production systems use both, and neither can establish that content without a mark is authentic.

**Laboratory.** A mark of strength 0.05 (5% of the host standard deviation) in 16,384 coefficients, detected at a threshold of 4.753, a nominal false-positive rate of $10^{-6}$.

```python
from math import erfc, sqrt
# Lab 93.C: a keyed spread-spectrum watermark and its detector as a hypothesis test.
r93c_rng = np.random.default_rng(9321)
R93C_N, R93C_EPS, R93C_HOST = 16384, 0.05, 1.0     # coefficients carrying the mark, embedding strength, host std
r93c_key = r93c_rng.choice([-1.0, 1.0], R93C_N)    # secret pseudo-random pattern

def r93c_scores(trials, marked, crop, noise, rng, chunk=250):
    out = []
    for start in range(0, trials, chunk):
        m = min(chunk, trials - start)
        y = rng.normal(0, R93C_HOST, (m, R93C_N)) + (R93C_EPS*r93c_key if marked else 0)
        if noise > 0: y += rng.normal(0, noise, (m, R93C_N))
        if crop > 0:                                  # destroyed coefficients are replaced by unrelated content
            lost = rng.random((m, R93C_N)) < crop
            y[lost] = rng.normal(0, R93C_HOST, lost.sum())
        out.append((y @ r93c_key)/(y.std(axis=1)*np.sqrt(R93C_N)))   # approximately N(0,1) without the mark
    return np.concatenate(out)

R93C_TAU = 4.753                                     # one-sided threshold for a false-positive rate of 1e-6
print(f"threshold {R93C_TAU}: nominal false-positive rate {0.5*erfc(R93C_TAU/sqrt(2)):.1e}")
r93c_null = r93c_scores(8000, False, 0, 0, r93c_rng)
print(f"unmarked content: mean score {r93c_null.mean():+.3f}, sd {r93c_null.std():.3f}, "
      f"share above 2.326 (nominal 0.01) {np.mean(r93c_null > 2.326):.4f}")
for r93c_name, r93c_crop, r93c_noise in (('no edit', 0, 0), ('noise sd 0.5', 0, 0.5), ('40% of coefficients destroyed', 0.4, 0),
                                         ('70% destroyed + noise 0.5', 0.7, 0.5), ('90% destroyed', 0.9, 0)):
    r93c_s = r93c_scores(1000, True, r93c_crop, r93c_noise, r93c_rng)
    r93c_pred = R93C_EPS*(1 - r93c_crop)*np.sqrt(R93C_N)/np.sqrt(R93C_HOST**2 + (1 - r93c_crop)*r93c_noise**2 + R93C_EPS**2)
    print(f"{r93c_name:30s} mean score {r93c_s.mean():5.2f} (predicted {r93c_pred:5.2f}), detected at 1e-6 FPR: {np.mean(r93c_s > R93C_TAU):.3f}")
```

Unmarked content gives scores with mean $-0.003$ and standard deviation 0.991, and 0.97% exceed the 1% threshold, as the theory says, without any knowledge of the content. Unedited marked content scores 6.37 on average (predicted 6.39) and is detected 94.1% of the time at a $10^{-6}$ false-positive rate; noise of half the host's standard deviation lowers detection to 82.6%; destroying 40% of the coefficients lowers it to 17.1% (mean 3.82 against 3.84 predicted); beyond that, nothing is detected. Keeping the false-positive rate at $10^{-6}$ while detecting edited content requires more coefficients or more strength, which is the trade-off the predicted means quantify.

## Evaluating generated media

Automated metrics are proxies. The **Fréchet Inception Distance** compares the distribution of generated images with real images through the means and covariances of features from a pretrained network,

```math
\text{FID}=\Vert\mu_r-\mu_g\Vert^2+\mathrm{Tr}\negthinspace\big(\Sigma_r+\Sigma_g-2(\Sigma_r\Sigma_g)^{1/2}\big),
```

and is biased upward for small samples (the laboratory shows FID between two samples of the same distribution falling as sample size grows), sensitive to the feature extractor, and blind to prompt adherence. **CLIP score** measures image–text similarity and correlates loosely with prompt adherence. **Question-answering-based** metrics generate questions from the prompt ("is there a red car? is it to the left of the tree?") and check the image with a vision-language model, which measures compositional adherence better. **Aesthetic predictors** estimate visual appeal. None replaces **human evaluation**: pairwise comparisons of outputs from two models for the same prompts, judged by raters for prompt adherence, visual quality and artifacts (malformed hands, garbled text), across prompt categories, with agreement measured. **Safety evaluation** uses red-team prompt sets for each policy area and measures both harmful generations and over-blocking. Production A/B tests measure user selections, downloads, regenerations and retention.

## The bias of FID, and estimators without it

The laboratory below shows FID falling as the sample grows. The reason is a bias of order $1/n$, which can be derived for the mean term exactly. If $\hat\mu_r$ and $\hat\mu_g$ are means of $n$ independent feature vectors with covariances $\Sigma_r$ and $\Sigma_g$, then

```math
\mathbb E\Vert\hat\mu_r-\hat\mu_g\Vert^2=\Vert\mu_r-\mu_g\Vert^2+\frac{\mathrm{Tr}\thinspace\Sigma_r+\mathrm{Tr}\thinspace\Sigma_g}{n},
```

because the variance of each sample mean adds to the squared distance. The trace term, $\mathrm{Tr}(\Sigma_r+\Sigma_g-2(\Sigma_r^{1/2}\Sigma_g\Sigma_r^{1/2})^{1/2})$, is a nonlinear function of the sample covariances, and a second-order expansion around the true covariances gives a bias that is also proportional to $1/n$, with a coefficient that depends on both distributions. Hence $`\mathbb E[\mathrm{FID}_n]\approx\mathrm{FID}_\infty+c/n`$ with a model-dependent $c$, which has two consequences (Chong and Forsyth, 2019). FID values at different $n$ are not comparable; and even at equal $n$, two models with different $c$ can be ranked wrongly when their true distances are close. The remedy they propose is to compute FID at several sample sizes, regress on $1/n$, and report the intercept, $`\mathrm{FID}_\infty`$. A different remedy is to use a distance with an unbiased estimator: the squared maximum mean discrepancy with a characteristic kernel has a U-statistic estimator whose expectation is exactly the population value, which is one argument for CMMD (Jayasumana et al., 2023), which also replaces Inception features by CLIP embeddings. The choice of feature extractor matters as much as the estimator: Stein et al. (2023) found that Inception-based FID disagrees with human judgments for modern diffusion models and recommend features from self-supervised encoders such as DINOv2.

**Laboratory.** Two Gaussian feature distributions in 32 dimensions with a known exact Fréchet distance; sample FID at five sample sizes, extrapolation in $1/n$, and the unbiased MMD estimator on two samples from one distribution.

```python
# Lab 93.D: the 1/n bias of the Frechet distance, extrapolation to infinite samples, and an unbiased MMD.
r93d_rng = np.random.default_rng(9331)
R93D_D = 32
r93d_A = r93d_rng.normal(size=(R93D_D, R93D_D))/np.sqrt(R93D_D)
r93d_S1 = r93d_A @ r93d_A.T + 0.2*np.eye(R93D_D)
r93d_S2 = 1.1*r93d_S1                                     # the "generator" is slightly too spread out
r93d_mu2 = np.full(R93D_D, 0.05)

def r93d_sqrtm_psd(S):
    w, V = np.linalg.eigh((S + S.T)/2)
    return (V*np.sqrt(np.clip(w, 0, None))) @ V.T

def r93d_frechet(m1, S1, m2, S2):                         # symmetric form: tr sqrt(S1^1/2 S2 S1^1/2)
    r = r93d_sqrtm_psd(S1)
    return float(np.sum((m1 - m2)**2) + np.trace(S1 + S2) - 2*np.trace(r93d_sqrtm_psd(r @ S2 @ r)))

r93d_exact = r93d_frechet(np.zeros(R93D_D), r93d_S1, r93d_mu2, r93d_S2)
r93d_L1, r93d_L2 = np.linalg.cholesky(r93d_S1), np.linalg.cholesky(r93d_S2)
r93d_ns, r93d_vals = (500, 1000, 2000, 5000, 20000), []
for r93d_n in r93d_ns:
    r93d_f = []
    for _ in range(20):
        r93d_x = r93d_rng.normal(size=(r93d_n, R93D_D)) @ r93d_L1.T
        r93d_y = r93d_rng.normal(size=(r93d_n, R93D_D)) @ r93d_L2.T + r93d_mu2
        r93d_f.append(r93d_frechet(r93d_x.mean(0), np.cov(r93d_x, rowvar=False), r93d_y.mean(0), np.cov(r93d_y, rowvar=False)))
    r93d_vals.append(np.mean(r93d_f))
    print(f"n = {r93d_n:5d}: mean Frechet distance {np.mean(r93d_f):.4f} (sd over 20 runs {np.std(r93d_f):.4f})")
for r93d_lo, r93d_hi in ((0, 3), (2, 5)):
    r93d_slope, r93d_icpt = np.polyfit(1/np.array(r93d_ns[r93d_lo:r93d_hi]), r93d_vals[r93d_lo:r93d_hi], 1)
    print(f"exact {r93d_exact:.4f}; linear-in-1/n fit on n = {r93d_ns[r93d_lo]}..{r93d_ns[r93d_hi - 1]} extrapolates to "
          f"{r93d_icpt:.4f} (bias coefficient {r93d_slope:.0f}/n)")

def r93d_mmd2_unbiased(x, y, s):
    def k(a, b): return np.exp(-((a[:, None, :] - b[None, :, :])**2).sum(-1)/(2*s*s))
    kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
    n, m = len(x), len(y)
    return (kxx.sum() - np.trace(kxx))/(n*(n - 1)) + (kyy.sum() - np.trace(kyy))/(m*(m - 1)) - 2*kxy.mean()
for r93d_n in (100, 400):
    r93d_same = [r93d_mmd2_unbiased(r93d_rng.normal(size=(r93d_n, R93D_D)) @ r93d_L1.T,
                                    r93d_rng.normal(size=(r93d_n, R93D_D)) @ r93d_L1.T, 6.0) for _ in range(20)]
    print(f"unbiased MMD^2 between two samples of one distribution, n = {r93d_n}: mean {np.mean(r93d_same):+.5f}, sd {np.std(r93d_same):.5f}")
```

The exact distance is 0.1644. Sample FID is 1.2763 at $n=500$ and still 0.1918 at $n=20{,}000$, 17% too high. A fit linear in $1/n$ on $n$ from 2,000 to 20,000 extrapolates to 0.1674, within 2% of the truth; a fit on the smallest samples ($n$ from 500 to 2,000) extrapolates to 0.1318, because higher-order terms in $1/n$ are not negligible there, so the extrapolation must use samples large enough for the linear term to dominate. The unbiased MMD estimate between two samples of one distribution averages $+0.00016$ at $n=100$ and $+0.00004$ at $n=400$, zero within its noise at both sizes.

## Serving vision-language models

Vision-language models encode images into tokens consumed by a language model. An image's **token count** depends on resolution and the encoder's patch size: a $336\times336$ image with $14$-pixel patches yields 576 tokens; high-resolution inputs are **tiled** into several crops plus a thumbnail, producing thousands of tokens, and video adds tokens per sampled frame. Images therefore make prefill expensive (Chapter 89), and serving designs reduce the burden: choosing resolution adaptively by task (a chart needs detail; a scene description does not), compressing visual tokens (pooling, token merging, learned resamplers), **caching image encodings** when the same image is asked about repeatedly (as in a conversation about one document), and running the vision encoder on separate hardware from the language model where useful. Documents and screenshots stress text-reading ability, which depends on resolution, so evaluation includes OCR-heavy tasks at realistic resolutions. Latency for multimodal requests is dominated by image encoding and long prefill.

### Practice with image tokens and text queries

An image encoder emits $I=256$ image tokens. The text stream has $T=64$ tokens. For one bidirectional self-attention layer over the concatenated sequence, each head can form $(I+T)^2=102{,}400$ query-key pairs. If a design instead uses attention among the text tokens and a separate cross-attention layer with text queries and image keys, the pair counts are $T^2=4{,}096$ and $TI=16{,}384$. Cross-attention produces one output per text query, so the cross-attention score matrix has shape $64\times256$ per head and per example.

These counts exclude the image encoder, projections and any different hidden dimensions. A precomputed image encoding might be reused across several turns, while image tokens in a fused model can interact with text inside its layers depending on the mask. Choose matched examples that require single-image recognition, reasoning across images and text-only responses. Report answer quality and time to the first response on those examples before concluding that the smaller pair count is the better system.

## Data for multimodal training

Multimodal models train on image–text pairs, interleaved documents, video with transcripts, and audio. The data pipeline (Chapter 90) adds modality-specific steps: **filtering pairs** by alignment (CLIP similarity between image and alt text), **aesthetic and quality scoring**, **deduplication** with perceptual hashes and embeddings (Chapter 85), **recaptioning** (replacing noisy alt text with detailed captions generated by a vision-language model, which strongly improves prompt adherence of image generators, as reported for DALL-E 3), **safety filtering** (removing sexual content involving minors with hash matching and classifiers, other illegal content, and content not allowed for training), and **rights and consent** records (licences, opt-outs, removal of personal images on request). For generators, training data also determines bias: the depiction of professions, nationalities and genders reflects the data unless measured and corrected.

## Personalization and editing

Users want to generate images of their own products, styles, pets or themselves. **Personalization** fine-tunes a model on a few images of a subject (DreamBooth, textual inversion, LoRA adapters), producing a small adapter per subject that is served with the shared base model (Chapter 76). **Editing** operates on user images with masks and instructions. Both raise **abuse** concerns: generating realistic images of real people without consent (deepfakes), intimate imagery, and impersonation. Policies typically restrict personalization of real people to the user themselves with verification, block sexual content of real people entirely, detect and block public figures in certain contexts, and attach provenance to every output. User-uploaded images are personal data with retention and deletion obligations (Chapter 97).

## Research state, 2023–2026

The serving and evaluation questions of this chapter have primary sources, read here at the level of their abstracts. For serving, PipeFusion and xDiT (Fang et al., 2024) parallelize a single diffusion-transformer generation across GPUs by patches and sequence; DeepCache (Ma et al., 2023) and later step-caching methods reuse features across adjacent denoising steps; and EPD disaggregation (Singh et al., 2024) separates image encoding from prefill and decode when serving multimodal language models, the multimodal analogue of Chapter 89's prefill–decode split, which matters because a tiled high-resolution image can contribute thousands of prefill tokens and its encoder has a different cost profile. The Movie Gen report (Polyak et al., 2024) documents the training and inference infrastructure of a 30-billion-parameter video model with long token contexts. For evaluation, the unbiased-FID analysis (Chong and Forsyth, 2019), CMMD (Jayasumana et al., 2023) and the study of metric flaws by Stein et al. (2023) are the core references. For provenance, Tree-Ring watermarks (Wen et al., 2023), the text watermark of Kirchenbauer et al. (2023) and SynthID-Image (Gowal et al., 2025, describing watermarking at internet scale) define the state of practice, and removal attacks on specific schemes continue to appear. Open problems include evaluation of temporal consistency and physical plausibility in video, provenance that survives determined removal, and serving long-video generation whose cost grows nearly quadratically with duration.

## Worked design: a text-to-image service

*Requirements.* Ten million images per day with a peak three times the average; four candidates per request in under 10 seconds at p95 for the standard tier; strict safety policy; provenance on every image.

*Model and cost.* A 2-billion-parameter diffusion transformer at $1024\times1024$ costs about $10^{15}$ FLOPs per image with 30 steps and guidance, so ten million images need about $10^{22}$ FLOPs per day: about 290 accelerators at an average effective $4\times10^{14}$ FLOP/s and about 870 at peak, or nearly 1,000 at peak once attention overhead (about 15% at this sequence length) is included, as the laboratory computes. The 15% is that laboratory's assumption; the section on the per-step cost derives about a third for a model of width 2,048, which would raise the peak fleet by about 16%. A guidance-distilled four-step model reduces cost fifteenfold, to about 65 accelerators at peak, with a quality evaluation deciding where each model is used (fast drafts with the distilled model; finals and premium tier with the full model).

*Pipeline.* An API gateway authenticates and rate-limits; prompt processing runs a policy classifier and a language-model rewriter; a scheduler batches requests by resolution and model onto accelerator pools; outputs pass image safety classifiers (with thresholds tuned on red-team sets), receive invisible watermarks and content credentials, and are stored behind a CDN with signed URLs. Asynchronous jobs handle high-resolution and batch requests.

*Evaluation and operations.* Pairwise human evaluations by prompt category before each model release; automated QA-based adherence and safety suites; monitoring of block rates, latency, queue depth and accelerator utilization; user selections aggregated as preference signals.

## Worked design: a multimodal assistant

*Requirements.* An assistant answers questions about images and documents users upload (photos, receipts, charts, slides), within a few seconds.

*Design.* Uploaded images are stored with the conversation; a vision encoder produces tokens at a resolution chosen by a lightweight classifier of the image type (documents and charts get high-resolution tiling; photos get a single crop), cached per image for follow-up questions; the language model answers with the image tokens and text; OCR results from a dedicated engine are added for document images where they improve accuracy; safety classifiers check uploaded images (illegal content, sensitive personal documents such as identity cards, which are handled with care) and outputs. Capacity planning counts image tokens in prefill; images are deleted according to retention policy.

## Complete media-serving reasoning: the unit of work matters

A media-generation design is easy to underprovision by counting requests where it should count candidates. Define a request as one user operation and an image as one generated candidate. If the product receives ten million requests per day and produces four candidates each, the model executes forty million image generations. If instead the requirement is ten million total candidate images per day, requests are only 2.5 million under that policy. The earlier worked example uses ten million **candidate images**; it must not be interpreted as ten million four-candidate requests. The queue stores both request identity and candidate-job identity so that retries cannot silently multiply the work.

For a simple cost model, let a request require $c$ candidates, each $s$ denoising steps, and a guidance multiplier $g$. Let $f$ be the useful FLOPs per denoiser pass at the specified latent shape. Request work is $csgf$, plus encoders, decoders, safety checks and other processing. Batching conditional and unconditional passes changes efficiency and activation memory; it does not erase their arithmetic. A distilled model reduces steps only after evaluation establishes that its outputs meet the intended tier's quality requirements. A single sentence that “distillation preserves quality” is not an adequate release criterion.

At an illustrative effective rate $P$, the arithmetic service demand is $csgf/P$ accelerator-seconds. This is a lower-level demand estimate, not a response-time prediction. Requests wait for admission, a compatible batch, execution resources, output checks and delivery. A p95 target needs a service-time distribution and scheduling policy. Very large video requests can monopolize a device even if their average arrival rate is low. Separate queues by resource shape and deadline, reserve interactive capacity, and bound background work rather than assigning every task one undifferentiated FIFO queue.

### Admission, cancellation and reproducible retries

The admission controller estimates latent tokens, steps, guidance passes, adapter memory and candidate count before assigning a job. Enforce limits in those units as well as output resolution. User-visible pixels alone do not capture all model cost: temporal compression, patching, conditioning length and high-resolution refinement stages change the workload. Reserve a bounded amount of device memory and queue work, and reject or downgrade requests whose resource contract cannot be met.

A cancellation flag means the user no longer wants the result; it does not instantly reclaim an executing kernel's memory. Check cancellation at useful step boundaries, stop subsequent candidates, and release reservations only once the worker has actually stopped or transferred ownership. A retry after an ambiguous worker failure should reuse the logical request and candidate IDs. If deterministic replay is required, pin model, sampler, scheduler, prompt rewrite, seed, adapter and relevant precision settings. Even then, bitwise equality across different hardware or nondeterministic kernels needs its own guarantee.

For a multi-candidate request, report partial completion explicitly. If three of four images pass checks, decide whether the contract permits returning three, regenerating the fourth, or failing the request. Quality and policy filters can introduce repeated generation attempts. If independent attempts pass with probability $a$, expected attempts until one pass are $1/a$ under an unbounded geometric model. A finite retry cap changes both expected cost and completion probability; correlated failures or systematic prompt problems invalidate the independence model. Do not size the fleet from first-attempt FLOPs while billing it for retries.

### Evaluate at matched selection and compute budgets

A model that generates eight candidates and selects the best can outperform one generating a single candidate even if its individual outputs are worse. Compare at a matched number of candidates or a matched total budget, and disclose selection. A prompt rewrite is also a treatment: fixing the generator while changing rewrites can alter adherence, diversity and safety. Store the original request, permitted rewrite provenance and model bundle so that an evaluation or incident can be reconstructed within the retention policy.

Human comparisons should share prompts and randomize presentation order. Cluster uncertainty by the independent unit, usually prompt or user rather than each vote or candidate. Predefine quality dimensions: visual fidelity, instruction adherence, text rendering, temporal consistency, identity preservation for permitted edits and unwanted changes outside an edit region. A global preference number can hide a regression on charts, small text or motion. A judge using the same model family as the generator can add correlated blind spots, so use calibration tasks and a human audit.

FID compares feature distributions and does not establish per-prompt instruction following. For stable numerical evaluation of the covariance term, work with the symmetric positive-semidefinite form $\Sigma_r^{1/2}\Sigma_g\Sigma_r^{1/2}$ and its symmetric square root rather than assuming the nonsymmetric product has a convenient real floating-point square root in every implementation. Singular empirical covariances, sample counts and the feature-extraction pipeline matter. Use the same implementation and protocol when making a comparison; changing preprocessing or sample budget changes the reported number.

### Interview follow-up: temporal subsampling is a changed evaluation

Checking one frame per second can miss a one-frame defect or disallowed overlay. Sampling more densely increases cost but still needs a detection objective. Define which temporal events must be found, how long they last and what miss probability is acceptable. Combine cheap broad scans with targeted denser inspection around suspicious regions, and keep a full-resolution path for required checks. Compression and resizing can erase small text. A sampled safety score is evidence about the sampled view, not a proof about every frame of the delivered video.

**Exercise 93.R1 (candidate arithmetic).** A product receives two million requests per day, generates four candidates each, and has a five-times-average peak. Estimate peak candidate rate. **Solution.** Average candidate rate is $8\cdot10^6/86400\approx92.59$/s; assumed peak is about 462.96 candidates/s. GPU demand still needs service work per candidate, compatible batching, reserve and deadline assumptions.

**Exercise 93.R2 (bounded retries).** Independent attempts pass checks with probability .8, and at most three attempts are allowed. Compute completion probability and expected attempts. **Solution.** Completion is $1-.2^3=.992$. Expected attempts are $1+.2+.2^2=1.24$, since a second attempt occurs only after one failure and a third only after two. The unbounded value 1.25 is a different policy.

**Exercise 93.R3 (selection confounding).** Model A wins 60% of comparisons when its best of eight images competes against one image from B. Has A's single-image distribution been shown better? **Solution.** No. Selection budget is confounded with model quality. Compare one against one, best-of-eight against best-of-eight, or matched total compute under an explicitly evaluated selection policy. Each answers a different product question.

**Exercise 93.R4 (cancelled capacity).** The front end marks a video job cancelled but its worker still runs denoising. May the scheduler immediately allocate the same reserved memory to a new job? **Solution.** No. Cancellation intent is not completion. Require worker acknowledgement or another ownership transfer that proves the old computation no longer uses the allocation. Otherwise the accounting can overcommit memory or permit unsafe reuse.


## Implementation laboratory

The laboratory sizes a generation fleet, shows the small-sample bias of the Fréchet distance, and counts vision tokens under tiling.

```python
import numpy as np
from scipy import linalg
rng = np.random.default_rng(25)

# 1. Fleet sizing for text-to-image generation under different step counts and guidance.
P, latent_tokens = 2e9, 4096
step_flops = 2 * P * latent_tokens * 1.15                     # +15% for attention at this length
images_per_day, peak_factor, eff = 10e6, 3.0, 0.4e15
for name, steps, guidance in [("30 steps + guidance", 30, 2), ("30 steps, guidance-distilled", 30, 1),
                              ("4-step distilled", 4, 1), ("1-step distilled", 1, 1)]:
    per_image = steps * guidance * step_flops
    seconds = per_image / eff
    peak_gpus = images_per_day * peak_factor / 86400 * seconds
    print(f"{name:30s}: {per_image:.2e} FLOPs/image, {seconds:5.2f} s/image on one GPU, ~{peak_gpus:5.0f} GPUs at peak")
```

```python
# 2. Fréchet distance between two samples of the SAME distribution: biased upward at small n.
def frechet(a, b):
    mu1, mu2 = a.mean(0), b.mean(0); s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2).real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))
d = 64
A = rng.normal(size=(d, d)) / np.sqrt(d); cov = A @ A.T + 0.1 * np.eye(d)
L = np.linalg.cholesky(cov)
for n in [200, 1000, 5000, 20000]:
    vals = [frechet(rng.normal(size=(n, d)) @ L.T, rng.normal(size=(n, d)) @ L.T) for _ in range(3)]
    print(f"n={n:6d}: Frechet distance between two samples of one distribution {np.mean(vals):.3f}")
shifted = frechet(rng.normal(size=(20000, d)) @ L.T, rng.normal(size=(20000, d)) @ L.T + 0.1)
print(f"n=20000 with a real mean shift of 0.1 per dimension: {shifted:.3f}")
```

```python
# 3. Vision tokens: 14-pixel patches at 336 px per crop; high-resolution inputs tiled into crops plus a thumbnail.
def tokens(width, height, crop=336, patch=14, tile=True):
    per_crop = (crop // patch) ** 2
    if not tile: return per_crop
    tiles = int(np.ceil(width / crop)) * int(np.ceil(height / crop))
    return per_crop * (tiles + 1)
for w, h in [(336, 336), (1024, 768), (2048, 1536), (4096, 3072)]:
    t = tokens(w, h)
    print(f"{w}x{h}: {t:6d} tokens tiled ({t * 2 * 70e9 / 1e15:5.2f} PFLOPs of prefill for a 70B model), "
          f"{tokens(w, h, tile=False)} tokens single crop")
```

The fleet sizing shows that guidance doubles cost, and step distillation cuts it by an order of magnitude or more, turning a fleet of several hundred accelerators at peak into a few dozen, which is why distilled models dominate high-volume tiers. The Fréchet experiment shows that two samples from the same distribution have a clearly positive distance at small sample sizes that shrinks as samples grow, so FID values computed with different sample sizes are not comparable, and a genuine shift must be judged against this baseline. The token count shows how tiling high-resolution images multiplies prefill cost, which motivates adaptive resolution.

## Interview questions with model answers

**"What determines the cost of generating an image with a diffusion model?"** The number of denoising steps, the guidance factor (two forward passes per step with classifier-free guidance), and the cost per step, which grows with model size and with the number of latent tokens (quadratically through attention); distillation, guidance distillation and lower-resolution generation with upsampling are the main levers.

**"Why is FID not enough to compare image models?"** It measures distribution similarity in a feature space, is biased by sample size and feature extractor, and ignores prompt adherence and specific artifacts; human pairwise evaluation and QA-based adherence metrics are needed.

**"How do you make a text-to-image service safe?"** Input policy checks and prompt rewriting, output classifiers for each policy area, restrictions on real-person depictions and personalization, provenance by watermarks and content credentials, red-team evaluation of both harmful outputs and over-blocking, and monitoring.

**"Why are vision-language requests expensive?"** Images become hundreds to thousands of tokens, especially with high-resolution tiling, so prefill dominates; adaptive resolution, token compression and caching image encodings reduce cost.

**"Why rewrite user prompts?"** Image models follow detailed descriptions better than terse prompts; a language model expands prompts to improve quality and adherence, at the cost of changing the user's intent sometimes, which must be evaluated and controlled.

## Hard interview questions with worked answers

**Q1 (latency). "Interactive generation takes 12 seconds at p95 and the target is 4. What do you do?"** Decompose: queueing, text encoding, denoising steps, decoding, safety checks, delivery. Denoising dominates: switch interactive traffic to a guidance-distilled few-step model (quality validated by pairwise evaluation), use progressive previews, batch by shape, compile kernels and use reduced precision; run safety classification on the final image in parallel with upload; route premium requests to the full model with an honest expectation. Re-measure p95 under peak load, since queueing at saturation dominates tails.

**Q2 (safety). "Users bypass the prompt filter by describing a public figure without naming them, and the model generates a recognizable likeness. Fix it."** Prompt filters alone cannot catch indirect descriptions; add output-side detection of public-figure likeness (face recognition against a list of protected individuals, used only for this safety purpose with appropriate governance), refine training data and fine-tuning to reduce the model's ability to reproduce specific real people, and evaluate with red-team prompt sets that use indirect descriptions. Attach provenance so generated images can be identified.

**Q3 (evaluation). "A new model has a lower FID but raters prefer the old one. Which do you ship?"** Neither metric is the product objective; raters' preferences on representative prompts are closer to it. Investigate why FID improved (perhaps better texture statistics) while raters disagreed (perhaps worse prompt adherence or more artifacts in hands and text), segment by prompt category, and ship according to human preference and product metrics, possibly after fixing the weaknesses.

**Q4 (video cost). "Why does doubling a generated video's duration more than double its cost?"** The token count doubles, so the linear layers' cost doubles, but bidirectional attention costs $4LN^2d$ per step, which quadruples; with the attention-to-linear ratio $N/(6d)$ already about 4 for a five-second 720p clip on a model of width 4,608, the total grows about 3.5 times. The levers are a more compressed latent, factorized or sparse attention, sequence parallelism, and generating in segments with conditioning on the previous segment.

**Q5 (watermark). "Legal asks for a watermark detector with at most one false accusation per million real images. What can you promise about detecting edited AI images?"** With a keyed correlation detector the false-positive rate depends only on the threshold, because unmarked content is independent of the key: a threshold of 4.75 standard deviations gives $10^{-6}$ per key tested. Detection power is the mean score $\varepsilon\sqrt n/\sigma$, reduced in proportion to the fraction of marked coefficients an edit destroys; in the laboratory 94% of unedited but only 17% of 40%-destroyed images were detected at that rate. Promise power for specified edits, state that a determined adversary can remove marks, and pair the mark with signed provenance metadata, noting that the absence of either proves nothing.

**Q6 (FID). "Team A reports FID 9.8 on 5,000 samples, team B 9.1 on 30,000. Who is better?"** Unknown: FID has a positive bias of order $c/n$ with a model-dependent $c$, so the two numbers differ partly by sample size. Recompute both at several equal sample sizes and extrapolate to $1/n=0$ with samples large enough for the linear term to dominate, or use an unbiased kernel distance with the same features, report confidence intervals over sample draws, and confirm with paired human evaluation on shared prompts.

## Exercises

**Exercise 93.1.** A model uses 50 steps with classifier-free guidance at $3\times10^{13}$ FLOPs per step. How many images per hour can one accelerator produce at $4\times10^{14}$ effective FLOP/s?

*Solution.* $50\times2\times3\times10^{13}=3\times10^{15}$ FLOPs per image, 7.5 s each, 480 images per hour.

**Exercise 93.2.** Doubling the image side length increases latent tokens by what factor, and attention cost by what factor?

*Solution.* Tokens by 4; attention by about 16 (quadratic in tokens), the rest of the network by about 4.

**Exercise 93.3.** A $1344\times1008$ image is tiled into 336-pixel crops plus a thumbnail with 576 tokens per crop. How many tokens?

*Solution.* $\lceil1344/336\rceil\times\lceil1008/336\rceil=4\times3=12$ crops plus one thumbnail: $13\times576=7{,}488$ tokens.

**Exercise 93.4.** Why are FID values computed on 5,000 and 50,000 samples not comparable?

*Solution.* The estimator is biased upward by a term that decreases with sample size, so smaller samples give systematically larger values even for identical distributions.

**Exercise 93.5.** A DiT has 32 layers of width 3,072. At what number of tokens does attention cost as much as the linear layers, and how many tokens does a 1536×1536 image have with 8× compression and 2×2 patches?

*Solution.* $P\approx12\times32\times3072^2\approx3.6\times10^9$; equality at $N=6d\approx18{,}400$. The image has $(1536/16)^2=9{,}216$ tokens, so attention adds about half of the linear cost.

**Exercise 93.6.** A watermark detector correlates 4,096 coefficients and the mark has strength 0.1 of the host's standard deviation. What is the mean score on unedited content and after an edit that destroys half the coefficients?

*Solution.* $0.1\times64/\sqrt{1.01}\approx6.37$, and about $3.2$ after the edit.

**Exercise 93.7.** Two independent sample means of 10,000 vectors each come from distributions with covariance traces 30 and 40 and identical means. What is the expected squared distance between them?

*Solution.* $(30+40)/10{,}000=0.007$: a positive FID contribution with no difference between the distributions.

## Supplementary cases from the first-edition handbook

The first-edition handbook's chapter "Multimodal and Robotics ML Systems" contained 19 further points, follow-up questions and failure cases whose key terms do not occur together elsewhere in this book. They are kept here in the handbook's wording, converted from its source by `tools/build_handbook_supplements.py`, as compact notes and drills; some restate ideas developed above in other words. Figures are illustrative assumptions, as everywhere in Parts XII to XVI.

**Shared latent space.** A common objective is to place related modalities near each other:

```math
z_{\text{text}} \approx z_{\text{image}}
```

for matching pairs. This allows cross-modal retrieval. For example text query → image retrieval. CLIP-style contrastive learning is the canonical example.

**Contrastive models do not necessarily generate.** Contrastive learning aligns embeddings. It is excellent for retrieval, classification, zero-shot similarity. But it does not by itself produce free-form language. Generation needs a decoder or generative objective. This is an important architectural distinction.

**Adaptive visual tokenization.** Not all regions need equal resolution. Potential approaches include region proposals, hierarchical encoders, token pruning, dynamic resolution, or learned resamplers. Goal: retain important visual information with fewer tokens. This matters heavily for multimodal LLM serving.

**Tiled image processing.** Large document/image: $2000\times2000$. Process into tiles. Each tile generates tokens. Then combine. This preserves local detail. But token count grows with number of tiles. Need selection/aggregation. The same long-context challenge appears visually.

**Video is much harder than image.** Video introduces temporal axis. Suppose 30fps for 60s. That's: 1800 frames. If each frame has 196 patch tokens: 352,800 visual tokens. Impossible to feed naively into a standard LLM. Temporal compression is mandatory.

**Semantic audio tokens.** A learned codec can discretize audio: $a_t\rightarrow z_t$. Then sequence modeling becomes token prediction. Useful for speech generation. But acoustic token rates can be high. Hierarchical codecs reduce sequence length.

**Language instruction persistence.** Instruction: “Put red cup in sink.” Need maintain goal over many steps. Could include same text every policy call. Prefix caching helps. Or encode instruction once into persistent latent. Avoid losing goal during long episode.

**Scene graphs.** Nodes: objects. Edges: $\mathrm{on}, \mathrm{inside}, \text{left-of}, \mathrm{near}$. Useful for symbolic planning. Can be learned from vision. But maintaining accurate scene graph under occlusion is difficult. Could combine with VLM.

**Forward dynamics objective.** Predict $\hat s_{t+1}=f(s_t,a_t)$. Loss: $\Vert\hat s_{t+1}-s_{t+1}\Vert$. For pixels, prediction in latent space may be better. This teaches physical dynamics. Can initialize world model or policy backbone.

**Predecoded Frames Versus Compressed Video.** Frames enable random access but huge storage. Compressed video saves storage but decoding costs CPU/GPU. Could store short clips with indexes. Need balance IO versus decode compute. Data layout matters.

**Automatic Difficulty Estimation.** Use current success rate. Tasks around: 20-80% success provide learning signal. Too easy: little learning. Too hard: no positive examples. This is same principle from agent RL.

**Sensor Cost Trade-Off.** Adding depth camera improves success 2%. But hardware cost + power rises. Compare economic gain. System design includes sensor suite selection, not only model. A cheaper sensor + stronger model may beat expensive sensor architecture—or vice versa.

**Precomputing Visual Embeddings.** If vision encoder frozen: $z_I=f_I(I)$ can be computed offline. Training then reads compact embeddings. Huge IO/compute savings. If fine-tuning encoder, cannot precompute permanently because: $f_I$ changes. This is a very useful systems trade-off.

**Centralized Training, Decentralized Execution.** Policy: $\pi_i(a_i|o_i)$. Critic: $V(s_{\text{global}})$. Training uses global information. Deployment remains local. This improves credit assignment without requiring runtime centralization.

**Frontier Prompt: “Why Not Use One Transformer Over Every Sensor Sample?”.** Because token count and sampling rates differ enormously. At 100 Hz proprioception and 30 fps video, raw fusion creates huge redundant sequences. Use modality-specific compression and multi-rate representation. The Transformer should operate on information-bearing latent tokens, not every raw sensor sample.

**Frontier Prompt: “What if Video dominates compute?”.** Reduce frame rate/resolution. Use temporal/spatial resampling. Precompute features if encoder frozen. Use clip-level hierarchy. Retrieve relevant temporal windows. Do not reduce proprioceptive precision just because video is expensive. Optimize the dominant modality.

**Frontier Prompt: “What if Model Ignores Force Sensor?”.** Ablate force input. If metrics unchanged, it's ignored. Possible reasons: vision already predicts label, force scale poorly normalized, fusion architecture weak, training distribution rarely requires force. Create tasks where force is necessary and use modality dropout/counterfactual evaluation. You cannot fix it purely with bigger force embedding if data provides no need.

**The Core Multimodal Equations.** Contrastive similarity:

```math
s_{\mathrm{ij}} = \frac{z_i^\top z_j}{\tau}
```

Contrastive loss:

```math
L_i = -\log \frac{e^{s_{\mathrm{ii}}}} {\sum_j e^{s_{\mathrm{ij}}}}
```

Image-token count:

```math
N_{\text{patch}} = \frac{H}{P} \frac{W}{P}
```

Behavior cloning:

```math
L_{\mathrm{BC}} = -\sum_t\log\pi(a_t|o_{\leq t})
```

Continuous MSE baseline:

```math
L = \sum_t \|a_t-\hat a_t\|^2
```

World model:

```math
P(s_{t+1}|s_t,a_t)
```

Action chunking:

```math
a_{t:t+H} \sim \pi_\theta(\cdot|o_{\leq t},\mathrm{instruction})
```

These form the basic mathematical toolkit.

**The Most Important Multimodal Distinctions.** You should now distinguish: semantic alignment ≠ generation.

```math
\text{late fusion} \neq \text{fine-grained cross-modal reasoning}
```

video ≠ many independent images. timestamp ≠ availability time. robot action prediction ≠ safe control. offline action loss ≠ closed-loop success. simulation success ≠ real-world success.

```math
\text{semantic knowledge} \neq \text{physical affordance knowledge}
```

```math
\text{high-level planning} \neq \text{high-frequency motor control}
```

Those distinctions are the foundation of strong multimodal/robotics system design.

> **Part orientation.** A production ML system is not complete when inference returns a score. It needs evaluation, experiments, observability, failure containment, security, privacy, and governance that survive changing models and data.

## Fundamentals and follow-up

### Evaluating generative media

**Fundamentals.** Two editors rate visual quality from one to five. They score one clip 2 and 4. What is their mean and what does it omit?

**Follow-up.** Design a blinded comparison of two video generators for prompt adherence and temporal consistency.

### Worked solutions

**Fundamentals.** The mean is 3. It omits disagreement between the two raters and the reasons for their ratings.

**Follow-up.** Generate outputs for a fixed set of prompts and repeat sampling under a recorded seed policy. Randomize and conceal model identity and presentation order. Ask raters to score adherence and consistency with distinct rubrics. Aggregate paired outcomes by prompt and report agreement and examples where the criteria disagree.

## Further reading

Robin Rombach et al., "High-resolution image synthesis with latent diffusion models" (CVPR 2022); William Peebles and Saining Xie, "Scalable diffusion models with transformers" (ICCV 2023). Jonathan Ho and Tim Salimans, "Classifier-free diffusion guidance" (2022). Tim Salimans and Jonathan Ho, "Progressive distillation for fast sampling" (ICLR 2022); Yang Song et al., "Consistency models" (ICML 2023); Axel Sauer et al., "Adversarial diffusion distillation" (2023). Martin Heusel et al., "GANs trained by a two time-scale update rule" (FID, NeurIPS 2017); Min Jin Chong and David Forsyth, "Effectively unbiased FID and Inception score" (CVPR 2020). Yushi Hu et al., "TIFA: text-to-image faithfulness evaluation with question answering" (ICCV 2023). James Betker et al., "Improving image generation with better captions" (DALL-E 3, 2023). Haotian Liu et al., "Visual instruction tuning" (LLaVA, NeurIPS 2023). The C2PA specification and Google DeepMind's SynthID describe provenance. Chapters 24 and 26 develop the models.

*Added for the theory sections (November 2026):* Chong and Forsyth, "Effectively unbiased FID and Inception score and where to find them" (CVPR 2020, arXiv:1911.07023); Jayasumana et al., "Rethinking FID" (CMMD, CVPR 2024, arXiv:2401.09603); Stein et al., "Exposing flaws of generative model evaluation metrics" (NeurIPS 2023, arXiv:2306.04675); Wen et al., "Tree-Ring watermarks" (2023, arXiv:2305.20030); Kirchenbauer et al., "A watermark for large language models" (ICML 2023, arXiv:2301.10226); Gowal et al., "SynthID-Image" (2025, arXiv:2510.09263); Fang et al., "PipeFusion" (2024, arXiv:2405.14430) and "xDiT" (2024, arXiv:2411.01738); Ma et al., "DeepCache" (CVPR 2024, arXiv:2312.00858); Singh et al., "Efficiently serving large multimodal models using EPD disaggregation" (2024, arXiv:2501.05460); Polyak et al., "Movie Gen" (2024, arXiv:2410.13720); Coalition for Content Provenance and Authenticity, C2PA technical specification.
