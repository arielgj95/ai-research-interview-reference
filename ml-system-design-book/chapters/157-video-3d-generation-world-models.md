# Video and 3D generation, world models and real-time view synthesis

A generated clip can look convincing in every single frame and still be wrong. An object passes behind a tree and comes out with another colour. The camera turns around, and the room is no longer the same. So this chapter is about more than nice pictures. It is about models that must keep a scene *the same* over time, from every side, and after an action.

There are three ways to do it, and the chapter follows them in this order.

A **video model** produces a sequence of images. It has learned from very many videos how things usually look and move. Nothing in it forces two views of a room to agree.

A **3D model** produces a scene in space, for example as a surface or as a cloud of coloured blobs. A program then draws this scene from any position. All views agree, because they show the same object. But 3D training data are rare.

A **world model** also receives *actions*, such as "turn left", and predicts what is seen next. Here a nice picture is not enough. The right thing must happen after each action.

At the end we look at a system that must do this with a deadline: a video call in which the other person appears in 3D.

**What you should know.** The chapter uses diffusion and flow matching (Chapter 24), attention (Chapter 16), and cameras, neural radiance fields and Gaussian splatting (Chapter 51). The main ideas are repeated in short form where they are needed.

```python
import math
import numpy as np
from scipy.linalg import sqrtm
rng = np.random.default_rng(157)
```

## Video diffusion transformers

### First count: how large is a video?

Take a clip of 5 seconds with 24 frames per second. That is 120 frames. Each frame has 480 rows and 832 columns, and each pixel has three colour values of one byte. The clip therefore has

```math
120\cdot480\cdot832\cdot3=143{,}769{,}600\ \text{numbers},
```

about 144 MB. A transformer cannot treat each of them as one token. So nearly all video generators work in two steps. First, a network that is trained once makes the video much smaller. Then the generator works only with the small version.

### Latent video and its compression

The first network is a **video autoencoder**. Its **encoder** turns the clip into a smaller block of numbers, the **latent**. Its **decoder** turns the latent back into pixels. After generation only the decoder is needed.

The latent is still a grid. It has a time axis, rows and columns, and at each position a short list of learned numbers, called **channels**. The **stride** says how many input steps lie between two neighbouring grid positions. A common choice is a stride of 4 in time and 8 in each direction of the image, with 16 channels.

**By hand.** Our clip becomes $480/8=60$ rows and $832/8=104$ columns. In time there are 30 positions, as we will see in a moment. That gives $30\cdot60\cdot104\cdot16=2{,}995{,}200$ numbers, 48 times fewer than before. We can check the factor directly. One latent position stands for $4\cdot8\cdot8$ pixels with 3 colours, which is 768 numbers, and it stores 16. And $768/16=48$.

**Why the time axis is causal.** A layer in the encoder combines neighbouring frames. It is called **causal** if a latent position sees only its own frame and earlier ones, never later ones. This is done by the padding. A filter that is 3 frames wide gets 2 extra frames *before* the first one and none after the last one. This has two advantages. A single image can be encoded as a video with one frame, so images and videos can be used in the same training. And a long video can be encoded while it arrives.

With a stride of 4, the latent positions belong to the frames $0,4,8,\dots$ So $F$ frames give

```math
T=1+\Big\lfloor\frac{F-1}4\Big\rfloor
```

latent positions. The brackets mean "round down". For $F=120$ this is $1+\lfloor29.75\rfloor=30$. For one image it is 1.

**What goes wrong.** The number of latent positions does not say whether the last frames were seen. With 120 frames the last position belongs to frame 116. If the encoder is strictly causal, the frames 117, 118 and 119 influence nothing. A practical program repeats the last frame a few times, or uses clips of $4k+1$ frames. We will work through such a case below.

**How the autoencoder is trained.** It has to return its input, and four losses work together. An **L1 loss** compares pixels. Alone it gives blurred images, because blur is the safest guess for a fine texture. A **perceptual loss** (LPIPS) compares the features of a trained image network. An **adversarial loss** uses a second network that looks at small patches and tries to tell real from decoded ones. This brings sharp texture back. The last loss keeps the latent simple. It is either a small penalty that pulls the latent towards a standard normal distribution, as in Chapter 22, or a step that replaces each latent vector by the nearest entry of a fixed list. The second kind is called a **discrete tokenizer**. It is needed if the generator predicts tokens one after the other, as a language model does.

**Long videos in pieces.** The activations of one minute of video do not fit into memory. So the video is cut into **tiles** in space and time that overlap. Each tile is decoded alone, and the overlaps are blended. This hides the borders only if the overlap is large enough. Each output pixel depends on a certain neighbourhood of the latent, the **receptive field** of the decoder. A pixel that sees the artificial border of its tile comes out differently.

**The limit that nobody can repair later.** Encode a *real* clip and decode it again. If small letters or fast hands are destroyed by this alone, a generator that uses this autoencoder cannot draw them well either. This is the first test to run when a video model has problems with small details.

### Why the scale of the latent matters

Diffusion training mixes data with noise of size 1. "How much noise" has a meaning only compared with the size of the data. So the latents are multiplied by a fixed number that makes their standard deviation about 1. (For the first Stable Diffusion this number was $0.18215$.)

**By hand.** We use the mixture $x_t=(1-t)x_0+t\varepsilon$, where $x_0$ is the data, $\varepsilon$ is the noise, and $t$ goes from 0 (clean) to 1 (only noise). Suppose somebody forgets the scaling, and the latents have the standard deviation $0.5$. At $t=0.5$ the data part has the size $0.5\cdot0.5=0.25$ and the noise part $0.5\cdot1=0.5$. So there is twice as much noise as data. With correct latents of size 1, that happens where $t=2(1-t)$, which is $t=0.667$. The model that should train on medium noise trains on strong noise. The program gives no error message. The laboratory below confirms the $0.667$.

### More channels: better copies, harder generation

More channels keep more detail. Stable Diffusion 3 went from 4 to 16 for this reason. But the generator now has to produce more numbers, and the additional ones describe fine detail that is hard to predict. So training becomes slower.

Yao et al. (2025) call this the **reconstruction–generation dilemma**. In their method the autoencoder is also trained so that its latents resemble the features of a large pretrained vision network. The latents then have a structure that a generator learns more easily. The general lesson: judge a latent by the generator that is trained on it, and not only by how well it returns its input.

### From latent to tokens

A transformer needs a list of vectors. So the latent is cut into small blocks, called **patches**, usually 1 position in time and $2\times2$ in the image. The numbers of one patch are put into one list and multiplied by a matrix. The result is one token. With 16 channels a patch has $2\cdot2\cdot16=64$ numbers, which might become a vector of length 3,072. At the end another matrix turns each token back into 64 numbers.

Together, the autoencoder and the patches step over $8\cdot2=16$ pixels in each direction.

**By hand.** For the clip with 480 rows and 832 columns:

```math
30\cdot\frac{480}{16}\cdot\frac{832}{16}=30\cdot30\cdot52=46{,}800\ \text{tokens}.
```

One latent frame has $30\cdot52=1{,}560$ of them. At 720 rows and 1,280 columns the clip has $30\cdot45\cdot80=108{,}000$ tokens. If the length is doubled to 10 seconds, it has 216,000.

**What this costs.** In attention, each token is compared with each other token. That makes $N^2$ pairs. For each pair, one multiplication and one addition per number of the vector are needed to compute the score, and the same again to add up the values. So one layer needs about $4N^2d$ operations for vectors of length $d$, and $L$ layers need $4N^2dL$. For $N=46{,}800$, $d=3{,}072$ and $L=40$ this is $1.1\times10^{15}$. For 216,000 tokens it is $2.3\times10^{16}$. This is the attention part of *one* evaluation of the network, and a clip needs many evaluations.

This square is behind most decisions in the chapter. If the clip is twice as long, the attention costs four times as much.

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

The program refuses sizes that are not multiples of 16. It would be easy to round silently, but then some rows of the video would be missing. The frame count here is time multiplied by frame rate. A real file should be decoded and counted.

### Practice: a budget when the last frame matters

**The task.** A clip has 66 frames with 481 rows and 832 columns. The last frame, number 65, must influence the latent. No row may be cut off, because the lowest one may belong to a subtitle. Which input shape do you choose, and how many tokens does it have?

**Rows.** 481 is not a multiple of 16. The next larger one is 496. So we add 15 rows, and get $496/16=31$ rows of tokens. The width fits already: $832/16=52$.

**Time.** Without padding the latent positions belong to the frames $0,4,\dots,64$. That is 17 positions, and none of them sees frame 65. We repeat the last frame three times, so that the clip has the frames 0 to 68. Now there is a position at frame 68. That makes $1+68/4=18$ positions. One should still check that the real encoder sees frame 65 from there. It is only 3 frames back, so usually it does.

**The budget.** We need $18\cdot31\cdot52=29{,}016$ tokens. The cheap version, which cuts one row and ignores the last frame, has $17\cdot30\cdot52=26{,}520$. The number of tokens grows by 9 percent, but the number of pairs grows by $(29{,}016/26{,}520)^2=1.20$. So we pay 20 percent more attention for the edge and the end. We also store the original size, so that the added rows and frames can be cut off after decoding.

### Inside the diffusion transformer

The network that removes the noise used to be a convolutional one, the U-Net of Chapter 24. Peebles and Xie (2023) replaced it by a transformer. It is called a **diffusion transformer**, or DiT. It receives the noisy tokens, the noise level $t$ and the text, and predicts for each token the direction from data to noise.

Each block has the two usual parts, self-attention and a small feed-forward network. Three things are special.

**1. How the network learns the noise level.** The same patch must be treated differently at $t=0.9$ and at $t=0.1$. A small network receives $t$ and returns, for each channel, a scale $\gamma$, a shift $\beta$ and a **gate** $g$. Let $h$ be the token, $\mathrm{LN}$ the layer normalisation (Chapter 13), and $F$ the attention or the feed-forward part. The block computes

```math
h\leftarrow h+g\odot F\big((1+\gamma)\odot\mathrm{LN}(h)+\beta\big),
```

where $\odot$ means "multiply entry by entry". This is called **adaptive layer normalisation**.

**2. Why the gate starts at zero.** In the version **adaLN-Zero**, the last layer of the small network starts with all weights at zero. So $\gamma=\beta=g=0$, and each block returns exactly its input. The whole deep network starts as a simple "pass it on". Each block then learns a small correction.

But can something that is multiplied by zero learn at all? Look at one number. Let $h=2$, $F=1.5$ and $g=0$, so the output is $y=2$. Suppose the loss wants a larger output, and its derivative with respect to $y$ is $-0.4$. The derivative with respect to the gate is $-0.4\cdot F=-0.6$, which is not zero. The derivative with respect to a weight *inside* $F$ contains the factor $g$, so it is zero. After one step with learning rate $0.1$ the gate is $0.06$. From now on the inside learns too. So the gate opens first, and then the block behind it starts to learn. If $F$ also started at zero, nothing would ever move.

**3. How the text comes in.** The prompt is turned into vectors by a trained text encoder. One way is **cross-attention**: in an extra layer, the video tokens ask and the text tokens answer. The text itself does not change. The other way is **joint attention**, used in Stable Diffusion 3 under the name MMDiT. The text and the video tokens form one long list and attend to each other. Text and video have their own weight matrices, because they are different kinds of data. Now the text can also react to the picture. The additional cost is small if there are far more video tokens than text tokens.

**Where a token is.** Attention does not know positions by itself. Each token has a time, a row and a column. The usual method is a **rotary embedding** with three parts. One part of the vector is rotated by an angle that depends on the time, one by the row and one by the column (Chapter 153 derives it).

### Attention over everything, or in two steps

The first video models saved work with **factorised attention**. One layer connects the tokens inside each frame. The next one connects the tokens at the same place in all frames. Let $N_s$ be the number of tokens per frame and $T$ the number of latent frames.

| Kind | Each token looks at | Pairs in total |
|---|---|---|
| Full | $TN_s$ tokens | $(TN_s)^2$ |
| In two steps | $N_s+T$ tokens | $TN_s(N_s+T)$ |

**By hand.** For $T=30$ and $N_s=1{,}560$, a token looks at 46,800 others with full attention and at $1{,}560+30=1{,}590$ in two steps. That is 29 times cheaper.

**What is lost.** A ball flies from the left edge to the right edge. In the time step, a token at the left edge sees only the left edge of the other frames. The ball is no longer there. The two places are connected only by going through several layers. With full attention, the token sees the ball in every frame at once. This is why most large models since about 2024 pay for full attention, for example CogVideoX, HunyuanVideo and Wan. They make it possible with a strong autoencoder and many GPUs.

### Starting from an image model, and starting from an image

These are two different questions that sound alike.

**Using an image model.** There are more good images than good videos, and they have better captions. So a video model is usually trained on both. An image is a video with one frame. The causal autoencoder accepts it, and the transformer simply receives fewer tokens. In older models, new time layers were put into a finished image model. They began as "do nothing", with a zero at the end as above, so the image quality was kept at the start.

**Image to video.** The user gives the first frame, and the model must continue it. The usual solution is to give the network additional input channels. They contain the latent of the known frame at its position and zeros elsewhere, together with a **mask**, a channel with 1 for "known" and 0 for "to be generated". The same trick works for a known last frame, for both ends, or for the last second of an earlier clip. During training the mask is chosen at random, so one model learns all these tasks.

**What goes wrong.** Such models like to produce almost no motion. Copying the first frame is safe, and it gives a small error at every noise level. So the known frame is often blurred with a little noise in training, and the amount of motion is measured in evaluation.

### Flow matching: which noise levels to train on

Most new video models are trained with **flow matching** (Chapter 24). Take a clean latent $x_0$ and noise $\varepsilon$, mix them, and let the network predict the direction from data to noise:

```math
x_t=(1-t)x_0+t\varepsilon,\qquad\text{target}=\varepsilon-x_0 .
```

The target is the speed with which $x_t$ changes when $t$ grows. To generate, start with noise at $t=1$ and follow the predicted direction backwards in small steps to $t=0$. (Be careful: Chapter 24 and the small model below count time the other way round, with noise at 0. Both are common. Always check which one a program uses.)

In training we choose $t$ at random. Two questions decide whether this is done well.

**Which $t$ are useful?** Near $t=0$ the network sees almost the clean data. It cannot know the tiny noise, so the best answer is simple: "minus the input". Near $t=1$ it sees only noise. The best answer is simple again: "the input minus the average of all data". The interesting decisions lie between. So Stable Diffusion 3 draws a normal random number and puts it through the sigmoid function. This **logit-normal** choice gives mostly values in the middle.

**Does the same $t$ mean the same difficulty for a large video?** No. Look at the simplest image: all $n$ pixels have the same value $c$. Each pixel gets its own noise. To find $c$ from the noisy image, take the average of the pixels and divide by $1-t$. The noise in an average of $n$ independent values is smaller by the factor $\sqrt n$. So the uncertainty (standard deviation) of our estimate is

```math
\sigma(t,n)=\frac{t}{(1-t)\sqrt n} .
```

**By hand.** Take $t=0.5$. With 4 pixels it is $1/\sqrt4=0.5$. With 16 pixels it is $1/\sqrt{16}=0.25$. In the larger image the same noise hides less. The large shapes can still be seen, so the network never learns to *decide* them.

**The shift.** We look for the time $t_m$ at which an image with $m$ pixels is as uncertain as one with $n$ pixels at $t_n$. Set the two uncertainties equal and multiply by $\sqrt m$. With $\alpha=m/n$:

```math
\frac{t_m}{1-t_m}=\sqrt\alpha\thinspace\frac{t_n}{1-t_n} .
```

Call the right side $r$. From $t_m=r(1-t_m)$ we get $t_m=r/(1+r)$. Insert $r$ and multiply above and below by $1-t_n$:

```math
t_m=\frac{\sqrt\alpha\thinspace t_n}{1+(\sqrt\alpha-1)t_n} .
```

**By hand.** For 16 instead of 4 pixels, $\alpha=4$ and $\sqrt\alpha=2$. The time $0.5$ becomes $1/1.5=0.667$. Check: the uncertainty is now $0.667/(0.333\cdot4)=0.5$, the same as in the small image.

Larger pictures and longer videos must be trained, and sampled, at *noisier* times. The laboratory confirms this with random images. At $t=0.5$ the uncertainty is $0.126$ with 64 pixels and only $0.031$ with 1,024. At the shifted time $0.8$ it is $0.125$.

A real video is not one constant colour, and its pixels are not independent of each other. So the formula gives a starting value. In practice the shift is a setting that is tuned for each resolution and length.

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

A model that is trained with captions often follows them only loosely. **Classifier-free guidance** strengthens the prompt. During training, the caption is sometimes left out, so the same network also learns to generate without one. During generation we ask it twice: once without the prompt, which gives $v_\varnothing$, and once with the prompt $c$, which gives $v_c$. The difference shows what the prompt changes. We go further in that direction:

```math
\hat v=v_\varnothing+w(v_c-v_\varnothing) .
```

**By hand.** Let $v_\varnothing=1$ and $v_c=1.5$. With $w=0$ the prompt is ignored and we get 1. With $w=1$ we get $1.5$, the normal model with a prompt. With $w=3$ we get $1+3\cdot0.5=2.5$. No answer of the network was as large as this. We have left the values that the network has learned.

That is the strength and the danger. With $w>1$ the samples are pulled to places where the prompt fits *especially* well. Roughly, the method samples from $p(x)\thinspace p(c\mid x)^w$. (Only roughly. Chapter 24 shows where this is not exact.) Large $w$ gives too strong colours, too much contrast and exaggerated motion.

**In the laboratory** a small model learns three clouds of points. We ask for the cloud with its centre at $x=2$ and spreads of $0.90$ and $0.25$:

| $w$ | Points nearest to the right cloud | Centre in $x$ | Spread in $x$ and $y$ |
|---|---|---|---|
| 0 | 31.8 percent | 0.06 | 1.70 and 1.22 |
| 1 | 98.1 percent | 2.01 | 0.94 and 0.23 |
| 3 | 100 percent | 3.34 | 0.81 and 0.19 |
| 7 | 100 percent | 5.97 | 1.15 and 0.44 |

At $w=1$ the cloud is right. At $w=3$ all points hit the right cloud, but it has moved away from the others and is too narrow. At $w=7$ it lies far outside the data. If one only counted "is it the right class?", $w=7$ would look perfect.

**Repairs.** Four are common.

*Only in the middle.* Kynkäänniemi et al. (2024) found that guidance at the highest noise levels mainly reduces variety, and at the lowest it changes little. They use it only between two noise levels.

*Correct the size.* A guided prediction has a larger spread than a normal one. One can scale it back (Lin et al., 2024). Or one removes the part of the change that points in the same direction as the prediction itself, because this part mainly increases the contrast (Sadat et al., 2025).

*Separate strengths.* With a text $`c_1`$ and an image $`c_2`$, each condition can have its own $w$:

```math
\hat v=v_\varnothing+w_1\big(v_{c_1}-v_\varnothing\big)+w_2\big(v_{c_1,c_2}-v_{c_1}\big) .
```

The network must have seen all three cases in training, so the conditions are left out separately. And now there are three evaluations per step.

*Learn the result.* A second model receives $w$ as an input and is trained to give the guided answer in *one* evaluation. This **guidance distillation** halves the cost (Meng et al., 2023). It also explains why some published models have a guidance setting but no field for a negative prompt: they no longer compute the part without the prompt.

### Fewer steps, and video that starts at once

A sampler with 50 steps and guidance needs 100 evaluations of a very large network. Chapter 24 explains how a student model learns to do it in a few steps. Two families are important for video.

**Distribution matching distillation** (DMD; Yin et al., 2024). The student $G$ turns noise into a video in one or a few steps. We do not require that it copies the teacher for each noise. We only want the *distribution* of its outputs to be right.

How can one see in which direction an output should move? Use two scores. A **score** at a point is the direction in which the probability density grows fastest. The teacher, which stays fixed, gives the score $`s_\text{real}`$ of real videos. A second diffusion model is trained all the time on the outputs of the student and gives the score $`s_\text{fake}`$. The gradient for the parameters $\theta$ of the student is

```math
\nabla_\theta\approx\mathbb E\Big[\big(s_\text{fake}(x_t)-s_\text{real}(x_t)\big)\frac{\partial x_t}{\partial\theta}\Big].
```

A training step goes *against* the gradient, so the output moves along $`s_\text{real}-s_\text{fake}`$: towards real videos and away from places where the student already produces too many.

**By hand.** Let the real data be normal with mean 2 and the student's outputs normal with mean 0, both with variance 1. The score of a normal distribution with variance 1 is (mean minus $x$). At any $x$, real minus fake is $(2-x)-(0-x)=2$. Every output is pushed by the same amount to the right, until the two means agree. Then the two scores cancel, and the push is zero. With the real score alone, all outputs would run to the point 2 and all videos would be the same. The fake score keeps the variety.

**Adversarial distillation.** Here a second network judges whether the student's output looks real, as in Chapter 23. It works on the features of the teacher. DMD2 combines both ideas.

**Streaming.** A normal video model lets every frame look at every other one, also at later ones. So the first frame is ready only when the last one is. For live use the model must be **causal**. It makes a short piece, stores the keys and values of its attention, and continues with the next piece. CausVid (Yin et al., 2025) trains such a student with 4 steps from a normal teacher. The authors report a wait of about $1.3$ seconds at the start and then about 9 frames per second on one GPU. The pieces depend on earlier *generated* pieces, and this causes a problem of its own, which we treat below.

### Making attention cheaper

**Look only nearby.** Fine details depend mostly on neighbouring frames. If each token looks only at a window of 8 of the 30 latent frames, $8/30=0.27$ of the pairs remain. With 4 frames it is $0.13$. What is lost is the direct connection between distant frames. A few layers or attention heads that still see everything can carry it.

**Reuse the last step.** In two neighbouring denoising steps, many layers give almost the same output. So a program can keep the output of a block and compute it again only if a cheap test says that it has changed. The quality suffers if it waits too long. The fewer steps the sampler has, the more each step changes, and the less can be reused. So this saving and the few-step models do not simply multiply.

**Use several GPUs.** In **sequence parallelism** (Chapter 42) each GPU holds a part of the tokens, and the parts are exchanged for the attention. This does not reduce the work. It reduces the time, and it makes a long clip fit into memory.

The next block is the small guided model from the table above. In it, noise is at $t=0$ and data at $t=1$.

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

### Longer videos: why errors grow

A model is trained with clips of a few seconds. For a longer video it must continue its own output. It gets the last frames as **context** and produces the next ones, again and again. This is called **autoregressive** generation.

After some time the colours drift and the objects melt. Why? In training the context was always real video. In use it is the model's own output, with small errors that it never saw before. It trusts them and adds new ones. The difference between the two situations is called **exposure bias**.

**A model small enough to understand.** The scene does not move, so the correct next frame is the same as the last one. A frame is a list of 64 numbers. Eight directions carry the real content, with variance 1. The other 56 vary only a little, with variance $0.01$. Each new frame gets an error of size $0.05$ in each number.

*Trained on clean context.* The best rule is "copy". The size of one step's error is $\sqrt{64}\cdot0.05=0.4$. Errors of different steps are independent, so their *squares* add up. After 100 steps the size is $\sqrt{100}\cdot0.4=4$. We measure $0.40$, $1.26$ and $4.06$ after 1, 10 and 100 frames.

*Trained on context with a little noise* of size $0.1$. The rule now learns that the context can be wrong. The best estimate of a number from a noisy version multiplies it by

```math
\frac{\text{variance of the content}}{\text{variance of the content}+\text{variance of the noise}} .
```

In the 8 content directions this is $1/1.01$, almost 1. In the 56 others it is $0.01/0.02=0.5$. So the rule halves these at every step, and old errors die out there. The price is a larger error in the first step, $0.55$, because a bit of real detail is also lost. After 100 frames the error is only $2.21$.

*Trained with too much noise*, $0.3$. Now even the content is multiplied by $1/1.09=0.92$ at every step and fades away. The errors are $0.83$ after one frame and $2.99$ after 100.

So the noise is a compromise between a sharp next frame and a stable long video.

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

**Diffusion forcing** (Chen et al., 2024) builds this idea into the training. A normal video model uses one noise level for the whole clip. Here each frame $k$ gets its *own* random level $t_k$, and the model learns to clean each frame using the earlier ones, whatever their noise is:

```math
\mathcal L=\mathbb E\sum_k\big\lVert v_\theta\big(\text{frames }1\text{ to }k\text{ with their noise levels}\big)_k-(\varepsilon_k-x_{0,k})\big\rVert^2 .
```

Since all combinations occur in training, we can choose any order when we generate. All frames can be cleaned together, as in a normal model. They can be cleaned one after the other. Or there can be a staircase. For four frames the levels may be $(0,0.3,0.6,0.9)$. The first frame is finished, and the last one is only a rough plan. After the next step the staircase has moved on by one frame. Such a model also knows how to handle a context that is not perfect.

**Self Forcing** (2025) goes one step further. During training the model really generates its own context, so training and use are the same situation. This costs more, because the training must run the generator.

**Coming back to a place.** All this limits the drift, but it does not give the model a memory. If the camera leaves a room and returns after a minute, the old frames may be outside the context. Then the model invents the room again. The section on world models treats the possible memories.

### Control

A text cannot say exactly where an object should be. A user may want to give edges, a depth map, the pose of a person or a camera path.

**ControlNet** (Zhang et al., 2023) adds such an input to a finished image model. The finished model stays fixed. A copy of its first half receives the control image. The outputs of the copy are added to the features of the fixed model through layers whose weights start at **zero**. So at the start nothing changes, and the training cannot destroy the good model. It is the same trick as the gate above, and it learns for the same reason: the derivative with respect to a zero weight is its *input* times the error from above, and the input is not zero.

**Reference images.** To keep a person or a style, IP-Adapter adds a second cross-attention whose keys and values come from the reference image. Its result is added to that of the text attention, with a strength that the user can choose.

**Camera.** For each pixel, the network receives the ray on which the camera looks through this pixel. We derive this below. The training needs videos whose camera path has been estimated.

### Evaluating video generation

**Distance between distributions.** One cannot compare a generated video with "the right one", because there are many right ones. So one compares two large sets, real and generated. A trained video network turns each video into a feature vector. Each set is described by the mean $\mu$ and the covariance $\Sigma$ of its vectors. The **Fréchet video distance** (FVD) is

```math
\lVert\mu_1-\mu_2\rVert^2+\mathrm{tr}\big(\Sigma_1+\Sigma_2-2(\Sigma_1\Sigma_2)^{1/2}\big),
```

where $\mathrm{tr}$ is the sum of the diagonal entries.

**By hand.** With one feature, the formula is just $(\mu_1-\mu_2)^2+(\sigma_1-\sigma_2)^2$. Let the real videos have mean 0 and spread 1, and the generated ones mean 1 and spread 2. Then $\Sigma_1=1$ and $\Sigma_2=4$, and the distance is $1+(1+4-2\cdot2)=2$.

**It is not zero for a perfect model.** Means and covariances are estimated from a limited number of videos. In the laboratory both sets come from the *same* distribution with 64 features. The distance should be 0. It is $10.45$ with 200 samples in each set, $2.18$ with 1,000 and $0.45$ with 5,000. So a model that is tested with more videos gets a better number for free. Compare only with the same number of videos, the same feature network, the same length and the same frame rate.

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

**What the number hides.** FVD reacts strongly to the look of single frames and less to wrong motion. So one adds other tests.

*Many small scores.* VBench (Huang et al., 2024) measures separate things: does the person stay the same, is the motion smooth, is there *enough* motion, does the video follow the prompt? Read them together. A still image gets the best score for smoothness.

*Physics.* Physics-IQ (Motamed et al., 2025) shows a model the start of real recordings, 396 videos of 66 situations with falling objects, liquids, light, heat and magnets. It compares where, when and how much motion follows. According to the authors, the tested models understand little physics, and models with more realistic images are not better at it.

*Geometry.* For a moving camera, one can check whether the views fit together in space, as the next section shows. And one can move the camera away and back and compare the two frames.

*People.* In the end, people compare pairs of videos without knowing which model made them. This is slow and expensive, so the automatic scores are used every day and people for the important decisions.

## From flat images to 3D objects

### The idea of score distillation

An image model that has seen millions of chairs knows what a chair looks like from many sides. But it can only make images. Can it help us build a *3D* chair?

**Score distillation sampling**, SDS (DreamFusion, Poole et al., 2023), does it like this. Begin with a shapeless 3D scene. Choose a random camera and draw the scene. Ask the image model: "How would you change this picture so that it looks more like *a wooden chair*?" Change the scene a little in that direction. Repeat this thousands of times with other cameras. The image model itself is never changed.

**In symbols.** Let $\theta$ be all numbers that describe the 3D scene, and $x$ the image drawn from it by one camera. We add noise as in training:

```math
x_t=\alpha_tx+\sigma_t\varepsilon .
```

Here $\alpha_t$ is the share of the image and $\sigma_t$ the share of the noise. (This $\alpha_t$ has nothing to do with the opacity $\alpha_i$ used later.) The image model looks at $x_t$ and the text $y$ and guesses the noise. Its guess is $\hat\varepsilon$. We know the true noise $\varepsilon$, because we added it. The SDS gradient is

```math
\nabla_\theta=\mathbb E\Big[w(t)\thinspace(\hat\varepsilon-\varepsilon)\thinspace\frac{\partial x}{\partial\theta}\Big].
```

The last factor says how the picture changes when the scene changes. It comes from the drawing program. The number $w(t)$ is a weight for the noise level.

**By hand.** Make everything as small as possible. The "scene" is one number $\theta$, and the "picture" is the same number, $x=\theta$. The model believes that every good picture has the value 2. Take $\alpha_t=0.8$, $\sigma_t=0.6$ and $\theta=1$. We add the noise $\varepsilon=0.5$ and get $x_t=0.8\cdot1+0.6\cdot0.5=1.1$. The model believes that the clean value is 2, so for it the noise must be

```math
\hat\varepsilon=\frac{1.1-0.8\cdot2}{0.6}=-0.833 .
```

The difference is $\hat\varepsilon-\varepsilon=-0.833-0.5=-1.333$. The gradient is negative, so a step against it makes $\theta$ larger, towards 2. That is right. In general the difference is $\alpha_t(\theta-2)/\sigma_t$. The random noise has cancelled out here.

**What was left out.** The gradient of the usual training loss would contain one more factor: how the guess $\hat\varepsilon$ changes when its input changes. For that one would have to go backwards through the whole image model. This is expensive, and at small noise the factor behaves badly. SDS simply omits it and still gets a useful direction.

### What score distillation really finds

For a perfect model, $\hat\varepsilon$ is $-\sigma_t$ times the *score*, the direction in which noisy images become more probable. So SDS climbs a hill. It goes to a place with a high probability, a **mode**. It does not draw random samples.

**In the laboratory** the good values lie around $-2$ (30 percent) and around $2$ (70 percent). From 40 random starts, $\theta$ always ends near one of the two. But 47 percent of the runs end at the left one, and not 30 percent. The start decides which hill is climbed. The end points are also not exactly the centres, but about $-1.7$ and $1.9$. With much noise the two hills melt into one, and this pulls the end points inwards.

**What this means for 3D.** All four typical faults have to do with climbing.

*Little variety.* Different seeds give similar objects.

*Smooth shapes and too strong colours.* The most probable picture is not a typical picture. It has no accidental details. In addition, SDS needs very strong guidance. DreamFusion used $w=100$.

*Two faces*, also called the **Janus problem**. Each camera is asked alone. The most usual picture of a dog shows its face, so a face also appears on the back. Words such as "back view" in the prompt help a little.

*Slow.* Each object needs its own optimisation of thousands of steps.

**Variational score distillation** (ProlificDreamer, Wang et al., 2023) subtracts something better than the plain noise. A second model is trained on the pictures of the current scene, and its guess takes the place of $\varepsilon$. This is the "real minus fake" idea of DMD again. The pictures become sharper, but there are now two models to run.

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

### Generating several views together

The second way is faster. First generate several pictures of the object from different sides. Then build the 3D object from them.

This works only if the pictures show the *same* object. So they are generated together. The tokens of all $V$ views are put into one list, and the attention connects them. A token on the left side of the chair in view 1 can look at the same place in view 2 and copy its colour. The cost of this attention grows with $V^2$.

A few names. Zero-1-to-3 (2023) generates one new view from one picture and a camera movement. MVDream (2024) generates four views together from a text. CAT3D (2024) generates many views of whole scenes. SV3D (2024) uses a video model instead: the camera flies around the object, and the model has already learned from videos that an object stays the same between frames.

**The data.** For objects, one renders 3D models from many sides, for example from the Objaverse collection. These pictures fit together exactly, but they look artificial. For real scenes one uses videos such as RealEstate10K or DL3DV. The camera positions there were *estimated*. If an estimate is wrong, the model learns that views need not fit. So one tests each scene with a reconstruction and removes the bad ones.

### Telling the network where the camera is

A camera position could be given as 12 numbers. But then the network would have to compute for each pixel in which direction it looks. It is easier to give each pixel its own **ray**.

A ray starts at the camera centre $C$ and goes in the direction $d$, a vector of length 1. The pair $(C,d)$ would describe it. But there is a problem: the same line can be described by *every* point on it. The **Plücker coordinates** avoid this. They store $d$ and the **moment** $m=C\times d$. The sign $\times$ means the cross product:

```math
(a_1,a_2,a_3)\times(b_1,b_2,b_3)=(a_2b_3-a_3b_2,\ a_3b_1-a_1b_3,\ a_1b_2-a_2b_1).
```

**By hand.** Let $C=(1,0,0)$ and $d=(0,0,1)$. The camera is one metre to the right and looks forward. Then

```math
m=(0\cdot1-0\cdot0,\ 0\cdot0-1\cdot1,\ 1\cdot0-0\cdot0)=(0,-1,0).
```

Now take another point on the same ray, 5 metres in front, $P=(1,0,5)$. Then $P\times d=(0\cdot1-5\cdot0,\ 5\cdot0-1\cdot1,\ 0)=(0,-1,0)$. It is the same. This is always true, because $P=C+\lambda d$ and the cross product of $d$ with itself is zero.

So each pixel gets six numbers. They change slowly over the image, like a colour, and can be given to the network as six additional channels.

**From pixel to ray.** Let $K$ be the matrix with the focal length and the image centre, and let $R,t$ take a world point $X$ to the camera, $RX+t$ (Chapter 51). The camera centre is the point that goes to zero, $C=-R^\top t$. The direction of the pixel $(u,v)$ is $R^\top K^{-1}(u,v,1)^\top$, divided by its length. If a data set stores the matrices the other way round, from camera to world, these formulas are wrong for it. The training still runs, but the model learns nonsense. So always test the conversion with a point whose picture you know.

**What the coordinates do not tell.** They depend on the origin and on the unit of length. So one camera is usually chosen as the origin, and the scenes are scaled in a common way.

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

### Do the views fit together?

Sharp pictures can still show different objects. The geometry gives a test.

**The simplest case.** Two equal cameras stand side by side and look in the same direction. A point is seen in the first image in row 100. Then it must be in row 100 of the second image too. In which column depends on its distance, but the row is fixed. If we find it in row 103, the error is 3 pixels.

**The general case.** For any two cameras, a pixel $x_1$ in the first image is a ray in space. Seen from the second camera, this ray is a line, the **epipolar line**. The matching point must lie on it. With a $3\times3$ matrix $F$ that is computed from the two cameras (Chapter 51), and the pixels written as $(u,v,1)$, this is

```math
x_2^\top Fx_1=0 .
```

The three numbers $(a,b,c)=Fx_1$ describe the line $au+bv+c=0$. The distance of a point $(u,v)$ from it is

```math
\frac{\lvert au+bv+c\rvert}{\sqrt{a^2+b^2}} .
```

This is our error in pixels. In the simple example the line is "row equals 100": $a=0$, $b=1$, $c=-100$. For row 103 we get $\lvert103-100\rvert/1=3$.

**In the laboratory** 200 exact points have the error zero, except for rounding. If each point of the second view is moved at random by 3 pixels in each direction, the average error is $2.57$ pixels. If the points are moved by about 5 cm in space, it is $0.64$.

**What this test cannot see.** It measures only the distance *from* the line. A point that slides *along* the line has no error at all, because it could simply have another depth. In the simple example every wrong column is accepted. So one needs a third view, or a complete reconstruction.

**The test with a reconstruction.** Keep some views back. Build the 3D scene from the others and draw it from the hidden positions. Compare the result with the hidden pictures by PSNR, SSIM and LPIPS. PSNR measures the pixel error on a logarithmic scale, SSIM compares local structure, and LPIPS compares network features. Views that do not fit give a blurred scene.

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

## Reconstructing and generating shapes directly

### One pass instead of a long optimisation

Classical reconstruction starts anew for each scene and takes minutes or hours. A **feed-forward** model has learned from many scenes and gives the answer in one pass. LRM (2024) turns one picture into a radiance field. LGM and GS-LRM predict Gaussian blobs from a few views. This takes seconds or less, and it is why "first generate views, then reconstruct" is practical.

These models need known cameras. DUSt3R (Wang et al., 2024) does not. It takes two photographs and predicts for *every pixel* of both a point in space. This is called a **pointmap**. All points are given in the coordinates of the first camera. The rest follows from them. The third coordinate in the first image is its depth. Pixels of the two images whose points are close to each other show the same place. And the second camera can be computed from its pixels and their points.

### How the pointmap model is trained

**First problem: the size.** From two photographs alone, one cannot know whether one sees a room or a doll's house. So before comparing, both the predicted and the true points are divided by their average distance from the origin.

*By hand.* The true points are 2 and 4 metres away, on average 3. After the division: $0.667$ and $1.333$. A model says 4 and 8, on average 6. After the division it has the same two numbers. The error is zero, as it should be, because only the scale was different.

**Second problem: impossible pixels.** For the sky or a mirror, there is no useful answer. So the model also predicts a **confidence** $C_i>0$ for each pixel $i$. Let $\ell_i$ be the error of its point. The loss is

```math
\mathcal L=\sum_i\big(C_i\ell_i-\alpha\log C_i\big),
```

where $\alpha$ is a fixed positive number. The first part says: "A low confidence makes your error cheaper." The second part says: "But a low confidence costs something."

What is the best confidence for a given error? The derivative of one term is $\ell-\alpha/C$. It is zero for $C=\alpha/\ell$. So the best confidence is large where the error is small.

*By hand.* Let $\alpha=0.2$. For the error $0.5$ the best confidence is $0.4$, and the loss is $0.4\cdot0.5-0.2\ln0.4=0.2+0.183=0.383$. For the error $0.05$ the confidence is 4, and for the error 2 it is $0.1$. The laboratory finds the same by trying many values.

**More than two pictures.** DUSt3R is applied to pairs, and then all pairs are moved into one common frame by an optimisation. VGGT (Wang et al., 2025) receives all pictures at once. Its layers look by turns inside each picture and across all of them. It gives cameras, depth, points and tracks in one pass.

**How to compare with the truth.** The frame and the scale of the answer are arbitrary. So first find the best rotation, shift and scale (Chapter 155), and only then measure the distances. Always say that the scale was fitted. A robot that needs real metres cannot use such a number directly.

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

### Models that generate the shape itself

A **native 3D model** is a diffusion model that works directly with shapes, not with pictures. All views then agree automatically. The question is how to turn a shape into something a diffusion model can work with.

**Points.** Point-E generates a cloud of points with colours. This is simple, but there is no surface.

**A function.** Many methods describe a shape by a function in space. A common one is the **signed distance**: for each point, the distance to the surface, negative inside and positive outside. For a ball with radius 1 it is $\sqrt{x^2+y^2+z^2}-1$. The surface is where the function is zero. (Another choice is the **occupancy**: is this point inside, yes or no?)

**A set of latent vectors.** 3DShape2VecSet stores a shape as a few hundred vectors. To ask about one point, the decoder uses attention. The point asks, and the vectors answer. So one can ask at any place, as finely as one likes.

**Vectors in a sparse grid.** TRELLIS puts vectors only into the small cubes near the surface. Fine details thus have a place. Different decoders turn the same latent into a mesh, a radiance field or Gaussians.

**The weak point is the data.** There are billions of pictures but only millions of 3D objects, and many of these are poor. So one has to choose. Picture and video models know a lot about appearance but do not guarantee geometry. 3D models guarantee it but know fewer things. Many systems do both: the shape comes from a 3D model, and the colours come from an image model.

### From a function to triangles

Games and many programs need a **mesh**, a surface made of triangles. **Marching cubes** (1987) gets it from a function.

Divide the space into small cubes and compute the function at all corners. If one corner is inside (negative) and its neighbour outside (positive), the surface crosses the edge between them. Put a point there. Eight corners with two possible signs give $2^8=256$ cases. A table says for each case how to connect the points with triangles. Up to rotations and reflections, and with inside and outside exchanged, there are only 15.

**Where on the edge?** Assume that the function is a straight line between the two corners.

*By hand.* At one corner the value is $-0.2$ and at the other $0.6$. The function rises by $0.8$ in total and must rise by $0.2$ to reach zero. So the point lies at $0.2/0.8=0.25$ of the edge.

**How exact is it?** In the laboratory we take the ball with radius 1. Its true surface is $4\pi=12.566$.

| Grid points per axis | Triangles | Largest error of a corner point | Surface |
|---|---|---|---|
| 16 | 1,436 | 0.0024 | 12.465 |
| 32 | 6,380 | 0.0007 | 12.543 |
| 64 | 25,964 | 0.0002 | 12.561 |
| 128 | 105,644 | below 0.0001 | 12.565 |

Even on the coarse grid the points lie almost exactly on the ball. But the triangles between them are flat, so the surface is too small. So do not test only the points. Also test the area or the directions of the surface. Notice the price: twice as many points per axis give about four times as many triangles.

**What goes wrong.** A wall that is thinner than one cube may lie between the corners. Then all corners are outside, and the wall disappears. Sharp edges inside a cube are cut off. Other methods place one free point per cube and can keep sharp edges, for example **dual contouring**. FlexiCubes makes the placement learnable, so that a mesh can be improved by gradients.

**Colour.** At the end the mesh is cut open and laid flat, like the paper of a box. This flat map is called the **UV map**. An image model that sees the depth or the surface directions generates pictures from several sides. Their colours are written into the flat map. Places that no camera saw are filled in by the image model. If the generated pictures already contain light and shadow, these are baked into the colour, and the object looks wrong under another light.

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

## Drawing scenes with Gaussian blobs

### Three ways to store a scene

Before we go into details, here is the choice that an interviewer likes to discuss.

| | How it is stored | Drawing a picture | Good for | Weak at |
|---|---|---|---|---|
| Radiance field (NeRF) | a network that gives colour and density for each point | ask the network many times per pixel: slow | compact storage, smooth optimisation | speed, editing |
| Gaussian splatting | a list of coloured, half-transparent blobs | project, sort and blend: very fast | real-time views, easy to cut and combine | memory, exact surfaces |
| Mesh | triangles with a picture on them | what every graphics card does | games, physics, editing | hair, smoke, fuzzy things |

**Instant-NGP** is a frequent question. It is a radiance field that is made fast. Most of the information is not in the network but in tables of learned vectors at several grid sizes. A **hash function** gives each grid point a place in the table. The network behind it is tiny. So the training takes seconds to minutes instead of hours. Chapter 51 explains radiance fields, these grids and the splatting method step by step. Here we look at what is needed for large scenes and for interview questions.

### What one blob contains and how much memory it needs

A blob is a small three-dimensional Gaussian, like a soft ellipsoid. It has a position (3 numbers), a size along three axes (3), a rotation (4, a quaternion) and an opacity (1). Its colour may depend on the direction from which one looks. That is stored with 16 numbers for each of the three colours (48). The total is $3+3+4+1+48=59$.

**By hand.** A number in 32-bit precision takes 4 bytes. One million blobs take $10^6\cdot59\cdot4=236$ MB. A part of a city with 50 million takes $11.8$ GB. Training also needs the gradient and two running averages for the Adam optimiser, each as large as the blobs. So it is four times as much, about 47 GB, and the images are not yet counted.

**How large scenes are handled.** Four ideas are combined. *Divide*: cut the scene into blocks, train them on different GPUs and join them. The blocks need an overlap, and each must see the photographs that show it from outside. *Coarser far away*: use fewer and larger blobs for distant parts. *Remove*: delete blobs that contribute almost nothing. *Compress*: use fewer bits, use shared tables, or store less about the dependence on the direction. The CULTURE3D benchmark (ICCV 2025) has 20 large scenes with 41,006 drone images. Several of the tested methods ran out of memory or failed on the largest scenes.

```python
floats = 3 + 3 + 4 + 1 + 3 * 16                          # position, scale, rotation, opacity, SH degree 3
for n in (1e6, 5e7):
    print("%5.0e Gaussians x %d floats: %.1f GB in fp32" % (n, floats, n * floats * 4 / 1e9))
```

### Mixing the colours along one line of sight

Many blobs lie behind each other at one pixel. We go from the nearest to the farthest. Blob $i$ has the colour $c_i$ and at this pixel the opacity $\alpha_i$, between 0 (invisible) and 1 (nothing passes). The **transmittance** $T_i$ is the share of light from behind that still reaches the eye when we arrive at blob $i$. At the start it is $T_1=1$. Then

```math
T_{i+1}=T_i(1-\alpha_i),\qquad C=\sum_{i=1}^{n}T_i\alpha_ic_i+T_{n+1}b ,
```

where $n$ is the number of blobs and $b$ the background colour.

**By hand.** Two blobs have the opacities $0.5$ and $0.4$ and the brightness 1 and $0.5$. The background is black. The first gives $1\cdot0.5\cdot1=0.5$ and leaves $T=0.5$. The second gives $0.5\cdot0.4\cdot0.5=0.1$ and leaves $T=0.3$. The pixel has the brightness $0.6$. And 30 percent of the background would still be visible.

**Stopping early.** All colours are between 0 and 1. So whatever comes later can change the pixel by at most the remaining $T$. When $T$ is below $0.0001$, one can stop. In the laboratory this happens after 17 of 40 blobs. The difference from the full calculation is about $0.00007$. When going from back to front, one cannot stop early, because the nearest blobs come last.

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

### From a blob in space to a spot in the image

A camera with focal length $f$ (in pixels) sees the point $(x,y,z)$ at $u=fx/z$ and $v=fy/z$, where $z$ is the depth. Because of the division by $z$, the picture of a Gaussian is not exactly a Gaussian. But if the blob is small, we may replace the camera by a linear map near its centre.

How much does $u$ change if the point moves a little? If $x$ grows by a small $\Delta x$, $u$ grows by $f\Delta x/z$. If $z$ grows by $\Delta z$, $u$ changes by $-fx\Delta z/z^2$, because the derivative of $1/z$ is $-1/z^2$. All these derivatives together form the matrix

```math
J=\begin{bmatrix}f/z&0&-fx/z^2\\0&f/z&-fy/z^2\end{bmatrix}.
```

Let $\Sigma$ be the covariance matrix of the blob, which describes its size and direction. If a random displacement $\Delta$ has the covariance $\mathbb E[\Delta\Delta^\top]=\Sigma$, then $J\Delta$ has the covariance

```math
\mathbb E[J\Delta\Delta^\top J^\top]=J\Sigma J^\top .
```

This $2\times2$ matrix is the ellipse in the image.

**When is this wrong?** When $z$ changes a lot within the blob. The laboratory compares the formula with 200,000 projected points. For a blob of 2 cm at a distance of 3 m, the covariance is wrong by $0.3$ percent. For a blob of 30 cm at a distance of 1 m, it is wrong by 45 percent, and the centre is wrong by about 20 pixels. So large blobs near the camera cause errors when one walks into a scene. They should be split.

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

### How the blobs are trained

The scene is drawn from the position of a real photograph and compared with it. All 59 numbers of each blob are changed by gradient descent. For this we need derivatives. Two of them show the principle.

**The colour.** $C$ contains the term $T_i\alpha_ic_i$. So the derivative with respect to $c_i$ is $T_i\alpha_i$. A hidden or transparent blob hardly learns.

**The opacity.** It has two effects: more of the own colour, and less of what lies behind. Let $B_i$ be the colour that one would see just behind blob $i$ if blob $i$ and everything in front were removed. The part of the pixel that depends on $\alpha_i$ is $T_i[\alpha_ic_i+(1-\alpha_i)B_i]$. So

```math
\frac{\partial C}{\partial\alpha_i}=T_i(c_i-B_i).
```

*By hand.* In our example, behind the first blob one sees $B_1=0.4\cdot0.5=0.2$. The derivative is $1\cdot(1-0.2)=0.8$. Test it: with the opacity $0.6$ instead of $0.5$, the pixel becomes $0.6+0.4\cdot0.2=0.68$. It grew by $0.08$ for a change of $0.1$. That is $0.8$. If a blob has the same colour as what is behind it, the derivative is zero. Its opacity makes no difference.

**The covariance must stay valid.** If one changed the entries of $\Sigma$ freely, the matrix could stop being a covariance. A "size" could become negative. So $\Sigma=RSS^\top R^\top$ is built from a rotation $R$ and a diagonal matrix $S$ with positive sizes. Any such product is valid.

**Where do more blobs come from?** One starts with a few points and adds blobs where they are missing. This is **adaptive density control**. If a blob gets a strong push to move, averaged over many pictures, it is probably covering a place where one blob is not enough. If it is small, it is copied (*clone*). If it is large, it is replaced by two smaller ones (*split*). Blobs that are almost transparent are deleted (*prune*).

**In the laboratory** a small program draws flat blobs with PyTorch. First, the gradient of one position is compared with a small trial step: $2.008373\cdot10^{-4}$ against $2.008376\cdot10^{-4}$. Then 24 blobs learn a test picture. After 300 steps the PSNR is $18.2$ dB. Now the 24 blobs with the largest push are copied, so there are 48. After 300 more steps it is $23.4$ dB. If one starts with 48 random blobs and trains 600 steps, it is $23.8$. So here copying does not beat starting with more blobs. Its advantage is that one need not know in advance how many are needed.

**Two well-known variants.** *2D Gaussian splatting* (2024) uses flat discs instead of ellipsoids. A disc has a clear direction, so the surfaces become more exact. *Mip-Splatting* (2024) prevents flicker and thin artefacts when one zooms far in or out. It limits how fine a blob may be, compared with the resolution of the training pictures.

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

### Practice: a rendering test with known answers

Before you look at a large scene, test the program where you know the result.

**First test.** An opaque red blob lies in front of an opaque blue one. The background is black. What do you see? The red one takes all the light: $T$ becomes 0, so the pixel is pure red. If both have the opacity 0, the pixel is black.

**Second test.** A blob has its centre at $(1,0,2)$ metres. Its variances are $0.04$, $0.01$ and $0.09$ $\text{m}^2$ along the three axes. The focal length is 100 pixels. The first row of $J$ is $(100/2,\ 0,\ -100\cdot1/4)=(50,0,-25)$, the second is $(0,50,0)$. The horizontal variance is

```math
50^2\cdot0.04+25^2\cdot0.09=100+56.25=156.25\ \text{px}^2,
```

and the vertical one is $50^2\cdot0.01=25$. So the spot is $12.5$ pixels wide and 5 pixels high (one standard deviation). The uncertainty in depth makes it wider only because the blob is not in the middle of the image. For $x=0$ the third entry would be zero.

**Third test: turn the camera.** This finds errors in signs. The program compares the derivative of the image position during a small turn with $J$ times the velocity of the point. If somebody has exchanged "camera to world" and "world to camera", this test fails, although a picture might still look fine.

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

### Scenes that move

A person who speaks is not a fixed scene. There are two basic solutions. One makes a new set of blobs for *every* moment. This is simple and suits live video, but it needs much data, and the blobs flicker. Or one keeps *one* set of blobs in a rest position and learns a function that says how each blob moves at the time $t$. This saves memory and keeps the parts of the body the same over time. But it has difficulties when something new appears, for example an object taken out of a pocket.

With only one moving camera, the problem has no unique solution. A small object that moves near the camera can give the same video as a large one that moves far away. Then additional knowledge is needed, for example estimated depth, tracked points or a model of the human body.

## World models: scenes that stay and react

### What makes a world model different

A video model answers the question "What could happen next?" A **world model** answers "What happens next *if I do this*?" It receives what was seen so far and an action. It returns the next observation. In symbols, it learns

```math
p(x_{t+1}\mid x_{\le t},\ a_{\le t}),
```

where $x_t$ is the picture at time $t$, $a_t$ is the action, and $\le t$ means "everything up to $t$".

The difference is more than one extra input. Suppose that in all training videos cars brake at a red light. A video model learns "red light, then the car stops". Now ask: what happens if this car does *not* brake? This is a **counterfactual** question. The model may show a car that stops anyway, because it has never seen anything else. A world model that is used for decisions must give the right answer here too.

Such a model should have three properties.

**The scene stays.** If I turn round and turn back, the room is the same.

**The space is right.** Different views fit together. We can test this with the epipolar distance and with a reconstruction.

**The physics is plausible.** Things fall, collide and do not pass through each other.

There are several ways to improve the physics. One can add videos from a simulator, where everything is known. One can connect the pictures with a real simulation. PhysGaussian (2024), for example, moves Gaussian blobs by the laws of mechanics. Or one can check generated videos with a simulator and prefer the good ones.

(In Chapter 152 the word "world model" is used for models that predict a small inner state for planning, for example Dreamer. The question is the same. Here the prediction is a picture.)

### Reacting in real time

At 24 frames per second there are $1000/24=41.7$ ms for each frame. The model works on latent positions, and one of them stands for 4 frames. So the model has $166.7$ ms for each latent step.

This also limits how fast the scene can react. A key that is pressed just after a step has started can only affect the next one. So the compression in time, which made the video cheap, costs reaction time here. For interactive models one uses less compression in time, or a decoder that receives the action too.

The rest follows from the earlier sections. The model must be causal, so that it can start at once. It needs few denoising steps. And it needs a context with some noise in training, because it lives on its own output for minutes. GameNGen (2025) did exactly this for a classic shooter game. An agent played the game and recorded pictures and actions. A diffusion model learned the next picture from the last ones and the actions, with noise added to the context.

### How can it remember a room?

**By hand: keep everything.** One minute at 24 frames per second is 1,440 frames, or 360 latent steps. With 1,560 tokens each, that is $561{,}600$ tokens. For each of them, attention stores a key and a value in each layer. With 40 layers, 3,072 numbers per vector and 2 bytes per number this is

```math
561{,}600\cdot40\cdot2\cdot3{,}072\cdot2\approx2.76\cdot10^{11}\ \text{bytes},
```

about 276 GB. That does not fit on a normal GPU, and it is only one minute. So a real system must choose.

**A short window.** Keep the last few seconds. This is simple, but everything older is forgotten.

**Look up old pictures.** Store generated frames together with their camera position. If the camera comes back, find those frames that saw the same place, and put them into the context. This works well for a scene that does not change. If somebody opened the door in the meantime, the old picture is wrong.

**Build a 3D scene.** Turn the generated pictures into blobs or points and draw them from the new position. The model then only fills the holes. The geometry stays fixed by construction. But moving things are difficult, and an error in the reconstruction also stays.

**Compress.** Keep recent frames in full and older ones with fewer tokens. How well this works must be measured.

**An example from industry.** Google DeepMind announced Genie 3 in August 2025. According to the announcement, it generates interactive scenes with 24 frames per second at 720p, which stay consistent for a few minutes. It can remember what it has seen up to about one minute back. The model generates frame after frame, without a stored 3D scene. The announcement also names limits: few kinds of actions, difficulty with several independent agents, and only minutes of interaction. These are statements of the developer. The architecture has not been published in detail.

### Learning actions from videos without actions

Most videos on the internet show what happened but not which key was pressed. Can one learn the actions anyway?

Genie (Bruce et al., 2024) uses a simple idea. In the simplest form, an encoder sees two neighbouring frames, $x_t$ and $x_{t+1}$, and must describe the difference by *one of eight codes*. A second network gets only $x_t$ and the code and must predict $x_{t+1}$. Three bits are far too few for a whole picture. So the encoder must send what is most useful and cannot be guessed from $x_t$. In a game this is mostly what the player did. The code is called a **latent action**.

After the training the encoder is no longer needed. A person chooses one of the eight codes, and the model shows what happens.

**What goes wrong.** Nothing says that code 3 must mean "left" *everywhere*. It could mean "left" in one room and "right" in another. The second network sees the room, so it understands both. The loss is low, but nobody can play this game.

**The laboratory** makes this visible. A point lives on a board with $8\times8$ fields. What leaves on the right comes back on the left. There are five true actions: stay, up, down, left, right. The model has eight codes. We measure three things.

*The loss.* A model that knows nothing about the action can only guess among five fields. Its loss is $\ln5=1.61$.

*The purity.* For each code, count its most frequent true action. Add these counts and divide by the number of all examples. If a code is used 10 times, 6 times for "left" and 4 times for "right", it contributes 6 out of 10.

*The control.* For each action, take the code that is used most often for it. Apply it to new positions. How often does the point move in the desired way?

| Second network | Bonus for using many codes | Loss | Purity | Control for the five actions |
|---|---|---|---|---|
| sees position and code freely | no | 0.36 | 0.247 | 13 to 19 percent |
| sees position and code freely | yes | 0.28 | 0.240 | 9 to 21 percent |
| a code is always the same shift | no | 1.27 | 0.373 | two actions right, three wrong |
| a code is always the same shift | yes | 0.03 | 1.000 | 100 percent for all |

The first two rows have a good loss, but the codes have no fixed meaning. A purity of about $0.24$ is hardly better than chance, which is about one in five. In the last two rows the second network is limited. A code can only choose a shift that is the same on the whole board. Now a code *must* mean one movement. But without the bonus, the encoder used only two codes in our run. With both, everything works.

The lesson is general. **A low prediction error does not show that the actions are controllable.** One must fix a code, apply it in many places, and look.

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

### Can one trust a world model as a simulator?

One would like to test a robot in the model instead of in the real kitchen. The question is then not "Does it look real?" but "Would I make the same decision?" Four tests help.

**1. Same start, different actions.** Take one situation and two action sequences, for example "push the cup" and "do not push". In reality the cup moves in one case only. Does the model show the same difference? A model that ignores the action can still make beautiful videos, and an average picture error hardly notices it.

**2. The same ranking.** Run several robot programs, good and bad, in the model and in reality.

*By hand.* Three programs succeed in reality in 80, 60 and 40 percent of the trials. In the model they succeed in 90, 75 and 50 percent. The numbers are 10 to 15 points too high, but the order is right. This model can be used to choose the best program. It cannot be used to say how reliable the program is. If the model said 90, 50 and 70, it would choose the first program correctly, but the order of the other two would be wrong.

**3. Longer and longer.** Compare after 1, 5 and 20 seconds, because small errors grow.

**4. Attack it.** Train a program *inside* the model. It will search for places where the model is wrong, for example a cup that jumps into the hand. Then test it in reality. A large gap shows such errors (Chapter 152 calls this model exploitation).

Rare and dangerous events need a test of their own. If they are missing in the training videos, the model does not know them.

**Must one predict pixels at all?** No. V-JEPA 2-AC (Chapter 153) predicts features and not pictures. It need not guess how each leaf moves, and that saves effort for planning. But one cannot look at its predictions directly, and it cannot replace a camera in a test.

## Being present at a distance

**Telepresence** means a video call in which the other person appears in three dimensions and in life size. Google's Project Starline, now Google Beam, is an example. Several cameras film a person. A special display shows each eye of the viewer its own picture. If the viewer moves the head, the view changes.

The task is view synthesis from few cameras, but with a deadline.

**The time.** For a natural conversation, about 100 to 150 ms from the camera to the display are a common goal. The network takes a part of it that we cannot change. *By hand:* let the goal be 120 ms and the network need 50 ms. Then 70 ms remain. If the camera needs 17 ms, the encoder and decoder 10 ms each and the display 11 ms, 22 ms remain for the reconstruction and the drawing. Drawing itself must also keep up with the display, for example $11.1$ ms per picture at 90 pictures per second, and it must draw two eyes.

**What should be sent?** There are two ways.

*Send pictures.* Three cameras deliver colour and depth, with $1{,}280\times720$ pixels and 30 pictures per second. That is $3\cdot2\cdot1{,}280\cdot720\cdot30=165.9$ million pixels per second. A video encoder may need about $0.1$ bit per pixel, a rough assumption. This gives $16.6$ megabit per second. The receiver must then build the views.

*Send blobs.* 100,000 blobs for each moment, with 14 numbers of 8 bits (one simple colour instead of the 48 numbers), 30 times per second, are $100{,}000\cdot14\cdot8\cdot30=336$ megabit per second. That is 20 times as much. So blobs are useful for sending only with strong compression, if only changes are sent, or with far fewer blobs. The advantage is that the receiver only has to draw.

**Quality.** We are very sensitive to errors in faces. A small error at an eye disturbs more than a large one at the wall. So faces, hair and hands are measured separately, and people judge the result. Wrong pictures of a real person are also a question of honesty: a system should not invent an expression that the person did not have. If a part is not visible, it is better to show it blurred than to invent it.

Chapter 156 treats the time budget, the synchronisation of the cameras and the programs on the GPU.

## Training at scale

### The data

A large video model learns from up to hundreds of millions of clips. Most of the work is in preparing them.

First, long videos are *cut* at the changes of scene. Otherwise the model learns that a kitchen can suddenly become a beach. Then clips are *filtered*: no still pictures, no subtitles or logos, no extreme shaking. *Duplicates* are removed, because the model would learn them by heart. Then each clip gets a detailed *description* by a vision-language model (Chapter 158). The original titles, such as "My holiday 2019", say almost nothing about the content. For camera control one also estimates the camera path and removes the clips for which this fails. And one must have the right to use the videos.

Training goes from easy to difficult: first images, then short small videos, then longer and larger ones. The cheap examples teach what things look like, and the expensive ones only have to add motion and detail. The large model is divided over many GPUs (Chapter 41), and the long token lists as well (Chapter 42). Reading and decoding videos is often the slowest part, so many teams store the finished latents.

### What it costs

Let us estimate the training of a model with $P=10^{10}$ parameters on $10^8$ clips with $N=46{,}800$ tokens each.

**The weights.** Each weight is used once per token, with one multiplication and one addition: $2PN$ operations forward. The backward pass costs about twice as much. Together this is $6PN=2.8\cdot10^{15}$ per clip.

**The attention.** We found $4N^2dL$ for the forward pass. With the backward pass it is three times as much, $12N^2dL=3.2\cdot10^{15}$ for $d=3{,}072$ and $L=40$.

**Together** this is $6.0\cdot10^{15}$ per clip and $6.0\cdot10^{23}$ for all clips. If one GPU really does $4\cdot10^{14}$ operations per second, we need $1.5\cdot10^9$ seconds, or about 419,000 GPU hours. With 1,000 GPUs that would be about 17 days. Failed attempts and tests come on top.

**The effect of small clips.** At half the height and half the width a clip has a quarter of the tokens. The weights then cost $1/4$ and the attention $1/16$. The two parts are 46.5 and 53.5 percent of the full cost. So a small clip costs $0.465/4+0.535/16=0.150$ of a large one. If 70 percent of the clips are small, the total is $0.3+0.7\cdot0.150=0.40$. The plan is thus $2.5$ times cheaper with the same number of clips.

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
rgbd = 3 * 2 * 1280 * 720 * 30 * 0.1 / 1e6                                # three cameras, colour and depth, assumed 0.1 bit/px after video coding
gauss = 100_000 * 14 * 1 * 30 * 8 / 1e6                                     # 100k Gaussians x 14 attributes x 8 bits, 30 fps, uncompressed
print("telepresence bandwidth: 3 coded RGB-D streams about %.0f Mb/s; 100k Gaussians per frame at 8 bits/attribute uncompressed %.0f Mb/s"
      % (rgbd, gauss))
```

## Worked design 1: a text-to-video service

**The task.** "Design a service that turns a text into a video of 5 seconds at 720p." A course on system design uses a task of this kind (see the practice section).

**First the questions.** How many videos per day? How long may a user wait? Is there sound? May users show real people? We assume 100,000 videos per day, a waiting time of about half a minute, no sound, and no videos of real persons without their consent.

**The way of a request.** The text is checked for forbidden content. A language model turns the short text into a detailed description, like those used in training. The request waits in a queue. The generator produces the latent, and the decoder turns it into frames. An optional second model increases the resolution. The result is checked again, marked as generated, compressed and stored. The user receives a message. Because generation takes a while, the interface must not keep a connection open for it. It returns a job number at once.

**The calculation.** A clip has $108{,}000$ tokens. One evaluation of our model costs $2PN+4N^2dL=2.16\cdot10^{15}+5.73\cdot10^{15}=7.89\cdot10^{15}$ operations. With 50 steps and guidance we need 100 evaluations, $7.89\cdot10^{17}$. At $4\cdot10^{14}$ per second this takes $1{,}973$ seconds, or 33 minutes on one GPU. For 100,000 clips per day we would need

```math
\frac{100{,}000\cdot1{,}973}{86{,}400}=2{,}284\ \text{GPUs},
```

all busy day and night. With a student that needs 4 evaluations, a clip takes $78.9$ GPU seconds, and $91.4$ GPUs are enough on average. If the busiest hour has three times the average load, and we plan with 70 percent use, we need $91.4\cdot3/0.7=391$. So distillation is not a small improvement. It decides whether the service is possible.

**The waiting time.** A user should not wait 79 seconds. If 8 GPUs work together on one clip, with 80 percent efficiency, it takes $78.9/(8\cdot0.8)=12.3$ seconds. The total number of GPU seconds becomes larger by $1/0.8$, so we also need more GPUs: about 489. Speed for one user costs capacity for all.

**Storage.** At 8 megabit per second, 5 seconds are 5 MB. That is 500 GB per day. If each clip is watched ten times, 5 TB per day must be sent, on average 463 megabit per second. This is easy compared with the generation.

**Quality and safety.** We test with a fixed list of prompts: following the text, motion, faces, hands, writing. People compare the old and the new version. In operation we watch failed jobs, waiting times, rejected requests, complaints, and how often users generate again. A mark in the picture and signed information in the file show that the video is generated (Chapter 93).

**What breaks first.** A long queue in the evening. So paying users or short jobs may have their own queue, and a preview with low resolution can come first. Also dangerous: the decoder needs much memory for a moment. So it runs in tiles or on other machines.

## Worked design 2: from one photograph to a 3D room

**The task.** A user takes one photograph of a room and wants to look around in it in real time.

**What is known and what is invented.** The photograph shows only one side. What is behind the sofa must be *invented*. This is fine for a game and dangerous for a robot or for measuring furniture. The product must say so. The true size is also not known from the picture alone. It needs a learned guess or a known object.

**The steps.** First, a feed-forward model estimates the depth and the camera. The visible part becomes a first 3D scene. Second, we plan a camera path and draw the scene from the new positions. There are holes where the photograph saw nothing. Third, a video model with camera input (Plücker coordinates) fills the holes. It sees the photograph and the picture with the holes, so that the known parts stay fixed. Fourth, we test whether the new pictures fit together, with the epipolar distance and a trial reconstruction. Bad ones are generated again. Fifth, a feed-forward model turns all pictures into blobs, and a short optimisation improves them. Sixth, the blobs are compressed and sent to the device.

**The tests.** Take real rooms that were photographed from many sides. Give the system one picture. Near the first position the result must agree with the real pictures, measured by PSNR, SSIM, LPIPS and depth. Far away it cannot agree exactly, since it was invented. There one asks other questions: does it look possible, do the views agree, do people like it? Report the results by distance from the first camera and by kind of room: narrow, large, with mirrors.

**What goes wrong.** Mirrors and windows look like deeper rooms. The errors grow along a long path. So one generates distant key views first and then fills in the views between them.

## Interview questions with model answers

**"Why do video diffusion models use latent spaces and transformers?"** Five seconds at 480p are about 144 million numbers. That is too many. So an autoencoder makes the video smaller, typically by 4 in time and 8 in each direction of the image. It is trained once, and the generator only sees the latent. A transformer then connects all places and times, so an object can be followed even if it moves fast. The weak point is the cost of attention, which grows with the square of the number of tokens. Our clip has 46,800 tokens, and a clip twice as long costs four times the attention. And the autoencoder sets a limit: if it destroys small letters, the generator cannot save them.

**"What does score distillation optimise, and what are its failure modes?"** It changes a 3D scene until its pictures look probable to an image model. It uses the difference between the noise the model predicts and the noise we added. This means climbing to a mode, not sampling. So we get little variety, smooth shapes and too strong colours, also because the guidance is very high. Each view is judged alone, so a face can appear on the back. Better are variational score distillation, or generating several views together and reconstructing from them.

**"How do you condition a diffusion model on the camera?"** I give each pixel its ray in Plücker coordinates, the direction $d$ and the moment $C\times d$. These six numbers describe the ray and not a special point on it. They change smoothly over the image and are added as channels. I choose one camera as the origin and a common scale. Then I test the matrices with a known point, because exchanging "camera to world" and "world to camera" is the most common error. An alternative is one vector per view for the relative camera position, or attention that only looks along epipolar lines.

**"How do you measure whether generated views are consistent?"** I find matching points and measure their distance from the epipolar line. That is fast, but it does not see errors along the line. So I also reconstruct the scene from some views and draw the views I kept back. If the pictures are sharp and the reconstruction is blurred, the views disagree. I also report how many points could be matched, because a blurred video may simply have few matches.

**"Why is the Fréchet video distance hard to compare between papers?"** It depends on the network that computes the features, on the number of videos, on the length, the frame rate and the resolution. It is also too large for few samples. In our small test it is $10.45$ for 200 samples and $0.45$ for 5,000, although both sets come from the same distribution. So I compute the baseline again with my own protocol. And I add tests for motion and physics, because the distance mostly reacts to appearance.

**"What limits Gaussian splatting at the scale of a city?"** First the memory. A blob has 59 numbers. 50 million blobs need $11.8$ GB, and with gradients and Adam about 47 GB. Then the drawing of many tiny distant blobs, and the differences between photographs taken at other times of day. I divide the scene into blocks with overlap, use coarser blobs far away, delete useless ones and compress the rest. I look especially at the borders between the blocks.

**"What are NeRF, Instant-NGP and Gaussian splatting, and when would you use which?"** All three learn a scene from photographs with known cameras. A NeRF is a network that gives colour and density for a point in space. One pixel needs many queries, so it is slow. Instant-NGP keeps this principle, but it stores most of the information in tables of vectors at several grid sizes, found by a hash function. So the network can be tiny, and training takes minutes or less. Gaussian splatting stores the scene as blobs. It projects, sorts and blends them, so there are no queries in empty space, and drawing is real time. I use splatting for fast viewing, a mesh for physics and games, and a field if I need a compact model or a smooth function for a surface.

**"How would you turn an image model into a video model?"** I put the images of a clip into a latent with a causal video encoder. An image then is a video with one frame. In the transformer I let the tokens of all frames see each other and extend the positions by time. Or, if that is too expensive, I add layers that connect only the times, and start them so that they do nothing at first. I train with images and videos together, because images are more plentiful and have better captions. For image-to-video I add the known first frame and a mask as extra channels.

**"What is the difference between a video generator and a world model?"** The world model must react correctly to actions, also to those that are rare in the data. A video generator can be very good and still ignore the action. I test this with pairs: the same start, two different actions. Then I test the memory by returning to a place, and the drift over long times. If it should replace a simulator, I check that it ranks robot programs in the same order as reality.

**"Why not simply use a longer context for memory?"** Because it is too large. One minute has 360 latent steps with 1,560 tokens each, over half a million tokens. The stored keys and values would need about 276 GB with 40 layers and vectors of length 3,072. So I keep a short window and add a memory. It is either old pictures that are found by the camera position, or a 3D scene. The first is flexible, the second is geometrically exact.

## Hard interview questions with worked answers

**Q1. "Each generated view is sharp, but the 3D reconstruction is blurred. Find the cause and fix it."** I first test the reconstruction with *real* or rendered views and the same cameras. If this is blurred too, the cameras or the program are wrong. If it is sharp, the generated views disagree. I confirm it with epipolar distances. Then I look for a pattern. Are neighbouring views good and opposite ones bad? Then the attention between the views is too weak, or too few views were generated together. Is the error the same everywhere? Then I check the camera input. I also lower the guidance, because it pushes each view to its own favourite picture. As a safety net, I reject sets that fail a trial reconstruction. The success is measured on views that were kept back, not by the sharpness of single pictures.

**Q2. "Double the length of the videos with the same training budget."** Twice the length means twice the tokens. The cost of the weights doubles, and the attention becomes four times as large. With our numbers, 46.5 percent weights and 53.5 percent attention, a long clip costs $2\cdot0.465+4\cdot0.535=3.07$ times as much. So I would train mostly on short clips and only a small part on long ones. I would limit most layers to a window in time and keep some layers global. Or I would train the model to continue a video from a noisy context. More compression in time is also possible, but it makes fast motion worse. Then I test the consistency between the first and the last second, not only the quality of single frames.

**Q3. "Objects in our videos pass through each other. How do you improve and measure this?"** First a test: a list of scenes with collisions, falling and containers, with real recordings where possible. People answer simple questions, for example "Does the ball go through the wall?" Then I search for the cause. Very fast objects may be a problem of the compression in time. I check this by encoding and decoding a *real* collision. If the autoencoder already blurs it, more training of the generator will not help. If not, I add videos with clear contacts, also from a simulator, and let the model predict depth together with colour. Afterwards one can fine-tune with preferences for correct videos. I must watch the amount of motion, since the easiest way to avoid collisions is that nothing moves.

**Q4. "Reduce a telepresence system from six cameras to two, without losing hands and hair."** I say first that two cameras see less, so some parts must come from knowledge or from earlier frames. A model trained on many people predicts the 3D shape from two views. Frames from the past fill parts that are hidden now, but they must be moved to the present pose. A short recording at the beginning can teach the look of this person. I compare with the six cameras: use two as input and the other four as truth. I report hands, hair and face separately and measure the complete delay. If a hand is hidden, I show it soft rather than invent fingers. If the results for hands are not good enough, I say that a third camera is the better solution.

**Q5. "A paper claims better 3D generation because of a higher CLIP score. What else do you want to know?"** The CLIP score says that a picture fits the text. A flat object with a bright texture can have a high score. I want to see the shape without colour, the agreement between the views, the variety over several seeds, and a comparison by people with an uncertainty range. I also ask how many attempts were needed, whether the examples were selected, and how long one object takes. If the paper optimised CLIP features directly, the score is not an independent test at all.

**Q6. "We trained at 256 pixels and fine-tuned at 1,024. The texture is good, but the layout makes no sense."** With 16 times as many pixels, the same noise level hides much less of the large shapes. The uncertainty is $t/((1-t)\sqrt n)$, so it is 4 times smaller. The model rarely sees inputs in which the layout is really unknown. During generation, however, it must decide the layout. I shift the noise levels: with $\sqrt\alpha=4$, $t=0.5$ becomes $4\cdot0.5/(1+3\cdot0.5)=0.8$. I use the shift in training and in the sampler and tune it with a validation set. I also check that the latents have the same scale as before, because a wrong scale acts like another shift.

**Q7. "With guidance 7 the colours are too strong, with 3 the text is not followed."** Guidance goes beyond what the model has learned. In our small test the centre moves from $2.0$ to $6.0$ at $w=7$. First I try cheap repairs in the sampler: guidance only for medium noise levels, and a correction of the size or removal of the parallel part. I plot how well the text is followed against variety and colour, for each variant and several values of $w$, since a single number hides the exchange. If the text is still not followed at moderate $w$, the normal model with $w=1$ is weak. Then better captions and a better text encoder are the real solution.

**Q8. "The video is good for ten seconds, then the colours drift and objects melt."** The model was trained on real context and now lives on its own. Small errors are passed on. In our experiment they grow from $0.40$ to $4.06$ in 100 steps, like a random walk. I confirm this with a test: give it real context at each step. If the quality stays good, the drift comes from its own output. Then I train with a noisy context, with a different noise level for each frame, or with context that the model generated. For memory I keep the first frame or key frames in the context. I measure the quality as a function of time and never only as an average.

**Q9. "Our splatting scene is sharp from the training positions, but has floating spots and blur when we walk in."** The spots hang in the air and explain something in only one or two photographs, for example a reflection. From these positions they look right. Nearby, large blobs also break the linear projection. Our blob of 30 cm at 1 m has an error of 45 percent in its covariance and 20 pixels in its centre. I first look at the training photographs: is this region seen from many sides? More pictures help most. Then I use depth as an additional guide, delete spots that few cameras support, limit the size of the blobs and split large ones. If the blur appears only when zooming, I use the filter of Mip-Splatting. To test this I keep back whole *regions* of camera positions. Single pictures between the others are too easy.

**Q10. "Our latent action model predicts well, but code 3 goes left in one room and right in another."** The loss does not forbid this. The network sees the room and can interpret the code differently. In our experiment, the free network has the good loss $0.36$, but the most used code gives the right movement in only 13 to 19 percent of the cases. I must make consistent codes the only good solution. The effect of a code should be computed locally and in the same way at all places, for example by convolutions. The list of codes stays small, and an additional term makes the model use them all. If I have a few videos with real actions, I use them to fix the meaning. And I test directly: the same code in many unseen rooms.

**Q11. "The meshes look faceted and thin parts are missing. Where is the error?"** I test the parts separately. First I give the extraction an exact function, for example of a ball. On a grid with 16 points it already loses $0.8$ percent of the area, only because of flat triangles. Then I take a real mesh with thin parts, encode and decode it without the generator. If the parts are missing here, the latent or the grid is too coarse. If they are present, the generator does not produce them. For the extraction I use a finer grid near the surface, or a method that can place points inside a cell. For the latent I need more vectors near thin parts and training points close to the surface.

**Q12. "You want to test warehouse robots in a learned world model. How do you show that this is valid?"** I define the decision first: choosing the better of two programs, or proving safety? For choosing, I take perhaps ten programs from bad to good and run them in the model and in the warehouse. I compare the rankings, with an uncertainty range, because each real success rate comes from a limited number of trials. I also compare after different times and for pairs of actions. Then I train a program against the model and test it in reality to find errors that can be exploited. For safety this is not enough. Rare events must be tested in other ways. If the warehouse or the robot changes, the comparison must be repeated.

## Exercises

**Exercise 157.1.** A video VAE compresses time by 4 and space by 8 with a causal first frame, and the DiT uses 1 by 2 by 2 patches. How many tokens does a 4-second 512 by 512 video at 16 fps produce?

*Solution.* The clip has $4\cdot16=64$ frames. The first latent position belongs to frame 0, and then there is one for each full group of 4 more frames: $1+\lfloor63/4\rfloor=1+15=16$. Each latent frame has $512/8=64$ rows and columns. Patches of $2\times2$ make $32\cdot32=1{,}024$ tokens from it. Together there are $16\cdot1{,}024=16{,}384$ tokens. The last position belongs to frame 60, so one should check whether the encoder uses the frames 61 to 63.

**Exercise 157.2.** Under Gaussian corruption, derive the score written in terms of an exact denoiser's predicted noise. Then explain which expectation removes the sampled noise from the score distillation gradient.

*Solution.* Let $X$ be the clean data, $E$ standard normal noise that does not depend on $X$, and $Y=\alpha_tX+\sigma_tE$ with $\sigma_t>0$.

*First for one known image.* If $X=x$ is fixed, $Y$ is normal with mean $\alpha_tx$ and variance $\sigma_t^2$ in each entry. The logarithm of its density is $-\lVert y-\alpha_tx\rVert^2/(2\sigma_t^2)$ plus a constant. Its gradient with respect to $y$ is $-(y-\alpha_tx)/\sigma_t^2$. Since $y-\alpha_tx=\sigma_t\varepsilon$, this is $-\varepsilon/\sigma_t$.

*Then for all images.* The density of $Y$ is an average over the images, $p(y)=\int p(y\mid x)\thinspace p(x)\thinspace dx$. Use $\nabla p(y\mid x)=p(y\mid x)\nabla\log p(y\mid x)$ and divide by $p(y)$:

```math
\nabla\log p(y)=\int\frac{p(y\mid x)p(x)}{p(y)}\thinspace\nabla\log p(y\mid x)\thinspace dx=-\frac1{\sigma_t}\mathbb E[E\mid Y=y] .
```

The fraction is the probability of $x$ when $y$ is known (Bayes). So the score is the average of the scores for single images. A perfect noise predictor returns exactly this average noise, $\hat\varepsilon(y)=\mathbb E[E\mid Y=y]$. So the score is $-\hat\varepsilon(y)/\sigma_t$.

*In score distillation* the rendered image $x$ is fixed, and the noise $\varepsilon$ is drawn anew. In the gradient we have $\hat\varepsilon-\varepsilon$. The average of $\varepsilon$ over these draws is zero, and the factor $\partial x/\partial\theta$ does not depend on the noise. So $-\varepsilon$ does not change the average gradient. It only makes single steps less noisy, as our example showed. What remains is $\hat\varepsilon$, which is $-\sigma_t$ times the score. A step against the gradient therefore goes to a higher probability. This optimises one scene. Different starts can end at different modes, and how often a mode is reached says nothing about its probability.

**Exercise 157.3.** Prove that the Plücker moment $m=P\times d$ is the same for every point $P$ on the ray.

*Solution.* Every point on the ray is $P=C+\lambda d$ with some number $\lambda$. The cross product may be taken for each part of a sum: $P\times d=C\times d+\lambda(d\times d)$. The cross product of a vector with itself is zero. So $P\times d=C\times d$, whatever $\lambda$ is.

**Exercise 157.4.** Estimate training memory for 30 million Gaussians with Adam in 32-bit precision.

*Solution.* One copy of the parameters needs $30\cdot10^6\cdot59\cdot4=7.08\cdot10^9$ bytes, about $7.1$ GB. The gradients need the same, and Adam stores two averages of the same size. That is four copies, $28.3$ GB, and the images and the memory for drawing are not yet counted. So a GPU with 24 GB is not enough. One divides the scene, stores less colour detail, or keeps a part in the memory of the computer.

**Exercise 157.5.** Why does front-to-back compositing allow early termination but back-to-front does not?

*Solution.* From front to back, we know at each moment the share $T$ of light that can still arrive. It never grows. All colours lie between 0 and 1, so everything that comes later changes the pixel by at most $T$. If $T$ is very small, we can stop. From back to front, the nearest blobs come last, and an opaque one in front can replace everything calculated before. So we cannot know that we are finished.

**Exercise 157.6.** Derive the resolution-dependent timestep shift from the requirement that a constant image's content be equally uncertain at $n$ and $m$ pixels.

*Solution.* In each pixel we see $x_t=(1-t)c+t\varepsilon$. Take the average over $n$ pixels and divide by $1-t$. The result is $c$ plus the average noise times $t/(1-t)$. An average of $n$ independent values with variance 1 has the standard deviation $1/\sqrt n$. So the uncertainty is $t/((1-t)\sqrt n)$.

Now demand the same uncertainty for $m$ pixels at the time $t_m$ and for $n$ pixels at $t_n$:

```math
\frac{t_m}{(1-t_m)\sqrt m}=\frac{t_n}{(1-t_n)\sqrt n} .
```

Multiply by $\sqrt m$ and write $\alpha=m/n$. The right side becomes $r=\sqrt\alpha\thinspace t_n/(1-t_n)$. From $t_m=r(1-t_m)$ follows $t_m=r/(1+r)$. Multiply above and below by $1-t_n$: $t_m=\sqrt\alpha\thinspace t_n/(1-t_n+\sqrt\alpha\thinspace t_n)=\sqrt\alpha\thinspace t_n/(1+(\sqrt\alpha-1)t_n)$. As a check, $\alpha=1$ gives $t_m=t_n$.

**Exercise 157.7.** Show that adaLN-Zero makes each DiT block the identity at initialisation, and explain why that helps training.

*Solution.* Each part of a block computes $h+g\odot F(\cdot)$. The gate $g$ comes from a linear layer whose weights and bias are zero at the start. So $g=0$, and the output is $h$. If every block returns its input, so does the whole chain.

This helps for two reasons. The signal and the gradient pass through many layers without being changed by random matrices. And each block begins with a small correction instead of a large random one. The learning can start, because the derivative with respect to the gate is $F(\cdot)$ times the derivative of the loss with respect to the output. $F$ is not zero, since its own weights are random. (In the first step the output layer of a DiT is often also zero. Then only this layer learns at first, the gates follow in the next step, and the inside of the blocks after that.)

**Exercise 157.8.** For the confidence-weighted loss $C\ell-\alpha\log C$, find the optimal confidence and the loss at the optimum, and explain what happens if $\alpha$ is too small.

*Solution.* The derivative of $C\ell-\alpha\log C$ with respect to $C$ is $\ell-\alpha/C$. It is zero at $C=\alpha/\ell$. The second derivative $\alpha/C^2$ is positive, so this is a minimum. Insert it: $C\ell=\alpha$, and the loss is $\alpha-\alpha\log(\alpha/\ell)=\alpha(1+\log\ell-\log\alpha)$.

A large error thus enters only through its logarithm. An error that is ten times as large adds only $\alpha\log10=2.3\alpha$. So hard pixels do not dominate the training. If $\alpha$ is very small, a low confidence costs almost nothing. The network reports a low confidence nearly everywhere, the errors are multiplied by tiny numbers, and it has little reason to improve the points. So $\alpha$ says how much the model must try on difficult pixels.

**Exercise 157.9.** Derive $\partial C/\partial\alpha_i$ for front-to-back compositing and explain the sign of each term.

*Solution.* The blobs in front of $i$ do not depend on $\alpha_i$. All others receive the light $T_i$. Blob $i$ adds $T_i\alpha_ic_i$. Behind it the light is $T_i(1-\alpha_i)$. Let $B_i$ be the colour that one would see behind blob $i$ with full light. Then everything behind adds $T_i(1-\alpha_i)B_i$. The sum is $T_i[\alpha_ic_i+(1-\alpha_i)B_i]$, and its derivative is $T_ic_i-T_iB_i=T_i(c_i-B_i)$.

The first part is positive: more opacity shows more of the own colour. The second is negative: it hides more of what is behind. If both colours are equal, the opacity does not matter. We never divided by $1-\alpha_i$, so the formula also holds for a completely opaque blob.

**Exercise 157.10.** Two conditions $c_1$ (text) and $c_2$ (reference image) are to be guided with separate scales. Write the guided prediction and state what the training procedure must provide.

*Solution.* Go step by step: from no condition to the text, and from the text to text and image. Each step has its own strength:

```math
\hat v=v_\varnothing+w_1\big(v_{c_1}-v_\varnothing\big)+w_2\big(v_{c_1,c_2}-v_{c_1}\big) .
```

Check: for $w_1=w_2=1$ everything cancels except $`v_{c_1,c_2}`$, the normal model with both conditions. Roughly, the samples come from $`p(x)\thinspace p(c_1\mid x)^{w_1}p(c_2\mid x,c_1)^{w_2}`$. The network must give three answers: without a condition, with the text alone, and with both. So in training the image must sometimes be left out alone, and sometimes both together. When generating, each step needs three evaluations, unless a student has learned the result.

**Exercise 157.11.** A video DiT processes 30 latent frames of 1,560 tokens each. What fraction of full-attention pairs does a temporal window of $\pm2$ latent frames (5 frames) keep, and what does it lose?

*Solution.* With full attention a token looks at $30\cdot1{,}560$ tokens. With the window it looks at 5 frames, so at $5\cdot1{,}560$. The share is $5/30=0.17$. (At the first and last frames it is a little less, because there are no neighbours on one side.)

Distant frames are no longer connected directly. In each layer, information can travel 2 frames further. After $L$ layers it can travel $2L$ frames, so frame 1 can influence frame 30 after 15 layers, but only through many intermediate steps. A few layers or heads that see everything repair this at a small cost.

### More practice, from easy to hard

Some of these exercises follow published sources. Exercises 157.12 and 157.27 use the task ["Design a text-to-video generation system"](https://www.educative.io/courses/generative-ai-system-design/design-a-text-to-video-generation-system) from a course for interview preparation. Exercise 157.14 follows a question about Instant-NGP and Gaussian splatting in a [candidate report about an interview at Meta](https://www.glassdoor.co.in/Interview/Meta-Interview-E40772-RVW85861511.htm). We could read only the search extract of that report, not the page. Exercises 157.26 and 157.28 take their subjects, long consistent videos and correct effects of actions, from a [job advertisement for world models](https://www.careerbuilder.com/job-details/research-engineer-scientist-all-levels-world-models-san-jose-ca--de6232cb-1569-4b09-9fa1-c8c893eae04b), again read as a search extract, and from an [interview about Runway's models](https://latent.space/p/runway). We found no larger public list of questions that candidates report for video generation. We cannot check who really asked them. The wording, the numbers, the planted errors and all solutions here are ours.

**Exercise 157.12 (easy).** A video model uses a causal autoencoder with a stride of 6 in time and 8 in each direction of the image, and patches of $1\times2\times2$. A clip has 163 frames with 480 rows and 848 columns. How many tokens does it have? Compare the number of attention pairs with the 46,800 tokens of our clip.

*Solution.* In time there are $1+162/6=28$ positions. The division has no remainder, so the last frame is really used. The image gives $480/16=30$ rows and $848/16=53$ columns. Together $28\cdot30\cdot53=44{,}520$ tokens. The course names the same number for the open model Mochi 1. The number of pairs is $(44{,}520/46{,}800)^2=0.905$ of ours, so about 10 percent less.

**Exercise 157.13 (easy).** Autoencoder A has the strides 4, 8, 8 and 16 channels, and the transformer then uses patches of $1\times2\times2$. Autoencoder B has the strides 8, 16, 16 and 64 channels, and the patches have the size 1. How much smaller than the pixels is each latent? Which one gives fewer tokens? What would you test before choosing B?

*Solution.* A stores 16 numbers for $4\cdot8\cdot8\cdot3=768$, so it is 48 times smaller. B stores 64 for $8\cdot16\cdot16\cdot3=6{,}144$, so it is 96 times smaller. In the image, both step over 16 pixels per token. In time, B needs only half as many tokens for a long clip, so about a quarter of the attention. But one position of B stands for 8 frames. I would encode and decode real clips with fast hands, small letters and scene details, and compare. Then I would train a small generator on both, because 64 channels may be harder to generate. For an interactive model, 8 frames per position also make the reaction slower.

**Exercise 157.14 (easy).** "What is Instant-NGP, and what is Gaussian splatting?" Answer in a few sentences. Then choose a method for (a) a virtual walk through a flat on a web page, (b) an object for a game with collisions, and (c) a small file that describes a scene and need not be drawn fast.

*Solution.* Both learn a scene from photographs with known cameras. Instant-NGP is a radiance field: for a point in space it gives colour and density. It looks up learned vectors in tables at several grid sizes, using a hash function, and a tiny network turns them into the answer. Therefore it learns much faster than the first NeRF. To draw a pixel, it must still ask at many points along the ray. Gaussian splatting stores a list of soft coloured blobs. It projects them into the image, sorts them by depth and blends them. No question is wasted on empty space, so it draws in real time, but it needs more memory.

For (a) I take splatting, with compressed blobs. For (b) I take a mesh, because collisions need a surface; it can be computed from a signed distance or from flat splats. For (c) a radiance field with a small network is a good choice, because it is compact.

**Exercise 157.15 (easy).** Three blobs lie behind each other, from near to far. Their opacities are $0.6$, $0.5$ and $0.9$, their brightness is $0.2$, $1$ and $0.5$. The background has the brightness 1. Compute the pixel. How wrong can the pixel be if we stop after the second blob and use black for the rest?

*Solution.* The transmittance is $1$, then $0.4$, then $0.4\cdot0.5=0.2$, then $0.2\cdot0.1=0.02$. The contributions are $1\cdot0.6\cdot0.2=0.12$, $0.4\cdot0.5\cdot1=0.2$, $0.2\cdot0.9\cdot0.5=0.09$ and $0.02\cdot1=0.02$ from the background. The pixel is $0.43$. After two blobs we have $0.32$. What is missing is at most the remaining transmittance, $0.2$. The real error is $0.09+0.02=0.11$.

**Exercise 157.16 (easy).** Two equal cameras stand $0.1$ m apart, side by side, and look in the same direction. The focal length is 500 pixels. A point at depth $z$ moves by $500\cdot0.1/z$ pixels to the left between the first and the second image. A true point is 2 m away and has the position (row 100, column 300) in the first image. Where should it be in the second? A generated second view shows it at (100, 280). What is the epipolar error? What is wrong?

*Solution.* The shift is $50/2=25$ pixels, so the point belongs at (100, 275). The epipolar line is "row 100". The generated point lies on it, so its epipolar error is 0. But a shift of 20 pixels means a depth of $50/20=2.5$ m. The point is half a metre too far away, and this test cannot see it. A third view shows it if that camera is moved up, for example, because a wrong depth then gives a wrong row. Known depth or a reconstruction with a view that was kept back also shows it.

**Exercise 157.17 (medium).** Use the small example of score distillation: $x=\theta$, the model believes in the value 2, $\alpha_t=0.8$, $\sigma_t=0.6$. Now $\theta=3$ and the noise is $\varepsilon=-0.5$. Compute the gradient with $w(t)=1$ and one step with learning rate $0.1$. After how many steps is $\theta$ closer than $0.05$ to 2?

*Solution.* The noisy value is $0.8\cdot3+0.6\cdot(-0.5)=2.1$. The model guesses the noise $(2.1-1.6)/0.6=0.833$. The gradient is $0.833-(-0.5)=1.333$. The step gives $\theta=3-0.133=2.867$.

In general the gradient is $0.8(\theta-2)/0.6=\frac43(\theta-2)$, whatever the noise is. So each step multiplies the distance from 2 by $1-0.1\cdot\frac43=0.8667$. We need $0.8667^k<0.05$. Take logarithms: $k>\ln0.05/\ln0.8667=20.9$. So 21 steps are enough. All starts end at the same value 2. This is a small picture of the missing variety.

**Exercise 157.18 (medium).** The network answers $v_\varnothing=(1,0)$ without and $v_c=(1.2,0.5)$ with the prompt. (a) Compute the guided answer for $w=3$ and its length. (b) Scale it to the length of $v_c$. (c) Instead, write it as $v_c$ plus an additional change, and remove from this change the part that is parallel to $v_c$.

*Solution.* (a) The difference is $(0.2,0.5)$. So $\hat v=(1,0)+3\cdot(0.2,0.5)=(1.6,1.5)$. Its length is $\sqrt{2.56+2.25}=2.193$. The length of $v_c$ is $\sqrt{1.44+0.25}=1.3$, so the guided answer is 69 percent longer.

(b) Multiply by $1.3/2.193=0.593$. The result is $(0.948,0.889)$. The direction is still that of the guided answer.

(c) The change is $\hat v-v_c=(0.4,1.0)$. Its scalar product with $v_c$ is $0.48+0.5=0.98$. Divided by the squared length $1.69$ this is $0.580$. So the parallel part is $0.580\cdot(1.2,0.5)=(0.696,0.290)$. What remains of the change is $(-0.296,0.710)$. The answer is $(1.2,0.5)+(-0.296,0.710)=(0.904,1.210)$, with length $1.511$. It is still a little longer than $v_c$, but much shorter than before.

**Exercise 157.19 (medium).** We use one feature, "amount of motion". Real videos have mean 5 and spread 3. Model A has mean 5 and spread 2, model B has mean 6 and spread 3. Compute the Fréchet distances. Which model is better?

*Solution.* With one feature the distance is $(\mu_1-\mu_2)^2+(\sigma_1-\sigma_2)^2$. Model A gets $0+1=1$, and B gets $1+0=1$. The numbers are equal, but the faults are different. A has the right average but too little variety. B has the right variety, but all videos move a little too much. So the distance alone cannot say what to repair. One needs separate measures, and the purpose decides which fault is worse.

**Exercise 157.20 (medium).** A video model passes on the error of the last frame, multiplied by $a$, and adds a new independent error with standard deviation $s=0.05$. How large is the error after many frames for $a=0.5$? What happens for $a=1$?

*Solution.* Variances of independent errors add, and a factor $a$ multiplies a variance by $a^2$. So $V_{k+1}=a^2V_k+s^2$. When nothing changes any more, $V=a^2V+s^2$, and therefore $V=s^2/(1-a^2)$. For $a=0.5$ this is $0.0025/0.75=0.00333$, a standard deviation of $0.0577$. The error stays only 15 percent above that of one step.

For $a=1$ there is no such limit. After $k$ frames $V=ks^2$. After 100 frames the standard deviation is $10\cdot0.05=0.5$, and it grows on like $\sqrt k$. This is why training with a noisy context helps: it teaches the model a factor below 1 in those directions that contain no important content.

**Exercise 157.21 (medium).** A streaming model produces pieces of 3 latent positions, each for 4 frames, at 24 frames per second. A denoising step takes 90 ms and the decoder 60 ms per piece. Does the model keep up with 4 steps? What if it needs guidance with two evaluations? How long can a user wait for the effect of a key?

*Solution.* One piece has 12 frames and lasts $12/24=500$ ms. The calculation takes $4\cdot90+60=420$ ms. This is fast enough, with 80 ms left. With two evaluations per step it is $8\cdot90+60=780$ ms, too slow: only $12/0.78=15.4$ frames per second. So the guidance should be put into the student by distillation.

Suppose a new piece is started every 500 ms. A key pressed just after a start waits almost 500 ms for the next one, and this needs 420 ms. So up to 920 ms pass before the first new frame, plus the display. For a game this is far too slow. One latent position per piece would reduce the waiting to at most 167 ms, but then the calculation must also finish within 167 ms.

**Exercise 157.22 (medium).** In distribution matching, let the real data be normal with mean 0 and variance 1, and the outputs of the student normal with mean 0 and variance 4. In which direction is an output at $x=2$ pushed? What happens if one uses only the real score?

*Solution.* The score of a normal distribution with mean 0 and variance $\sigma^2$ is $-x/\sigma^2$. The real score at 2 is $-2$, the fake one is $-0.5$. The push is real minus fake, $-2-(-0.5)=-1.5$, so inwards. In general it is $-0.75x$. All outputs move towards the middle, and the variance falls. When it reaches 1, the two scores are equal and the push is zero.

With the real score alone the push is $-x$. It becomes zero only at $x=0$. So all outputs would end at 0, and the variety would be lost.

**Exercise 157.23 (medium).** (a) A square cell has the function values $-1$ at $(0,0)$, $1$ at $(1,0)$, $1$ at $(0,1)$ and $3$ at $(1,1)$. Where does the marching method put its points, and what does it draw? (b) A wall fills the space from $x=0.42$ to $x=0.48$. The grid has points at $0.4$ and $0.5$. What happens, and what helps?

*Solution.* (a) Only the corner $(0,0)$ is inside. On the lower edge the function goes from $-1$ to $1$, so the zero lies in the middle, at $(0.5,0)$. In the same way there is a point at $(0,0.5)$. The method connects them by a line. Here this is even exact, because the values belong to the function $2x+2y-1$, which is zero exactly on that line.

(b) The signed distance is $+0.02$ at both grid points, since both lie outside. There is no change of sign, so the wall disappears. A finer grid helps, with a spacing below the thickness $0.06$; then at least one point always lies inside. One may refine only near the surface. The small value $0.02$ is itself a warning: it says that a surface is much nearer than the size of the cell.

**Exercise 157.24 (medium).** A blob has its centre at $(0.5,0,1)$ m and the variances $0.01$, $0.01$ and $0.04$ $\text{m}^2$. The focal length is 200 pixels. Compute the spot in the image. Would you trust the result?

*Solution.* The first row of $J$ is $(200,0,-200\cdot0.5/1)=(200,0,-100)$, the second $(0,200,0)$. The horizontal variance is $200^2\cdot0.01+100^2\cdot0.04=400+400=800$, so the standard deviation is $28.3$ pixels. The vertical one is $\sqrt{400}=20$ pixels. Half of the horizontal variance comes from the depth.

I would not trust it much. The standard deviation in depth is $0.2$ m at a distance of 1 m. So the blob reaches from about $0.6$ to $1.4$ m within two standard deviations, and $1/z$ is far from a straight line there. The blob should be split.

**Exercise 157.25 (medium).** The following function should blend blobs from front to back. It runs without an error message. Find the two mistakes.

```python
def blend_with_bugs(depth, alpha, colour, background):
    order = np.argsort(-depth)
    light, pixel = 1.0, 0.0
    for i in order:
        light *= 1 - alpha[i]
        pixel += light * alpha[i] * colour[i]
    return pixel + light * background
```

*Solution.* First, `argsort(-depth)` puts the farthest blob first, but the loop needs the nearest first. Second, `light` is reduced *before* the blob is added, so each blob hides itself. An opaque blob would be invisible. Test with one opaque red blob: the pixel must be red, but this function gives 0. A second test with two opaque blobs of different colour finds the wrong order.

```python
def blend_front_to_back(depth, alpha, colour, background):
    light, pixel = 1.0, 0.0
    for i in np.argsort(depth):
        pixel += light * alpha[i] * colour[i]
        light *= 1 - alpha[i]
    return pixel + light * background

def test_blending():
    one = lambda f, a, c, b=0.0: f(np.arange(1.0, len(a) + 1), np.array(a), np.array(c), b)
    assert one(blend_with_bugs, [1.0], [0.7]) == 0.0                       # the opaque blob has disappeared
    assert one(blend_front_to_back, [1.0], [0.7]) == 0.7
    assert one(blend_front_to_back, [1.0, 1.0], [0.7, 0.2]) == 0.7         # the near one hides the far one
    assert np.isclose(one(blend_front_to_back, [.6, .5, .9], [.2, 1, .5], 1.0), 0.43)

test_blending()
```

**Exercise 157.26 (hard).** An interactive model has 40 layers and vectors with 3,072 numbers. It produces 6 latent positions per second with 1,560 tokens each and stores keys and values with 2 bytes per number. 60 GB are free for them. How many seconds can it remember? The user walks through a house for three minutes and comes back to the first room. Design a memory.

*Solution.* One token needs $40\cdot2\cdot3{,}072\cdot2=491{,}520$ bytes. One latent position needs 1,560 times as much, $0.767$ GB. So $60/0.767=78.2$, and 78 positions fit. That is 13 seconds.

I divide the space. 66 positions, 11 seconds, are for the recent past, so that motion stays smooth. 12 are for old key frames. While the user walks, I store a compressed frame and its camera position on the disk or in normal memory whenever the view has changed enough. Before each piece I choose the 12 frames that saw most of what is visible now. For this I need their positions, directions and approximate depth, because a wall may lie between two near cameras. The model must learn this in training, from videos in which the camera returns.

The danger is a change. If the user has moved a chair, an old frame shows it at the old place. So newer frames of the same place get priority, and the model is told how old each frame is. For the test, I let the camera go away for 10, 60 and 180 seconds and return. I compare the first and last picture of the room, with and without changes in between. A baseline without the old frames shows how much the memory helps. Storing with 1 byte per number would double the space, but one must test whether the quality suffers.

**Exercise 157.27 (hard).** A text-to-video service makes 20,000 clips per day at 480p with 46,800 tokens. The model has $10^{10}$ parameters, 40 layers and vectors of length 3,072. It uses 4 steps with guidance. One GPU does $4\cdot10^{14}$ operations per second. The busiest hour has four times the average load, and at most 70 percent of the capacity should be used. How many GPUs are needed? Your manager wants to halve the number. What do you suggest?

*Solution.* One evaluation costs $2\cdot10^{10}\cdot46{,}800=9.36\cdot10^{14}$ for the weights and $4\cdot46{,}800^2\cdot3{,}072\cdot40=1.077\cdot10^{15}$ for the attention, together $2.01\cdot10^{15}$. Guidance doubles the 4 steps to 8 evaluations, $1.61\cdot10^{16}$. That takes $40.3$ seconds. On average $20{,}000\cdot40.3/86{,}400=9.3$ GPUs are busy. For the busiest hour with reserve we need $9.3\cdot4/0.7=53.2$, so 54.

The first proposal is guidance distillation. It halves the evaluations, so 27 GPUs are enough. The quality must be compared by people, at the same prompts. The second is to spread the load. If users who need no quick answer accept a delay of some hours, the peak becomes smaller, and at twice the average instead of four times one also needs only half. The third is a preview at a quarter of the tokens, so that rejected ideas cost less. I would not simply raise the use from 70 to 100 percent, because then the queue grows at every small disturbance. This calculation leaves out the decoder, the text model and the checks, so I would measure the real time before buying anything.

**Exercise 157.28 (hard).** Three robot programs were tested 100 times each. In reality they succeed in 70, 60 and 50 percent of the trials, in a world model in 85, 65 and 70 percent. How many pairs are ordered correctly? Can one conclude that the model gets the last pair wrong? How many real trials would settle this pair?

*Solution.* There are three pairs. The first program is better than both others in both tests, so two pairs are right. For the second and the third, the model says the opposite of the real test. So 2 of 3 pairs agree.

But the real numbers are uncertain too. A success rate $p$ from $n$ trials has the variance $p(1-p)/n$. For the difference we add: $(0.24+0.25)/100=0.0049$, a standard error of $0.07$. The measured difference is $0.10$, only $1.43$ standard errors. That may well be chance. We cannot say that the model is wrong here.

To detect a true difference of $0.10$ with 80 percent probability at the usual 5 percent level, the difference must be $1.96+0.84=2.8$ standard errors. So $n=0.49\cdot2.8^2/0.1^2=384$, rounded, trials for each program. It is cheaper to include clearly bad and clearly good programs, because then the order in reality is certain. Using the same start positions for all programs also reduces the noise.

**Exercise 157.29 (hard).** A telepresence system sends blobs. A full frame has 100,000 blobs with 14 numbers of 8 bits, at 30 frames per second. Somebody proposes to send only the 10 percent that have changed, each with a number of 17 bits that says which blob it is. How many megabit per second are needed? How few blobs may change so that this beats the $16.6$ megabit per second of coded pictures? What breaks if one packet is lost?

*Solution.* 17 bits are enough, because $2^{17}=131{,}072$ is larger than 100,000. One changed blob needs $14\cdot8+17=129$ bits. So we get $10{,}000\cdot129\cdot30=38.7$ megabit per second instead of 336. The break-even point is at $16.6\cdot10^6/(129\cdot30)\approx4{,}290$ blobs, about $4.3$ percent.

If a packet is lost, the receiver keeps old values, and all later changes build on a wrong state, if they are sent as differences. So one sends the new values and not differences, and from time to time a complete frame, or a part of it in each frame. A complete frame has $11.2$ megabit. If it is sent once per second, it adds as much per second. Also, if the head turns, almost all blobs change at once. It is better to send the motion of the head as one rotation and only the rest as single changes. The bandwidth at the worst moment counts, not the average.

**Exercise 157.30 (hard).** A latent action model has two codes. In room 1, code 1 is used 10 times for "left" and code 2 is used 10 times for "right". In room 2 it is the other way round. Compute the purity over both rooms and for each room. How good are the predictions? How well can a player go left with code 1? Change the model.

*Solution.* Over both rooms, code 1 has 10 times "left" and 10 times "right", and so has code 2. The purity is $(10+10)/40=0.5$. In each single room it is 1. The predicting network sees the room and knows what the code means there, so its predictions can be perfect. But a player who always presses code 1 for "left" is right only in half of the cases, no better than a coin.

So the prediction error cannot find this fault, and the purity must be computed over many rooms together. The network that uses the code should not know in which room it is. It may see only the neighbourhood of each place, and the code should shift the content in the same way everywhere. A few examples with known actions would fix the meaning directly. Then test new rooms that were not used in training, with each code in each room.

**Exercise 157.31 (hard).** A camera-conditioned video model produces good videos, but it ignores the requested camera path. How do you search for the cause?

*Solution.* I begin with the test itself. I estimate the camera path from *real* videos whose path is known. If the estimate is bad here, my measurement is the problem.

Then the input. I take a known 3D point, project it with the stored matrices and look whether it lies on the right pixel. This finds exchanged matrices, a wrong axis direction and a wrong scale. A rotation can be right while the movement is wrong. Then the unit of length probably differs between the scenes.

Next, does the network use the input at all? I keep the noise and the text fixed and change only the path. If the output stays the same, the signal does not arrive. The new layers may have received no gradient, or their gate may still be zero. If it arrives but too weakly, I look at the data. Most videos may have almost no camera motion, or the text already says "the camera moves left", so the network never needed the path. Then I choose more clips with strong and varied motion, leave out the text more often, and use guidance for the camera alone.

I also try to train on ten clips until they are learned by heart. If even this fails, the error is in the program and not in the amount of data. Finally I report the errors of rotation and translation separately, on paths that were not used in training.

**Exercise 157.32 (hard).** Training on clips of the present length costs 1 unit per clip, of which $0.465$ are for the weights and $0.535$ for the attention. The budget grows by 50 percent, with the same number of clips. Which share of the clips can have the double length? How does the answer change if the long clips use a window that keeps half of the attention pairs?

*Solution.* A long clip has twice the tokens. It costs $2\cdot0.465+4\cdot0.535=3.07$. If the share $f$ is long, the total is $(1-f)+3.07f=1+2.07f$. This may be $1.5$, so $f=0.5/2.07=0.242$. About 24 percent.

With the window, the attention of a long clip costs half, $2\cdot0.535=1.07$. The clip costs $0.93+1.07=2.00$. Now $1+f=1.5$, so half of the clips can be long. Whether this is better is a question for an experiment. With a window, the first and the last second no longer see each other directly. I would compare the two plans at equal cost and test consistency over the whole length.

### Check the small calculations of this chapter

This block recomputes the numbers of the hand examples in the text and the exercises.

```python
def check_hand_numbers():
    near = lambda a, b, tol=6e-4: np.testing.assert_allclose(a, b, atol=tol, rtol=0)
    ln, sq = np.log, np.sqrt
    # sizes, tokens and attention
    assert 120 * 480 * 832 * 3 == 143_769_600 and 30 * 60 * 104 * 16 == 2_995_200 and 143_769_600 // 2_995_200 == 48
    tok = lambda frames, h, w, st=4: (1 + (frames - 1) // st) * (h // 16) * (w // 16)
    assert [tok(120, 480, 832), tok(120, 720, 1280), tok(240, 720, 1280), tok(69, 496, 832), tok(66, 480, 832)] == [46_800, 108_000, 216_000, 29_016, 26_520]
    assert tok(163, 480, 848, 6) == 44_520 and tok(64, 512, 512) == 16_384
    att = lambda n: 4 * n ** 2 * 3072 * 40
    near([att(46_800) / 1e15, att(216_000) / 1e16, (29_016 / 26_520) ** 2, (44_520 / 46_800) ** 2, 46_800 / 1_590], [1.08, 2.29, 1.197, .905, 29.4], .04)
    near([8 * 16 * 16 * 3 / 64, 1.5 * -.4, .1 * .6], [96, -.6, .06])
    # noise levels, guidance, distillation, exposure
    shift = lambda t, a: sq(a) * t / (1 + (sq(a) - 1) * t)
    near([shift(.5, 4), shift(.5, 16), shift(.5, 4) / (1 - shift(.5, 4)) / 4], [.667, .8, .5])
    v0, vc = np.array([1., 0]), np.array([1.2, .5]); g = v0 + 3 * (vc - v0); d = g - vc
    par = d @ vc / (vc @ vc) * vc; size = np.linalg.norm
    near(g, [1.6, 1.5]); near([size(g), size(vc), size(g) / size(vc), size(vc + d - par)], [2.193, 1.3, 1.687, 1.511])
    near(g * size(vc) / size(g), [.948, .889]); near(par, [.696, .290]); near(vc + d - par, [.904, 1.210])
    sds = lambda th, e: ((.8 * th + .6 * e) - .8 * 2) / .6 - e
    near([sds(1, .5), sds(3, -.5), 3 - .1 * sds(3, -.5), ln(.05) / ln(1 - .1 * 4 / 3)], [-1.333, 1.333, 2.867, 20.93], .005)
    near([1 + 1 + 4 - 4, -2 + .5, sq(.05 ** 2 / .75), 1 / 1.01, .01 / .02, 1 / 1.09], [2, -1.5, .0577, .990, .5, .917])
    # geometry and drawing
    C, r = np.array([1., 0, 0]), np.array([0., 0, 1]); near(np.cross(C, r), [0, -1, 0]); near(np.cross(C + 5 * r, r), [0, -1, 0])
    near([50 / 2, 50 / 20, .2 / .8, .4 * .5 - .2 * ln(.4), .2 / .05, .2 / 2], [25, 2.5, .25, .383, 4, .1])
    near([1 - 12.465 / (4 * np.pi), 59 * 4 / 1e3, 50 * 59 * 4 / 1e3, 4 * 50 * 59 * 4 / 1e3, 4 * 30 * 59 * 4 / 1e3], [.008, .236, 11.8, 47.2, 28.3], .03)
    near([.5 + .5 * .4 * .5, (.6 + .4 * .2 - .6) / .1, .12 + .2 + .09 + .02], [.6, .8, .43])
    spot = lambda x, z, f, var: np.diag((J := np.array([[f / z, 0, -f * x / z ** 2], [0, f / z, 0]])) @ np.diag(var) @ J.T)
    near(spot(1, 2, 100, [.04, .01, .09]), [156.25, 25]); near(spot(.5, 1, 200, [.01, .01, .04]), [800, 400])
    # world models, telepresence, cost
    per_tok = 40 * 2 * 3072 * 2; per_pos = per_tok * 1560
    near([360 * per_pos / 1e9, per_pos / 1e9, 60e9 / per_pos, 1000 / 24, 4000 / 24, ln(5)], [276.0, .767, 78.25, 41.67, 166.67, 1.609], .04)
    near([3 * 2 * 1280 * 720 * 30 / 1e6, 3 * 2 * 1280 * 720 * 30 * .1 / 1e6, 100_000 * 14 * 8 * 30 / 1e6, 10_000 * 129 * 30 / 1e6], [165.9, 16.6, 336, 38.7], .04)
    near([16.5888e6 / (129 * 30), 100_000 * 112 / 1e6, 12 / .78, 4 * 90 + 60], [4287, 11.2, 15.4, 420], .7)
    dense, attn = 6 * 1e10 * 46_800, 3 * att(46_800); share = dense / (dense + attn)
    near([share, share / 4 + (1 - share) / 16, .3 + .7 * .150, 2 * share + 4 * (1 - share), .5 / 2.07], [.465, .150, .405, 3.07, .242], .002)
    near([(dense + attn) * 1e8 / 4e14 / 3600 / 1e3, 419e3 / 1000 / 24], [419, 17.5], .5)
    once = lambda n: (2e10 * n + att(n)) / 4e14
    big, small = once(108_000), once(46_800)
    near([100 * big, 100 * big * 1e5 / 86_400, 4 * big, 4 * big * 1e5 / 86_400, 4 * big * 1e5 / 86_400 * 3 / .7], [1973, 2284, 78.9, 91.4, 391.5], .4)
    near([4 * big / 6.4, 391.5 / .8, 5e12 * 8 / 86_400 / 1e6], [12.3, 489, 463], .5)
    near([8 * small, 20_000 * 8 * small / 86_400, 20_000 * 8 * small / 86_400 * 4 / .7], [40.3, 9.3, 53.2], .06)
    near([sq(.49 / 100), .1 / sq(.49 / 100), .49 * 2.8 ** 2 / .01], [.07, 1.43, 384], .2)
    print("all small calculations agree with the text")

check_hand_numbers()
```

## Fundamentals and follow-up

### Multi-view generation

**Fundamentals.** A generator produces two crisp views of one object, but a detail appears on opposite physical sides between views. What property failed?

**Follow-up.** Propose a small evaluation for geometric consistency separate from per-frame visual quality.

### Worked solutions

**Fundamentals.** The generated views disagree about the same object's geometry or appearance under the expected camera motion.

**Follow-up.** Use known camera poses, identifiable landmarks or synthetic ground truth, and a matched set of rendered views. Measure reprojection agreement or correspondence consistency across viewpoints while clearly defining visibility. Report per-frame quality separately so sharp images with inconsistent geometry are distinguishable from blurry but consistent sequences.

## Further reading

William Peebles and Saining Xie, "Scalable diffusion models with transformers" (ICCV 2023); Patrick Esser et al., "Scaling rectified flow transformers for high-resolution image synthesis" (ICML 2024); Andreas Blattmann et al., "Stable video diffusion" (2023); Zhuoyi Yang et al., "CogVideoX" (ICLR 2025); Weijie Kong et al., "HunyuanVideo" (2024); Wan Team, "Wan: open and advanced large-scale video generative models" (2025); Boyuan Chen et al., "Diffusion forcing" (NeurIPS 2024); Thomas Unterthiner et al., "Towards accurate generative models of video" (FVD, 2018); Min Jin Chong and David Forsyth, "Effectively unbiased FID and Inception score and where to find them" (CVPR 2020); Ziqi Huang et al., "VBench" (CVPR 2024); Ben Poole et al., "DreamFusion" (ICLR 2023); Zhengyi Wang et al., "ProlificDreamer" (NeurIPS 2023); Ruoshi Liu et al., "Zero-1-to-3" (ICCV 2023); Yichun Shi et al., "MVDream" (ICLR 2024); Ruiqi Gao et al., "CAT3D" (NeurIPS 2024); Vikram Voleti et al., "SV3D" (ECCV 2024); Hao He et al., "CameraCtrl" (2024); Yicong Hong et al., "LRM" (ICLR 2024); Jiaxiang Tang et al., "LGM" (ECCV 2024); Kai Zhang et al., "GS-LRM" (ECCV 2024); Shuzhe Wang et al., "DUSt3R" (CVPR 2024); Jianyuan Wang et al., "VGGT" (CVPR 2025); Alex Nichol et al., "Point-E" (2022); Heewoo Jun and Alex Nichol, "Shap-E" (2023); Biao Zhang et al., "3DShape2VecSet" (SIGGRAPH 2023); Jianfeng Xiang et al., "Structured 3D latents" (TRELLIS, CVPR 2025); Matt Deitke et al., "Objaverse" (CVPR 2023); Bernhard Kerbl et al., "3D Gaussian splatting for real-time radiance field rendering" (SIGGRAPH 2023); Zehao Yu et al., "Mip-Splatting" (CVPR 2024); Yang Liu et al., "CityGaussian" (ECCV 2024); the CULTURE3D dataset paper (ICCV 2025); Tianyi Xie et al., "PhysGaussian" (CVPR 2024); Jake Bruce et al., "Genie" (ICML 2024); Dani Valevski et al., "Diffusion models are real-time game engines" (ICLR 2025); Jason Lawrence et al., "Project Starline: a high-fidelity telepresence system" (SIGGRAPH Asia 2021); Tinghui Zhou et al., "Stereo magnification" (RealEstate10K, SIGGRAPH 2018); Lu Ling et al., "DL3DV-10K" (CVPR 2024). On autoencoders and training: Jingfeng Yao, Bin Yang and Xinggang Wang, "Reconstruction vs. generation: taming optimization dilemma in latent diffusion models" (VA-VAE, CVPR 2025). On guidance: Tuomas Kynkäänniemi et al., "Applying guidance in a limited interval improves sample and distribution quality in diffusion models" (NeurIPS 2024); Shanchuan Lin et al., "Common diffusion noise schedules and sample steps are flawed" (WACV 2024); Seyedmorteza Sadat et al., "Eliminating oversaturation and artifacts of high guidance scales in diffusion models" (ICLR 2025); Chenlin Meng et al., "On distillation of guided diffusion models" (CVPR 2023). On few-step and causal generation: Tianwei Yin et al., "One-step diffusion with distribution matching distillation" (CVPR 2024), "Improved distribution matching distillation for fast image synthesis" (DMD2, NeurIPS 2024) and "From slow bidirectional to fast autoregressive video diffusion models" (CausVid, arXiv:2412.07772, CVPR 2025); "Self Forcing: bridging the train-test gap in autoregressive video diffusion" (arXiv:2506.08009, 2025; from the abstract); Axel Sauer et al., "Adversarial diffusion distillation" (2023). On control: Lvmin Zhang, Anyi Rao and Maneesh Agrawala, "Adding conditional control to text-to-image diffusion models" (ControlNet, ICCV 2023); Hu Ye et al., "IP-Adapter" (2023). On physics evaluation: Saman Motamed et al., "Do generative video models understand physical principles?" (Physics-IQ, arXiv:2501.09038, 2025). On 3D decoding: William Lorensen and Harvey Cline, "Marching cubes" (SIGGRAPH 1987); Tianchang Shen et al., "Flexible isosurface extraction for gradient-based mesh optimization" (FlexiCubes, SIGGRAPH 2023); Binbin Huang et al., "2D Gaussian splatting for geometrically accurate radiance fields" (SIGGRAPH 2024); Matthias Zwicker et al., "EWA splatting" (IEEE TVCG 2002). On world models: Google DeepMind, ["Genie 3: a new frontier for world models"](https://deepmind.google/discover/blog/genie-3-a-new-frontier-for-world-models/) (announcement of August 2025; the numbers in the text are those of the developer). Chapters 24, 25, 42, 51, 93, 153, 155 and 156 develop related topics.

For the beginnings of video diffusion and for fast radiance fields: Jonathan Ho et al., "Video diffusion models" (arXiv:2204.03458, 2022); Thomas Müller et al., "Instant neural graphics primitives with a multiresolution hash encoding" (SIGGRAPH 2022).
