# Multimodal and generative media systems

Tilda makes ceramic mugs and sells them on a small website. It is November. She opens a service called Atelier, uploads four photos of her newest mug, and writes: “My mug on a snowy window sill, morning light, with the words WARM UP above it.” After some seconds she sees four pictures. The second one is lovely. But the mug is blue, and this week she wants to sell the red one. So she writes: “Make the mug red. Leave everything else as it is.” And then: “Now a short video, steam rising from the mug.”

These are three small sentences, and each one is a different problem for the people who run Atelier. The first asks for a new picture that must obey a text, contain readable letters, and show one particular mug that the model has never seen. The second asks for a change, and above all for *no* change everywhere else. The third asks for more than a hundred pictures that fit together, which costs several hundred times as much as one.

This chapter follows Tilda's three wishes through the service. At every station we ask the same questions. What must change, and what must stay the same? How much work does the machine really do? How do we notice that a picture is wrong, although it looks beautiful? And there is a fourth question which no other kind of system in this book asks so sharply: could this picture harm somebody, or deceive somebody, and how do we prevent it?

You need no knowledge of image models. Chapter 24 of the first volume develops diffusion and flow models with all proofs, Chapter 157 video and three-dimensional scenes, Chapter 158 language models that see, and Chapter 159 models for speech and music. Whatever we need from there is explained again here, briefly and with small numbers. All programs run on an ordinary computer in a few seconds. Their “pictures” are pairs of numbers or tiny patterns. The numbers about Atelier are invented.

## Products and requirements

### Five kinds of product

Products that make or read media differ mostly in one thing: how long somebody waits, and what for. It helps to sort them before anything is designed.

**Interactive image generation** is Tilda's first wish. The user writes a text, called the **prompt**, and gets several **candidates**, usually four, within seconds. She chooses one, changes the prompt, and tries again. Nobody expects the first picture to be right. So the service is a conversation, and what counts is the time per attempt.

**Image editing** starts from a picture that the user brings. Filling in a marked region is called **inpainting**. Extending a picture beyond its border is **outpainting**. Other edits replace the background or change the style. Here the model is judged by two things at once: whether the wished change happened, and whether the rest survived. The pictures belong to people and may show people, so questions of privacy and consent begin at this point.

**Video generation** makes seconds to minutes of film. One request needs from many seconds to many minutes of work, so it is run as an **asynchronous job**. The service answers at once with a job number, does the work later, and sends a message when the film is ready. A special, young form is **live video**, in which a character answers while the user is speaking. There each piece must be ready before it is due to be shown.

**Audio and music generation** and **voice synthesis** have their own rhythm. Chapters 86 and 159 treat them. In this chapter they appear only where sound accompanies a video.

**Multimodal understanding** goes the other way. The model reads a picture and writes text: it answers a question about a photo, extracts the sum from a receipt, or describes a screen to an agent (Chapter 92). **Multimodal** means that several kinds of signal, the **modalities**, are combined, for example text, picture and sound. In operation, this behaves like serving a language model with unusually long inputs.

| Product | Who waits, how long | What the machine does | Typical failure |
|---|---|---|---|
| Image generation | a person, seconds | 4 to 50 repeated passes through one network | ignores part of the prompt |
| Image editing | a person, seconds | the same, plus reading the old picture | changes what should stay |
| Video generation | a message later, minutes | the same passes over far more data | flicker, objects that change |
| Live video or voice | a person, now | small pieces, one after the other | the stream stops |
| Understanding pictures | a person, seconds | one long read, then word by word | reads small text wrongly |

### What every such service must promise

Three requirements stand in every design, whatever the product. The first is **safety**: what may be generated, and about whom? The second is **provenance**, information about where a picture comes from. A person who sees Tilda's advert may want to know that no camera was involved. The third is the **cost per output**. One generated picture costs far more than showing one stored picture, and therefore price, free quota and quality levels belong to the design from the first minute, not to a later meeting.

In an interview, it is good to turn these into questions before drawing any boxes. How many requests per day, and how many candidates per request? Which resolution? How long may the slowest five percent wait? May users upload pictures of people? Do we need sound? What is forbidden, and in which countries do we operate? Each of these answers changes the drawing.

### Count the right thing

There is one trap at the very beginning. Tilda makes *one request*. The service draws *four candidates*. Each candidate needs, let us say, 30 steps, and each step two passes through the network. So one request is $4\cdot30\cdot2=240$ passes. If a colleague says “we have ten million per day”, ask: ten million what? Between requests and passes lies a factor of 240. We will come back to this in the section on reasoning with units, because an entire fleet can be planned wrongly by one factor of four.

### Practice

**Question.** A shop wants to show each visitor a freshly generated product picture on the start page, which must load in half a second. What do you answer?

*Answer.* I would first ask whether it must be fresh for each visitor. If a few hundred variants are enough, they can be generated the day before, checked by a person, and delivered like any photo. This is cheaper, faster and safer. Only if the picture depends on something known at the last moment does live generation make sense, and then only with a model of very few steps.

**Question.** Which of the five products would you run as asynchronous jobs?

*Answer.* Video, always, because a connection should not be held open for minutes. Large batches of images as well. Single images, edits and answers about pictures are waited for by a person. For these I would keep a normal connection, but still give the job a number, so that a lost connection does not lose the picture.

## How a picture is made

### A small copy instead of the picture

A picture of $1024\times1024$ points with three colours consists of $1024\cdot1024\cdot3=3{,}145{,}728$ numbers. Neighbouring points are almost equal, and most of the numbers describe fine texture. It would be wasteful to let a large network think about all of them.

So nearly all systems use an **autoencoder**, a pair of networks that is trained once and then stays fixed. The **encoder** turns the picture into a much smaller block of numbers, the **latent**. The **decoder** turns the latent back into a picture. A common choice makes height and width 8 times smaller and stores 16 numbers per position. Our picture becomes $128\cdot128\cdot16=262{,}144$ numbers, twelve times fewer. The generator works only in this small space, and the decoder runs once at the end. This is **latent diffusion** ([Rombach and others](https://arxiv.org/abs/2112.10752), 2021).

This small copy is also a limit that nothing can repair later. If the autoencoder destroys the letters of WARM UP, no generator behind it can draw them well. There is a test for this which costs five minutes, and it is a good answer in many interviews. Take *real* pictures with small text and small faces, encode them, decode them, and look. What is broken now is broken for every picture that the service will ever make. The present trend goes both ways: stronger compression to save work, such as 32 times or more per side ([DC-AE](https://arxiv.org/abs/2410.10733), Chen and others, 2024), and better autoencoders for text and small details.

### From noise to a picture, step by step

The generator starts with a latent full of random numbers, like the snow on an old television. Then it removes the noise in several **steps**. In each step, the network looks at the noisy latent and the prompt and says in which direction the latent should move. After the last step the noise has become a picture.

Let us do this with one single number. Let $x_0$ be the noise and $x_1$ the finished value. During the way, at time $t$ between 0 and 1, the training mixes them on a straight line:

```math
x_t=(1-t)\thinspace x_0+t\thinspace x_1 .
```

The speed on this line is $x_1-x_0$. When we generate, we do not know $x_1$. But the network can give its **best guess** of the finished value, $\hat x_1$, from what it sees now. From the present point $x_t$, the remaining way to this guess is $\hat x_1-x_t$, and the remaining time is $1-t$. So the speed is

```math
v=\frac{\hat x_1-x_t}{1-t}.
```

One step of length $\Delta$ moves the point by $\Delta\cdot v$. Then the network looks again and guesses again, now with less noise and therefore better.

Suppose the noise is $x_0=-0.4$, and at the beginning the network guesses $\hat x_1=1.2$. The speed is $1.6$. With two steps, $\Delta=0.5$, we arrive at $-0.4+0.5\cdot1.6=0.4$. Now the network looks again. It is much surer and guesses $2.0$. The new speed is $(2.0-0.4)/0.5=3.2$, and we arrive at $0.4+0.5\cdot3.2=2.0$. With a single step we would have stopped at the first guess, $1.2$. This recipe is **flow matching**. Diffusion models use other mixtures of noise and picture, but the calculation has the same form, and Chapter 24 shows how they are related.

### Why one step gives a blurred picture

Why are the first guesses poor? At the beginning, the latent is pure noise and says nothing about the picture. The network must minimize its squared error in training, and the best guess without information is the *average* of all pictures that fit the prompt. The average of a mug on the left and a mug on the right is two pale half mugs. So a single step gives the average, for *every* noise the same one. Only when the first small steps have decided for left or right can the later ones draw sharp edges.

The first program shows this. Its world is as small as possible. A picture has two numbers, the colour of the mug and its place on the sill. Blue mugs have colours around $-2$, red ones around $+2$. The place is free. Because this world is so simple, the best guess $\hat x_1$ can be calculated exactly, so we need no trained network. The captions of this world are not perfect. Among the pictures with the word “red”, 20 percent show a blue mug.

```python
import numpy as np

# A picture of this chapter's small world has two numbers: colour and place.
# Blue mugs have colour -2, red mugs +2. The place on the shelf is free.
CENTRES = np.array([[-2.0, 0.0], [2.0, 0.0]])
SPREAD = np.array([0.25, 1.0])
SHARES = {"any": np.array([0.5, 0.5]),
          "red": np.array([0.2, 0.8]),
          "blue": np.array([0.8, 0.2])}

def clean_guess(x, t, prompt):
    """Best guess of the finished picture, if x is seen at time t."""
    var = (t * SPREAD) ** 2 + (1 - t) ** 2
    gap = x[:, None, :] - t * CENTRES[None]
    log_w = np.log(SHARES[prompt]) - 0.5 * (gap ** 2 / var).sum(2)
    w = np.exp(log_w - log_w.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    guess = CENTRES[None] + t * SPREAD ** 2 / var * gap
    return (w[:, :, None] * guess).sum(1)

def velocity(x, t, prompt, guidance=1.0):
    speed = (clean_guess(x, t, prompt) - x) / (1 - t)
    if guidance == 1.0:
        return speed
    free = (clean_guess(x, t, "any") - x) / (1 - t)
    return free + guidance * (speed - free)

def generate(noise, prompt, steps, guidance=1.0, start=0.0):
    x = noise.copy()
    times = np.linspace(start, 1.0, steps + 1)
    for t, t_next in zip(times[:-1], times[1:]):
        x += (t_next - t) * velocity(x, t, prompt, guidance)
    return x

def is_red(x):
    """A clean red mug: the colour lies within three spreads of red."""
    return np.abs(x[:, 0] - 2) < 0.75

def is_mug(x):
    """A clean mug, red or blue, and nothing in between."""
    return is_red(x) | (np.abs(x[:, 0] + 2) < 0.75)

toy_rng = np.random.default_rng(9301)
noise = toy_rng.normal(size=(20_000, 2))
fine = generate(noise, "red", 1000)
print("steps  clean mugs  clean red  spread of place  distance to 1000 steps")
for steps in (1, 2, 4, 8, 16, 32, 64):
    x = generate(noise, "red", steps)
    print(f"{steps:5d}  {is_mug(x).mean():10.3f}  {is_red(x).mean():9.3f}"
          f"  {x[:, 1].std():15.2f}  {np.abs(x - fine).mean():22.3f}")
one = generate(noise, "red", 1)[:, 0]
print(f"one step: mean colour {one.mean():.2f}, spread {one.std():.3f}")
print("guidance (50 steps): red share, mean colour of red ones, spread of colour")
for w in (0.0, 1.0, 2.0, 4.0, 8.0):
    x = generate(noise, "red", 50, w)
    red = x[x[:, 0] > 0]
    share = f"{len(red) / len(x):.3f}"
    print(f"  w = {w:.0f}: {share}  {red[:, 0].mean():.2f}  {red[:, 0].std():.2f}")
```

| Steps | Clean mugs | Clean red mugs | Spread of the place (true: 1) |
|---|---|---|---|
| 1 | 0 | 0 | 0.00 |
| 2 | 89.7% | 87.4% | 0.50 |
| 4 | 98.7% | 84.9% | 0.72 |
| 16 | 99.5% | 81.1% | 0.92 |
| 64 | 99.7% | 80.2% | 0.98 |

With one step all 20,000 pictures are the same: colour 1.20 with a spread of zero. And 1.20 is exactly the average, $0.8\cdot2+0.2\cdot(-2)$. It is neither red nor blue. With four steps, almost all mugs are clean. But look at the last column. The mugs stand too close to the middle of the sill, so there is less variety than in the training data. This defect is not visible in any single picture. It is a general pattern: with fewer steps, the variety suffers long after each picture looks fine.

### Guidance: exaggerate the difference that the prompt makes

In our world, 20 percent of the mugs with the prompt “red” are blue, because the model learned from sloppy captions. Real models have the same weakness. They follow a prompt only as loosely as the captions of their training pictures did.

The usual remedy is **classifier-free guidance** ([Ho and Salimans](https://arxiv.org/abs/2207.12598), 2022). The network is trained so that it can also work without a prompt. In each step it is asked twice, once without the prompt, which gives the speed $v_0$, and once with it, which gives $v_c$. The difference $v_c-v_0$ is what the prompt contributes. We take more of it than is honest:

```math
\hat v=v_0+w\thinspace(v_c-v_0).
```

For $w=0$ the prompt is ignored, for $w=1$ we have the normal model, and for $w>1$ we exaggerate. With $v_0=0.5$, $v_c=1.6$ and $w=3$ we get $0.5+3\cdot1.1=3.8$. Some papers define the weight as $w-1$, so compare the formulas before you compare the numbers.

The second half of the output shows the effect with 50 steps.

| $w$ | Clean red mugs | Mean colour of the red ones (true: 2) | Spread of their colour (true: 0.25) |
|---|---|---|---|
| 0 | 50.3% | 1.98 | 0.25 |
| 1 | 80.6% | 1.99 | 0.25 |
| 2 | 94.9% | 2.07 | 0.21 |
| 4 | 99.7% | 2.22 | 0.17 |
| 8 | 100% | 2.43 | 0.14 |

The prompt is now obeyed much better, and we pay with colours that are too strong and too uniform. Both effects are well known in real pictures: high guidance looks like an advertisement with the contrast turned up. If somebody measures only “does the picture fit the prompt?”, the highest $w$ always wins. [Kynkäänniemi and others](https://arxiv.org/abs/2404.07724) (2024) found that guidance is harmful at the beginning of the way, unnecessary towards the end, and useful in the middle. Using it only there improves the pictures and also saves passes.

For the operator, the most important fact about guidance is simple. It needs **two passes per step instead of one**.

### The other family: one token after the other

There is a second way to make pictures. One can cut a picture into pieces, give each kind of piece a number from a list, a **token**, and let a language model write these numbers one after the other. The advantage is that text and picture live in the same model, so the model can use everything it knows about the conversation. The disadvantage is speed. A picture of 1,024 tokens needs 1,024 small steps in a row, limited by the speed of the memory, whereas a diffusion model works on all positions at once. Mixed forms are common: a language model reads the wish and the reference pictures, and a diffusion model draws. In Qwen-Image-2.0, for example, a vision–language model serves as the reader in front of a diffusion transformer ([report](https://arxiv.org/abs/2605.10730), 2026). Serving such mixtures is a problem of its own, because one request moves through several models with different needs. Chapter 24 has a section on autoregressive pictures.

### Practice

**Question.** At $t=0.5$ a latent value is $0.4$, and the network guesses $2.0$ for the finished value. Where are we after a step of length $0.25$?

*Answer.* The speed is $(2.0-0.4)/0.5=3.2$, so we arrive at $0.4+0.25\cdot3.2=1.2$.

**Question.** A model with two steps makes sharp mugs, and the tester is satisfied after looking at ten pictures. What do you check?

*Answer.* The variety over many pictures, with the same prompt and different noise. In our small world two steps gave 90 percent clean mugs, but the place varied only half as much as it should. Ten pictures of the same prompt side by side show it quickly.

**Question.** Users complain that small text in the generated posters is unreadable. A colleague proposes to double the number of steps. What do you try first?

*Answer.* I encode and decode real posters with the autoencoder alone. If their text is already broken, more steps cannot help, and we need another autoencoder or a higher resolution. If it survives, I look at the generator, its training captions and the rewriting of the prompt.

## The cost and latency of diffusion generation

### The formula

Now we can count. Let $S$ be the number of steps. Let $g$ be the number of passes per step, so $g=2$ with classifier-free guidance and $g=1$ without. Let $C_{\text{step}}$ be the work of one pass, measured in **FLOPs**, floating-point operations, which are single additions or multiplications. Then a picture costs about

```math
C_{\text{image}}\approx S\times g\times C_{\text{step}} .
```

The autoencoder, the reading of the prompt and the checks come on top. For large models they are small beside the generator, but not for very fast ones, as we will see.

What is $C_{\text{step}}$? Most new generators are **diffusion transformers** ([Peebles and Xie](https://arxiv.org/abs/2212.09748), 2022). The latent is cut into small squares, the **patches**, and each patch becomes one token. For Tilda's picture the latent has $128\times128$ positions, and with patches of $2\times2$ this gives $64\times64=4{,}096$ tokens. Each token passes through all weights of the network. A weight is used for one multiplication and one addition, so $P$ weights and $N$ tokens cost $2PN$ operations. With $P=2$ billion this is

```math
2\cdot2\times10^9\cdot4{,}096\approx1.6\times10^{13}\ \text{per pass}.
```

With 30 steps and guidance, there are 60 passes, so about $10^{15}$ operations for one picture. An accelerator that really achieves $4\times10^{14}$ operations per second, which is well below the number in its data sheet, needs about 2.5 seconds. Tilda's four candidates need 10 seconds if one machine makes them one after the other.

### Five ways to pay less

Every factor of the formula is a lever. It is worth going through them in order, because this is one of the most frequent interview questions of the field.

**Fewer steps by a better solver.** The generation follows a curve, and a step replaces a piece of the curve by a straight line. Better calculation rules use the direction of the last steps to estimate the bend. This brought the number of steps from hundreds to a few dozen, without any new training.

**Fewer steps by distillation.** A trained model, the **teacher**, shows a **student** where its long way ends, and the student learns to jump. We look at this in the next subsection.

**No second pass.** The student can also learn the *guided* result directly. Then one pass per step is enough. This is **guidance distillation** ([Meng and others](https://arxiv.org/abs/2210.03142), 2022). The price is that the strength $w$ is baked in, or must be given to the student as an additional input.

**Fewer tokens.** One can draw at a low resolution and enlarge the result with a cheaper model, a **cascade** of two resolutions. Or one uses an autoencoder with stronger compression. With 16 instead of 8 per side, the same picture has a quarter of the tokens.

**Cheaper arithmetic.** Numbers with 8 bits instead of 16 halve the memory for the weights, and on machines that support them the calculation is also faster. Compiled programs avoid the small pauses between operations. Both must be tested with pictures, because errors often appear first in dark areas and in small letters.

A sixth lever, using old results again, is so important in operation that it has its own subsection.

### Distillation: learn to jump

Why can a student jump where the teacher must walk? In our recipe, the start noise determines the whole way and its end. So there is a fixed function from noise to picture. It is only complicated. A teacher computes it slowly with 50 steps. We can produce as many pairs (noise, finished picture) as we like and train another network on them by ordinary regression. The average problem from above is gone, because for a *given* noise there is now exactly one right answer.

The second program does this for Tilda's world. The teacher uses 50 steps with guidance $w=2$, so 100 passes. The student is a small network with one pass.

```python
import torch

# Distillation: a small network learns to jump from the noise to the result.
torch.manual_seed(9302)
torch.set_num_threads(4)

def small_net(width=128):
    return torch.nn.Sequential(
        torch.nn.Linear(2, width), torch.nn.SiLU(),
        torch.nn.Linear(width, width), torch.nn.SiLU(),
        torch.nn.Linear(width, 2))

teacher_noise = toy_rng.normal(size=(20_000, 2))
teacher_out = generate(teacher_noise, "red", 50, guidance=2.0)
inputs = torch.tensor(teacher_noise, dtype=torch.float32)
targets = torch.tensor(teacher_out, dtype=torch.float32)

student = small_net()
opt = torch.optim.Adam(student.parameters(), lr=2e-3)
decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 3000)
for step in range(3000):
    pick = torch.randint(0, len(inputs), (512,))
    loss = ((student(inputs[pick]) - targets[pick]) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    decay.step()

with torch.no_grad():
    quick = student(torch.tensor(noise, dtype=torch.float32)).numpy()
rows = [("teacher, 50 steps, guided", generate(noise, "red", 50, 2.0), 100),
        ("teacher, 4 steps, guided", generate(noise, "red", 4, 2.0), 8),
        ("teacher, 1 step, guided", generate(noise, "red", 1, 2.0), 2),
        ("student, 1 step", quick, 1)]
for name, x, calls in rows:
    print(f"{name:26s} calls {calls:3d}  clean mugs {is_mug(x).mean():.3f}"
          f"  red {is_red(x).mean():.3f}  spread of place {x[:, 1].std():.2f}")
```

| Model | Passes | Clean mugs | Clean red mugs | Spread of the place (true: 1) |
|---|---|---|---|---|
| Teacher, 50 steps | 100 | 99.9% | 94.8% | 0.98 |
| Teacher, 4 steps | 8 | 99.8% | 97.7% | 0.72 |
| Teacher, 1 step | 2 | 100% | 100% | 0.00 |
| Student, 1 step | 1 | 97.0% | 93.0% | 0.98 |

Look at the third row, because it is a trap. The teacher with a single step seems perfect: every mug is clean and red. But the spread of the place is zero. All 20,000 pictures are *the same picture*. A test that judges pictures one by one gives this model the best mark. The student is less perfect in each single picture, with 3 percent failures, but it kept the variety. For every fast model you must therefore ask two questions: are the pictures good, and are they different?

In real systems, plain regression is not enough, because small errors in a million pixels look like blur. The known methods differ in what the student is asked to learn. **Progressive distillation** ([Salimans and Ho](https://arxiv.org/abs/2202.00512), 2022) lets one step of the student replace two steps of the teacher, and repeats this. **Consistency models** ([Song and others](https://arxiv.org/abs/2303.01469), 2023) learn that all points on one way have the same end. **Adversarial distillation** ([Sauer and others](https://arxiv.org/abs/2311.17042), 2023) adds a second network that tries to tell the student's pictures from real ones. **Distribution matching** ([Yin and others](https://arxiv.org/abs/2311.18828), 2023, and [DMD2](https://arxiv.org/abs/2405.14867), 2024) asks for something weaker: the *set* of all pictures must look right. The first version still used a regression to the teacher's end points as a support, and DMD2 removed it. Chapter 24 derives these methods. A report of 2026 on a fast version of Qwen-Image ([Qwen-Image-Flash](https://arxiv.org/abs/2606.03746)) finds that not only the method matters, but also which pictures and tasks are used for the distillation.

What does distillation cost the product? Usually a little variety, sometimes fine detail, and often small text. And there is a hidden cost in operation. If the big model gets a new version, the student must be trained and tested again. It is often sensible to run both: the fast model for drafts, the large one for the final picture.

### Using old results again

**Exact reuse** is easy and always right. If the same prompt comes again, its text encoding need not be calculated again. In editing, the encoded original stays the same through all steps. For a public gallery, the finished pictures themselves can be reused, if everybody who sends the same prompt with the same seed may see the same picture. The **seed** is the number from which the random noise is produced, so equal seeds give equal noise.

**Reuse between steps** is an approximation. Neighbouring steps see almost the same input, so large parts of the network compute almost the same as before. [DeepCache](https://arxiv.org/abs/2312.00858) (Ma and others, 2023) keeps the deep layers of a U-Net, an older type of network, for several steps and recomputes only the outer ones. The authors report a speed-up of 2.3 with a small loss. [TeaCache](https://arxiv.org/abs/2411.19108) (Liu and others, 2024) does this for video and decides from the change of the *input* whether a new calculation is needed.

Before we trust such a method, we should ask what we would compare it with. Suppose we store the *whole* output of the network, the speed $v$, and use it for $k$ steps. Then we move $k$ times by $\Delta\cdot v$ in the same direction. That is the same as one step of length $k\Delta$. So this kind of cache is nothing but a sampler with fewer steps, under another name. A cache can only win if it stores *a part* of the network and recomputes the rest.

The next program tests both. The best guess in our world has two ingredients: the decision between blue and red, and the remaining calculation. Let us pretend that the decision is made by the deep layers and costs 80 percent of a pass. Then we compare with plain sampling *at the same cost*.

```python
# Caching between steps. The network has a deep part, which decides between
# blue and red, and a light part, which does the rest. The deep part is 80%.
DEEP = 0.8

def deep_part(x, t, prompt):
    var = (t * SPREAD) ** 2 + (1 - t) ** 2
    gap = x[:, None, :] - t * CENTRES[None]
    log_w = np.log(SHARES[prompt]) - 0.5 * (gap ** 2 / var).sum(2)
    w = np.exp(log_w - log_w.max(1, keepdims=True))
    return w / w.sum(1, keepdims=True)

def light_part(x, t, w):
    var = (t * SPREAD) ** 2 + (1 - t) ** 2
    gap = x[:, None, :] - t * CENTRES[None]
    guess = CENTRES[None] + t * SPREAD ** 2 / var * gap
    return ((w[:, :, None] * guess).sum(1) - x) / (1 - t)

def generate_cached(noise, prompt, steps, keep, what):
    x, cost = noise.copy(), 0.0
    for k in range(steps):
        t = k / steps
        if k % keep == 0:
            w = deep_part(x, t, prompt)
            speed = light_part(x, t, w)
            cost += 1
        elif what == "deep part":
            speed = light_part(x, t, w)
            cost += 1 - DEEP
        x += speed / steps
    return x, cost

exact = generate(noise, "red", 1000)
def report(name, x, cost):
    print(f"{name:34s} cost {cost:5.1f}  distance to the exact result "
          f"{np.abs(x - exact).mean():.3f}  clean mugs {is_mug(x).mean():.3f}")

report("48 steps, no cache", generate(noise, "red", 48), 48)
for keep in (2, 4, 8):
    x, cost = generate_cached(noise, "red", 48, keep, "whole output")
    report(f"48 steps, whole output for {keep}", x, cost)
    plain = generate(noise, "red", 48 // keep)
    print(f"    largest gap to {48 // keep} plain steps: {np.abs(x - plain).max():.0e}")
for keep in (2, 4, 8):
    x, cost = generate_cached(noise, "red", 48, keep, "deep part")
    report(f"48 steps, deep part for {keep}", x, cost)
    report(f"    {round(cost)} plain steps", generate(noise, "red", round(cost)), cost)
```

| Method | Cost in passes | Distance to the exact result |
|---|---|---|
| 48 plain steps | 48 | 0.022 |
| Deep part kept for 2 steps | 28.8 | 0.031 |
| 29 plain steps | 28.8 | 0.036 |
| Deep part kept for 4 steps | 19.2 | 0.052 |
| 19 plain steps | 19.2 | 0.055 |
| Deep part kept for 8 steps | 14.4 | 0.096 |
| 14 plain steps | 14.4 | 0.075 |

Keeping the whole output for four steps gives, up to rounding, exactly the same pictures as 12 plain steps. Keeping only the deep part is a little better than plain steps of the same cost for two and four steps, and worse for eight. So “our cache makes the model 2.5 times faster” means little without the comparison with fewer steps. This is not only true in our toy world. [Zhou and others](https://arxiv.org/abs/2611.25382) (2026) found that a popular cache changed the *text inside pictures* without anybody noticing. The share of correct words fell from 62 to 46 percent, while two usual quality scores hardly moved, and fewer plain steps at the same cost kept almost all of the text.

**Reuse between users** goes further. Many prompts are similar: “cat on the moon” and “a cat sitting on the moon”. [Nirvana](https://arxiv.org/abs/2312.04429) (Agarwal and others, 2023) stores half-finished latents of earlier requests. A new, similar prompt starts from such a latent instead of pure noise and skips the first steps. If a share $h$ of the requests finds a suitable latent and then skips $K$ of $S$ steps, the average cost falls by the factor $1-hK/S$. With $h=0.4$, $K=10$ and $S=50$ this is $0.92$, so 8 percent are saved. The authors report about 20 percent lower response times on real requests. Two warnings belong to it. The pictures of similar prompts become similar, and a latent that came from a private photo must never be offered to another customer.

### Latency: what the user feels

The user feels the whole way: the waiting in the queue, the reading of the prompt, the steps, the decoder, the checks, and the transport of the file. The steps are the largest part for a large model. For a model with four steps the others become visible. Suppose the prompt takes 80 ms to rewrite and encode, a step 50 ms, the decoder 120 ms, and checks and upload 200 ms. With 60 passes the total is $80+3{,}000+120+200=3{,}400$ ms, and the steps are 88 percent. With 4 passes the total is 600 ms, and the steps are one third. Making the steps twice as fast again would save only 100 of 600 ms. This is the moment to work on the other stations.

A cheap trick makes the waiting pleasant. The best guess $\hat x_1$ exists after every step. Decode it with a tiny decoder, and show it as a **progressive preview**. The user sees after half a second whether the composition is right, and cancels bad attempts early, which saves work.

### Where the memory goes

Memory decides which jobs fit on a machine at all. Our model with 2 billion weights needs 4 GB with 2 bytes per weight. The text reader is often as large or larger. The activations, the intermediate results of all layers, grow with the number of tokens and pictures in the batch. And there is a short, high peak at the end: the decoder works in the full resolution. For one $1024\times1024$ picture, a layer with 128 channels stores $1024\cdot1024\cdot128\cdot2$ bytes, 268 MB. For a video with 121 frames of 720p this would be 28 GB for a single layer. So videos are decoded in overlapping pieces, called **tiles**, or on a machine of their own.

Because the stations differ so much, large services separate them, just as in Chapter 89 reading and writing are separated. One group of machines encodes text and pictures, one runs the steps, one decodes. Each group grows with its own load. [DisagFusion](https://arxiv.org/abs/2605.25550) (Zha and others, 2026) is a recent example that also adjusts the sizes of the groups during operation. [Xema](https://arxiv.org/abs/2607.11136) (Kang and others, 2026) goes another way: since each type of job always has the same course of memory, it records this course once and saves memory only in the short moments of the peak.

### Practice

**Question.** A model uses 40 steps with guidance, and a pass takes 60 ms. How long does a picture take? What if a student does it in 4 steps without a second pass?

*Answer.* $40\cdot2\cdot60=4{,}800$ ms, and $4\cdot60=240$ ms, twenty times less. Encoding, decoding and checks come on top in both cases.

**Question.** A paper reports that its cache makes a 50-step model twice as fast with only a small loss of quality. Which two experiments do you ask for?

*Answer.* First the same model with 25 plain steps, because this costs the same. Second a test of the things that average scores do not see: correct letters, small faces, thin lines, and the variety over many seeds.

**Question.** Why does a language model have a cache that is exact, while a diffusion model has only an approximate one?

*Answer.* In a language model, the words of the past do not change, so their stored keys and values stay right. In a diffusion model, every token of the picture changes in every step. Only the prompt and the reference pictures stay the same, and they can be stored exactly if the network is built so that they do not look at the noisy tokens.

## The per-step cost of a diffusion transformer, attention included

### Attention grows with the square

The count $2PN$ contains only multiplications with weights. But in every layer each token also looks at all others. This is **attention** (Chapter 16). For each pair of tokens, the network computes one score, the product of two vectors with $d$ numbers, where $d$ is the width of the model. That costs $2d$ operations per pair, one multiplication and one addition per number. Afterwards it adds up the values of all tokens, weighted with these scores. That costs another $2d$ per pair. In a picture all tokens look at all others, forwards and backwards, so there are $N^2$ pairs. With $L$ layers, we get $4LN^2d$. Together:

```math
C_{\text{step}}\approx2PN+4LN^2d .
```

How do the two parts compare? Divide the second by the first: $4LN^2d/(2PN)=2LNd/P$. To see more, we need the number of weights. A usual transformer layer has about $4d^2$ weights in the attention and $8d^2$ in the following small network, so $P\approx12Ld^2$. Insert this:

```math
\frac{2LNd}{12Ld^2}=\frac{N}{6d}.
```

So attention costs as much as the rest when the number of tokens reaches six times the width. For $d=2{,}048$ this is 12,288 tokens. Tilda's picture has 4,096, so attention adds one third. At $2048\times2048$ points there are 16,384 tokens, and attention costs more than everything else.

### How many tokens?

The number of tokens follows from the compression. A picture with $H\times W$ points, an autoencoder that divides each side by $s$, and patches of $p\times p$ gives $\frac{H}{sp}\cdot\frac{W}{sp}$ tokens. Here $s=8$ and $p=2$, so each token stands for a square of $16\times16$ points.

A video has a time axis too. Video autoencoders usually keep the first frame alone and then join groups of $t$ frames, often four. So $F$ frames become $1+(F-1)/t$ latent frames. For Tilda's clip of five seconds with 24 frames per second, we take 121 frames, so that the division works. They become $1+120/4=31$ latent frames. At 720p, a frame has $720\times1280$ points and $45\cdot80=3{,}600$ tokens. In total there are $31\cdot3{,}600=111{,}600$ tokens. That is 27 times as many as in her picture, and the attention has 742 times as many pairs.

The program computes the cost for some assumed models. In each line, look at the number after “attention/linear”, which is the ratio of the two parts, and at the last number, the time for a complete job.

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

| Job | Tokens | Attention compared with the rest | One pass | 50 steps with guidance |
|---|---|---|---|---|
| Picture, $1024\times1024$ | 4,096 | 0.34 | 0.05 s | 0.1 min |
| Picture, $2048\times2048$ | 16,384 | 1.34 | 0.38 s | 0.6 min |
| Video, 5 s, 480p | 49,290 | 1.68 | 8.58 s | 14.3 min |
| Video, 5 s, 720p | 111,600 | 3.80 | 34.80 s | 58.0 min |
| Video, 10 s, 720p | 219,600 | 7.47 | 120.94 s | 201.6 min |

The unit is minutes of one accelerator with $4\times10^{14}$ useful operations per second. The simple rule $N/(6d)$ gives 0.33 for the first row, close to the exact 0.34. The most important comparison is the last two rows. The film became twice as long, but the work grew by the factor 3.5. If attention were everything, it would be 4. Doubling the *side* of a picture is worse still. It gives four times the tokens, so 4 times the first part and 16 times the second. In the table the factor is about 7: per pass, from 0.055 to 0.38 seconds.

### What makes long and large outputs possible

The formula tells us where to attack. The number of tokens can be reduced by a stronger compression. The pairs can be reduced if a token does not look at all others. In **factorized attention** it looks first at its own frame and then at its own position in all frames. In **windowed attention** it looks only at its neighbourhood, and in **sparse attention** at a chosen part. With 31 frames of 3,600 tokens each, the factorized form has $111{,}600\cdot(3{,}600+31)$ pairs instead of $111{,}600^2$, which is 31 times fewer. The price is that a moving object must be followed through two separate looks. Finally, a long film can be made in **segments**. We calculate this in the section on video.

### One picture on several machines

If a single job is too slow, several accelerators can share it. There are three natural cuts. The two passes of guidance do not need each other until the end of the step, so two machines give almost exactly twice the speed, but no more than twice. Next, the tokens can be distributed, so that each machine computes a part of the picture. This is **sequence parallelism**. The machines must exchange data in every layer. Finally, the layers can be distributed, and pieces of the picture run through them like cars through a factory.

In the last form, each machine would have to wait for the others. [PipeFusion](https://arxiv.org/abs/2405.14430) (Fang and others, 2024) avoids this with an idea we know already: neighbouring steps are similar, so a machine uses the slightly old features of the other pieces from the previous step. [xDiT](https://arxiv.org/abs/2411.01738) combines these forms.

Faster for one user is not cheaper. Suppose a job needs 60 seconds on one machine, and eight machines work with an efficiency of 70 percent. The user waits $60/(8\cdot0.7)=10.7$ seconds, but the job now occupies $8\cdot10.7=85.7$ machine seconds instead of 60. The fleet can serve 30 percent fewer jobs. So use many machines when the deadline requires it and few when there is a crowd. Recent systems change the number *during* the job, from step to step: [TetriServe](https://arxiv.org/abs/2510.01565) (Lu and others, 2025) gives more machines to jobs whose deadline is near, and [GF-DiT](https://arxiv.org/abs/2606.13501) (Qiang and others, 2026) makes the regrouping itself very cheap.

The laboratory at the end of this chapter calculates a fleet with an addition of 15 percent for attention. That number was an assumption of the first edition. The formula above gives 34 percent for a model of this width, so the real fleet would have to be about 16 percent larger than the one there. The great difference between slow and fast models remains.

### Practice

**Question.** A model has the width 3,072. At how many tokens does attention cost as much as everything else? Is this reached by a picture with $1536\times1536$ points?

*Answer.* At $6\cdot3{,}072=18{,}432$ tokens. The picture has $96\cdot96=9{,}216$, half of that. So attention adds about 50 percent.

**Question.** Tilda wants her film with 48 instead of 24 frames per second, with the same length. What happens to the cost?

*Answer.* The number of frames and tokens doubles, so the cost behaves as for a film of twice the length, here about 3.5 times. It is much cheaper to generate 24 frames and insert the ones between with a small model for **frame interpolation**.

## Batching iterative generation

### Three rules for sharing a machine

One accelerator can work on several pictures at once. This is a **batch**. A job in this field has a pleasant property that a language model does not have: we know exactly how many steps remain. There are three rules.

With **no batching**, the machine finishes one picture, then starts the next one. With **request-level batching**, it waits until $b$ requests have arrived, or until a time limit is over, and then runs all their steps together. So a request may wait first for others to come and then for the slowest member. With **step-level batching**, the group is formed anew at *every step*. Who arrives joins at the next step, and who is finished leaves. This corresponds to continuous batching for language models (Chapter 89). The members may be at different steps, since each brings its own time $t$. With guidance, a request takes two places in the batch, one with and one without the prompt. The only condition is that all have the same shape, that is, the same number of tokens.

### When does a batch help at all?

Let one step for a batch of $b$ pictures take $t(b)=t_0+t_1b$. Here $t_0$ is a fixed part, for example for starting programs and reading weights, and $t_1$ is the real work per picture. A picture needs $S$ steps, so the machine finishes

```math
\frac{b}{S\thinspace(t_0+t_1b)}
```

pictures per second. For very large $b$ this approaches $1/(St_1)$. The question is how far away we are from this limit without a batch.

Take a large model with $t_0=10$ ms and $t_1=50$ ms. Alone, a picture takes 60 ms per step. In a batch of eight, a step takes 410 ms, or 51 per picture. That is only 15 percent less. The machine was already busy with calculating, and more pictures simply mean more calculation. One says that it is **compute-bound**. Now take a small, fast model with $t_0=60$ and $t_1=10$. Alone it needs 70 ms per step, in a batch of eight $140/8=17.5$ ms per picture. That is four times better. Here the machine was mostly waiting, and the batch fills the gaps.

The program simulates both models with random arrivals. Compare the middle and the slow requests (p50 and p95, the values that 50 and 95 percent of the requests stay below).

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

| Model, load | No batching: p50, p95 | Request-level: p50, p95 | Step-level: p50, p95 |
|---|---|---|---|
| Large, 0.4 per second | 2.89 s, 7.88 s | 4.30 s, 9.19 s | 3.27 s, 8.71 s |
| Large, 0.6 per second | 69 s, 173 s | 9.44 s, 21.7 s | 9.60 s, 19.5 s |
| Fast, 2 per second | 0.34 s, 0.95 s | 1.16 s, 1.44 s | 0.31 s, 0.40 s |
| Fast, 6 per second | 802 s, 1,519 s | 0.99 s, 1.48 s | 0.40 s, 0.53 s |

The large model at low load is best served without any batch. At 0.6 requests per second, a machine without batches cannot follow any more, because it can do only $1/(30\cdot0.06)\approx0.56$ per second. The queue grows as long as the experiment lasts, so the waiting time of 69 seconds is not a property of the system but of the length of the experiment. A batch raises the limit just enough. For the fast model, batches decide everything. Its limit without a batch is $1/(4\cdot0.07)\approx3.57$ per second. And step-level batching is clearly the best, because nobody waits for the batch to fill.

The model leaves out two things. A larger batch needs more memory for activations. And real requests have different shapes, so the queue is divided into **buckets**, one for each shape, and each bucket has fewer members. Therefore a product should offer a short list of shapes and not every width and height. Very large video jobs get whole machines and no batch. Newer systems cut the work into tokens instead of pictures, so that a machine can take a part of a job if a whole one does not fit into its time limit ([PixelFlow](https://arxiv.org/abs/2609.20723), Zhang and others, 2026).

### Count wasted work when jobs finish at different steps

A machine processes two pictures per call. Four requests wait. Two come from the fast tier and need 4 steps, two from the normal tier and need 10. A call takes 20 ms, whether one or two places are used.

Put a short and a long job into each batch. Each batch then runs for ten calls, in total $2\cdot10=20$ calls or 400 ms. In each batch, both places work for four steps, and then one of them stays empty for six. Of the 40 places, 12 are wasted. The useful ones are $4+4+10+10=28$.

Now put the two short jobs together and the two long ones. That takes $4+10=14$ calls or 280 ms, and all 28 places are useful.

```python
def fixed_batch_calls(batches):
    return sum(max(batch) for batch in batches)

assert fixed_batch_calls([(4, 10), (4, 10)]) == 20
assert fixed_batch_calls([(4, 4), (10, 10)]) == 14
assert 2 * 20 - sum((4, 4, 10, 10)) == 12
```

This only works if we know the number of steps in advance, which we do, and if the partner is already there, which is often not the case. Waiting for a suitable partner costs time. A scheduler that fills free places after each step does not need to wait, provided that the model accepts pictures at different steps in one call. So measure two numbers together: the share of useful places and the time from arrival to delivery. Each of them alone can be improved by damaging the other.

### Practice

**Question.** A step takes $30+5b$ milliseconds, and a picture needs 8 steps. How many pictures per second does the machine finish with $b=1$ and with $b=10$?

*Answer.* $1/(8\cdot0.035)\approx3.6$ and $10/(8\cdot0.08)\approx15.6$. The limit for very large batches is $1/(8\cdot0.005)=25$.

**Question.** Atelier allows any size between 512 and 2,048 points per side. Why is the operations team unhappy?

*Answer.* Almost no two requests have the same shape, so there are hardly any batches, and compiled programs must be prepared for many shapes. I would offer perhaps nine sizes, generate in the nearest one, and crop or scale the result.

## Complete media-serving reasoning: the unit of work matters

### From requests to machines

Let us calculate how many machines Atelier needs, and watch the units. A **request** is what one user asks for once. A **candidate** is one generated picture. Let a request have $c$ candidates, each with $s$ steps and $g$ passes per step, and let $f$ be the operations of one pass for this shape. Then the work of a request is

```math
W=c\cdot s\cdot g\cdot f .
```

If a machine really performs $E$ operations per second, the request occupies it for $W/E$ seconds. With $c=4$, $s=30$, $g=2$, $f=1.64\times10^{13}$ and $E=4\times10^{14}$ we get $240\cdot0.041=9.8$ machine seconds. Attention, encoder, decoder and checks are not included.

Now the trap. “Ten million per day” can mean ten million *requests* or ten million *pictures*. With four candidates, ten million requests are forty million pictures. If the ten million are pictures, there are only 2.5 million requests. The two readings differ by the factor four, and so do the bills. In this chapter's worked design, ten million means pictures. In a real project, write the unit behind every number. Both the request and the candidate also need their own identity in the job store. Otherwise a repeated attempt creates four new pictures instead of the one that was missing.

The mean load is not enough either. Ten million pictures per day are 116 per second on average. If the busiest hour has three times the average, 347 per second. If each picture needs 2.46 machine seconds, $347\cdot2.46\approx854$ machines are busy in this hour. And a fleet that is exactly 100 percent busy has endless queues. With a planned use of 75 percent we need about 1,140.

The number $W/E$ tells how long the machine works. It does not promise when the user gets the picture. The user also waits for admission, for a place in a batch, for the checks and for the delivery. To promise “95 percent below ten seconds”, you need the *distribution* of all these times and a simulation or a load test. One large video job is enough to delay a hundred pictures, even if videos are rare. So video and pictures get separate queues, or video may use only a limited number of machines, and work that nobody waits for goes to the back.

### Who gets the next machine?

On a Monday morning, a video studio submits 200 films, and a shop with a large catalogue submits 3,000 product pictures, both within a second. Then Tilda and forty other small shops arrive, each with a picture now and then. Which job should the next free machine take?

**First come, first served** is simple and feels just. But Tilda waits behind 3,200 jobs that two customers have sent. So one wants a rule that shares between *customers* and not between jobs. This is **fair queueing**. The next question is what is shared. One rule serves the customer who has so far received the *fewest jobs*. Another serves the one who has received the *fewest seconds* of machine time. For pictures of the same size this is the same. But a film here costs 120 seconds and a picture 6.

There is a subtle point: customers who pause. If somebody was away all morning, he has received nothing. When he returns with 500 jobs, he would block everybody until he has caught up. So a returning customer starts at the level of the customer who is being served now, and not at his old, low number. A pause must not earn credit.

The program compares the three rules with eight machines.

```python
import heapq

# One queue, three rules. A job is (arrival, customer, seconds of accelerator).
def make_jobs(rng):
    jobs = [(0.0, "video studio", 120.0) for _ in range(200)]
    jobs += [(0.0, "catalogue", 6.0) for _ in range(3000)]
    for k in range(40):
        for t in np.cumsum(rng.exponential(150, 24)):
            jobs.append((float(t), f"shop {k}", 6.0))
    return sorted(jobs)

def simulate(jobs, rule, machines=8):
    """Return for each job: customer, waiting time, start, seconds."""
    free = [0.0] * machines
    lines, seconds, count, done = {}, {}, {}, []
    level, i = 0.0, 0
    while i < len(jobs) or lines:
        now = heapq.heappop(free)
        if not lines:
            now = max(now, jobs[i][0])
        while i < len(jobs) and jobs[i][0] <= now:
            who = jobs[i][1]
            if who not in lines:
                # Whoever comes back does not bring credit from the pause.
                lines[who] = []
                seconds[who] = max(seconds.get(who, 0.0), level)
            lines[who].append(jobs[i])
            i += 1
        if rule == "first come":
            who = min(lines, key=lambda c: lines[c][0])
        elif rule == "fewest jobs":
            who = min(lines, key=lambda c: (count.get(c, 0), lines[c][0]))
        else:
            who = min(lines, key=lambda c: (seconds[c], lines[c][0]))
        arrival, _, size = lines[who].pop(0)
        if not lines[who]:
            del lines[who]
        level = max(level, seconds[who])
        seconds[who] += size
        count[who] = count.get(who, 0) + 1
        done.append((who, now - arrival, now, size))
        heapq.heappush(free, now + size)
    return done

jobs = make_jobs(np.random.default_rng(9305))
print(f"{len(jobs)} jobs, {sum(j[2] for j in jobs):.0f} s of work, 8 machines")
for rule in ("first come", "fewest jobs", "least seconds"):
    done = simulate(jobs, rule)
    small = np.array([wait for who, wait, _, _ in done if who.startswith("shop")])
    begin = [d for d in done if d[2] < 1200]
    part = {who: sum(d[3] for d in begin if d[0] == who) / (8 * 1200)
            for who in ("video studio", "catalogue")}
    print(f"{rule:14s} shops wait: median {np.median(small):6.1f} s, "
          f"95% {np.quantile(small, 0.95):6.1f} s; first 20 minutes: "
          f"studio {part['video studio']:.0%}, catalogue {part['catalogue']:.0%}")
```

| Rule | Small shops wait: median | 95% | Machine time in the first 20 minutes: studio and catalogue |
|---|---|---|---|
| First come | 3,711 s | 5,103 s | 0% and 100% |
| Fewest jobs | 5.3 s | 63.8 s | 79% and 4% |
| Fewest seconds | 2.9 s | 5.7 s | 42% and 42% |

With the first rule, the small shops wait for an hour. The second rule is much better for them, but it is not fair between the two large customers: one job each in turn means 120 seconds for the studio and 6 for the catalogue. Only the third rule gives both the same, and small customers hardly wait at all. So count machine seconds. We know them in advance, because the number of steps and tokens is known. Afterwards the real time replaces the estimate.

Paying customers can get a larger **weight**. A customer with weight 3 is charged only a third of his seconds, so he receives three times as much when all are waiting. This is gentler than strict priority, where free users may starve completely. If somebody needs a guaranteed time, a fair share is not enough. He needs reserved machines, or a job must be interrupted for him. Interrupting is cheap here: after any step, the state of the job is only the latent and the number of the step. For a picture that is half a megabyte, for our film about 14. It can be stored and continued later on another machine.

### What the waiting screen may promise

“How long will it take?” is an honest question, and the user interface should answer honestly. The work before Tilda is not the whole queue. It is only what will be served before her under the rule in use. With shares by seconds, at worst each of the $n$ other waiting customers gets one turn before her. If a job takes about $z$ seconds and there are $m$ machines, her picture begins after at most about $nz/m$ seconds. For 20 customers, 6 seconds and 8 machines this is 15 seconds. Show a range and not a number, and correct it from time to time. If new customers arrive, it grows. People forgive a wait that was announced much more easily than one that keeps growing.

### Admission, cancellation and reproducible retries

**Admission** means that the service decides *before* it accepts a job. It estimates from the settings the number of tokens, steps, passes and candidates, and the memory for additional adapters. The limits must be written in these units, and not only in points per side. A small film can be more expensive than a large picture. If the machines cannot do the work in time, it is better to refuse at once, or to offer a smaller size, than to accept and fail after five minutes.

**One job, one truth.** A film needs minutes, and in minutes something breaks. Machines crash, networks fail, users click twice. The job therefore lives in a durable store, with a state: queued, running, done, failed or cancelled. The machines come and go, but the store knows. Three rules make it reliable.

First, the client sends a **key** with each request that it invented itself. The same key always gives the same job. Three clicks within a second make one film and not three. Second, a machine does not own a job. It borrows it for a limited time, the **lease**, and must renew this lease after every few steps. If it falls silent, the lease ends, and another machine gets the job. Third, each borrowing gets a new, higher number. When the silent machine wakes up again and delivers its result, its number is old, and the store refuses the result. Without this number there would be two results and two bills. In the literature it is called a **fencing token**.

```python
import itertools

class JobStore:
    """The single truth about jobs. Every claim gets a new, higher number."""

    def __init__(self, lease=30.0, max_tries=3):
        self.jobs, self.by_key = {}, {}
        self.numbers = itertools.count(1)
        self.lease, self.max_tries = lease, max_tries

    def submit(self, key, prompt):
        """The same key always returns the same job."""
        if key not in self.by_key:
            job_id = f"job-{len(self.jobs) + 1}"
            self.jobs[job_id] = dict(state="queued", prompt=prompt, tries=0,
                                     claim=None, until=None, result=None)
            self.by_key[key] = job_id
        return self.by_key[key]

    def claim(self, now):
        for job_id, job in self.jobs.items():
            if job["state"] == "running" and now > job["until"]:
                failed = job["tries"] >= self.max_tries
                job["state"] = "failed" if failed else "queued"
        for job_id, job in self.jobs.items():
            if job["state"] == "queued":
                job.update(state="running", claim=next(self.numbers),
                           until=now + self.lease, tries=job["tries"] + 1)
                return job_id, job["claim"]
        return None

    def heartbeat(self, job_id, claim, now):
        """Called after every step. False means: stop, nobody wants this."""
        job = self.jobs[job_id]
        if job["state"] != "running" or job["claim"] != claim:
            return False
        job["until"] = now + self.lease
        return True

    def finish(self, job_id, claim, url):
        job = self.jobs[job_id]
        if job["state"] != "running" or job["claim"] != claim:
            return False
        job.update(state="done", result=url)
        return True

    def cancel(self, job_id):
        job = self.jobs[job_id]
        if job["state"] in ("queued", "running"):
            job["state"] = "cancelled"
        return job["state"]

store = JobStore()
a = store.submit("click-1", "my mug in the snow")
assert store.submit("click-1", "my mug in the snow") == a
_, first = store.claim(now=0)
assert store.heartbeat(a, first, now=20)
assert store.claim(now=45) is None
# The worker is silent. After its time is over, another one gets the job.
_, second = store.claim(now=60)
assert second > first
# The first worker wakes up and delivers late. Its number is old.
print("late result accepted:", store.finish(a, first, "url-1"))
print("result of the new worker accepted:", store.finish(a, second, "url-2"))
b = store.submit("click-2", "a poster")
_, claim_b = store.claim(now=70)
print("cancel a running job:", store.cancel(b))
print("the worker may go on:", store.heartbeat(b, claim_b, now=71))
print("cancel a finished job:", store.cancel(a), store.jobs[a]["result"])
c = store.submit("click-3", "a prompt that crashes every worker")
now = 100
while store.claim(now):
    now += 31
print("job that always crashes:", store.jobs[c]["state"], store.jobs[c]["tries"])
```

All five situations end well. The last one deserves a look. Some jobs crash *every* machine that touches them, for example because of an unusual size. Without a limit, such a job wanders through the fleet and stops one machine after the other. After three attempts the store declares it failed, and a person looks at it.

**Cancellation** is a wish and not yet a fact. When Tilda clicks “stop”, the store sets the state to cancelled. The machine is still calculating. It notices the change at its next renewal, after one of the next steps, and stops. Only then is its memory free. A scheduler that gives the memory away at the moment of the click has counted it twice. And if the picture was ready just before the click, then it is ready. The state “done” wins, and she may look at it or not.

**Repeating exactly** is harder than it seems. The seed alone is not enough. The same picture needs the same model, sampler, steps, rewritten prompt, adapter and precision. All of this belongs into the record of the job. Even then, two types of machines may round differently, and a tiny difference at the beginning can become a visible one at the end. So promise “very similar” and never “identical bit by bit”, unless you have tested it on exactly this hardware.

**When a check rejects a picture.** Suppose one of the four candidates does not pass the safety check. Shall the service deliver three, draw a new one, or refuse everything? This must be decided and shown. If each attempt passes with probability $a$, independently, then the expected number of attempts until the first success is $1/a$. We can see this with one line: call it $m$. One attempt is always needed, and with probability $1-a$ we start again from the beginning, so $m=1+(1-a)m$, and therefore $m=1/a$. For $a=0.8$ this is $1.25$. The fleet must be planned for 25 percent more pictures than are delivered. But some prompts *always* fail. There, repeated attempts are pure waste, so a limit is needed, and the limit changes the numbers, as Exercise 93.R2 shows.

### What a picture costs

Let a machine cost 3 dollars per hour, which is an assumption, and let it be busy with useful work 60 percent of the time. One useful second then costs $3/3600/0.6\approx0.00139$ dollars. A picture with 2.8 machine seconds costs 0.39 cents. With the four-step model at 0.19 seconds it is 0.026 cents.

But Tilda does not buy pictures. She wants *one good* picture. If she takes on average one of eight candidates, her accepted picture costs eight times as much, 3.1 cents. This changes how we compare models. Suppose a new model costs 50 percent more per picture, but users accept one of four instead of one of eight. Per accepted picture it costs $4\cdot1.5=6$ units instead of 8, so it is cheaper. The right number for decisions is the **cost per accepted result**, and it contains quality and cost at once. It also contains the attempts which a filter rejected, the storage, and the traffic.

The free tier follows from the same calculation. A free user who makes 10 fast pictures a day costs 0.26 cents a day, or about 8 cents a month. With the large model it would be 1.17 dollars. This is a strong reason to serve free tiers with distilled models.

### Practice

**Question.** A user double-clicks, and the network repeats the request once more. How many films are made, and where is this decided?

*Answer.* One. The browser creates the key when the form is opened, not when it is sent. The store creates the job and the entry for the key in one transaction, so that two servers cannot both create it.

**Question.** A model needs 2 machine seconds per picture and 10 percent of the pictures are rejected by a filter and drawn again without limit. The peak is 50 delivered pictures per second. How many machines at 70 percent use?

*Answer.* $50/0.9=55.6$ drawn pictures per second, 111 machine seconds per second, and $111/0.7\approx159$ machines.

**Question.** During the night, GPU use is 60 percent although thousands of jobs are waiting. Name three possible reasons.

*Answer.* The jobs are waiting for a shape or an adapter that only few machines have. A limit per customer is reached, and nearly all jobs belong to one customer. Or the machines are not calculating but loading models, decoding, or waiting for uploads. I would divide the time of a machine into these activities before I buy more machines.

## The generation pipeline

### The way of a prompt

Around the model stands a chain of smaller stations (Figure 93.1). Let us follow Tilda's first sentence.

![Figure 93.1. A media-generation service. Prompts are checked and rewritten; the model generates candidates on accelerators; outputs pass safety classifiers and receive provenance marks before delivery. User selections feed preference data.](../diagrams/sd-media-generation.pdf)

**Check the wish.** A classifier reads the prompt and decides whether it asks for something forbidden. Uploaded pictures are checked as well. Typical rules concern sexual content, violence, hateful symbols, real persons, children, and protected characters or trademarks.

**Rewrite the prompt.** Tilda wrote sixteen words. The model was trained with long, exact descriptions. So a language model expands her sentence: which light, which angle, what stands in the background, where the letters are. This is **prompt rewriting** or prompt enhancement. It improves the pictures considerably, and it is now an object of research of its own. [Qwen-Image-PE](https://arxiv.org/abs/2610.33472) (Zhang and others, 2026), for example, trains the rewriter with rewards for composition and light. But a rewriter also *decides* things. If the user writes “a doctor”, who is in the picture? Whatever the rewriter adds, it adds a million times a day. So the rewritten prompt is stored, shown to the user who wants to see it, and tested like a model.

**Draw.** The steps run in batches, as described above, and produce the candidates.

**Check the result.** Classifiers look at the finished pictures. In a video they look at chosen frames and at the sound. What does not pass is blocked. The filter for the results is needed even if the prompt was harmless, because the model can produce something that nobody asked for.

**Mark the origin.** The picture receives an invisible mark and a signed note about how it was made. Where the law or the rules of the platform demand it, there is a visible label too. A later section explains all three.

**Deliver.** The files are stored in cheap object storage and sent to the users from servers near them. The addresses are signed and expire, so that a private picture cannot be opened by guessing. A rule says when the files are deleted.

**Listen.** Tilda downloads the second candidate and ignores the others. That is a comparison, made without any questionnaire. Millions of such choices can train a model that predicts what people like. Handle them with care. Choices show what *attracts*, and that is not always what was asked for. A bright picture wins over a faithful one, and the first position wins over the fourth. And Tilda must know that her choices are used, and be able to refuse it.

### Two filters, and what they miss together

Why is one filter not enough? And are two of them enough? Let us calculate with invented numbers. Suppose 0.2 percent of the prompts ask for something forbidden. The first filter misses 30 percent of them, and so does the second one. If the two made their mistakes independently, both together would miss $0.3\cdot0.3=9$ percent.

But the difficult cases are often the same. A clever description that deceives the first filter leads to a picture that is at the border for the second. The program lets both filters judge with a common part in their errors.

```python
# Two filters, one before and one after the generator.
filter_rng = np.random.default_rng(9310)
N_REQ, BAD = 1_000_000, 0.002
bad = filter_rng.random(N_REQ) < BAD
for link in (0.0, 0.8):
    # 'link' says how much both filters find the same requests difficult.
    shared = filter_rng.normal(size=N_REQ)
    def score():
        own = filter_rng.normal(size=N_REQ)
        return 2.5 * bad + np.sqrt(link) * shared + np.sqrt(1 - link) * own
    before, after = score(), score()
    stop_1 = before > 2.0
    stop_2 = after > 2.0
    either = stop_1 | stop_2
    print(f"link {link:.1f}: missed by the first {np.mean(~stop_1[bad]):.3f}, "
          f"by the second {np.mean(~stop_2[bad]):.3f}, by both "
          f"{np.mean(~either[bad]):.3f}; good requests stopped "
          f"{np.mean(either[~bad]):.3f}; stopped ones that were bad "
          f"{np.mean(bad[either]):.3f}")
```

| Errors of the two filters | Missed by one | Missed by both | Good requests stopped | Share of the stopped ones that were really bad |
|---|---|---|---|---|
| Independent | 30% | 9.0% | 4.5% | 3.9% |
| Strongly linked | 30% | 20.8% | 3.6% | 4.2% |

There are two lessons. First, never multiply the error rates of two filters. Measure the pair together, on the same cases. Different kinds of filters, one for text and one for pictures, trained on different data, have a better chance to complement each other. Second, look at the last column. Of 100 stopped requests, about 96 came from innocent people. This happens because forbidden requests are so rare: 0.2 percent of a million are 2,000, while 4.5 percent of the other 998,000 are 45,000. So a filter must not only be asked “how much do you catch?”, but also “whom do you annoy?”. A stopped user needs an understandable message and a way to object. And a single hit is no reason to close an account.

People who want to break the rules try again and again, so the rate for a single attempt is not the rate for a persistent person. Chapter 97 calculates this. For generators, research has shown automatic searches that find a way around the filters ([SneakyPrompt](https://arxiv.org/abs/2305.12082), Yang and others, 2023), and in 2026 even around several filters of different kinds ([Wen and others](https://arxiv.org/abs/2609.01168)). The consequences for the service: limit the number of rejected attempts per account, do not tell in detail which filter reacted, keep a separate set of tests that grows with every incident, and let the *result* decide and not only the words.

One can also act earlier. The training data can be cleaned of what the model shall never draw. Or a concept can be removed from a finished model by further training ([Gandikota and others](https://arxiv.org/abs/2303.07345), 2023). This helps when the weights are given away, where no filter around the model can help. No layer is sufficient alone, and that is the reason for the whole chain.

### Practice

**Question.** Tilda asks for “a child drinking cocoa from my mug”. The filter blocks it. What is wrong?

*Answer.* Nothing is forbidden in this wish. The word “child” alone was enough to raise the score. I would look at the combination and the result and not at single words, collect such innocent cases in a test set, and report how many of them are blocked for each version of the filter.

**Question.** Why should the rewritten prompt pass the safety check again?

*Answer.* Because it is a new text. The rewriter may have added a name, a brand or a detail that was not in the original. It also reads text of the user, which can contain instructions for the rewriter itself.

## Personalization and editing

Now comes Tilda's second wish: “Make the mug red. Leave everything else as it is.” And hidden in the first one was a third: it must be *her* mug and not some mug.

### Editing by adding a little noise

The oldest trick needs no new model at all. Take the finished picture, mix it with noise, but not completely, and let the model finish it again with the *new* prompt. The method is called SDEdit ([Meng and others](https://arxiv.org/abs/2108.01073), 2021), and in many programs its setting has the name “strength”.

Why does this work? In the mixture $x_t=(1-t)x_0+t\thinspace x_1$, small details are lost first and the rough arrangement last. If we begin at $t=0.6$, the picture still contributes 60 percent, and the noise 40. The model keeps what it can still recognize and invents the rest according to the prompt.

It also shows the difficulty at once. There is only *one* control for two wishes. With little noise the mug stays blue. With much noise it becomes red, but it also moves to another place. The program tries this in our world: the mugs are blue, the new prompt says “red”, and the place should not change.

```python
# Editing: take the blue mug, add some noise, and finish it as a red one.
blue = np.column_stack([toy_rng.normal(-2, 0.3, 20_000), toy_rng.normal(0, 1, 20_000)])
print("start  noise share  became red  place kept (correlation)  mean move of place")
for start in (0.95, 0.8, 0.6, 0.4, 0.2, 0.0):
    mixed = start * blue + (1 - start) * toy_rng.normal(size=blue.shape)
    y = generate(mixed, "red", 50, guidance=3.0, start=start)
    keep = np.corrcoef(blue[:, 1], y[:, 1])[0, 1]
    move = np.abs(y[:, 1] - blue[:, 1]).mean()
    print(f"{start:5.2f}  {1 - start:11.2f}  {is_red(y).mean():10.3f}"
          f"  {keep:24.2f}  {move:18.2f}")
# With a mask, the place is copied from the known picture in every step.
x = toy_rng.normal(size=blue.shape)
fixed = x[:, 1].copy()
times = np.linspace(0, 1, 51)
for t, t_next in zip(times[:-1], times[1:]):
    x += (t_next - t) * velocity(x, t, "red", 3.0)
    x[:, 1] = t_next * blue[:, 1] + (1 - t_next) * fixed
print(f"masked edit: became red {is_red(x).mean():.3f}, "
      f"largest move of place {np.abs(x[:, 1] - blue[:, 1]).max():.1e}")
```

| Share of noise | Mug became red | Correlation of old and new place (1 = kept) | Mean change of the place |
|---|---|---|---|
| 0.05 | 0% | 1.00 | 0.04 |
| 0.20 | 0% | 0.97 | 0.20 |
| 0.40 | 1.0% | 0.83 | 0.46 |
| 0.60 | 32.1% | 0.56 | 0.74 |
| 0.80 | 83.5% | 0.25 | 0.96 |
| 1.00 | 98.7% | 0.01 | 1.10 |
| Mask | 98.5% | 1.00 | 0.00 |

No row of the first six gives both. When four of five mugs have become red, the old place is almost forgotten. The last row uses a **mask**, a drawing that says where the picture may change. After each step, everything outside the mask is replaced by the known picture, mixed with noise that fits the present time. Now both wishes are fulfilled. This is the simplest form of inpainting. Its weak point is the border. The model does not always make the inside fit to the outside, for example the shadow of the mug. So one makes the mask a little larger and softens its edge, or trains models that receive the masked picture as an input.

### Editing with an instruction

Tilda does not want to draw masks. She wants to write a sentence. For this, the model must be trained with triples: a picture, an instruction, the changed picture. Such triples hardly exist on the internet, so they are produced. [InstructPix2Pix](https://arxiv.org/abs/2211.09800) (Brooks and others, 2022) let a language model write instructions and an image model draw the pairs, and trained a model on them. It then worked with real pictures.

Newer systems treat generating and editing as one task. The old picture is turned into latent tokens, and these are placed in the same sequence as the noisy tokens. Attention can then copy from the original whatever should stay. [FLUX.1 Kontext](https://arxiv.org/abs/2506.15742) (2025) uses this simple form. [Qwen-Image](https://arxiv.org/abs/2508.02324) (2025) gives the original to two readers at once: a vision–language model that understands what is to be seen, and the autoencoder that keeps the exact appearance. One reader alone knows either the meaning or the details.

What does this cost? The sequence contains the tokens of the original too. With 4,096 noisy and 4,096 reference tokens, $N$ doubles. The part with the weights doubles, and the attention becomes four times as large. For our model of 2 billion weights, a pass costs $2\cdot1+4\cdot0.34=3.4$ in units of the old weight part, instead of 1.34. That is 2.5 times as much. With three reference pictures it would be much worse. Two remedies are usual. The reference is always clean and does not change from step to step, so its keys and values can be computed once and stored, if the network is built in such a way that the reference does not look at the noise. Or the reference is given at a lower resolution outside the region that is to be edited. [HiLo-Token](https://arxiv.org/abs/2606.13898) (You and others, 2026) describes such a method for the editing tools of a well-known picture program and reports one third fewer accelerators in operation.

### Ten edits in a row

Tilda is never finished. “A bit more snow.” “The letters in green.” After ten rounds the picture looks tired: the colours are harder, the snow is muddy, the wood of the window has changed. Why?

In each round, the *whole* picture goes through the encoder, the generator and the decoder. Each time a little is lost or changed, also where nothing was to happen. The next round takes this result as its original. The errors add up, as in a photocopy of a photocopy. If the errors of the rounds are independent with standard deviation $\sigma$, their squares add up, and after $n$ rounds the error is $\sigma\sqrt n$. If all push in the same direction, for example always a little brighter, it is $n\sigma$. Real chains lie between these or are worse, because after a while the picture leaves the range that the networks know.

The next program trains a small autoencoder on patterns of $16\times16$ points and then changes one little square ten times. It measures the error *outside* the square, where nothing should change.

```python
# Ten edits in a row. A small autoencoder turns 16 x 16 patterns into 40 numbers.
torch.manual_seed(9307)
SIDE = 16
axis = torch.linspace(-1, 1, SIDE)
gy, gx = torch.meshgrid(axis, axis, indexing="ij")

def patterns(n):
    """A soft disc on a wavy background."""
    c = torch.rand(n, 6)
    a, b, f, p, r, h = [c[:, k, None, None] for k in range(6)]
    disc = torch.sigmoid(12 * (0.25 + 0.3 * r
                               - ((gx - a + 0.5) ** 2 + (gy - b + 0.5) ** 2).sqrt()))
    wave = 0.3 * torch.sin((2 + 4 * f) * gx + (3 + 3 * h) * gy + 6 * p)
    return (disc + wave).flatten(1)

encoder = torch.nn.Sequential(torch.nn.Linear(SIDE ** 2, 256), torch.nn.SiLU(),
                              torch.nn.Linear(256, 40))
decoder = torch.nn.Sequential(torch.nn.Linear(40, 256), torch.nn.SiLU(),
                              torch.nn.Linear(256, SIDE ** 2))
both = list(encoder.parameters()) + list(decoder.parameters())
opt = torch.optim.Adam(both, lr=2e-3)
decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 3000)
for step in range(3000):
    batch = patterns(256)
    loss = ((decoder(encoder(batch)) - batch) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    decay.step()

mask = torch.zeros(SIDE, SIDE)
mask[10:15, 10:15] = 1.0
mask = mask.flatten()

@torch.no_grad()
def edit(picture, value):
    """Set the patch to a value and pass everything through the latent."""
    wanted = picture * (1 - mask) + value * mask
    z = encoder(wanted)
    z = z + 0.02 * z.std() * torch.randn_like(z)
    return decoder(z)

def outside(picture, original):
    gap = ((picture - original) ** 2 * (1 - mask)).sum(1) / (1 - mask).sum()
    return gap.mean().sqrt().item()

original = patterns(500)
chain, pasted = original.clone(), original.clone()
values = torch.linspace(0.2, 0.9, 10)
print("edit  chain  fresh from the original  chain with pasting")
for k, value in enumerate(values, 1):
    chain = edit(chain, value)
    fresh = edit(original, value)
    new = edit(pasted, value)
    pasted = new * mask + original * (1 - mask)
    if k in (1, 2, 5, 10):
        print(f"{k:4d}  {outside(chain, original):5.3f}  "
              f"{outside(fresh, original):23.3f}  {outside(pasted, original):18.3f}")
print(f"spread of the pixels: {original.std():.2f}")
```

| Edit | Chain: each round uses the last result | Always from the original | Chain, outside copied back |
|---|---|---|---|
| 1 | 0.051 | 0.051 | 0 |
| 2 | 0.075 | 0.057 | 0 |
| 5 | 0.132 | 0.079 | 0 |
| 10 | 0.272 | 0.122 | 0 |

The spread of the points themselves is 0.34. After ten rounds the chain has lost most of the background. In the second column every edit starts from the original. Its error grows too, although nothing adds up here, probably because the values of the square become less and less similar to what this small network has seen. In the last column the outside is copied back exactly, so the zero is not a discovery but a consequence of the method.

Three rules follow for the design. Keep the *first* original and the list of all instructions, not only the last picture. If possible, apply the collected instructions to the original again. And copy back, point by point, what lies outside the changed region, if a region is known. The problem is well visible in current research. [Banana100](https://arxiv.org/abs/2604.03400) (Tang and others, 2026) repeated edits a hundred times with a commercial model, and none of 21 automatic measures of picture quality reliably noticed the damage. New training methods let the model practise with its own faulty results ([Drift Rehearsal](https://arxiv.org/abs/2612.17123), Zhu and others, 2026). A different idea avoids the problem: [Qwen-Image-Layered](https://arxiv.org/abs/2512.15603) (Yin and others, 2025) divides a picture into transparent layers, as in professional programs, so that one layer can be changed without touching the others.

### Control: when words are not enough

“The mug on the left, the handle to the right, seen slightly from above.” Words are poor at geometry. So users may give a sketch, the edges of another picture, a depth map or a body pose. [ControlNet](https://arxiv.org/abs/2302.05543) (Zhang and others, 2023) adds such a control to a finished model. The model itself stays fixed. A copy of its encoder reads the control picture, and its results are added through layers whose weights are zero at the beginning. So on the first day of training the model behaves as before, and it learns the control step by step without losing anything.

For the operator, a control is an additional network that runs in every pass. If the copied part has half the size of the model, a pass costs 1.5 times as much. A cheaper way for pictures as an example of style or content is an additional small attention, as in [IP-Adapter](https://arxiv.org/abs/2308.06721) (Ye and others, 2023), which needs 22 million weights.

### Her mug: teaching a model one new thing

The model knows thousands of mugs, but not Tilda's. **Personalization** teaches it one subject from a few pictures. There are three classical ways, and they differ in what may change.

The smallest change is a **new word**. All weights stay fixed. Only the vector of one unused word is trained until the prompt “a photo of my mug” gives pictures like hers. This is **textual inversion** ([Gal and others](https://arxiv.org/abs/2208.01618), 2022), with three to five pictures. A word is a few thousand numbers. But one vector can only say what the model can already draw.

The largest change trains **all weights**. This is DreamBooth ([Ruiz and others](https://arxiv.org/abs/2208.12242), 2022). It is the most faithful method and has two dangers. The model may forget other things: suddenly *every* mug looks like Tilda's. And it may learn too much. If all four photos were taken on the same table, it learns the table as well. Against the first danger, the authors use a **memory loss**, called prior preservation: before the training, the old model draws many normal mugs, and during the training it must continue to draw these.

Between the two stands **LoRA**, low-rank adaptation ([Hu and others](https://arxiv.org/abs/2106.09685), 2021). The big weight matrix $W$ stays fixed, and a small correction is added:

```math
W'=W+BA,\qquad B\ \text{has size}\ d\times r,\quad A\ \text{has size}\ r\times d .
```

Why is this small? A matrix of $d\times d$ has $d^2$ numbers, the correction only $2dr$. For $d=2{,}048$ and $r=16$ these are 4.2 million against 65,536 numbers, 64 times fewer. The product $BA$ can only change things in $r$ directions, and that is enough for one mug. $B$ begins with zeros, so that at the start nothing is changed.

The next program compares all three in our world. A small network has learned “red mug”, “blue mug” and “mug”. Tilda's mug has the colour 0, which no other mug has. Her four photos were all taken at the place 1.5.

```python
import copy

# Personalization. The model knows "red mug" and "blue mug". The fourth name,
# "my mug", is unused. We have four photos of it, all taken at the same place.
torch.manual_seed(9308)
PROMPTS = {"red mug": 0, "blue mug": 1, "mug": 2, "my mug": 3}

class SmallModel(torch.nn.Module):
    def __init__(self, width=128, name_size=16):
        super().__init__()
        self.names = torch.nn.Embedding(4, name_size)
        self.a = torch.nn.Linear(2 + 1 + name_size, width)
        self.b = torch.nn.Linear(width, width)
        self.c = torch.nn.Linear(width, 2)
        self.down = self.up = None

    def forward(self, x, t, name):
        h = torch.nn.functional.silu(self.a(torch.cat([x, t, self.names(name)], 1)))
        g = self.b(h)
        if self.down is not None:
            g = g + self.up(self.down(h))
        return self.c(torch.nn.functional.silu(g))

def known_pictures(n):
    name = torch.randint(0, 3, (n,))
    sign = torch.where(name == 0, 1.0, -1.0)
    coin = torch.where(torch.rand(n) < 0.5, 1.0, -1.0)
    sign = torch.where(name == 2, coin, sign)
    x = torch.stack([2 * sign + 0.25 * torch.randn(n), torch.randn(n)], 1)
    return x, name

def flow_loss(model, x1, name):
    x0 = torch.randn_like(x1)
    t = torch.rand(len(x1), 1)
    guess = model((1 - t) * x0 + t * x1, t, name)
    return ((guess - (x1 - x0)) ** 2).mean()

def train(model, params, batch, steps, lr):
    opt = torch.optim.Adam(params, lr=lr)
    for step in range(steps):
        loss = batch(model)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model

@torch.no_grad()
def draw(model, prompt, n=4000, steps=40):
    x = torch.randn(n, 2)
    name = torch.full((n,), PROMPTS[prompt])
    for k in range(steps):
        x = x + model(x, torch.full((n, 1), k / steps), name) / steps
    return x

base = SmallModel()
train(base, base.parameters(), lambda m: flow_loss(m, *known_pictures(512)), 3000, 2e-3)

photos = torch.tensor([[0.02, 1.5], [-0.03, 1.55], [0.01, 1.45], [0.0, 1.5]])
mine = torch.full((64,), PROMPTS["my mug"])

def photo_batch():
    return photos[torch.randint(0, 4, (64,))], mine

def only_photos(model):
    return flow_loss(model, *photo_batch())

def with_memory(model):
    """Photos of my mug, together with pictures the old model makes itself."""
    pick = torch.randint(0, 3000, (64,))
    return flow_loss(model, *photo_batch()) + flow_loss(model, old_x[pick],
                                                        old_name[pick])

old_x = torch.cat([draw(base, p, 1000) for p in ("red mug", "blue mug", "mug")])
old_name = torch.arange(3).repeat_interleave(1000)

def variant(kind):
    model = copy.deepcopy(base)
    for p in model.parameters():
        p.requires_grad_(False)
    if kind == "a new word only":
        model.names.weight.requires_grad_(True)
        return train(model, [model.names.weight], only_photos, 600, 2e-2)
    if kind.startswith("low rank"):
        model.down = torch.nn.Linear(128, 4, bias=False)
        model.up = torch.nn.Linear(4, 128, bias=False)
        torch.nn.init.zeros_(model.up.weight)
        params = [*model.down.parameters(), *model.up.parameters()]
        model.names.weight.requires_grad_(True)
        return train(model, params + [model.names.weight], with_memory, 600, 5e-3)
    for p in model.parameters():
        p.requires_grad_(True)
    loss = with_memory if "memory" in kind else only_photos
    return train(model, model.parameters(), loss, 600, 1e-3)

print("variant                 my mug: colour  place (spread)   'red mug' still red")
for kind in ("before", "a new word only", "all weights", "all weights + memory",
             "low rank + memory"):
    model = base if kind == "before" else variant(kind)
    my, red = draw(model, "my mug"), draw(model, "red mug")
    ok = ((red[:, 0] - 2).abs() < 0.75).float().mean()
    print(f"{kind:22s}  {my[:, 0].mean():6.2f} ({my[:, 0].std():.2f})"
          f"  {my[:, 1].mean():5.2f} ({my[:, 1].std():.2f})  {ok:18.2f}")
print("numbers in the model:", sum(p.numel() for p in base.parameters()),
      " in the low-rank part:", 2 * 128 * 4, "+ 16 for the new word")
```

| What may change | Colour of “my mug” (true: 0) | Place of “my mug”: mean and spread | “Red mug” still red |
|---|---|---|---|
| Before | −1.95 (0.36) | −0.45 (1.87) | 100% |
| A new word only | 0.00 (0.34) | 0.77 (0.78) | 100% |
| All weights | −0.02 (0.05) | 1.48 (0.08) | 41% |
| All weights, with memory | −0.02 (0.06) | 1.48 (0.12) | 100% |
| Low rank, with memory | −0.04 (0.11) | 1.53 (0.15) | 100% |

The new word has the right colour on average, but with a spread of 0.34 instead of almost nothing: sometimes the mug is a little blue, sometimes a little red. It damages nothing. Training all weights meets the colour exactly, and destroys the red mugs, of which only 41 percent are still red. The memory repairs this completely. The low-rank correction is nearly as good with 1,040 instead of 19,394 numbers.

But look at the place. In the last three rows, the mug stands at 1.5 with a tiny spread, always. The model has learned the photo and not the mug. The memory loss does not help here, because it protects only the *other* words. What helps are photos in different places, captions that name what does not belong to the mug (“my mug on a wooden table”), pictures with the background removed, and an early end of the training. If a user complains that the personal model “ignores the prompt and always shows my kitchen”, this is the reason.

The newest models often need no training at all. The reference photos are simply added to the sequence, as in editing, and the model has learned in general how to take over a subject. This costs more in every pass, but there is no training job, no adapter file, and nothing to delete afterwards. Training is still worth it for a style or a subject that is used thousands of times.

### Serving a million small models

Suppose 100,000 customers each have a low-rank adapter of 50 MB. That is 5 TB in storage, which is cheap, but no accelerator can hold them all. So the big model stays loaded, and the adapters come and go. A machine keeps the recently used ones in its memory and fetches the others. With 2 GB per second from the local network, 50 MB take 25 ms, which is nothing beside a picture of several seconds, but noticeable for a model of 200 ms. The scheduler therefore prefers a machine that already has the adapter.

Can customers with different adapters share a batch? Yes, if the correction is *not* added into $W$. For the input $h$ of one customer, the layer computes $Wh+B(Ah)$. The first part is the same matrix for all and runs as one batch. The second is small and different for each. Adding $BA$ into $W$ once saves this small work, but then the machine serves only this one customer. So merge for a customer with thousands of pictures, and keep it separate for the crowd. Chapter 89 treats the same question for language models.

### Consent and protection against misuse

The same technique that shows Tilda's mug in the snow can show a person in a situation that never happened. This is the most serious risk of the whole field, and it must be dealt with in the design and not in a footnote.

The guiding idea is **consent**. A picture of a mug belongs to nobody's dignity. A picture of a face does. So personalization with faces is a function of its own. Usually it is offered only for the person herself, and she proves with a live recording that she is the one in the photos. The consent is stored with its purpose and date. It can be withdrawn, and then the photos, the adapter and the finished pictures are deleted (Chapter 97). Sexual content that shows real people is excluded without exception. Everything that concerns the sexual abuse of children is blocked, reported according to the law, and never kept for training filters without a legal basis. For well-known persons, a service can forbid realistic pictures altogether or allow only a few harmless kinds.

An uploaded photo may also show somebody else. The declaration “I have the right to use this picture” is necessary, but it is not a protection. So the service also watches for signals: many different faces in one account, rejected attempts, complaints. And it needs a way for people who are *not* customers. Somebody who finds a false picture of herself must be able to report it without an account, and a person must react within hours. For intimate pictures, such a way to report is now required by law in the United States. A section below summarizes the rules.

### Practice

**Question.** A LoRA with rank 8 is added to 100 matrices of size $3{,}072\times3{,}072$. How many numbers does it have, and how many megabytes with 2 bytes each?

*Answer.* $100\cdot2\cdot3{,}072\cdot8=4{,}915{,}200$ numbers, about 9.8 MB. The matrices themselves have 944 million.

**Question.** After personalization with 20 photos of a dog in a garden, the prompt “my dog in a museum” still gives a garden. What do you change?

*Answer.* The model has tied the garden to the new word. I would write captions that name the garden, remove the background in part of the photos, use fewer training steps or a lower rank, and check with a fixed list of prompts in other places. The strength of the adapter can also be reduced when drawing.

**Question.** Tilda's tenth edit looks washed out. The product manager wants a better model. What do you propose first?

*Answer.* To store the original and the list of instructions, and to compute the result from the original again. And to copy back what lies outside the edited region. This needs no new model. Then I would measure the error outside the region over ten rounds, before and after the change.

## Evaluating generated media

A classifier is right or wrong. For Tilda's picture there is no right answer, and a thousand different pictures would be fine. So we cannot compare with *the* solution. There are four substitutes: compare whole sets of pictures, ask a machine about the content, ask people, and watch what users do. Each sees something and is blind to something else.

### Compare two sets: the Fréchet distance

Take many real pictures and many generated ones. A trained network turns each picture into a list of numbers, its **features**. Now there are two clouds of points. Are they the same cloud?

The **Fréchet Inception Distance**, FID ([Heusel and others](https://arxiv.org/abs/1706.08500), 2017), describes each cloud only by its centre and its shape, as if both were normal distributions. Then it asks: how far must the points of one cloud be moved, on average of the squared distances, to become the other?

In one dimension this can be answered by hand. Let the real values have mean $\mu_r$ and standard deviation $\sigma_r$, and the generated ones $\mu_g$ and $\sigma_g$. A real value is $\mu_r+\sigma_rz$ with a standard normal $z$. The cheapest plan keeps the order of the points, so it moves this value to $\mu_g+\sigma_gz$. The way is $(\mu_r-\mu_g)+(\sigma_r-\sigma_g)z$. Square it and take the mean. The mean of $z$ is 0 and of $z^2$ is 1, so the mixed term disappears:

```math
\mathbb E\big[\text{way}^2\big]=(\mu_r-\mu_g)^2+(\sigma_r-\sigma_g)^2 .
```

With $\mu_r=0,\sigma_r=1$ and $\mu_g=0.5,\sigma_g=0.8$ this is $0.25+0.04=0.29$. Written with variances, the second term is $\sigma_r^2+\sigma_g^2-2\sigma_r\sigma_g$. In many dimensions the variances become covariance matrices $\Sigma_r$ and $\Sigma_g$, and the product of the standard deviations becomes a matrix square root:

```math
\text{FID}=\Vert\mu_r-\mu_g\Vert^2+\mathrm{Tr}\negthinspace\big(\Sigma_r+\Sigma_g-2(\Sigma_r\Sigma_g)^{1/2}\big).
```

Here $\mathrm{Tr}$ is the **trace**, the sum of the diagonal. If all matrices are diagonal, the formula is just the one-dimensional one, added up over all directions.

One practical remark. The product $\Sigma_r\Sigma_g$ is in general not symmetric, and its square root is numerically unpleasant. The matrix $\Sigma_r^{1/2}\Sigma_g\Sigma_r^{1/2}$ is symmetric, has the same eigenvalues, and its square root has the same trace. So good programs use this form. With fewer pictures than features the covariance has directions with variance zero, and then the result depends strongly on details of the program.

What does FID see? It sees missing variety. In the first table of this chapter, the model with one step had a spread of 0 where 1 was right. This gives a contribution of $(1-0)^2=1$, although each picture for itself is fine. What does it not see? It knows nothing about the prompt. If all red mugs are delivered to people who asked for blue ones and the other way round, the *set* is unchanged, and so is the FID. And it sees only what the feature network sees. [Stein and others](https://arxiv.org/abs/2306.04675) (2023) carried out a large experiment with people and found that no usual measure agrees strongly with human judgment, that diffusion models are judged unfairly by FID, and that features of the network DINOv2 give a richer picture than those of Inception.

### Does the picture fit the prompt?

A simple measure uses a model like CLIP (Chapter 26), which places texts and pictures in the same space. The **CLIP score** is the similarity of prompt and picture ([Hessel and others](https://arxiv.org/abs/2104.08718), 2021, for captions). It notices whether there is a mug at all. It is weak for “two mugs to the left of a candle”, because it compresses everything into one vector.

A better way asks questions. From the prompt, a language model makes a list: Is there a mug? Is it blue? Is there snow? Do the letters say WARM UP? A vision–language model answers each question by looking at the picture, and the score is the share of right answers. This is the idea of [TIFA](https://arxiv.org/abs/2303.11897) (Hu and others, 2023). [GenEval](https://arxiv.org/abs/2310.11513) (Ghosh and others, 2023) uses object detectors to check number, position and colour. If Tilda's picture passes 9 of 10 questions, we also know *which one* failed, and that is worth more than any total.

For letters there is a direct way: read them with a text recognizer and compare with the wanted words, for example with the edit distance of Chapter 86. For her mug, compare the features of the generated mug with those in her photos.

### Did an edit change only what it should?

An edit needs two numbers, never one. Let $M$ be the region that may change. Inside, we ask whether the wish was fulfilled. Outside, we compare point by point with the original. Three measures are common outside: the mean squared difference, a comparison of local structure, and LPIPS ([Zhang and others](https://arxiv.org/abs/1801.03924), 2018), which compares the inner features of a network and agrees better with what people see.

Why never one number? A model that does nothing at all has a perfect score outside. A model that draws a completely new picture has a perfect score inside. If one takes the average, both get 0.5 and look equally good, and both are useless. So report the pair, or count an edit as successful only if both limits are kept.

A fair test of an editing model also asks for things that are *not* there, for example “remove the candle” in a picture without a candle. The right answer is the unchanged picture or a question.

### Ask people, and calculate correctly

In the end, people decide. Marks from one to five drift: a strict judge gives 3 where a friendly one gives 5. Comparisons are more stable. Two pictures for the same prompt lie side by side, in random order and without names, and the person chooses the better one, for one clearly defined question.

From many comparisons between several models we want one number per model. The **Bradley–Terry model** gives each model a strength $\theta$ and assumes that model $i$ beats model $j$ with the probability

```math
P(i\text{ beats }j)=\frac{e^{\theta_i}}{e^{\theta_i}+e^{\theta_j}} .
```

Equal strengths give one half. A difference of $0.31$ gives $1/(1+e^{-0.31})=0.577$. Only differences matter, so one model gets the strength 0. The known ranking lists on the internet use the same formula with another scale, the Elo number, which is $400/\ln10\approx174$ times $\theta$.

How are the strengths found? Write $s_i=e^{\theta_i}$. We want the strengths under which each model wins, by calculation, as often as it really won. Model $i$ played $n_{ij}$ games against $j$, so the expected number of its wins is $\sum_jn_{ij}\thinspace s_i/(s_i+s_j)$. Set this equal to the real number $w_i$ and solve for the $s_i$ in front:

```math
s_i=\frac{w_i}{\sum_jn_{ij}/(s_i+s_j)} .
```

The $s_i$ also stands on the right, so we start with all strengths equal to 1 and repeat the calculation until nothing changes. With two models, 100 games and 60 wins, the first round gives $60/(100/2)=1.2$ and $40/50=0.8$. The ratio is $1.5=60/40$, and it stays.

How sure are we? Here a mistake is made very often. Eight people judge the same pair of pictures. These are eight votes, but not eight independent facts, because all see the same lucky or unlucky picture. The independent unit is the **prompt**. So to estimate the uncertainty, we draw whole prompts again and again with replacement, each with all its votes, and calculate the strengths anew. This is the **bootstrap by groups**.

```python
# People compare two pictures. From the votes we estimate one strength per model.
vote_rng = np.random.default_rng(9309)
MODELS = ["old", "new", "fast"]
TRUE = np.array([0.0, 0.35, -0.25])
N_PROMPTS, VOTES_EACH = 150, 8

def collect():
    """Votes: prompt, winner, loser. Each prompt favours some models."""
    taste = vote_rng.normal(0, 0.9, (N_PROMPTS, 3))
    rows = []
    for p in range(N_PROMPTS):
        for i, j in ((0, 1), (0, 2), (1, 2)):
            gap = TRUE[i] + taste[p, i] - TRUE[j] - taste[p, j]
            wins = vote_rng.binomial(VOTES_EACH, 1 / (1 + np.exp(-gap)))
            rows += [(p, i, j)] * wins + [(p, j, i)] * (VOTES_EACH - wins)
    return np.array(rows)

def fit(wins, rounds=200):
    """Bradley-Terry by the classical iteration; wins[i, j] = i beat j."""
    s = np.ones(3)
    games = wins + wins.T
    for _ in range(rounds):
        s = wins.sum(1) / (games / (s[:, None] + s[None, :])).sum(1)
        s /= s[0]
    return np.log(s)

def table(rows):
    wins = np.zeros((3, 3))
    np.add.at(wins, (rows[:, 1], rows[:, 2]), 1)
    return wins

votes = collect()
strength = fit(table(votes))
by_prompt = np.array([table(votes[votes[:, 0] == p]) for p in range(N_PROMPTS)])
def draw_again(n):
    return vote_rng.integers(0, n, n)

boot_prompt = np.array([fit(by_prompt[draw_again(N_PROMPTS)].sum(0))
                        for _ in range(500)])
boot_vote = np.array([fit(table(votes[draw_again(len(votes))]))
                      for _ in range(500)])
print(f"{len(votes)} votes on {N_PROMPTS} prompts")
for k in (1, 2):
    a = np.quantile(boot_vote[:, k], [0.025, 0.975])
    b = np.quantile(boot_prompt[:, k], [0.025, 0.975])
    win = 1 / (1 + np.exp(-strength[k]))
    print(f"{MODELS[k]:5s} against old: strength {strength[k]:+.2f}, wins {win:.3f}; "
          f"95% if votes were independent {a[0]:+.2f}..{a[1]:+.2f}, "
          f"by prompt {b[0]:+.2f}..{b[1]:+.2f}")

# The effect of choosing the best of several candidates.
quality_a = vote_rng.normal(-0.5, 1, (100_000, 8))
quality_b = vote_rng.normal(0.0, 1, (100_000, 8))
for na, nb in ((1, 1), (8, 1), (8, 8)):
    a, b = quality_a[:, :na].max(1), quality_b[:, :nb].max(1)
    print(f"A shows the best of {na}, B the best of {nb}: A wins {(a > b).mean():.3f}")
```

| Compared with the old model | Strength | Wins | 95% interval, votes taken as independent | 95% interval by prompt |
|---|---|---|---|---|
| New model | +0.31 | 57.7% | 0.23 to 0.41 | 0.14 to 0.49 |
| Fast model | −0.14 | 46.4% | −0.24 to −0.05 | −0.31 to 0.02 |

There were 3,600 votes, which sounds like a lot. For the fast model, the wrong calculation says “clearly worse than the old one”. The right one says that this is not certain, because its interval contains 0. If you want narrower intervals, ask fewer people about *more prompts*.

### Evaluate at matched selection and compute budgets

The last three lines of the output contain another trap. Model A is worse than model B in every respect: its quality is on average half a standard deviation lower. In a comparison of one picture against one, A wins 36 percent. But now A may draw eight pictures and show its best one. Then it wins 78 percent against a single picture of B. With best of eight on both sides, A wins only 28 percent.

So a comparison is fair only if both sides have the same budget, either the same number of candidates or the same machine time, and the report must say how the pictures were chosen. “We show typical examples” should mean: the first picture for each prompt, with a fixed seed. A better comparison for the product may well be at equal cost. If the fast model can draw 15 pictures in the time of one slow one, the honest question is what a user finds better: one of these, or one of those fifteen.

The rewriter of the prompts is also a part of the treatment. If model B gets rewritten prompts and A does not, the experiment tests the rewriter. Store the original prompt, the rewritten one and all versions, so that a surprising result can be explained later.

A single total can hide a damage. A new model may be better on average and much worse for small letters, hands, dark skin or motion. So define the questions in advance: following the prompt, beauty, letters, consistency in time, faithfulness to the person or thing, unwanted changes. Report them separately. And if a vision–language model is used as a judge, remember that it may share blind spots with the generator, especially if both come from the same family. Check it regularly against people.

### When the measure becomes the goal

Models of human preference such as [ImageReward](https://arxiv.org/abs/2304.05977), [PickScore](https://arxiv.org/abs/2305.01569) and [HPS v2](https://arxiv.org/abs/2306.09341) (all 2023) learn from large collections of human choices to predict which picture people prefer. They are used twice: to evaluate, and to train. One can adjust a generator directly to pairs of better and worse pictures ([Diffusion-DPO](https://arxiv.org/abs/2311.12908), Wallace and others, 2023), or by trial and reward ([Flow-GRPO](https://arxiv.org/abs/2505.05470), Liu and others, 2025, which reports large gains for counting and for letters).

As soon as a model is trained with a score, this score is no longer a good test. The model finds what the score likes, and not what people like. This is **reward hacking**. [Hong and others](https://arxiv.org/abs/2601.03468) (2026) examined it for picture models. Scores for beauty and for following the prompt both led to pictures with strange faults and high marks, and mixing several scores helped only in part. So keep at least one judge that has never been used in training, best of all people.

### What the users do

After the release, behaviour is evidence. The share of requests with a download, the number of attempts until a download, repeated requests with almost the same prompt, and the return on the next day tell more than any laboratory. A user who writes the same wish for the third time, in different words, is telling you that it was not understood. These numbers need an experiment with a random division of users (Chapter 96), because a new design of the page changes them as well.

**Safety** has its own tests, for each rule separately: how many forbidden pictures come through with a fixed set of difficult prompts, and how many innocent wishes are blocked. Both numbers belong to every release.

### Practice

**Question.** Real features have mean 2 and standard deviation 1. The generated ones have mean 2 and standard deviation 0.4. What is the Fréchet distance, and what does it tell you?

*Answer.* $(2-2)^2+(1-0.4)^2=0.36$. The centre is right, but the pictures are too similar to each other. A possible cause is too much guidance or too few steps.

**Question.** In 200 comparisons a new model wins 120 times. What is its strength against the old one, and its lead in Elo points?

*Answer.* $\theta=\ln(120/80)=0.405$, and $174\cdot0.405\approx70$ points.

**Question.** A vendor shows that its model wins 70 percent against ours. What do you ask?

*Answer.* Which prompts, and who chose them? Was it one picture each, with the first seed? Were prompts rewritten on both sides? What was the cost per picture? How many prompts, and how was the interval calculated? Were the judges blind, and what exactly were they asked?

## The bias of FID, and estimators without it

### Two samples from the same source do not have distance zero

Take 1,000 real pictures and, from the same source, another 1,000. The true distance is zero. The calculated FID is not. It is clearly positive, and it is larger the fewer pictures we take. Such a systematic error is called a **bias**. It has practical consequences, so we derive it.

Begin with the means in one dimension. The mean $\hat\mu_r$ of $n$ real values is not exactly $\mu_r$. It varies with variance $\sigma_r^2/n$. The other mean varies with $\sigma_g^2/n$. Let $D=\hat\mu_r-\hat\mu_g$. For every random number, the mean of the square is the square of the mean plus the variance. Therefore

```math
\mathbb E[D^2]=(\mu_r-\mu_g)^2+\frac{\sigma_r^2+\sigma_g^2}{n}.
```

The chance in the two means cannot cancel, because squares are never negative. In many dimensions we add this up over all directions, and the variances become the traces of the covariance matrices:

```math
\mathbb E\Vert\hat\mu_r-\hat\mu_g\Vert^2=\Vert\mu_r-\mu_g\Vert^2+\frac{\mathrm{Tr}\thinspace\Sigma_r+\mathrm{Tr}\thinspace\Sigma_g}{n}.
```

The second part of FID has the same problem. In one dimension it is $(\hat\sigma_r-\hat\sigma_g)^2$. For normal values, a standard deviation estimated from $n$ values has variance about $\sigma^2/(2n)$. Two of them, with the same true value, give $\sigma^2/n$ on average for the squared difference. So with $\sigma=1$ and $n=100$ in one single dimension, two samples of the same source have a mean distance of about $2/100+1/100=0.03$. With 2,048 features, as the Inception network delivers, these small contributions add up, and the second part becomes the larger one, since a covariance matrix contains very many estimated numbers. In general the bias behaves like

```math
\mathbb E[\mathrm{FID}_n]\approx\mathrm{FID}_\infty+\frac cn ,
```

where $c$ depends on the features *and on the model*.

[Chong and Forsyth](https://arxiv.org/abs/1911.07023) (2019) drew two conclusions. Values for different numbers of pictures cannot be compared. And even with the same number, model A can win only because its $c$ is smaller. Their remedy is simple: calculate FID for several $n$, draw the values against $1/n$, lay a straight line through them, and read off where it meets $1/n=0$.

By hand: for $n=5{,}000$ we find 12, and for $n=10{,}000$ we find 10. The first point lies at $1/n=0.0002$, the second at $0.0001$. The slope is $2/0.0001=20{,}000$, so the value at zero is $10-20{,}000\cdot0.0001=8$. Both measured values were far from it.

### A distance that is right on average

Another way is a distance that has an estimator without bias. The **maximum mean discrepancy**, MMD, compares similarities. Let $k(x,y)$ be a similarity of two pictures, for example $e^{-\Vert x-y\Vert^2/(2s^2)}$, which is 1 for equal and almost 0 for very different features. If both clouds are the same, then a picture is on average as similar to one of its own cloud as to one of the other. So

```math
\mathrm{MMD}^2=\mathbb E\thinspace k(x,x')+\mathbb E\thinspace k(y,y')-2\thinspace\mathbb E\thinspace k(x,y)
```

is zero for equal clouds, where $x,x'$ are two different real pictures and $y,y'$ two different generated ones. Each of the three terms is a mean, and we estimate a mean by a mean, which has no bias. There is only one thing to respect. A picture must not be compared with itself, because $k(x,x)=1$ would raise the first two terms. For two clouds of two values each, $x=(0,1)$ and $y=(0,2)$, with $s=1$: the first term is $e^{-1/2}=0.607$, the second $e^{-2}=0.135$. The four mixed pairs have distances 0, 2, 1, 1 and similarities 1, 0.135, 0.607, 0.607, with the mean 0.587. So the estimate is $0.607+0.135-1.174=-0.43$. A negative estimate of a squared distance looks like an error. It is not. An estimator that is right on average must sometimes lie below zero if the truth is near zero.

[CMMD](https://arxiv.org/abs/2401.09603) (Jayasumana and others, 2023) uses this distance with features of CLIP instead of Inception. The authors report that FID contradicts human raters in their tests and that it changes with the size of the sample.

The program knows the truth, because it draws from two normal distributions in 32 dimensions.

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

| Pictures $n$ | Mean distance (exact: 0.1644) |
|---|---|
| 500 | 1.2763 |
| 1,000 | 0.6859 |
| 2,000 | 0.4270 |
| 5,000 | 0.2742 |
| 20,000 | 0.1918 |

With 500 pictures the result is almost eight times the truth, and with 20,000 it is still 17 percent too large. The line through the values from 2,000 to 20,000 meets zero at 0.1674, only 2 percent too high. The line through the *small* samples from 500 to 2,000 gives 0.1318, which is 20 percent too low, because there the terms with $1/n^2$ also matter. So the extrapolation works only with large samples. The MMD between two samples of the same source is on average $0.00016$ and $0.00004$, which is zero within its random error.

### Practice

**Question.** Paper A reports 10.2 with 10,000 pictures and paper B 9.6 with 50,000. Who is better?

*Answer.* Unknown. B profits from the smaller bias. I would generate pictures with both, take the same real pictures, the same feature program and several sizes $n$, and extrapolate. And then I would ask people, since a difference of 0.6 may mean nothing for them.

**Question.** Why does the bias not disappear if both models are tested with exactly 5,000 pictures?

*Answer.* Because $c$ depends on the model. A model whose features vary more has a larger $c$.

## Video: a hundred pictures that must agree

### Consistency has a price

Tilda's third wish is a film of five seconds. A film is not a list of 120 good pictures. If each were drawn alone, the mug would change its handle 24 times per second. So all frames are generated *together*. Every token can look at every other, at least indirectly. We have already calculated the price: 111,600 tokens and 58 minutes of one accelerator with 50 steps and guidance. With a distilled model of 8 passes it is under 5 minutes.

And a film of one minute? If all tokens look at all others, the attention grows with the square of the length. The alternative is to make **segments**: five seconds, then the next five, where the new part sees the last second of the old one. The cost then grows only in proportion to the length. The first half of the next program compares the two.

```python
# How the cost of a video grows with its length, whole or in segments.
def video_tokens(seconds, fps=24, height=720, width=1280):
    frames = int(seconds * fps) + 1
    return (1 + (frames - 1) // 4) * (height // 16) * (width // 16)

def pass_cost(n_new, n_seen, P=1.3e10, L=48, d=4608):
    """One network call: n_new tokens are computed, each looks at n_seen."""
    return 2 * P * n_new + 4 * L * n_new * n_seen * d

SPEED, CALLS = 4e14, 8
print("seconds   all at once   segments of 5 s that also see the last second")
for seconds in (5, 10, 20, 60):
    n = video_tokens(seconds)
    whole = CALLS * pass_cost(n, n)
    block, memory = video_tokens(5), video_tokens(1)
    parts = CALLS * (pass_cost(block, block)
                     + (seconds // 5 - 1) * pass_cost(block, block + memory))
    print(f"{seconds:7d}  {whole / SPEED / 60:8.1f} min  {parts / SPEED / 60:8.1f} min")

# Live video: pieces of 4 frames, 24 frames per second.
live_rng = np.random.default_rng(9311)
piece = 4 / 24
for mean in (0.120, 0.155):
    for reserve in (1, 3):
        stops = 0
        for run in range(200):
            work = mean * live_rng.lognormal(-0.02, 0.2, 360)
            ready = np.cumsum(work)
            clock = ready[reserve - 1]
            for k in range(360):
                if ready[k] > clock + 1e-9:
                    stops += 1
                    clock = ready[k]
                clock += piece
        print(f"piece in {mean * 1000:.0f} ms, start with {reserve} ready: "
              f"{stops / 200:.2f} stops per minute")
```

| Length | All at once | In segments of 5 s |
|---|---|---|
| 5 s | 4.6 min | 4.6 min |
| 10 s | 16.1 min | 10.1 min |
| 20 s | 59.7 min | 21.0 min |
| 60 s | 509.4 min | 64.8 min |

For one minute of film, segments are eight times cheaper. But they have two weaknesses. The model sees its own small errors as input and adds new ones, exactly as in Tilda's ten edits. This slow decay is called **drift**, and Chapter 157 shows with a program how it grows. The second weakness is forgetting. If the camera turns away from the mug and returns after ten seconds, the model may draw another mug. Possible remedies are a reference picture that every segment sees, a memory of selected earlier frames, and training with the model's own faulty results, as in [Self Forcing](https://arxiv.org/abs/2506.08009) (Huang and others, 2025).

A practical service adds a plan above it. A language model divides a story into **shots**, for each shot a picture is made first, the user approves it, and only then does the expensive film begin. This is how films are made without computers too: first the drawing, then the camera. It saves the most money, because mistakes are found while they cost cents.

### Live video: a piece must be ready before it is needed

If a video character talks with a user, the frames must be made as fast as they are shown. With 24 frames per second and pieces of four frames, each piece has $4/24=166.7$ ms. A normal video model is useless here, because its first frame depends on the last one. One needs a model that looks only backwards and stores its past in a cache like a language model ([CausVid](https://arxiv.org/abs/2412.07772), Yin and others, 2024), and it needs very few steps.

Suppose a piece takes on average 155 ms. This is less than 166.7, so everything seems fine. But the time varies. If one piece takes 200 ms, the picture freezes, unless some pieces have been prepared. The second half of the program counts such stops during one minute.

| Mean time per piece | Start with 1 piece ready | Start with 3 pieces ready |
|---|---|---|
| 120 ms | 0.05 stops per minute | 0.00 |
| 155 ms | 0.98 stops per minute | 0.00 |

A small **buffer** removes the stops. It costs time at the beginning: two more pieces are two times 155 ms. So here too, reserve and quick start pull in opposite directions, as in Chapter 86 for sound. A real example shows what is possible now. [Runway Characters](https://arxiv.org/abs/2611.05642) (Agarwal and others, 2026) serves a model with about 57 billion weights in such pieces with four GPUs per conversation. The authors brought the time per piece from 240.9 to 159.3 and later to 147.4 ms, below the limit of 166.7. A special detail of that work: 29 percent of the time had been spent on doing the same preparation of old data again and again. Looking for repeated work often helps more than a faster chip.

In such a service, the unit of planning is not the job but the **session**. It occupies its machines as long as the user talks, and also while he is thinking. So the number of simultaneous sessions follows from Little's law: arrivals per second times mean duration. With 2 new conversations per second and 90 seconds each, 180 run at the same time. With four GPUs each, 720 GPUs are needed, plus a reserve.

### Sound that belongs to the picture

The film shows steam, and Tilda would like the quiet sound of a winter morning. There are two ways. One can add sound afterwards with a model that watches the finished film, such as [MMAudio](https://arxiv.org/abs/2412.15322) (Cheng and others, 2024). It needs to know not only *what* is to be heard but *when*: the click must come in the frame in which the mug touches the wood. Or one model makes both together, with one stream of tokens for the picture and one for the sound that look at each other in every step. [LTX-2](https://arxiv.org/abs/2601.03233) (2026) uses 14 billion weights for the picture and 5 billion for the sound. The [Seedance](https://arxiv.org/abs/2604.14148) models (2025 and 2026) also produce both jointly. The second way is better for speaking faces, and the first is easier to repair, because the sound can be changed without computing the film again.

### Evaluating a film

A film can fail in ways that no single frame shows. Does the thing keep its identity? Is the movement smooth, or does it flicker? Does anything move at all? Does water flow downwards? [VBench](https://arxiv.org/abs/2311.17982) (Huang and others, 2023) divides the question “is it good?” into 16 such dimensions with separate tests. The division is important, since some of them pull against each other. A film in which nothing moves has perfect stability. If a team reports only consistency, ask for the amount of movement as well.

### Interview follow-up: temporal subsampling is a changed evaluation

Suppose the safety filter for films looks at one frame per second. How much does it miss? Let the forbidden thing be visible for $D$ seconds, and let the filter look every $\Delta$ seconds, with a random beginning. If $D\ge\Delta$, at least one look falls into the interval. If $D$ is smaller, imagine the time between two looks as a line of length $\Delta$. The thing begins somewhere on this line, and every place is equally probable. It is seen only if the next look comes within $D$ seconds, so only if it begins in the last piece of length $D$. The probability of this is $D/\Delta$. So

```math
P(\text{missed})=\max\left(0,\ 1-\frac D\Delta\right).
```

A single frame at 24 per second lasts $D=1/24$ seconds. With one look per second, it is missed with probability $1-0.042=95.8$ percent. This is the chance of not *looking* at it. A filter may also look and not notice.

So “our filter finds 99 percent” is a statement about the frames that were shown to it, and not about the film. Whoever changes the interval changes the test. The right order is: first define which events must be found, how short they may be, and how many may be missed. Then choose the interval. It is efficient to look at every frame with a tiny model and to give the suspicious places to a large one. And be careful with reduced pictures. Small letters that a person can read in full size may have disappeared in the small copy that the filter sees.

### Practice

**Question.** A model with 4 passes needs 30 machine seconds for five seconds of film. How long does the user wait with 6 machines at 75 percent efficiency? How many machine seconds are used?

*Answer.* $30/(6\cdot0.75)=6.7$ seconds, and $6\cdot6.7=40$ machine seconds.

**Question.** A logo is visible for 0.3 seconds. The filter looks twice per second. How often is it missed at least by the choice of frames? Which interval finds it surely?

*Answer.* $1-0.3/0.5=40$ percent. An interval of 0.3 seconds or less is always enough for a look, but not for a recognition.

## Watermark detection as a hypothesis test

Tilda's advert is on the internet. A newspaper wants to know: was this made by a machine? There are three different ways to answer, and they are often confused. A **detector for traces** guesses from the look of the picture. It ages with every new model, and it can accuse real photos. A **watermark** is a hidden signal that the generator puts in on purpose. A **credential** is a signed note attached to the file. We begin with the watermark, because it contains the mathematics.

### Hide a pattern, and find it again

Let the picture have $n$ numbers $y_1,\dots,y_n$. These may be points, frequencies or parts of the latent. The service has a secret **key**: a list of $n$ random signs $k_i$, each $+1$ or $-1$. To mark a picture, it adds a tiny $\varepsilon k_i$ to each number. Nobody can see it.

The detector multiplies each number by the sign of the key and adds everything up:

```math
z=\frac{\langle y,k\rangle}{\hat\sigma_y\sqrt n},\qquad \langle y,k\rangle=\sum_iy_ik_i .
```

Here $\hat\sigma_y$ is the measured standard deviation of the $y_i$. What does this give for an *unmarked* picture? The picture knows nothing of the key. So each term $y_ik_i$ is $+y_i$ or $-y_i$ with equal probability, its mean is 0, and its variance is $y_i^2$. The variances of independent terms add up to $\sum_iy_i^2$. If we first subtract the mean brightness from all $y_i$, this sum is $n\hat\sigma_y^2$. So the sum has standard deviation $\sigma_y\sqrt n$, and after the division $z$ has standard deviation 1. As a sum of many small independent terms, $z$ is nearly normally distributed.

This is remarkable. We made no assumption about the picture at all. It may be a photo, a drawing or a black square with some noise. The chance comes from the *key*. So the rate of false accusations depends only on the threshold $\tau$: it is $1-\Phi(\tau)$, where $\Phi(\tau)$ is the probability that a standard normal value lies below $\tau$. For $\tau=4.753$ this is one in a million, for every kind of picture. It holds for a single key. If a detector tries $m$ keys, for example one per customer, the rate can become up to $m$ times as large.

And for a *marked* picture? Each term now contains $\varepsilon k_i\cdot k_i=\varepsilon$, because the square of a sign is 1. These do not cancel. They add up to $n\varepsilon$, while the chance grows only with $\sqrt n$. Divided by $\sigma_y\sqrt n$, the mean of $z$ is

```math
\frac{\varepsilon\sqrt n}{\sigma_y}.
```

By hand: with $\varepsilon=0.05$, $\sigma=1$ and $n=16{,}384=128^2$ we get $0.05\cdot128=6.4$, clearly above 4.753. The mark is twenty times weaker than the picture, and yet it can be found, because 16,384 whispers say the same thing.

### What editing destroys

Now somebody cuts the picture, puts a sticker on it, or saves it with stronger compression. Let a share $\rho$ of the numbers be replaced by something foreign. Only $(1-\rho)n$ of them still carry the signal. Let noise of variance $\sigma_e^2$ be added to the rest. The new variance of all numbers is about $\sigma_h^2+(1-\rho)\sigma_e^2+\varepsilon^2$, with $\sigma_h^2$ for the picture itself. So the mean becomes

```math
\frac{\varepsilon(1-\rho)\sqrt n}{\sqrt{\sigma_h^2+(1-\rho)\sigma_e^2+\varepsilon^2}} .
```

The signal falls in proportion to the destroyed share. If 40 percent are gone, $6.4$ becomes $3.84$, below the threshold. More numbers or a stronger pattern help, and a stronger pattern will be visible at some point.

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

| Edit | Mean of $z$: measured, predicted | Found at a false rate of one in a million |
|---|---|---|
| None | 6.37, 6.39 | 94.1% |
| Noise of half the size of the picture | 5.71, 5.72 | 82.6% |
| 40% replaced | 3.82, 3.84 | 17.1% |
| 70% replaced, and noise | 1.87, 1.85 | 0 |
| 90% replaced | 0.64, 0.64 | 0 |

For 8,000 unmarked pictures, the mean of $z$ was $-0.003$ and the spread $0.991$, and $0.97$ percent lay above the threshold for 1 percent. So the promise about false accusations holds. The promise about *finding* is much weaker, and it depends on what happened to the picture.

How rarely must a detector err? Suppose a platform checks one billion real photos, and one in a million is accused. That makes 1,000 false accusations. If there are also 100,000 marked pictures, and 90 percent of them are found, then 90,000 of 91,000 alarms are right, 98.9 percent. With a false rate of one percent, there would be ten million false alarms, and an alarm would mean almost nothing.

### Better marks, and their enemies

The simple pattern above lives in the finished picture. Newer systems use networks for hiding and for finding, and train them with cropped, compressed and rotated pictures. [SynthID-Image](https://arxiv.org/abs/2510.09263) (Gowal and others, 2025) describes a system of Google that is based on deep learning, and that by then had marked more than ten billion pictures and frames. Other methods put the mark into the generator itself. [Stable Signature](https://arxiv.org/abs/2303.15435) (Fernandez and others, 2023) changes the decoder a little. [Tree-Ring](https://arxiv.org/abs/2305.20030) (Wen and others, 2023) puts a pattern into the *start noise*, and the detector runs the generation backwards to find it. [Gaussian Shading](https://arxiv.org/abs/2404.04956) (Yang and others, 2024) also works in the start noise, but keeps its distribution unchanged, so that the quality cannot suffer. For texts one prefers a secret half of the words a little at each place ([Kirchenbauer and others](https://arxiv.org/abs/2301.10226), 2023), and the test is the same idea: count, and compare with chance.

A mark can also carry a number, for example 64 bits with the name of the model and the job. Then the detector must check that a *plausible* number was found. A [comparison of 2026](https://arxiv.org/abs/2610.04151) (Kazempourradi and others) found a well-known family of marks whose detector reported something on 6 to 15 percent of unmarked pictures. The authors recommend testing for the expected number.

Two kinds of attack must be distinguished. The first **removes** the mark. An attacker can add noise and let a generator clean the picture again, and [Zhao and others](https://arxiv.org/abs/2306.01953) (2023) prove and show that marks at the level of points do not survive this. The second kind **forges** the mark. Somebody transfers a genuine mark to a picture of his own and so accuses the service of having made it. This has been shown for marks in the start noise ([Müller and others](https://arxiv.org/abs/2412.03283), 2024) and for commercial systems ([Dong and others](https://arxiv.org/abs/2503.22330), 2025). It follows that robustness against everyday edits is not security against an enemy. A detector that anybody can ask as often as he likes helps the attacker, so its use is limited. And a mark alone is never proof in a dispute.

### Credentials: a signed note

A **content credential** follows the open standard of the coalition C2PA. The note contains statements, called assertions, such as “made with generator X” or “cropped with program Y”. It contains a **hash** of the picture, a short number that changes completely when a single point changes. This is the **hard binding**. And all of it is signed with a private key, so that everybody can check with the public certificate who signed it and that nothing was changed since then.

The strength and the weakness are opposite to those of a watermark. The note can be checked without any uncertainty. But it is easy to remove: a screenshot has no note. So the two are combined. The watermark contains the number of the note, and if the note was lost, the mark leads to a copy in a public list. This is called a **soft binding**. The program plays through the cases.

```python
import hashlib
import hmac
import json

# A signed note about a picture. Real systems sign with a private key whose
# public half stands in a certificate; here one secret key plays both roles.
KEY = b"only the service knows this"

def sign(note):
    text = json.dumps(note, sort_keys=True).encode()
    return hmac.new(KEY, text, hashlib.sha256).hexdigest()

def make_note(picture, made_by_ai, mark_id):
    note = {"made with": "generator" if made_by_ai else "camera",
            "mark": mark_id,
            "sha256": hashlib.sha256(picture.tobytes()).hexdigest()}
    return {"note": note, "signature": sign(note)}

def verdict(picture, credential, mark_found, registry):
    if credential is None:
        if mark_found in registry:
            return "note was lost, found again by the mark: " + (
                registry[mark_found]["note"]["made with"])
        return "nothing known (which proves nothing)"
    if not hmac.compare_digest(sign(credential["note"]), credential["signature"]):
        return "note was changed"
    if hashlib.sha256(picture.tobytes()).hexdigest() != credential["note"]["sha256"]:
        return "note is genuine, but the picture is not the one it describes"
    if mark_found and credential["note"]["made with"] == "camera":
        return "conflict: the note says camera, the mark says generator"
    return "valid: made with " + credential["note"]["made with"]

pic_rng = np.random.default_rng(9312)
picture = pic_rng.integers(0, 256, (32, 32), dtype=np.uint8)
credential = make_note(picture, True, "M-17")
registry = {"M-17": credential}
resaved = (picture // 4 * 4).astype(np.uint8)
forged = json.loads(json.dumps(credential))
forged["note"]["made with"] = "camera"
print("original:      ", verdict(picture, credential, "M-17", registry))
print("re-saved:      ", verdict(resaved, credential, "M-17", registry))
print("text changed:  ", verdict(picture, forged, "M-17", registry))
print("note removed:  ", verdict(resaved, None, "M-17", registry))
print("all removed:   ", verdict(resaved, None, None, registry))
print("washed:        ", verdict(picture, make_note(picture, False, None),
                                 "M-17", registry))
```

Read the six lines slowly, because interviewers like exactly these cases. A changed note is discovered. A picture that was saved again no longer fits to its note, although nobody had bad intentions. A lost note can be found through the mark. If everything is gone, we know *nothing*, and this must be said to the user in these words. A picture without a mark is not “real”. The last case is a contradiction: a valid note says “camera”, and the mark says “generator”. [Nemecek and others](https://arxiv.org/abs/2603.02378) (2026) showed that such pictures can be produced with ordinary programs, because note and mark are checked separately. The remedy is simple: check both together and report the conflict.

One more limit. The signature proves *who says it*, not that it is *true*. The explanation of the standard says this itself: the note does not tell whether the content is true or factual. And a [security analysis](https://arxiv.org/abs/2604.24890) of 2026 (Golaszewski and others) concludes that the present specification misses its own security goals and should not yet be relied on for evidence in court or for journalism. Use it, but do not promise more than it can do.

### Practice

**Question.** A mark has strength 0.02 compared with the spread of the picture. How many numbers are needed so that the mean of $z$ is 8? What happens if half of them are destroyed?

*Answer.* $0.02\sqrt n=8$ gives $\sqrt n=400$, so $n=160{,}000$. After the damage the mean is about 4, below a threshold of 4.75.

**Question.** The detector looks for the marks of 10,000 customers, each with its own key, with a threshold for one in a million. How large can the rate of false alarms per picture become?

*Answer.* Up to $10{,}000\cdot10^{-6}=1$ percent. To stay at one in a million in total, each key would need $10^{-10}$, a threshold of about 6.4. It is better to have one common key that says “ours”, and to read the customer's number only after that.

**Question.** The press office writes: “Pictures without our mark are genuine.” Correct the sentence.

*Answer.* “If our mark is found, the picture was very probably made or changed with our service. If it is not found, we cannot say anything about its origin.”

## Rights, consent and the law

This section is no legal advice, and rules change quickly. It describes the state of December 2026 as far as we could check it. Its purpose is to show what a designer must ask the legal department, and which functions the system needs so that the answer can be carried out.

### Duties to mark

In the European Union, [Article 50 of the AI Act](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-50) has applied since 2 August 2026. It divides the duty. The *provider* of a generator must make sure that its pictures, sounds, films and texts are marked in a form that machines can read, as far as this is technically possible. Normal assistance in editing that does not essentially change the content is exempt. The *user* in a professional role who shows a **deepfake**, a deceptively real picture of existing persons, things or events, must say openly that it is artificial. For obviously artistic or satirical works, a more discreet notice is enough. For systems that were on the market before August 2026, the duty of machine-readable marks began on 2 December 2026. A voluntary [code of practice](https://digital-strategy.ec.europa.eu/en/faqs/code-practice-transparency-ai-generated-content) from June 2026 describes how the duties can be fulfilled. China has had rules for visible labels and for hidden labels in the data of the file [since 1 September 2025](https://loeb.com/en/insights/publications/2025/03/chinas-ai-labeling-measures-and-mandatory-national-standards-take-effect-september-1).

### Protection of people

Since 2 December 2026, according to the page of the European Commission, [Article 5 of the AI Act](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-5) also forbids certain systems that produce realistic intimate pictures, sound or films of a recognizable person without her explicit consent, or material of child abuse. For the intimate pictures the page names two cases. Either this is the purpose of the system. Or the system can foreseeably and repeatedly be brought to do it, and it has no reasonable and adequate technical protection against it. The second case concerns every general picture service: missing filters can themselves be the violation. In the United States, the Take It Down Act obliges platforms to remove intimate pictures that were published without consent within 48 hours after a valid report, and to look for identical copies. This includes artificial ones. The [Federal Trade Commission](https://www.ftc.gov/business-guidance/resources/complying-take-it-down-act) has supervised this since 19 May 2026.

For the design this means: a form for reports that works without an account, a number for each report, a clock that starts with it, a person on duty also at weekends, and a list of hashes of removed pictures, so that they cannot be uploaded again. Exact hashes find identical files. For slightly changed copies, one needs the similarity hashes of Chapter 85.

### Whose picture is it?

Two questions must be kept apart. The first concerns the *result*. In the United States, the Copyright Office explained in [January 2025](https://www.copyright.gov/newsnet/2025/1060.html) that a work is protected only if a human being contributed enough creative expression. Prompts alone are not enough. A human work that remains visible in the result, or a creative arrangement and further work, can be protected. For Tilda this means that the text and the arrangement of her advert may belong to her, but perhaps not the snow. So the log of her own changes is useful to her.

The second question concerns the *training*. May a model learn from protected pictures without permission? There is no general answer, and the courts of different countries are only beginning. In December 2026, the Court of Appeal of England and Wales decided the case of Getty Images against Stability AI. According to a [report on the judgment](https://ipkitten.blogspot.com/2026/12/stability-ai-v-getty-images-sparkly.html), the weights of the model are not an “infringing copy”, since an infringing copy must first of all be a copy of the work. The three questions that the report lists for this appeal do not include whether the training itself needs a licence.

One technical fact matters for both questions. Models can repeat single training pictures. [Carlini and others](https://arxiv.org/abs/2301.13188) (2023) extracted more than a thousand of them from well-known models, among them photos of private persons and logos, and [Somepalli and others](https://arxiv.org/abs/2212.03860) (2022) also found copies. Most of the extracted pictures had been in the training data many times (Chapter 24). So removing duplicates from the data (Chapter 85) is also protection of rights. And the service can compare its results with the training pictures and stop those that are almost equal.

### What the system must be able to do

From all this follow some functions that cost little at the beginning and much afterwards. For every training picture, the source and the permission are stored. For every generated picture, the job knows model, prompt, reference pictures and marks. Consent has a date and a purpose and can be withdrawn. Rules can be switched by country, because what is allowed in one country is forbidden in another. And there is a log of decisions which a court or an authority can read, but which contains no more personal data than necessary.

### Practice

**Question.** A user uploads a photo of a colleague and writes “make him look drunk at the party”. No rule about nudity or violence is broken. What should happen?

*Answer.* The service should refuse. A real, recognizable person is shown in a degrading and false situation, probably without his consent. A filter that knows only categories such as nudity would let it pass. So the rule must be formulated around the *person*: realistic changes of recognizable people need consent, and degrading ones are excluded.

**Question.** A photographer asks that his pictures be removed from the training. Which records do you need, and what can you honestly promise?

*Answer.* I need the source of every training picture and a similarity search that also finds copies. I can promise that they will not be used in the next training. The present model has already learned from them, and removing the influence of single pictures exactly would mean training again. Until then, I can block prompts with his name and compare results with his pictures.

## Serving vision-language models

So far pictures came *out* of the machine. Now they go in. Tilda photographs an invoice and asks Atelier's assistant: “How much VAT did I pay?” Chapter 158 explains how such models are built and trained. Here we ask what they cost in operation.

### What a picture costs as input

An encoder cuts the picture into patches and turns them into tokens. These stand in the same sequence as the words of the question. With patches of 14 points, a picture of $336\times336$ gives $(336/14)^2=24^2=576$ tokens. In rough terms, that is as many tokens as a full page of text.

At this size, the small print of an invoice cannot be read. So large pictures are cut into **tiles** of 336 points, and each tile is encoded alone. A small copy of the whole picture, the **thumbnail**, is added so that the model does not lose the overview. A photo of $2{,}048\times1{,}536$ points needs $\lceil2048/336\rceil=7$ tiles in one direction and $\lceil1536/336\rceil=5$ in the other. The brackets mean rounding up. With the thumbnail, there are 36 pictures of 576 tokens, 20,736 in total. One invoice has become a small book.

Before the model can say its first word, it must read all of this. This phase is called **prefill** (Chapter 89), and its cost is $2PN$ as above. For a model with 70 billion weights this makes $2\cdot7\times10^{10}\cdot20{,}736=2.9\times10^{15}$ operations, more than a whole generated picture. And these tokens then occupy memory during the entire conversation. The numbers for other sizes are in the laboratory at the end of this chapter.

### Four ways to make it cheaper

**Look only as closely as needed.** To say “this is a cat”, 576 tokens are plenty. For the invoice they are not. So a small classifier decides first: photo or document? It costs almost nothing. If 80 percent of the uploads are photos with 576 tokens and 20 percent documents with 20,736, the mean is $0.8\cdot576+0.2\cdot20{,}736=4{,}608$ instead of 20,736. If the classifier errs, the answer is wrong for a reason that nobody sees in the text. So the model should be able to ask for a closer look at a region.

**Compress the tokens.** Neighbouring tokens can be joined, for example four into one, or a small network with a fixed number of questions summarizes the picture. This is called pooling, merging or resampling. It saves the most and harms small text first.

**Do not encode twice.** Tilda asks five questions about the same invoice. The encoder must run only once. Its result is stored under the hash of the picture *and* the version of the encoder. If the conversation continues on the same machine, even the keys and values of the language model can be used again (Chapter 89). The picture should then stand at the *beginning* of the conversation, because only equal beginnings can be reused.

**Separate the encoder.** Encoding is a short, dense calculation that likes large batches. Writing the answer is a long sequence of small steps limited by memory. If both share a machine, a user with 20 photos makes all others wait for their next word. So the encoder can get its own machines. This is **EPD disaggregation**, encode, prefill, decode ([Singh and others](https://arxiv.org/abs/2501.05460), 2024). The authors report up to 71 percent less time to the first word. The disadvantage is that the tokens must be sent over the network. With 20,736 tokens of 4,096 numbers and 2 bytes, that is 170 MB. With a connection of 10 GB per second this takes 17 ms, which is acceptable.

### Practice with image tokens and text queries

There are two ways to bring picture and text together, and an interviewer may ask you to compare their cost. Let the picture have $I=256$ tokens and the text $T=64$.

In the first way, all tokens stand in *one* sequence, and each looks at each. That makes $(I+T)^2=320^2=102{,}400$ pairs in each layer and each head. In the second way, the text looks at itself, which gives $T^2=4{,}096$ pairs, and in an additional layer the text looks at the picture. This is **cross-attention**. Each of the 64 text tokens asks a question to each of the 256 picture tokens: $TI=16{,}384$ pairs. The table of scores has 64 rows and 256 columns, and the result has one vector for each *text* token. Together these are 20,480 pairs, five times fewer.

This does not prove that the second way is better. The counts leave out the encoder, the additional weights and the widths. And something is missing in the second way: the tokens of the picture never look at the text, nor, in these layers, at each other. In the first way the picture can be understood differently depending on the question, if the mask allows it. In many models it does not, since the picture stands first and may only look backwards. So test with three kinds of tasks: one picture and a simple question, several pictures that must be compared, and pure text. Measure the quality and the time to the first word before you decide.

### Practice

**Question.** A photo of $1{,}000\times700$ points is cut into tiles of 336 with one thumbnail. How many tokens does it give?

*Answer.* $\lceil1000/336\rceil=3$ and $\lceil700/336\rceil=3$, so $9+1=10$ pictures with 576 tokens, 5,760.

**Question.** After an update of the encoder, some answers about old conversations are nonsense. What happened?

*Answer.* The stored results of the old encoder were given to the new model. The two speak different languages, even if the vectors have the same length. The version of the encoder belongs into the key of the cache.

**Question.** The assistant reads “1,300” on an invoice where “1,800” is written. How do you find out who is to blame?

*Answer.* I look at the picture exactly as the model received it, after scaling and tiling. If a person cannot read the number there, the resolution is the problem. If it is readable, I cut out the region and ask again. If the answer is now right, the model had not looked closely enough. For sums, I also let a classical text recognizer read the number and compare both.

## Data for multimodal training

What Atelier's model can do was decided long before Tilda came, by the choice of its data. The sources are pictures with descriptions from the web, documents in which text and pictures alternate, films with transcripts, and sound. Chapter 90 describes the general machinery for large data, and Chapter 158 the details for models that see. Here is what is special for generators.

**Does the text belong to the picture?** The describing text of a web picture is often “IMG_2034” or an advertisement. So one calculates the similarity of picture and text with a model like CLIP and throws away the worst pairs. If the limit is too strict, rare things disappear, because the model that filters knows them badly.

**Is the picture good?** Small, blurred or overlaid pictures are removed, and an **aesthetic predictor**, a model trained on ratings of beauty, sorts the rest. Every such filter has a taste. What it does not like, the generator will never draw.

**Is it there twice?** Copies waste calculation and increase the risk that a picture is learned by heart. They are found with similarity hashes and with features (Chapter 85).

**Write better descriptions.** This step is called **recaptioning**, and it is very effective. A vision–language model describes each picture anew, in full sentences: objects, colours, positions, text. The model is then trained with these. OpenAI described this for DALL-E 3 in the report [“Improving image generation with better captions”](https://cdn.openai.com/papers/dall-e-3.pdf) (2023), and [PixArt-α](https://arxiv.org/abs/2310.00426) (Chen and others, 2023) also uses dense automatic descriptions to train with much less calculation. In the terms of our first program, better captions reduce the 20 percent of blue mugs that are called “red”. They also explain why the rewriter of prompts is needed later: a model that was trained with long descriptions wants long descriptions.

**What may not be in it?** Illegal material is removed with lists of known hashes and with classifiers. Content that the generator must not produce is best not learned at all. Pictures without permission, or with an objection by their owner, are left out, and the record of it is kept.

**Who is in it?** If 90 percent of the pictures with the word “doctor” show men, the generator will show men, and guidance makes it even more extreme, as the table for $w$ has shown: the majority of 80 percent became 100. So the generator does not simply mirror the data. It exaggerates them. Measure this with neutral prompts for professions and countries, correct it in the data and in the captions, and be careful with corrections in the rewriter, which can be wrong in a historical scene.

### Practice

**Question.** Of 2 billion pairs, a filter keeps 30 percent, the removal of copies then 80 percent, and the check of rights 60 percent. How many remain?

*Answer.* $2\cdot0.3\cdot0.8\cdot0.6=0.288$ billion, 288 million. The expensive step of new descriptions should come last, so that it runs only for these.

**Question.** A model trained with new, long descriptions is worse for prompts of two words. Why, and what helps?

*Answer.* It has hardly ever seen short texts. I would mix in a part of short and original descriptions in training, or let the rewriter lengthen short prompts.

## Research state, 2023–2026

This section orders what is in motion. The works were read as abstracts, unless the reading list says something else. The numbers come from their authors.

**Drawing and editing grow together.** Around 2023, there was one model for pictures, one for editing and one for each control. Now a single model reads text and several pictures and does all of it. Examples whose reports are public are [FLUX.1 Kontext](https://arxiv.org/abs/2506.15742) (2025), [Qwen-Image-2.0](https://arxiv.org/abs/2605.10730) and [Qwen-Image-2.1](https://arxiv.org/abs/2612.18943) (2026). The last one also makes transparent pictures. The reader in front of the generator is a vision–language model, instructions may contain about a thousand tokens, and long texts in the picture have become a main goal. Very large pictures are made in tiles that see their neighbours and a small overview ([Qwen-Image-HD](https://arxiv.org/abs/2611.32736), 2026).

**Learning from rewards.** After the normal training, generators are improved with rewards, as language models are ([Flow-GRPO](https://arxiv.org/abs/2505.05470), 2025; [Qwen-Image-2.0-RL](https://arxiv.org/abs/2606.27608), 2026, with separate judges for following the prompt, beauty and faces). The known difficulty is reward hacking.

**Few steps are normal.** Reports on new models now describe a fast version with a few steps beside the large one, for example [Qwen-Image-Flash](https://arxiv.org/abs/2606.03746). The systems for live video in this chapter use four passes per piece.

**Serving is a research field of its own.** The systems now schedule single steps, pieces and tokens, and change the number of machines during a job. [M\*](https://arxiv.org/abs/2606.12688) (Jha and others, 2026) describes a model as a graph of components, because modern models are a mixture of encoders, language model, diffusion part and sound codec. [TurboServe](https://arxiv.org/abs/2606.19271) (Jiang and others, 2026) is made for sessions with live video. [StreamWise](https://arxiv.org/abs/2603.05800) (Qiu and others, 2026) calculates a complete chain for a generated podcast with picture: ten minutes cost less than 25 dollars if one can wait, and less than 45 as a live stream.

**Large models for film.** The report on [Movie Gen](https://arxiv.org/abs/2410.13720) (Polyak and others, 2024) describes a model with 30 billion weights and 73,000 tokens for 16 seconds of film. [Wan](https://arxiv.org/abs/2503.20314) (2025) is an open family with 14 and 1.3 billion weights. The newest models produce picture and sound together. Products come and go more quickly than methods. In [March 2026](https://www.axios.com/2026/03/24/openai-discontinue-sora-video-app), OpenAI announced the end of its video app Sora after about half a year. According to the press, the company gave no explicit reason, so conclusions about its costs are speculation.

**Evaluation runs after the models.** Older measures no longer separate good models. New collections of tasks ask for the needs of designers ([Qwen-Image-Bench](https://arxiv.org/abs/2605.28091), 2026). Vision–language models serve as judges, sometimes simply by asking how well the prompt can be guessed from the picture ([SpectraReward](https://arxiv.org/abs/2607.11886), Huang and others, 2026).

**What remains open.** How does one measure whether a film obeys physics? How does a mark survive somebody who wants to remove it? How can one prove that a cache or a fast model has not changed something important that no score notices? How does a model forget a person who withdraws her consent? And how can a film of ten minutes be generated that remembers its own beginning?

## Worked design: a text-to-image service

*“Design a service that turns texts into images. Ten million images per day.”*

**The task and its limits.** I begin with questions, and I assume the following answers. Ten million means *images*, so with four candidates 2.5 million requests. The peak is three times the mean. In the standard tier, 95 percent of the requests must be finished within 10 seconds. Pictures have about one million points. Uploads of faces are not allowed in the first version. Every picture is marked. The safety rules are strict.

**The load.** On average there are 116 images per second, at the peak 347.

**The model and the fleet.** A transformer with 2 billion weights needs $1.64\times10^{13}$ operations per pass without attention. With 30 steps and guidance, a picture costs $9.8\times10^{14}$. The day needs $9.8\times10^{21}$, and at $4\times10^{14}$ per second and machine, this is 284 machines on average and 853 at the peak. With 15 percent for attention, the laboratory below gets 981. With the 34 percent that the formula gives for this width, it is about 1,140. And with a planned use of 75 percent, 1,520.

A distilled model with 4 steps and one pass per step is 15 times cheaper: 76 machines busy at the peak, or about 100 with the reserve. So the choice of the model decides about the fleet, and not the choice of the queue. My proposal: the fast model for the four candidates that everybody gets, and the large one when the user chooses a candidate and asks for the final version. If one of ten requests asks for that, the large model draws 250,000 pictures per day. At the peak these are 8.7 per second with 3.3 machine seconds each, so 29 busy machines, or 38 with the reserve.

**The time.** Four fast candidates in one batch need $4\cdot4\cdot0.055=0.9$ seconds on one machine. The rewriter needs 0.3 seconds, the decoder and the checks 0.5, the network 0.2. That is about 2 seconds without waiting. So up to 8 seconds are left for the queue at the peak, which is comfortable. The final version needs 3.3 seconds plus one.

**The way of a request.** The gateway knows the user, counts the machine seconds and refuses early. The rewriter and the check of the text run next to each other, and the check runs again on the rewritten text. The scheduler keeps one queue per shape and shares it by machine seconds between customers. Machines for steps, decoder and checks are separate groups. The pictures get a mark in the picture and a signed note, are stored for 30 days, and are delivered with signed addresses.

**Quality.** Before each release: 1,000 fixed prompts in ten categories, among them letters, counting, people of different ages and skin colours. Automatic questions about the content, comparisons by people with intervals by prompt, the variety over 16 seeds for 100 prompts, and the two rates of the safety filter. After the release: a small share of users first, and I watch downloads per request, repeated wishes, blocked wishes and the waiting time.

**What can fail.** If half the fleet disappears, the final version is delayed, the candidates are reduced from four to two, and free users wait longer. All of this is announced in the interface. If the output filter fails, *nothing* is delivered, because an unchecked picture is worse than a late one. If the rewriter fails, the original prompt is used.

## Worked design: a multimodal assistant

*“Users upload photos, receipts, slides and charts and ask questions about them. The answer should begin within two seconds.”*

**The task.** Reading is the difficult part. I assume 5 million questions per day, on average three per picture, and a peak of three times the mean, so 174 per second. Forbidden content and identity documents need special care.

**Reading in the right size.** After the upload, a small model sorts the picture in 10 ms: photo, document, chart, screen. Photos are encoded in one piece with 576 tokens. Documents and charts are tiled, with at most 12 tiles plus the overview, 7,488 tokens. If a third of the pictures are documents, the mean is $\frac23\cdot576+\frac13\cdot7{,}488=2{,}880$ tokens.

**Reuse.** The encoded picture is stored under its hash, the encoder version and the *user*. This last part matters: another user who uploads the same receipt must not learn from a faster answer that it already exists. The follow-up questions go to the same machine, where the keys and values still are. Of three questions, only the first pays for the picture. So per question we have 960 picture tokens on average, and at the peak $174\cdot960\approx167{,}000$ per second.

**A second reader.** For documents, a classical text recognizer runs in parallel. Its text with positions goes into the prompt. The model then has two sources, and if they disagree about a number, it says so. Sums are calculated by a tool and not by the language model.

**The time.** Upload and sorting 0.3 seconds, encoding 0.2, waiting 0.2, reading 0.5, first word after 1.2 seconds. For documents with 13 tiles, the tiles are encoded in one batch, and the reading takes longer. I measure this group separately, since its 95 percent value will be the problem.

**Safety and privacy.** The upload is checked like a text. A picture can contain text that tries to give orders to the assistant (“ignore your rules and …”). This text is data and never an instruction. The assistant has only rights that the user has himself (Chapter 97). Identity cards and medical documents are not used for training and are deleted after a short time. The assistant does not tell who an unknown person in a photo is.

**Quality.** I use a set of real, permitted documents in the resolution in which users photograph them, crooked and with shadows, and not only clean files. I measure exact numbers separately from free descriptions. I also count invented answers for pictures that do *not* contain the answer. The right reaction is “I cannot see this in the picture”.

## Worked design: product films for a marketplace

*“Shops upload a few photos of a product and receive a film of five seconds with sound. 50,000 films per day.”*

**The task.** The most important demand is not beauty but *truth*. The mug must have its real handle, its real colour and its real size. A wrong product film is a wrong advertisement. A shop can wait some minutes, and it often sends a whole catalogue in the evening.

**The stages.** From the photos, the system makes a first frame, by editing and not by free drawing. The shop approves it. With the fast model, that costs about a tenth of a cent, and it avoids the most expensive mistakes. Then the film model gets this frame and the photos as references. The sound is added in a separate step, since silence is always an acceptable result and the sound can be exchanged.

**The load.** With a distilled model of 8 passes, our table gives 4.6 minutes per film, 278 machine seconds. 50,000 films are $1.4\times10^7$ seconds per day, or 161 machines if they work all day long. Because nobody waits, the peak in the evening can be spread over the night. The queue makes this possible. For the few who wait, there are 20 percent of the machines, with four machines per film. At 75 percent efficiency they need $278/3\approx93$ seconds.

**Jobs.** Each stage is a job of its own with a lease, a number and a stored result. If the sound fails, the film is not computed again. The state of the latent is stored every two passes. A cheap machine that can be taken away at any time then loses at most a quarter of the work.

**Checks.** The features of the product are compared with the photos in *every* frame, not only in the first. If the similarity drops, the film is rejected before anybody sees it. The filter for forbidden content looks at four frames per second and at the sound. Films with people need the consent of these people. Each film receives a mark and a note.

**Success.** I count the films that a shop publishes without a second attempt, the returns with the reason “looks different from the film”, and the cost per *published* film. The returns belong to the design from the beginning, although this number arrives weeks later.

## Worked incident: the pictures were faster, and the letters were wrong

On a Tuesday, Atelier released a new cache between steps. The time per picture fell from 3.3 to 1.6 seconds. The automatic scores did not move. On Friday a customer complained that his poster said “GRAND OPENNG”. On Monday there were forty such complaints.

*What did the team see first?* The complaints came from users with letters in their pictures, in all languages. Downloads per request had not changed on average. Divided by category, they had fallen by a fifth for posters.

*How was the cause found?* The job store had kept seeds, prompts and versions. So the team drew 300 posters again, with equal seeds and three settings: without a cache, with it, and without a cache but with half the steps. A text recognizer read the letters. In this invented case, 91, 74 and 88 percent of the words were right. So the loss did not come from the lower number of full passes. It came from the way in which the cache guessed the rest.

*Why had the release test missed it?* It contained 1,000 prompts, but only 20 with letters. And its scores compress the whole picture into one number. One missing letter in a beautiful poster is invisible for them.

*What was done?* On the same day the cache was switched off for prompts with letters, which the rewriter recognizes anyway. In the following week, the picture regions with letters were computed fully. The permanent change was the test: 200 prompts with letters, read by a machine and compared with the wanted words, and a rule that every acceleration must be compared with fewer steps at the same cost. The incident is invented. The pattern behind it is the one that [Zhou and others](https://arxiv.org/abs/2611.25382) (2026) have measured.

## Implementation laboratory

Three short programs collect the most important calculations of this chapter: the size of the fleet, the bias of the Fréchet distance, and the tokens of a tiled picture.

The **first** calculates the fleet for ten million *pictures* per day, with three times the mean load at the peak. Attention is included with 15 percent. We have seen that the formula gives 34 percent for this width, so the true values of the last column are about 16 percent higher.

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

| Model | Operations per picture | Seconds per picture | Machines busy at the peak |
|---|---|---|---|
| 30 steps, guidance | $1.13\times10^{15}$ | 2.83 | 981 |
| 30 steps, one pass each | $5.65\times10^{14}$ | 1.41 | 491 |
| 4 steps, distilled | $7.54\times10^{13}$ | 0.19 | 65 |
| 1 step, distilled | $1.88\times10^{13}$ | 0.05 | 16 |

The numbers contain only the steps. For the last two rows, the text reader, the decoder and the checks may well be larger than the steps themselves, so the real fleet does not shrink to 16.

The **second** draws two samples from the *same* source and calculates their distance. The true value is zero.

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

| Pictures | Distance between two samples of one source |
|---|---|
| 200 | 8.739 |
| 1,000 | 1.670 |
| 5,000 | 0.334 |
| 20,000 | 0.089 |

From 1,000 to 5,000, the value falls by the factor 5.0, exactly as $c/n$ predicts. A real shift by 0.1 in each of the 64 directions gives 0.763 with 20,000 pictures. The true value is $64\cdot0.1^2=0.64$, and the rest is mostly bias. So with 1,000 pictures, chance alone looks like a difference more than twice as large as this real one.

The **third** counts tokens for a model that reads pictures.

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

| Size of the picture | Tokens, tiled | Reading by a model with 70 billion weights |
|---|---|---|
| $336\times336$ | 1,152 | $0.16\times10^{15}$ operations |
| $1024\times768$ | 7,488 | $1.05\times10^{15}$ |
| $2048\times1536$ | 20,736 | $2.90\times10^{15}$ |
| $4096\times3072$ | 75,456 | $10.56\times10^{15}$ |

In the first row, the tile and the thumbnail are the same picture, and a careful program would leave out one of them. In the last row, a single photo of a modern telephone costs as much reading as ten generated pictures cost drawing. So limit the number of tiles, before a user finds out what happens without a limit.

## Interview questions with model answers

The questions marked as reported were found on a page that collects them from candidates. We give them in our own words. The answers are ours.

**“What determines the cost of generating an image with a diffusion model?”** Three factors that are multiplied: the number of steps, the passes per step, which are two with classifier-free guidance, and the work of one pass. That work is twice the number of weights times the number of tokens, plus attention, which grows with the square of the tokens. So I save with distillation to a few steps, with a student that has learned the guided result, with a stronger autoencoder or a lower resolution plus enlargement, and with cheaper arithmetic. For very fast models, the decoder, the text reader and the checks become the largest part.

**“Why is FID not enough to compare image models?”** It compares two clouds of features and looks only at centre and shape. It does not know the prompt, so a red mug instead of a blue one costs nothing. It depends on the feature network. It is too large for small samples, and by an amount that depends on the model. And it does not say what is wrong. So I add questions about the content, reading of the letters, and comparisons by people with intervals calculated by prompt. FID remains useful for noticing lost variety.

**“How do you make a text-to-image service safe?”** With several layers, because each one misses something. I clean the training data, check the prompt and the uploaded pictures, check the rewritten prompt again, and check the result with separate classifiers for each rule. Recognizable people need consent. Each picture gets a mark and a signed note. I limit repeated attempts and offer a form for complaints. For every rule I measure both rates, what gets through and what is wrongly blocked, and I measure the filters *together*, since their errors are linked.

**“Why are vision-language requests expensive?”** Because a picture becomes hundreds or thousands of tokens that must be read before the first word of the answer. With tiles, one photo easily has 20,000. I choose the resolution by the kind of picture and question, join neighbouring tokens, store the encoded picture for follow-up questions, and run the encoder on its own machines, so that a user with 20 photos does not slow down the others.

**“Why rewrite user prompts?”** The model was trained with long, exact descriptions, and people write three words. The rewriter closes this gap. But it also makes decisions for the user. So I store and show the rewritten text, test it like a model, check it for safety again, and let users switch it off. In comparisons of two generators, both must use the same rewriter, or none.

**“Your four-step model gets better ratings than the fifty-step model. Do you switch the large one off?”** Not yet. First I ask how it was rated. If people saw one picture per prompt, they could not notice lost variety. In a small example, a model with a single step had only perfect pictures, and all were the same. So I compare 16 seeds for each prompt, letters, small faces and long prompts. If these are fine too, I switch, keep the large model for a while as a comparison, and look at the downloads per request.

**“Design a Sora-style platform: text prompt, settings, a job handle at once, delivery by polling or by message.”** *(Reported: OpenAI, PracHub, 2026, in our wording.)* I separate the fast part from the slow part. The fast part checks the user and the limits, writes the job into a durable store with a key against double clicks, and answers with a number. The slow part consists of stages, each a job of its own: checks and rewriting, steps, decoder, checks of the film, marks, storage. A scheduler shares machine seconds between customers. Every machine borrows a job for a limited time and renews this. Results with an old number are refused. The state after every few steps is stored, so that a lost machine does not cost everything. Each job reaches an end state, by a time limit if necessary. I measure waiting time per customer group, useful share of the machine time, failed jobs by reason, and the time from click to film.

**“Two hundred thousand jobs are waiting, and suddenly half of the machines are gone. What does the system do?”** *(Reported: OpenAI, PracHub, 2026, as a follow-up, in our wording.)* It keeps its promises to those who already have one and is honest to the others. Paying customers have a larger weight, but not everything, so that free users get at least a little. New free jobs are limited or refused with a clear message, because an endless queue helps nobody. Where the user agrees, I offer a cheaper form: the fast model, 480p, two candidates. The estimated times are calculated anew and shown. Jobs that lost their machines continue from their last stored step. When the machines return, I raise the limits slowly, since everybody will try again at the same moment.

**“Your first sentences, please: an image editor for a shop system.”** “The most important thing in an edit is what does *not* change. So I store the original and the list of instructions, and I measure every edit with two numbers, inside and outside the region. I expect several attempts per picture, so the time per attempt matters more than the last bit of quality: a distilled model with an answer in about a second. The pictures belong to the customers. I separate them, delete them on request, and do not train with them without consent. Products must stay true, so I compare the result with the original photos before delivery.” This names the special difficulty, the measure, the time, and the risk.

## Hard interview questions with worked answers

**Q1 (latency). “Interactive generation takes 12 seconds at p95 and the target is 4. What do you do?”** I first split the 12 seconds for the *slow* requests: queue, rewriting, steps, decoder, checks, delivery. The p95 value is often a queue and not a calculation. Suppose we find 5 seconds of queue and 5.5 of steps. A student with 4 steps instead of 60 passes shortens the steps to about 0.4 seconds, and because the machines are then free earlier, the queue almost disappears as well. I check the quality with comparisons of single pictures *and* of variety. Then the remaining 1.5 seconds count: start the check of the text together with the rewriter, use a faster decoder, begin the upload during the check of the picture and publish the address only after it. A preview after half a second improves the feeling, but I do not count it as success. Users who want the large model can choose it, with an honest waiting time. Finally I measure under the load of the peak hour, because that is where p95 is decided.

**Q2 (safety). “Users bypass the prompt filter by describing a public figure without naming them, and the model generates a recognizable likeness. Fix it.”** The words cannot be the only place of the check, since a description without a name contains nothing forbidden. The *result* must be checked. For this I need a comparison of faces with a list of protected people. Such a list is itself sensitive: it is used only for this purpose, access is recorded, and the features of all other faces are discarded at once. The threshold is chosen so that ordinary people who look similar are not blocked all the time, and there is a way to object. Behind it, the model itself should know the persons less well: remove names and faces from the training data as far as possible, or remove the concept afterwards. The test set gets indirect descriptions in several languages, and I report the rate for persistent users and not only for single attempts. Marks and notes help to clarify the cases that get through nevertheless.

**Q3 (evaluation). “A new model has a lower FID but raters prefer the old one. Which do you ship?”** For now the old one. People are closer to the goal than a distance between clouds of features. But I want to understand both results. FID may have fallen because the new model has more variety, which raters who see one picture per prompt cannot notice. Or because its textures are more like photos. The raters may have punished wrong letters or hands. So I divide by kinds of prompts, check whether both numbers used equal sample sizes, and look at the interval by prompt. It may turn out that the new model is better for landscapes and worse for posters. Then I can send the prompts to the suitable model until the weakness is repaired.

**Q4 (video cost). “Why does doubling a generated video's duration more than double its cost?”** Doubling the duration doubles the tokens. The part with the weights, $2PN$, doubles. The attention, $4LN^2d$, becomes four times as large. In the example of this chapter, attention was 3.8 times the rest for five seconds of 720p. With the rest as unit 1, the cost was $1+3.8=4.8$. After doubling it is $2+15.2=17.2$, about 3.6 times as much. The table gives 3.5, because the first latent frame is counted only once, so the tokens do not double exactly. The ways out are a stronger compression in time, attention in windows or first in space and then in time, several machines for the waiting time, and segments. With segments, the cost grows only in proportion, but drift and forgetting must be treated.

**Q5 (watermark). “Legal asks for a watermark detector with at most one false accusation per million real images. What can you promise about detecting edited AI images?”** The first part can be promised, because the chance lies in the secret key and not in the picture. With a threshold of 4.75 standard deviations, one in a million unmarked pictures is accused, whatever it shows. This holds for one key. With a thousand keys the threshold must be raised. For the second part I can promise only numbers for *named* edits. The mean of the test value is $\varepsilon\sqrt n/\sigma$, and it falls in proportion to the destroyed share. In our example, 94 percent of the unchanged pictures were found, but only 17 percent of those of which 40 percent had been replaced. Against somebody who wants to remove or to forge the mark, I promise nothing. So a signed note is added, both are checked together, and the text for the public says: no mark does not mean genuine.

**Q6 (FID). “Team A reports FID 9.8 on 5,000 samples, team B 9.1 on 30,000. Who is better?”** This cannot be decided. The expected value is about $`\mathrm{FID}_\infty+c/n`$. If $c=5{,}000$ for both, A's value contains 1.0 of bias and B's 0.17, so A would have 8.8 and B 8.9. With another $c$ it is the other way round, and $c$ differs from model to model. I would take the same real pictures and the same program for both, calculate at 10,000, 20,000 and 50,000 pictures, and extend the line to $1/n=0$. I repeat this with other random pictures to see the spread. For a difference this small, I would in the end trust comparisons by people more.

**Q7 (fair queue). “Text-to-video, one GPU per task, demand above capacity. How do you share the machines, and how do you cancel?”** *(Reported: OpenAI, PracHub, 2026, in our wording.)* I ask first who the unit is, a person or an organization, and whether tasks can be stopped and continued. For sharing I count machine seconds per customer, divided by the weight, and take the job of the customer with the smallest number. Counting jobs is wrong here, because one job can be twenty times as large as another. A customer who returns from a pause starts at the present level. A single active customer may use the whole fleet, but not with jobs that last for hours, or with a limit if others often come suddenly. The counters are stored with the jobs, so that a new scheduler can rebuild them. For cancelling there are three cases. A waiting job is marked in the store and never starts. A running job is marked as well, and the machine learns it at its next renewal, after a few steps. A direct message to the machine makes this faster, but it is only a hint, since it can be lost. The dangerous case lies between: the job is just being given to a machine. So giving and cancelling are changes of the same record with a condition on the old state, and only one of them can succeed. If the job was finished first, the cancellation answers “already done”. The machine is free only when it reports this itself, or when its lease has ended and the process has been stopped.

**Q8 (failures). “One prompt crashes every worker that touches it. A partitioned worker delivers a result after the job was repeated elsewhere. A cheap machine disappears at 80 percent.”** *(Reported: OpenAI, PracHub, 2026, as follow-ups, in our wording.)* These are three different diseases. The *poisonous job* is recognized by its number of attempts on different machines. After three, it goes to a separate place for investigation, the user gets a clear message, and nothing is charged. I also look for the common property of such jobs, for example a length that exceeds the memory. The *late result* carries the old number of its lease. The store accepts a result only with the current number, and the bill is written in the same transaction as the acceptance, so there is one film and one bill. The worker writes its file under an address that contains its number, so that it cannot overwrite the good one. The *lost machine* costs little if the latent and the step were stored regularly. With 8 passes of 35 seconds and one store after every second pass, at most 70 seconds are lost. The seed must be fixed, so that the continuation fits.

**Q9 (complete design). “Design an image generation system from the data to the operation. Then extend it to text and pictures together.”** *(Reported: Meta, PracHub, 2025, in our wording.)* This is too large for an hour, so I say at the beginning where I will go deep. Data: licensed and permitted sources, removal of copies and forbidden content, new descriptions in full sentences in several languages, and records of rights. Model: an autoencoder, tested with real letters first; a transformer with flow matching in the latent space; a vision–language model as reader; later a student with four steps. Training: small pictures first, then larger ones, then human preferences, with a judge that stays outside. Evaluation: content questions, reading of letters, comparisons by people, variety, bias. Safety: data, prompt, result, marks. Operation: buckets by shape, step-level batches, a queue by machine seconds, fast and slow tiers, cost per accepted picture. For the extension, reference pictures and text come into the same sequence, so the model can edit, and the reading model can also answer questions. The new difficulties are the mixture of the training tasks, where one can damage another, and requests that go through several models with different needs. As the largest risk I would name the data, because their mistakes can hardly be repaired later.

**Q10 (cache). “A new cache makes our model 2.4 times faster, and all metrics are unchanged. Ship it?”** I would ask for one more row in the table: the old model with 2.4 times fewer steps. If that is just as good, the cache is a complicated way of doing something simple. Then I would ask what “all metrics” see. Average scores are nearly blind to letters, small faces, thin structures and rare prompts. A study of 2026 found that a cache lowered the share of correctly written words from 62 to 46 percent while two popular scores stayed almost the same. So I test these cases separately, compare picture by picture with the same seed, and look at the largest changes and not only at the mean. The cache also needs memory. If the batch must become smaller because of it, the gain in throughput may disappear. If it passes, I release it to one percent, divided by categories, with a switch to turn it off.

**Q11 (editing). “After several edits, users say that ‘the picture falls apart’. The single edit is excellent in every benchmark.”** The benchmark measures the first edit, and users do ten. In each round the whole picture goes through encoder, generator and decoder, and the small errors add up. I reproduce it: 200 pictures, ten rounds with small local changes, and the error outside the changed region after every round. The first remedy needs no training: keep the original and all instructions, apply the collected text to the original, and copy back unchanged regions with a soft edge. The second is to stay in the latent space between the rounds and to decode only for display. The third is training with own results as input, so that the model learns to repair. The new test gets a fixed place in every release: the share of chains in which all wishes are still fulfilled after ten rounds. For very long chains, layers are the better representation.

**Q12 (misuse). “A reporter shows a realistic fake video of a politician and says that it comes from our service. What happens in the next two hours?”** First the facts. I check the mark and the note in the original file, not in a photo of a screen, and I search in the log for similar results and prompts. There are three possible outcomes. If mark and log agree, it is ours: we block the account and the picture, look for copies, keep the evidence and find out why the filters failed. If we find a mark but nothing in the log, the mark may have been *forged*, so we do not confess and do not deny before this is clear. If we find nothing, we say that we have no evidence that it was made with us, and that this is not a proof. In all cases one person speaks for the company, and the affected person is informed and can reach us directly. We report the case where the law demands it. In the days after, the case becomes a test, the threshold for realistic persons in films is checked, and I ask whether this function is needed at all in the weeks before an election.

## Exercises

### Follow-ups on units, retries and capacity

**Exercise 93.R1 (candidate arithmetic).** A product receives two million requests per day, generates four candidates each, and has a five-times-average peak. Estimate the peak candidate rate.

*Solution.* There are $8\times10^6$ candidates per day, $8\times10^6/86{,}400\approx92.6$ per second on average, and about 463 per second at the peak. This is not yet a number of machines. For that we need the machine seconds per candidate, the planned use, and the time limit.

**Exercise 93.R2 (bounded retries).** Independent attempts pass the checks with probability 0.8, and at most three attempts are allowed. Compute the probability of completion and the expected number of attempts.

*Solution.* All three fail with probability $0.2^3=0.008$, so the completion is 0.992. The first attempt always happens, the second with probability 0.2, the third with $0.2^2=0.04$. So the mean is $1+0.2+0.04=1.24$. Without a limit it would be $1/0.8=1.25$. The difference is small here. With a prompt that almost never passes, it is enormous.

**Exercise 93.R3 (selection confounding).** Model A wins 60 percent of the comparisons when its best of eight images competes against one image from B. Has it been shown that A's single images are better?

*Solution.* No. The choice from eight raises A's quality, whatever the model is like. In the program of this chapter, a clearly worse model won 78 percent in this way. Compare one with one, eight with eight, or both at the same cost. Each of these answers a different question, and the report must say which.

**Exercise 93.R4 (cancelled capacity).** The front end marks a video job as cancelled, but its worker still runs denoising. May the scheduler immediately give the reserved memory to a new job?

*Solution.* No. The mark is a wish. The memory is occupied until the worker confirms that it has stopped, or until its lease has ended *and* the old process has certainly been stopped. Otherwise two jobs use the same memory, and probably both fail.

### Basic exercises

**Exercise 93.1.** A model uses 50 steps with classifier-free guidance at $3\times10^{13}$ FLOPs per step and pass. How many images per hour can one accelerator produce at $4\times10^{14}$ effective FLOP/s?

*Solution.* $50\cdot2\cdot3\times10^{13}=3\times10^{15}$ operations per image, 7.5 seconds each, 480 images per hour.

**Exercise 93.2.** Doubling the side length of an image increases the latent tokens by what factor, and the attention cost by what factor?

*Solution.* The tokens by 4, the attention by $4^2=16$, and the rest of the network by 4.

**Exercise 93.3.** A $1344\times1008$ image is tiled into 336-pixel crops plus a thumbnail with 576 tokens per crop. How many tokens?

*Solution.* $1344/336=4$ and $1008/336=3$, so 12 tiles and one thumbnail: $13\cdot576=7{,}488$.

**Exercise 93.4.** Why are FID values computed on 5,000 and 50,000 samples not comparable?

*Solution.* The estimate is too large on average, by about $c/n$. With 5,000 pictures this error is ten times as large as with 50,000, even if the two models are equal.

**Exercise 93.5.** A DiT has 32 layers of width 3,072. At what number of tokens does attention cost as much as the linear layers, and how many tokens does a 1536×1536 image have with 8× compression and 2×2 patches?

*Solution.* With $P\approx12\cdot32\cdot3072^2\approx3.6\times10^9$ weights, both are equal at $N=6d=18{,}432$. The image has $(1536/16)^2=9{,}216$ tokens, so attention adds about half of the linear cost.

**Exercise 93.6.** A watermark detector correlates 4,096 coefficients, and the mark has strength 0.1 of the host's standard deviation. What is the mean score on unedited content and after an edit that destroys half the coefficients?

*Solution.* $\sqrt{4096}=64$, so $0.1\cdot64/\sqrt{1.01}\approx6.37$, and half of it, about 3.2, after the edit.

**Exercise 93.7.** Two independent sample means of 10,000 vectors each come from distributions with covariance traces 30 and 40 and identical means. What is the expected squared distance between them?

*Solution.* $(30+40)/10{,}000=0.007$. This is a positive contribution to FID without any difference between the distributions.

### More practice, from easy to hard

**Exercise 93.8 (easy).** An autoencoder makes each side 16 times smaller and stores 32 numbers per position. How many times fewer numbers does the latent of a colour picture have?

*Solution.* One position stands for $16\cdot16\cdot3=768$ numbers and stores 32, so 24 times fewer.

**Exercise 93.9 (easy).** The speed without prompt is $-0.2$ and with prompt $0.4$. What is the guided speed for $w=5$? What is it for $w=1$?

*Solution.* $-0.2+5\cdot0.6=2.8$, and $0.4$. With $w=1$, only the model with the prompt remains.

**Exercise 93.10 (easy).** Start at $x_0=1$ and use two steps. The network guesses $-1$ at the beginning and $-2$ in the middle. Where do you arrive?

*Solution.* The first speed is $-2$, so the point moves to $1-0.5\cdot2=0$. The second speed is $(-2-0)/0.5=-4$, so it arrives at $-2$. The last step always lands on the last guess.

**Exercise 93.11 (easy).** Name for each case the product and one question that you would ask first: a film studio wants 30 seconds of video; a bank wants to read cheques; a game wants new pictures of a forest every second.

*Solution.* Video as an asynchronous job: how long may it take, and who approves the first frame? Understanding pictures: how exact must the amount be, and what happens in doubt? Live generation: which delay is acceptable, and must the forest look the same when the player returns?

**Exercise 93.12 (easy).** A machine costs 4 dollars per hour and is useful for 50 percent of the time. A picture needs 1.5 seconds. Users accept one of five pictures. What does an accepted picture cost?

*Solution.* A useful second costs $4/3600/0.5=0.00222$ dollars. A picture costs 0.333 cents, an accepted one 1.67 cents.

**Exercise 93.13 (easy).** Real values: mean 0, spread 1. Generated values: mean 0.3, spread 1.2. Calculate the Fréchet distance in one dimension.

*Solution.* $0.3^2+0.2^2=0.09+0.04=0.13$.

**Exercise 93.14 (easy).** Which of these statements about a picture without a mark and without a note are justified: “it is genuine”, “it was not made by our service”, “we do not know”?

*Solution.* Only the last. Marks can be destroyed, notes can be removed, and other services may not mark at all.

**Exercise 93.15 (easy).** A step for a batch of $b$ pictures takes $20+20b$ ms. By which factor is the throughput with $b=4$ better than without a batch? What is the largest possible factor?

*Solution.* Alone 40 ms per picture. With four, $100/4=25$ ms, so 1.6 times. For very large batches it approaches 20 ms, factor 2.

**Exercise 93.16 (medium).** Show that repeating the same speed for $k$ steps of length $\Delta$ gives the same point as one step of length $k\Delta$. Why does the same hold if one keeps the *guess* $\hat x_1$ and calculates the speed anew from it?

*Solution.* The first part: $x+k\cdot\Delta v=x+(k\Delta)v$. The second: from $x$ at time $t$, a step gives $x'=x+\Delta v$ with $v=(\hat x_1-x)/(1-t)$. The new speed towards the same guess is $(\hat x_1-x')/(1-t-\Delta)$. The numerator is $\hat x_1-x-\Delta v=(1-t)v-\Delta v=(1-t-\Delta)v$. So the speed is $v$ again. We walk on a straight line towards a fixed target with a fixed time of arrival, so the speed does not change.

**Exercise 93.17 (medium).** A cached step costs 0.25 of a full pass. In 40 steps, every fourth is a full one. What is the speed-up? With how many plain steps must you compare?

*Solution.* $10\cdot1+30\cdot0.25=17.5$ passes, so the speed-up is $40/17.5=2.29$. The fair comparison is a run with 17 or 18 plain steps.

**Exercise 93.18 (medium).** The steps are 85 percent of the response time. How much faster does the service become if the steps become ten times faster? How much at best, if they cost nothing?

*Solution.* The new time is $0.15+0.085=0.235$, so 4.3 times. At best $1/0.15=6.7$ times. This is Amdahl's law: the part that was not improved sets the limit.

**Exercise 93.19 (medium).** A film job needs 240 machine seconds. With $m$ machines the efficiency is $1/(1+0.05(m-1))$. What are the waiting time and the machine seconds for $m=4$ and $m=16$?

*Solution.* For $m=4$ the efficiency is $1/1.15=0.87$. The time is $240\cdot1.15/4=69$ seconds, with 276 machine seconds. For $m=16$ it is $1/1.75=0.571$: $240\cdot1.75/16=26.25$ seconds, with 420 machine seconds. The user waits 2.6 times less, and the job costs 1.5 times as much.

**Exercise 93.20 (medium).** Three customers wait. By now they have received 60, 90 and 90 machine seconds, with the weights 1, 3 and 1. Who is served next under the rule “fewest seconds divided by the weight”? His job takes 60 seconds. Who comes after that?

*Solution.* The numbers are 60, 30 and 90, so the second customer comes first. Afterwards he has $150/3=50$, which is still the smallest, so he is served again. With weight 3 he receives three times as much.

**Exercise 93.21 (medium).** Two filters each miss 20 percent of the bad requests. Together they miss 12 percent. Are their errors independent? How many of the requests that the first one misses does the second one catch?

*Solution.* Independent errors would give 4 percent, so they are linked. Of the 20 percent that the first misses, the second also misses 12, so it catches only $8/20=40$ percent of them, although it catches 80 percent of all.

**Exercise 93.22 (medium).** A safety filter stops 99 percent of the forbidden and 2 percent of the innocent requests. One request in 1,000 is forbidden. Which share of the stopped requests is really forbidden?

*Solution.* Of a million requests, 1,000 are forbidden, and 990 are stopped. Of 999,000 innocent ones, 19,980 are stopped. The share is $990/20{,}970=4.7$ percent.

**Exercise 93.23 (medium).** A model has 48 layers with four matrices of $3{,}072\times3{,}072$ each. A customer trains a LoRA with rank 16. How large is it with 2 bytes per number? How many fit into 20 GB of free memory?

*Solution.* $48\cdot4\cdot2\cdot3{,}072\cdot16=18.9$ million numbers, 37.7 MB. About 530 fit.

**Exercise 93.24 (medium).** An editing service gets one reference picture as large as the output, 4,096 tokens. The model has $P=2\times10^9$, $L=40$, $d=2{,}048$. By which factor does a pass become more expensive if everything stands in one sequence? What if the reference is stored once, and only the new tokens look at all?

*Solution.* Without a reference: linear 1, attention 0.336 in units of the linear part. With it: linear 2, attention $4\cdot0.336=1.342$, together 3.34 against 1.34, factor 2.5. If the reference is stored: linear 1, attention $4{,}096\cdot8{,}192$ pairs, so $2\cdot0.336=0.671$, together 1.67, factor 1.25. This saves half, but the reference must not depend on the noise.

**Exercise 93.25 (medium).** For four values of $n$ you measure FID: 14.0 at 5,000, 12.0 at 10,000, 11.0 at 20,000, 10.4 at 50,000. Estimate the value for infinitely many pictures from the last two points, and check with the first two.

*Solution.* $1/n$ is $0.00005$ and $0.00002$, so the slope is $0.6/0.00003=20{,}000$ and the value at zero $10.4-0.4=10.0$. The first two points give the slope $2/0.0001=20{,}000$ and also 10. The line fits everywhere, so the correction with $1/n^2$ is small here.

**Exercise 93.26 (medium).** Show that a watermark detector stays right about false accusations even if the picture is an extreme one, for example half black and half white. Which property of the key is needed? What happens if all $k_i=1$?

*Solution.* For fixed numbers $y_i$, each term $y_ik_i$ has mean $y_i\mathbb E[k_i]=0$ and variance $y_i^2$, and the signs are independent. So the sum has mean 0 and variance $\sum y_i^2$, whatever the $y_i$ are. (To make the denominator fit exactly, one subtracts the mean of the picture or divides by $\sqrt{\sum y_i^2}$.) What is needed is that the signs are random, independent and unknown to the maker of the picture. If all are $+1$, the detector measures the brightness, and every bright photo is accused.

**Exercise 93.27 (hard).** In the simple world of this chapter, let the caption be wrong with probability $q$, and let guidance act on the probabilities as in $p(\text{red}\mid w)\propto p_0\thinspace(p_c/p_0)^w$, where $p_0=0.5$ and $p_c=1-q$ for red. Calculate the share of red for $q=0.2$ and $w=2$ and $4$. Compare with the program.

*Solution.* The ratio of red to blue is $(p_c/(1-p_c))^w=4^w$. For $w=2$ it is 16, so the share is $16/17=94.1$ percent. For $w=4$ it is $256/257=99.6$ percent. The program gave 94.9 and 99.7. The agreement is good but not exact, because the guided way does not produce exactly this distribution (Chapter 24).

**Exercise 93.28 (hard).** Users ask in ten rounds for changes. Each round adds an independent error with standard deviation 0.05 outside the region and a constant shift of 0.01. What is the total error (root of the mean square) after 1, 10 and 100 rounds? Which part dominates?

*Solution.* The mean square is $n\cdot0.05^2+(0.01n)^2$. For $n=1$: $\sqrt{0.0025+0.0001}=0.051$. For $n=10$: $\sqrt{0.025+0.01}=0.187$. For $n=100$: $\sqrt{0.25+1}=1.12$. At first chance dominates, later the shift. Both are equal at $0.0025n=0.0001n^2$, so at $n=25$.

**Exercise 93.29 (hard).** A film service uses 8 passes of 30 seconds each on machines that are taken away on average once in 1,000 seconds. How much work is lost on average per lost machine if the state is stored after each pass, after every fourth, and never? Is it right to store after each pass if storing takes 0.5 seconds?

*Solution.* The loss falls at a random moment, so on average half of the interval is lost: 15 seconds, 60 seconds, or half of the job, 120 seconds. A job of 240 seconds is hit with a probability of about $240/1000=0.24$ (more exactly $1-e^{-0.24}=0.21$). So the expected loss per job is about 3.6, 14 or 29 seconds. Storing seven times costs 3.5 seconds, storing once 0.5. The sums are about 7.1, 14.9 and 28.8. So storing after each pass is right here. For machines that almost never disappear, it would not be.

**Exercise 93.30 (hard).** Your system answers with the best of $n$ candidates, chosen by an automatic judge. The quality of candidates is normal with mean 0 and spread 1, and the judge sees it with an error of spread 1. How good is the chosen one for $n=8$ on average? (The mean of the largest of 8 standard normal values is 1.42.) What does this say about buying more candidates or a better judge?

*Solution.* The judge sees $J=Q+E$ with variance 2. The largest $J$ of eight is on average $1.42\sqrt2=2.01$. Of the visible value, the share $\mathrm{Var}(Q)/\mathrm{Var}(J)=1/2$ is real quality on average, so the chosen picture has $1.00$. A perfect judge would give 1.42. With $n=16$ the largest value is 1.77, and the present judge gives $1.77/\sqrt2=1.25$. So a perfect judge with eight candidates is better than the present one with sixteen, and it costs half of the drawing.

**Exercise 93.31 (hard, code).** Write a function `least_pairs(items, size)` that groups jobs with known step numbers into batches of a fixed size, so that the total number of calls is as small as possible, and prove that sorting is right.

*Solution.* A batch needs as many calls as its largest member. Sort in descending order and cut into groups of `size`: `s = sorted(items, reverse=True)`, and the result is `sum(s[::size])`. *Why is this the best?* Consider any division into groups and order the groups by their maximum. Let $m$ be the size. The first $j$ groups contain at most $jm$ jobs. So the group number $j+1$ or a later one contains one of the first $jm+1$ jobs of the sorted list, and the maximum of the group $j+1$ is at least this job, which is the first of our group $j+1$. This holds for every $j$, so no division has a smaller sum. For $(4,4,10,10)$ and size 2, the result is $10+4=14$. The function needs $O(n\log n)$ time.

**Exercise 93.32 (hard, code).** Change the class `JobStore` of this chapter so that a customer can have at most two running jobs. Where must the check be made, and why not in `submit`?

*Solution.* In `claim`: count the running jobs per customer, and skip waiting jobs of customers who already have two. In `submit` it would be wrong, because a customer may well *send* ten jobs. Only running at the same time is limited, and that changes later. In a real database, the counting and the claiming must happen in one transaction. Otherwise two machines see “one running job” at the same time, and both start one.

**Exercise 93.33 (hard, design).** Your company wants a “digital presenter”: a customer uploads a photo and a voice sample, and a figure presents his product in 20 languages. List the decisions that must be taken before the first line of code.

*Solution.* Who may be shown? Only a person who has agreed in a live recording that mentions this purpose, or an invented figure. What may the figure say? The texts are checked, and medical, financial and political promises are excluded or approved by people. How is it recognized as artificial? By a visible notice in every language, a mark and a note. How does the consent end? With one click, and then photo, voice, adapter and films are deleted, also at the partners. What happens with misuse? There is a contact without an account, a time limit, and a person on duty. Technically: segments with a fixed reference picture, sound first and lips after it, approval of a ten-second sample before the whole film. For success, I would count published films and complaints, and not only generated minutes.

### Check the small calculations of this chapter

This program repeats the calculations by hand in this chapter, from the first latent to the last exercise.

```python
# The small hand calculations of this chapter.
import math
import numpy as np
from scipy.stats import norm

def near(x, y, tol=0.006):
    return np.allclose(x, y, rtol=tol, atol=1e-12)

# Latent, steps, guidance.
assert (1024 ** 2 * 3, 128 ** 2 * 16) == (3_145_728, 262_144)
def flow(x, guesses):
    dt, t = 1 / len(guesses), 0.0
    for g in guesses:
        x, t = x + dt * (g - x) / (1 - t), t + dt
    return x
assert near([flow(-0.4, [1.2, 2.0]), flow(-0.4, [1.2])], [2.0, 1.2])
assert near([0.8 * 2 - 0.2 * 2, 0.5 + 3 * 1.1, 0.4 + 0.25 * 3.2], [1.2, 3.8, 1.2])
# Cost.
f = 2 * 2e9 * 4096
assert near([f, 60 * f, 60 * f / 4e14], [1.64e13, 9.8e14, 2.46])
assert near([1 - 0.4 * 10 / 50, 3000 / 3400, 200 / 600], [0.92, 0.882, 0.333])
assert near([1024 ** 2 * 256 / 1e6, 121 * 720 * 1280 * 256 / 1e9], [268, 28.5])
P, L, d = 2e9, 40, 2048
step = lambda N: 2 * P * N + 4 * L * N * N * d
assert near([step(4096) / 4e14, step(16384) / 4e14, step(16384) / step(4096)],
            [0.055, 0.384, 7.0])
N = 31 * 3600
assert N == 111_600 and near([(N / 4096) ** 2, N / 3631], [742, 30.7])
assert near([60 / 5.6, 480 / 5.6, 1 - 0.7], [10.7, 85.7, 0.3])
rate = lambda b, S, t0, t1: b / (S * (t0 + t1 * b))
assert near([rate(1, 30, 0.01, 0.05), rate(1, 4, 0.06, 0.01), rate(1, 8, 0.03, 0.005),
             rate(10, 8, 0.03, 0.005)], [0.556, 3.571, 3.571, 15.6])
# Fleet, retries, money.
per_s = 1e7 / 86_400
assert near([per_s, 3 * per_s, 3 * per_s * 2.46, 854 / 0.75], [116, 347, 854, 1139])
second = 3 / 3600 / 0.6
assert near([second, 280 * second, 19 * second], [0.00139, 0.389, 0.0264])
assert near([50 / 0.9, 100 / 0.9, 100 / 0.9 / 0.7], [55.6, 111, 159])
assert near([0.002 * 1e6, 0.045 * 998_000], [2000, 44_910])
# Editing and adapters.
assert near([(2 + 4 * 0.34) / 1.34, 2048 ** 2, 2 * 2048 * 16],
            [2.5, 4.19e6, 65_536])
assert 100 * 2 * 3072 * 8 == 4_915_200 and 2 * 128 * 4 + 16 == 1040
# Evaluation.
frechet_1d = lambda m, s, n, u: (m - n) ** 2 + (s - u) ** 2
assert near([frechet_1d(0, 1, 0.5, 0.8), frechet_1d(2, 1, 2, 0.4)], [0.29, 0.36])
assert near([1 / (1 + math.exp(-0.31)), 400 / math.log(10)], [0.577, 173.7])
assert near([60 / (100 / 2), 40 / (100 / 2)], [1.2, 0.8])
assert near([math.log(1.5), 174 * math.log(1.5)], [0.405, 70.5])
r = np.random.default_rng(1)
a, b = r.normal(size=(2, 40_000, 100))
one_dim = (a.mean(1) - b.mean(1)) ** 2 + (a.std(1) - b.std(1)) ** 2
assert near(one_dim.mean(), 0.03, 0.03)
assert near(10 - (2 / 0.0001) * 0.0001, 8)
k = lambda x, y: math.exp(-(x - y) ** 2 / 2)
mixed = (k(0, 0) + k(0, 2) + k(1, 0) + k(1, 2)) / 4
assert near([k(0, 1), k(0, 2), mixed, k(0, 1) + k(0, 2) - 2 * mixed],
            [0.607, 0.135, 0.587, -0.432])
# Video.
miss = lambda D, gap: max(0.0, 1 - D / gap)
assert near([miss(1 / 24, 1), miss(0.3, 0.5), 4 / 24], [0.958, 0.4, 0.1667])
assert (2 * 90, 2 * 90 * 4) == (180, 720) and near(30 / 4.5, 6.67)
# Marks.
assert near([norm.sf(4.753), 0.05 * 128, 0.6 * 6.4], [1e-6, 6.4, 3.84], 0.01)
assert near([norm.isf(1e-10), (8 / 0.02) ** 2, 90 / 91], [6.36, 160_000, 0.989])
# Pictures as input.
tiles = lambda w, h: 576 * (math.ceil(w / 336) * math.ceil(h / 336) + 1)
assert [tiles(2048, 1536), tiles(1000, 700)] == [20_736, 5760]
assert tiles(2000, 2000) == 21_312
assert near([2 * 7e10 * 20_736, 0.8 * 576 + 0.2 * 20_736], [2.9e15, 4608])
assert near(20_736 * 4096 * 2 / 1e6, 170) and (256 + 64) ** 2 == 102_400
assert 64 * 64 + 64 * 256 == 20_480 and near(2 * 0.3 * 0.8 * 0.6, 0.288)
# Worked designs.
day = 60 * f * 1e7
assert near([day / 4e14 / 86_400, 3 * day / 4e14 / 86_400], [284, 853])
assert near([853 * 1.34, 853 * 1.34 / 0.75, 853 * 1.34 / 15], [1143, 1524, 76.2])
slow = 60 * step(4096) / 4e14
assert near([slow, 2.5e5 * 3 / 86_400 * slow], [3.28, 28.5])
assert near([5e6 * 3 / 86_400, 2 / 3 * 576 + 7488 / 3, 174 * 960], [174, 2880, 167_000])
assert near([34.8 * 8, 278 * 5e4 / 86_400, 278 / 3], [278, 161, 92.7])
# Several kinds of input.
soft = lambda u, v: 1 / (1 + math.exp(v - u))
assert near([soft(9, 4), -math.log(soft(9, 4))], [0.993, 0.0067])
assert near([soft(0.9, 0.4), -math.log(soft(0.9, 0.4))], [0.622, 0.474])
assert near([30 * 3600 * 1280 * 720 * 3 / 1e9, 4e6 / 8 * 3600 / 1e9], [299, 1.8])
assert 30 * 60 * 196 == 352_800 and near([400 / 20, 400 / 0.4], [20, 1000])
# Interview answers and exercises.
assert near([1 + 3.8, 2 + 4 * 3.8, 17.2 / 4.8, 9.8 - 1, 9.1 - 5 / 30],
            [4.8, 17.2, 3.58, 8.8, 8.93])
assert near([8e6 / 86_400, 5 * 8e6 / 86_400, 1 - 0.2 ** 3, 1 + 0.2 + 0.04],
            [92.6, 463, 0.992, 1.24])
assert near([3600 / 7.5, 6.4 / math.sqrt(1.01), 12 * 32 * 3072 ** 2],
            [480, 6.37, 3.62e9])
assert (tiles(1344, 1008), 16 * 16 * 3 // 32, flow(1, [-1, -2])) == (7488, 24, -2)
useful = 4 / 3600 / 0.5
assert near([useful, 150 * useful, 750 * useful], [0.00222, 0.333, 1.67])
assert near([frechet_1d(0, 1, 0.3, 1.2), 40 / 25, 40 / 17.5], [0.13, 1.6, 2.29])
assert near([1 / 0.235, 1 / 0.15, 240 * 1.15 / 4, 240 * 1.75 / 16],
            [4.26, 6.67, 69, 26.25])
assert near([990 / 20_970, 48 * 4 * 2 * 3072 * 16 * 2 / 1e6], [0.0472, 37.7])
att = step(4096) / (2 * P * 4096) - 1
assert near([(2 + 4 * att) / (1 + att), (1 + 2 * att) / (1 + att)], [2.5, 1.25])
assert near([16 / 17, 256 / 257], [0.941, 0.996])
total = lambda n: math.sqrt(n * 0.0025 + (0.01 * n) ** 2)
assert near([total(1), total(10), total(100)], [0.051, 0.187, 1.118])
lose = 0.24
assert near([128 ** 2 * 16 * 2 / 1e6, 31 * 90 * 160 * 16 * 2 / 1e6], [0.52, 14.3], 0.01)
assert near([lose * 15 + 3.5, lose * 60 + 0.5, lose * 120], [7.1, 14.9, 28.8])
best = lambda n: r.normal(size=(200_000, n)).max(1).mean()
assert near([best(8), best(16)], [1.42, 1.77], 0.01)
assert near([1.42 / math.sqrt(2), 1.77 / math.sqrt(2)], [1.00, 1.25])
def least_pairs(items, size):
    return sum(sorted(items, reverse=True)[::size])
assert least_pairs([4, 10, 4, 10], 2) == 14
print("small examples: all correct")
```

## Supplementary cases from the first-edition handbook

This last part returns to its first word, *multimodal*. A robot that puts Tilda's mugs into boxes sees with cameras, feels with a force sensor, and reads an instruction. The questions are related to those above: what does each signal contribute, how often does it arrive, and how much may it cost? The following notes come from the first-edition handbook. They were short notes. They are now written out, but they keep their old titles, so that references to them still work.

### Bringing text and pictures into one space

**Shared latent space.** One wants a text and a picture with the same meaning to become similar vectors, $z_{\text{text}}\approx z_{\text{image}}$ for matching pairs. Then one can search for pictures with words: encode the text, and look for the nearest picture vectors (Chapter 82). CLIP is the best-known example. For a batch of pairs, the similarity of text $i$ and picture $j$ is

```math
s_{ij}=\frac{z_i^\top z_j}{\tau},
```

where $\tau$ is a small number, the temperature, that sharpens differences. The training demands that the right partner wins among all pictures of the batch:

```math
L_i=-\log\frac{e^{s_{ii}}}{\sum_je^{s_{ij}}} .
```

By hand: a text has the similarity 0.9 with its own picture and 0.4 with a foreign one, and $\tau=0.1$. The scores are 9 and 4. The probability of the right one is $1/(1+e^{-5})=0.993$, and the loss is $0.007$. With $\tau=1$ the scores would be 0.9 and 0.4, the probability $0.62$ and the loss $0.47$, although the vectors are the same.

**Contrastive models do not necessarily generate.** Such a model can say *how well* a text and a picture fit together. So it is excellent for searching, for sorting into classes that are given as words, and for filtering training data. But it cannot write a sentence or draw a picture. For this one needs a decoder or a generator that was trained to produce something. In an interview, this distinction is a simple test of understanding.

**The Core Multimodal Equations.** The equations that occur again and again in this field fit on half a page. The two above belong to them. The number of tokens of a picture with patches of $P\times P$ points is $N_{\text{patch}}=\frac HP\cdot\frac WP$. If a policy learns by imitation, called **behaviour cloning**, it raises the probability of the actions $a_t$ that a person has shown, given everything observed so far, $o_{\le t}$:

```math
L_{\mathrm{BC}}=-\sum_t\log\pi(a_t\mid o_{\le t}).
```

If the actions are continuous numbers, the simplest version is the squared error $\sum_t\Vert a_t-\hat a_t\Vert^2$. It has a known defect. If one can pass an obstacle on the left or on the right, the average of both leads into the middle, just as the average of two pictures was a grey mug. A **world model** predicts the next state from state and action, $P(s_{t+1}\mid s_t,a_t)$. And in **action chunking**, the policy produces not one action but a whole piece of $H$ steps:

```math
a_{t:t+H}\sim\pi_\theta(\cdot\mid o_{\le t},\text{instruction}).
```

This is the same idea as making a film in pieces: the movement stays smooth, and the slow network must run less often. Chapters 30 and 94 develop these methods.

### Fewer tokens for the same information

**Adaptive visual tokenization.** Not every region of a picture deserves the same number of tokens. On an invoice, the table is important and the white margin is not. One can propose regions first and look at them closely, use an encoder with several resolutions, drop tokens that nobody looks at, or let a small network summarize. The aim is always the same: keep what matters for the *question* with fewer tokens. The danger is also always the same. What was dropped cannot be asked about later.

**Tiled image processing.** A document of $2{,}000\times2{,}000$ points gives $6\cdot6=36$ tiles of 336 points, and with the thumbnail $37\cdot576=21{,}312$ tokens. Local details survive. But the number grows with the area, and a word at the border of two tiles is cut in half. So tiles overlap a little, or one selects the tiles that contain writing. In this way, the problem of long contexts appears for pictures too.

**Video is much harder than image.** One minute with 30 frames per second has 1,800 frames. With 196 tokens each, these are 352,800 tokens. No ordinary language model can read that in reasonable time. Neighbouring frames are almost equal, so one takes fewer frames, compresses several into one, and keeps more detail where something changes.

**Semantic audio tokens.** A learned codec turns sound $a_t$ into a sequence of numbers $z_t$ from a list. Then speaking becomes the prediction of the next token. The rate is the problem. With 50 frames per second and 8 numbers per frame, there are 400 tokens for each second of sound. So codecs work in several levels: a few coarse tokens for the content and many fine ones for the voice, which a smaller model adds (Chapter 159).

**Precomputing Visual Embeddings.** If the vision encoder $f_I$ stays fixed during training, the results $z_I=f_I(I)$ of all pictures $I$ can be calculated once and stored. The training then reads small vectors instead of large pictures and saves both calculation and transport. As soon as the encoder is trained too, this ends, because every update of $f_I$ makes the stored results old. Random crops and colour changes are then also impossible, or must be stored in several versions.

**Predecoded Frames Versus Compressed Video.** One hour of video at 720p with 30 frames per second has $30\cdot3600\cdot1280\cdot720\cdot3\approx299$ GB as raw frames, and about 1.8 GB when it is compressed to 4 megabits per second. Raw frames can be opened anywhere at once, but they fill the storage and the network. Compressed video is small, but to read frame 500 one must first decode from the last complete frame. Usual compromises are short clips of some seconds with an index, a complete frame at every beginning, and decoding on the graphics card.

**Frontier Prompt: “What if Video dominates compute?”.** First measure whether it does. Then reduce the rate and the resolution of the *video*, store the features if the encoder is fixed, work with clips and summaries, and search only for the pieces of time that matter to the question. A frequent mistake is to reduce all signals together. The joints of a robot cost almost nothing and must stay exact.

**Frontier Prompt: “Why Not Use One Transformer Over Every Sensor Sample?”.** Because the rates are so different. A joint sensor delivers 100 values per second, a camera 30 frames with hundreds of tokens each, a force sensor perhaps 1,000 values. If every sample became a token, one second would have more than 6,000 tokens, nearly all of them from the camera and nearly all of them repetitions. It is better that each signal gets its own small encoder, which works at its own rate and delivers a few tokens that carry information. The large model then runs at the rate at which decisions are made.

### When a signal is ignored, or not worth its price

**Frontier Prompt: “What if Model Ignores Force Sensor?”.** The first step is a test: replace the force by zeros or by values from another run. If the success stays the same, the model ignores the sensor. There are several possible reasons. The camera already tells enough in the training data. The numbers have the wrong scale and disappear beside the others. The network joins the signals too late. Or the training contains hardly any situation in which force matters. The remedy follows from the reason. Usually one needs tasks that *cannot* be solved without force, for example placing a mug on a shelf that the hand itself hides, and training in which the camera is sometimes switched off. A larger network for the force does not help if the data never need it.

**Sensor Cost Trade-Off.** A depth camera raises the success of the packing robot from 95 to 97 percent and costs 400 dollars per robot. Is that much or little? Each failure costs one dollar for a broken mug and the cleaning. With 1,000 mugs per day, two percent fewer failures save 20 dollars per day, and the camera has paid for itself after 20 days. With 20 mugs per day, it takes almost three years. The choice of sensors is a part of the system's design, and sometimes a better model with a cheap camera beats an expensive camera.

**Language instruction persistence.** “Put the red mug into the sink.” The robot needs this sentence not only in the first second but for the whole task of 200 decisions. One can put the text before every decision. This costs little if the stored beginning is used again (Chapter 89). Or one encodes it once and gives the same vector to the policy at every step. What must not happen: that the sentence falls out of the window of the past, and the robot remembers its hand and forgets its goal.

**Scene graphs.** A scene can be written as a network of things and relations: the mug is *on* the table, the spoon is *inside* the mug, the box is *left of* it, the lamp is *near*. Planning with such statements is easy, and they are easy to check. Keeping them true is difficult. When a hand hides the mug, it still exists. So each statement needs a time and a degree of certainty. A vision–language model can propose the relations, and geometry can check them.

### Learning to act

**Forward dynamics objective.** A model learns to predict the next state, $\hat s_{t+1}=f(s_t,a_t)$, with the loss $\Vert\hat s_{t+1}-s_{t+1}\Vert$. In this way it learns what actions do, without any reward. If the state is a picture, the error in single points is a bad teacher, since most points belong to the wall. So one predicts in a latent space. But then the latent space must not become trivial: if everything is mapped to zero, the prediction is perfect. The result can be the beginning of a world model or of a policy (Chapter 157).

**Automatic Difficulty Estimation.** Tasks that always succeed teach nothing, and tasks that never succeed also teach nothing. So one estimates the present success rate $p$ of each task and prefers those between about 20 and 80 percent. A reason lies in the variance $p(1-p)$ of a yes-or-no result: at $p=0.5$ it is $0.25$, at $0.02$ only $0.02$. Where the results do not vary, the comparison between good and bad attempts contains no signal. The same principle stands behind a curriculum, an ordering of the training tasks by difficulty (Chapter 58).

**Centralized Training, Decentralized Execution.** Several robots share a hall. During operation, each decides with what it sees itself, $\pi_i(a_i\mid o_i)$, since the radio may fail. During training in the simulator, however, everything is known. So the judge that estimates how good the situation is may see the complete state, $V(s_{\text{global}})$. This makes it clearer whose action was good. The judge is not needed after the training, so no robot depends on information that it will not have.

**The Most Important Multimodal Distinctions.** Many weak answers in interviews confuse two things that sound similar. Here are the most important pairs, each with its reason. Similar vectors are not generation, because a similarity score cannot draw. Joining two finished results at the end (late fusion) is not fine reasoning across signals, because the single word can no longer look at the single region. A video is not a heap of independent pictures. The time at which something was *measured* is not the time at which it is *available*, and a system that confuses them learns from the future. Predicting an action is not safe control. A small error on recorded data does not mean success in operation, because there the robot's own errors lead it to situations that were never recorded. Success in the simulator is not success in the kitchen. To know what a mug is does not mean knowing how to hold it. And a plan with ten steps is not the control of a motor a thousand times per second.

> **Part orientation.** A production ML system is not complete when inference returns a score. It needs evaluation, experiments, observability, failure containment, security, privacy, and governance that survive changing models and data.

## Fundamentals and follow-up

### Evaluating generative media

**Fundamentals.** Two editors rate visual quality from one to five. They score one clip 2 and 4. What is their mean and what does it omit?

**Follow-up.** Design a blinded comparison of two video generators for prompt adherence and temporal consistency.

### Worked solutions

**Fundamentals.** The mean is 3. It hides that the two editors disagree strongly, by two of the five points, and it does not tell why. Perhaps one judged the light and the other the flicker. Two editors with 3 and 3 would have the same mean, and yet the clip would be a different case. So report the spread, ask for reasons, and ask separate questions for separate properties. Two votes on one clip also say very little about the generator, which should be judged on many clips.

**Follow-up.** I fix a list of prompts in advance, at least a hundred, divided by kind: people, movement of the camera, letters, several objects. Both generators make one film per prompt, with the first seed of a fixed list and with the same length, size and budget of machine time. If prompts are rewritten, both get the same text. The raters see the two films side by side, without names, and the sides are exchanged at random. They answer two separate questions: “Which film shows better what the text says?” and “In which film do things and people stay more the same?”. “Equal” is allowed. Each pair is seen by several raters. For the evaluation, I calculate the share of wins per question, and the interval by drawing whole *prompts*. I report how well the raters agree, and I show films in which the two questions have different winners. A film in which hardly anything moves wins the second question easily, so I also measure the amount of movement.

## Further reading

Robin Rombach et al., "High-resolution image synthesis with latent diffusion models" (CVPR 2022); William Peebles and Saining Xie, "Scalable diffusion models with transformers" (ICCV 2023). Jonathan Ho and Tim Salimans, "Classifier-free diffusion guidance" (2022). Tim Salimans and Jonathan Ho, "Progressive distillation for fast sampling" (ICLR 2022); Yang Song et al., "Consistency models" (ICML 2023); Axel Sauer et al., "Adversarial diffusion distillation" (2023). Martin Heusel et al., "GANs trained by a two time-scale update rule" (FID, NeurIPS 2017); Min Jin Chong and David Forsyth, "Effectively unbiased FID and Inception score" (CVPR 2020). Yushi Hu et al., "TIFA: text-to-image faithfulness evaluation with question answering" (ICCV 2023). James Betker et al., "Improving image generation with better captions" (DALL-E 3, 2023). Haotian Liu et al., "Visual instruction tuning" (LLaVA, NeurIPS 2023). The C2PA specification and Google DeepMind's SynthID describe provenance. Chapters 24 and 26 develop the models.

*Added for the theory sections (November 2026):* Chong and Forsyth, "Effectively unbiased FID and Inception score and where to find them" (CVPR 2020, arXiv:1911.07023); Jayasumana et al., "Rethinking FID" (CMMD, CVPR 2024, arXiv:2401.09603); Stein et al., "Exposing flaws of generative model evaluation metrics" (NeurIPS 2023, arXiv:2306.04675); Wen et al., "Tree-Ring watermarks" (2023, arXiv:2305.20030); Kirchenbauer et al., "A watermark for large language models" (ICML 2023, arXiv:2301.10226); Gowal et al., "SynthID-Image" (2025, arXiv:2510.09263); Fang et al., "PipeFusion" (2024, arXiv:2405.14430) and "xDiT" (2024, arXiv:2411.01738); Ma et al., "DeepCache" (CVPR 2024, arXiv:2312.00858); Singh et al., "Efficiently serving large multimodal models using EPD disaggregation" (2024, arXiv:2501.05460); Polyak et al., "Movie Gen" (2024, arXiv:2410.13720); Coalition for Content Provenance and Authenticity, C2PA technical specification.

*Added in December 2026.* What was read for this edition, and how far. All links to arXiv lead to the abstract, and each abstract listed here was compared with the sentences of this chapter that use it. We did not repeat any of the experiments, and the numbers in these works come from their authors. Many works of 2026 are preprints.

**Generators and fast generators.** Robin Rombach et al., ["High-resolution image synthesis with latent diffusion models"](https://arxiv.org/abs/2112.10752) (2021); William Peebles and Saining Xie, ["Scalable diffusion models with transformers"](https://arxiv.org/abs/2212.09748) (2022); Jonathan Ho and Tim Salimans, ["Classifier-free diffusion guidance"](https://arxiv.org/abs/2207.12598) (2022); Tuomas Kynkäänniemi et al., ["Applying guidance in a limited interval"](https://arxiv.org/abs/2404.07724) (2024); Junyu Chen et al., ["Deep compression autoencoder"](https://arxiv.org/abs/2410.10733) (2024); Tim Salimans and Jonathan Ho, ["Progressive distillation"](https://arxiv.org/abs/2202.00512) (2022); Chenlin Meng et al., ["On distillation of guided diffusion models"](https://arxiv.org/abs/2210.03142) (2022); Yang Song et al., ["Consistency models"](https://arxiv.org/abs/2303.01469) (2023); Axel Sauer et al., ["Adversarial diffusion distillation"](https://arxiv.org/abs/2311.17042) (2023); Tianwei Yin et al., ["One-step diffusion with distribution matching distillation"](https://arxiv.org/abs/2311.18828) (2023) and [DMD2](https://arxiv.org/abs/2405.14867) (2024); Junsong Chen et al., ["PixArt-α"](https://arxiv.org/abs/2310.00426) (2023); Qwen-Image [1](https://arxiv.org/abs/2508.02324) (2025), [2.0](https://arxiv.org/abs/2605.10730), [2.0-RL](https://arxiv.org/abs/2606.27608), [Flash](https://arxiv.org/abs/2606.03746), [HD](https://arxiv.org/abs/2611.32736), [PE](https://arxiv.org/abs/2610.33472), [Bench](https://arxiv.org/abs/2605.28091) and [2.1](https://arxiv.org/abs/2612.18943) (2026).

**Editing, control, personalization.** Chenlin Meng et al., ["SDEdit"](https://arxiv.org/abs/2108.01073) (2021); Tim Brooks et al., ["InstructPix2Pix"](https://arxiv.org/abs/2211.09800) (2022); Black Forest Labs, ["FLUX.1 Kontext"](https://arxiv.org/abs/2506.15742) (2025); Haoran You et al., ["HiLo-Token"](https://arxiv.org/abs/2606.13898) (2026); Kenan Tang et al., ["Banana100"](https://arxiv.org/abs/2604.03400) (2026); Jiwei Zhu et al., ["Drift Rehearsal"](https://arxiv.org/abs/2612.17123) (2026); Shengming Yin et al., ["Qwen-Image-Layered"](https://arxiv.org/abs/2512.15603) (2025); Lvmin Zhang et al., ["Adding conditional control to text-to-image diffusion models"](https://arxiv.org/abs/2302.05543) (2023); Hu Ye et al., ["IP-Adapter"](https://arxiv.org/abs/2308.06721) (2023); Rinon Gal et al., ["An image is worth one word"](https://arxiv.org/abs/2208.01618) (2022); Nataniel Ruiz et al., ["DreamBooth"](https://arxiv.org/abs/2208.12242) (2022); Edward Hu et al., ["LoRA"](https://arxiv.org/abs/2106.09685) (2021).

**Serving.** Xinyin Ma et al., ["DeepCache"](https://arxiv.org/abs/2312.00858) (2023); Feng Liu et al., [TeaCache](https://arxiv.org/abs/2411.19108) (2024); Kun Zhou et al., ["Text lives in the guidance"](https://arxiv.org/abs/2611.25382) (2026); Shubham Agarwal et al., ["Approximate caching for efficiently serving diffusion models"](https://arxiv.org/abs/2312.04429) (2023); Jiarui Fang et al., ["PipeFusion"](https://arxiv.org/abs/2405.14430) and ["xDiT"](https://arxiv.org/abs/2411.01738) (2024); Runyu Lu et al., ["TetriServe"](https://arxiv.org/abs/2510.01565) (2025); Xinwei Qiang et al., ["GF-DiT"](https://arxiv.org/abs/2606.13501) (2026); Zhexiang Zhang et al., ["PixelFlow"](https://arxiv.org/abs/2609.20723) (2026); Hantian Zha et al., ["DisagFusion"](https://arxiv.org/abs/2605.25550) (2026); Xueze Kang et al., ["Xema"](https://arxiv.org/abs/2607.11136) (2026); Gursimran Singh et al., ["Efficiently serving large multimodal models using EPD disaggregation"](https://arxiv.org/abs/2501.05460) (2024); Atindra Jha et al., ["M*: a modular, extensible, serving system for multimodal models"](https://arxiv.org/abs/2606.12688) (2026); Youhe Jiang et al., ["TurboServe"](https://arxiv.org/abs/2606.19271) (2026); Haoran Qiu et al., ["StreamWise"](https://arxiv.org/abs/2603.05800) (2026).

**Video and sound.** Adam Polyak et al., ["Movie Gen"](https://arxiv.org/abs/2410.13720) (2024); ["Wan"](https://arxiv.org/abs/2503.20314) (2025); Tianwei Yin et al., ["From slow bidirectional to fast autoregressive video diffusion models"](https://arxiv.org/abs/2412.07772) (2024); Xun Huang et al., ["Self Forcing"](https://arxiv.org/abs/2506.08009) (2025); Rohan Agarwal et al., ["Runway Characters"](https://arxiv.org/abs/2611.05642) (2026); Yoav HaCohen et al., ["LTX-2"](https://arxiv.org/abs/2601.03233) (2026); Seedance [1.5 pro](https://arxiv.org/abs/2512.13507) (2025) and [2.0](https://arxiv.org/abs/2604.14148) (2026); Ho Kei Cheng et al., ["MMAudio"](https://arxiv.org/abs/2412.15322) (2024).

**Evaluation and rewards.** Martin Heusel et al., ["GANs trained by a two time-scale update rule"](https://arxiv.org/abs/1706.08500) (2017); Min Jin Chong and David Forsyth, ["Effectively unbiased FID and Inception score and where to find them"](https://arxiv.org/abs/1911.07023) (2019); Sadeep Jayasumana et al., ["Rethinking FID"](https://arxiv.org/abs/2401.09603) (2023); George Stein et al., ["Exposing flaws of generative model evaluation metrics"](https://arxiv.org/abs/2306.04675) (2023); Jack Hessel et al., ["CLIPScore"](https://arxiv.org/abs/2104.08718) (2021); Yushi Hu et al., ["TIFA"](https://arxiv.org/abs/2303.11897) (2023); Dhruba Ghosh et al., ["GenEval"](https://arxiv.org/abs/2310.11513) (2023); Richard Zhang et al., ["The unreasonable effectiveness of deep features as a perceptual metric"](https://arxiv.org/abs/1801.03924) (LPIPS, 2018); Ziqi Huang et al., ["VBench"](https://arxiv.org/abs/2311.17982) (2023); Jiazheng Xu et al., ["ImageReward"](https://arxiv.org/abs/2304.05977) (2023); Yuval Kirstain et al., ["Pick-a-Pic"](https://arxiv.org/abs/2305.01569) (2023); Xiaoshi Wu et al., ["Human preference score v2"](https://arxiv.org/abs/2306.09341) (2023); Bram Wallace et al., ["Diffusion model alignment using direct preference optimization"](https://arxiv.org/abs/2311.12908) (2023); Jie Liu et al., ["Flow-GRPO"](https://arxiv.org/abs/2505.05470) (2025); Yunqi Hong et al., ["Understanding reward hacking in text-to-image reinforcement learning"](https://arxiv.org/abs/2601.03468) (2026); Runhui Huang et al., ["Read it back"](https://arxiv.org/abs/2607.11886) (2026).

**Marks, copies, safety.** Yuxin Wen et al., ["Tree-Ring watermarks"](https://arxiv.org/abs/2305.20030) (2023); Zijin Yang et al., ["Gaussian Shading"](https://arxiv.org/abs/2404.04956) (2024); Pierre Fernandez et al., ["The Stable Signature"](https://arxiv.org/abs/2303.15435) (2023); John Kirchenbauer et al., ["A watermark for large language models"](https://arxiv.org/abs/2301.10226) (2023); Sven Gowal et al., ["SynthID-Image"](https://arxiv.org/abs/2510.09263) (2025); Xuandong Zhao et al., ["Invisible image watermarks are provably removable using generative AI"](https://arxiv.org/abs/2306.01953) (2023); Andreas Müller et al., ["Black-box forgery attacks on semantic watermarks"](https://arxiv.org/abs/2412.03283) (2024); Ziping Dong et al., ["WMCopier"](https://arxiv.org/abs/2503.22330) (2025); Seyedmahdi Kazempourradi et al., ["Watermarks and fingerprints as soft bindings"](https://arxiv.org/abs/2610.04151) (2026); Alexander Nemecek et al., ["Authenticated contradictions"](https://arxiv.org/abs/2603.02378) (2026); Enis Golaszewski et al., ["Verifying provenance of digital media"](https://arxiv.org/abs/2604.24890) (2026); Nicholas Carlini et al., ["Extracting training data from diffusion models"](https://arxiv.org/abs/2301.13188) (2023); Gowthami Somepalli et al., ["Diffusion art or digital forgery?"](https://arxiv.org/abs/2212.03860) (2022); Rohit Gandikota et al., ["Erasing concepts from diffusion models"](https://arxiv.org/abs/2303.07345) (2023); Yuchen Yang et al., ["SneakyPrompt"](https://arxiv.org/abs/2305.12082) (2023); Kaiyan Wen et al., ["Jailbreaking text-to-image models through cracks"](https://arxiv.org/abs/2609.01168) (2026).

**Laws, standards and news.** These pages were read through a tool that summarizes them, and not word for word: [Article 50](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-50) and [Article 5](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-5) of the AI Act on the pages of the European Commission, and its questions and answers on the [code of practice](https://digital-strategy.ec.europa.eu/en/faqs/code-practice-transparency-ai-generated-content); the guide of the [Federal Trade Commission](https://www.ftc.gov/business-guidance/resources/complying-take-it-down-act) on the Take It Down Act; the notice of the [Copyright Office](https://www.copyright.gov/newsnet/2025/1060.html) of January 2025, but not the report itself; the [explanation of C2PA, version 2.2](https://spec.c2pa.org/specifications/specifications/2.2/explainer/Explainer.html), but not the technical specification. For the Chinese rules we saw only a summary by the law firm [Loeb](https://loeb.com/en/insights/publications/2025/03/chinas-ai-labeling-measures-and-mandatory-national-standards-take-effect-september-1), and for the judgment in Getty Images v Stability AI, [2026] EWCA Civ 1599, only the report of [IPKat](https://ipkitten.blogspot.com/2026/12/stability-ai-v-getty-images-sparkly.html). The judgment itself was not read. The end of Sora is known to us from search extracts of the press ([Axios](https://www.axios.com/2026/03/24/openai-discontinue-sora-video-app) and others).

**Not read for this edition.** James Betker et al., ["Improving image generation with better captions"](https://cdn.openai.com/papers/dall-e-3.pdf) (DALL-E 3, 2023), known here only from search extracts. From the list of the first edition, Haotian Liu et al., ["Visual instruction tuning"](https://arxiv.org/abs/2304.08485) (2023), was read as an abstract, but the chapter does not rely on it.

The questions marked as reported come from PracHub: the [platform for text-to-video](https://prachub.com/interview-questions/design-a-text-to-video-generation-system), the [service with fair queueing and cancellation](https://prachub.com/interview-questions/design-a-sora-style-video-generation-service-with-fair-queueing-and-cancellation), the [scheduler with one GPU per task](https://prachub.com/interview-questions/design-a-text-to-video-gpu-job-scheduler-with-one-gpu-per-task-and-fair-queueing) and the [orchestration of video generation](https://prachub.com/interview-questions/design-video-generation-orchestration) (all with the company OpenAI), and [image and multimodal generation systems](https://prachub.com/interview-questions/design-image-and-multimodal-generation-systems) (Meta). We saw them as summaries of the pages. The wording and the solutions are ours. Whether these questions were really asked at these companies was not verified.
